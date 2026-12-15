# Copyright (c) 2026 Tianjin University, Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Compare every returned tensor with the public Python KDA entry point."""

from itertools import accumulate, product

import pytest
import torch
import torch_npu  # noqa: F401

import ascend_ops  # noqa: F401
from fla_npu.ops import ascendc


BF16, FP32 = torch.bfloat16, torch.float32
DTYPES = list(product((BF16, FP32), repeat=2))
NAMES = ("out", "final_state", "gk", "Aqk", "Akk", "w", "u", "qg", "kg", "v_new", "h", "initial_state")
DIRECT = torch.ops.ascend_ops.chunk_kda_fwd
SAVED = ("q_hat_out", "k_hat_out", "q_rstd_out", "k_rstd_out", "beta_eff_out")


def make_inputs(hk, hv, lengths, layout, dtypes, gate, seed, *, batch=1, save=True,
                final=True, initial=True, states=False, v_first=False, explicit_indices=False):
    torch.manual_seed(seed)
    t = sum(lengths)
    device = "npu:0"
    packed = layout in ("TND", "NTD")

    def normal(*shape):
        return torch.randn(*shape, device=device, dtype=FP32)

    def arrange(x):
        if layout in ("NTD", "BNSD"):
            x = x.transpose(1, 2)
        return (x.squeeze(0) if packed else x).contiguous()

    q = torch.nn.functional.normalize(normal(batch, t, hk, 128), dim=-1)
    k = torch.nn.functional.normalize(normal(batch, t, hk, 128), dim=-1)
    v = normal(batch, t, hv, 128)
    g = normal(batch, t, hv, 128)
    if gate == "step":
        g = torch.nn.functional.logsigmoid(g)
    beta = normal(batch, t, hv).sigmoid()
    args = tuple(arrange(x.to(dtype)) for x, dtype in zip((q, k, v, g, beta), (BF16, BF16, BF16, *dtypes)))
    cu = list(accumulate(lengths, initial=0)) if len(lengths) > 1 or packed else None
    indices = None
    if cu and explicit_indices:
        indices = [i for seq, n in enumerate(lengths) for c in range((n + 63) // 64) for i in (seq, c)]
    kwargs = dict(
        scale=128**-0.5, layout=layout, cu_seqlens=cu, chunk_indices=indices,
        initial_state=normal(len(lengths) if cu else batch, hv, 128, 128) if initial else None,
        output_final_state=final, disable_recompute=save, return_intermediate_states=states,
        state_v_first=v_first, use_gate_in_kernel=gate != "step", safe_gate=gate == "safe",
        lower_bound=-5.0 if gate == "safe" else None,
        A_log=normal(hv) if gate != "step" else None,
        dt_bias=normal(hv * 128) if gate != "step" and seed % 2 else None,
    )
    return args, kwargs


def compare(args, kwargs):
    initial = kwargs["initial_state"]
    reference_kwargs = dict(kwargs, initial_state=initial.clone() if initial is not None else None)
    saved = [name for name in SAVED if kwargs.get(name) is not None]
    for name in saved:
        reference_kwargs[name] = torch.full_like(kwargs[name], float("nan"))
    expected = ascendc.chunk_kda_fwd(*args, **reference_kwargs)
    actual = DIRECT(*args, **kwargs)
    assert len(actual) == len(expected) == len(NAMES)
    if initial is not None:
        assert actual[-1].data_ptr() == initial.data_ptr()
    pairs = list(zip(NAMES, actual, expected))
    pairs.extend((name, kwargs[name], reference_kwargs[name]) for name in saved)
    errors = []
    for name, x, y in pairs:
        if x is None or y is None:
            assert x is y, name
            continue
        assert x.dtype == y.dtype and x.shape == y.shape, (name, x.shape, y.shape, x.dtype, y.dtype)
        assert torch.isfinite(x).all().item() and torch.isfinite(y).all().item(), name
        try:
            torch.testing.assert_close(x, y, rtol=2e-2, atol=2e-2)
        except AssertionError as error:
            errors.append(f"{name} {error}")
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize("ratio", range(1, 17))
@pytest.mark.parametrize("dtypes", DTYPES)
@pytest.mark.parametrize("gate", ["step", "softplus", "safe"])
@pytest.mark.parametrize("layout,lengths", [
    ("BSND", [65]), ("BNSD", [128]), ("TND", [1, 63, 64, 65]), ("NTD", [129, 7, 31]),
])
def test_grouped_heads(ratio, dtypes, gate, layout, lengths):
    hk = {"BSND": 1, "BNSD": 2, "TND": 3, "NTD": 4}[layout]
    compare(*make_inputs(hk, hk * ratio, lengths, layout, dtypes, gate, 2026 + hk + ratio,
                         batch=2 if layout == "BSND" else 1, v_first=ratio % 2 == 0,
                         explicit_indices=layout == "TND"))


@pytest.mark.parametrize("initial,final,save,states,v_first", product((False, True), repeat=5))
@pytest.mark.parametrize("lengths", [[1], [0, 63, 0, 1, 65], [2049, 27, 63, 5]])
def test_optional_outputs(lengths, initial, final, save, states, v_first):
    compare(*make_inputs(2, 4, lengths, "BSND", (FP32, BF16), "softplus", 2027,
                         initial=initial, final=final, save=save, states=states, v_first=v_first))


@pytest.mark.parametrize("dtypes", DTYPES)
@pytest.mark.parametrize("gate", ["step", "softplus", "safe"])
@pytest.mark.parametrize("lengths", [[11264], [513, 1535] * 32], ids=["fixed", "varlen"])
def test_model_shapes(lengths, gate, dtypes):
    compare(*make_inputs(16, 32, lengths, "BSND", dtypes, gate, 2027))


@pytest.mark.parametrize("t", [64, 128, 192, 256, 320, 512])
def test_dense_head_reuse(t):
    # HV=32 forces a second head on some A5 cores. All rows of the
    # previous head's final chunk must survive that transition.
    args, kwargs = make_inputs(2, 32, [t], "BNSD", (BF16, BF16), "step", 2044)
    expected = ascendc.chunk_kda_fwd(*args, **kwargs)
    errors = []
    for repeat in range(3):
        for path, op in (("python", ascendc.chunk_kda_fwd), ("direct", DIRECT)):
            actual = op(*args, **kwargs)
            assert len(actual) == len(expected) == len(NAMES)
            for name, x, y in zip(NAMES, actual, expected):
                try:
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
                except AssertionError as error:
                    errors.append(f"{path} repeat {repeat} {name} {error}")
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize("norm,beta_mode,exp2", product((False, True), range(3), (False, True)))
@pytest.mark.parametrize("gate", ["step", "softplus", "safe"])
@pytest.mark.parametrize("dtypes", DTYPES)
@pytest.mark.parametrize("output", ["forward", "save", "aux"])
def test_three_stage_switches(norm, beta_mode, exp2, gate, dtypes, output):
    # Non-default epsilon selects V2 even for a small test with all other switches off.
    packed = output == "aux"
    args, kw = make_inputs(2, 6, [63, 65] if packed else [129], "TND" if packed else "BSND",
                           dtypes, gate, 2029, save=output == "save", v_first=not exp2)
    q, k, v, g, beta = args
    if norm:
        q, k = torch.randn_like(q), torch.randn_like(k)
    if beta_mode:
        beta = torch.randn_like(beta)
    kw.update(epsilon=2e-6, use_qk_l2norm_in_kernel=norm, use_exp2=exp2,
              use_beta_sigmoid_in_kernel=beta_mode != 0, allow_neg_eigval=beta_mode == 2)
    if packed:
        shapes = ((2, 128, 128), (2, 128, 128), (2, 128), (2, 128), (6, 128))
        for name, shape, dtype in zip(SAVED, shapes, (BF16, BF16, FP32, FP32, FP32)):
            kw[name] = torch.full(shape, float("nan"), device=q.device, dtype=dtype)
    compare((q, k, v, g, beta), kw)


@pytest.mark.parametrize("saved", SAVED)
def test_individual_saved_buffer(saved):
    args, kw = make_inputs(2, 4, [193], "BNSD", (FP32, BF16), "safe", 2031)
    shapes = ((1, 2, 193, 128), (1, 2, 193, 128), (1, 2, 193), (1, 2, 193), (1, 4, 193))
    i = SAVED.index(saved)
    kw.update(use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
    kw[saved] = torch.full(shapes[i], float("nan"), device="npu", dtype=BF16 if i < 2 else FP32)
    compare(args, kw)


@pytest.mark.parametrize("v2", [False, True])
def test_noncontiguous_inputs(v2):
    args, kw = make_inputs(2, 4, [127], "BSND", DTYPES[1], "softplus", 2031)
    kw.update(layout="BNSD", use_qk_l2norm_in_kernel=v2, initial_state=kw["initial_state"].transpose(-1, -2))
    compare(tuple(x.transpose(1, 2) for x in args), kw)


@pytest.mark.parametrize("layout", ["TND", "NTD"])
@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize("norm", [False, True])
def test_stateless_mixed_tails(layout, save, norm):
    args, kw = make_inputs(2, 2, [63, 194, 16128], layout, (FP32, BF16), "safe", 20271196,
                           initial=False, final=False, save=save, v_first=True, explicit_indices=True)
    kw.update(use_beta_sigmoid_in_kernel=True, use_qk_l2norm_in_kernel=norm)
    compare(args, kw)
    original = DIRECT(*args, **kw)
    for _ in range(8):
        repeated = DIRECT(*args, **kw)
        assert len(repeated) == len(original) == len(NAMES)
        for name, x, y in zip(NAMES, repeated, original):
            torch.testing.assert_close(x, y, rtol=0, atol=0, msg=name)


def test_safe_precomputed_step():
    args, kw = make_inputs(2, 4, [128], "BNSD", (FP32, FP32), "step", 2026)
    kw.update(safe_gate=True)
    compare(args, kw)


def test_meta_contract():
    q = torch.empty(1, 80, 2, 128, dtype=BF16, device="meta")
    v = torch.empty(1, 80, 8, 128, dtype=BF16, device="meta")
    beta = torch.empty(1, 80, 8, dtype=FP32, device="meta")
    out = DIRECT(q, q, v, v, beta, 0.125, cu_seqlens=[0, 8, 80], return_intermediate_states=True)
    assert out[0].shape == v.shape and out[0].dtype == BF16
    assert out[2].shape == (1, 8, 80, 128) and out[2].dtype == FP32
    assert out[3].shape == out[4].shape == (1, 8, 80, 64)
    assert out[10].shape == (1, 3, 8, 128, 128)
    assert all(out[i] is None for i in (1, 5, 6, 7, 8, 9, 11))


@pytest.mark.parametrize("change,message", [
    ({"chunk_size": 32}, "chunk_size"), ({"layout": "NCHW"}, "layout"),
    ({"cu_seqlens": [1, 65]}, "cu_seqlens"), ({"cu_seqlens": [0, 64]}, "cu_seqlens"),
    ({"cu_seqlens": [0, 50, 40, 65]}, "cu_seqlens"), ({"chunk_indices": [0, 0]}, "chunk_indices"),
    ({"cu_seqlens": [0, 64, 65], "chunk_indices": [0, 0, 0, 1]}, "chunk_indices"),
    ({"use_gate_in_kernel": True}, "A_log"), ({"scale": float("nan")}, "scale"),
    ({"allow_neg_eigval": True}, "use_beta_sigmoid"), ({"epsilon": 0.0}, "epsilon"),
    ({"epsilon": float("inf")}, "epsilon"),
])
def test_invalid_attributes(change, message):
    args, kwargs = make_inputs(2, 4, [65], "BSND", (BF16, FP32), "step", 2026)
    kwargs.update(change)
    with pytest.raises(RuntimeError, match=message):
        DIRECT(*args, **kwargs)


@pytest.mark.parametrize("index,name", enumerate(("q", "k", "v", "g", "beta")))
def test_reject_half_inputs(index, name):
    args, kwargs = make_inputs(2, 4, [65], "BSND", (BF16, FP32), "step", 2026)
    inputs = list(args)
    inputs[index] = inputs[index].half()
    with pytest.raises(RuntimeError, match=name):
        DIRECT(*inputs, **kwargs)


@pytest.mark.parametrize("hk,hv,k,v", [(2, 3, 128, 128), (1, 17, 128, 128), (2, 2, 64, 128), (2, 2, 128, 64)])
def test_invalid_dimensions(hk, hv, k, v):
    q = torch.empty(1, 4, hk, k, device="npu", dtype=BF16)
    value = torch.empty(1, 4, hv, v, device="npu", dtype=BF16)
    with pytest.raises(RuntimeError, match="HV|K and V"):
        DIRECT(q, q, value, value, value[..., 0].contiguous(), 1.0)
