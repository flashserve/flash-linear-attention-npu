# Copyright (c) 2026 Tianjin University, Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Compare all direct KDA results with the Python stage APIs or the auto-routed Python API."""

import argparse
import json
import os
import statistics
import sys
import time
from itertools import accumulate, product
from math import log
from pathlib import Path

import pytest
import torch
import torch_npu  # noqa: F401

import ascend_ops  # noqa: F401
from fla_npu.ops import ascendc


BF16, FP32 = torch.bfloat16, torch.float32
DTYPES = list(product((BF16, FP32), repeat=2))
NAMES = ("out", "final_state", "gk", "Aqk", "Akk", "w", "u", "qg", "kg", "v_new", "h", "initial_state")
DIRECT = torch.ops.ascend_ops.chunk_kda_fwd_direct
SAVED = ("q_hat_out", "k_hat_out", "q_rstd_out", "k_rstd_out", "beta_eff_out")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("safe_gate", [False, True])
def test_chunk_kda_fwd_direct_matches_aclnn(dtype, safe_gate):
    # Keep the original chunk_kda_fwd_main_accuracy case after the ATK migration.
    torch.manual_seed(2026)
    device = torch.device("npu:0")
    batch, h_k, h_v = 1, 2, 4
    seqlen, kdim, vdim = 128, 128, 128
    chunk_size = 64
    scale = 0.0883883476

    q = (torch.randn(batch, h_k, seqlen, kdim) * 0.08).to(dtype).to(device)
    k = (torch.randn(batch, h_k, seqlen, kdim) * 0.08).to(dtype).to(device)
    v = (torch.randn(batch, h_v, seqlen, vdim) * 0.08).to(dtype).to(device)
    gate_steps = -(torch.rand(batch, h_v, seqlen // chunk_size, chunk_size, kdim) * 0.01 + 0.002)
    raw_gate = (gate_steps.reshape(batch, h_v, seqlen, kdim) * torch.log(torch.tensor(2.0))).to(device)
    beta = torch.sigmoid(torch.randn(batch, h_v, seqlen)).to(device)
    initial_state = (torch.randn(batch, h_v, kdim, vdim) * 0.02).float().to(device)

    args = (q, k, v, raw_gate, beta, scale, chunk_size)
    kwargs = dict(
        layout="BNSD", initial_state=initial_state, output_final_state=True,
        disable_recompute=True, return_intermediate_states=True, safe_gate=safe_gate,
    )
    if dtype == torch.float16 or safe_gate:
        error = "q must be.*BFloat16" if dtype == torch.float16 else "safe_gate requires use_gate_in_kernel"
        with pytest.raises(RuntimeError, match=error):
            DIRECT(*args, **kwargs)
    else:
        compare(args, kwargs)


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


def three_stage_reference(q, k, v, g, beta, scale, chunk_size=64, *, layout="BSND", cu_seqlens=None,
                          chunk_indices=None, initial_state=None, output_final_state=False,
                          return_intermediate_states=False, state_v_first=False, disable_recompute=False,
                          **options):
    """Call the same three public Python operators without the fused API's automatic routing."""
    saved = [options.pop(name, None) for name in SAVED]
    metadata = dict(cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    mode = "save" if disable_recompute or any(x is not None for x in saved) else "forward"
    gk, aqk, akk, w, u, qg, kg, scaled, *aux = ascendc.chunk_kda_fwd_prepare(
        q, k, v, g, beta, scale, chunk_size, layout=layout, backward_mode=mode, **metadata, **options)
    assert len(aux) == len(saved)
    for dst, src in zip(saved, aux):
        if dst is not None:
            assert dst.shape == src.shape and dst.dtype == src.dtype
            dst.copy_(src)

    # FwdH uses a batch dimension even for packed sequences.
    packed = q.ndim == 3

    def rank4(x):
        return x.unsqueeze(0) if packed else x

    use_exp2 = options.get("use_exp2")
    h, v_new, final = ascendc.chunk_fwd_h(
        rank4(kg), rank4(w), rank4(u), gk=rank4(gk), initial_state=initial_state,
        output_final_state=output_final_state, chunk_size=chunk_size, use_exp2=True if use_exp2 is None else use_exp2,
        state_v_first=state_v_first, **metadata)
    out = ascendc.chunk_kda_fwd_finalize(
        scaled, aqk, v_new, h, output_layout="TND" if packed else "BSND", state_v_first=state_v_first, **metadata)
    if packed:
        v_new, h = v_new.squeeze(0), h.squeeze(0)
    if not disable_recompute:
        w = u = qg = kg = v_new = None
        if not return_intermediate_states:
            h = None
        if options.get("use_gate_in_kernel", False):
            gk = None
    return out, final, gk, aqk, akk, w, u, qg, kg, v_new, h, initial_state


# Replay the same test matrix against either Python reference. The direct op has no route switch.
REFERENCE = {"stages": three_stage_reference, "public": ascendc.chunk_kda_fwd}[os.getenv("KDA_TEST_REFERENCE", "stages")]


def compare(args, kwargs, reference=None):
    if reference is None:
        reference = REFERENCE
    initial = kwargs["initial_state"]
    reference_kwargs = dict(kwargs, initial_state=initial.clone() if initial is not None else None)
    saved = [name for name in SAVED if kwargs.get(name) is not None]
    for name in saved:
        reference_kwargs[name] = torch.full_like(kwargs[name], float("nan"))
    expected = reference(*args, **reference_kwargs)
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
    return actual


@pytest.mark.parametrize("in_kernel", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
def test_gate_accumulates_once_per_chunk(in_kernel, normalize):
    # Both inputs yield log decay -ln(2). Each chunk must restart at -1 in base 2.
    args, kw = make_inputs(2, 4, [128], "BNSD", (FP32, FP32), "step", 2026)
    q, k, v, g, beta = args
    g.fill_(0.0 if in_kernel else -log(2.0))
    kw.update(use_gate_in_kernel=in_kernel, use_qk_l2norm_in_kernel=normalize,
              A_log=g.new_zeros(4) if in_kernel else None)
    gk = compare((q, k, v, g, beta), kw)[2]
    expected = -torch.arange(1, 65, dtype=FP32).repeat(2).view(1, 1, 128, 1)
    torch.testing.assert_close(gk.cpu(), expected.expand_as(gk), rtol=1e-4, atol=1e-4)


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
@pytest.mark.parametrize("lengths", [[1], [0, 63, 0, 1, 65], [2049, 27, 63, 5], [1, 63, 1, 1, 65]])
def test_optional_outputs(lengths, initial, final, save, states, v_first):
    args, kwargs = make_inputs(2, 4, lengths, "BSND", (FP32, BF16), "softplus", 2027,
                               initial=initial, final=final, save=save, states=states, v_first=v_first)
    if 0 in lengths:
        with pytest.raises(RuntimeError, match="cu_seqlens must be strictly increasing"):
            DIRECT(*args, **kwargs)
    else:
        compare(args, kwargs)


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
    expected = REFERENCE(*args, **kwargs)
    errors = []
    for repeat in range(3):
        for path, op in (("python", REFERENCE), ("direct", DIRECT)):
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
    # Cover a non-default epsilon independently of the normalization and activation flags.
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


@pytest.mark.parametrize("norm", [False, True])
def test_noncontiguous_inputs(norm):
    args, kw = make_inputs(2, 4, [127], "BSND", DTYPES[1], "softplus", 2031)
    kw.update(layout="BNSD", use_qk_l2norm_in_kernel=norm, initial_state=kw["initial_state"].transpose(-1, -2))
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
    with pytest.raises(RuntimeError, match="safe_gate requires use_gate_in_kernel"):
        DIRECT(*args, **kw)


@pytest.mark.parametrize("lower", [-5.0000001, -1e-50, 0.0, float("inf")])
def test_invalid_safe_gate_bound(lower):
    args, kw = make_inputs(2, 4, [65], "BSND", DTYPES[0], "safe", 2027)
    kw["lower_bound"] = lower
    with pytest.raises(RuntimeError, match="lower_bound"):
        DIRECT(*args, **kw)


def test_max_heads_and_optional_defaults():
    args, kw = make_inputs(8, 128, [65], "BSND", DTYPES[1], "safe", 2027)
    kw.update(epsilon=None, use_exp2=None, use_beta_sigmoid_in_kernel=True)
    compare(args, kw)


def test_invalid_saved_buffers():
    args, kw = make_inputs(2, 4, [65], "BNSD", DTYPES[0], "step", 2026)
    with pytest.raises(RuntimeError, match="contiguous"):
        DIRECT(*args, **kw, q_hat_out=args[0].transpose(-1, -2).contiguous().transpose(-1, -2))
    with pytest.raises(RuntimeError, match="memory location|overlap"):
        DIRECT(*args, **kw, q_hat_out=args[0])


@pytest.mark.parametrize("layout", ["BSND", "BNSD", "TND", "NTD"])
def test_small_input_default_options(layout):
    # A writable Prepare result must also work without normalization or activation switches.
    args, kw = make_inputs(2, 4, [63], layout, (FP32, BF16), "step", 2026, save=False)
    beta = args[4].transpose(-2, -1) if layout in ("BSND", "TND") else args[4]
    beta_eff = torch.full(beta.shape, float("nan"), dtype=FP32, device=beta.device)
    outputs = DIRECT(*args, **kw, beta_eff_out=beta_eff)
    torch.testing.assert_close(beta_eff, beta.float(), rtol=0, atol=0)
    expected = compare(args, kw)
    assert len(outputs) == len(expected) == len(NAMES)
    for name, x, y in zip(NAMES, outputs, expected):
        torch.testing.assert_close(x, y, rtol=0, atol=0, msg=name)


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
    ({"epsilon": float("inf")}, "epsilon"), ({"lower_bound": float("nan")}, "lower_bound"),
    ({"chunk_size": 128}, "chunk_size"),
    ({"cu_seqlens": [0, 0, 65]}, "strictly increasing"),
    ({"cu_seqlens": [0, 65, 65], "use_qk_l2norm_in_kernel": True}, "strictly increasing"),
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


@pytest.mark.parametrize("hk,hv,k,v", [
    (2, 3, 128, 128), (1, 17, 128, 128), (2, 2, 64, 128), (2, 2, 128, 64),
    (2, 4, 64, 64), (9, 135, 128, 128),
])
def test_invalid_dimensions(hk, hv, k, v):
    q = torch.empty(1, 4, hk, k, device="npu", dtype=BF16)
    value = torch.empty(1, 4, hv, v, device="npu", dtype=BF16)
    with pytest.raises(RuntimeError, match="HV|K and V"):
        DIRECT(q, q, value, value, value[..., 0].contiguous(), 1.0)


# Optional diagnostics below run separately from the full pytest comparison.
def per_group_reference(args, kwargs):
    q, k, v, g, beta = args
    hk, hv = q.shape[1], v.shape[1]
    ratio = hv // hk
    parts = []
    for head in range(hk):
        group = slice(head * ratio, (head + 1) * ratio)
        kw = dict(kwargs, initial_state=kwargs["initial_state"][:, group].contiguous())
        # Give Prepare the group's own storage, including for contiguous slices at offset zero.
        if kwargs["A_log"] is not None:
            kw["A_log"] = kwargs["A_log"][group].clone()
        if kwargs["dt_bias"] is not None:
            kw["dt_bias"] = kwargs["dt_bias"].view(hv, 128)[group].flatten().clone()
        parts.append(REFERENCE(
            q[:, head:head + 1].contiguous(), k[:, head:head + 1].contiguous(),
            v[:, group].contiguous(), g[:, group].contiguous(), beta[:, group].contiguous(), **kw,
        ))
    assert all(len(row) == len(NAMES) for row in parts)
    return tuple(torch.cat(xs, dim=2 if i in (0, 10) else 1) for i, xs in enumerate(zip(*parts)))


def differences(actual, reference, tol=2e-2):
    assert len(actual) == len(reference) == len(NAMES)
    errors = {}
    for name, x, y in zip(NAMES, actual, reference):
        assert x.shape == y.shape and x.dtype == y.dtype, name
        assert torch.isfinite(x).all().item() and torch.isfinite(y).all().item(), name
        if not torch.allclose(x.float(), y.float(), atol=tol, rtol=tol):
            errors[name] = (x.float() - y.float()).abs().max().item()
    return errors


def diagnose(ratio, t, dtypes, gate, seed):
    args, kw = make_inputs(2, 2 * ratio, [t], "BNSD", dtypes, gate, seed, v_first=ratio % 2 == 0)
    reference = REFERENCE(*args, **kw)
    direct = DIRECT(*args, **kw)
    errors = {"full": differences(direct, reference), "python_repeat": {}, "direct_repeat": {}}
    for _ in range(3):
        errors["python_repeat"].update(differences(REFERENCE(*args, **kw), reference))
        errors["direct_repeat"].update(differences(DIRECT(*args, **kw), direct, tol=0))
    grouped = per_group_reference(args, kw)
    errors["direct_grouped"] = differences(direct, grouped)
    errors["python_grouped"] = differences(reference, grouped)
    print(json.dumps(dict(hv=ratio * 2, t=t, dtypes=str(dtypes), gate=gate, seed=seed, **errors)), flush=True)
    return errors


def diagnose_head_reuse():
    cases = [(r, 128, dtypes, gate, 2028 + r)
             for r, dtypes, gate in product((15, 16), DTYPES, ("step", "softplus", "safe"))]
    cases.extend((16, t, DTYPES[0], "step", 2044) for t in (64, 128, 192, 256, 320, 512))
    results = [diagnose(*case) for case in cases]
    print("Cases", len(results))
    for key in results[0]:
        print(key, "mismatches", sum(bool(row[key]) for row in results))
    assert not any(row["direct_repeat"] or row["direct_grouped"] for row in results)


def replay_smoke(arch):
    """Use the original smoke inputs and seeds for a separate Python vs direct comparison."""
    cases = Path(__file__).resolve().parents[4] / "tests/atk/smoke/cases"
    sys.path.insert(0, str(cases / "chunk_kda_fwd_fused"))
    from executor_chunk_kda_fwd import _legacy_inputs, _public_kwargs

    groups = json.loads((cases / "chunk_kda_fwd" / arch / "cases.json").read_text(encoding="utf-8"))
    total = passed = 0
    marker = torch.zeros(1, device="npu:0", dtype=BF16)
    for group in groups:
        assert group["count"] == len(group["cases"])
        for case in group["cases"]:
            total += 1
            spec = json.loads(next(x["range_values"] for x in case["inputs"] if x["name"] == "case_spec"))
            inputs = _legacy_inputs(spec, marker, high_precision=False, seed=int(spec["seed"]))
            kw = _public_kwargs(inputs, spec)
            kw.update(allow_neg_eigval=spec.get("allow_neg_eigval", False), use_exp2=spec.get("use_exp2", True),
                      scale=spec["scale"], chunk_size=spec["chunk_size"])
            try:
                compare((inputs.q, inputs.k, inputs.v, inputs.g, inputs.beta), kw, reference=ascendc.chunk_kda_fwd)
            except (RuntimeError, AssertionError) as error:
                print("FAIL", case["name"], spec["seed"], error, flush=True)
            else:
                print("PASS", case["name"], spec["seed"], flush=True)
                passed += 1
    print(f"{passed}/{total} passed")
    assert passed == total and total > 0


def measure(args, kwargs, rounds, warmup, calls):
    ops = [ascendc.chunk_kda_fwd, DIRECT]
    for _ in range(warmup):
        for op in ops:
            op(*args, **kwargs)
    torch.npu.synchronize()

    peaks = []
    for op in ops:
        torch.npu.reset_peak_memory_stats()
        base = torch.npu.memory_allocated()
        result = op(*args, **kwargs)
        torch.npu.synchronize()
        peaks.append(torch.npu.max_memory_allocated() - base)
        del result

    times = [[], []]
    for i in range(rounds):
        # Balance thermal and clock drift by switching the order of each pair.
        for j in (i % 2, 1 - i % 2):
            op = ops[j]
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            for _ in range(calls):
                op(*args, **kwargs)
            torch.npu.synchronize()
            times[j].append((time.perf_counter_ns() - start) / (1000 * calls))

    baseline, direct = map(statistics.median, times)
    return dict(python_us=baseline, direct_us=direct, change_pct=(direct / baseline - 1) * 100,
                python_bytes=peaks[0], direct_bytes=peaks[1], extra_bytes=peaks[1] - peaks[0],
                rounds=rounds, warmup=warmup, calls=calls, samples_us=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("benchmark", "diagnose", "smoke"))
    parser.add_argument("--arch", choices=("arch22", "arch35"), help="Smoke input manifest")
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--calls", type=int, default=1)
    parser.add_argument("--gate", choices=("step", "softplus", "safe"), default="step")
    parser.add_argument("--all-dtypes", action="store_true")
    parser.add_argument("--save", action="store_true", help="Enable disable_recompute on both paths.")
    parser.add_argument("--no-state", action="store_true", help="Omit both initial and final states.")
    parser.add_argument("--shape", choices=("both", "fixed", "varlen"), default="both")
    opts = parser.parse_args()
    if opts.mode == "diagnose":
        return diagnose_head_reuse()
    if opts.mode == "smoke":
        if opts.arch is None:
            parser.error("smoke requires --arch")
        return replay_smoke(opts.arch)
    if min(opts.rounds, opts.calls, opts.warmup) < 1:
        parser.error("rounds, calls and warmup must all be positive")
    cases = {"fixed": [11264], "varlen": [513, 1535] * 32}
    for name in (cases if opts.shape == "both" else [opts.shape]):
        for dtypes in (DTYPES if opts.all_dtypes else [(torch.float32, torch.bfloat16)]):
            args, kwargs = make_inputs(16, 32, cases[name], "BSND", dtypes, opts.gate, 2027, save=opts.save,
                                       initial=not opts.no_state, final=not opts.no_state)
            metrics = measure(args, kwargs, opts.rounds, opts.warmup, opts.calls)
            print(json.dumps(dict(chip=torch.npu.get_device_name(0), shape=name, gate=opts.gate,
                                  save=opts.save, state=not opts.no_state, g=str(dtypes[0]), beta=str(dtypes[1]), **metrics)), flush=True)
            del args, kwargs


if __name__ == "__main__":
    main()
