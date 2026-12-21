# SPDX-License-Identifier: BSD-3-Clause
"""Public operator checks against an independent FP64 recurrence."""
import json
from pathlib import Path

import pytest
import torch

from reference import reference, reference_fp64

torch_npu = pytest.importorskip("torch_npu")
from fla_npu.ops.ascendc import npu_chunk_gdn2_fwd as gdn2

POLICY = json.loads(Path(__file__).with_name("precision-policy.json").read_text())["dtype"]
WIDTHS = [(32, 32), (64, 64), (128, 128), (256, 256), (48, 32),
          (32, 48), (128, 64), (64, 128), (64, 32), (128, 256)]
TYPES = [(torch.float32, torch.float32), (torch.bfloat16, torch.float32),
         (torch.float16, torch.float32), (torch.bfloat16, torch.bfloat16),
         (torch.float16, torch.float16)]


def compare(actual, expected):
    tol = POLICY[str(expected.dtype).split(".")[-1]]
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    diff = (actual.cpu().float() - expected.float()).abs()
    assert torch.all(diff <= tol["atol"] + tol["rtol"] * expected.float().abs()), float(diff.max())
    assert diff.max() <= tol["max_abs_limit"]


def inputs(i, width, dtype, packed, chunk):
    torch.manual_seed(2700 + i)
    k, v = width
    main, gate = dtype
    batch, length, heads = (1 if packed else 2), 70, 1 + i % 3
    vk = bool((i // 2) % 2)
    norm = bool(i % 3)
    raw = i % 4 != 0
    sigmoid = bool(i % 2)
    lower = [None, -2., -0.01, None, None, -5., -0.01, -2.][i % 8]
    cu = torch.tensor([0, 0, 15, 15, 68, 68]) if packed else None
    tensors = [torch.randn(batch, length, heads, d).to(t)
               for d, t in zip((k, k, v, k, k, v), (main, main, main, gate, main, main))]
    if not norm:
        for x in tensors[:2]:
            x.div_(k ** 0.5)
    if not raw:
        tensors[3] = -tensors[3].abs()
        tensors[3][:, 0] = 0
        tensors[3][:, 8] = -1000
    if not sigmoid:
        tensors[4] = tensors[4].sigmoid() * 1.5
        tensors[5] = tensors[5].sigmoid()
    else:
        tensors[4][:, 3] = 80
        tensors[5][:, 3] = -80
    if packed:
        for t in tensors:
            t[:, 68:] = float("nan")
    state = torch.randn(5 if packed else batch, heads, *((v, k) if vk else (k, v))) * .1
    alpha = torch.randn(heads) * .2 if raw else None
    bias = torch.randn(heads * k) * .1 if raw else None
    opts = dict(chunk_size=chunk, use_gate_in_kernel=raw, lower_bound=lower, state_v_first=vk,
                use_bw_sigmoid_in_kernel=sigmoid, allow_neg_eigval=bool(i // 2 % 2),
                use_qk_l2norm_in_kernel=norm, output_final_state=True, safe_gate=lower is not None)
    return [*tensors, state, alpha, bias], cu, opts


def invoke(fn, xs, cu, **opts):
    return fn(*xs[:6], initial_state=xs[6], A_log=xs[7], dt_bias=xs[8], cu_seqlens=cu, **opts)


@pytest.mark.parametrize("i", range(100))
@torch.inference_mode()
def test_forward(i):
    packed = bool((i + i // 10) % 2)
    xs, cu, opts = inputs(i, WIDTHS[i % 10], TYPES[i // 10 % 5], packed, 32 if i < 50 else 64)
    opts["return_intermediate_states"] = True
    expected = invoke(reference, xs, cu, **opts)
    actual = invoke(gdn2, [x.npu() if x is not None else None for x in xs],
                    cu.npu() if packed else None, cu_seqlens_cpu=cu if i % 3 else None, **opts)
    for j, (y, ref) in enumerate(zip(actual, expected)):
        if packed and j == 0:
            y, ref = y[:, :68], ref[:, :68]
        compare(y, ref)


@torch.inference_mode()
def test_boundary_cases():
    for length in (1, 15, 63, 64, 65, 70, 100, 128, 160, 256):
        q = torch.randn(1, length, 1, 17)
        v = torch.randn(1, length, 1, 23)
        xs = (q, q, v, -q.abs(), q.sigmoid(), v.sigmoid())
        for chunk, scale in ((32, 0.), (64, 1.)):
            options = dict(scale=scale, chunk_size=chunk, output_final_state=True,
                           return_intermediate_states=True, state_v_first=True, use_qk_l2norm_in_kernel=True)
            for y, ref in zip(gdn2(*(x.npu() for x in xs), **options), reference(*xs, **options)):
                compare(y, ref)


@torch.inference_mode()
def test_gate_limits():
    x = torch.ones(1, 1, 1, 1)
    for raw, lower in ((-1000., None), (0., -5.)):
        xs = [x, x, x * 0, x * raw, x * 0, x, x, torch.tensor([1000.]), None]
        opts = dict(use_gate_in_kernel=True, lower_bound=lower, output_final_state=True)
        out, final, _ = invoke(gdn2, [t.npu() if t is not None else None for t in xs], None, **opts)
        y, h, _ = invoke(reference, xs, None, **opts)
        compare(out, y)
        compare(final, h)
    one = x.npu()
    zero = one * 0
    for internal in (False, True):
        for negative in (False, True):
            erase = one * 2 if internal else one * 1.5
            _, final, _ = gdn2(one, one, zero, zero, erase, zero, initial_state=one,
                               use_bw_sigmoid_in_kernel=internal, allow_neg_eigval=negative,
                               output_final_state=True)
            assert (final.item() < 0) == (not internal or negative)


@pytest.mark.parametrize("cache", [False, True])
def test_prefix(cache):
    torch.manual_seed(99)
    data = [torch.randn(1, 65, 1, d) for d in (48, 48, 32, 48, 48, 32)]
    data[3] = -data[3].abs()
    prefix = 37

    def evaluate(xs):
        npu = [x.npu().requires_grad_() for x in xs]
        o, ht, h = gdn2(*npu, chunk_size=32, use_bw_sigmoid_in_kernel=True, allow_neg_eigval=True,
                        use_qk_l2norm_in_kernel=True, disable_recompute=cache)
        assert ht is None and h is None
        return o[:, :prefix].detach().cpu()

    expected = evaluate(data)
    for z in data:
        z[:, prefix:] *= .25
    compare(evaluate(data), expected)


def test_validation():
    x = torch.ones(1, 3, 1, 32).npu()
    for bad in (dict(metadata=x), dict(seqused=x), dict(disable_recompute=1), dict(layout="TND"), dict(chunk_size=16),
                dict(use_gate_in_kernel=True), dict(use_bw_sigmoid_in_kernel=1), dict(scale=float("inf")),
                dict(use_gate_in_kernel=True, safe_gate=True, lower_bound=-7.), dict(A_log=x),
                dict(initial_state=x), dict(cu_seqlens_cpu=torch.tensor([0, 3])),
                dict(return_intermediate_states=True), dict(cu_seqlens=torch.tensor([0, 4]).npu()),
                dict(cu_seqlens=torch.tensor([0, 3]).npu(), cu_seqlens_cpu=torch.tensor([0, 2]))):
        with pytest.raises((ValueError, TypeError, RuntimeError)):
            gdn2(*([x] * 6), **bad)
    with torch.inference_mode(), pytest.raises(ValueError):
        gdn2(*([x] * 6), return_intermediate_states=True, disable_recompute=True)
    with torch.inference_mode():
        out, ht, h = gdn2(*([x] * 6), disable_recompute=True)
        assert out.grad_fn is None and ht is None and h is None


def check_forward_cache(xs, cu, opts, cache):
    npu = [x.npu() if x is not None else None for x in xs]
    npu[0].requires_grad_()
    with torch.inference_mode():
        expected, ht, history = invoke(reference_fp64, xs, cu, return_intermediate_states=True, **opts)
    offsets = cu.npu() if cu is not None else None
    out, final, h = invoke(gdn2, npu, offsets, disable_recompute=cache, **opts)
    assert h is None
    valid = int(cu[-1]) if cu is not None else out.shape[1]
    compare(out[:, :valid].detach(), expected[:, :valid].to(xs[2].dtype))
    if ht is None:
        assert final is None
    else:
        compare(final.detach(), ht.float())
    states = [t for t in out.grad_fn.saved_tensors if t is not None and t.ndim == 5]
    if cache:
        assert len(states) == 1 and states[0].device == out.device
        compare(states[0], history.float())
    else:
        assert not states


@pytest.mark.parametrize("chunk", [32, 64])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("width", WIDTHS)
def test_forward_cache(chunk, packed, cache, width):
    xs, cu, opts = inputs(7, width, TYPES[1], packed, chunk)
    check_forward_cache(xs, cu, opts, cache)


@torch.inference_mode()
def test_attribute_cache():
    # The same buffers must be safe across changes to every gate attribute.
    xs, cu, opts = inputs(7, (128, 128), TYPES[1], False, 64)
    npu = [x.npu() for x in xs]
    for norm, sigmoid in ((True, True), (False, False), (True, False), (False, True)):
        opts.update(use_qk_l2norm_in_kernel=norm, use_bw_sigmoid_in_kernel=sigmoid)
        if not norm:
            for t in xs[:2]:
                t.div_(128 ** .5)
        if not sigmoid:
            for t in xs[4:6]:
                t.sigmoid_()
        for dst, src in zip(npu, xs):
            dst.copy_(src)
        y, ht, _ = invoke(gdn2, npu, cu, **opts)
        out, ref, _ = invoke(reference, xs, cu, **opts)
        compare(y, out)
        compare(ht, ref)


@pytest.mark.parametrize("cache", [False, True])
def test_cache_without_public_states(cache):
    # KV checkpoints must keep their layout even without h0 and ht.
    xs, cu, opts = inputs(7, (128, 64), TYPES[1], False, 32)
    xs[6] = None
    opts.update(state_v_first=False, output_final_state=False)
    check_forward_cache(xs, cu, opts, cache)


@pytest.mark.parametrize("negative", [False, True])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("cache", [False, True])
def test_explicit_dual_gate(negative, packed, cache):
    """Compare raw logits to explicit sigmoid operations."""
    xs, cu, opts = inputs(7, (64, 128), TYPES[0], packed, 32 if packed else 64)
    opts["allow_neg_eigval"] = negative
    valid = 68 if packed else xs[0].shape[1]
    for t in xs[4:6]:
        t[:, 0] = 0
    npu = [x.npu() for x in xs]
    npu[0].requires_grad_()
    external = xs.copy()
    external[4] = xs[4].sigmoid() * (2 if negative else 1)
    external[5] = xs[5].sigmoid()
    explicit = dict(opts, use_bw_sigmoid_in_kernel=False)
    expected, ht, _ = invoke(reference, external, cu, **explicit)
    offsets = cu.npu() if packed else None
    out, final, _ = invoke(gdn2, npu, offsets, disable_recompute=cache, **opts)
    compare(out[:, :valid].detach(), expected[:, :valid])
    compare(final.detach(), ht)
    with torch.inference_mode():
        _, _, history = invoke(gdn2, npu, offsets, return_intermediate_states=True, **opts)
        _, _, gold = invoke(reference, external, cu, return_intermediate_states=True, **explicit)
        compare(history, gold)
