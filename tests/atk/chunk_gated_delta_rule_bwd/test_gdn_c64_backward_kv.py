"""DAV_2201 C64 backward dimension and state dtype regression."""
import importlib.util
import os
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F


BACKWARD_THRESHOLDS = dict(dq=0.008, dk=0.008, dv=0.008, dbeta=0.02, dg=0.02, dh0=0.008)


def assert_backward_contract(actual, expected_shapes, input_dtypes):
    """Check the native BF16 backward result before converting it for comparison."""
    fields = tuple(BACKWARD_THRESHOLDS)[:len(expected_shapes)]
    assert len(actual) >= len(fields) and len(fields) == len(input_dtypes) == len(expected_shapes)
    for name, result, shape, dtype in zip(fields, actual, expected_shapes, input_dtypes):
        assert result is not None, f"{name}: required gradient is missing"
        assert result.dtype == dtype, f"{name}: expected {dtype}, got {result.dtype}"
        assert result.shape == shape, f"{name}: expected {shape}, got {result.shape}"
    assert all(tensor is None for tensor in actual[len(fields):]), "unexpected optional gradient"


def assert_backward_rmse(name, error):
    limit = BACKWARD_THRESHOLDS[name]
    assert error < limit, f"{name}: relative RMSE {error:.6g} exceeds {limit}"


def load_reference():
    path = Path(__file__).resolve().parents[1] / "chunk_gated_delta_rule_fwd" / "gdn_reference.py"
    spec = importlib.util.spec_from_file_location("gdn_c64_backward_reference", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="set GDN_TEST_DEVICE for NPU execution")
@pytest.mark.parametrize(
    ("dim", "layout", "tokens", "hk", "hv", "boundaries", "has_state", "has_dht"),
    (
        (64, "BSND", 131, 2, 4, None, True, True),
        (32, "BSND", 131, 2, 4, None, True, True),
        (60, "TND", 131, 2, 4, (0, 15, 80, 131), True, True),
        (100, "BNSD", 131, 2, 4, None, True, True),
        (128, "BSND", 131, 2, 4, None, True, True),
        (64, "BSND", 131, 2, 4, None, False, False),
        (32, "BSND", 1, 1, 1, None, False, False),
        (32, "NTD", 129, 2, 4, (0, 1, 65, 129), False, False),
        (60, "BSND", 65, 2, 8, None, True, False),
        (64, "BSND", 65, 1, 4, None, False, True),
        (128, "TND", 200, 2, 4, (0, 15, 80, 200), True, True),
    ),
)
def test_backward_c64_bf16_kv(dim, layout, tokens, hk, hv, boundaries, has_state, has_dht):
    check_backward(dim, layout, tokens, hk, hv, boundaries, has_state, has_dht,
                   torch.bfloat16, torch.bfloat16, torch.bfloat16)


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="set GDN_TEST_DEVICE for NPU execution")
@pytest.mark.parametrize(
    ("dim", "layout", "tokens", "hk", "hv", "boundaries", "has_state", "has_dht", "state_dtype", "dht_dtype"),
    (
        (32, "BSND", 65, 2, 4, None, True, True, torch.float32, torch.float32),
        (60, "TND", 129, 2, 4, (0, 15, 80, 129), True, True, torch.float16, torch.float16),
        (64, "BSND", 65, 1, 4, None, False, True, torch.float32, torch.float32),
        (100, "NTD", 129, 2, 4, (0, 15, 15, 129), True, True, torch.float32, torch.float16),
        (128, "BNSD", 131, 2, 2, None, True, True, torch.float16, torch.float32),
    ),
)
def test_backward_c64_fp16_kv(dim, layout, tokens, hk, hv, boundaries, has_state, has_dht, state_dtype, dht_dtype):
    check_backward(dim, layout, tokens, hk, hv, boundaries, has_state, has_dht,
                   torch.float16, state_dtype, dht_dtype)


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="set GDN_TEST_DEVICE for NPU execution")
@pytest.mark.parametrize(
    ("state_dtype", "dht_dtype", "hv", "boundaries"),
    [
        (torch.float32, torch.float32, 2, None),
        (None, torch.float32, 4, None),
        (torch.float32, None, 2, None),
        (torch.bfloat16, torch.float32, 4, (0, 15, 128)),
        (torch.float32, torch.bfloat16, 2, None),
    ],
)
def test_backward_c64_bf16_fp32_state(state_dtype, dht_dtype, hv, boundaries):
    check_backward(64, "TND" if boundaries else "BSND", 128, 2, hv, boundaries,
                   state_dtype is not None, dht_dtype is not None, torch.bfloat16, state_dtype, dht_dtype)


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="set GDN_TEST_DEVICE for NPU execution")
@pytest.mark.parametrize("has_state", [False, True])
def test_backward_c64_bf16_v_first_fp32_state(has_state):
    check_backward(128, "BSND", 65, 2, 2, None, has_state, True,
                   torch.bfloat16, torch.float32, torch.float32, state_v_first=True)


def check_backward(dim, layout, tokens, hk, hv, boundaries, has_state, has_dht,
                   dtype, state_dtype, dht_dtype, *, state_v_first=False, chunk_size=64, gate_shift=0.):
    import torch_npu
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_bwd, npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("DAV_2201 is required")

    ref = load_reference()
    batch = 1 if boundaries else 2
    scale = dim ** -0.5
    case = ref.GdnCase(batch, hk, hv, tokens, dim, dim, chunk_size, scale,
                       "state_initial_final" if has_state else "state_zero_final", boundaries)
    rng = torch.Generator().manual_seed(42)
    q = F.normalize(torch.randn(batch, hk, tokens, dim, generator=rng), dim=-1).to(dtype)
    k = F.normalize(torch.randn(q.shape, generator=rng), dim=-1).to(dtype)
    v = torch.randn(batch, hv, tokens, dim, generator=rng).to(dtype)
    g = F.logsigmoid(torch.rand(batch, tokens, hv, generator=rng))
    if gate_shift:
        g = g + gate_shift
    beta = torch.rand(g.shape, generator=rng).sigmoid()
    do = torch.randn(batch, tokens, hv, dim, generator=rng).to(dtype)
    state_shape = (case.sequence_count, hv, dim, dim)
    h0 = (0.05 * torch.randn(state_shape, generator=rng)).to(state_dtype) if has_state else None
    dht = torch.randn(state_shape, generator=rng).to(dht_dtype) if has_dht else None

    cumsum, a = ref._compute_cumsum_and_a(k, g, beta, case)
    public_inputs = (q, k, v, beta, g) + ((h0,) if has_state else ())
    leaves = tuple(x.double().requires_grad_() for x in public_inputs)
    qr, kr, vr, br, gr, *hr = leaves
    o_ref, ht_ref = ref._compute_recurrent_outputs(qr, kr, vr, gr, br, hr[0] if hr else None, case)
    loss = (o_ref.transpose(1, 2) * do.double()).sum()
    if has_dht:
        loss = loss + (ht_ref * dht.double()).sum()
    expected = torch.autograd.grad(loss, leaves)

    qkv = (q, k, v)
    if layout in ("BSND", "TND"):
        qkv = tuple(x.transpose(1, 2).contiguous() for x in qkv)
        expected = (*[x.transpose(1, 2).contiguous() for x in expected[:3]], *expected[3:])
    qkv = tuple(x.to(device) for x in qkv)
    beta_npu = beta.to(device)
    h0_npu = h0.to(device) if h0 is not None else None
    dht_npu = dht.to(device) if dht is not None else None
    cumsum_npu, a_npu = cumsum.float().to(device), a.to(dtype).to(device)
    if chunk_size in (16, 32):
        _, _, cumsum_npu, a_npu, *_ = npu_chunk_gated_delta_rule_fwd(
            *qkv, g.to(device), beta_npu, layout=layout, scale=scale, chunk_size=chunk_size,
            initial_state=h0_npu, output_final_state=True, disable_recompute=True,
        )
    if state_v_first:
        if h0_npu is not None:
            h0_npu = h0_npu.transpose(-1, -2).contiguous()
            expected = (*expected[:-1], expected[-1].transpose(-1, -2))
        _, ht, cumsum_npu, a_npu, *_ = npu_chunk_gated_delta_rule_fwd(
            *qkv, g.to(device), beta_npu, layout=layout, scale=scale,
            initial_state=h0_npu, output_final_state=True, state_v_first=True,
            disable_recompute=True,
        )
        assert ht.dtype == torch.float32
        dht_npu = dht_npu.to(ht.dtype).transpose(-1, -2).contiguous()

    actual = npu_chunk_gated_delta_rule_bwd(
        *qkv, cumsum_npu, beta_npu, a_npu, do.to(device), scale, layout=layout,
        cu_seqlens=boundaries, chunk_indices=ref.canonical_chunk_indices(boundaries, chunk_size), chunk_size=chunk_size,
        initial_state=h0_npu, dht=dht_npu, state_v_first=state_v_first,
    )

    assert_backward_contract(actual, [x.shape for x in expected], [x.dtype for x in public_inputs])
    for name, result, target in zip(BACKWARD_THRESHOLDS, actual, expected):
        error = (result.cpu().double() - target).square().mean().sqrt()
        scale_ref = target.square().mean().sqrt() + 1e-8
        if chunk_size in (16, 32):
            limit = 0.01 if name in ("dg", "dbeta") else 0.005
            if target.count_nonzero() == 0:
                torch.testing.assert_close(result.cpu().double(), target, atol=1e-7, rtol=0)
            else:
                assert error / scale_ref < limit, name
        else:
            assert_backward_rmse(name, error / scale_ref)
    assert all(tensor is None for tensor in actual[len(expected):])


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="set GDN_TEST_DEVICE for NPU execution")
def test_backward_c64_bf16_dbeta_preserves_state_product():
    import torch_npu
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_bwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("DAV_2201 is required")

    q, k, v, do = (torch.zeros(1, 1, 1, 32, dtype=torch.bfloat16) for _ in range(4))
    q[..., 0] = v[..., 0] = 1
    k[..., :2] = torch.tensor([1.0, 0.5])
    do[..., 0] = -1
    dht = torch.zeros(1, 1, 32, 32, dtype=torch.bfloat16)
    dht[..., 0, 0] = 1
    dht[..., 1, 0] = 2**-7
    gate = torch.zeros(1, 1, 1)
    beta = torch.full_like(gate, 0.5)
    a = torch.zeros(1, 1, 1, 64, dtype=torch.bfloat16)
    a[..., 0] = 1

    # K @ dht contributes 1 + 2**-8 and dO contributes -1.
    # Casting K @ dht to BF16 before the addition rounds it down to 1.
    _, _, _, dbeta, *_ = npu_chunk_gated_delta_rule_bwd(
        *(x.to(device) for x in (q, k, v, gate, beta, a, do)),
        1.0, layout="BSND", dht=dht.to(device),
    )
    assert dbeta.item() == 2**-8


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="set GDN_TEST_DEVICE for NPU execution")
@pytest.mark.parametrize("layout", ["BSND", "BNSD"])
@pytest.mark.parametrize("chunk,tokens,hv,has_state,has_dht", [
    (c, *case) for c in (16, 32) for case in (
        (1, 2, False, False), (c-1, 4, True, False), (c, 2, False, True), (c+1, 4, True, True),
        (63, 4, False, False), (64, 2, True, False), (65, 4, False, True), (129, 2, True, True),
    )
])
def test_backward_c32_fp32(layout, tokens, hv, has_state, has_dht, chunk):
    check_backward(32, layout, tokens, 2, hv, None, has_state, has_dht,
                   torch.float32, torch.float32, torch.float32, chunk_size=chunk)


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="set GDN_TEST_DEVICE for NPU execution")
@pytest.mark.parametrize("with_state", [False, True])
@pytest.mark.parametrize("chunk", [16, 32])
def test_backward_c32_parallel_scan(with_state, chunk):
    """An extra zero token forces serial execution and leaves the terminal state unchanged."""
    import torch_npu
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_bwd, npu_chunk_gated_delta_rule_fwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("DAV_2201 is required")
    rng = torch.Generator().manual_seed(32)
    q, k = [F.normalize(torch.randn(1, 4096, 2, 32, generator=rng), dim=-1) for _ in range(2)]
    v = torch.randn(q.shape, generator=rng)
    g = -torch.rand(1, 4096, 2, generator=rng) * 0.01
    beta = torch.rand(g.shape, generator=rng)
    do = torch.randn(v.shape, generator=rng)
    h0, dht = [torch.randn(1, 2, 32, 32, generator=rng).to(device) if with_state else None for _ in range(2)]

    def run(extra):
        inputs = [torch.cat((x, torch.zeros_like(x[:, :extra])), dim=1).to(device)
                  for x in (q, k, v, g, beta, do)]
        opts = dict(scale=0.1, chunk_size=chunk, initial_state=h0, layout="BSND")
        _, _, gc, a, *_ = npu_chunk_gated_delta_rule_fwd(
            *inputs[:5], output_final_state=True, disable_recompute=True, **opts)
        return npu_chunk_gated_delta_rule_bwd(
            *inputs[:3], gc, inputs[4], a, inputs[5], dht=dht, **opts)

    parallel, serial = run(0), run(1)
    for i, name in enumerate(BACKWARD_THRESHOLDS):
        if i == 5 and not with_state:
            assert parallel[i] is serial[i] is None
            continue
        target = serial[i].cpu()
        if i < 5:
            target = target[:, :-1]
        error = (parallel[i].cpu() - target).norm() / target.norm().clamp_min(1e-8)
        assert error < (0.01 if name in ("dg", "dbeta") else 0.005), name


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="requires DAV_2201")
@pytest.mark.parametrize("chunk", [16, 32])
def test_backward_c32_strong_decay(chunk):
    # Non-axis-aligned keys, grouped heads, nonzero initial and terminal gradients.
    check_backward(32, "BSND", 2*chunk+1, 2, 4, None, True, True,
                   torch.float32, torch.float32, torch.float32, chunk_size=chunk, gate_shift=-15.)


@pytest.mark.skipif(not os.getenv("GDN_TEST_DEVICE"), reason="requires DAV_2201")
@pytest.mark.parametrize("chunk", [16, 32])
@pytest.mark.parametrize("tokens,gate,beta_value", [
    (4096, -1., 0.6), (131071, -1., 0.6), (4097, -100., 0.6),
    (33, -20., 0.6), (33, -15., 0.6), (33, -1., 0.99999), (33, -1., 1.),
])
def test_backward_c32_gate_drift(chunk, tokens, gate, beta_value):
    import math
    import torch_npu  # noqa: F401
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd, npu_chunk_gated_delta_rule_bwd

    device = torch.device(os.environ["GDN_TEST_DEVICE"])
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("requires DAV_2201")
    k = torch.zeros(1, 1, tokens, 32, dtype=torch.float32)
    k[..., 0] = 1
    q = k * 0.6
    q[..., 1] = 0.8
    v = k * 0.7
    q, k, v = (x.to(device) for x in (q, k, v))
    beta = torch.full((1, tokens, 1), beta_value, device=device, dtype=torch.float32)
    g = torch.full_like(beta, gate)
    _, _, gc, a, *_ = npu_chunk_gated_delta_rule_fwd(
        q, k, v, g, beta, scale=1., layout="BNSD", chunk_size=chunk, disable_recompute=True)
    dg = npu_chunk_gated_delta_rule_bwd(
        q, k, v, gc, beta, a, k.transpose(1, 2).contiguous(), 1., layout="BNSD", chunk_size=chunk)[4]
    # One active state entry. H_i = r * H_(i-1) + beta * v, loss = sum(q * H_i).
    b = torch.tensor(beta_value, dtype=torch.float32).item()
    r = math.exp(gate) * (1 - b)
    i = torch.arange(tokens, dtype=torch.float64)
    expected = 0.6 * b * 0.7 * r * (1-r**i) * (1-r**(tokens-i)) / (1-r)**2
    actual = dg.cpu().double().flatten()
    if tokens == 33:
        # A fixed 1e-7 absolute tolerance would accept all-zero strong-decay gradients.
        if b == 1.:
            assert torch.count_nonzero(actual) == 0
        else:
            assert (actual - expected).norm() < 0.01 * expected.norm()
    else:
        torch.testing.assert_close(actual, expected, atol=1e-6 if gate == -1. else 1e-7, rtol=1e-4)
