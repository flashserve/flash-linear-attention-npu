"""A2/A3 Recurrent KDA boundary, precision, compatibility, and contract regressions.

Offline tests run without NPU hardware; device tests execute automatically on
Ascend A2/A3 NPUs and cover B1, B2, M1, M2, M3, and M4 contracts.
"""

from __future__ import annotations

import ctypes
import importlib.util
import math
from pathlib import Path
import unittest
from unittest import mock

_PKG_ROOT = Path(__file__).resolve().parents[1] / "fla_npu"


def _load_module_direct(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

try:
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover - allow pure-Python unittest discovery
    torch = None
    F = None

try:
    import torch_npu  # noqa: F401
except Exception:  # pragma: no cover
    torch_npu = None


def _has_npu() -> bool:
    return bool(torch is not None and torch_npu is not None and torch.npu.is_available())


def _is_arch22_device() -> bool:
    if not _has_npu():
        return False
    name = str(torch.npu.get_device_name(torch.npu.current_device()))
    return name.startswith(("Ascend910B", "Ascend910C", "Ascend910_93"))


def _fp64_recurrent_kda_ref(
    q, k, v, g, beta, initial_state, *,
    scale=None, cu_seqlens=None, state_v_first=False,
    use_qk_l2norm=False, use_gate_in_kernel=False,
    A_log=None, dt_bias=None, safe_gate=False, lower_bound=-5.0,
    use_beta_sigmoid=False, allow_neg_eigval=False,
):
    """High-precision FP64 reference for recurrent KDA (verification only)."""
    q64 = q.detach().cpu().to(torch.float64)
    k64 = k.detach().cpu().to(torch.float64)
    v64 = v.detach().cpu().to(torch.float64)
    g64 = g.detach().cpu().to(torch.float64)
    b64 = beta.detach().cpu().to(torch.float64)
    if use_qk_l2norm:
        q64 = q64 / torch.sqrt((q64 * q64).sum(dim=-1, keepdim=True) + 1e-6)
        k64 = k64 / torch.sqrt((k64 * k64).sum(dim=-1, keepdim=True) + 1e-6)
    B, T, H, K = q64.shape
    HV, V = v64.shape[2], v64.shape[3]
    if scale is None:
        scale = K ** -0.5
    if use_gate_in_kernel:
        if dt_bias is not None:
            bias64 = dt_bias.detach().cpu().to(torch.float64).reshape(1, 1, HV, K)
            g64 = g64 + bias64
        if A_log is not None:
            exp_a = torch.exp(A_log.detach().cpu().to(torch.float64)).reshape(1, 1, HV, 1)
        else:
            exp_a = torch.ones((1, 1, HV, 1), dtype=torch.float64)
        if safe_gate:
            g64 = float(lower_bound) * torch.sigmoid(exp_a * g64)
        else:
            g64 = -exp_a * F.softplus(g64)
    if use_beta_sigmoid:
        b64 = torch.sigmoid(b64) * (2.0 if allow_neg_eigval else 1.0)

    h_init = initial_state.detach().cpu().to(torch.float64)
    if state_v_first:
        h_init = h_init.transpose(-1, -2).contiguous()

    if cu_seqlens is None:
        offsets = [(b, 0, T) for b in range(B)]
    else:
        cu = cu_seqlens.detach().cpu().tolist()
        offsets = [(0, cu[i], cu[i + 1]) for i in range(len(cu) - 1)]

    out = torch.zeros((B, T, HV, V), dtype=torch.float64)
    final_states = []
    for seq_idx, (b_idx, s0, s1) in enumerate(offsets):
        h = h_init[seq_idx].clone()  # [HV, K, V]
        for t in range(s0, s1):
            for hv in range(HV):
                hk = hv // (HV // H)
                qt = q64[b_idx, t, hk] * scale
                kt = k64[b_idx, t, hk]
                vt = v64[b_idx, t, hv]
                gt = torch.exp(g64[b_idx, t, hv])
                bt = b64[b_idx, t, hv]
                h_hv = h[hv] * gt[:, None]
                pred = (h_hv * kt[:, None]).sum(dim=0)
                delta = (vt - pred) * bt
                h_hv = h_hv + kt[:, None] * delta[None, :]
                out[b_idx, t, hv] = (h_hv * qt[:, None]).sum(dim=0)
                h[hv] = h_hv
        final_states.append(h)
    ht = torch.stack(final_states, dim=0)
    if state_v_first:
        ht = ht.transpose(-1, -2).contiguous()
    return out, ht


class RecurrentKdaOfflineContractTest(unittest.TestCase):
    """Offline contract tests for wrapper dispatch, validation, and adapter."""

    def test_stable_wrapper_dispatches_23_and_24_overloads_and_validates_bounds(self):
        _stable = _load_module_direct(
            "_test_recurrent_kda_stable", _PKG_ROOT / "ops" / "ascendc" / "_stable.py"
        )

        calls = []

        class FakeOverloadPacket:
            def __call__(self, *args):
                calls.append(("default", len(args), args))
                return "alloc_out", "final_state"

            def out(self, *args):
                calls.append(("out", len(args), args))
                return args[22], "final_state"

        class FakeTensor:
            def __init__(self, shape=(1, 2, 2, 60), requires_grad=False):
                self.shape = shape
                self.requires_grad = requires_grad

        fake_op = FakeOverloadPacket()
        bumped = []
        q, k, v, g, beta = (FakeTensor() for _ in range(5))
        state = FakeTensor((1, 2, 60, 60))
        out_buf = FakeTensor()

        with mock.patch.dict(_stable._OP_CACHE, {"npu_recurrent_kda": fake_op}), \
             mock.patch.object(_stable, "_current_stream_ptr", return_value=12345), \
             mock.patch.object(_stable, "_INC_VERSION", lambda ts: bumped.extend(ts)):
            # 1) out=None -> exact 23-arg default overload, scale defaults to K**-0.5
            o1, s1 = _stable.npu_recurrent_kda(q, k, v, g, beta, state, inplace_final_state=True, output_final_state=True)
            self.assertEqual(o1, "alloc_out")
            self.assertIs(s1, state)
            self.assertEqual(calls[-1][0], "default")
            self.assertEqual(calls[-1][1], 23)
            self.assertAlmostEqual(calls[-1][2][12], 60.0 ** -0.5, places=7)
            self.assertEqual(calls[-1][2][22], 12345)
            self.assertEqual(bumped, [state])

            # 2) out supplied -> 24-arg `.out` overload with stream last
            bumped.clear()
            o2, _ = _stable.npu_recurrent_kda(
                q, k, v, g, beta, state, inplace_final_state=False, output_final_state=True, out=out_buf
            )
            self.assertIs(o2, out_buf)
            self.assertEqual(calls[-1][0], "out")
            self.assertEqual(calls[-1][1], 24)
            self.assertIs(calls[-1][2][22], out_buf)
            self.assertEqual(calls[-1][2][23], 12345)
            self.assertEqual(bumped, [out_buf])

            # 3) initial_state=None -> RuntimeError
            with self.assertRaisesRegex(RuntimeError, "initial_state must not be None"):
                _stable.npu_recurrent_kda(q, k, v, g, beta, None)

            # 4) non-finite scale / lower_bound rejected before dispatch
            for bad_lb in (float("nan"), float("inf"), float("-inf"), 0.0, 1.0, -5.5):
                with self.assertRaises(RuntimeError):
                    _stable.npu_recurrent_kda(
                        q, k, v, g, beta, state,
                        use_gate_in_kernel=True, safe_gate=True, lower_bound=bad_lb,
                    )
            for bad_scale in (float("nan"), float("inf"), float("-inf")):
                with self.assertRaises(RuntimeError):
                    _stable.npu_recurrent_kda(q, k, v, g, beta, state, scale=bad_scale)

    def test_adapter_contracts_offline(self):
        if torch is None:
            self.skipTest("torch not available")
        adapter = _load_module_direct(
            "_test_recurrent_kda_adapter", _PKG_ROOT / "adapters" / "recurrent_kda.py"
        )
        fused_recurrent_kda = adapter.fused_recurrent_kda
        fused_recurrent_kda_fwd = adapter.fused_recurrent_kda_fwd

        q = torch.randn(1, 2, 2, 16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        g = torch.randn_like(q)
        beta = torch.rand(1, 2, 2)
        with self.assertRaises(ValueError):
            fused_recurrent_kda(q, k, v, g, beta, allow_neg_eigval=True, use_beta_sigmoid_in_kernel=False)
        with self.assertRaises(ValueError):
            fused_recurrent_kda(q, k, v, g, beta, state_v_first=True, transpose_state_layout=True)
        with self.assertRaises(AssertionError):
            fused_recurrent_kda_fwd(q, k, v, g, beta, initial_state=None, inplace_final_state=True)
        with self.assertRaises(AssertionError):
            fused_recurrent_kda_fwd(q, k, v, g, beta, initial_state=torch.zeros(1, 2, 16, 16), out=torch.zeros(1, 2, 2, 8))


@unittest.skipUnless(_is_arch22_device(), "Requires Ascend A2/A3 NPU device")
class RecurrentKdaA2A3DeviceRegressionTest(unittest.TestCase):
    """Device-verified regressions for B1, B2, M1, M2, M3, and M4 on A2/A3."""

    def setUp(self):
        torch.npu.config.allow_internal_format = False
        torch.npu.set_compile_mode(jit_compile=False)
        torch.manual_seed(2026)

    def test_b1_indexed_separate_capacity_and_storage_offset(self):
        from fla_npu.ops.ascendc import npu_recurrent_kda

        dev = torch.device("npu")
        # Capacity < B*T, == B*T, > B*T across dense/packed, K-first/V-first, and non-zero storage offset
        for packed in (False, True):
            for state_v_first in (False, True):
                for capacity in (2, 6, 16):
                    H, HV, K, V = 2, 4, 32, 24
                    q = F.normalize(torch.randn(1, 6, H, K, device=dev), dim=-1)
                    k = F.normalize(torch.randn(1, 6, H, K, device=dev), dim=-1)
                    v = torch.randn(1, 6, HV, V, device=dev)
                    g = F.logsigmoid(torch.randn(1, 6, HV, K, device=dev))
                    beta = torch.rand(1, 6, HV, device=dev)
                    # Non-zero storage offset slice of a larger pool
                    backing = torch.randn(capacity + 3, HV, V if state_v_first else K, K if state_v_first else V, device=dev)
                    pool = backing[2:2 + capacity]
                    pool_snap = pool.clone()
                    backing_prefix = backing[:2].clone()
                    backing_suffix = backing[2 + capacity:].clone()

                    if packed:
                        cu = torch.tensor([0, 2, 6], dtype=torch.int32, device=dev)
                        q_in, k_in, v_in, g_in, b_in = q, k, v, g, beta
                        idx = torch.tensor([[0, 1, 0, 1], [capacity - 1, 0, capacity - 1, 0]], dtype=torch.int32, device=dev)
                    else:
                        cu = None
                        q_in, k_in, v_in, g_in, b_in = (x.reshape(2, 3, *x.shape[2:]).contiguous() for x in (q, k, v, g, beta))
                        idx = torch.tensor([[0, 1, 0], [capacity - 1, 0, capacity - 1]], dtype=torch.int32, device=dev)

                    out, states = npu_recurrent_kda(
                        q_in, k_in, v_in, g_in, b_in, pool,
                        cu_seqlens=cu, ssm_state_indices=idx,
                        output_final_state=True, inplace_final_state=False,
                        state_v_first=state_v_first,
                    )
                    torch.npu.synchronize()
                    expected_shape = (6, HV, V, K) if state_v_first else (6, HV, K, V)
                    self.assertEqual(tuple(states.shape), expected_shape)
                    self.assertTrue(torch.equal(pool, pool_snap))
                    self.assertTrue(torch.equal(backing[:2], backing_prefix))
                    self.assertTrue(torch.equal(backing[2 + capacity:], backing_suffix))

                    # Verify numerical accuracy against FP64 reference per token
                    lengths = [2, 4] if packed else [3, 3]
                    offset = 0
                    exp_outs, exp_states = [], []
                    for seq_i, length in enumerate(lengths):
                        h_cur = pool[idx[seq_i, 0].item():idx[seq_i, 0].item() + 1].clone()
                        for step in range(length):
                            pos = offset + step
                            o_ref, h_cur = _fp64_recurrent_kda_ref(
                                q[:, pos:pos + 1], k[:, pos:pos + 1], v[:, pos:pos + 1],
                                g[:, pos:pos + 1], beta[:, pos:pos + 1], h_cur,
                                state_v_first=state_v_first,
                            )
                            exp_outs.append(o_ref)
                            exp_states.append(h_cur.clone())
                        offset += length
                    exp_o = torch.cat(exp_outs, dim=1).to(out.dtype)
                    exp_s = torch.cat(exp_states, dim=0).to(states.dtype)
                    self.assertLess((out.reshape_as(exp_o).cpu() - exp_o).abs().max().item(), 2e-3)
                    self.assertLess((states.cpu() - exp_s).abs().max().item(), 2e-3)

    def test_b1_direct_aclnn_rejects_undersized_final_state_on_host(self):
        """Safe host-only check: direct ACLNN GetWorkspaceSize rejects B1 undersized finalState and B2 short indices."""
        import os
        import fla_npu
        from fla_npu.ops.ascendc import _stable

        _stable.load()
        op_api_lib = os.environ.get("FLA_NPU_OP_API_LIBS") or os.environ.get("FLA_NPU_OP_API_LIB")
        if op_api_lib:
            lib_path = op_api_lib.split(os.pathsep)[0]
        else:
            lib_path = str(
                Path(fla_npu.__file__).resolve().parent
                / "opp" / "vendors" / "fla_npu_transformer" / "op_api" / "lib" / "libcust_opapi.so"
            )
        if not Path(lib_path).is_file():
            self.skipTest(f"libcust_opapi.so not found at {lib_path}")
        opapi = ctypes.CDLL(lib_path)
        nnopbase = None
        for soname in ("libopapi.so", "libnnopbase.so"):
            try:
                cand = ctypes.CDLL(soname)
                if hasattr(cand, "aclCreateTensor") and hasattr(cand, "aclDestroyTensor"):
                    nnopbase = cand
                    break
            except OSError:
                continue
        if nnopbase is None:
            self.skipTest("aclCreateTensor symbol not found in libopapi.so / libnnopbase.so")

        acl_create = nnopbase.aclCreateTensor
        acl_create.argtypes = [
            ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_void_p,
        ]
        acl_create.restype = ctypes.c_void_p
        acl_destroy = nnopbase.aclDestroyTensor
        acl_destroy.argtypes = [ctypes.c_void_p]

        get_ws = opapi.aclnnRecurrentKdaGetWorkspaceSize
        get_ws.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_char_p, ctypes.c_double,
            ctypes.c_bool, ctypes.c_bool, ctypes.c_bool, ctypes.c_bool,
            ctypes.c_bool, ctypes.c_bool, ctypes.c_bool, ctypes.c_double, ctypes.c_bool,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_void_p),
        ]
        get_ws.restype = ctypes.c_int

        dtype_map = {torch.float32: 0, torch.int32: 3}
        created = []

        def wrap(t):
            sizes = (ctypes.c_int64 * t.ndim)(*t.shape)
            strides = (ctypes.c_int64 * t.ndim)(*t.stride())
            stor = (ctypes.c_int64 * 1)(t.untyped_storage().nbytes() // t.element_size())
            base_ptr = t.data_ptr() - t.storage_offset() * t.element_size()
            h = acl_create(sizes, t.ndim, dtype_map[t.dtype], strides, t.storage_offset(), 2, stor, 1, ctypes.c_void_p(base_ptr))
            created.append(h)
            return h

        dev = torch.device("npu")
        q = torch.randn(1, 3, 1, 64, device=dev)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        g = F.logsigmoid(torch.randn_like(q))
        beta = torch.rand(1, 3, 1, device=dev)
        init_st = torch.randn(1, 1, 64, 64, device=dev)
        bad_final_st = torch.empty(1, 1, 64, 64, device=dev)  # Only 1 slot for T=3!
        ok_final_st = torch.empty(3, 1, 64, 64, device=dev)   # Valid 3 slots for T=3
        out_buf = torch.empty_like(v)
        idx = torch.zeros(1, 3, dtype=torch.int32, device=dev)
        short_idx = torch.zeros(1, 1, dtype=torch.int32, device=dev)
        ws = ctypes.c_uint64(0)
        ex = ctypes.c_void_p(0)
        try:
            # B1 negative: capacity=1 finalState rejected on host with ACLNN_ERR_PARAM_INVALID (161002)
            ret = get_ws(
                wrap(q), wrap(k), wrap(v), wrap(g), wrap(beta), wrap(init_st),
                None, wrap(idx), None, None, None,
                b"BSND", 64.0 ** -0.5,
                True, False, False, False, False, False, False, -5.0, False,
                wrap(out_buf), wrap(bad_final_st),
                ctypes.byref(ws), ctypes.byref(ex),
            )
            self.assertEqual(ret, 161002, "Host ACLNN must reject 1-slot finalState when T=3 in indexed separate mode")

            # B1 positive: exact 3-slot finalState accepted on host
            ws2 = ctypes.c_uint64(0)
            ex2 = ctypes.c_void_p(0)
            ret_ok = get_ws(
                wrap(q), wrap(k), wrap(v), wrap(g), wrap(beta), wrap(init_st),
                None, wrap(idx), None, None, None,
                b"BSND", 64.0 ** -0.5,
                True, False, False, False, False, False, False, -5.0, False,
                wrap(out_buf), wrap(ok_final_st),
                ctypes.byref(ws2), ctypes.byref(ex2),
            )
            self.assertEqual(ret_ok, 0)
            if ex2.value and hasattr(nnopbase, "aclDestroyExecutor"):
                destroy_ex = nnopbase.aclDestroyExecutor
                destroy_ex.argtypes = [ctypes.c_void_p]
                destroy_ex(ex2)

            # B2 negative: dense 2D indices width=1 with T=3, inplace=True rejected on host
            ws3 = ctypes.c_uint64(0)
            ex3 = ctypes.c_void_p(0)
            ret_b2 = get_ws(
                wrap(q), wrap(k), wrap(v), wrap(g), wrap(beta), wrap(init_st),
                None, wrap(short_idx), None, None, None,
                b"BSND", 64.0 ** -0.5,
                False, True, False, False, False, False, False, -5.0, False,
                wrap(out_buf), wrap(init_st),
                ctypes.byref(ws3), ctypes.byref(ex3),
            )
            self.assertEqual(ret_b2, 161002, "Host ACLNN must reject dense 2D indices width=1 when T=3 inplace")
        finally:
            for h in created:
                if h:
                    acl_destroy(h)

    def test_b2_dense_2d_index_widths_and_accepted_tokens(self):
        from fla_npu.ops.ascendc import npu_recurrent_kda

        dev = torch.device("npu")
        B, T, H, HV, K, V = 2, 3, 2, 4, 32, 24
        q = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
        k = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
        v = torch.randn(B, T, HV, V, device=dev)
        g = F.logsigmoid(torch.randn(B, T, HV, K, device=dev))
        beta = torch.rand(B, T, HV, device=dev)
        pool = torch.randn(12, HV, K, V, device=dev)

        # 1) Dense inplace with width 1 and width T-1 MUST be rejected on host
        for width in (1, T - 1):
            short_idx = torch.arange(B * width, dtype=torch.int32, device=dev).reshape(B, width)
            pool_copy = pool.clone()
            with self.assertRaises(RuntimeError):
                npu_recurrent_kda(
                    q, k, v, g, beta, pool_copy,
                    ssm_state_indices=short_idx,
                    output_final_state=False, inplace_final_state=True,
                )
            self.assertTrue(torch.equal(pool_copy, pool))

        # 2) Dense inplace with width == T succeeds and updates only addressed slots
        full_idx = torch.arange(B * T, dtype=torch.int32, device=dev).reshape(B, T)
        pool_inplace = pool.clone()
        npu_recurrent_kda(
            q, k, v, g, beta, pool_inplace,
            ssm_state_indices=full_idx,
            output_final_state=False, inplace_final_state=True,
        )
        torch.npu.synchronize()
        self.assertTrue(torch.equal(pool_inplace[B * T:], pool[B * T:]))

        # 3) Dense separate & none with width 1 and width T-1 SUCCEED (only initial slot read!)
        for width in (1, T - 1):
            short_idx = torch.tensor([[0] * width, [3] * width], dtype=torch.int32, device=dev)
            acc = torch.full((B,), width, dtype=torch.int32, device=dev)
            for out_final in (True, False):
                pool_ro = pool.clone()
                o_dev, s_dev = npu_recurrent_kda(
                    q, k, v, g, beta, pool_ro,
                    ssm_state_indices=short_idx,
                    num_accepted_tokens=acc,
                    output_final_state=out_final, inplace_final_state=False,
                )
                torch.npu.synchronize()
                self.assertTrue(torch.equal(pool_ro, pool))
                if out_final:
                    self.assertEqual(tuple(s_dev.shape), (B * T, HV, K, V))
                else:
                    self.assertIsNone(s_dev)
                ref_o, _ = _fp64_recurrent_kda_ref(
                    q, k, v, g, beta, torch.stack([pool[0], pool[3]], dim=0),
                )
                self.assertLess((o_dev.cpu() - ref_o.float()).abs().max().item(), 2e-3)

        # 4) num_accepted_tokens without ssm_state_indices -> rejected on host
        with self.assertRaises(RuntimeError):
            npu_recurrent_kda(
                q, k, v, g, beta, pool[:B].clone(),
                num_accepted_tokens=torch.ones(B, dtype=torch.int32, device=dev),
                inplace_final_state=False,
            )

        # 5) Empty sequence with accepted=0 and sentinel index does not read index or touch state
        cu_empty = torch.tensor([0, 0, 2], dtype=torch.int32, device=dev)
        q_p = F.normalize(torch.randn(1, 2, H, K, device=dev), dim=-1)
        k_p = F.normalize(torch.randn(1, 2, H, K, device=dev), dim=-1)
        v_p = torch.randn(1, 2, HV, V, device=dev)
        g_p = F.logsigmoid(torch.randn(1, 2, HV, K, device=dev))
        b_p = torch.rand(1, 2, HV, device=dev)
        idx_sentinel = torch.tensor([[1 << 29, 1 << 29], [2, 5]], dtype=torch.int32, device=dev)
        acc_empty = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        pool_empty = pool.clone()
        o_p, _ = npu_recurrent_kda(
            q_p, k_p, v_p, g_p, b_p, pool_empty,
            cu_seqlens=cu_empty, ssm_state_indices=idx_sentinel, num_accepted_tokens=acc_empty,
            output_final_state=False, inplace_final_state=True,
        )
        torch.npu.synchronize()
        self.assertTrue(torch.isfinite(o_p).all())
        untouched = torch.ones(12, dtype=torch.bool, device=dev)
        untouched[[2, 5]] = False
        self.assertTrue(torch.equal(pool_empty[untouched], pool[untouched]))

    def test_m1_adapter_bf16_initial_pool_returns_native_fp32_state(self):
        from fla_npu.adapters.recurrent_kda import fused_recurrent_kda, fused_recurrent_kda_fwd
        from fla_npu.ops.ascendc import npu_recurrent_kda

        dev = torch.device("npu")
        B, T, H, HV, K, V = 2, 4, 2, 4, 32, 24
        q = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
        k = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
        # Small signal delta whose precision distinguishes native FP32 writeback from BF16 round-trip
        v = torch.randn(B, T, HV, V, device=dev) * 0.05
        g = F.logsigmoid(torch.randn(B, T, HV, K, device=dev))
        beta = torch.rand(B, T, HV, device=dev) * 0.5 + 0.25

        for state_v_first in (False, True):
            shape = (B, HV, V, K) if state_v_first else (B, HV, K, V)
            h0_bf16 = torch.randn(shape, dtype=torch.bfloat16, device=dev)
            h0_snap = h0_bf16.clone()

            # Normal separate via fused_recurrent_kda
            o_ad, ht_ad = fused_recurrent_kda(
                q, k, v, g, beta,
                initial_state=h0_bf16, output_final_state=True, state_v_first=state_v_first,
            )
            torch.npu.synchronize()
            self.assertEqual(ht_ad.dtype, torch.float32)
            self.assertTrue(torch.equal(h0_bf16, h0_snap))
            ref_o, ref_ht = _fp64_recurrent_kda_ref(q, k, v, g, beta, h0_bf16, state_v_first=state_v_first)
            max_err = (ht_ad.cpu() - ref_ht.float()).abs().max().item()
            bf16_roundtrip_err = (ref_ht.float().to(torch.bfloat16).float() - ref_ht.float()).abs().max().item()
            self.assertLess(max_err, 5e-4)
            self.assertLess(max_err, bf16_roundtrip_err)
            self.assertLess((o_ad.cpu() - ref_o.float()).abs().max().item(), 5e-4)

            # Continuation from FP32 ht_ad
            o_next, ht_next = fused_recurrent_kda(
                q[:, :1], k[:, :1], v[:, :1], g[:, :1], beta[:, :1],
                initial_state=ht_ad, output_final_state=True, state_v_first=state_v_first,
            )
            ref_o2, ref_ht2 = _fp64_recurrent_kda_ref(
                q[:, :1], k[:, :1], v[:, :1], g[:, :1], beta[:, :1], ref_ht, state_v_first=state_v_first,
            )
            self.assertEqual(ht_next.dtype, torch.float32)
            self.assertLess((o_next.cpu() - ref_o2.float()).abs().max().item(), 5e-4)
            self.assertLess((ht_next.cpu() - ref_ht2.float()).abs().max().item(), 5e-4)

            # Indexed separate via fused_recurrent_kda_fwd with BF16 pool
            pool_bf16 = torch.randn((8, HV, V, K) if state_v_first else (8, HV, K, V), dtype=torch.bfloat16, device=dev)
            pool_snap = pool_bf16.clone()
            idx = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 0]], dtype=torch.int32, device=dev)
            o_idx, s_idx = fused_recurrent_kda_fwd(
                q, k, v, g, beta,
                initial_state=pool_bf16, ssm_state_indices=idx,
                output_final_state=True, inplace_final_state=False, state_v_first=state_v_first,
            )
            torch.npu.synchronize()
            self.assertEqual(s_idx.dtype, torch.float32)
            self.assertEqual(tuple(s_idx.shape), (B * T, HV, V if state_v_first else K, K if state_v_first else V))
            self.assertTrue(torch.equal(pool_bf16, pool_snap))

            # Native npu_recurrent_kda preserves BF16 state contract
            _, ht_native = npu_recurrent_kda(
                q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16), g, beta, h0_bf16,
                output_final_state=True, inplace_final_state=False, state_v_first=state_v_first,
            )
            torch.npu.synchronize()
            self.assertEqual(ht_native.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(h0_bf16, h0_snap))

    def test_m2_out_overlap_rejection_and_disjoint_storage(self):
        from fla_npu.adapters.recurrent_kda import fused_recurrent_kda_fwd
        from fla_npu.ops.ascendc import npu_recurrent_kda

        dev = torch.device("npu")
        B, T, H, HV, K, V = 1, 2, 2, 2, 16, 16
        q = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
        k = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
        v = torch.randn(B, T, HV, V, device=dev)
        g = F.logsigmoid(torch.randn(B, T, HV, K, device=dev))
        beta = torch.rand(B, T, HV, device=dev)

        # Backing buffer large enough for state (1*2*16*16=512) + out (1*2*2*16=64)
        buf = torch.randn(640, dtype=torch.float32, device=dev)
        state_view = buf[:512].view(1, HV, K, V)
        state_snap = state_view.clone()
        v_before = int(state_view._version)

        # 1) Full/prefix alias with initial_state -> rejected before launch
        out_alias = buf[:64].view(B, T, HV, V)
        with self.assertRaises(RuntimeError):
            npu_recurrent_kda(q, k, v, g, beta, state_view, output_final_state=True, inplace_final_state=False, out=out_alias)
        self.assertTrue(torch.equal(state_view, state_snap))
        self.assertEqual(int(state_view._version), v_before)

        # 2) Partial overlap at non-zero offset (480..544 overlaps 0..512) -> rejected
        out_partial = buf[480:544].view(B, T, HV, V)
        with self.assertRaises(RuntimeError):
            npu_recurrent_kda(q, k, v, g, beta, state_view, output_final_state=True, inplace_final_state=False, out=out_partial)
        self.assertTrue(torch.equal(state_view, state_snap))

        # 3) Overlap with input tensor v -> rejected
        with self.assertRaises(RuntimeError):
            npu_recurrent_kda(q, k, v, g, beta, state_view, output_final_state=True, inplace_final_state=False, out=v)

        # 4) Same storage, disjoint slice [512:576] -> LEGAL!
        out_disjoint = buf[512:576].view(B, T, HV, V)
        ov0 = int(out_disjoint._version)
        res_out, res_st = npu_recurrent_kda(
            q, k, v, g, beta, state_view,
            output_final_state=True, inplace_final_state=False, out=out_disjoint,
        )
        torch.npu.synchronize()
        self.assertIs(res_out, out_disjoint)
        self.assertEqual(res_out.data_ptr(), out_disjoint.data_ptr())
        self.assertEqual(int(out_disjoint._version), ov0 + 1)
        # Note: state_view and out_disjoint share PyTorch's storage VersionCounter; data must stay bit-identical.
        self.assertTrue(torch.equal(state_view, state_snap))

        # 4b) Independent-storage out -> state_view._version stays strictly unchanged
        v_indep0 = int(state_view._version)
        out_indep = torch.empty_like(v)
        ov_indep0 = int(out_indep._version)
        res_out2, _ = npu_recurrent_kda(
            q, k, v, g, beta, state_view,
            output_final_state=True, inplace_final_state=False, out=out_indep,
        )
        torch.npu.synchronize()
        self.assertIs(res_out2, out_indep)
        self.assertEqual(int(out_indep._version), ov_indep0 + 1)
        self.assertEqual(int(state_view._version), v_indep0)
        self.assertTrue(torch.equal(res_out2, res_out))
        self.assertTrue(torch.equal(state_view, state_snap))

        # 5) Adapter with BF16 state + overlapping BF16 out -> rejected before FP32 promotion
        bf_buf = torch.randn(640, dtype=torch.bfloat16, device=dev)
        bf_state = bf_buf[:512].view(1, HV, K, V)
        bf_snap = bf_state.clone()
        bf_out_overlap = bf_buf[480:544].view(B, T, HV, V)
        with self.assertRaises(RuntimeError):
            fused_recurrent_kda_fwd(
                q.bfloat16(), k.bfloat16(), v.bfloat16(), g, beta,
                initial_state=bf_state, output_final_state=True, inplace_final_state=False,
                out=bf_out_overlap,
            )
        self.assertTrue(torch.equal(bf_state, bf_snap))

    def test_m3_direct_23_arg_and_out_overload_dispatcher(self):
        from fla_npu.ops.ascendc import _stable, npu_recurrent_kda

        dev = torch.device("npu")
        B, T, H, HV, K, V = 1, 3, 2, 2, 32, 32
        q = F.normalize(torch.randn(B, T, H, K, dtype=torch.bfloat16, device=dev), dim=-1)
        k = F.normalize(torch.randn(B, T, H, K, dtype=torch.bfloat16, device=dev), dim=-1)
        v = torch.randn(B, T, HV, V, dtype=torch.bfloat16, device=dev)
        g = F.logsigmoid(torch.randn(B, T, HV, K, dtype=torch.float32, device=dev))
        beta = torch.rand(B, T, HV, dtype=torch.float32, device=dev)
        st = torch.randn(B, HV, K, V, dtype=torch.float32, device=dev)

        ref_o, ref_st = npu_recurrent_kda(
            q, k, v, g, beta, st.clone(), output_final_state=True, inplace_final_state=False,
        )
        stream = _stable._current_stream_ptr()
        op = _stable._op("npu_recurrent_kda")
        # Legacy 23-argument direct dispatcher call
        o23, st23 = op(
            q, k, v, g, beta, st.clone(),
            None, None, None, None, None,
            0, float(K) ** -0.5, True, False, False, False, False, False, False, -5.0, False,
            stream,
        )
        # 24-argument `.out` overload call
        out_buf = torch.empty_like(v)
        o24, st24 = op.out(
            q, k, v, g, beta, st.clone(),
            None, None, None, None, None,
            0, float(K) ** -0.5, True, False, False, False, False, False, False, -5.0, False,
            out_buf, stream,
        )
        torch.npu.synchronize()
        self.assertEqual(o24.data_ptr(), out_buf.data_ptr())
        self.assertTrue(torch.equal(o23, ref_o))
        self.assertTrue(torch.equal(st23, ref_st))
        self.assertTrue(torch.equal(o24, ref_o))
        self.assertTrue(torch.equal(st24, ref_st))

    def test_m4_raw_gate_extreme_values_and_nan_lower_bound(self):
        from fla_npu.ops.ascendc import npu_recurrent_kda

        dev = torch.device("npu")
        B, T, H, HV, K, V = 1, 2, 1, 2, 16, 16
        q = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
        k = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
        v = torch.randn(B, T, HV, V, device=dev)
        beta = torch.rand(B, T, HV, device=dev) * 0.5 + 0.25
        h0 = torch.randn(B, HV, K, V, device=dev)

        raw_vals = torch.tensor(
            [-20.0, -16.0, -12.0, -8.0, -4.0, -2.0, -0.5, 0.0, 0.5, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, -20.0],
            dtype=torch.float32, device=dev,
        )
        g_raw = raw_vals.view(1, 1, 1, K).expand(B, T, HV, K).contiguous()

        configs = [
            # Critical M4 case: raw=-20 with A_log=20 -> decay = exp(-1) = 0.367879 (not 1.0!)
            (torch.tensor([20.0, 20.0], device=dev), None, False, None),
            (None, None, False, None),
            (torch.tensor([-3.0, 2.0], device=dev), torch.linspace(-1.0, 1.0, HV * K, device=dev), False, None),
            (torch.tensor([20.0, -2.0], device=dev), torch.linspace(-0.5, 0.5, HV * K, device=dev).view(HV, K), True, -3.5),
            (None, torch.linspace(-0.5, 0.5, HV * K, device=dev), True, -5.0),
        ]
        for a_log, dt_bias, safe_gate, lb in configs:
            out, ht = npu_recurrent_kda(
                q, k, v, g_raw, beta, h0.clone(),
                A_log=a_log, dt_bias=dt_bias,
                use_gate_in_kernel=True, safe_gate=safe_gate, lower_bound=lb,
                output_final_state=True, inplace_final_state=False,
            )
            torch.npu.synchronize()
            self.assertTrue(torch.isfinite(out).all())
            self.assertTrue(torch.isfinite(ht).all())
            ref_o, ref_ht = _fp64_recurrent_kda_ref(
                q, k, v, g_raw, beta, h0,
                use_gate_in_kernel=True, A_log=a_log, dt_bias=dt_bias,
                safe_gate=safe_gate, lower_bound=-5.0 if lb is None else lb,
            )
            self.assertLess((out.cpu() - ref_o.float()).abs().max().item(), 5e-4)
            self.assertLess((ht.cpu() - ref_ht.float()).abs().max().item(), 5e-4)

        # NaN / Inf / out-of-range lower_bound rejected
        for bad_lb in (float("nan"), float("inf"), float("-inf"), 0.0, -5.1):
            with self.assertRaises(RuntimeError):
                npu_recurrent_kda(
                    q, k, v, g_raw, beta, h0.clone(),
                    use_gate_in_kernel=True, safe_gate=True, lower_bound=bad_lb,
                )

    def test_v_tile_cross_core_split_correctness(self):
        """Cross-core V-tile splitting across K-first/V-first, non-aligned V, and empty varlen sequences."""
        from fla_npu.ops.ascendc import npu_recurrent_kda

        dev = torch.device("npu")
        # 1) B*HV=16 < 40 cores, V=128 -> triggers 5-way V-block split across all 40 cores
        for state_v_first in (False, True):
            for inplace in (False, True):
                B, T, H, HV, K, V = 2, 24, 2, 8, 128, 128
                q = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
                k = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
                v = torch.randn(B, T, HV, V, device=dev)
                g = F.logsigmoid(torch.randn(B, T, HV, K, device=dev))
                beta = torch.rand(B, T, HV, device=dev) * 0.6 + 0.2
                shape = (B, HV, V, K) if state_v_first else (B, HV, K, V)
                h0 = torch.randn(shape, device=dev)
                h_in = h0.clone()
                out, ht = npu_recurrent_kda(
                    q, k, v, g, beta, h_in,
                    use_qk_l2norm_in_kernel=True,
                    output_final_state=True, inplace_final_state=inplace,
                    state_v_first=state_v_first,
                )
                torch.npu.synchronize()
                ref_o, ref_ht = _fp64_recurrent_kda_ref(
                    q, k, v, g, beta, h0,
                    use_qk_l2norm=True, state_v_first=state_v_first,
                )
                self.assertLess((out.cpu() - ref_o.float()).abs().max().item(), 5e-4)
                self.assertLess((ht.cpu() - ref_ht.float()).abs().max().item(), 5e-4)

        # 2) Non-power-of-two V=100 with empty varlen segment (exercises split CopyEmptySequenceState)
        for state_v_first in (False, True):
            H, HV, K, V = 2, 4, 60, 100
            q = F.normalize(torch.randn(1, 20, H, K, device=dev), dim=-1)
            k = F.normalize(torch.randn(1, 20, H, K, device=dev), dim=-1)
            v = torch.randn(1, 20, HV, V, device=dev)
            g = F.logsigmoid(torch.randn(1, 20, HV, K, device=dev))
            beta = torch.rand(1, 20, HV, device=dev) * 0.5 + 0.25
            cu = torch.tensor([0, 0, 12, 12, 20], dtype=torch.int32, device=dev)
            shape = (4, HV, V, K) if state_v_first else (4, HV, K, V)
            h0 = torch.randn(shape, device=dev)
            out, ht = npu_recurrent_kda(
                q, k, v, g, beta, h0.clone(),
                cu_seqlens=cu, output_final_state=True, inplace_final_state=False,
                state_v_first=state_v_first,
            )
            torch.npu.synchronize()
            ref_o, ref_ht = _fp64_recurrent_kda_ref(
                q, k, v, g, beta, h0, cu_seqlens=cu, state_v_first=state_v_first,
            )
            self.assertLess((out.cpu() - ref_o.float()).abs().max().item(), 5e-4)
            self.assertLess((ht.cpu() - ref_ht.float()).abs().max().item(), 5e-4)
            self.assertTrue(torch.equal(ht[0], h0[0]))
            self.assertTrue(torch.equal(ht[2], h0[2]))


if __name__ == "__main__":
    unittest.main()
