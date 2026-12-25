"""Python host interface and launcher for `recurrent_gdn2` (CATLASS TLA DSL)."""

import math
import os
from typing import Optional, Tuple

import torch
import torch_npu  # noqa: F401
import catlass.tla as tla
from catlass.tla.runtime import from_dlpack
from catlass.params import UnalignStoreParams

from .kernels.recurrent_gdn2 import recurrent_gdn2_stage0_kernel

_DUMMY_CACHE = {}
_VECTOR_CORE_NUM_CACHE = {}


def _get_vector_core_num(device: torch.device) -> int:
    key = device.index if device.index is not None else 0
    val = _VECTOR_CORE_NUM_CACHE.get(key)
    if val is None:
        try:
            val = int(torch.npu.get_device_properties(device).vector_core_num)
        except Exception:
            val = 64
        if val <= 0:
            val = 64
        _VECTOR_CORE_NUM_CACHE[key] = val
    return val


def _choose_bv(N: int, HV: int, cores: int, state_is_bf16: bool, is_2d_sidx: bool) -> int:
    """Choose optimal V-slice BV in {16, 32, 64, 128} to maximize core utilization on `cores` AIV cores."""
    base_tasks = N * HV
    if state_is_bf16 or is_2d_sidx or base_tasks <= 0:
        return 128
    best_bv = 128
    best_cost = float("inf")
    for bv in (128, 64, 32, 16):
        nv = 128 // bv
        tot = base_tasks * nv
        waves = (tot + cores - 1) // cores
        # Post-FMA M2 preprocessing (~0.24 us) equals ~16 V-rows of FMA recurrence
        cost = waves * (bv + 16.0)
        if cost < best_cost:
            best_cost = cost
            best_bv = bv
    return best_bv


def _get_dummy(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    buf = _DUMMY_CACHE.get(key)
    if buf is None:
        buf = torch.zeros((1, 16), dtype=dtype, device=device)
        _DUMMY_CACHE[key] = buf
    return buf


def _as_flat_2d(t: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Return a zero-copy (1, span) contiguous view over `t`'s underlying storage."""
    if t.numel() == 0:
        return _get_dummy(t.device, t.dtype), 0
    if t.is_contiguous():
        return t.reshape(1, -1), 0
    max_off = 0
    for sz, st in zip(t.shape, t.stride()):
        if sz > 1:
            max_off += (sz - 1) * st
    span = max_off + 1
    flat = torch.empty(0, dtype=t.dtype, device=t.device)
    flat.set_(t.untyped_storage(), t.storage_offset(), (1, span), (span, 1))
    return flat, 0


def _bind_2d(buf_2d: torch.Tensor):
    return from_dlpack(buf_2d, layout_tag=tla.arch.RowMajor).mark_compact_shape_dynamic(1)


def _norm_input_4d_strides(
    x: torch.Tensor, is_varlen: bool, expected_h: int, expected_d: int, name: str
) -> Tuple[torch.Tensor, int, int, int]:
    """Return (tensor_for_kernel, stride_b, stride_t, stride_h) assuming tail-contiguous stride_d == 1."""
    if is_varlen:
        if x.ndim != 3:
            raise ValueError(f"{name}: expected 3D [T_total, H, D] in varlen mode, got {tuple(x.shape)}")
        _, h, d = x.shape
        if h != expected_h or d != expected_d:
            raise ValueError(f"{name}: shape mismatch, got {tuple(x.shape)}, expected (*, {expected_h}, {expected_d})")
        st_t, st_h, st_d = x.stride()
        st_b = 0
    else:
        if x.ndim != 4:
            raise ValueError(f"{name}: expected 4D [B, T, H, D], got {tuple(x.shape)}")
        _, _, h, d = x.shape
        if h != expected_h or d != expected_d:
            raise ValueError(f"{name}: shape mismatch, got {tuple(x.shape)}, expected (*, *, {expected_h}, {expected_d})")
        st_b, st_t, st_h, st_d = x.stride()

    if st_d != 1:
        x = x.contiguous()
        if is_varlen:
            st_t, st_h, _ = x.stride()
            st_b = 0
        else:
            st_b, st_t, st_h, _ = x.stride()
    return x, int(st_b), int(st_t), int(st_h)


# ---------------------------------------------------------------------------
# Stage 0 Fused Vector Kernel (K=V=128, Adaptive BV鈭坽16,32,64,128}, BT=4, STATE_BANKS=3)
# ---------------------------------------------------------------------------

_COMPILED_CACHE = {}


def npu_recurrent_gdn2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    *,
    cu_seqlens: Optional[torch.Tensor] = None,
    ssm_state_indices: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    output_final_state: bool = False,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_bw_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    lower_bound: Optional[float] = None,
    state_v_first: bool = False,
    out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Ascend 950 CATLASS DSL primitive for `recurrent_gdn2` (搂2.2)."""
    device = q.device

    squeezed_4d_varlen = False
    if q.ndim == 3:
        if cu_seqlens is None:
            raise ValueError("3D input requires `cu_seqlens`")
        is_varlen = True
        T_total, HK, K = q.shape
        HV, V = v.shape[1], v.shape[2]
        N = int(cu_seqlens.numel()) - 1
        T_fixed = 0
    elif q.ndim == 4:
        B, T_fixed, HK, K = q.shape
        HV, V = v.shape[2], v.shape[3]
        if cu_seqlens is not None:
            if B != 1:
                raise ValueError(f"4D input with `cu_seqlens` requires B==1, got B={B}")
            squeezed_4d_varlen = True
            is_varlen = True
            q, k, v, g, b, w = [x.squeeze(0) for x in (q, k, v, g, b, w)]
            T_total = T_fixed
            N = int(cu_seqlens.numel()) - 1
            T_fixed = 0
        else:
            is_varlen = False
            N = B
            T_total = B * T_fixed
    else:
        raise ValueError(f"Expected 3D or 4D q, got ndim={q.ndim}")

    if K != 128 or V != 128:
        raise ValueError(f"Issue #691 baseline expects K=V=128, got K={K}, V={V}")
    if HK < 1 or HK > 64:
        raise ValueError(f"HK must be in [1, 64], got {HK}")
    if HV % HK != 0 or (HV // HK) > 16:
        raise ValueError(f"HV ({HV}) must be HK ({HK}) * G with G in [1, 16]")

    for name, t in (("q", q), ("k", k), ("v", v)):
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be bfloat16, got {t.dtype}")
    for name, t in (("g", g), ("b", b), ("w", w)):
        if t.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"{name} must be bfloat16 or float32, got {t.dtype}")

    if initial_state is None and inplace_final_state:
        raise ValueError("initial_state cannot be None when inplace_final_state=True")
    if initial_state is not None:
        if initial_state.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"initial_state must be float32 or bfloat16, got {initial_state.dtype}")
        if initial_state.stride(-1) != 1 or initial_state.stride(-2) != initial_state.shape[-1]:
            raise ValueError("initial_state inner 2D matrix must be dense")
        if is_varlen and ssm_state_indices is None and initial_state.shape[0] != N:
            raise ValueError(f"initial_state.shape[0] ({initial_state.shape[0]}) != len(cu_seqlens)-1 ({N})")

    use_lb = False
    lb_val = 0.0
    if use_gate_in_kernel:
        if lower_bound is not None:
            lb_val = float(lower_bound)
            if math.isnan(lb_val) or not (-5.0 <= lb_val < 0.0):
                raise ValueError(f"lower_bound must be in [-5.0, 0.0), got {lower_bound}")
            use_lb = True
        else:
            if A_log is None:
                raise ValueError("A_log is required when use_gate_in_kernel=True and lower_bound is None")
        if A_log is not None and A_log.dtype != torch.float32:
            raise ValueError(f"A_log must be float32, got {A_log.dtype}")
        if dt_bias is not None and dt_bias.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"dt_bias must be bfloat16 or float32, got {dt_bias.dtype}")

    scale_val = float(K ** -0.5) if scale is None else float(scale)
    if math.isnan(scale_val) or math.isinf(scale_val):
        raise ValueError(f"scale must be finite, got {scale}")

    q, sq_b, sq_t, sq_h = _norm_input_4d_strides(q, is_varlen, HK, K, "q")
    k, sk_b, sk_t, sk_h = _norm_input_4d_strides(k, is_varlen, HK, K, "k")
    v, sv_b, sv_t, sv_h = _norm_input_4d_strides(v, is_varlen, HV, V, "v")
    g, sg_b, sg_t, sg_h = _norm_input_4d_strides(g, is_varlen, HV, K, "g")
    b, sb_b, sb_t, sb_h = _norm_input_4d_strides(b, is_varlen, HV, K, "b")
    w, sw_b, sw_t, sw_h = _norm_input_4d_strides(w, is_varlen, HV, V, "w")

    out_shape = (T_total, HV, V) if is_varlen else (N, T_fixed, HV, V)
    if out is None:
        out_buf = torch.empty(out_shape, dtype=torch.bfloat16, device=device)
    else:
        out_buf = out.squeeze(0) if squeezed_4d_varlen else out
        if not out_buf.is_contiguous() or out_buf.dtype != torch.bfloat16:
            raise ValueError("out must be contiguous bfloat16")

    store_final = bool(output_final_state or inplace_final_state)
    state_dtype = initial_state.dtype if initial_state is not None else torch.float32
    state_is_bf16 = int(state_dtype == torch.bfloat16)

    if inplace_final_state:
        final_state = initial_state
    elif output_final_state:
        if initial_state is not None:
            fs_shape = initial_state.shape
        else:
            n_state = int(ssm_state_indices.max().item()) + 1 if ssm_state_indices is not None else N
            fs_shape = (n_state, HV, V, K) if state_v_first else (n_state, HV, K, V)
        final_state = torch.empty(fs_shape, dtype=state_dtype, device=device)
    else:
        final_state = None

    dummy_state = _get_dummy(device, state_dtype)
    if initial_state is not None:
        h0_2d, _ = _as_flat_2d(initial_state)
        sh0_n, sh0_h = int(initial_state.stride(0)), int(initial_state.stride(1))
    else:
        h0_2d = dummy_state
        sh0_n, sh0_h = 0, 0

    if final_state is not None:
        ht_2d, _ = _as_flat_2d(final_state)
        sht_n, sht_h = int(final_state.stride(0)), int(final_state.stride(1))
    else:
        ht_2d = dummy_state
        sht_n, sht_h = 0, 0

    has_a_log = int(use_gate_in_kernel and (A_log is not None))
    has_dt_bias = int(use_gate_in_kernel and (dt_bias is not None))
    bias_is_bf16 = int(has_dt_bias and dt_bias.dtype == torch.bfloat16)

    a_log_2d = A_log.contiguous().reshape(1, -1) if has_a_log else _get_dummy(device, torch.float32)
    dt_bias_2d = (
        dt_bias.contiguous().reshape(1, -1)
        if has_dt_bias
        else _get_dummy(device, torch.bfloat16 if bias_is_bf16 else torch.float32)
    )

    dummy_i32 = _get_dummy(device, torch.int32)
    use_cu = int(cu_seqlens is not None)
    cu_2d = cu_seqlens.to(torch.int32).contiguous().reshape(1, -1) if use_cu else dummy_i32

    use_sidx = int(ssm_state_indices is not None)
    is_2d_sidx = 0
    if use_sidx:
        sidx_i32 = ssm_state_indices.to(torch.int32)
        if sidx_i32.ndim == 1:
            sidx_n, sidx_t = int(sidx_i32.stride(0)), 0
        elif sidx_i32.ndim == 2:
            sidx_n, sidx_t = int(sidx_i32.stride(0)), int(sidx_i32.stride(1))
            is_2d_sidx = 1
        else:
            raise ValueError(f"ssm_state_indices must be 1D or 2D, got ndim={sidx_i32.ndim}")
        sidx_2d, _ = _as_flat_2d(sidx_i32)
    else:
        sidx_2d = dummy_i32
        sidx_n, sidx_t = 0, 0

    use_acc = int(use_sidx and (num_accepted_tokens is not None))
    acc_2d = num_accepted_tokens.to(torch.int32).contiguous().reshape(1, -1) if use_acc else dummy_i32

    q_2d, _ = _as_flat_2d(q)
    k_2d, _ = _as_flat_2d(k)
    v_2d, _ = _as_flat_2d(v)
    g_2d, _ = _as_flat_2d(g)
    b_2d, _ = _as_flat_2d(b)
    w_2d, _ = _as_flat_2d(w)
    o_2d = out_buf.reshape(1, -1)

    keep = (q_2d, k_2d, v_2d, g_2d, b_2d, w_2d, h0_2d, ht_2d, o_2d, a_log_2d, dt_bias_2d, cu_2d, sidx_2d, acc_2d)
    ts = [_bind_2d(x) for x in keep]

    rt_scalars = (
        int(N), int(T_fixed),
        sq_b, sq_t, sq_h,
        sk_b, sk_t, sk_h,
        sv_b, sv_t, sv_h,
        sg_b, sg_t, sg_h,
        sb_b, sb_t, sb_h,
        sw_b, sw_t, sw_h,
        sh0_n, sh0_h, sht_n, sht_h, sidx_n, sidx_t,
        scale_val, lb_val,
    )
    rt_compile_types = [tla.Int32(0)] * 26 + [tla.Float32(0.0), tla.Float32(0.0)]

    cores_max = _get_vector_core_num(device)
    bv_val = _choose_bv(N, HV, cores_max, bool(state_is_bf16), bool(is_2d_sidx))
    nv_val = 128 // bv_val
    eff_v_first = bool(state_v_first) or (initial_state is None and not store_final)

    can_2d_copy = int(
        (sq_t >= K and sq_t * 2 <= 65536)
        and (sk_t >= K and sk_t * 2 <= 65536)
        and (sv_t >= V and sv_t * 2 <= 65536)
        and (sg_t >= K and sg_t * (2 if g.dtype == torch.bfloat16 else 4) <= 65536)
        and (sb_t >= K and sb_t * (2 if b.dtype == torch.bfloat16 else 4) <= 65536)
        and (sw_t >= V and sw_t * (2 if w.dtype == torch.bfloat16 else 4) <= 65536)
    )

    use_extern_fma = int(os.environ.get("GDN2_USE_EXTERN_FMA", "1"))
    # For BV == 128 with external K-first state, use zero-UB in-place 128x128 transpose + V-first FMA
    # whenever average sequence length >= 16 (amortizes 1x transpose to <0.5% and yields 2x faster recurrence!).
    # Skip transpose completely when initial_state is None and not store_final (eff_v_first already True).
    avg_seq_len = (T_total // N) if N > 0 else 0
    use_vfirst_inplace_t = int(
        bool(use_extern_fma)
        and (bv_val == 128)
        and (not eff_v_first)
        and (not is_2d_sidx)
        and (avg_seq_len >= 16)
    )

    constexpr_key = (
        int(HK), int(HV), int(bv_val), int(eff_v_first),
        int(use_qk_l2norm_in_kernel), int(use_gate_in_kernel), int(use_lb),
        int(has_a_log), int(has_dt_bias),
        int(use_bw_sigmoid_in_kernel), int(allow_neg_eigval),
        int(initial_state is not None), int(store_final),
        int(use_cu), int(use_sidx), int(is_2d_sidx), int(use_acc),
        int(g.dtype == torch.bfloat16), int(b.dtype == torch.bfloat16), int(w.dtype == torch.bfloat16),
        int(bias_is_bf16), int(state_is_bf16), int(can_2d_copy), int(use_extern_fma),
        int(use_vfirst_inplace_t),
    )

    art = _COMPILED_CACHE.get(constexpr_key)
    if art is None:
        art = tla.compile(recurrent_gdn2_stage0_kernel, *ts, *rt_compile_types, *constexpr_key, npu_arch="3510")
        _COMPILED_CACHE[constexpr_key] = art

    total_tasks = N * HV * nv_val
    if total_tasks <= 0:
        grid = 1
    else:
        tasks_per_core = (total_tasks + cores_max - 1) // cores_max
        grid = (total_tasks + tasks_per_core - 1) // tasks_per_core

    art(*ts, *rt_scalars, block_num=grid)

    ret_out = out_buf.unsqueeze(0) if squeezed_4d_varlen else out_buf
    return ret_out, final_state


def recurrent_gdn2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    *,
    cu_seqlens: Optional[torch.Tensor] = None,
    ssm_state_indices: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    output_final_state: bool = False,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_bw_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    lower_bound: Optional[float] = None,
    state_v_first: bool = False,
    out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Public entrypoint for `recurrent_gdn2` (搂2.2)."""
    return npu_recurrent_gdn2(
        q, k, v, g, b, w,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        A_log=A_log,
        dt_bias=dt_bias,
        num_accepted_tokens=num_accepted_tokens,
        scale=scale,
        output_final_state=output_final_state,
        inplace_final_state=inplace_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_bw_sigmoid_in_kernel=use_bw_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        lower_bound=lower_bound,
        state_v_first=state_v_first,
        out=out,
    )
