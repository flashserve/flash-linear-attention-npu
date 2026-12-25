"""CATLASS DSL kernel and Python interface for `recurrent_gdn2` (Ascend 950 / dav-3510).

Aligned with END.md with adaptive V-dimension core splitting (`BV in {16, 32, 64, 128}`):
- 搂2: `npu_recurrent_gdn2` and `recurrent_gdn2` interfaces; all parameter validation on Host (zero in-kernel checks)
- 搂3.1: `K = V = 128`, adaptive `BV in {16, 32, 64, 128}` (`NV = 128 // BV`), `TotalTasks = N * HV * NV`,
        dynamic device AIV core count (`torch.npu.get_device_properties(device).vector_core_num`),
        load-balanced `grid = ceil(TotalTasks / ceil(TotalTasks / cores))`, Persistent loop + `(n, hv, hk, iv)` decode
- 搂3.2: Single fused Vector Stage (Stage 0), outer 3-Bank `H_ub[0..2]` (regular/1D end-of-task async MTE3 writeback;
        2D MTP per-step `cur_bank -> nxt_bank` async MTE3 writeback with zero wait), inner `BT = 4` double-buffered
        3-stage async pipeline (`MTE2 || PIPE_V || MTE3`), default `stride_d == 1`
- 搂3.3: Static UB layout <= 229.0 KB (< 256.0 KB), zero extra UB for bf16<->fp32 cast.
"""

import math
import os
from typing import Optional, Tuple

import torch
import torch_npu  # noqa: F401
import catlass.tla as tla
from catlass.tla.runtime import from_dlpack
from catlass.params import UnalignStoreParams


# ---------------------------------------------------------------------------
# Ascend 950 (dav-3510) RegBase SIMD FMA Hot Loop (@tla.extern, Axpy/MulAddDst)
# ---------------------------------------------------------------------------

_EXTERN_GDN2_FMA_SRC = r'''
#include <cstdint>
#include "kernel_reg_compute_intf.h"

using namespace AscendC::Reg;

__simd_vf__ void vf_gdn2_kfirst_fma(
    __ubuf__ float* h_src,
    __ubuf__ float* h_dst,
    __ubuf__ float* w_e,
    __ubuf__ float* w_a,
    __ubuf__ float* w_k,
    __ubuf__ float* w_q,
    __ubuf__ float* w_z,
    __ubuf__ float* o_f32
) {
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> r0a, r1a, r0b, r1b;
    Duplicate(r0a, 0.0f, mask);
    Duplicate(r1a, 0.0f, mask);
    Duplicate(r0b, 0.0f, mask);
    Duplicate(r1b, 0.0f, mask);
    for (int32_t ki = 0; ki < 128; ki += 4) {
        float e0 = w_e[ki];
        float e1 = w_e[ki + 1];
        float e2 = w_e[ki + 2];
        float e3 = w_e[ki + 3];
        RegTensor<float> h00, h10, h01, h11, h02, h12, h03, h13;
        LoadAlign(h00, h_src + ki * 128);
        LoadAlign(h10, h_src + ki * 128 + 64);
        LoadAlign(h01, h_src + (ki + 1) * 128);
        LoadAlign(h11, h_src + (ki + 1) * 128 + 64);
        LoadAlign(h02, h_src + (ki + 2) * 128);
        LoadAlign(h12, h_src + (ki + 2) * 128 + 64);
        LoadAlign(h03, h_src + (ki + 3) * 128);
        LoadAlign(h13, h_src + (ki + 3) * 128 + 64);
        Axpy(r0a, h00, e0, mask);
        Axpy(r1a, h10, e0, mask);
        Axpy(r0b, h01, e1, mask);
        Axpy(r1b, h11, e1, mask);
        Axpy(r0a, h02, e2, mask);
        Axpy(r1a, h12, e2, mask);
        Axpy(r0b, h03, e3, mask);
        Axpy(r1b, h13, e3, mask);
    }
    RegTensor<float> r0, r1, z0, z1, dv0, dv1;
    Add(r0, r0a, r0b, mask);
    Add(r1, r1a, r1b, mask);
    LoadAlign(z0, w_z);
    LoadAlign(z1, w_z + 64);
    Sub(dv0, z0, r0, mask);
    Sub(dv1, z1, r1, mask);

    RegTensor<float> o0a, o1a, o0b, o1b;
    Duplicate(o0a, 0.0f, mask);
    Duplicate(o1a, 0.0f, mask);
    Duplicate(o0b, 0.0f, mask);
    Duplicate(o1b, 0.0f, mask);
    for (int32_t ki = 0; ki < 128; ki += 4) {
        float a0 = w_a[ki], k0 = w_k[ki], q0 = w_q[ki];
        float a1 = w_a[ki + 1], k1 = w_k[ki + 1], q1 = w_q[ki + 1];
        float a2 = w_a[ki + 2], k2 = w_k[ki + 2], q2 = w_q[ki + 2];
        float a3 = w_a[ki + 3], k3 = w_k[ki + 3], q3 = w_q[ki + 3];
        RegTensor<float> h00, h10, h01, h11, h02, h12, h03, h13;
        LoadAlign(h00, h_src + ki * 128);
        LoadAlign(h10, h_src + ki * 128 + 64);
        LoadAlign(h01, h_src + (ki + 1) * 128);
        LoadAlign(h11, h_src + (ki + 1) * 128 + 64);
        LoadAlign(h02, h_src + (ki + 2) * 128);
        LoadAlign(h12, h_src + (ki + 2) * 128 + 64);
        LoadAlign(h03, h_src + (ki + 3) * 128);
        LoadAlign(h13, h_src + (ki + 3) * 128 + 64);
        Muls(h00, h00, a0, mask);
        Muls(h10, h10, a0, mask);
        Muls(h01, h01, a1, mask);
        Muls(h11, h11, a1, mask);
        Muls(h02, h02, a2, mask);
        Muls(h12, h12, a2, mask);
        Muls(h03, h03, a3, mask);
        Muls(h13, h13, a3, mask);
        Axpy(h00, dv0, k0, mask);
        Axpy(h10, dv1, k0, mask);
        Axpy(h01, dv0, k1, mask);
        Axpy(h11, dv1, k1, mask);
        Axpy(h02, dv0, k2, mask);
        Axpy(h12, dv1, k2, mask);
        Axpy(h03, dv0, k3, mask);
        Axpy(h13, dv1, k3, mask);
        StoreAlign(h_dst + ki * 128, h00, mask);
        StoreAlign(h_dst + ki * 128 + 64, h10, mask);
        StoreAlign(h_dst + (ki + 1) * 128, h01, mask);
        StoreAlign(h_dst + (ki + 1) * 128 + 64, h11, mask);
        StoreAlign(h_dst + (ki + 2) * 128, h02, mask);
        StoreAlign(h_dst + (ki + 2) * 128 + 64, h12, mask);
        StoreAlign(h_dst + (ki + 3) * 128, h03, mask);
        StoreAlign(h_dst + (ki + 3) * 128 + 64, h13, mask);
        Axpy(o0a, h00, q0, mask);
        Axpy(o1a, h10, q0, mask);
        Axpy(o0b, h01, q1, mask);
        Axpy(o1b, h11, q1, mask);
        Axpy(o0a, h02, q2, mask);
        Axpy(o1a, h12, q2, mask);
        Axpy(o0b, h03, q3, mask);
        Axpy(o1b, h13, q3, mask);
    }
    RegTensor<float> o0, o1;
    Add(o0, o0a, o0b, mask);
    Add(o1, o1a, o1b, mask);
    StoreAlign(o_f32, o0, mask);
    StoreAlign(o_f32 + 64, o1, mask);
}

__simd_vf__ void vf_gdn2_vfirst_fma(
    __ubuf__ float* h_src,
    __ubuf__ float* h_dst,
    __ubuf__ float* w_e,
    __ubuf__ float* w_a,
    __ubuf__ float* w_k,
    __ubuf__ float* w_q,
    __ubuf__ float* w_z,
    __ubuf__ float* o_f32,
    int32_t bv
) {
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> d0, d1, ne0, ne1, k0, k1, q0, q1;
    LoadAlign(d0, w_a);
    LoadAlign(d1, w_a + 64);
    LoadAlign(ne0, w_e);
    LoadAlign(ne1, w_e + 64);
    Muls(ne0, ne0, -1.0f, mask);
    Muls(ne1, ne1, -1.0f, mask);
    LoadAlign(k0, w_k);
    LoadAlign(k1, w_k + 64);
    LoadAlign(q0, w_q);
    LoadAlign(q1, w_q + 64);

    for (int32_t j = 0; j < bv; j += 2) {
        RegTensor<float> s0a, s1a, s0b, s1b;
        LoadAlign(s0a, h_src + j * 128);
        LoadAlign(s1a, h_src + j * 128 + 64);
        LoadAlign(s0b, h_src + (j + 1) * 128);
        LoadAlign(s1b, h_src + (j + 1) * 128 + 64);

        Mul(s0a, s0a, d0, mask);
        Mul(s1a, s1a, d1, mask);
        Mul(s0b, s0b, d0, mask);
        Mul(s1b, s1b, d1, mask);

        RegTensor<float> pa, pb, nea, neb, dva, dvb;
        Mul(pa, s0a, ne0, mask);
        MulAddDst(pa, s1a, ne1, mask);
        Mul(pb, s0b, ne0, mask);
        MulAddDst(pb, s1b, ne1, mask);

        Reduce<ReduceType::SUM>(nea, pa, mask);
        Reduce<ReduceType::SUM>(neb, pb, mask);

        Duplicate(dva, nea, mask);
        Duplicate(dvb, neb, mask);
        Adds(dva, dva, w_z[j], mask);
        Adds(dvb, dvb, w_z[j + 1], mask);

        MulAddDst(s0a, k0, dva, mask);
        MulAddDst(s1a, k1, dva, mask);
        MulAddDst(s0b, k0, dvb, mask);
        MulAddDst(s1b, k1, dvb, mask);

        StoreAlign(h_dst + j * 128, s0a, mask);
        StoreAlign(h_dst + j * 128 + 64, s1a, mask);
        StoreAlign(h_dst + (j + 1) * 128, s0b, mask);
        StoreAlign(h_dst + (j + 1) * 128 + 64, s1b, mask);

        RegTensor<float> qa, qb, oa, ob;
        Mul(qa, s0a, q0, mask);
        MulAddDst(qa, s1a, q1, mask);
        Mul(qb, s0b, q0, mask);
        MulAddDst(qb, s1b, q1, mask);

        Reduce<ReduceType::SUM>(oa, qa, mask);
        Reduce<ReduceType::SUM>(ob, qb, mask);

        Store(o_f32 + j, oa, 1u);
        Store(o_f32 + j + 1, ob, 1u);
    }
}

__aicore__ inline void inplace_transpose_128x128(__ubuf__ float* h) {
    // 4x4 blocked in-place transpose for lower UB bank conflicts
    for (int32_t i0 = 0; i0 < 128; i0 += 4) {
        for (int32_t i = i0; i < i0 + 4; ++i) {
            for (int32_t j = i + 1; j < i0 + 4; ++j) {
                float t = h[i * 128 + j];
                h[i * 128 + j] = h[j * 128 + i];
                h[j * 128 + i] = t;
            }
        }
        for (int32_t j0 = i0 + 4; j0 < 128; j0 += 4) {
            for (int32_t di = 0; di < 4; ++di) {
                int32_t r = i0 + di;
                for (int32_t dj = 0; dj < 4; ++dj) {
                    int32_t c = j0 + dj;
                    float t = h[r * 128 + c];
                    h[r * 128 + c] = h[c * 128 + r];
                    h[c * 128 + r] = t;
                }
            }
        }
    }
}

__aicore__ inline void transpose_k2v_128xbv(__ubuf__ float* src_kf, __ubuf__ float* dst_vf, int32_t bv) {
    // K-first [128, bv] -> V-first [bv, 128]
    for (int32_t k = 0; k < 128; k += 4) {
        __ubuf__ float* s0 = src_kf + k * bv;
        __ubuf__ float* s1 = src_kf + (k + 1) * bv;
        __ubuf__ float* s2 = src_kf + (k + 2) * bv;
        __ubuf__ float* s3 = src_kf + (k + 3) * bv;
        for (int32_t v = 0; v < bv; ++v) {
            __ubuf__ float* dv = dst_vf + v * 128 + k;
            dv[0] = s0[v];
            dv[1] = s1[v];
            dv[2] = s2[v];
            dv[3] = s3[v];
        }
    }
}

__aicore__ inline void transpose_v2k_bv_128(__ubuf__ float* src_vf, __ubuf__ float* dst_kf, int32_t bv) {
    // V-first [bv, 128] -> K-first [128, bv]
    for (int32_t k = 0; k < 128; k += 4) {
        __ubuf__ float* d0 = dst_kf + k * bv;
        __ubuf__ float* d1 = dst_kf + (k + 1) * bv;
        __ubuf__ float* d2 = dst_kf + (k + 2) * bv;
        __ubuf__ float* d3 = dst_kf + (k + 3) * bv;
        for (int32_t v = 0; v < bv; ++v) {
            __ubuf__ float* sv = src_vf + v * 128 + k;
            d0[v] = sv[0];
            d1[v] = sv[1];
            d2[v] = sv[2];
            d3[v] = sv[3];
        }
    }
}

extern "C" {
__aicore__ __attribute__((noinline))
void gdn2_recurrence_step_fma(
    __ubuf__ float* h_src,
    __ubuf__ float* h_dst,
    __ubuf__ float* w_e,
    __ubuf__ float* w_a,
    __ubuf__ float* w_k,
    __ubuf__ float* w_q,
    __ubuf__ float* w_z,
    __ubuf__ float* o_f32,
    int32_t bv,
    int32_t mode,
    int32_t cur_bt,
    int32_t of_stride
) {
    if (mode == 0) {
        for (int32_t bi = 0; bi < cur_bt; ++bi) {
            __ubuf__ float* hs = (bi == 0) ? h_src : h_dst;
            vf_gdn2_kfirst_fma(
                hs, h_dst,
                w_e + bi * 128, w_a + bi * 128, w_k + bi * 128,
                w_q + bi * 128, w_z + bi * 128, o_f32 + bi * of_stride
            );
        }
    } else if (mode == 1) {
        for (int32_t bi = 0; bi < cur_bt; ++bi) {
            __ubuf__ float* hs = (bi == 0) ? h_src : h_dst;
            vf_gdn2_vfirst_fma(
                hs, h_dst,
                w_e + bi * 128, w_a + bi * 128, w_k + bi * 128,
                w_q + bi * 128, w_z + bi * 128, o_f32 + bi * of_stride, bv
            );
        }
    } else if (mode == 2) {
        inplace_transpose_128x128(h_src);
    } else if (mode == 3) {
        transpose_k2v_128xbv(h_src, h_dst, bv);
    } else {
        transpose_v2k_bv_128(h_src, h_dst, bv);
    }
}
}
'''


@tla.extern(source=_EXTERN_GDN2_FMA_SRC, name="gdn2_recurrence_step_fma")
def gdn2_recurrence_step_fma(
    h_src: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    h_dst: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    w_e: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    w_a: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    w_k: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    w_q: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    w_z: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    o_f32: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    bv: tla.Int32,
    mode: tla.Int32,
    cur_bt: tla.Int32,
    of_stride: tla.Int32,
) -> None: ...


# ---------------------------------------------------------------------------
# Internal helpers for zero-copy 2D flat storage binding & device queries
# ---------------------------------------------------------------------------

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

@tla.kernel
def recurrent_gdn2_stage0_kernel(
    # 2D flat GM buffers (shape [1, span], RowMajor)
    q_gm: tla.Tensor,
    k_gm: tla.Tensor,
    v_gm: tla.Tensor,
    g_gm: tla.Tensor,
    b_gm: tla.Tensor,
    w_gm: tla.Tensor,
    h0_gm: tla.Tensor,
    ht_gm: tla.Tensor,
    o_gm: tla.Tensor,
    a_log_gm: tla.Tensor,
    dt_bias_gm: tla.Tensor,
    cu_seqlens_gm: tla.Tensor,
    state_idx_gm: tla.Tensor,
    accepted_gm: tla.Tensor,
    # Runtime scalar parameters (Int32 / Float32)
    N_rt: tla.Int32,
    T_rt: tla.Int32,
    # Strides for q, k, v, g, b, w (in elements; stride_d == 1 guaranteed)
    sq_b: tla.Int32, sq_t: tla.Int32, sq_h: tla.Int32,
    sk_b: tla.Int32, sk_t: tla.Int32, sk_h: tla.Int32,
    sv_b: tla.Int32, sv_t: tla.Int32, sv_h: tla.Int32,
    sg_b: tla.Int32, sg_t: tla.Int32, sg_h: tla.Int32,
    sb_b: tla.Int32, sb_t: tla.Int32, sb_h: tla.Int32,
    sw_b: tla.Int32, sw_t: tla.Int32, sw_h: tla.Int32,
    # Strides for initial_state, final_state, ssm_state_indices
    sh0_n: tla.Int32, sh0_h: tla.Int32,
    sht_n: tla.Int32, sht_h: tla.Int32,
    sidx_n: tla.Int32, sidx_t: tla.Int32,
    scale_rt: tla.Float32,
    lb_rt: tla.Float32,
    # Compile-time specialization switches (tla.Constexpr)
    HK: tla.Constexpr[int],
    HV: tla.Constexpr[int],
    BV: tla.Constexpr[int],
    STATE_V_FIRST: tla.Constexpr[int],
    USE_QK_L2NORM: tla.Constexpr[int],
    USE_GATE: tla.Constexpr[int],
    USE_LOWER_BOUND: tla.Constexpr[int],
    HAS_A_LOG: tla.Constexpr[int],
    HAS_DT_BIAS: tla.Constexpr[int],
    USE_BW_SIGMOID: tla.Constexpr[int],
    ALLOW_NEG_EIGVAL: tla.Constexpr[int],
    HAS_INITIAL_STATE: tla.Constexpr[int],
    STORE_FINAL_STATE: tla.Constexpr[int],
    USE_CU_SEQLENS: tla.Constexpr[int],
    USE_STATE_INDICES: tla.Constexpr[int],
    IS_2D_SIDX: tla.Constexpr[int],
    USE_ACCEPTED: tla.Constexpr[int],
    G_IS_BF16: tla.Constexpr[int],
    B_IS_BF16: tla.Constexpr[int],
    W_IS_BF16: tla.Constexpr[int],
    BIAS_IS_BF16: tla.Constexpr[int],
    STATE_IS_BF16: tla.Constexpr[int],
    CAN_2D_COPY: tla.Constexpr[int],
    USE_EXTERN_FMA: tla.Constexpr[int],
    USE_VFIRST_INPLACE_T: tla.Constexpr[int],
):
    K = 128
    V = 128
    NV = V // BV
    # Adaptive BT: 8 when BV < 128, 4 when BV == 128 (END.md §3.3: <= 226 KB, T=1/2/4 1-blk, T=8 4+4)
    BT = 8 if BV < 128 else 4
    LANE = 64
    NK = (K + LANE - 1) // LANE
    NV_LANES = (V + LANE - 1) // LANE
    STATE_BANKS = 3
    STATE_ELEMS = K * BV
    STATE_LANES = STATE_ELEMS // LANE
    # Run single-pass V-first hot loop when:
    # (1) external state is V-first, OR (2) BV < 128 (V-split), OR
    # (3) BV == 128 long-sequence FMA path with zero-UB in-place 128x128 transpose!
    INT_V_FIRST = 1 if (STATE_V_FIRST or BV < 128 or USE_VFIRST_INPLACE_T) else 0
    NEED_STATE_TRANSPOSE = 1 if ((not STATE_V_FIRST) and (BV < 128)) else 0
    NEED_INPLACE_TRANSPOSE = 1 if ((not STATE_V_FIRST) and (BV == 128) and USE_VFIRST_INPLACE_T) else 0
    PREFETCH_NEXT_TASK = (
        (not USE_CU_SEQLENS)
        and (not USE_STATE_INDICES)
        and HAS_INITIAL_STATE
        and (not STATE_IS_BF16)
        and (not NEED_STATE_TRANSPOSE)
        and (not NEED_INPLACE_TRANSPOSE)
        and (not BIAS_IS_BF16)
    )
    OF_STRIDE = 128 if BV == 128 else 64
    UB_ALIGN = 512
    GROUP = HV // HK

    core_id = tla.arch.block_idx()
    grid = tla.arch.block_num()
    total_tasks = N_rt * HV * NV

    # ---- 搂3.3 Static UB Layout (<= 229.0 KB <= 256.0 KB, 512 B aligned) ----
    ub_h = tla.allocate(STATE_BANKS * STATE_ELEMS, tla.Float32, tla.AddressSpace.ub, UB_ALIGN)
    # Optional K-first<->V-first task-boundary scratch when BV < 128 and external state is K-first
    # (max 32 KB when BV=64; total ub_h is only 96 KB when BV=64 -> 128 KB << 192 KB!)
    if tla.const_expr(NEED_STATE_TRANSPOSE):
        ub_htmp = tla.allocate(STATE_ELEMS, tla.Float32, tla.AddressSpace.ub, UB_ALIGN)
    else:
        ub_htmp = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, UB_ALIGN)

    ub_bias_f32 = tla.allocate(2 * K, tla.Float32, tla.AddressSpace.ub, UB_ALIGN)
    ub_alog = tla.allocate(2 * 64, tla.Float32, tla.AddressSpace.ub, UB_ALIGN)
    ub_idx = tla.allocate(64, tla.Int32, tla.AddressSpace.ub, UB_ALIGN)

    ub_q_in = tla.allocate(2 * BT * K, tla.BFloat16, tla.AddressSpace.ub, UB_ALIGN)
    ub_k_in = tla.allocate(2 * BT * K, tla.BFloat16, tla.AddressSpace.ub, UB_ALIGN)
    ub_v_in = tla.allocate(2 * BT * V, tla.BFloat16, tla.AddressSpace.ub, UB_ALIGN)
    if tla.const_expr(G_IS_BF16):
        ub_g_in = tla.allocate(2 * BT * K, tla.BFloat16, tla.AddressSpace.ub, UB_ALIGN)
    else:
        ub_g_in = tla.allocate(2 * BT * K, tla.Float32, tla.AddressSpace.ub, UB_ALIGN)
    if tla.const_expr(B_IS_BF16):
        ub_b_in = tla.allocate(2 * BT * K, tla.BFloat16, tla.AddressSpace.ub, UB_ALIGN)
    else:
        ub_b_in = tla.allocate(2 * BT * K, tla.Float32, tla.AddressSpace.ub, UB_ALIGN)
    if tla.const_expr(W_IS_BF16):
        ub_w_in = tla.allocate(2 * BT * V, tla.BFloat16, tla.AddressSpace.ub, UB_ALIGN)
    else:
        ub_w_in = tla.allocate(2 * BT * V, tla.Float32, tla.AddressSpace.ub, UB_ALIGN)

    ub_wq = tla.allocate(BT * K, tla.Float32, tla.AddressSpace.ub, UB_ALIGN)
    ub_wk = tla.allocate(BT * K, tla.Float32, tla.AddressSpace.ub, UB_ALIGN)
    ub_wa = tla.allocate(BT * K, tla.Float32, tla.AddressSpace.ub, UB_ALIGN)
    ub_we = tla.allocate(BT * K, tla.Float32, tla.AddressSpace.ub, UB_ALIGN)
    ub_wz = tla.allocate(BT * V, tla.Float32, tla.AddressSpace.ub, UB_ALIGN)
    ub_of = tla.allocate(BT * OF_STRIDE, tla.Float32, tla.AddressSpace.ub, UB_ALIGN)
    ub_o_out = tla.allocate(2 * BT * V, tla.BFloat16, tla.AddressSpace.ub, UB_ALIGN)

    # Tensor views
    t_h_all = tla.make_tensor(ub_h, tla.make_layout(tla.make_shape(STATE_BANKS * STATE_ELEMS), tla.make_stride(1)))
    t_h_banks_2d = tla.make_tensor(ub_h, tla.make_layout(tla.make_shape(STATE_BANKS, STATE_ELEMS), tla.make_stride(STATE_ELEMS, 1)))
    if tla.const_expr(NEED_STATE_TRANSPOSE):
        t_htmp_1d = tla.make_tensor(ub_htmp, tla.make_layout(tla.make_shape(STATE_ELEMS), tla.make_stride(1)))
        t_htmp_rows_2d = tla.make_tensor(ub_htmp, tla.make_layout(tla.make_shape(K, BV), tla.make_stride(BV, 1)))
    t_bias_f32_1d = tla.make_tensor(ub_bias_f32, tla.make_layout(tla.make_shape(2 * K), tla.make_stride(1)))
    t_bias_f32_2d = tla.make_tensor(ub_bias_f32, tla.make_layout(tla.make_shape(2, K), tla.make_stride(K, 1)))
    t_alog_1d = tla.make_tensor(ub_alog, tla.make_layout(tla.make_shape(2 * 64), tla.make_stride(1)))
    t_alog_2d = tla.make_tensor(ub_alog, tla.make_layout(tla.make_shape(2, 64), tla.make_stride(64, 1)))
    t_idx_1d = tla.make_tensor(ub_idx, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
    t_idx_2d_1 = tla.make_tensor(ub_idx, tla.make_layout(tla.make_shape(1, 1), tla.make_stride(1, 1)))
    t_idx_2d_2 = tla.make_tensor(ub_idx, tla.make_layout(tla.make_shape(1, 2), tla.make_stride(2, 1)))
    t_idx_2d_bt = tla.make_tensor(ub_idx, tla.make_layout(tla.make_shape(1, BT), tla.make_stride(BT, 1)))

    t_q_in_1d = tla.make_tensor(ub_q_in, tla.make_layout(tla.make_shape(2 * BT * K), tla.make_stride(1)))
    t_q_in_2d = tla.make_tensor(ub_q_in, tla.make_layout(tla.make_shape(2 * BT, K), tla.make_stride(K, 1)))
    t_k_in_1d = tla.make_tensor(ub_k_in, tla.make_layout(tla.make_shape(2 * BT * K), tla.make_stride(1)))
    t_k_in_2d = tla.make_tensor(ub_k_in, tla.make_layout(tla.make_shape(2 * BT, K), tla.make_stride(K, 1)))
    t_v_in_1d = tla.make_tensor(ub_v_in, tla.make_layout(tla.make_shape(2 * BT * V), tla.make_stride(1)))
    t_v_in_2d = tla.make_tensor(ub_v_in, tla.make_layout(tla.make_shape(2 * BT, V), tla.make_stride(V, 1)))
    t_g_in_1d = tla.make_tensor(ub_g_in, tla.make_layout(tla.make_shape(2 * BT * K), tla.make_stride(1)))
    t_g_in_2d = tla.make_tensor(ub_g_in, tla.make_layout(tla.make_shape(2 * BT, K), tla.make_stride(K, 1)))
    t_b_in_1d = tla.make_tensor(ub_b_in, tla.make_layout(tla.make_shape(2 * BT * K), tla.make_stride(1)))
    t_b_in_2d = tla.make_tensor(ub_b_in, tla.make_layout(tla.make_shape(2 * BT, K), tla.make_stride(K, 1)))
    t_w_in_1d = tla.make_tensor(ub_w_in, tla.make_layout(tla.make_shape(2 * BT * V), tla.make_stride(1)))
    t_w_in_2d = tla.make_tensor(ub_w_in, tla.make_layout(tla.make_shape(2 * BT, V), tla.make_stride(V, 1)))

    t_wq = tla.make_tensor(ub_wq, tla.make_layout(tla.make_shape(BT * K), tla.make_stride(1)))
    t_wk = tla.make_tensor(ub_wk, tla.make_layout(tla.make_shape(BT * K), tla.make_stride(1)))
    t_wa = tla.make_tensor(ub_wa, tla.make_layout(tla.make_shape(BT * K), tla.make_stride(1)))
    t_we = tla.make_tensor(ub_we, tla.make_layout(tla.make_shape(BT * K), tla.make_stride(1)))
    t_wz = tla.make_tensor(ub_wz, tla.make_layout(tla.make_shape(BT * V), tla.make_stride(1)))
    t_of = tla.make_tensor(ub_of, tla.make_layout(tla.make_shape(BT * OF_STRIDE), tla.make_stride(1)))
    t_o_out_1d = tla.make_tensor(ub_o_out, tla.make_layout(tla.make_shape(2 * BT * V), tla.make_stride(1)))
    t_o_out_2d = tla.make_tensor(ub_o_out, tla.make_layout(tla.make_shape(2 * BT, V), tla.make_stride(V, 1)))

    # ---- Hardware Pipeline Flags ----
    ev_st_mte3_mte2_0 = tla.flag("st_m3_m2_0", src_pipe=tla.arch.MTE3, dst_pipe=tla.arch.MTE2, id=0)
    ev_st_mte3_mte2_1 = tla.flag("st_m3_m2_1", src_pipe=tla.arch.MTE3, dst_pipe=tla.arch.MTE2, id=1)
    ev_st_mte3_mte2_2 = tla.flag("st_m3_m2_2", src_pipe=tla.arch.MTE3, dst_pipe=tla.arch.MTE2, id=2)
    ev_st_mte3_v_0 = tla.flag("st_m3_v_0", src_pipe=tla.arch.MTE3, dst_pipe=tla.arch.VECTOR, id=2)
    ev_st_mte3_v_1 = tla.flag("st_m3_v_1", src_pipe=tla.arch.MTE3, dst_pipe=tla.arch.VECTOR, id=3)
    ev_st_mte3_v_2 = tla.flag("st_m3_v_2", src_pipe=tla.arch.MTE3, dst_pipe=tla.arch.VECTOR, id=4)
    ev_st_mte2_v = tla.flag("st_m2_v", src_pipe=tla.arch.MTE2, dst_pipe=tla.arch.VECTOR, id=0)
    ev_st_mte2_v_0 = tla.flag("st_m2_v_0", src_pipe=tla.arch.MTE2, dst_pipe=tla.arch.VECTOR, id=3)
    ev_st_mte2_v_1 = tla.flag("st_m2_v_1", src_pipe=tla.arch.MTE2, dst_pipe=tla.arch.VECTOR, id=4)
    ev_st_mte2_v_2 = tla.flag("st_m2_v_2", src_pipe=tla.arch.MTE2, dst_pipe=tla.arch.VECTOR, id=5)
    ev_bias_v_mte2_0 = tla.flag("bias_v_m2_0", src_pipe=tla.arch.VECTOR, dst_pipe=tla.arch.MTE2, id=2)
    ev_bias_v_mte2_1 = tla.flag("bias_v_m2_1", src_pipe=tla.arch.VECTOR, dst_pipe=tla.arch.MTE2, id=3)
    ev_st_v_mte3 = tla.flag("st_v_m3", src_pipe=tla.arch.VECTOR, dst_pipe=tla.arch.MTE3, id=0)
    ev_in_mte2_v_0 = tla.flag("in_m2_v_0", src_pipe=tla.arch.MTE2, dst_pipe=tla.arch.VECTOR, id=1)
    ev_in_mte2_v_1 = tla.flag("in_m2_v_1", src_pipe=tla.arch.MTE2, dst_pipe=tla.arch.VECTOR, id=2)
    ev_in_v_mte2_0 = tla.flag("in_v_m2_0", src_pipe=tla.arch.VECTOR, dst_pipe=tla.arch.MTE2, id=0)
    ev_in_v_mte2_1 = tla.flag("in_v_m2_1", src_pipe=tla.arch.VECTOR, dst_pipe=tla.arch.MTE2, id=1)
    ev_out_v_mte3_0 = tla.flag("out_v_m3_0", src_pipe=tla.arch.VECTOR, dst_pipe=tla.arch.MTE3, id=1)
    ev_out_v_mte3_1 = tla.flag("out_v_m3_1", src_pipe=tla.arch.VECTOR, dst_pipe=tla.arch.MTE3, id=2)
    ev_out_mte3_v_0 = tla.flag("out_m3_v_0", src_pipe=tla.arch.MTE3, dst_pipe=tla.arch.VECTOR, id=0)
    ev_out_mte3_v_1 = tla.flag("out_m3_v_1", src_pipe=tla.arch.MTE3, dst_pipe=tla.arch.VECTOR, id=1)
    ev_idx_mte2_s = tla.flag("idx_m2_s", src_pipe=tla.arch.MTE2, dst_pipe=tla.arch.SCALAR, id=0)
    ev_v_s = tla.flag("v_s", src_pipe=tla.arch.VECTOR, dst_pipe=tla.arch.SCALAR, id=0)

    with tla.vector():
        tla.set_flag(ev_st_mte3_mte2_0)
        tla.set_flag(ev_st_mte3_mte2_1)
        tla.set_flag(ev_st_mte3_mte2_2)
        if tla.const_expr(IS_2D_SIDX):
            tla.set_flag(ev_st_mte3_v_0)
            tla.set_flag(ev_st_mte3_v_1)
            tla.set_flag(ev_st_mte3_v_2)
        tla.set_flag(ev_in_v_mte2_0)
        tla.set_flag(ev_in_v_mte2_1)
        tla.set_flag(ev_out_mte3_v_0)
        tla.set_flag(ev_out_mte3_v_1)
        if tla.const_expr(PREFETCH_NEXT_TASK):
            tla.set_flag(ev_bias_v_mte2_0)
            tla.set_flag(ev_bias_v_mte2_1)

        cur_bank = 0
        bias_slot = 0
        prev_seq_hk = -1

        # Contiguous [t_start, t_end) task partition per core (max imbalance <= 1 task,
        # keeps consecutive (seq, hk, g) GQA value-heads on the SAME core for q/k & L2Norm reuse!)
        base_cnt = total_tasks // grid
        rem_cnt = total_tasks % grid
        t_start = 0
        t_end = 0
        if core_id < rem_cnt:
            t_start = core_id * (base_cnt + 1)
            t_end = t_start + base_cnt + 1
        else:
            t_start = rem_cnt * (base_cnt + 1) + (core_id - rem_cnt) * base_cnt
            t_end = t_start + base_cnt

        # Cross-task 3-Bank Prologue: prefetch task0 = t_start initial_state + dt_bias + A_log into bank 0
        if tla.const_expr(PREFETCH_NEXT_TASK):
            if t_start < t_end:
                if T_rt > 0:
                    iv0 = t_start % NV
                    hv0 = (t_start // NV) % HV
                    seq0 = t_start // (NV * HV)
                    tla.wait_flag(ev_st_mte3_mte2_0)
                    tla.wait_flag(ev_bias_v_mte2_0)
                    h0_off_p = seq0 * sh0_n + hv0 * sh0_h
                    tla.copy(
                        tla.get_tile(t_h_banks_2d, tla.make_coord(0, 0), tla.make_shape(1, STATE_ELEMS)),
                        tla.get_tile(h0_gm, tla.make_coord(0, h0_off_p + iv0 * STATE_ELEMS), tla.make_shape(1, STATE_ELEMS)),
                    )
                    if tla.const_expr(USE_GATE and HAS_DT_BIAS):
                        tla.copy(
                            tla.get_tile(t_bias_f32_2d, tla.make_coord(0, 0), tla.make_shape(1, K)),
                            tla.get_tile(dt_bias_gm, tla.make_coord(0, hv0 * K), tla.make_shape(1, K)),
                        )
                    if tla.const_expr(USE_GATE and HAS_A_LOG):
                        tla.copy(
                            tla.get_tile(t_alog_2d, tla.make_coord(0, 0), tla.make_shape(1, 1)),
                            tla.get_tile(a_log_gm, tla.make_coord(0, hv0), tla.make_shape(1, 1)),
                        )
                    tla.set_flag(ev_st_mte2_v_0)

        for task in tla.range(t_start, t_end):
            iv = task % NV
            hv = (task // NV) % HV
            seq = task // (NV * HV)
            hk = hv // GROUP
            v_col_off = iv * BV

            # ---- Outer Step 1: Sequence bounds & empty-seq early exit ----
            bos = seq * T_rt
            eos = bos + T_rt
            if tla.const_expr(USE_CU_SEQLENS):
                tla.copy(t_idx_2d_2, tla.get_tile(cu_seqlens_gm, tla.make_coord(0, seq), tla.make_shape(1, 2)))
                tla.set_flag(ev_idx_mte2_s)
                tla.wait_flag(ev_idx_mte2_s)
                bos = t_idx_1d[0]
                eos = t_idx_1d[1]
            t_len = eos - bos

            if t_len > 0:
                h_bank_lane_base = cur_bank * STATE_LANES
                h_bank_elem_base = cur_bank * STATE_ELEMS
                slot_in = seq

                if tla.const_expr(PREFETCH_NEXT_TASK):
                    if cur_bank == 0:
                        tla.wait_flag(ev_st_mte2_v_0)
                    elif cur_bank == 1:
                        tla.wait_flag(ev_st_mte2_v_1)
                    else:
                        tla.wait_flag(ev_st_mte2_v_2)
                else:
                    if cur_bank == 0:
                        tla.wait_flag(ev_st_mte3_mte2_0)
                    elif cur_bank == 1:
                        tla.wait_flag(ev_st_mte3_mte2_1)
                    else:
                        tla.wait_flag(ev_st_mte3_mte2_2)

                    # ---- Outer Step 2: Resolve initial state slot ----
                    if tla.const_expr(USE_STATE_INDICES):
                        i_t_init = 0
                        if tla.const_expr(USE_ACCEPTED):
                            tla.copy(t_idx_2d_1, tla.get_tile(accepted_gm, tla.make_coord(0, seq), tla.make_shape(1, 1)))
                            tla.set_flag(ev_idx_mte2_s)
                            tla.wait_flag(ev_idx_mte2_s)
                            i_t_init = t_idx_1d[0] - 1
                        idx_in_off = seq * sidx_n + i_t_init * sidx_t
                        tla.copy(t_idx_2d_1, tla.get_tile(state_idx_gm, tla.make_coord(0, idx_in_off), tla.make_shape(1, 1)))
                        tla.set_flag(ev_idx_mte2_s)
                        tla.wait_flag(ev_idx_mte2_s)
                        slot_in = t_idx_1d[0]

                    # ---- Outer Step 3: Load initial state + head-level gate constants ----
                    if tla.const_expr(HAS_INITIAL_STATE):
                        h0_off = slot_in * sh0_n + hv * sh0_h
                        if tla.const_expr(STATE_IS_BF16):
                            tla.wait_flag(ev_in_v_mte2_0)
                            for hr in tla.range(K):
                                gm_r = h0_off + hr * V
                                tla.copy(
                                    tla.get_tile(t_q_in_2d, tla.make_coord(0, 0), tla.make_shape(1, V)),
                                    tla.get_tile(h0_gm, tla.make_coord(0, gm_r), tla.make_shape(1, V)),
                                )
                                tla.set_flag(ev_st_mte2_v)
                                tla.wait_flag(ev_st_mte2_v)
                                with tla.vec.func(mode="simd"):
                                    c0_h = tla.params.CastParams(tla.params.RegSlot.ZERO, tla.params.SatMode.NOSAT, tla.params.RoundMode.CAST_NONE)
                                    c1_h = tla.params.CastParams(tla.params.RegSlot.ONE, tla.params.SatMode.NOSAT, tla.params.RoundMode.CAST_NONE)
                                    bv_raw = tla.tile_view(t_q_in_1d, tla.make_shape(V), tla.make_coord(0)).load()
                                    hf0, hf1 = tla.interleave(bv_raw.to(tla.Float32, c0_h), bv_raw.to(tla.Float32, c1_h))
                                    tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(h_bank_lane_base + 2 * hr)).store(hf0)
                                    tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(h_bank_lane_base + 2 * hr + 1)).store(hf1)
                                tla.pipe_barrier(tla.pipes.ALL)
                            tla.set_flag(ev_in_v_mte2_0)
                        else:
                            if tla.const_expr(NEED_STATE_TRANSPOSE):
                                tla.copy(
                                    t_htmp_rows_2d,
                                    tla.make_tensor(
                                        h0_gm.ptr + h0_off + v_col_off,
                                        tla.make_layout(tla.make_shape(K, BV), tla.make_stride(V, 1)),
                                    ),
                                )
                            else:
                                tla.copy(
                                    tla.get_tile(t_h_banks_2d, tla.make_coord(cur_bank, 0), tla.make_shape(1, STATE_ELEMS)),
                                    tla.get_tile(h0_gm, tla.make_coord(0, h0_off + iv * STATE_ELEMS), tla.make_shape(1, STATE_ELEMS)),
                                )

                    if tla.const_expr(USE_GATE and HAS_DT_BIAS):
                        if tla.const_expr(BIAS_IS_BF16):
                            tla.wait_flag(ev_in_v_mte2_0)
                            tla.copy(
                                tla.get_tile(t_q_in_2d, tla.make_coord(0, 0), tla.make_shape(1, K)),
                                tla.get_tile(dt_bias_gm, tla.make_coord(0, hv * K), tla.make_shape(1, K)),
                            )
                        else:
                            tla.copy(
                                tla.get_tile(t_bias_f32_2d, tla.make_coord(bias_slot, 0), tla.make_shape(1, K)),
                                tla.get_tile(dt_bias_gm, tla.make_coord(0, hv * K), tla.make_shape(1, K)),
                            )
                    if tla.const_expr(USE_GATE and HAS_A_LOG):
                        tla.copy(
                            tla.get_tile(t_alog_2d, tla.make_coord(bias_slot, 0), tla.make_shape(1, 1)),
                            tla.get_tile(a_log_gm, tla.make_coord(0, hv), tla.make_shape(1, 1)),
                        )
                    tla.set_flag(ev_st_mte2_v)
                    tla.wait_flag(ev_st_mte2_v)

                    if tla.const_expr(HAS_INITIAL_STATE and NEED_STATE_TRANSPOSE):
                        tla.set_flag(ev_idx_mte2_s)
                        tla.wait_flag(ev_idx_mte2_s)
                        if tla.const_expr(USE_EXTERN_FMA):
                            gdn2_recurrence_step_fma(
                                ub_htmp, ub_h + h_bank_elem_base,
                                ub_we, ub_wa, ub_wk, ub_wq, ub_wz, ub_of,
                                tla.Int32(BV), tla.Int32(3), tla.Int32(1), tla.Int32(OF_STRIDE),
                            )
                        else:
                            for tv_i in tla.range(BV):
                                for tk_i in tla.range(K):
                                    t_h_all[h_bank_elem_base + tv_i * K + tk_i] = t_htmp_1d[tk_i * BV + tv_i]
                        tla.pipe_barrier(tla.pipes.ALL)
                    elif tla.const_expr(HAS_INITIAL_STATE and NEED_INPLACE_TRANSPOSE):
                        tla.set_flag(ev_idx_mte2_s)
                        tla.wait_flag(ev_idx_mte2_s)
                        gdn2_recurrence_step_fma(
                            ub_h + h_bank_elem_base, ub_h + h_bank_elem_base,
                            ub_we, ub_wa, ub_wk, ub_wq, ub_wz, ub_of,
                            tla.Int32(128), tla.Int32(2), tla.Int32(1), tla.Int32(OF_STRIDE),
                        )
                        tla.pipe_barrier(tla.pipes.ALL)

                    if tla.const_expr(IS_2D_SIDX):
                        if cur_bank == 0:
                            tla.set_flag(ev_st_mte3_mte2_0)
                        elif cur_bank == 1:
                            tla.set_flag(ev_st_mte3_mte2_1)
                        else:
                            tla.set_flag(ev_st_mte3_mte2_2)

                    if tla.const_expr(USE_GATE and HAS_DT_BIAS and BIAS_IS_BF16):
                        with tla.vec.func(mode="simd"):
                            c0_db = tla.params.CastParams(tla.params.RegSlot.ZERO, tla.params.SatMode.NOSAT, tla.params.RoundMode.CAST_NONE)
                            c1_db = tla.params.CastParams(tla.params.RegSlot.ONE, tla.params.SatMode.NOSAT, tla.params.RoundMode.CAST_NONE)
                            bb = tla.tile_view(t_q_in_1d, tla.make_shape(K), tla.make_coord(0)).load()
                            bf0, bf1 = tla.interleave(bb.to(tla.Float32, c0_db), bb.to(tla.Float32, c1_db))
                            tla.tile_view(t_bias_f32_1d, tla.make_shape(LANE), tla.make_coord(2 * bias_slot)).store(bf0)
                            tla.tile_view(t_bias_f32_1d, tla.make_shape(LANE), tla.make_coord(2 * bias_slot + 1)).store(bf1)
                        tla.set_flag(ev_in_v_mte2_0)

                    if tla.const_expr(not HAS_INITIAL_STATE):
                        with tla.vec.func(mode="simd"):
                            zero_init = tla.full(0.0, dtype=tla.Float32)
                            for zr in tla.range(STATE_LANES):
                                tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(h_bank_lane_base + zr)).store(zero_init)
                        tla.pipe_barrier(tla.pipes.ALL)

                # ---- Inner BT=4 block token loop (double-buffered 3-stage pipeline) ----
                num_blks = (t_len + BT - 1) // BT
                cur_seq_hk = seq * HK + hk
                reuse_qk = 0
                if tla.const_expr((not STATE_IS_BF16) and (not BIAS_IS_BF16)):
                    if num_blks == 1:
                        if cur_seq_hk == prev_seq_hk:
                            reuse_qk = 1

                # Fix A + Fix B: Prologue loads ONLY Block 0 (6x 2D strided DMAs; 4x when GQA reuses q/k!)
                cur_bt_0 = BT
                if t_len < BT:
                    cur_bt_0 = t_len
                tla.wait_flag(ev_in_v_mte2_0)
                if tla.const_expr(CAN_2D_COPY):
                    if cur_bt_0 == BT:
                        if tla.const_expr(USE_CU_SEQLENS):
                            q_off0 = bos * sq_t + hk * sq_h
                            k_off0 = bos * sk_t + hk * sk_h
                            v_off0 = bos * sv_t + hv * sv_h
                            g_off0 = bos * sg_t + hv * sg_h
                            b_off0 = bos * sb_t + hv * sb_h
                            w_off0 = bos * sw_t + hv * sw_h
                        else:
                            q_off0 = seq * sq_b + hk * sq_h
                            k_off0 = seq * sk_b + hk * sk_h
                            v_off0 = seq * sv_b + hv * sv_h
                            g_off0 = seq * sg_b + hv * sg_h
                            b_off0 = seq * sb_b + hv * sb_h
                            w_off0 = seq * sw_b + hv * sw_h
                        if reuse_qk == 0:
                            tla.copy(tla.get_tile(t_q_in_2d, tla.make_coord(0, 0), tla.make_shape(BT, K)),
                                     tla.make_tensor(q_gm.ptr + q_off0, tla.make_layout(tla.make_shape(BT, K), tla.make_stride(sq_t, 1))))
                            tla.copy(tla.get_tile(t_k_in_2d, tla.make_coord(0, 0), tla.make_shape(BT, K)),
                                     tla.make_tensor(k_gm.ptr + k_off0, tla.make_layout(tla.make_shape(BT, K), tla.make_stride(sk_t, 1))))
                        tla.copy(tla.get_tile(t_v_in_2d, tla.make_coord(0, 0), tla.make_shape(BT, V)),
                                 tla.make_tensor(v_gm.ptr + v_off0, tla.make_layout(tla.make_shape(BT, V), tla.make_stride(sv_t, 1))))
                        tla.copy(tla.get_tile(t_g_in_2d, tla.make_coord(0, 0), tla.make_shape(BT, K)),
                                 tla.make_tensor(g_gm.ptr + g_off0, tla.make_layout(tla.make_shape(BT, K), tla.make_stride(sg_t, 1))))
                        tla.copy(tla.get_tile(t_b_in_2d, tla.make_coord(0, 0), tla.make_shape(BT, K)),
                                 tla.make_tensor(b_gm.ptr + b_off0, tla.make_layout(tla.make_shape(BT, K), tla.make_stride(sb_t, 1))))
                        tla.copy(tla.get_tile(t_w_in_2d, tla.make_coord(0, 0), tla.make_shape(BT, V)),
                                 tla.make_tensor(w_gm.ptr + w_off0, tla.make_layout(tla.make_shape(BT, V), tla.make_stride(sw_t, 1))))
                    elif cur_bt_0 == 2:
                        if tla.const_expr(USE_CU_SEQLENS):
                            q_off0 = bos * sq_t + hk * sq_h
                            k_off0 = bos * sk_t + hk * sk_h
                            v_off0 = bos * sv_t + hv * sv_h
                            g_off0 = bos * sg_t + hv * sg_h
                            b_off0 = bos * sb_t + hv * sb_h
                            w_off0 = bos * sw_t + hv * sw_h
                        else:
                            q_off0 = seq * sq_b + hk * sq_h
                            k_off0 = seq * sk_b + hk * sk_h
                            v_off0 = seq * sv_b + hv * sv_h
                            g_off0 = seq * sg_b + hv * sg_h
                            b_off0 = seq * sb_b + hv * sb_h
                            w_off0 = seq * sw_b + hv * sw_h
                        if reuse_qk == 0:
                            tla.copy(tla.get_tile(t_q_in_2d, tla.make_coord(0, 0), tla.make_shape(2, K)),
                                     tla.make_tensor(q_gm.ptr + q_off0, tla.make_layout(tla.make_shape(2, K), tla.make_stride(sq_t, 1))))
                            tla.copy(tla.get_tile(t_k_in_2d, tla.make_coord(0, 0), tla.make_shape(2, K)),
                                     tla.make_tensor(k_gm.ptr + k_off0, tla.make_layout(tla.make_shape(2, K), tla.make_stride(sk_t, 1))))
                        tla.copy(tla.get_tile(t_v_in_2d, tla.make_coord(0, 0), tla.make_shape(2, V)),
                                 tla.make_tensor(v_gm.ptr + v_off0, tla.make_layout(tla.make_shape(2, V), tla.make_stride(sv_t, 1))))
                        tla.copy(tla.get_tile(t_g_in_2d, tla.make_coord(0, 0), tla.make_shape(2, K)),
                                 tla.make_tensor(g_gm.ptr + g_off0, tla.make_layout(tla.make_shape(2, K), tla.make_stride(sg_t, 1))))
                        tla.copy(tla.get_tile(t_b_in_2d, tla.make_coord(0, 0), tla.make_shape(2, K)),
                                 tla.make_tensor(b_gm.ptr + b_off0, tla.make_layout(tla.make_shape(2, K), tla.make_stride(sb_t, 1))))
                        tla.copy(tla.get_tile(t_w_in_2d, tla.make_coord(0, 0), tla.make_shape(2, V)),
                                 tla.make_tensor(w_gm.ptr + w_off0, tla.make_layout(tla.make_shape(2, V), tla.make_stride(sw_t, 1))))
                    else:
                        for bi0 in tla.range(cur_bt_0):
                            if tla.const_expr(USE_CU_SEQLENS):
                                t_pos0 = bos + bi0
                                q_off0 = t_pos0 * sq_t + hk * sq_h
                                k_off0 = t_pos0 * sk_t + hk * sk_h
                                v_off0 = t_pos0 * sv_t + hv * sv_h
                                g_off0 = t_pos0 * sg_t + hv * sg_h
                                b_off0 = t_pos0 * sb_t + hv * sb_h
                                w_off0 = t_pos0 * sw_t + hv * sw_h
                            else:
                                q_off0 = seq * sq_b + bi0 * sq_t + hk * sq_h
                                k_off0 = seq * sk_b + bi0 * sk_t + hk * sk_h
                                v_off0 = seq * sv_b + bi0 * sv_t + hv * sv_h
                                g_off0 = seq * sg_b + bi0 * sg_t + hv * sg_h
                                b_off0 = seq * sb_b + bi0 * sb_t + hv * sb_h
                                w_off0 = seq * sw_b + bi0 * sw_t + hv * sw_h
                            if reuse_qk == 0:
                                tla.copy(tla.get_tile(t_q_in_2d, tla.make_coord(bi0, 0), tla.make_shape(1, K)),
                                         tla.get_tile(q_gm, tla.make_coord(0, q_off0), tla.make_shape(1, K)))
                                tla.copy(tla.get_tile(t_k_in_2d, tla.make_coord(bi0, 0), tla.make_shape(1, K)),
                                         tla.get_tile(k_gm, tla.make_coord(0, k_off0), tla.make_shape(1, K)))
                            tla.copy(tla.get_tile(t_v_in_2d, tla.make_coord(bi0, 0), tla.make_shape(1, V)),
                                     tla.get_tile(v_gm, tla.make_coord(0, v_off0), tla.make_shape(1, V)))
                            tla.copy(tla.get_tile(t_g_in_2d, tla.make_coord(bi0, 0), tla.make_shape(1, K)),
                                     tla.get_tile(g_gm, tla.make_coord(0, g_off0), tla.make_shape(1, K)))
                            tla.copy(tla.get_tile(t_b_in_2d, tla.make_coord(bi0, 0), tla.make_shape(1, K)),
                                     tla.get_tile(b_gm, tla.make_coord(0, b_off0), tla.make_shape(1, K)))
                            tla.copy(tla.get_tile(t_w_in_2d, tla.make_coord(bi0, 0), tla.make_shape(1, V)),
                                     tla.get_tile(w_gm, tla.make_coord(0, w_off0), tla.make_shape(1, V)))
                else:
                    for bi0 in tla.range(cur_bt_0):
                        if tla.const_expr(USE_CU_SEQLENS):
                            t_pos0 = bos + bi0
                            q_off0 = t_pos0 * sq_t + hk * sq_h
                            k_off0 = t_pos0 * sk_t + hk * sk_h
                            v_off0 = t_pos0 * sv_t + hv * sv_h
                            g_off0 = t_pos0 * sg_t + hv * sg_h
                            b_off0 = t_pos0 * sb_t + hv * sb_h
                            w_off0 = t_pos0 * sw_t + hv * sw_h
                        else:
                            q_off0 = seq * sq_b + bi0 * sq_t + hk * sq_h
                            k_off0 = seq * sk_b + bi0 * sk_t + hk * sk_h
                            v_off0 = seq * sv_b + bi0 * sv_t + hv * sv_h
                            g_off0 = seq * sg_b + bi0 * sg_t + hv * sg_h
                            b_off0 = seq * sb_b + bi0 * sb_t + hv * sb_h
                            w_off0 = seq * sw_b + bi0 * sw_t + hv * sw_h
                        tla.copy(tla.get_tile(t_q_in_2d, tla.make_coord(bi0, 0), tla.make_shape(1, K)),
                                 tla.get_tile(q_gm, tla.make_coord(0, q_off0), tla.make_shape(1, K)))
                        tla.copy(tla.get_tile(t_k_in_2d, tla.make_coord(bi0, 0), tla.make_shape(1, K)),
                                 tla.get_tile(k_gm, tla.make_coord(0, k_off0), tla.make_shape(1, K)))
                        tla.copy(tla.get_tile(t_v_in_2d, tla.make_coord(bi0, 0), tla.make_shape(1, V)),
                                 tla.get_tile(v_gm, tla.make_coord(0, v_off0), tla.make_shape(1, V)))
                        tla.copy(tla.get_tile(t_g_in_2d, tla.make_coord(bi0, 0), tla.make_shape(1, K)),
                                 tla.get_tile(g_gm, tla.make_coord(0, g_off0), tla.make_shape(1, K)))
                        tla.copy(tla.get_tile(t_b_in_2d, tla.make_coord(bi0, 0), tla.make_shape(1, K)),
                                 tla.get_tile(b_gm, tla.make_coord(0, b_off0), tla.make_shape(1, K)))
                        tla.copy(tla.get_tile(t_w_in_2d, tla.make_coord(bi0, 0), tla.make_shape(1, V)),
                                 tla.get_tile(w_gm, tla.make_coord(0, w_off0), tla.make_shape(1, V)))
                tla.set_flag(ev_in_mte2_v_0)

                # Cross-task 3-Bank Early Prefetch: issued AFTER blk0 (2 KB) so blk0 starts VEC immediately,
                # while nxt_task's 64 KB initial_state streams into H_ub[nxt_bank] overlapped with VEC + MTE3!
                if tla.const_expr(PREFETCH_NEXT_TASK):
                    nxt_task = task + 1
                    if nxt_task < t_end:
                        nxt_bank_p = (cur_bank + 1) % STATE_BANKS
                        nxt_bs_p = 1 - bias_slot
                        iv_n = nxt_task % NV
                        hv_n = (nxt_task // NV) % HV
                        seq_n = nxt_task // (NV * HV)
                        if nxt_bank_p == 0:
                            tla.wait_flag(ev_st_mte3_mte2_0)
                        elif nxt_bank_p == 1:
                            tla.wait_flag(ev_st_mte3_mte2_1)
                        else:
                            tla.wait_flag(ev_st_mte3_mte2_2)
                        if nxt_bs_p == 0:
                            tla.wait_flag(ev_bias_v_mte2_0)
                        else:
                            tla.wait_flag(ev_bias_v_mte2_1)
                        h0_off_n = seq_n * sh0_n + hv_n * sh0_h
                        tla.copy(
                            tla.get_tile(t_h_banks_2d, tla.make_coord(nxt_bank_p, 0), tla.make_shape(1, STATE_ELEMS)),
                            tla.get_tile(h0_gm, tla.make_coord(0, h0_off_n + iv_n * STATE_ELEMS), tla.make_shape(1, STATE_ELEMS)),
                        )
                        if tla.const_expr(USE_GATE and HAS_DT_BIAS):
                            tla.copy(
                                tla.get_tile(t_bias_f32_2d, tla.make_coord(nxt_bs_p, 0), tla.make_shape(1, K)),
                                tla.get_tile(dt_bias_gm, tla.make_coord(0, hv_n * K), tla.make_shape(1, K)),
                            )
                        if tla.const_expr(USE_GATE and HAS_A_LOG):
                            tla.copy(
                                tla.get_tile(t_alog_2d, tla.make_coord(nxt_bs_p, 0), tla.make_shape(1, 1)),
                                tla.get_tile(a_log_gm, tla.make_coord(0, hv_n), tla.make_shape(1, 1)),
                            )
                        if nxt_bank_p == 0:
                            tla.set_flag(ev_st_mte2_v_0)
                        elif nxt_bank_p == 1:
                            tla.set_flag(ev_st_mte2_v_1)
                        else:
                            tla.set_flag(ev_st_mte2_v_2)

                for blk in tla.range(num_blks):
                    io_slot = blk % 2
                    io_row_base = io_slot * BT
                    s_start = blk * BT
                    rem = t_len - s_start
                    cur_bt = BT
                    if rem < BT:
                        cur_bt = rem

                    # Fix A: Start Block `blk` PIPE_V preprocessing IMMEDIATELY without stuffing Block `blk+1` first!
                    if io_slot == 0:
                        tla.wait_flag(ev_in_mte2_v_0)
                    else:
                        tla.wait_flag(ev_in_mte2_v_1)

                    # Block-level batch preprocessing (PIPE_V)
                    with tla.vec.func(mode="simd"):
                        m_all = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                        one_v = tla.full(1.0, dtype=tla.Float32)
                        zero_v = tla.full(0.0, dtype=tla.Float32)
                        c0 = tla.params.CastParams(tla.params.RegSlot.ZERO, tla.params.SatMode.NOSAT, tla.params.RoundMode.CAST_NONE)
                        c1 = tla.params.CastParams(tla.params.RegSlot.ONE, tla.params.SatMode.NOSAT, tla.params.RoundMode.CAST_NONE)

                        for bi2 in tla.range(cur_bt):
                            ub_r2 = io_row_base + bi2
                            v_raw = tla.tile_view(t_v_in_1d, tla.make_shape(V), tla.make_coord(ub_r2)).load()
                            v0, v1 = tla.interleave(v_raw.to(tla.Float32, c0), v_raw.to(tla.Float32, c1))

                            if tla.const_expr(G_IS_BF16):
                                g_raw = tla.tile_view(t_g_in_1d, tla.make_shape(K), tla.make_coord(ub_r2)).load()
                                g0, g1 = tla.interleave(g_raw.to(tla.Float32, c0), g_raw.to(tla.Float32, c1))
                            else:
                                g0 = tla.tile_view(t_g_in_1d, tla.make_shape(LANE), tla.make_coord(2 * ub_r2)).load()
                                g1 = tla.tile_view(t_g_in_1d, tla.make_shape(LANE), tla.make_coord(2 * ub_r2 + 1)).load()

                            if tla.const_expr(B_IS_BF16):
                                b_raw = tla.tile_view(t_b_in_1d, tla.make_shape(K), tla.make_coord(ub_r2)).load()
                                b0, b1 = tla.interleave(b_raw.to(tla.Float32, c0), b_raw.to(tla.Float32, c1))
                            else:
                                b0 = tla.tile_view(t_b_in_1d, tla.make_shape(LANE), tla.make_coord(2 * ub_r2)).load()
                                b1 = tla.tile_view(t_b_in_1d, tla.make_shape(LANE), tla.make_coord(2 * ub_r2 + 1)).load()

                            if tla.const_expr(W_IS_BF16):
                                w_raw = tla.tile_view(t_w_in_1d, tla.make_shape(V), tla.make_coord(ub_r2)).load()
                                w0, w1 = tla.interleave(w_raw.to(tla.Float32, c0), w_raw.to(tla.Float32, c1))
                            else:
                                w0 = tla.tile_view(t_w_in_1d, tla.make_shape(LANE), tla.make_coord(2 * ub_r2)).load()
                                w1 = tla.tile_view(t_w_in_1d, tla.make_shape(LANE), tla.make_coord(2 * ub_r2 + 1)).load()

                            k0 = zero_v
                            k1 = zero_v
                            if reuse_qk == 1:
                                k0 = tla.tile_view(t_wk, tla.make_shape(LANE), tla.make_coord(2 * bi2)).load()
                                k1 = tla.tile_view(t_wk, tla.make_shape(LANE), tla.make_coord(2 * bi2 + 1)).load()
                            else:
                                q_raw = tla.tile_view(t_q_in_1d, tla.make_shape(K), tla.make_coord(ub_r2)).load()
                                k_raw = tla.tile_view(t_k_in_1d, tla.make_shape(K), tla.make_coord(ub_r2)).load()
                                q0, q1 = tla.interleave(q_raw.to(tla.Float32, c0), q_raw.to(tla.Float32, c1))
                                k0, k1 = tla.interleave(k_raw.to(tla.Float32, c0), k_raw.to(tla.Float32, c1))
                                if tla.const_expr(USE_QK_L2NORM):
                                    q_sq = tla.add(tla.mul(q0, q0), tla.mul(q1, q1)).reduce(tla.ReductionOp.ADD, mask=m_all)
                                    q_inv = tla.div(one_v, tla.sqrt(tla.add(tla.full(q_sq, dtype=tla.Float32), tla.full(1e-6, dtype=tla.Float32))))
                                    q0 = tla.mul(q0, q_inv)
                                    q1 = tla.mul(q1, q_inv)
                                    k_sq = tla.add(tla.mul(k0, k0), tla.mul(k1, k1)).reduce(tla.ReductionOp.ADD, mask=m_all)
                                    k_inv = tla.div(one_v, tla.sqrt(tla.add(tla.full(k_sq, dtype=tla.Float32), tla.full(1e-6, dtype=tla.Float32))))
                                    k0 = tla.mul(k0, k_inv)
                                    k1 = tla.mul(k1, k_inv)
                                q0 = tla.mul(q0, scale_rt)
                                q1 = tla.mul(q1, scale_rt)
                                tla.tile_view(t_wq, tla.make_shape(LANE), tla.make_coord(2 * bi2)).store(q0)
                                tla.tile_view(t_wq, tla.make_shape(LANE), tla.make_coord(2 * bi2 + 1)).store(q1)
                                tla.tile_view(t_wk, tla.make_shape(LANE), tla.make_coord(2 * bi2)).store(k0)
                                tla.tile_view(t_wk, tla.make_shape(LANE), tla.make_coord(2 * bi2 + 1)).store(k1)

                            if tla.const_expr(USE_GATE):
                                if tla.const_expr(HAS_DT_BIAS):
                                    g0 = tla.add(g0, tla.tile_view(t_bias_f32_1d, tla.make_shape(LANE), tla.make_coord(2 * bias_slot)).load())
                                    g1 = tla.add(g1, tla.tile_view(t_bias_f32_1d, tla.make_shape(LANE), tla.make_coord(2 * bias_slot + 1)).load())
                                if tla.const_expr(HAS_A_LOG):
                                    a_v = tla.exp(tla.add(zero_v, t_alog_1d[bias_slot * 64]))
                                else:
                                    a_v = one_v
                                if tla.const_expr(USE_LOWER_BOUND):
                                    g0 = tla.mul(tla.div(one_v, tla.add(one_v, tla.exp(tla.neg(tla.mul(a_v, g0))))), lb_rt)
                                    g1 = tla.mul(tla.div(one_v, tla.add(one_v, tla.exp(tla.neg(tla.mul(a_v, g1))))), lb_rt)
                                else:
                                    sp0 = tla.add(tla.max(g0, zero_v), tla.log(tla.add(one_v, tla.exp(tla.neg(tla.abs(g0))))))
                                    sp1 = tla.add(tla.max(g1, zero_v), tla.log(tla.add(one_v, tla.exp(tla.neg(tla.abs(g1))))))
                                    g0 = tla.neg(tla.mul(a_v, sp0))
                                    g1 = tla.neg(tla.mul(a_v, sp1))
                            d0 = tla.exp(g0)
                            d1 = tla.exp(g1)

                            if tla.const_expr(USE_BW_SIGMOID):
                                b0 = tla.div(one_v, tla.add(one_v, tla.exp(tla.neg(b0))))
                                b1 = tla.div(one_v, tla.add(one_v, tla.exp(tla.neg(b1))))
                                if tla.const_expr(ALLOW_NEG_EIGVAL):
                                    two_v = tla.full(2.0, dtype=tla.Float32)
                                    b0 = tla.mul(b0, two_v)
                                    b1 = tla.mul(b1, two_v)
                                w0 = tla.div(one_v, tla.add(one_v, tla.exp(tla.neg(w0))))
                                w1 = tla.div(one_v, tla.add(one_v, tla.exp(tla.neg(w1))))

                            tla.tile_view(t_wa, tla.make_shape(LANE), tla.make_coord(2 * bi2)).store(d0)
                            tla.tile_view(t_wa, tla.make_shape(LANE), tla.make_coord(2 * bi2 + 1)).store(d1)
                            if tla.const_expr(INT_V_FIRST):
                                tla.tile_view(t_we, tla.make_shape(LANE), tla.make_coord(2 * bi2)).store(tla.mul(b0, k0))
                                tla.tile_view(t_we, tla.make_shape(LANE), tla.make_coord(2 * bi2 + 1)).store(tla.mul(b1, k1))
                            else:
                                tla.tile_view(t_we, tla.make_shape(LANE), tla.make_coord(2 * bi2)).store(tla.mul(d0, tla.mul(b0, k0)))
                                tla.tile_view(t_we, tla.make_shape(LANE), tla.make_coord(2 * bi2 + 1)).store(tla.mul(d1, tla.mul(b1, k1)))
                            tla.tile_view(t_wz, tla.make_shape(LANE), tla.make_coord(2 * bi2)).store(tla.mul(w0, v0))
                            tla.tile_view(t_wz, tla.make_shape(LANE), tla.make_coord(2 * bi2 + 1)).store(tla.mul(w1, v1))

                    # Immediately release input buffer slot for MTE2 prefetch
                    if io_slot == 0:
                        tla.set_flag(ev_in_v_mte2_0)
                    else:
                        tla.set_flag(ev_in_v_mte2_1)

                    # Fix A + Fix B: Issue async MTE2 prefetch for block (blk + 1) AFTER preprocessing,
                    # overlapped completely with the heavy per-token recurrence loop below!
                    if blk + 1 < num_blks:
                        nxt_slot = (blk + 1) % 2
                        nxt_row_base = nxt_slot * BT
                        s_nxt_start = (blk + 1) * BT
                        rem_nxt = t_len - s_nxt_start
                        nxt_bt = BT
                        if rem_nxt < BT:
                            nxt_bt = rem_nxt
                        if nxt_slot == 0:
                            tla.wait_flag(ev_in_v_mte2_0)
                        else:
                            tla.wait_flag(ev_in_v_mte2_1)
                        if tla.const_expr(CAN_2D_COPY):
                            if nxt_bt == BT:
                                if tla.const_expr(USE_CU_SEQLENS):
                                    t_pos_n = bos + s_nxt_start
                                    q_off_n = t_pos_n * sq_t + hk * sq_h
                                    k_off_n = t_pos_n * sk_t + hk * sk_h
                                    v_off_n = t_pos_n * sv_t + hv * sv_h
                                    g_off_n = t_pos_n * sg_t + hv * sg_h
                                    b_off_n = t_pos_n * sb_t + hv * sb_h
                                    w_off_n = t_pos_n * sw_t + hv * sw_h
                                else:
                                    q_off_n = seq * sq_b + s_nxt_start * sq_t + hk * sq_h
                                    k_off_n = seq * sk_b + s_nxt_start * sk_t + hk * sk_h
                                    v_off_n = seq * sv_b + s_nxt_start * sv_t + hv * sv_h
                                    g_off_n = seq * sg_b + s_nxt_start * sg_t + hv * sg_h
                                    b_off_n = seq * sb_b + s_nxt_start * sb_t + hv * sb_h
                                    w_off_n = seq * sw_b + s_nxt_start * sw_t + hv * sw_h
                                tla.copy(tla.get_tile(t_q_in_2d, tla.make_coord(nxt_row_base, 0), tla.make_shape(BT, K)),
                                         tla.make_tensor(q_gm.ptr + q_off_n, tla.make_layout(tla.make_shape(BT, K), tla.make_stride(sq_t, 1))))
                                tla.copy(tla.get_tile(t_k_in_2d, tla.make_coord(nxt_row_base, 0), tla.make_shape(BT, K)),
                                         tla.make_tensor(k_gm.ptr + k_off_n, tla.make_layout(tla.make_shape(BT, K), tla.make_stride(sk_t, 1))))
                                tla.copy(tla.get_tile(t_v_in_2d, tla.make_coord(nxt_row_base, 0), tla.make_shape(BT, V)),
                                         tla.make_tensor(v_gm.ptr + v_off_n, tla.make_layout(tla.make_shape(BT, V), tla.make_stride(sv_t, 1))))
                                tla.copy(tla.get_tile(t_g_in_2d, tla.make_coord(nxt_row_base, 0), tla.make_shape(BT, K)),
                                         tla.make_tensor(g_gm.ptr + g_off_n, tla.make_layout(tla.make_shape(BT, K), tla.make_stride(sg_t, 1))))
                                tla.copy(tla.get_tile(t_b_in_2d, tla.make_coord(nxt_row_base, 0), tla.make_shape(BT, K)),
                                         tla.make_tensor(b_gm.ptr + b_off_n, tla.make_layout(tla.make_shape(BT, K), tla.make_stride(sb_t, 1))))
                                tla.copy(tla.get_tile(t_w_in_2d, tla.make_coord(nxt_row_base, 0), tla.make_shape(BT, V)),
                                         tla.make_tensor(w_gm.ptr + w_off_n, tla.make_layout(tla.make_shape(BT, V), tla.make_stride(sw_t, 1))))
                            else:
                                for bi in tla.range(nxt_bt):
                                    s_step = s_nxt_start + bi
                                    if tla.const_expr(USE_CU_SEQLENS):
                                        t_pos = bos + s_step
                                        q_off = t_pos * sq_t + hk * sq_h
                                        k_off = t_pos * sk_t + hk * sk_h
                                        v_off = t_pos * sv_t + hv * sv_h
                                        g_off = t_pos * sg_t + hv * sg_h
                                        b_off = t_pos * sb_t + hv * sb_h
                                        w_off = t_pos * sw_t + hv * sw_h
                                    else:
                                        q_off = seq * sq_b + s_step * sq_t + hk * sq_h
                                        k_off = seq * sk_b + s_step * sk_t + hk * sk_h
                                        v_off = seq * sv_b + s_step * sv_t + hv * sv_h
                                        g_off = seq * sg_b + s_step * sg_t + hv * sg_h
                                        b_off = seq * sb_b + s_step * sb_t + hv * sb_h
                                        w_off = seq * sw_b + s_step * sw_t + hv * sw_h
                                    ub_r = nxt_row_base + bi
                                    tla.copy(tla.get_tile(t_q_in_2d, tla.make_coord(ub_r, 0), tla.make_shape(1, K)),
                                             tla.get_tile(q_gm, tla.make_coord(0, q_off), tla.make_shape(1, K)))
                                    tla.copy(tla.get_tile(t_k_in_2d, tla.make_coord(ub_r, 0), tla.make_shape(1, K)),
                                             tla.get_tile(k_gm, tla.make_coord(0, k_off), tla.make_shape(1, K)))
                                    tla.copy(tla.get_tile(t_v_in_2d, tla.make_coord(ub_r, 0), tla.make_shape(1, V)),
                                             tla.get_tile(v_gm, tla.make_coord(0, v_off), tla.make_shape(1, V)))
                                    tla.copy(tla.get_tile(t_g_in_2d, tla.make_coord(ub_r, 0), tla.make_shape(1, K)),
                                             tla.get_tile(g_gm, tla.make_coord(0, g_off), tla.make_shape(1, K)))
                                    tla.copy(tla.get_tile(t_b_in_2d, tla.make_coord(ub_r, 0), tla.make_shape(1, K)),
                                             tla.get_tile(b_gm, tla.make_coord(0, b_off), tla.make_shape(1, K)))
                                    tla.copy(tla.get_tile(t_w_in_2d, tla.make_coord(ub_r, 0), tla.make_shape(1, V)),
                                             tla.get_tile(w_gm, tla.make_coord(0, w_off), tla.make_shape(1, V)))
                        else:
                            for bi in tla.range(nxt_bt):
                                s_step = s_nxt_start + bi
                                if tla.const_expr(USE_CU_SEQLENS):
                                    t_pos = bos + s_step
                                    q_off = t_pos * sq_t + hk * sq_h
                                    k_off = t_pos * sk_t + hk * sk_h
                                    v_off = t_pos * sv_t + hv * sv_h
                                    g_off = t_pos * sg_t + hv * sg_h
                                    b_off = t_pos * sb_t + hv * sb_h
                                    w_off = t_pos * sw_t + hv * sw_h
                                else:
                                    q_off = seq * sq_b + s_step * sq_t + hk * sq_h
                                    k_off = seq * sk_b + s_step * sk_t + hk * sk_h
                                    v_off = seq * sv_b + s_step * sv_t + hv * sv_h
                                    g_off = seq * sg_b + s_step * sg_t + hv * sg_h
                                    b_off = seq * sb_b + s_step * sb_t + hv * sb_h
                                    w_off = seq * sw_b + s_step * sw_t + hv * sw_h
                                ub_r = nxt_row_base + bi
                                tla.copy(tla.get_tile(t_q_in_2d, tla.make_coord(ub_r, 0), tla.make_shape(1, K)),
                                         tla.get_tile(q_gm, tla.make_coord(0, q_off), tla.make_shape(1, K)))
                                tla.copy(tla.get_tile(t_k_in_2d, tla.make_coord(ub_r, 0), tla.make_shape(1, K)),
                                         tla.get_tile(k_gm, tla.make_coord(0, k_off), tla.make_shape(1, K)))
                                tla.copy(tla.get_tile(t_v_in_2d, tla.make_coord(ub_r, 0), tla.make_shape(1, V)),
                                         tla.get_tile(v_gm, tla.make_coord(0, v_off), tla.make_shape(1, V)))
                                tla.copy(tla.get_tile(t_g_in_2d, tla.make_coord(ub_r, 0), tla.make_shape(1, K)),
                                         tla.get_tile(g_gm, tla.make_coord(0, g_off), tla.make_shape(1, K)))
                                tla.copy(tla.get_tile(t_b_in_2d, tla.make_coord(ub_r, 0), tla.make_shape(1, K)),
                                         tla.get_tile(b_gm, tla.make_coord(0, b_off), tla.make_shape(1, K)))
                                tla.copy(tla.get_tile(t_w_in_2d, tla.make_coord(ub_r, 0), tla.make_shape(1, V)),
                                         tla.get_tile(w_gm, tla.make_coord(0, w_off), tla.make_shape(1, V)))
                        if nxt_slot == 0:
                            tla.set_flag(ev_in_mte2_v_0)
                        else:
                            tla.set_flag(ev_in_mte2_v_1)

                    if tla.const_expr(not USE_EXTERN_FMA):
                        tla.set_flag(ev_v_s)
                        tla.wait_flag(ev_v_s)

                    if io_slot == 0:
                        tla.wait_flag(ev_out_mte3_v_0)
                    else:
                        tla.wait_flag(ev_out_mte3_v_1)

                    # ---- Per-token / batched state recurrence ----
                    if tla.const_expr(USE_EXTERN_FMA and (not IS_2D_SIDX)):
                        # Single batched @tla.extern call for ALL cur_bt tokens (both V-first mode=1 and K-first mode=0!)
                        bank_elem_off = cur_bank * STATE_ELEMS
                        gdn2_recurrence_step_fma(
                            ub_h + bank_elem_off,
                            ub_h + bank_elem_off,
                            ub_we,
                            ub_wa,
                            ub_wk,
                            ub_wq,
                            ub_wz + (v_col_off if tla.const_expr(INT_V_FIRST) else 0),
                            ub_of,
                            tla.Int32(BV),
                            tla.Int32(1 if tla.const_expr(INT_V_FIRST) else 0),
                            cur_bt,
                            tla.Int32(OF_STRIDE),
                        )
                    else:
                        if tla.const_expr(IS_2D_SIDX and STORE_FINAL_STATE):
                            if sidx_t == 1:
                                if cur_bt == BT:
                                    tla.copy(
                                        t_idx_2d_bt,
                                        tla.get_tile(state_idx_gm, tla.make_coord(0, seq * sidx_n + s_start), tla.make_shape(1, BT)),
                                    )
                                    tla.set_flag(ev_idx_mte2_s)
                                    tla.wait_flag(ev_idx_mte2_s)
                        for bi3 in tla.range(cur_bt):
                            src_bank = cur_bank
                            if tla.const_expr(IS_2D_SIDX):
                                dst_bank = (cur_bank + 1) % STATE_BANKS
                                if dst_bank == 0:
                                    tla.wait_flag(ev_st_mte3_v_0)
                                    tla.wait_flag(ev_st_mte3_mte2_0)
                                elif dst_bank == 1:
                                    tla.wait_flag(ev_st_mte3_v_1)
                                    tla.wait_flag(ev_st_mte3_mte2_1)
                                else:
                                    tla.wait_flag(ev_st_mte3_v_2)
                                    tla.wait_flag(ev_st_mte3_mte2_2)
                            else:
                                dst_bank = cur_bank

                            src_lane_base = src_bank * STATE_LANES
                            dst_lane_base = dst_bank * STATE_LANES

                            if tla.const_expr(USE_EXTERN_FMA):
                                # Plan 1: Ascend 950 RegBase SIMD FMA (Axpy / MulAddDst) via @tla.extern
                                src_elem_off = src_bank * STATE_ELEMS
                                dst_elem_off = dst_bank * STATE_ELEMS
                                tok_k_off = bi3 * K
                                tok_z_off = bi3 * V + (v_col_off if tla.const_expr(INT_V_FIRST) else 0)
                                tok_o_off = bi3 * OF_STRIDE
                                gdn2_recurrence_step_fma(
                                    ub_h + src_elem_off,
                                    ub_h + dst_elem_off,
                                    ub_we + tok_k_off,
                                    ub_wa + tok_k_off,
                                    ub_wk + tok_k_off,
                                    ub_wq + tok_k_off,
                                    ub_wz + tok_z_off,
                                    ub_of + tok_o_off,
                                    tla.Int32(BV),
                                    tla.Int32(1 if tla.const_expr(INT_V_FIRST) else 0),
                                    tla.Int32(1),
                                    tla.Int32(OF_STRIDE),
                                )
                            elif tla.const_expr(INT_V_FIRST):
                                # V-first 4-row interleaved unroll, parameterized by NK = ceil(K / 64)
                                # Static tla.range_constexpr unroll for BV <= 64 eliminates dynamic loop ScalarBound overhead!
                                with tla.vec.func(mode="simd"):
                                    m_all_v = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                                    zero_vv = tla.full(0.0, dtype=tla.Float32)
                                    z_base = bi3 * V + v_col_off
                                    of_base = bi3 * OF_STRIDE
                                    if tla.const_expr(NK == 2):
                                        # Compile-time specialized K=128 (NK=2) add-fold path
                                        d0_v = tla.tile_view(t_wa, tla.make_shape(LANE), tla.make_coord(NK * bi3)).load()
                                        d1_v = tla.tile_view(t_wa, tla.make_shape(LANE), tla.make_coord(NK * bi3 + 1)).load()
                                        e0_v = tla.tile_view(t_we, tla.make_shape(LANE), tla.make_coord(NK * bi3)).load()
                                        e1_v = tla.tile_view(t_we, tla.make_shape(LANE), tla.make_coord(NK * bi3 + 1)).load()
                                        k0_v = tla.tile_view(t_wk, tla.make_shape(LANE), tla.make_coord(NK * bi3)).load()
                                        k1_v = tla.tile_view(t_wk, tla.make_shape(LANE), tla.make_coord(NK * bi3 + 1)).load()
                                        q0_v = tla.tile_view(t_wq, tla.make_shape(LANE), tla.make_coord(NK * bi3)).load()
                                        q1_v = tla.tile_view(t_wq, tla.make_shape(LANE), tla.make_coord(NK * bi3 + 1)).load()
                                        for j_d in tla.range(0, BV, 4):
                                            sb = src_lane_base + NK * j_d
                                            db = dst_lane_base + NK * j_d
                                            s0a = tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(sb)).load(), d0_v)
                                            s1a = tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(sb + 1)).load(), d1_v)
                                            s0b = tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(sb + 2)).load(), d0_v)
                                            s1b = tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(sb + 3)).load(), d1_v)
                                            s0c = tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(sb + 4)).load(), d0_v)
                                            s1c = tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(sb + 5)).load(), d1_v)
                                            s0d = tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(sb + 6)).load(), d0_v)
                                            s1d = tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(sb + 7)).load(), d1_v)

                                            ea = tla.add(tla.mul(s0a, e0_v), tla.mul(s1a, e1_v)).reduce(tla.ReductionOp.ADD, mask=m_all_v)
                                            eb = tla.add(tla.mul(s0b, e0_v), tla.mul(s1b, e1_v)).reduce(tla.ReductionOp.ADD, mask=m_all_v)
                                            ec = tla.add(tla.mul(s0c, e0_v), tla.mul(s1c, e1_v)).reduce(tla.ReductionOp.ADD, mask=m_all_v)
                                            ed = tla.add(tla.mul(s0d, e0_v), tla.mul(s1d, e1_v)).reduce(tla.ReductionOp.ADD, mask=m_all_v)

                                            za = t_wz[z_base + j_d]
                                            zb = t_wz[z_base + j_d + 1]
                                            zc = t_wz[z_base + j_d + 2]
                                            zd = t_wz[z_base + j_d + 3]

                                            dva = tla.sub(tla.add(zero_vv, za), tla.full(ea, dtype=tla.Float32))
                                            dvb = tla.sub(tla.add(zero_vv, zb), tla.full(eb, dtype=tla.Float32))
                                            dvc = tla.sub(tla.add(zero_vv, zc), tla.full(ec, dtype=tla.Float32))
                                            dvd = tla.sub(tla.add(zero_vv, zd), tla.full(ed, dtype=tla.Float32))

                                            s0a = tla.add(s0a, tla.mul(k0_v, dva))
                                            s1a = tla.add(s1a, tla.mul(k1_v, dva))
                                            s0b = tla.add(s0b, tla.mul(k0_v, dvb))
                                            s1b = tla.add(s1b, tla.mul(k1_v, dvb))
                                            s0c = tla.add(s0c, tla.mul(k0_v, dvc))
                                            s1c = tla.add(s1c, tla.mul(k1_v, dvc))
                                            s0d = tla.add(s0d, tla.mul(k0_v, dvd))
                                            s1d = tla.add(s1d, tla.mul(k1_v, dvd))

                                            tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(db)).store(s0a)
                                            tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(db + 1)).store(s1a)
                                            tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(db + 2)).store(s0b)
                                            tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(db + 3)).store(s1b)
                                            tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(db + 4)).store(s0c)
                                            tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(db + 5)).store(s1c)
                                            tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(db + 6)).store(s0d)
                                            tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(db + 7)).store(s1d)

                                            oa = tla.add(tla.mul(s0a, q0_v), tla.mul(s1a, q1_v)).reduce(tla.ReductionOp.ADD, mask=m_all_v)
                                            ob = tla.add(tla.mul(s0b, q0_v), tla.mul(s1b, q1_v)).reduce(tla.ReductionOp.ADD, mask=m_all_v)
                                            oc = tla.add(tla.mul(s0c, q0_v), tla.mul(s1c, q1_v)).reduce(tla.ReductionOp.ADD, mask=m_all_v)
                                            od = tla.add(tla.mul(s0d, q0_v), tla.mul(s1d, q1_v)).reduce(tla.ReductionOp.ADD, mask=m_all_v)

                                            tla.tile_view(t_of, tla.make_shape(1), tla.make_coord(of_base + j_d)).store(oa, params=UnalignStoreParams())
                                            tla.tile_view(t_of, tla.make_shape(1), tla.make_coord(of_base + j_d + 1)).store(ob, params=UnalignStoreParams())
                                            tla.tile_view(t_of, tla.make_shape(1), tla.make_coord(of_base + j_d + 2)).store(oc, params=UnalignStoreParams())
                                            tla.tile_view(t_of, tla.make_shape(1), tla.make_coord(of_base + j_d + 3)).store(od, params=UnalignStoreParams())
                                    else:
                                        # General NK = ceil(K / 64) fallback path (arbitrary K)
                                        for j_g in tla.range(0, BV):
                                            sb_g = src_lane_base + NK * j_g
                                            db_g = dst_lane_base + NK * j_g
                                            acc_e = zero_vv
                                            for c_g1 in tla.range_constexpr(NK):
                                                dc = tla.tile_view(t_wa, tla.make_shape(LANE), tla.make_coord(NK * bi3 + c_g1)).load()
                                                ec = tla.tile_view(t_we, tla.make_shape(LANE), tla.make_coord(NK * bi3 + c_g1)).load()
                                                sc = tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(sb_g + c_g1)).load(), dc)
                                                acc_e = tla.add(acc_e, tla.mul(sc, ec))
                                            eg = acc_e.reduce(tla.ReductionOp.ADD, mask=m_all_v)
                                            dvg = tla.sub(tla.add(zero_vv, t_wz[z_base + j_g]), tla.full(eg, dtype=tla.Float32))
                                            acc_o = zero_vv
                                            for c_g2 in tla.range_constexpr(NK):
                                                dc2 = tla.tile_view(t_wa, tla.make_shape(LANE), tla.make_coord(NK * bi3 + c_g2)).load()
                                                kc2 = tla.tile_view(t_wk, tla.make_shape(LANE), tla.make_coord(NK * bi3 + c_g2)).load()
                                                qc2 = tla.tile_view(t_wq, tla.make_shape(LANE), tla.make_coord(NK * bi3 + c_g2)).load()
                                                sc2 = tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(sb_g + c_g2)).load(), dc2)
                                                sc2 = tla.add(sc2, tla.mul(kc2, dvg))
                                                tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(db_g + c_g2)).store(sc2)
                                                acc_o = tla.add(acc_o, tla.mul(sc2, qc2))
                                            og = acc_o.reduce(tla.ReductionOp.ADD, mask=m_all_v)
                                            tla.tile_view(t_of, tla.make_shape(1), tla.make_coord(of_base + j_g)).store(og, params=UnalignStoreParams())
                            else:
                                # K-first 4-row unrolled with dual independent accumulators (BV == 128)
                                with tla.vec.func(mode="simd"):
                                    cr0_k = tla.params.CastParams(tla.params.RegSlot.ZERO, tla.params.SatMode.NOSAT, tla.params.RoundMode.CAST_RINT)
                                    cr1_k = tla.params.CastParams(tla.params.RegSlot.ONE, tla.params.SatMode.NOSAT, tla.params.RoundMode.CAST_RINT)
                                    zero_k = tla.full(0.0, dtype=tla.Float32)
                                    tok_k_base = bi3 * K
                                    r0a = zero_k
                                    r1a = zero_k
                                    r0b = zero_k
                                    r1b = zero_k
                                    for ki in tla.range(0, K, 4):
                                        ek0 = t_we[tok_k_base + ki]
                                        ek1 = t_we[tok_k_base + ki + 1]
                                        ek2 = t_we[tok_k_base + ki + 2]
                                        ek3 = t_we[tok_k_base + ki + 3]
                                        rb = src_lane_base + 2 * ki
                                        h0_0 = tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rb)).load()
                                        h1_0 = tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rb + 1)).load()
                                        h0_1 = tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rb + 2)).load()
                                        h1_1 = tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rb + 3)).load()
                                        h0_2 = tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rb + 4)).load()
                                        h1_2 = tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rb + 5)).load()
                                        h0_3 = tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rb + 6)).load()
                                        h1_3 = tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rb + 7)).load()
                                        r0a = tla.add(r0a, tla.add(tla.mul(h0_0, ek0), tla.mul(h0_1, ek1)))
                                        r1a = tla.add(r1a, tla.add(tla.mul(h1_0, ek0), tla.mul(h1_1, ek1)))
                                        r0b = tla.add(r0b, tla.add(tla.mul(h0_2, ek2), tla.mul(h0_3, ek3)))
                                        r1b = tla.add(r1b, tla.add(tla.mul(h1_2, ek2), tla.mul(h1_3, ek3)))
                                    r0 = tla.add(r0a, r0b)
                                    r1 = tla.add(r1a, r1b)
                                    z0_r = tla.tile_view(t_wz, tla.make_shape(LANE), tla.make_coord(2 * bi3)).load()
                                    z1_r = tla.tile_view(t_wz, tla.make_shape(LANE), tla.make_coord(2 * bi3 + 1)).load()
                                    dv0 = tla.sub(z0_r, r0)
                                    dv1 = tla.sub(z1_r, r1)
                                    o0a = zero_k
                                    o1a = zero_k
                                    o0b = zero_k
                                    o1b = zero_k
                                    for ki2 in tla.range(0, K, 4):
                                        ak0 = t_wa[tok_k_base + ki2]
                                        kk0 = t_wk[tok_k_base + ki2]
                                        qk0 = t_wq[tok_k_base + ki2]
                                        ak1 = t_wa[tok_k_base + ki2 + 1]
                                        kk1 = t_wk[tok_k_base + ki2 + 1]
                                        qk1 = t_wq[tok_k_base + ki2 + 1]
                                        ak2 = t_wa[tok_k_base + ki2 + 2]
                                        kk2 = t_wk[tok_k_base + ki2 + 2]
                                        qk2 = t_wq[tok_k_base + ki2 + 2]
                                        ak3 = t_wa[tok_k_base + ki2 + 3]
                                        kk3 = t_wk[tok_k_base + ki2 + 3]
                                        qk3 = t_wq[tok_k_base + ki2 + 3]
                                        rbs = src_lane_base + 2 * ki2
                                        rbd = dst_lane_base + 2 * ki2
                                        uh0_0 = tla.add(tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbs)).load(), ak0), tla.mul(dv0, kk0))
                                        uh1_0 = tla.add(tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbs + 1)).load(), ak0), tla.mul(dv1, kk0))
                                        uh0_1 = tla.add(tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbs + 2)).load(), ak1), tla.mul(dv0, kk1))
                                        uh1_1 = tla.add(tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbs + 3)).load(), ak1), tla.mul(dv1, kk1))
                                        uh0_2 = tla.add(tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbs + 4)).load(), ak2), tla.mul(dv0, kk2))
                                        uh1_2 = tla.add(tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbs + 5)).load(), ak2), tla.mul(dv1, kk2))
                                        uh0_3 = tla.add(tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbs + 6)).load(), ak3), tla.mul(dv0, kk3))
                                        uh1_3 = tla.add(tla.mul(tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbs + 7)).load(), ak3), tla.mul(dv1, kk3))
                                        tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbd)).store(uh0_0)
                                        tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbd + 1)).store(uh1_0)
                                        tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbd + 2)).store(uh0_1)
                                        tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbd + 3)).store(uh1_1)
                                        tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbd + 4)).store(uh0_2)
                                        tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbd + 5)).store(uh1_2)
                                        tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbd + 6)).store(uh0_3)
                                        tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(rbd + 7)).store(uh1_3)
                                        o0a = tla.add(o0a, tla.add(tla.mul(uh0_0, qk0), tla.mul(uh0_1, qk1)))
                                        o1a = tla.add(o1a, tla.add(tla.mul(uh1_0, qk0), tla.mul(uh1_1, qk1)))
                                        o0b = tla.add(o0b, tla.add(tla.mul(uh0_2, qk2), tla.mul(uh0_3, qk3)))
                                        o1b = tla.add(o1b, tla.add(tla.mul(uh1_2, qk2), tla.mul(uh1_3, qk3)))
                                    o0 = tla.add(o0a, o0b)
                                    o1 = tla.add(o1a, o1b)
                                    fe_k, fo_k = tla.deinterleave(o0, o1)
                                    ob_k = tla.bitwise_or(
                                        fe_k.to(tla.BFloat16, cr0_k).bitcast(tla.UInt16),
                                        fo_k.to(tla.BFloat16, cr1_k).bitcast(tla.UInt16),
                                    ).bitcast(tla.BFloat16)
                                    tla.tile_view(t_o_out_1d, tla.make_shape(V), tla.make_coord(io_row_base + bi3)).store(ob_k)

                            # 2D MTP per-step async 3-Bank writeback (BV == 128)
                            if tla.const_expr(IS_2D_SIDX):
                                if tla.const_expr(STORE_FINAL_STATE):
                                    s_cur = s_start + bi3
                                    slot_out = 0
                                    if sidx_t == 1:
                                        if cur_bt == BT:
                                            slot_out = t_idx_1d[bi3]
                                        else:
                                            idx_out_off = seq * sidx_n + s_cur * sidx_t
                                            tla.copy(t_idx_2d_1, tla.get_tile(state_idx_gm, tla.make_coord(0, idx_out_off), tla.make_shape(1, 1)))
                                            tla.set_flag(ev_idx_mte2_s)
                                            tla.wait_flag(ev_idx_mte2_s)
                                            slot_out = t_idx_1d[0]
                                    else:
                                        idx_out_off = seq * sidx_n + s_cur * sidx_t
                                        tla.copy(t_idx_2d_1, tla.get_tile(state_idx_gm, tla.make_coord(0, idx_out_off), tla.make_shape(1, 1)))
                                        tla.set_flag(ev_idx_mte2_s)
                                        tla.wait_flag(ev_idx_mte2_s)
                                        slot_out = t_idx_1d[0]
                                    ht_off = slot_out * sht_n + hv * sht_h
                                    if tla.const_expr(STATE_IS_BF16):
                                        for hr2 in tla.range(K):
                                            with tla.vec.func(mode="simd"):
                                                cr0_2 = tla.params.CastParams(tla.params.RegSlot.ZERO, tla.params.SatMode.NOSAT, tla.params.RoundMode.CAST_RINT)
                                                cr1_2 = tla.params.CastParams(tla.params.RegSlot.ONE, tla.params.SatMode.NOSAT, tla.params.RoundMode.CAST_RINT)
                                                sf0_2 = tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(dst_lane_base + 2 * hr2)).load()
                                                sf1_2 = tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(dst_lane_base + 2 * hr2 + 1)).load()
                                                sfe_2, sfo_2 = tla.deinterleave(sf0_2, sf1_2)
                                                sb_2 = tla.bitwise_or(
                                                    sfe_2.to(tla.BFloat16, cr0_2).bitcast(tla.UInt16),
                                                    sfo_2.to(tla.BFloat16, cr1_2).bitcast(tla.UInt16),
                                                ).bitcast(tla.BFloat16)
                                                tla.tile_view(t_q_in_1d, tla.make_shape(V), tla.make_coord(io_row_base)).store(sb_2)
                                            tla.pipe_barrier(tla.pipes.ALL)
                                            tla.copy(
                                                tla.get_tile(ht_gm, tla.make_coord(0, ht_off + hr2 * V), tla.make_shape(1, V)),
                                                tla.get_tile(t_q_in_2d, tla.make_coord(io_row_base, 0), tla.make_shape(1, V)),
                                            )
                                            tla.pipe_barrier(tla.pipes.ALL)
                                    else:
                                        tla.set_flag(ev_st_v_mte3)
                                        tla.wait_flag(ev_st_v_mte3)
                                        tla.copy(
                                            tla.get_tile(ht_gm, tla.make_coord(0, ht_off), tla.make_shape(1, STATE_ELEMS)),
                                            tla.get_tile(t_h_banks_2d, tla.make_coord(dst_bank, 0), tla.make_shape(1, STATE_ELEMS)),
                                        )
                                if dst_bank == 0:
                                    tla.set_flag(ev_st_mte3_v_0)
                                    tla.set_flag(ev_st_mte3_mte2_0)
                                elif dst_bank == 1:
                                    tla.set_flag(ev_st_mte3_v_1)
                                    tla.set_flag(ev_st_mte3_mte2_1)
                                else:
                                    tla.set_flag(ev_st_mte3_v_2)
                                    tla.set_flag(ev_st_mte3_mte2_2)
                                cur_bank = dst_bank

                    # Batched BT FP32->BF16 cast (V-first or extern FMA path)
                    if tla.const_expr(INT_V_FIRST or USE_EXTERN_FMA):
                        if tla.const_expr(not USE_EXTERN_FMA):
                            tla.set_flag(ev_v_s)
                            tla.wait_flag(ev_v_s)
                        with tla.vec.func(mode="simd"):
                            cr0_v = tla.params.CastParams(tla.params.RegSlot.ZERO, tla.params.SatMode.NOSAT, tla.params.RoundMode.CAST_RINT)
                            cr1_v = tla.params.CastParams(tla.params.RegSlot.ONE, tla.params.SatMode.NOSAT, tla.params.RoundMode.CAST_RINT)
                            zero_v2 = tla.full(0.0, dtype=tla.Float32)
                            for bi_c in tla.range(cur_bt):
                                if tla.const_expr(BV == 128):
                                    of0 = tla.tile_view(t_of, tla.make_shape(LANE), tla.make_coord(2 * bi_c)).load()
                                    of1 = tla.tile_view(t_of, tla.make_shape(LANE), tla.make_coord(2 * bi_c + 1)).load()
                                    fe_v, fo_v = tla.deinterleave(of0, of1)
                                else:
                                    of0 = tla.tile_view(t_of, tla.make_shape(LANE), tla.make_coord(bi_c)).load()
                                    fe_v, fo_v = tla.deinterleave(of0, zero_v2)
                                ob_v = tla.bitwise_or(
                                    fe_v.to(tla.BFloat16, cr0_v).bitcast(tla.UInt16),
                                    fo_v.to(tla.BFloat16, cr1_v).bitcast(tla.UInt16),
                                ).bitcast(tla.BFloat16)
                                tla.tile_view(t_o_out_1d, tla.make_shape(V), tla.make_coord(io_row_base + bi_c)).store(ob_v)

                    # Async MTE3 Store: write cur_bt BF16 outputs (BV elements = 32B/64B/128B/256B aligned!)
                    if io_slot == 0:
                        tla.set_flag(ev_out_v_mte3_0)
                        tla.wait_flag(ev_out_v_mte3_0)
                    else:
                        tla.set_flag(ev_out_v_mte3_1)
                        tla.wait_flag(ev_out_v_mte3_1)
                    for bi4 in tla.range(cur_bt):
                        s_out = s_start + bi4
                        o_off = ((bos + s_out) * HV + hv) * V + v_col_off
                        tla.copy(
                            tla.get_tile(o_gm, tla.make_coord(0, o_off), tla.make_shape(1, BV)),
                            tla.get_tile(t_o_out_2d, tla.make_coord(io_row_base + bi4, 0), tla.make_shape(1, BV)),
                        )
                    if io_slot == 0:
                        tla.set_flag(ev_out_mte3_v_0)
                    else:
                        tla.set_flag(ev_out_mte3_v_1)

                # ---- Outer Step 4: Regular / 1D final state async store (1x per task) ----
                if num_blks == 1:
                    prev_seq_hk = cur_seq_hk
                else:
                    prev_seq_hk = -1
                if tla.const_expr(PREFETCH_NEXT_TASK):
                    if bias_slot == 0:
                        tla.set_flag(ev_bias_v_mte2_0)
                    else:
                        tla.set_flag(ev_bias_v_mte2_1)
                if tla.const_expr(not IS_2D_SIDX):
                    if tla.const_expr(STORE_FINAL_STATE):
                        ht_off_end = slot_in * sht_n + hv * sht_h
                        if tla.const_expr(NEED_INPLACE_TRANSPOSE):
                            # Zero-extra-UB 128x128 in-place transpose (V-first -> K-first) once at task end
                            tla.set_flag(ev_v_s)
                            tla.wait_flag(ev_v_s)
                            gdn2_recurrence_step_fma(
                                ub_h + h_bank_elem_base, ub_h + h_bank_elem_base,
                                ub_we, ub_wa, ub_wk, ub_wq, ub_wz, ub_of,
                                tla.Int32(128), tla.Int32(2), tla.Int32(1), tla.Int32(OF_STRIDE),
                            )
                            tla.pipe_barrier(tla.pipes.ALL)
                        if tla.const_expr(STATE_IS_BF16):
                            tla.wait_flag(ev_in_v_mte2_0)
                            for hr3 in tla.range(K):
                                with tla.vec.func(mode="simd"):
                                    cr0_3 = tla.params.CastParams(tla.params.RegSlot.ZERO, tla.params.SatMode.NOSAT, tla.params.RoundMode.CAST_RINT)
                                    cr1_3 = tla.params.CastParams(tla.params.RegSlot.ONE, tla.params.SatMode.NOSAT, tla.params.RoundMode.CAST_RINT)
                                    sf0_3 = tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(h_bank_lane_base + 2 * hr3)).load()
                                    sf1_3 = tla.tile_view(t_h_all, tla.make_shape(LANE), tla.make_coord(h_bank_lane_base + 2 * hr3 + 1)).load()
                                    sfe_3, sfo_3 = tla.deinterleave(sf0_3, sf1_3)
                                    sb_3 = tla.bitwise_or(
                                        sfe_3.to(tla.BFloat16, cr0_3).bitcast(tla.UInt16),
                                        sfo_3.to(tla.BFloat16, cr1_3).bitcast(tla.UInt16),
                                    ).bitcast(tla.BFloat16)
                                    tla.tile_view(t_q_in_1d, tla.make_shape(V), tla.make_coord(0)).store(sb_3)
                                tla.pipe_barrier(tla.pipes.ALL)
                                tla.copy(
                                    tla.get_tile(ht_gm, tla.make_coord(0, ht_off_end + hr3 * V), tla.make_shape(1, V)),
                                    tla.get_tile(t_q_in_2d, tla.make_coord(0, 0), tla.make_shape(1, V)),
                                )
                                tla.pipe_barrier(tla.pipes.ALL)
                            tla.set_flag(ev_in_v_mte2_0)
                        elif tla.const_expr(NEED_STATE_TRANSPOSE):
                            # Transpose V-first [BV, 128] back to K-first [128, BV] once at task end + single 2D strided DMA!
                            tla.set_flag(ev_v_s)
                            tla.wait_flag(ev_v_s)
                            if tla.const_expr(USE_EXTERN_FMA):
                                gdn2_recurrence_step_fma(
                                    ub_h + h_bank_elem_base, ub_htmp,
                                    ub_we, ub_wa, ub_wk, ub_wq, ub_wz, ub_of,
                                    tla.Int32(BV), tla.Int32(4), tla.Int32(1), tla.Int32(OF_STRIDE),
                                )
                            else:
                                for tk_o in tla.range(K):
                                    for tv_o in tla.range(BV):
                                        t_htmp_1d[tk_o * BV + tv_o] = t_h_all[h_bank_elem_base + tv_o * K + tk_o]
                            tla.pipe_barrier(tla.pipes.ALL)
                            tla.copy(
                                tla.make_tensor(
                                    ht_gm.ptr + ht_off_end + v_col_off,
                                    tla.make_layout(tla.make_shape(K, BV), tla.make_stride(V, 1)),
                                ),
                                t_htmp_rows_2d,
                            )
                            tla.pipe_barrier(tla.pipes.ALL)
                        else:
                            tla.set_flag(ev_st_v_mte3)
                            tla.wait_flag(ev_st_v_mte3)
                            tla.copy(
                                tla.get_tile(ht_gm, tla.make_coord(0, ht_off_end + iv * STATE_ELEMS), tla.make_shape(1, STATE_ELEMS)),
                                tla.get_tile(t_h_banks_2d, tla.make_coord(cur_bank, 0), tla.make_shape(1, STATE_ELEMS)),
                            )
                    if cur_bank == 0:
                        tla.set_flag(ev_st_mte3_mte2_0)
                    elif cur_bank == 1:
                        tla.set_flag(ev_st_mte3_mte2_1)
                    else:
                        tla.set_flag(ev_st_mte3_mte2_2)

                cur_bank = (cur_bank + 1) % STATE_BANKS
                bias_slot = 1 - bias_slot

        tla.wait_flag(ev_st_mte3_mte2_0)
        tla.wait_flag(ev_st_mte3_mte2_1)
        tla.wait_flag(ev_st_mte3_mte2_2)
        if tla.const_expr(IS_2D_SIDX):
            tla.wait_flag(ev_st_mte3_v_0)
            tla.wait_flag(ev_st_mte3_v_1)
            tla.wait_flag(ev_st_mte3_v_2)
        tla.wait_flag(ev_in_v_mte2_0)
        tla.wait_flag(ev_in_v_mte2_1)
        tla.wait_flag(ev_out_mte3_v_0)
        tla.wait_flag(ev_out_mte3_v_1)
        if tla.const_expr(PREFETCH_NEXT_TASK):
            tla.wait_flag(ev_bias_v_mte2_0)
            tla.wait_flag(ev_bias_v_mte2_1)
        tla.pipe_barrier(tla.pipes.ALL)


# ---------------------------------------------------------------------------
# Compile cache & Python Layer (搂2.2)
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
