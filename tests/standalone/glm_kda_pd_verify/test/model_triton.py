# SPDX-License-Identifier: Apache-2.0
# Generated from vllm-project/vllm-ascend a0d43a9d4a3281f7c92b75f16dbdddd179f581c4
import torch
import torch_npu
import triton
import triton.language as tl
from triton import cdiv, next_power_of_2
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any, Literal
from fla_npu.ops.ascendc import causal_conv1d_fn, causal_conv1d_update
NULL_BLOCK_ID = 0
PAD_SLOT_ID = -1
HAS_TRITON = True
def is_950(): return torch.npu.get_device_name().startswith("Ascend950")
def is_conv_state_dim_first(): return False
def copy_conv_state(*args, **kwargs):
    raise RuntimeError("The frozen SD/channel-contiguous contract never uses staging")

_NUM_AICORE = -1

_NUM_VECTORCORE = -1

_UB_SIZE_BYTES = -1

_extension_module = None

DEFAULT_UB_SIZE_BYTES = 192 * 1024

_MIN_UB_SIZE_BYTES = 4 * 1024

_UB_SIZE_PROPERTY_KEYS = (
    "ub_size",
    "max_ub_size",
    "unified_buffer_size",
    "max_shared_memory",
    "max_shared_mem",
)

def init_device_properties_triton():
    global _NUM_AICORE, _NUM_VECTORCORE, _UB_SIZE_BYTES
    if _NUM_AICORE == -1 and HAS_TRITON:
        device_properties: dict[str, Any] = triton.runtime.driver.active.utils.get_device_properties(
            torch.npu.current_device()
        )
        _NUM_AICORE = device_properties.get("num_aicore", -1)
        _NUM_VECTORCORE = device_properties.get("num_vectorcore", -1)
        assert _NUM_AICORE > 0 and _NUM_VECTORCORE > 0, "Failed to detect device properties."

        # Detect UB size: try each candidate key from device properties.
        # Reject values below _MIN_UB_SIZE_BYTES: some driver versions return
        # sentinels (e.g., 1) when UB info is unavailable, which would produce
        # absurdly small tiles and kernel compilation failures.
        for key in _UB_SIZE_PROPERTY_KEYS:
            value = device_properties.get(key)
            if isinstance(value, (int, float)) and value >= _MIN_UB_SIZE_BYTES:
                _UB_SIZE_BYTES = int(value)
                break
        # Fall back to safe default if not found or invalid.
        if _UB_SIZE_BYTES <= 0:
            _UB_SIZE_BYTES = DEFAULT_UB_SIZE_BYTES


def get_aicore_num():
    global _NUM_AICORE
    assert _NUM_AICORE > 0, "Device properties not initialized. Please call init_device_properties_triton() first."
    return _NUM_AICORE


def get_vectorcore_num():
    global _NUM_VECTORCORE
    assert _NUM_VECTORCORE > 0, "Device properties not initialized. Please call init_device_properties_triton() first."
    return _NUM_VECTORCORE


def get_ub_size_bytes():
    """Return the Unified Buffer (UB) size in bytes for the current NPU.

    Used by Triton kernels to dynamically size tiles so they fit within UB.
    The value is auto-detected from device properties during
    ``init_device_properties_triton()``, with a safe fallback of 192 KB
    (covering Ascend 910B/A3).
    """
    global _UB_SIZE_BYTES
    assert _UB_SIZE_BYTES > 0, "Device properties not initialized. Please call init_device_properties_triton() first."
    return _UB_SIZE_BYTES


@triton.heuristics(
    {
        "HAS_REQUEST_INDICES": lambda args: args["request_indices_ptr"] is not None,
        "ALIGN_MODE": lambda args: args["block_table_ptr"] is not None,
    }
)
@triton.jit
def _prepare_commit_plan_kernel(
    num_accepted_ptr,
    request_indices_ptr,
    state_indices_ptr,
    query_start_loc_ptr,
    block_table_ptr,
    num_computed_ptr,
    commit_lens_ptr,
    state_commit_lens_ptr,
    boundary_commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    mamba_block_size,
    block_table_width,
    stride_num_accepted,
    stride_request_indices,
    stride_state_indices,
    stride_query_start_loc,
    stride_block_table_row,
    stride_block_table_col,
    stride_num_computed,
    SPEC_QUERY_LEN: tl.constexpr,
    HAS_REQUEST_INDICES: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
):
    spec_idx = tl.program_id(0)
    source_state_idx = tl.load(state_indices_ptr + spec_idx * stride_state_indices).to(tl.int64)
    request_idx = spec_idx
    if HAS_REQUEST_INDICES:
        request_idx = tl.load(request_indices_ptr + spec_idx * stride_request_indices).to(tl.int64)
    num_accepted = tl.load(num_accepted_ptr + request_idx * stride_num_accepted).to(tl.int32)
    bos = tl.load(query_start_loc_ptr + spec_idx * stride_query_start_loc).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (spec_idx + 1) * stride_query_start_loc).to(tl.int64)
    query_len = (eos - bos).to(tl.int32)
    commit_len = tl.minimum(tl.maximum(num_accepted, 0), query_len)
    commit_len = tl.minimum(commit_len, SPEC_QUERY_LEN)

    final_state_idx = source_state_idx
    boundary_state_idx = null_block_id
    boundary_recovery_len = 0
    if ALIGN_MODE:
        num_computed = tl.load(num_computed_ptr + request_idx * stride_num_computed).to(tl.int32)
        final_num_computed = num_computed + commit_len
        # The checkpoint belongs to the page containing the last accepted token.
        final_state_col = tl.minimum(tl.maximum(final_num_computed - 1, 0) // mamba_block_size, block_table_width - 1)
        final_state_idx = tl.load(
            block_table_ptr + request_idx * stride_block_table_row + final_state_col * stride_block_table_col
        ).to(tl.int64)
        next_boundary = (num_computed // mamba_block_size + 1) * mamba_block_size
        crosses_boundary = final_num_computed >= next_boundary
        boundary_recovery_len = next_boundary - num_computed
        boundary_state_idx = tl.load(
            block_table_ptr
            + request_idx * stride_block_table_row
            + (next_boundary // mamba_block_size - 1) * stride_block_table_col,
            mask=crosses_boundary,
            other=null_block_id,
        ).to(tl.int64)
    valid = (source_state_idx > null_block_id) & (commit_len > 0)
    tl.store(commit_lens_ptr + spec_idx, tl.where(valid, commit_len, 0))
    has_boundary = (boundary_state_idx > null_block_id) & (boundary_recovery_len > 0)
    # Predicate once per request, rather than reading several metadata arrays in
    # every head/value program merely to discover that it has no work.
    tl.store(state_commit_lens_ptr + spec_idx, tl.where(valid & ~has_boundary, commit_len, 0))
    tl.store(boundary_commit_lens_ptr + spec_idx, tl.where(valid & has_boundary, commit_len, 0))
    tl.store(
        final_state_indices_ptr + spec_idx,
        tl.where(valid, final_state_idx, null_block_id),
    )
    tl.store(
        boundary_state_indices_ptr + spec_idx,
        tl.where(valid, boundary_state_idx, null_block_id),
    )
    tl.store(
        boundary_recovery_lens_ptr + spec_idx,
        tl.where(valid, boundary_recovery_len, 0),
    )


def prepare_commit_plan(
    num_accepted_tokens: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    commit_lens: torch.Tensor,
    state_commit_lens: torch.Tensor,
    boundary_commit_lens: torch.Tensor,
    final_state_indices: torch.Tensor,
    boundary_state_indices: torch.Tensor,
    boundary_recovery_lens: torch.Tensor,
    *,
    spec_query_len: int,
    null_block_id: int,
    request_indices: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    num_computed_tokens: torch.Tensor | None = None,
    mamba_block_size: int | None = None,
) -> None:
    """Resolve accepted lengths and destinations into reusable plan buffers."""
    batch = state_indices.numel()
    block_table_stride = (0, 0) if block_table is None else block_table.stride()
    _prepare_commit_plan_kernel[(batch,)](
        num_accepted_tokens,
        request_indices,
        state_indices,
        query_start_loc,
        block_table,
        num_computed_tokens,
        commit_lens,
        state_commit_lens,
        boundary_commit_lens,
        final_state_indices,
        boundary_state_indices,
        boundary_recovery_lens,
        null_block_id,
        mamba_block_size or 1,
        block_table.shape[1] if block_table is not None else 1,
        num_accepted_tokens.stride(0),
        request_indices.stride(0) if request_indices is not None else 0,
        state_indices.stride(0),
        query_start_loc.stride(0),
        block_table_stride[0],
        block_table_stride[1],
        num_computed_tokens.stride(0) if num_computed_tokens is not None else 0,
        SPEC_QUERY_LEN=spec_query_len,
        num_warps=1,
    )


RECOVERSSM_CONV_TILE = 4096

RECOVERSSM_CONV_STRIDED_TILE = 256

@triton.jit
def _copy_conv_state_tile(
    source_ptr,
    final_ptr,
    boundary_ptr,
    channel_offsets,
    history_offsets,
    token_stride,
    commit_len,
    boundary_recovery_len,
    mask,
    boundary_valid,
    ALIGN_MODE: tl.constexpr,
):
    final_values = tl.load(
        source_ptr + channel_offsets + (commit_len - 1 + history_offsets) * token_stride,
        mask=mask,
    )
    if ALIGN_MODE:
        boundary_values = tl.load(
            source_ptr + channel_offsets + (boundary_recovery_len - 1 + history_offsets) * token_stride,
            mask=mask & boundary_valid,
        )
        tl.store(
            boundary_ptr + channel_offsets + history_offsets * token_stride,
            boundary_values,
            mask=mask & boundary_valid,
        )
    tl.store(
        final_ptr + channel_offsets + history_offsets * token_stride,
        final_values,
        mask=mask,
    )


@triton.jit
def _compact_conv_state_kernel(
    conv_state_ref_ptr,
    conv_state_base_addrs_ptr,
    conv_state_block_strides_ptr,
    conv_state_dim_strides_ptr,
    conv_state_token_strides_ptr,
    state_indices_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    conv_dim,
    conv_history_len,
    stride_state_indices,
    BLOCK_D: tl.constexpr,
    BLOCK_HISTORY: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    DIM_STRIDE: tl.constexpr = None,
    USE_1D_CHANNEL_GATHER: tl.constexpr = False,
):
    pid_d = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_l = tl.program_id(2)
    source_state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    if source_state_idx <= null_block_id:
        return

    commit_len = tl.load(commit_lens_ptr + pid_b)
    if commit_len == 0:
        return
    final_state_idx = tl.load(final_state_indices_ptr + pid_b).to(tl.int64)
    boundary_state_idx = tl.load(boundary_state_indices_ptr + pid_b).to(tl.int64)
    boundary_recovery_len = tl.load(boundary_recovery_lens_ptr + pid_b)

    if final_state_idx <= null_block_id:
        return

    base_addr = tl.load(conv_state_base_addrs_ptr + pid_l)
    block_stride = tl.load(conv_state_block_strides_ptr + pid_l)
    if DIM_STRIDE is None:
        dim_stride = tl.load(conv_state_dim_strides_ptr + pid_l)
    else:
        dim_stride = DIM_STRIDE
    token_stride = tl.load(conv_state_token_strides_ptr + pid_l)
    conv_state_ptr = base_addr.to(tl.pointer_type(conv_state_ref_ptr.dtype.element_ty))
    source_ptr = conv_state_ptr + source_state_idx * block_stride
    final_ptr = conv_state_ptr + final_state_idx * block_stride

    boundary_ptr = None
    if ALIGN_MODE:
        boundary_ptr = conv_state_ptr + boundary_state_idx * block_stride

    if USE_1D_CHANNEL_GATHER and (DIM_STRIDE is not None and DIM_STRIDE != 1):
        # A3 Triton 3.2 requires one-dimensional gathers for strided channels.
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        for history in tl.static_range(BLOCK_HISTORY):
            mask = (offs_d < conv_dim) & (history < conv_history_len)
            _copy_conv_state_tile(
                source_ptr,
                final_ptr,
                boundary_ptr,
                offs_d * dim_stride,
                history,
                token_stride,
                commit_len,
                boundary_recovery_len,
                mask,
                boundary_state_idx > null_block_id,
                ALIGN_MODE,
            )
        return
    offs_d = (pid_d * BLOCK_D + tl.arange(0, BLOCK_D))[None, :]
    offs_h = tl.arange(0, BLOCK_HISTORY)[:, None]
    mask = (offs_d < conv_dim) & (offs_h < conv_history_len)
    _copy_conv_state_tile(
        source_ptr,
        final_ptr,
        boundary_ptr,
        offs_d * dim_stride,
        offs_h,
        token_stride,
        commit_len,
        boundary_recovery_len,
        mask,
        boundary_state_idx > null_block_id,
        ALIGN_MODE,
    )


def compact_conv_state(
    conv_state_ref: torch.Tensor,
    conv_state_base_addrs: torch.Tensor,
    conv_state_block_strides: torch.Tensor,
    conv_state_dim_strides: torch.Tensor,
    conv_state_token_strides: torch.Tensor,
    state_indices: torch.Tensor,
    commit_lens: torch.Tensor,
    final_state_indices: torch.Tensor,
    boundary_state_indices: torch.Tensor,
    boundary_recovery_lens: torch.Tensor,
    *,
    conv_history_len: int,
    align_mode: bool,
    dim_stride: int | None,
    null_block_id: int,
) -> None:
    """Copy accepted convolution histories into the planned cache pages."""
    batch = state_indices.numel()
    conv_dim = conv_state_ref.shape[1]
    num_layers = conv_state_base_addrs.numel()
    is_a5 = is_950()
    # A3 strided gathers need smaller tiles to fit the UB.
    block_d = RECOVERSSM_CONV_TILE if is_a5 or dim_stride == 1 else RECOVERSSM_CONV_STRIDED_TILE
    grid = (triton.cdiv(conv_dim, block_d), batch, num_layers)
    _compact_conv_state_kernel[grid](
        conv_state_ref,
        conv_state_base_addrs,
        conv_state_block_strides,
        conv_state_dim_strides,
        conv_state_token_strides,
        state_indices,
        commit_lens,
        final_state_indices,
        boundary_state_indices,
        boundary_recovery_lens,
        null_block_id,
        conv_dim,
        conv_history_len,
        state_indices.stride(0),
        BLOCK_D=block_d,
        BLOCK_HISTORY=triton.next_power_of_2(conv_history_len),
        ALIGN_MODE=align_mode,
        DIM_STRIDE=dim_stride,
        USE_1D_CHANNEL_GATHER=not is_a5,
        num_warps=4,
    )


RECOVERSSM_COMMIT_UB_MATRICES = 2

RECOVERSSM_BOUNDARY_COMMIT_UB_MATRICES = 6

RECOVERSSM_COMMIT_UB_HEADROOM_ROWS = 2

RECOVERSSM_VALUE_TILE = 64

RECOVERSSM_VALUE_TILE_LARGE = 128

RECOVERSSM_LARGE_TILE_MIN_PROGRAMS = 96

@triton.jit
def _kda_inverse_norm(norm_square):
    norm_square = tl.where(norm_square > 0.0, norm_square, 1.0)
    tl.static_assert(norm_square.dtype == tl.float32)
    return tl.rsqrt(norm_square)


@triton.jit
def _kda_l2_normalize(vector):
    return vector * _kda_inverse_norm(tl.sum(vector * vector))


@triton.jit
def _kda_gate(
    raw_g,
    dt_bias,
    A,
    lower_bound,
    USE_LOWER_BOUND: tl.constexpr,
):
    gate_input = raw_g + dt_bias
    if USE_LOWER_BOUND:
        scaled_gate = A * gate_input
        tl.static_assert(scaled_gate.dtype == tl.float32)
        return lower_bound * tl.sigmoid(scaled_gate)
    tl.static_assert(gate_input.dtype == tl.float32)
    softplus_input = 1.0 + tl.exp(gate_input)
    tl.static_assert(softplus_input.dtype == tl.float32)
    log_softplus = tl.log(softplus_input)
    softplus_gate = tl.where(
        gate_input > 20.0,
        gate_input,
        log_softplus,
    )
    return -A * softplus_gate


@triton.jit
def _kda_recurrent_step(
    state,
    k,
    v,
    raw_g,
    raw_beta,
    dt_bias,
    A,
    lower_bound,
    USE_LOWER_BOUND: tl.constexpr,
):
    normalized_k = _kda_l2_normalize(k)
    gate = _kda_gate(
        raw_g,
        dt_bias,
        A,
        lower_bound,
        USE_LOWER_BOUND,
    )

    tl.static_assert(gate.dtype == tl.float32)
    state *= tl.exp(gate)[None, :]
    correction = v - tl.sum(state * normalized_k[None, :], axis=1)
    tl.static_assert(raw_beta.dtype == tl.float32)
    correction *= tl.sigmoid(raw_beta)
    return state + correction[:, None] * normalized_k[None, :], correction


@triton.jit
def _kda_recoverssm_verify_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    raw_g_ptr,
    raw_beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    state_ptr,
    correction_cache_ptr,
    kg_cache_ptr,
    out_ptr,
    query_start_loc_ptr,
    state_indices_ptr,
    lower_bound,
    null_block_id,
    stride_q_token,
    stride_k_token,
    stride_v_token,
    stride_g_token,
    stride_beta_token,
    stride_state_block,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_correction_block,
    stride_correction_head,
    stride_correction_pos,
    stride_correction_dim,
    stride_kg_block,
    stride_kg_head,
    stride_kg_pos,
    stride_kg_dim,
    stride_out_token,
    stride_query_start_loc,
    stride_state_indices,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    decay_cache_ptr=None,
    normalized_key_cache_ptr=None,
    SPEC_QUERY_LEN: tl.constexpr = 0,
    STORE_RAW_GATE: tl.constexpr = True,
):
    # Advance a register-held checkpoint and record each token's compact
    # correction/key/gate; persistent checkpoint pages remain read-only.
    pid_v = tl.program_id(0)
    pid_b = tl.program_id(2)
    pid_h = tl.program_id(1)

    bos = tl.load(query_start_loc_ptr + pid_b * stride_query_start_loc).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_query_start_loc).to(tl.int64)
    query_len = eos - bos
    state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    # Provably-full tiles (K a power of two, BV dividing V) drop their
    # predication masks entirely; ragged shapes keep the original masks.
    if K == BK:
        mask_k = None
    else:
        mask_k = offs_k < K
    if V % BV == 0:
        mask_v = None
    else:
        mask_v = offs_v < V
    if (K == BK) and (V % BV == 0):
        mask_state = None
    elif K == BK:
        mask_state = tl.broadcast_to((offs_v < V)[:, None], (BV, BK))
    elif V % BV == 0:
        mask_state = tl.broadcast_to((offs_k < K)[None, :], (BV, BK))
    else:
        mask_state = (offs_v < V)[:, None] & (offs_k < K)[None, :]

    if state_idx <= null_block_id:
        for token_offset in range(query_len):
            tl.store(
                out_ptr + (bos + token_offset) * stride_out_token + pid_h * V + offs_v,
                tl.zeros([BV], dtype=tl.float32),
                mask=mask_v,
            )
        return

    state_ptrs = (
        state_ptr
        + state_idx * stride_state_block
        + pid_h * stride_state_head
        + offs_v[:, None] * stride_state_v
        + offs_k[None, :] * stride_state_k
    )
    state = tl.load(state_ptrs, mask=mask_state, other=0.0 if mask_state is not None else None).to(tl.float32)
    a_log = tl.load(A_log_ptr + pid_h).to(tl.float32)
    tl.static_assert(a_log.dtype == tl.float32)
    A = tl.exp(a_log)

    # token_offset < query_len always holds inside range(query_len); the
    # token_valid masks and the tl.where state select are redundant and dropped.
    dt_bias = tl.load(
        dt_bias_ptr + pid_h * K + offs_k,
        mask=mask_k,
        other=0.0 if mask_k is not None else None,
    ).to(tl.float32)
    for token_offset in range(tl.maximum(query_len - 1, 0)):
        token = bos + token_offset
        q = tl.load(
            q_ptr + token * stride_q_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        k = tl.load(
            k_ptr + token * stride_k_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        v = tl.load(
            v_ptr + token * stride_v_token + pid_h * V + offs_v,
            mask=mask_v,
            other=0.0 if mask_v is not None else None,
        ).to(tl.float32)
        raw_g = tl.load(
            raw_g_ptr + token * stride_g_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        raw_beta = tl.load(
            raw_beta_ptr + token * stride_beta_token + pid_h,
        ).to(tl.float32)

        q = _kda_l2_normalize(q) * (K**-0.5)
        normalized_k = _kda_l2_normalize(k)
        gate = _kda_gate(raw_g, dt_bias, A, lower_bound, USE_LOWER_BOUND)
        tl.static_assert(gate.dtype == tl.float32)
        decay = tl.exp(gate)
        weighted_k = normalized_k * decay
        weighted_q = q * decay
        tl.static_assert(raw_beta.dtype == tl.float32)
        correction = (v - tl.sum(state * weighted_k[None, :], axis=1)) * tl.sigmoid(raw_beta)
        out = tl.sum(state * weighted_q[None, :], axis=1) + correction * tl.sum(normalized_k * q)
        state = state * decay[None, :] + correction[:, None] * normalized_k[None, :]
        tl.store(
            out_ptr + token * stride_out_token + pid_h * V + offs_v,
            out,
            mask=mask_v,
        )

        correction_ptr = (
            correction_cache_ptr
            + pid_b * stride_correction_block
            + pid_h * stride_correction_head
            + token_offset * stride_correction_pos
        )
        tl.store(
            correction_ptr + offs_v * stride_correction_dim,
            correction,
            mask=mask_v,
        )
        if pid_v == 0:
            if decay_cache_ptr is not None:
                record = (pid_b * tl.num_programs(1) + pid_h) * SPEC_QUERY_LEN + token_offset
                tl.store(decay_cache_ptr + record * K + offs_k, decay, mask=mask_k)
                if normalized_key_cache_ptr is not None:
                    tl.store(normalized_key_cache_ptr + record * K + offs_k, normalized_k, mask=mask_k)
            kg_ptr = kg_cache_ptr + pid_b * stride_kg_block + pid_h * stride_kg_head + token_offset * stride_kg_pos
            tl.store(
                kg_ptr + offs_k * stride_kg_dim,
                k,
                mask=mask_k,
            )
            if STORE_RAW_GATE:
                tl.store(
                    kg_ptr + (K + offs_k) * stride_kg_dim,
                    raw_g,
                    mask=mask_k,
                )
    if query_len > 0:
        token_offset = query_len - 1
        token = bos + token_offset
        q = tl.load(
            q_ptr + token * stride_q_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        k = tl.load(
            k_ptr + token * stride_k_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        v = tl.load(
            v_ptr + token * stride_v_token + pid_h * V + offs_v,
            mask=mask_v,
            other=0.0 if mask_v is not None else None,
        ).to(tl.float32)
        raw_g = tl.load(
            raw_g_ptr + token * stride_g_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        raw_beta = tl.load(
            raw_beta_ptr + token * stride_beta_token + pid_h,
        ).to(tl.float32)

        q = _kda_l2_normalize(q) * (K**-0.5)
        normalized_k = _kda_l2_normalize(k)
        gate = _kda_gate(raw_g, dt_bias, A, lower_bound, USE_LOWER_BOUND)
        tl.static_assert(gate.dtype == tl.float32)
        decay = tl.exp(gate)
        weighted_k = normalized_k * decay
        weighted_q = q * decay
        tl.static_assert(raw_beta.dtype == tl.float32)
        correction = (v - tl.sum(state * weighted_k[None, :], axis=1)) * tl.sigmoid(raw_beta)
        out = tl.sum(state * weighted_q[None, :], axis=1) + correction * tl.sum(normalized_k * q)
        tl.store(
            out_ptr + token * stride_out_token + pid_h * V + offs_v,
            out,
            mask=mask_v,
        )

        correction_ptr = (
            correction_cache_ptr
            + pid_b * stride_correction_block
            + pid_h * stride_correction_head
            + token_offset * stride_correction_pos
        )
        tl.store(
            correction_ptr + offs_v * stride_correction_dim,
            correction,
            mask=mask_v,
        )
        if pid_v == 0:
            if decay_cache_ptr is not None:
                record = (pid_b * tl.num_programs(1) + pid_h) * SPEC_QUERY_LEN + token_offset
                tl.store(decay_cache_ptr + record * K + offs_k, decay, mask=mask_k)
                if normalized_key_cache_ptr is not None:
                    tl.store(normalized_key_cache_ptr + record * K + offs_k, normalized_k, mask=mask_k)
            kg_ptr = kg_cache_ptr + pid_b * stride_kg_block + pid_h * stride_kg_head + token_offset * stride_kg_pos
            tl.store(
                kg_ptr + offs_k * stride_kg_dim,
                k,
                mask=mask_k,
            )
            if STORE_RAW_GATE:
                tl.store(
                    kg_ptr + (K + offs_k) * stride_kg_dim,
                    raw_g,
                    mask=mask_k,
                )


@triton.jit
def _accumulate_kda_commit_step(
    correction_cache_ptr,
    kg_cache_ptr,
    token_offset,
    offs_k,
    offs_v,
    mask_k,
    mask_v,
    stride_correction_cache_pos,
    stride_correction_cache_dim,
    stride_kg_cache_pos,
    stride_kg_cache_dim,
    A,
    dt_bias,
    lower_bound,
    boundary_recovery_len,
    final_decay,
    final_correction,
    boundary_decay,
    boundary_correction,
    K: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    decay_ptr=None,
    normalized_key_ptr=None,
):
    correction_ptr = correction_cache_ptr + token_offset * stride_correction_cache_pos
    kg_ptr = kg_cache_ptr + token_offset * stride_kg_cache_pos
    if normalized_key_ptr is None:
        k = tl.load(
            kg_ptr + offs_k * stride_kg_cache_dim,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
    else:
        normalized_k = tl.load(
            normalized_key_ptr + token_offset * K + offs_k, mask=mask_k, other=0.0 if mask_k is not None else None
        ).to(tl.float32)
    correction = tl.load(
        correction_ptr + offs_v * stride_correction_cache_dim,
        mask=mask_v,
        other=0.0 if mask_v is not None else None,
    ).to(tl.float32)
    if decay_ptr is None:
        raw_g = tl.load(
            kg_ptr + (K + offs_k) * stride_kg_cache_dim,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        gate = _kda_gate(
            raw_g,
            dt_bias,
            A,
            lower_bound,
            USE_LOWER_BOUND,
        )
        tl.static_assert(gate.dtype == tl.float32)
        decay = tl.exp(gate)
    else:
        decay = tl.load(
            decay_ptr + token_offset * K + offs_k, mask=mask_k, other=0.0 if mask_k is not None else None
        ).to(tl.float32)
    if normalized_key_ptr is None:
        normalized_k = _kda_l2_normalize(k)
    weighted_k = normalized_k * final_decay
    final_correction = tl.fma(correction[:, None], weighted_k[None, :], final_correction)
    final_decay *= decay
    if ALIGN_MODE:
        before_boundary = token_offset < boundary_recovery_len
        boundary_k = normalized_k * boundary_decay
        boundary_correction = tl.where(
            before_boundary,
            tl.fma(correction[:, None], boundary_k[None, :], boundary_correction),
            boundary_correction,
        )
        boundary_decay *= tl.where(before_boundary, decay, 1.0)
    return final_decay, final_correction, boundary_decay, boundary_correction


@triton.jit(do_not_specialize=["num_layers", "batch"])
def _commit_kda_state_kernel(
    state_ref_ptr,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    correction_cache_ref_ptr,
    correction_cache_base_addrs_ptr,
    correction_cache_block_strides_ptr,
    kg_cache_ref_ptr,
    kg_cache_base_addrs_ptr,
    kg_cache_block_strides_ptr,
    A_log_ptr,
    dt_bias_ptr,
    state_indices_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    lower_bound,
    null_block_id,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_correction_cache_head,
    stride_correction_cache_pos,
    stride_correction_cache_dim,
    stride_kg_cache_head,
    stride_kg_cache_pos,
    stride_kg_cache_dim,
    stride_A_layer,
    stride_A_head,
    stride_dt_bias_layer,
    stride_dt_bias_head,
    stride_dt_bias_dim,
    stride_state_indices,
    num_layers,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    batch=None,
    decay_base_addrs_ptr=None,
    normalized_key_base_addrs_ptr=None,
):
    program = tl.program_id(0)
    value_tiles = tl.cdiv(V, BV)
    tiles_per_request = num_layers * NUM_HEADS * value_tiles
    if batch is None:
        step = 1
        count = 1
    else:
        step = tl.num_programs(0)
        count = tl.cdiv(batch * tiles_per_request - program, step)
    for offset in range(count):
        # Spread each request's layers, heads and value tiles over the vector cores.
        pid = program + offset * step
        pid_v = pid % value_tiles
        pid_lh = pid // value_tiles
        request_layer = pid_lh // NUM_HEADS
        pid_b = request_layer // num_layers
        pid_l = request_layer % num_layers
        pid_h = pid_lh % NUM_HEADS

        commit_len = tl.load(commit_lens_ptr + pid_b)
        source_state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
        final_state_idx = tl.load(final_state_indices_ptr + pid_b).to(tl.int64)
        boundary_recovery_len = tl.load(boundary_recovery_lens_ptr + pid_b)
        boundary_state_idx = tl.load(boundary_state_indices_ptr + pid_b).to(tl.int64)
        if (commit_len > 0) & (source_state_idx > null_block_id) & (final_state_idx > null_block_id):
            state_base_addr = tl.load(state_base_addrs_ptr + pid_l)
            state_block_stride = tl.load(state_block_strides_ptr + pid_l)
            state_ptr = state_base_addr.to(tl.pointer_type(state_ref_ptr.dtype.element_ty))
            source_state_ptr = state_ptr + source_state_idx * state_block_stride + pid_h * stride_state_head

            correction_cache_base_addr = tl.load(correction_cache_base_addrs_ptr + pid_l)
            correction_cache_block_stride = tl.load(correction_cache_block_strides_ptr + pid_l)
            correction_cache_ptr = correction_cache_base_addr.to(
                tl.pointer_type(correction_cache_ref_ptr.dtype.element_ty)
            )
            correction_cache_ptr += pid_b * correction_cache_block_stride + pid_h * stride_correction_cache_head
            kg_cache_base_addr = tl.load(kg_cache_base_addrs_ptr + pid_l)
            kg_cache_block_stride = tl.load(kg_cache_block_strides_ptr + pid_l)
            kg_cache_ptr = kg_cache_base_addr.to(tl.pointer_type(kg_cache_ref_ptr.dtype.element_ty))
            kg_cache_ptr += pid_b * kg_cache_block_stride + pid_h * stride_kg_cache_head

            offs_k = tl.arange(0, BK)
            offs_v = pid_v * BV + tl.arange(0, BV)
            mask_k = None if K == BK else offs_k < K
            mask_v = None if V % BV == 0 else offs_v < V
            if K == BK and V % BV == 0:
                mask_state = None
            elif K == BK:
                mask_state = tl.broadcast_to((offs_v < V)[:, None], (BV, BK))
            elif V % BV == 0:
                mask_state = tl.broadcast_to((offs_k < K)[None, :], (BV, BK))
            else:
                mask_state = (offs_v < V)[:, None] & (offs_k < K)[None, :]
            state_ptrs = source_state_ptr + offs_v[:, None] * stride_state_v + offs_k[None, :] * stride_state_k
            if decay_base_addrs_ptr is None:
                a_log = tl.load(A_log_ptr + pid_l * stride_A_layer + pid_h * stride_A_head).to(tl.float32)
                tl.static_assert(a_log.dtype == tl.float32)
                A = tl.exp(a_log)

                dt_bias = tl.load(
                    dt_bias_ptr
                    + pid_l * stride_dt_bias_layer
                    + pid_h * stride_dt_bias_head
                    + offs_k * stride_dt_bias_dim,
                    mask=mask_k,
                    other=0.0 if mask_k is not None else None,
                ).to(tl.float32)
                decay_ptr = None
            else:
                base_addr = tl.load(decay_base_addrs_ptr + pid_l).to(tl.pointer_type(tl.bfloat16))
                decay_ptr = base_addr + (pid_b * NUM_HEADS + pid_h) * SPEC_QUERY_LEN * K
                A = None
                dt_bias = None
            final_decay = tl.full([BK], 1.0, tl.float32)
            final_correction = tl.zeros([BV, BK], tl.float32)
            boundary_decay = tl.full([BK], 1.0, tl.float32)
            boundary_correction = tl.zeros([BV, BK], tl.float32)

            normalized_key_ptr = None
            if normalized_key_base_addrs_ptr is not None:
                key_base_addr = tl.load(normalized_key_base_addrs_ptr + pid_l).to(tl.pointer_type(tl.bfloat16))
                normalized_key_ptr = key_base_addr + (pid_b * NUM_HEADS + pid_h) * SPEC_QUERY_LEN * K
            if batch is not None and not ALIGN_MODE:
                for reverse_offset in tl.static_range(SPEC_QUERY_LEN):
                    if reverse_offset < commit_len:
                        final_decay, final_correction, boundary_decay, boundary_correction = (
                            _accumulate_kda_commit_step(
                                correction_cache_ptr,
                                kg_cache_ptr,
                                commit_len - reverse_offset - 1,
                                offs_k,
                                offs_v,
                                mask_k,
                                mask_v,
                                stride_correction_cache_pos,
                                stride_correction_cache_dim,
                                stride_kg_cache_pos,
                                stride_kg_cache_dim,
                                A,
                                dt_bias,
                                lower_bound,
                                boundary_recovery_len,
                                final_decay,
                                final_correction,
                                boundary_decay,
                                boundary_correction,
                                K,
                                USE_LOWER_BOUND,
                                ALIGN_MODE,
                                decay_ptr,
                                normalized_key_ptr,
                            )
                        )
            else:
                for reverse_offset in range(commit_len):
                    final_decay, final_correction, boundary_decay, boundary_correction = _accumulate_kda_commit_step(
                        correction_cache_ptr,
                        kg_cache_ptr,
                        commit_len - reverse_offset - 1,
                        offs_k,
                        offs_v,
                        mask_k,
                        mask_v,
                        stride_correction_cache_pos,
                        stride_correction_cache_dim,
                        stride_kg_cache_pos,
                        stride_kg_cache_dim,
                        A,
                        dt_bias,
                        lower_bound,
                        boundary_recovery_len,
                        final_decay,
                        final_correction,
                        boundary_decay,
                        boundary_correction,
                        K,
                        USE_LOWER_BOUND,
                        ALIGN_MODE,
                        decay_ptr,
                        normalized_key_ptr,
                    )
            initial_state = tl.load(state_ptrs, mask=mask_state, other=0.0 if mask_state is not None else None).to(
                tl.float32
            )
            state = initial_state * final_decay[None, :] + final_correction
            if ALIGN_MODE:
                boundary_ptrs = (
                    state_ptr
                    + boundary_state_idx * state_block_stride
                    + pid_h * stride_state_head
                    + offs_v[:, None] * stride_state_v
                    + offs_k[None, :] * stride_state_k
                )
                boundary_state = initial_state * boundary_decay[None, :] + boundary_correction
                tl.store(
                    boundary_ptrs,
                    boundary_state,
                    mask=(boundary_state_idx > null_block_id)
                    if mask_state is None
                    else mask_state & (boundary_state_idx > null_block_id),
                )

            final_ptrs = (
                state_ptr
                + final_state_idx * state_block_stride
                + pid_h * stride_state_head
                + offs_v[:, None] * stride_state_v
                + offs_k[None, :] * stride_state_k
            )
            tl.store(final_ptrs, state, mask=mask_state)


def allocate_kda_decay_cache(key_gate: torch.Tensor) -> torch.Tensor | None:
    # TODO: This would be deleted once we support other devices apart from A5.
    if not is_950():
        return None
    return torch.empty((*key_gate.shape[:-1], key_gate.size(-1) // 2), device=key_gate.device, dtype=torch.bfloat16)


def allocate_kda_verify_caches(key_gate: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    decay = allocate_kda_decay_cache(key_gate)
    return decay, torch.empty_like(decay) if decay is not None else None


def kda_recoverssm_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    checkpoint_state: torch.Tensor,
    correction_cache: torch.Tensor,
    kg_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    out: torch.Tensor | None = None,
    decay_cache: torch.Tensor | None = None,
    normalized_key_cache: torch.Tensor | None = None,
    *,
    store_raw_gate: bool = True,
) -> torch.Tensor:
    """Verify a KDA speculative window without modifying its checkpoint."""
    if q.ndim != 4 or q.shape[0] != 1:
        raise ValueError("KDA RecoverSSM q must have shape [1, tokens, heads, dim]")
    _, total_tokens, num_heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if k.shape != q.shape or v.shape != (1, total_tokens, num_heads, value_dim):
        raise ValueError("KDA RecoverSSM q, k, and v shapes are incompatible")
    if raw_g.shape != q.shape or raw_beta.shape != (1, total_tokens, num_heads):
        raise ValueError("KDA RecoverSSM gate or beta shape is incompatible")
    if any(tensor.stride()[2:] != (key_dim, 1) for tensor in (q, k, raw_g)):
        raise ValueError("KDA RecoverSSM q, k, and gate heads must be contiguous")
    if v.stride()[2:] != (value_dim, 1) or raw_beta.stride(2) != 1:
        raise ValueError("KDA RecoverSSM v and beta heads must be contiguous")
    if checkpoint_state.shape[1:] != (
        num_heads,
        value_dim,
        key_dim,
    ):
        raise ValueError("KDA RecoverSSM checkpoint shape is incompatible")
    batch = state_indices.shape[0]
    if correction_cache.ndim != 4 or correction_cache.shape[0] < batch:
        raise ValueError("KDA RecoverSSM records must cover every speculative request")
    record_capacity = correction_cache.shape[0]
    expected_correction_shape = (
        record_capacity,
        num_heads,
        spec_query_len,
        value_dim,
    )
    if correction_cache.shape != expected_correction_shape:
        raise ValueError(f"KDA RecoverSSM correction buffer needs shape {expected_correction_shape}")
    expected_kg_shape = (record_capacity, num_heads, spec_query_len, 2 * key_dim)
    if kg_cache.shape != expected_kg_shape:
        raise ValueError(f"KDA RecoverSSM key/gate buffer needs shape {expected_kg_shape}")
    if correction_cache.dtype != torch.float32:
        raise ValueError("KDA RecoverSSM correction buffer must use float32")
    if kg_cache.dtype != k.dtype:
        raise ValueError("KDA RecoverSSM key/gate buffer must match activation dtype")
    if A_log.shape != (num_heads,) or dt_bias.numel() != num_heads * key_dim:
        raise ValueError("KDA RecoverSSM gate parameters are incompatible")
    if not A_log.is_contiguous() or not dt_bias.is_contiguous():
        raise ValueError("KDA RecoverSSM gate parameters must be contiguous")
    if query_start_loc.shape[0] != batch + 1:
        raise ValueError("KDA RecoverSSM query metadata is incompatible")
    if total_tokens > batch * spec_query_len:
        raise ValueError("KDA RecoverSSM speculative decode input exceeds its activation capacity")
    if out is None:
        out = torch.empty_like(v)
    if out.shape != v.shape:
        raise ValueError("KDA RecoverSSM output shape is incompatible")
    if out.stride()[2:] != (value_dim, 1):
        raise ValueError("KDA RecoverSSM output heads must be contiguous")
    device = q.device
    if any(
        tensor.device != device
        for tensor in (
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            checkpoint_state,
            correction_cache,
            kg_cache,
            query_start_loc,
            state_indices,
            out,
        )
    ):
        raise ValueError("KDA RecoverSSM inputs must be on the same device")
    if total_tokens == 0:
        return out

    block_k = triton.next_power_of_2(key_dim)
    # Grid specialization: large tiles halve redundant K-side loads and win once
    # enough programs keep the NPU busy; below that, smaller tiles keep more
    # programs in flight. Measured crossover: 96 programs (batch*heads*V tiles).
    is_a5 = is_950()
    block_v = min(triton.next_power_of_2(value_dim), RECOVERSSM_VALUE_TILE)
    if is_a5 and block_v < RECOVERSSM_VALUE_TILE_LARGE and batch * num_heads >= RECOVERSSM_LARGE_TILE_MIN_PROGRAMS:
        large_v = min(triton.next_power_of_2(value_dim), RECOVERSSM_VALUE_TILE_LARGE)
        if batch * num_heads * triton.cdiv(value_dim, large_v) >= RECOVERSSM_LARGE_TILE_MIN_PROGRAMS:
            block_v = large_v
    grid = (triton.cdiv(value_dim, block_v), num_heads, batch)
    _kda_recoverssm_verify_kernel[grid](
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        checkpoint_state,
        correction_cache,
        kg_cache,
        out,
        query_start_loc,
        state_indices,
        lower_bound or 0.0,
        NULL_BLOCK_ID,
        q.stride(1),
        k.stride(1),
        v.stride(1),
        raw_g.stride(1),
        raw_beta.stride(1),
        checkpoint_state.stride(0),
        checkpoint_state.stride(1),
        checkpoint_state.stride(2),
        checkpoint_state.stride(3),
        correction_cache.stride(0),
        correction_cache.stride(1),
        correction_cache.stride(2),
        correction_cache.stride(3),
        kg_cache.stride(0),
        kg_cache.stride(1),
        kg_cache.stride(2),
        kg_cache.stride(3),
        out.stride(1),
        query_start_loc.stride(0),
        state_indices.stride(0),
        K=key_dim,
        V=value_dim,
        BK=block_k,
        BV=block_v,
        USE_LOWER_BOUND=lower_bound is not None,
        SPEC_QUERY_LEN=spec_query_len,
        STORE_RAW_GATE=store_raw_gate or decay_cache is None or not is_a5,
        decay_cache_ptr=decay_cache,
        normalized_key_cache_ptr=normalized_key_cache,
        num_warps=4,
        num_stages=2,
    )
    return out


@dataclass
class KDARecoverSSMCommitContext:
    conv_states: tuple[torch.Tensor, ...]
    conv_state_base_addrs: torch.Tensor
    conv_state_block_strides: torch.Tensor
    conv_state_dim_strides: torch.Tensor
    conv_state_token_strides: torch.Tensor
    conv_history_len: int
    checkpoints: tuple[torch.Tensor, ...]
    state_base_addrs: torch.Tensor
    state_block_strides: torch.Tensor
    correction_caches: tuple[torch.Tensor, ...]
    correction_cache_base_addrs: torch.Tensor
    correction_cache_block_strides: torch.Tensor
    decay_caches: tuple[torch.Tensor | None, ...]
    decay_base_addrs: torch.Tensor | None
    normalized_key_caches: tuple[torch.Tensor | None, ...]
    normalized_key_base_addrs: torch.Tensor | None
    kg_caches: tuple[torch.Tensor, ...]
    kg_cache_base_addrs: torch.Tensor
    kg_cache_block_strides: torch.Tensor
    commit_lens: torch.Tensor
    state_commit_lens: torch.Tensor
    boundary_commit_lens: torch.Tensor
    final_state_indices: torch.Tensor
    boundary_state_indices: torch.Tensor
    boundary_recovery_lens: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    lower_bound: float | None
    spec_query_len: int
    conv_dim_stride: int | None
    cache_bindings: tuple[tuple[torch.Tensor, ...], ...]

    def is_bound_to(self, layers: Sequence[Any]) -> bool:
        """Detect cache or scratch-buffer replacement between worker bindings."""
        if len(layers) != len(self.cache_bindings):
            return False
        for index, (layer, caches) in enumerate(zip(layers, self.cache_bindings)):
            if len(layer.kv_cache) != len(caches) or any(a is not b for a, b in zip(layer.kv_cache, caches)):
                return False
            records = layer.recoverssm_records
            if (
                records.correction is not self.correction_caches[index]
                or records.key_gate is not self.kg_caches[index]
                or records.decay_cache is not self.decay_caches[index]
                or records.normalized_key_cache is not self.normalized_key_caches[index]
            ):
                return False
        return True

    @classmethod
    def create(
        cls,
        layers: Sequence[Any],
        *,
        spec_query_len: int,
        max_num_reqs: int,
        backend: Literal["cute", "triton"] = "triton",
    ) -> "KDARecoverSSMCommitContext":
        """Bind layer-owned page views and allocate reusable commit-plan buffers.

        ``backend`` is accepted for signature compatibility with the upstream
        factory on vLLM main, which selects between its CuTe and Triton commit
        kernels. Ascend only implements the Triton plan, so the value is
        ignored.
        """
        del backend
        if not layers:
            raise ValueError("KDA RecoverSSM commit requires at least one layer")
        if any(len(layer.kv_cache) != 2 for layer in layers):
            raise ValueError("KDA RecoverSSM requires convolution and checkpoint caches")
        init_device_properties_triton()

        conv_states = [layer.kv_cache[0] for layer in layers]
        if not is_conv_state_dim_first():
            conv_states = [state.transpose(-1, -2) for state in conv_states]
        checkpoints = [layer.kv_cache[1] for layer in layers]
        correction_caches = [layer.recoverssm_records.correction for layer in layers]
        kg_caches = [layer.recoverssm_records.key_gate for layer in layers]
        A_log = [layer.A_log.reshape(-1) for layer in layers]
        dt_bias = [layer.dt_bias.view(layer.local_num_heads, layer.head_dim) for layer in layers]
        lower_bounds = {layer.gate_lower_bound for layer in layers}
        if len(lower_bounds) != 1:
            raise ValueError("KDA RecoverSSM layers need matching gate bounds")

        state_ref = checkpoints[0]
        if state_ref.ndim != 4:
            raise ValueError("KDA RecoverSSM checkpoint must be four-dimensional")
        num_blocks, num_heads, value_dim, key_dim = state_ref.shape
        for state in checkpoints:
            if (
                state.shape != state_ref.shape
                or state.dtype != state_ref.dtype
                or state.device != state_ref.device
                or state.stride()[1:] != state_ref.stride()[1:]
            ):
                raise ValueError("KDA RecoverSSM layers need matching checkpoint layout")
        correction_ref = correction_caches[0]
        if correction_ref.ndim != 4 or correction_ref.shape[0] < max_num_reqs:
            raise ValueError("KDA RecoverSSM record capacity is smaller than max_num_reqs")
        record_capacity = correction_ref.shape[0]
        expected_correction_shape = (
            record_capacity,
            num_heads,
            spec_query_len,
            value_dim,
        )
        for correction_cache in correction_caches:
            if (
                correction_cache.shape != expected_correction_shape
                or correction_cache.dtype != torch.float32
                or correction_cache.device != state_ref.device
                or correction_cache.stride()[1:] != correction_ref.stride()[1:]
            ):
                raise ValueError(f"KDA RecoverSSM correction buffers need float32 shape {expected_correction_shape}")
        expected_kg_shape = (record_capacity, num_heads, spec_query_len, 2 * key_dim)
        kg_ref = kg_caches[0]
        for kg_cache in kg_caches:
            if (
                kg_cache.shape != expected_kg_shape
                or kg_cache.dtype != kg_ref.dtype
                or kg_cache.device != state_ref.device
                or kg_cache.stride()[1:] != kg_ref.stride()[1:]
            ):
                raise ValueError(f"KDA RecoverSSM key/gate buffers need shape {expected_kg_shape}")
        if any(param.shape != (num_heads,) for param in A_log):
            raise ValueError("KDA RecoverSSM A_log shape is incompatible")
        if any(param.shape != (num_heads, key_dim) for param in dt_bias):
            raise ValueError("KDA RecoverSSM dt_bias shape is incompatible")

        conv_ref = conv_states[0]
        if conv_ref.ndim != 3:
            raise ValueError("KDA RecoverSSM conv state must be three-dimensional")
        conv_dim, conv_state_len = conv_ref.shape[1:]
        conv_history_len = conv_state_len - spec_query_len + 1
        if conv_history_len <= 0:
            raise ValueError("KDA RecoverSSM conv state is shorter than its window")
        for conv_state in conv_states:
            if (
                conv_state.shape != conv_ref.shape
                or conv_state.dtype != conv_ref.dtype
                or conv_state.device != state_ref.device
                or conv_state.shape[0] != num_blocks
            ):
                raise ValueError("KDA RecoverSSM layers need matching conv state")

        device = state_ref.device

        def _base_addrs(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
            return torch.tensor(
                [tensor.data_ptr() for tensor in tensors],
                dtype=torch.int64,
                device=device,
            )

        def _block_strides(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
            return torch.tensor(
                [tensor.stride(0) for tensor in tensors],
                dtype=torch.int64,
                device=device,
            )

        decay_caches = tuple(layer.recoverssm_records.decay_cache for layer in layers)
        normalized_key_caches = tuple(layer.recoverssm_records.normalized_key_cache for layer in layers)
        decay_base_addrs = normalized_key_base_addrs = None
        if decay_caches[0] is not None:
            decay_base_addrs = _base_addrs(decay_caches)
            normalized_key_base_addrs = _base_addrs(normalized_key_caches)

        return cls(
            decay_caches=decay_caches,
            decay_base_addrs=decay_base_addrs,
            normalized_key_caches=normalized_key_caches,
            normalized_key_base_addrs=normalized_key_base_addrs,
            conv_states=tuple(conv_states),
            conv_state_base_addrs=_base_addrs(conv_states),
            conv_state_block_strides=_block_strides(conv_states),
            conv_state_dim_strides=torch.tensor(
                [state.stride(1) for state in conv_states],
                dtype=torch.int64,
                device=device,
            ),
            conv_state_token_strides=torch.tensor(
                [state.stride(2) for state in conv_states],
                dtype=torch.int64,
                device=device,
            ),
            conv_history_len=conv_history_len,
            checkpoints=tuple(checkpoints),
            state_base_addrs=_base_addrs(checkpoints),
            state_block_strides=_block_strides(checkpoints),
            correction_caches=tuple(correction_caches),
            correction_cache_base_addrs=_base_addrs(correction_caches),
            correction_cache_block_strides=_block_strides(correction_caches),
            kg_caches=tuple(kg_caches),
            kg_cache_base_addrs=_base_addrs(kg_caches),
            kg_cache_block_strides=_block_strides(kg_caches),
            commit_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            state_commit_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            boundary_commit_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            final_state_indices=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            boundary_state_indices=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            boundary_recovery_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            A_log=torch.stack(tuple(A_log)).contiguous(),
            dt_bias=torch.stack(tuple(dt_bias)).contiguous(),
            lower_bound=lower_bounds.pop(),
            spec_query_len=spec_query_len,
            conv_dim_stride=(
                conv_ref.stride(1) if all(state.stride(1) == conv_ref.stride(1) for state in conv_states) else None
            ),
            cache_bindings=tuple(tuple(layer.kv_cache) for layer in layers),
        )

    def commit(
        self,
        num_accepted_tokens: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_indices: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        num_computed_tokens: torch.Tensor | None = None,
        mamba_block_size: int | None = None,
    ) -> None:
        """Fold accepted KDA and convolution inputs into every layer."""
        batch = state_indices.shape[0]
        if batch == 0:
            return
        if batch > self.commit_lens.shape[0]:
            raise ValueError("KDA RecoverSSM commit batch exceeds its plan capacity")
        if query_start_loc.shape[0] != batch + 1:
            raise ValueError("KDA RecoverSSM commit metadata is incompatible")
        if request_indices is not None and request_indices.shape[0] < batch:
            raise ValueError("KDA RecoverSSM request mapping is too short")
        align_args = (block_table, num_computed_tokens, mamba_block_size)
        if any(arg is not None for arg in align_args) and any(arg is None for arg in align_args):
            raise ValueError("KDA RecoverSSM align metadata is incomplete")
        if mamba_block_size is not None and mamba_block_size < self.spec_query_len:
            raise ValueError("KDA RecoverSSM align block size must cover one speculative window")
        if block_table is not None and block_table.ndim != 2:
            raise ValueError("KDA RecoverSSM block table must be two-dimensional")
        device = self.checkpoints[0].device
        if (
            any(
                tensor.device != device
                for tensor in (
                    num_accepted_tokens,
                    state_indices,
                    query_start_loc,
                )
            )
            or (request_indices is not None and request_indices.device != device)
            or (block_table is not None and block_table.device != device)
            or (num_computed_tokens is not None and num_computed_tokens.device != device)
        ):
            raise ValueError("KDA RecoverSSM commit inputs must be on the same device")

        prepare_commit_plan(
            num_accepted_tokens,
            state_indices,
            query_start_loc,
            self.commit_lens,
            self.state_commit_lens,
            self.boundary_commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            spec_query_len=self.spec_query_len,
            null_block_id=NULL_BLOCK_ID,
            request_indices=request_indices,
            block_table=block_table,
            num_computed_tokens=num_computed_tokens,
            mamba_block_size=mamba_block_size,
        )
        compact_conv_state(
            self.conv_states[0],
            self.conv_state_base_addrs,
            self.conv_state_block_strides,
            self.conv_state_dim_strides,
            self.conv_state_token_strides,
            state_indices,
            self.commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            conv_history_len=self.conv_history_len,
            align_mode=block_table is not None,
            dim_stride=self.conv_dim_stride,
            null_block_id=NULL_BLOCK_ID,
        )

        num_layers = len(self.checkpoints)
        state_ref = self.checkpoints[0]
        correction_ref = self.correction_caches[0]
        assert correction_ref.dtype == torch.float32
        _, num_heads, value_dim, key_dim = state_ref.shape
        block_k = triton.next_power_of_2(key_dim)
        matrix_element_size = correction_ref.element_size()
        is_a5 = is_950()
        align_mode = block_table is not None
        # Most aligned decode steps do not cross a cache-block boundary. Recover
        # them without boundary matrices; only crossing requests use the full path.
        # Both kernels select requests on-device, without synchronizing graph replay.
        value_tile = RECOVERSSM_VALUE_TILE * 2 if is_a5 else RECOVERSSM_VALUE_TILE
        bytes_per_row = RECOVERSSM_COMMIT_UB_MATRICES * block_k * matrix_element_size
        max_rows = max(1, get_ub_size_bytes() // bytes_per_row - RECOVERSSM_COMMIT_UB_HEADROOM_ROWS)
        value_tile = min(value_tile, 1 << (max_rows.bit_length() - 1))
        block_v = min(triton.next_power_of_2(value_dim), value_tile)
        grid = (triton.cdiv(value_dim, block_v) * num_layers * num_heads * batch,)
        commit_prefix_args = (
            state_ref,
            self.state_base_addrs,
            self.state_block_strides,
            correction_ref,
            self.correction_cache_base_addrs,
            self.correction_cache_block_strides,
            self.kg_caches[0],
            self.kg_cache_base_addrs,
            self.kg_cache_block_strides,
            self.A_log,
            self.dt_bias,
            state_indices,
        )
        commit_suffix_args = (
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            self.lower_bound or 0.0,
            NULL_BLOCK_ID,
            state_ref.stride(1),
            state_ref.stride(2),
            state_ref.stride(3),
            correction_ref.stride(1),
            correction_ref.stride(2),
            correction_ref.stride(3),
            self.kg_caches[0].stride(1),
            self.kg_caches[0].stride(2),
            self.kg_caches[0].stride(3),
            self.A_log.stride(0),
            self.A_log.stride(1),
            self.dt_bias.stride(0),
            self.dt_bias.stride(1),
            self.dt_bias.stride(2),
            state_indices.stride(0),
            num_layers,
        )
        commit_meta = dict(
            K=key_dim,
            V=value_dim,
            BK=block_k,
            BV=block_v,
            NUM_HEADS=num_heads,
            USE_LOWER_BOUND=self.lower_bound is not None,
            decay_base_addrs_ptr=self.decay_base_addrs,
            normalized_key_base_addrs_ptr=self.normalized_key_base_addrs,
            SPEC_QUERY_LEN=self.spec_query_len,
            num_warps=4,
            num_stages=2,
        )
        ordinary_options = {}
        ordinary_meta = commit_meta
        if is_a5:
            grid = (get_vectorcore_num(),)
            ordinary_options = {"batch": batch}
            ordinary_meta = {**commit_meta, "num_stages": 1}
        _commit_kda_state_kernel[grid](
            *commit_prefix_args,
            self.state_commit_lens if align_mode else self.commit_lens,
            *commit_suffix_args,
            **ordinary_meta,
            ALIGN_MODE=False,
            **ordinary_options,
        )
        if align_mode:
            # Boundary snapshots need six matrices per head.
            bytes_per_row = RECOVERSSM_BOUNDARY_COMMIT_UB_MATRICES * block_k * matrix_element_size
            max_rows = max(1, get_ub_size_bytes() // bytes_per_row - RECOVERSSM_COMMIT_UB_HEADROOM_ROWS)
            boundary_tile = min(RECOVERSSM_VALUE_TILE, 1 << (max_rows.bit_length() - 1))
            boundary_block_v = min(triton.next_power_of_2(value_dim), boundary_tile)
            boundary_meta = {**commit_meta, "BV": boundary_block_v}
            boundary_grid = (
                grid if is_a5 else (triton.cdiv(value_dim, boundary_block_v) * num_layers * num_heads * batch,)
            )
            _commit_kda_state_kernel[boundary_grid](
                *commit_prefix_args,
                self.boundary_commit_lens,
                *commit_suffix_args,
                **boundary_meta,
                ALIGN_MODE=True,
                **ordinary_options,
            )


__all__ = [
    "KDARecoverSSMCommitContext",
    "allocate_kda_decay_cache",
    "allocate_kda_verify_caches",
    "kda_recoverssm_verify",
]

BT_LIST_AUTOTUNE = [32, 64, 128]

NUM_WARPS_AUTOTUNE = [4, 8, 16, 32]

RCP_LN2 = 1.4426950408889634

_NORM_MULTIROW_MAX_FEATURES = 512

_KIMI_NORM_SMALL_BATCH_MAX_ROWS = 256

_KIMI_NORM_MEDIUM_BATCH_MAX_ROWS = 768

_KIMI_NORM_SMALL_BATCH_TILE_ROWS = 4

_KIMI_NORM_MEDIUM_BATCH_TILE_ROWS = 16

_NORM_MULTIROW_DEFAULT_TILE_ROWS = 32

_KIMI_NORM_WIDE_FEATURE_THRESHOLD = 256

_KIMI_NORM_WIDE_FEATURE_TILE_ROWS = 16

@triton.heuristics(
    {
        "STORE_RESIDUAL_OUT": lambda args: args["residual_out"] is not None,
        "HAS_RESIDUAL": lambda args: args["residual"] is not None,
        "HAS_WEIGHT": lambda args: args["w"] is not None,
        "HAS_BIAS": lambda args: args["b"] is not None,
    }
)
@triton.jit(do_not_specialize=["T", "Y_ROWS", "eps", "G_ROW_STRIDE", "G_COL_STRIDE"])
def layer_norm_gated_fwd_kernel(
    x,  # pointer to the input
    g,  # pointer to the gate
    y,  # pointer to the output
    w,  # pointer to the weights
    b,  # pointer to the biases
    residual,  # pointer to the residual
    residual_out,  # pointer to the residual
    mean,  # pointer to the mean
    rstd,  # pointer to the 1/std
    eps,  # epsilon to avoid division by zero
    T,  # number of rows in x
    Y_ROWS,  # output capacity, including zero padding
    G_ROW_STRIDE,
    G_COL_STRIDE,
    D: tl.constexpr,  # number of columns in x
    H: tl.constexpr,  # number of heads per token
    PAD_OUTPUT: tl.constexpr,
    PACKED_GATE: tl.constexpr,
    STRIDED_GATE: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    ACTIVATION: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    STORE_RESIDUAL_OUT: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    i_t = tl.program_id(0)

    o_d = tl.arange(0, BD)
    m_d = o_d < D

    rows = i_t * BT + tl.arange(0, BT)
    mask = (rows[:, None] < T) & m_d[None, :]
    offsets = rows[:, None] * D + o_d[None, :]
    b_x = tl.load(x + offsets, mask, other=0).to(tl.float32)
    if HAS_RESIDUAL:
        p_res = tl.make_block_ptr(residual, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
        b_x += tl.load(p_res, boundary_check=(0, 1)).to(tl.float32)
    if STORE_RESIDUAL_OUT:
        p_res_out = tl.make_block_ptr(residual_out, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
        tl.store(p_res_out, b_x.to(p_res_out.dtype.element_ty), boundary_check=(0, 1))
    if not IS_RMS_NORM:
        b_mean = tl.sum(b_x, axis=1) / D
        p_mean = tl.make_block_ptr(mean, (T,), (1,), (i_t * BT,), (BT,), (0,))
        tl.store(p_mean, b_mean.to(p_mean.dtype.element_ty), boundary_check=(0,))
        b_xbar = tl.where(m_d[None, :], b_x - b_mean[:, None], 0.0)
        b_var = tl.sum(b_xbar * b_xbar, axis=1) / D
    else:
        b_xbar = tl.where(m_d[None, :], b_x, 0.0)
        b_var = tl.sum(b_xbar * b_xbar, axis=1) / D
    b_rstd = 1 / tl.sqrt(b_var + eps)

    if STORE_RSTD:
        p_rstd = tl.make_block_ptr(rstd, (T,), (1,), (i_t * BT,), (BT,), (0,))
        tl.store(p_rstd, b_rstd.to(p_rstd.dtype.element_ty), boundary_check=(0,))

    if HAS_WEIGHT:
        b_w = tl.load(w + o_d, mask=m_d).to(tl.float32)
    if HAS_BIAS:
        b_b = tl.load(b + o_d, mask=m_d).to(tl.float32)
    b_x_hat = (b_x - b_mean[:, None]) * b_rstd[:, None] if not IS_RMS_NORM else b_x * b_rstd[:, None]
    b_y = b_x_hat * b_w[None, :] if HAS_WEIGHT else b_x_hat
    if HAS_BIAS:
        b_y = b_y + b_b[None, :]

    # swish/sigmoid output gate
    if PACKED_GATE:
        beta_width = H
        gate_width = H * D
        packed_row_width = beta_width + gate_width + gate_width
        g_rows = (rows // H) * packed_row_width + (rows % H) * D
        g_offsets = g_rows[:, None] + o_d[None, :]
    elif STRIDED_GATE:
        g_offsets = rows[:, None] * G_ROW_STRIDE + o_d[None, :] * G_COL_STRIDE
    else:
        g_offsets = offsets
    b_g = tl.load(g + g_offsets, mask, other=0).to(tl.float32)
    if ACTIVATION == "swish" or ACTIVATION == "silu":
        b_y = b_y * b_g * tl.sigmoid(b_g)
    elif ACTIVATION == "sigmoid":
        b_y = b_y * tl.sigmoid(b_g)

    if PAD_OUTPUT:
        # Input/gate loads stop at T; padded output rows must still be written.
        # Select zero explicitly so NaN weights/bias cannot contaminate padding.
        b_y = tl.where(rows[:, None] < T, b_y, 0.0)
        output_mask = (rows[:, None] < Y_ROWS) & m_d[None, :]
        tl.store(y + offsets, b_y.to(y.dtype.element_ty), output_mask)
    else:
        tl.store(y + offsets, b_y.to(y.dtype.element_ty), mask)


@triton.heuristics(
    {
        "STORE_RESIDUAL_OUT": lambda args: args["residual_out"] is not None,
        "HAS_RESIDUAL": lambda args: args["residual"] is not None,
        "HAS_WEIGHT": lambda args: args["w"] is not None,
        "HAS_BIAS": lambda args: args["b"] is not None,
    }
)
@triton.jit(do_not_specialize=["G_ROW_STRIDE", "G_COL_STRIDE"])
def layer_norm_gated_fwd_kernel1(
    x,  # pointer to the input
    g,  # pointer to the gate
    y,  # pointer to the output
    w,  # pointer to the weights
    b,  # pointer to the biases
    residual,  # pointer to the residual
    residual_out,  # pointer to the residual
    mean,  # pointer to the mean
    rstd,  # pointer to the 1/std
    eps,  # epsilon to avoid division by zero
    G_ROW_STRIDE,
    G_COL_STRIDE,
    D: tl.constexpr,  # number of columns in x
    STRIDED_GATE: tl.constexpr,
    BD: tl.constexpr,
    ACTIVATION: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    STORE_RESIDUAL_OUT: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    i_t = tl.program_id(0)
    x += i_t * D
    y += i_t * D
    if STRIDED_GATE:
        g += i_t * G_ROW_STRIDE
    else:
        g += i_t * D
    if HAS_RESIDUAL:
        residual += i_t * D
    if STORE_RESIDUAL_OUT:
        residual_out += i_t * D

    o_d = tl.arange(0, BD)
    m_d = o_d < D
    b_x = tl.load(x + o_d, mask=m_d, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        b_x += tl.load(residual + o_d, mask=m_d, other=0.0).to(tl.float32)
    if STORE_RESIDUAL_OUT:
        tl.store(residual_out + o_d, b_x, mask=m_d)
    if not IS_RMS_NORM:
        b_mean = tl.sum(b_x, axis=0) / D
        tl.store(mean + i_t, b_mean)
        b_xbar = tl.where(m_d, b_x - b_mean, 0.0)
        b_var = tl.sum(b_xbar * b_xbar, axis=0) / D
    else:
        b_xbar = tl.where(m_d, b_x, 0.0)
        b_var = tl.sum(b_xbar * b_xbar, axis=0) / D
    b_rstd = 1 / tl.sqrt(b_var + eps)
    if rstd is not None:
        tl.store(rstd + i_t, b_rstd)

    if HAS_WEIGHT:
        b_w = tl.load(w + o_d, mask=m_d).to(tl.float32)
    if HAS_BIAS:
        b_b = tl.load(b + o_d, mask=m_d).to(tl.float32)
    b_x_hat = (b_x - b_mean) * b_rstd if not IS_RMS_NORM else b_x * b_rstd
    b_y = b_x_hat * b_w if HAS_WEIGHT else b_x_hat
    if HAS_BIAS:
        b_y = b_y + b_b

    # swish/sigmoid output gate
    if STRIDED_GATE:
        b_g = tl.load(g + o_d * G_COL_STRIDE, mask=m_d, other=0.0).to(tl.float32)
    else:
        b_g = tl.load(g + o_d, mask=m_d, other=0.0).to(tl.float32)
    if ACTIVATION == "swish" or ACTIVATION == "silu":
        b_y = b_y * b_g * tl.sigmoid(b_g)
    elif ACTIVATION == "sigmoid":
        b_y = b_y * tl.sigmoid(b_g)

    # Write output
    tl.store(y + o_d, b_y, mask=m_d)


def layer_norm_gated_fwd(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    activation: str = "swish",
    eps: float = 1e-5,
    residual: torch.Tensor = None,
    out_dtype: torch.dtype = None,
    residual_dtype: torch.dtype = None,
    is_rms_norm: bool = False,
    return_stats: bool = True,
):
    if residual is not None:
        residual_dtype = residual.dtype
    T, D = x.shape
    if residual is not None:
        assert residual.shape == (T, D)
    if weight is not None:
        assert weight.shape == (D,)
    if bias is not None:
        assert bias.shape == (D,)
    # allocate output
    y = x if out_dtype is None else torch.empty_like(x, dtype=out_dtype)
    if residual is not None or (residual_dtype is not None and residual_dtype != x.dtype):
        residual_out = torch.empty(T, D, device=x.device, dtype=residual_dtype)
    else:
        residual_out = None
    mean = torch.empty((T,), dtype=torch.float, device=x.device) if not is_rms_norm else None
    rstd = torch.empty((T,), dtype=torch.float, device=x.device) if return_stats else None
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    # heuristics for number of warps
    strided_gate = g.stride() != (D, 1)

    if D <= _NORM_MULTIROW_MAX_FEATURES:
        BT = min(_NORM_MULTIROW_DEFAULT_TILE_ROWS, next_power_of_2(max(1, T)))
        layer_norm_gated_fwd_kernel[(cdiv(T, BT),)](
            x=x,
            g=g,
            y=y,
            w=weight,
            b=bias,
            residual=residual,
            residual_out=residual_out,
            mean=mean,
            rstd=rstd,
            eps=eps,
            T=T,
            Y_ROWS=T,
            G_ROW_STRIDE=g.stride(0),
            G_COL_STRIDE=g.stride(1),
            D=D,
            H=1,
            PAD_OUTPUT=False,
            PACKED_GATE=False,
            STRIDED_GATE=strided_gate,
            STORE_RSTD=return_stats,
            BD=BD,
            BT=BT,
            ACTIVATION=activation,
            IS_RMS_NORM=is_rms_norm,
            num_warps=4,
        )
    else:
        layer_norm_gated_fwd_kernel1[(T,)](
            x=x,
            g=g,
            y=y,
            w=weight,
            b=bias,
            residual=residual,
            residual_out=residual_out,
            mean=mean,
            rstd=rstd,
            eps=eps,
            G_ROW_STRIDE=g.stride(0),
            G_COL_STRIDE=g.stride(1),
            D=D,
            STRIDED_GATE=strided_gate,
            BD=BD,
            ACTIVATION=activation,
            IS_RMS_NORM=is_rms_norm,
            num_warps=4,
        )
    # residual_out is None if residual is None and residual_dtype == input_dtype
    return y, mean, rstd, residual_out if residual_out is not None else x


def _packed_bfg_row_width(num_heads: int, head_dim: int) -> int:
    # One beta value per head, followed by raw and output gate vectors.
    gate_width = num_heads * head_dim
    return num_heads + gate_width + gate_width


def rms_norm_gated(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    activation: str = "swish",
    residual: torch.Tensor | None = None,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
):
    """Apply gated RMSNorm, optionally zero-padding a caller-owned output.

    For [T,H,D] or [1,T,H,D] inputs, out may have a larger token dimension.
    Only input tokens read x/g; all extra output tokens are explicitly zero.
    Residual and prenorm modes retain the original equal-shape contract.
    """
    x_shape_og = x.shape
    padded_output = out is not None and out.shape != x.shape
    if padded_output:
        if (
            residual is not None
            or prenorm
            or x.ndim not in (3, 4)
            or (x.ndim == 4 and x.shape[0] != 1)
            or out.ndim != x.ndim
            or out.shape[:-3] != x.shape[:-3]
            or out.shape[-2:] != x.shape[-2:]
            or out.shape[-3] < x.shape[-3]
            or not out.is_contiguous()
        ):
            raise ValueError(
                "Padded norm output requires a contiguous token-extended output without residual or prenorm."
            )
    # K3 gates are views into the packed BFG projection. Flattening their
    # token/head dimensions would materialize the projection gaps each layer.
    if (
        residual is None
        and not prenorm
        and x.shape[-1] <= _NORM_MULTIROW_MAX_FEATURES
        and x.ndim in (3, 4)
        and g.ndim in (3, 4)
        and (x.ndim == 3 or x.shape[0] == 1)
        and (g.ndim == 3 or g.shape[0] == 1)
        and x.is_contiguous()
        and (
            g.is_contiguous()
            or (
                g.stride(-1) == 1
                and g.stride(-2) == x.shape[-1]
                and g.stride(-3) == _packed_bfg_row_width(x.shape[-2], x.shape[-1])
            )
        )
    ):
        if g.shape[-3:] != x.shape[-3:]:
            raise ValueError("The norm input and gate must have matching rows and features.")
        if out is not None and (out.dtype != x.dtype or out.device != x.device):
            raise ValueError("The norm output must match the input dtype and device.")
        if out is not None and not out.is_contiguous():
            raise ValueError("Direct norm output must be contiguous.")
        if weight is not None and weight.shape != (x.shape[-1],):
            raise ValueError("The norm weight must match the feature dimension.")
        if bias is not None and bias.shape != (x.shape[-1],):
            raise ValueError("The norm bias must match the feature dimension.")
        y = torch.empty_like(x) if out is None else out
        rows = x.numel() // x.shape[-1]
        output_rows = y.numel() // x.shape[-1]
        if output_rows:
            packed_gate = not g.is_contiguous()
            # Spread small decode batches over the vector cores, while keeping
            # the original per-program row count for chunked prefill.
            if rows <= _KIMI_NORM_SMALL_BATCH_MAX_ROWS:
                block_rows = _KIMI_NORM_SMALL_BATCH_TILE_ROWS
            elif rows <= _KIMI_NORM_MEDIUM_BATCH_MAX_ROWS:
                block_rows = _KIMI_NORM_MEDIUM_BATCH_TILE_ROWS
            else:
                block_rows = _NORM_MULTIROW_DEFAULT_TILE_ROWS
            if x.shape[-1] > _KIMI_NORM_WIDE_FEATURE_THRESHOLD:
                block_rows = min(block_rows, _KIMI_NORM_WIDE_FEATURE_TILE_ROWS)
            layer_norm_gated_fwd_kernel[(cdiv(output_rows, block_rows),)](
                x=x,
                g=g,
                y=y,
                w=weight,
                b=bias,
                residual=None,
                residual_out=None,
                mean=None,
                rstd=None,
                eps=eps,
                T=rows,
                Y_ROWS=output_rows,
                G_ROW_STRIDE=x.shape[-1],
                G_COL_STRIDE=1,
                D=x.shape[-1],
                H=x.shape[-2],
                PAD_OUTPUT=padded_output,
                PACKED_GATE=packed_gate,
                STRIDED_GATE=False,
                STORE_RSTD=False,
                BD=next_power_of_2(x.shape[-1]),
                BT=block_rows,
                ACTIVATION=activation,
                IS_RMS_NORM=True,
                num_warps=4,
            )
        return y
    if out is not None:
        if residual is not None or prenorm:
            raise ValueError("Direct norm output does not support residual or prenorm.")
        if out.dtype != x.dtype or out.device != x.device:
            raise ValueError("The norm output must match the input dtype and device.")
    # reshape input data into 2D tensor
    x = x.contiguous().reshape(-1, x.shape[-1])
    # Unsupported layouts may still need materialization during reshape.
    g = g.reshape(-1, g.shape[-1])
    if residual is not None:
        assert residual.shape == x_shape_og
        residual = residual.contiguous().reshape(-1, residual.shape[-1])
    residual_dtype = residual.dtype if residual is not None else (torch.float if residual_in_fp32 else None)
    y, _, _, residual_out = layer_norm_gated_fwd(
        x=x,
        g=g,
        weight=weight,
        bias=bias,
        activation=activation,
        eps=eps,
        residual=residual,
        out_dtype=x.dtype,  # Preserve the input, as in the v0.26 K3 fused norm gate.
        residual_dtype=residual_dtype,
        is_rms_norm=True,
        return_stats=False,
    )
    y = y.reshape(x_shape_og)
    if out is not None:
        if padded_output:
            out.narrow(-3, 0, x_shape_og[-3]).copy_(y)
            out.narrow(-3, x_shape_og[-3], out.shape[-3] - x_shape_og[-3]).zero_()
        else:
            out.copy_(y)
        return out
    return y if not prenorm else (y, residual_out.reshape(x_shape_og))


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    run_mode: int,
    initial_state_mode: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    output_buffer: torch.Tensor | None = None,
) -> torch.Tensor:
    """Consume GDN metadata and update the caller's [cache, state_len, dim] state."""
    output = None
    if output_buffer is not None:
        output = output_buffer[: x.shape[0]]
        if output.shape != x.shape:
            raise ValueError("Convolution output buffer must cover the input rows and match its feature shape")
    if cache_indices.shape[0] == 0:
        return torch.zeros_like(x) if output is None else output
    kernel_state = conv_state
    # GLM metadata shares a contiguous vector across this group's layers.
    # Standalone callers can still pass a matrix, using its first column.
    kernel_indices = cache_indices[:, 0] if cache_indices.ndim == 2 else cache_indices
    null_block_id = 0
    # AscendC updates page- and row-strided SD states in place. Keep staging
    # for unsupported layouts, such as DS views with strided channels.
    needs_state_copy = conv_state.stride(0) <= 0 or conv_state.stride(1) <= 0 or conv_state.stride(2) != 1
    if needs_state_copy:
        requests = cache_indices.shape[0]
        state_len, dim = conv_state.shape[1:]
        # UPDATE does not recognize PAD_SLOT_ID: a negative null_block_id
        # disables its null-block check. Reserve a non-negative slot after
        # the request rows, keeping packed request zero a valid state.
        null_block_id = requests
        kernel_state = torch.empty((requests + 1, state_len, dim), dtype=conv_state.dtype, device=conv_state.device)
        kernel_indices = torch.empty(requests, dtype=torch.int32, device=cache_indices.device)
        copy_conv_state(conv_state, kernel_state, cache_indices, query_start_loc, kernel_indices, write_back=False)
    kernel_indices = kernel_indices.contiguous()
    if run_mode == 0:
        result = causal_conv1d_fn(
            x,
            weight,
            None,
            conv_states=kernel_state,
            query_start_loc=query_start_loc,
            cache_indices=kernel_indices,
            has_initial_state=initial_state_mode,
            activation="silu",
            pad_slot_id=PAD_SLOT_ID,
            null_block_id=null_block_id,
        )
    else:
        # Metadata resets the shared destination once per step. Standalone
        # callers retain the original zero-initialized padding behavior.
        if output is None:
            output = torch.zeros_like(x)
        result = causal_conv1d_update(
            x,
            kernel_state,
            weight,
            bias=None,
            activation="silu",
            conv_state_indices=kernel_indices,
            num_accepted_tokens=num_accepted_tokens,
            query_start_loc=query_start_loc,
            null_block_id=null_block_id,
            out=output,
        )
    if needs_state_copy:
        copy_conv_state(conv_state, kernel_state, cache_indices, query_start_loc, kernel_indices, write_back=True)
    return result

