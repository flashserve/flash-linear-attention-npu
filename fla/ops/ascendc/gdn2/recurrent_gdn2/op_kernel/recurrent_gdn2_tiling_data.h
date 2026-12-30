/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file recurrent_gdn2_tiling_data.h
 * \brief Tiling data shared by the host tiling and the Ascend 950 kernel.
 */
#ifndef __RECURRENT_GDN2_TILING_DATA_H__
#define __RECURRENT_GDN2_TILING_DATA_H__

#include <cstdint>

namespace RecurrentGdn2 {

constexpr uint32_t GDN2_DIM = 128;
constexpr uint32_t GDN2_STATE_ELEMS = GDN2_DIM * GDN2_DIM;
constexpr uint32_t GDN2_STRIDE_DIMS = 3;

// Bit flags carried by RecurrentGdn2TilingData::flags.
constexpr uint32_t GDN2_FLAG_VARLEN = 1u << 0;         // 3D TND (or 4D + cu_seqlens) input.
constexpr uint32_t GDN2_FLAG_HAS_SIDX = 1u << 1;       // ssm_state_indices provided.
constexpr uint32_t GDN2_FLAG_HAS_ACCEPTED = 1u << 2;   // num_accepted_tokens provided.
constexpr uint32_t GDN2_FLAG_HAS_CU = 1u << 3;         // cu_seqlens provided.
constexpr uint32_t GDN2_FLAG_HAS_DT_BIAS = 1u << 4;    // dt_bias provided.
constexpr uint32_t GDN2_FLAG_HAS_A_LOG = 1u << 5;      // A_log provided.
constexpr uint32_t GDN2_FLAG_QK_L2NORM = 1u << 6;      // use_qk_l2norm_in_kernel.
constexpr uint32_t GDN2_FLAG_GATE = 1u << 7;           // use_gate_in_kernel.
constexpr uint32_t GDN2_FLAG_BW_SIGMOID = 1u << 8;     // use_bw_sigmoid_in_kernel.
constexpr uint32_t GDN2_FLAG_ALLOW_NEG = 1u << 9;      // allow_neg_eigval (b *= 2).
constexpr uint32_t GDN2_FLAG_LOWER_BOUND = 1u << 10;   // lower_bound in [-5, 0).
constexpr uint32_t GDN2_FLAG_OUTPUT_FINAL = 1u << 11;  // output_final_state.
constexpr uint32_t GDN2_FLAG_INPLACE_FINAL = 1u << 12; // inplace_final_state.
constexpr uint32_t GDN2_FLAG_STATE_V_FIRST = 1u << 13; // state layout [..., V, K].
constexpr uint32_t GDN2_FLAG_SIDX_INT64 = 1u << 14;    // ssm_state_indices is int64.
constexpr uint32_t GDN2_FLAG_CU_INT64 = 1u << 15;      // cu_seqlens is int64.
constexpr uint32_t GDN2_FLAG_ACCEPTED_INT64 = 1u << 16; // num_accepted_tokens is int64.
constexpr uint32_t GDN2_FLAG_DT_BIAS_BF16 = 1u << 17;  // dt_bias is bfloat16.
constexpr uint32_t GDN2_FLAG_HAS_INIT_STATE = 1u << 18; // initial_state provided (else zero init in UB).

struct RecurrentGdn2TilingData {
    uint32_t batchSize;      // number of sequences (N).
    uint32_t totalTokens;    // T_total for varlen, B * T for fixed 4D.
    uint32_t fixedSeqLen;    // T for fixed 4D, 0 for varlen.
    uint32_t keyHeads;       // HK.
    uint32_t valueHeads;     // HV.
    uint32_t stateSlots;     // state pool capacity (shape[0] of state).
    uint32_t sidxWidth;      // 0 for 1D ssm_state_indices, >0 for 2D [N, width].
    uint32_t vectorCoreNum;  // used AIV cores.
    uint32_t taskCount;      // batchSize * valueHeads.
    uint32_t flags;
    uint64_t qStrides[GDN2_STRIDE_DIMS];  // {batch, token, head}
    uint64_t kStrides[GDN2_STRIDE_DIMS];
    uint64_t vStrides[GDN2_STRIDE_DIMS];
    uint64_t gStrides[GDN2_STRIDE_DIMS];
    uint64_t bStrides[GDN2_STRIDE_DIMS];
    uint64_t wStrides[GDN2_STRIDE_DIMS];
    uint64_t stateStrides[4];             // {slot, head, row, col} of initial_state
    uint64_t stateOutStrides[4];          // {slot, head, row, col} of the in-place state output
    uint64_t finalStateStrides[4];        // {slot, head, row, col} of final_state
    float scale;
    float lowerBound;
};

} // namespace RecurrentGdn2

#endif // __RECURRENT_GDN2_TILING_DATA_H__
