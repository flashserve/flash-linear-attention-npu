/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file chunk_gated_delta_rule_fwd_h.cpp
 * \brief
 */

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/gemm/kernel/gdn_fwd_h_kernel.hpp"
#include "arch35/gemm/kernel/gdn_fwd_h_kernel_preload.hpp"
#else
#include "gemm/kernel/gdn_fwd_h_kernel.hpp"
#include "gemm/kernel/gdn_fwd_h_kernel_preload.hpp"
#endif

#include "lib/matmul_intf.h"

using namespace Catlass;

namespace GDN {

template <typename InputT, typename GT, typename StateT, typename WorkspaceT, typename TileShapes,
          bool kGated, bool scalarGated, bool useExp2>
__aicore__ inline void ChunkGatedDeltaRuleFwdHKernelImpl(GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g, GM_ADDR gk,
                                                         GM_ADDR inital_state, GM_ADDR cu_seqlens,
                                                         GM_ADDR chunk_indices, GM_ADDR h, GM_ADDR v_new,
                                                         GM_ADDR final_state, GM_ADDR tiling, GM_ADDR user)
{
    using GDNFwdHKernel = Catlass::Gemm::Kernel::GDNFwdHKernel<
        InputT, GT, StateT, WorkspaceT, TileShapes, kGated, scalarGated, useExp2>;
    GDNFwdHKernel gdnFwdH;
    gdnFwdH.Init(k, w, u, g, gk, inital_state, cu_seqlens, chunk_indices, h, v_new, final_state, tiling, user);
    gdnFwdH.Process();
}

template <typename InputT, typename GT, typename StateT, typename WorkspaceT, typename TileShapes,
          bool kGated, bool scalarGated, bool useExp2>
__aicore__ inline void ChunkGatedDeltaRuleFwdHKernelPreloadImpl(GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g, GM_ADDR gk,
                                                         GM_ADDR inital_state, GM_ADDR cu_seqlens,
                                                         GM_ADDR chunk_indices, GM_ADDR h, GM_ADDR v_new,
                                                         GM_ADDR final_state, GM_ADDR tiling, GM_ADDR user)
{
    using GDNFwdHKernel = Catlass::Gemm::Kernel::GDNFwdHKernelPreload<
        InputT, GT, StateT, WorkspaceT>;
    GDNFwdHKernel gdnFwdH;
    gdnFwdH.Init(k, w, u, g, inital_state, cu_seqlens, chunk_indices, h, v_new, final_state, tiling, user);
    gdnFwdH.Process();
}

template <typename DataT, typename GateT, typename StateT, typename TileShapes, bool useExp2, int V_DIM>
__aicore__ inline void ChunkGatedDeltaRuleFwdHLaunchTyped(
    GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g, GM_ADDR gk, GM_ADDR inital_state,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR h, GM_ADDR v_new,
                                                         GM_ADDR final_state, GM_ADDR tiling, GM_ADDR user,
                                                         bool useGk, bool useG)
{
    using WorkspaceT = float;
    if (useGk) {
        if (useG) {
            ChunkGatedDeltaRuleFwdHKernelImpl<DataT, GateT, StateT, WorkspaceT, TileShapes, true, true, useExp2>(
                k, w, u, g, gk, inital_state, cu_seqlens, chunk_indices, h, v_new, final_state, tiling, user);
        } else {
            ChunkGatedDeltaRuleFwdHKernelImpl<DataT, GateT, StateT, WorkspaceT, TileShapes, true, false, useExp2>(
                k, w, u, g, gk, inital_state, cu_seqlens, chunk_indices, h, v_new, final_state, tiling, user);
        }
    } else {
        if (V_DIM == 128) {
            ChunkGatedDeltaRuleFwdHKernelPreloadImpl<DataT, GateT, StateT, WorkspaceT, TileShapes, false, true, useExp2>(
                k, w, u, g, gk, inital_state, cu_seqlens, chunk_indices, h, v_new, final_state, tiling, user);
        } else {
            ChunkGatedDeltaRuleFwdHKernelImpl<DataT, GateT, StateT, WorkspaceT, TileShapes, false, true, useExp2>(
                k, w, u, g, gk, inital_state, cu_seqlens, chunk_indices, h, v_new, final_state, tiling, user);
        }
    }
}

template <typename DataT, typename StateT, typename TileShapes, bool useExp2, int V_DIM>
__aicore__ inline void ChunkGatedDeltaRuleFwdHDispatchGate(
    GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g, GM_ADDR gk, GM_ADDR inital_state,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR h, GM_ADDR v_new,
    GM_ADDR final_state, GM_ADDR tiling, GM_ADDR user, int64_t gateDataType,
    bool useGk, bool useG)
{
    constexpr int64_t DTYPE_BF16 = 1;
    constexpr int64_t DTYPE_FP32 = 2;
    // A BF16 K signature admits BF16 and FP32 gates. FP16 K also admits BF16 gates.
    if (gateDataType == DTYPE_FP32) {
        ChunkGatedDeltaRuleFwdHLaunchTyped<DataT, float, StateT, TileShapes, useExp2, V_DIM>(
            k, w, u, g, gk, inital_state, cu_seqlens, chunk_indices, h, v_new,
            final_state, tiling, user, useGk, useG);
    } else if (gateDataType == DTYPE_BF16) {
        ChunkGatedDeltaRuleFwdHLaunchTyped<DataT, bfloat16_t, StateT, TileShapes, useExp2, V_DIM>(
            k, w, u, g, gk, inital_state, cu_seqlens, chunk_indices, h, v_new,
            final_state, tiling, user, useGk, useG);
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201 || !defined(ORIG_DTYPE_K) || ORIG_DTYPE_K != DT_BF16
    } else {
        ChunkGatedDeltaRuleFwdHLaunchTyped<DataT, half, StateT, TileShapes, useExp2, V_DIM>(
            k, w, u, g, gk, inital_state, cu_seqlens, chunk_indices, h, v_new,
            final_state, tiling, user, useGk, useG);
#endif
    }
}

template <typename DataT, typename TileShapes, int V_DIM>
__aicore__ inline void ChunkGatedDeltaRuleFwdHDispatch(GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g, GM_ADDR gk,
                                                       GM_ADDR inital_state, GM_ADDR cu_seqlens,
                                                       GM_ADDR chunk_indices, GM_ADDR h, GM_ADDR v_new,
                                                       GM_ADDR final_state, GM_ADDR tiling, GM_ADDR user)
{
    __gm__ ChunkGatedDeltaRuleFwdHTilingData *__restrict tilingData =
        reinterpret_cast<__gm__ ChunkGatedDeltaRuleFwdHTilingData *__restrict>(tiling);
    bool useGk = tilingData->useGk;
    bool useG = tilingData->useG;
    constexpr int64_t DTYPE_FP32 = 2;
    if constexpr (std::is_same_v<DataT, float>) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if constexpr (V_DIM == 128) {
            ChunkGatedDeltaRuleFwdHKernelPreloadImpl<float, float, float, float, TileShapes, false, true, false>(
                k, w, u, g, gk, inital_state, cu_seqlens, chunk_indices, h, v_new,
                final_state, tiling, user);
        }
#endif
    } else if (tilingData->stateDataType == DTYPE_FP32) {
        ChunkGatedDeltaRuleFwdHDispatchGate<DataT, float, TileShapes, false, V_DIM>(
            k, w, u, g, gk, inital_state, cu_seqlens, chunk_indices, h, v_new,
            final_state, tiling, user, tilingData->gDataType, useGk, useG);
    } else {
        ChunkGatedDeltaRuleFwdHDispatchGate<DataT, DataT, TileShapes, false, V_DIM>(
            k, w, u, g, gk, inital_state, cu_seqlens, chunk_indices, h, v_new,
            final_state, tiling, user, tilingData->gDataType, useGk, useG);
    }
}

} // namespace GDN

extern "C" __global__ __aicore__ void chunk_gated_delta_rule_fwd_h(GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g,
                                                         GM_ADDR gk, GM_ADDR inital_state, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
                                                         GM_ADDR h, GM_ADDR v_new, GM_ADDR final_state,
                                                         GM_ADDR workspace, GM_ADDR tiling)
{
    GM_ADDR user = AscendC::GetUserWorkspace(workspace);

    if (TILING_KEY_IS(1)) {
        KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);
        GDN::ChunkGatedDeltaRuleFwdHDispatch<DTYPE_K, Catlass::Gemm::Kernel::GDNFwdHTileShapes128, 128>(
            k, w, u, g, gk, inital_state, cu_seqlens, chunk_indices, h, v_new, final_state, tiling, user);
    // The Arch22 FP32 preload path requires K=V=128 in both ACLNN and tiling.
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201 || !defined(ORIG_DTYPE_K) || ORIG_DTYPE_K != DT_FLOAT
    } else if (TILING_KEY_IS(2)) {
        KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIC_1_2);
        GDN::ChunkGatedDeltaRuleFwdHDispatch<DTYPE_K, Catlass::Gemm::Kernel::GDNFwdHTileShapes256, 256>(
            k, w, u, g, gk, inital_state, cu_seqlens, chunk_indices, h, v_new, final_state, tiling, user);
#endif
    }
}
