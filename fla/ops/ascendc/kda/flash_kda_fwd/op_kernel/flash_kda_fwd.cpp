/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "flash_kda_fwd_tiling_key.h"
#include "arch22/flash_kda_fwd_kernel.h"
#include "arch22/flash_kda_fwd_small_bh.h"

template <bool SAVE_CACHE, bool GENERAL_GATE, bool SMALL_BH>
__global__ __aicore__ void flash_kda_fwd(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR initialState,
                                         GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cuSeqlens, GM_ADDR seqused, GM_ADDR attn,
                                         GM_ADDR finalState, GM_ADDR chunkStates, GM_ADDR aqk, GM_ADDR akk, GM_ADDR w,
                                         GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR vNew, GM_ADDR gCumsum,
                                         GM_ADDR qNorm, GM_ADDR qRstd, GM_ADDR kNorm, GM_ADDR kRstd,
                                         GM_ADDR betaActivated, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(FlashKdaFwdArch22::FlashKdaFwdTilingData);
    GET_TILING_DATA_WITH_STRUCT(FlashKdaFwdArch22::FlashKdaFwdTiling, header, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if constexpr (SMALL_BH && !SAVE_CACHE && !GENERAL_GATE) {
        FlashKdaFwdArch22::RunFlashKdaFwdSmallBhKernel(
            header, reinterpret_cast<__gm__ FlashKdaFwdArch22::FlashKdaFwdTilingData *>(tiling),
            AscendC::GetUserWorkspace(workspace), q, k, v, g, beta, initialState, aLog, dtBias, attn, finalState);
    } else {
        FlashKdaFwdArch22::RunFlashKdaFwdKernel<SAVE_CACHE, GENERAL_GATE>(
            header, reinterpret_cast<__gm__ FlashKdaFwdArch22::FlashKdaFwdTilingData *>(tiling),
            AscendC::GetUserWorkspace(workspace), q, k, v, g, beta, initialState, aLog, dtBias, attn, finalState,
            chunkStates, aqk, akk, w, u, qg, kg, vNew, gCumsum, qNorm, qRstd, kNorm, kRstd, betaActivated);
    }
}
