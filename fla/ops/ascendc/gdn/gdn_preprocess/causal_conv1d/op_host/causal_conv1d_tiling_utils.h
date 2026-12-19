/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file causal_conv1d_tiling_utils.h
 * \brief CausalConv1d tiling common constants and helpers.
 */

#ifndef CAUSAL_CONV1D_TILING_UTILS_H
#define CAUSAL_CONV1D_TILING_UTILS_H

#include "log/log.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/causal_conv1d_tiling_key.h"

namespace optiling::causal_conv1d_host {

// A6（Ascend960DT / DAV_9201）判定：仅该架构启用本轮的 host tiling 优化策略，
// 其余版本走原 tiling 路径，避免影响 A5 等既有形态。判据与仓库其他算子一致，
// 使用架构枚举而不是 SOC 名称字符串/平台版本枚举。
inline bool IsAscend960DT(gert::TilingContext *context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return false;
    }
    const platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    return platform.GetCurNpuArch() == NpuArch::DAV_9201;
}

constexpr uint32_t X_INDEX = 0;
constexpr uint32_t WEIGHT_INDEX = 1;
constexpr uint32_t BIAS_INDEX = 2;
constexpr uint32_t CONV_STATES_INDEX = 3;
constexpr uint32_t QUERY_START_LOC_INDEX = 4;
constexpr uint32_t CACHE_INDICES_INDEX = 5;
constexpr uint32_t HAS_INITIAL_STATE_INDEX = 6;
constexpr uint32_t NUM_ACCEPTED_TOKENS_INDEX = 7;
constexpr uint32_t QUERY_START_LOC_CPU_INDEX = 8;
constexpr uint32_t CACHE_INDICES_CPU_INDEX = 9;
constexpr uint32_t HAS_INITIAL_STATE_CPU_INDEX = 10;
constexpr uint32_t NUM_ACCEPTED_TOKENS_CPU_INDEX = 11;

constexpr int32_t ATTR_ACTIVATION_INDEX = 0;
constexpr int32_t ATTR_PAD_SLOT_ID_INDEX = 1;
constexpr int32_t ATTR_NULL_BLOCK_ID_INDEX = 2;
constexpr int32_t ATTR_RUN_MODE_INDEX = 3;
constexpr int32_t ATTR_HEAD_NUM_INDEX = 4;
constexpr int32_t ATTR_MAX_QUERY_LEN_INDEX = 5;

constexpr int64_t METADATA_DTYPE_INT64 = 0;
constexpr int64_t METADATA_DTYPE_INT32 = 1;
constexpr int64_t METADATA_DTYPE_BOOL = 2;

struct CausalConv1dCompileInfo {
    uint64_t ubSize = 0;
    uint32_t coreNum = 0;
};

struct CausalConv1dAttrInfo {
    int64_t activationMode = 0;
    int64_t runMode = 0;
    int64_t headNum = 0;
    int64_t maxQueryLen = -1;
    int64_t padSlotId = -1;
    int64_t nullBlockId = 0;
};

struct ResolvedMetadataInputs {
    uint32_t queryStartLocIndex = QUERY_START_LOC_INDEX;
    uint32_t cacheIndicesIndex = CACHE_INDICES_INDEX;
    uint32_t hasInitialStateIndex = HAS_INITIAL_STATE_INDEX;
    uint32_t numAcceptedTokensIndex = NUM_ACCEPTED_TOKENS_INDEX;
    bool queryStartLocUseCpu = false;
    bool cacheIndicesUseCpu = false;
    bool hasInitialStateUseCpu = false;
    bool numAcceptedTokensUseCpu = false;
};

struct DimTileChoice {
    int64_t baseDim = 0;
    int64_t baseDimCnt = 0;
    int64_t gridSize = 0;
};

struct VarlenTokenTileChoice {
    bool enabled = false;
    int64_t tokenBlockSize = 0;
    int64_t tokenBlockCnt = 0;
    int64_t gridSize = 0;
};

constexpr int64_t MAX_FN_TOKEN_SEQ_RANGE_COUNT = 128;

struct FnTokenSeqRangePlan {
    bool enabled = false;
    int64_t rangeCount = 0;
    int64_t tokenTileStartSeq[MAX_FN_TOKEN_SEQ_RANGE_COUNT] = {};
    int64_t tokenTileEndSeq[MAX_FN_TOKEN_SEQ_RANGE_COUNT] = {};
};

struct FnHostPlan {
    DimTileChoice baseDimChoice;
    VarlenTokenTileChoice tokenBlockChoice;
    FnTokenSeqRangePlan tokenSeqRangePlan;
};

constexpr int64_t DIM_ALIGN_BYTES = 32;
constexpr int64_t DIM_ALIGN_ELEMS = DIM_ALIGN_BYTES / kElemBytes;
constexpr int64_t FN_UB_RESERVED_BYTES = 8 * 1024;

inline constexpr uint32_t NormalizeWidthTilingKey(uint32_t runModeKey, int32_t width)
{
    if (runModeKey != CAUSAL_CONV1D_TPL_RUN_MODE_FN) {
        return CAUSAL_CONV1D_TPL_WIDTH_RUNTIME;
    }
    switch (width) {
        case 2:
            return CAUSAL_CONV1D_TPL_WIDTH_2;
        case 3:
            return CAUSAL_CONV1D_TPL_WIDTH_3;
        case 4:
            return CAUSAL_CONV1D_TPL_WIDTH_4;
        default:
            return CAUSAL_CONV1D_TPL_WIDTH_RUNTIME;
    }
}

inline int64_t CeilDivInt64(int64_t x, int64_t y)
{
    return (x + y - 1) / y;
}

inline int64_t AlignDownInt64(int64_t value, int64_t align)
{
    if (align <= 0 || value <= 0) {
        return 0;
    }
    return (value / align) * align;
}

inline int64_t AlignUpInt64(int64_t value, int64_t align)
{
    if (align <= 0 || value <= 0) {
        return 0;
    }
    return CeilDivInt64(value, align) * align;
}

}

#endif
