/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#ifndef CHUNK_GDN2_FWD_TILING_H
#define CHUNK_GDN2_FWD_TILING_H

#include <cstddef>
#include "../../chunk_gdn2_fwd_prepare/op_host/chunk_gdn2_fwd_prepare_output_mask.h"
#include "register/tilingdata_base.h"

namespace optiling {

// 字段顺序和类型必须与设备侧读取保持一致。
BEGIN_TILING_DATA_DEF(ChunkGdn2FwdTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batch);
TILING_DATA_FIELD_DEF(uint32_t, seqNum);
TILING_DATA_FIELD_DEF(uint32_t, seqLen);
TILING_DATA_FIELD_DEF(uint32_t, qkHeadNum);
TILING_DATA_FIELD_DEF(uint32_t, valueHeadNum);
TILING_DATA_FIELD_DEF(uint32_t, headDim);
TILING_DATA_FIELD_DEF(uint32_t, totalChunks);
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, headsPerPartition);
TILING_DATA_FIELD_DEF(uint32_t, stopStage);
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(float, lowerBound);
TILING_DATA_FIELD_DEF(float, scale);
TILING_DATA_FIELD_DEF(bool, isVarLen);
TILING_DATA_FIELD_DEF(bool, inputSequenceMajor);
TILING_DATA_FIELD_DEF(bool, hasDtBias);
TILING_DATA_FIELD_DEF(bool, hasInitialState);
TILING_DATA_FIELD_DEF(uint64_t, fwdHBase);
TILING_DATA_FIELD_DEF(uint64_t, vWork);
TILING_DATA_FIELD_DEF(uint64_t, vUpdate);
TILING_DATA_FIELD_DEF(uint64_t, kDecay);
TILING_DATA_FIELD_DEF(uint64_t, hWork);
TILING_DATA_FIELD_DEF(uint64_t, numSeq);
TILING_DATA_FIELD_DEF(uint64_t, numChunks);
TILING_DATA_FIELD_DEF(uint64_t, outputScratch);
TILING_DATA_FIELD_DEF(uint64_t, userBytes);
TILING_DATA_FIELD_DEF(uint32_t, valueDim);
TILING_DATA_FIELD_DEF(uint32_t, outputMask);
TILING_DATA_FIELD_DEF(uint32_t, gateMode);
TILING_DATA_FIELD_DEF(bool, normalizeQk);
TILING_DATA_FIELD_DEF(bool, useExp2);
TILING_DATA_FIELD_DEF(bool, hasALog);
TILING_DATA_FIELD_DEF(uint64_t, coreBoundCount);
TILING_DATA_FIELD_DEF_ARR(int64_t, 32, coreTaskBounds);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ChunkGdn2Fwd, ChunkGdn2FwdTilingData)

enum ChunkGdn2FwdInputIndex : size_t {
    PREPARE_INPUT_Q = 0,
    PREPARE_INPUT_K,
    PREPARE_INPUT_V,
    PREPARE_INPUT_G,
    PREPARE_INPUT_B_GATE,
    PREPARE_INPUT_W_GATE,
    PREPARE_INPUT_A_LOG,
    PREPARE_INPUT_DT_BIAS,
    PREPARE_INPUT_CU_SEQLENS,
    PREPARE_INPUT_CHUNK_INDICES,
};

enum ChunkGdn2FwdAttrIndex : size_t {
    PREPARE_ATTR_LAYOUT = 0,
    PREPARE_ATTR_SCALE,
    PREPARE_ATTR_CHUNK_SIZE,
    PREPARE_ATTR_EPSILON,
    PREPARE_ATTR_USE_QK_L2NORM,
    PREPARE_ATTR_USE_GATE,
    PREPARE_ATTR_SAFE_GATE,
    PREPARE_ATTR_LOWER_BOUND,
    PREPARE_ATTR_USE_EXP2,
    PREPARE_ATTR_OUTPUT_MODE,
    PREPARE_ATTR_STOP_STAGE,
    PREPARE_ATTR_USE_BOUNDED_GATE,
};

struct ChunkGdn2FwdCompileInfo {};

} // namespace optiling

#endif // CHUNK_GDN2_FWD_TILING_H
