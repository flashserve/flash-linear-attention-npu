/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file chunk_gated_delta_rule_bwd_dhu_struct.h
 * \brief Shared tiling data for chunk_gated_delta_rule_bwd_dhu.
 */

#ifndef CHUNK_GATED_DELTA_RULE_BWD_DHU_STRUCT_H
#define CHUNK_GATED_DELTA_RULE_BWD_DHU_STRUCT_H

#include <cstdint>
#if __has_include("../../../../kda/chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/contract.h")
#include "../../../../kda/chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/contract.h"
#else
// Offline OPP compilation flattens operator-family directories.
#include "../../chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/contract.h"
#endif

#ifndef TORCH_MODE
#include "ascendc/host_api/tiling/template_argument.h"
#endif

namespace GDN {

namespace DhuArch92 {
constexpr uint32_t SLOT_COUNT = 3;
constexpr uint32_t HEADS_PER_TASK = 3;
constexpr uint32_t VALUE_DIM = 128;
constexpr uint32_t GATE_ELEMENTS = VALUE_DIM;
} // namespace DhuArch92

#define TPL_BF16 10
#define TPL_FP16 20
#define TPL_FP32 30

#ifndef TORCH_MODE
ASCENDC_TPL_ARGS_DECL(ChunkGatedDeltaRuleBwdDhu,
    ASCENDC_TPL_DTYPE_DECL(D_T_Q, TPL_BF16,
        TPL_FP16, TPL_FP32),
    ASCENDC_TPL_DTYPE_DECL(D_T_G, TPL_BF16,
        TPL_FP16,
        TPL_FP32),
    ASCENDC_TPL_UINT_DECL(V, 1, ASCENDC_TPL_UI_LIST, 128, 256),
    ASCENDC_TPL_UINT_DECL(USE_GK, 1, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_BOOL_DECL(DO_TOKEN_MAJOR, 0, 1),
    ASCENDC_TPL_UINT_DECL(GENERAL_PATH, 2, ASCENDC_TPL_UI_LIST, 0, 1, 2),
);

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
#define DHU_MIX_TYPE ASCENDC_TPL_MIX_AIC_1_1
#else
#define DHU_MIX_TYPE ASCENDC_TPL_MIX_AIC_1_2
#endif
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
#define DHU_TOKEN_MAJOR 0
#else
#define DHU_TOKEN_MAJOR 0, 1
#endif

// The required dh0 output distinguishes mixed-state signatures. On Arch22
// these always have FP32 gates, even when optional g/gk use placeholders.
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && defined(ORIG_DTYPE_DH0) && ORIG_DTYPE_DH0 == DT_FLOAT
#define DHU_GATE_TYPES(Q_TYPE) TPL_FP32
#else
#define DHU_GATE_TYPES(Q_TYPE) Q_TYPE, TPL_FP32
#endif
#define DHU_MODEL_SEL(Q_TYPE) \
    ASCENDC_TPL_ARGS_SEL( \
        ASCENDC_TPL_KERNEL_TYPE_SEL(DHU_MIX_TYPE), \
        ASCENDC_TPL_DTYPE_SEL(D_T_Q, Q_TYPE), \
        ASCENDC_TPL_DTYPE_SEL(D_T_G, DHU_GATE_TYPES(Q_TYPE)), \
        ASCENDC_TPL_UINT_SEL(V, ASCENDC_TPL_UI_LIST, 128, 256), \
        ASCENDC_TPL_UINT_SEL(USE_GK, ASCENDC_TPL_UI_LIST, 0, 1), \
        ASCENDC_TPL_BOOL_SEL(DO_TOKEN_MAJOR, DHU_TOKEN_MAJOR), \
        ASCENDC_TPL_UINT_SEL(GENERAL_PATH, ASCENDC_TPL_UI_LIST, 0))

ASCENDC_TPL_SEL(
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201 || !defined(ORIG_DTYPE_Q) || ORIG_DTYPE_Q == DT_BF16
    DHU_MODEL_SEL(TPL_BF16),
#endif
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201 || !defined(ORIG_DTYPE_Q) || ORIG_DTYPE_Q == DT_FLOAT16
    DHU_MODEL_SEL(TPL_FP16),
#endif
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201 || !defined(ORIG_DTYPE_Q) || ORIG_DTYPE_Q == DT_FLOAT
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(DHU_MIX_TYPE),
        ASCENDC_TPL_DTYPE_SEL(D_T_Q, TPL_FP32),
        ASCENDC_TPL_DTYPE_SEL(D_T_G, TPL_FP32),
        ASCENDC_TPL_UINT_SEL(V, ASCENDC_TPL_UI_LIST, 128),
        ASCENDC_TPL_UINT_SEL(USE_GK, ASCENDC_TPL_UI_LIST, 0),
        ASCENDC_TPL_BOOL_SEL(DO_TOKEN_MAJOR, DHU_TOKEN_MAJOR),
        ASCENDC_TPL_UINT_SEL(GENERAL_PATH, ASCENDC_TPL_UI_LIST, 0)),
    // Both general paths encode a BF16 placeholder even though their Q cache is FP32.
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DTYPE_SEL(D_T_Q,TPL_BF16),ASCENDC_TPL_DTYPE_SEL(D_T_G,TPL_FP32),
        ASCENDC_TPL_UINT_SEL(V,ASCENDC_TPL_UI_LIST,128),ASCENDC_TPL_UINT_SEL(USE_GK,ASCENDC_TPL_UI_LIST,1),
        ASCENDC_TPL_BOOL_SEL(DO_TOKEN_MAJOR,0),ASCENDC_TPL_UINT_SEL(GENERAL_PATH,ASCENDC_TPL_UI_LIST,1)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_DTYPE_SEL(D_T_Q,TPL_BF16),ASCENDC_TPL_DTYPE_SEL(D_T_G,TPL_FP32),
        ASCENDC_TPL_UINT_SEL(V,ASCENDC_TPL_UI_LIST,128),ASCENDC_TPL_UINT_SEL(USE_GK,ASCENDC_TPL_UI_LIST,1),
        ASCENDC_TPL_BOOL_SEL(DO_TOKEN_MAJOR,0),ASCENDC_TPL_UINT_SEL(GENERAL_PATH,ASCENDC_TPL_UI_LIST,2)),
#endif
);
#undef DHU_MODEL_SEL
#undef DHU_GATE_TYPES
#undef DHU_TOKEN_MAJOR
#undef DHU_MIX_TYPE
#endif

// Runtime layout codes shared by this operator's host and kernels.
namespace DhuLayout {
enum Layout : int64_t {
    BNSD = 0,
    BSND = 1,
};
} // namespace DhuLayout

struct ChunkGatedDeltaRuleBwdDhuTilingData {
    int64_t layout;
    int64_t B;
    int64_t HK;
    int64_t HV;
    int64_t T;
    int64_t K;
    int64_t V;
    int64_t HRatio;
    int64_t chunkSize;
    int64_t chunkNumForT;
    int64_t totalChunkNum;
    int64_t chunkTaskNum;
    int64_t seqNum;
    int64_t headsPerTask;
    int64_t headWindowNum;
    int64_t taskNum;
    int64_t isVariable;
    int64_t hasDh0;
    int64_t dh0ClearCoreNum;
    int64_t dh0ClearElemsPerCore;
    int64_t dh0ClearTailElems;
    int64_t hasGk;
    int64_t useExp2;
    int64_t stateVFirst;
    int64_t workspaceElemsPerSubBlock;
    int64_t qgWorkspaceOffset;
    int64_t stateWorkspaceOffset;
    int64_t dvStateWorkspaceOffset;
    int64_t termQWorkspaceOffset;
    int64_t dv2WorkspaceOffset;
    int64_t termWWorkspaceOffset;
    int64_t qgWorkspaceElems;
    int64_t stateWorkspaceElems;
    int64_t dvStateWorkspaceElems;
    int64_t termQWorkspaceElems;
    int64_t dv2WorkspaceElems;
    int64_t termWWorkspaceElems;
    int64_t vecRow;
    int64_t stateResident;
    float scale;
    uint8_t dhtFp32;
    uint8_t dh0Fp32;
    KDA::Arch22::Pipeline64::Layout pipeline{};
};

} // namespace GDN

#endif // CHUNK_GATED_DELTA_RULE_BWD_DHU_STRUCT_H
