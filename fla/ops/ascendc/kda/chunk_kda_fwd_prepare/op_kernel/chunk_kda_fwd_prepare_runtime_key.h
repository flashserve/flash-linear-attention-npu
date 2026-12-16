// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "ascendc/host_api/tiling/template_argument.h"
namespace KdaPrepare::RuntimeKey {
ASCENDC_TPL_ARGS_DECL(ChunkKdaFwdPrepare,
 ASCENDC_TPL_UINT_DECL(NORM_MODE,1,ASCENDC_TPL_UI_LIST,0,1),
 ASCENDC_TPL_UINT_DECL(GATE_MODE,3,ASCENDC_TPL_UI_LIST,0,1,2,3,4,5,6));
// BF16 Q is shared by both paths. The Aqk output selects the cache format.
ASCENDC_TPL_SEL(
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201 || !defined(ORIG_DTYPE_AQK) || ORIG_DTYPE_AQK != DT_FLOAT
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_UINT_SEL(NORM_MODE, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(GATE_MODE, ASCENDC_TPL_UI_LIST, 0, 1, 2)),
#endif
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201 || !defined(ORIG_DTYPE_AQK) || ORIG_DTYPE_AQK == DT_FLOAT
    // KV256 requires FP32 gate and beta. Small KV supports all registered pairs.
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201 || \
    ((!defined(ORIG_DTYPE_G) || ORIG_DTYPE_G == DT_FLOAT) && \
    (!defined(ORIG_DTYPE_BETA) || ORIG_DTYPE_BETA == DT_FLOAT))
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_UINT_SEL(NORM_MODE, ASCENDC_TPL_UI_LIST, 1),
        ASCENDC_TPL_UINT_SEL(GATE_MODE, ASCENDC_TPL_UI_LIST, 3, 4)),
#endif
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_UINT_SEL(NORM_MODE, ASCENDC_TPL_UI_LIST, 1),
        ASCENDC_TPL_UINT_SEL(GATE_MODE, ASCENDC_TPL_UI_LIST, 5, 6)),
#endif
);
#if !defined(ASCENDC_TPL_KERNEL) && !defined(ASCENDC_TPL_PRE)
inline uint64_t Encode(uint64_t norm,uint64_t gate){return GET_TPL_TILING_KEY(norm,gate);}
#endif
}
