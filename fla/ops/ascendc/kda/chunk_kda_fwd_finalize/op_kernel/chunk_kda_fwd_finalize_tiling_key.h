/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#ifndef CHUNK_KDA_FWD_FINALIZE_TILING_KEY_H
#define CHUNK_KDA_FWD_FINALIZE_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

namespace KdaFinalize {

ASCENDC_TPL_ARGS_DECL(
    ChunkKdaFwdFinalize,
    ASCENDC_TPL_BOOL_DECL(USE_AIV_INPUT_MOVER, 0, 1),
    ASCENDC_TPL_BOOL_DECL(P32_PATH, 0, 1),
    ASCENDC_TPL_BOOL_DECL(GENERAL_PATH, 0, 1));

ASCENDC_TPL_SEL(
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201 || !defined(ORIG_DTYPE_QG_SCALED) || \
    ORIG_DTYPE_QG_SCALED != DT_FLOAT
    // key 0: legacy BF16 K128 AIC-only fast path (unchanged).
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
        ASCENDC_TPL_BOOL_SEL(USE_AIV_INPUT_MOVER, 0),
        ASCENDC_TPL_BOOL_SEL(P32_PATH, 0),
        ASCENDC_TPL_BOOL_SEL(GENERAL_PATH, 0)),
#endif
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 2201
    // key 1: A5/A6 AIV input mover (unchanged; host limits to non-arch22).
    ASCENDC_TPL_ARGS_SEL(
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1),
#else
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
#endif
        ASCENDC_TPL_BOOL_SEL(USE_AIV_INPUT_MOVER, 1),
        ASCENDC_TPL_BOOL_SEL(P32_PATH, 0),
        ASCENDC_TPL_BOOL_SEL(GENERAL_PATH, 0)),
#endif
#if !defined(__NPU_ARCH__) || \
    (__NPU_ARCH__ == 2201 && (!defined(ORIG_DTYPE_QG_SCALED) || ORIG_DTYPE_QG_SCALED == DT_FLOAT))
    // Key 2 preserves KV256. Keys 4 and 6 use the generalized FP32 cache path.
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_BOOL_SEL(USE_AIV_INPUT_MOVER, 0),
        ASCENDC_TPL_BOOL_SEL(P32_PATH, 1),
        ASCENDC_TPL_BOOL_SEL(GENERAL_PATH, 0)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_BOOL_SEL(USE_AIV_INPUT_MOVER, 0),
        ASCENDC_TPL_BOOL_SEL(P32_PATH, 0),
        ASCENDC_TPL_BOOL_SEL(GENERAL_PATH, 1)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_BOOL_SEL(USE_AIV_INPUT_MOVER, 0),
        ASCENDC_TPL_BOOL_SEL(P32_PATH, 1),
        ASCENDC_TPL_BOOL_SEL(GENERAL_PATH, 1))
#endif
);

} // namespace KdaFinalize
#endif // CHUNK_KDA_FWD_FINALIZE_TILING_KEY_H
