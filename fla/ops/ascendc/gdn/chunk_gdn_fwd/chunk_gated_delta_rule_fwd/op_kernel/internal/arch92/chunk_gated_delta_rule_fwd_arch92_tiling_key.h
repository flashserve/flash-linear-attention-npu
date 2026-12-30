/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_ARCH92_TILING_KEY_H
#define CHUNK_GATED_DELTA_RULE_FWD_ARCH92_TILING_KEY_H

#if defined(ASCENDC_TPL_PRE)
#include "kernel_type.h"
#endif
#include "ascendc/host_api/tiling/template_argument.h"

// Keep identical ASCENDC_TPL_ARGS_DECL bit layout with arch35 and host tiling
// so GET_TPL_TILING_KEY(GDN_TPL_BF16, 64, DUAL_CONSUMER) matches bit-for-bit across host and device.
#define GDN_TPL_FP16 0
#define GDN_TPL_BF16 1

ASCENDC_TPL_ARGS_DECL(ChunkGatedDeltaRuleFwd,
    ASCENDC_TPL_DTYPE_DECL(D_T_Q, GDN_TPL_FP16, GDN_TPL_BF16),
    ASCENDC_TPL_UINT_DECL(ROUTE, 9, ASCENDC_TPL_UI_LIST, 1, 2, 32, 64, 301),
    ASCENDC_TPL_BOOL_DECL(DUAL_CONSUMER, 0, 1)
);

// Ascend960DT (arch92) compiles native MIX_AIC_1_1 chunk64 template branches:
//   DUAL_CONSUMER = 0: single consumer per chain (1P+1C / 2P+1C)
//   DUAL_CONSUMER = 1: dual consumers per chain (2P+2C, 2 Producers + 2 half-state Consumers)
// FP16 selects a minimal stub (DUAL_CONSUMER = 0) so op_def's FP16 dtype tuples compile
// cleanly while host tiling rejects FP16 on A6.
#if !defined(ORIG_DTYPE_Q) || (ORIG_DTYPE_Q == DT_FLOAT16)
#define GDN_FWD_ARCH92_FP16_SEL \
    ASCENDC_TPL_ARGS_SEL( \
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1), \
        ASCENDC_TPL_DTYPE_SEL(D_T_Q, GDN_TPL_FP16), \
        ASCENDC_TPL_UINT_SEL(ROUTE, ASCENDC_TPL_UI_LIST, 64), \
        ASCENDC_TPL_BOOL_SEL(DUAL_CONSUMER, 0))
#endif
#if !defined(ORIG_DTYPE_Q) || (ORIG_DTYPE_Q == DT_BF16)
#define GDN_FWD_ARCH92_BF16_SEL \
    ASCENDC_TPL_ARGS_SEL( \
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1), \
        ASCENDC_TPL_DTYPE_SEL(D_T_Q, GDN_TPL_BF16), \
        ASCENDC_TPL_UINT_SEL(ROUTE, ASCENDC_TPL_UI_LIST, 64), \
        ASCENDC_TPL_BOOL_SEL(DUAL_CONSUMER, 0, 1))
#endif

#if defined(GDN_FWD_ARCH92_FP16_SEL) && defined(GDN_FWD_ARCH92_BF16_SEL)
ASCENDC_TPL_SEL(GDN_FWD_ARCH92_FP16_SEL, GDN_FWD_ARCH92_BF16_SEL);
#elif defined(GDN_FWD_ARCH92_FP16_SEL)
ASCENDC_TPL_SEL(GDN_FWD_ARCH92_FP16_SEL);
#elif defined(GDN_FWD_ARCH92_BF16_SEL)
ASCENDC_TPL_SEL(GDN_FWD_ARCH92_BF16_SEL);
#endif

#ifdef GDN_FWD_ARCH92_FP16_SEL
#undef GDN_FWD_ARCH92_FP16_SEL
#endif
#ifdef GDN_FWD_ARCH92_BF16_SEL
#undef GDN_FWD_ARCH92_BF16_SEL
#endif

#endif // CHUNK_GATED_DELTA_RULE_FWD_ARCH92_TILING_KEY_H
