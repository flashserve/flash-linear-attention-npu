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
 * \file recurrent_gdn2_tiling_key.h
 * \brief Tiling key declaration for `recurrent_gdn2`.
 *
 * KERNEL_MODE encodes the three element types of the fused arithmetic:
 *   bit 2: state dtype  (0 = bf16, 1 = fp32)
 *   bit 1: gate dtype   (0 = bf16, 1 = fp32)   -- g
 *   bit 0: bw dtype     (0 = bf16, 1 = fp32)   -- b and w (host requires b.dtype == w.dtype)
 */
#ifndef __RECURRENT_GDN2_TILING_KEY_H__
#define __RECURRENT_GDN2_TILING_KEY_H__

#ifndef TORCH_MODE
#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(RecurrentGdn2,
    ASCENDC_TPL_UINT_DECL(KERNEL_MODE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST,
        0, 1, 2, 3, 4, 5, 6, 7));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(KERNEL_MODE, ASCENDC_TPL_UI_LIST,
            0, 1, 2, 3, 4, 5, 6, 7)));
#endif

#endif // __RECURRENT_GDN2_TILING_KEY_H__
