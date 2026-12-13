// 声明两个仅使用 AIV 的 kernel 模式，0 对应 FP32 State，1 对应 BF16 State。

#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(KdaRecoverssmCommitCompactFused,
                      ASCENDC_TPL_UINT_DECL(KERNEL_MODE, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, 0, 1));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
                                     ASCENDC_TPL_UINT_SEL(KERNEL_MODE, ASCENDC_TPL_UI_LIST, 0, 1)));
