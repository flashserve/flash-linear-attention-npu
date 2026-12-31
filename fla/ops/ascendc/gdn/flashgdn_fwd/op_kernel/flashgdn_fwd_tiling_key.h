// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

namespace FlashGdn {
// 保存中间量的实例额外导出 A 并直接消费块内前缀；重算实例按窗准备增量。
ASCENDC_TPL_ARGS_DECL(FlashGdnFwd, ASCENDC_TPL_BOOL_DECL(KEEP_INTERMEDIATES, 0, 1));
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_BOOL_SEL(KEEP_INTERMEDIATES, 0, 1)));
} // namespace FlashGdn
