#ifndef SOLVE_TRI_TILING_KEY_H
#define SOLVE_TRI_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

// A contiguous declaration preserves the existing numeric keys. Only the
// sizes listed in the selections below produce kernel instances.
ASCENDC_TPL_ARGS_DECL(
    SolveTri,
    ASCENDC_TPL_UINT_DECL(CHUNK_SIZE, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_RANGE, 1, 0, 128)
);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#define SOLVE_TRI_CHUNK_SIZES 16, 32, 64, 128
#else
// Key 1 is retained for the legacy runtime-size entry on A2/A3.
#define SOLVE_TRI_CHUNK_SIZES 1, 16, 32, 64, 128
#endif

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_UINT_SEL(CHUNK_SIZE, ASCENDC_TPL_UI_LIST, SOLVE_TRI_CHUNK_SIZES)
    )
);

#undef SOLVE_TRI_CHUNK_SIZES
#endif
