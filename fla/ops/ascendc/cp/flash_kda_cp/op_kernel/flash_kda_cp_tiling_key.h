// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "ascendc/host_api/tiling/template_argument.h"

namespace FlashKdaCp {
#ifdef FLA_CP_MIX
// G0 requires one gate implementation. Specialize the control flow, not the group budget.
ASCENDC_TPL_ARGS_DECL(FlashKdaCp,
    ASCENDC_TPL_UINT_DECL(Scan, 4, ASCENDC_TPL_UI_LIST, 1, 3, 4, 6, 7, 8, 9),
    ASCENDC_TPL_UINT_DECL(Assisted, 1, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(MultiRootScan, 1, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(Ragged, 1, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(Extended, 2, ASCENDC_TPL_UI_LIST, 0, 1, 2));
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(Scan, ASCENDC_TPL_UI_LIST, 8, 9),
    ASCENDC_TPL_UINT_SEL(Assisted, ASCENDC_TPL_UI_LIST, 0),
    ASCENDC_TPL_UINT_SEL(MultiRootScan, ASCENDC_TPL_UI_LIST, 0),
    ASCENDC_TPL_UINT_SEL(Ragged, ASCENDC_TPL_UI_LIST, 0),
    ASCENDC_TPL_UINT_SEL(Extended, ASCENDC_TPL_UI_LIST, 0, 1, 2)),
ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(Scan, ASCENDC_TPL_UI_LIST, 7),
    ASCENDC_TPL_UINT_SEL(Assisted, ASCENDC_TPL_UI_LIST, 0),
    ASCENDC_TPL_UINT_SEL(MultiRootScan, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_SEL(Ragged, ASCENDC_TPL_UI_LIST, 0),
    ASCENDC_TPL_UINT_SEL(Extended, ASCENDC_TPL_UI_LIST, 0, 1, 2)),
ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(Scan, ASCENDC_TPL_UI_LIST, 1, 3, 4, 6),
                         ASCENDC_TPL_UINT_SEL(Assisted, ASCENDC_TPL_UI_LIST, 0, 1),
                         ASCENDC_TPL_UINT_SEL(MultiRootScan, ASCENDC_TPL_UI_LIST, 0),
                         ASCENDC_TPL_UINT_SEL(Ragged, ASCENDC_TPL_UI_LIST, 0),
    ASCENDC_TPL_UINT_SEL(Extended, ASCENDC_TPL_UI_LIST, 0)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(Scan, ASCENDC_TPL_UI_LIST, 1),
                         ASCENDC_TPL_UINT_SEL(Assisted, ASCENDC_TPL_UI_LIST, 0, 1),
                         ASCENDC_TPL_UINT_SEL(MultiRootScan, ASCENDC_TPL_UI_LIST, 1),
                         ASCENDC_TPL_UINT_SEL(Ragged, ASCENDC_TPL_UI_LIST, 0),
    ASCENDC_TPL_UINT_SEL(Extended, ASCENDC_TPL_UI_LIST, 0)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(Scan, ASCENDC_TPL_UI_LIST, 4, 6),
                         ASCENDC_TPL_UINT_SEL(Assisted, ASCENDC_TPL_UI_LIST, 0, 1),
                         ASCENDC_TPL_UINT_SEL(MultiRootScan, ASCENDC_TPL_UI_LIST, 0),
                         ASCENDC_TPL_UINT_SEL(Ragged, ASCENDC_TPL_UI_LIST, 1),
    ASCENDC_TPL_UINT_SEL(Extended, ASCENDC_TPL_UI_LIST, 0)));
#else
ASCENDC_TPL_ARGS_DECL(FlashKdaCp,
    ASCENDC_TPL_UINT_DECL(Gate, 2, ASCENDC_TPL_UI_LIST, 0, 1, 2),
    ASCENDC_TPL_UINT_DECL(Scan, 3, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4, 6),
    ASCENDC_TPL_UINT_DECL(PrepareHelpers, 4, ASCENDC_TPL_UI_LIST, 0, 4, 8));
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(Gate, ASCENDC_TPL_UI_LIST, 0, 1, 2),
                         ASCENDC_TPL_UINT_SEL(Scan, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3),
                         ASCENDC_TPL_UINT_SEL(PrepareHelpers, ASCENDC_TPL_UI_LIST, 0)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(Gate, ASCENDC_TPL_UI_LIST, 0, 1, 2),
                         ASCENDC_TPL_UINT_SEL(Scan, ASCENDC_TPL_UI_LIST, 1, 2, 3, 4, 6),
                         ASCENDC_TPL_UINT_SEL(PrepareHelpers, ASCENDC_TPL_UI_LIST, 4, 8)));
#endif
} // namespace FlashKdaCp
