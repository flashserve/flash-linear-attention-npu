/** Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause */
#pragma once
#include "kernel_operator.h"
// CANN 9.0 beta uses __NPU_ARCH__=3101 for DAV_C310. The pinned CATLASS
// copy_l0c_to_ub.hpp declares this global config only for __NPU_ARCH__=3510.
// Keep the same UB destination semantics; never substitute the GM config.
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3101
constexpr AscendC::FixpipeConfig CFG_ROW_MAJOR_UB = {
    AscendC::CO2Layout::ROW_MAJOR, true};
#endif
