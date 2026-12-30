/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file causal_conv1d_tiling_arch_sel.h
 * \brief Neutral arch hooks for CausalConv1d host tiling.
 */

#ifndef CAUSAL_CONV1D_TILING_ARCH_SEL_H
#define CAUSAL_CONV1D_TILING_ARCH_SEL_H

#include "causal_conv1d_tiling_arch92.h"

namespace optiling::causal_conv1d_host {
namespace CausalConv1dArch {

using arch92::IsRegbaseArch;
using arch92::FnBudgetBytesPerElem;
using arch92::RefineFnBaseDimChoice;

} // namespace CausalConv1dArch
} // namespace optiling::causal_conv1d_host

#endif
