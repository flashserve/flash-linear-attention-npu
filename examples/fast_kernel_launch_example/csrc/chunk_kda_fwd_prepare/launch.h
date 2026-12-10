/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#pragma once
#include "native_launch.h"
namespace ascend_ops::NativeLaunch {
void LaunchKdaFwdPrepare(const LaunchArguments &);
namespace detail {
template <int Gate, int Beta>
void LaunchKdaFwdPrepareInstance(const LaunchArguments &);
}
}
