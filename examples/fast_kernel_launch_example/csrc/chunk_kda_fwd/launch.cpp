/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "launch.h"
namespace ascend_ops::NativeLaunch {
void LaunchKdaFwd(const LaunchArguments &a)
{
    DispatchType(a.inputTypes[4], [&](auto B) {
        detail::LaunchKdaFwdInstance<decltype(B)::value>(a);
    });
}

}
