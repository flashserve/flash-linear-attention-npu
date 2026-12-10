/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "launch.h"
namespace ascend_ops::NativeLaunch {
void LaunchKdaFwdPrepare(const LaunchArguments &a)
{
    DispatchType(a.inputTypes[3], [&](auto G) {
        DispatchType(a.inputTypes[4], [&](auto B) {
            detail::LaunchKdaFwdPrepareInstance<decltype(G)::value, decltype(B)::value>(a);
        });
    });
}

}
