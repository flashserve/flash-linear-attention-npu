/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#pragma once
#include "kernel_operator.h"

// Compile the production global entry as an ordinary Ascend C launch target.
// Its workspace accessor must install the system workspace, as required for
// <<<>>> launch (the ACLNN launch runtime normally performs this setup).
namespace AscendC {
template <class Data>
__aicore__ inline void DirectLoadTiling(GM_ADDR source, Data &target)
{
    static_assert(sizeof(Data) % sizeof(uint32_t) == 0);
    GlobalTensor<uint32_t> input;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(source));
    auto *output = reinterpret_cast<uint32_t *>(&target);
    for (uint32_t i = 0; i < sizeof(Data) / sizeof(uint32_t); ++i) {
        output[i] = input.GetValue(i);
    }
}
__aicore__ inline GM_ADDR DirectUserWorkspace(GM_ADDR workspace)
{
    SetSysWorkspaceForce(workspace);
    return GetUserWorkspace(workspace);
}
}
#define GetUserWorkspace DirectUserWorkspace
#define GET_TILING_DATA_WITH_STRUCT(Type, variable, address) \
    Type variable; AscendC::DirectLoadTiling(address, variable)
#undef TORCH_MODE
