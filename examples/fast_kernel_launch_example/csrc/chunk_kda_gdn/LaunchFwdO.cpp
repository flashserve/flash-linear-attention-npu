/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "launch.h"
#undef TORCH_MODE
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_o/op_kernel/chunk_fwd_o_tiling_key.h"
#include "kernel_entry.h"
#if defined(__NPU_ARCH__)
#define chunk_fwd_o __mix__(1, 2) __schedmode__(0) chunk_fwd_o_LaunchFwdO_direct
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_o/op_kernel/chunk_fwd_o.cpp"
#undef chunk_fwd_o
#else
template <bool USE_EXP2, bool OUTPUT_TOKEN_FIRST>
__global__ __mix__(1, 2) __schedmode__(0) __aicore__ void chunk_fwd_o_LaunchFwdO_direct(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR h,
                                                   GM_ADDR g, GM_ADDR cu_seqlens, GM_ADDR chunk_offsets,
                                                   GM_ADDR o, GM_ADDR workspace, GM_ADDR tiling) {}
#endif
#undef GetUserWorkspace

namespace ascend_ops::KdaGdn {
void LaunchFwdO(const LaunchArguments &a)
{
    bool launched = Select<0, 1>([&](auto EXP) {
        return Select<1>([&](auto TOKEN) {
        if (a.key != GET_TPL_TILING_KEY(decltype(EXP)::value, decltype(TOKEN)::value)) return false;
        chunk_fwd_o_LaunchFwdO_direct<decltype(EXP)::value, decltype(TOKEN)::value><<<a.blocks, nullptr, a.stream>>>(
        a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
        a.pointers[5], a.pointers[6], a.pointers[7], a.pointers[8], a.pointers[9]);
        return true;
    });
    });
    if (launched) return;
    throw std::runtime_error("FwdO: unsupported production TilingKey");
}
}
