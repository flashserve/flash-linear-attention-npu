/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "launch.h"
#undef TORCH_MODE
#include "fla/ops/ascendc/kda/chunk_kda_bwd_prepare/op_kernel/chunk_kda_bwd_prepare_tiling_key.h"
#include "kernel_entry.h"
#if defined(__NPU_ARCH__)
#define chunk_kda_bwd_prepare __mix__(1, 2) __schedmode__(1) chunk_kda_bwd_prepare_LaunchKdaBwdPrepare_direct
#include "fla/ops/ascendc/kda/chunk_kda_bwd_prepare/op_kernel/chunk_kda_bwd_prepare.cpp"
#undef chunk_kda_bwd_prepare
#else
template <uint32_t INPUT_LAYOUT, bool IS_VARIABLE, bool DO_TOKEN_MAJOR>
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_kda_bwd_prepare_LaunchKdaBwdPrepare_direct(
    GM_ADDR aqk, GM_ADDR vNew, GM_ADDR dO, GM_ADDR h,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR dAqk, GM_ADDR dv, GM_ADDR dqRaw,
    GM_ADDR workspace, GM_ADDR tiling) {}
#endif
#undef GetUserWorkspace

namespace ascend_ops::KdaGdn {
void LaunchKdaBwdPrepare(const LaunchArguments &a)
{
    bool launched = Select<0, 2>([&](auto LAYOUT) {
        return Select<0, 1>([&](auto VAR) {
            return Select<0>([&](auto DO) {
        if (a.key != GET_TPL_TILING_KEY(decltype(LAYOUT)::value, decltype(VAR)::value, decltype(DO)::value)) return false;
        chunk_kda_bwd_prepare_LaunchKdaBwdPrepare_direct<decltype(LAYOUT)::value, decltype(VAR)::value, decltype(DO)::value><<<a.blocks, nullptr, a.stream>>>(
        a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
        a.pointers[5], a.pointers[6], a.pointers[7], a.pointers[8], a.pointers[9],
        a.pointers[10]);
        return true;
    });
    });
    });
    if (launched) return;
    throw std::runtime_error("KdaBwdPrepare: unsupported production TilingKey");
}
}
