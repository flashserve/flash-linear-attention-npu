/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "launch.h"
#undef TORCH_MODE
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gdn_bwd_intra/op_kernel/chunk_gdn_bwd_intra_tiling_key.h"
#include "kernel_entry.h"
#if defined(__NPU_ARCH__)
#define chunk_gdn_bwd_intra __mix__(1, 2) __schedmode__(1) chunk_gdn_bwd_intra_LaunchIntra_direct
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gdn_bwd_intra/op_kernel/chunk_gdn_bwd_intra.cpp"
#undef chunk_gdn_bwd_intra
#else
template <uint32_t STRATEGY_KEY, uint32_t G_KEY,
          uint32_t MAIN_KEY, uint32_t GATE_KEY, uint32_t BETA_KEY>
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_gdn_bwd_intra_LaunchIntra_direct(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR a,
    GM_ADDR dO, GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR w, GM_ADDR u,
    GM_ADDR dvLocal, GM_ADDR workspace, GM_ADDR tiling) {}
#endif
#undef GetUserWorkspace

namespace ascend_ops::KdaGdn {
void LaunchIntra(const LaunchArguments &a)
{
    bool launched = Select<0, 1>([&](auto STRATEGY) {
        return Select<0, 1, 2, 3, 4, 5>([&](auto G) {
            return Select<0>([&](auto MAIN) {
                return Select<0, 1>([&](auto GATE) {
                    return Select<0, 1>([&](auto BETA) {
        if (a.key != GET_TPL_TILING_KEY(decltype(STRATEGY)::value, decltype(G)::value, decltype(MAIN)::value, decltype(GATE)::value, decltype(BETA)::value)) return false;
        chunk_gdn_bwd_intra_LaunchIntra_direct<decltype(STRATEGY)::value, decltype(G)::value, decltype(MAIN)::value, decltype(GATE)::value, decltype(BETA)::value><<<a.blocks, nullptr, a.stream>>>(
        a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
        a.pointers[5], a.pointers[6], a.pointers[7], a.pointers[8], a.pointers[9],
        a.pointers[10], a.pointers[11], a.pointers[12], a.pointers[13]);
        return true;
    });
    });
    });
    });
    });
    if (launched) return;
    throw std::runtime_error("Intra: unsupported production TilingKey");
}
}
