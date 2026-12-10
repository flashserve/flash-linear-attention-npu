/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "launch.h"
#undef TORCH_MODE
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_kernel/chunk_gated_delta_rule_bwd_dhu_struct.h"
#include "kernel_entry.h"
#if defined(__NPU_ARCH__)
#define chunk_gated_delta_rule_bwd_dhu __mix__(1, 2) __schedmode__(1) chunk_gated_delta_rule_bwd_dhu_LaunchDhu_direct
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_kernel/chunk_gated_delta_rule_bwd_dhu.cpp"
#undef chunk_gated_delta_rule_bwd_dhu
#else
template <int D_T_Q, int D_T_G, int V, int USE_GK, bool DO_TOKEN_MAJOR>
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_gated_delta_rule_bwd_dhu_LaunchDhu_direct(
    GM_ADDR q, GM_ADDR k, GM_ADDR w, GM_ADDR d_o, GM_ADDR dv, GM_ADDR g,
    GM_ADDR gk, GM_ADDR h0, GM_ADDR dht, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR dh, GM_ADDR dh0, GM_ADDR dv2, GM_ADDR workspace, GM_ADDR tiling) {}
#endif
#undef GetUserWorkspace

namespace ascend_ops::KdaGdn {
void LaunchDhu(const LaunchArguments &a)
{
    using namespace GDN;
    bool launched = Select<10>([&](auto Q) {
        return Select<10, 30>([&](auto G) {
            return Select<128>([&](auto V) {
                return Select<0, 1>([&](auto GK) {
                    return Select<0>([&](auto DO) {
        if (a.key != GET_TPL_TILING_KEY(decltype(Q)::value, decltype(G)::value, decltype(V)::value, decltype(GK)::value, decltype(DO)::value)) return false;
        chunk_gated_delta_rule_bwd_dhu_LaunchDhu_direct<decltype(Q)::value, decltype(G)::value, decltype(V)::value, decltype(GK)::value, decltype(DO)::value><<<a.blocks, nullptr, a.stream>>>(
        a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
        a.pointers[5], a.pointers[6], a.pointers[7], a.pointers[8], a.pointers[9],
        a.pointers[10], a.pointers[11], a.pointers[12], a.pointers[13], a.pointers[14],
        a.pointers[15]);
        return true;
    });
    });
    });
    });
    });
    if (launched) return;
    throw std::runtime_error("Dhu: unsupported production TilingKey");
}
}
