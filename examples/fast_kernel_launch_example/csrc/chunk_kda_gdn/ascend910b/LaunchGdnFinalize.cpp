/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "launch.h"
#undef TORCH_MODE
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/arch22/chunk_gated_delta_rule_bwd_finalize_workspace.h"
#include "kernel_entry.h"
#if defined(__NPU_ARCH__)
#define chunk_gated_delta_rule_bwd_finalize __mix__(1, 2) __schedmode__(1) chunk_gated_delta_rule_bwd_finalize_LaunchGdnFinalize_direct
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/chunk_gated_delta_rule_bwd_finalize.cpp"
#undef chunk_gated_delta_rule_bwd_finalize
#else
template <int D_T_Q, int D_T_G, bool USE_QK_L2NORM, bool USE_BETA_SIGMOID, bool USE_EXP2, bool ENABLE_MHA_OWNER>
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_gated_delta_rule_bwd_finalize_LaunchGdnFinalize_direct(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR v_new, GM_ADDR dO, GM_ADDR du,
    GM_ADDR g, GM_ADDR beta, GM_ADDR h, GM_ADDR dh, GM_ADDR A,
    GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_raw,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dbeta,
    GM_ADDR dg,
    GM_ADDR workspace, GM_ADDR tiling) {}
#endif
#undef GetUserWorkspace

namespace ascend_ops::KdaGdn {
void LaunchGdnFinalize(const LaunchArguments &a)
{
    using namespace GDN::FinalizeArch22;
    bool launched = Select<10>([&](auto Q) {
        return Select<10, 30>([&](auto G) {
            return Select<0>([&](auto NORM) {
                return Select<0>([&](auto SIGMOID) {
                    return Select<0, 1>([&](auto EXP) {
                        return Select<0, 1>([&](auto OWNER) {
        if (a.key != GET_TPL_TILING_KEY(decltype(Q)::value, decltype(G)::value, decltype(NORM)::value, decltype(SIGMOID)::value, decltype(EXP)::value, decltype(OWNER)::value)) return false;
        chunk_gated_delta_rule_bwd_finalize_LaunchGdnFinalize_direct<decltype(Q)::value, decltype(G)::value, decltype(NORM)::value, decltype(SIGMOID)::value, decltype(EXP)::value, decltype(OWNER)::value><<<a.blocks, nullptr, a.stream>>>(
        a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
        a.pointers[5], a.pointers[6], a.pointers[7], a.pointers[8], a.pointers[9],
        a.pointers[10], a.pointers[11], a.pointers[12], a.pointers[13], a.pointers[14],
        a.pointers[15], a.pointers[16], a.pointers[17], a.pointers[18], a.pointers[19],
        a.pointers[20], a.pointers[21], a.pointers[22]);
        return true;
    });
    });
    });
    });
    });
    });
    if (launched) return;
    throw std::runtime_error("GdnFinalize: unsupported production TilingKey");
}
}
