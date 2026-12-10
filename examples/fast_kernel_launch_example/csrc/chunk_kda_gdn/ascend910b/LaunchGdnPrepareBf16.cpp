/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "launch.h"
#undef TORCH_MODE
#include "kernel_entry.h"
#define DTYPE_Q bfloat16_t
#define DTYPE_BETA bfloat16_t
#define DTYPE_G bfloat16_t
#define DTYPE_A_LOG bfloat16_t
#undef TILING_KEY_VAR
#define TILING_KEY_VAR 22UL
#undef TILING_KEY_IS
#define TILING_KEY_IS(key) ((key) == 22)
#if defined(__NPU_ARCH__)
#define chunk_gated_delta_rule_fwd_prepare __mix__(1, 2) __schedmode__(0) chunk_gated_delta_rule_fwd_prepare_LaunchGdnPrepareBf16_direct
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/op_kernel/chunk_gated_delta_rule_fwd_prepare.cpp"
#undef chunk_gated_delta_rule_fwd_prepare
#else
extern "C" __global__ __mix__(1, 2) __schedmode__(0) __aicore__ void chunk_gated_delta_rule_fwd_prepare_LaunchGdnPrepareBf16_direct(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR g_out, GM_ADDR w_out, GM_ADDR u_out, GM_ADDR a_out,
    GM_ADDR q_hat, GM_ADDR k_hat, GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_eff,
    GM_ADDR workspace, GM_ADDR tiling) {}
#endif
#undef GetUserWorkspace

namespace ascend_ops::KdaGdn {
void LaunchGdnPrepareBf16(const LaunchArguments &a)
{
    if (a.key == 22) {
        chunk_gated_delta_rule_fwd_prepare_LaunchGdnPrepareBf16_direct<<<a.blocks, nullptr, a.stream>>>(
        a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
        a.pointers[5], a.pointers[6], a.pointers[7], a.pointers[8], a.pointers[9],
        a.pointers[10], a.pointers[11], a.pointers[12], a.pointers[13], a.pointers[14],
        a.pointers[15], a.pointers[16], a.pointers[17], a.pointers[18], a.pointers[19]);
        return;
    }
    throw std::runtime_error("GdnPrepareBf16: unsupported production TilingKey");
}
}
