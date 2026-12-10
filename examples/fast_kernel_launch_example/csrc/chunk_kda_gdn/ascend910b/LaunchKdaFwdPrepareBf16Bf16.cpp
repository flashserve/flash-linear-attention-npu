/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "launch.h"
#undef TORCH_MODE
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_runtime_key.h"
#include "kernel_entry.h"
#define CHUNK_KDA_PREPARE_RUNTIME_KEYS
#define DTYPE_G bfloat16_t
#define DTYPE_BETA bfloat16_t
#if defined(__NPU_ARCH__)
#define chunk_kda_fwd_prepare __mix__(1, 2) __schedmode__(1) chunk_kda_fwd_prepare_LaunchKdaFwdPrepareBf16Bf16_direct
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare.cpp"
#undef chunk_kda_fwd_prepare
#else
template <uint32_t NORM_MODE, uint32_t GATE_MODE>
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_kda_fwd_prepare_LaunchKdaFwdPrepareBf16Bf16_direct(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk, GM_ADDR w, GM_ADDR u, GM_ADDR qg,
    GM_ADDR kg, GM_ADDR qg_scaled, GM_ADDR q_hat, GM_ADDR k_hat,
    GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_eff, GM_ADDR workspace,
    GM_ADDR tiling) {}
#endif
#undef GetUserWorkspace

namespace ascend_ops::KdaGdn {
void LaunchKdaFwdPrepareBf16Bf16(const LaunchArguments &a)
{
    using namespace KdaPrepare::RuntimeKey;
    bool launched = Select<0>([&](auto NORM) {
        return Select<0, 1, 2>([&](auto GATE) {
        if (a.key != GET_TPL_TILING_KEY(decltype(NORM)::value, decltype(GATE)::value)) return false;
        chunk_kda_fwd_prepare_LaunchKdaFwdPrepareBf16Bf16_direct<decltype(NORM)::value, decltype(GATE)::value><<<a.blocks, nullptr, a.stream>>>(
        a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
        a.pointers[5], a.pointers[6], a.pointers[7], a.pointers[8], a.pointers[9],
        a.pointers[10], a.pointers[11], a.pointers[12], a.pointers[13], a.pointers[14],
        a.pointers[15], a.pointers[16], a.pointers[17], a.pointers[18], a.pointers[19],
        a.pointers[20], a.pointers[21], a.pointers[22], a.pointers[23]);
        return true;
    });
    });
    if (launched) return;
    throw std::runtime_error("KdaFwdPrepareBf16Bf16: unsupported production TilingKey");
}
}
