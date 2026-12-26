// Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License.
#include "chunk_gated_delta_rule_fwd_direct.h"
#include "kernel_operator.h"

#include <stdexcept>
#include <string>

namespace AscendC {
template <class Data>
__aicore__ inline void DirectLoadTiling(GM_ADDR source, Data &target)
{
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
} // namespace AscendC

#define GetUserWorkspace DirectUserWorkspace
#define GET_TILING_DATA_WITH_STRUCT(Type, variable, address) \
    Type variable;                                           \
    AscendC::DirectLoadTiling(address, variable)
#undef TORCH_MODE
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
#define DTYPE_Q bfloat16_t
#define DTYPE_BETA float
#define DTYPE_G float
#define DTYPE_A_LOG float
#define TILING_KEY_VAR 22UL
#define TILING_KEY_IS(key) ((key) == 22)
#else
#define DTYPE_Q bfloat16_t
#define DTYPE_BETA float
#define DTYPE_G float
#define DTYPE_A_LOG float
#define TILING_KEY_VAR 0UL
#define TILING_KEY_IS(key) ((key) == 0)
#endif
#if defined(__NPU_ARCH__)
#define chunk_gated_delta_rule_fwd_prepare __mix__(1, 2) __schedmode__(0) chunk_gated_delta_rule_fwd_prepare_fp32_direct
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/op_kernel/chunk_gated_delta_rule_fwd_prepare.cpp"
#undef chunk_gated_delta_rule_fwd_prepare
#else
extern "C" __global__ __mix__(1, 2) __schedmode__(0) __aicore__ void chunk_gated_delta_rule_fwd_prepare_fp32_direct(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR g_out, GM_ADDR w_out, GM_ADDR u_out, GM_ADDR a_out,
    GM_ADDR q_hat, GM_ADDR k_hat, GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_eff,
    GM_ADDR workspace, GM_ADDR tiling)
{
}
#endif

namespace ascend_ops::gdn {
void LaunchGdnPrepareFp32Impl(const LaunchArguments &a)
{
    if (a.key == 22 || a.key == 0) {
        chunk_gated_delta_rule_fwd_prepare_fp32_direct<<<a.blocks, nullptr, a.stream>>>(
            a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
            a.pointers[5], a.pointers[6], a.pointers[7], a.pointers[8], a.pointers[9],
            a.pointers[10], a.pointers[11], a.pointers[12], a.pointers[13], a.pointers[14],
            a.pointers[15], a.pointers[16], a.pointers[17], a.pointers[18], a.pointers[19]);
        return;
    }
    throw std::runtime_error("GdnPrepareFp32: unsupported production TilingKey " + std::to_string(a.key));
}
} // namespace ascend_ops::gdn
