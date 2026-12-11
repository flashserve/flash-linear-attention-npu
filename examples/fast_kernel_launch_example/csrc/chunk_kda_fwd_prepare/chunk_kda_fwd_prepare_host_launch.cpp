/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "chunk_kda_fwd_host_launch.h"

namespace ascend_ops::NativeLaunch::detail {
template <int Gate, int Beta>
void LaunchKdaFwdPrepareInstance(const LaunchArguments &);
}

// The same source is compiled for registration and private dtype instances.
#if defined(DIRECT_KERNEL_INSTANCE)
#if !defined(CHUNK_KDA_PREPARE_RUNTIME_KEYS)
#undef TORCH_MODE
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_tiling_key.h"
#include "chunk_kda_fwd_kernel_entry.h"
#define DTYPE_G DIRECT_GATE_TYPE
#define DTYPE_BETA DIRECT_BETA_TYPE
#if defined(__NPU_ARCH__)
#define chunk_kda_fwd_prepare __mix__(1, 2) __schedmode__(1) DIRECT_KERNEL_NAME
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare.cpp"
#undef chunk_kda_fwd_prepare
#else
template <int D_T_GATE, int D_T_BETA, uint32_t NORM_MODE, uint32_t BETA_MODE, uint32_t GATE_MODE, bool USE_EXP2, bool SAFE_GATE, uint32_t OUTPUT_MODE>
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void DIRECT_KERNEL_NAME(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk, GM_ADDR w, GM_ADDR u, GM_ADDR qg,
    GM_ADDR kg, GM_ADDR qg_scaled, GM_ADDR q_hat, GM_ADDR k_hat,
    GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_eff, GM_ADDR workspace,
    GM_ADDR tiling) {}
#endif
#undef GetUserWorkspace

namespace ascend_ops::NativeLaunch::detail {
template <>
void LaunchKdaFwdPrepareInstance<DIRECT_GATE_CODE, DIRECT_BETA_CODE>(const LaunchArguments &a)
{
    using namespace KdaPrepare;
    bool launched = Select<0, 1, 2>([&](auto GATE) {
        return Select<0, 1>([&](auto SAFE) {
            return Select<2, 3>([&](auto OUTPUT) {
                if (a.key != GET_TPL_TILING_KEY(DIRECT_GATE_CODE, DIRECT_BETA_CODE, 0, 0, decltype(GATE)::value, true, decltype(SAFE)::value, decltype(OUTPUT)::value)) return false;
                DIRECT_KERNEL_NAME<DIRECT_GATE_CODE, DIRECT_BETA_CODE, 0, 0, decltype(GATE)::value, true, decltype(SAFE)::value, decltype(OUTPUT)::value><<<a.blocks, nullptr, a.stream>>>(
                    a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3],
                    a.pointers[4], a.pointers[5], a.pointers[6], a.pointers[7],
                    a.pointers[8], a.pointers[9], a.pointers[10], a.pointers[11],
                    a.pointers[12], a.pointers[13], a.pointers[14], a.pointers[15],
                    a.pointers[16], a.pointers[17], a.pointers[18], a.pointers[19],
                    a.pointers[20], a.pointers[21], a.pointers[22], a.pointers[23]);
                return true;
            });
        });
    });
    if (launched) return;
    throw std::runtime_error("KdaFwdPrepare: unsupported production TilingKey");
}
}
#else
#undef TORCH_MODE
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_runtime_key.h"
#include "chunk_kda_fwd_kernel_entry.h"
#define DTYPE_G DIRECT_GATE_TYPE
#define DTYPE_BETA DIRECT_BETA_TYPE
#if defined(__NPU_ARCH__)
#define chunk_kda_fwd_prepare __mix__(1, 2) __schedmode__(1) DIRECT_KERNEL_NAME
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare.cpp"
#undef chunk_kda_fwd_prepare
#else
template <uint32_t NORM_MODE, uint32_t GATE_MODE>
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void DIRECT_KERNEL_NAME(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk, GM_ADDR w, GM_ADDR u, GM_ADDR qg,
    GM_ADDR kg, GM_ADDR qg_scaled, GM_ADDR q_hat, GM_ADDR k_hat,
    GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_eff, GM_ADDR workspace,
    GM_ADDR tiling) {}
#endif
#undef GetUserWorkspace

namespace ascend_ops::NativeLaunch::detail {
template <>
void LaunchKdaFwdPrepareInstance<DIRECT_GATE_CODE, DIRECT_BETA_CODE>(const LaunchArguments &a)
{
    using namespace KdaPrepare::RuntimeKey;
    bool launched = Select<0, 1, 2>([&](auto GATE) {
        if (a.key != GET_TPL_TILING_KEY(0, decltype(GATE)::value)) return false;
        DIRECT_KERNEL_NAME<0, decltype(GATE)::value><<<a.blocks, nullptr, a.stream>>>(
            a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3],
            a.pointers[4], a.pointers[5], a.pointers[6], a.pointers[7],
            a.pointers[8], a.pointers[9], a.pointers[10], a.pointers[11],
            a.pointers[12], a.pointers[13], a.pointers[14], a.pointers[15],
            a.pointers[16], a.pointers[17], a.pointers[18], a.pointers[19],
            a.pointers[20], a.pointers[21], a.pointers[22], a.pointers[23]);
        return true;
    });
    if (launched) return;
    throw std::runtime_error("KdaFwdPrepare: unsupported production TilingKey");
}
}
#endif
#else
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

namespace ascend_ops::NativeLaunch {
void KdaFwdPrepare(const OptionalTensors &inputs, at::TensorList outputs, const std::string & layout, double scale, int64_t chunk_size, double epsilon, bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel, bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, bool safe_gate, double lower_bound, bool use_exp2, int64_t output_mode)
{
    ValidateKdaForward(inputs, layout, chunk_size);
    Run("ChunkKdaFwdPrepare", inputs, outputs,
        {{"layout", layout.c_str()}, {"scale", static_cast<float>(scale)}, {"chunk_size", chunk_size}, {"epsilon", static_cast<float>(epsilon)}, {"use_qk_l2norm_in_kernel", use_qk_l2norm_in_kernel}, {"use_gate_in_kernel", use_gate_in_kernel}, {"use_beta_sigmoid_in_kernel", use_beta_sigmoid_in_kernel}, {"allow_neg_eigval", allow_neg_eigval}, {"safe_gate", safe_gate}, {"lower_bound", static_cast<float>(lower_bound)}, {"use_exp2", use_exp2}, {"output_mode", output_mode}},
        LaunchKdaFwdPrepare);
}

}
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("_chunk_kda_fwd_prepare_direct(Tensor?[] inputs, Tensor(a!)[] outputs, str layout, float scale, int chunk_size, float epsilon, bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel, bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, bool safe_gate, float lower_bound, bool use_exp2, int output_mode) -> ()");
}
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("_chunk_kda_fwd_prepare_direct", ascend_ops::NativeLaunch::KdaFwdPrepare);
}
#endif
