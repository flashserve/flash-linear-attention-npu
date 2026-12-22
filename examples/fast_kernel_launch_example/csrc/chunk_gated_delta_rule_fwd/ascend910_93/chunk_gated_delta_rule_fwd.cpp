/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "../chunk_gated_delta_rule_fwd_direct.h"
#include "kernel_operator.h"
namespace AscendC {
template <class Data>
__aicore__ inline void DirectLoadTiling(GM_ADDR source, Data &target)
{
    GlobalTensor<uint32_t> input;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(source));
    auto *output = reinterpret_cast<uint32_t *>(&target);
    for (uint32_t i = 0; i < sizeof(Data) / sizeof(uint32_t); ++i) output[i] = input.GetValue(i);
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
#define g_tilingDeclareParams g_fwd_h_tilingDeclareParams
/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */

#undef TORCH_MODE
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h_tiling_key.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h_struct.h"
using ChunkFwdHTilingData = ChunkFwdHPlainTilingData;
#if defined(__NPU_ARCH__)
#define chunk_fwd_h __mix__(1, 2) __schedmode__(0) chunk_fwd_h_LaunchFwdH_direct
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h.cpp"
#undef chunk_fwd_h
#else
template <int D_T_G, int V_DIM, bool USE_GK, bool USE_EXP2, bool STATE_FP32,
          bool STATE_V_FIRST, bool STORE_FINAL, bool DENSE_T16>
__global__ __mix__(1, 2) __schedmode__(0) __aicore__ void chunk_fwd_h_LaunchFwdH_direct(
    GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g, GM_ADDR gk, GM_ADDR initial_state,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR h, GM_ADDR v_new,
    GM_ADDR final_state, GM_ADDR workspace, GM_ADDR tiling) {}
#endif

namespace ascend_ops::gdn {
void LaunchFwdH(const LaunchArguments &a)
{
    using namespace GDN;
    bool launched = Select<10, 30>([&](auto G) {
        return Select<128>([&](auto V) {
            return Select<0, 1>([&](auto GK) {
                return Select<0, 1>([&](auto EXP) {
                    return Select<0, 1>([&](auto FP32) {
                        return Select<0, 1>([&](auto SVF) {
                            return Select<0, 1>([&](auto FINAL) {
                                return Select<0, 1>([&](auto DENSE) {
        if (a.key != GET_TPL_TILING_KEY(decltype(G)::value, decltype(V)::value, decltype(GK)::value, decltype(EXP)::value, decltype(FP32)::value, decltype(SVF)::value, decltype(FINAL)::value, decltype(DENSE)::value)) return false;
        chunk_fwd_h_LaunchFwdH_direct<decltype(G)::value, decltype(V)::value, decltype(GK)::value, decltype(EXP)::value, decltype(FP32)::value, decltype(SVF)::value, decltype(FINAL)::value, decltype(DENSE)::value><<<a.blocks, nullptr, a.stream>>>(
        a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
        a.pointers[5], a.pointers[6], a.pointers[7], a.pointers[8], a.pointers[9],
        a.pointers[10], a.pointers[11], a.pointers[12]);
        return true;
    });
    });
    });
    });
    });
    });
    });
    });
    if (launched) return;
    throw std::runtime_error("FwdH: unsupported production TilingKey");
}
}

#undef g_tilingDeclareParams

#define g_tilingDeclareParams g_fwd_o_tilingDeclareParams
/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */

#undef TORCH_MODE
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_o/op_kernel/chunk_fwd_o_tiling_key.h"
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

namespace ascend_ops::gdn {
void LaunchFwdO(const LaunchArguments &a)
{
    bool launched = Select<0, 1>([&](auto EXP) {
        return Select<0, 1>([&](auto TOKEN) {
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

#undef g_tilingDeclareParams

/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */

#undef TORCH_MODE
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

namespace ascend_ops::gdn {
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

/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */

#undef TORCH_MODE
#define DTYPE_Q bfloat16_t
#define DTYPE_BETA float
#define DTYPE_G float
#define DTYPE_A_LOG float
#undef TILING_KEY_VAR
#define TILING_KEY_VAR 22UL
#undef TILING_KEY_IS
#define TILING_KEY_IS(key) ((key) == 22)
#if defined(__NPU_ARCH__)
#define chunk_gated_delta_rule_fwd_prepare __mix__(1, 2) __schedmode__(0) chunk_gated_delta_rule_fwd_prepare_LaunchGdnPrepareFp32_direct
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/op_kernel/chunk_gated_delta_rule_fwd_prepare.cpp"
#undef chunk_gated_delta_rule_fwd_prepare
#else
extern "C" __global__ __mix__(1, 2) __schedmode__(0) __aicore__ void chunk_gated_delta_rule_fwd_prepare_LaunchGdnPrepareFp32_direct(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR g_out, GM_ADDR w_out, GM_ADDR u_out, GM_ADDR a_out,
    GM_ADDR q_hat, GM_ADDR k_hat, GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_eff,
    GM_ADDR workspace, GM_ADDR tiling) {}
#endif

namespace ascend_ops::gdn {
void LaunchGdnPrepareFp32(const LaunchArguments &a)
{
    if (a.key == 22) {
        chunk_gated_delta_rule_fwd_prepare_LaunchGdnPrepareFp32_direct<<<a.blocks, nullptr, a.stream>>>(
        a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
        a.pointers[5], a.pointers[6], a.pointers[7], a.pointers[8], a.pointers[9],
        a.pointers[10], a.pointers[11], a.pointers[12], a.pointers[13], a.pointers[14],
        a.pointers[15], a.pointers[16], a.pointers[17], a.pointers[18], a.pointers[19]);
        return;
    }
    throw std::runtime_error("GdnPrepareBf16: unsupported production TilingKey");
}
}
