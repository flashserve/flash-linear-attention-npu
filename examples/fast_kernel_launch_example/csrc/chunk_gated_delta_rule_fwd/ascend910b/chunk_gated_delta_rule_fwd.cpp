// Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License.
#include "../chunk_gated_delta_rule_fwd_direct.h"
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
#define g_tilingDeclareParams g_fwd_h_tilingDeclareParams

#define GDN_FWD_H_TILING_KEY(g, v, gk, exp, fp32, svf, final, dense) \
    (static_cast<uint64_t>(g) |                                      \
     (static_cast<uint64_t>((v) == 128 ? 0 : 1) << 8) |              \
     (static_cast<uint64_t>(gk) << 9) | (static_cast<uint64_t>(exp) << 10) | \
     (static_cast<uint64_t>(fp32) << 11) | (static_cast<uint64_t>(svf) << 12) | \
     (static_cast<uint64_t>(final) << 13) | (static_cast<uint64_t>(dense) << 14))
#define GET_TPL_TILING_KEY(...) GDN_FWD_H_TILING_KEY(__VA_ARGS__)
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h_tiling_key.h"
#undef TORCH_MODE
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h_struct.h"
using ChunkFwdHTilingData = ChunkFwdHPlainTilingData;
#if defined(__NPU_ARCH__)
#define chunk_fwd_h __mix__(1, 2) __schedmode__(0) chunk_fwd_h_direct
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h.cpp"
#undef chunk_fwd_h
#else
template <int D_T_G, int V_DIM, bool USE_GK, bool USE_EXP2, bool STATE_FP32,
          bool STATE_V_FIRST, bool STORE_FINAL, bool DENSE_T16>
__global__ __mix__(1, 2) __schedmode__(0) __aicore__ void chunk_fwd_h_direct(
    GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g, GM_ADDR gk, GM_ADDR initial_state,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR h, GM_ADDR v_new,
    GM_ADDR final_state, GM_ADDR workspace, GM_ADDR tiling)
{
}
#endif

namespace ascend_ops::gdn {
void LaunchFwdH(const LaunchArguments &a)
{
    using namespace GDN;
    bool launched = Select<10, 30>([&](auto gateTag) {
        return Select<128>([&](auto vDimTag) {
            return Select<0, 1>([&](auto useGk) {
                return Select<0, 1>([&](auto useExp2) {
                    return Select<0, 1>([&](auto stateFp32) {
                        return Select<0, 1>([&](auto stateVFirst) {
                            return Select<0, 1>([&](auto storeFinal) {
                                return Select<0, 1>([&](auto denseT16) {
                                    if (a.key != GET_TPL_TILING_KEY(
                                            decltype(gateTag)::value, decltype(vDimTag)::value,
                                            decltype(useGk)::value, decltype(useExp2)::value,
                                            decltype(stateFp32)::value, decltype(stateVFirst)::value,
                                            decltype(storeFinal)::value, decltype(denseT16)::value)) {
                                        return false;
                                    }
                                    chunk_fwd_h_direct<
                                        decltype(gateTag)::value, decltype(vDimTag)::value,
                                        decltype(useGk)::value, decltype(useExp2)::value,
                                        decltype(stateFp32)::value, decltype(stateVFirst)::value,
                                        decltype(storeFinal)::value, decltype(denseT16)::value>
                                        <<<a.blocks, nullptr, a.stream>>>(
                                            a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3],
                                            a.pointers[4], a.pointers[5], a.pointers[6], a.pointers[7],
                                            a.pointers[8], a.pointers[9], a.pointers[10], a.pointers[11],
                                            a.pointers[12]);
                                    return true;
                                });
                            });
                        });
                    });
                });
            });
        });
    });
    if (launched) {
        return;
    }
    throw std::runtime_error("FwdH: unsupported production TilingKey " + std::to_string(a.key));
}
} // namespace ascend_ops::gdn

#undef g_tilingDeclareParams
#undef GET_TPL_TILING_KEY
#define GDN_FWD_O_TILING_KEY(exp, token) \
    (static_cast<uint64_t>(exp) | (static_cast<uint64_t>(token) << 1))
#define GET_TPL_TILING_KEY(...) GDN_FWD_O_TILING_KEY(__VA_ARGS__)

#define g_tilingDeclareParams g_fwd_o_tilingDeclareParams
#define BlockMmadTla GDNFwdO_BlockMmadTla
#define PING_PONG_STAGES GDNFwdO_PING_PONG_STAGES

#define TORCH_MODE
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_o/op_kernel/chunk_fwd_o_tiling_key.h"
#undef TORCH_MODE
#if defined(__NPU_ARCH__)
#define chunk_fwd_o __mix__(1, 2) __schedmode__(0) chunk_fwd_o_direct
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_o/op_kernel/chunk_fwd_o.cpp"
#undef chunk_fwd_o
#undef BlockMmadTla
#undef PING_PONG_STAGES
#else
template <bool USE_EXP2, bool OUTPUT_TOKEN_FIRST>
__global__ __mix__(1, 2) __schedmode__(0) __aicore__ void chunk_fwd_o_direct(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR h,
    GM_ADDR g, GM_ADDR cu_seqlens, GM_ADDR chunk_offsets,
    GM_ADDR o, GM_ADDR workspace, GM_ADDR tiling)
{
}
#endif

namespace ascend_ops::gdn {
void LaunchFwdO(const LaunchArguments &a)
{
    bool launched = Select<0, 1>([&](auto useExp2) {
        return Select<0, 1>([&](auto outputTokenFirst) {
            if (a.key != GET_TPL_TILING_KEY(decltype(useExp2)::value,
                                            decltype(outputTokenFirst)::value)) {
                return false;
            }
            chunk_fwd_o_direct<decltype(useExp2)::value, decltype(outputTokenFirst)::value>
                <<<a.blocks, nullptr, a.stream>>>(
                    a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
                    a.pointers[5], a.pointers[6], a.pointers[7], a.pointers[8], a.pointers[9]);
            return true;
        });
    });
    if (launched) {
        return;
    }
    throw std::runtime_error("FwdO: unsupported production TilingKey " + std::to_string(a.key));
}
} // namespace ascend_ops::gdn

#undef g_tilingDeclareParams
#undef GET_TPL_TILING_KEY

namespace ascend_ops::gdn {
void LaunchGdnPrepareFp32Impl(const LaunchArguments &a);

void LaunchGdnPrepareFp32(const LaunchArguments &a)
{
    if (a.key == 22 || a.key == 0) {
        LaunchGdnPrepareFp32Impl(a);
        return;
    }
    throw std::runtime_error("GdnPrepareFp32: unsupported production TilingKey " + std::to_string(a.key));
}
} // namespace ascend_ops::gdn
