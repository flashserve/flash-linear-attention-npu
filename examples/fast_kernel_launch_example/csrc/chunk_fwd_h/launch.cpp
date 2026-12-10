/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "launch.h"
#undef TORCH_MODE
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h_tiling_key.h"
#include "native_kernel_entry.h"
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
#undef GetUserWorkspace

namespace ascend_ops::NativeLaunch {
void LaunchFwdH(const LaunchArguments &a)
{
    using namespace GDN;
    bool launched = Select<30>([&](auto G) {
        return Select<128>([&](auto V) {
            return Select<1>([&](auto GK) {
                return Select<1>([&](auto EXP) {
                    return Select<1>([&](auto FP32) {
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
