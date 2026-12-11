/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "chunk_kda_fwd_host_launch.h"
#undef TORCH_MODE
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h_tiling_key.h"
#include "chunk_kda_fwd_kernel_entry.h"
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
    bool launched = Select<0, 1>([&](auto SVF) {
        return Select<0, 1>([&](auto FINAL) {
            return Select<0, 1>([&](auto DENSE) {
                if (a.key != GET_TPL_TILING_KEY(30, 128, true, true, true, decltype(SVF)::value, decltype(FINAL)::value, decltype(DENSE)::value)) return false;
                chunk_fwd_h_LaunchFwdH_direct<30, 128, true, true, true, decltype(SVF)::value, decltype(FINAL)::value, decltype(DENSE)::value><<<a.blocks, nullptr, a.stream>>>(
                    a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3],
                    a.pointers[4], a.pointers[5], a.pointers[6], a.pointers[7],
                    a.pointers[8], a.pointers[9], a.pointers[10], a.pointers[11],
                    a.pointers[12]);
                return true;
            });
        });
    });
    if (launched) return;
    throw std::runtime_error("FwdH: unsupported production TilingKey");
}
}

namespace ascend_ops::NativeLaunch {
void FwdH(const OptionalTensors &inputs, at::TensorList outputs, bool output_final_state, int64_t chunk_size, bool save_new_value, bool use_exp2, bool state_v_first, int64_t logical_batch, int64_t logical_seqlen, int64_t logical_k_heads, int64_t logical_v_heads, int64_t logical_k_dim, int64_t logical_v_dim, at::IntArrayRef seq_chunk_counts, const std::string & layout)
{
    Run("ChunkFwdH", inputs, outputs,
        {{"output_final_state", output_final_state}, {"chunk_size", chunk_size}, {"save_new_value", save_new_value}, {"use_exp2", use_exp2}, {"state_v_first", state_v_first}, {"logical_batch", logical_batch}, {"logical_seqlen", logical_seqlen}, {"logical_k_heads", logical_k_heads}, {"logical_v_heads", logical_v_heads}, {"logical_k_dim", logical_k_dim}, {"logical_v_dim", logical_v_dim}, {"seq_chunk_counts", std::vector<int64_t>(seq_chunk_counts.begin(), seq_chunk_counts.end())}, {"layout", layout.c_str()}},
        LaunchFwdH);
}

}
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("_chunk_fwd_h_direct(Tensor?[] inputs, Tensor(a!)[] outputs, bool output_final_state, int chunk_size, bool save_new_value, bool use_exp2, bool state_v_first, int logical_batch, int logical_seqlen, int logical_k_heads, int logical_v_heads, int logical_k_dim, int logical_v_dim, int[] seq_chunk_counts, str layout) -> ()");
}
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("_chunk_fwd_h_direct", ascend_ops::NativeLaunch::FwdH);
}
