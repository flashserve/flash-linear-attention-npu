/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "chunk_kda_fwd.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h_tiling_key.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h_struct.h"

using namespace GDN;
using ChunkFwdHTilingData = ChunkFwdHPlainTilingData;

#if defined(__NPU_ARCH__)
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h.cpp"
#endif

namespace ascend_ops {
namespace ChunkFwdH {

template <int D_T_G, int V_DIM, bool USE_GK, bool USE_EXP2, bool STATE_FP32,
          bool STATE_V_FIRST, bool STORE_FINAL, bool DENSE_T16>
__global__ __mix__(1, 2) __schedmode__(0) __aicore__ void chunk_fwd_h_kernel(
    GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g, GM_ADDR gk, GM_ADDR initial_state,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR h, GM_ADDR v_new,
    GM_ADDR final_state, GM_ADDR workspace, GM_ADDR tiling)
{
#if defined(__NPU_ARCH__)
    AscendC::SetSysWorkspaceForce(workspace);
#if __NPU_ARCH__ == 9201
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
    GDN::FwdHKernelArgs args{};
    args.k = k;
    args.w = w;
    args.u = u;
    args.g = g;
    args.gk = gk;
    args.initialState = initial_state;
    args.cuSeqlens = cu_seqlens;
    args.chunkIndices = chunk_indices;
    args.h = h;
    args.vNew = v_new;
    args.finalState = final_state;
    args.workspace = AscendC::GetUserWorkspace(workspace);
    __gm__ const ChunkFwdHTilingData *tilingData =
        reinterpret_cast<__gm__ const ChunkFwdHTilingData *>(tiling);
    args.tiling.batch = static_cast<uint32_t>(tilingData->batch);
    args.tiling.seqlen = static_cast<uint32_t>(tilingData->seqlen);
    args.tiling.kNumHead = static_cast<uint32_t>(tilingData->kNumHead);
    args.tiling.vNumHead = static_cast<uint32_t>(tilingData->vNumHead);
    args.tiling.kHeadDim = static_cast<uint32_t>(tilingData->kHeadDim);
    args.tiling.vHeadDim = static_cast<uint32_t>(tilingData->vHeadDim);
    args.tiling.chunkSize = static_cast<uint32_t>(tilingData->chunkSize);
    args.tiling.useInitialState = tilingData->useInitialState;
    args.tiling.storeFinalState = tilingData->storeFinalState;
    args.tiling.isVariedLen = tilingData->isVariedLen;
    args.tiling.layout = tilingData->layout;
    args.tiling.shapeBatch = static_cast<uint32_t>(tilingData->shapeBatch);
    args.tiling.tokenBatch = static_cast<uint32_t>(tilingData->tokenBatch);
    args.tiling.vWorkspaceOffset = static_cast<uint64_t>(tilingData->vWorkspaceOffset);
    args.tiling.vUpdateWorkspaceOffset = static_cast<uint64_t>(tilingData->vUpdateWorkspaceOffset);
    args.tiling.kDecayWorkspaceOffset = static_cast<uint64_t>(tilingData->kDecayWorkspaceOffset);
    args.tiling.hWorkspaceOffset = static_cast<uint64_t>(tilingData->hWorkspaceOffset);
    args.tiling.coreBoundCount = static_cast<uint32_t>(tilingData->coreBoundCount);
    if (args.tiling.coreBoundCount > GDN::FWD_H_MAX_CORE_BOUNDS) {
        args.tiling.coreBoundCount = 0; // malformed table: use uniform partitioning
    }
    args.tiling.coreBoundsGm = tilingData->coreTaskBounds;
    args.tiling.gatedEngine = static_cast<uint32_t>(tilingData->gatedEngine);
    using Traits = GDN::FwdHKernelTraits<
        D_T_G, V_DIM, USE_GK, USE_EXP2, STATE_FP32, STATE_V_FIRST, STORE_FINAL, DENSE_T16>;
    GDN::RunFwdHTyped<typename Traits::GateT, typename Traits::CompilePolicy,
                      Traits::STATE_V_FIRST_VALUE>(args);
#endif
}

void LaunchChunkFwdH(const ChunkKdaFwdDirect::LaunchArguments &a)
{
    using namespace GDN;
    bool launched = ChunkKdaFwdDirect::SelectTilingKey<0, 1>([&](auto SVF) {
        return ChunkKdaFwdDirect::SelectTilingKey<0, 1>([&](auto FINAL) {
            return ChunkKdaFwdDirect::SelectTilingKey<0, 1>([&](auto DENSE) {
                if (a.key != GET_TPL_TILING_KEY(30, 128, true, true, true, decltype(SVF)::value, decltype(FINAL)::value, decltype(DENSE)::value)) return false;
                chunk_fwd_h_kernel<30, 128, true, true, true, decltype(SVF)::value, decltype(FINAL)::value, decltype(DENSE)::value><<<a.blocks, nullptr, a.stream>>>(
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
void RunChunkFwdHKernel(const ChunkKdaFwdDirect::OptionalTensors &inputs, at::TensorList outputs, bool output_final_state, int64_t chunk_size, bool save_new_value, bool use_exp2, bool state_v_first, int64_t logical_batch, int64_t logical_seqlen, int64_t logical_k_heads, int64_t logical_v_heads, int64_t logical_k_dim, int64_t logical_v_dim, at::IntArrayRef seq_chunk_counts, const std::string & layout)
{
    ChunkKdaFwdDirect::RunKdaKernel("ChunkFwdH", inputs, outputs,
        {{"output_final_state", output_final_state}, {"chunk_size", chunk_size}, {"save_new_value", save_new_value}, {"use_exp2", use_exp2}, {"state_v_first", state_v_first}, {"logical_batch", logical_batch}, {"logical_seqlen", logical_seqlen}, {"logical_k_heads", logical_k_heads}, {"logical_v_heads", logical_v_heads}, {"logical_k_dim", logical_k_dim}, {"logical_v_dim", logical_v_dim}, {"seq_chunk_counts", std::vector<int64_t>(seq_chunk_counts.begin(), seq_chunk_counts.end())}, {"layout", layout.c_str()}},
        LaunchChunkFwdH);
}

} // namespace ChunkFwdH
} // namespace ascend_ops
