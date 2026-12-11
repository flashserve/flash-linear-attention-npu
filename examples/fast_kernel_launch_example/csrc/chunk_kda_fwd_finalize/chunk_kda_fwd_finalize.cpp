/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "chunk_kda_fwd.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_tiling_key.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_struct.h"
#if defined(__NPU_ARCH__)
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h"
#endif

using namespace KdaFinalize;

namespace ascend_ops {
namespace ChunkKdaFwdFinalize {

template <bool USE_AIV_INPUT_MOVER>
__global__ __mix__(1, USE_AIV_INPUT_MOVER ? 2 : 0) __schedmode__(1) __aicore__ void chunk_kda_fwd_finalize_kernel(
    GM_ADDR qg_scaled, GM_ADDR aqk, GM_ADDR v_new, GM_ADDR h,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR attn_out,
    GM_ADDR workspace, const KdaFinalize::ChunkKdaFwdFinalizeTilingData tilingData)
{
#if defined(__NPU_ARCH__)
    KdaFinalize::FinalizeArgs args{};
    args.qgScaled = qg_scaled;
    args.aqk = aqk;
    args.vNew = v_new;
    args.h = h;
    args.cuSeqlens = cu_seqlens;
    args.chunkIndices = chunk_indices;
    args.attnOut = attn_out;
    (void)workspace;
    args.tiling.batch = static_cast<uint32_t>(tilingData.batch);
    args.tiling.seqNum = static_cast<uint32_t>(tilingData.seqNum);
    args.tiling.seqLen = static_cast<uint32_t>(tilingData.seqLen);
    args.tiling.valueHeadNum = static_cast<uint32_t>(tilingData.valueHeadNum);
    args.tiling.totalChunks = static_cast<uint32_t>(tilingData.totalChunks);
    args.tiling.usedCoreNum = static_cast<uint32_t>(tilingData.usedCoreNum);
    args.tiling.headsPerPartition = static_cast<uint32_t>(tilingData.headsPerPartition);
    args.tiling.isVarLen = tilingData.isVarLen;
    args.tiling.outputSequenceMajor = tilingData.outputSequenceMajor;
    args.tiling.stateVFirst = tilingData.stateVFirst;

    constexpr bool kUseAivInputMover =
#if __NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201
        USE_AIV_INPUT_MOVER;
#else
        false;
#endif
    KdaFinalize::DispatchFinalize<kUseAivInputMover>(args);
#endif
}

void LaunchChunkKdaFwdFinalize(const ChunkKdaFwdDirect::LaunchArguments &a)
{
    using namespace KdaFinalize;
    KdaFinalize::ChunkKdaFwdFinalizeTilingData tilingData;
    if (a.tilingBytes < sizeof(tilingData)) throw std::runtime_error("invalid Host tiling size");
    std::memcpy(&tilingData, a.tilingData, sizeof(tilingData));
    bool launched = ChunkKdaFwdDirect::SelectTilingKey<0, 1>([&](auto MOVER) {
        if (a.key != GET_TPL_TILING_KEY(decltype(MOVER)::value)) return false;
        chunk_kda_fwd_finalize_kernel<decltype(MOVER)::value><<<a.blocks, nullptr, a.stream>>>(
        a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
        a.pointers[5], a.pointers[6], a.pointers[7], tilingData);
        return true;
    });
    if (launched) return;
    throw std::runtime_error("KdaFwdFinalize: unsupported production TilingKey");
}
void RunChunkKdaFwdFinalizeKernel(const ChunkKdaFwdDirect::OptionalTensors &inputs, at::TensorList outputs, const std::string & output_layout, bool state_v_first)
{
    ChunkKdaFwdDirect::RunKdaKernel("ChunkKdaFwdFinalize", inputs, outputs,
        {{"output_layout", output_layout.c_str()}, {"state_v_first", state_v_first}},
        LaunchChunkKdaFwdFinalize);
}

} // namespace ChunkKdaFwdFinalize
} // namespace ascend_ops
