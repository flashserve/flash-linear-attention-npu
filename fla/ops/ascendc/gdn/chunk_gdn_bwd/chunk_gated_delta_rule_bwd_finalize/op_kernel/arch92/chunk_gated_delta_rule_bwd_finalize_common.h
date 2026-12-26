#ifndef CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_ARCH92_COMMON_H
#define CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_ARCH92_COMMON_H
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 9201
#endif
#include "chunk_gated_delta_rule_bwd_finalize_policy.h"
#include "chunk_gated_delta_rule_bwd_finalize_struct.h"
#include "kernel_operator.h"
namespace GDN::FinalizeArch92 {

constexpr int64_t CHUNK_SIZE_64 = 64;
constexpr int64_t K_SIZE_128 = 128;
constexpr int64_t V_SIZE_128 = 128;
constexpr int64_t UB_ALIGN_BYTES = 32;

__aicore__ inline bool IsSplitGva(const ChunkGatedDeltaRuleBwdFinalizeTilingData &t)
{
    return t.headRatio > 1 && t.taskGroupSize == 1;
}

struct ChunkInfo {
    // 定长模式使用 bIdx 和 batch 内 tokenStart；变长模式的 tokenStart 已经是
    // packed T 上的全局偏移，因此 bIdx 固定为 0。
    int64_t bIdx = 0;
    int64_t tokenStart = 0;
    int64_t chunkLen = 0;
    // h/dh 的第三维索引。定长模式是 batch 内 chunk 编号；变长模式
    // 是 chunk_indices 当前任务对应的两个扁平元素所表示的全局输出 chunk 编号。
    int64_t stateChunkIdx = 0;
    bool valid = false;
};

__aicore__ inline int64_t Min(int64_t lhs, int64_t rhs)
{
    return lhs < rhs ? lhs : rhs;
}

__aicore__ inline void GetChunkInfo(
    int64_t chunkTaskIdx, GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
    const ChunkGatedDeltaRuleBwdFinalizeTilingData &tiling, ChunkInfo &info)
{
    info.valid = false;
    info.stateChunkIdx = 0;
    if (chunkTaskIdx < 0 || chunkTaskIdx >= tiling.totalChunkNum) {
        return;
    }
    if (tiling.isVariable == 0) {
        // 定长任务顺序为 [batch, chunk]。尾 chunk 保存真实 chunkLen，
        // Vector 指令只处理有效 token，不从 GM 读取 padding 区。
        const int64_t bIdx = chunkTaskIdx / tiling.chunkNumForT;
        const int64_t chunkIdx = chunkTaskIdx % tiling.chunkNumForT;
        const int64_t tokenStart = chunkIdx * tiling.chunkSize;
        info.bIdx = bIdx;
        info.tokenStart = tokenStart;
        info.chunkLen = Min(tiling.chunkSize, tiling.T - tokenStart);
        info.stateChunkIdx = chunkIdx;
        info.valid = bIdx < tiling.B && info.chunkLen > 0;
        return;
    }

    // The host enables these paths only after inspecting the actual ValueDepend metadata.
    if (tiling.chunkNumForT > 0) {
        const int64_t seq = chunkTaskIdx / tiling.chunkNumForT;
        const int64_t local = chunkTaskIdx % tiling.chunkNumForT;
        const int64_t length = tiling.T / tiling.seqNum;
        info.bIdx = 0;
        info.tokenStart = seq * length + local * tiling.chunkSize;
        info.chunkLen = Min(tiling.chunkSize, length - local * tiling.chunkSize);
        info.stateChunkIdx = chunkTaskIdx;
        info.valid = seq < tiling.seqNum && info.chunkLen > 0;
        return;
    }
    if (tiling.chunkNumForT == -1) {
        info.bIdx = 0;
        info.tokenStart = chunkTaskIdx * tiling.chunkSize;
        info.chunkLen = Min(tiling.chunkSize, tiling.T - info.tokenStart);
        info.stateChunkIdx = chunkTaskIdx;
        info.valid = info.chunkLen > 0;
        return;
    }

    constexpr int64_t packedModeBase = -2;
    constexpr int64_t packedSequenceLimit = 4;
    constexpr uint32_t prefixLengthBits = 20;
    constexpr uint64_t prefixLengthMask = (uint64_t{1} << prefixLengthBits) - 1;
    if (tiling.chunkNumForT <= packedModeBase && tiling.seqNum <= packedSequenceLimit) {
        // The host has verified canonical pairs. The last length follows from T.
        const uint64_t packedLengths = static_cast<uint64_t>(packedModeBase - tiling.chunkNumForT);
        int64_t localChunk = chunkTaskIdx;
        int64_t seqStart = 0;
        for (int64_t seq = 0; seq < tiling.seqNum; ++seq) {
            const int64_t length = seq + 1 == tiling.seqNum ? tiling.T - seqStart :
                static_cast<int64_t>((packedLengths >> (seq * prefixLengthBits)) & prefixLengthMask);
            const int64_t chunks = length / tiling.chunkSize + (length % tiling.chunkSize != 0);
            if (localChunk < chunks) {
                info.bIdx = 0;
                info.tokenStart = seqStart + localChunk * tiling.chunkSize;
                info.chunkLen = Min(tiling.chunkSize, length - localChunk * tiling.chunkSize);
                info.stateChunkIdx = chunkTaskIdx;
                info.valid = info.chunkLen > 0;
                return;
            }
            localChunk -= chunks;
            seqStart += length;
        }
        return;
    }

    if (cuSeqlens == nullptr || chunkIndices == nullptr) {
        return;
    }
    AscendC::GlobalTensor<int64_t> cu;
    AscendC::GlobalTensor<int64_t> chunks;
    cu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(cuSeqlens));
    chunks.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(chunkIndices));
    // 每个变长任务读取一组 [序列编号, 序列内 chunk 编号]，再换算成所有 stage
    // 共用的 packed token offset。
    const int64_t seqIdx = chunks.GetValue(chunkTaskIdx * 2);
    const int64_t chunkIdx = chunks.GetValue(chunkTaskIdx * 2 + 1);
    if (seqIdx < 0 || seqIdx >= tiling.seqNum || chunkIdx < 0) {
        return;
    }
    const int64_t seqStart = cu.GetValue(seqIdx);
    const int64_t seqEnd = cu.GetValue(seqIdx + 1);
    const int64_t tokenStart = seqStart + chunkIdx * tiling.chunkSize;
    info.bIdx = 0;
    info.tokenStart = tokenStart;
    info.chunkLen = Min(tiling.chunkSize, seqEnd - tokenStart);
    info.stateChunkIdx = chunkTaskIdx;
    info.valid = seqStart >= 0 && seqEnd <= tiling.T && tokenStart >= seqStart && info.chunkLen > 0;
}

template <uint32_t CG = 3>
__aicore__ inline int64_t GetWorkspaceHeadOffset(
    int64_t coreIdx, int64_t windowSerial, int64_t headOffset)
{
    using P = FinalizePolicy<CG>;
    return (coreIdx * P::WORKSPACE_BUFFER_COUNT +
        (windowSerial % P::WINDOW_COUNT) * P::HEAD_COUNT + headOffset) * VECTOR_ELEMS;
}
template <uint32_t CG = 3>
__aicore__ inline uint32_t NextSlot(uint32_t slot)
{
    return (slot + 1U) % CG;
}
template <pipe_t Pipe>
__aicore__ inline void SetReady(FinalizeCvFlag flag)
{
    AscendC::CrossCoreSetFlag<0x4, Pipe>(static_cast<uint16_t>(flag));
}
template <pipe_t Pipe>
__aicore__ inline void WaitReady(FinalizeCvFlag flag)
{
    AscendC::CrossCoreWaitFlag<0x4, Pipe>(static_cast<uint16_t>(flag));
}
} // namespace GDN::FinalizeArch92
#endif
