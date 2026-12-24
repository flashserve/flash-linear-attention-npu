// Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License.
#ifndef CHUNK_KDA_FWD_TILING_PROCESSOR_H
#define CHUNK_KDA_FWD_TILING_PROCESSOR_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include "arch35/chunk_kda_fwd_tiling_impl.h"

struct alignas(8) ChunkKdaFwdPlainTilingData {
    int64_t batch;
    int64_t seqNum;
    int64_t qHeadNum;
    int64_t vHeadNum;
    int64_t seqlen;
    int64_t kHeadDim;
    int64_t vHeadDim;
    int64_t chunkSize;
    int64_t totalChunks;
    int64_t inputRank;
    float scale;
    float lowerBound;
    bool hasInitialState;
    bool isVarLen;
    bool safeGate;
    bool inputSequenceMajor;
    bool useGateInKernel;
    bool hasALog;
    bool hasDtBias;
    bool computeGateInPrepare;
    bool fusePostWu;
    bool fusePostWuIntoFwdH;
    bool useDenseFwdH;
    bool storeFinalState;
    bool storeGk;
    bool storeW;
    bool storeU;
    bool storeQG;
    bool storeKg;
    bool storeVNew;
    bool storeH;
    int64_t stage;
    int64_t gateDataType;
    int64_t gateUsedCoreNum;
    int64_t prepareUsedCoreNum;
    int64_t postWuUsedCoreNum;
    int64_t outputUsedCoreNum;
    int64_t gkStorageOffset;
    int64_t finalStateStorageOffset;
    int64_t wStorageOffset;
    int64_t uStorageOffset;
    int64_t qgStorageOffset;
    int64_t kgStorageOffset;
    int64_t vNewStorageOffset;
    int64_t hStorageOffset;
    int64_t qgScaledOffset;
    int64_t prepareAqkFp32Offset;
    int64_t prepareAkkFp32Offset;
    int64_t prepareScratchOffset;
    int64_t postWuScratchOffset;
    int64_t outputScratchOffset;
    int64_t fwdHWorkspaceBaseOffset;
    int64_t vWorkspaceOffset;
    int64_t vUpdateWorkspaceOffset;
    int64_t kDecayWorkspaceOffset;
    int64_t hWorkspaceOffset;
    int64_t numSeqWorkspaceOffset;
    int64_t numChunksWorkspaceOffset;
};

namespace optiling {
struct ChunkKdaFwdTilingContext {
    int64_t rank = 0;
    int64_t batch = 0;
    int64_t seqlen = 0;
    int64_t qHeads = 0;
    int64_t vHeads = 0;
    int64_t kDim = 0;
    int64_t vDim = 0;
    bool sequenceMajor = false;
    int64_t seqNum = 0;
    int64_t totalChunks = 0;
    int64_t chunkSize = 64;
    int64_t stage = -1;
    float scale = 1.0f;
    float lowerBound = -5.0f;
    bool isVarLen = false;
    bool safeGate = false;
    bool useGateInKernel = false;
    bool hasALog = false;
    bool hasDtBias = false;
    bool hasInitialState = false;
    bool storeFinalState = false;
    bool storeGk = false;
    bool storeW = false;
    bool storeU = false;
    bool storeQG = false;
    bool storeKg = false;
    bool storeVNew = false;
    bool storeH = false;
    bool qIsBf16 = false;
    bool qIsFp32 = false;
    bool gIsBf16 = false;
    bool gIsFp32 = false;
    bool isAscend950 = false;
    uint32_t aicCoreNum = 0;
    size_t libApiWorkspaceBytes = 0;
};

class ChunkKdaFwdTilingProcessor {
public:
    explicit ChunkKdaFwdTilingProcessor(const ChunkKdaFwdTilingContext &ctx) : ctx_(ctx) {}

    bool Process(::ChunkKdaFwdPlainTilingData &tiling, uint32_t &blocks,
                 size_t &workspaceBytes, uint64_t &tilingKey) const
    {
        const auto &shape = ctx_;
        const auto seqNum = ctx_.seqNum;
        const auto totalChunks = ctx_.totalChunks;
        const auto chunkSize = ctx_.chunkSize;
        const auto stage = ctx_.stage;
        const auto scale = ctx_.scale;
        const auto lowerBound = ctx_.lowerBound;
        const auto isVarLen = ctx_.isVarLen;
        const auto safeGate = ctx_.safeGate;
        const auto useGateInKernel = ctx_.useGateInKernel;
        const auto hasALog = ctx_.hasALog;
        const auto hasDtBias = ctx_.hasDtBias;
        const auto hasInitialState = ctx_.hasInitialState;
        const auto storeFinalState = ctx_.storeFinalState;
        const auto storeGk = ctx_.storeGk;
        const auto storeW = ctx_.storeW;
        const auto storeU = ctx_.storeU;
        const auto storeQG = ctx_.storeQG;
        const auto storeKg = ctx_.storeKg;
        const auto storeVNew = ctx_.storeVNew;
        const auto storeH = ctx_.storeH;

        const uint32_t blockDim = std::max<uint32_t>(ctx_.aicCoreNum, 1);
        const bool isAscend950 =
            ctx_.isAscend950;
        const bool useChunk64K128V128Template =
            chunkSize == 64 && shape.kDim == 128 && shape.vDim == 128;
        const auto arch35Options = arch35::ConfigureChunkKdaFwdArch35(
            isAscend950, ctx_.qIsBf16,
            ctx_.gIsFp32, hasALog, useGateInKernel,
            safeGate, isVarLen, shape.seqlen, shape.vHeads, chunkSize,
            shape.kDim, shape.vDim, storeQG, storeVNew, storeH);

        const uint64_t dataBytes =
            ctx_.qIsFp32 ? sizeof(float) : sizeof(uint16_t);
        const uint64_t tokenHeads = static_cast<uint64_t>(shape.batch) *
            shape.vHeads * shape.seqlen;
        const uint64_t kTensorBytes = tokenHeads * shape.kDim * dataBytes;
        const uint64_t vTensorBytes = tokenHeads * shape.vDim * dataBytes;
        const uint64_t gkBytes = tokenHeads * shape.kDim * sizeof(float);
        const uint64_t stateElements = static_cast<uint64_t>(seqNum) *
            shape.vHeads * shape.kDim * shape.vDim;
        const uint64_t hChunkCount = isVarLen
            ? static_cast<uint64_t>(totalChunks)
            : static_cast<uint64_t>(shape.batch) * totalChunks;
        const uint64_t hBytes = hChunkCount * shape.vHeads * shape.kDim *
            shape.vDim * dataBytes;

        uint64_t cursor = 0;
        const uint64_t gkStorageOffset = storeGk ? 0 : AllocateWorkspace(cursor, gkBytes);
        const uint64_t finalStateStorageOffset = storeFinalState ? 0 :
            AllocateWorkspace(cursor, stateElements * sizeof(float));
        const uint64_t wStorageOffset = storeW ? 0 : AllocateWorkspace(cursor, kTensorBytes);
        const uint64_t uStorageOffset = storeU ? 0 : AllocateWorkspace(cursor, vTensorBytes);
        const uint64_t qgStorageOffset = storeQG ? 0 : AllocateWorkspace(cursor, kTensorBytes);
        const uint64_t kgStorageOffset = storeKg ? 0 : AllocateWorkspace(cursor, kTensorBytes);
        const uint64_t vNewStorageBytes =
            arch35Options.useDenseFwdH && !storeVNew
                ? static_cast<uint64_t>(shape.batch) * shape.vHeads * chunkSize *
                      shape.vDim * dataBytes
                : vTensorBytes;
        const uint64_t vNewStorageOffset = storeVNew ? 0 :
            AllocateWorkspace(cursor, vNewStorageBytes);
        const uint64_t hStorageBytes =
            arch35Options.useDenseFwdH && !storeH
                ? static_cast<uint64_t>(shape.batch) * shape.vHeads * shape.kDim *
                      shape.vDim * dataBytes
                : hBytes;
        const uint64_t hStorageOffset = storeH ? 0 : AllocateWorkspace(cursor, hStorageBytes);
        const uint64_t qgScaledOffset = AllocateWorkspace(cursor, kTensorBytes);

        const uint64_t matrixBytes = tokenHeads * chunkSize * sizeof(float);
        const uint64_t prepareAqkFp32Offset = AllocateWorkspace(cursor, matrixBytes);
        const uint64_t prepareAkkFp32Offset = AllocateWorkspace(cursor, matrixBytes);
        const uint64_t prepareScratchOffset = AlignWorkspace(cursor);
        const uint64_t solveDepth = safeGate ? KDA_SOLVE_PIPELINE_DEPTH : 1;
        const uint64_t solveBytes = static_cast<uint64_t>(blockDim) * solveDepth *
            KDA_SOLVE_SCRATCH_SLOTS * chunkSize * chunkSize * sizeof(float);
        const uint64_t scoreBytes = static_cast<uint64_t>(blockDim) *
            KDA_SCORE_QUEUE_SLOTS * KDA_SCORE_SCRATCH_PLANES * chunkSize *
            shape.kDim * dataBytes;
        cursor = prepareScratchOffset + AlignWorkspace(solveBytes) + scoreBytes;

        const uint64_t postWuScratchOffset = AlignWorkspace(cursor);
        if (!arch35Options.fusePostWu && !arch35Options.fusePostWuIntoFwdH) {
            // kernel 侧 WScratchOffset 按 (b, hv, flatChunk, BT_, K_) 索引，元素数上界是
            // B*HV*totalChunks*chunkSize*K：varLen 每个序列的尾块都会补足到 chunkSize，
            // 因此不能按 tokenHeads*K 分配，否则尾块场景会越界写到后面的 workspace。
            const uint64_t chunkAlignedTokens =
                static_cast<uint64_t>(hChunkCount) * chunkSize;
            const uint64_t postWuScratchElements =
                chunkAlignedTokens * shape.vHeads * shape.kDim;
            // 不变式一：补齐到整块后的 token 数必须覆盖真实 token 数。totalChunks 由 host
            // 侧按 cu_seqlens 算出，一旦与实际序列长度口径分叉，这里就会退化成尾块越界。
            if (chunkAlignedTokens < tokenHeads / shape.vHeads) {
                return false;
            }
            // 不变式二：保留区间必须覆盖 kernel 侧 WScratchOffset 的最坏下标。该表达式
            // 与 kernel 索引口径一一对应，防止后续把分配公式改回按 token 计数。
            const uint64_t postWuScratchBytes = postWuScratchElements * sizeof(float);
            const uint64_t postWuKernelRequiredBytes =
                static_cast<uint64_t>(hChunkCount) * shape.vHeads * chunkSize *
                shape.kDim * sizeof(float);
            if (postWuScratchBytes < postWuKernelRequiredBytes) {
                return false;
            }
            cursor = postWuScratchOffset + postWuScratchBytes;
        }

        const uint64_t fwdHWorkspaceBaseOffset = AlignWorkspace(cursor);
        uint64_t fwdHCursor = 0;
        const uint64_t vWorkspaceOffset = AllocateWorkspace(
            fwdHCursor, static_cast<uint64_t>(blockDim) * chunkSize * shape.vDim *
                            sizeof(float) * KDA_GDN_PIPELINE_DEPTH);
        const uint64_t vUpdateWorkspaceOffset = AllocateWorkspace(
            fwdHCursor, static_cast<uint64_t>(blockDim) * chunkSize * shape.vDim *
                            sizeof(float) * KDA_GDN_PIPELINE_DEPTH);
        const uint64_t kDecayWorkspaceOffset = AllocateWorkspace(
            fwdHCursor, static_cast<uint64_t>(blockDim) * chunkSize * shape.kDim *
                            sizeof(float) * KDA_GDN_PIPELINE_DEPTH);
        const uint64_t hWorkspaceOffset = AllocateWorkspace(
            fwdHCursor, static_cast<uint64_t>(blockDim) * shape.kDim * shape.vDim *
                            sizeof(float) * KDA_GDN_PIPELINE_DEPTH);
        const uint64_t tokenBatch = isVarLen ? static_cast<uint64_t>(seqNum) : 1;
        const uint64_t numSeqWorkspaceOffset = AllocateWorkspace(
            fwdHCursor, (tokenBatch + 1) * sizeof(int64_t));
        const uint64_t numChunksWorkspaceOffset = AllocateWorkspace(
            fwdHCursor, (tokenBatch + 1) * sizeof(int64_t));
        cursor = fwdHWorkspaceBaseOffset + AlignWorkspace(fwdHCursor);

        const uint64_t outputScratchOffset = AllocateWorkspace(
            cursor, 2 * tokenHeads * shape.vDim * sizeof(float));
        const uint64_t totalWorkspace = AlignWorkspace(cursor);

        tiling.batch = shape.batch;
        tiling.seqNum = seqNum;
        tiling.qHeadNum = shape.qHeads;
        tiling.vHeadNum = shape.vHeads;
        tiling.seqlen = shape.seqlen;
        tiling.kHeadDim = shape.kDim;
        tiling.vHeadDim = shape.vDim;
        tiling.chunkSize = chunkSize;
        tiling.totalChunks = totalChunks;
        tiling.inputRank = shape.rank;
        tiling.scale = scale;
        tiling.lowerBound = lowerBound;
        tiling.hasInitialState = hasInitialState;
        tiling.isVarLen = isVarLen;
        tiling.safeGate = safeGate;
        tiling.inputSequenceMajor = shape.sequenceMajor;
        tiling.useGateInKernel = useGateInKernel;
        tiling.hasALog = hasALog;
        tiling.hasDtBias = hasDtBias;
        tiling.computeGateInPrepare = arch35Options.computeGateInPrepare;
        tiling.fusePostWu = arch35Options.fusePostWu;
        tiling.fusePostWuIntoFwdH = arch35Options.fusePostWuIntoFwdH;
        tiling.useDenseFwdH = arch35Options.useDenseFwdH;
        tiling.storeFinalState = storeFinalState;
        tiling.storeGk = storeGk;
        tiling.storeW = storeW;
        tiling.storeU = storeU;
        tiling.storeQG = storeQG;
        tiling.storeKg = storeKg;
        tiling.storeVNew = storeVNew;
        tiling.storeH = storeH;
        tiling.stage = stage;
        tiling.gateDataType = ctx_.gIsFp32 ? 2 :
            (ctx_.gIsBf16 ? 1 : 0);
        tiling.gateUsedCoreNum = static_cast<int64_t>(blockDim) * 2;
        tiling.prepareUsedCoreNum = blockDim;
        tiling.postWuUsedCoreNum = blockDim;
        tiling.outputUsedCoreNum = blockDim;
        tiling.gkStorageOffset = gkStorageOffset;
        tiling.finalStateStorageOffset = finalStateStorageOffset;
        tiling.wStorageOffset = wStorageOffset;
        tiling.uStorageOffset = uStorageOffset;
        tiling.qgStorageOffset = qgStorageOffset;
        tiling.kgStorageOffset = kgStorageOffset;
        tiling.vNewStorageOffset = vNewStorageOffset;
        tiling.hStorageOffset = hStorageOffset;
        tiling.qgScaledOffset = qgScaledOffset;
        tiling.prepareAqkFp32Offset = prepareAqkFp32Offset;
        tiling.prepareAkkFp32Offset = prepareAkkFp32Offset;
        tiling.prepareScratchOffset = prepareScratchOffset;
        tiling.postWuScratchOffset = postWuScratchOffset;
        tiling.outputScratchOffset = outputScratchOffset;
        tiling.fwdHWorkspaceBaseOffset = fwdHWorkspaceBaseOffset;
        tiling.vWorkspaceOffset = vWorkspaceOffset;
        tiling.vUpdateWorkspaceOffset = vUpdateWorkspaceOffset;
        tiling.kDecayWorkspaceOffset = kDecayWorkspaceOffset;
        tiling.hWorkspaceOffset = hWorkspaceOffset;
        tiling.numSeqWorkspaceOffset = numSeqWorkspaceOffset;
        tiling.numChunksWorkspaceOffset = numChunksWorkspaceOffset;
        blocks = blockDim;
        tilingKey = useChunk64K128V128Template ? 2 : 1;
        workspaceBytes = ctx_.libApiWorkspaceBytes + totalWorkspace;
        return true;
    }

private:
    static constexpr uint64_t KDA_ALIGN = 512;
    static constexpr uint64_t KDA_SOLVE_SCRATCH_SLOTS = 5;
    static constexpr uint64_t KDA_SOLVE_PIPELINE_DEPTH = 4;
    static constexpr uint64_t KDA_SCORE_QUEUE_SLOTS = 4;
    static constexpr uint64_t KDA_SCORE_SCRATCH_PLANES = 3;
    static constexpr uint64_t KDA_GDN_PIPELINE_DEPTH = 2;

    static uint64_t AlignWorkspace(uint64_t bytes)
    {
        return (bytes + KDA_ALIGN - 1) / KDA_ALIGN * KDA_ALIGN;
    }

    static uint64_t AllocateWorkspace(uint64_t &cursor, uint64_t bytes)
    {
        const uint64_t offset = AlignWorkspace(cursor);
        cursor = offset + bytes;
        return offset;
    }

    const ChunkKdaFwdTilingContext &ctx_;
};
} // namespace optiling
#endif
