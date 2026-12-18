/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_KDA_BWD_FINALIZE_ARCH92_COMMON_H
#define CHUNK_KDA_BWD_FINALIZE_ARCH92_COMMON_H
#include "../chunk_kda_bwd_finalize_struct.h"
#include "kernel_operator.h"

namespace KDA::Arch92 {
using FinalizeLocalType = float;
constexpr uint32_t KDA_FINALIZE_CHUNK = 64;
constexpr uint32_t KDA_FINALIZE_DIM = 128;
constexpr uint32_t KDA_FINALIZE_HEADS_PER_WINDOW = 1;
constexpr uint32_t KDA_FINALIZE_AIV_COUNT = 1;
constexpr uint32_t KDA_FINALIZE_AIV_SLOTS = 2;
constexpr uint32_t KDA_FINALIZE_WORKSPACE_SLOTS = 2 * KDA_FINALIZE_HEADS_PER_WINDOW;
constexpr uint32_t KDA_FINALIZE_SLOT_BYTES = 160 * 1024;

constexpr uint32_t KDA_FINALIZE_INTRA_ROWS = 32;

constexpr uint32_t KDA_FINALIZE_MATRIX_ELEMS = KDA_FINALIZE_CHUNK * KDA_FINALIZE_CHUNK;
constexpr uint32_t KDA_FINALIZE_VECTOR_ELEMS = KDA_FINALIZE_CHUNK * KDA_FINALIZE_DIM;
constexpr uint32_t KDA_FINALIZE_STATE_ELEMS = KDA_FINALIZE_DIM * KDA_FINALIZE_DIM;
constexpr uint32_t KDA_FINALIZE_MATRIX_BF16_BYTES = KDA_FINALIZE_MATRIX_ELEMS * sizeof(bfloat16_t);
constexpr uint32_t KDA_FINALIZE_MATRIX_FP32_BYTES = KDA_FINALIZE_MATRIX_ELEMS * sizeof(float);
constexpr uint32_t KDA_FINALIZE_VECTOR_BF16_BYTES = KDA_FINALIZE_VECTOR_ELEMS * sizeof(bfloat16_t);
constexpr uint32_t KDA_FINALIZE_VECTOR_FP32_BYTES = KDA_FINALIZE_VECTOR_ELEMS * sizeof(float);
constexpr uint32_t KDA_FINALIZE_STATE_BF16_BYTES = KDA_FINALIZE_STATE_ELEMS * sizeof(bfloat16_t);

// Keep the GM slot layout stable.  Only the three raw cube frames
// (DK_STATE_RAW/DVB/DKGB_RAW) are still read, as band slices by
// RunStateBaseSlice.  EXP2_GK/KE/GK_LAST/RH/GATE_STATE/DB_V and the
// *_BASE aliases are idle: the corresponding operands stay on chip.
constexpr uint32_t KDA_FINALIZE_WS_DK_STATE_RAW = 0;
constexpr uint32_t KDA_FINALIZE_WS_DVB = 32 * 1024;
constexpr uint32_t KDA_FINALIZE_WS_DKGB_RAW = 64 * 1024;
constexpr uint32_t KDA_FINALIZE_WS_EXP2_GK = 96 * 1024;
constexpr uint32_t KDA_FINALIZE_WS_KE = 128 * 1024;
constexpr uint32_t KDA_FINALIZE_WS_GK_LAST = 144 * 1024;
constexpr uint32_t KDA_FINALIZE_WS_RH = 144 * 1024 + 512;
constexpr uint32_t KDA_FINALIZE_WS_GATE_STATE = 144 * 1024;
constexpr uint32_t KDA_FINALIZE_WS_DB_V = 145 * 1024;
constexpr uint32_t KDA_FINALIZE_WS_DK_BASE = KDA_FINALIZE_WS_DK_STATE_RAW;
constexpr uint32_t KDA_FINALIZE_WS_DQ_BASE = KDA_FINALIZE_WS_DVB;
constexpr uint32_t KDA_FINALIZE_WS_DG_BASE = KDA_FINALIZE_WS_DKGB_RAW;
constexpr uint32_t KDA_FINALIZE_WS_DB_BASE = KDA_FINALIZE_WS_DB_V;

// UB arena: SHARED [0,144), HEAD0 [144,256), HEAD1 [256,368) KiB.
// The last 8 KiB of the 376-KiB usable budget is not allocated.
constexpr uint32_t kSharedBytes = 144 * 1024;                // 144 KiB
constexpr uint32_t kHeadBytes = 112 * 1024;                  // 112 KiB per head
constexpr uint32_t kUbBytes = kSharedBytes + 2 * kHeadBytes; // 368 KiB
constexpr uint32_t kUsableUbBytes = 376 * 1024;              // 376 KiB
constexpr uint32_t kHeadQ = 0;                               // 16 KiB, BF16 [64,128]
constexpr uint32_t kHeadK = 16 * 1024;                       // 16 KiB
constexpr uint32_t kHeadG = 32 * 1024;                       // 32 KiB, then raw_g in the gate phase
constexpr uint32_t kHeadDg = 64 * 1024;                      // 32 KiB; first 16 KiB initially dAkk_raw
constexpr uint32_t kBeta = 96 * 1024;
constexpr uint32_t kRh = 97 * 1024;
constexpr uint32_t kCenter = 97 * 1024 + 512;
constexpr uint32_t kDiagonal = 98 * 1024;
constexpr uint32_t kGateState = 98 * 1024 + 512;
constexpr uint32_t kDbBase = 99 * 1024;
constexpr uint32_t kDbDelta = 100 * 1024;
constexpr uint32_t kQrstd = 101 * 1024;
constexpr uint32_t kKrstd = 102 * 1024;
constexpr uint32_t kDbOut = 103 * 1024; // 32 rows, 32-byte scalar DMA pitch
constexpr uint32_t kBias = 104 * 1024;
constexpr uint32_t kALog = 105 * 1024;
constexpr uint32_t kPartialA = 106 * 1024;
constexpr uint32_t kPartialBias = 107 * 1024;

// Shared addresses have different meanings in disjoint phases.
constexpr uint32_t kPreH = 0;
constexpr uint32_t kPreDh = 32 * 1024;
constexpr uint32_t kPreKeHi = 64 * 1024;
constexpr uint32_t kPreKeLo = 80 * 1024;
constexpr uint32_t kDwRaw = 0;
constexpr uint32_t kDwLo = 32 * 1024;
constexpr uint32_t kZv = 48 * 1024;  // 16 KiB per owner
constexpr uint32_t kZw = 80 * 1024;  // 16 KiB per owner
constexpr uint32_t kZb = 112 * 1024; // one shared hi/lo pair, 16 KiB
constexpr uint32_t kTzaRaw = 0;
constexpr uint32_t kTzaLo = 16 * 1024;
constexpr uint32_t kLocalD = 0;
constexpr uint32_t kLocalC = 16 * 1024;
constexpr uint32_t kLocalKn = 32 * 1024;
constexpr uint32_t kLocalQp = 64 * 1024;
constexpr uint32_t kLocalBp = 96 * 1024;
constexpr uint32_t kLocalRawD = 128 * 1024;
constexpr uint32_t kDkgRaw = 32 * 1024;     // 16 KiB [32,48) KiB (unused ResultBase(1)), overlaps dKgb MTE2 with Stage3VF
constexpr uint32_t kDkOut = 80 * 1024;      // 8 KiB [80,88) KiB (unused RightBase(1)), disjoint from RightBase(0)
constexpr uint32_t kDkBase = 96 * 1024;
constexpr uint32_t kDqBase = 112 * 1024;
constexpr uint32_t kBaseX = 128 * 1024;     // dv_b in Stage5
// Under HEADS_PER_WINDOW == 1, HeadBase(1) [256,368) KiB (112 KiB) is unused and
// holds chunk/band-persistent exponential caches plus packed BF16 dG output.
constexpr uint32_t kExp2G = 256 * 1024;      // 32 KiB [256,288) KiB, full-chunk exp2(g) from Stage0
constexpr uint32_t kBandExpPos = 288 * 1024; // 16 KiB [288,304) KiB, band exp2(g - center) from Stage5
constexpr uint32_t kBandExpNeg = 304 * 1024; // 16 KiB [304,320) KiB, band exp2(center - g) from Stage5
constexpr uint32_t kGateOut = 320 * 1024;    // 16 KiB [320,336) KiB, BF16 dG output packed inside Stage11
static_assert(KDA_FINALIZE_HEADS_PER_WINDOW == 1,
              "kDkOut and HeadBase(1) caches require HEADS_PER_WINDOW == 1.");
static_assert(kGateOut + KDA_FINALIZE_VECTOR_BF16_BYTES <= kUbBytes,
              "HeadBase(1) exponential/output caches exceed kUbBytes.");

constexpr uint32_t kL1A = 0;
constexpr uint32_t kL1DwHi = 32 * 1024;
constexpr uint32_t kL1DwLo = 64 * 1024;
constexpr uint32_t kL1KeHi = 96 * 1024;
constexpr uint32_t kL1KeLo = 128 * 1024;
constexpr uint32_t kL1Zb = 160 * 1024;
constexpr uint32_t kL1Tza = 416 * 1024;
constexpr uint32_t kL1Bytes = 448 * 1024;
constexpr uint32_t kL0Bytes = 32 * 1024;
constexpr uint32_t kL0CBytes = 128 * 1024;

__aicore__ inline uint32_t HeadBase(uint32_t owner)
{
    return kSharedBytes + owner * kHeadBytes;
}
__aicore__ inline uint32_t ResultBase(uint32_t owner)
{
    return owner * 32 * 1024;
}
__aicore__ inline uint32_t RightBase(uint32_t owner)
{
    return (64 + owner * 16) * 1024;
}

constexpr uint32_t KDA_FINALIZE_LOCAL_BASE = 64 * 1024;
constexpr uint32_t KDA_FINALIZE_LOCAL_BYTES = 128 * 1024;
constexpr uint32_t KDA_FINALIZE_LOCAL_DAQK = 0;
constexpr uint32_t KDA_FINALIZE_LOCAL_DAKK = 16 * 1024;
constexpr uint32_t KDA_FINALIZE_LOCAL_K_NEG = 32 * 1024;
constexpr uint32_t KDA_FINALIZE_LOCAL_Q_POS = 64 * 1024;
constexpr uint32_t KDA_FINALIZE_LOCAL_BK_POS = 96 * 1024;


constexpr uint8_t KDA_FINALIZE_CROSS_MODE = 0x4;

constexpr uint64_t KDA_FINALIZE_ZV_FREE_BASE = 0;
constexpr uint64_t KDA_FINALIZE_ZW_FREE_BASE = 2;
constexpr uint64_t KDA_FINALIZE_ZV_READY_BASE = 4;
constexpr uint64_t KDA_FINALIZE_ZW_READY_BASE = 6;
constexpr uint64_t KDA_FINALIZE_KE_READY_BASE = 8;
constexpr uint64_t KDA_FINALIZE_ZB_READY_BASE = 10;
constexpr uint64_t KDA_FINALIZE_ZB_FREE_BASE = 12;
// KE_READY is consumed at Stage1, then carries Tza-pair ready together with
// dAkk UB-free. ZW_READY is consumed at Stage2, then carries Tza raw, and
// finally dAkk raw only after the AIV has consumed the preceding payload.
constexpr uint64_t KDA_FINALIZE_DAKK_FREE_BASE = KDA_FINALIZE_KE_READY_BASE;
constexpr uint64_t KDA_FINALIZE_DAKK_READY_BASE = KDA_FINALIZE_ZW_READY_BASE;
// Keep the final Stage5 AIV->AIC publication on a dedicated pair.  This
// avoids aliasing earlier per-head handoffs without requiring a group-wide
// barrier inside the uneven multi-core work-task loop.
constexpr uint64_t KDA_FINALIZE_LOCAL_READY_BASE = 14;
// AIC->AIV only: LOCAL_READY uses the opposite direction. Keep flag 14
// unused in this direction because the final AIV-only SyncAll owns it.
constexpr uint64_t KDA_FINALIZE_TASK_L1_FREE = 15;
// Stage2 has consumed the zV pair before Stage5/6 starts. Stage5 republishes
// FREE only after its UB->L1 egress, and Stage6 consumes it before publishing
// dq_local_raw READY, so the pair remains balanced within each work task.
constexpr uint64_t KDA_FINALIZE_DQ_LOCAL_FREE_BASE = KDA_FINALIZE_ZV_FREE_BASE;
constexpr uint64_t KDA_FINALIZE_DQ_LOCAL_READY_BASE = KDA_FINALIZE_ZV_READY_BASE;


struct FinalizeChunkInfo {
    int64_t b = 0;
    int64_t seq = 0;
    int64_t localChunk = 0;
    int64_t stateIndex = 0;
    int64_t tokenStart = 0;
    int64_t validRows = 0;
    bool valid = false;
};

__aicore__ inline int64_t FinalizeMin(int64_t lhs, int64_t rhs)
{
    return lhs < rhs ? lhs : rhs;
}

__aicore__ inline void ResolveFinalizeChunk(int64_t task, GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
                                            const ChunkKdaBwdFinalizeTilingData &tiling, FinalizeChunkInfo &info)
{
    info.valid = false;
    if (task < 0 || task >= tiling.chunkTaskNum) {
        return;
    }
    if (tiling.isVariable == 0) {
        info.b = task / tiling.denseChunkNum;
        info.seq = info.b;
        info.localChunk = task - info.b * tiling.denseChunkNum;
        info.stateIndex = info.localChunk;
        info.tokenStart = info.localChunk * tiling.chunkSize;
        info.validRows = FinalizeMin(tiling.chunkSize, tiling.T - info.tokenStart);
        info.valid = info.b >= 0 && info.b < tiling.B && info.validRows > 0;
        return;
    }
    if (cuSeqlens == nullptr || chunkIndices == nullptr) {
        return;
    }
    AscendC::GlobalTensor<int64_t> cu;
    AscendC::GlobalTensor<int64_t> indices;
    cu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(cuSeqlens));
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(chunkIndices));
    info.seq = indices.GetValue(2 * task);
    info.localChunk = indices.GetValue(2 * task + 1);
    if (info.seq < 0 || info.seq >= tiling.seqNum || info.localChunk < 0) {
        return;
    }
    const int64_t seqBegin = cu.GetValue(info.seq);
    const int64_t seqEnd = cu.GetValue(info.seq + 1);
    info.b = 0;
    info.stateIndex = task;
    info.tokenStart = seqBegin + info.localChunk * tiling.chunkSize;
    info.validRows = FinalizeMin(tiling.chunkSize, seqEnd - info.tokenStart);
    info.valid = seqBegin >= 0 && seqEnd >= seqBegin && seqEnd <= tiling.T && info.validRows > 0;
}

__aicore__ inline int64_t FinalizeTokenOffset(const ChunkKdaBwdFinalizeTilingData &tiling,
                                              const FinalizeChunkInfo &chunk, int64_t head, int64_t width)
{
    if (tiling.isVariable != 0) {
        return (head * tiling.T + chunk.tokenStart) * width;
    }
    return ((chunk.b * tiling.NV + head) * tiling.T + chunk.tokenStart) * width;
}

// Rank changes tensor descriptors, not flattened addresses. Variable inputs have B=1.
__aicore__ inline uint64_t FinalizeOutputOffset(const ChunkKdaBwdFinalizeTilingData &tiling,
                                                const FinalizeChunkInfo &chunk, int64_t head, uint32_t rowBegin,
                                                uint32_t width, bool tokenMajor)
{
    const uint64_t batch = static_cast<uint64_t>(chunk.b);
    const uint64_t token = static_cast<uint64_t>(chunk.tokenStart) + rowBegin;
    if (tokenMajor)
        return ((batch * tiling.T + token) * tiling.NV + head) * width;
    return ((batch * tiling.NV + head) * tiling.T + token) * width;
}

// Saved h and dhu-produced dh are both NT-first (chunk-major).
__aicore__ inline int64_t FinalizeHOffset(const ChunkKdaBwdFinalizeTilingData &tiling, const FinalizeChunkInfo &chunk,
                                          int64_t head)
{
    if (tiling.isVariable != 0) {
        return (chunk.stateIndex * tiling.NV + head) * tiling.K * tiling.V;
    }
    return ((chunk.b * tiling.denseChunkNum + chunk.stateIndex) * tiling.NV + head) * tiling.K * tiling.V;
}

__aicore__ inline int64_t FinalizeDhOffset(const ChunkKdaBwdFinalizeTilingData &tiling, const FinalizeChunkInfo &chunk,
                                           int64_t head)
{
    if (tiling.isVariable != 0) {
        return (chunk.stateIndex * tiling.NV + head) * tiling.K * tiling.V;
    }
    return ((chunk.b * tiling.denseChunkNum + chunk.stateIndex) * tiling.NV + head) * tiling.K * tiling.V;
}

__aicore__ inline uint64_t FinalizeWorkspaceSlotBase(int64_t coreIdx, uint64_t groupGeneration, uint32_t owner)
{
    const uint64_t window = groupGeneration & 1U;
    const uint64_t slot = window * KDA_FINALIZE_HEADS_PER_WINDOW + owner;
    return (static_cast<uint64_t>(coreIdx) * KDA_FINALIZE_WORKSPACE_SLOTS + slot) * KDA_FINALIZE_SLOT_BYTES;
}


} // namespace KDA::Arch92
#endif
