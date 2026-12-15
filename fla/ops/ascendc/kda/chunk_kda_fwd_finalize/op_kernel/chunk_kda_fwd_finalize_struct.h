/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#ifndef CHUNK_KDA_FWD_FINALIZE_STRUCT_H
#define CHUNK_KDA_FWD_FINALIZE_STRUCT_H

#include <type_traits>

#include "kernel_operator.h"

namespace KdaFinalize {

// 三段门控的唯一判定点：把全工程统一用 __NPU_ARCH__ 门控（9201/3510/2201），
// 收敛到这一处。struct/cube/kernel 的 per-arch 判定一律从这里的 bool 取，不再各自 #if。
// MIX 实例核型仍在 tiling_key.h 内以数值宏表达（ASCENDC_TPL_PRE 阶段只接受可展开成
// 数字的宏），属于同一平台契约的另一半。
struct FinalizePlatform {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
    // A6（Ascend960DT）：AIC:AIV = 1:1，单 AIV 串行搬 4 head。
    static constexpr bool isSingleAiv = true;
    static constexpr bool isNonArch22 = true;
#elif defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    // A5（Ascend950）：AIC:AIV = 1:2，双 AIV 各搬 2 head。
    static constexpr bool isSingleAiv = false;
    static constexpr bool isNonArch22 = true;
#else
    // A2/A3（DAV_2201）：无 AIV input mover，AIC 独立完成搬运与计算。
    static constexpr bool isSingleAiv = false;
    static constexpr bool isNonArch22 = false;
#endif
};

// 字段类型和顺序与 op_host 的 TILING_DATA_FIELD_DEF 严格一致。
struct ChunkKdaFwdFinalizeTilingData {
    uint32_t batch;
    uint32_t seqNum;
    uint32_t seqLen;
    uint32_t valueHeadNum;
    uint32_t totalChunks;
    uint32_t usedCoreNum;
    uint32_t headsPerPartition;
    bool isVarLen;
    bool outputSequenceMajor;
    bool stateVFirst;
    uint32_t keyDim;
    uint32_t valueDim;
    uint64_t p32WorkspaceOffset;
    bool p32PairFallback;
    bool p32HeadOnly;
    uint32_t chunkSize;
};

struct FinalizeChunk {
    uint32_t batch = 0;
    uint32_t globalChunk = 0;
    uint32_t tokenBegin = 0;
    uint32_t validRows = 0;
};

struct FinalizeArgs {
    GM_ADDR qgScaled = nullptr;
    GM_ADDR aqk = nullptr;
    GM_ADDR vNew = nullptr;
    GM_ADDR h = nullptr;
    GM_ADDR cuSeqlens = nullptr;
    GM_ADDR chunkIndices = nullptr;
    GM_ADDR attnOut = nullptr;
    ChunkKdaFwdFinalizeTilingData tiling{};
};

namespace Shape {
constexpr uint32_t kChunkRows = 64;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kHeadsPerGroup = 4;
constexpr uint32_t kProductBytes = kChunkRows * kHeadDim * sizeof(float); // 32 KiB
} // namespace Shape

// 双 AIV（A5，1:2）同步 flag 布局：两个 AIV 各自使用本地 flag 0/1、2/3 与 4/5；
// AIC 访问 AIV1 时由硬件 flag 空间加 16。
struct A5Sync {
    static constexpr uint8_t kCrossCoreMode = 0x4;
    static constexpr uint16_t kAivQhReadyFlagId[2] = {0, 1};
    static constexpr uint16_t kAivAvReadyFlagId[2] = {2, 3};
    static constexpr uint16_t kAivL1ReusableFlagId[2] = {4, 5};
    static constexpr uint16_t kAicQhReadyFlagId[4] = {0, 16, 1, 17};
    static constexpr uint16_t kAicAvReadyFlagId[4] = {2, 18, 3, 19};
    static constexpr uint16_t kAicL1ReusableFlagId[4] = {4, 20, 5, 21};
};

// 单 AIV（A6，1:1）同步 flag 布局：4 槽在途，flag 无跨 block 偏移。
struct A6Sync {
    static constexpr uint8_t kCrossCoreMode = 0x4;
    static constexpr uint16_t kAivQhReadyFlagId[4] = {0, 1, 2, 3};
    static constexpr uint16_t kAivAvReadyFlagId[4] = {4, 5, 6, 7};
    static constexpr uint16_t kAivL1ReusableFlagId[4] = {8, 9, 10, 11};
    static constexpr uint16_t kAicQhReadyFlagId[4] = {0, 1, 2, 3};
    static constexpr uint16_t kAicAvReadyFlagId[4] = {4, 5, 6, 7};
    static constexpr uint16_t kAicL1ReusableFlagId[4] = {8, 9, 10, 11};
};

// 依据平台 trait 选择同步布局；A5Sync/A6Sync 的名字保留可见，arch35 vec.h 仍直接
// 引用 A5Sync::，无需随本开关改动。
using FinalizeSync = std::conditional_t<FinalizePlatform::isSingleAiv, A6Sync, A5Sync>;

__aicore__ inline uint32_t CeilDiv(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

__aicore__ inline uint32_t WorkgroupId()
{
    if ASCEND_IS_AIV {
        return static_cast<uint32_t>(AscendC::GetBlockIdx()) /
               static_cast<uint32_t>(AscendC::GetSubBlockNum());
    }
    return static_cast<uint32_t>(AscendC::GetBlockIdx());
}

__aicore__ inline uint32_t TotalWorkItems(const FinalizeArgs &args)
{
    const uint32_t chunks = args.tiling.isVarLen
                                ? args.tiling.totalChunks
                                : args.tiling.batch * args.tiling.totalChunks;
    return chunks * CeilDiv(args.tiling.valueHeadNum, args.tiling.headsPerPartition);
}

__aicore__ inline uint32_t WorkBegin(uint32_t total, uint32_t core, uint32_t cores)
{
    return static_cast<uint32_t>((static_cast<uint64_t>(total) * core) / cores);
}

__aicore__ inline uint32_t WorkEnd(uint32_t total, uint32_t core, uint32_t cores)
{
    return static_cast<uint32_t>((static_cast<uint64_t>(total) * (core + 1)) / cores);
}

__aicore__ inline bool ResolveChunk(const FinalizeArgs &args, uint32_t chunkId, FinalizeChunk &chunk)
{
    chunk.globalChunk = chunkId;
    if (!args.tiling.isVarLen) {
        const uint32_t chunksPerSequence = args.tiling.totalChunks;
        chunk.batch = chunkId / chunksPerSequence;
        chunk.tokenBegin = (chunkId % chunksPerSequence) * Shape::kChunkRows;
        chunk.validRows = args.tiling.seqLen - chunk.tokenBegin;
        if (chunk.validRows > Shape::kChunkRows) {
            chunk.validRows = Shape::kChunkRows;
        }
        return chunk.batch < args.tiling.batch && chunk.validRows != 0;
    }

    const __gm__ int64_t *cu = reinterpret_cast<const __gm__ int64_t *>(args.cuSeqlens);
    const __gm__ int64_t *indices = reinterpret_cast<const __gm__ int64_t *>(args.chunkIndices);
    uint32_t sequence = 0;
    uint32_t localChunk = 0;
    if (indices != nullptr) {
        sequence = static_cast<uint32_t>(indices[chunkId * 2]);
        localChunk = static_cast<uint32_t>(indices[chunkId * 2 + 1]);
    } else {
        uint32_t prefix = 0;
        for (uint32_t seq = 0; seq < args.tiling.seqNum; ++seq) {
            const uint32_t length = static_cast<uint32_t>(cu[seq + 1] - cu[seq]);
            const uint32_t count = CeilDiv(length, Shape::kChunkRows);
            if (chunkId < prefix + count) {
                sequence = seq;
                localChunk = chunkId - prefix;
                break;
            }
            prefix += count;
        }
    }
    const uint32_t begin = static_cast<uint32_t>(cu[sequence]) + localChunk * Shape::kChunkRows;
    const uint32_t end = static_cast<uint32_t>(cu[sequence + 1]);
    chunk.batch = 0;
    chunk.tokenBegin = begin;
    chunk.validRows = end - begin;
    if (chunk.validRows > Shape::kChunkRows) {
        chunk.validRows = Shape::kChunkRows;
    }
    return chunk.validRows != 0;
}

__aicore__ inline uint64_t InputOffset(const FinalizeArgs &args, const FinalizeChunk &chunk,
                                       uint32_t valueHead, uint32_t dim)
{
    return ((static_cast<uint64_t>(chunk.batch) * args.tiling.valueHeadNum + valueHead) *
            args.tiling.seqLen + chunk.tokenBegin) * dim;
}

__aicore__ inline uint64_t StateOffset(const FinalizeArgs &args, const FinalizeChunk &chunk,
                                       uint32_t valueHead)
{
    const uint64_t stateChunk = args.tiling.isVarLen
        ? chunk.globalChunk : chunk.globalChunk % args.tiling.totalChunks;
    return ((static_cast<uint64_t>(chunk.batch) * args.tiling.totalChunks + stateChunk) *
            args.tiling.valueHeadNum + valueHead) * Shape::kHeadDim * Shape::kHeadDim;
}

__aicore__ inline uint64_t OutputOffset(const FinalizeArgs &args, const FinalizeChunk &chunk,
                                        uint32_t valueHead, uint32_t row)
{
    if (args.tiling.outputSequenceMajor) {
        return ((static_cast<uint64_t>(chunk.batch) * args.tiling.seqLen + chunk.tokenBegin + row) *
                args.tiling.valueHeadNum + valueHead) * Shape::kHeadDim;
    }
    return InputOffset(args, chunk, valueHead, Shape::kHeadDim) + row * Shape::kHeadDim;
}

} // namespace KdaFinalize

// KV256 C64 implementation.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 *
 * KDA C64 Finalize P32 (A2/A3, arch22) engine.
 *
 * Frozen math (STAGE_CONTRACT.md):
 *   O32 = qg_scaled @ h_entry + Aqk @ Vnew      (all FP32 operands, HF32 off)
 *   attn_out = cast_RNE_to_input_dtype(O32)
 * qg_scaled/Aqk already carry scale; h_entry is the pre-update chunk snapshot.
 *
 * Main path per V64 work (FINALIZE_DESIGN.md v2):
 *   C = 0
 *   for each K64 packet: C += Qscaled[M,64] @ H[64,64]   (first packet InitC=true)
 *   C += Aqk[M,64] @ Vnew[64,64]                          (InitC=false, same L0C)
 *   Wait RESULT_FREE[slot] (cross-core, first overwrite included)
 *   Fixpipe FP32 -> GM result slot, Set RESULT_READY[slot]
 * Two AIVs read owned 32-column halves, cast once (CAST_RINT) and store with the
 * real output strides, then jointly release RESULT_FREE[slot].
 *
 * Workspace (unique RAW coordinate system, STAGE_CONTRACT.md section 6):
 *   RAW = kernel workspace argument; U0 = align256(systemBytes) carried in tiling;
 *   base = RAW + U0; per-core result region = base + core*32768; two 16KiB slots
 *   selected by generation%2 (NOT work%2).
 */

namespace KdaFinalize::P32 {

using namespace AscendC;

constexpr uint32_t kRows = 64;
constexpr uint32_t kTile = 64;
constexpr uint32_t kPacketFloats = kTile * kTile;                    // 4096 floats
constexpr uint32_t kPacketBytes = kPacketFloats * sizeof(float);     // 16 KiB
constexpr uint32_t kPacketSlotBytes = 2 * kPacketBytes;              // 32 KiB (A+B)
constexpr uint32_t kResultBytes = kPacketBytes;                      // 16 KiB per GM slot
constexpr uint32_t kPairPerCoreBytes = 4 * kResultBytes;             // 64 KiB per core
constexpr uint32_t kAivInBytes = kRows * 32 * sizeof(float);         // 8 KiB (64x32 FP32)

// L1 arena layout constants. Every load site derives its byte offset from
// these so the allocation, the offsets and the access ranges stay consistent.
constexpr uint32_t kQResidentSlices = 4;                             // K <= 256 -> <= 4
constexpr uint32_t kQResidentBytes = kQResidentSlices * kPacketBytes;  // 64 KiB
constexpr uint32_t kAqkBytes = kPacketBytes;                           // 16 KiB
constexpr uint32_t kVnewBytes = kPacketBytes;                          // 16 KiB

// V-split arena: two streaming packet banks [0,64K), then Aqk, then Vnew.
constexpr uint32_t kPktBankBase = 0;
constexpr uint32_t kAqkOff = kPktBankBase + 2 * kPacketSlotBytes;     // 65536
constexpr uint32_t kVSplitVnewOff = kAqkOff + kAqkBytes;              // 81920
constexpr uint32_t kVSplitArenaBytes = kVSplitVnewOff + kVnewBytes;   // 98304

// Head-only arena (double-buffered resident Q+Aqk, H packets, and Vnew):
//   resSlot 0: Q[0,64K) + Aqk[64K,80K)
//   resSlot 1: Q[80K,144K) + Aqk[144K,160K)
//   H banks:   [160K,176K), [176K,192K)
//   Vnew banks:[192K,208K), [208K,224K)
constexpr uint32_t kHOResSlotBytes = kQResidentBytes + kAqkBytes;       // 81920
constexpr uint32_t kHOPktBankBase = 2 * kHOResSlotBytes;                // 163840
constexpr uint32_t kHOVnewOff = kHOPktBankBase + 2 * kPacketBytes;      // 196608
constexpr uint32_t kHOArenaBytes = kHOVnewOff + 2 * kVnewBytes;         // 229376

static_assert(kVSplitArenaBytes == 98304u,
              "V-split L1 arena must cover both packet banks, Aqk and Vnew");
static_assert(kHOArenaBytes == 229376u && kHOArenaBytes <= 512u * 1024u,
              "head-only L1 arena must fit within 512 KiB L1");
static_assert(kAqkOff + kAqkBytes == kVSplitVnewOff,
              "Aqk region ends where V-split Vnew begins");
constexpr uint16_t kReadyFlag[2] = {0, 1};
constexpr uint16_t kFreeFlag[2] = {2, 3};

struct P32Tiling {
    uint32_t batch = 0;
    uint32_t seqNum = 0;
    uint32_t heads = 0;
    uint32_t seqLen = 0;
    uint32_t totalChunks = 0;
    uint32_t usedCoreNum = 0;
    uint32_t keyDim = 0;
    uint32_t valueDim = 0;
    uint32_t valueTiles = 0;
    bool outputSequenceMajor = false;
    bool stateVFirst = false;
    bool pairMode = false;
    bool headOnly = false;
    bool isVarLen = false;
    GM_ADDR cuSeqlens = nullptr;
    GM_ADDR chunkIndices = nullptr;
    uint64_t workspaceOffset = 0;
    // Probe-only delay knobs (zero in production tiling): aiv1Delay busy-waits
    // lane 1 after the ready wait; staggerFix busy-waits between the two pair
    // Fixpipes. Used to prove both-AIV release and single-pair publication.
    uint32_t aiv1Delay = 0;
    uint32_t staggerFix = 0;
};

// One V64 work: unique (chunk, head, vtile). V-split mapping (design section 2).
struct Work {
    uint32_t vt = 0;
    uint32_t head = 0;
    uint32_t flat = 0;
    uint32_t batch = 0;
    uint32_t chunk = 0;
    uint32_t tokenBegin = 0;
    uint32_t rows = 0;
    uint32_t mp = 0;   // ceil(rows/16)*16
    uint32_t n = 0;    // valid columns of this V tile, <= 64
    uint64_t qOff = 0;
    uint64_t aqkOff = 0;
    uint64_t vOff = 0;
    uint64_t hOff = 0;
    uint64_t outOff = 0;
    uint32_t outRowStride = 0;

    __aicore__ Work(const P32Tiling &t, uint32_t id)
    {
        vt = id % t.valueTiles;
        head = (id / t.valueTiles) % t.heads;
        flat = id / (t.valueTiles * t.heads);
        batch = t.isVarLen ? 0 : flat / t.totalChunks;
        chunk = t.isVarLen ? flat : flat % t.totalChunks;
        if (t.isVarLen) {
            const __gm__ int64_t *cu = reinterpret_cast<const __gm__ int64_t *>(t.cuSeqlens);
            const __gm__ int64_t *indices = reinterpret_cast<const __gm__ int64_t *>(t.chunkIndices);
            uint32_t seq = 0;
            uint32_t localChunk = 0;
            if (indices != nullptr) {
                const uint64_t index = static_cast<uint64_t>(flat) * 2;
                seq = static_cast<uint32_t>(indices[index]);
                localChunk = static_cast<uint32_t>(indices[index + 1]);
            } else {
                uint32_t prefix = 0;
                for (uint32_t i = 0; i < t.seqNum; ++i) {
                    const uint32_t length = static_cast<uint32_t>(cu[i + 1] - cu[i]);
                    const uint32_t count = (length + kRows - 1) / kRows;
                    if (flat < prefix + count) {
                        seq = i;
                        localChunk = flat - prefix;
                        break;
                    }
                    prefix += count;
                }
            }
            tokenBegin = static_cast<uint32_t>(cu[seq]) + localChunk * kRows;
            rows = static_cast<uint32_t>(cu[seq + 1]) - tokenBegin;
        } else {
            tokenBegin = chunk * kRows;
            rows = t.seqLen - tokenBegin;
        }
        if (rows > kRows) {
            rows = kRows;
        }
        mp = (rows + 15) / 16 * 16;
        n = t.valueDim - vt * kTile;
        if (n > kTile) {
            n = kTile;
        }
        const uint64_t token =
            (static_cast<uint64_t>(batch) * t.heads + head) * t.seqLen + tokenBegin;
        qOff = token * t.keyDim;
        aqkOff = token * kRows;
        vOff = token * t.valueDim + static_cast<uint64_t>(vt) * kTile;
        hOff = ((static_cast<uint64_t>(batch) * t.totalChunks + chunk) * t.heads + head) *
               t.keyDim * t.valueDim;
        hOff += t.stateVFirst ? static_cast<uint64_t>(vt) * kTile * t.keyDim
                              : static_cast<uint64_t>(vt) * kTile;
        outOff = t.outputSequenceMajor
                     ? ((static_cast<uint64_t>(batch) * t.seqLen + tokenBegin) * t.heads + head) *
                           t.valueDim
                     : token * t.valueDim;
        outOff += static_cast<uint64_t>(vt) * kTile;
        outRowStride = t.outputSequenceMajor ? t.heads * t.valueDim : t.valueDim;
    }

    // Re-resolve the V tile (head-only inner loop).
    __aicore__ void SetVt(uint32_t tile, const P32Tiling &t)
    {
        vt = tile;
        n = t.valueDim - vt * kTile;
        if (n > kTile) {
            n = kTile;
        }
        vOff = ((static_cast<uint64_t>(batch) * t.heads + head) * t.seqLen +
                tokenBegin) *
                   t.valueDim +
               static_cast<uint64_t>(vt) * kTile;
        hOff = ((static_cast<uint64_t>(batch) * t.totalChunks + chunk) * t.heads + head) *
               t.keyDim * t.valueDim;
        hOff += t.stateVFirst ? static_cast<uint64_t>(vt) * kTile * t.keyDim
                              : static_cast<uint64_t>(vt) * kTile;
        outOff = ((t.outputSequenceMajor
                       ? (static_cast<uint64_t>(batch) * t.seqLen + tokenBegin) * t.heads + head
                       : (static_cast<uint64_t>(batch) * t.heads + head) * t.seqLen +
                             tokenBegin) *
                  t.valueDim) +
                 static_cast<uint64_t>(vt) * kTile;
    }
};

} // namespace KdaFinalize::P32
#endif


#endif // CHUNK_KDA_FWD_FINALIZE_STRUCT_H
