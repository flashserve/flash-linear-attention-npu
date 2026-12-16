// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>
#if __has_include("../../chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/contract.h")
#include "../../chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/contract.h"
#else
#include "../../../../chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/contract.h"
#endif

#ifdef __aicore__
#define KDA_F32_DEV __aicore__
#else
#define KDA_F32_DEV
#endif

namespace KDA::Arch22::Fused32 {
constexpr uint32_t CHUNK = 32;

struct Sequence {
    int64_t start, length, firstChunk;
};

struct Config {
    uint32_t batch, heads, tokens, keys, values, sequences, chunks;
    uint32_t packed, timeMajor, stateVFirst, normalize, betaMode, gateMode;
    uint32_t useExp2, recompute;
    float scale, epsilon, lowerBound;
    uint32_t gateTimeMajor = 1, betaTimeMajor = 1, deviceCuMode = 0;
};

namespace Saved {
constexpr uint32_t CHUNK_ROWS = 32;
constexpr uint32_t RECORDS = 3;
constexpr uint32_t BANKS = 2;
constexpr uint64_t ALIGNMENT = 256;
constexpr uint64_t INPUT_BANK_BYTES = 64 * 1024;
constexpr uint64_t RESULT_BANK_BYTES = 32 * 1024;
constexpr uint32_t INVALID_SCAN = UINT32_MAX;
constexpr uint16_t RETIRE_READY = 8;
constexpr uint16_t RETIRE_ACK = 9;

enum class Score : uint32_t { Aqk, Akk, Ds, Dl, Da, Middle, Count };
enum class Key : uint32_t { Qhat, Khat, G, Qg, Kg, W, Dw, Drk, Dq, Dk, Dg, Rk, Dkg, Count };
enum class Value : uint32_t { V, Vnew, Do, Du, Drv, Count };
enum class State : uint32_t { Hentry, Dnext, TermQ, Count };

struct RecordLayout {
    uint64_t score, key, value, state, small, bytes;
    uint64_t scoreBytes, keyBytes, valueBytes, stateBytes;
    uint32_t paddedK, paddedV;
    KDA_F32_DEV constexpr uint64_t Offset(Score x) const { return score + uint32_t(x) * scoreBytes; }
    KDA_F32_DEV constexpr uint64_t Offset(Key x) const { return key + uint32_t(x) * keyBytes; }
    KDA_F32_DEV constexpr uint64_t Offset(Value x) const { return value + uint32_t(x) * valueBytes; }
    KDA_F32_DEV constexpr uint64_t Offset(State x) const { return state + uint32_t(x) * stateBytes; }
};
struct GroupLayout {
    RecordLayout record;
    uint64_t inputs, results, exchange, bytes;
    KDA_F32_DEV constexpr uint64_t Record(uint32_t scan) const { return (scan % RECORDS) * record.bytes; }
};
struct Layout {
    GroupLayout group;
    uint64_t workCount, partial, partialStride, bytes;
    uint32_t blocks;
};

inline bool CheckedAdd(uint64_t a, uint64_t b, uint64_t &out) {
    if (a > UINT64_MAX - b) return false;
    out = a + b;
    return true;
}
inline bool CheckedMul(uint64_t a, uint64_t b, uint64_t &out) {
    if (b && a > UINT64_MAX / b) return false;
    out = a * b;
    return true;
}
inline bool Align(uint64_t n, uint64_t &out) {
    if (!CheckedAdd(n, ALIGNMENT - 1, out)) return false;
    out &= ~(ALIGNMENT - 1);
    return true;
}

inline bool MakeLayout(uint32_t k, uint32_t v, uint64_t sequences,
                       uint64_t heads, uint32_t aic, Layout &out) {
    const bool square = k == v && (k == 60 || k == 64 || k == 100 || k == 128 || k == 256);
    if ((!square && !(k == 64 && v == 32)) || !sequences || !heads || !aic) return false;
    Layout l{};
    auto &g = l.group;
    auto &r = g.record;
    r.paddedK = (k + 15U) & ~15U;
    r.paddedV = (v + 15U) & ~15U;
    r.scoreBytes = uint64_t(CHUNK_ROWS) * CHUNK_ROWS * sizeof(float);
    r.keyBytes = uint64_t(CHUNK_ROWS) * r.paddedK * sizeof(float);
    r.valueBytes = uint64_t(CHUNK_ROWS) * r.paddedV * sizeof(float);
    r.stateBytes = uint64_t(r.paddedK) * r.paddedV * sizeof(float);
    r.score = 0;
    r.key = uint32_t(Score::Count) * r.scoreBytes;
    r.value = r.key + uint32_t(Key::Count) * r.keyBytes;
    r.state = r.value + uint32_t(Value::Count) * r.valueBytes;
    r.small = r.state + uint32_t(State::Count) * r.stateBytes;
    if (!Align(r.small + 16 * CHUNK_ROWS + 256, r.bytes)) return false;
    g.inputs = RECORDS * r.bytes;
    g.results = g.inputs + BANKS * INPUT_BANK_BYTES;
    g.exchange = g.results + BANKS * RESULT_BANK_BYTES;
    if (!Align(g.exchange + 32 * CHUNK_ROWS, g.bytes)) return false;
    if (!CheckedMul(sequences, heads, l.workCount)) return false;
    l.blocks = l.workCount < aic ? uint32_t(l.workCount) : aic;
    if (!CheckedMul(l.blocks, g.bytes, l.partial)) return false;
    if (!Align(4ULL * (r.paddedK + 1), l.partialStride)) return false;
    uint64_t partialBytes;
    if (!CheckedMul(l.workCount, l.partialStride, partialBytes) ||
        !CheckedAdd(l.partial, partialBytes, l.bytes)) return false;
    out = l;
    return true;
}

struct Chunk {
    uint64_t token, globalChunk;
    uint32_t scan, physical, rows, record;
};
KDA_F32_DEV constexpr uint32_t ChunkCount(uint32_t length) {
    return length / CHUNK_ROWS + uint32_t(length % CHUNK_ROWS != 0);
}
KDA_F32_DEV constexpr Chunk Resolve(uint64_t start, uint32_t length, uint64_t firstChunk, uint32_t scan) {
    const uint32_t n = ChunkCount(length);
    if (scan >= n) return {0, 0, INVALID_SCAN, 0, 0, 0};
    const uint32_t physical = n - 1 - scan;
    const uint64_t local = uint64_t(physical) * CHUNK_ROWS;
    const uint32_t remaining = uint32_t(uint64_t(length) - local);
    return {start + local, firstChunk + physical, scan, physical,
            remaining < CHUNK_ROWS ? remaining : CHUNK_ROWS, scan % RECORDS};
}
} // namespace Saved

namespace BackwardPipeline {
struct Plan {
    Saved::GroupLayout records;
    KDA::Arch22::Pipeline64::Layout finalize;
    uint64_t finalizeOffset, terminal, accumulator, parameter, betaPartial, exchange, tape, bytes;
    uint64_t rebuildG, rebuildW, rebuildQg, rebuildKg, rebuildVn, rebuildU;
};
inline bool MakePlan(const Config &c, Plan &out) {
    Saved::Layout saved{};
    Plan p{};
    if (!Saved::MakeLayout(c.keys, c.values, 1, 1, 1, saved) ||
        !KDA::Arch22::Pipeline64::MakeLayout(c.keys, c.values, 1, 1, 1, 1, 0, p.finalize)) return false;
    p.records = saved.group;
    uint64_t cursor = saved.group.bytes;
    auto reserve = [&](uint64_t size, uint64_t &offset) {
        offset = cursor;
        uint64_t aligned;
        return Saved::Align(size, aligned) && Saved::CheckedAdd(cursor, aligned, cursor);
    };
    if (!reserve(p.finalize.groupBytes, p.finalizeOffset) ||
        !reserve(saved.group.record.stateBytes, p.terminal) ||
        !reserve((uint64_t(saved.group.record.paddedK) + 1) * 4, p.accumulator) ||
        !reserve((uint64_t(saved.group.record.paddedK) + 1) * 4, p.parameter) ||
        !reserve(2 * 64 * 4, p.betaPartial) || !reserve(64, p.exchange)) return false;
    uint64_t tapeBytes = 0;
    if (c.recompute && !Saved::CheckedMul(c.chunks, saved.group.record.stateBytes, tapeBytes)) return false;
    if (!reserve(tapeBytes, p.tape) || cursor > uint64_t(INT64_MAX)) return false;
    if (c.recompute) {
        uint64_t tokens, keyBytes, valueBytes;
        if (!Saved::CheckedMul(c.batch, c.tokens, tokens) ||
            !Saved::CheckedMul(tokens, uint64_t(c.keys) * 4, keyBytes) ||
            !Saved::CheckedMul(tokens, uint64_t(c.values) * 4, valueBytes)) return false;
        if (!reserve(keyBytes, p.rebuildG) || !reserve(keyBytes, p.rebuildW) ||
            !reserve(keyBytes, p.rebuildQg) || !reserve(keyBytes, p.rebuildKg) ||
            !reserve(valueBytes, p.rebuildVn) || !reserve(uint64_t(32) * c.values * 4, p.rebuildU)) return false;
    }
    if (cursor > uint64_t(INT64_MAX)) return false;
    p.bytes = cursor;
    out = p;
    return true;
}
} // namespace BackwardPipeline

struct Tiling {
    Config config;
    uint32_t blocks, outputMask;
    BackwardPipeline::Plan backwardPlan;
};
} // namespace KDA::Arch22::Fused32

#undef KDA_F32_DEV
