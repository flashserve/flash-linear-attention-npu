/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_KDA_BWD_FINALIZE_ARCH22_H
#define CHUNK_KDA_BWD_FINALIZE_ARCH22_H
#include "chunk_kda_bwd_finalize_cube.h"
#include "chunk_kda_bwd_finalize_vector.h"
#include "chunk_kda_bwd_finalize_gate.h"

namespace KDA::Arch22 {
// Two workspace generations overlap adjacent work items. Stage 12 reduces
// the parameter gradients after the AIV-only barrier in this same launch.
constexpr uint16_t VECTOR_RELEASE = 9;
constexpr uint16_t VECTOR_ACK = 10;
constexpr uint16_t S02_READY = 4;
constexpr uint16_t S6_READY = 6;

// Only the chunk permutation changes. Logical work still controls
// workspace generations, prefetch, collective flags and the final drain.
__aicore__ inline int64_t FinalizeChunkIndex(const FinalizeTilingData &tiling, int64_t work)
{
    const int64_t chunk = work % tiling.chunks;
    // Reverse alternate head pairs so adjacent full/tail chunks can
    // share a core over successive pairs without changing the work count.
    return tiling.isVariable && ((work / tiling.chunks) & 1) ? tiling.chunks - 1 - chunk : chunk;
}

__aicore__ inline ChunkInfo ResolveChunk(const FinalizeTilingData &tiling, const __gm__ int64_t *cu,
                                         const __gm__ int64_t *indices,
                                         int64_t chunkIndex)
{
    ChunkInfo chunk;
    if (tiling.isVariable) {
        chunk.sequence = indices[2 * chunkIndex];
        chunk.localChunk = indices[2 * chunkIndex + 1];
        chunk.tokenStart = cu[chunk.sequence] + chunk.localChunk * CHUNK_SIZE;
        const int64_t remaining = cu[chunk.sequence + 1] - chunk.tokenStart;
        chunk.validRows = remaining < CHUNK_SIZE ? remaining : CHUNK_SIZE;
    } else {
        const int64_t chunksPerSequence = (tiling.tokens + CHUNK_SIZE - 1) / CHUNK_SIZE;
        chunk.sequence = chunkIndex / chunksPerSequence;
        chunk.localChunk = chunkIndex % chunksPerSequence;
        chunk.tokenStart = chunk.localChunk * CHUNK_SIZE;
        const int64_t remaining = tiling.tokens - chunk.tokenStart;
        chunk.validRows = remaining < CHUNK_SIZE ? remaining : CHUNK_SIZE;
    }
    return chunk;
}

struct FinalizeLane {
    ChunkInfo chunk;
    int64_t index;
    int64_t head;
};

struct FinalizePair {
    FinalizeLane first;
    FinalizeLane second;

    __aicore__ inline const FinalizeLane &Lane(uint32_t owner) const
    {
        return owner == 0 ? first : second;
    }

    __aicore__ inline uint32_t SecondRows(int64_t heads) const
    {
        return second.head < heads ? second.chunk.validRows : 0;
    }
};

// For an odd number of heads, the final head may use both lanes for
// different chunks. Only trailing work may have an absent second lane.
// This keeps S0's state prefetch valid across every pair transition.
__aicore__ inline FinalizePair ResolveFinalizePair(const FinalizeTilingData &tiling, const __gm__ int64_t *cu,
                                                   const __gm__ int64_t *indices, int64_t work, int64_t pairedChunks)
{
    const int64_t head = (work / tiling.chunks) * HEADS_PER_WORK;
    const int64_t index = FinalizeChunkIndex(tiling, work);
    FinalizeLane first{ResolveChunk(tiling, cu, indices, index), index, head};
    FinalizeLane second{first.chunk, index, head + 1};
    if (pairedChunks && head + 1 == tiling.heads) {
        // Pair equal-sized prefixes and suffixes. All unpaired chunks
        // form a contiguous tail so an idle second lane never reactivates.
        const int64_t split = tiling.chunks - pairedChunks;
        const int64_t position = work % tiling.chunks;
        if (position < pairedChunks) {
            const int64_t partner = FinalizeChunkIndex(tiling, work + split);
            second = {ResolveChunk(tiling, cu, indices, partner), partner, head};
            // S10_FIRST_READY is published by owner zero. It must always
            // have work, including the upper band of a mismatched pair.
            if (first.chunk.validRows < second.chunk.validRows) {
                return {second, first};
            }
        }
    }
    return {first, second};
}

// A missing band participates in the same collective as a missing head.
// Do not touch its UB/GM data or release the S5 bank before the real band.
template <uint32_t LAST_STAGE>
__aicore__ inline void WaitEmptyFinalizeBand()
{
    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(BAND_READY);
    AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE3>(BAND_LOADED);
    if constexpr (LAST_STAGE >= 10) {
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(BAND_READY);
    }
    if constexpr (LAST_STAGE >= 9) {
        AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(S8_READY);
        AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(S8_SECOND_READY);
    }
    if constexpr (LAST_STAGE >= 10) {
        AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE3>(S10_FIRST_READY);
        AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE3>(BAND_LOADED);
    }
}

template <bool Q_NORM, typename BetaT>
__aicore__ inline void RunFinalize(GM_ADDR k, GM_ADDR v, GM_ADDR gk, GM_ADDR akk, GM_ADDR vNew, GM_ADDR h,
                                         GM_ADDR dh, GM_ADDR dvScan, GM_ADDR beta, GM_ADDR dv, GM_ADDR q, GM_ADDR dqRaw,
                                         float scale, GM_ADDR dAqk, GM_ADDR dq, GM_ADDR qRstd, GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
                                         GM_ADDR workspace, GM_ADDR capture, GM_ADDR trace, FinalizeTilingData tiling,
                                         FinalizeTailArgs tail)
{
    constexpr uint32_t LAST_STAGE = 12;
    constexpr bool CAPTURE = false;
    uint32_t core = AscendC::GetBlockIdx();
    if ASCEND_IS_AIV {
        core /= AscendC::GetSubBlockNum();
    }
    const int64_t originalWorks = ((tiling.heads + 1) / HEADS_PER_WORK) * tiling.chunks;
    // Packing takes at most one chunk out of each pair. Leave at
    // least one work per launched AIC, even for a one-wave schedule.
    const int64_t spare = originalWorks - tiling.usedCoreNum;
    const int64_t capacity = spare < tiling.chunks / 2 ? spare : tiling.chunks / 2;
    const bool savesRound =
        (originalWorks - capacity - 1) / tiling.usedCoreNum < (originalWorks - 1) / tiling.usedCoreNum;
    const int64_t pairedChunks = !CAPTURE && LAST_STAGE == 12 && (tiling.heads & 1) && savesRound ? capacity : 0;
    const int64_t workCount = originalWorks - pairedChunks;
    const auto *cu = reinterpret_cast<const __gm__ int64_t *>(cuSeqlens);
    const auto *indices = reinterpret_cast<const __gm__ int64_t *>(chunkIndices);
    AscendC::TPipe pipe;
    if ASCEND_IS_AIC {
        ChunkKdaBwdFinalizeCube cube;
        cube.Init(v, akk, vNew, h, dh, dvScan, workspace, &pipe);
        FinalizePair pending = ResolveFinalizePair(tiling, cu, indices, core, pairedChunks);
        FinalizePair retiring{};
        for (int64_t work = core; work < workCount; work += tiling.usedCoreNum) {
            const uint32_t bank = LAST_STAGE >= 3 ? (work / tiling.usedCoreNum) & 1 : 0;
            const FinalizePair current = pending;
            if (LAST_STAGE < 2 || work == core) {
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE1>(WORK_OPEN);
            }
            if constexpr (LAST_STAGE >= 5) {
                if (work >= core + 2 * tiling.usedCoreNum) {
                    AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(WORKSPACE_FREE + bank);
                }
            }
            for (uint32_t owner = 0; owner < HEADS_PER_WORK; ++owner) {
                const auto &lane = current.Lane(owner);
                if (lane.head < tiling.heads) {
                    cube.LoadStage0Inputs(tiling, lane.chunk, lane.index, lane.head, owner, work == core,
                                          LAST_STAGE >= 4 ? bank : 0);
                }
            }
            const int64_t nextWork = work + tiling.usedCoreNum;
            if (nextWork < workCount) {
                pending = ResolveFinalizePair(tiling, cu, indices, nextWork, pairedChunks);
            }
            for (uint32_t owner = 0; owner < HEADS_PER_WORK; ++owner) {
                const auto &lane = current.Lane(owner);
                if (lane.head < tiling.heads) {
                    cube.Stage0<CAPTURE, (LAST_STAGE >= 5 && !CAPTURE)>(tiling, lane.chunk, lane.index, lane.head,
                                                                        owner, core, capture, bank,
                                                                        LAST_STAGE >= 4 ? bank : 0);
                    if constexpr (LAST_STAGE < 2) {
                        cube.WaitDw(owner);
                        cube.ReleaseAkk(owner);
                    }
                    if constexpr (LAST_STAGE >= 2) {
                        if (owner + 1 == HEADS_PER_WORK || current.second.head >= tiling.heads) {
                            AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(KE_READY);
                            for (uint32_t keOwner = 0; keOwner < HEADS_PER_WORK; ++keOwner) {
                                if (current.Lane(keOwner).head < tiling.heads) {
                                    cube.LoadKe(keOwner, core, bank, current.Lane(keOwner).chunk.validRows);
                                }
                            }
                            // kE is now protected in L1. Vector can prepare the next work
                            // while Cube consumes the current one; akk has its own free
                            // event.
                            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(VECTOR_RELEASE);
                            if (work + tiling.usedCoreNum < workCount) {
                                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(WORK_OPEN);
                            }
                        }
                    }
                    // Prime the second work while the first S0 drains. In steady
                    // state move this prefetch past S6 so it cannot delay S2.
                    if ((LAST_STAGE < 8 || CAPTURE || work == core) && nextWork < workCount &&
                        pending.Lane(owner).head < tiling.heads) {
                        const auto &next = pending.Lane(owner);
                        cube.PreloadState(tiling, next.chunk, next.index, next.head, owner);
                    }
                }
            }
            if constexpr (LAST_STAGE < 2) {
                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(KE_READY);
            }
            if constexpr (LAST_STAGE >= 2) {
                for (uint32_t owner = 0; owner < HEADS_PER_WORK; ++owner) {
                    const auto &lane = current.Lane(owner);
                    if (lane.head < tiling.heads) {
                        cube.Stage2<CAPTURE>(tiling, lane.index, lane.head, owner, core, capture, bank,
                                             LAST_STAGE >= 4);
                    }
                }
            }
            if constexpr (LAST_STAGE < 2) {
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE1>(VECTOR_RELEASE);
            }
            if constexpr (LAST_STAGE >= 3) {
                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(S02_READY + bank);
                // Two GM generations: retire the previous consumer before reusing its
                // bank.
                if (work != core) {
                    AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(VECTOR_ACK + (bank ^ 1));
                    if constexpr (LAST_STAGE >= 4) {
                        const auto &ready = retiring;
                        const uint32_t readyBank = bank ^ 1;
                        for (uint32_t owner = 0; owner < HEADS_PER_WORK; ++owner) {
                            if (ready.Lane(owner).head < tiling.heads) {
                                cube.LoadZb(owner, core, readyBank);
                            }
                        }
                        for (uint32_t owner = 0; owner < HEADS_PER_WORK; ++owner) {
                            if (ready.Lane(owner).head < tiling.heads) {
                                cube.Stage4<CAPTURE, (LAST_STAGE >= 6)>(tiling, ready.Lane(owner).index,
                                                                        ready.Lane(owner).head, owner, readyBank,
                                                                        capture, core);
                            }
                        }
                        if constexpr (LAST_STAGE >= 6) {
                            for (uint32_t owner = 0; owner < HEADS_PER_WORK; ++owner) {
                                if (ready.Lane(owner).head < tiling.heads) {
                                    cube.Stage6<CAPTURE>(tiling, ready.Lane(owner).index, ready.Lane(owner).head, owner,
                                                         core, readyBank, capture);
                                }
                            }
                            if constexpr (LAST_STAGE >= 7) {
                                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(S6_READY + readyBank);
                                if constexpr (LAST_STAGE >= 8 && !CAPTURE) {
                                    // S8 and S10 use [48,112) KiB. The next work's
                                    // state lives above this range in each L1 slot.
                                    static_assert(L1_STAGE8 + 64 * 1024 <= L1_H);
                                    for (uint32_t owner = 0; owner < HEADS_PER_WORK; ++owner) {
                                        if (nextWork < workCount && pending.Lane(owner).head < tiling.heads) {
                                            const auto &next = pending.Lane(owner);
                                            cube.PreloadState(tiling, next.chunk, next.index, next.head, owner);
                                        }
                                    }
                                }
                                if constexpr (LAST_STAGE >= 8) {
                                    cube.Stage8<CAPTURE, (LAST_STAGE >= 9), (LAST_STAGE >= 10), (LAST_STAGE >= 11)>(
                                        tiling, ready.first.chunk, ready.first.index, ready.first.head, core, readyBank,
                                        capture, ready.SecondRows(tiling.heads));
                                }
                            }
                        }
                    }
                }
                retiring = current;
                if (work + tiling.usedCoreNum >= workCount) {
                    AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(VECTOR_ACK + bank);
                    if constexpr (LAST_STAGE >= 4) {
                        const auto &ready = current;
                        const uint32_t readyBank = bank;
                        for (uint32_t owner = 0; owner < HEADS_PER_WORK; ++owner) {
                            if (ready.Lane(owner).head < tiling.heads) {
                                cube.LoadZb(owner, core, readyBank);
                            }
                        }
                        for (uint32_t owner = 0; owner < HEADS_PER_WORK; ++owner) {
                            if (ready.Lane(owner).head < tiling.heads) {
                                cube.Stage4<CAPTURE, (LAST_STAGE >= 6)>(tiling, ready.Lane(owner).index,
                                                                        ready.Lane(owner).head, owner, readyBank,
                                                                        capture, core);
                            }
                        }
                        if constexpr (LAST_STAGE >= 6) {
                            for (uint32_t owner = 0; owner < HEADS_PER_WORK; ++owner) {
                                if (ready.Lane(owner).head < tiling.heads) {
                                    cube.Stage6<CAPTURE>(tiling, ready.Lane(owner).index, ready.Lane(owner).head, owner,
                                                         core, readyBank, capture);
                                }
                            }
                            if constexpr (LAST_STAGE >= 7) {
                                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(S6_READY + readyBank);
                                if constexpr (LAST_STAGE >= 8) {
                                    cube.Stage8<CAPTURE, (LAST_STAGE >= 9), (LAST_STAGE >= 10), (LAST_STAGE >= 11)>(
                                        tiling, ready.first.chunk, ready.first.index, ready.first.head, core, readyBank,
                                        capture, ready.SecondRows(tiling.heads));
                                }
                            }
                        }
                    }
                }
            } else {
                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(VECTOR_ACK);
            }
        }
        if constexpr (LAST_STAGE >= 5) {
            const int64_t last = core + ((workCount - 1 - core) / tiling.usedCoreNum) * tiling.usedCoreNum;
            if (last > core) {
                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(WORKSPACE_FREE + (((last / tiling.usedCoreNum) & 1) ^ 1));
            }
            AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(WORKSPACE_FREE + ((last / tiling.usedCoreNum) & 1));
        }
        cube.End();
    }
    if ASCEND_IS_AIV {
        const uint32_t owner = AscendC::GetSubBlockIdx();
        constexpr bool COMPACT_MASK = LAST_STAGE >= 11 && !CAPTURE;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
        pipe.InitBuffer(ubBuf, UB_BYTES);
        auto ub = ubBuf.Get<uint8_t>();
        auto record = ub[85 * 1024].ReinterpretCast<int64_t>();
        ChunkKdaBwdFinalizeVector<BetaT> vector;
        if constexpr (LAST_STAGE >= 1) {
            vector.Init(k, gk, h, dh, akk, workspace, ub, &pipe, tiling);
            if constexpr (LAST_STAGE >= 3) {
                vector.template InitStage3<COMPACT_MASK>(v, beta, dv);
            }
            if constexpr (LAST_STAGE >= 5) {
                vector.InitStage5(q, dqRaw, scale);
                if constexpr (LAST_STAGE >= 7) {
                    vector.InitStage7(dAqk);
                    if constexpr (LAST_STAGE >= 9) {
                        vector.InitStage9(dq, qRstd);
                        if constexpr (LAST_STAGE >= 11) {
                            vector.InitStage11(tail);
                        }
                    }
                }
            }
        }
        AscendC::GlobalTensor<int64_t> traceGm;
        traceGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(trace));
        const auto traceReady = pipe.AllocEventID<AscendC::HardEvent::S_MTE3>();
        const auto traceFree = pipe.AllocEventID<AscendC::HardEvent::MTE3_S>();
        if constexpr (CAPTURE && LAST_STAGE >= 3) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(traceFree);
        }
        FinalizeLane retiring{};
        bool retiringSkipUpper = false;
        for (int64_t work = core; work < workCount; work += tiling.usedCoreNum) {
            const uint32_t bank = LAST_STAGE >= 3 ? (work / tiling.usedCoreNum) & 1 : 0;
            const FinalizePair current = ResolveFinalizePair(tiling, cu, indices, work, pairedChunks);
            const auto &lane = current.Lane(owner);
            const int64_t chunkIndex = lane.index;
            const int64_t head = lane.head;
            const auto &chunk = lane.chunk;
            const bool skipUpper = current.first.chunk.validRows > 32 && chunk.validRows <= 32;
            AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(WORK_OPEN);
            if constexpr (LAST_STAGE >= 1) {
                if (head < tiling.heads) {
                    if (chunk.validRows == CHUNK_SIZE) {
                        vector.template Stage1<CAPTURE, (LAST_STAGE >= 5), true, (LAST_STAGE >= 5 && !CAPTURE)>(
                            tiling, chunk, chunkIndex, head, owner, core, capture, bank);
                    } else {
                        vector.template Stage1<CAPTURE, (LAST_STAGE >= 5), false, (LAST_STAGE >= 5 && !CAPTURE)>(
                            tiling, chunk, chunkIndex, head, owner, core, capture, bank);
                    }
                }
            }
            // The absent owner in an odd-head work also closes the collective.
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(KE_READY);
            if constexpr (LAST_STAGE >= 3) {
                // Send the next kE first; retire the preceding Stage 3 while Cube runs
                // Stage 2.
                if (work != core) {
                    const auto &retiringChunk = retiring.chunk;
                    const int64_t previousChunk = retiring.index;
                    const int64_t previousHead = retiring.head;
                    AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(S02_READY + (bank ^ 1));
                    if (previousHead < tiling.heads) {
                        if (retiringChunk.validRows == CHUNK_SIZE) {
                            vector.template Stage3<CAPTURE, true, COMPACT_MASK>(
                                tiling, retiringChunk, previousChunk, previousHead, owner, core, capture, bank ^ 1);
                        } else {
                            vector.template Stage3<CAPTURE, false, COMPACT_MASK>(
                                tiling, retiringChunk, previousChunk, previousHead, owner, core, capture, bank ^ 1);
                        }
                    }
                    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(VECTOR_ACK + (bank ^ 1));
                    if constexpr (LAST_STAGE >= 5) {
                        if (previousHead < tiling.heads) {
                            if (retiringChunk.validRows == CHUNK_SIZE) {
                                vector
                                    .template Stage5<CAPTURE, true, !CAPTURE, (LAST_STAGE >= 11 && !CAPTURE && !Q_NORM),
                                                     (LAST_STAGE >= 11 && !CAPTURE)>(tiling, retiringChunk,
                                                                                     previousChunk, previousHead, owner,
                                                                                     core, capture, bank ^ 1);
                            } else {
                                vector.template Stage5<CAPTURE, false, !CAPTURE, false, (LAST_STAGE >= 11 && !CAPTURE)>(
                                    tiling, retiringChunk, previousChunk, previousHead, owner, core, capture, bank ^ 1);
                            }
                        }
                        if constexpr (LAST_STAGE >= 7) {
                            AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(S6_READY + (bank ^ 1));
                            if (previousHead < tiling.heads) {
                                if (retiringSkipUpper) {
                                    WaitEmptyFinalizeBand<LAST_STAGE>();
                                }
                                vector.template Stage7<CAPTURE, (LAST_STAGE >= 8), (LAST_STAGE >= 9), Q_NORM,
                                                       (LAST_STAGE >= 10), (LAST_STAGE >= 11)>(
                                    tiling, retiringChunk, previousChunk, previousHead, owner, core, capture, bank ^ 1);
                            } else if constexpr (LAST_STAGE >= 8) {
                                for (int32_t start = ((retiringChunk.validRows - 1) / 32) * 32; start >= 0;
                                     start -= 32) {
                                    WaitEmptyFinalizeBand<LAST_STAGE>();
                                }
                            }
                        }
                        if constexpr (LAST_STAGE >= 11 && !CAPTURE) {
                            if (previousHead >= tiling.heads) {
                                // An absent partner has no workspace accesses to drain.
                                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(WORKSPACE_FREE + (bank ^ 1));
                            }
                        } else {
                            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(WORKSPACE_FREE + (bank ^ 1));
                        }
                    }
                }
                retiring = lane;
                retiringSkipUpper = skipUpper;
                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(VECTOR_RELEASE);
                if (work + tiling.usedCoreNum >= workCount) {
                    AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(S02_READY + bank);
                    if (head < tiling.heads) {
                        if (chunk.validRows == CHUNK_SIZE) {
                            vector.template Stage3<CAPTURE, true, COMPACT_MASK>(
                                tiling, chunk, chunkIndex, head, owner, core, capture, bank);
                        } else {
                            vector.template Stage3<CAPTURE, false, COMPACT_MASK>(
                                tiling, chunk, chunkIndex, head, owner, core, capture, bank);
                        }
                    }
                    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(VECTOR_ACK + bank);
                    if constexpr (LAST_STAGE >= 5) {
                        if (head < tiling.heads) {
                            if (chunk.validRows == CHUNK_SIZE) {
                                vector.template Stage5<CAPTURE, true, !CAPTURE, (LAST_STAGE >= 11 && !CAPTURE && !Q_NORM),
                                              (LAST_STAGE >= 11 && !CAPTURE)>(
                                    tiling, chunk, chunkIndex, head, owner, core, capture, bank);
                            } else {
                                vector.template Stage5<CAPTURE, false, !CAPTURE, false, (LAST_STAGE >= 11 && !CAPTURE)>(
                                    tiling, chunk, chunkIndex, head, owner, core, capture, bank);
                            }
                        }
                        if constexpr (LAST_STAGE >= 7) {
                            AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(S6_READY + bank);
                            if (head < tiling.heads) {
                                if (skipUpper) {
                                    WaitEmptyFinalizeBand<LAST_STAGE>();
                                }
                                vector.template Stage7<CAPTURE, (LAST_STAGE >= 8), (LAST_STAGE >= 9), Q_NORM, (LAST_STAGE >= 10),
                                              (LAST_STAGE >= 11)>(tiling, chunk, chunkIndex, head, owner, core, capture,
                                                                  bank);
                            } else if constexpr (LAST_STAGE >= 8) {
                                for (int32_t start = ((chunk.validRows - 1) / 32) * 32; start >= 0; start -= 32) {
                                    WaitEmptyFinalizeBand<LAST_STAGE>();
                                }
                            }
                        }
                        if constexpr (LAST_STAGE >= 11 && !CAPTURE) {
                            if (head >= tiling.heads) {
                                // An absent partner has no workspace accesses to drain.
                                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(WORKSPACE_FREE + bank);
                            }
                        } else {
                            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(WORKSPACE_FREE + bank);
                        }
                    }
                }
            } else {
                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(VECTOR_RELEASE);
            }
            if constexpr (CAPTURE) {
                if constexpr (LAST_STAGE >= 3) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(traceFree);
                }
                record.SetValue(0, work);
                record.SetValue(1, core);
                record.SetValue(2, owner);
                record.SetValue(3, head);
                record.SetValue(4, chunkIndex);
                record.SetValue(5, work / tiling.usedCoreNum + 1);
                record.SetValue(6, tiling.usedCoreNum);
                record.SetValue(7, chunk.validRows);
                record.SetValue(8, head < tiling.heads ? 1 : 0);
                record.SetValue(9, LAST_STAGE);
                record.SetValue(10, 7); // WORK_OPEN waited, KE_READY sent, VECTOR_RELEASE waited.
                record.SetValue(11, AscendC::GetBlockNum());
                record.SetValue(12, AscendC::GetSubBlockNum());
                record.SetValue(13, AscendC::GetBlockIdx());
                record.SetValue(14, static_cast<int64_t>(core) * WS_CORE_BYTES + owner * WS_HEAD_BYTES +
                                        bank * WS_BANK_BYTES);
                record.SetValue(15, 0);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(traceReady);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(traceReady);
                AscendC::DataCopy(traceGm[(work * HEADS_PER_WORK + owner) * 16], record, 16);
                if constexpr (LAST_STAGE >= 3) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(traceFree);
                }
            }
            if constexpr (LAST_STAGE < 3) {
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(VECTOR_ACK);
            }
            if constexpr (LAST_STAGE < 3) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(traceFree);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(traceFree);
            }
        }
        if constexpr (CAPTURE && LAST_STAGE >= 3) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(traceFree);
        }
        pipe.ReleaseEventID<AscendC::HardEvent::S_MTE3>(traceReady);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE3_S>(traceFree);
        if constexpr (LAST_STAGE >= 1) {
            vector.End();
        }
        if constexpr (LAST_STAGE == 12) {
            // Every Stage 8 flag-14 notification has been consumed, including
            // the absent owner of an odd-head work. All partial writes finish
            // before the AIV-only barrier reuses flag 14.
            AscendC::SyncAll<true>();
            FinalizeStage12(tail, tiling, pipe, ub.ReinterpretCast<float>(),
                            AscendC::GetBlockIdx(), tiling.usedCoreNum * HEADS_PER_WORK);
        }
    }
}


} // namespace KDA::Arch22
#endif
