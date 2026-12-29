/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * FlashKdaFwd Chunk-32 lookahead sliding pipeline (Atlas A2/A3, DAV_2201):
 *   - 5-slot ring per stream (kBatchW = 5) decouples S0/S1/S2 from PreFwdH/FwdH_Core/S6 with
 *     zero cross-core wait in steady state and Inter-Task Pipeline Linking across Dual-Stream tasks:
 *       AIV: S0(c+4) + fused ||M||_inf-gated S2(c+2) -> 2-tile antipodal-BG2 S6(c)
 *       AIC: FwdH_Core(c) [deferred strided gAttn] -> S1(c+3) -> PreFwdH(c+1) [adaptive C_Inv + w/u] -> gAttn(c)
 */
#pragma once
#include "../flash_kda_fwd_struct.h"
#include "flash_kda_fwd_cube.h"
#include "flash_kda_fwd_vec.h"

namespace FlashKdaFwdArch22 {

__aicore__ inline GM_ADDR SlotPtr(GM_ADDR coreBase, uint32_t s, uint32_t k)
{
    return coreBase + uint64_t(s * kBatchW + k) * kWsSlotBytes;
}

__aicore__ inline GM_ADDR SlotPtr8(GM_ADDR coreBase, uint32_t c)
{
    return coreBase + uint64_t(c & 7U) * kWsSlotBytes;
}

__aicore__ inline GM_ADDR SlotPtr10(GM_ADDR coreBase, uint32_t p5, uint32_t sub)
{
    return coreBase + uint64_t(p5 * 2U + sub) * kWsSlotBytes;
}

__aicore__ inline void GlobalBarrierMix()
{
#if defined(__DAV_C220_VEC__)
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagSplitV2C);
    AscendC::CrossCoreWaitFlag(kFlagSplitC2V);
#else
    AscendC::CrossCoreWaitFlag(kFlagSplitV2C);
    AscendC::CrossCoreSetFlag<0, PIPE_FIX>(kFlagSplitAllC);
    AscendC::CrossCoreWaitFlag(kFlagSplitAllC);
    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagSplitC2V);
#endif
}

__aicore__ inline void LocalBarrierMix()
{
#if defined(__DAV_C220_VEC__)
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagSplitV2C);
    AscendC::CrossCoreWaitFlag(kFlagSplitC2V);
#else
    AscendC::CrossCoreWaitFlag(kFlagSplitV2C);
    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagSplitC2V);
#endif
}

template <uint32_t SaveKey, uint32_t GateKey>
__aicore__ inline void RunFlashKdaFwdKernel(const FlashKdaFwdTiling &t, __gm__ FlashKdaFwdTilingData *plan,
                                            GM_ADDR workspace, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
                                            GM_ADDR initialState, GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR attnOut,
                                            GM_ADDR finalState, GM_ADDR chunkStates, GM_ADDR aqk, GM_ADDR akk,
                                            GM_ADDR w, GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR vNew, GM_ADDR gCumsum,
                                            GM_ADDR qNorm, GM_ADDR qRstd, GM_ADDR kNorm, GM_ADDR kRstd, GM_ADDR betaAct)
{
#if defined(__DAV_C220_VEC__)
    const uint32_t subIdx = static_cast<uint32_t>(AscendC::GetSubBlockIdx());
    const uint32_t coreIdx = static_cast<uint32_t>(AscendC::GetBlockIdx()) / 2U;
#else
    const uint32_t coreIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
#endif
    if (coreIdx >= t.blockDim) {
        return;
    }

    __gm__ uint32_t *coreRanges = plan->coreRanges;
    const uint32_t taskBegin = AscendC::ReadGmByPassDCache<uint32_t>(coreRanges + coreIdx);
    const uint32_t taskEnd = AscendC::ReadGmByPassDCache<uint32_t>(coreRanges + coreIdx + 1U);
    if (taskBegin >= taskEnd && t.splitNumSegs == 0U) {
        return;
    }

    __gm__ FlashKdaFwdTask *tasks = plan->tasks;
    GM_ADDR coreBase = workspace + uint64_t(coreIdx) * kWsCoreBytes;
    AscendC::TPipe pipe;

#if defined(__DAV_C220_CUBE__)
    FlashKdaFwdCube cube;
    cube.Init(pipe);

    const uint32_t hvStrideElems = t.HV * kHeadDim;
    const uint64_t seqStrideElems = uint64_t(t.S) * hvStrideElems;
    const bool linkGlobalOk =
        (SaveKey == 0U) && (GateKey == 0U) && (t.hasInitialState == 0U) &&
        ((t.outputMask & kOutBitChunkStates) == 0U) &&
        (((t.outputMask & kOutBitFinalState) == 0U) || (t.finalStateIsFp32 != 0U && t.stateVFirst == 0U));
    GM_ADDR aicSlots0[5] = {SlotPtr(coreBase, 0U, 0U), SlotPtr(coreBase, 0U, 1U), SlotPtr(coreBase, 0U, 2U),
                            SlotPtr(coreBase, 0U, 3U), SlotPtr(coreBase, 0U, 4U)};
    GM_ADDR aicSlots1[5] = {SlotPtr(coreBase, 1U, 0U), SlotPtr(coreBase, 1U, 1U), SlotPtr(coreBase, 1U, 2U),
                            SlotPtr(coreBase, 1U, 3U), SlotPtr(coreBase, 1U, 4U)};
    bool aicLinkedIn = false;
    uint32_t aicCur = 0U, aicNxt = 1U, aicNxt3 = 3U, aicBank = 0U;

    for (uint32_t ti = taskBegin; ti < taskEnd; ++ti) {
        auto *task = tasks + ti;
        const uint32_t seqId = AscendC::ReadGmByPassDCache<uint32_t>(&task->seqId);
        const uint32_t tokStart = AscendC::ReadGmByPassDCache<uint32_t>(&task->tokStart);
        const uint32_t seqLen = AscendC::ReadGmByPassDCache<uint32_t>(&task->seqLen);
        const uint32_t hv0 = AscendC::ReadGmByPassDCache<uint32_t>(&task->hv0);
        const uint32_t hv1 = AscendC::ReadGmByPassDCache<uint32_t>(&task->hv1);
        const uint32_t flags = AscendC::ReadGmByPassDCache<uint32_t>(&task->flags);
        const uint32_t numChunks = (seqLen + kChunk - 1U) / kChunk;
        if (numChunks == 0U) {
            continue;
        }
        const bool isDual = (flags & kTaskFlagDual) != 0U;
        const bool isTimeSplit = (flags & kTaskFlagTimeSplit) != 0U;
        const bool segFirst = (!isTimeSplit) || ((flags & kTaskFlagSegFirst) != 0U);
        const uint32_t warmupChunks = isTimeSplit ? UnpackSplitWarmup(flags) : 0U;
        const bool zeroInitH = (t.hasInitialState == 0U) || (isTimeSplit && !segFirst);
        const uint64_t seqBaseOff = (t.layout < kLayoutTND) ? uint64_t(seqId) * seqStrideElems : 0ULL;

        // 2-AIV single-stream 10-slot 5-pair zero-wait split (SaveKey==0, GateKey==0, !isDual, numChunks>=9):
        //   Full 512 KiB L1 double-buffering on BOTH c0->c1 AND c1->(S1(p+3)+PreFwdH(p+1)), zero cross-core waits!
        if constexpr (SaveKey == 0 && GateKey == 0) {
            if (!isDual && numChunks >= 9U && (t.outputMask & kOutBitChunkStates) == 0U) {
                const uint32_t numPairs = (numChunks + 1U) / 2U;
                // Prologue: S1(pair 0,1,2) + PreFwdH(0) in bank=0
                for (uint32_t pp = 0; pp < 3U; ++pp) {
                    AscendC::CrossCoreWaitFlag(kFlagP1S0a);
                    cube.RunS1_Fused32(SlotPtr10(coreBase, pp, 0U), SlotPtr10(coreBase, pp, 1U), true);
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagP1S1);
                }
                AscendC::CrossCoreWaitFlag(kFlagP1S2);
                cube.RunPreFwdH(coreBase, SlotPtr10(coreBase, 0U, 0U), SlotPtr10(coreBase, 0U, 0U), false);

                uint64_t tokBaseOff = seqBaseOff + uint64_t(tokStart) * hvStrideElems;
                const uint64_t chunkOffStep = uint64_t(kChunk) * hvStrideElems;
                uint32_t pCur = 0U, pNxt = 1U, pNxt3 = 3U;
                for (uint32_t p = 0; p < numPairs; ++p) {
                    const uint32_t c0 = p * 2U;
                    const uint32_t c1 = c0 + 1U;
                    const bool hasC1 = (c1 < numChunks);
                    const bool hasNextPair = (p + 1U < numPairs);
                    const bool hasNext3Pair = (p + 3U < numPairs);
                    GM_ADDR sC0 = SlotPtr10(coreBase, pCur, 0U);
                    GM_ADDR sC1 = hasC1 ? SlotPtr10(coreBase, pCur, 1U) : sC0;

                    if (c0 > 0U) {
                        AscendC::CrossCoreWaitFlag(kFlagP2HReady);
                    }
                    const uint32_t rem0 = seqLen - c0 * kChunk;
                    const uint32_t validM0 = (c0 < warmupChunks) ? 0U : ((rem0 > kChunk) ? kChunk : rem0);
                    const uint64_t attnOff0 = tokBaseOff + uint64_t(hv0) * kHeadDim;
                    // Bank 0 -> prefetches PreFwdH(c1) into Bank 1; defer strided gAttn0 past PreFwdH(c1)!
                    cube.RunFwdH_Core(sC0, sC0, attnOut, attnOff0, attnOff0, validM0, hvStrideElems, false,
                                      kFlagP2DeltaReady, (c0 == 0U && zeroInitH), 0U, hasC1, false, nullptr, nullptr,
                                      hasC1, sC1, sC1, false, -1, false, false, kFlagP2Delta1Ready, hasC1, (c0 > 0U),
                                      true);
                    tokBaseOff += chunkOffStep;

                    if (hasC1) {
                        cube.RunPreFwdH_Preloaded(1U, false, true);
                        cube.EmitDeferredAttn(attnOut, attnOff0, attnOff0, validM0, hvStrideElems, false, true);
                        AscendC::CrossCoreWaitFlag(kFlagP2HReady);
                        const uint32_t rem1 = seqLen - c1 * kChunk;
                        const uint32_t validM1 = (c1 < warmupChunks) ? 0U : ((rem1 > kChunk) ? kChunk : rem1);
                        const uint64_t attnOff1 = tokBaseOff + uint64_t(hv0) * kHeadDim;
                        const uint32_t n3c1 = (p + 3U) * 2U + 1U;
                        const bool hasN3C1 = hasNext3Pair && (n3c1 < numChunks);
                        GM_ADDR s1A = hasNext3Pair ? SlotPtr10(coreBase, pNxt3, 0U) : sC1;
                        GM_ADDR s1B = hasN3C1 ? SlotPtr10(coreBase, pNxt3, 1U) : s1A;
                        GM_ADDR preN = hasNextPair ? SlotPtr10(coreBase, pNxt, 0U) : sC1;
                        // Bank 1 -> prefetches S1(p+3) + PreFwdH(p+1); defer strided gAttn1 past S1+PreFwdH!
                        cube.RunFwdH_Core(sC1, sC1, attnOut, attnOff1, attnOff1, validM1, hvStrideElems, false,
                                          kFlagP2DeltaReady, false, 1U, (hasNext3Pair || hasNextPair), hasNext3Pair,
                                          s1A, s1B, hasNextPair, preN, preN, true, hasN3C1 ? 1 : 0, false, false,
                                          kFlagP2Delta1Ready, hasNextPair, true, true);
                        tokBaseOff += chunkOffStep;

                        if (hasNext3Pair) {
                            cube.RunS1_Fused32_Preloaded(s1A, s1B, hasN3C1, 28672U);
                            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagP1S1);
                        }
                        if (hasNextPair) {
                            cube.RunPreFwdH_Preloaded(0U, false, true);
                            cube.EmitDeferredAttn(attnOut, attnOff1, attnOff1, validM1, hvStrideElems, false, true);
                        }
                    }
                    pCur = (pCur == 4U) ? 0U : (pCur + 1U);
                    pNxt = (pNxt == 4U) ? 0U : (pNxt + 1U);
                    pNxt3 = (pNxt3 == 4U) ? 0U : (pNxt3 + 1U);
                }
                continue;
            }
        }

        // 2-AIV single-stream 8-slot split (SaveKey==0, GateKey==0, !isDual, numChunks 4..8, no chunk_states):
        if constexpr (SaveKey == 0 && GateKey == 0) {
            if (!isDual && numChunks >= 4U && (t.outputMask & kOutBitChunkStates) == 0U) {
                const uint32_t numPairs = (numChunks + 1U) / 2U;
                // Prologue: S1 pair 0 (0,1), S1 pair 1 (2,3), PreFwdH(0)
                AscendC::CrossCoreWaitFlag(kFlagP1S0a);
                cube.RunS1_Fused32(SlotPtr8(coreBase, 0U), SlotPtr8(coreBase, 1U), true);
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagP1S1);

                AscendC::CrossCoreWaitFlag(kFlagP1S0a);
                cube.RunS1_Fused32(SlotPtr8(coreBase, 2U), SlotPtr8(coreBase, 3U), true);
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagP1S1);

                AscendC::CrossCoreWaitFlag(kFlagP1S2);
                cube.RunPreFwdH(coreBase, SlotPtr8(coreBase, 0U), SlotPtr8(coreBase, 0U), false);

                uint64_t tokBaseOff = seqBaseOff + uint64_t(tokStart) * hvStrideElems;
                const uint64_t chunkOffStep = uint64_t(kChunk) * hvStrideElems;
                for (uint32_t p = 0; p < numPairs; ++p) {
                    const uint32_t c0 = p * 2U;
                    const uint32_t c1 = c0 + 1U;
                    const bool hasC1 = (c1 < numChunks);
                    const bool hasNextPair = (p + 1U < numPairs);
                    const bool hasNext2Pair = (p + 2U < numPairs);

                    // Chunk c0 = 2p
                    if (c0 > 0U) {
                        AscendC::CrossCoreWaitFlag(kFlagP2HReady);
                    }
                    const uint32_t rem0 = seqLen - c0 * kChunk;
                    const uint32_t validM0 = (c0 < warmupChunks) ? 0U : ((rem0 > kChunk) ? kChunk : rem0);
                    const uint64_t attnOff0 = tokBaseOff + uint64_t(hv0) * kHeadDim;
                    // Double-buffered L1 on Wave 3: prefetch already-ready PreFwdH(c1) into bank=1 during FwdH_Core(c0,
                    // bank=0)!
                    GM_ADDR c1Slot = hasC1 ? SlotPtr8(coreBase, c1) : SlotPtr8(coreBase, c0);
                    cube.RunFwdH_Core(SlotPtr8(coreBase, c0), SlotPtr8(coreBase, c0), attnOut, attnOff0, attnOff0,
                                      validM0, hvStrideElems, false, kFlagP2DeltaReady, (c0 == 0U && zeroInitH), 0U,
                                      hasC1, false, nullptr, nullptr, hasC1, c1Slot, c1Slot, false);
                    tokBaseOff += chunkOffStep;

                    if (hasC1) {
                        // PreFwdH(c1) already preloaded in bank=1 -> ZERO MTE2 wait, ZERO FIX_M wait!
                        cube.RunPreFwdH_Preloaded(1U, false);
                        AscendC::CrossCoreWaitFlag(kFlagP2HReady);
                        const uint32_t rem1 = seqLen - c1 * kChunk;
                        const uint32_t validM1 = (c1 < warmupChunks) ? 0U : ((rem1 > kChunk) ? kChunk : rem1);
                        const uint64_t attnOff1 = tokBaseOff + uint64_t(hv0) * kHeadDim;
                        cube.RunFwdH_Core(c1Slot, c1Slot, attnOut, attnOff1, attnOff1, validM1, hvStrideElems, false,
                                          kFlagP2DeltaReady, false, 1U);
                        tokBaseOff += chunkOffStep;
                    }
                    if (hasNextPair) {
                        const uint32_t nc0 = (p + 1U) * 2U;
                        AscendC::CrossCoreWaitFlag(kFlagP1S2);
                        cube.RunPreFwdH(coreBase, SlotPtr8(coreBase, nc0), SlotPtr8(coreBase, nc0), false);
                    }
                    if (hasNext2Pair) {
                        const uint32_t n2c0 = (p + 2U) * 2U;
                        const uint32_t n2c1 = n2c0 + 1U;
                        const bool hasN2C1 = (n2c1 < numChunks);
                        AscendC::CrossCoreWaitFlag(kFlagP1S0a);
                        cube.RunS1_Fused32(SlotPtr8(coreBase, n2c0), SlotPtr8(coreBase, hasN2C1 ? n2c1 : n2c0),
                                           hasN2C1);
                        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagP1S1);
                    }
                }
                continue;
            }
        }

        // Full 5-slot zero-cross-core-wait pipeline with Inter-Task Pipeline Linking (SaveKey==0 && GateKey==0 &&
        // numChunks>=5):
        //   Eliminates the ~41 us/task prologue+epilogue bubble across consecutive Dual-Stream tasks on the same core!
        if constexpr (SaveKey == 0 && GateKey == 0) {
            if (numChunks >= 5U) {
                bool linkOut = false;
                if (linkGlobalOk && isDual && (ti + 1U < taskEnd)) {
                    auto *ntk = tasks + (ti + 1U);
                    const uint32_t nSeqLen = AscendC::ReadGmByPassDCache<uint32_t>(&ntk->seqLen);
                    const uint32_t nFlags = AscendC::ReadGmByPassDCache<uint32_t>(&ntk->flags);
                    const uint32_t nNumChunks = (nSeqLen + kChunk - 1U) / kChunk;
                    linkOut = ((nFlags & kTaskFlagDual) != 0U) && (nNumChunks >= 5U);
                }
                if (!aicLinkedIn) {
                    aicCur = 0U;
                    aicNxt = 1U;
                    aicNxt3 = 3U;
                    aicBank = 0U;
                    for (uint32_t p = 0; p < 3U; ++p) {
                        AscendC::CrossCoreWaitFlag(kFlagP1S0a);
                        cube.RunS1_Fused32(SlotPtr(coreBase, 0U, p), SlotPtr(coreBase, 1U, p), isDual);
                        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagP1S1);
                    }
                    AscendC::CrossCoreWaitFlag(kFlagP1S2);
                    cube.RunPreFwdH(coreBase, SlotPtr(coreBase, 0U, 0U), SlotPtr(coreBase, 1U, 0U), isDual);
                }

                uint64_t tokBaseOff = seqBaseOff + uint64_t(tokStart) * hvStrideElems;
                const uint64_t chunkOffStep = uint64_t(kChunk) * hvStrideElems;
                for (uint32_t c = 0; c < numChunks; ++c) {
                    const uint32_t bank = aicBank;
                    const bool isLastChunk = (c + 1U == numChunks);
                    const bool hasNext = (!isLastChunk) || linkOut;
                    const bool hasNext3 = (c + 3U < numChunks) || linkOut;
                    const uint32_t rem = seqLen - c * kChunk;
                    const uint32_t validM = (c < warmupChunks) ? 0U : ((rem > kChunk) ? kChunk : rem);
                    GM_ADDR cur0 = aicSlots0[aicCur];
                    GM_ADDR cur1 = aicSlots1[aicCur];
                    GM_ADDR s1Slot0 = hasNext3 ? aicSlots0[aicNxt3] : cur0;
                    GM_ADDR s1Slot1 = hasNext3 ? aicSlots1[aicNxt3] : cur1;
                    GM_ADDR preSlot0 = hasNext ? aicSlots0[aicNxt] : cur0;
                    GM_ADDR preSlot1 = hasNext ? aicSlots1[aicNxt] : cur1;

                    const uint64_t attnOff0 = tokBaseOff + uint64_t(hv0) * kHeadDim;
                    const uint64_t attnOff1 = isDual ? (tokBaseOff + uint64_t(hv1) * kHeadDim) : attnOff0;
                    const bool zeroH = (c == 0U && zeroInitH);
                    if (c > 0U) {
                        AscendC::CrossCoreWaitFlag(kFlagP2HReady);
                    }
                    cube.RunFwdH_Core(cur0, cur1, attnOut, attnOff0, attnOff1, validM, hvStrideElems, isDual,
                                      kFlagP2DeltaReady, zeroH, bank, true, hasNext3, s1Slot0, s1Slot1, hasNext,
                                      preSlot0, preSlot1, true, -1, isDual, (isDual && c > 0U), kFlagP2Delta1Ready,
                                      hasNext, (c > 0U));
                    if (hasNext3) {
                        cube.RunS1_Fused32_Preloaded(s1Slot0, s1Slot1, isDual);
                        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagP1S1);
                    }
                    if (hasNext) {
                        cube.RunPreFwdH_Preloaded(bank ^ 1U, isDual);
                        cube.EmitDeferredAttn(attnOut, attnOff0, attnOff1, validM, hvStrideElems, isDual, !isLastChunk);
                    }
                    aicCur = (aicCur == 4U) ? 0U : (aicCur + 1U);
                    aicNxt = (aicNxt == 4U) ? 0U : (aicNxt + 1U);
                    aicNxt3 = (aicNxt3 == 4U) ? 0U : (aicNxt3 + 1U);
                    aicBank ^= 1U;
                    tokBaseOff += chunkOffStep;
                }
                aicLinkedIn = linkOut;
                continue;
            }
        }

        // Prologue: S1(0), (if numChunks > 1) S1(1), and for SaveKey==0 PreFwdH(0) (w + u)
        const uint32_t preS1 = (numChunks > 1U) ? 2U : 1U;
        for (uint32_t p = 0; p < preS1; ++p) {
            AscendC::CrossCoreWaitFlag(kFlagP1S0a);
            if constexpr (GateKey == 0) {
                cube.RunS1_Fused32(SlotPtr(coreBase, 0U, p), SlotPtr(coreBase, 1U, p), isDual);
            } else {
                cube.RunS1_Block16(SlotPtr(coreBase, 0U, p));
                if (isDual) {
                    cube.RunS1_Block16(SlotPtr(coreBase, 1U, p));
                }
            }
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagP1S1);
        }
        if constexpr (SaveKey == 0) {
            AscendC::CrossCoreWaitFlag(kFlagP1S2);
            cube.RunPreFwdH(coreBase, SlotPtr(coreBase, 0U, 0U), SlotPtr(coreBase, 1U, 0U), isDual);
        }

        // Steady-state 2-chunk lookahead loop:
        //   SaveKey==0: FwdH_Core(c) [1.1us -> DeltaReady!] -> PreFwdH(c+1) [overlaps S0(c+2)!] -> S1(c+2) [overlaps
        //   S6(c)!]
        uint64_t tokBaseOff = seqBaseOff + uint64_t(tokStart) * hvStrideElems;
        const uint64_t chunkOffStep = uint64_t(kChunk) * hvStrideElems;
        for (uint32_t c = 0; c < numChunks; ++c) {
            const uint32_t cur = c & kBatchMask;
            const uint32_t nxt = (c + 1U) & kBatchMask;
            const uint32_t nxt2 = (c + 2U) & kBatchMask;
            const bool hasNext = (c + 1U < numChunks);
            const bool hasNext2 = (c + 2U < numChunks);
            const uint32_t rem = seqLen - c * kChunk;
            const uint32_t validM = (rem > kChunk) ? kChunk : rem;
            GM_ADDR cur0 = SlotPtr(coreBase, 0U, cur);
            GM_ADDR cur1 = SlotPtr(coreBase, 1U, cur);

            if constexpr (SaveKey == 0) {
                if (c > 0U) {
                    AscendC::CrossCoreWaitFlag(kFlagP2HReady);
                }
                const uint64_t attnOff0 = tokBaseOff + uint64_t(hv0) * kHeadDim;
                const uint64_t attnOff1 = isDual ? (tokBaseOff + uint64_t(hv1) * kHeadDim) : attnOff0;
                const bool zeroH = (c == 0U && t.hasInitialState == 0U);
                cube.RunFwdH_Core(cur0, cur1, attnOut, attnOff0, attnOff1, validM, hvStrideElems, isDual,
                                  kFlagP2DeltaReady, zeroH);
                if (hasNext) {
                    AscendC::CrossCoreWaitFlag(kFlagP1S2);
                    cube.RunPreFwdH(coreBase, SlotPtr(coreBase, 0U, nxt), SlotPtr(coreBase, 1U, nxt), isDual);
                }
            } else {
                AscendC::CrossCoreWaitFlag(kFlagP1S2);
                if (c > 0U) {
                    AscendC::CrossCoreWaitFlag(kFlagP2HReady);
                }
                cube.RunS3_Save(cur0, cur1, isDual, kFlagP2S3Ready);
                AscendC::CrossCoreWaitFlag(kFlagP2S4Ready);
                cube.RunS5_Save(cur0, cur1, isDual, kFlagP2DeltaReady);
            }

            if (hasNext2) {
                GM_ADDR n20 = SlotPtr(coreBase, 0U, nxt2);
                GM_ADDR n21 = SlotPtr(coreBase, 1U, nxt2);
                AscendC::CrossCoreWaitFlag(kFlagP1S0a);
                if constexpr (GateKey == 0) {
                    cube.RunS1_Fused32(n20, n21, isDual);
                } else {
                    cube.RunS1_Block16(n20);
                    if (isDual) {
                        cube.RunS1_Block16(n21);
                    }
                }
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagP1S1);
            }
            tokBaseOff += chunkOffStep;
        }
    }
    if constexpr (SaveKey == 0 && GateKey == 0) {
        if (t.splitNumSegs > 0U) {
            GlobalBarrierMix();
            GlobalBarrierMix();
            bool anyRepair = false;
            for (uint32_t s = 0U; s < t.splitNumSegs; ++s) {
                if (AscendC::ReadGmBypassDCache<int32_t>(PathASplitRepairAnyPtr(workspace, t.blockDim, s)) != 0) {
                    anyRepair = true;
                    break;
                }
            }
            if (__builtin_expect(anyRepair, false)) {
                for (uint32_t round = 1U; round < t.splitMaxP; ++round) {
                    for (uint32_t ti = taskBegin; ti < taskEnd; ++ti) {
                        auto *task = tasks + ti;
                        const uint32_t flags = AscendC::ReadGmByPassDCache<uint32_t>(&task->flags);
                        if (((flags & kTaskFlagTimeSplit) == 0U) || (UnpackSplitOrder(flags) != round)) {
                            continue;
                        }
                        LocalBarrierMix();
                        const int32_t cmd =
                            AscendC::ReadGmBypassDCache<int32_t>(PathASplitCoreCmdPtr(workspace, t.blockDim, coreIdx));
                        if (cmd != 0) {
                            const uint32_t seqId = AscendC::ReadGmByPassDCache<uint32_t>(&task->seqId);
                            const uint32_t tokStart = AscendC::ReadGmByPassDCache<uint32_t>(&task->tokStart);
                            const uint32_t seqLen = AscendC::ReadGmByPassDCache<uint32_t>(&task->seqLen);
                            const uint32_t hv0 = AscendC::ReadGmByPassDCache<uint32_t>(&task->hv0);
                            const uint32_t hv1 = AscendC::ReadGmByPassDCache<uint32_t>(&task->hv1);
                            const bool isDual = (flags & kTaskFlagDual) != 0U;
                            const uint32_t warmup = UnpackSplitWarmup(flags);
                            const uint32_t repTokStart = tokStart + warmup * kChunk;
                            const uint32_t repSeqLen = (seqLen > warmup * kChunk) ? (seqLen - warmup * kChunk) : 0U;
                            const uint32_t repChunks = (repSeqLen + kChunk - 1U) / kChunk;
                            if (repChunks > 0U) {
                                const uint64_t seqBaseOff =
                                    (t.layout < kLayoutTND) ? uint64_t(seqId) * seqStrideElems : 0ULL;
                                const uint32_t preS1 = (repChunks > 1U) ? 2U : 1U;
                                for (uint32_t p = 0U; p < preS1; ++p) {
                                    AscendC::CrossCoreWaitFlag(kFlagP1S0a);
                                    cube.RunS1_Fused32(SlotPtr(coreBase, 0U, p), SlotPtr(coreBase, 1U, p), isDual);
                                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagP1S1);
                                }
                                AscendC::CrossCoreWaitFlag(kFlagP1S2);
                                cube.RunPreFwdH(coreBase, SlotPtr(coreBase, 0U, 0U), SlotPtr(coreBase, 1U, 0U), isDual);

                                uint64_t tokBaseOff = seqBaseOff + uint64_t(repTokStart) * hvStrideElems;
                                const uint64_t chunkOffStep = uint64_t(kChunk) * hvStrideElems;
                                for (uint32_t c = 0U; c < repChunks; ++c) {
                                    const uint32_t cur = c & kBatchMask;
                                    const uint32_t nxt = (c + 1U) & kBatchMask;
                                    const uint32_t nxt2 = (c + 2U) & kBatchMask;
                                    const bool hasNext = (c + 1U < repChunks);
                                    const bool hasNext2 = (c + 2U < repChunks);
                                    const uint32_t rem = repSeqLen - c * kChunk;
                                    const uint32_t validM = (rem > kChunk) ? kChunk : rem;
                                    if (c > 0U) {
                                        AscendC::CrossCoreWaitFlag(kFlagP2HReady);
                                    }
                                    const uint64_t attnOff0 = tokBaseOff + uint64_t(hv0) * kHeadDim;
                                    const uint64_t attnOff1 =
                                        isDual ? (tokBaseOff + uint64_t(hv1) * kHeadDim) : attnOff0;
                                    cube.RunFwdH_Core(SlotPtr(coreBase, 0U, cur), SlotPtr(coreBase, 1U, cur), attnOut,
                                                      attnOff0, attnOff1, validM, hvStrideElems, isDual,
                                                      kFlagP2DeltaReady, false);
                                    if (hasNext) {
                                        AscendC::CrossCoreWaitFlag(kFlagP1S2);
                                        cube.RunPreFwdH(coreBase, SlotPtr(coreBase, 0U, nxt),
                                                        SlotPtr(coreBase, 1U, nxt), isDual);
                                    }
                                    if (hasNext2) {
                                        AscendC::CrossCoreWaitFlag(kFlagP1S0a);
                                        cube.RunS1_Fused32(SlotPtr(coreBase, 0U, nxt2), SlotPtr(coreBase, 1U, nxt2),
                                                           isDual);
                                        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagP1S1);
                                    }
                                    tokBaseOff += chunkOffStep;
                                }
                            }
                        }
                    }
                    GlobalBarrierMix();
                }
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif

#if defined(__DAV_C220_VEC__)
    FlashKdaFwdPtrs ptrs{q,   k, v, g,  beta, initialState, aLog,    dtBias, attnOut, finalState, chunkStates, aqk,
                         akk, w, u, qg, kg,   vNew,         gCumsum, qNorm,  qRstd,   kNorm,      kRstd,       betaAct};

    FlashKdaFwdVec vec;
    vec.template Init<SaveKey>(pipe, subIdx, t, coreBase);
    const bool linkGlobalOk =
        (SaveKey == 0U) && (GateKey == 0U) && (t.hasInitialState == 0U) &&
        ((t.outputMask & kOutBitChunkStates) == 0U) &&
        (((t.outputMask & kOutBitFinalState) == 0U) || (t.finalStateIsFp32 != 0U && t.stateVFirst == 0U));
    bool vecLinkedIn = false;
    uint32_t vCur = 0U, vNxt = 1U, vNxt2 = 2U, vNxt4 = 4U;

    for (uint32_t ti = taskBegin; ti < taskEnd; ++ti) {
        auto *task = tasks + ti;
        const uint32_t seqId = AscendC::ReadGmByPassDCache<uint32_t>(&task->seqId);
        const uint32_t tokStart = AscendC::ReadGmByPassDCache<uint32_t>(&task->tokStart);
        const uint32_t seqLen = AscendC::ReadGmByPassDCache<uint32_t>(&task->seqLen);
        const uint32_t chunkBase = AscendC::ReadGmByPassDCache<uint32_t>(&task->chunkBase);
        const uint32_t hk0 = AscendC::ReadGmByPassDCache<uint32_t>(&task->hk);
        const uint32_t hv0 = AscendC::ReadGmByPassDCache<uint32_t>(&task->hv0);
        const uint32_t hv1 = AscendC::ReadGmByPassDCache<uint32_t>(&task->hv1);
        const uint32_t flags = AscendC::ReadGmByPassDCache<uint32_t>(&task->flags);

        const uint32_t numChunks = (seqLen + kChunk - 1U) / kChunk;
        const bool isDual = (flags & kTaskFlagDual) != 0U;
        const bool isTimeSplit = (flags & kTaskFlagTimeSplit) != 0U;
        const bool segFirst = (!isTimeSplit) || ((flags & kTaskFlagSegFirst) != 0U);
        const bool segLast = (!isTimeSplit) || ((flags & kTaskFlagSegLast) != 0U);
        const uint32_t warmupChunks = isTimeSplit ? UnpackSplitWarmup(flags) : 0U;
        const uint32_t segId0 = isTimeSplit ? UnpackSplitSegId(chunkBase, 0U) : kInvalidSeg;
        const uint32_t segId1 = isTimeSplit ? UnpackSplitSegId(chunkBase, 1U) : kInvalidSeg;
        const bool shareQk = (flags & kTaskFlagShareQk) != 0U;
        const bool active = isDual || (subIdx == 0U);
        const uint32_t myS = isDual ? subIdx : 0U;
        const uint32_t myHv = (myS == 0U) ? hv0 : hv1;
        const uint32_t myHk = (myS == 0U) ? hk0 : (hv1 / t.G);
        const uint32_t mySegId = (myS == 0U) ? segId0 : segId1;
        const bool myEmitPub = (myS == 0U) ? ((hv0 % t.G) == 0U) : ((!shareQk) && ((hv1 % t.G) == 0U));

        // 2-AIV single-stream 10-slot 5-pair zero-wait split (SaveKey==0, GateKey==0, !isDual, numChunks>=9)
        if constexpr (SaveKey == 0 && GateKey == 0) {
            if (!isDual && numChunks >= 9U && (t.outputMask & kOutBitChunkStates) == 0U) {
                const uint32_t numPairs = (numChunks + 1U) / 2U;
                vec.LoadHeadParams(hv0, t, ptrs);
                if (isTimeSplit && !segFirst) {
                    vec.ZeroStateHalf();
                } else {
                    vec.InitStateHalf(seqId, hv0, SlotPtr10(coreBase, 0U, 0U), t, ptrs);
                }

                // Prologue: S0(pair 0,1,2,3) -> each fires P1S0a early; pair 3 prefetches pair 4!
                for (uint32_t pp = 0; pp < 4U; ++pp) {
                    const uint32_t c = pp * 2U + subIdx;
                    if (c < numChunks) {
                        const uint32_t cTok = tokStart + c * kChunk;
                        const uint32_t cRem = seqLen - c * kChunk;
                        const uint32_t cValidM = (cRem > kChunk) ? kChunk : cRem;
                        const bool hasNxtMy = (c + 2U < numChunks);
                        const uint32_t nRem = hasNxtMy ? (seqLen - (c + 2U) * kChunk) : 0U;
                        const uint32_t nValidM = (nRem > kChunk) ? kChunk : nRem;
                        vec.template RunS0_Chunk32<0, 0>(pp, seqId, cTok, cValidM, hk0, hv0, false,
                                                         SlotPtr10(coreBase, pp, subIdx), t, ptrs, hasNxtMy,
                                                         cTok + 2U * kChunk, nValidM, false, 0U, kChunk, nullptr, true,
                                                         kInvalidHead, kInvalidHead, true);
                    } else {
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);
                    }
                }
                // Prologue: S2(pair 0,1)
                for (uint32_t pp = 0; pp < 2U; ++pp) {
                    const uint32_t c = pp * 2U + subIdx;
                    AscendC::CrossCoreWaitFlag(kFlagP1S1);
                    if (c < numChunks) {
                        const uint32_t cTok = tokStart + c * kChunk;
                        const uint32_t cRem = seqLen - c * kChunk;
                        const uint32_t cValidM = (cRem > kChunk) ? kChunk : cRem;
                        vec.template RunS2_Solve32<0, 0>(pp, seqId, cTok, cValidM, hv0, SlotPtr10(coreBase, pp, subIdx),
                                                         t, ptrs);
                    }
                    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);
                }

                // Steady-state 5-pair loop: S6_Half(c0) -> S0(p+4)+fused S2(p+2) [0 wait!] -> S6_Half(c1) [0 wait!]
                uint32_t pCur = 0U, pNxt = 1U, pNxt2 = 2U, pNxt4 = 4U;
                for (uint32_t p = 0; p < numPairs; ++p) {
                    const uint32_t c0 = p * 2U;
                    const uint32_t c1 = c0 + 1U;
                    const bool hasC1 = (c1 < numChunks);
                    const bool hasNext2Pair = (p + 2U < numPairs);
                    const bool hasNext4Pair = (p + 4U < numPairs);
                    GM_ADDR sC0 = SlotPtr10(coreBase, pCur, 0U);
                    GM_ADDR sC1 = hasC1 ? SlotPtr10(coreBase, pCur, 1U) : sC0;

                    // Interleaved Mid-S0 S6_Half(c0):
                    //   S0 Part 1 (safe_gate+S2 ~1.1us) hides FwdH_Core(c0) -> Mid S6_Half(c0) fires P2HReady(c1)
                    //   -> S0 Part 2 (Cumsum..v_b ~1.9us) hides FwdH_Core(c1)+S1+PreFwdH -> S6_Half(c1) fires
                    //   P2HReady(nc0)!
                    if (__builtin_expect(hasNext4Pair, true)) {
                        const uint32_t c4 = (p + 4U) * 2U + subIdx;
                        const uint32_t c2 = (p + 2U) * 2U + subIdx;
                        const uint32_t c2Rem = seqLen - c2 * kChunk;
                        const uint32_t c2ValidM = (c2Rem > kChunk) ? kChunk : c2Rem;
                        if (__builtin_expect(c4 < numChunks, true)) {
                            const uint32_t c4Tok = tokStart + c4 * kChunk;
                            const uint32_t c4Rem = seqLen - c4 * kChunk;
                            const uint32_t c4ValidM = (c4Rem > kChunk) ? kChunk : c4Rem;
                            const bool hasNxtMy = (c4 + 2U < numChunks);
                            const uint32_t nRem = hasNxtMy ? (seqLen - (c4 + 2U) * kChunk) : 0U;
                            const uint32_t nValidM = (nRem > kChunk) ? kChunk : nRem;
                            vec.template RunS0_Chunk32<0, 0>(pNxt4, seqId, c4Tok, c4ValidM, hk0, hv0, false,
                                                             SlotPtr10(coreBase, pNxt4, subIdx), t, ptrs, hasNxtMy,
                                                             c4Tok + 2U * kChunk, nValidM, true, pNxt2, c2ValidM,
                                                             SlotPtr10(coreBase, pNxt2, subIdx), true, kInvalidHead,
                                                             kInvalidHead, true, true, sC0, sC1, hasC1);
                        } else {
                            // Odd numChunks tail on AIV1: run S2(p+2) -> Mid S6_Half(c0) -> P1S0a
                            AscendC::CrossCoreWaitFlag(kFlagP1S1);
                            if (c2 < numChunks) {
                                const uint32_t c2Tok = tokStart + c2 * kChunk;
                                vec.template RunS2_Solve32<0, 0>(pNxt2, seqId, c2Tok, c2ValidM, hv0,
                                                                 SlotPtr10(coreBase, pNxt2, subIdx), t, ptrs);
                            }
                            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);
                            AscendC::CrossCoreWaitFlag(kFlagP2DeltaReady);
                            vec.RunS6_UpdateStateHalf_Mid(hasC1, sC0, sC1);
                            if (hasC1) {
                                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2HReady);
                            }
                            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);
                        }
                    } else {
                        if (hasNext2Pair) {
                            const uint32_t c2 = (p + 2U) * 2U + subIdx;
                            AscendC::CrossCoreWaitFlag(kFlagP1S1);
                            if (c2 < numChunks) {
                                const uint32_t c2Tok = tokStart + c2 * kChunk;
                                const uint32_t c2Rem = seqLen - c2 * kChunk;
                                const uint32_t c2ValidM = (c2Rem > kChunk) ? kChunk : c2Rem;
                                vec.template RunS2_Solve32<0, 0>(pNxt2, seqId, c2Tok, c2ValidM, hv0,
                                                                 SlotPtr10(coreBase, pNxt2, subIdx), t, ptrs);
                            }
                            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);
                        }
                        AscendC::CrossCoreWaitFlag(kFlagP2DeltaReady);
                        vec.RunS6_UpdateStateHalf_Mid(hasC1, sC0, sC1);
                        if (hasC1) {
                            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2HReady);
                        }
                    }

                    // Update H after c1 using high-bank [48, 64) KiB (disjoint from S0 & Mid [32, 48) -> 0 wait!)
                    if (hasC1) {
                        const bool hasC2 = (c0 + 2U < numChunks);
                        GM_ADDR sNxtC0 = hasC2 ? SlotPtr10(coreBase, pNxt, 0U) : sC1;
                        AscendC::CrossCoreWaitFlag(kFlagP2DeltaReady);
                        vec.RunS6_UpdateStateHalf(hasC2, sC1, sNxtC0, true);
                        if (hasC2) {
                            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2HReady);
                        }
                        if (__builtin_expect(warmupChunks > 0U && c1 + 1U == warmupChunks, false)) {
                            vec.SaveStateHalfToGm(PathASegHSpecPtr(workspace, t.blockDim, segId0));
                        }
                    }
                    pCur = (pCur == 4U) ? 0U : (pCur + 1U);
                    pNxt = (pNxt == 4U) ? 0U : (pNxt + 1U);
                    pNxt2 = (pNxt2 == 4U) ? 0U : (pNxt2 + 1U);
                    pNxt4 = (pNxt4 == 4U) ? 0U : (pNxt4 + 1U);
                }
                vec.DrainPendingMte3();
                if (isTimeSplit) {
                    vec.SaveStateHalfToGm(PathASegHEndPtr(workspace, t.blockDim, segId0));
                    if (segLast) {
                        vec.StoreFinalStateHalf(seqId, hv0, t, ptrs);
                    }
                } else {
                    vec.StoreFinalStateHalf(seqId, hv0, t, ptrs);
                }
                continue;
            }
        }

        // 2-AIV single-stream 8-slot split (SaveKey==0, GateKey==0, !isDual, numChunks 4..8, no chunk_states)
        if constexpr (SaveKey == 0 && GateKey == 0) {
            if (!isDual && numChunks >= 4U && (t.outputMask & kOutBitChunkStates) == 0U) {
                const uint32_t numPairs = (numChunks + 1U) / 2U;
                vec.LoadHeadParams(hv0, t, ptrs);
                if (isTimeSplit && !segFirst) {
                    vec.ZeroStateHalf();
                } else {
                    vec.InitStateHalf(seqId, hv0, SlotPtr8(coreBase, 0U), t, ptrs);
                }

                // Prologue: Pair 0 S0(0||1) -> Pair 1 S0(2||3) -> Pair 0 S2(0||1)
                {
                    const uint32_t c = subIdx;
                    const uint32_t cTok = tokStart + c * kChunk;
                    const uint32_t cRem = seqLen - c * kChunk;
                    const uint32_t cValidM = (cRem > kChunk) ? kChunk : cRem;
                    const uint32_t nRem = seqLen - (c + 2U) * kChunk;
                    const uint32_t nValidM = (nRem > kChunk) ? kChunk : nRem;
                    vec.template RunS0_Chunk32<0, 0>((c >> 1) & kBatchMask, seqId, cTok, cValidM, hk0, hv0, false,
                                                     SlotPtr8(coreBase, c), t, ptrs, true, cTok + 2U * kChunk, nValidM,
                                                     false, 0U, kChunk, nullptr, true);
                }
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);

                {
                    const uint32_t c = 2U + subIdx;
                    const uint32_t cTok = tokStart + c * kChunk;
                    const uint32_t cRem = seqLen - c * kChunk;
                    const uint32_t cValidM = (cRem > kChunk) ? kChunk : cRem;
                    const bool hasNxtMy = (c + 2U < numChunks);
                    const uint32_t nRem = hasNxtMy ? (seqLen - (c + 2U) * kChunk) : 0U;
                    const uint32_t nValidM = (nRem > kChunk) ? kChunk : nRem;
                    vec.template RunS0_Chunk32<0, 0>((c >> 1) & kBatchMask, seqId, cTok, cValidM, hk0, hv0, false,
                                                     SlotPtr8(coreBase, c), t, ptrs, hasNxtMy, cTok + 2U * kChunk,
                                                     nValidM, false, 0U, kChunk, nullptr, true);
                }
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);

                AscendC::CrossCoreWaitFlag(kFlagP1S1);
                {
                    const uint32_t c = subIdx;
                    const uint32_t cTok = tokStart + c * kChunk;
                    const uint32_t cRem = seqLen - c * kChunk;
                    const uint32_t cValidM = (cRem > kChunk) ? kChunk : cRem;
                    vec.template RunS2_Solve32<0, 0>((c >> 1) & kBatchMask, seqId, cTok, cValidM, hv0,
                                                     SlotPtr8(coreBase, c), t, ptrs);
                }
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);

                // Steady-state pair loop: S2(p+1) -> S6_Half(2p) -> S0(p+2) -> S6_Half(2p+1)
                for (uint32_t p = 0; p < numPairs; ++p) {
                    const uint32_t c0 = p * 2U;
                    const uint32_t c1 = c0 + 1U;
                    const bool hasC1 = (c1 < numChunks);
                    const bool hasNextPair = (p + 1U < numPairs);
                    const bool hasNext2Pair = (p + 2U < numPairs);

                    if (hasNextPair) {
                        AscendC::CrossCoreWaitFlag(kFlagP1S1);
                        const uint32_t c = (p + 1U) * 2U + subIdx;
                        if (c < numChunks) {
                            const uint32_t cTok = tokStart + c * kChunk;
                            const uint32_t cRem = seqLen - c * kChunk;
                            const uint32_t cValidM = (cRem > kChunk) ? kChunk : cRem;
                            vec.template RunS2_Solve32<0, 0>((c >> 1) & kBatchMask, seqId, cTok, cValidM, hv0,
                                                             SlotPtr8(coreBase, c), t, ptrs);
                        }
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);
                    }

                    AscendC::CrossCoreWaitFlag(kFlagP2DeltaReady);
                    vec.RunS6_UpdateStateHalf(hasC1, SlotPtr8(coreBase, c0), SlotPtr8(coreBase, c1));
                    if (hasC1) {
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2HReady);
                    }

                    if (hasNext2Pair) {
                        const uint32_t c = (p + 2U) * 2U + subIdx;
                        if (c < numChunks) {
                            const uint32_t cTok = tokStart + c * kChunk;
                            const uint32_t cRem = seqLen - c * kChunk;
                            const uint32_t cValidM = (cRem > kChunk) ? kChunk : cRem;
                            const bool hasNxtMy = (c + 2U < numChunks);
                            const uint32_t nRem = hasNxtMy ? (seqLen - (c + 2U) * kChunk) : 0U;
                            const uint32_t nValidM = (nRem > kChunk) ? kChunk : nRem;
                            vec.template RunS0_Chunk32<0, 0>((c >> 1) & kBatchMask, seqId, cTok, cValidM, hk0, hv0,
                                                             false, SlotPtr8(coreBase, c), t, ptrs, hasNxtMy,
                                                             cTok + 2U * kChunk, nValidM, false, 0U, kChunk, nullptr,
                                                             true, kInvalidHead, kInvalidHead, true);
                        } else {
                            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);
                        }
                    }

                    if (hasC1) {
                        const bool hasC2 = (c0 + 2U < numChunks);
                        AscendC::CrossCoreWaitFlag(kFlagP2DeltaReady);
                        vec.RunS6_UpdateStateHalf(hasC2, SlotPtr8(coreBase, c1), SlotPtr8(coreBase, c0 + 2U));
                        if (hasC2) {
                            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2HReady);
                        }
                        if (__builtin_expect(warmupChunks > 0U && c1 + 1U == warmupChunks, false)) {
                            vec.SaveStateHalfToGm(PathASegHSpecPtr(workspace, t.blockDim, segId0));
                        }
                    }
                }
                vec.DrainPendingMte3();
                if (isTimeSplit) {
                    vec.SaveStateHalfToGm(PathASegHEndPtr(workspace, t.blockDim, segId0));
                    if (segLast) {
                        vec.StoreFinalStateHalf(seqId, hv0, t, ptrs);
                    }
                } else {
                    vec.StoreFinalStateHalf(seqId, hv0, t, ptrs);
                }
                continue;
            }
        }

        if (active && !vecLinkedIn) {
            vec.LoadHeadParamsCached(myHv, t, ptrs);
            if (isTimeSplit && !segFirst) {
                vec.ZeroStateFull();
            } else {
                vec.template InitState<SaveKey>(seqId, myHv, SlotPtr(coreBase, myS, 0U), t, ptrs);
            }
        }
        if (numChunks == 0U) {
            if (active) {
                vec.StoreFinalState(seqId, myHv, t, ptrs);
            }
            continue;
        }

        // Full 5-slot zero-cross-core-wait pipeline with Inter-Task Pipeline Linking (SaveKey==0 && GateKey==0 &&
        // numChunks>=5):
        //   Consecutive eligible Dual-Stream tasks overlap next task's S0(0..3)+S2(0..1) with cur task's last 4 S6
        //   chunks!
        if constexpr (SaveKey == 0 && GateKey == 0) {
            if (numChunks >= 5U) {
                bool linkOut = false;
                uint32_t nSeqId = 0U, nTokStart = 0U, nSeqLen = 0U, nHk0 = 0U, nHv0 = 0U, nHv1 = 0U, nFlags = 0U;
                uint32_t nNumChunks = 0U, nMyHv = 0U, nMyHk = 0U;
                bool nMyEmitPub = false;
                if (linkGlobalOk && isDual && (ti + 1U < taskEnd)) {
                    auto *ntk = tasks + (ti + 1U);
                    nSeqId = AscendC::ReadGmByPassDCache<uint32_t>(&ntk->seqId);
                    nTokStart = AscendC::ReadGmByPassDCache<uint32_t>(&ntk->tokStart);
                    nSeqLen = AscendC::ReadGmByPassDCache<uint32_t>(&ntk->seqLen);
                    nHk0 = AscendC::ReadGmByPassDCache<uint32_t>(&ntk->hk);
                    nHv0 = AscendC::ReadGmByPassDCache<uint32_t>(&ntk->hv0);
                    nHv1 = AscendC::ReadGmByPassDCache<uint32_t>(&ntk->hv1);
                    nFlags = AscendC::ReadGmByPassDCache<uint32_t>(&ntk->flags);
                    nNumChunks = (nSeqLen + kChunk - 1U) / kChunk;
                    if (((nFlags & kTaskFlagDual) != 0U) && (nNumChunks >= 5U)) {
                        linkOut = true;
                        const bool nShareQk = (nFlags & kTaskFlagShareQk) != 0U;
                        nMyHv = (myS == 0U) ? nHv0 : nHv1;
                        nMyHk = (myS == 0U) ? nHk0 : (nHv1 / t.G);
                        nMyEmitPub = (myS == 0U) ? ((nHv0 % t.G) == 0U) : ((!nShareQk) && ((nHv1 % t.G) == 0U));
                    }
                }

                GM_ADDR mySlots[5] = {SlotPtr(coreBase, myS, 0U), SlotPtr(coreBase, myS, 1U),
                                      SlotPtr(coreBase, myS, 2U), SlotPtr(coreBase, myS, 3U),
                                      SlotPtr(coreBase, myS, 4U)};
                if (!vecLinkedIn) {
                    vCur = 0U;
                    vNxt = 1U;
                    vNxt2 = 2U;
                    vNxt4 = 4U;
                    // Prologue: S0(0..3) (each fires P1S0a early; p==3 prefetches gCum(4)!)
                    for (uint32_t p = 0; p < 4U; ++p) {
                        const uint32_t pTok = tokStart + p * kChunk;
                        const uint32_t pRem = seqLen - p * kChunk;
                        const uint32_t pValidM = (pRem > kChunk) ? kChunk : pRem;
                        const bool hasNextP = (p + 1U < numChunks);
                        const uint32_t npRem = hasNextP ? (seqLen - (p + 1U) * kChunk) : 0U;
                        const uint32_t npValidM = (npRem > kChunk) ? kChunk : npRem;
                        if (active) {
                            vec.template RunS0_Chunk32<0, 0>(p, seqId, pTok, pValidM, myHk, myHv, myEmitPub,
                                                             SlotPtr(coreBase, myS, p), t, ptrs, hasNextP,
                                                             pTok + kChunk, npValidM, false, 0U, kChunk, nullptr, false,
                                                             kInvalidHead, kInvalidHead, true);
                        } else {
                            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);
                        }
                    }
                    // Prologue: S2(0), S2(1)
                    for (uint32_t p = 0; p < 2U; ++p) {
                        const uint32_t pTok = tokStart + p * kChunk;
                        const uint32_t pRem = seqLen - p * kChunk;
                        const uint32_t pValidM = (pRem > kChunk) ? kChunk : pRem;
                        AscendC::CrossCoreWaitFlag(kFlagP1S1);
                        if (active) {
                            vec.template RunS2_Solve32<0, 0>(p, seqId, pTok, pValidM, myHv, SlotPtr(coreBase, myS, p),
                                                             t, ptrs);
                        }
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);
                    }
                }

                // Steady-state 5-slot loop: S0(c+4) + fused S2(c+2) [0 wait!] + fused S6(c) [0 wait!]
                for (uint32_t c = 0; c < numChunks; ++c) {
                    const bool hasNext = (c + 1U < numChunks);
                    const bool hasNext2 = (c + 2U < numChunks);
                    const bool hasNext4 = (c + 4U < numChunks);
                    const uint32_t tok = tokStart + c * kChunk;
                    const uint32_t rem = seqLen - c * kChunk;
                    const uint32_t validM = (rem > kChunk) ? kChunk : rem;
                    GM_ADDR curSlot = mySlots[vCur];
                    GM_ADDR nxtSlot = mySlots[vNxt];

                    if (active && (t.outputMask & kOutBitChunkStates)) {
                        vec.StoreChunkState(chunkBase + c, myHv, t, ptrs);
                    }

                    if (__builtin_expect(hasNext4, true)) {
                        const uint32_t n2Rem = rem - 2U * kChunk;
                        const uint32_t n2ValidM = (n2Rem > kChunk) ? kChunk : n2Rem;
                        const uint32_t n4Tok = tok + 4U * kChunk;
                        const uint32_t n4Rem = rem - 4U * kChunk;
                        const uint32_t n4ValidM = (n4Rem > kChunk) ? kChunk : n4Rem;
                        const bool hasNext5 = (c + 5U < numChunks);
                        bool doPrefetch = hasNext5;
                        uint32_t pSeq = kInvalidHead;
                        uint32_t pHv = kInvalidHead;
                        uint32_t pTok = tok + 5U * kChunk;
                        uint32_t pValidM = 0U;
                        if (hasNext5) {
                            const uint32_t n5Rem = rem - 5U * kChunk;
                            pValidM = (n5Rem > kChunk) ? kChunk : n5Rem;
                        } else if (linkOut) {
                            // Prefetch next task's chunk 0 gCum across the task boundary!
                            doPrefetch = true;
                            pSeq = nSeqId;
                            pHv = nMyHv;
                            pTok = nTokStart;
                            pValidM = (nSeqLen > kChunk) ? kChunk : nSeqLen;
                        }
                        if (active) {
                            vec.template RunS0_Chunk32<0, 0>(vNxt4, seqId, n4Tok, n4ValidM, myHk, myHv, myEmitPub,
                                                             mySlots[vNxt4], t, ptrs, doPrefetch, pTok, pValidM, true,
                                                             vNxt2, n2ValidM, mySlots[vNxt2], false, pSeq, pHv, true,
                                                             true);
                        } else {
                            AscendC::CrossCoreWaitFlag(kFlagP1S1);
                            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);
                            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);
                        }
                    } else if (linkOut) {
                        // Inter-Task Linking tail (c = numChunks - 4 .. numChunks - 1):
                        //   Pre-runs next task's S0(0..3) + fused S2(cur:N-2, N-1, next:0, 1) overlapped with cur S6!
                        const uint32_t kLink = c + 4U - numChunks; // 0, 1, 2, 3
                        if (kLink == 0U) {
                            vec.LoadHeadParamsCached(nMyHv, t, ptrs);
                        }
                        const uint32_t lnTok = nTokStart + kLink * kChunk;
                        const uint32_t lnRem = nSeqLen - kLink * kChunk;
                        const uint32_t lnValidM = (lnRem > kChunk) ? kChunk : lnRem;
                        const uint32_t lnpTok = lnTok + kChunk;
                        const uint32_t lnpRem = nSeqLen - (kLink + 1U) * kChunk;
                        const uint32_t lnpValidM = (lnpRem > kChunk) ? kChunk : lnpRem;
                        uint32_t s2ValidM = kChunk;
                        if (kLink < 2U) {
                            const uint32_t c2Rem = rem - 2U * kChunk;
                            s2ValidM = (c2Rem > kChunk) ? kChunk : c2Rem;
                        } else {
                            const uint32_t n2Rem = nSeqLen - (kLink - 2U) * kChunk;
                            s2ValidM = (n2Rem > kChunk) ? kChunk : n2Rem;
                        }
                        vec.template RunS0_Chunk32<0, 0>(vNxt4, nSeqId, lnTok, lnValidM, nMyHk, nMyHv, nMyEmitPub,
                                                         mySlots[vNxt4], t, ptrs, true, lnpTok, lnpValidM, true, vNxt2,
                                                         s2ValidM, mySlots[vNxt2], false, nSeqId, nMyHv, true, true);
                    } else if (hasNext2) {
                        const uint32_t n2Tok = tok + 2U * kChunk;
                        const uint32_t n2Rem = rem - 2U * kChunk;
                        const uint32_t n2ValidM = (n2Rem > kChunk) ? kChunk : n2Rem;
                        AscendC::CrossCoreWaitFlag(kFlagP1S1);
                        if (active) {
                            vec.template RunS2_Solve32<0, 0>(vNxt2, seqId, n2Tok, n2ValidM, myHv,
                                                             SlotPtr(coreBase, myS, vNxt2), t, ptrs);
                        }
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);
                    }
                    if (isDual) {
                        if (subIdx == 0U) {
                            if (c > 0U) {
                                AscendC::CrossCoreWaitFlag(kFlagP2Delta1Ready); // Drain prev chunk's Delta1 (0 wait!)
                            }
                            AscendC::CrossCoreWaitFlag(kFlagP2DeltaReady); // Wake ~1,000 ns EARLY on Delta0!
                            vec.template RunS6_UpdateState<0>(vCur, seqId, tok, validM, myHv, hasNext, curSlot, nxtSlot,
                                                              t, ptrs);
                            if (hasNext) {
                                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2HReady);  // H0 ready!
                                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2H1Ready); // H1 partner
                            }
                        } else {
                            AscendC::CrossCoreWaitFlag(kFlagP2DeltaReady);  // Drain Delta0
                            AscendC::CrossCoreWaitFlag(kFlagP2Delta1Ready); // Wait Delta1
                            if (hasNext) {
                                AscendC::CrossCoreSetFlag<2, PIPE_MTE2>(kFlagP2HReady); // H0 partner (immediate!)
                            }
                            vec.template RunS6_UpdateState<0>(vCur, seqId, tok, validM, myHv, hasNext, curSlot, nxtSlot,
                                                              t, ptrs);
                            if (hasNext) {
                                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2H1Ready); // H1 ready!
                            }
                        }
                    } else {
                        AscendC::CrossCoreWaitFlag(kFlagP2DeltaReady);
                        if (active) {
                            vec.template RunS6_UpdateState<0>(vCur, seqId, tok, validM, myHv, hasNext, curSlot, nxtSlot,
                                                              t, ptrs);
                        }
                        if (hasNext) {
                            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2HReady);
                        }
                    }
                    if (__builtin_expect(warmupChunks > 0U && c + 1U == warmupChunks, false)) {
                        if (active) {
                            vec.SaveStateBandToGm(kHeadDim, PathASegHSpecPtr(workspace, t.blockDim, mySegId));
                        }
                    }
                    vCur = (vCur == 4U) ? 0U : (vCur + 1U);
                    vNxt = (vNxt == 4U) ? 0U : (vNxt + 1U);
                    vNxt2 = (vNxt2 == 4U) ? 0U : (vNxt2 + 1U);
                    vNxt4 = (vNxt4 == 4U) ? 0U : (vNxt4 + 1U);
                }
                if (isDual && subIdx == 0U) {
                    AscendC::CrossCoreWaitFlag(kFlagP2Delta1Ready); // Drain final chunk's Delta1
                }
                if (linkOut) {
                    if (isTimeSplit) {
                        vec.SaveSegEndAndZeroLinked(PathASegHEndPtr(workspace, t.blockDim, mySegId), segLast, seqId,
                                                    myHv, t, ptrs);
                    } else {
                        vec.StoreFinalStateAndZeroLinked(seqId, myHv, t, ptrs);
                    }
                    vecLinkedIn = true;
                } else {
                    if (active) {
                        vec.DrainPendingMte3();
                        if (isTimeSplit) {
                            vec.SaveStateBandToGm(kHeadDim, PathASegHEndPtr(workspace, t.blockDim, mySegId));
                            if (segLast) {
                                vec.StoreFinalState(seqId, myHv, t, ptrs);
                            }
                        } else {
                            vec.StoreFinalState(seqId, myHv, t, ptrs);
                        }
                    }
                    vecLinkedIn = false;
                }
                continue;
            }
        }

        // Prologue: S0(0) [prefetches g/beta(1)!] -> S0(1) [prefetches g/beta(2)!] -> wait S1(0) -> S2(0)
        const uint32_t validM0 = (seqLen > kChunk) ? kChunk : seqLen;
        const bool hasC1 = (numChunks > 1U);
        const uint32_t rem1 = hasC1 ? (seqLen - kChunk) : 0U;
        const uint32_t validM1 = (rem1 > kChunk) ? kChunk : rem1;
        if (active) {
            vec.template RunS0_Chunk32<SaveKey, GateKey>(0U, seqId, tokStart, validM0, myHk, myHv, myEmitPub,
                                                         SlotPtr(coreBase, myS, 0U), t, ptrs, hasC1, tokStart + kChunk,
                                                         validM1);
        }
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);

        if (hasC1) {
            const bool hasC2 = (numChunks > 2U);
            const uint32_t rem2 = hasC2 ? (seqLen - 2U * kChunk) : 0U;
            const uint32_t validM2 = (rem2 > kChunk) ? kChunk : rem2;
            if (active) {
                vec.template RunS0_Chunk32<SaveKey, GateKey>(1U, seqId, tokStart + kChunk, validM1, myHk, myHv,
                                                             myEmitPub, SlotPtr(coreBase, myS, 1U), t, ptrs, hasC2,
                                                             tokStart + 2U * kChunk, validM2);
            }
            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);
        }

        AscendC::CrossCoreWaitFlag(kFlagP1S1);
        if (active) {
            vec.template RunS2_Solve32<SaveKey, GateKey>(0U, seqId, tokStart, validM0, myHv, SlotPtr(coreBase, myS, 0U),
                                                         t, ptrs);
        }
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);

        // Main 2-chunk lookahead sliding loop
        for (uint32_t c = 0; c < numChunks; ++c) {
            const uint32_t cur = c & kBatchMask;
            const uint32_t nxt = (c + 1U) & kBatchMask;
            const uint32_t nxt2 = (c + 2U) & kBatchMask;
            const bool hasNext = (c + 1U < numChunks);
            const bool hasNext2 = (c + 2U < numChunks);
            const uint32_t tok = tokStart + c * kChunk;
            const uint32_t rem = seqLen - c * kChunk;
            const uint32_t validM = (rem > kChunk) ? kChunk : rem;
            GM_ADDR curSlot = SlotPtr(coreBase, myS, cur);
            GM_ADDR nxtSlot = SlotPtr(coreBase, myS, nxt);

            if (active && (t.outputMask & kOutBitChunkStates)) {
                vec.StoreChunkState(chunkBase + c, myHv, t, ptrs);
            }

            if constexpr (SaveKey == 0 && GateKey == 0) {
                if (__builtin_expect(hasNext && hasNext2, true)) {
                    const uint32_t nRem = rem - kChunk;
                    const uint32_t nValidM = (nRem > kChunk) ? kChunk : nRem;
                    const uint32_t n2Tok = tok + 2U * kChunk;
                    const uint32_t n2Rem = rem - 2U * kChunk;
                    const uint32_t n2ValidM = (n2Rem > kChunk) ? kChunk : n2Rem;
                    const bool hasNext3 = (c + 3U < numChunks);
                    const uint32_t n3Tok = tok + 3U * kChunk;
                    const uint32_t n3Rem = hasNext3 ? (rem - 3U * kChunk) : 0U;
                    const uint32_t n3ValidM = (n3Rem > kChunk) ? kChunk : n3Rem;
                    if (active) {
                        vec.template RunS0_Chunk32<SaveKey, GateKey>(nxt2, seqId, n2Tok, n2ValidM, myHk, myHv,
                                                                     myEmitPub, SlotPtr(coreBase, myS, nxt2), t, ptrs,
                                                                     hasNext3, n3Tok, n3ValidM, true, nxt, nValidM,
                                                                     nxtSlot, false, kInvalidHead, kInvalidHead, true);
                    } else {
                        AscendC::CrossCoreWaitFlag(kFlagP1S1);
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);
                    }
                } else {
                    if (hasNext) {
                        const uint32_t nTok = tok + kChunk;
                        const uint32_t nRem = rem - kChunk;
                        const uint32_t nValidM = (nRem > kChunk) ? kChunk : nRem;
                        AscendC::CrossCoreWaitFlag(kFlagP1S1);
                        if (active) {
                            vec.template RunS2_Solve32<SaveKey, GateKey>(nxt, seqId, nTok, nValidM, myHv, nxtSlot, t,
                                                                         ptrs);
                        }
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);
                    }
                }
            } else {
                // 1. S2(c+1) consumes S1(c+1) from previous iteration (zero wait!) and unblocks AIC early
                if (hasNext) {
                    const uint32_t nTok = tok + kChunk;
                    const uint32_t nRem = rem - kChunk;
                    const uint32_t nValidM = (nRem > kChunk) ? kChunk : nRem;
                    AscendC::CrossCoreWaitFlag(kFlagP1S1);
                    if (active) {
                        vec.template RunS2_Solve32<SaveKey, GateKey>(nxt, seqId, nTok, nValidM, myHv, nxtSlot, t, ptrs);
                    }
                    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);
                }

                if constexpr (SaveKey == 1) {
                    AscendC::CrossCoreWaitFlag(kFlagP2S3Ready);
                    if (active) {
                        vec.RunS4_Save(seqId, tok, validM, myHv, curSlot, t, ptrs);
                    }
                    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2S4Ready);
                }

                // 2. S0(c+2) runs completely in parallel with AIC FwdH(c) (and prefetches g/beta(c+3)!)
                if (hasNext2) {
                    const uint32_t n2Tok = tok + 2U * kChunk;
                    const uint32_t n2Rem = rem - 2U * kChunk;
                    const uint32_t n2ValidM = (n2Rem > kChunk) ? kChunk : n2Rem;
                    const bool hasNext3 = (c + 3U < numChunks);
                    const uint32_t n3Tok = tok + 3U * kChunk;
                    const uint32_t n3Rem = hasNext3 ? (rem - 3U * kChunk) : 0U;
                    const uint32_t n3ValidM = (n3Rem > kChunk) ? kChunk : n3Rem;
                    if (active) {
                        vec.template RunS0_Chunk32<SaveKey, GateKey>(nxt2, seqId, n2Tok, n2ValidM, myHk, myHv,
                                                                     myEmitPub, SlotPtr(coreBase, myS, nxt2), t, ptrs,
                                                                     hasNext3, n3Tok, n3ValidM);
                    }
                    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);
                }
            }

            // 3. S6(c) updates FP32 state H[c] -> H[c+1] in parallel with AIC attn(c) + S1(c+2)!
            AscendC::CrossCoreWaitFlag(kFlagP2DeltaReady);
            if (active) {
                vec.template RunS6_UpdateState<SaveKey>(cur, seqId, tok, validM, myHv, hasNext, curSlot, nxtSlot, t,
                                                        ptrs);
            }
            if (hasNext) {
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2HReady);
            }
        }
        if (active) {
            vec.DrainPendingMte3();
            vec.StoreFinalState(seqId, myHv, t, ptrs);
        }
    }
    if constexpr (SaveKey == 0 && GateKey == 0) {
        if (t.splitNumSegs > 0U) {
            GlobalBarrierMix();
            // Step 1: Parallel exact FP32 boundary check across all owned time-split segments
            for (uint32_t ti = taskBegin; ti < taskEnd; ++ti) {
                auto *task = tasks + ti;
                const uint32_t flags = AscendC::ReadGmByPassDCache<uint32_t>(&task->flags);
                if ((flags & kTaskFlagTimeSplit) == 0U) {
                    continue;
                }
                const bool isDual = (flags & kTaskFlagDual) != 0U;
                const bool active = isDual || (subIdx == 0U);
                if (!active) {
                    continue;
                }
                const uint32_t myS = isDual ? subIdx : 0U;
                const uint32_t packed = AscendC::ReadGmByPassDCache<uint32_t>(&task->chunkBase);
                const uint32_t mySeg = UnpackSplitSegId(packed, myS);
                const uint32_t myParent = UnpackSplitParent(packed, myS);
                int32_t need = 0;
                if (myParent != kInvalidSeg) {
                    need = vec.CheckBoundaryDiffFp32(PathASegHEndPtr(workspace, t.blockDim, myParent),
                                                     PathASegHSpecPtr(workspace, t.blockDim, mySeg), 1e-5F) ?
                               1 :
                               0;
                }
                AscendC::WriteGmBypassDCache<int32_t>(PathASplitRepairAnyPtr(workspace, t.blockDim, mySeg), need);
            }
            GlobalBarrierMix();
            // Step 2: Fast exit if all boundaries matched within 1e-5 (99.9%+ of inputs!)
            bool anyRepair = false;
            for (uint32_t s = 0U; s < t.splitNumSegs; ++s) {
                if (AscendC::ReadGmBypassDCache<int32_t>(PathASplitRepairAnyPtr(workspace, t.blockDim, s)) != 0) {
                    anyRepair = true;
                    break;
                }
            }
            if (__builtin_expect(anyRepair, false)) {
                for (uint32_t round = 1U; round < t.splitMaxP; ++round) {
                    for (uint32_t ti = taskBegin; ti < taskEnd; ++ti) {
                        auto *task = tasks + ti;
                        const uint32_t flags = AscendC::ReadGmByPassDCache<uint32_t>(&task->flags);
                        if (((flags & kTaskFlagTimeSplit) == 0U) || (UnpackSplitOrder(flags) != round)) {
                            continue;
                        }
                        const bool isDual = (flags & kTaskFlagDual) != 0U;
                        const uint32_t packed = AscendC::ReadGmByPassDCache<uint32_t>(&task->chunkBase);
                        if (subIdx == 0U) {
                            const uint32_t s0 = UnpackSplitSegId(packed, 0U);
                            const uint32_t p0 = UnpackSplitParent(packed, 0U);
                            bool need = (p0 != kInvalidSeg) &&
                                        vec.CheckBoundaryDiffFp32(PathASegHEndPtr(workspace, t.blockDim, p0),
                                                                  PathASegHSpecPtr(workspace, t.blockDim, s0), 1e-5F);
                            if (isDual && !need) {
                                const uint32_t s1 = UnpackSplitSegId(packed, 1U);
                                const uint32_t p1 = UnpackSplitParent(packed, 1U);
                                need = (p1 != kInvalidSeg) &&
                                       vec.CheckBoundaryDiffFp32(PathASegHEndPtr(workspace, t.blockDim, p1),
                                                                 PathASegHSpecPtr(workspace, t.blockDim, s1), 1e-5F);
                            }
                            AscendC::WriteGmBypassDCache<int32_t>(PathASplitCoreCmdPtr(workspace, t.blockDim, coreIdx),
                                                                  need ? 1 : 0);
                        }
                        LocalBarrierMix();
                        const int32_t cmd =
                            AscendC::ReadGmBypassDCache<int32_t>(PathASplitCoreCmdPtr(workspace, t.blockDim, coreIdx));
                        if (cmd != 0) {
                            const uint32_t seqId = AscendC::ReadGmByPassDCache<uint32_t>(&task->seqId);
                            const uint32_t tokStart = AscendC::ReadGmByPassDCache<uint32_t>(&task->tokStart);
                            const uint32_t seqLen = AscendC::ReadGmByPassDCache<uint32_t>(&task->seqLen);
                            const uint32_t hk0 = AscendC::ReadGmByPassDCache<uint32_t>(&task->hk);
                            const uint32_t hv0 = AscendC::ReadGmByPassDCache<uint32_t>(&task->hv0);
                            const uint32_t hv1 = AscendC::ReadGmByPassDCache<uint32_t>(&task->hv1);
                            const bool active = isDual || (subIdx == 0U);
                            const uint32_t myS = isDual ? subIdx : 0U;
                            const uint32_t myHv = (myS == 0U) ? hv0 : hv1;
                            const uint32_t myHk = (myS == 0U) ? hk0 : (hv1 / t.G);
                            const uint32_t mySeg = UnpackSplitSegId(packed, myS);
                            const uint32_t myParent = UnpackSplitParent(packed, myS);
                            const bool segLast = (flags & kTaskFlagSegLast) != 0U;
                            const uint32_t warmup = UnpackSplitWarmup(flags);
                            const uint32_t repTokStart = tokStart + warmup * kChunk;
                            const uint32_t repSeqLen = (seqLen > warmup * kChunk) ? (seqLen - warmup * kChunk) : 0U;
                            const uint32_t repChunks = (repSeqLen + kChunk - 1U) / kChunk;
                            if (repChunks > 0U) {
                                if (active) {
                                    vec.LoadHeadParamsCached(myHv, t, ptrs);
                                    vec.LoadRepairStateFromGm(PathASegHEndPtr(workspace, t.blockDim, myParent),
                                                              SlotPtr(coreBase, myS, 0U));
                                }
                                const uint32_t validM0 = (repSeqLen > kChunk) ? kChunk : repSeqLen;
                                const bool hasC1 = (repChunks > 1U);
                                const uint32_t rem1 = hasC1 ? (repSeqLen - kChunk) : 0U;
                                const uint32_t validM1 = (rem1 > kChunk) ? kChunk : rem1;
                                if (active) {
                                    vec.template RunS0_Chunk32<0, 0>(0U, seqId, repTokStart, validM0, myHk, myHv, false,
                                                                     SlotPtr(coreBase, myS, 0U), t, ptrs, hasC1,
                                                                     repTokStart + kChunk, validM1);
                                }
                                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);
                                if (hasC1) {
                                    const bool hasC2 = (repChunks > 2U);
                                    const uint32_t rem2 = hasC2 ? (repSeqLen - 2U * kChunk) : 0U;
                                    const uint32_t validM2 = (rem2 > kChunk) ? kChunk : rem2;
                                    if (active) {
                                        vec.template RunS0_Chunk32<0, 0>(1U, seqId, repTokStart + kChunk, validM1, myHk,
                                                                         myHv, false, SlotPtr(coreBase, myS, 1U), t,
                                                                         ptrs, hasC2, repTokStart + 2U * kChunk,
                                                                         validM2);
                                    }
                                    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);
                                }
                                AscendC::CrossCoreWaitFlag(kFlagP1S1);
                                if (active) {
                                    vec.template RunS2_Solve32<0, 0>(0U, seqId, repTokStart, validM0, myHv,
                                                                     SlotPtr(coreBase, myS, 0U), t, ptrs);
                                }
                                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);

                                for (uint32_t c = 0U; c < repChunks; ++c) {
                                    const uint32_t cur = c & kBatchMask;
                                    const uint32_t nxt = (c + 1U) & kBatchMask;
                                    const uint32_t nxt2 = (c + 2U) & kBatchMask;
                                    const bool hasNext = (c + 1U < repChunks);
                                    const bool hasNext2 = (c + 2U < repChunks);
                                    const uint32_t tok = repTokStart + c * kChunk;
                                    const uint32_t rem = repSeqLen - c * kChunk;
                                    const uint32_t validM = (rem > kChunk) ? kChunk : rem;
                                    GM_ADDR curSlot = SlotPtr(coreBase, myS, cur);
                                    GM_ADDR nxtSlot = SlotPtr(coreBase, myS, nxt);

                                    if (hasNext && hasNext2) {
                                        const uint32_t nRem = rem - kChunk;
                                        const uint32_t nValidM = (nRem > kChunk) ? kChunk : nRem;
                                        const uint32_t n2Tok = tok + 2U * kChunk;
                                        const uint32_t n2Rem = rem - 2U * kChunk;
                                        const uint32_t n2ValidM = (n2Rem > kChunk) ? kChunk : n2Rem;
                                        const bool hasNext3 = (c + 3U < repChunks);
                                        const uint32_t n3Tok = tok + 3U * kChunk;
                                        const uint32_t n3Rem = hasNext3 ? (rem - 3U * kChunk) : 0U;
                                        const uint32_t n3ValidM = (n3Rem > kChunk) ? kChunk : n3Rem;
                                        if (active) {
                                            vec.template RunS0_Chunk32<0, 0>(
                                                nxt2, seqId, n2Tok, n2ValidM, myHk, myHv, false,
                                                SlotPtr(coreBase, myS, nxt2), t, ptrs, hasNext3, n3Tok, n3ValidM, true,
                                                nxt, nValidM, nxtSlot, false, kInvalidHead, kInvalidHead, true);
                                        } else {
                                            AscendC::CrossCoreWaitFlag(kFlagP1S1);
                                            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);
                                            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);
                                        }
                                    } else if (hasNext) {
                                        const uint32_t nTok = tok + kChunk;
                                        const uint32_t nRem = rem - kChunk;
                                        const uint32_t nValidM = (nRem > kChunk) ? kChunk : nRem;
                                        AscendC::CrossCoreWaitFlag(kFlagP1S1);
                                        if (active) {
                                            vec.template RunS2_Solve32<0, 0>(nxt, seqId, nTok, nValidM, myHv, nxtSlot,
                                                                             t, ptrs);
                                        }
                                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);
                                    }
                                    AscendC::CrossCoreWaitFlag(kFlagP2DeltaReady);
                                    if (active) {
                                        vec.template RunS6_UpdateState<0>(cur, seqId, tok, validM, myHv, hasNext,
                                                                          curSlot, nxtSlot, t, ptrs);
                                    }
                                    if (hasNext) {
                                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2HReady);
                                    }
                                }
                                if (active) {
                                    vec.DrainPendingMte3();
                                    vec.SaveStateBandToGm(kHeadDim, PathASegHEndPtr(workspace, t.blockDim, mySeg));
                                    if (segLast) {
                                        vec.StoreFinalState(seqId, myHv, t, ptrs);
                                    }
                                }
                            }
                        }
                    }
                    GlobalBarrierMix();
                }
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

} // namespace FlashKdaFwdArch22
