/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * FlashKdaFwd mixed-core pipeline (Atlas A2/A3, DAV_2201).
 * Each wave overlaps the AIC recurrence of its predecessor with AIV
 * preprocessing of the next two chunks. Both streams alternate buffers.
 * Flags 0..4 synchronize preprocessing and 5..8 synchronize state updates.
 */
#pragma once
#include "../flash_kda_fwd_struct.h"
#include "flash_kda_fwd_cube.h"
#include "flash_kda_fwd_vec.h"

namespace FlashKdaFwdArch22 {

constexpr uint32_t kWaveW = 2U;
static_assert(kWaveW == 2U, "Deferred WY and S2 require two chunks per full wave");
static_assert(kBatchW == 2U * kWaveW, "Each stream must fit two wave buffers");

#if defined(__DAV_C220_CUBE__)
__aicore__ inline void WaitBothAiv(uint16_t flagId)
{
    AscendC::CrossCoreWaitFlag(flagId);
}
#endif

__aicore__ inline GM_ADDR BatchSlotPtr(GM_ADDR coreBase, uint32_t s, uint32_t k)
{
    return coreBase + uint64_t(s * kBatchW + k) * kWsSlotBytes;
}

__aicore__ inline GM_ADDR WaveItemSlotPtr(GM_ADDR coreBase, bool isDual, uint32_t kOff, uint32_t idx)
{
    const uint32_t s = isDual ? (idx & 1U) : 0U;
    const uint32_t kk = kOff + (isDual ? (idx >> 1U) : idx);
    return BatchSlotPtr(coreBase, s, kk);
}

// Adjacent full waves can overlap without sharing recurrent state. Empty
// sequences still need their own InitState and StoreFinalState.
template <uint32_t SaveKey>
__aicore__ inline bool CanLink(const FlashKdaFwdTiling &t, __gm__ FlashKdaFwdTask *tasks, uint32_t index, uint32_t end,
                               uint32_t length, bool dual)
{
    constexpr uint32_t waveTokens = kWaveW * kChunk;
    if (SaveKey != 0U || t.layout < kLayoutTND || t.G != 1U || !dual || index + 1U >= end || length == 0U ||
        length % waveTokens != 0U) {
        return false;
    }
    auto *next = tasks + index + 1U;
    const uint32_t flags = AscendC::ReadGmByPassDCache<uint32_t>(&next->flags);
    const uint32_t nextLength = AscendC::ReadGmByPassDCache<uint32_t>(&next->seqLen);
    return (flags & kTaskFlagDual) != 0U && nextLength != 0U && nextLength % waveTokens == 0U;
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
    if (taskBegin >= taskEnd) {
        return;
    }

    __gm__ FlashKdaFwdTask *tasks = plan->tasks;
    GM_ADDR coreBase = workspace + uint64_t(coreIdx) * kWsCoreBytes;
    GM_ADDR hSlot0 = BatchSlotPtr(coreBase, 0U, 0U);
    GM_ADDR hSlot1 = BatchSlotPtr(coreBase, 1U, 0U);

    AscendC::TPipe pipe;

#if defined(__DAV_C220_CUBE__)
    FlashKdaFwdCube cube;
    cube.Init(pipe);

    bool continued = false;
    uint32_t firstWave = 0U;
    for (uint32_t ti = taskBegin; ti < taskEnd; ++ti) {
        auto *task = tasks + ti;
        const uint32_t seqLen = AscendC::ReadGmByPassDCache<uint32_t>(&task[0].seqLen);
        const uint32_t flags = AscendC::ReadGmByPassDCache<uint32_t>(&task[0].flags);
        const uint32_t numChunks = (seqLen + kChunk - 1U) / kChunk;
        const bool isDual = (flags & kTaskFlagDual) != 0U;
        const uint32_t numS = isDual ? 2U : 1U;
        const uint32_t numWaves = (numChunks + kWaveW - 1U) / kWaveW;
        const bool link = CanLink<SaveKey>(t, tasks, ti, taskEnd, seqLen, isDual);

        // An incoming link has already issued Pass 1 of wave zero. The last
        // wave may prepare the next task in the alternate workspace buffer.
        for (uint32_t wb = continued ? 1U : 0U; wb <= numWaves; ++wb) {
            const bool hasCur = (wb > 0U);
            const bool hasNext = (wb < numWaves || link);
            const uint32_t curWave = hasCur ? (wb - 1U) : 0U;
            const uint32_t curOff = ((curWave + firstWave) & 1U) * kWaveW;
            const uint32_t curRem = hasCur ? (numChunks - curWave * kWaveW) : 0U;
            const uint32_t curLen = hasCur ? ((curRem > kWaveW) ? kWaveW : curRem) : 0U;
            const uint32_t nxtOff = ((wb + firstWave) & 1U) * kWaveW;
            const uint32_t nxtRem = (wb < numWaves) ? (numChunks - wb * kWaveW) : (link ? kWaveW : 0U);
            const uint32_t nxtLen = hasNext ? ((nxtRem > kWaveW) ? kWaveW : nxtRem) : 0U;
            const uint32_t totalNxt = isDual ? (2U * nxtLen) : nxtLen;

            // Interleave Pass 2 with the first score tile of the next wave.
            for (uint32_t kk = 0; kk < curLen; ++kk) {
                for (uint32_t s = 0; s < numS; ++s) {
                    if (continued || curWave > 0U || kk > 0U) {
                        WaitBothAiv((s == 0U) ? kFlagP2HReady0 : kFlagP2HReady1);
                    }
                    cube.RunS3_WhOnly(BatchSlotPtr(coreBase, s, curOff + kk), (s == 0U) ? hSlot0 : hSlot1, s,
                                      (s == 0U) ? kFlagP2S3Ready0 : kFlagP2S3Ready1);
                }
                // qgH is needed only at S6. Both wH producers can run first.
                for (uint32_t s = 0; s < numS; ++s) {
                    cube.RunS3_QgHOnly(BatchSlotPtr(coreBase, s, curOff + kk), s, isDual);
                    if (kk == 1U && hasNext && s == 0U) {
                        WaitBothAiv(kFlagP1S0a);
                        cube.RunS1_IntraScores(WaveItemSlotPtr(coreBase, isDual, nxtOff, 0U));
                        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagP1S1);
                    }
                }

                if (kk == 0U && hasNext) {
                    WaitBothAiv(kFlagNormDone);
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagNormGo);
                }

                for (uint32_t s = 0; s < numS; ++s) {
                    WaitBothAiv((s == 0U) ? kFlagP2S4Ready0 : kFlagP2S4Ready1);
                    cube.RunS5_DeltaHIntraOut(BatchSlotPtr(coreBase, s, curOff + kk));
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>((s == 0U) ? kFlagP2S5Ready0 : kFlagP2S5Ready1);
                }

                if (kk == 0U && curLen > 1U) {
                    // S5(0) is published before waiting for the deferred S2.
                    for (uint32_t s = 0; s < numS; ++s) {
                        WaitBothAiv(kFlagP1S2);
                        cube.template RunS3_WyOnly<SaveKey>(BatchSlotPtr(coreBase, s, curOff + 1U), hSlot0);
                    }
                }
            }

            // Finish Pass 1 for chunk 0. Chunk 1 defers WY to the next wave.
            if (hasNext) {
                if (!hasCur) {
                    WaitBothAiv(kFlagNormDone);
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagNormGo);
                    WaitBothAiv(kFlagP1S0a);
                    cube.RunS1_IntraScores(WaveItemSlotPtr(coreBase, isDual, nxtOff, 0U));
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagP1S1);
                }
                const uint32_t wyNow = (nxtLen > 1U) ? numS : totalNxt;
                uint32_t wyDone = 0U;
                for (uint32_t idx = 1U; idx < totalNxt; ++idx) {
                    WaitBothAiv(kFlagP1S0a);
                    cube.RunS1_IntraScores(WaveItemSlotPtr(coreBase, isDual, nxtOff, idx));
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagP1S1);

                    if (wyDone < wyNow) {
                        WaitBothAiv(kFlagP1S2);
                        cube.template RunS3_WyOnly<SaveKey>(WaveItemSlotPtr(coreBase, isDual, nxtOff, wyDone), hSlot0);
                        ++wyDone;
                    }
                }
                while (wyDone < wyNow) {
                    WaitBothAiv(kFlagP1S2);
                    cube.template RunS3_WyOnly<SaveKey>(WaveItemSlotPtr(coreBase, isDual, nxtOff, wyDone), hSlot0);
                    ++wyDone;
                }
            }
        }
        continued = link;
        firstWave = link ? ((firstWave + numWaves) & 1U) : 0U;
    }
#endif

#if defined(__DAV_C220_VEC__)
    FlashKdaFwdPtrs ptrs{q,   k, v, g,  beta, initialState, aLog,    dtBias, attnOut, finalState, chunkStates, aqk,
                         akk, w, u, qg, kg,   vNew,         gCumsum, qNorm,  qRstd,   kNorm,      kRstd,       betaAct};

    FlashKdaFwdVec vec;
    vec.Init(pipe, AscendC::GetSubBlockIdx());
    vec.WriteEye16Once(hSlot0, hSlot1);

    bool continued = false;
    uint32_t firstWave = 0U;
    for (uint32_t ti = taskBegin; ti < taskEnd; ++ti) {
        auto *task = tasks + ti;
        const uint32_t seqId = AscendC::ReadGmByPassDCache<uint32_t>(&task[0].seqId);
        const uint32_t tokStart = AscendC::ReadGmByPassDCache<uint32_t>(&task[0].tokStart);
        const uint32_t seqLen = AscendC::ReadGmByPassDCache<uint32_t>(&task[0].seqLen);
        const uint32_t chunkBase = AscendC::ReadGmByPassDCache<uint32_t>(&task[0].chunkBase);
        const uint32_t hk0 = AscendC::ReadGmByPassDCache<uint32_t>(&task[0].hk);
        const uint32_t hv0 = AscendC::ReadGmByPassDCache<uint32_t>(&task[0].hv0);
        const uint32_t hv1 = AscendC::ReadGmByPassDCache<uint32_t>(&task[0].hv1);
        const uint32_t flags = AscendC::ReadGmByPassDCache<uint32_t>(&task[0].flags);

        const uint32_t numChunks = (seqLen + kChunk - 1U) / kChunk;
        const bool isDual = (flags & kTaskFlagDual) != 0U;
        const uint32_t numS = isDual ? 2U : 1U;
        const bool shareQk = (flags & kTaskFlagShareQk) != 0U;
        const uint32_t normS = (isDual && !shareQk) ? 2U : 1U;
        const bool emitPub0 = ((hv0 % t.G) == 0U);
        const uint32_t hk1 = isDual ? (hv1 / t.G) : hk0;
        const bool emitPub1 = isDual && (!shareQk) && ((hv1 % t.G) == 0U);
        const uint32_t numWaves = (numChunks + kWaveW - 1U) / kWaveW;
        const bool link = CanLink<SaveKey>(t, tasks, ti, taskEnd, seqLen, isDual);

        // A_log has a private scalar staging word. StoreFinalState and S6
        // order vector and DMA reuse for the following InitState.
        if (!continued) {
            vec.LoadHeadParams(0U, hv0, t, ptrs);
            vec.LoadHeadParams(1U, isDual ? hv1 : hv0, t, ptrs);
        }
        vec.InitState(0U, seqId, hv0, hSlot0, t, ptrs);
        if (isDual) {
            vec.InitState(1U, seqId, hv1, hSlot1, t, ptrs);
        }
        if (continued) {
            // Fence both halves of the fresh state before Inter of chunk zero.
            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2HReady0);
            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP2HReady1);
        }
        uint32_t preSeq = seqId, preTok = tokStart, preLen = seqLen;
        uint32_t preHv0 = hv0, preHv1 = hv1, preHk0 = hk0, preHk1 = hk1;

        // On a link, only Pass 1 moves to the next task. Carry S2 and Pass 2
        // retain the current token, state and head until StoreFinalState.
        for (uint32_t wb = continued ? 1U : 0U; wb <= numWaves; ++wb) {
            const bool hasCur = (wb > 0U);
            const bool hasNext = (wb < numWaves || link);
            const uint32_t curWave = hasCur ? (wb - 1U) : 0U;
            const uint32_t cBase = curWave * kWaveW;
            const uint32_t curOff = ((curWave + firstWave) & 1U) * kWaveW;
            const uint32_t curRem = hasCur ? (numChunks - cBase) : 0U;
            const uint32_t curLen = hasCur ? ((curRem > kWaveW) ? kWaveW : curRem) : 0U;
            const bool bridge = link && wb == numWaves;
            if (bridge) {
                // The A_log scalar staging word aliases earlier vector scratch.
                AscendC::PipeBarrier<PIPE_ALL>();
                preSeq = AscendC::ReadGmByPassDCache<uint32_t>(&task[1].seqId);
                preTok = AscendC::ReadGmByPassDCache<uint32_t>(&task[1].tokStart);
                preLen = AscendC::ReadGmByPassDCache<uint32_t>(&task[1].seqLen);
                preHv0 = AscendC::ReadGmByPassDCache<uint32_t>(&task[1].hv0);
                preHv1 = AscendC::ReadGmByPassDCache<uint32_t>(&task[1].hv1);
                preHk0 = preHv0;
                preHk1 = preHv1;
                vec.LoadHeadParams(0U, preHv0, t, ptrs);
                vec.LoadHeadParams(1U, preHv1, t, ptrs);
            }
            const uint32_t nxtBase = bridge ? 0U : wb * kWaveW;
            const uint32_t nxtOff = ((wb + firstWave) & 1U) * kWaveW;
            const uint32_t nxtRem = bridge ? kWaveW : (hasNext ? (numChunks - nxtBase) : 0U);
            const uint32_t nxtLen = hasNext ? ((nxtRem > kWaveW) ? kWaveW : nxtRem) : 0U;
            const uint32_t totalNxt = isDual ? (2U * nxtLen) : nxtLen;

            // Normalize the next wave while the cube starts Inter for chunk 0.
            if (hasNext) {
                for (uint32_t kk = 0; kk < nxtLen; ++kk) {
                    const uint32_t nc = nxtBase + kk;
                    const uint32_t nTok0 = preTok + nc * kChunk;
                    const uint32_t nRem = preLen - nc * kChunk;
                    const uint32_t nValidM = (nRem > kChunk) ? kChunk : nRem;
                    for (uint32_t ns = 0; ns < normS; ++ns) {
                        vec.template RunS0_Norm<SaveKey>(preSeq, nTok0, nValidM, (ns == 0U) ? preHk0 : preHk1,
                                                         (ns == 0U) ? emitPub0 : emitPub1, kk * normS + ns,
                                                         BatchSlotPtr(coreBase, ns, nxtOff + kk), t, ptrs);
                    }
                }
                vec.WaitNormSlot(0U);
                if (nxtLen * normS > 1U) {
                    vec.WaitNormSlot(1U);
                }
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagNormDone);
            }

            // For a full two-chunk wave, the last S2 feeds the deferred
            // WY after S5(0). Keep its beta alive across Norm and S4(0),
            // then drain it before S0(0). A one-chunk tail drains locally.
            const uint32_t p1Steps = totalNxt + (nxtLen == 1U ? 1U : 0U);
            const uint32_t steps = (curLen > p1Steps) ? curLen : p1Steps;
            for (uint32_t step = 0; step < steps; ++step) {
                const uint32_t ck = cBase + step;
                const uint32_t tok = tokStart + ck * kChunk;
                const uint32_t rem = seqLen - ck * kChunk;
                const uint32_t validM = (rem > kChunk) ? kChunk : rem;
                // Step 0 publishes v_new first so S5 can start. Step 1 issues
                // S0 before waiting for wH. Keep one call site per stage.
                const uint32_t s4Phase = step == 1U ? 1U : 0U;
#pragma clang loop unroll(disable)
                for (uint32_t phase = 0; phase < 2U; ++phase) {
                    if (step < curLen && phase == s4Phase) {
                        for (uint32_t s = 0; s < numS; ++s) {
                            GM_ADDR sl = BatchSlotPtr(coreBase, s, curOff + step);
                            const uint32_t hv = (s == 0U) ? hv0 : hv1;
                            vec.StoreChunkState(s, chunkBase + ck, hv, t, ptrs);
                            AscendC::CrossCoreWaitFlag((s == 0U) ? kFlagP2S3Ready0 : kFlagP2S3Ready1);
                            vec.template RunS4_Vnew<SaveKey>(seqId, tok, validM, hv, sl, t, ptrs);
                            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>((s == 0U) ? kFlagP2S4Ready0 : kFlagP2S4Ready1);
                        }
                    }
                    if (step < totalNxt && phase != s4Phase) {
                        if (step == 0U) {
                            AscendC::CrossCoreWaitFlag(kFlagNormGo);
                        }
                        const uint32_t s = isDual ? (step & 1U) : 0U;
                        const uint32_t kk = isDual ? (step >> 1U) : step;
                        const uint32_t nc = nxtBase + kk;
                        const uint32_t nTok0 = preTok + nc * kChunk;
                        const uint32_t nRem = preLen - nc * kChunk;
                        const uint32_t nValidM = (nRem > kChunk) ? kChunk : nRem;
                        const uint32_t nhv = (s == 0U) ? preHv0 : preHv1;
                        GM_ADDR nsl = BatchSlotPtr(coreBase, s, nxtOff + kk);
                        GM_ADDR nqk = (isDual && shareQk) ? BatchSlotPtr(coreBase, 0U, nxtOff + kk) : nsl;

                        vec.template RunS0a_GateAndScoreFactors<SaveKey, GateKey>(
                            step & 1U, s * kBatchW + nxtOff + kk, preSeq, nTok0, nValidM, nhv, nsl, nqk, t, ptrs,
                            (step == 0U && curLen > 1U) || (step == 2U && totalNxt == 4U));
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S0a);
                        vec.template RunS0b_WyFactors<SaveKey>(preSeq, nTok0, nValidM, nhv, nsl, t, ptrs);
                    }
                    // Handle the previous wave once, or consume the item
                    // immediately preceding this step in the new wave.
                    const bool carry = phase == 0U && step == 0U && curLen > 1U;
                    if (carry || (phase == 1U && step != 0U && step <= totalNxt)) {
                        const uint32_t pIdx = carry ? numS * curLen - 1U : step - 1U;
                        const uint32_t ps = isDual ? (pIdx & 1U) : 0U;
                        const uint32_t pkk = isDual ? (pIdx >> 1U) : pIdx;
                        const uint32_t pc = (carry ? cBase : nxtBase) + pkk;
                        const uint32_t pOff = (carry ? curOff : nxtOff) + pkk;
                        const uint32_t pTok0 = (carry ? tokStart : preTok) + pc * kChunk;
                        const uint32_t pRem = (carry ? seqLen : preLen) - pc * kChunk;
                        const uint32_t pValidM = (pRem > kChunk) ? kChunk : pRem;
                        const uint32_t pHv = carry ? ((ps == 0U) ? hv0 : hv1) : ((ps == 0U) ? preHv0 : preHv1);
                        AscendC::CrossCoreWaitFlag(kFlagP1S1);
                        vec.template RunS2_MaskScores<SaveKey>(pIdx & 1U, carry ? seqId : preSeq, pTok0, pValidM, pHv,
                                                               BatchSlotPtr(coreBase, ps, pOff), t, ptrs,
                                                               (carry && hasNext) || (step == 1U && totalNxt == 4U));
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kFlagP1S2);
                    }
                }
                // On two full dual waves, issue the third S0 and the second S2
                // before consuming both S5 outputs for the current wave's kk=1.
                const bool delay = isDual && curLen == 2U && totalNxt == 4U;
                const uint32_t s6Kk = (delay && step == 2U) ? 1U : step;
                if (s6Kk < curLen && !(delay && step == 1U)) {
                    const uint32_t s6Chunk = cBase + s6Kk;
                    const uint32_t s6Tok = tokStart + s6Chunk * kChunk;
                    const uint32_t s6Rem = seqLen - s6Chunk * kChunk;
                    const uint32_t s6Rows = s6Rem > kChunk ? kChunk : s6Rem;
                    const bool writeNextH = (s6Chunk + 1U < numChunks);
                    for (uint32_t s = 0; s < numS; ++s) {
                        GM_ADDR sl = BatchSlotPtr(coreBase, s, curOff + s6Kk);
                        GM_ADDR hsl = (s == 0U) ? hSlot0 : hSlot1;
                        const uint32_t hv = (s == 0U) ? hv0 : hv1;
                        AscendC::CrossCoreWaitFlag((s == 0U) ? kFlagP2S5Ready0 : kFlagP2S5Ready1);
                        vec.RunS6_StateUpdateOut(s, s * kBatchW + curOff + s6Kk, seqId, s6Tok, s6Rows, hv, writeNextH,
                                                 sl, hsl, t, ptrs, isDual && writeNextH && s == 0U,
                                                 isDual && writeNextH && s == 1U);
                        if (writeNextH) {
                            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>((s == 0U) ? kFlagP2HReady0 : kFlagP2HReady1);
                        }
                    }
                }
            }
        }
        vec.StoreFinalState(0U, seqId, hv0, t, ptrs);
        if (isDual) {
            vec.StoreFinalState(1U, seqId, hv1, t, ptrs);
        }
        continued = link;
        firstWave = link ? ((firstWave + numWaves) & 1U) : 0U;
    }
    // Earlier tasks drain before the next LoadHeadParams. The last task
    // has no successor, so explicitly drain both streams at kernel exit.
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

} // namespace FlashKdaFwdArch22
