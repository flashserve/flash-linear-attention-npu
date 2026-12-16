/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef __RECURRENT_KDA_ARCH22_SHORT_ENGINE_INC_
#define __RECURRENT_KDA_ARCH22_SHORT_ENGINE_INC_

#include "kernel_operator.h"
#include "../../recurrent_kda_struct.h"

namespace RecurrentKdaArch22 {

using namespace AscendC;
using RecurrentKda::RecurrentKdaTilingData;

constexpr uint32_t SHORT_DATA_BLOCK_BYTES = 32U;
constexpr uint32_t SHORT_FP32_PER_BLOCK = 8U;
constexpr uint32_t SHORT_TOKEN_WINDOW = 8U;
constexpr uint64_t SHORT_INVALID_SLOT = static_cast<uint64_t>(-1);

template <typename inType, typename outType, bool StateVFirst>
class ShortCompactEngine {
public:
    __aicore__ inline void Run(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate, GM_ADDR beta,
                               GM_ADDR initState, GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices,
                               GM_ADDR numAcceptedTokens, GM_ADDR attnOut, GM_ADDR finalState,
                               const RecurrentKdaTilingData &t)
    {
        const uint32_t blockDim = static_cast<uint32_t>(GetBlockNum());
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blockIdx >= blockDim) {
            return;
        }
        InitSocState();

        // Static UB layout (192 KiB = 49152 floats, zero TPipe overhead; disjoint regions <= 180 KiB):
        //   [0, 10240)    : h (40 KiB, supports up to 160x64 V-first or 64x64 K-first)
        //   [10240, 20480): tmp (40 KiB)
        //   [20480, 36864): ring/brcb (64 KiB:
        //       K-first: qb=[20480,24576), kb=[24576,28672), gb=[28672,32768), stateRing=[32768,36864)
        //                Note: for K<=64, tokens<=8: max brcb per tensor = 8*64*8 = 4096 floats (16 KiB).
        //                For stateRing: when indexed & tokens>1, tile<=4096 -> up to 4 slots if tile<=1024, or 2 slots in [32768,40960)
        //       V-first: stateRing=[20480,36864) -> 4 slots up to 4096 floats each!)
        //   [36864, 37376): q (512 floats)
        //   [37376, 37888): k (512 floats)
        //   [37888, 38400): g (512 floats)
        //   [38400, 39680): v (1280 floats, up to 8*160)
        //   [39680, 40960): out (1280 floats, up to 8*160)
        //   [40960, 41120): delta (160 floats)
        //   [41120, 41280): beta (160 floats)
        //   [41280, 43040): raw narrow inputs (1760 floats = 3520 half/bf16: q 512, k 512, v 1280, beta 128)
        //   [43040, 44320): result narrow output (1280 floats = 2560 half/bf16)
        //   [44320, 45344): meta (1024 floats = 4 KiB for cu_seqlens / indices / accepted)
        LocalTensor<float> ub(TPosition::VECCALC, 0, 46080);

        const uint32_t B = t.b;
        const uint32_t T = t.t;
        const uint32_t NV = t.nv;
        const uint32_t NK = t.nk;
        const uint32_t realK = t.dk;
        const uint32_t realV = t.dv;
        const uint32_t vBlockNum = t.vBlockNum > 1U ? t.vBlockNum : 1U;
        const bool hasCu = (t.hasCuSeqlens == 1U);
        const bool hasIdx = (t.hasSsmStateIndices == 1U);
        const bool hasAcc = (t.hasAcceptedTokens == 1U);
        const bool inplace = (t.inplaceFinalState == 1U);
        const bool outFinal = (t.outputFinalState == 1U);
        const bool shouldStore = (inplace || outFinal);
        const bool tokenStateOut = (t.tokenStateOutput == 1U);
        const bool needsPerTokenIdx = (inplace || (!tokenStateOut && outFinal));
        const uint32_t stateCap = t.sBlockNum;
        const uint32_t stateOutCap = t.stateOutCapacity > 0U ? t.stateOutCapacity : (tokenStateOut ? T : stateCap);

        // Zero-division task -> (batch, head, vBlockIdx) mapping (host guarantees 1 task/core).
        uint32_t bh = blockIdx;
        uint32_t vb = 0U;
        if (vBlockNum > 1U) {
            bh = 0U;
            vb = blockIdx;
            while (vb >= vBlockNum) {
                vb -= vBlockNum;
                ++bh;
            }
        }
        uint32_t batch = 0U;
        uint32_t head = bh;
        while (head >= NV) {
            head -= NV;
            ++batch;
        }
        if (batch >= B) {
            return;
        }

        // Resolve V range [vBegin, vEnd) without division.
        uint32_t vBegin = 0U;
        uint32_t vEnd = realV;
        if (vBlockNum > 1U) {
            const uint32_t totalUnits = (realV + SHORT_FP32_PER_BLOCK - 1U) >> 3;
            uint32_t uBase = 0U;
            uint32_t uRem = totalUnits;
            while (uRem >= vBlockNum) {
                uRem -= vBlockNum;
                ++uBase;
            }
            const uint32_t uStart = vb * uBase + (vb < uRem ? vb : uRem);
            const uint32_t uCount = uBase + (vb < uRem ? 1U : 0U);
            vBegin = uStart << 3;
            vEnd = (uStart + uCount) << 3;
            if (vEnd > realV) {
                vEnd = realV;
            }
        }
        const uint32_t rows = vEnd - vBegin;
        constexpr uint32_t inEpb = SHORT_DATA_BLOCK_BYTES / sizeof(inType);
        constexpr uint32_t outEpb = SHORT_DATA_BLOCK_BYTES / sizeof(outType);
        constexpr uint32_t vAlign = (inEpb > outEpb) ? inEpb : outEpb; // 8 for FP32, 16 for BF16/FP16
        const uint32_t pitch = ((rows + vAlign - 1U) / vAlign) * vAlign;
        const uint32_t alignK = ((realK + 15U) >> 4) << 4;
        const uint32_t pow2K = realK <= 8U ? 8U : (realK <= 16U ? 16U : (realK <= 32U ? 32U : 64U));
        const uint32_t kPitch = (pow2K < inEpb) ? inEpb : pow2K;
        const uint32_t qkDstPitch = StateVFirst ? alignK : kPitch;
        const uint32_t gDstPitch = StateVFirst ? alignK : pow2K;

        GlobalTensor<inType> queryGm;
        GlobalTensor<inType> keyGm;
        GlobalTensor<inType> valueGm;
        GlobalTensor<float> gateGm;
        GlobalTensor<inType> betaGm;
        GlobalTensor<outType> attnOutGm;
        GlobalTensor<float> initStateGm;
        GlobalTensor<float> finalStateGm;
        queryGm.SetGlobalBuffer((__gm__ inType *)query, 0);
        keyGm.SetGlobalBuffer((__gm__ inType *)key, 0);
        valueGm.SetGlobalBuffer((__gm__ inType *)value, 0);
        gateGm.SetGlobalBuffer((__gm__ float *)gate, 0);
        betaGm.SetGlobalBuffer((__gm__ inType *)beta, 0);
        attnOutGm.SetGlobalBuffer((__gm__ outType *)attnOut, 0);
        initStateGm.SetGlobalBuffer((__gm__ float *)initState, 0);
        finalStateGm.SetGlobalBuffer((__gm__ float *)finalState, 0);

        auto h = ub[0];
        auto tmp = ub[10240];
        auto q = ub[36864];
        auto k = ub[37376];
        auto g = ub[37888];
        auto v = ub[38400];
        auto out = ub[39680];
        auto delta = ub[40960];
        auto betaUb = ub[41120];
        auto raw = ub[41280].template ReinterpretCast<inType>();
        auto result = ub[43040].template ReinterpretCast<outType>();

        // Batch-load cu_seqlens, 1D/2D ssm_state_indices (up to 64 elems), and num_accepted_tokens
        // via int32_t CopyMetaBytes (zero DataCopyPad<int64_t> bloat, zero GM DCCI stalls).
        int64_t seq0 = 0;
        int64_t seq1 = 0;
        auto metaI32 = ub[44320].template ReinterpretCast<int32_t>();
        auto metaI64 = ub[44320].template ReinterpretCast<int64_t>();
        auto idxUb32 = ub[44848].template ReinterpretCast<int32_t>();
        auto idxUb64 = ub[44848].template ReinterpretCast<int64_t>();
        auto accUb32 = ub[45104].template ReinterpretCast<int32_t>();
        auto accUb64 = ub[45104].template ReinterpretCast<int64_t>();
        const uint32_t idxElems = (t.ssmStateStride > 0U) ? t.ssmStateLen : T;
        const bool batchIdx = hasIdx && t.ssmIndexStep <= 1U && idxElems > 0U && idxElems <= 64U;
        const bool batchAcc = hasIdx && hasAcc && B <= 64U;
        if (hasCu) {
            CopyMetaBytes(metaI32, cuSeqlens, (B + 1U) * ((t.cuSeqlensDtype == 0U) ? 4U : 8U));
        }
        if (batchIdx) {
            CopyMetaBytes(idxUb32, ssmStateIndices, idxElems * ((t.ssmStateIndicesDtype == 0U) ? 4U : 8U));
        }
        if (batchAcc) {
            CopyMetaBytes(accUb32, numAcceptedTokens, B * ((t.acceptedTokensDtype == 0U) ? 4U : 8U));
        }
        const bool hasMetaWave = (hasCu || batchIdx || batchAcc);
        if (hasMetaWave) {
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        const bool hPrefetched = (!hasIdx && batch < stateCap);
        if (hPrefetched) {
            const uint64_t initOff0 =
                static_cast<uint64_t>(batch) * t.stateInStride0 + static_cast<uint64_t>(head) * t.stateInStride1;
            if constexpr (!StateVFirst) {
                CopyRowsPadIn(h, initStateGm, initOff0 + vBegin, static_cast<uint16_t>(realK), rows, pitch,
                              t.stateInStride2);
            } else {
                CopyRowsPadIn(h, initStateGm, initOff0 + static_cast<uint64_t>(vBegin) * t.stateInStride2,
                              static_cast<uint16_t>(rows), realK, alignK, t.stateInStride2);
            }
        }
        if (hasMetaWave) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        bool cuValid = true;
        if (hasCu) {
            int64_t prev = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(metaI32.GetValue(0))
                                                    : metaI64.GetValue(0);
            if (prev != 0) {
                cuValid = false;
            }
            for (uint32_t i = 0U; cuValid && i < B; ++i) {
                const int64_t cur = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(metaI32.GetValue(i + 1U))
                                                             : metaI64.GetValue(i + 1U);
                const int64_t len = cur - prev;
                if (cur < prev || cur > static_cast<int64_t>(T) ||
                    (hasIdx && t.ssmStateStride > 0U && needsPerTokenIdx &&
                     len > static_cast<int64_t>(t.ssmStateStride))) {
                    cuValid = false;
                    break;
                }
                if (i == batch) {
                    seq0 = prev;
                    seq1 = cur;
                }
                prev = cur;
            }
            if (cuValid && prev > static_cast<int64_t>(T)) {
                cuValid = false;
            }
        } else {
            if (hasIdx && t.ssmStateStride > 0U && needsPerTokenIdx &&
                static_cast<int64_t>(t.seqLen) > static_cast<int64_t>(t.ssmStateStride)) {
                cuValid = false;
            }
            seq0 = static_cast<int64_t>(batch) * static_cast<int64_t>(t.seqLen);
            seq1 = seq0 + static_cast<int64_t>(t.seqLen);
        }
        if (!cuValid) {
            if (hPrefetched) {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            return;
        }

        const uint32_t seqLen = static_cast<uint32_t>(seq1 - seq0);

        // Fast empty-sequence state copy (out-of-line so hot non-empty path stays compact in L1 I-cache).
        if (seqLen == 0U) {
            if (hPrefetched) {
                if (!inplace && outFinal && batch < stateOutCap) {
                    StoreEmptySeqState(finalStateGm, h, t, batch, head, vBegin, rows, realK, alignK, pitch);
                } else {
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
            }
            return;
        }

        if (!hasIdx && (batch >= stateCap || (shouldStore && batch >= stateOutCap))) {
            if (hPrefetched) {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            return;
        }

        // Compute kh = head / (NV / NK) without hardware division.
        uint32_t kh = head;
        if (NV != NK) {
            uint32_t ratio = 0U;
            uint32_t rem = NV;
            while (rem >= NK) {
                rem -= NK;
                ++ratio;
            }
            kh = 0U;
            uint32_t hRem = head;
            while (hRem >= ratio) {
                hRem -= ratio;
                ++kh;
            }
        }
        const uint64_t hv = static_cast<uint64_t>(seq0) * NV + head;

        // Issue Q, K, V, G, Beta loads BEFORE ResolveIndexedSlots so MTE2 overlaps with index validation!
        LoadTileRows(q, raw, queryGm, static_cast<uint64_t>(seq0) * t.queryTokenStride + kh * t.queryHeadStride,
                     static_cast<uint16_t>(seqLen), realK, qkDstPitch, t.queryTokenStride);
        LoadTileRows(k, raw[512], keyGm, static_cast<uint64_t>(seq0) * t.keyTokenStride + kh * t.keyHeadStride,
                     static_cast<uint16_t>(seqLen), realK, qkDstPitch, t.keyTokenStride);
        LoadTileRows(v, raw[1024], valueGm,
                     static_cast<uint64_t>(seq0) * t.valueTokenStride + head * t.valueHeadStride + vBegin,
                     static_cast<uint16_t>(seqLen), rows, pitch, t.valueTokenStride);
        CopyRowsPadIn(g, gateGm, hv * realK, static_cast<uint16_t>(seqLen), realK, gDstPitch,
                      static_cast<uint64_t>(NV) * realK);
        {
            DataCopyExtParams bp{static_cast<uint16_t>(seqLen), static_cast<uint32_t>(sizeof(inType)),
                                 static_cast<uint32_t>((NV - 1U) * sizeof(inType)), 0U, 0U};
            DataCopyPadExtParams<inType> bpad{false, 0, 0, 0};
            if constexpr (std::is_same<inType, float>::value) {
                DataCopyPad(betaUb, betaGm[hv], bp, bpad);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            } else {
                DataCopyPad(raw[2304], betaGm[hv], bp, bpad);
            }
        }

        uint64_t initSlot = batch;
        uint64_t tokenSlots[SHORT_TOKEN_WINDOW];
        if (hasIdx) {
            if (!ResolveIndexedSlots(t, ssmStateIndices, numAcceptedTokens,
                                     batchIdx, batchAcc, metaI32, metaI64,
                                     idxUb32, idxUb64, accUb32, accUb64,
                                     batch, stateCap, stateOutCap,
                                     hasCu, hasAcc, tokenStateOut, needsPerTokenIdx,
                                     initSlot, tokenSlots)) {
                if constexpr (std::is_same<inType, float>::value) {
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                return;
            }
            const uint64_t initial = initSlot * t.stateInStride0 + static_cast<uint64_t>(head) * t.stateInStride1;
            if constexpr (!StateVFirst) {
                CopyRowsPadIn(h, initStateGm, initial + vBegin, static_cast<uint16_t>(realK), rows, pitch,
                              t.stateInStride2);
            } else {
                CopyRowsPadIn(h, initStateGm, initial + static_cast<uint64_t>(vBegin) * t.stateInStride2,
                              static_cast<uint16_t>(rows), realK, alignK, t.stateInStride2);
            }
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        constexpr uint32_t betaPitch = SHORT_DATA_BLOCK_BYTES / sizeof(inType);

        if constexpr (!StateVFirst) {
            // K-first direct column reduction for ANY realK <= 64 and rows <= 64: ZERO TransDataTo5HD transposes!
            if (realK < pow2K) {
                Duplicate(h[realK * pitch], 0.0f, (pow2K - realK) * pitch);
            }
            if constexpr (!std::is_same<inType, float>::value) {
                Cast(betaUb, raw[2304], RoundMode::CAST_NONE, seqLen * 16U);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                Cast(q, raw, RoundMode::CAST_NONE, seqLen * kPitch);
                Cast(k, raw[512], RoundMode::CAST_NONE, seqLen * kPitch);
                Cast(v, raw[1024], RoundMode::CAST_NONE, seqLen * pitch);
                PipeBarrier<PIPE_V>();
            }
            const uint32_t coveredK = ((realK + 7U) >> 3) << 3;
            if (coveredK < pow2K) {
                const uint32_t gapK = pow2K - coveredK;
                for (uint32_t ti = 0U; ti < seqLen; ++ti) {
                    Duplicate(q[ti * kPitch + coveredK], 0.0f, gapK);
                    Duplicate(k[ti * kPitch + coveredK], 0.0f, gapK);
                    Duplicate(g[ti * pow2K + coveredK], 0.0f, gapK);
                }
                PipeBarrier<PIPE_V>();
            }
            auto qb = ub[20480];
            auto kb = ub[24576];
            auto gb = ub[28672];
            const uint32_t blocksPerTok = pow2K >> 3;
            Exp(g, g, seqLen * pow2K);
            if (t.scale != 1.0f) {
                Muls(q, q, t.scale, seqLen * kPitch);
            }
            if (kPitch == pow2K) {
                Brcb(kb, k, seqLen * blocksPerTok, {1, SHORT_FP32_PER_BLOCK});
            } else {
                for (uint32_t ti = 0U; ti < seqLen; ++ti) {
                    Brcb(kb[ti * pow2K * SHORT_FP32_PER_BLOCK], k[ti * kPitch], blocksPerTok,
                         {1, SHORT_FP32_PER_BLOCK});
                }
            }
            PipeBarrier<PIPE_V>();
            Brcb(gb, g, seqLen * blocksPerTok, {1, SHORT_FP32_PER_BLOCK});
            if (kPitch == pow2K) {
                Brcb(qb, q, seqLen * blocksPerTok, {1, SHORT_FP32_PER_BLOCK});
            } else {
                for (uint32_t ti = 0U; ti < seqLen; ++ti) {
                    Brcb(qb[ti * pow2K * SHORT_FP32_PER_BLOCK], q[ti * kPitch], blocksPerTok,
                         {1, SHORT_FP32_PER_BLOCK});
                }
            }
            PipeBarrier<PIPE_V>();
            if constexpr (std::is_same<inType, float>::value) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            } else {
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
            }

            const uint32_t tileElems = pow2K * pitch;
            const uint32_t ringSlots = (tileElems <= 1024U) ? 4U : ((tileElems <= 2048U) ? 2U : 1U);
            auto stateRing = ub[32768];
            for (uint32_t ti = 0U; ti < seqLen; ++ti) {
                const uint32_t bOff = ti * pow2K * SHORT_FP32_PER_BLOCK;
                const uint32_t vo = ti * pitch;
                const float w = betaUb.GetValue(ti * betaPitch);
                ColumnStepDirect(h, tmp, v[vo], out[vo], delta, qb[bOff], kb[bOff], gb[bOff], w, pow2K, pitch);
                if (shouldStore && (hasIdx || ti + 1U == seqLen)) {
                    const uint64_t dstSlot = hasIdx ? tokenSlots[ti] : initSlot;
                    const uint64_t dstOff = dstSlot * t.stateOutStride0 + static_cast<uint64_t>(head) * t.stateOutStride1;
                    const bool lastTok = (ti + 1U == seqLen);
                    const bool useRing = (!lastTok && ringSlots >= 2U);
                    const uint32_t slotId = useRing ? (ti % ringSlots) : 0U;
                    auto srcBuf = useRing ? stateRing[slotId * tileElems] : h;
                    if (useRing) {
                        if (ti >= ringSlots) {
                            WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(slotId));
                        }
                        Adds(srcBuf, h, 0.0f, tileElems);
                    }
                    const event_t evM3 = useRing ? EVENT_ID1 : EVENT_ID0;
                    SetFlag<HardEvent::V_MTE3>(evM3);
                    WaitFlag<HardEvent::V_MTE3>(evM3);
                    StoreTileRows(finalStateGm, dstOff + vBegin, srcBuf, static_cast<uint16_t>(realK), rows, pitch, t.stateOutStride2);
                    if (useRing) {
                        if (ti + ringSlots + 1U < seqLen) {
                            SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(slotId));
                        }
                    } else if (!lastTok) {
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    }
                }
                if (ti + 1U < seqLen) {
                    PipeBarrier<PIPE_V>();
                }
            }
            if constexpr (std::is_same<outType, float>::value) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                StoreTileRows(attnOutGm, hv * realV + vBegin, out, static_cast<uint16_t>(seqLen), rows, pitch, static_cast<uint64_t>(NV) * realV);
            } else {
                PipeBarrier<PIPE_V>();
                constexpr auto mode = std::is_same<outType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
                Cast(result, out, mode, seqLen * pitch);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                StoreTileRows(attnOutGm, hv * realV + vBegin, result, static_cast<uint16_t>(seqLen), rows, pitch, static_cast<uint64_t>(NV) * realV);
            }
        } else {
            // V-first short tile (StateVFirst == true), zero TPipe, multi-slot ring buffer for indexed writes!
            if constexpr (!std::is_same<inType, float>::value) {
                Cast(betaUb, raw[2304], RoundMode::CAST_NONE, seqLen * 16U);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                Cast(q, raw, RoundMode::CAST_NONE, seqLen * alignK);
                Cast(k, raw[512], RoundMode::CAST_NONE, seqLen * alignK);
                Cast(v, raw[1024], RoundMode::CAST_NONE, seqLen * pitch);
                PipeBarrier<PIPE_V>();
            }
            Exp(g, g, seqLen * alignK);
            if (t.scale != 1.0f) {
                Muls(q, q, t.scale, seqLen * alignK);
            }
            PipeBarrier<PIPE_V>();
            if constexpr (std::is_same<inType, float>::value) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            } else {
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
            }

            const uint32_t tileElems = rows * alignK;
            const uint32_t ringSlots = (tileElems <= 4096U) ? 4U : ((tileElems <= 8192U) ? 2U : 1U);
            auto stateRing = ub[20480];
            for (uint32_t ti = 0U; ti < seqLen; ++ti) {
                const uint32_t ko = ti * alignK;
                const uint32_t vo = ti * pitch;
                const float w = betaUb.GetValue(ti * betaPitch);
                VFirstTileStep(h, tmp, q[ko], k[ko], v[vo], g[ko], out[vo], delta, w, rows, realK, alignK);
                if (shouldStore && (hasIdx || ti + 1U == seqLen)) {
                    const uint64_t dstSlot = hasIdx ? tokenSlots[ti] : initSlot;
                    const uint64_t dstOff = dstSlot * t.stateOutStride0 + static_cast<uint64_t>(head) * t.stateOutStride1;
                    const bool lastTok = (ti + 1U == seqLen);
                    const bool useRing = (!lastTok && ringSlots >= 2U);
                    const uint32_t slotId = useRing ? (ti % ringSlots) : 0U;
                    auto srcBuf = useRing ? stateRing[slotId * tileElems] : h;
                    if (useRing) {
                        if (ti >= ringSlots) {
                            WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(slotId));
                        }
                        Adds(srcBuf, h, 0.0f, tileElems);
                    }
                    const event_t evM3 = useRing ? EVENT_ID1 : EVENT_ID0;
                    SetFlag<HardEvent::V_MTE3>(evM3);
                    WaitFlag<HardEvent::V_MTE3>(evM3);
                    StoreTileRows(finalStateGm, dstOff + static_cast<uint64_t>(vBegin) * t.stateOutStride2,
                                  srcBuf, static_cast<uint16_t>(rows), realK, alignK, t.stateOutStride2);
                    if (useRing) {
                        if (ti + ringSlots + 1U < seqLen) {
                            SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(slotId));
                        }
                    } else if (!lastTok) {
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    }
                }
                if (ti + 1U < seqLen) {
                    PipeBarrier<PIPE_V>();
                }
            }
            if constexpr (std::is_same<outType, float>::value) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                StoreTileRows(attnOutGm, hv * realV + vBegin, out, static_cast<uint16_t>(seqLen), rows, pitch, static_cast<uint64_t>(NV) * realV);
            } else {
                PipeBarrier<PIPE_V>();
                constexpr auto mode = std::is_same<outType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
                Cast(result, out, mode, seqLen * pitch);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                StoreTileRows(attnOutGm, hv * realV + vBegin, result, static_cast<uint16_t>(seqLen), rows, pitch, static_cast<uint64_t>(NV) * realV);
            }
        }
    }

private:
    __aicore__ __attribute__((noinline)) void StoreEmptySeqState(
        GlobalTensor<float> &finalStateGm, const LocalTensor<float> &h,
        const RecurrentKdaTilingData &t, uint32_t batch, uint32_t head,
        uint32_t vBegin, uint32_t rows, uint32_t realK, uint32_t alignK, uint32_t pitch)
    {
        const uint64_t outOff = static_cast<uint64_t>(batch) * t.stateOutStride0 +
                                static_cast<uint64_t>(head) * t.stateOutStride1;
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        if constexpr (StateVFirst) {
            StoreTileRows(finalStateGm, outOff + static_cast<uint64_t>(vBegin) * t.stateOutStride2,
                          h, static_cast<uint16_t>(rows), realK, alignK, t.stateOutStride2);
        } else {
            StoreTileRows(finalStateGm, outOff + vBegin,
                          h, static_cast<uint16_t>(realK), rows, pitch, t.stateOutStride2);
        }
    }

    __aicore__ inline uint64_t LoadIdxSlot(
        const RecurrentKdaTilingData &t, uint32_t stateCap, uint32_t stepMul, bool batchIdx1d,
        const LocalTensor<int32_t> &idxUb32, const LocalTensor<int64_t> &idxUb64,
        GlobalTensor<int32_t> &idxI32Gm, GlobalTensor<int64_t> &idxI64Gm,
        uint64_t bIdx, int64_t s0, int64_t tok)
    {
        uint64_t metaOff = 0;
        if (t.ssmStateStride > 0U) {
            if (tok < s0) {
                return SHORT_INVALID_SLOT;
            }
            const uint64_t st = static_cast<uint64_t>(tok - s0);
            if (st >= t.ssmStateStride) {
                return SHORT_INVALID_SLOT;
            }
            metaOff = bIdx * t.ssmStateStride + st;
        } else {
            if (tok < 0) {
                return SHORT_INVALID_SLOT;
            }
            metaOff = static_cast<uint64_t>(tok);
        }
        if (t.ssmStateLen > 0U && metaOff >= t.ssmStateLen) {
            return SHORT_INVALID_SLOT;
        }
        const uint64_t elemOff = metaOff * stepMul;
        int64_t val = 0;
        if (batchIdx1d) {
            val = (t.ssmStateIndicesDtype == 0U)
                      ? static_cast<int64_t>(idxUb32.GetValue(static_cast<uint32_t>(metaOff)))
                      : idxUb64.GetValue(static_cast<uint32_t>(metaOff));
        } else {
            val = (t.ssmStateIndicesDtype == 0U)
                      ? static_cast<int64_t>(idxI32Gm.GetValue(elemOff))
                      : idxI64Gm.GetValue(elemOff);
        }
        if (val < 0 || val >= static_cast<int64_t>(stateCap)) {
            return SHORT_INVALID_SLOT;
        }
        return static_cast<uint64_t>(val);
    }

    __aicore__ inline bool ResolveIndexedSlots(
        const RecurrentKdaTilingData &t, GM_ADDR ssmStateIndices, GM_ADDR numAcceptedTokens,
        bool batchIdx1d, bool batchAcc,
        const LocalTensor<int32_t> &metaI32, const LocalTensor<int64_t> &metaI64,
        const LocalTensor<int32_t> &idxUb32, const LocalTensor<int64_t> &idxUb64,
        const LocalTensor<int32_t> &accUb32, const LocalTensor<int64_t> &accUb64,
        uint32_t batch, uint32_t stateCap, uint32_t stateOutCap,
        bool hasCu, bool hasAcc, bool tokenStateOut, bool needsPerTokenIdx,
        uint64_t &initSlot, uint64_t *tokenSlots)
    {
        GlobalTensor<int32_t> idxI32Gm, accI32Gm;
        GlobalTensor<int64_t> idxI64Gm, accI64Gm;
        idxI32Gm.SetGlobalBuffer((__gm__ int32_t *)ssmStateIndices, 0);
        idxI64Gm.SetGlobalBuffer((__gm__ int64_t *)ssmStateIndices, 0);
        accI32Gm.SetGlobalBuffer((__gm__ int32_t *)numAcceptedTokens, 0);
        accI64Gm.SetGlobalBuffer((__gm__ int64_t *)numAcceptedTokens, 0);
        const uint32_t stepMul = t.ssmIndexStep > 1U ? t.ssmIndexStep : 1U;
        for (uint32_t bi = 0U; bi <= batch; ++bi) {
            const int64_t b0 = hasCu
                ? ((t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(metaI32.GetValue(bi)) : metaI64.GetValue(bi))
                : static_cast<int64_t>(bi) * static_cast<int64_t>(t.seqLen);
            const int64_t b1 = hasCu
                ? ((t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(metaI32.GetValue(bi + 1U)) : metaI64.GetValue(bi + 1U))
                : b0 + static_cast<int64_t>(t.seqLen);
            const int64_t blen = b1 - b0;
            if (blen == 0) {
                continue;
            }
            if (tokenStateOut && b0 + blen > static_cast<int64_t>(stateOutCap)) {
                return false;
            }
            uint64_t biInit = SHORT_INVALID_SLOT;
            if (hasAcc) {
                int64_t acc = 0;
                if (batchAcc) {
                    acc = (t.acceptedTokensDtype == 0U) ? static_cast<int64_t>(accUb32.GetValue(bi))
                                                        : accUb64.GetValue(bi);
                } else {
                    acc = (t.acceptedTokensDtype == 0U) ? static_cast<int64_t>(accI32Gm.GetValue(bi))
                                                        : accI64Gm.GetValue(bi);
                }
                const int64_t maxAcc = (t.ssmStateStride > 0U) ? static_cast<int64_t>(t.ssmStateStride) : blen;
                if (acc <= 0 || acc > maxAcc) {
                    return false;
                }
                biInit = LoadIdxSlot(t, stateCap, stepMul, batchIdx1d, idxUb32, idxUb64, idxI32Gm, idxI64Gm,
                                     bi, b0, b0 + acc - 1);
            } else {
                biInit = LoadIdxSlot(t, stateCap, stepMul, batchIdx1d, idxUb32, idxUb64, idxI32Gm, idxI64Gm,
                                     bi, b0, b0);
            }
            if (biInit == SHORT_INVALID_SLOT) {
                return false;
            }
            if (bi == batch) {
                initSlot = biInit;
            }
            if (needsPerTokenIdx) {
                if (t.ssmStateStride > 0U && blen > static_cast<int64_t>(t.ssmStateStride)) {
                    return false;
                }
                for (int64_t st = 0; st < blen; ++st) {
                    const uint64_t sl = LoadIdxSlot(t, stateCap, stepMul, batchIdx1d, idxUb32, idxUb64,
                                                    idxI32Gm, idxI64Gm, bi, b0, b0 + st);
                    if (sl == SHORT_INVALID_SLOT || sl >= stateOutCap) {
                        return false;
                    }
                    if (bi == batch) {
                        tokenSlots[st] = sl;
                    }
                }
            } else if (bi == batch && tokenStateOut) {
                for (int64_t st = 0; st < blen; ++st) {
                    tokenSlots[st] = static_cast<uint64_t>(b0 + st);
                }
            }
        }
        return true;
    }

    __aicore__ inline void CopyMetaBytes(const LocalTensor<int32_t> &dst, GM_ADDR srcAddr, uint32_t bytes)
    {
        GlobalTensor<int32_t> gm;
        gm.SetGlobalBuffer((__gm__ int32_t *)srcAddr, 0);
        if ((bytes & 31U) == 0U && (reinterpret_cast<uint64_t>(srcAddr) & 31U) == 0U) {
            DataCopy(dst, gm, DataCopyParams{1, static_cast<uint16_t>(bytes >> 5), 0, 0});
        } else {
            DataCopyExtParams p{1, bytes, 0, 0, 0};
            DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            DataCopyPad(dst, gm, p, pad);
        }
    }

    template <typename T>
    __aicore__ inline void CopyRowsPadIn(LocalTensor<T> dst, GlobalTensor<T> &src, uint64_t offset,
                                         uint16_t rows, uint32_t realLen, uint32_t alignLen,
                                         uint64_t srcRowStride)
    {
        constexpr uint32_t epb = SHORT_DATA_BLOCK_BYTES / sizeof(T);
        if (realLen == alignLen && ((realLen * sizeof(T)) & 31U) == 0U &&
            (rows == 1U || srcRowStride == realLen) &&
            (reinterpret_cast<uint64_t>(src.GetPhyAddr(offset)) & 31U) == 0U) {
            const uint16_t blocks = static_cast<uint16_t>((static_cast<uint32_t>(rows) * realLen) / epb);
            DataCopy(dst, src[offset], DataCopyParams{1, blocks, 0, 0});
            return;
        }
        const uint32_t rowBlocks = (realLen + epb - 1U) / epb;
        const uint32_t ubBlocks = alignLen / epb;
        const uint32_t gapBlocks = ubBlocks - rowBlocks;
        const uint8_t rightPad = static_cast<uint8_t>(rowBlocks * epb - realLen);
        DataCopyExtParams params{
            rows, static_cast<uint32_t>(realLen * sizeof(T)),
            static_cast<uint32_t>((srcRowStride - realLen) * sizeof(T)),
            gapBlocks, 0};
        DataCopyPadExtParams<T> padParams{rightPad > 0U, 0, rightPad, 0};
        DataCopyPad(dst, src[offset], params, padParams);
    }

    template <typename T>
    __aicore__ inline void LoadTileRows(LocalTensor<float> dst, LocalTensor<T> raw, GlobalTensor<T> &src,
                                        uint64_t offset, uint16_t rows, uint32_t width, uint32_t pitch,
                                        uint64_t stride)
    {
        if constexpr (std::is_same<T, float>::value) {
            CopyRowsPadIn(dst, src, offset, rows, width, pitch, stride);
        } else {
            CopyRowsPadIn(raw, src, offset, rows, width, pitch, stride);
        }
    }

    template <typename T>
    __aicore__ inline void StoreTileRows(GlobalTensor<T> &dst, uint64_t offset, LocalTensor<T> src,
                                         uint16_t rows, uint32_t width, uint32_t pitch, uint64_t stride)
    {
        constexpr uint32_t epb = SHORT_DATA_BLOCK_BYTES / sizeof(T);
        if (width == pitch && ((width * sizeof(T)) & 31U) == 0U &&
            (rows == 1U || stride == width) &&
            (reinterpret_cast<uint64_t>(dst.GetPhyAddr(offset)) & 31U) == 0U) {
            const uint16_t blocks = static_cast<uint16_t>((static_cast<uint32_t>(rows) * width) / epb);
            DataCopy(dst[offset], src, DataCopyParams{1, blocks, 0, 0});
            return;
        }
        const uint32_t rowBlocks = (width + epb - 1U) / epb;
        DataCopyExtParams params{
            rows, static_cast<uint32_t>(width * sizeof(T)),
            pitch / epb - rowBlocks,
            static_cast<uint32_t>((stride - width) * sizeof(T)), 0};
        DataCopyPad(dst[offset], src, params);
    }

    __aicore__ inline void ColumnDot(const LocalTensor<float> &tmp, const LocalTensor<float> &state,
                                     const LocalTensor<float> &coeff, const LocalTensor<float> &dst,
                                     uint32_t pow2K, uint32_t pitch)
    {
        const uint8_t stride = static_cast<uint8_t>(pitch >> 3);
        Mul(tmp, state, coeff, pitch, static_cast<uint8_t>(pow2K), {1, 1, 0, stride, stride, 1});
        PipeBarrier<PIPE_V>();
        for (uint32_t halfRows = pow2K >> 1; halfRows > 1U; halfRows >>= 1) {
            Add(tmp, tmp, tmp[halfRows * pitch], halfRows * pitch);
            PipeBarrier<PIPE_V>();
        }
        Add(dst, tmp, tmp[pitch], pitch);
    }

    __aicore__ inline void ColumnStepDirect(const LocalTensor<float> &state, const LocalTensor<float> &tmp,
                                            const LocalTensor<float> &v, const LocalTensor<float> &out,
                                            const LocalTensor<float> &delta, const LocalTensor<float> &qb,
                                            const LocalTensor<float> &kb, const LocalTensor<float> &gb,
                                            float betaVal, uint32_t pow2K, uint32_t pitch)
    {
        const uint8_t stride = static_cast<uint8_t>(pitch >> 3);
        Mul(state, state, gb, pitch, static_cast<uint8_t>(pow2K), {1, 1, 0, stride, stride, 1});
        PipeBarrier<PIPE_V>();
        ColumnDot(tmp, state, kb, delta, pow2K, pitch);
        PipeBarrier<PIPE_V>();
        Sub(delta, v, delta, pitch);
        PipeBarrier<PIPE_V>();
        Muls(delta, delta, betaVal, pitch);
        PipeBarrier<PIPE_V>();
        MulAddDst(state, kb, delta, pitch, static_cast<uint8_t>(pow2K), {1, 0, 1, stride, 1, 0});
        PipeBarrier<PIPE_V>();
        ColumnDot(tmp, state, qb, out, pow2K, pitch);
    }

    __aicore__ inline void VFirstTileStep(const LocalTensor<float> &state, const LocalTensor<float> &tmp,
                                          const LocalTensor<float> &q, const LocalTensor<float> &k,
                                          const LocalTensor<float> &v, const LocalTensor<float> &gate,
                                          const LocalTensor<float> &out, const LocalTensor<float> &delta,
                                          float betaVal, uint32_t rows, uint32_t realK, uint32_t alignK)
    {
        const uint8_t stride = static_cast<uint8_t>(alignK >> 3);
        const uint8_t repeat = static_cast<uint8_t>(rows);
        const uint64_t mask = realK;
        Mul(state, state, gate, mask, repeat, {1, 1, 1, stride, stride, 0});
        PipeBarrier<PIPE_V>();
        Mul(tmp, state, k, mask, repeat, {1, 1, 1, stride, stride, 0});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(delta, tmp, mask, repeat, 1, 1, stride);
        PipeBarrier<PIPE_V>();
        Sub(delta, v, delta, rows);
        PipeBarrier<PIPE_V>();
        Muls(delta, delta, betaVal, rows);
        PipeBarrier<PIPE_V>();
        Brcb(tmp, delta, (rows + SHORT_FP32_PER_BLOCK - 1U) >> 3, {1, SHORT_FP32_PER_BLOCK});
        PipeBarrier<PIPE_V>();
        MulAddDst(state, tmp, k, mask, repeat, {1, 0, 1, stride, 1, 0});
        PipeBarrier<PIPE_V>();
        Mul(tmp, state, q, mask, repeat, {1, 1, 1, stride, stride, 0});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(out, tmp, mask, repeat, 1, 1, stride);
    }
};

} // namespace RecurrentKdaArch22

#endif // __RECURRENT_KDA_ARCH22_SHORT_ENGINE_INC_
