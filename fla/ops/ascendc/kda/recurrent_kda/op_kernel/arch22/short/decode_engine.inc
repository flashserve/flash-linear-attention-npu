/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef __RECURRENT_KDA_ARCH22_DECODE_ENGINE_INC_
#define __RECURRENT_KDA_ARCH22_DECODE_ENGINE_INC_

#include "kernel_operator.h"
#include "../../recurrent_kda_struct.h"

namespace RecurrentKdaArch22 {

using namespace AscendC;
using RecurrentKda::RecurrentKdaTilingData;

constexpr float DECODE_QK_L2NORM_EPS = 1e-6f;

template <typename inType, typename outType, bool RawGate, uint32_t D>
class DecodeEngine {
public:
    __aicore__ inline void Run(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate, GM_ADDR beta,
                               GM_ADDR initState, GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices,
                               GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR attnOut, GM_ADDR finalState,
                               const RecurrentKdaTilingData &t)
    {
        const uint32_t blockDim = static_cast<uint32_t>(GetBlockNum());
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blockIdx >= blockDim) {
            return;
        }
        InitSocState();

        // Static UB ownership (192 KiB = 49152 floats, zero TPipe overhead).
        LocalTensor<float> ub(TPosition::VECCALC, 0, 49152);

        const uint32_t B = t.b;
        const uint32_t NV = t.nv;
        const uint32_t totalTasks = B * NV;
        const uint32_t baseTasks = totalTasks / blockDim;
        const uint32_t extraTasks = totalTasks % blockDim;
        const uint32_t taskBegin = blockIdx * baseTasks + (blockIdx < extraTasks ? blockIdx : extraTasks);
        const uint32_t n = baseTasks + (blockIdx < extraTasks ? 1U : 0U);
        if (n == 0U) {
            return;
        }

        if constexpr (D == 64U) {
            RunD64(query, key, value, gate, beta, initState, cuSeqlens, ssmStateIndices,
                   aLog, dtBias, attnOut, finalState, t, ub, taskBegin, n);
        } else {
            RunD128(query, key, value, gate, beta, initState, cuSeqlens, ssmStateIndices,
                    aLog, dtBias, attnOut, finalState, t, ub, taskBegin, n);
        }
    }

private:
    __aicore__ inline void CopyVecIn(LocalTensor<float> dst, GlobalTensor<float> &src, uint64_t offset, uint32_t count)
    {
        if (count >= 8U && (count & 7U) == 0U &&
            (reinterpret_cast<uint64_t>(src.GetPhyAddr(offset)) & 31U) == 0U) {
            DataCopy(dst, src[offset], DataCopyParams{1, static_cast<uint16_t>(count >> 3), 0, 0});
        } else {
            DataCopyExtParams p{1, count * 4U, 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            DataCopyPad(dst, src[offset], p, pad);
        }
    }

    __aicore__ inline void CopyInTypeVec(LocalTensor<inType> dst, GlobalTensor<inType> &src, uint64_t offset, uint32_t count)
    {
        constexpr uint32_t epb = 32U / sizeof(inType);
        if (count >= epb && (count % epb) == 0U &&
            (reinterpret_cast<uint64_t>(src.GetPhyAddr(offset)) & 31U) == 0U) {
            DataCopy(dst, src[offset], DataCopyParams{1, static_cast<uint16_t>(count / epb), 0, 0});
        } else {
            DataCopyExtParams p{1, static_cast<uint32_t>(count * sizeof(inType)), 0, 0, 0};
            DataCopyPadExtParams<inType> pad{false, 0, 0, 0};
            DataCopyPad(dst, src[offset], p, pad);
        }
    }

    // Always copy metadata as int32_t (never DataCopyPad<int64_t>) and use DataCopyParams (zero assert bloat).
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

    __aicore__ inline void LoadMeta(const LocalTensor<float> &metaBase, GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices,
                                    const RecurrentKdaTilingData &t)
    {
        const uint32_t B = t.b;
        const uint32_t T = t.t;
        auto cuI32 = metaBase[0].template ReinterpretCast<int32_t>();
        auto idxI32 = metaBase[1040].template ReinterpretCast<int32_t>();
        CopyMetaBytes(cuI32, cuSeqlens, (B + 1U) * ((t.cuSeqlensDtype == 0U) ? 4U : 8U));
        CopyMetaBytes(idxI32, ssmStateIndices, T * ((t.ssmStateIndicesDtype == 0U) ? 4U : 8U));
    }

    // Returns 0 = invalid, 1 = allSingle valid, 2 = non-uniform valid cu_seqlens.
    __aicore__ inline uint32_t ValidateCu(const LocalTensor<float> &metaBase, const RecurrentKdaTilingData &t)
    {
        auto cuI32 = metaBase[0].template ReinterpretCast<int32_t>();
        auto cuI64 = metaBase[0].template ReinterpretCast<int64_t>();
        const uint32_t B = t.b;
        const uint32_t T = t.t;
        int64_t prev = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(cuI32.GetValue(0)) : cuI64.GetValue(0);
        if (prev != 0) {
            return 0U;
        }
        bool allSingle = true;
        for (uint32_t i = 0U; i < B; ++i) {
            const int64_t cur = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(cuI32.GetValue(i + 1U))
                                                         : cuI64.GetValue(i + 1U);
            if (cur < prev || cur > static_cast<int64_t>(T)) {
                return 0U;
            }
            if (cur - prev != 1) {
                allSingle = false;
            }
            prev = cur;
        }
        if (prev > static_cast<int64_t>(T)) {
            return 0U;
        }
        return allSingle ? 1U : 2U;
    }

    __aicore__ inline bool ValidateAllSingleSlots(const LocalTensor<float> &metaBase, const RecurrentKdaTilingData &t)
    {
        const uint32_t B = t.b;
        const uint32_t stateCap = t.sBlockNum;
        const uint32_t stateOutCap = t.stateOutCapacity > 0U ? t.stateOutCapacity : stateCap;
        const uint32_t limitCap = stateCap < stateOutCap ? stateCap : stateOutCap;
        if (t.ssmStateLen > 0U && B > t.ssmStateLen) {
            return false;
        }
        auto idxI32 = metaBase[1040].template ReinterpretCast<int32_t>();
        auto idxI64 = metaBase[1040].template ReinterpretCast<int64_t>();
        for (uint32_t i = 0U; i < B; ++i) {
            const int64_t sl = (t.ssmStateIndicesDtype == 0U) ? static_cast<int64_t>(idxI32.GetValue(i))
                                                              : idxI64.GetValue(i);
            if (sl < 0 || sl >= static_cast<int64_t>(limitCap)) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline void SoftplusVecInline(const LocalTensor<float> &xBuf, const LocalTensor<float> &scratch, uint32_t count)
    {
        LocalTensor<float> uBuf = scratch[0];
        LocalTensor<float> loBuf = scratch[count];
        LocalTensor<float> wBuf = scratch[2U * count];
        LocalTensor<float> polyBuf = scratch[3U * count];
        Abs(uBuf, xBuf, count);
        PipeBarrier<PIPE_V>();
        Muls(uBuf, uBuf, -1.0f, count);
        Maxs(xBuf, xBuf, 0.0f, count);
        PipeBarrier<PIPE_V>();
        Exp(uBuf, uBuf, count);
        PipeBarrier<PIPE_V>();
        Mins(loBuf, uBuf, 0.015625f, count);
        PipeBarrier<PIPE_V>();
        Sub(wBuf, uBuf, loBuf, count);
        Muls(polyBuf, loBuf, 1.0f / 3.0f, count);
        PipeBarrier<PIPE_V>();
        Muls(wBuf, wBuf, 64.0f / 65.0f, count);
        Adds(polyBuf, polyBuf, -0.5f, count);
        PipeBarrier<PIPE_V>();
        Adds(wBuf, wBuf, 1.0f, count);
        Mul(polyBuf, polyBuf, loBuf, count);
        PipeBarrier<PIPE_V>();
        Ln(wBuf, wBuf, count);
        Adds(polyBuf, polyBuf, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Mul(polyBuf, polyBuf, loBuf, count);
        Add(xBuf, xBuf, wBuf, count);
        PipeBarrier<PIPE_V>();
        Add(xBuf, xBuf, polyBuf, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void DecodeColumnSum(const LocalTensor<float> &tmp, const LocalTensor<float> &h,
                                           const LocalTensor<float> &coeff, const LocalTensor<float> &dst)
    {
        Mul(tmp, h, coeff, 64, D, {1, 1, 0, 8, D / 8, 1});
        PipeBarrier<PIPE_V>();
        for (uint32_t halfRows = D / 2; halfRows > 1U; halfRows >>= 1) {
            Add(tmp, tmp, tmp[halfRows * 64], halfRows * 64);
            PipeBarrier<PIPE_V>();
        }
        Add(dst, tmp, tmp[64], 64);
    }

    __aicore__ inline void IssueStateRangeD64(
        const LocalTensor<float> &ub, GlobalTensor<float> &initStateGm,
        uint64_t inBaseA, uint64_t inBaseB, uint32_t n0, uint32_t startIdx, uint32_t count)
    {
        const uint32_t endIdx = startIdx + count;
        if (endIdx <= n0) {
            DataCopy(ub[startIdx * 4096U], initStateGm[inBaseA + static_cast<uint64_t>(startIdx) * 4096ULL],
                     DataCopyParams{1, static_cast<uint16_t>(count * 512U), 0, 0});
        } else if (startIdx >= n0) {
            DataCopy(ub[startIdx * 4096U], initStateGm[inBaseB + static_cast<uint64_t>(startIdx - n0) * 4096ULL],
                     DataCopyParams{1, static_cast<uint16_t>(count * 512U), 0, 0});
        } else {
            const uint32_t cA = n0 - startIdx;
            const uint32_t cB = endIdx - n0;
            DataCopy(ub[startIdx * 4096U], initStateGm[inBaseA + static_cast<uint64_t>(startIdx) * 4096ULL],
                     DataCopyParams{1, static_cast<uint16_t>(cA * 512U), 0, 0});
            DataCopy(ub[n0 * 4096U], initStateGm[inBaseB],
                     DataCopyParams{1, static_cast<uint16_t>(cB * 512U), 0, 0});
        }
    }

    __aicore__ inline void ComputeHeadSingleD64(
        const LocalTensor<float> &h, const LocalTensor<float> &tmp,
        const LocalTensor<float> &qb, const LocalTensor<float> &kb, const LocalTensor<float> &gb,
        const LocalTensor<float> &qRow, const LocalTensor<float> &kRow, const LocalTensor<float> &gRow,
        const LocalTensor<float> &delta, const LocalTensor<float> &outRow, float betaVal)
    {
        Brcb(qb, qRow, 8, {1, 8});
        Brcb(kb, kRow, 8, {1, 8});
        Brcb(gb, gRow, 8, {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(h, h, gb, 64, 64, {1, 1, 0, 8, 8, 1});
        PipeBarrier<PIPE_V>();
        DecodeColumnSum(tmp, h, kb, tmp);
        PipeBarrier<PIPE_V>();
        Sub(delta, delta, tmp, 64);
        PipeBarrier<PIPE_V>();
        Muls(delta, delta, betaVal, 64);
        PipeBarrier<PIPE_V>();
        MulAddDst(h, kb, delta, 64, 64, {1, 0, 1, 8, 1, 0});
        PipeBarrier<PIPE_V>();
        DecodeColumnSum(tmp, h, qb, outRow);
        PipeBarrier<PIPE_V>();
    }

    // D == 64: ALL n <= 7 state heads live in ub[0..28672) simultaneously!
    // Compact single-head loop (~5 KB ELF -> ZERO ZerosLike L1 I-cache eviction!) +
    // 2-stage staggered MTE2 bursts + contiguous multi-head MTE3 burst (0.84 us) +
    // vectorized -exp(A_log) + early beta V_S + DataCopyParams/CopyMetaBytes.
    __aicore__ inline void RunD64(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate, GM_ADDR beta,
                                  GM_ADDR initState, GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices,
                                  GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR attnOut, GM_ADDR finalState,
                                  const RecurrentKdaTilingData &t, const LocalTensor<float> &ub,
                                  uint32_t taskBegin, uint32_t n)
    {
        // UB layout (total 39232 floats = 153.25 KiB < 192 KiB):
        //   [0, 28672)     : state[0..6] (7 * 4096 floats = 112 KiB)
        //   [28672, 32768) : tmp (4096 floats; narrow q/k/v/g/beta + dtBias during init)
        //   [32768, 33280) : qb (512 floats)
        //   [33280, 33792) : kb (512 floats)
        //   [33792, 34304) : gb (512 floats)
        //   [34304, 34752) : q (448 floats)
        //   [34752, 35200) : k (448 floats)
        //   [35200, 35648) : g (448 floats)
        //   [35648, 36096) : v (448 floats)
        //   [36096, 36544) : out (448 floats)
        //   [36544, 36560) : betaUb (16 floats)
        //   [36560, 36576) : norm (16 floats)
        //   [36576, 36640) : aUb (64 floats)
        //   [36640, 37152) : aBrcb (512 floats = 64 * 8)
        //   [37152, 39232) : meta (cu[0..1040) + idx[1040..2080))
        auto tmp = ub[28672];
        auto narrow = tmp.template ReinterpretCast<inType>();
        auto qb = ub[32768];
        auto kb = ub[33280];
        auto gb = ub[33792];
        auto q = ub[34304];
        auto k = ub[34752];
        auto g = ub[35200];
        auto v = ub[35648];
        auto out = ub[36096];
        auto betaUb = ub[36544];
        auto norm = ub[36560];
        auto aUb = ub[36576];
        auto aBrcb = ub[36640];
        auto meta = ub[37152];

        GlobalTensor<inType> queryGm, keyGm, valueGm, betaGm;
        GlobalTensor<outType> attnOutGm;
        GlobalTensor<float> initStateGm, finalStateGm;
        queryGm.SetGlobalBuffer((__gm__ inType *)query, 0);
        keyGm.SetGlobalBuffer((__gm__ inType *)key, 0);
        valueGm.SetGlobalBuffer((__gm__ inType *)value, 0);
        betaGm.SetGlobalBuffer((__gm__ inType *)beta, 0);
        attnOutGm.SetGlobalBuffer((__gm__ outType *)attnOut, 0);
        initStateGm.SetGlobalBuffer((__gm__ float *)initState, 0);
        finalStateGm.SetGlobalBuffer((__gm__ float *)finalState, 0);

        const uint32_t NV = t.nv;
        const uint32_t b0 = taskBegin / NV;
        const uint32_t h0 = taskBegin % NV;
        const uint32_t n0 = (h0 + n <= NV) ? n : (NV - h0);
        const uint32_t n1 = n - n0;
        const uint32_t len = n * 64U;
        const uint64_t baseElem = static_cast<uint64_t>(taskBegin) * 64ULL;
        const DataCopyParams narrowParams{1, static_cast<uint16_t>(n * 4U), 0, 0};

        // Cycle-0 overlapped MTE2 wave: metadata + Q/K/V/beta/G (+ aLog/dtBias) in ONE wave!
        LoadMeta(meta, cuSeqlens, ssmStateIndices, t);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

        DataCopy(narrow, queryGm[baseElem], narrowParams);
        DataCopy(narrow[448], keyGm[baseElem], narrowParams);
        DataCopy(narrow[896], valueGm[baseElem], narrowParams);
        CopyInTypeVec(narrow[1792], betaGm, taskBegin, n);
        if constexpr (RawGate) {
            GlobalTensor<inType> gateRawGm;
            GlobalTensor<float> aLogGm, dtBiasGm;
            gateRawGm.SetGlobalBuffer((__gm__ inType *)gate, 0);
            aLogGm.SetGlobalBuffer((__gm__ float *)aLog, 0);
            dtBiasGm.SetGlobalBuffer((__gm__ float *)dtBias, 0);
            DataCopy(narrow[1344], gateRawGm[baseElem], narrowParams);
            CopyVecIn(aUb, aLogGm, 0, NV);
            DataCopy(tmp[1024], dtBiasGm[h0 * 64U], DataCopyParams{1, static_cast<uint16_t>(n0 * 8U), 0, 0});
            if (n1 > 0U) {
                DataCopy(tmp[1024U + n0 * 64U], dtBiasGm[0], DataCopyParams{1, static_cast<uint16_t>(n1 * 8U), 0, 0});
            }
        } else {
            GlobalTensor<float> gateFloatGm;
            gateFloatGm.SetGlobalBuffer((__gm__ float *)gate, 0);
            DataCopy(g, gateFloatGm[baseElem], DataCopyParams{1, static_cast<uint16_t>(n * 8U), 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Validate cu_seqlens & slots in UB while Q/K/V/G/beta finish loading!
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const uint32_t cuState = ValidateCu(meta, t);
        if (cuState != 1U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (cuState == 2U) {
                RunNonUniformFallback(query, key, value, gate, beta, initState, cuSeqlens, ssmStateIndices,
                                      aLog, dtBias, attnOut, finalState, t, ub, meta, taskBegin, taskBegin + n);
            }
            return;
        }
        if (!ValidateAllSingleSlots(meta, t)) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            return;
        }

        auto idxI32 = meta[1040].template ReinterpretCast<int32_t>();
        auto idxI64 = meta[1040].template ReinterpretCast<int64_t>();
        const uint64_t slotA = static_cast<uint64_t>(
            (t.ssmStateIndicesDtype == 0U) ? static_cast<int64_t>(idxI32.GetValue(b0)) : idxI64.GetValue(b0));
        const uint64_t slotB = (n1 > 0U) ? static_cast<uint64_t>(
            (t.ssmStateIndicesDtype == 0U) ? static_cast<int64_t>(idxI32.GetValue(b0 + 1U)) : idxI64.GetValue(b0 + 1U)) : 0ULL;

        // 2-stage staggered state load (head 0..1 -> EVENT_ID1, remaining -> EVENT_ID2) with compact DataCopyParams.
        const uint64_t inBaseA = slotA * t.stateInStride0 + static_cast<uint64_t>(h0) * 4096ULL;
        const uint64_t inBaseB = slotB * t.stateInStride0;
        const uint32_t c0 = (n >= 2U) ? 2U : n;
        IssueStateRangeD64(ub, initStateGm, inBaseA, inBaseB, n0, 0U, c0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if (n > c0) {
            IssueStateRangeD64(ub, initStateGm, inBaseA, inBaseB, n0, c0, n - c0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }

        // Vector prep runs in parallel with state bursts!
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(betaUb, narrow[1792], RoundMode::CAST_NONE, n);
        if (t.useQkL2norm == 0U) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
        }
        Cast(q, narrow, RoundMode::CAST_NONE, len);
        Cast(k, narrow[448], RoundMode::CAST_NONE, len);
        Cast(v, narrow[896], RoundMode::CAST_NONE, len);
        if constexpr (RawGate) {
            Cast(g, narrow[1344], RoundMode::CAST_NONE, len);
            Exp(aUb, aUb, NV);
            PipeBarrier<PIPE_V>();
            Add(g, g, tmp[1024], len);
            Muls(aUb, aUb, -1.0f, NV);
        }
        PipeBarrier<PIPE_V>();

        if (t.useQkL2norm == 1U) {
            Mul(tmp, q, q, len);
            Mul(tmp[512], k, k, len);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(norm, tmp, 64, n, 1, 1, 8);
            WholeReduceSum(norm[8], tmp[512], 64, n, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Adds(norm, norm, DECODE_QK_L2NORM_EPS, 16);
            PipeBarrier<PIPE_V>();
            Sqrt(norm, norm, 16);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID0);
        }
        if constexpr (RawGate) {
            Brcb(aBrcb, aUb, (NV + 7U) >> 3, {1, 8});
            if (t.safeGate == 0U) {
                SoftplusVecInline(g, tmp, len);
            }
            PipeBarrier<PIPE_V>();
            Mul(g, g, aBrcb[h0 * 8U], 64, n0, {1, 1, 0, 8, 8, 1});
            if (n1 > 0U) {
                Mul(g[n0 * 64U], g[n0 * 64U], aBrcb, 64, n1, {1, 1, 0, 8, 8, 1});
            }
            PipeBarrier<PIPE_V>();
            if (t.safeGate == 1U) {
                Mins(g, g, 80.0f, len);
                PipeBarrier<PIPE_V>();
                Exp(g, g, len);
                PipeBarrier<PIPE_V>();
                Adds(g, g, 1.0f, len);
                Duplicate(tmp, 1.0f, len);
                PipeBarrier<PIPE_V>();
                Div(g, tmp, g, len);
                PipeBarrier<PIPE_V>();
                Muls(g, g, t.lowerBound, len);
                PipeBarrier<PIPE_V>();
            }
        }
        Exp(g, g, len);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        if (t.useQkL2norm == 1U) {
            for (uint32_t i = 0U; i < n; ++i) {
                Muls(q[i * 64U], q[i * 64U], 1.0f / norm.GetValue(i), 64U);
                Muls(k[i * 64U], k[i * 64U], 1.0f / norm.GetValue(8U + i), 64U);
            }
            PipeBarrier<PIPE_V>();
        }
        if (t.scale != 1.0f) {
            Muls(q, q, t.scale, len);
        }
        PipeBarrier<PIPE_V>();

        const uint64_t outBaseA = slotA * t.stateOutStride0 + static_cast<uint64_t>(h0) * 4096ULL;
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        for (uint32_t i = 0U; i < n; ++i) {
            if (i == c0) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            ComputeHeadSingleD64(ub[i * 4096U], tmp, qb, kb, gb,
                                 q[i * 64U], k[i * 64U], g[i * 64U], v[i * 64U], out[i * 64U], betaUb.GetValue(i));
            if (i + 1U == n0) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(finalStateGm[outBaseA], ub[0], DataCopyParams{1, static_cast<uint16_t>(n0 * 512U), 0, 0});
            }
        }
        if (n1 > 0U) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopy(finalStateGm[slotB * t.stateOutStride0], ub[n0 * 4096U],
                     DataCopyParams{1, static_cast<uint16_t>(n1 * 512U), 0, 0});
        }

        auto o = tmp.template ReinterpretCast<outType>();
        constexpr auto mode = std::is_same<outType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
        Cast(o, out, mode, len);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopy(attnOutGm[baseElem], o, narrowParams);
    }

    __aicore__ inline void DecodeHeadD128(const LocalTensor<float> &ub, const LocalTensor<float> &h,
                                          uint32_t i, float betaVal)
    {
        auto tmp = ub[32768];
        auto qb = ub[46080];
        auto kb = ub[47104];
        auto gb = ub[48128];
        const uint32_t offset = i * 128U;
        Brcb(qb, ub[40960 + offset], 16, {1, 8});
        Brcb(kb, ub[41984 + offset], 16, {1, 8});
        Brcb(gb, ub[43008 + offset], 16, {1, 8});
        PipeBarrier<PIPE_V>();
        for (uint32_t vOff = 0U; vOff < 128U; vOff += 64U) {
            auto slice = h[vOff];
            auto delta = ub[44032 + offset + vOff];
            Mul(slice, slice, gb, 64, 128, {1, 1, 0, 16, 16, 1});
            PipeBarrier<PIPE_V>();
            DecodeColumnSum(tmp, slice, kb, tmp);
            PipeBarrier<PIPE_V>();
            Sub(delta, delta, tmp, 64);
            PipeBarrier<PIPE_V>();
            Muls(delta, delta, betaVal, 64);
            PipeBarrier<PIPE_V>();
            MulAddDst(slice, kb, delta, 64, 128, {1, 0, 1, 16, 1, 0});
            PipeBarrier<PIPE_V>();
            DecodeColumnSum(tmp, slice, qb, ub[45056 + offset + vOff]);
            PipeBarrier<PIPE_V>();
        }
    }

    // D == 128: 2-bank state pipelining (128 KiB) + Cycle-0 overlapped QKV/meta load!
    __aicore__ inline void RunD128(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate, GM_ADDR beta,
                                   GM_ADDR initState, GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices,
                                   GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR attnOut, GM_ADDR finalState,
                                   const RecurrentKdaTilingData &t, const LocalTensor<float> &ub,
                                   uint32_t taskBegin, uint32_t n)
    {
        auto meta = ub[0];
        auto tmp = ub[32768];
        auto narrow = tmp.template ReinterpretCast<inType>();
        auto q = ub[40960];
        auto k = ub[41984];
        auto g = ub[43008];
        auto v = ub[44032];
        auto betaUb = ub[45952];
        auto norm = ub[45968];
        auto aUb = ub[45984];

        GlobalTensor<inType> queryGm, keyGm, valueGm, betaGm;
        GlobalTensor<outType> attnOutGm;
        GlobalTensor<float> initStateGm, finalStateGm;
        queryGm.SetGlobalBuffer((__gm__ inType *)query, 0);
        keyGm.SetGlobalBuffer((__gm__ inType *)key, 0);
        valueGm.SetGlobalBuffer((__gm__ inType *)value, 0);
        betaGm.SetGlobalBuffer((__gm__ inType *)beta, 0);
        attnOutGm.SetGlobalBuffer((__gm__ outType *)attnOut, 0);
        initStateGm.SetGlobalBuffer((__gm__ float *)initState, 0);
        finalStateGm.SetGlobalBuffer((__gm__ float *)finalState, 0);

        const uint32_t NV = t.nv;
        const uint32_t h0 = taskBegin % NV;
        const uint32_t n0 = (h0 + n <= NV) ? n : (NV - h0);
        const uint32_t len = n * 128U;
        const uint64_t baseElem = static_cast<uint64_t>(taskBegin) * 128ULL;

        const DataCopyParams narrow128Params{1, static_cast<uint16_t>(n * 8U), 0, 0};
        LoadMeta(meta, cuSeqlens, ssmStateIndices, t);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

        DataCopy(narrow, queryGm[baseElem], narrow128Params);
        DataCopy(narrow[1024], keyGm[baseElem], narrow128Params);
        DataCopy(narrow[2048], valueGm[baseElem], narrow128Params);
        CopyInTypeVec(narrow[4096], betaGm, taskBegin, n);
        if constexpr (RawGate) {
            GlobalTensor<inType> gateRawGm;
            GlobalTensor<float> aLogGm, dtBiasGm;
            gateRawGm.SetGlobalBuffer((__gm__ inType *)gate, 0);
            aLogGm.SetGlobalBuffer((__gm__ float *)aLog, 0);
            dtBiasGm.SetGlobalBuffer((__gm__ float *)dtBias, 0);
            DataCopy(narrow[3072], gateRawGm[baseElem], narrow128Params);
            CopyVecIn(aUb, aLogGm, 0, NV);
            DataCopy(tmp[3072], dtBiasGm[h0 * 128U], DataCopyParams{1, static_cast<uint16_t>(n0 * 16U), 0, 0});
            if (n0 < n) {
                DataCopy(tmp[3072U + n0 * 128U], dtBiasGm[0], DataCopyParams{1, static_cast<uint16_t>((n - n0) * 16U), 0, 0});
            }
        } else {
            GlobalTensor<float> gateFloatGm;
            gateFloatGm.SetGlobalBuffer((__gm__ float *)gate, 0);
            DataCopy(g, gateFloatGm[baseElem], DataCopyParams{1, static_cast<uint16_t>(n * 16U), 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const uint32_t cuState = ValidateCu(meta, t);
        if (cuState != 1U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (cuState == 2U) {
                RunNonUniformFallback(query, key, value, gate, beta, initState, cuSeqlens, ssmStateIndices,
                                      aLog, dtBias, attnOut, finalState, t, ub, meta, taskBegin, taskBegin + n);
            }
            return;
        }
        if (!ValidateAllSingleSlots(meta, t)) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            return;
        }

        uint64_t taskSlots[8];
        uint32_t taskHeads[8];
        auto idxI32 = meta[1040].template ReinterpretCast<int32_t>();
        auto idxI64 = meta[1040].template ReinterpretCast<int64_t>();
        uint32_t curBatch = taskBegin / NV;
        uint32_t curHead = h0;
        for (uint32_t i = 0U; i < n; ++i) {
            const int64_t sl = (t.ssmStateIndicesDtype == 0U) ? static_cast<int64_t>(idxI32.GetValue(curBatch))
                                                              : idxI64.GetValue(curBatch);
            taskSlots[i] = static_cast<uint64_t>(sl);
            taskHeads[i] = curHead;
            ++curHead;
            if (curHead == NV) {
                curHead = 0U;
                ++curBatch;
            }
        }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);

        const DataCopyParams state128Params{1, 2048, 0, 0};
        const uint64_t src0 = taskSlots[0] * t.stateInStride0 + static_cast<uint64_t>(taskHeads[0]) * 16384ULL;
        DataCopy(ub[0], initStateGm[src0], state128Params);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(q, narrow, RoundMode::CAST_NONE, len);
        Cast(k, narrow[1024], RoundMode::CAST_NONE, len);
        Cast(v, narrow[2048], RoundMode::CAST_NONE, len);
        Cast(betaUb, narrow[4096], RoundMode::CAST_NONE, n);
        if constexpr (RawGate) {
            Cast(g, narrow[3072], RoundMode::CAST_NONE, len);
            Exp(aUb, aUb, NV);
            PipeBarrier<PIPE_V>();
            Add(g, g, tmp[3072], len);
        }
        PipeBarrier<PIPE_V>();

        if (t.useQkL2norm == 1U) {
            Mul(tmp, q, q, len);
            Mul(tmp[1024], k, k, len);
            PipeBarrier<PIPE_V>();
            Add(tmp, tmp, tmp[64], 64, n, {1, 1, 1, 16, 16, 16});
            Add(tmp[1024], tmp[1024], tmp[1088], 64, n, {1, 1, 1, 16, 16, 16});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(norm, tmp, 64, n, 1, 1, 16);
            WholeReduceSum(norm[8], tmp[1024], 64, n, 1, 1, 16);
            PipeBarrier<PIPE_V>();
            Adds(norm, norm, DECODE_QK_L2NORM_EPS, 16);
            PipeBarrier<PIPE_V>();
            Sqrt(norm, norm, 16);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (RawGate) {
            if (t.safeGate == 0U) {
                SoftplusVecInline(g, tmp, len);
            }
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        if (t.useQkL2norm == 1U) {
            for (uint32_t i = 0U; i < n; ++i) {
                Muls(q[i * 128U], q[i * 128U], 1.0f / norm.GetValue(i), 128U);
                Muls(k[i * 128U], k[i * 128U], 1.0f / norm.GetValue(8U + i), 128U);
            }
            PipeBarrier<PIPE_V>();
        }
        Muls(q, q, t.scale, len);
        if constexpr (RawGate) {
            for (uint32_t i = 0U; i < n; ++i) {
                Muls(g[i * 128U], g[i * 128U], -aUb.GetValue(taskHeads[i]), 128U);
            }
            PipeBarrier<PIPE_V>();
            if (t.safeGate == 1U) {
                Mins(g, g, 80.0f, len);
                PipeBarrier<PIPE_V>();
                Exp(g, g, len);
                PipeBarrier<PIPE_V>();
                Adds(g, g, 1.0f, len);
                Duplicate(tmp, 1.0f, len);
                PipeBarrier<PIPE_V>();
                Div(g, tmp, g, len);
                PipeBarrier<PIPE_V>();
                Muls(g, g, t.lowerBound, len);
                PipeBarrier<PIPE_V>();
            }
        }
        Exp(g, g, len);
        PipeBarrier<PIPE_V>();

        for (uint32_t i = 0U; i < n; ++i) {
            const uint32_t curBank = i & 1U;
            const event_t curEvt = static_cast<event_t>(1U + curBank);
            WaitFlag<HardEvent::MTE2_V>(curEvt);
            if (i + 1U < n) {
                const uint32_t nextBank = (i + 1U) & 1U;
                const event_t nextEvt = static_cast<event_t>(1U + nextBank);
                if (i + 1U >= 2U) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(nextBank));
                }
                const uint64_t nextSrc = taskSlots[i + 1U] * t.stateInStride0 +
                                         static_cast<uint64_t>(taskHeads[i + 1U]) * 16384ULL;
                DataCopy(ub[nextBank * 16384U], initStateGm[nextSrc], state128Params);
                SetFlag<HardEvent::MTE2_V>(nextEvt);
            }
            auto h = ub[curBank * 16384U];
            DecodeHeadD128(ub, h, i, betaUb.GetValue(i));
            SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(curBank));
            WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(curBank));
            const uint64_t dst = taskSlots[i] * t.stateOutStride0 +
                                 static_cast<uint64_t>(taskHeads[i]) * 16384ULL;
            DataCopy(finalStateGm[dst], h, state128Params);
            if (i + 2U < n) {
                SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(curBank));
            }
        }

        auto o = ub[32768].template ReinterpretCast<outType>();
        constexpr auto mode = std::is_same<outType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
        Cast(o, ub[45056], mode, len);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
        DataCopy(attnOutGm[baseElem], o, narrow128Params);
    }

    __aicore__ __attribute__((noinline)) void RunNonUniformFallback(
        GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate, GM_ADDR beta,
        GM_ADDR initState, GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices,
        GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR attnOut, GM_ADDR finalState,
        const RecurrentKdaTilingData &t, const LocalTensor<float> &ub,
        const LocalTensor<float> &metaBase, uint32_t taskBegin, uint32_t taskEnd)
    {
        const uint32_t B = t.b;
        const uint32_t NV = t.nv;
        const uint32_t stateCap = t.sBlockNum;
        const uint32_t stateOutCap = t.stateOutCapacity > 0U ? t.stateOutCapacity : stateCap;
        const uint32_t limitCap = stateCap < stateOutCap ? stateCap : stateOutCap;

        auto cuI32 = metaBase[0].template ReinterpretCast<int32_t>();
        auto cuI64 = metaBase[0].template ReinterpretCast<int64_t>();
        auto idxI32 = metaBase[1040].template ReinterpretCast<int32_t>();
        auto idxI64 = metaBase[1040].template ReinterpretCast<int64_t>();
        for (uint32_t bIdx = 0U; bIdx < B; ++bIdx) {
            const int64_t s0 = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(cuI32.GetValue(bIdx)) : cuI64.GetValue(bIdx);
            const int64_t s1 = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(cuI32.GetValue(bIdx + 1U)) : cuI64.GetValue(bIdx + 1U);
            for (int64_t tok = s0; tok < s1; ++tok) {
                if (t.ssmStateLen > 0U && static_cast<uint64_t>(tok) >= t.ssmStateLen) {
                    return;
                }
                const int64_t sl = (t.ssmStateIndicesDtype == 0U) ? static_cast<int64_t>(idxI32.GetValue(tok)) : idxI64.GetValue(tok);
                if (sl < 0 || sl >= static_cast<int64_t>(limitCap)) {
                    return;
                }
            }
        }
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);

        GlobalTensor<int32_t> cuGm32, idxGm32;
        GlobalTensor<int64_t> cuGm64, idxGm64;
        cuGm32.SetGlobalBuffer((__gm__ int32_t *)cuSeqlens, 0);
        cuGm64.SetGlobalBuffer((__gm__ int64_t *)cuSeqlens, 0);
        idxGm32.SetGlobalBuffer((__gm__ int32_t *)ssmStateIndices, 0);
        idxGm64.SetGlobalBuffer((__gm__ int64_t *)ssmStateIndices, 0);
        GlobalTensor<inType> queryGm, keyGm, valueGm, betaGm;
        GlobalTensor<outType> attnOutGm;
        GlobalTensor<float> initStateGm, finalStateGm;
        queryGm.SetGlobalBuffer((__gm__ inType *)query, 0);
        keyGm.SetGlobalBuffer((__gm__ inType *)key, 0);
        valueGm.SetGlobalBuffer((__gm__ inType *)value, 0);
        betaGm.SetGlobalBuffer((__gm__ inType *)beta, 0);
        attnOutGm.SetGlobalBuffer((__gm__ outType *)attnOut, 0);
        initStateGm.SetGlobalBuffer((__gm__ float *)initState, 0);
        finalStateGm.SetGlobalBuffer((__gm__ float *)finalState, 0);

        auto tmp = ub[32768];
        auto narrow = tmp.template ReinterpretCast<inType>();
        auto q = ub[40960];
        auto k = ub[41984];
        auto g = ub[43008];
        auto v = ub[44032];
        auto betaUb = ub[45952];
        auto norm = ub[45968];
        auto aUb = ub[45984];

        if constexpr (RawGate) {
            GlobalTensor<float> aLogGm;
            aLogGm.SetGlobalBuffer((__gm__ float *)aLog, 0);
            CopyVecIn(aUb, aLogGm, 0, NV);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Exp(aUb, aUb, NV);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }

        for (uint32_t tk = taskBegin; tk < taskEnd; ++tk) {
            const uint32_t bIdx = tk / NV;
            const uint32_t hIdx = tk % NV;
            const int64_t s0 = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(cuGm32.GetValue(bIdx)) : cuGm64.GetValue(bIdx);
            const int64_t s1 = (t.cuSeqlensDtype == 0U) ? static_cast<int64_t>(cuGm32.GetValue(bIdx + 1U)) : cuGm64.GetValue(bIdx + 1U);
            if (s0 >= s1) {
                continue;
            }
            const uint64_t initSl = static_cast<uint64_t>(
                (t.ssmStateIndicesDtype == 0U) ? static_cast<int64_t>(idxGm32.GetValue(s0)) : idxGm64.GetValue(s0));
            DataCopy(ub[0], initStateGm[initSl * t.stateInStride0 + static_cast<uint64_t>(hIdx) * (D * D)], D * D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

            for (int64_t tok = s0; tok < s1; ++tok) {
                const uint64_t hv = static_cast<uint64_t>(tok) * NV + hIdx;
                const uint64_t elem = hv * D;
                DataCopy(narrow, queryGm[elem], D);
                DataCopy(narrow[1024], keyGm[elem], D);
                DataCopy(narrow[2048], valueGm[elem], D);
                CopyInTypeVec(narrow[4096], betaGm, hv, 1U);
                if constexpr (RawGate) {
                    GlobalTensor<inType> gateRawGm;
                    GlobalTensor<float> dtBiasGm;
                    gateRawGm.SetGlobalBuffer((__gm__ inType *)gate, 0);
                    dtBiasGm.SetGlobalBuffer((__gm__ float *)dtBias, 0);
                    DataCopy(narrow[3072], gateRawGm[elem], D);
                    DataCopy(tmp[3072], dtBiasGm[hIdx * D], D);
                } else {
                    GlobalTensor<float> gateFloatGm;
                    gateFloatGm.SetGlobalBuffer((__gm__ float *)gate, 0);
                    DataCopy(g, gateFloatGm[elem], D);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(q, narrow, RoundMode::CAST_NONE, D);
                Cast(k, narrow[1024], RoundMode::CAST_NONE, D);
                Cast(v, narrow[2048], RoundMode::CAST_NONE, D);
                Cast(betaUb, narrow[4096], RoundMode::CAST_NONE, 1U);
                if constexpr (RawGate) {
                    Cast(g, narrow[3072], RoundMode::CAST_NONE, D);
                    PipeBarrier<PIPE_V>();
                    Add(g, g, tmp[3072], D);
                }
                PipeBarrier<PIPE_V>();
                if (t.useQkL2norm == 1U) {
                    Mul(tmp, q, q, D);
                    Mul(tmp[1024], k, k, D);
                    PipeBarrier<PIPE_V>();
                    if constexpr (D == 128U) {
                        Add(tmp, tmp, tmp[64], 64);
                        Add(tmp[1024], tmp[1024], tmp[1088], 64);
                        PipeBarrier<PIPE_V>();
                    }
                    WholeReduceSum(norm, tmp, 64, 1, 1, 1, D / 8);
                    WholeReduceSum(norm[8], tmp[1024], 64, 1, 1, 1, D / 8);
                    PipeBarrier<PIPE_V>();
                    Adds(norm, norm, DECODE_QK_L2NORM_EPS, 16);
                    PipeBarrier<PIPE_V>();
                    Sqrt(norm, norm, 16);
                    PipeBarrier<PIPE_V>();
                }
                if constexpr (RawGate) {
                    if (t.safeGate == 0U) {
                        SoftplusVecInline(g, tmp, D);
                    }
                }
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                if (t.useQkL2norm == 1U) {
                    Muls(q, q, 1.0f / norm.GetValue(0), D);
                    Muls(k, k, 1.0f / norm.GetValue(8), D);
                    PipeBarrier<PIPE_V>();
                }
                Muls(q, q, t.scale, D);
                if constexpr (RawGate) {
                    Muls(g, g, -aUb.GetValue(hIdx), D);
                    PipeBarrier<PIPE_V>();
                    if (t.safeGate == 1U) {
                        Mins(g, g, 80.0f, D);
                        PipeBarrier<PIPE_V>();
                        Exp(g, g, D);
                        PipeBarrier<PIPE_V>();
                        Adds(g, g, 1.0f, D);
                        Duplicate(tmp, 1.0f, D);
                        PipeBarrier<PIPE_V>();
                        Div(g, tmp, g, D);
                        PipeBarrier<PIPE_V>();
                        Muls(g, g, t.lowerBound, D);
                        PipeBarrier<PIPE_V>();
                    }
                }
                Exp(g, g, D);
                PipeBarrier<PIPE_V>();
                if constexpr (D == 64U) {
                    ComputeHeadSingleD64(ub[0], tmp, ub[46080], ub[47104], ub[48128],
                                         q, k, g, v, ub[45056], betaUb.GetValue(0));
                } else {
                    DecodeHeadD128(ub, ub[0], 0U, betaUb.GetValue(0));
                }
                auto o = ub[32768].template ReinterpretCast<outType>();
                constexpr auto mode = std::is_same<outType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
                Cast(o, ub[45056], mode, D);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                const uint64_t dstSl = static_cast<uint64_t>(
                    (t.ssmStateIndicesDtype == 0U) ? static_cast<int64_t>(idxGm32.GetValue(tok)) : idxGm64.GetValue(tok));
                DataCopy(finalStateGm[dstSl * t.stateOutStride0 + static_cast<uint64_t>(hIdx) * (D * D)], ub[0], D * D);
                DataCopy(attnOutGm[elem], o, D);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
};

} // namespace RecurrentKdaArch22

#endif // __RECURRENT_KDA_ARCH22_DECODE_ENGINE_INC_
