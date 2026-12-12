#pragma once
#include "kernel_operator.h"
#include "pd_convolution.h"
#include "../glm_kda_pd_verify_tiling_data.h"

namespace glm_pd {
using namespace AscendC;
class WindowVector {
public:
    __aicore__ inline void Init(GM_ADDR qkvPtr, GM_ADDR rawPtr, GM_ADDR gatePtr, GM_ADDR betaPtr, GM_ADDR aPtr,
                                GM_ADDR biasPtr, GM_ADDR gammaPtr, GM_ADDR startsPtr, GM_ADDR pagesPtr, GM_ADDR corrPtr,
                                GM_ADDR kgPtr, GM_ADDR dcPtr, GM_ADDR nkPtr, GM_ADDR yPtr, GM_ADDR workspace,
                                GlmKdaPdVerifyTiling config, GM_ADDR tapsPtr, GM_ADDR historyPtr, GM_ADDR acceptedPtr)
    {
        d = config;
        ws = workspace;
        conv.Init(pipe, tapsPtr, historyPtr, acceptedPtr, config);
        qkv.SetGlobalBuffer((__gm__ bfloat16_t *)qkvPtr);
        raw.SetGlobalBuffer((__gm__ bfloat16_t *)rawPtr);
        gate.SetGlobalBuffer((__gm__ bfloat16_t *)gatePtr);
        rawBeta.SetGlobalBuffer((__gm__ bfloat16_t *)betaPtr);
        a.SetGlobalBuffer((__gm__ float *)aPtr);
        bias.SetGlobalBuffer((__gm__ float *)biasPtr);
        gamma.SetGlobalBuffer((__gm__ float *)gammaPtr);
        starts.SetGlobalBuffer((__gm__ int32_t *)startsPtr);
        pages.SetGlobalBuffer((__gm__ int32_t *)pagesPtr);
        corr.SetGlobalBuffer((__gm__ float *)corrPtr);
        kg.SetGlobalBuffer((__gm__ bfloat16_t *)kgPtr);
        cacheD.SetGlobalBuffer((__gm__ bfloat16_t *)dcPtr);
        cacheK.SetGlobalBuffer((__gm__ bfloat16_t *)nkPtr);
        y.SetGlobalBuffer((__gm__ bfloat16_t *)yPtr);
        pipe.InitBuffer(memory, (180 * Width + d.localCoeffSlots * Window * CoeffWidth) * sizeof(float));
        history = memory.Get<float>(); // K[j] multiplied by subsequent token decays
        coeffRing = history[180 * Width];
        tmp = history[Window * Width]; // matrix reduction scratch
        us = tmp[Window * Width];      // accepted corrections within this window
        data = us[Window * Width];     // up to four high/low projected FP32 rows
        q = data[4 * Width];
        k = q[Width];
        decay = k[Width];
        prefix = decay[Width];
        weighted = prefix[Width];
        scales = weighted[2 * Width];
        constant = scales[Width];
        ones = constant[Width];
        coeff = ones[2 * Width];
        norm = coeff[Window * CoeffWidth];
        bf = norm[Width].template ReinterpretCast<bfloat16_t>();
        allQ = history[64 * Width];
        allK = allQ[Window * Width];
        allD = allK[Window * Width];
        allProduct = allD[(Window + 1) * Width];
        allOnes = allProduct[4 * Window * Width];
        packed = allOnes[(Window + 1) * Width].template ReinterpretCast<bfloat16_t>();
        Duplicate(allOnes, 1.f, (Window + 1) * Width);
    }

    __aicore__ inline void Process()
    {
        const uint32_t tasks = d.batch * d.heads, groups = (tasks - 1) / d.groupTasks + 1;
        for (uint32_t round = 0; round < groups + 2; ++round) {
            if (round < groups) {
                uint32_t begin = round * d.groupTasks;
                Prepare(begin, begin + (d.groupTasks < tasks - begin ? d.groupTasks : tasks - begin));
            }
            if (round >= 2) {
                uint32_t begin = (round - 2) * d.groupTasks;
                Finish(begin, begin + (d.groupTasks < tasks - begin ? d.groupTasks : tasks - begin));
            }
            if (round <= groups) {
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SyncAll<false>();
            }
        }
    }

private:
    __aicore__ inline void Prepare(uint32_t beginTask, uint32_t endTask)
    {
        const uint32_t workers = GetBlockNum() * GetTaskRation();
        for (uint32_t task = beginTask + GetBlockIdx(); task < endTask; task += workers) {
            const uint32_t req = task / d.heads, head = task % d.heads;
            const int32_t first = starts.GetValue(req), len = starts.GetValue(req + 1) - first,
                          page = pages.GetValue(req);
            if (first < 0 || len <= 0 || uint32_t(first + len) > d.tokens || len > Window || page <= 0 ||
                uint32_t(page) >= d.slots)
                continue;
            auto base = ws + uint64_t(task % d.windowSlots) * d.windowStride;
            GlobalTensor<bfloat16_t> basis;
            basis.SetGlobalBuffer((__gm__ bfloat16_t *)base);
            coeff = coeffRing[((task / workers) % d.localCoeffSlots) * Window * CoeffWidth];
            const uint32_t count = len * Width, pitch = d.heads * Width;
            const uint64_t offset = (uint64_t(first) * d.heads + head) * Width;
            auto pQ = packed, pK = pQ[Window * Width], pD = pK[Window * Width];
            auto probes = pD[Window * Width];
            auto low = probes[2 * Window * Width];
            auto residualRows = allProduct[2 * Window * Width];
            const DataCopyParams interleave{uint16_t(2 * len), uint16_t(Width / 16), 0, uint16_t(Width / 16)};
            // Transfer one complete window before normalization and record writeback.
            conv.Process(pQ, qkv, req, page, head, 0, first, len);
            conv.Process(pK, qkv, req, page, head, 1, first, len);
            LoadRows(pD, raw[offset], len, pitch);
            DataCopy(constant, bias[head * Width], Width);
            Duplicate(scales, a.GetValue(head), 8);
            Exp(scales, scales, 8);
            PipeBarrier<PIPE_ALL>();
            const float alpha = scales.GetValue(0);
            const uint64_t rec = uint64_t(task) * Window * Width;
            StoreRows(kg[2 * rec], pK, len, 2 * Width);
            Cast(allQ, pQ, RoundMode::CAST_NONE, count);
            Cast(allK, pK, RoundMode::CAST_NONE, count);
            Cast(allD, pD, RoundMode::CAST_NONE, count);
            if (len == Window) {
                // The six Q rows immediately precede the six K rows in UB.
                NormalizeRows<true>(allQ, 2 * Window, 1.f, 0.f, 1.f);
            } else {
                NormalizeRows(allQ, len, 1.f, 0.f, 0.08838834764831845f);
                NormalizeRows(allK, len, 1.f, 0.f, 1.f);
            }
            const BinaryRepeatParams broadcast(1, 1, 1, 16, 16, 0);
            for (int part = 0; part < Width; part += 64)
                Add(allD[part], allD[part], constant[part], 64, len, broadcast);
            Muls(allD, allD, -alpha, count);
            Exp(allD, allD, count);
            Adds(allD, allD, 1.f, count);
            Div(allD, allOnes, allD, count);
            Muls(allD, allD, d.lower, count);
            Exp(allD, allD, count);
            Cast(pQ, allK, RoundMode::CAST_RINT, count);
            Cast(pD, allD, RoundMode::CAST_RINT, count);
            // All histories start at K_j. Row t stays untouched until it enters the triangle.
            Adds(history, allK, 0.f, count);
            for (int32_t t = 0; t < len; ++t) {
                auto decayRow = allD[t * Width];
                if (t > 0) {
                    Mul(history, history, decayRow, 64, t, broadcast);
                    Mul(history[64], history[64], decayRow[64], 64, t, broadcast);
                    // Each decay has already been recorded and applied to history. Its
                    // storage now holds the cumulative product through this token.
                    Mul(decayRow, allD[(t - 1) * Width], decayRow, Width);
                    Coefficients(coeff[t * CoeffWidth], allK[t * Width], t);
                }
                Coefficients(coeff[t * CoeffWidth + 8], allQ[t * Width], t + 1);
            }
            const BinaryRepeatParams probeRows(1, 1, 1, 32, 16, 16);
            for (uint32_t half = 0; half < Width; half += 64) {
                Mul(allProduct[half], allK[half], allD[half], 64, len, probeRows);
                Mul(allProduct[Width + half], allQ[half], allD[half], 64, len, probeRows);
            }
            // Convert all K/Q rows together. Even and odd GM rows are the BF16
            // high part and the rounded residual of the same FP32 probe.
            Cast(probes, allProduct, RoundMode::CAST_RINT, 2 * count);
            Cast(residualRows, probes, RoundMode::CAST_NONE, 2 * count);
            Sub(residualRows, allProduct, residualRows, 2 * count);
            Cast(low, residualRows, RoundMode::CAST_RINT, 2 * count);
            PipeBarrier<PIPE_ALL>();
            DataCopy(basis, probes, interleave);
            DataCopy(basis[Width], low, interleave);
            DataCopy(cacheK[rec], pQ, count);
            DataCopy(cacheD[rec], pD, count);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Finish(uint32_t beginTask, uint32_t endTask)
    {
        const uint32_t workers = GetBlockNum() * GetTaskRation(), valid = starts.GetValue(d.batch);
        if (beginTask == 0 && valid < d.tokens) {
            constexpr uint32_t tile = 4096;
            auto zeros = allProduct.template ReinterpretCast<uint16_t>();
            Duplicate(zeros, uint16_t(0), tile);
            PipeBarrier<PIPE_ALL>();
            for (uint64_t i = uint64_t(GetBlockIdx()) * tile; i < uint64_t(d.tokens - valid) * d.heads * Width;
                 i += uint64_t(workers) * tile)
                DataCopy(y[uint64_t(valid) * d.heads * Width + i], zeros.template ReinterpretCast<bfloat16_t>(), tile);
            PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t task = beginTask + GetBlockIdx(); task < endTask; task += workers) {
            const uint32_t req = task / d.heads, head = task % d.heads;
            const int32_t first = starts.GetValue(req), len = starts.GetValue(req + 1) - first,
                          page = pages.GetValue(req);
            if (first < 0 || len <= 0 || uint32_t(first + len) > d.tokens)
                continue;
            if (len > Window) {
                continue;
            }
            if (page <= 0 || uint32_t(page) >= d.slots) {
                Duplicate(bf.template ReinterpretCast<uint16_t>(), uint16_t(0), Width);
                PipeBarrier<PIPE_ALL>();
                for (int32_t t = 0; t < len; ++t)
                    DataCopy(y[(uint64_t(first + t) * d.heads + head) * Width], bf, Width);
                PipeBarrier<PIPE_ALL>();
                continue;
            }
            auto base = ws + uint64_t(task % d.windowSlots) * d.windowStride;
            GlobalTensor<float> product;
            product.SetGlobalBuffer((__gm__ float *)(base + BasisBytes));
            coeff = coeffRing[((task / workers) % d.localCoeffSlots) * Window * CoeffWidth];
            const uint32_t count = len * Width, pitch = d.heads * Width;
            const uint64_t offset = (uint64_t(first) * d.heads + head) * Width;
            const uint64_t betaStride = d.heads;
            auto pV = packed, pGate = pV[Window * Width], pBeta = pGate[Window * Width];
            DataCopy(allProduct, product, 4 * count);
            DataCopy(constant, gamma, Width);
            conv.Process(pV, qkv, req, page, head, 2, first, len);
            LoadRows(pGate, gate[offset], len, pitch);
            const uint64_t betaStart = uint64_t(first) * betaStride + head;
            {
                DataCopy(pBeta, rawBeta[betaStart & ~uint64_t(15)],
                         DataCopyParams{uint16_t(len), 1, uint16_t(betaStride / 16 - 1), 0});
            }
            PipeBarrier<PIPE_ALL>();
            Cast(allK, pV, RoundMode::CAST_NONE, count);
            Cast(allD, pGate, RoundMode::CAST_NONE, count);
            // Compact gate and beta together so they share one sigmoid.
            Cast(allD[count], pBeta, RoundMode::CAST_NONE, len * 16);
            const uint32_t gateCount = count + len * 16;
            Muls(allD, allD, -1.f, gateCount);
            Exp(allD, allD, gateCount);
            Adds(allD, allD, 1.f, gateCount);
            Div(allD, allOnes, allD, gateCount);
            // Each 8-lane block broadcasts one coefficient over both halves of a head.
            // The vector pipeline can consume the full triangular system without scalar UB reads.
            auto expandedCoeff = history, expandedBeta = tmp;
            Brcb(expandedCoeff, coeff, 2 * len, {1, 8});
            Brcb(expandedBeta, allD[count], 2 * len, {1, 8});
            const BinaryRepeatParams factor(1, 1, 0, 8, 8, 0);
            // Fold high and low products once across the full window. Keeping each K
            // prediction in its original GM-product row avoids an extra UB buffer.
            const BinaryRepeatParams foldK(1, 1, 1, 64, 64, 64), foldQ(1, 1, 1, 16, 64, 64);
            const BinaryRepeatParams updateK(1, 1, 0, 64, 0, 16), updateQ(1, 1, 0, 16, 0, 16);
            for (uint32_t half = 0; half < Width; half += 64) {
                Add(allProduct[half], allProduct[half], allProduct[Width + half], 64, len, foldK);
                Add(allQ[half], allProduct[2 * Width + half], allProduct[3 * Width + half], 64, len, foldQ);
            }
            // Forward substitution, in the same ascending correction order for each
            // destination row. Broadcast this correction onto every dependent row.
            for (int32_t j = 0; j < len; ++j) {
                auto uRow = us[j * Width];
                const uint64_t boff = betaStart + uint64_t(j) * betaStride;
                Sub(uRow, allK[j * Width], allProduct[4 * j * Width], Width);
                Mul(uRow, uRow, expandedBeta[8 * (16 * j + (boff & 15))], 64, 2, factor);
                for (uint32_t half = 0; half < Width; half += 64) {
                    MulAddDst(allQ[j * Width + half], uRow[half], expandedCoeff[8 * (j * CoeffWidth + 8 + j)], 64,
                              len - j, updateQ);
                    if (j + 1 < len) {
                        MulAddDst(allProduct[(j + 1) * 4 * Width + half], uRow[half],
                                  expandedCoeff[8 * ((j + 1) * CoeffWidth + j)], 64, len - j - 1, updateK);
                    }
                }
            }
            Cast(pV, allQ, RoundMode::CAST_RINT, count);
            Cast(allQ, pV, RoundMode::CAST_NONE, count);
            NormalizeRows(allQ, len, 1.f / Width, d.eps, 1.f);
            const BinaryRepeatParams broadcast(1, 1, 1, 16, 16, 0);
            for (int part = 0; part < Width; part += 64)
                Mul(allQ[part], allQ[part], constant[part], 64, len, broadcast);
            Mul(allQ, allQ, allD, count);
            Cast(pV, allQ, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_ALL>();
            StoreRows(y[offset], pV, len, pitch);
            DataCopy(corr[uint64_t(task) * Window * Width], us, count);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    __aicore__ inline void Coefficients(LocalTensor<float> dst, LocalTensor<float> x, int32_t rows)
    {
        const BinaryRepeatParams params(1, 1, 1, 8, 16, 0);
        Mul(tmp, history, x, 64, rows, params);
        MulAddDst(tmp, history[64], x[64], 64, rows, params);
        WholeReduceSum(dst, tmp, 64, rows, 1, 1, 8);
    }
    template <bool QueryAndKey = false>
    __aicore__ inline void NormalizeRows(LocalTensor<float> rows, int32_t len, float mean, float eps, float scale)
    {
        Mul(tmp, rows, rows, len * Width);
        Add(tmp, tmp, tmp[64], 64, len, BinaryRepeatParams(1, 1, 1, 16, 16, 16));
        WholeReduceSum(scales, tmp, 64, len, 1, 1, 16);
        Muls(scales, scales, mean, len);
        Adds(scales, scales, eps, len);
        Sqrt(scales, scales, len);
        auto mask = norm.template ReinterpretCast<uint8_t>();
        Compares(mask, scales, 0.f, CMPMODE::GT, 64);
        Select(tmp, mask, scales, 1.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
        constexpr uint32_t groups = QueryAndKey ? 2 : 1;
        Duplicate(weighted, scale, 8 * groups);
        if constexpr (QueryAndKey)
            Duplicate(weighted, 0.08838834764831845f, Window);
        Div(scales, weighted, tmp, 8 * groups);
        Brcb(tmp, scales, groups, {1, 8});
        const BinaryRepeatParams byRow(1, 1, 0, 16, 16, 1);
        Mul(rows, rows, tmp, 64, len, byRow);
        Mul(rows[64], rows[64], tmp, 64, len, byRow);
    }
    __aicore__ inline void LoadRows(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src, uint16_t len,
                                    uint64_t pitch)
    {
        const uint64_t skip = (pitch - Width) / 16;
        if (skip <= 65535) {
            DataCopy(dst, src, DataCopyParams{len, uint16_t(Width / 16), uint16_t(skip), 0});
        } else {
            for (uint16_t t = 0; t < len; ++t)
                DataCopy(dst[t * Width], src[t * pitch], Width);
        }
    }
    __aicore__ inline void StoreRows(GlobalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src, uint16_t len,
                                     uint64_t pitch)
    {
        const uint64_t skip = (pitch - Width) / 16;
        if (skip <= 65535) {
            DataCopy(dst, src, DataCopyParams{len, uint16_t(Width / 16), 0, uint16_t(skip)});
        } else {
            for (uint16_t t = 0; t < len; ++t)
                DataCopy(dst[t * pitch], src[t * Width], Width);
        }
    }
    GlmKdaPdVerifyTiling d;
    GM_ADDR ws;
    PdConvolution conv;
    TPipe pipe;
    TBuf<TPosition::VECCALC> memory;
    LocalTensor<float> history, tmp, us, data, q, k, decay, prefix, weighted, scales, constant, ones, coeff, norm;
    LocalTensor<float> allQ, allK, allD, allProduct, allOnes, coeffRing;
    LocalTensor<bfloat16_t> bf, packed;
    GlobalTensor<bfloat16_t> qkv, raw, gate, rawBeta, kg, cacheD, cacheK, y;
    GlobalTensor<float> a, bias, gamma, corr;
    GlobalTensor<int32_t> starts, pages;
};
} // namespace glm_pd
