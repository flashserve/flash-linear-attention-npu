/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Native Ascend960DT (arch92, MIX_AIC_1_1) FP32 register-resident MicroAPI vector math.
 * Single AIV processes full 64-row chunks and full 128x128 state panels.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_ARCH92_VECTOR_H
#define CHUNK_GATED_DELTA_RULE_FWD_ARCH92_VECTOR_H

#include "chunk_gated_delta_rule_fwd_arch92_common.h"

namespace ChunkGatedDeltaRuleFwdArch92 {
using namespace AscendC::MicroAPI;

constexpr CastTrait kChunk64CastB16F32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait kChunk64CastB16F32Hi = {
    RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait kChunk64CastF32B16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait kChunk64CastF32B16Hi = {
    RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <typename T>
__aicore__ inline void CopyGmToUb(LocalTensor<T> dst, GlobalTensor<T> src,
                                  int64_t offset, uint32_t count)
{
    if (count == 0) {
        return;
    }
    const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
    if (bytes >= 32 && (bytes & 31U) == 0 &&
        ((static_cast<uint64_t>(offset) * sizeof(T)) & 31U) == 0) {
        DataCopy(dst, src[offset], count);
        return;
    }
    const uint32_t padBytes = (32U - (bytes & 31U)) & 31U;
    DataCopyParams params{1, static_cast<uint16_t>(bytes), 0, 0};
    DataCopyPadParams pad{padBytes != 0, 0,
                          static_cast<uint8_t>(padBytes / sizeof(T)), 0};
    DataCopyPad(dst, src[offset], params, pad);
}

template <typename T>
__aicore__ inline void CopyUbToGm(GlobalTensor<T> dst, int64_t offset,
                                  LocalTensor<T> src, uint32_t count)
{
    if (count == 0) {
        return;
    }
    const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
    if (bytes >= 32 && (bytes & 31U) == 0 &&
        ((static_cast<uint64_t>(offset) * sizeof(T)) & 31U) == 0) {
        DataCopy(dst[offset], src, count);
        return;
    }
    DataCopyExtParams params{};
    params.blockCount = 1;
    params.blockLen = bytes;
    params.srcStride = 0;
    params.dstStride = 0;
    params.rsv = 0;
    DataCopyPad(dst[offset], src, params);
}

__aicore__ inline void CopyNzToL1(LocalTensor<bfloat16_t> l1,
                                  LocalTensor<bfloat16_t> nz,
                                  uint32_t rows, uint32_t cols,
                                  uint32_t totalRows, uint32_t rowOffset)
{
    if (rows == totalRows && rowOffset == 0) {
        DataCopy(l1, nz, rows * cols);
        return;
    }
    const uint16_t panels = static_cast<uint16_t>(cols / 16);
    const uint16_t burst = static_cast<uint16_t>(rows * 16 * sizeof(bfloat16_t) / 32);
    const uint16_t gap = static_cast<uint16_t>(
        (totalRows - rows) * 16 * sizeof(bfloat16_t) / 32);
    DataCopy(l1[rowOffset * 16], nz, DataCopyParams(panels, burst, 0, gap));
}

__aicore__ inline void StoreBf16Nz64(__ubuf__ bfloat16_t *nz, uint32_t row,
                                     RegTensor<float> &src, MaskReg all, MaskReg m64,
                                     uint32_t totalRows)
{
    RegTensor<bfloat16_t> packed, values, unused;
    Cast<bfloat16_t, float, kChunk64CastF32B16>(packed, src, all);
    DeInterleave(values, unused, packed, packed);
    StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
        nz + row * 16, values, totalRows, m64);
}

__aicore__ inline void InitInverseEye(LocalTensor<float> &eye)
{
    __ubuf__ float *dst = reinterpret_cast<__ubuf__ float *>(eye.GetPhyAddr());
    constexpr uint16_t rows = kChunk;
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<int32_t> lane;
        RegTensor<float> zero, one, values;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(lane, 0);
        Duplicate(zero, 0.0f, all);
        Duplicate(one, 1.0f, all);
        for (uint16_t row = 0; row < rows; ++row) {
            MaskReg diagonal;
            CompareScalar<int32_t, CMPMODE::EQ>(diagonal, lane, static_cast<int32_t>(row), all);
            Select(values, one, zero, diagonal);
            StoreAlign(dst + row * 64, values, all);
        }
    }
}

__aicore__ inline void GenerateScanIndices(LocalTensor<uint32_t> &shift)
{
    __ubuf__ uint32_t *dst = reinterpret_cast<__ubuf__ uint32_t *>(shift.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<uint32_t, MaskPattern::ALL>();
        RegTensor<int32_t> index, source, zero, distance;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(index, 0);
        Duplicate(zero, 0, all);
        for (uint16_t stage = 0; stage < 6; ++stage) {
            const int32_t d = 1 << stage;
            Duplicate(distance, d, all);
            Sub(source, index, distance, all);
            MaskReg valid;
            CompareScalar<int32_t, CMPMODE::GE>(valid, index, d, all);
            Select(source, source, zero, valid);
            StoreAlign(dst + static_cast<uint32_t>(stage) * 64,
                       (RegTensor<uint32_t> &)source, all);
        }
    }
}

__aicore__ inline void ExpandGateBf16(LocalTensor<float> &g, LocalTensor<float> &beta)
{
    __ubuf__ float *gAddr = reinterpret_cast<__ubuf__ float *>(g.GetPhyAddr());
    __ubuf__ float *bAddr = reinterpret_cast<__ubuf__ float *>(beta.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<bfloat16_t> gRaw, bRaw;
        RegTensor<float> x, y;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(gRaw, reinterpret_cast<__ubuf__ bfloat16_t *>(gAddr));
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(bRaw, reinterpret_cast<__ubuf__ bfloat16_t *>(bAddr));
        Cast<float, bfloat16_t, kChunk64CastB16F32>(x, gRaw, all);
        Cast<float, bfloat16_t, kChunk64CastB16F32>(y, bRaw, all);
        StoreAlign(gAddr, x, all);
        StoreAlign(bAddr, y, all);
    }
}

template <bool ForInverse = false>
__aicore__ inline void PrepareGateBetaVF(LocalTensor<float> &g,
                                         LocalTensor<float> &beta,
                                         float aLog, float dtBias,
                                         bool softplus, bool betaSigmoid, float betaScale)
{
    __ubuf__ float *gAddr = reinterpret_cast<__ubuf__ float *>(g.GetPhyAddr());
    __ubuf__ float *bAddr = reinterpret_cast<__ubuf__ float *>(beta.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> x, ax, e, one, out;
        if (softplus) {
            LoadAlign(x, gAddr);
            Adds(x, x, dtBias, all);
            Abs(ax, x, all);
            Muls(ax, ax, -1.0f, all);
            Exp(e, ax, all);
            Adds(e, e, 1.0f, all);
            Ln(out, e, all);
            Duplicate(one, 0.0f, all);
            Max(ax, x, one, all);
            Add(out, out, ax, all);
            Duplicate(one, aLog, all);
            Exp(one, one, all);
            Muls(one, one, -1.0f, all);
            Mul(out, out, one, all);
            StoreAlign(gAddr, out, all);
        }
        if (betaSigmoid) {
            LoadAlign(x, bAddr);
            Muls(x, x, -1.0f, all);
            Exp(e, x, all);
            Duplicate(one, 1.0f, all);
            Add(e, e, one, all);
            Div(out, one, e, all);
            Muls(out, out, betaScale, all);
            StoreAlign(bAddr, out, all);
        }
        if constexpr (ForInverse) {
            if (!betaSigmoid) {
                LoadAlign(out, bAddr);
            }
            Muls(out, out, -1.0f, all);
            StoreAlign(bAddr + 192, out, all);
        }
    }
}

__aicore__ inline void CumsumEnergyVF(LocalTensor<float> &g,
                                      LocalTensor<float> &energy,
                                      LocalTensor<float> &energyRecip,
                                      LocalTensor<uint32_t> &shift)
{
    __ubuf__ float *gAddr = reinterpret_cast<__ubuf__ float *>(g.GetPhyAddr());
    __ubuf__ float *eAddr = reinterpret_cast<__ubuf__ float *>(energy.GetPhyAddr());
    __ubuf__ float *rAddr = reinterpret_cast<__ubuf__ float *>(energyRecip.GetPhyAddr());
    __ubuf__ uint32_t *sAddr = reinterpret_cast<__ubuf__ uint32_t *>(shift.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> value, gathered;
        RegTensor<uint32_t> index;
        LoadAlign(value, gAddr);
        for (uint16_t stage = 0; stage < 6; ++stage) {
            LoadAlign(index, sAddr + static_cast<uint32_t>(stage) * 64);
            Gather(gathered, value, index);
            uint32_t lowerCount = 1U << stage;
            MaskReg lower = UpdateMask<float>(lowerCount);
            MaskReg active;
            Xor(active, all, lower, all);
            Add<float, MaskMergeMode::MERGING>(value, value, gathered, active);
        }
        StoreAlign(gAddr, value, all);
        Exp(value, value, all);
        StoreAlign(eAddr, value, all);
        RegTensor<float> one, reciprocal;
        Duplicate(one, 1.0f, all);
        Div(reciprocal, one, value, all);
        StoreAlign(rAddr, reciprocal, all);
    }
}

__aicore__ inline void IssueGateRange(LocalTensor<float> &g, LocalTensor<float> &scratch,
                                      uint32_t rows)
{
    __ubuf__ float *gAddr = reinterpret_cast<__ubuf__ float *>(g.GetPhyAddr());
    __ubuf__ float *scratchAddr = reinterpret_cast<__ubuf__ float *>(scratch.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg mask = UpdateMask<float>(rows);
        MaskReg scalar = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> values, lo, hi;
        LoadAlign(values, gAddr);
        Reduce<Reg::ReduceType::MIN>(lo, values, mask);
        Reduce<Reg::ReduceType::MAX>(hi, values, mask);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scratchAddr, lo, scalar);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scratchAddr + 1, hi, scalar);
    }
    SetFlag<HardEvent::V_S>(0);
}

__aicore__ inline bool FinishGateRange(LocalTensor<float> &scratch)
{
    WaitFlag<HardEvent::V_S>(0);
    const float lo = scratch.GetValue(0);
    const float hi = scratch.GetValue(1);
    return lo >= -kExpSafeLimit && hi <= kExpSafeLimit &&
           hi - lo <= kExpSafeLimit;
}

__aicore__ inline bool GateRatioSafe(LocalTensor<float> &g, LocalTensor<float> &scratch, uint32_t rows)
{
    IssueGateRange(g, scratch, rows);
    return FinishGateRange(scratch);
}

__aicore__ inline void StoreNzEvenOdd(__ubuf__ bfloat16_t *nz, uint32_t row,
                                      RegTensor<float> &even, RegTensor<float> &odd,
                                      MaskReg &m16, MaskReg &m128, uint32_t totalRows)
{
    RegTensor<bfloat16_t> lo, hi;
    Cast<bfloat16_t, float, kChunk64CastF32B16>(lo, even, m16);
    Cast<bfloat16_t, float, kChunk64CastF32B16Hi>(hi, odd, m16);
    Or((RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)hi, m16);
    StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(nz + row * 16, lo, totalRows, m128);
}

__aicore__ inline void NormalizeRowsNzVF(LocalTensor<bfloat16_t> &input,
                                         LocalTensor<bfloat16_t> &nzOutput,
                                         LocalTensor<float> &rstd, bool normalize)
{
    __ubuf__ bfloat16_t *src = reinterpret_cast<__ubuf__ bfloat16_t *>(input.GetPhyAddr());
    __ubuf__ bfloat16_t *nz = reinterpret_cast<__ubuf__ bfloat16_t *>(nzOutput.GetPhyAddr());
    if (!normalize) {
        __VEC_SCOPE__
        {
            MaskReg mask = CreateMask<bfloat16_t, MaskPattern::ALL>();
            RegTensor<bfloat16_t> raw;
            for (uint16_t row = 0; row < kChunk; ++row) {
                LoadAlign(raw, src + static_cast<uint32_t>(row) * 128);
                StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(nz + row * 16, raw, kChunk, mask);
            }
        }
        return;
    }
    __ubuf__ float *norm = reinterpret_cast<__ubuf__ float *>(rstd.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg scalar = CreateMask<float, MaskPattern::VL1>();
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg m128 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> even, odd, sum0, sum1, one, scale;
        RegTensor<bfloat16_t> raw;
        Duplicate(one, 1.0f, all);
        RegTensor<float> evenNext, oddNext, sum0Next, sum1Next, scaleNext;
        RegTensor<bfloat16_t> rawNext;
        for (uint16_t row = 0; row < kChunk; row += 2) {
            LoadAlign(raw, src + static_cast<uint32_t>(row) * 128);
            LoadAlign(rawNext, src + static_cast<uint32_t>(row + 1) * 128);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(even, raw, m16);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(evenNext, rawNext, m16);
            Cast<float, bfloat16_t, kChunk64CastB16F32Hi>(odd, raw, m16);
            Cast<float, bfloat16_t, kChunk64CastB16F32Hi>(oddNext, rawNext, m16);
            Mul(sum0, even, even, all);
            Mul(sum0Next, evenNext, evenNext, all);
            Mul(sum1, odd, odd, all);
            Mul(sum1Next, oddNext, oddNext, all);
            Add(sum0, sum0, sum1, all);
            Add(sum0Next, sum0Next, sum1Next, all);
            Reduce<Reg::ReduceType::SUM>(sum0, sum0, all);
            Reduce<Reg::ReduceType::SUM>(sum0Next, sum0Next, all);
            Adds(sum0, sum0, kL2NormEps, scalar);
            Adds(sum0Next, sum0Next, kL2NormEps, scalar);
            Sqrt(sum0, sum0, scalar);
            Sqrt(sum0Next, sum0Next, scalar);
            Div(sum0, one, sum0, scalar);
            Div(sum0Next, one, sum0Next, scalar);
            Duplicate(scale, sum0, all);
            Duplicate(scaleNext, sum0Next, all);
            Mul(even, even, scale, all);
            Mul(evenNext, evenNext, scaleNext, all);
            Mul(odd, odd, scale, all);
            Mul(oddNext, oddNext, scaleNext, all);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(norm + row, sum0, scalar);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(norm + (row + 1), sum0Next, scalar);
            StoreNzEvenOdd(nz, row, even, odd, m16, m128, kChunk);
            StoreNzEvenOdd(nz, (row + 1), evenNext, oddNext, m16, m128, kChunk);
        }
    }
}

// Full 64-row V * beta -> NZ for single AIV (2x row-unrolled).
__aicore__ inline void ScaleVbNzVF(LocalTensor<bfloat16_t> &v,
                                   LocalTensor<bfloat16_t> &out,
                                   LocalTensor<float> &beta)
{
    __ubuf__ bfloat16_t *src = reinterpret_cast<__ubuf__ bfloat16_t *>(v.GetPhyAddr());
    __ubuf__ bfloat16_t *nz = reinterpret_cast<__ubuf__ bfloat16_t *>(out.GetPhyAddr());
    __ubuf__ float *b = reinterpret_cast<__ubuf__ float *>(beta.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg m128 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> even0, odd0, scale0, even1, odd1, scale1;
        RegTensor<bfloat16_t> raw0, raw1;
        for (uint16_t row = 0; row < kChunk; row += 2) {
            LoadAlign(raw0, src + static_cast<uint32_t>(row) * 128);
            LoadAlign(raw1, src + static_cast<uint32_t>(row + 1) * 128);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(even0, raw0, m16);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(even1, raw1, m16);
            Cast<float, bfloat16_t, kChunk64CastB16F32Hi>(odd0, raw0, m16);
            Cast<float, bfloat16_t, kChunk64CastB16F32Hi>(odd1, raw1, m16);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale0, b + row);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale1, b + (row + 1));
            Mul(even0, even0, scale0, all);
            Mul(even1, even1, scale1, all);
            Mul(odd0, odd0, scale0, all);
            Mul(odd1, odd1, scale1, all);
            StoreNzEvenOdd(nz, row, even0, odd0, m16, m128, kChunk);
            StoreNzEvenOdd(nz, row + 1U, even1, odd1, m16, m128, kChunk);
        }
    }
}

__aicore__ inline void GateRatioVF(LocalTensor<float> &ratio,
                                   LocalTensor<float> &g,
                                   LocalTensor<float> &energy,
                                   LocalTensor<float> &energyRecip,
                                   bool useEnergyRatio)
{
    __ubuf__ float *r = reinterpret_cast<__ubuf__ float *>(ratio.GetPhyAddr());
    __ubuf__ float *gAddr = reinterpret_cast<__ubuf__ float *>(g.GetPhyAddr());
    __ubuf__ float *eAddr = reinterpret_cast<__ubuf__ float *>(energy.GetPhyAddr());
    __ubuf__ float *rcpAddr = reinterpret_cast<__ubuf__ float *>(energyRecip.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> invJ, gI0, gI1, diff0, diff1, val0, val1;
        if (useEnergyRatio) {
            LoadAlign(invJ, rcpAddr);
            for (uint16_t row = 0; row < kChunk; row += 2) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(gI0, eAddr + row);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(gI1, eAddr + (row + 1));
                Mul(val0, gI0, invJ, all);
                Mul(val1, gI1, invJ, all);
                StoreAlign(r + static_cast<uint32_t>(row) * 64, val0, all);
                StoreAlign(r + static_cast<uint32_t>(row + 1) * 64, val1, all);
            }
        } else {
            LoadAlign(invJ, gAddr);
            for (uint16_t row = 0; row < kChunk; row += 2) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(gI0, gAddr + row);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(gI1, gAddr + (row + 1));
                Sub(diff0, gI0, invJ, all);
                Sub(diff1, gI1, invJ, all);
                Exp(val0, diff0, all);
                Exp(val1, diff1, all);
                StoreAlign(r + static_cast<uint32_t>(row) * 64, val0, all);
                StoreAlign(r + static_cast<uint32_t>(row + 1) * 64, val1, all);
            }
        }
    }
}

__aicore__ inline void SolveFma(__ubuf__ float *coeffAddr, RegTensor<float> &dst,
                                RegTensor<float> &src, RegTensor<float> &coeff, MaskReg &all)
{
    LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, coeffAddr);
    MulAddDst(dst, src, coeff, all);
}

__aicore__ inline void Inverse64VF(LocalTensor<float> &kkt,
                                   LocalTensor<float> &lower,
                                   LocalTensor<float> &a,
                                   LocalTensor<float> &ratio,
                                   LocalTensor<float> &beta,
                                   LocalTensor<float> &eye)
{
    __ubuf__ float *kk = reinterpret_cast<__ubuf__ float *>(kkt.GetPhyAddr());
    __ubuf__ float *l = reinterpret_cast<__ubuf__ float *>(lower.GetPhyAddr());
    __ubuf__ float *x = reinterpret_cast<__ubuf__ float *>(a.GetPhyAddr());
    __ubuf__ float *r = reinterpret_cast<__ubuf__ float *>(ratio.GetPhyAddr());
    __ubuf__ float *b = reinterpret_cast<__ubuf__ float *>(beta.GetPhyAddr());
    __ubuf__ float *eyeAddr = reinterpret_cast<__ubuf__ float *>(eye.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> bi0, bi1, gate0, gate1, score0, score1, zero, expLo, expHi;
        Duplicate(zero, 0.0f, all);
        Duplicate(expLo, 1.92874985e-22f, all);
        Duplicate(expHi, 5.18470553e21f, all);
        for (uint16_t row = 0; row < kChunk; row += 2) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi0, b + 192 + row);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi1, b + 192 + (row + 1));
            LoadAlign(gate0, r + static_cast<uint32_t>(row) * 64);
            LoadAlign(gate1, r + static_cast<uint32_t>(row + 1) * 64);
            Max(gate0, gate0, expLo, all);
            Max(gate1, gate1, expLo, all);
            Min(gate0, gate0, expHi, all);
            Min(gate1, gate1, expHi, all);
            Mul(gate0, gate0, bi0, all);
            Mul(gate1, gate1, bi1, all);
            LoadAlign(score0, kk + static_cast<uint32_t>(row) * 64);
            LoadAlign(score1, kk + static_cast<uint32_t>(row + 1) * 64);
            Mul(gate0, gate0, score0, all);
            Mul(gate1, gate1, score1, all);
            uint32_t lowerCount0 = row;
            uint32_t lowerCount1 = row + 1U;
            MaskReg lowerMask0 = UpdateMask<float>(lowerCount0);
            MaskReg lowerMask1 = UpdateMask<float>(lowerCount1);
            Select(gate0, gate0, zero, lowerMask0);
            Select(gate1, gate1, zero, lowerMask1);
            StoreAlign(l + static_cast<uint32_t>(row) * 64, gate0, all);
            StoreAlign(l + static_cast<uint32_t>(row + 1) * 64, gate1, all);
        }
    }
    PipeBarrier<PIPE_V>();
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> y0, y1, y2, y3, y4, y5, y6, y7;
        RegTensor<float> previous, coefficient;
        for (uint16_t group = 0; group < 8; ++group) {
            const uint32_t base = static_cast<uint32_t>(group) * 8;
            LoadAlign(y0, eyeAddr + (base + 0) * 64);
            LoadAlign(y1, eyeAddr + (base + 1) * 64);
            LoadAlign(y2, eyeAddr + (base + 2) * 64);
            LoadAlign(y3, eyeAddr + (base + 3) * 64);
            LoadAlign(y4, eyeAddr + (base + 4) * 64);
            LoadAlign(y5, eyeAddr + (base + 5) * 64);
            LoadAlign(y6, eyeAddr + (base + 6) * 64);
            LoadAlign(y7, eyeAddr + (base + 7) * 64);
            for (uint16_t col = 0; col < base; ++col) {
                LoadAlign(previous, x + static_cast<uint32_t>(col) * 64);
                SolveFma(l + (base + 0) * 64 + col, y0, previous, coefficient, all);
                SolveFma(l + (base + 1) * 64 + col, y1, previous, coefficient, all);
                SolveFma(l + (base + 2) * 64 + col, y2, previous, coefficient, all);
                SolveFma(l + (base + 3) * 64 + col, y3, previous, coefficient, all);
                SolveFma(l + (base + 4) * 64 + col, y4, previous, coefficient, all);
                SolveFma(l + (base + 5) * 64 + col, y5, previous, coefficient, all);
                SolveFma(l + (base + 6) * 64 + col, y6, previous, coefficient, all);
                SolveFma(l + (base + 7) * 64 + col, y7, previous, coefficient, all);
            }
            SolveFma(l + (base + 1) * 64 + base + 0, y1, y0, coefficient, all);
            SolveFma(l + (base + 2) * 64 + base + 0, y2, y0, coefficient, all);
            SolveFma(l + (base + 3) * 64 + base + 0, y3, y0, coefficient, all);
            SolveFma(l + (base + 4) * 64 + base + 0, y4, y0, coefficient, all);
            SolveFma(l + (base + 5) * 64 + base + 0, y5, y0, coefficient, all);
            SolveFma(l + (base + 6) * 64 + base + 0, y6, y0, coefficient, all);
            SolveFma(l + (base + 7) * 64 + base + 0, y7, y0, coefficient, all);
            SolveFma(l + (base + 2) * 64 + base + 1, y2, y1, coefficient, all);
            SolveFma(l + (base + 3) * 64 + base + 1, y3, y1, coefficient, all);
            SolveFma(l + (base + 4) * 64 + base + 1, y4, y1, coefficient, all);
            SolveFma(l + (base + 5) * 64 + base + 1, y5, y1, coefficient, all);
            SolveFma(l + (base + 6) * 64 + base + 1, y6, y1, coefficient, all);
            SolveFma(l + (base + 7) * 64 + base + 1, y7, y1, coefficient, all);
            SolveFma(l + (base + 3) * 64 + base + 2, y3, y2, coefficient, all);
            SolveFma(l + (base + 4) * 64 + base + 2, y4, y2, coefficient, all);
            SolveFma(l + (base + 5) * 64 + base + 2, y5, y2, coefficient, all);
            SolveFma(l + (base + 6) * 64 + base + 2, y6, y2, coefficient, all);
            SolveFma(l + (base + 7) * 64 + base + 2, y7, y2, coefficient, all);
            SolveFma(l + (base + 4) * 64 + base + 3, y4, y3, coefficient, all);
            SolveFma(l + (base + 5) * 64 + base + 3, y5, y3, coefficient, all);
            SolveFma(l + (base + 6) * 64 + base + 3, y6, y3, coefficient, all);
            SolveFma(l + (base + 7) * 64 + base + 3, y7, y3, coefficient, all);
            SolveFma(l + (base + 5) * 64 + base + 4, y5, y4, coefficient, all);
            SolveFma(l + (base + 6) * 64 + base + 4, y6, y4, coefficient, all);
            SolveFma(l + (base + 7) * 64 + base + 4, y7, y4, coefficient, all);
            SolveFma(l + (base + 6) * 64 + base + 5, y6, y5, coefficient, all);
            SolveFma(l + (base + 7) * 64 + base + 5, y7, y5, coefficient, all);
            SolveFma(l + (base + 7) * 64 + base + 6, y7, y6, coefficient, all);
            StoreAlign(x + (base + 0) * 64, y0, all);
            StoreAlign(x + (base + 1) * 64, y1, all);
            StoreAlign(x + (base + 2) * 64, y2, all);
            StoreAlign(x + (base + 3) * 64, y3, all);
            StoreAlign(x + (base + 4) * 64, y4, all);
            StoreAlign(x + (base + 5) * 64, y5, all);
            StoreAlign(x + (base + 6) * 64, y6, all);
            StoreAlign(x + (base + 7) * 64, y7, all);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        }
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void APrimeNzVF(LocalTensor<float> &qk,
                                  LocalTensor<bfloat16_t> &out,
                                  LocalTensor<float> &ratio)
{
    __ubuf__ float *score = reinterpret_cast<__ubuf__ float *>(qk.GetPhyAddr());
    __ubuf__ bfloat16_t *nz = reinterpret_cast<__ubuf__ bfloat16_t *>(out.GetPhyAddr());
    __ubuf__ float *r = reinterpret_cast<__ubuf__ float *>(ratio.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m64 = CreateMask<bfloat16_t, MaskPattern::VL64>();
        RegTensor<float> gate0, gate1, raw0, raw1, zero;
        Duplicate(zero, 0.0f, all);
        for (uint16_t row = 0; row < kChunk; row += 2) {
            LoadAlign(raw0, score + static_cast<uint32_t>(row) * 64);
            LoadAlign(raw1, score + static_cast<uint32_t>(row + 1) * 64);
            LoadAlign(gate0, r + static_cast<uint32_t>(row) * 64);
            LoadAlign(gate1, r + static_cast<uint32_t>(row + 1) * 64);
            Mul(gate0, gate0, raw0, all);
            Mul(gate1, gate1, raw1, all);
            uint32_t lowerCount0 = row + 1U;
            uint32_t lowerCount1 = row + 2U;
            MaskReg lower0 = UpdateMask<float>(lowerCount0);
            MaskReg lower1 = UpdateMask<float>(lowerCount1);
            Select(gate0, gate0, zero, lower0);
            Select(gate1, gate1, zero, lower1);
            StoreBf16Nz64(nz, row, gate0, all, m64, kChunk);
            StoreBf16Nz64(nz, row + 1U, gate1, all, m64, kChunk);
        }
    }
}

// Full 64-row QHat * exp(g) -> NZ for single AIV (2x row-unrolled).
__aicore__ inline void QHatExpNzVF(LocalTensor<bfloat16_t> &qHat,
                                   LocalTensor<bfloat16_t> &out,
                                   LocalTensor<float> &energy)
{
    __ubuf__ bfloat16_t *src = reinterpret_cast<__ubuf__ bfloat16_t *>(qHat.GetPhyAddr());
    __ubuf__ bfloat16_t *nz = reinterpret_cast<__ubuf__ bfloat16_t *>(out.GetPhyAddr());
    __ubuf__ float *e = reinterpret_cast<__ubuf__ float *>(energy.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg m128 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> even0, odd0, scale0, even1, odd1, scale1;
        RegTensor<bfloat16_t> raw0, raw1;
        for (uint16_t row = 0; row < kChunk; row += 2) {
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(raw0, src + row * 16, kChunk, m128);
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(raw1, src + (row + 1U) * 16, kChunk, m128);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(even0, raw0, m16);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(even1, raw1, m16);
            Cast<float, bfloat16_t, kChunk64CastB16F32Hi>(odd0, raw0, m16);
            Cast<float, bfloat16_t, kChunk64CastB16F32Hi>(odd1, raw1, m16);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale0, e + row);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale1, e + (row + 1));
            Mul(even0, even0, scale0, all);
            Mul(even1, even1, scale1, all);
            Mul(odd0, odd0, scale0, all);
            Mul(odd1, odd1, scale1, all);
            StoreNzEvenOdd(nz, row, even0, odd0, m16, m128, kChunk);
            StoreNzEvenOdd(nz, row + 1U, even1, odd1, m16, m128, kChunk);
        }
    }
}

// Full 64-row -KHat * beta * exp(g) -> NZ for single AIV (2x row-unrolled).
__aicore__ inline void KHatKbgNzVF(LocalTensor<bfloat16_t> &kHat,
                                   LocalTensor<bfloat16_t> &out,
                                   LocalTensor<float> &beta,
                                   LocalTensor<float> &energy)
{
    __ubuf__ bfloat16_t *src = reinterpret_cast<__ubuf__ bfloat16_t *>(kHat.GetPhyAddr());
    __ubuf__ bfloat16_t *nz = reinterpret_cast<__ubuf__ bfloat16_t *>(out.GetPhyAddr());
    __ubuf__ float *b = reinterpret_cast<__ubuf__ float *>(beta.GetPhyAddr());
    __ubuf__ float *e = reinterpret_cast<__ubuf__ float *>(energy.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg m128 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<float> even0, odd0, scale0, be0, even1, odd1, scale1, be1;
        RegTensor<bfloat16_t> raw0, raw1;
        for (uint16_t row = 0; row < kChunk; row += 2) {
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(raw0, src + row * 16, kChunk, m128);
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(raw1, src + (row + 1U) * 16, kChunk, m128);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(even0, raw0, m16);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(even1, raw1, m16);
            Cast<float, bfloat16_t, kChunk64CastB16F32Hi>(odd0, raw0, m16);
            Cast<float, bfloat16_t, kChunk64CastB16F32Hi>(odd1, raw1, m16);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(be0, b + row);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(be1, b + (row + 1));
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale0, e + row);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale1, e + (row + 1));
            Mul(scale0, scale0, be0, all);
            Mul(scale1, scale1, be1, all);
            Muls(scale0, scale0, -1.0f, all);
            Muls(scale1, scale1, -1.0f, all);
            Mul(even0, even0, scale0, all);
            Mul(even1, even1, scale1, all);
            Mul(odd0, odd0, scale0, all);
            Mul(odd1, odd1, scale1, all);
            StoreNzEvenOdd(nz, row, even0, odd0, m16, m128, kChunk);
            StoreNzEvenOdd(nz, row + 1U, even1, odd1, m16, m128, kChunk);
        }
    }
}

// Single 64-lane vector computes all 64 right-decay weights at once.
__aicore__ inline void DecayVF(LocalTensor<float> &decay,
                               LocalTensor<float> &g,
                               LocalTensor<float> &energyRecip,
                               float gLast, float lastEnergy,
                               bool useEnergyRatio)
{
    __ubuf__ float *dAddr = reinterpret_cast<__ubuf__ float *>(decay.GetPhyAddr());
    __ubuf__ float *gAddr = reinterpret_cast<__ubuf__ float *>(g.GetPhyAddr());
    __ubuf__ float *rAddr = reinterpret_cast<__ubuf__ float *>(energyRecip.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> scale, last, values, diff;
        Duplicate(last, useEnergyRatio ? lastEnergy : gLast, all);
        if (useEnergyRatio) {
            LoadAlign(values, rAddr);
            Mul(scale, last, values, all);
        } else {
            LoadAlign(values, gAddr);
            Sub(diff, last, values, all);
            Exp(scale, diff, all);
        }
        StoreAlign(dAddr, scale, all);
    }
}

// Full 64-row Right[64, 64] = v_new[64, 64] * decay[64] -> NZ (2x row-unrolled).
__aicore__ inline void Right64NzVF(LocalTensor<bfloat16_t> &u,
                                   LocalTensor<bfloat16_t> &right,
                                   LocalTensor<float> &decay)
{
    __ubuf__ bfloat16_t *uAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(u.GetPhyAddr());
    __ubuf__ bfloat16_t *rAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(right.GetPhyAddr());
    __ubuf__ float *dAddr = reinterpret_cast<__ubuf__ float *>(decay.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m64 = CreateMask<bfloat16_t, MaskPattern::VL64>();
        RegTensor<float> u0, u1, scale0, scale1;
        RegTensor<bfloat16_t> raw0, raw1;
        for (uint16_t row = 0; row < kChunk; row += 2) {
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(
                raw0, uAddr + static_cast<uint32_t>(row) * kHalfDim);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(
                raw1, uAddr + static_cast<uint32_t>(row + 1) * kHalfDim);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(u0, raw0, all);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(u1, raw1, all);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale0, dAddr + row);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale1, dAddr + (row + 1));
            Mul(u0, u0, scale0, all);
            Mul(u1, u1, scale1, all);
            StoreBf16Nz64(rAddr, row, u0, all, m64, static_cast<uint32_t>(kChunk));
            StoreBf16Nz64(rAddr, row + 1U, u1, all, m64, static_cast<uint32_t>(kChunk));
        }
    }
}

// Full 128x128 FP32 state decay.
__aicore__ inline void StateDecayVF(LocalTensor<float> &state, float decay)
{
    __ubuf__ float *s = reinterpret_cast<__ubuf__ float *>(state.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> s0, s1, alpha;
        Duplicate(alpha, decay, all);
        for (uint16_t row = 0; row < kDim; ++row) {
            const uint32_t offset = static_cast<uint32_t>(row) * kDim;
            LoadAlign(s0, s + offset);
            LoadAlign(s1, s + offset + 64);
            Mul(s0, s0, alpha, all);
            Mul(s1, s1, alpha, all);
            StoreAlign(s + offset, s0, all);
            StoreAlign(s + offset + 64, s1, all);
        }
    }
}

// Fused 128x64 FP32 state += D[128, 64], mirror undecayed S_new to BF16 NZ [128, 64],
// and optionally fuse next-chunk state decay in-register (eliminates 128 KiB UB round-trip/chunk).
template <bool ApplyNextDecay>
__aicore__ inline void StateAddDecayD64VF(LocalTensor<float> &state,
                                          LocalTensor<bfloat16_t> &stateBf,
                                          LocalTensor<float> &d,
                                          uint32_t columnOffset,
                                          float nextDecay)
{
    __ubuf__ float *s = reinterpret_cast<__ubuf__ float *>(state.GetPhyAddr());
    __ubuf__ bfloat16_t *b = reinterpret_cast<__ubuf__ bfloat16_t *>(stateBf.GetPhyAddr());
    __ubuf__ float *dd = reinterpret_cast<__ubuf__ float *>(d.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m64 = CreateMask<bfloat16_t, MaskPattern::VL64>();
        RegTensor<float> s0, s1, d0, d1, alpha;
        if constexpr (ApplyNextDecay) {
            Duplicate(alpha, nextDecay, all);
        }
        for (uint16_t row = 0; row < kDim; row += 2) {
            const uint32_t stateOffset0 = static_cast<uint32_t>(row) * kDim + columnOffset;
            const uint32_t stateOffset1 = stateOffset0 + kDim;
            const uint32_t dOffset0 = static_cast<uint32_t>(row) * kHalfDim;
            const uint32_t dOffset1 = dOffset0 + kHalfDim;
            LoadAlign(s0, s + stateOffset0);
            LoadAlign(s1, s + stateOffset1);
            LoadAlign(d0, dd + dOffset0);
            LoadAlign(d1, dd + dOffset1);
            Add(s0, s0, d0, all);
            Add(s1, s1, d1, all);
            StoreBf16Nz64(b + columnOffset * kDim, row, s0, all, m64,
                          static_cast<uint32_t>(kDim));
            StoreBf16Nz64(b + columnOffset * kDim, row + 1U, s1, all, m64,
                          static_cast<uint32_t>(kDim));
            if constexpr (ApplyNextDecay) {
                Mul(s0, s0, alpha, all);
                Mul(s1, s1, alpha, all);
            }
            StoreAlign(s + stateOffset0, s0, all);
            StoreAlign(s + stateOffset1, s1, all);
        }
    }
}

// Producer QHat/KHat export: [64, 128] BF16 NZ -> [64, 128] BF16 ND.
__aicore__ inline void Bf16PanelsToNd64x128(LocalTensor<bfloat16_t> nd,
                                            LocalTensor<bfloat16_t> nz)
{
    __ubuf__ bfloat16_t *nAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(nd.GetPhyAddr());
    __ubuf__ bfloat16_t *zAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(nz.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg m128 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t row = 0; row < kChunk; ++row) {
            RegTensor<bfloat16_t> value;
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
                value, zAddr + static_cast<uint32_t>(row) * 16, kChunk, m128);
            StoreAlign(nAddr + static_cast<uint32_t>(row) * kDim, value, m128);
        }
    }
}

// Consumer finalState export: [128, 128] BF16 NZ -> [128, 128] BF16 ND.
__aicore__ inline void Bf16PanelsToNd128x128(LocalTensor<bfloat16_t> nd,
                                             LocalTensor<bfloat16_t> nz)
{
    __ubuf__ bfloat16_t *nAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(nd.GetPhyAddr());
    __ubuf__ bfloat16_t *zAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(nz.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg m128 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        for (uint16_t row = 0; row < kDim; ++row) {
            RegTensor<bfloat16_t> value;
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
                value, zAddr + static_cast<uint32_t>(row) * 16, kDim, m128);
            StoreAlign(nAddr + static_cast<uint32_t>(row) * kDim, value, m128);
        }
    }
}

// Consumer optional h export: 64-row strip of a [128, 64] BF16 NZ panel -> [64, 64] BF16 ND.
__aicore__ inline void Bf16PanelsToNd64x64(LocalTensor<bfloat16_t> nd,
                                           LocalTensor<bfloat16_t> nz,
                                           uint32_t rowBegin)
{
    __ubuf__ bfloat16_t *nAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(nd.GetPhyAddr());
    __ubuf__ bfloat16_t *zAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(nz.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<bfloat16_t, MaskPattern::VL64>();
        for (uint16_t row = 0; row < kChunk; ++row) {
            RegTensor<bfloat16_t> value;
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
                value, zAddr + static_cast<uint32_t>(rowBegin + row) * 16, kDim, m64);
            StoreAlign(nAddr + static_cast<uint32_t>(row) * kHalfDim, value, m64);
        }
    }
}

// Full 128x128 BF16 ND initial state -> FP32 ND + BF16 NZ.
__aicore__ inline void StateWidenVF(LocalTensor<bfloat16_t> &input,
                                    LocalTensor<float> &state,
                                    LocalTensor<bfloat16_t> &stateBf)
{
    __ubuf__ bfloat16_t *src = reinterpret_cast<__ubuf__ bfloat16_t *>(input.GetPhyAddr());
    __ubuf__ float *s = reinterpret_cast<__ubuf__ float *>(state.GetPhyAddr());
    __ubuf__ bfloat16_t *b = reinterpret_cast<__ubuf__ bfloat16_t *>(stateBf.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m64 = CreateMask<bfloat16_t, MaskPattern::VL64>();
        RegTensor<float> v0, v1;
        for (uint16_t row = 0; row < kDim; ++row) {
            const uint32_t offset = static_cast<uint32_t>(row) * kDim;
            RegTensor<bfloat16_t> raw0, raw1;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw0, src + offset);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw1, src + offset + 64);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(v0, raw0, all);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(v1, raw1, all);
            StoreAlign(s + offset, v0, all);
            StoreAlign(s + offset + 64, v1, all);
            StoreBf16Nz64(b, row, v0, all, m64, static_cast<uint32_t>(kDim));
            StoreBf16Nz64(b + static_cast<uint32_t>(kHalfDim) * kDim, row, v1, all, m64,
                          static_cast<uint32_t>(kDim));
        }
    }
}

// Full 128x128 FP32 ND initial state -> BF16 NZ.
__aicore__ inline void StateMirrorVF(LocalTensor<float> &state,
                                     LocalTensor<bfloat16_t> &stateBf)
{
    __ubuf__ float *s = reinterpret_cast<__ubuf__ float *>(state.GetPhyAddr());
    __ubuf__ bfloat16_t *b = reinterpret_cast<__ubuf__ bfloat16_t *>(stateBf.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m64 = CreateMask<bfloat16_t, MaskPattern::VL64>();
        RegTensor<float> v0, v1;
        for (uint16_t row = 0; row < kDim; ++row) {
            const uint32_t offset = static_cast<uint32_t>(row) * kDim;
            LoadAlign(v0, s + offset);
            LoadAlign(v1, s + offset + 64);
            StoreBf16Nz64(b, row, v0, all, m64, static_cast<uint32_t>(kDim));
            StoreBf16Nz64(b + static_cast<uint32_t>(kHalfDim) * kDim, row, v1, all, m64,
                          static_cast<uint32_t>(kDim));
        }
    }
}

// ==================== Dual-Consumer (DUAL_CONSUMER=1) Vector Helpers ====================

// Half-V 64x64 V_h * beta -> NZ [64, 64] (2x row-unrolled).
__aicore__ inline void ScaleVb64NzVF(LocalTensor<bfloat16_t> &v,
                                     LocalTensor<bfloat16_t> &out,
                                     LocalTensor<float> &beta)
{
    __ubuf__ bfloat16_t *src = reinterpret_cast<__ubuf__ bfloat16_t *>(v.GetPhyAddr());
    __ubuf__ bfloat16_t *nz = reinterpret_cast<__ubuf__ bfloat16_t *>(out.GetPhyAddr());
    __ubuf__ float *b = reinterpret_cast<__ubuf__ float *>(beta.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m64 = CreateMask<bfloat16_t, MaskPattern::VL64>();
        RegTensor<float> v0, v1, scale0, scale1;
        RegTensor<bfloat16_t> raw0, raw1;
        for (uint16_t row = 0; row < kChunk; row += 2) {
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(
                raw0, src + static_cast<uint32_t>(row) * kHalfDim);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(
                raw1, src + static_cast<uint32_t>(row + 1) * kHalfDim);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(v0, raw0, all);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(v1, raw1, all);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale0, b + row);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale1, b + (row + 1));
            Mul(v0, v0, scale0, all);
            Mul(v1, v1, scale1, all);
            StoreBf16Nz64(nz, row, v0, all, m64, static_cast<uint32_t>(kChunk));
            StoreBf16Nz64(nz, row + 1U, v1, all, m64, static_cast<uint32_t>(kChunk));
        }
    }
}

// Half-state (8192 FP32 elements = [128, 64] or [64, 128]) in-place decay.
__aicore__ inline void StateHalfDecayVF(LocalTensor<float> &state, float decay)
{
    __ubuf__ float *s = reinterpret_cast<__ubuf__ float *>(state.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> s0, s1, alpha;
        Duplicate(alpha, decay, all);
        for (uint16_t vec = 0; vec < kDim; vec += 2) {
            const uint32_t offset = static_cast<uint32_t>(vec) * 64;
            LoadAlign(s0, s + offset);
            LoadAlign(s1, s + offset + 64);
            Mul(s0, s0, alpha, all);
            Mul(s1, s1, alpha, all);
            StoreAlign(s + offset, s0, all);
            StoreAlign(s + offset + 64, s1, all);
        }
    }
}

// !stateVFirst: [128, 64] FP32 ND -> [128, 64] BF16 NZ.
__aicore__ inline void StateHalfMirrorVF(LocalTensor<float> &state,
                                         LocalTensor<bfloat16_t> &stateBf)
{
    __ubuf__ float *s = reinterpret_cast<__ubuf__ float *>(state.GetPhyAddr());
    __ubuf__ bfloat16_t *b = reinterpret_cast<__ubuf__ bfloat16_t *>(stateBf.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m64 = CreateMask<bfloat16_t, MaskPattern::VL64>();
        RegTensor<float> v0, v1;
        for (uint16_t row = 0; row < kDim; row += 2) {
            const uint32_t offset = static_cast<uint32_t>(row) * kHalfDim;
            LoadAlign(v0, s + offset);
            LoadAlign(v1, s + offset + kHalfDim);
            StoreBf16Nz64(b, row, v0, all, m64, static_cast<uint32_t>(kDim));
            StoreBf16Nz64(b, row + 1U, v1, all, m64, static_cast<uint32_t>(kDim));
        }
    }
}

// !stateVFirst: [128, 64] BF16 ND -> [128, 64] FP32 ND + [128, 64] BF16 NZ.
__aicore__ inline void StateHalfWidenVF(LocalTensor<bfloat16_t> &input,
                                        LocalTensor<float> &state,
                                        LocalTensor<bfloat16_t> &stateBf)
{
    __ubuf__ bfloat16_t *src = reinterpret_cast<__ubuf__ bfloat16_t *>(input.GetPhyAddr());
    __ubuf__ float *s = reinterpret_cast<__ubuf__ float *>(state.GetPhyAddr());
    __ubuf__ bfloat16_t *b = reinterpret_cast<__ubuf__ bfloat16_t *>(stateBf.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m64 = CreateMask<bfloat16_t, MaskPattern::VL64>();
        RegTensor<float> v0, v1;
        RegTensor<bfloat16_t> raw0, raw1;
        for (uint16_t row = 0; row < kDim; row += 2) {
            const uint32_t offset = static_cast<uint32_t>(row) * kHalfDim;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw0, src + offset);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw1, src + offset + kHalfDim);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(v0, raw0, all);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(v1, raw1, all);
            StoreAlign(s + offset, v0, all);
            StoreAlign(s + offset + kHalfDim, v1, all);
            StoreBf16Nz64(b, row, v0, all, m64, static_cast<uint32_t>(kDim));
            StoreBf16Nz64(b, row + 1U, v1, all, m64, static_cast<uint32_t>(kDim));
        }
    }
}

// stateVFirst: [64, 128] FP32 ND -> [64, 128] BF16 NZ (totalRows = 64).
__aicore__ inline void StateVFirstHalfMirrorVF(LocalTensor<float> &state,
                                               LocalTensor<bfloat16_t> &stateBf)
{
    __ubuf__ float *s = reinterpret_cast<__ubuf__ float *>(state.GetPhyAddr());
    __ubuf__ bfloat16_t *b = reinterpret_cast<__ubuf__ bfloat16_t *>(stateBf.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m64 = CreateMask<bfloat16_t, MaskPattern::VL64>();
        RegTensor<float> v0, v1;
        for (uint16_t row = 0; row < kChunk; ++row) {
            const uint32_t offset = static_cast<uint32_t>(row) * kDim;
            LoadAlign(v0, s + offset);
            LoadAlign(v1, s + offset + 64);
            StoreBf16Nz64(b, row, v0, all, m64, static_cast<uint32_t>(kChunk));
            StoreBf16Nz64(b + static_cast<uint32_t>(kHalfDim) * kChunk, row, v1, all, m64,
                          static_cast<uint32_t>(kChunk));
        }
    }
}

// stateVFirst: [64, 128] BF16 ND -> [64, 128] FP32 ND + [64, 128] BF16 NZ (totalRows = 64).
__aicore__ inline void StateVFirstHalfWidenVF(LocalTensor<bfloat16_t> &input,
                                              LocalTensor<float> &state,
                                              LocalTensor<bfloat16_t> &stateBf)
{
    __ubuf__ bfloat16_t *src = reinterpret_cast<__ubuf__ bfloat16_t *>(input.GetPhyAddr());
    __ubuf__ float *s = reinterpret_cast<__ubuf__ float *>(state.GetPhyAddr());
    __ubuf__ bfloat16_t *b = reinterpret_cast<__ubuf__ bfloat16_t *>(stateBf.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m64 = CreateMask<bfloat16_t, MaskPattern::VL64>();
        RegTensor<float> v0, v1;
        RegTensor<bfloat16_t> raw0, raw1;
        for (uint16_t row = 0; row < kChunk; ++row) {
            const uint32_t offset = static_cast<uint32_t>(row) * kDim;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw0, src + offset);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw1, src + offset + 64);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(v0, raw0, all);
            Cast<float, bfloat16_t, kChunk64CastB16F32>(v1, raw1, all);
            StoreAlign(s + offset, v0, all);
            StoreAlign(s + offset + 64, v1, all);
            StoreBf16Nz64(b, row, v0, all, m64, static_cast<uint32_t>(kChunk));
            StoreBf16Nz64(b + static_cast<uint32_t>(kHalfDim) * kChunk, row, v1, all, m64,
                          static_cast<uint32_t>(kChunk));
        }
    }
}

// !stateVFirst fused [128, 64] FP32 state += D_h, mirror undecayed BF16 NZ [128, 64],
// and optionally multiply FP32 state by nextDecay in-register (2x row-unrolled).
template <bool ApplyNextDecay>
__aicore__ inline void StateAddDecayHalfK128VF(LocalTensor<float> &state,
                                               LocalTensor<bfloat16_t> &stateBf,
                                               LocalTensor<float> &d,
                                               float nextDecay)
{
    __ubuf__ float *s = reinterpret_cast<__ubuf__ float *>(state.GetPhyAddr());
    __ubuf__ bfloat16_t *b = reinterpret_cast<__ubuf__ bfloat16_t *>(stateBf.GetPhyAddr());
    __ubuf__ float *dd = reinterpret_cast<__ubuf__ float *>(d.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m64 = CreateMask<bfloat16_t, MaskPattern::VL64>();
        RegTensor<float> s0, s1, d0, d1, alpha;
        if constexpr (ApplyNextDecay) {
            Duplicate(alpha, nextDecay, all);
        }
        for (uint16_t row = 0; row < kDim; row += 2) {
            const uint32_t off0 = static_cast<uint32_t>(row) * kHalfDim;
            const uint32_t off1 = off0 + kHalfDim;
            LoadAlign(s0, s + off0);
            LoadAlign(s1, s + off1);
            LoadAlign(d0, dd + off0);
            LoadAlign(d1, dd + off1);
            Add(s0, s0, d0, all);
            Add(s1, s1, d1, all);
            StoreBf16Nz64(b, row, s0, all, m64, static_cast<uint32_t>(kDim));
            StoreBf16Nz64(b, row + 1U, s1, all, m64, static_cast<uint32_t>(kDim));
            if constexpr (ApplyNextDecay) {
                Mul(s0, s0, alpha, all);
                Mul(s1, s1, alpha, all);
            }
            StoreAlign(s + off0, s0, all);
            StoreAlign(s + off1, s1, all);
        }
    }
}

// stateVFirst fused [64, 128] FP32 state += D_h, mirror undecayed BF16 NZ [64, 128],
// and optionally multiply FP32 state by nextDecay in-register.
template <bool ApplyNextDecay>
__aicore__ inline void StateAddDecayVFirstHalfVF(LocalTensor<float> &state,
                                                 LocalTensor<bfloat16_t> &stateBf,
                                                 LocalTensor<float> &d,
                                                 float nextDecay)
{
    __ubuf__ float *s = reinterpret_cast<__ubuf__ float *>(state.GetPhyAddr());
    __ubuf__ bfloat16_t *b = reinterpret_cast<__ubuf__ bfloat16_t *>(stateBf.GetPhyAddr());
    __ubuf__ float *dd = reinterpret_cast<__ubuf__ float *>(d.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg m64 = CreateMask<bfloat16_t, MaskPattern::VL64>();
        RegTensor<float> s0, s1, d0, d1, alpha;
        if constexpr (ApplyNextDecay) {
            Duplicate(alpha, nextDecay, all);
        }
        for (uint16_t row = 0; row < kChunk; ++row) {
            const uint32_t off0 = static_cast<uint32_t>(row) * kDim;
            const uint32_t off1 = off0 + kHalfDim;
            LoadAlign(s0, s + off0);
            LoadAlign(s1, s + off1);
            LoadAlign(d0, dd + off0);
            LoadAlign(d1, dd + off1);
            Add(s0, s0, d0, all);
            Add(s1, s1, d1, all);
            StoreBf16Nz64(b, row, s0, all, m64, static_cast<uint32_t>(kChunk));
            StoreBf16Nz64(b + static_cast<uint32_t>(kHalfDim) * kChunk, row, s1, all, m64,
                          static_cast<uint32_t>(kChunk));
            if constexpr (ApplyNextDecay) {
                Mul(s0, s0, alpha, all);
                Mul(s1, s1, alpha, all);
            }
            StoreAlign(s + off0, s0, all);
            StoreAlign(s + off1, s1, all);
        }
    }
}

// !stateVFirst finalState export: [128, 64] BF16 NZ -> [128, 64] BF16 ND.
__aicore__ inline void Bf16PanelsToNd128x64(LocalTensor<bfloat16_t> nd,
                                            LocalTensor<bfloat16_t> nz)
{
    __ubuf__ bfloat16_t *nAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(nd.GetPhyAddr());
    __ubuf__ bfloat16_t *zAddr = reinterpret_cast<__ubuf__ bfloat16_t *>(nz.GetPhyAddr());
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<bfloat16_t, MaskPattern::VL64>();
        for (uint16_t row = 0; row < kDim; ++row) {
            RegTensor<bfloat16_t> value;
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
                value, zAddr + static_cast<uint32_t>(row) * 16, kDim, m64);
            StoreAlign(nAddr + static_cast<uint32_t>(row) * kHalfDim, value, m64);
        }
    }
}

} // namespace ChunkGatedDeltaRuleFwdArch92

#endif // CHUNK_GATED_DELTA_RULE_FWD_ARCH92_VECTOR_H
