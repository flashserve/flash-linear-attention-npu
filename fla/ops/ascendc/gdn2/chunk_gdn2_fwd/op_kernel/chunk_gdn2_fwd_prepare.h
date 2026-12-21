// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_CHUNK_GDN2_FWD_PREPARE_H
#define FLA_CHUNK_GDN2_FWD_PREPARE_H

#include "kernel_operator.h"
#include "chunk_gdn2_fwd_tiling_data.h"

namespace Gdn2Forward {
namespace V = AscendC;

struct ChunkLocation {
    uint64_t row;
    uint32_t valid;
    uint32_t head;
    uint32_t valueStart;
};

constexpr uint32_t MaxKey = 256;
constexpr uint32_t MaxChunk = 64;
constexpr uint32_t Alignment = 16;
constexpr uint32_t FloatLanes = 64;

__simd_vf__ inline void NormalizeVf(__ubuf__ float* row, uint32_t width)
{
    using namespace V::MicroAPI;
    uint32_t oneLane = 1;
    MaskReg firstLane = UpdateMask<float>(oneLane);
    RegTensor<float> norm2;
    Duplicate(norm2, 1.0e-6f, firstLane);
    for (uint32_t offset = 0, count = width; offset < width; offset += FloatLanes) {
        MaskReg mask = UpdateMask<float>(count);
        RegTensor<float> values, square, sum;
        LoadAlign(values, row + offset);
        Mul(square, values, values, mask);
        ReduceSum(sum, square, mask);
        Add(norm2, norm2, sum, firstLane);
    }
    RegTensor<float> one;
    Duplicate(one, 1.0f, firstLane);
    Sqrt(norm2, norm2, firstLane);
    Div(norm2, one, norm2, firstLane);
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> inverse;
    Duplicate(inverse, norm2, full);
    for (uint32_t offset = 0, count = width; offset < width; offset += FloatLanes) {
        MaskReg mask = UpdateMask<float>(count);
        RegTensor<float> values;
        LoadAlign(values, row + offset);
        Mul(values, values, inverse, mask);
        StoreAlign(row + offset, values, mask);
    }
}

template <bool Bounded>
__simd_vf__ inline void ActivateGateVf(__ubuf__ float* row, uint32_t width, float logAlpha, float lower)
{
    using namespace V::MicroAPI;
    for (uint32_t offset = 0, count = width; offset < width; offset += FloatLanes) {
        MaskReg mask = UpdateMask<float>(count);
        RegTensor<float> x, temp, accum;
        LoadAlign(x, row + offset);
        Abs(temp, x, mask);
        if constexpr (Bounded) {
            MaskReg negative;
            Compares<float, V::CMPMODE::LT>(negative, x, 0.0f, mask);
            Ln(temp, temp, mask);
            Adds(temp, temp, logAlpha, mask);
            Exp(accum, temp, mask);
            Muls(temp, accum, -1.0f, mask);
            Select(x, temp, accum, negative);
            Muls(x, x, -1.0f, mask);
            Exp(x, x, mask);
            Adds(x, x, 1.0f, mask);
            Duplicate(temp, lower, mask);
            Div(x, temp, x, mask);
        } else {
            MaskReg tiny;
            Compares<float, V::CMPMODE::LT>(tiny, x, -16.0f, mask);
            Maxs(accum, x, 0.0f, mask);
            Muls(temp, temp, -1.0f, mask);
            Exp(temp, temp, mask);
            Adds(temp, temp, 1.0f, mask);
            Ln(temp, temp, mask);
            Add(accum, accum, temp, mask);
            Ln(accum, accum, mask);
            Select(x, x, accum, tiny);
            Adds(x, x, logAlpha, mask);
            Exp(x, x, mask);
            Muls(x, x, -1.0f, mask);
        }
        StoreAlign(row + offset, x, mask);
    }
}

template <V::HardEvent event>
__aicore__ inline void Complete()
{
    V::SetFlag<event>(0);
    V::WaitFlag<event>(0);
}

__aicore__ inline uint32_t AlignWidth(uint32_t width)
{
    return (width + Alignment - 1) / Alignment * Alignment;
}

template <typename Main, typename Gate>
class Prepare {
public:
    __aicore__ inline Prepare(const TilingData& tiling) : td(tiling)
    {
        stride = AlignWidth(td.keyWidth);
        // The gate arrays use the chunk's actual padded width. Row temporaries
        // have fixed addresses so both C32 and C64 use the same layout rules.
#if defined(GDN2_DIRECT_STAGE_3)
        const uint32_t gateBytes = 16 * stride * sizeof(float);
#else
        const uint32_t gateBytes = td.chunkSize * stride * sizeof(float);
#endif
        steps = V::LocalTensor<float>(V::TPosition::VECCALC, 0, gateBytes / sizeof(float));
        prefix = V::LocalTensor<float>(V::TPosition::VECCALC, gateBytes, gateBytes / sizeof(float));
        suffix = V::LocalTensor<float>(V::TPosition::VECCALC, 2 * gateBytes, gateBytes / sizeof(float));
#if defined(GDN2_DIRECT_STAGE_3)
        rowStorage = V::LocalTensor<float>(V::TPosition::VECCALC, 132 * 1024, 8 * MaxKey);
#else
        rowStorage = V::LocalTensor<float>(V::TPosition::VECCALC, 3 * gateBytes, 8 * MaxKey);
#endif
    }

    __aicore__ inline void Bind(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR erase,
                                 GM_ADDR write, GM_ADDR aLog, GM_ADDR dtBias)
    {
        qGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ Main*>(q));
        kGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ Main*>(k));
        vGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ Main*>(v));
        gGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ Gate*>(g));
        eraseGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ Main*>(erase));
        writeGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ Main*>(write));
        aLogGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aLog));
        biasGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dtBias));
    }

    __aicore__ inline void Gates(const ChunkLocation& chunk)
    {
        // In C64 the two AIVs consume disjoint halves of preparation, but both
        // need the gate sums on either side of the midpoint. This initial slice
        // computes the shared sums from the same source on each AIV.
        const float logAlpha = Has(HasALog) ? aLogGlobal.GetValue(chunk.head) : 0.0f;
        auto biasLocal = Row(7);
        if (Has(HasDtBias)) {
            Load(biasLocal, biasGlobal, uint64_t{chunk.head} * td.keyWidth, td.keyWidth);
        }
        for (uint32_t i = 0; i < chunk.valid; ++i) {
            auto step = steps[i * stride];
            const uint64_t offset = ((chunk.row + i) * td.heads + chunk.head) * td.keyWidth;
            Load(step, gGlobal, offset, td.keyWidth);
            if (Has(RawGate)) {
                if (Has(HasDtBias)) {
                    V::Add(step, step, biasLocal, stride);
                    VecDone();
                }
                ActivateGate(step, logAlpha, stride);
            }
        }

        // Keep the original log gates intact. The tail factor is accumulated
        // in reverse, so small suffix terms never subtract a prior reset.
        V::Adds(prefix, steps, 0.0f, stride);
        V::Duplicate(suffix[(chunk.valid - 1) * stride], 0.0f, stride);
        VecDone();
        for (uint32_t i = 1; i < chunk.valid; ++i) {
            V::Add(prefix[i * stride], prefix[(i - 1) * stride], steps[i * stride], stride);
            const uint32_t j = chunk.valid - i;
            V::Add(suffix[(j - 1) * stride], suffix[j * stride], steps[j * stride], stride);
            VecDone();
        }
    }

    __aicore__ inline void PrepareRow(const ChunkLocation& chunk, uint32_t i)
    {
        const uint64_t row = (chunk.row + i) * td.heads + chunk.head;
        auto q = Row(1);
        auto key = Row(2);
        auto erase = Row(3);
        auto gateFactor = Row(4);
        auto tail = Row(5);
        auto weightedValue = Row(6);
        auto work = Row(7);
        Load(q, qGlobal, row * td.keyWidth, td.keyWidth);
        Load(key, kGlobal, row * td.keyWidth, td.keyWidth);
        if (Has(Normalize)) {
            NormalizeRow(q);
            NormalizeRow(key);
        }
        Load(erase, eraseGlobal, row * td.keyWidth, td.keyWidth);
        if (Has(BWSigmoid)) {
            Sigmoid(erase, work, stride);
            if (Has(NegativeEigenvalue)) {
                V::Muls(erase, erase, 2.0f, stride);
                VecDone();
            }
        }
        V::Exp(gateFactor, prefix[i * stride], stride);
        V::Exp(tail, suffix[i * stride], stride);
        V::Mul(erase, erase, key, stride);
        VecDone();
#if defined(GDN2_DIRECT_STAGE_3)
        auto cache = V::LocalTensor<float>(V::TPosition::VECCALC, 140 * 1024, 48 * stride);
        V::Adds(cache[i * stride], q, 0.0f, stride);
        V::Adds(cache[(16 + i) * stride], erase, 0.0f, stride);
        V::Adds(cache[(32 + i) * stride], key, 0.0f, stride);
        VecDone();
#endif
        V::Mul(q, q, gateFactor, stride);
        V::Mul(erase, erase, gateFactor, stride);
        V::Mul(tail, tail, key, stride);
        VecDone();
        const uint32_t v = ValueCount(chunk);
        const uint64_t offset = row * td.valueWidth + chunk.valueStart;
        Load(weightedValue, vGlobal, offset, v);
        Load(gateFactor, writeGlobal, offset, v);
        if (Has(BWSigmoid)) {
            Sigmoid(gateFactor, work, AlignWidth(v));
        }
        V::Mul(weightedValue, weightedValue, gateFactor, AlignWidth(v));
        VecDone();
    }

#if defined(GDN2_DIRECT_STAGE_0) || defined(GDN2_DIRECT_STAGE_1)
    __aicore__ inline void Inspect(const ChunkLocation& chunk, uint32_t i, GM_ADDR output)
    {
        const uint64_t row = (chunk.row + i) * td.heads + chunk.head;
        const uint64_t nKey = td.tokenCapacity * td.heads * td.keyWidth;
        V::GlobalTensor<float> dest;
        dest.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
        if (chunk.valueStart == 0) {
            const uint64_t off = row * td.keyWidth;
            Store(dest[off], steps[i * stride], td.keyWidth);
            Store(dest[nKey + off], Row(1), td.keyWidth);
            Store(dest[2 * nKey + off], Row(3), td.keyWidth);
            Store(dest[3 * nKey + off], Row(5), td.keyWidth);
        }
        Store(dest[4 * nKey + row * td.valueWidth + chunk.valueStart], Row(6), ValueCount(chunk));
        Complete<V::HardEvent::MTE3_V>();
    }
#endif

protected:
    __aicore__ inline bool Has(Flag flag) const { return (td.flags & flag) != 0; }
    __aicore__ inline V::LocalTensor<float> Row(uint32_t index) const { return rowStorage[index * MaxKey]; }
    __aicore__ inline static void VecDone() { V::PipeBarrier<PIPE_V>(); }

    template <typename Scalar>
    __aicore__ inline void Load(V::LocalTensor<float> local, const V::GlobalTensor<Scalar>& src,
                                  uint64_t offset, uint32_t width)
    {
        // A previous VF can still own the destination even with a V-pipe barrier.
        if constexpr (__is_same(Scalar, float)) {
            if (width % Alignment != 0) {
                V::Duplicate(local, 0.0f, AlignWidth(width));
            }
        }
        Complete<V::HardEvent::V_MTE2>();
        constexpr uint32_t lanesPerBlock = 32 / sizeof(Scalar);
        const uint8_t padding = (lanesPerBlock - width % lanesPerBlock) % lanesPerBlock;
        const V::DataCopyExtParams copy(1, width * sizeof(Scalar), 0, 0, 0);
        const V::DataCopyPadExtParams<Scalar> zeroPadding(true, 0, padding, 0);
        auto bytes = Row(0).template ReinterpretCast<Scalar>();
        if constexpr (__is_same(Scalar, float)) {
            V::DataCopyPad(local, src[offset], copy, zeroPadding);
            Complete<V::HardEvent::MTE2_V>();
        } else {
            V::DataCopyPad(bytes, src[offset], copy, zeroPadding);
            Complete<V::HardEvent::MTE2_V>();
            V::Cast(local, bytes, V::RoundMode::CAST_NONE, AlignWidth(width));
            VecDone();
        }
    }

    __aicore__ inline static void Store(V::GlobalTensor<float> target, V::LocalTensor<float> src,
                                        uint32_t width)
    {
        Complete<V::HardEvent::V_MTE3>();
        V::DataCopyPad(target, src, V::DataCopyExtParams(1, width * sizeof(float), 0, 0, 0));
    }

    __aicore__ inline void NormalizeRow(V::LocalTensor<float> row)
    {
        V::VF_CALL<NormalizeVf>(reinterpret_cast<__ubuf__ float*>(row.GetPhyAddr()), td.keyWidth);
        VecDone();
    }

    __aicore__ inline static void Sigmoid(V::LocalTensor<float> x, V::LocalTensor<float> work,
                                         uint32_t count)
    {
        V::Muls(work, x, -1.0f, count);
        VecDone();
        V::Exp(work, work, count);
        VecDone();
        V::Adds(work, work, 1.0f, count);
        VecDone();
        V::Reciprocal(x, work, count);
        VecDone();
    }

    __aicore__ inline void ActivateGate(V::LocalTensor<float> logStep, float logAlpha, uint32_t count)
    {
        auto* row = reinterpret_cast<__ubuf__ float*>(logStep.GetPhyAddr());
        if (Has(BoundedGate)) {
            V::VF_CALL<ActivateGateVf<true>>(row, count, logAlpha, td.lowerBound);
        } else {
            V::VF_CALL<ActivateGateVf<false>>(row, count, logAlpha, 0.0f);
        }
        VecDone();
    }

    __aicore__ inline uint32_t ValueCount(const ChunkLocation& chunk) const
    {
        const uint32_t remainder = td.valueWidth - chunk.valueStart;
#if defined(GDN2_DIRECT_STAGE_3)
        return remainder < 16 ? remainder : 16;
#else
        return remainder < td.valueTile ? remainder : td.valueTile;
#endif
    }

    const TilingData& td;
    uint32_t stride;
    V::LocalTensor<float> steps, prefix, suffix, rowStorage;
    V::GlobalTensor<Main> qGlobal, kGlobal, vGlobal, eraseGlobal, writeGlobal;
    V::GlobalTensor<Gate> gGlobal;
    V::GlobalTensor<float> aLogGlobal, biasGlobal;
};

} // namespace Gdn2Forward
#endif
