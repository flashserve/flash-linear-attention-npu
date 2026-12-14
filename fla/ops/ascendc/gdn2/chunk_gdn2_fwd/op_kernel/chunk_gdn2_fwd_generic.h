/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include "chunk_gdn2_fwd_generic_plan.h"
#include "chunk_gdn2_fwd_struct.h"

namespace Gdn2Forward {

struct GenericArgs {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR g;
    GM_ADDR b;
    GM_ADDR w;
    GM_ADDR aLog;
    GM_ADDR bias;
    GM_ADDR cu;
    GM_ADDR chunkOffsets;
    GM_ADDR initial;
    GM_ADDR outputs[16];
    GM_ADDR workspace;
};

template <typename DataT>
class GenericForward {
    using FpRow = AscendC::LocalTensor<float>;
    static constexpr uint32_t C = kGenericRows;
    static constexpr uint32_t Row = kGenericMaxWidth;
    enum Output : uint32_t {
        Gk, Aqk, Akk, W, U, Qg, Kg, QgScaled, QHat, KHat, QRstd, KRstd,
        Attn, Final, Delta, H,
    };

public:
    __aicore__ inline void Run(const GenericArgs &args, const ChunkGdn2FwdTilingData &t)
    {
        t_ = t;
        K_ = t.headDim;
        V_ = t.valueDim;
        const uint32_t core = AscendC::GetBlockIdx();
        const uint32_t width = K_ > V_ ? K_ : V_;
        // Two chunk payloads, two CxC matrices, and fixed row temporaries.
        pipe_.InitBuffer(ub_, (2*C*width + 2*C*C + 12*Row) * sizeof(float));
        auto local = ub_.Get<float>();
        first_ = local;
        second_ = local[C*width];
        aqk_ = local[2*C*width];
        inverse_ = aqk_[C*C];
        scratch_ = inverse_[C*C];

        Bind(q_, args.q); Bind(k_, args.k); Bind(v_, args.v);
        Bind(g_, args.g); Bind(b_, args.b); Bind(w_, args.w);
        Bind(aLog_, args.aLog); Bind(bias_, args.bias);
        Bind(initial_, args.initial);
        Bind(cu_, args.cu); Bind(offsets_, args.chunkOffsets);
        Bind(gkOut_, args.outputs[Gk]); Bind(final_, args.outputs[Final]);
        Bind(qRstd_, args.outputs[QRstd]); Bind(kRstd_, args.outputs[KRstd]);
        const uint32_t ids[] = {Aqk, Akk, W, U, Qg, Kg, QHat, KHat, Attn, Delta, H};
        for (auto id : ids) {
            Bind(out_[id], args.outputs[id]);
        }
        auto *work = reinterpret_cast<__gm__ float *>(args.workspace) +
                     core * GenericWorkFloats(K_, V_);
        workX_.SetGlobalBuffer(work);
        workQg_.SetGlobalBuffer(work + C*K_);
        workKg_.SetGlobalBuffer(work + 2*C*K_);
        workDelta_.SetGlobalBuffer(work + 3*C*K_);
        state_.SetGlobalBuffer(work + 3*C*K_ + C*V_);
        const uint64_t total = static_cast<uint64_t>(t.seqNum)*t.valueHeadNum;
        for (uint64_t index = core; index < total; index += t.usedCoreNum) {
            RunSequence(index);
        }
    }

private:
    template <class T>
    __aicore__ inline void Bind(AscendC::GlobalTensor<T> &tensor, GM_ADDR addr)
    {
        tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(addr));
    }

    template <AscendC::HardEvent Event>
    __aicore__ inline void Sync()
    {
        auto id = pipe_.FetchEventID(Event);
        AscendC::SetFlag<Event>(id);
        AscendC::WaitFlag<Event>(id);
    }

    __aicore__ inline void VectorBarrier()
    {
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool OutputEnabled(uint32_t id) const
    {
        return (t_.outputMask & (1U<<id)) != 0;
    }

    __aicore__ inline FpRow Scratch(uint32_t row)
    {
        return scratch_[row*Row];
    }

    template <typename T>
    __aicore__ inline void Load(FpRow dst, const AscendC::GlobalTensor<T> &src,
                                uint64_t offset, uint32_t size)
    {
        Sync<AscendC::HardEvent::V_MTE2>();
        if constexpr (std::is_same_v<T, float>) {
            AscendC::DataCopy(dst, src[offset], size);
            Sync<AscendC::HardEvent::MTE2_V>();
        } else {
            auto tmp = Scratch(11).template ReinterpretCast<T>();
            AscendC::DataCopy(tmp, src[offset], size);
            Sync<AscendC::HardEvent::MTE2_V>();
            AscendC::Cast(dst, tmp, AscendC::RoundMode::CAST_NONE, size);
            VectorBarrier();
            Sync<AscendC::HardEvent::V_MTE2>();
        }
    }

    template <typename T>
    __aicore__ inline void Store(const AscendC::GlobalTensor<T> &dst, uint64_t offset,
                                 FpRow src, uint32_t size)
    {
        if constexpr (std::is_same_v<T, float>) {
            Sync<AscendC::HardEvent::V_MTE3>();
            if (size == 1) {
                AscendC::DataCopyPad(dst[offset], src,
                    AscendC::DataCopyExtParams{1, sizeof(float), 0, 0, 0});
            } else {
                AscendC::DataCopy(dst[offset], src, size);
            }
        } else {
            auto tmp = Scratch(11).template ReinterpretCast<T>();
            AscendC::Cast(tmp, src, AscendC::RoundMode::CAST_RINT, size);
            Sync<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopy(dst[offset], tmp, size);
        }
        Sync<AscendC::HardEvent::MTE3_V>();
        Sync<AscendC::HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void Export(Output id, uint64_t offset, FpRow src, uint32_t size)
    {
        if (OutputEnabled(id)) {
            Store(out_[id], offset, src, size);
        }
    }

    __aicore__ inline void Zero(FpRow dst, uint32_t size)
    {
        AscendC::Duplicate(dst, 0.0f, size);
        VectorBarrier();
    }

    __aicore__ inline void Axpy(FpRow dst, FpRow src, float scale, uint32_t size)
    {
        // Keep the scratch separate from both source and destination.
        auto tmp = Scratch(10);
        AscendC::Muls(tmp, src, scale, size);
        VectorBarrier();
        AscendC::Add(dst, dst, tmp, size);
        VectorBarrier();
    }

    __aicore__ inline float Dot(FpRow lhs, FpRow rhs)
    {
        auto product = Scratch(8);
        auto result = Scratch(7);
        AscendC::Mul(product, lhs, rhs, K_);
        VectorBarrier();
        AscendC::ReduceSum(result, product, Scratch(9), K_);
        Sync<AscendC::HardEvent::V_S>();
        return result.GetValue(0);
    }

    __aicore__ inline void Normalize(FpRow row, bool isQuery, uint64_t index)
    {
        if (!t_.normalizeQk) {
            if (ownQk_ && OutputEnabled(isQuery?QRstd:KRstd)) {
                auto scalar = Scratch(7);
                AscendC::Duplicate(scalar, 1.0f, 1);
                Store(isQuery?qRstd_:kRstd_, index, scalar, 1);
            }
            return;
        }
        const float sum = Dot(row, row) + t_.epsilon;
        auto scalar = Scratch(7);
        AscendC::Duplicate(scalar, sum, 1);
        VectorBarrier();
        AscendC::Sqrt(scalar, scalar, 1);
        Sync<AscendC::HardEvent::V_S>();
        const float rstd = 1.0f / scalar.GetValue(0);
        AscendC::Muls(row, row, rstd, K_);
        VectorBarrier();
        if (ownQk_ && OutputEnabled(isQuery?QRstd:KRstd)) {
            AscendC::Duplicate(scalar, rstd, 1);
            Store(isQuery?qRstd_:kRstd_, index, scalar, 1);
        }
    }

    __aicore__ inline float GateCoefficient()
    {
        if (!t_.hasALog) {
            return 1.0f;
        }
        auto scalar = Scratch(7);
        AscendC::DataCopyPad(scalar, aLog_[hv_],
            AscendC::DataCopyExtParams{1, sizeof(float), 0, 0, 0},
            AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        Sync<AscendC::HardEvent::MTE2_V>();
        AscendC::Exp(scalar, scalar, 1);
        Sync<AscendC::HardEvent::V_S>();
        return scalar.GetValue(0);
    }

    __aicore__ inline void ActivateGate(FpRow row, float coefficient)
    {
        if (t_.gateMode == 0) {
            return;
        }
        if (t_.hasDtBias) {
            Load(Scratch(1), bias_, hv_*K_, K_);
            AscendC::Add(row, row, Scratch(1), K_);
            VectorBarrier();
        }
        auto tmp = Scratch(1);
        auto denom = Scratch(2);
        if (t_.gateMode == 2) {
            AscendC::Muls(tmp, row, -coefficient, K_);
            VectorBarrier();
            AscendC::Mins(tmp, tmp, 88.0f, K_);
            VectorBarrier();
            AscendC::Exp(tmp, tmp, K_);
            VectorBarrier();
            AscendC::Adds(tmp, tmp, 1.0f, K_);
            AscendC::Duplicate(row, t_.lowerBound, K_);
            VectorBarrier();
            AscendC::Div(row, row, tmp, K_);
            VectorBarrier();
            return;
        }
        auto residual = Scratch(3);
        AscendC::Abs(tmp, row, K_);
        VectorBarrier();
        AscendC::Muls(tmp, tmp, -1.0f, K_);
        VectorBarrier();
        AscendC::Exp(tmp, tmp, K_);
        VectorBarrier();
        AscendC::Adds(denom, tmp, 1.0f, K_);
        VectorBarrier();
        AscendC::Adds(residual, denom, -1.0f, K_);
        VectorBarrier();
        AscendC::Sub(residual, tmp, residual, K_);
        VectorBarrier();
        AscendC::Ln(tmp, denom, K_);
        AscendC::Maxs(row, row, 0.0f, K_);
        VectorBarrier();
        AscendC::Div(residual, residual, denom, K_);
        VectorBarrier();
        AscendC::Add(tmp, tmp, residual, K_);
        VectorBarrier();
        AscendC::Add(row, row, tmp, K_);
        VectorBarrier();
        AscendC::Muls(row, row, -coefficient, K_);
        VectorBarrier();
    }

    __aicore__ inline void RunSequence(uint64_t work)
    {
        const uint32_t seq = work / t_.valueHeadNum;
        hv_ = work % t_.valueHeadNum;
        uint32_t group = t_.valueHeadNum / t_.qkHeadNum;
        ownQk_ = hv_ % group == 0;
        uint32_t hk = hv_ / group;
        const uint32_t batch = t_.isVarLen ? 0 : seq;
        const uint32_t begin = t_.isVarLen ? cu_.GetValue(seq) : 0;
        const uint32_t end = t_.isVarLen ? cu_.GetValue(seq+1) : t_.seqLen;
        uint64_t chunk = t_.isVarLen ? offsets_.GetValue(seq) : batch*t_.totalChunks;
        keyBase_ = (static_cast<uint64_t>(batch)*t_.qkHeadNum+hk)*t_.seqLen;
        valueBase_ = (static_cast<uint64_t>(batch)*t_.valueHeadNum+hv_)*t_.seqLen;
        attnBase_ = static_cast<uint64_t>(batch)*t_.seqLen*t_.valueHeadNum+hv_;
        const uint64_t stateBase = work*K_*V_;
        if (begin < end || OutputEnabled(Final)) {
            InitializeState(stateBase);
        }
        const float gate = begin < end ? GateCoefficient() : 1.0f;
        for (uint32_t start = begin; start < end; ++chunk) {
            start_ = start;
            rows_ = end-start < C ? end-start : C;
            SaveState(H, (chunk*t_.valueHeadNum+hv_)*K_*V_);
            PrepareScores(gate);
            SolveRhs();
            OutputRows();
            UpdateState();
            start += rows_;
        }
        SaveState(Final, stateBase);
        if (t_.isVarLen && seq+1 == t_.seqNum && end < t_.seqLen) {
            ClearTail(end);
        }
    }

    __aicore__ inline void InitializeState(uint64_t offset)
    {
        auto row = Scratch(0);
        Zero(row, V_);
        for (uint32_t d = 0; d < K_; ++d) {
            if (t_.hasInitialState) {
                Load(row, initial_, offset+d*V_, V_);
            }
            Store(state_, d*V_, row, V_);
        }
    }

    __aicore__ inline void SaveState(Output id, uint64_t offset)
    {
        if (!OutputEnabled(id)) {
            return;
        }
        auto row = Scratch(0);
        for (uint32_t d = 0; d < K_; ++d) {
            Load(row, state_, d*V_, V_);
            if (id == Final) {
                Store(final_, offset+d*V_, row, V_);
            } else {
                Store(out_[H], offset+d*V_, row, V_);
            }
        }
    }

    // Public saved matrices remain head-major; only source reads change.
    __aicore__ inline uint64_t InputRow(uint64_t row, uint32_t heads) const
    {
        if (!t_.inputSequenceMajor) return row;
        const uint64_t bh = row / t_.seqLen;
        return (bh / heads * t_.seqLen + row % t_.seqLen) * heads + bh % heads;
    }

    __aicore__ inline void PrepareScores(float gate)
    {
        auto prefix = Scratch(4);
        auto q = Scratch(5);
        auto erase = Scratch(6);
        auto tmp = Scratch(0);
        Zero(prefix, K_);
        for (uint32_t i = 0; i < rows_; ++i) {
            const uint64_t qk = keyBase_+start_+i;
            const uint64_t tok = valueBase_+start_+i;
            auto key = first_[i*K_];
            auto g = second_[i*K_];
            Load(key, k_, InputRow(qk, t_.qkHeadNum)*K_, K_);
            Normalize(key, false, qk);
            if (ownQk_) {
                Export(KHat, qk*K_, key, K_);
            }
            Load(g, g_, InputRow(tok, t_.valueHeadNum)*K_, K_);
            ActivateGate(g, gate);
            AscendC::Add(prefix, prefix, g, K_);
            VectorBarrier();
            if (OutputEnabled(Gk)) {
                AscendC::Muls(tmp, prefix, t_.useExp2?1.4426950408889634f:1.0f, K_);
                Store(gkOut_, tok*K_, tmp, K_);
            }
        }
        // The exclusive suffix uses its own scan, even when the prefix has reset values.
        Zero(prefix, K_);
        for (uint32_t i = rows_; i > 0; --i) {
            const uint32_t row = i-1;
            AscendC::Exp(tmp, prefix, K_);
            VectorBarrier();
            AscendC::Mul(tmp, tmp, first_[row*K_], K_);
            VectorBarrier();
            Store(workKg_, row*K_, tmp, K_);
            Export(Kg, (valueBase_+start_+row)*K_, tmp, K_);
            AscendC::Add(prefix, prefix, second_[row*K_], K_);
            VectorBarrier();
        }
        // Keep exp(total g) in an exclusive row until the state update.
        AscendC::Exp(Scratch(3), prefix, K_);
        VectorBarrier();
        Zero(prefix, K_);
        for (uint32_t i = 0; i < rows_; ++i) {
            const uint64_t qk = keyBase_+start_+i;
            const uint64_t tok = valueBase_+start_+i;
            Load(q, q_, InputRow(qk, t_.qkHeadNum)*K_, K_);
            Normalize(q, true, qk);
            if (ownQk_) {
                Export(QHat, qk*K_, q, K_);
            }
            Load(erase, b_, InputRow(tok, t_.valueHeadNum)*K_, K_);
            AscendC::Mul(erase, erase, first_[i*K_], K_);
            AscendC::Add(prefix, prefix, second_[i*K_], K_);
            VectorBarrier();
            AscendC::Exp(tmp, prefix, K_);
            VectorBarrier();
            AscendC::Mul(Scratch(1), tmp, q, K_);
            AscendC::Mul(Scratch(2), tmp, erase, K_);
            VectorBarrier();
            Store(workQg_, i*K_, Scratch(1), K_);
            Store(workX_, i*K_, Scratch(2), K_);
            Export(Qg, tok*K_, Scratch(1), K_);
            ScoreRow(i, q, erase);
        }
    }

    __aicore__ inline void ScoreRow(uint32_t i, FpRow q, FpRow erase)
    {
        auto interval = Scratch(0);
        auto key = Scratch(1);
        auto lower = Scratch(2);
        auto score = aqk_[i*C];
        auto inv = inverse_[i*C];
        Zero(interval, K_);
        Zero(score, C);
        Zero(inv, C);
        Sync<AscendC::HardEvent::V_S>();
        for (uint32_t col = i+1; col > 0; --col) {
            const uint32_t j = col-1;
            AscendC::Exp(key, interval, K_);
            VectorBarrier();
            AscendC::Mul(key, key, first_[j*K_], K_);
            VectorBarrier();
            float aq = t_.scale==0.0f ? 0.0f : t_.scale*Dot(q, key);
            float ak = i==j ? 0.0f : Dot(erase, key);
            score.SetValue(j, aq);
            lower.SetValue(j, ak);
            AscendC::Add(interval, interval, second_[j*K_], K_);
            VectorBarrier();
        }
        Sync<AscendC::HardEvent::S_V>();
        for (uint32_t j = 0; j < i; ++j) {
            Axpy(inv, inverse_[j*C], -lower.GetValue(j), C);
        }
        Sync<AscendC::HardEvent::V_S>();
        inv.SetValue(i, 1.0f);
        Sync<AscendC::HardEvent::S_V>();
        const uint64_t pos = (valueBase_+start_+i)*C;
        Export(Aqk, pos, score, C);
        Export(Akk, pos, inv, C);
    }

    __aicore__ inline void SolveRhs()
    {
        // Key and increment payloads have no consumers after PrepareScores.
        for (uint32_t row = 0; row < rows_; ++row) {
            const uint64_t tok = valueBase_+start_+row;
            Load(first_[row*K_], workX_, row*K_, K_);
            Load(second_[row*V_], v_, InputRow(tok, t_.valueHeadNum)*V_, V_);
            Load(Scratch(0), w_, InputRow(tok, t_.valueHeadNum)*V_, V_);
            AscendC::Mul(second_[row*V_], second_[row*V_], Scratch(0), V_);
            VectorBarrier();
        }
        for (uint32_t i = 0; i < rows_; ++i) {
            auto weights = Scratch(4);
            auto values = Scratch(5);
            Zero(weights, K_);
            Zero(values, V_);
            auto inv = inverse_[i*C];
            Sync<AscendC::HardEvent::V_S>();
            for (uint32_t j = 0; j <= i; ++j) {
                const float a = inv.GetValue(j);
                Axpy(weights, first_[j*K_], a, K_);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
                if constexpr (std::is_same_v<DataT, float>) {
                    // Form each adjacent pair of terms before adding it to U.
                    // Reduces the longest FP32 dependency chain from n to
                    // ceil(n / 2) + 1. Scratch(6) is free until projection.
                    auto pair = Scratch(6);
                    if ((j & 1U) == 0) {
                        AscendC::Muls(pair, second_[j*V_], a, V_);
                        VectorBarrier();
                    } else {
                        Axpy(pair, second_[j*V_], a, V_);
                    }
                    if ((j & 1U) != 0 || j == i) {
                        AscendC::Add(values, values, pair, V_);
                        VectorBarrier();
                    }
                } else {
#endif
                    Axpy(values, second_[j*V_], a, V_);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
                }
#endif
            }
            const uint64_t tok = valueBase_+start_+i;
            Export(W, tok*K_, weights, K_);
            Export(U, tok*V_, values, V_);
            // delta = U - W @ h0. Accumulate the projection separately:
            // subtracting K small products from U one at a time rounds U K times.
            auto projection = Scratch(6);
            Zero(projection, V_);
            Sync<AscendC::HardEvent::V_S>();
            for (uint32_t d = 0; d < K_; ++d) {
                const float scale = weights.GetValue(d);
                Load(Scratch(0), state_, d*V_, V_);
                Axpy(projection, Scratch(0), scale, V_);
            }
            AscendC::Sub(values, values, projection, V_);
            VectorBarrier();
            Store(workDelta_, i*V_, values, V_);
            Export(Delta, tok*V_, values, V_);
        }
    }

    __aicore__ inline void OutputRows()
    {
        for (uint32_t i = 0; i < rows_; ++i) {
            Load(second_[i*V_], workDelta_, i*V_, V_);
        }
        for (uint32_t i = 0; i < rows_; ++i) {
            auto result = Scratch(5);
            Zero(result, V_);
            if (t_.scale != 0.0f) {
                auto q = Scratch(4);
                Load(q, workQg_, i*K_, K_);
                Sync<AscendC::HardEvent::MTE2_S>();
                for (uint32_t d = 0; d < K_; ++d) {
                    Load(Scratch(0), state_, d*V_, V_);
                    Axpy(result, Scratch(0), q.GetValue(d)*t_.scale, V_);
                }
                auto score = aqk_[i*C];
                Sync<AscendC::HardEvent::V_S>();
                for (uint32_t j = 0; j <= i; ++j) {
                    Axpy(result, second_[j*V_], score.GetValue(j), V_);
                }
            }
            Export(Attn, (attnBase_+static_cast<uint64_t>(start_+i)*t_.valueHeadNum)*V_,
                   result, V_);
        }
    }

    __aicore__ inline void UpdateState()
    {
        for (uint32_t i = 0; i < rows_; ++i) {
            Load(first_[i*K_], workKg_, i*K_, K_);
        }
        Sync<AscendC::HardEvent::MTE2_S>();
        Sync<AscendC::HardEvent::V_S>();
        auto row = Scratch(5);
        auto stateDecay = Scratch(3);
        for (uint32_t d = 0; d < K_; ++d) {
            Load(row, state_, d*V_, V_);
            AscendC::Muls(row, row, stateDecay.GetValue(d), V_);
            VectorBarrier();
            for (uint32_t i = 0; i < rows_; ++i) {
                Axpy(row, second_[i*V_], first_.GetValue(i*K_+d), V_);
            }
            Store(state_, d*V_, row, V_);
        }
    }

    __aicore__ inline void ClearTail(uint32_t end)
    {
        auto zero = Scratch(0);
        Zero(zero, Row);
        for (uint32_t i = end; i < t_.seqLen; ++i) {
            const uint64_t tok = valueBase_+i;
            if (OutputEnabled(Gk)) {
                Store(gkOut_, tok*K_, zero, K_);
            }
            Export(Aqk, tok*C, zero, C);
            Export(Akk, tok*C, zero, C);
            Export(W, tok*K_, zero, K_);
            Export(U, tok*V_, zero, V_);
            Export(Qg, tok*K_, zero, K_);
            Export(Kg, tok*K_, zero, K_);
            Export(Delta, tok*V_, zero, V_);
            Export(Attn, (attnBase_+static_cast<uint64_t>(i)*t_.valueHeadNum)*V_, zero, V_);
            if (ownQk_) {
                Export(QHat, (keyBase_+i)*K_, zero, K_);
                Export(KHat, (keyBase_+i)*K_, zero, K_);
                if (OutputEnabled(QRstd)) {
                    Store(qRstd_, keyBase_+i, zero, 1);
                }
                if (OutputEnabled(KRstd)) {
                    Store(kRstd_, keyBase_+i, zero, 1);
                }
            }
        }
    }

    ChunkGdn2FwdTilingData t_{};
    uint32_t K_{}, V_{}, hv_{}, start_{}, rows_{};
    uint64_t keyBase_{}, valueBase_{}, attnBase_{};
    bool ownQk_{};
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;
    FpRow first_, second_, aqk_, inverse_, scratch_;
    AscendC::GlobalTensor<DataT> q_, k_, v_, out_[16];
    AscendC::GlobalTensor<float> g_, b_, w_, aLog_, bias_, initial_, gkOut_, final_, qRstd_, kRstd_;
    AscendC::GlobalTensor<float> workX_, workQg_, workKg_, workDelta_, state_;
    AscendC::GlobalTensor<int64_t> cu_, offsets_;
};

} // namespace Gdn2Forward
