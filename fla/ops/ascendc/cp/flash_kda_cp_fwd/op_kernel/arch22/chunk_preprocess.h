#pragma once

#include "kernel_operator.h"

namespace KcpPreprocess {
constexpr uint32_t kDim = 128;
constexpr uint32_t kHalfDim = kDim / 2;
constexpr uint32_t kChunk = 64;
constexpr uint32_t kChunk32 = 32;
constexpr uint32_t kBetaStride = 8;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kEpsilon = 1.0e-6f;

struct RawWindow {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR g;
    GM_ADDR beta;
    GM_ADDR aLog;
    GM_ADDR bias;
    GM_ADDR qhat;
    GM_ADDR khat;
    GM_ADDR gate;
    GM_ADDR betaEff;
};

struct InputRows {
    uint64_t base;
    uint64_t rowStride;
    uint64_t featureStride;

    __aicore__ inline uint64_t At(uint32_t row, uint32_t column = 0) const
    {
        return base + row * rowStride + column * featureStride;
    }
};

__aicore__ inline InputRows ResolveRows(const uint64_t (*strides)[3], uint32_t input, uint32_t head,
                                      uint32_t token, uint32_t tokens, uint32_t width)
{
    if (strides == nullptr) {
        return {(uint64_t{head} * tokens + token) * width, width, 1};
    }
    const auto& axes = strides[input];
    return {head * axes[0] + token * axes[1], axes[1], axes[2]};
}

template<class T>
__aicore__ inline void ReadFeature(const AscendC::LocalTensor<T>& dst, const AscendC::GlobalTensor<T>& src,
                                   uint64_t offset, uint64_t stride, uint32_t count)
{
    constexpr uint64_t blockBytes = 32;
    const uint64_t address = reinterpret_cast<uint64_t>(src.GetPhyAddr()) + offset * sizeof(T);
    if (stride == 1 && address % blockBytes == 0 && count * sizeof(T) % blockBytes == 0) {
        AscendC::DataCopy(dst, src[offset], count);
        return;
    }
    for (uint32_t column = 0; column < count; ++column) {
        dst.SetValue(column, src.GetValue(offset + column * stride));
    }
}

template<>
__aicore__ inline void ReadFeature(const AscendC::LocalTensor<bfloat16_t>& dst,
                                   const AscendC::GlobalTensor<bfloat16_t>& src,
                                   uint64_t offset, uint64_t stride, uint32_t count)
{
    AscendC::GlobalTensor<uint16_t> sourceBits;
    const auto* bits = reinterpret_cast<__gm__ const uint16_t*>(src.GetPhyAddr());
    // SetGlobalBuffer takes a mutable pointer. ReadFeature only reads this view.
    sourceBits.SetGlobalBuffer(const_cast<__gm__ uint16_t*>(bits));
    ReadFeature(dst.template ReinterpretCast<uint16_t>(), sourceBits, offset, stride, count);
}

class Stage0 {
public:
    __aicore__ inline void Init(AscendC::TPipe& pipe)
    {
        pipe.InitBuffer(fp_, 7 * kDim * sizeof(float));
        pipe.InitBuffer(bf_, kDim * sizeof(bfloat16_t));
    }

    __aicore__ inline void Bind(const RawWindow& view, bool forward, uint32_t gateFlags = 3,
                                float lowerBound = -5.0f, bool useGate = true, GM_ADDR logSteps = nullptr,
                                bool useQkL2Norm = true, bool useBetaSigmoid = true)
    {
        if (forward) {
            q_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(view.q));
            qhat_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(view.qhat));
        }
        k_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(view.k));
        khat_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(view.khat));
        gateFp32_ = (gateFlags & 1U) != 0;
        betaFp32_ = (gateFlags & 2U) != 0;
        lowerBound_ = lowerBound;
        useGate_ = useGate;
        useQkL2Norm_ = useQkL2Norm;
        useBetaSigmoid_ = useBetaSigmoid;
        hasAlpha_ = view.aLog != nullptr;
        steps_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logSteps));
        saveSteps_ = logSteps != nullptr;
        hasBias_ = view.bias != nullptr;
        if (gateFp32_) {
            g_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(view.g));
        } else {
            gBf_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(view.g));
        }
        if (betaFp32_) {
            beta_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(view.beta));
        } else {
            betaBits_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(view.beta));
        }
        aLog_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(view.aLog));
        bias_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(view.bias));
        gate_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(view.gate));
        betaEff_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(view.betaEff));
    }

    __aicore__ inline void BindNormalization(GM_ADDR q, GM_ADDR k, uint64_t first)
    {
        qRstd_ = q;
        kRstd_ = k;
        baseToken_ = first;
    }

    // Bases express the first local token of the head. rowStride allows
    // native token-major BSND and the contiguous diagnostic layouts.
    template<bool wholeChunk = false>
    __aicore__ inline void PrepareWindow(uint64_t qkBase, uint64_t vBase, uint64_t outBase,
        uint32_t qkStride, uint32_t vStride, uint32_t rows, uint32_t head, uint32_t lane, bool forward)
    {
        const InputRows qk{qkBase * kDim, uint64_t{qkStride} * kDim, 1};
        const InputRows gate{vBase * kDim, uint64_t{vStride} * kDim, 1};
        const InputRows beta{vBase, vStride, 1};
        PrepareRows<wholeChunk>(qk, qk, gate, beta, outBase, rows, head, lane, forward);
    }

    template<bool wholeChunk = false>
    __aicore__ inline void PrepareRows(const InputRows& q, const InputRows& k, const InputRows& gate,
        const InputRows& beta, uint64_t outBase, uint32_t rows, uint32_t head, uint32_t lane, bool forward)
    {
        constexpr uint32_t cols = wholeChunk ? kDim : kHalfDim;
        const uint32_t col = wholeChunk ? 0 : lane * kHalfDim;
        if (useGate_) {
            InitGate(head, col, cols);
        }
        const uint32_t mid = (rows + 1) / 2;
        const uint32_t firstRow = wholeChunk || lane == 0 ? 0 : mid;
        const uint32_t lastRow = wholeChunk || lane != 0 ? rows : mid;
        auto running = fp_.Get<float>()[6 * kDim];
        AscendC::Duplicate(running, 0.0f, cols);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < rows; ++row) {
            Gate(running, gate.At(row, col), gate.featureStride, (outBase + row) * kDim + col, cols);
        }
        for (uint32_t row = firstRow; row < lastRow; ++row) {
            const uint64_t dst = (outBase + row) * kDim;
            if (forward) {
                PrepareFeature(q_, qhat_, q.At(row), q.featureStride, dst, qRstd_);
            }
            PrepareFeature(k_, khat_, k.At(row), k.featureStride, dst, kRstd_);
            Beta(beta.At(row), outBase + row);
        }
    }

    template<bool chunkPairs = false>
    __aicore__ inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR g, GM_ADDR beta, GM_ADDR aLog, GM_ADDR bias,
                               GM_ADDR meta, GM_ADDR qhat, GM_ADDR khat, GM_ADDR gate, GM_ADDR betaEff)
    {
        constexpr uint32_t chunkSize = chunkPairs ? kChunk32 : kChunk;
        constexpr uint32_t chunksPerGroup = chunkPairs ? 2 : 1;
        auto* settings = reinterpret_cast<__gm__ const int32_t*>(meta);
        const uint32_t tokens = settings[0];
        const uint32_t heads = settings[1];
        const uint32_t seqs = settings[2];
        const uint32_t groups = settings[3];
        const uint32_t lane = AscendC::GetSubBlockIdx();
        const uint32_t owner = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();

        AscendC::TPipe pipe;
        Init(pipe);
        Bind({q, k, g, beta, aLog, bias, qhat, khat, gate, betaEff}, true);

        for (uint32_t task = owner; task < seqs * heads; task += groups) {
            const uint32_t head = task % heads;
            const uint32_t seq = task / heads;
            const uint32_t start = settings[4 + seq];
            const uint32_t end = settings[5 + seq];
            for (uint32_t chunk = start + (chunkPairs ? lane * chunkSize : 0);
                 chunk < end; chunk += chunksPerGroup * chunkSize) {
                const uint32_t remaining = end - chunk;
                const uint32_t size = remaining < chunkSize ? remaining : chunkSize;
                const uint64_t base = static_cast<uint64_t>(head) * tokens + chunk;
                PrepareWindow<chunkPairs>(base, base, base, 1, 1, size, head, lane, true);
            }
        }
    }

private:
    __aicore__ inline void PrepareFeature(const AscendC::GlobalTensor<bfloat16_t>& input,
        const AscendC::GlobalTensor<bfloat16_t>& output, uint64_t src, uint64_t stride, uint64_t dst, GM_ADDR rstd)
    {
        auto bf = bf_.Get<bfloat16_t>();
        auto fp = fp_.Get<float>();
        auto squares = fp[kDim];
        auto temp = fp[2 * kDim];
        auto norm = fp[3 * kDim];
        ReadFeature(bf, input, src, stride, kDim);
        AscendC::PipeBarrier<PIPE_ALL>();
        if (!useQkL2Norm_) {
            AscendC::DataCopy(output[dst], bf, kDim);
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
        AscendC::Cast(fp, bf, AscendC::RoundMode::CAST_NONE, kDim);
        AscendC::Duplicate(norm, 0.0f, kBetaStride);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(squares, fp, fp, kDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceSum(norm, squares, temp, static_cast<int32_t>(kDim));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(norm, norm, kEpsilon, kBetaStride);
        AscendC::PipeBarrier<PIPE_V>();
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
        AscendC::Sqrt(norm, norm, kBetaStride);
        AscendC::Duplicate(temp, 1.0f, kBetaStride);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(norm, temp, norm, kBetaStride);
#else
        AscendC::Rsqrt(norm, norm, kBetaStride);
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
        if (rstd != nullptr) {
            AscendC::GlobalTensor<float> result;
            result.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rstd));
            AscendC::DataCopyPad(result[baseToken_ + dst / kDim], norm,
                                  AscendC::DataCopyExtParams{1, sizeof(float), 0, 0, 0});
        }
        AscendC::Muls(fp, fp, norm.GetValue(0), kDim);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(bf, fp, AscendC::RoundMode::CAST_RINT, kDim);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(output[dst], bf, kDim);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void InitGate(uint32_t head, uint32_t col, uint32_t cols)
    {
        auto fp = fp_.Get<float>();
        auto alpha = fp[4 * kDim];
        auto bias = fp[5 * kDim];
        if (hasBias_) {
            AscendC::DataCopy(bias, bias_[head * kDim + col], cols);
        } else {
            AscendC::Duplicate(bias, 0.0f, cols);
        }
        if (hasAlpha_) {
            AscendC::Duplicate(alpha, aLog_.GetValue(head), cols);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(alpha, alpha, cols);
        } else {
            AscendC::Duplicate(alpha, 1.0f, cols);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Sigmoid(const AscendC::LocalTensor<float>& row, uint32_t size)
    {
        AscendC::Muls(row, row, -1.0f, size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(row, row, size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(row, row, 1.0f, size);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
        auto ones = fp_.Get<float>()[3 * kDim];
        AscendC::Duplicate(ones, 1.0f, size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(row, ones, row, size);
#else
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Reciprocal(row, row, size);
#endif
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Softplus(const AscendC::LocalTensor<float>& x, uint32_t cols)
    {
        // max(x, 0) + log1p(exp(-abs(x))). The correction preserves small steps.
        auto fp = fp_.Get<float>();
        auto u = fp[kDim];
        auto sum = fp[2 * kDim];
        auto residual = fp[3 * kDim];
        AscendC::Abs(u, x, cols);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(u, u, -1.0f, cols);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(u, u, cols);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(sum, u, 1.0f, cols);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(residual, sum, -1.0f, cols);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(residual, u, residual, cols);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(residual, residual, sum, cols);
        AscendC::Ln(u, sum, cols);
        AscendC::Maxs(x, x, 0.0f, cols);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(u, u, residual, cols);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(x, x, u, cols);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Gate(const AscendC::LocalTensor<float>& running, uint64_t src, uint64_t stride,
                               uint64_t dst, uint32_t cols)
    {
        auto fp = fp_.Get<float>();
        auto alpha = fp[4 * kDim];
        auto bias = fp[5 * kDim];
        if (gateFp32_) {
            ReadFeature(fp, g_, src, stride, cols);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            auto bf = bf_.Get<bfloat16_t>();
            ReadFeature(bf, gBf_, src, stride, cols);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(fp, bf, AscendC::RoundMode::CAST_NONE, cols);
            AscendC::PipeBarrier<PIPE_V>();
        }
        float scale = kLog2e;
        if (useGate_) {
            AscendC::Add(fp, fp, bias, cols);
            AscendC::PipeBarrier<PIPE_V>();
            if (lowerBound_ == 0.0f) {
                Softplus(fp, cols);
                AscendC::Mul(fp, fp, alpha, cols);
                scale = -kLog2e;
            } else {
                AscendC::Mul(fp, fp, alpha, cols);
                AscendC::PipeBarrier<PIPE_V>();
                Sigmoid(fp, cols);
                scale = lowerBound_ * kLog2e;
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Muls(fp, fp, scale, cols);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(running, running, fp, cols);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gate_[dst], running, cols);
        if (saveSteps_) {
            AscendC::DataCopy(steps_[dst], fp, cols);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Beta(uint64_t src, uint64_t dst)
    {
        auto fp = fp_.Get<float>();
        float raw;
        if (betaFp32_) {
            raw = beta_.GetValue(src);
        } else {
            // BF16 occupies the upper 16 bits of its exact FP32 representation.
            union { uint32_t bits; float value; } fp32{static_cast<uint32_t>(betaBits_.GetValue(src)) << 16};
            raw = fp32.value;
        }
        AscendC::Duplicate(fp, raw, kBetaStride);
        if (useBetaSigmoid_) {
            AscendC::PipeBarrier<PIPE_V>();
            Sigmoid(fp, kBetaStride);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        // The check output pads each scalar to its own DMA block.
        AscendC::DataCopy(betaEff_[dst * kBetaStride], fp, kBetaStride);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::TBuf<AscendC::TPosition::VECCALC> fp_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bf_;
    float lowerBound_ = -5.0f;
    AscendC::GlobalTensor<bfloat16_t> q_, k_, qhat_, khat_;
    AscendC::GlobalTensor<bfloat16_t> gBf_;
    AscendC::GlobalTensor<uint16_t> betaBits_;
    AscendC::GlobalTensor<float> g_, beta_, aLog_, bias_, gate_, betaEff_, steps_;
    bool gateFp32_, betaFp32_, hasBias_, hasAlpha_, useGate_, saveSteps_;
    bool useQkL2Norm_, useBetaSigmoid_;
    GM_ADDR qRstd_ = nullptr;
    GM_ADDR kRstd_ = nullptr;
    uint64_t baseToken_ = 0;
};
} // namespace KcpPreprocess
