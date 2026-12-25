// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_FLASHGDN_PIPE_VEC_H
#define FLA_FLASHGDN_PIPE_VEC_H

namespace FlashGdn {
namespace Stream32 {
#if defined(__DAV_C220_VEC__)
using namespace AscendC;

// 每个 AIV 独立准备一个 chunk/value head；Job 中的源指针已定位到该头首行。
// UB [0,195584) 独占。双流的解由 FinishSolve 确认写完并发布。
struct PrepareVec {
    static constexpr uint32_t GPad = 0, BPad = 1024, Prefix = 2048;
    static constexpr uint32_t G = 3072, Beta = 3200, ExpG = 3328;
    static constexpr uint32_t Factor = 3456, Residual = 3584, Broadcast = 3712;
    static constexpr uint32_t TokenIndex = 4736, GateRows = 4864, Input = 5120, Fp = 13312, Output = 29696;
    static constexpr uint32_t Kk = 31744, Qk = 35840, Delta = 39936, Work = 44032;
    static constexpr uint32_t X = 48128, Packed = 53248, PackedIndex = 55552;
    static constexpr uint32_t Coeff = 57856, Eye = 76288, GammaEye = 80384;
    static constexpr uint32_t Strict = 81408, Causal = 85504, MatrixTmp = 89600;
    // 保留 Input 供 K、短 stride 标量暂存及后续 L 舍入；V/Q 原始 BF16 独立存放。
    static constexpr uint32_t VInput = MatrixTmp + 32 * 128 * sizeof(float);
    static constexpr uint32_t QInput = VInput + 32 * 128 * sizeof(bfloat16_t);
    // 各因子的 UB 偏移与 GM 记录一致。旧 Output 只用于注意力和解。
    static constexpr uint32_t FactorOut = QInput + 32 * 128 * sizeof(bfloat16_t);
    // 原始 K/Q 的 FP32 视图独立于每份任务重用的 Fp、Input 和门控输出。
    static constexpr uint32_t KFloat = FactorOut + GAMMA + 16 * 16 * sizeof(bfloat16_t);
    static constexpr uint32_t QFloat = KFloat + 32 * 128 * sizeof(float);
    static constexpr uint32_t QFactor = Broadcast;
    static constexpr uint32_t Columns = QFloat + 32 * 128 * sizeof(float);
    static constexpr uint32_t PairIndex = Columns + 6 * 1024;
    static constexpr uint32_t UbBytes = PairIndex + 256 * sizeof(uint32_t);
    static_assert(G + 128 == Beta && Beta + 128 == ExpG && ExpG + 128 == Factor);
    static_assert(Factor + 128 == Residual && Residual + 128 == QFactor && QFactor + 128 <= TokenIndex);
    static_assert(Output + 1024 * sizeof(bfloat16_t) <= Kk);
    static_assert(GammaEye + 256 * sizeof(float) <= Strict);
    static_assert(KFloat == 155648 && PairIndex == 194560 && UbBytes == 195584);
    static_assert(QG == 8192 && VB == 2 * QG && KRES == 3 * QG && GAMMA == 4 * QG);
    static_assert(FactorOut % 32 == 0);
    static_assert(Input + 32 * 128 * sizeof(bfloat16_t) <= Fp);
    static_assert(MatrixTmp + 32 * 128 * sizeof(float) <= VInput);
    static_assert(VInput + 32 * 128 * sizeof(bfloat16_t) <= QInput);
    static_assert(UbBytes <= 192 * 1024);
    static constexpr uint32_t PackedCount = 576;
    // 对每个 AIV，缓存在上次完整求解后有效。输入步长来自本次调用固定的布局。
    DeviceAddress prevScore = nullptr, prevQ = nullptr, prevK = nullptr;
    uint32_t prevValid = 0;
    DeviceAddress mateG = nullptr, mateBeta = nullptr;
    static constexpr uint32_t OddIndex = GateRows + 128;
    static_assert(OddIndex + 128 <= Input);

    template <class T>
    __aicore__ inline LocalTensor<T> Ub(uint32_t bytes, uint32_t elements = 1)
    {
        return LocalTensor<T>(TPosition::VECCALC, bytes, elements);
    }

    template <class T>
    __aicore__ inline GlobalTensor<T> Gm(GM_ADDR address)
    {
        GlobalTensor<T> result;
        result.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(address));
        return result;
    }

    template <HardEvent Event>
    __aicore__ inline void Fence()
    {
        SetFlag<Event>(EVENT_ID0);
        WaitFlag<Event>(EVENT_ID0);
    }

    __aicore__ inline void Init(uint32_t heads = 0)
    {
        auto tokenIndex = Ub<int32_t>(TokenIndex, 32);
        CreateVecIndex(tokenIndex, int32_t{0}, 32);
        auto index = Ub<uint32_t>(PackedIndex, PackedCount);
        auto eye = Ub<float>(Eye, 1024);
        auto gamma = Ub<float>(GammaEye, 256);
        auto strict = Ub<uint32_t>(Strict, 1024);
        auto causal = Ub<uint32_t>(Causal, 1024);
        Duplicate(index, uint32_t{0}, PackedCount);
        Duplicate(eye, 0.0f, 1024);
        Duplicate(gamma, 0.0f, 256);
        Duplicate(strict, uint32_t{0}, 1024);
        Duplicate(causal, uint32_t{0}, 1024);
        PipeBarrier<PIPE_V>();
        // 保存 0..31，后续只发 Vector 指令生成字节偏移，不在热循环用 Scalar 重写索引。
        Muls(Ub<int32_t>(GateRows, 32), tokenIndex, int32_t{1}, 32);
        PipeBarrier<PIPE_V>();
        Muls(tokenIndex, tokenIndex, int32_t{32}, 32);
        PipeBarrier<PIPE_V>();
        Adds(Ub<int32_t>(OddIndex, 32), tokenIndex, int32_t{4}, 32);
        PipeBarrier<PIPE_V>();
        if (heads > 1 && heads < 128 / sizeof(float)) {
            // 两列连续读时每行 8 项按偶、奇交替。只在初始化时计算索引。
            auto steps = Ub<int32_t>(Fp, 32);
            auto pairs = Ub<int32_t>(PairIndex, 256);
            Muls(steps, Ub<int32_t>(GateRows, 32), static_cast<int32_t>(heads * sizeof(float)), 32);
            PipeBarrier<PIPE_V>();
            Brcb(pairs.template ReinterpretCast<float>(), steps.template ReinterpretCast<float>(), 4, {1, 8});
            PipeBarrier<PIPE_V>();
            uint64_t odd[2] = {0xaaaaaaaaaaaaaaaaULL, 0};
            Adds(pairs, pairs, int32_t{4}, odd, 4, {1, 1, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        // 每个主元下方的系数补到 8 行，直接供 Brcb 和 MulAddDst 消费。
        uint32_t first = 0;
        Fence<HardEvent::V_S>();
        for (uint32_t k = 1; k < 31; ++k) {
            for (uint32_t row = k + 1; row < 32; ++row)
                index.SetValue(first + row - k - 1, (row * 32 + k) * sizeof(float));
            first += (31 - k + 7) & ~7u;
        }
        Fence<HardEvent::S_V>();
        for (uint32_t row = 0; row < 32; ++row) {
            uint64_t diag[2] = {uint64_t{1} << row, 0};
            uint64_t lower[2] = {(uint64_t{1} << row) - 1, 0};
            uint64_t inclusive[2] = {(uint64_t{1} << (row + 1)) - 1, 0};
            Duplicate(eye[row * 32], 1.0f, diag, 1, 1, 4);
            if (row != 0) Duplicate(strict[row * 32], uint32_t{0xffffffff}, lower, 1, 1, 4);
            Duplicate(causal[row * 32], uint32_t{0xffffffff}, inclusive, 1, 1, 4);
        }
        for (uint32_t row = 0; row < 16; ++row) {
            uint64_t diag[2] = {uint64_t{1} << row, 0};
            Duplicate(gamma[row * 16], 1.0f, diag, 1, 1, 2);
        }
        PipeBarrier<PIPE_V>();
        ResetMask();
    }

    // 标量输入按 32B 填充行读入，可处理 token-major 和任意大步长。
    template <bool Pipelined = false, bool IsBeta = false>
    __aicore__ inline void LoadScalar(GM_ADDR pointer, uint64_t stride,
                                     uint32_t offset, uint32_t valid)
    {
        auto dst = Ub<float>(offset, 256);
        if constexpr (!Pipelined) Fence<HardEvent::V_MTE2>();
        // 标量行距短于 128 B 时，取连续包围区间，再从 UB 选出本头的 32 项。
        // 门控搬入分别占 Fp 前两个 4 KiB。与 QKV 分开，取值止于最后一个有效元素。
        if (valid == 32 && stride != 0 && stride < 128 / sizeof(float)) {
            constexpr uint32_t kRows = 32;
            constexpr uint32_t temp = Fp + (IsBeta ? 4096 : 0);
            constexpr uint32_t indices = Fp + 8192;
            static_assert(temp + kRows * 128 <= indices && indices + 2 * kRows * sizeof(float) <= Output);
            auto span = Ub<float>(temp, kRows * 32);
            auto index = Ub<int32_t>(indices, kRows);
            auto values = Ub<float>(indices + kRows * sizeof(int32_t), kRows);
            const uint32_t step = static_cast<uint32_t>(stride) * sizeof(float);
            const DataCopyExtParams copy{1, static_cast<uint32_t>((kRows - 1) * step + sizeof(float)), 0, 0, 0};
            const DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            DataCopyPad(span, Gm<float>(pointer), copy, pad);
            Muls(index, Ub<int32_t>(GateRows, kRows), static_cast<int32_t>(step), kRows);
            PipeBarrier<PIPE_V>();
            Fence<HardEvent::MTE2_V>();
            Gather(values, span, index.template ReinterpretCast<uint32_t>(), 0, kRows);
            PipeBarrier<PIPE_V>();
            Brcb(dst, values, 4, {1, 8});
            PipeBarrier<PIPE_V>();
            return;
        }
        if (valid < 32) {
            Duplicate(dst[valid * 8], 0.0f, (32 - valid) * 8);
            Fence<HardEvent::V_MTE2>();
        }
        if (valid != 0) {
            auto src = Gm<float>(pointer);
            const DataCopyPadExtParams<float> pad{true, 0, 7, 0.0f};
            if (stride != 0 && stride - 1 <= UINT32_MAX / sizeof(float)) {
                const DataCopyExtParams copy{static_cast<uint16_t>(valid), sizeof(float),
                    static_cast<uint32_t>((stride - 1) * sizeof(float)), 0, 0};
                DataCopyPad(dst, src, copy, pad);
            } else {
                const DataCopyExtParams copy{1, sizeof(float), 0, 0, 0};
                for (uint32_t row = 0; row < valid; ++row)
                    DataCopyPad(dst[row * 8], src[row * stride], copy, pad);
            }
        }
        Fence<HardEvent::MTE2_V>();
    }

    // 满块短行。每路只发一笔连续搬入，止于第 32 行的第二个相邻头。
    __aicore__ inline void LoadShortPair(const Job &j)
    {
        constexpr uint32_t span = 4096;
        static_assert(31 * 124 + 8 <= span && Fp + 2 * span <= Output);
        const uint32_t lane = j.gateLane * sizeof(float);
        auto gs = Ub<float>(Fp, 1024);
        auto bs = Ub<float>(Fp + span, 1024);
        const uint32_t bytes = static_cast<uint32_t>(j.gStride) * 31 * sizeof(float) + 8;
        const DataCopyExtParams copy{1, bytes, 0, 0, 0};
        const DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        DataCopyPad(gs, Gm<float>(j.g - lane), copy, pad);
        DataCopyPad(bs, Gm<float>(j.beta - lane), copy, pad);
        Fence<HardEvent::MTE2_V>();
        auto pairs = Ub<uint32_t>(PairIndex, 256);
        Gather(Ub<float>(GPad, 256), gs, pairs, 0, 256);
        Gather(Ub<float>(BPad, 256), bs, pairs, 0, 256);
        PipeBarrier<PIPE_V>();
        mateG = j.g - lane + (4 - lane);
        mateBeta = j.beta - lane + (4 - lane);
    }

    // 两个独立的 FP32 门控列同一笔读入，行内其余六个位置填零。
    __aicore__ inline void LoadGates(const Job &j)
    {
        auto gp = Ub<float>(GPad, 256);
        auto bp = Ub<float>(BPad, 256);
        if (j.valid < 32) {
            Duplicate(gp[j.valid * 8], 0.0f, (32 - j.valid) * 8);
            Duplicate(bp[j.valid * 8], 0.0f, (32 - j.valid) * 8);
            Fence<HardEvent::V_MTE2>();
        }
        const uint32_t delta = j.gateLane * sizeof(float);
        const DataCopyPadExtParams<float> pad{true, 0, 6, 0.0f};
        const DataCopyExtParams copy{static_cast<uint16_t>(j.valid), 8,
            static_cast<uint32_t>((j.gStride - 2) * sizeof(float)), 0, 0};
        DataCopyPad(gp, Gm<float>(j.g - delta), copy, pad);
        DataCopyPad(bp, Gm<float>(j.beta - delta), copy, pad);
        Fence<HardEvent::MTE2_V>();
        mateG = j.g - delta + (4 - delta);
        mateBeta = j.beta - delta + (4 - delta);
    }

    __aicore__ inline void QueueMatrix(GM_ADDR pointer, uint64_t stride, uint32_t valid,
                                       uint32_t offset)
    {
        auto input = Ub<bfloat16_t>(offset, 4096);
        if (valid != 0) {
            auto src = Gm<bfloat16_t>(pointer);
            const DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
            if (stride >= 128 && stride - 128 <= UINT32_MAX / sizeof(bfloat16_t)) {
                const DataCopyExtParams copy{static_cast<uint16_t>(valid), 256,
                    static_cast<uint32_t>((stride - 128) * sizeof(bfloat16_t)), 0, 0};
                DataCopyPad(input, src, copy, pad);
            } else {
                const DataCopyExtParams copy{1, 256, 0, 0, 0};
                for (uint32_t row = 0; row < valid; ++row)
                    DataCopyPad(input[row * 128], src[row * stride], copy, pad);
            }
        }
    }

    __aicore__ inline void QueueQkv(const Job &j, bool hit)
    {
        const uint32_t valid = j.valid;
        // 先完成三份尾行清零，再连续下发全部搬运，首个 Cast 前只等待一次。
        if (valid < 32) {
            auto kInput = Ub<bfloat16_t>(Input, 4096);
            auto vInput = Ub<bfloat16_t>(VInput, 4096);
            auto qInput = Ub<bfloat16_t>(QInput, 4096);
            Duplicate(kInput[valid * 128].template ReinterpretCast<uint32_t>(),
                      uint32_t{0}, (32 - valid) * 64);
            Duplicate(vInput[valid * 128].template ReinterpretCast<uint32_t>(),
                      uint32_t{0}, (32 - valid) * 64);
            Duplicate(qInput[valid * 128].template ReinterpretCast<uint32_t>(),
                      uint32_t{0}, (32 - valid) * 64);
            Fence<HardEvent::V_MTE2>();
        }
        if (!hit) QueueMatrix(j.k, j.kStride, valid, Input);
        QueueMatrix(j.v, j.vStride, valid, VInput);
        if (!hit) QueueMatrix(j.q, j.qStride, valid, QInput);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ inline void CastMatrix(uint32_t offset, uint32_t dst = Fp)
    {
        Cast(Ub<float>(dst, 4096), Ub<bfloat16_t>(offset, 4096), RoundMode::CAST_NONE, 4096);
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t Offset>
    __aicore__ inline void ComputeFactor(LocalTensor<float> factor, uint32_t valid)
    {
        auto broadcast = factor;
        auto tmp = Ub<float>(MatrixTmp, 4096);
        constexpr uint32_t source = Offset == VB ? Fp : (Offset == QG ? QFloat : KFloat);
        for (uint32_t col = 0; col < 128; col += 64)
            Mul(tmp[col], Ub<float>(source, 4096)[col], broadcast, uint64_t{64}, uint8_t{32},
                {1, 1, 0, 16, 16, 1});
        // 仅 QG 使用 QInput 的 [0,3072) 字节，FP32 Q 缓存已就绪。
        if constexpr (Offset == QG) {
            const uint32_t last = valid == 0 ? 0 : valid - 1;
            Mul(Ub<float>(QInput, 256), Ub<float>(GammaEye, 256), Ub<float>(Columns + 2048, 256)[last * 8],
                uint64_t{64}, uint8_t{4}, {1, 1, 0, 8, 8, 0});
        }
        PipeBarrier<PIPE_V>();
        static_assert(Offset == NEGK || Offset == KRES || Offset == VB || Offset == QG);
        auto output = Ub<bfloat16_t>(FactorOut + Offset, 4096);
        Cast(output, tmp, RoundMode::CAST_RINT, 4096);
        if constexpr (Offset == QG)
            Cast(Ub<bfloat16_t>(QInput + 2048, 512), Ub<float>(QInput, 256), RoundMode::CAST_RINT, 256);
        PipeBarrier<PIPE_V>();
        if (valid < 32) {
            Duplicate(output[valid * 128].template ReinterpretCast<uint32_t>(),
                      uint32_t{0}, (32 - valid) * 64);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (Offset == QG) {
            // tmp 保留原 FP32 加权 Q。VB 已生成，Fp 和 VInput 到下一次输入前均可复用。
            auto rounded = Ub<float>(Fp, 4096);
            auto lo = Ub<bfloat16_t>(VInput, 4096);
            Cast(rounded, output, RoundMode::CAST_NONE, 4096);
            auto gamma = Ub<bfloat16_t>(QInput + 2048, 512);
            auto roundGamma = Ub<float>(QInput + 1024, 256);
            Cast(roundGamma, gamma, RoundMode::CAST_NONE, 256);
            PipeBarrier<PIPE_V>();
            Sub(tmp, tmp, rounded, 4096);
            Sub(roundGamma, Ub<float>(QInput, 256), roundGamma, 256);
            PipeBarrier<PIPE_V>();
            Cast(lo, tmp, RoundMode::CAST_RINT, 4096);
            Cast(gamma[256], roundGamma, RoundMode::CAST_RINT, 256);
            PipeBarrier<PIPE_V>();
            if (valid < 32) {
                Duplicate(lo[valid * 128].template ReinterpretCast<uint32_t>(),
                          uint32_t{0}, (32 - valid) * 64);
                PipeBarrier<PIPE_V>();
            }
        }
        // QG 高低位共用同一次就绪通知。
        constexpr event_t ready = static_cast<event_t>(Offset / QG);
        SetFlag<HardEvent::V_MTE3>(ready);
    }

    __aicore__ inline void BothKeys(uint32_t valid)
    {
        // 独立暂存，不改变输入和两次 FP32 乘。Fp 在临时门控列读完后、V 升型之前空闲。
        auto neg = Ub<float>(MatrixTmp, 4096);
        auto res = Ub<float>(Fp, 4096);
        auto k = Ub<float>(KFloat, 4096);
        for (uint32_t col = 0; col < 128; col += 64) {
            Mul(neg[col], k[col], Ub<float>(Columns + 3072, 256), uint64_t{64}, uint8_t{32},
                {1, 1, 0, 16, 16, 1});
            Mul(res[col], k[col], Ub<float>(Columns + 4096, 256), uint64_t{64}, uint8_t{32},
                {1, 1, 0, 16, 16, 1});
        }
        PipeBarrier<PIPE_V>();
        auto n = Ub<bfloat16_t>(FactorOut + NEGK, 4096);
        auto r = Ub<bfloat16_t>(FactorOut + KRES, 4096);
        Cast(n, neg, RoundMode::CAST_RINT, 4096);
        Cast(r, res, RoundMode::CAST_RINT, 4096);
        PipeBarrier<PIPE_V>();
        if (valid < 32) {
            Duplicate(n[valid * 128].template ReinterpretCast<uint32_t>(), uint32_t{0}, (32 - valid) * 64);
            Duplicate(r[valid * 128].template ReinterpretCast<uint32_t>(), uint32_t{0}, (32 - valid) * 64);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(NEGK / QG));
        SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(KRES / QG));
    }

    template <uint32_t Offset>
    __aicore__ inline void WriteFactor(GM_ADDR rec)
    {
        constexpr event_t ready = static_cast<event_t>(Offset / QG);
        WaitFlag<HardEvent::V_MTE3>(ready);
        DataCopy(Gm<bfloat16_t>(rec + Offset), Ub<bfloat16_t>(FactorOut + Offset, 4096), 4096);
    }

    template <uint32_t Offset>
    __aicore__ inline void StoreFactor(GM_ADDR rec, LocalTensor<float> factor, uint32_t valid)
    {
        ComputeFactor<Offset>(factor, valid);
        WriteFactor<Offset>(rec);
    }

    // 满 32 行时，系数起点和更新行数在编译期固定。主元依赖和屏障仍逐行保留。
    template <uint32_t K, uint32_t First>
    __aicore__ inline void FullRows(LocalTensor<float> x, LocalTensor<float> coeff)
    {
        constexpr uint32_t rows = 31 - K;
        auto pivot = x[K * 32];
        if constexpr (K <= 16) {
            constexpr uint8_t repeats = (rows + 7) / 8;
            MulAddDst(pivot[32], pivot, coeff[First * 8], uint64_t{64}, repeats,
                      {4, 0, 1, 32, 0, 8});
            if constexpr (K > 8) {
                MulAddDst(pivot[40], pivot[8], coeff[First * 8], uint64_t{64}, repeats,
                          {4, 0, 1, 32, 0, 8});
            }
        } else {
            MulAddDst(pivot[32], pivot, coeff[First * 8], uint64_t{32},
                      static_cast<uint8_t>(rows), {1, 1, 0, 4, 0, 1});
        }
        PipeBarrier<PIPE_V>();
        if constexpr (K < 30) {
            FullRows<K + 1, First + ((rows + 7) & ~7u)>(x, coeff);
        }
    }

    __aicore__ inline void Solve(uint32_t valid)
    {
        auto x = Ub<float>(X, 40 * 32);
        auto coeff = Ub<float>(Coeff, PackedCount * 8);
        auto packed = Ub<float>(Packed, PackedCount);
        Muls(x, Ub<float>(Work, 1024), -1.0f, 1024);
        Duplicate(x[32 * 32], 0.0f, 8 * 32);
        PipeBarrier<PIPE_V>();
        Gather(packed, x, Ub<uint32_t>(PackedIndex, PackedCount), 0, PackedCount);
        PipeBarrier<PIPE_V>();
        Brcb(coeff, packed, PackedCount / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        if (valid == 32) {
            FullRows<1, 0>(x, coeff);
            PipeBarrier<PIPE_V>();
            return;
        }
        uint32_t first = 0;
        uint32_t k = 1;
        for (; k <= 16 && k + 1 < valid; ++k) {
            const uint8_t repeats = static_cast<uint8_t>((valid - k - 1 + 7) / 8);
            auto pivot = x[k * 32];
            MulAddDst(pivot[32], pivot, coeff[first * 8], uint64_t{64}, repeats,
                      {4, 0, 1, 32, 0, 8});
            if (k > 8)
                MulAddDst(pivot[40], pivot[8], coeff[first * 8], uint64_t{64}, repeats,
                          {4, 0, 1, 32, 0, 8});
            first += (31 - k + 7) & ~7u;
            PipeBarrier<PIPE_V>();
        }
        for (; k + 1 < valid; ++k) {
            MulAddDst(x[(k + 1) * 32], x[k * 32], coeff[first * 8], uint64_t{32},
                      static_cast<uint8_t>(valid - k - 1), {1, 1, 0, 4, 0, 1});
            first += (31 - k + 7) & ~7u;
            PipeBarrier<PIPE_V>();
        }
        // 只交付 A-I，单位对角项由 Cube 中保留的 FP32 Corr 提供。
        if (valid < 32) Duplicate(x[valid * 32], 0.0f, (32 - valid) * 32);
        PipeBarrier<PIPE_V>();
    }

    // ReadGmBypassDCache 命中后，保留原先 Wait 的可见性语义。
    __aicore__ inline void QueuePublished(const Job &j)
    {
        auto scores = Gm<float>(j.score);
        DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(scores);
        DataSyncBarrier<MemDsbT::DDR>();
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        static_assert(Kk + 4096 == Qk && Qk + 4096 == Delta);
        DataCopy(Ub<float>(Kk, 1024), scores, 1024);
        DataCopy(Ub<float>(Qk, 1024), scores[1024], 1024);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }

    // 只保留已经发出 GM 写入的那份解的标志地址和代次，游标推进不影响它。
    GM_ADDR pendingFlag = nullptr;
    uint32_t pendingEpoch = 0;
    __aicore__ inline void FinishSolve()
    {
        if (pendingEpoch == 0) return;
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        Post(pendingFlag, pendingEpoch);
        pendingEpoch = 0;
    }

    template <bool Pair = false>
    __aicore__ inline void Run(const Job &j)
    {
        const uint32_t valid = j.valid;
        const bool hit = prevScore == j.score && prevK == j.k && prevQ == j.q && prevValid == j.valid;
        const bool dual = Pair && j.gateLane < 2;
        const bool retained = dual && hit && j.g == mateG && j.beta == mateBeta;
        if (!retained) {
            if (dual) {
                if (j.gStride < 128 / sizeof(float)) LoadShortPair(j);
                else LoadGates(j);
            } else {
                mateG = mateBeta = nullptr;
                LoadScalar<Pair>(j.g, j.gStride, GPad, valid);
                LoadScalar<true, true>(j.beta, j.betaStride, BPad, valid);
            }
        }
        QueueQkv(j, hit);
        auto prefix = Ub<float>(Prefix, 256);
        auto gpad = Ub<float>(GPad, 256);
        // Prefix 与 BPad 在两次调用之间没有别名。两列按相同树形顺序各算各的前缀。
        if (!retained) {
            // 两路输入均已等待 MTE2_V，两个槽在各级间轮转，源和目的整槽分离。
            // 每行 8 个 FP32；尾行沿用 LoadScalar 的零填充，各级覆盖全部 32 行。
            Adds(prefix, gpad, 0.0f, 8); // shift 1
            Add(prefix[8], gpad[8], gpad, 248);
            PipeBarrier<PIPE_V>();
            Adds(gpad, prefix, 0.0f, 16); // shift 2
            Add(gpad[16], prefix[16], prefix, 240);
            PipeBarrier<PIPE_V>();
            Adds(prefix, gpad, 0.0f, 32); // shift 4
            Add(prefix[32], gpad[32], gpad, 224);
            PipeBarrier<PIPE_V>();
            Adds(gpad, prefix, 0.0f, 64); // shift 8
            Add(gpad[64], prefix[64], prefix, 192);
            PipeBarrier<PIPE_V>();
            Adds(prefix, gpad, 0.0f, 128); // shift 16
            Add(prefix[128], gpad[128], gpad, 128);
            PipeBarrier<PIPE_V>();
        }
        auto index = Ub<uint32_t>(dual && j.gateLane == 1 ? OddIndex : TokenIndex, 32);
        Gather(Ub<float>(G, 32), prefix, index, 0, 32);
        Gather(Ub<float>(Beta, 32), Ub<float>(BPad, 256), index, 0, 32);
        PipeBarrier<PIPE_V>();
        Exp(Ub<float>(ExpG, 32), Ub<float>(G, 32), 32);
        PipeBarrier<PIPE_V>();
        Mul(Ub<float>(Factor, 32), Ub<float>(Beta, 32), Ub<float>(ExpG, 32), 32);
        PipeBarrier<PIPE_V>();
        Muls(Ub<float>(Factor, 32), Ub<float>(Factor, 32), -1.0f, 32);
        PipeBarrier<PIPE_V>();
        // 三组各 32 项一次广播，G 和 Beta 在后段构造 Delta 与 L 时继续读。
        const uint32_t last = valid == 0 ? 0 : valid - 1;
        auto gRows = Ub<float>(Columns, 256);
        auto betaRows = Ub<float>(Columns + 1024, 256);
        Brcb(Ub<float>(Columns, 768), Ub<float>(G, 96), 12, {1, 8});
        Muls(Ub<float>(QFactor, 32), Ub<float>(ExpG, 32), j.scale, 32);
        PipeBarrier<PIPE_V>();
        // 保持单 token 块的单位相对衰减。
        if (valid <= 1) Duplicate(Ub<float>(Residual, 32), 1.0f, 32);
        else {
            Muls(Ub<float>(Residual, 32), Ub<float>(G, 32), -1.0f, 32);
            PipeBarrier<PIPE_V>();
            Add(Ub<float>(Residual, 32), Ub<float>(Residual, 32), gRows[last * 8],
                uint64_t{32}, uint8_t{1}, {1, 1, 0, 4, 4, 0});
            PipeBarrier<PIPE_V>();
            Exp(Ub<float>(Residual, 32), Ub<float>(Residual, 32), 32);
        }
        PipeBarrier<PIPE_V>();
        Brcb(Ub<float>(Columns + 3072, 768), Ub<float>(Factor, 96), 12, {1, 8});
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (!hit) CastMatrix(Input, KFloat);
        // MTE2 只从用户输入搬入，NEGK 输出与待发布的解分开。
        // 只早发片上计算。各自的 V→MTE3 事件待旧解发布、记录槽可写后才消费。
        BothKeys(valid);
        CastMatrix(VInput);
        ComputeFactor<VB>(betaRows, valid);
        if (!hit) CastMatrix(QInput, QFloat);
        bool issued = false;
        if (!hit) {
            // 与 QKV 搬入事件 0 分开。只试一次，未就绪则在因子发布后再等待。
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            issued = ReadGmBypassDCache<int32_t>(reinterpret_cast<__gm__ int32_t *>(j.scoreFlag)) >= 1;
            if (issued) {
                DataSyncBarrier<MemDsbT::DDR>();
                QueuePublished(j);
            }
        }
        ComputeFactor<QG>(Ub<float>(Columns + 5120, 256), valid);
        if constexpr (Pair) {
            // 上面的本块工作只用输入和独立 UB。先发布旧解，再等槽和写入新记录。
            FinishSolve();
            if (j.epoch > 1) Wait(j.flag + 2 * LINE, j.epoch - 1);
        }
        WriteFactor<NEGK>(j.rec);
        WriteFactor<VB>(j.rec);
        WriteFactor<QG>(j.rec);
        DataCopy(Gm<bfloat16_t>(j.rec + QG_LOW), Ub<bfloat16_t>(VInput, 4096), 4096);
        // QG 的 V→MTE3 已覆盖同批生成的 γ 高低位。这里写出后原有 MTE3→V 在下次预取前回收 QInput。
        DataCopy(Gm<bfloat16_t>(j.rec + GAMMA), Ub<bfloat16_t>(QInput + 2048, 512), 512);
        // 含低位的首批五笔完成后发布。后续注意力写出前的 MTE3_V 先于下一块复用。
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        // 只用本块 G，Delta / Work / Broadcast 与异步写回的 FactorOut 无交叠。
        auto delta = Ub<float>(Delta, 1024);
        auto work = Ub<float>(Work, 1024);
        auto gdense = Ub<float>(G, 32);
        Copy(delta, gdense, uint64_t{32}, uint8_t{32}, {1, 1, 4, 0});
        PipeBarrier<PIPE_V>();
        Sub(delta, gRows, delta, uint64_t{32}, uint8_t{32}, {1, 0, 1, 4, 1, 4});
        PipeBarrier<PIPE_V>();
        Mins(work, delta, 0.0f, 1024);
        PipeBarrier<PIPE_V>();
        Exp(work, work, 1024);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        PublishFactor(j);
        // KRES 仅在 WaitSolve 后使用。复用本块注意力前的 MTE3→V 与解写完的确认。
        WriteFactor<KRES>(j.rec);
        if (!hit && !issued) {
            // 不让未发布的分数阻塞上一代解或本代因子。
            WaitScore(j);
            QueuePublished(j);
        }
        // 只读本头门控，在原分数读完成事件前排入三角系数计算。
        Maxs(delta, delta, -50.0f, 1024);
        PipeBarrier<PIPE_V>();
        Mins(delta, delta, 50.0f, 1024);
        PipeBarrier<PIPE_V>();
        Exp(delta, delta, 1024);
        PipeBarrier<PIPE_V>();
        Mul(delta, delta, betaRows, uint64_t{32}, uint8_t{32}, {1, 1, 0, 4, 4, 1});
        PipeBarrier<PIPE_V>();
        if (!hit) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Mul(work, work, Ub<float>(Qk, 1024), 1024);
        PipeBarrier<PIPE_V>();
        Muls(work, work, j.scale, 1024);
        PipeBarrier<PIPE_V>();
        // 低半字和高半字同时保留或清零，屏蔽区恒为正零。尾行另行覆盖。
        auto bits = work.template ReinterpretCast<uint16_t>();
        And(bits, bits, Ub<uint16_t>(Causal, 2048), 2048);
        if (valid < 32) {
            PipeBarrier<PIPE_V>();
            Duplicate(work[valid * 32], 0.0f, (32 - valid) * 32);
        }
        PipeBarrier<PIPE_V>();
        Fence<HardEvent::MTE3_V>();
        // work 已缩放、掩码并清零尾行。Fp 仅作 V 临时区，低位写回源避开下次 β 的异步搬入。
        auto attHi = Ub<bfloat16_t>(Output, 1024);
        auto attRound = Ub<float>(Fp, 1024);
        auto attLo = Ub<bfloat16_t>(MatrixTmp + 4096, 1024);
        static_assert(MatrixTmp + 4096 + 2048 <= VInput);
        // 注意力残差和严格下三角独立，后者只在最后一步写回 Work。
        auto triBits = delta.template ReinterpretCast<uint16_t>();
        Cast(attHi, work, RoundMode::CAST_RINT, 1024);
        Mul(delta, delta, Ub<float>(Kk, 1024), 1024);
        PipeBarrier<PIPE_V>();
        Cast(attRound, attHi, RoundMode::CAST_NONE, 1024);
        And(triBits, triBits, Ub<uint16_t>(Strict, 2048), 2048);
        PipeBarrier<PIPE_V>();
        Sub(work, work, attRound, 1024);
        if (valid < 32) Duplicate(delta[valid * 32], 0.0f, (32 - valid) * 32);
        PipeBarrier<PIPE_V>();
        Cast(attLo, work, RoundMode::CAST_RINT, 1024);
        Cast(Ub<bfloat16_t>(Input, 1024), delta, RoundMode::CAST_RINT, 1024);
        Fence<HardEvent::V_MTE3>();
        DataCopy(Gm<bfloat16_t>(j.rec + ATT), attHi, 1024);
        DataCopy(Gm<bfloat16_t>(j.rec + ATT_LOW), attLo, 1024);
        PipeBarrier<PIPE_V>();
        Cast(work, Ub<bfloat16_t>(Input, 1024), RoundMode::CAST_NONE, 1024);
        PipeBarrier<PIPE_V>();
        // 下一块输入可写 Fp、GPad、BPad、Input、VInput、QInput。Solve 和解写回只用 Work、X、系数及 Output。
        if constexpr (Pair) Fence<HardEvent::V_MTE2>();
        Solve(valid);
        Fence<HardEvent::MTE3_V>();
        Cast(Ub<bfloat16_t>(Output, 1024), Ub<float>(X, 1024), RoundMode::CAST_RINT, 1024);
        Fence<HardEvent::V_MTE3>();
        DataCopy(Gm<bfloat16_t>(j.rec + 36864), Ub<bfloat16_t>(Output, 1024), 1024);
        if constexpr (Pair) {
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            pendingFlag = j.flag + LINE;
            pendingEpoch = j.epoch;
        } else {
            Fence<HardEvent::MTE3_S>();
            PublishSolve(j);
        }
        prevScore = j.score;
        prevQ = j.q;
        prevK = j.k;
        prevValid = j.valid;
    }
};
#endif
} // namespace Stream32
} // namespace FlashGdn
#endif
