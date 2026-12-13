// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
#include "window_forward.h"

namespace KcpWCache {
using namespace AscendC;
using namespace KcpShmem::Arch35;
#if defined(__DAV_C310_VEC__)
using namespace AscendC::MicroAPI;
#endif

struct Buffers {
    GM_ADDR w;
    GM_ADDR akk;
    GM_ADDR kHat;
    GM_ADDR gk;
    GM_ADDR betaEff;
};

struct PrecomputedInputs {
    GM_ADDR key;
    GM_ADDR beta;
    uint64_t keyRowStride;
    uint64_t betaRowStride;
    bool betaF32;
};

// The earlier chunk32 stages are drained before these L1 tiles are reused.
constexpr uint32_t kOperandOffset = 0;
constexpr uint32_t kInverseOffset = chunk_size * key_dim * sizeof(bfloat16_t);
constexpr uint16_t kReady = 2; // AIV -> AIC
constexpr uint16_t kFree = 8;  // AIC -> AIV

#if defined(__DAV_C310_CUBE__)
__aicore__ inline void WaitForVectors()
{
    CrossCoreWaitFlag<4, PIPE_MTE2>(kReady);
    CrossCoreWaitFlag<4, PIPE_MTE2>(kReady + 16);
}

__aicore__ inline void ReleaseVectors()
{
    CrossCoreSetFlag<4, PIPE_FIX>(kFree);
    CrossCoreSetFlag<4, PIPE_FIX>(kFree + 16);
}

__aicore__ inline void Run(const Buffers& cache, uint64_t firstToken, uint32_t length)
{
    if (!cache.w) {
        return;
    }
    const auto rhs = L1b<bfloat16_t>(kOperandOffset);
    const auto inverse = L1b<bfloat16_t>(kInverseOffset);
    const auto a = L0a<bfloat16_t>(0);
    const auto b = L0b<bfloat16_t>(0);
    const auto c = L0c<float>(0);
    GlobalTensor<bfloat16_t> akk, w;
    akk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cache.akk) + firstToken * chunk_size);
    w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cache.w) + firstToken * key_dim);

    WaitForVectors();
    PipeBarrier<PIPE_ALL>();
    ReleaseVectors();
    for (uint32_t row = 0; row < length; row += chunk_size) {
        const auto remaining = length - row;
        const auto valid = static_cast<uint16_t>(remaining < chunk_size ? remaining : chunk_size);
        WaitForVectors();
        DataCopy(inverse, akk[static_cast<uint64_t>(row) * chunk_size],
                 Nd2NzParams{1, valid, chunk_size, 0, chunk_size, chunk_size, 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        LoadData(a, inverse, LoadData2DParamsV2{0, 0, 2, 2, 2, 2, false, 0});
        LoadData(b, rhs, LoadData2DParamsV2{0, 0, 2, 8, 2, 8, true, 0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        MmadParams matmul{chunk_size, key_dim, chunk_size, 0, false, true};
        matmul.disableGemv = true;
        Mmad(c, a, b, matmul);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        auto fix = FixpipeParamsV220(key_dim, valid, chunk_size, key_dim, false);
        fix.quantPre = QuantMode_t::F322BF16;
        Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(w[static_cast<uint64_t>(row) * key_dim], c, fix);
        PipeBarrier<PIPE_ALL>();
        ReleaseVectors();
    }
}
#else
__aicore__ inline void FormOperand(const LocalTensor<bfloat16_t>& key, const LocalTensor<float>& gate,
                                  const LocalTensor<float>& beta, const LocalTensor<bfloat16_t>& operand,
                                  uint16_t valid)
{
    auto* k = reinterpret_cast<__ubuf__ bfloat16_t*>(key.GetPhyAddr());
    auto* g = reinterpret_cast<__ubuf__ float*>(gate.GetPhyAddr());
    auto* betaEff = reinterpret_cast<__ubuf__ float*>(beta.GetPhyAddr());
    auto* rhs = reinterpret_cast<__ubuf__ bfloat16_t*>(operand.GetPhyAddr());
    __VEC_SCOPE__ {
        using namespace AscendC::MicroAPI;
        auto mask = CreateMask<uint16_t, MaskPattern::ALL>();
        for (uint16_t row = 0; row < chunk_half_rows; ++row) {
            RegTensor<bfloat16_t> packed;
            if (row < valid) {
                RegTensor<float> kEven, kOdd, gEven, gOdd, betaRow;
                DataCopy(packed, k + row * key_dim);
                Cast<float, bfloat16_t, bf2fZero>(kEven, packed, mask);
                Cast<float, bfloat16_t, bf2fOne>(kOdd, packed, mask);
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(gEven, gOdd, g + row * key_dim);
                DataCopy<float, LoadDist::DIST_BRC_B32>(betaRow, betaEff + row);
                Exp(gEven, gEven, mask);
                Exp(gOdd, gOdd, mask);
                Mul(kEven, kEven, gEven, mask);
                Mul(kOdd, kOdd, gOdd, mask);
                Mul(kEven, kEven, betaRow, mask);
                Mul(kOdd, kOdd, betaRow, mask);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t>&)kEven, kEven, mask);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t>&)kOdd, kOdd, mask);
                Or((RegTensor<uint16_t>&)packed, (RegTensor<uint16_t>&)kEven, (RegTensor<uint16_t>&)kOdd, mask);
            } else {
                Duplicate((RegTensor<uint16_t>&)packed, static_cast<uint16_t>(0));
            }
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                rhs + row * fractal_len, packed, chunk_half_rows, mask);
        }
    }
}

__aicore__ inline void Run(const Buffers& cache, uint64_t firstToken, uint32_t length,
                          uint32_t lane, const PrecomputedInputs* inputs = nullptr)
{
    if (!cache.w) {
        return;
    }
    constexpr uint32_t halfElements = chunk_half_rows * key_dim;
    const auto gate = Ub(0).ReinterpretCast<float>();
    const auto key = Ub(halfElements * sizeof(float)).ReinterpretCast<bfloat16_t>();
    const auto beta = Ub(halfElements * (sizeof(float) + sizeof(bfloat16_t))).ReinterpretCast<float>();
    const auto operand = Ub(16 * 1024).ReinterpretCast<bfloat16_t>();
    const auto rhs = L1b(kOperandOffset + lane * chunk_half_rows * fractal_len * sizeof(bfloat16_t))
                         .ReinterpretCast<bfloat16_t>();
    GlobalTensor<float> gk, betaEff;
    GlobalTensor<bfloat16_t> kHat;
    gk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cache.gk) + firstToken * key_dim);
    GlobalTensor<uint16_t> betaBits;
    if (inputs != nullptr) {
        kHat.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inputs->key));
        if (inputs->betaF32) {
            betaEff.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputs->beta));
        } else {
            betaBits.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(inputs->beta));
        }
    } else {
        kHat.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cache.kHat) + firstToken * key_dim);
        betaEff.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cache.betaEff) + firstToken);
    }

    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<4, PIPE_MTE3>(kReady);
    for (uint32_t chunk = 0; chunk < length; chunk += chunk_size) {
        const uint32_t row = chunk + lane * chunk_half_rows;
        const uint32_t remaining = row < length ? length - row : 0;
        const auto valid = static_cast<uint16_t>(remaining < chunk_half_rows ? remaining : chunk_half_rows);
        CrossCoreWaitFlag<4, PIPE_MTE2>(kFree);
        if (inputs != nullptr) {
            // The beta gather writes UB from the scalar pipe. Complete the
            // slot's MTE2 wait and drain its previous vector reads first.
            PipeBarrier<PIPE_ALL>();
        }
        if (valid != 0) {
            DataCopy(gate, gk[static_cast<uint64_t>(row) * key_dim], valid * key_dim);
            if (inputs != nullptr) {
                constexpr uint16_t rowBlocks = key_dim * sizeof(bfloat16_t) / 32;
                const auto skip = static_cast<uint16_t>((inputs->keyRowStride - key_dim) * sizeof(bfloat16_t) / 32);
                DataCopy(key, kHat[static_cast<uint64_t>(row) * inputs->keyRowStride],
                         DataCopyParams{valid, rowBlocks, skip, 0});
                for (uint32_t i = 0; i < valid; ++i) {
                    const auto offset = static_cast<uint64_t>(row + i) * inputs->betaRowStride;
                    if (inputs->betaF32) {
                        beta.SetValue(i, betaEff.GetValue(offset));
                    } else {
                        union { uint32_t bits; float value; } expanded{uint32_t{betaBits.GetValue(offset)} << 16};
                        beta.SetValue(i, expanded.value);
                    }
                }
            } else {
                DataCopy(key, kHat[static_cast<uint64_t>(row) * key_dim], valid * key_dim);
                DataCopyPad(beta, betaEff[row],
                            DataCopyExtParams{1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            }
        }
        PipeBarrier<PIPE_ALL>();
        FormOperand(key, gate, beta, operand, valid);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(rhs, operand, DataCopyParams{key_dim / fractal_len, chunk_half_rows, 0, chunk_half_rows});
        CrossCoreSetFlag<4, PIPE_MTE3>(kReady);
    }
    CrossCoreWaitFlag<4, PIPE_MTE2>(kFree);
    PipeBarrier<PIPE_ALL>();
}
#endif
} // namespace KcpWCache
#endif
