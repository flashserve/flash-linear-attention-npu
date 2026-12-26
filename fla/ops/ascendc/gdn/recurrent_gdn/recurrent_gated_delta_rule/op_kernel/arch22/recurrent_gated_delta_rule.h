/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef RECURRENT_GATED_DELTA_RULE_ARCH22_H
#define RECURRENT_GATED_DELTA_RULE_ARCH22_H

#include "kernel_operator.h"
#include "../recurrent_gated_delta_rule_struct.h"

namespace RecurrentGatedDeltaRule {
using namespace AscendC;

struct RGDRInitParams {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR beta;
    GM_ADDR state;
    GM_ADDR lengths;
    GM_ADDR indices;
    GM_ADDR gate;
    GM_ADDR gk;
    GM_ADDR gv;
    GM_ADDR accepted;
    GM_ADDR aLog;
    GM_ADDR dtBias;
    GM_ADDR out;
};

// Generalized Arch22 (Ascend A2/A3) Recurrent GDN kernel:
// - Supports arbitrary 1 <= K <= 128 and 1 <= V <= 128 (non-power-of-2 safe via DataCopyPad).
// - Supports BF16 / FP16 / FP32 for Q/K/V/out, state, beta, g, gk, gv.
// - Supports both state_v_first=true ([Cstate, HV, V, K]) and state_v_first=false ([Cstate, HV, K, V]).
// - Keeps all internal recurrence arithmetic in FP32 with zero-padded [128, 128] V-first UB banks.
template <typename QkvType, typename StateType>
class RGDR {
    static constexpr uint32_t kMaxDim = 128;
    static constexpr uint32_t kWindowTokens = 8;
    static constexpr uint32_t kBufferCount = 2;
    static constexpr uint32_t kBlockBytes = 32;
    static constexpr uint32_t kVectorBytes = 256;
    static constexpr uint32_t kTransposeBlock = 16;
    static constexpr uint32_t kFloatBlockElements = kBlockBytes / sizeof(float);
    static constexpr uint32_t kFloatVectorElements = kVectorBytes / sizeof(float);
    static constexpr uint32_t kFloatRowBytes = kMaxDim * sizeof(float);
    static constexpr uint32_t kRowBlocks = kFloatRowBytes / kBlockBytes;
    static constexpr uint32_t kStateElements = kMaxDim * kMaxDim;
    static constexpr uint32_t kStateBankBytes = kStateElements * sizeof(float);
    static constexpr uint32_t kSnapshotHalfBytes = kStateElements * sizeof(uint16_t);
    static constexpr uint32_t kSnapshotOffset = kStateBankBytes - kSnapshotHalfBytes;
    static constexpr uint32_t kWindowElements = kWindowTokens * kMaxDim;
    static constexpr uint32_t kRawScratchBytes = kWindowElements * sizeof(uint16_t);
    static constexpr uint32_t kFloatWindowBytes = kWindowElements * sizeof(float);

    static constexpr uint32_t kRawScratchOffset = kBufferCount * kStateBankBytes;
    static constexpr uint32_t kQueryOffset = kRawScratchOffset + kRawScratchBytes;
    static constexpr uint32_t kKeyOffset = kQueryOffset + kFloatWindowBytes;
    static constexpr uint32_t kValueOffset = kKeyOffset + kFloatWindowBytes;
    static constexpr uint32_t kGkOffset = kValueOffset + kFloatWindowBytes;
    static constexpr uint32_t kGvOffset = kGkOffset + kFloatWindowBytes;
    static constexpr uint32_t kDeltaOffset = kGvOffset + kFloatWindowBytes;
    static constexpr uint32_t kOutputOffset = kDeltaOffset + kFloatRowBytes;
    static constexpr uint32_t kReductionOffset = kOutputOffset + kFloatRowBytes;
    static constexpr uint32_t kBroadcastOffset = kReductionOffset + kFloatRowBytes;
    static constexpr uint32_t kBetaOffset = kBroadcastOffset + kMaxDim * kBlockBytes;
    static constexpr uint32_t kGateOffset = kBetaOffset + kBlockBytes;
    static constexpr uint32_t kTemp0Offset = kGateOffset + kBlockBytes;
    static constexpr uint32_t kTemp1Offset = kTemp0Offset + kBlockBytes;
    static constexpr uint32_t kTemp2Offset = kTemp1Offset + kBlockBytes;
    static constexpr uint32_t kTemp3Offset = kTemp2Offset + kBlockBytes;
    static constexpr uint32_t kRawBetaOffset = kTemp3Offset + kBlockBytes;
    static constexpr uint32_t kRawGateOffset = kRawBetaOffset + kBlockBytes;
    static constexpr uint32_t kOutputOutOffset = kRawGateOffset + kBlockBytes;
    static constexpr uint32_t kWriteSlotsOffset = kOutputOutOffset + kBufferCount * kFloatRowBytes;
    static constexpr uint32_t kUbBytes = kWriteSlotsOffset + kBlockBytes;

    static constexpr uint32_t kNormNewtonIterations = 3;
    static constexpr float kNormEpsilon = 1.0e-6f;
    static_assert(kWindowTokens == kFloatBlockElements, "Metadata window must fill one FP32 block");
    static_assert(kUbBytes == 160544U, "Arch22 generalized UB layout must match host CalUbSize");

public:
    __aicore__ inline RGDR(const RecurrentGatedDeltaRuleTilingData *td) : td_(*td) {}

    __aicore__ inline void Init(const RGDRInitParams &p, TPipe *pipe)
    {
        pipe_ = pipe;
        q_.SetGlobalBuffer((__gm__ QkvType *)p.query);
        k_.SetGlobalBuffer((__gm__ QkvType *)p.key);
        v_.SetGlobalBuffer((__gm__ QkvType *)p.value);
        out_.SetGlobalBuffer((__gm__ QkvType *)p.out);
        state_.SetGlobalBuffer((__gm__ StateType *)p.state);
        betaGm_ = p.beta;
        gateGm_ = p.gate;
        gkGm_ = p.gk;
        gvGm_ = p.gv;
        lengths_.SetGlobalBuffer((__gm__ int32_t *)p.lengths);
        indices_.SetGlobalBuffer((__gm__ int32_t *)p.indices);
        accepted_.SetGlobalBuffer((__gm__ int32_t *)p.accepted);
        aLog_.SetGlobalBuffer((__gm__ float *)p.aLog);
        bias_.SetGlobalBuffer((__gm__ float *)p.dtBias);

        pipe_->InitBuffer(ub_, kUbBytes);
        for (uint32_t bank = 0; bank < kBufferCount; ++bank) {
            stateReady_[bank] = pipe_->AllocEventID<HardEvent::V_MTE3>();
            stateFree_[bank] = pipe_->AllocEventID<HardEvent::MTE3_V>();
            outReady_[bank] = pipe_->AllocEventID<HardEvent::V_MTE3>();
            outFree_[bank] = pipe_->AllocEventID<HardEvent::MTE3_V>();
        }
        mte2ToV_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
        vToMte2_ = pipe_->AllocEventID<HardEvent::V_MTE2>();
        scalarToVector_ = pipe_->AllocEventID<HardEvent::S_V>();
        vectorToScalar_ = pipe_->AllocEventID<HardEvent::V_S>();
        taskGmFree_ = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void Process()
    {
        const uint64_t blocks = GetBlockNum();
        const uint64_t block = GetBlockIdx();
        const uint64_t quotient = td_.taskCount / blocks;
        const uint64_t remainder = td_.taskCount % blocks;
        const uint64_t begin = block * quotient + (block < remainder ? block : remainder);
        const uint64_t end = begin + quotient + (block < remainder ? 1 : 0);
        for (uint64_t task = begin; task < end; ++task) {
            const uint64_t batch = task / td_.valueHeads;
            const uint64_t head = task % td_.valueHeads;
            const int32_t length = lengths_.GetValue(batch + 1);
            if (length == 0) continue;
            uint64_t start = lengths_.GetValue(0);
            for (uint64_t b = 0; b < batch; ++b) start += lengths_.GetValue(b + 1);
            RunHead(batch, head, start, static_cast<uint32_t>(length));
        }
        ReleaseEvents();
    }

private:
    template <typename T>
    __aicore__ inline void CopyRowsPadIn(LocalTensor<T> dst, GlobalTensor<T> &src, uint64_t offset,
                                         uint16_t rows, uint32_t realLen, uint64_t srcRowStride)
    {
        constexpr uint32_t epb = kBlockBytes / sizeof(T);
        const uint32_t rowBlocks = (realLen + epb - 1U) / epb;
        const uint32_t ubRowBlocks = kMaxDim / epb;
        const uint32_t gapBlocks = ubRowBlocks - rowBlocks;
        const uint8_t rightPad = static_cast<uint8_t>(rowBlocks * epb - realLen);
        DataCopyExtParams params{
            rows, static_cast<uint32_t>(realLen * sizeof(T)),
            static_cast<uint32_t>((srcRowStride - realLen) * sizeof(T)), gapBlocks, 0};
        DataCopyPadExtParams<T> padParams{rightPad > 0U, 0, rightPad, 0};
        DataCopyPad(dst, src[offset], params, padParams);
    }

    template <typename T>
    __aicore__ inline void StoreRowsPadOut(GlobalTensor<T> &dst, uint64_t offset, LocalTensor<T> src,
                                           uint16_t rows, uint32_t realLen, uint64_t dstRowStride)
    {
        constexpr uint32_t epb = kBlockBytes / sizeof(T);
        const uint32_t rowBlocks = (realLen + epb - 1U) / epb;
        const uint32_t ubRowBlocks = kMaxDim / epb;
        const uint32_t gapBlocks = ubRowBlocks - rowBlocks;
        DataCopyExtParams params{
            rows, static_cast<uint32_t>(realLen * sizeof(T)), gapBlocks,
            static_cast<uint32_t>((dstRowStride - realLen) * sizeof(T)), 0};
        DataCopyPad(dst[offset], src, params);
    }

    template <typename T>
    __aicore__ inline void LoadMatrixWindowToFp32(LocalTensor<float> dstFp32, GlobalTensor<T> &gm,
                                                  uint64_t offset, uint64_t rowStride,
                                                  uint32_t count, uint32_t realDim)
    {
        if constexpr (std::is_same<T, float>::value) {
            Duplicate(dstFp32, 0.0f, count * kMaxDim);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(vToMte2_);
            WaitFlag<HardEvent::V_MTE2>(vToMte2_);
            CopyRowsPadIn<float>(dstFp32, gm, offset, static_cast<uint16_t>(count), realDim, rowStride);
            SetFlag<HardEvent::MTE2_V>(mte2ToV_);
            WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
        } else {
            auto rawU16 = ub_.GetWithOffset<uint16_t>(count * kMaxDim, kRawScratchOffset);
            Duplicate(rawU16, static_cast<uint16_t>(0), count * kMaxDim);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(vToMte2_);
            WaitFlag<HardEvent::V_MTE2>(vToMte2_);
            auto rawTyped = ub_.GetWithOffset<T>(count * kMaxDim, kRawScratchOffset);
            CopyRowsPadIn<T>(rawTyped, gm, offset, static_cast<uint16_t>(count), realDim, rowStride);
            SetFlag<HardEvent::MTE2_V>(mte2ToV_);
            WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
            Cast(dstFp32, rawTyped, RoundMode::CAST_NONE, count * kMaxDim);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void LoadGateMatrixWindow(LocalTensor<float> dstFp32, GM_ADDR gmAddr, uint32_t dtypeCode,
                                                const uint64_t *strides, uint64_t start, uint64_t head,
                                                uint32_t count, uint32_t realDim)
    {
        const uint64_t offset = start * strides[0] + head * strides[1];
        if (dtypeCode == RGDR_TPL_FP32) {
            GlobalTensor<float> gm;
            gm.SetGlobalBuffer((__gm__ float *)gmAddr);
            LoadMatrixWindowToFp32<float>(dstFp32, gm, offset, strides[0], count, realDim);
        } else if (dtypeCode == RGDR_TPL_FP16) {
            GlobalTensor<half> gm;
            gm.SetGlobalBuffer((__gm__ half *)gmAddr);
            LoadMatrixWindowToFp32<half>(dstFp32, gm, offset, strides[0], count, realDim);
        } else {
            GlobalTensor<bfloat16_t> gm;
            gm.SetGlobalBuffer((__gm__ bfloat16_t *)gmAddr);
            LoadMatrixWindowToFp32<bfloat16_t>(dstFp32, gm, offset, strides[0], count, realDim);
        }
        Exp(dstFp32, dstFp32, count * kMaxDim);
        PipeBarrier<PIPE_V>();
    }

    template <typename T>
    __aicore__ inline void LoadScalarWindowTyped(LocalTensor<float> dstFp32, GM_ADDR gmAddr, uint32_t rawOffset,
                                                 uint64_t head, uint64_t start, uint32_t count)
    {
        GlobalTensor<T> gm;
        gm.SetGlobalBuffer((__gm__ T *)gmAddr);
        auto raw = ub_.GetWithOffset<T>(kWindowTokens, rawOffset);
        for (uint32_t i = 0; i < kWindowTokens; ++i) {
            raw.SetValue(i, static_cast<T>(0.0f));
        }
        for (uint32_t i = 0; i < count; ++i) {
            raw.SetValue(i, gm.GetValue((start + i) * td_.valueHeads + head));
        }
        SetFlag<HardEvent::S_V>(scalarToVector_);
        WaitFlag<HardEvent::S_V>(scalarToVector_);
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(dstFp32, raw, kWindowTokens);
        } else {
            Cast(dstFp32, raw, RoundMode::CAST_NONE, kWindowTokens);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadScalarWindow(LocalTensor<float> dstFp32, GM_ADDR gmAddr, uint32_t dtypeCode,
                                            uint32_t rawOffset, uint64_t head, uint64_t start, uint32_t count)
    {
        if (dtypeCode == RGDR_TPL_FP32) {
            LoadScalarWindowTyped<float>(dstFp32, gmAddr, rawOffset, head, start, count);
        } else if (dtypeCode == RGDR_TPL_FP16) {
            LoadScalarWindowTyped<half>(dstFp32, gmAddr, rawOffset, head, start, count);
        } else {
            LoadScalarWindowTyped<bfloat16_t>(dstFp32, gmAddr, rawOffset, head, start, count);
        }
    }

    template <typename T>
    __aicore__ inline void Transpose128x128(LocalTensor<T> dst, LocalTensor<T> src)
    {
        constexpr uint32_t epb = kBlockBytes / sizeof(T);
        uint64_t dstList[kTransposeBlock];
        uint64_t srcList[kTransposeBlock];
        const uint64_t dstAddr = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
        const uint64_t srcAddr = reinterpret_cast<uint64_t>(src.GetPhyAddr());
        constexpr uint16_t repeatTimes = static_cast<uint16_t>(kMaxDim / epb);
        TransDataTo5HDParams params{false, false, static_cast<uint8_t>(repeatTimes),
                                    static_cast<uint16_t>(kMaxDim), 1};
        for (uint32_t rowBlock = 0; rowBlock < kMaxDim; rowBlock += kTransposeBlock) {
            for (uint32_t i = 0; i < kTransposeBlock; ++i) {
                srcList[i] = srcAddr + (rowBlock + i) * kMaxDim * sizeof(T);
                if constexpr (sizeof(T) == sizeof(float)) {
                    dstList[i] = dstAddr + (rowBlock + (i / 2) * kMaxDim + (i % 2) * epb) * sizeof(T);
                } else {
                    dstList[i] = dstAddr + (rowBlock + i * kMaxDim) * sizeof(T);
                }
            }
            TransDataTo5HD<T>(dstList, srcList, params);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PrepareWindow(uint64_t batch, uint64_t head, uint64_t start,
                                         uint32_t position, uint32_t count, float aLog, float bias)
    {
        const uint64_t keyHead = head / (td_.valueHeads / td_.keyHeads);
        auto q = ub_.GetWithOffset<float>(kWindowElements, kQueryOffset);
        auto k = ub_.GetWithOffset<float>(kWindowElements, kKeyOffset);
        auto v = ub_.GetWithOffset<float>(kWindowElements, kValueOffset);

        const uint64_t qOff = start * td_.queryStrides[0] + keyHead * td_.queryStrides[1];
        const uint64_t kOff = start * td_.keyStrides[0] + keyHead * td_.keyStrides[1];
        const uint64_t vOff = start * td_.valueStrides[0] + head * td_.valueStrides[1];

        LoadMatrixWindowToFp32<QkvType>(q, q_, qOff, td_.queryStrides[0], count, td_.dk);
        LoadMatrixWindowToFp32<QkvType>(k, k_, kOff, td_.keyStrides[0], count, td_.dk);
        LoadMatrixWindowToFp32<QkvType>(v, v_, vOff, td_.valueStrides[0], count, td_.dv);

        if (td_.hasGk) {
            auto gk = ub_.GetWithOffset<float>(kWindowElements, kGkOffset);
            LoadGateMatrixWindow(gk, gkGm_, td_.gkDtype, td_.gkStrides, start, head, count, td_.dk);
        }
        if (td_.hasGv) {
            auto gv = ub_.GetWithOffset<float>(kWindowElements, kGvOffset);
            LoadGateMatrixWindow(gv, gvGm_, td_.gvDtype, td_.gvStrides, start, head, count, td_.dv);
        }

        // Gather write slots for this window.
        auto slots = ub_.GetWithOffset<int32_t>(kWindowTokens, kWriteSlotsOffset);
        const uint64_t indexBase = td_.checkpointWidth ? batch * td_.checkpointWidth + position : start;
        for (uint32_t i = 0; i < kWindowTokens; ++i) {
            slots.SetValue(i, i < count ? indices_.GetValue(indexBase + i) : 0);
        }

        auto beta = ub_.GetWithOffset<float>(kWindowTokens, kBetaOffset);
        auto gate = ub_.GetWithOffset<float>(kWindowTokens, kGateOffset);
        auto tmp0 = ub_.GetWithOffset<float>(kWindowTokens, kTemp0Offset);
        auto tmp1 = ub_.GetWithOffset<float>(kWindowTokens, kTemp1Offset);
        auto tmp2 = ub_.GetWithOffset<float>(kWindowTokens, kTemp2Offset);
        const uint32_t vectorCount = kWindowTokens;

        LoadScalarWindow(beta, betaGm_, td_.betaDtype, kRawBetaOffset, head, start, count);
        if (td_.useBetaSigmoidInKernel) {
            Abs(tmp0, beta, vectorCount);
            Mins(tmp1, beta, 0.0f, vectorCount);
            PipeBarrier<PIPE_V>();
            Muls(tmp0, tmp0, -1.0f, vectorCount);
            Exp(tmp1, tmp1, vectorCount);
            PipeBarrier<PIPE_V>();
            Exp(tmp0, tmp0, vectorCount);
            if (td_.allowNegEigval) {
                Muls(tmp1, tmp1, 2.0f, vectorCount);
            }
            PipeBarrier<PIPE_V>();
            Adds(tmp0, tmp0, 1.0f, vectorCount);
            PipeBarrier<PIPE_V>();
            Div(beta, tmp1, tmp0, vectorCount);
            PipeBarrier<PIPE_V>();
        }

        if (td_.hasGama) {
            LoadScalarWindow(gate, gateGm_, td_.gDtype, kRawGateOffset, head, start, count);
            if (td_.useGateInKernel) {
                Adds(gate, gate, bias, vectorCount);
                PipeBarrier<PIPE_V>();
                Maxs(tmp0, gate, 0.0f, vectorCount);
                Abs(tmp1, gate, vectorCount);
                PipeBarrier<PIPE_V>();
                Muls(tmp1, tmp1, -1.0f, vectorCount);
                PipeBarrier<PIPE_V>();
                Exp(tmp1, tmp1, vectorCount);
                PipeBarrier<PIPE_V>();
                Adds(tmp2, tmp1, 1.0f, vectorCount);
                PipeBarrier<PIPE_V>();
                Adds(gate, tmp2, -1.0f, vectorCount);
                PipeBarrier<PIPE_V>();
                Sub(gate, tmp1, gate, vectorCount);
                PipeBarrier<PIPE_V>();
                Div(gate, gate, tmp2, vectorCount);
                Ln(tmp1, tmp2, vectorCount);
                PipeBarrier<PIPE_V>();
                Add(gate, gate, tmp1, vectorCount);
                PipeBarrier<PIPE_V>();
                Add(gate, tmp0, gate, vectorCount);
                Duplicate(tmp1, aLog, vectorCount);
                PipeBarrier<PIPE_V>();
                Exp(tmp1, tmp1, vectorCount);
                PipeBarrier<PIPE_V>();
                Mul(gate, gate, tmp1, vectorCount);
                PipeBarrier<PIPE_V>();
                Muls(gate, gate, -1.0f, vectorCount);
                PipeBarrier<PIPE_V>();
                Exp(gate, gate, vectorCount);
            } else {
                Exp(gate, gate, vectorCount);
            }
            PipeBarrier<PIPE_V>();
        }

        if (td_.useQkL2NormInKernel) {
            NormalizeWindow(q, count);
            NormalizeWindow(k, count);
        }
        Muls(q, q, td_.scale, count * kMaxDim);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(vectorToScalar_);
        WaitFlag<HardEvent::V_S>(vectorToScalar_);
    }

    __aicore__ inline void NormalizeWindow(LocalTensor<float> vector, uint32_t rows)
    {
        auto product = ub_.GetWithOffset<float>(kWindowElements, kBroadcastOffset);
        auto sum = ub_.GetWithOffset<float>(kMaxDim, kDeltaOffset);
        auto inverse = ub_.GetWithOffset<float>(kMaxDim, kReductionOffset);
        auto correction = ub_.GetWithOffset<float>(kWindowTokens, kTemp0Offset);
        Duplicate(sum, 0.0f, kWindowTokens);
        PipeBarrier<PIPE_V>();
        Mul(product, vector, vector, rows * kMaxDim);
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < rows; ++row) {
            Add(product[row * kMaxDim + kFloatVectorElements], product[row * kMaxDim],
                product[row * kMaxDim + kFloatVectorElements], kFloatVectorElements);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(sum[row], product[row * kMaxDim + kFloatVectorElements],
                           kFloatVectorElements, 1, 1, 1, kVectorBytes / kBlockBytes);
        }
        PipeBarrier<PIPE_V>();
        const uint32_t vectorRows = kWindowTokens;
        Adds(sum, sum, kNormEpsilon, vectorRows);
        PipeBarrier<PIPE_V>();
        Rsqrt(inverse, sum, vectorRows);
        PipeBarrier<PIPE_V>();
        for (uint32_t iteration = 0; iteration < kNormNewtonIterations; ++iteration) {
            Mul(correction, inverse, inverse, vectorRows);
            PipeBarrier<PIPE_V>();
            Mul(correction, correction, sum, vectorRows);
            PipeBarrier<PIPE_V>();
            Muls(correction, correction, -0.5f, vectorRows);
            PipeBarrier<PIPE_V>();
            Adds(correction, correction, 1.5f, vectorRows);
            PipeBarrier<PIPE_V>();
            Mul(inverse, inverse, correction, vectorRows);
            PipeBarrier<PIPE_V>();
        }
        auto broadcast = ub_.GetWithOffset<float>(kWindowElements, kBroadcastOffset);
        Brcb(broadcast, inverse, static_cast<uint8_t>((rows + kFloatBlockElements - 1) / kFloatBlockElements),
             {1, kFloatBlockElements});
        PipeBarrier<PIPE_V>();
        for (uint32_t half = 0; half < kMaxDim; half += kFloatVectorElements) {
            Mul(vector[half], vector[half], broadcast, kFloatVectorElements, rows,
                {1, 1, 0, kRowBlocks, kRowBlocks, 1});
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadState(uint64_t slot, uint64_t head)
    {
        SetFlag<HardEvent::MTE3_MTE2>(taskGmFree_);
        WaitFlag<HardEvent::MTE3_MTE2>(taskGmFree_);

        const uint32_t gmRows = td_.stateVFirst ? td_.dv : td_.dk;
        const uint32_t gmCols = td_.stateVFirst ? td_.dk : td_.dv;
        const uint32_t loadBank = td_.stateVFirst ? 0U : 1U;
        const uint64_t stateOffset = slot * td_.stateStrides[0] + head * td_.stateStrides[1];
        auto dstFp32 = ub_.GetWithOffset<float>(kStateElements, loadBank * kStateBankBytes);

        if constexpr (std::is_same<StateType, float>::value) {
            Duplicate(dstFp32, 0.0f, kStateElements);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(vToMte2_);
            WaitFlag<HardEvent::V_MTE2>(vToMte2_);
            CopyRowsPadIn<float>(dstFp32, state_, stateOffset, static_cast<uint16_t>(gmRows),
                                 gmCols, td_.stateStrides[2]);
            SetFlag<HardEvent::MTE2_V>(mte2ToV_);
            WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
        } else {
            auto snapU16 = ub_.GetWithOffset<uint16_t>(kStateElements, loadBank * kStateBankBytes + kSnapshotOffset);
            Duplicate(snapU16, static_cast<uint16_t>(0), kStateElements);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(vToMte2_);
            WaitFlag<HardEvent::V_MTE2>(vToMte2_);
            auto snapTyped = ub_.GetWithOffset<StateType>(kStateElements, loadBank * kStateBankBytes + kSnapshotOffset);
            CopyRowsPadIn<StateType>(snapTyped, state_, stateOffset, static_cast<uint16_t>(gmRows),
                                     gmCols, td_.stateStrides[2]);
            SetFlag<HardEvent::MTE2_V>(mte2ToV_);
            WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
            Cast(dstFp32, snapTyped, RoundMode::CAST_NONE, kStateElements);
            PipeBarrier<PIPE_V>();
        }

        if (!td_.stateVFirst) {
            auto bank0 = ub_.GetWithOffset<float>(kStateElements, 0);
            Transpose128x128<float>(bank0, dstFp32);
        }
    }

    __aicore__ inline void DotRows(LocalTensor<float> dst, LocalTensor<float> matrix,
                                   LocalTensor<float> vector, LocalTensor<float> product)
    {
        for (uint32_t half = 0; half < kMaxDim; half += kFloatVectorElements) {
            Mul(product[half], matrix[half], vector[half], kFloatVectorElements, kMaxDim,
                {1, 1, 1, kRowBlocks, kRowBlocks, 0});
        }
        PipeBarrier<PIPE_V>();
        Add(product[kFloatVectorElements], product, product[kFloatVectorElements],
            kFloatVectorElements, kMaxDim, {1, 1, 1, kRowBlocks, kRowBlocks, kRowBlocks});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, product[kFloatVectorElements], kFloatVectorElements, kMaxDim, 1, 1, kRowBlocks);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyOutState(uint32_t bank, uint32_t byteOffsetInBank, uint64_t slot, uint64_t head)
    {
        SetFlag<HardEvent::V_MTE3>(stateReady_[bank]);
        WaitFlag<HardEvent::V_MTE3>(stateReady_[bank]);
        const uint32_t gmRows = td_.stateVFirst ? td_.dv : td_.dk;
        const uint32_t gmCols = td_.stateVFirst ? td_.dk : td_.dv;
        const uint64_t stateOffset = slot * td_.stateStrides[0] + head * td_.stateStrides[1];
        auto srcTensor = ub_.GetWithOffset<StateType>(kStateElements, bank * kStateBankBytes + byteOffsetInBank);
        StoreRowsPadOut<StateType>(state_, stateOffset, srcTensor, static_cast<uint16_t>(gmRows),
                                   gmCols, td_.stateStrides[2]);
        SetFlag<HardEvent::MTE3_V>(stateFree_[bank]);
        statePending_[bank] = true;
    }

    __aicore__ inline void ProcessToken(uint32_t token, uint64_t head,
                                        uint64_t globalToken, uint32_t src, uint32_t dst)
    {
        auto query = ub_.GetWithOffset<float>(kMaxDim, kQueryOffset + token * kFloatRowBytes);
        auto key = ub_.GetWithOffset<float>(kMaxDim, kKeyOffset + token * kFloatRowBytes);
        auto value = ub_.GetWithOffset<float>(kMaxDim, kValueOffset + token * kFloatRowBytes);
        const float beta = ub_.GetWithOffset<float>(kWindowTokens, kBetaOffset).GetValue(token);
        const float alpha = td_.hasGama ? ub_.GetWithOffset<float>(kWindowTokens, kGateOffset).GetValue(token) : 1.0f;
        auto source = ub_.GetWithOffset<float>(kStateElements, src * kStateBankBytes);
        auto target = ub_.GetWithOffset<float>(kStateElements, dst * kStateBankBytes);
        auto delta = ub_.GetWithOffset<float>(kMaxDim, kDeltaOffset);
        auto broadcast = ub_.GetWithOffset<float>(kWindowElements, kBroadcastOffset);

        if (statePending_[dst]) {
            WaitFlag<HardEvent::MTE3_V>(stateFree_[dst]);
            statePending_[dst] = false;
        }
        if (td_.hasGama) {
            Muls(target, source, alpha, kStateElements);
        } else {
            DataCopy(target, source, kStateElements);
        }
        PipeBarrier<PIPE_V>();

        if (td_.hasGk) {
            auto gkRow = ub_.GetWithOffset<float>(kMaxDim, kGkOffset + token * kFloatRowBytes);
            for (uint32_t half = 0; half < kMaxDim; half += kFloatVectorElements) {
                Mul(target[half], target[half], gkRow[half], kFloatVectorElements, kMaxDim,
                    {1, 1, 1, kRowBlocks, kRowBlocks, 0});
            }
            PipeBarrier<PIPE_V>();
        }
        if (td_.hasGv) {
            auto gvRow = ub_.GetWithOffset<float>(kMaxDim, kGvOffset + token * kFloatRowBytes);
            Brcb(broadcast, gvRow, kMaxDim / kFloatBlockElements, {1, kFloatBlockElements});
            PipeBarrier<PIPE_V>();
            for (uint32_t half = 0; half < kMaxDim; half += kFloatVectorElements) {
                Mul(target[half], target[half], broadcast, kFloatVectorElements, kMaxDim,
                    {1, 1, 0, kRowBlocks, kRowBlocks, 1});
            }
            PipeBarrier<PIPE_V>();
        }

        if (statePending_[src]) {
            WaitFlag<HardEvent::MTE3_V>(stateFree_[src]);
            statePending_[src] = false;
        }
        DotRows(delta, target, key, source);
        Sub(delta, value, delta, kMaxDim);
        PipeBarrier<PIPE_V>();
        Muls(delta, delta, beta, kMaxDim);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast, delta, kMaxDim / kFloatBlockElements, {1, kFloatBlockElements});
        PipeBarrier<PIPE_V>();
        for (uint32_t half = 0; half < kMaxDim; half += kFloatVectorElements) {
            MulAddDst(target[half], key[half], broadcast, kFloatVectorElements, kMaxDim,
                      {1, 1, 0, kRowBlocks, 0, 1});
        }
        PipeBarrier<PIPE_V>();
        auto output = ub_.GetWithOffset<float>(kMaxDim, kOutputOffset);
        DotRows(output, target, query, source);

        const uint32_t outBank = globalToken % kBufferCount;
        if (outPending_[outBank]) {
            WaitFlag<HardEvent::MTE3_V>(outFree_[outBank]);
            outPending_[outBank] = false;
        }
        auto outputOut = ub_.GetWithOffset<QkvType>(kMaxDim, kOutputOutOffset + outBank * kFloatRowBytes);
        if constexpr (std::is_same<QkvType, float>::value) {
            DataCopy(outputOut, output, kMaxDim);
        } else {
            constexpr auto castMode = std::is_same<QkvType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
            Cast(outputOut, output, castMode, kMaxDim);
        }

        const int32_t writeSlot = ub_.GetWithOffset<int32_t>(kWindowTokens, kWriteSlotsOffset).GetValue(token);
        if constexpr (std::is_same<StateType, float>::value) {
            if (td_.stateVFirst) {
                CopyOutState(dst, 0U, static_cast<uint64_t>(writeSlot), head);
            } else {
                PipeBarrier<PIPE_V>();
                Transpose128x128<float>(source, target);
                CopyOutState(src, 0U, static_cast<uint64_t>(writeSlot), head);
            }
        } else {
            PipeBarrier<PIPE_V>();
            constexpr auto stateCastMode =
                std::is_same<StateType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
            auto upperSnap = ub_.GetWithOffset<StateType>(kStateElements, src * kStateBankBytes + kSnapshotOffset);
            Cast(upperSnap, target, stateCastMode, kStateElements);
            if (td_.stateVFirst) {
                CopyOutState(src, kSnapshotOffset, static_cast<uint64_t>(writeSlot), head);
            } else {
                PipeBarrier<PIPE_V>();
                auto lowerU16 = ub_.GetWithOffset<uint16_t>(kStateElements, src * kStateBankBytes);
                auto upperU16 = ub_.GetWithOffset<uint16_t>(kStateElements, src * kStateBankBytes + kSnapshotOffset);
                Transpose128x128<uint16_t>(lowerU16, upperU16);
                CopyOutState(src, 0U, static_cast<uint64_t>(writeSlot), head);
            }
        }

        SetFlag<HardEvent::V_MTE3>(outReady_[outBank]);
        WaitFlag<HardEvent::V_MTE3>(outReady_[outBank]);
        const uint64_t outOffset = (globalToken * td_.valueHeads + head) * td_.dv;
        StoreRowsPadOut<QkvType>(out_, outOffset, outputOut, 1U, td_.dv, td_.dv);
        SetFlag<HardEvent::MTE3_V>(outFree_[outBank]);
        outPending_[outBank] = true;
    }

    __aicore__ inline void RunHead(uint64_t batch, uint64_t head, uint64_t start, uint32_t length)
    {
        const int32_t accepted = td_.hasAcceptedTokens ? accepted_.GetValue(batch) : 1;
        const uint64_t indexBase = td_.checkpointWidth ? batch * td_.checkpointWidth : start;
        const int32_t initial = indices_.GetValue(indexBase + static_cast<uint64_t>(accepted - 1));
        LoadState(static_cast<uint64_t>(initial), head);
        const float aLog = td_.hasALog ? aLog_.GetValue(head) : 0.0f;
        const float bias = td_.hasDtBias ? bias_.GetValue(head) : 0.0f;
        uint32_t src = 0;
        for (uint32_t position = 0; position < length; position += kWindowTokens) {
            const uint32_t count = length - position < kWindowTokens ? length - position : kWindowTokens;
            PrepareWindow(batch, head, start + position, position, count, aLog, bias);
            for (uint32_t token = 0; token < count; ++token) {
                ProcessToken(token, head, start + position + token, src, 1 - src);
                src = 1 - src;
            }
        }
        for (uint32_t bank = 0; bank < kBufferCount; ++bank) {
            if (statePending_[bank]) {
                WaitFlag<HardEvent::MTE3_V>(stateFree_[bank]);
                statePending_[bank] = false;
            }
            if (outPending_[bank]) {
                WaitFlag<HardEvent::MTE3_V>(outFree_[bank]);
                outPending_[bank] = false;
            }
        }
    }

    __aicore__ inline void ReleaseEvents()
    {
        for (uint32_t bank = 0; bank < kBufferCount; ++bank) {
            pipe_->ReleaseEventID<HardEvent::V_MTE3>(stateReady_[bank]);
            pipe_->ReleaseEventID<HardEvent::MTE3_V>(stateFree_[bank]);
            pipe_->ReleaseEventID<HardEvent::V_MTE3>(outReady_[bank]);
            pipe_->ReleaseEventID<HardEvent::MTE3_V>(outFree_[bank]);
        }
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(mte2ToV_);
        pipe_->ReleaseEventID<HardEvent::V_MTE2>(vToMte2_);
        pipe_->ReleaseEventID<HardEvent::S_V>(scalarToVector_);
        pipe_->ReleaseEventID<HardEvent::V_S>(vectorToScalar_);
        pipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(taskGmFree_);
    }

    RecurrentGatedDeltaRuleTilingData td_;
    TPipe *pipe_;
    TBuf<TPosition::VECCALC> ub_;
    GlobalTensor<QkvType> q_, k_, v_, out_;
    GlobalTensor<StateType> state_;
    GM_ADDR betaGm_{nullptr};
    GM_ADDR gateGm_{nullptr};
    GM_ADDR gkGm_{nullptr};
    GM_ADDR gvGm_{nullptr};
    GlobalTensor<int32_t> lengths_, indices_, accepted_;
    GlobalTensor<float> aLog_, bias_;
    TEventID stateReady_[kBufferCount], stateFree_[kBufferCount], outReady_[kBufferCount], outFree_[kBufferCount];
    TEventID mte2ToV_, vToMte2_, scalarToVector_, vectorToScalar_, taskGmFree_;
    bool statePending_[kBufferCount] = {false, false};
    bool outPending_[kBufferCount] = {false, false};
};
} // namespace RecurrentGatedDeltaRule
#endif
