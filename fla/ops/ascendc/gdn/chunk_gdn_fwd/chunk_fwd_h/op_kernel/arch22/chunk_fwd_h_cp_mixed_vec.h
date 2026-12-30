/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef ARCH22_CHUNK_FWD_H_CP_MIXED_VEC_H
#define ARCH22_CHUNK_FWD_H_CP_MIXED_VEC_H

#include "chunk_fwd_h_vec.h"

namespace GDN {

template <typename T>
__aicore__ inline AscendC::GlobalTensor<T> FwdHCpGm(GM_ADDR ptr, uint64_t offset = 0)
{
    AscendC::GlobalTensor<T> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ptr) + offset);
    return gm;
}

enum class FwdHCpScanKind { FIRST, SUMMARY, REPLAY };

// One AIC and both AIVs own exactly one head. AIVs split token rows in S1
// and physical state rows in S3. Even an empty token slice runs S3.
template <typename GateT, typename Policy, bool VK, FwdHCpScanKind KIND>
class FwdHCpMixedVec {
    static constexpr bool SUMMARY = KIND == FwdHCpScanKind::SUMMARY;
    static constexpr bool SCALAR = Policy::GATE_MODE == FwdHGateMode::SCALAR_G;
    static constexpr uint32_t ROWS = FWD_H_CHUNK / 2;
    static constexpr uint32_t DIM = FWD_H_K;
    static constexpr uint32_t HALF = DIM * DIM / 2;
    static constexpr uint32_t SLICE = ROWS * DIM;

public:
    __aicore__ inline void Run(const FwdHKernelArgs &args, const FwdHWorkUnit &unit)
    {
        const uint32_t sub = AscendC::GetSubBlockIdx();
        const uint32_t core = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        const auto &seq = unit.sequence;
        const uint32_t hv = unit.headRound.heads[0].hv;
        const uint64_t state = FwdHStateOffset<VK>(args.tiling, seq.sequence, hv, 0, 0);
        const uint64_t slot = static_cast<uint64_t>(core) * FWD_H_AIC_HEAD_SLOTS;
        const uint32_t row = sub * ROWS;
        const uint32_t half = sub * HALF;
        auto p = FwdHCpGm<float>(args.workspace + args.tiling.vWorkspaceOffset +
                                   slot * FWD_H_TOKEN_MATRIX_FP32_BYTES, sub * SLICE);
        auto right = FwdHCpGm<bfloat16_t>(args.workspace + args.tiling.vUpdateWorkspaceOffset,
                                         slot * FWD_H_CHUNK * DIM + sub * SLICE);
        auto d = FwdHCpGm<float>(args.workspace + args.tiling.hWorkspaceOffset, slot * DIM * DIM + half);
        auto h = FwdHCpGm<bfloat16_t>(args.h, half);
        const uint64_t hBase = SUMMARY ? 0 : FwdHHOffset(args.tiling, seq, hv, seq.chunkPrefix);
        const uint64_t hStride = static_cast<uint64_t>(args.tiling.vNumHead) * DIM * DIM;
        InitBuffers();
        if (!args.tiling.useInitialState) {
            AscendC::CrossCoreSetFlag<0x2, PIPE_V>(FWD_H_P_FREE_FLAG);
            AscendC::Duplicate(state_, 0.0f, HALF);
            if constexpr (!SUMMARY) {
                AscendC::Duplicate(snapshot_, static_cast<bfloat16_t>(0), HALF);
                FwdHFence<AscendC::HardEvent::V_MTE3>();
                AscendC::DataCopy(h[hBase], snapshot_, HALF);
            }
        } else {
            if constexpr (KIND == FwdHCpScanKind::FIRST) {
                AscendC::DataCopy(snapshot_, FwdHCpGm<bfloat16_t>(args.initialState, state + half), HALF);
                FwdHFence<AscendC::HardEvent::MTE2_V>();
                AscendC::Cast(state_, snapshot_, AscendC::RoundMode::CAST_NONE, HALF);
            } else {
                AscendC::DataCopy(state_, FwdHCpGm<float>(args.initialState, state + half), HALF);
                FwdHFence<AscendC::HardEvent::MTE2_V>();
                AscendC::Cast(snapshot_, state_, AscendC::RoundMode::CAST_RINT, HALF);
            }
            FwdHFence<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopy(h[hBase], snapshot_, HALF);
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FWD_H_H_READY_FLAG);
        }
        // Only scans that publish H0 must wait before overwriting snapshot_.
        if (args.tiling.useInitialState || !SUMMARY) {
            FwdHFence<AscendC::HardEvent::MTE3_V>();
        } else {
            AscendC::PipeBarrier<PIPE_V>();
        }
        for (uint32_t c = 0; c < seq.chunkCount; ++c) {
            const auto chunk = FwdHBuildChunk(seq, c);
            const uint32_t valid = chunk.validTokens;
            const uint32_t rows = valid <= row ? 0 : (valid - row < ROWS ? valid - row : ROWS);
            const uint32_t count = rows * DIM;
            const bool hasP = c != 0 || args.tiling.useInitialState;
            const uint64_t offset = FwdHInputOffset(args.tiling, seq.physicalBatch, hv,
                                                    chunk.tokenBegin + row, DIM);
            if (c != 0) {
                AscendC::CrossCoreWaitFlag<0x2, PIPE_V>(FWD_H_RIGHT_FREE_FLAG);
            }
            LoadGate(args, seq, hv, chunk);
            if (count && !args.tiling.cpZeroU) {
                AscendC::DataCopy(u_, FwdHCpGm<bfloat16_t>(args.u, offset), count);
            }
            if (hasP) {
                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(FWD_H_P_READY_FLAG);
                if (count) {
                    AscendC::DataCopy(p_, p, count);
                }
            }
            FwdHFence<AscendC::HardEvent::MTE2_V>();
            PrepareGate(valid);
            if (count) {
                ComputeRight(hasP, args.tiling.cpZeroU, count, row);
            }
            if (hasP) {
                AscendC::CrossCoreSetFlag<0x2, PIPE_V>(FWD_H_P_FREE_FLAG);
            }
            FwdHFence<AscendC::HardEvent::V_MTE3>();
            if (count) {
                AscendC::DataCopy(right, right_, count);
                if constexpr (!SUMMARY) {
                    AscendC::DataCopy(FwdHCpGm<bfloat16_t>(args.vNew, offset), SCALAR ? u_ : right_, count);
                }
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FWD_H_RIGHT_READY_FLAG);
            AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(FWD_H_D_READY_FLAG);
            AscendC::DataCopy(d_, d, HALF);
            FwdHFence<AscendC::HardEvent::MTE2_V>();
            UpdateState(sub);
            AscendC::CrossCoreSetFlag<0x2, PIPE_V>(FWD_H_D_FREE_FLAG);
            // Only H and the requested public final state need a BF16 copy.
            if (!chunk.last || (KIND == FwdHCpScanKind::REPLAY && args.tiling.storeFinalState)) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(snapshot_, state_, AscendC::RoundMode::CAST_RINT, HALF);
            }
            FwdHFence<AscendC::HardEvent::V_MTE3>();
            if (!chunk.last) {
                const uint64_t next = SUMMARY ? ((c + 1) & 1U) * DIM * DIM : hBase + (c + 1) * hStride;
                AscendC::DataCopy(h[next], snapshot_, HALF);
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FWD_H_H_READY_FLAG);
            } else if constexpr (KIND != FwdHCpScanKind::REPLAY) {
                AscendC::DataCopy(FwdHCpGm<float>(args.finalState, state + half), state_, HALF);
            } else if (args.tiling.storeFinalState) {
                AscendC::DataCopy(FwdHCpGm<bfloat16_t>(args.finalState, state + half), snapshot_, HALF);
            }
            FwdHFence<AscendC::HardEvent::MTE3_MTE2>();
        }
        AscendC::CrossCoreWaitFlag<0x2, PIPE_V>(FWD_H_RIGHT_FREE_FLAG);
    }

private:
    __aicore__ inline void InitBuffers()
    {
        constexpr uint32_t KB = 1024;
        // Keep P and D disjoint across the two MTE2 loads in each chunk.
        constexpr uint32_t P_OFFSET = 120 * KB;
        GetTPipePtr()->InitBuffer(buffer_, P_OFFSET + SLICE * sizeof(float));
        auto ub = buffer_.Get<uint8_t>();
        d_ = ub.template ReinterpretCast<float>();
        p_ = ub[P_OFFSET].template ReinterpretCast<float>();
        u_ = ub[32 * KB].template ReinterpretCast<bfloat16_t>();
        right_ = ub[40 * KB].template ReinterpretCast<bfloat16_t>();
        calc_ = ub[48 * KB].template ReinterpretCast<float>();
        state_ = ub[64 * KB].template ReinterpretCast<float>();
        snapshot_ = ub[96 * KB].template ReinterpretCast<bfloat16_t>();
        raw_ = ub[112 * KB].template ReinterpretCast<GateT>();
        gate_ = ub[113 * KB].template ReinterpretCast<float>();
        alpha_ = ub[114 * KB].template ReinterpretCast<float>();
        broadcast_ = ub[115 * KB].template ReinterpretCast<float>();
    }

    __aicore__ inline void LoadGate(const FwdHKernelArgs &args, const FwdHSequenceSpan &seq,
                                   uint32_t hv, const FwdHChunkSpan &chunk)
    {
        if constexpr (SCALAR) {
            const uint64_t base = FwdHInputOffset(args.tiling, seq.physicalBatch, hv, chunk.tokenBegin, 1);
            AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(chunk.validTokens * sizeof(GateT)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<GateT> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(raw_, FwdHCpGm<GateT>(args.g, base), copy, pad);
        } else {
            const uint64_t base = FwdHInputOffset(args.tiling, seq.physicalBatch, hv,
                                                  chunk.tokenBegin + chunk.validTokens - 1, DIM);
            AscendC::DataCopy(raw_, FwdHCpGm<GateT>(args.gk, base), DIM);
        }
    }

    __aicore__ inline void PrepareGate(uint32_t valid)
    {
        const uint32_t n = SCALAR ? valid : DIM;
        if constexpr (std::is_same<GateT, float>::value) {
            AscendC::Adds(gate_, raw_, 0.0f, n);
        } else {
            AscendC::Cast(gate_, raw_, AscendC::RoundMode::CAST_NONE, n);
        }
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (SCALAR) {
            FwdHFence<AscendC::HardEvent::V_S>();
            const float last = gate_.GetValue(valid - 1);
            FwdHFence<AscendC::HardEvent::S_V>();
            AscendC::Duplicate(alpha_, last, 1);
            AscendC::Duplicate(broadcast_, last, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(gate_, broadcast_, gate_, n);
            if constexpr (Policy::USE_EXP2) {
                AscendC::Muls(alpha_, alpha_, FWD_H_ARCH22_LN2, 1);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(alpha_, alpha_, 1);
        }
        if constexpr (Policy::USE_EXP2) {
            AscendC::Muls(gate_, gate_, FWD_H_ARCH22_LN2, n);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Exp(gate_, gate_, n);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ScaleRows(AscendC::LocalTensor<float> x, uint32_t row, uint32_t rows)
    {
        AscendC::Brcb(broadcast_, gate_[row], (rows + 7) / 8, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        const AscendC::BinaryRepeatParams repeat{1, 1, 0, 16, 16, 1};
        AscendC::Mul(x, x, broadcast_, uint64_t{64}, rows, repeat);
        AscendC::Mul(x[64], x[64], broadcast_, uint64_t{64}, rows, repeat);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeRight(bool hasP, bool zeroU, uint32_t count, uint32_t row)
    {
        if (zeroU) {
            AscendC::Duplicate(calc_, 0.0f, count);
        } else {
            AscendC::Cast(calc_, u_, AscendC::RoundMode::CAST_NONE, count);
        }
        if (hasP) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(calc_, calc_, p_, count);
        }
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (SCALAR) {
            if constexpr (!SUMMARY) {
                AscendC::Cast(u_, calc_, AscendC::RoundMode::CAST_RINT, count);
            }
            ScaleRows(calc_, row, count / DIM);
        }
        AscendC::Cast(right_, calc_, AscendC::RoundMode::CAST_RINT, count);
    }

    __aicore__ inline void UpdateState(uint32_t sub)
    {
        if constexpr (SCALAR) {
            FwdHFence<AscendC::HardEvent::V_S>();
            const float alpha = alpha_.GetValue(0);
            FwdHFence<AscendC::HardEvent::S_V>();
            AscendC::Muls(state_, state_, alpha, HALF);
            AscendC::PipeBarrier<PIPE_V>();
        } else if constexpr (VK) {
            const AscendC::BinaryRepeatParams repeat{1, 1, 1, 16, 16, 0};
            AscendC::Mul(state_, state_, gate_, uint64_t{64}, DIM / 2, repeat);
            AscendC::Mul(state_[64], state_[64], gate_[64], uint64_t{64}, DIM / 2, repeat);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            ScaleRows(state_, sub * (DIM / 2), DIM / 2);
        }
        AscendC::Add(state_, state_, d_, HALF);
    }

    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer_{};
    AscendC::LocalTensor<float> p_, d_, calc_, state_, gate_, alpha_, broadcast_;
    AscendC::LocalTensor<bfloat16_t> u_, right_, snapshot_;
    AscendC::LocalTensor<GateT> raw_;
};
} // namespace GDN
#endif // ARCH22_CHUNK_FWD_H_CP_MIXED_VEC_H
