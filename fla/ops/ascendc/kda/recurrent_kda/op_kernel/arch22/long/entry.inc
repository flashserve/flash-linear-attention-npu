/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

    // A long, non-indexed V tile consumes its initial state only once. Use the
    // two free state input slots for beta, in step with the packed input queue.
    __aicore__ inline void PrefetchLongBeta(int64_t start, uint32_t len, uint64_t head)
    {
        auto slot = stateInQueue_.AllocTensor<float>();
        const uint64_t offset = static_cast<uint64_t>(start) * NV_ + head;
        if (betaDtype_ == 0) {
            CopyRowsPadIn(slot, betaFloatGm_, offset, len, 1, FP32_NUM_PER_BLOCK, NV_);
        } else if (betaDtype_ == 1) {
            auto src = slot.template ReinterpretCast<bfloat16_t>();
            CopyRowsPadIn(src, betaBf16Gm_, offset, len, 1, BF16_NUM_PER_BLOCK, NV_);
        } else {
            auto src = slot.template ReinterpretCast<half>();
            CopyRowsPadIn(src, betaFp16Gm_, offset, len, 1, BF16_NUM_PER_BLOCK, NV_);
        }
        stateInQueue_.EnQue<float>(slot);
    }

    __aicore__ inline void PrepareLongBeta(LocalTensor<float> dst, uint32_t len)
    {
        auto slot = stateInQueue_.DeQue<float>();
        if (betaDtype_ == 0) {
            WholeReduceSum(deltaInUb, slot, 1, len, 1, 1, 1);
        } else {
            if (betaDtype_ == 1) {
                Cast(broadTmpInUb, slot.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE,
                     len * BF16_NUM_PER_BLOCK);
            } else {
                Cast(broadTmpInUb, slot.template ReinterpretCast<half>(), RoundMode::CAST_NONE,
                     len * BF16_NUM_PER_BLOCK);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(deltaInUb, broadTmpInUb, 1, len, 1, 1, 2);
        }
        stateInQueue_.FreeTensor(slot);
        PipeBarrier<PIPE_V>();
        if (useBetaSigmoid_) {
            Muls(deltaInUb, deltaInUb, -1.0f, len);
            PipeBarrier<PIPE_V>();
            Exp(deltaInUb, deltaInUb, len);
            Duplicate(attnInUb, allowNegEigval_ ? 2.0f : 1.0f, len);
            PipeBarrier<PIPE_V>();
            Adds(deltaInUb, deltaInUb, 1.0f, len);
            PipeBarrier<PIPE_V>();
            Div(deltaInUb, attnInUb, deltaInUb, len);
            PipeBarrier<PIPE_V>();
        }
        Brcb(dst, deltaInUb, 1, {1, FP32_NUM_PER_BLOCK});
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t Width>
    __aicore__ inline void LongDot(LocalTensor<float> x, LocalTensor<float> dst, uint32_t rows)
    {
        constexpr uint8_t stride = Width / FP32_NUM_PER_BLOCK;
        Mul(broadTmpInUb, stateInUb, x, REPEAT_LENTH, rows, {1, 1, 1, stride, stride, 0});
        if constexpr (Width > REPEAT_LENTH) {
            Mul(broadTmpInUb[REPEAT_LENTH], stateInUb[REPEAT_LENTH], x[REPEAT_LENTH],
                Width - REPEAT_LENTH, rows, {1, 1, 1, stride, stride, 0});
            PipeBarrier<PIPE_V>();
            Add(broadTmpInUb, broadTmpInUb, broadTmpInUb[REPEAT_LENTH], Width - REPEAT_LENTH, rows,
                {1, 1, 1, stride, stride, stride});
        }
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, broadTmpInUb, REPEAT_LENTH, rows, 1, 1, stride);
    }

    // Only the row dimension is parallel. The updated FP32 state remains in UB
    // for the next token, including when the next token is in another window.
    template <uint32_t Width>
    __aicore__ inline void LongWindow(LocalTensor<float> out, LocalTensor<float> beta, uint32_t len,
                                      uint32_t vBegin, uint32_t rows, uint32_t pitch)
    {
        constexpr uint8_t stride = Width / FP32_NUM_PER_BLOCK;
        for (uint32_t i = 0; i < len; ++i) {
            const uint32_t k = i * Width;
            Mul(stateInUb, stateInUb, gateInUb[k], REPEAT_LENTH, rows, {1, 1, 1, stride, stride, 0});
            if constexpr (Width > REPEAT_LENTH) {
                Mul(stateInUb[REPEAT_LENTH], stateInUb[REPEAT_LENTH], gateInUb[k + REPEAT_LENTH],
                    Width - REPEAT_LENTH, rows, {1, 1, 1, stride, stride, 0});
            }
            PipeBarrier<PIPE_V>();
            LongDot<Width>(kInUb[k], deltaInUb, rows);
            PipeBarrier<PIPE_V>();
            Sub(deltaInUb, vInUb[i * alignV_ + vBegin], deltaInUb, rows);
            PipeBarrier<PIPE_V>();
            Mul(deltaInUb, deltaInUb, beta[i * FP32_NUM_PER_BLOCK], rows, 1, {1, 1, 0, 8, 8, 0});
            PipeBarrier<PIPE_V>();
            Brcb(broadTmpInUb, deltaInUb, Ceil(rows, FP32_NUM_PER_BLOCK), {1, FP32_NUM_PER_BLOCK});
            PipeBarrier<PIPE_V>();
            MulAddDst(stateInUb, broadTmpInUb, kInUb[k], REPEAT_LENTH, rows, {1, 0, 1, stride, 1, 0});
            if constexpr (Width > REPEAT_LENTH) {
                MulAddDst(stateInUb[REPEAT_LENTH], broadTmpInUb, kInUb[k + REPEAT_LENTH],
                          Width - REPEAT_LENTH, rows, {1, 0, 1, stride, 1, 0});
            }
            PipeBarrier<PIPE_V>();
            LongDot<Width>(qInUb[k], out[i * pitch], rows);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void RunLongTile(uint64_t head, int64_t seq0, int64_t seq1, uint64_t stateSlot,
                                       uint32_t vBegin, uint32_t rows)
    {
        PrefetchState(stateSlot, head, vBegin, rows);
        LoadPrefetchedState(rows);
        PrefetchLongBeta(seq0, TOKEN_WINDOW, head);
        constexpr uint32_t epb = DATA_BLOCK_BYTES / sizeof(outType);
        const uint32_t pitch = Ceil(rows, epb) * epb;
        const uint64_t gmPitch = static_cast<uint64_t>(NV_) * realV_;
        for (int64_t start = seq0; start < seq1; start += TOKEN_WINDOW) {
            const int64_t left = seq1 - start;
            const uint32_t len = left < TOKEN_WINDOW ? left : TOKEN_WINDOW;
            const int64_t next = start + len;
            const uint32_t nextLen = seq1 - next < TOKEN_WINDOW ? seq1 - next : TOKEN_WINDOW;
            if (next < seq1) {
                PrefetchLongBeta(next, nextLen, head);
            }
            CopyInWindow(len, head, next < seq1, next, nextLen, head);

            // Between state load and final write, use a VECOUT state slot for
            // [8, pitch] FP32 results, 8 broadcast blocks and optional casts.
            // pitch <= 64 and 8*64 + 64 + 8*64/2 <= 32*64 FP32 elements.
            auto out = stateOutQueue_.AllocTensor<float>();
            auto beta = out[TOKEN_WINDOW * pitch];
            PrepareLongBeta(beta, len);
            if (alignK_ == 64) {
                LongWindow<64>(out, beta, len, vBegin, rows, pitch);
            } else if (alignK_ == 128) {
                LongWindow<128>(out, beta, len, vBegin, rows, pitch);
            } else {
                LongWindow<112>(out, beta, len, vBegin, rows, pitch);
            }
            constexpr bool fp32 = std::is_same<outType, float32_t>::value;
            const uint32_t castOffset = fp32 ? 0 : TOKEN_WINDOW * (pitch + FP32_NUM_PER_BLOCK);
            if constexpr (!fp32) {
                auto castOut = out[castOffset].template ReinterpretCast<outType>();
                constexpr auto mode = std::is_same<outType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
                Cast(castOut, out, mode, len * pitch);
            }
            stateOutQueue_.EnQue<float>(out);
            auto ready = stateOutQueue_.DeQue<float>();
            auto data = ready[castOffset].template ReinterpretCast<outType>();
            DataCopyExtParams params{static_cast<uint16_t>(len), static_cast<uint32_t>(rows * sizeof(outType)),
                                     0, static_cast<uint32_t>((gmPitch - rows) * sizeof(outType)), 0};
            DataCopyPad(attnOutGm_[start * gmPitch + head * realV_ + vBegin], data, params);
            stateOutQueue_.FreeTensor(ready);
        }
        if (shouldStoreState_) {
            auto dst = stateOutQueue_.AllocTensor<float>();
            if (stateVFirst_) {
                DataCopy(dst, stateInUb, alignK_ * rows);
            } else {
                TransposeVFirstToKFirst(dst, stateInUb, Ceil(rows, STATE_TRANSPOSE_BLOCK) * STATE_TRANSPOSE_BLOCK);
            }
            stateOutQueue_.EnQue<float>(dst);
            CopyOutState(stateSlot, head, vBegin, rows);
        }
    }

    // For the 5-way split with two adjacent tasks per core, each head has
    // two complete task pairs. Give these a half-width state each. A pair
    // straddling two heads has no complete pair and only drains its prefetch.
    __aicore__ inline bool CanRunWide() const
    {
        return realK_ == 128 && realV_ == 128 && vBlockNum_ == 5 &&
               static_cast<uint64_t>(B_) * NV_ * vBlockNum_ == 2ULL * GetBlockNum();
    }

    // Each queue slot holds at least 32 V columns. Assemble two halves into
    // a [128, 64] K-first matrix so that one repeat covers an entire V row.
    __aicore__ inline void WideState(LocalTensor<float> state, uint64_t slot,
                                     uint64_t head, uint32_t v, bool write)
    {
        for (uint32_t i = 0; i < 64; i += 32) {
            if (!write) {
                PrefetchState(slot, head, v + i, 32);
                auto src = stateInQueue_.DeQue<float>();
                if (stateVFirst_) {
                    TransposeStateMatrixTyped<float>(state[i], src, 32, 128, 128, 64);
                } else {
                    Adds(state[i], src, 0.0f, 32, 128, {1, 1, 8, static_cast<uint8_t>(vStep_ / 8)});
                }
                stateInQueue_.FreeTensor(src);
            } else {
                auto dst = stateOutQueue_.AllocTensor<float>();
                if (stateVFirst_) {
                    TransposeStateMatrixTyped<float>(dst, state[i], 128, 32, 64, 128);
                } else {
                    Adds(dst, state[i], 0.0f, 32, 128, {1, 1, static_cast<uint8_t>(vStep_ / 8), 8});
                }
                stateOutQueue_.EnQue<float>(dst);
                CopyOutState(slot, head, v + i, 32);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    // Fold K into 64 partial vectors, then reduce the rows in FP32.
    // Each x row is a single 32-byte broadcast block shared by all 64 lanes.
    __aicore__ inline void WideDot(LocalTensor<float> state, LocalTensor<float> x, LocalTensor<float> dst)
    {
        Mul(broadTmpInUb, state, x, 64, 64, {1, 1, 0, 8, 8, 1});
        PipeBarrier<PIPE_V>();
        MulAddDst(broadTmpInUb, state[4096], x[512], 64, 64, {1, 1, 0, 8, 8, 1});
        PipeBarrier<PIPE_V>();
        for (uint32_t n = 2048; n > 64; n /= 2) {
            Add(broadTmpInUb, broadTmpInUb, broadTmpInUb[n], n);
            PipeBarrier<PIPE_V>();
        }
        Add(dst, broadTmpInUb, broadTmpInUb[64], 64);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void WideSteps(LocalTensor<float> state, LocalTensor<float> buf, uint32_t v, uint32_t len)
    {
        // Reuse the unpacked input slot (>=2560 floats) for output, beta,
        // residual and one broadcast operand. The last access ends at 1664.
        constexpr uint32_t betaOffset = TOKEN_WINDOW * 64;
        constexpr uint32_t deltaOffset = betaOffset + TOKEN_WINDOW * FP32_NUM_PER_BLOCK;
        auto beta = buf[betaOffset];
        auto delta = buf[deltaOffset];
        auto x = buf[deltaOffset + 64];
        PrepareLongBeta(beta, len);
        for (uint32_t i = 0; i < len; ++i) {
            Brcb(x, gateInUb[i * 128], 16, {1, 8});
            PipeBarrier<PIPE_V>();
            Mul(state, state, x, 64, 128, {1, 1, 0, 8, 8, 1});
            PipeBarrier<PIPE_V>();
            Brcb(x, kInUb[i * 128], 16, {1, 8});
            PipeBarrier<PIPE_V>();
            WideDot(state, x, delta);
            Sub(delta, vInUb[i * 128 + v], delta, 64);
            PipeBarrier<PIPE_V>();
            Mul(delta, delta, beta[i * 8], 64, 1, {1, 1, 0, 8, 8, 0});
            PipeBarrier<PIPE_V>();
            MulAddDst(state, delta, x, 64, 128, {1, 1, 0, 8, 0, 1});
            PipeBarrier<PIPE_V>();
            Brcb(x, qInUb[i * 128], 16, {1, 8});
            PipeBarrier<PIPE_V>();
            WideDot(state, x, buf[i * 64]);
        }
    }

    __aicore__ inline void RunWide(uint64_t head, int64_t seq0, int64_t seq1, uint64_t slot)
    {
        const uint32_t pairStart = coreTaskBegin_ % vBlockNum_;
        if (pairStart == 4) {
            auto first = packedInQueue_.DeQue<inType>();
            packedInQueue_.FreeTensor(first);
            return;
        }
        const uint32_t v = (pairStart / 2) * 64;
        // Combine the original state and scratch regions in tmpBuff. With
        // vStep 32, shift two blocks into the unused beta region when it
        // has room. This separates state and reduction reads in UB.
        const uint32_t skew = (vStep_ == 32 && NV_ >= 2) ? 16 : 0;
        const uint32_t stateOffset = (vStep_ * 2 + 3 * TOKEN_WINDOW * 128 + skew) * sizeof(float);
        auto state = tmpBuff.GetWithOffset<float>(128 * 64, stateOffset);
        WideState(state, slot, head, v, false);
        // The state output slot is free until the final store. Reuse it
        // for preprocessing and the 64 x 64 partial products each window.
        auto saved = broadTmpInUb;
        PrefetchLongBeta(seq0, TOKEN_WINDOW, head);
        for (int64_t start = seq0; start < seq1; start += TOKEN_WINDOW) {
            const uint32_t len = seq1 - start < TOKEN_WINDOW ? seq1 - start : TOKEN_WINDOW;
            const int64_t next = start + len;
            if (next < seq1) {
                const uint32_t nextLen = seq1 - next < TOKEN_WINDOW ? seq1 - next : TOKEN_WINDOW;
                PrefetchLongBeta(next, nextLen, head);
                PrefetchPackedInputs(next, nextLen, head);
            }
            auto packed = packedInQueue_.DeQue<inType>();
            auto out = stateOutQueue_.AllocTensor<float>();
            broadTmpInUb = out;
            UnpackInputsToFloat(packed, len);
            PreprocessQKVGate(len, head);
            auto buf = packed.template ReinterpretCast<float>();
            WideSteps(state, buf, v, len);
            auto result = out.template ReinterpretCast<outType>();
            if constexpr (std::is_same<outType, float32_t>::value) {
                DataCopy(result, buf, len * 64);
            } else {
                constexpr auto mode = std::is_same<outType, half>::value ? RoundMode::CAST_NONE : RoundMode::CAST_RINT;
                Cast(result, buf, mode, len * 64);
            }
            packedInQueue_.FreeTensor(packed);
            stateOutQueue_.EnQue<float>(out);
            auto ready = stateOutQueue_.DeQue<float>();
            auto data = ready.template ReinterpretCast<outType>();
            DataCopyExtParams params{static_cast<uint16_t>(len), 64 * sizeof(outType), 0,
                                     static_cast<uint32_t>((NV_ * 128 - 64) * sizeof(outType)), 0};
            DataCopyPad(attnOutGm_[(start * NV_ + head) * 128 + v], data, params);
            stateOutQueue_.FreeTensor(ready);
        }
        broadTmpInUb = saved;
        if (shouldStoreState_) {
            WideState(state, slot, head, v, true);
        }
    }

    template <int32_t ShortTokens>
    __aicore__ inline void LongHeadTasks(uint64_t batchIdx, int64_t seq0, int64_t seq1,
                                         uint64_t head, uint64_t stateSlot)
    {
        if constexpr (std::is_same<stateType, float32_t>::value) {
            if (!hasSsmStateIndices_ && vStep_ >= 32 && vStep_ <= 64 && realK_ == realV_ &&
                (alignK_ == 64 || alignK_ == 112 || alignK_ == 128)) {
                if (CanRunWide()) {
                    RunWide(head, seq0, seq1, stateSlot);
                    return;
                }
                const uint64_t end = TaskHeadEnd(batchIdx);
                bool first = true;
                for (; head < end; ++head) {
                    uint64_t beginV = 0;
                    uint64_t endV = 0;
                    HeadVRange(batchIdx, head, beginV, endV);
                    for (uint32_t v = beginV; v < endV; v += vStep_) {
                        if (!first) {
                            PrefetchPackedInputs(seq0, TOKEN_WINDOW, head);
                        }
                        first = false;
                        const uint32_t rows = endV - v < vStep_ ? endV - v : vStep_;
                        RunLongTile(head, seq0, seq1, stateSlot, v, rows);
                    }
                }
                return;
            }
        }
        ProcessHeadTasks<ShortTokens>(batchIdx, seq0, seq1, head, stateSlot);
    }
