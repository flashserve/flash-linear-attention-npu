// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
// Generalized P32 vector work body (W1). Q=Kp(=K for aligned W1), N = internal tile
// width (64 or 32), VALIDN = real public V columns (32 for the K64/V32 N64 adapter),
// ADAPT = zero-pad VALIDN into N and keep a private [Q,N] H snapshot for the Cube.
// Cross-core protocol and FP32 math follow the validated fwdh256/probe.h.
#include "cube.h"
#include "../chunk_fwd_h_empty_state.h"
#ifndef FWDH_D_BLOCK_PIPELINE
#define FWDH_D_BLOCK_PIPELINE 1
#endif
namespace GDN::Arch22::FwdHGen {
constexpr uint16_t H_READY = 0, P_READY = 1, P_FREE = 2, RIGHT_READY = 3, RIGHT_FREE = 4,
                   D_READY = 5, D_FREE = 6, DONE = 7, ACK = 8;
// Distinct one-credit flags: a whole-chunk D_FREE drains all used blocks before reuse.
__aicore__ inline void PublishD(uint32_t block) {
    using namespace AscendC;
    if (block == 0) {
        CrossCoreSetFlag<0x2, PIPE_FIX>(D_READY);
    } else if (block == 1) {
        CrossCoreSetFlag<0x2, PIPE_FIX>(9);
    } else if (block == 2) {
        CrossCoreSetFlag<0x2, PIPE_FIX>(10);
    } else {
        CrossCoreSetFlag<0x2, PIPE_FIX>(11);
    }
}
__aicore__ inline void WaitD(uint32_t block) {
    using namespace AscendC;
    if (block == 0) {
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(D_READY);
    } else if (block == 1) {
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(9);
    } else if (block == 2) {
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(10);
    } else {
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(11);
    }
}
struct Args {
    GM_ADDR w;
    GM_ADDR u;
    GM_ADDR kg;
    GM_ADDR g;
    GM_ADDR initial;
    GM_ADDR h;
    GM_ADDR v;
    GM_ADDR final;
    GM_ADDR scratch;
    GM_ADDR cu; // non-null only for canonical packed mode
    uint32_t batch, heads, tokens, group, exp2, blocks;
    uint32_t kdim, vdim; // real K/V dims (dense BNSD strides)
};
__aicore__ inline GM_ADDR Offset(GM_ADDR p, uint64_t floats) { return p + floats * 4; }
__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }

template <int Q, int N, int VALIDN, bool ADAPT>
struct Work {
    uint32_t batch, head, vcol, active, chunks;
    uint32_t length;
    uint64_t tokenBase, chunkBase;
    bool packed;
    __aicore__ Work(const Args &a, uint32_t task) {
        const uint32_t vtiles = (a.vdim + N - 1) / N;
        vcol = task % vtiles * N;
        head = (task / vtiles) % a.heads;
        batch = task / (vtiles * a.heads);
        active = 1; // gk-only: one value head per task; lane0 active, lane1 dummy
        packed = a.cu != nullptr;
        tokenBase = 0;
        chunkBase = 0;
        length = a.tokens;
        if (packed) {
            AscendC::GlobalTensor<int64_t> cu;
            cu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(a.cu));
            tokenBase = static_cast<uint64_t>(cu.GetValue(batch));
            const uint64_t stop = static_cast<uint64_t>(cu.GetValue(batch + 1));
            length = static_cast<uint32_t>(stop - tokenBase);
            for (uint32_t seq = 0; seq < batch; ++seq) {
                const uint64_t begin = static_cast<uint64_t>(cu.GetValue(seq));
                const uint64_t end = static_cast<uint64_t>(cu.GetValue(seq + 1));
                chunkBase += (end - begin + 63) / 64;
            }
        }
        chunks = (length + 63) / 64;
    }
    __aicore__ inline uint64_t Input(const Args &a, uint32_t token) const {
        if (packed) return (uint64_t(head) * a.tokens + tokenBase + token) * a.kdim;
        return (uint64_t(batch) * a.heads + head) * a.tokens * a.kdim + uint64_t(token) * a.kdim;
    }
    // Value-side inputs (U, Vnew) are [B,H,T,V]: token stride is vdim, not kdim.
    __aicore__ inline uint64_t InputV(const Args &a, uint32_t token) const {
        if (packed) return (uint64_t(head) * a.tokens + tokenBase + token) * a.vdim;
        return (uint64_t(batch) * a.heads + head) * a.tokens * a.vdim + uint64_t(token) * a.vdim;
    }
    __aicore__ inline uint64_t State(const Args &a) const {
        return (uint64_t(batch) * a.heads + head) * uint64_t(a.kdim) * a.vdim + vcol;
    }
    __aicore__ inline uint64_t Snapshot(const Args &a, uint32_t chunk) const {
        if (packed) return ((chunkBase + chunk) * a.heads + head) * uint64_t(a.kdim) * a.vdim + vcol;
        return ((uint64_t(batch) * chunks + chunk) * a.heads + head) * uint64_t(a.kdim) * a.vdim + vcol;
    }
};

template <int Q, int N, int VALIDN, bool ADAPT>
class Vector {
    AscendC::TPipe &pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateBuf_, gateBuf_, broadcastBuf_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> in_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> out_;
    using F = AscendC::LocalTensor<float>;
    F state_, gate_, broadcast_;
    static constexpr uint32_t STATE_FLOATS = Q * N;
    static constexpr uint32_t IN_FLOATS = 16 * N * 2; // U block + P block
    static constexpr uint32_t OUT_FLOATS = 16 * N;
    static constexpr uint32_t P_OFF = 16 * N;

    // Read rows x VALIDN floats from GM, row stride `stride` floats, into an N-wide
    // padded UB row (dst row stride N). The pad columns are NOT written here: they
    // stay zero because the state is zero-initialized and all VALIDN<N consumers
    // (h0 copy, S3 update) process only the valid columns. DataCopyPad strides:
    // GM side in bytes, UB side in 32B units. (The copy-engine padding form was
    // rejected by hardware with MTE parameter faults on A2.)
    __aicore__ inline void ReadValid(F dst, GM_ADDR src, uint32_t rows, uint32_t stride) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src));
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(rows), VALIDN * 4,
                                      (stride - VALIDN) * 4, (N - VALIDN) / 8, 0};
        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(dst, gm, cp, pad);
    }
    __aicore__ inline void Read(F dst, GM_ADDR src, uint32_t rows, uint32_t stride) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src));
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(rows), N * 4, (stride - N) * 4, 0, 0};
        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(dst, gm, cp, pad);
    }
    __aicore__ inline void Write(GM_ADDR dst, F src, uint32_t rows, uint32_t stride) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        // src rows live in an N-wide UB buffer: gap (N-VALIDN)/8 32B units;
        // GM dst rows are stride apart: gap (stride-VALIDN)*4 bytes.
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(rows), VALIDN * 4,
                                      (N - VALIDN) / 8, (stride - VALIDN) * 4, 0};
        AscendC::DataCopyPad(gm, src, cp);
    }
    __aicore__ inline void WriteFull(GM_ADDR dst, F src, uint32_t rows, uint32_t stride) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(rows), N * 4, 0, (stride - N) * 4, 0};
        AscendC::DataCopyPad(gm, src, cp);
    }
    // Public h snapshot (VALIDN cols, real stride) + private H for the Cube when ADAPT.
    __aicore__ inline void StoreState(const Args &a, const Work<Q, N, VALIDN, ADAPT> &w,
                                      GM_ADDR pub, GM_ADDR priv) {
        for (uint32_t row = 0; row < Q; row += 16) {
            auto out = out_.AllocTensor<float>();
            AscendC::Adds(out, state_[row * N], 0.f, 16 * N);
            out_.EnQue(out);
            out = out_.DeQue<float>();
            if (pub != nullptr) {
                Write(Offset(pub, uint64_t(row) * a.vdim), out, 16, a.vdim);
            }
            if (ADAPT && priv != nullptr) {
                WriteFull(Offset(priv, uint64_t(row) * N), out, 16, N);
            }
            out_.FreeTensor(out);
        }
    }
    __aicore__ inline void LoadS1(const Args &a, const Work<Q, N, VALIDN, ADAPT> &w,
                                  uint32_t start, uint32_t row, uint32_t rows,
                                  GM_ADDR p, bool hasP) {
        auto in = in_.AllocTensor<float>();
        ReadValid(in, Offset(a.u, w.InputV(a, start + row) + w.vcol), rows, a.vdim);
        if (hasP) {
            Read(in[P_OFF], Offset(p, uint64_t(row) * N), rows, N);
        }
        in_.EnQue(in);
    }
    __aicore__ inline void S1(const Args &a, const Work<Q, N, VALIDN, ADAPT> &w,
                              uint32_t start, uint32_t rows, GM_ADDR p, GM_ADDR right,
                              bool hasP, bool update) {
        using namespace AscendC;
        LoadS1(a, w, start, 0, Min(16, rows), p, hasP);
        for (uint32_t row = 0; row < rows; row += 16) {
            if (row + 16 < rows) {
                LoadS1(a, w, start, row + 16, Min(16, rows - row - 16), p, hasP);
            }
            auto in = in_.DeQue<float>();
            auto out = out_.AllocTensor<float>();
            uint32_t n = Min(16, rows - row);
            if (hasP) {
                Sub(out, in, in[P_OFF], n * N);
            } else {
                Adds(out, in, 0.f, n * N);
            }
            in_.FreeTensor(in);
            out_.EnQue(out);
            out = out_.DeQue<float>();
            Write(Offset(a.v, w.InputV(a, start + row) + w.vcol), out, n, a.vdim);
            if (update) {
                // Only the VALIDN columns: the right pad columns were zeroed once
                // at work entry and must stay zero for the D reduction.
                Write(Offset(right, uint64_t(row) * N), out, n, N);
            }
            out_.FreeTensor(out);
        }
    }
    __aicore__ inline void LoadD(GM_ADDR d, uint32_t row) {
        auto in = in_.AllocTensor<float>();
        Read(in, Offset(d, uint64_t(row) * N), 16, N);
        in_.EnQue(in);
    }
    __aicore__ inline void S3(const Args &a, const Work<Q, N, VALIDN, ADAPT> &w,
                              uint32_t chunk, GM_ADDR d, GM_ADDR pub, GM_ADDR priv,
                              uint32_t first = 0, uint32_t end = Q) {
        using namespace AscendC;
        LoadD(d, first);
        for (uint32_t row = first; row < end; row += 16) {
            if (row + 16 < end) {
                LoadD(d, row + 16);
            }
            auto in = in_.DeQue<float>();
            BinaryRepeatParams rp{1, 1, 0, N / 8, N / 8, 1};
            // Full N-wide rows: the pad columns are zero, so scaling/adding them
            // keeps them zero (the right/D pad columns are zero by construction).
            Mul(state_[row * N], state_[row * N], broadcast_[row * 8], N, 16, rp);
            PipeBarrier<PIPE_V>();
            Add(state_[row * N], state_[row * N], in, 16 * N);
            in_.FreeTensor(in);
            PipeBarrier<PIPE_V>();
            auto out = out_.AllocTensor<float>();
            Adds(out, state_[row * N], 0.f, 16 * N);
            out_.EnQue(out);
            out = out_.DeQue<float>();
            if (chunk + 1 < w.chunks) {
                Write(Offset(pub, uint64_t(row) * a.vdim), out, 16, a.vdim);
                if (ADAPT) {
                    WriteFull(Offset(priv, uint64_t(row) * N), out, 16, N);
                }
            } else if (a.final) {
                Write(Offset(a.final, w.State(a) + uint64_t(row) * a.vdim), out, 16, a.vdim);
            }
            out_.FreeTensor(out);
        }
    }

public:
    __aicore__ explicit Vector(AscendC::TPipe &pipe) : pipe_(pipe) {}
    __aicore__ inline void Init() {
        pipe_.InitBuffer(stateBuf_, STATE_FLOATS * sizeof(float));
        pipe_.InitBuffer(gateBuf_, Q * sizeof(float));
        pipe_.InitBuffer(broadcastBuf_, Q * 8 * sizeof(float));
        pipe_.InitBuffer(in_, 2, IN_FLOATS * sizeof(float));
        pipe_.InitBuffer(out_, 2, OUT_FLOATS * sizeof(float));
        state_ = stateBuf_.Get<float>();
        gate_ = gateBuf_.Get<float>();
        broadcast_ = broadcastBuf_.Get<float>();
    }
    __aicore__ inline void Run(const Args &a, const Work<Q, N, VALIDN, ADAPT> &w,
                               uint32_t core, uint32_t lane) {
        using namespace AscendC;
        if(w.chunks==0) {
            if(lane<w.active && a.final) {
                EmptyState::Copy<N>(pipe_,in_,
                    a.initial?Offset(a.initial,w.State(a)):nullptr,
                    Offset(a.final,w.State(a)),a.kdim,a.vdim,VALIDN);
            }
            return;
        }
        const bool active = lane < w.active;
        // Full per-core record stride: P + right + D + control, plus the adapter
        // regions (Hprivate + reserved Wpack/kgpack) when ADAPT.
        constexpr uint32_t SLOT_FLOATS =
            64 * N + 64 * N + Q * N + 64 + (ADAPT ? Q * N + 64 * Q + 64 * Q : 0);
        constexpr uint32_t HPRIV_OFF = 64 * N + 64 * N + Q * N + 64;
        GM_ADDR p = Offset(a.scratch, uint64_t(core) * SLOT_FLOATS);
        GM_ADDR right = Offset(p, 64 * N);
        GM_ADDR d = Offset(right, 64 * N);
        GM_ADDR hpriv = ADAPT ? Offset(p, HPRIV_OFF) : 0;
        if (active) {
            if (a.initial) {
                if (ADAPT) {
                    Duplicate(state_, 0.f, STATE_FLOATS);
                }
                for (uint32_t row = 0; row < Q; row += 16) {
                    auto in = in_.AllocTensor<float>();
                    ReadValid(in, Offset(a.initial, w.State(a) + uint64_t(row) * a.vdim), 16, a.vdim);
                    in_.EnQue(in);
                    in = in_.DeQue<float>();
                    Adds(state_[row * N], in, 0.f, 16 * N);
                    in_.FreeTensor(in);
                }
                // Zero the pad columns explicitly (the copy engine padding form
                // faults on A2; the pad columns are never valid data).
                for (uint32_t row = 0; row < Q; ++row) {
                    Duplicate(state_[row * N + VALIDN], 0.f, N - VALIDN);
                }
            } else {
                Duplicate(state_, 0.f, STATE_FLOATS);
            }
            PipeBarrier<PIPE_V>();
            StoreState(a, w, Offset(a.h, w.Snapshot(a, 0)), hpriv);
            if (ADAPT) {
                // Zero the right record once: the state pad columns are zero, so
                // writing the full rows leaves right cols [VALIDN,N) zero. The S1
                // then refreshes only the VALIDN columns before every D.
                for (uint32_t row = 0; row < 64; row += 16) {
                    auto out = out_.AllocTensor<float>();
                    AscendC::Adds(out, state_[row * N], 0.f, 16 * N);
                    out_.EnQue(out);
                    out = out_.DeQue<float>();
                    WriteFull(Offset(right, uint64_t(row) * N), out, 16, N);
                    out_.FreeTensor(out);
                }
            }
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(H_READY);
        for (uint32_t c = 0; c < w.chunks; ++c) {
            uint32_t start = c * 64, rows = Min(64, w.length - start);
            bool hasP = a.initial || c > 0, update = c + 1 < w.chunks || a.final;
            if (active && update) {
                auto in = in_.AllocTensor<float>();
                GlobalTensor<float> gg;
                gg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(a.g));
                DataCopy(in, gg[w.Input(a, start + rows - 1)], Q);
                in_.EnQue(in);
                in = in_.DeQue<float>();
                Muls(gate_, in, a.exp2 ? 0.6931471805599453F : 1.f, Q);
                in_.FreeTensor(in);
                PipeBarrier<PIPE_V>();
                Exp(gate_, gate_, Q);
                PipeBarrier<PIPE_V>();
                Brcb(broadcast_, gate_, Q / 8, {1, 8});
                PipeBarrier<PIPE_V>();
            }
            if (hasP) {
                CrossCoreWaitFlag<0x2, PIPE_MTE2>(P_READY);
            }
            if (active) {
                S1(a, w, start, rows, p, right, hasP, update);
            }
            if (hasP) {
                CrossCoreSetFlag<0x2, PIPE_MTE2>(P_FREE);
            }
            if (update) {
                CrossCoreSetFlag<0x2, PIPE_MTE3>(RIGHT_READY);
                if (FWDH_D_BLOCK_PIPELINE) {
                    for (uint32_t block = 0; block < Q / 64; ++block) {
                        WaitD(block);
                        if (active) {
                            S3(a, w, c, d, Offset(a.h, w.Snapshot(a, c + 1)), hpriv,
                               block * 64, (block + 1) * 64);
                        }
                    }
                    CrossCoreWaitFlag<0x2, PIPE_MTE2>(RIGHT_FREE);
                } else {
                    CrossCoreWaitFlag<0x2, PIPE_MTE2>(RIGHT_FREE);
                    CrossCoreWaitFlag<0x2, PIPE_MTE2>(D_READY);
                    if (active) {
                        S3(a, w, c, d, Offset(a.h, w.Snapshot(a, c + 1)), hpriv);
                    }
                }
                CrossCoreSetFlag<0x2, PIPE_MTE2>(D_FREE);
                if (c + 1 < w.chunks) {
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(H_READY);
                }
            }
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(DONE);
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(ACK);
    }
};

template <int Q, int N, int VALIDN, bool ADAPT>
__aicore__ inline void CubeWork(Cube<Q, N> &op, const Args &a,
                                const Work<Q, N, VALIDN, ADAPT> &w, uint32_t core) {
    using namespace AscendC;
    constexpr uint32_t SLOT_FLOATS =
        64 * N + 64 * N + Q * N + 64 + (ADAPT ? Q * N + 64 * Q + 64 * Q : 0);
    constexpr uint32_t HPRIV_OFF = 64 * N + 64 * N + Q * N + 64;
    bool hadP = false, hadD = false;
    for (uint32_t c = 0; c < w.chunks; ++c) {
        uint32_t start = c * 64, rows = Min(64, w.length - start);
        bool hasP = a.initial || c > 0, update = c + 1 < w.chunks || a.final;
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(H_READY);
        if (hasP) {
            if (hadP) {
                CrossCoreWaitFlag<0x2, PIPE_FIX>(P_FREE);
            }
            for (uint32_t lane = 0; lane < w.active; ++lane) {
                auto p = Offset(a.scratch, uint64_t(core) * SLOT_FLOATS);
                GM_ADDR bsrc;
                uint32_t bs;
                if (ADAPT) {
                    bsrc = Offset(p, HPRIV_OFF);
                    bs = N;
                } else {
                    bsrc = Offset(a.h, w.Snapshot(a, c));
                    bs = a.vdim;
                }
                op.Multiply(Offset(a.w, w.Input(a, start)), bsrc, p, a.kdim, bs, N, rows, Q);
            }
            CrossCoreSetFlag<0x2, PIPE_FIX>(P_READY);
            hadP = true;
        }
        if (update) {
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(RIGHT_READY);
            if (hadD) {
                CrossCoreWaitFlag<0x2, PIPE_FIX>(D_FREE);
            }
            for (uint32_t lane = 0; lane < w.active; ++lane) {
                auto p = Offset(a.scratch, uint64_t(core) * SLOT_FLOATS);
                GM_ADDR right = Offset(p, 64 * N);
                GM_ADDR d = Offset(right, 64 * N);
                op.BeginRight(right, rows);
                for (uint32_t row = 0; row < Q; row += 64) {
                    op.Multiply(Offset(a.kg, w.Input(a, start) + row), right,
                                Offset(d, uint64_t(row) * N), a.kdim, N, N, 64, rows, true);
                    if (FWDH_D_BLOCK_PIPELINE) {
                        PublishD(row / 64);
                    }
                }
                op.EndRight();
            }
            CrossCoreSetFlag<0x2, PIPE_MTE1>(RIGHT_FREE);
            if (!FWDH_D_BLOCK_PIPELINE) {
                CrossCoreSetFlag<0x2, PIPE_FIX>(D_READY);
            }
            hadD = true;
        }
    }
    if (hadP) {
        CrossCoreWaitFlag<0x2, PIPE_FIX>(P_FREE);
    }
    if (hadD) {
        CrossCoreWaitFlag<0x2, PIPE_FIX>(D_FREE);
    }
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(DONE);
    CrossCoreSetFlag<0x2, PIPE_MTE2>(ACK);
}
} // namespace GDN::Arch22::FwdHGen
