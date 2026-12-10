// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
// Pack modes (W2): K60/K100 with real GM strides. Q=Kp (64/128), internal N=64.
// Alignment rules learned on A2: MTE addresses and block lengths must be 32B
// aligned; the real-stride tensors (60/100 columns) can therefore only be
// moved in 32B-multiple chunks — all UB-side staging keeps the 64-float row
// stride (32B aligned), and the GM side is accessed with per-row or single
// contiguous blocks. The running state stays [Q,64] with the pad rows (k>=K)
// and pad columns (v>=validN) zero; the S3 updates only rows < K.
#include "probe.h"

namespace GDN::Arch22::FwdHGen {

template <int Q>
struct PackWork {
    uint32_t batch, head, vcol, validN, active, chunks;
    uint32_t length;
    uint64_t tokenBase, chunkBase;
    bool packed;
    __aicore__ PackWork(const Args &a, uint32_t task) {
        const uint32_t vtiles = (a.vdim + 63) / 64;
        vcol = task % vtiles * 64;
        validN = Min(64, a.vdim - vcol);
        head = (task / vtiles) % a.heads;
        batch = task / (vtiles * a.heads);
        active = 1;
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

template <int Q, bool DIRECT = false>
class PackVector {
    AscendC::TPipe &pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stateBuf_, gateBuf_, broadcastBuf_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> in_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> out_;
    using F = AscendC::LocalTensor<float>;
    F state_, gate_, broadcast_;
    static constexpr uint32_t STATE_FLOATS = Q * 64;
    static constexpr uint32_t IN_FLOATS = 16 * 64 * 2;
    // PackInput stages W/kg rows at a Q-float stride (K100 has k=100 > 64), so
    // the out staging must hold 16 full Q-wide rows, not 16 x 64.
    static constexpr uint32_t OUT_FLOATS = 16 * Q;

    // Single contiguous block copies (UB side 32B aligned).
    __aicore__ inline void ReadBlk(F dst, GM_ADDR src, uint32_t floats) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src));
        AscendC::DataCopyExtParams cp{1, floats * 4, 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(dst, gm, cp, pad);
    }
    __aicore__ inline void WriteBlk(GM_ADDR dst, F src, uint32_t floats) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        AscendC::DataCopyExtParams cp{1, floats * 4, 0, 0, 0};
        AscendC::DataCopyPad(gm, src, cp);
    }
    // 64-wide multi-block copies for the internal records.
    __aicore__ inline void WriteW64(GM_ADDR dst, F src, uint32_t rows) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(rows), 256, 0, 0, 0};
        AscendC::DataCopyPad(gm, src, cp);
    }
    __aicore__ inline void ReadW64(F dst, GM_ADDR src, uint32_t rows) {
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src));
        AscendC::DataCopyExtParams cp{static_cast<uint16_t>(rows), 256, 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(dst, gm, cp, pad);
    }
    // Per-row reads of `width` real columns into the 64-strided UB staging.
    __aicore__ inline void ReadRows64(F dst, GM_ADDR src, uint32_t rows, uint32_t width, uint32_t stride) {
        for (uint32_t r = 0; r < rows; ++r) {
            ReadBlk(dst[r * 64], Offset(src, uint64_t(r) * stride), width);
        }
    }
    // Per-row writes of `width` real columns from the 64-strided UB staging.
    __aicore__ inline void WriteRows64(GM_ADDR dst, F src, uint32_t rows, uint32_t width, uint32_t stride) {
        for (uint32_t r = 0; r < rows; ++r) {
            WriteBlk(Offset(dst, uint64_t(r) * stride), src[r * 64], width);
        }
    }
    // Pack rows x K real cols into the private [64,Q] buffer. The pad columns
    // are never written (stale, but harmless: the H rows k>=K are zero).
    // src must already include the (batch,head,token) base of this work.
    __aicore__ inline void PackInput(GM_ADDR dst, GM_ADDR src, uint32_t rows, uint32_t k) {
        // Stage at the full Q-float row stride: K100 has k=100 real columns, which
        // overflows a 64-float staging row and corrupts the neighbouring row (and
        // reads out-of-bounds at the last row of each 16-row group). Q>=k always,
        // so the Q-wide staging never overflows; the pad columns (k..Q) stay stale
        // and are harmless because the H rows k>=K are zero.
        for (uint32_t row = 0; row < rows; row += 16) {
            uint32_t n = Min(16, rows - row);
            auto in = in_.AllocTensor<float>();
            for (uint32_t r = 0; r < n; ++r) {
                ReadBlk(in[r * Q], Offset(src, uint64_t(row + r) * k), k);
            }
            in_.EnQue(in);
            in = in_.DeQue<float>();
            auto out = out_.AllocTensor<float>();
            AscendC::Adds(out, in, 0.f, 16 * Q);
            in_.FreeTensor(in);
            out_.EnQue(out);
            out = out_.DeQue<float>();
            for (uint32_t r = 0; r < n; ++r) {
                WriteBlk(Offset(dst, uint64_t(row + r) * Q), out[r * Q], k);
            }
            AscendC::PipeBarrier<PIPE_MTE3>();
            out_.FreeTensor(out);
        }
    }
    __aicore__ inline void StoreState(const Args &a, const PackWork<Q> &w, GM_ADDR pub, GM_ADDR priv) {
        const uint32_t k = a.kdim;
        for (uint32_t row = 0; row < Q; row += 16) {
            auto out = out_.AllocTensor<float>();
            AscendC::Adds(out, state_[row * 64], 0.f, 16 * 64);
            out_.EnQue(out);
            out = out_.DeQue<float>();
            // The public h has exactly k rows: writing the Q-k zero pad rows
            // overruns this head's region and lands on the NEXT work's first
            // rows (head/batch +1), racing with that work's own snapshot and
            // zeroing it (the observed H[0] rows-0..Q-k-1 loss). The private
            // H record keeps all Q rows (pads must stay zero for the Cube).
            if (row < k) {
                WriteRows64(Offset(pub, uint64_t(row) * a.vdim), out, Min(16, k - row),
                            w.validN, a.vdim);
            }
            if constexpr (!DIRECT) {
                WriteW64(Offset(priv, uint64_t(row) * 64), out, 16);
            }
            AscendC::PipeBarrier<PIPE_MTE3>();
            out_.FreeTensor(out);
        }
    }
    __aicore__ inline void S1(const Args &a, const PackWork<Q> &w, uint32_t start, uint32_t rows,
                              GM_ADDR p, GM_ADDR right, bool hasP, bool update) {
        using namespace AscendC;
        for (uint32_t row = 0; row < rows; row += 16) {
            uint32_t n = Min(16, rows - row);
            auto in = in_.AllocTensor<float>();
            ReadRows64(in, Offset(a.u, w.InputV(a, start + row) + w.vcol), n, w.validN, a.vdim);
            if (hasP) {
                ReadRows64(in[16 * 64], Offset(p, uint64_t(row) * 64), n, w.validN, 64);
            }
            in_.EnQue(in);
            in = in_.DeQue<float>();
            auto out = out_.AllocTensor<float>();
            for (uint32_t r = 0; r < n; ++r) {
                if (hasP) {
                    Sub(out[r * 64], in[r * 64], in[16 * 64 + r * 64], w.validN);
                } else {
                    Adds(out[r * 64], in[r * 64], 0.f, w.validN);
                }
            }
            in_.FreeTensor(in);
            out_.EnQue(out);
            out = out_.DeQue<float>();
            WriteRows64(Offset(a.v, w.InputV(a, start + row) + w.vcol), out, n, w.validN, a.vdim);
            if (update) {
                WriteRows64(Offset(right, uint64_t(row) * 64), out, n, w.validN, 64);
            }
            AscendC::PipeBarrier<PIPE_MTE3>();
            out_.FreeTensor(out);
        }
    }
    // Masked state update: only rows < k are updated; D rows in [k,align16(k))
    // are read but not applied (invalid rows are never operated on).
    __aicore__ inline void S3(const Args &a, const PackWork<Q> &w, uint32_t chunk, uint32_t k,
                              GM_ADDR d, GM_ADDR pub, GM_ADDR priv, uint32_t first, uint32_t end) {
        using namespace AscendC;
        for (uint32_t row = first; row < end; row += 16) {
            auto in = in_.AllocTensor<float>();
            ReadW64(in, Offset(d, uint64_t(row) * 64), 16);
            in_.EnQue(in);
            in = in_.DeQue<float>();
            uint32_t apply = row < k ? Min(16, k - row) : 0;
            if (apply > 0) {
                BinaryRepeatParams rp{1, 1, 0, 8, 8, 1};
                // Always decay the full 16-row block: the non-16-multiple repeat
                // mis-scaled the tail rows (K60 H[c1] rows 56-59 residual). The pad
                // rows (>=k) are zero and gate is 1 there, so the full Mul keeps them
                // zero; the Add below still applies only the `apply` valid rows.
                Mul(state_[row * 64], state_[row * 64], broadcast_[row * 8], 64, 16, rp);
                PipeBarrier<PIPE_V>();
                Add(state_[row * 64], state_[row * 64], in, apply * 64);
                PipeBarrier<PIPE_V>();
            }
            in_.FreeTensor(in);
            if (apply > 0) {
                auto out = out_.AllocTensor<float>();
                Adds(out, state_[row * 64], 0.f, 16 * 64);
                out_.EnQue(out);
                out = out_.DeQue<float>();
                if (chunk + 1 < w.chunks) {
                    WriteRows64(Offset(pub, uint64_t(row) * a.vdim), out, apply, w.validN, a.vdim);
                    if constexpr (!DIRECT) {
                        WriteW64(Offset(priv, uint64_t(row) * 64), out, 16);
                    }
                } else if (a.final) {
                    WriteRows64(Offset(a.final, w.State(a) + uint64_t(row) * a.vdim), out, apply,
                                w.validN, a.vdim);
                }
                AscendC::PipeBarrier<PIPE_MTE3>();
                out_.FreeTensor(out);
            }
        }
    }

public:
    __aicore__ explicit PackVector(AscendC::TPipe &pipe) : pipe_(pipe) {}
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
    __aicore__ inline void Run(const Args &a, const PackWork<Q> &w, uint32_t core, uint32_t lane) {
        using namespace AscendC;
        if(w.chunks==0) {
            if(lane<w.active && a.final) {
                EmptyState::Copy<64>(pipe_,in_,
                    a.initial?Offset(a.initial,w.State(a)):nullptr,
                    Offset(a.final,w.State(a)),a.kdim,a.vdim,w.validN);
            }
            return;
        }
        const bool active = lane < w.active;
        constexpr uint32_t SLOT_FLOATS = 64 * 64 + 64 * 64 + Q * 64 + 64 +
            (DIRECT ? 0 : 64 * Q + 64 * Q + Q * 64);
        constexpr uint32_t WPACK_OFF = 64 * 64 + 64 * 64 + Q * 64 + 64;
        constexpr uint32_t KGPACK_OFF = WPACK_OFF + 64 * Q;
        constexpr uint32_t HPRIV_OFF = KGPACK_OFF + 64 * Q;
        GM_ADDR p = Offset(a.scratch, uint64_t(core) * SLOT_FLOATS);
        GM_ADDR right = Offset(p, 64 * 64);
        GM_ADDR d = Offset(right, 64 * 64);
        GM_ADDR wpack = DIRECT ? nullptr : Offset(p, WPACK_OFF);
        GM_ADDR kgpack = DIRECT ? nullptr : Offset(p, KGPACK_OFF);
        GM_ADDR hpriv = DIRECT ? nullptr : Offset(p, HPRIV_OFF);
        const uint32_t k = a.kdim;
        if (active) {
            if (a.initial) {
                Duplicate(state_, 0.f, STATE_FLOATS);
                for (uint32_t row = 0; row < k; row += 16) {
                    uint32_t n = Min(16, k - row);
                    auto in = in_.AllocTensor<float>();
                    ReadRows64(in, Offset(a.initial, w.State(a) + uint64_t(row) * a.vdim),
                               n, w.validN, a.vdim);
                    in_.EnQue(in);
                    in = in_.DeQue<float>();
                    // Per-row fill; the pad columns keep the initial zeros.
                    for (uint32_t r = 0; r < n; ++r) {
                        Adds(state_[(row + r) * 64], in[r * 64], 0.f, w.validN);
                    }
                    in_.FreeTensor(in);
                }
            } else {
                Duplicate(state_, 0.f, STATE_FLOATS);
            }
            PipeBarrier<PIPE_V>();
            if constexpr (!DIRECT) {
                PackInput(wpack, Offset(a.w, w.Input(a, 0)), Min(64, w.length), k);
                PackInput(kgpack, Offset(a.kg, w.Input(a, 0)), Min(64, w.length), k);
            }
            StoreState(a, w, Offset(a.h, w.Snapshot(a, 0)), hpriv);
            // Zero the right record once (the state pads are zero); the S1 then
            // refreshes only the valid columns before every D.
            for (uint32_t row = 0; row < 64; row += 16) {
                auto out = out_.AllocTensor<float>();
                AscendC::Adds(out, state_[row * 64], 0.f, 16 * 64);
                out_.EnQue(out);
                out = out_.DeQue<float>();
                WriteW64(Offset(right, uint64_t(row) * 64), out, 16);
                AscendC::PipeBarrier<PIPE_MTE3>();
                out_.FreeTensor(out);
            }
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(H_READY);
        for (uint32_t c = 0; c < w.chunks; ++c) {
            uint32_t start = c * 64, rows = Min(64, w.length - start);
            bool hasP = a.initial || c > 0, update = c + 1 < w.chunks || a.final;
            if (active && update) {
                Duplicate(gate_, 1.f, Q);
                auto in = in_.AllocTensor<float>();
                GlobalTensor<float> gg;
                gg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(a.g));
                // The real-K gate read (k=60 -> 240B, k=100 -> 400B) is not a
                // 32B-multiple length; A2 drops the tail (k%8) floats, leaving the
                // last 4 gates stale (H[c] 56-59 for K60, 96-99 for K100). Read a
                // 32B-multiple superset and process only the valid k gates (the
                // pad rows keep gate_=1 from the Duplicate above).
                if constexpr (DIRECT) {
                    // Exact real-K read: the last packed token may be the end
                    // of the allocation. DataCopyPad handles the final bytes.
                    ReadBlk(in, Offset(a.g, w.Input(a, start + rows - 1)), k);
                } else {
                    uint32_t gk = (k + 7) / 8 * 8;
                    DataCopy(in, gg[w.Input(a, start + rows - 1)], gk);
                }
                in_.EnQue(in);
                in = in_.DeQue<float>();
                Muls(gate_, in, a.exp2 ? 0.6931471805599453F : 1.f, k);
                in_.FreeTensor(in);
                PipeBarrier<PIPE_V>();
                Exp(gate_, gate_, k);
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
                for (uint32_t block = 0; block < Q / 64; ++block) {
                    WaitD(block);
                    if (active) {
                        const uint32_t physEnd = Min(block * 64 + 64, (k + 15) / 16 * 16);
                        if (physEnd > block * 64) {
                            S3(a, w, c, k, d, Offset(a.h, w.Snapshot(a, c + 1)), hpriv,
                               block * 64, physEnd);
                        }
                    }
                }
                CrossCoreWaitFlag<0x2, PIPE_MTE2>(RIGHT_FREE);
                // Pack the next chunk only AFTER the cube has fully consumed
                // this chunk's wpack/kgpack (RIGHT_FREE means EndRight done).
                // H_READY(c+1) is set with PIPE_MTE3 below, so the flag is
                // raised only after these pack writes have landed in GM; the
                // cube's WH(c+1) therefore reads the completed pack.
                if constexpr (!DIRECT) {
                    if (active && c + 1 < w.chunks) {
                        PackInput(wpack, Offset(a.w, w.Input(a, start + 64)),
                                  Min(64, w.length - start - 64), k);
                        PackInput(kgpack, Offset(a.kg, w.Input(a, start + 64)),
                                  Min(64, w.length - start - 64), k);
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

template <int Q>
__aicore__ inline void PackCubeWork(Cube<Q, 64> &op, const Args &a, const PackWork<Q> &w,
                                    uint32_t core) {
    using namespace AscendC;
    constexpr uint32_t SLOT_FLOATS = 64 * 64 + 64 * 64 + Q * 64 + 64 + 64 * Q + 64 * Q + Q * 64;
    constexpr uint32_t WPACK_OFF = 64 * 64 + 64 * 64 + Q * 64 + 64;
    constexpr uint32_t KGPACK_OFF = WPACK_OFF + 64 * Q;
    constexpr uint32_t HPRIV_OFF = KGPACK_OFF + 64 * Q;
    bool hadP = false, hadD = false;
    for (uint32_t c = 0; c < w.chunks; ++c) {
        uint32_t start = c * 64, rows = Min(64, a.tokens - start);
        bool hasP = a.initial || c > 0, update = c + 1 < w.chunks || a.final;
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(H_READY);
        if (hasP) {
            if (hadP) {
                CrossCoreWaitFlag<0x2, PIPE_FIX>(P_FREE);
            }
            for (uint32_t lane = 0; lane < w.active; ++lane) {
                auto p = Offset(a.scratch, uint64_t(core) * SLOT_FLOATS);
                op.Multiply(Offset(p, WPACK_OFF), Offset(p, HPRIV_OFF), p, Q, 64, 64, rows, Q);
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
                GM_ADDR right = Offset(p, 64 * 64);
                GM_ADDR d = Offset(right, 64 * 64);
                op.BeginRight(right, rows);
                for (uint32_t row = 0; row < Q; row += 64) {
                    // Offset() yields a byte address: the K-block offset must be
                    // added in FLOATS to the region base before Offset, not to
                    // the byte address afterwards (+row bytes == +row/4 floats,
                    // which misread kgpack cols 16-79 for the K100 block 1 and
                    // corrupted H rows 64-99).
                    op.Multiply(Offset(p, KGPACK_OFF + uint64_t(row)), right,
                                Offset(d, uint64_t(row) * 64), Q, 64, 64, 64, rows, true);
                    PublishD(row / 64);
                }
                op.EndRight();
            }
            CrossCoreSetFlag<0x2, PIPE_MTE1>(RIGHT_FREE);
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

// K60/K100 direct-load qualification. This keeps only P/right/D/control in
// scratch. W and kg use the public real-K row stride, and H uses the public
// real-V stride. The Cube pads invalid M/K/N positions in L1 before MMAD.
// If a device rejects an individual unaligned operand, qualify a bounded
// adapter for that operand only; never silently reuse the all-operand pack.
template <int Q>
__aicore__ inline void DirectCubeWork(Cube<Q, 64> &op, const Args &a,
                                      const PackWork<Q> &w, uint32_t core) {
    using namespace AscendC;
    constexpr uint32_t SLOT_FLOATS = 64 * 64 + 64 * 64 + Q * 64 + 64;
    bool hadP = false, hadD = false;
    GM_ADDR p = Offset(a.scratch, uint64_t(core) * SLOT_FLOATS);
    GM_ADDR right = Offset(p, 64 * 64);
    GM_ADDR d = Offset(right, 64 * 64);
    for (uint32_t c = 0; c < w.chunks; ++c) {
        const uint32_t start = c * 64, rows = Min(64, w.length - start);
        const bool hasP = a.initial || c > 0;
        const bool update = c + 1 < w.chunks || a.final;
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(H_READY);
        if (hasP) {
            if (hadP) CrossCoreWaitFlag<0x2, PIPE_FIX>(P_FREE);
            op.Multiply(Offset(a.w, w.Input(a, start)),
                        Offset(a.h, w.Snapshot(a, c)), p,
                        a.kdim, a.vdim, 64, rows, a.kdim, false, w.validN);
            CrossCoreSetFlag<0x2, PIPE_FIX>(P_READY);
            hadP = true;
        }
        if (update) {
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(RIGHT_READY);
            if (hadD) CrossCoreWaitFlag<0x2, PIPE_FIX>(D_FREE);
            op.BeginRight(right, rows);
            for (uint32_t row = 0; row < a.kdim; row += 64) {
                op.Multiply(Offset(a.kg, w.Input(a, start) + row), right,
                            Offset(d, uint64_t(row) * 64),
                            a.kdim, 64, 64, Min(64, a.kdim - row), rows,
                            true);
                PublishD(row / 64);
            }
            op.EndRight();
            CrossCoreSetFlag<0x2, PIPE_MTE1>(RIGHT_FREE);
            hadD = true;
        }
    }
    if (hadP) CrossCoreWaitFlag<0x2, PIPE_FIX>(P_FREE);
    if (hadD) CrossCoreWaitFlag<0x2, PIPE_FIX>(D_FREE);
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(DONE);
    CrossCoreSetFlag<0x2, PIPE_MTE2>(ACK);
}
} // namespace GDN::Arch22::FwdHGen
