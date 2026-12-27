#pragma once
#include "../common_headers.h"

#include "vector_sync.h"

#include "layout.h"
namespace KdaBackward {
template <bool General, bool Wide>
class Vector : public Layout {
public:
    Sequence seq;
    VectorSync syncCV;

    template <class T>
    __aicore__ inline __gm__ T *ReadTile(uint64_t address, int64_t chunk, uint64_t start, KdaBackward::Tile tile) const
    {
        if constexpr (General)
            return seq.Read<T>(address, chunk, start, tile);
        return reinterpret_cast<__gm__ T *>(address) + start;
    }

    __aicore__ inline uint32_t GateStride(int64_t chunk) const
    {
        return General && seq.Partial(chunk) ? 1 : headNum;
    }

    int64_t seqlen = 0;
    int64_t chunkNum = 0;
    int64_t headNum = 0;
    float scale = 0.0f;
    float lowerBound = -5.0f;
    uint64_t aqk_gm = 0, vNew_gm = 0, dO_gm = 0, h_gm = 0;
    uint64_t qg_scaled_gm = 0, kg_gm = 0, gk_gm = 0;
    uint64_t q_gm = 0, k_gm = 0, v_gm = 0, akk_gm = 0;
    uint64_t rawG_gm = 0, beta_gm = 0, aLog_gm = 0, dtBias_gm = 0;
    uint64_t q_rstd_gm = 0, k_rstd_gm = 0;
    uint64_t dq_gm = 0, dk_gm = 0, dv_gm = 0, db_gm = 0, dg_gm = 0;
    uint64_t dA_gm = 0, dBias_gm = 0;

    // Shared AIV buffer/layout helpers and V2 Prepare vector microtasks.

    static constexpr CastTrait KDA_FP32_TO_BF16_RNE = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::MERGING,
                                                       AscendC::RoundMode::CAST_RINT};
    static constexpr CastTrait KDA_FP32_TO_BF16_RNE_ONE = {RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                                           AscendC::RoundMode::CAST_RINT};

    template <typename T>
    __aicore__ inline AscendC::LocalTensor<T> KdaUB(uint32_t id, uint32_t bytes)
    {
        return AscendC::LocalTensor<T>(AscendC::TPosition::VECCALC, addrUB[id] * 512, bytes / sizeof(T));
    }

    template <typename T>
    __aicore__ inline __ubuf__ T *KdaUBPtr(uint32_t id, uint32_t bytes)
    {
        return reinterpret_cast<__ubuf__ T *>(KdaUB<T>(id, bytes).GetPhyAddr());
    }

    template <typename T>
    __aicore__ inline AscendC::LocalTensor<T> KdaL1(uint32_t id, uint32_t bytes)
    {
        return AscendC::LocalTensor<T>(AscendC::TPosition::A1, addrL1[id] * 1024, bytes / sizeof(T));
    }

    __aicore__ inline int64_t KdaChunk(int loop_id, int lane) const
    {
        // Consume an odd last lane on a safe input. Its outputs and atomics are suppressed.
        const int64_t index = chunkNum - 1 - (2 * loop_id + lane);
        return General && index < 0 ? 0 : index;
    }

    __aicore__ inline int64_t KdaHead() const
    {
        if constexpr (General)
            return seq.head;
        return AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    }

    __aicore__ inline int64_t KdaTokenOffset(int64_t chunk, int width) const
    {
        if constexpr (General)
            return (seq.token + chunk * 32) * width;
        return (KdaHead() * seqlen + chunk * 32) * width;
    }

    __aicore__ inline int64_t KdaGateOffset(int64_t chunk) const
    {
        if constexpr (General)
            return (seq.gate + chunk * 32 * headNum) * 128;
        return chunk * 32 * headNum * 128 + KdaHead() * 128;
    }

    __aicore__ inline uint32_t KdaSubBlock() const
    {
        return static_cast<uint32_t>(AscendC::GetSubBlockIdx()) & 1U;
    }

    template <typename T>
    __aicore__ inline void KdaPublishBands(AscendC::LocalTensor<T> l1, AscendC::LocalTensor<T> ub,
                                           uint32_t countPerBand, bool paired, uint32_t rows = 32)
    {
        const uint32_t sub = KdaSubBlock();
        const uint32_t width = countPerBand / rows;
        const uint32_t blockCount = rows * 16;
        const uint32_t burstBytes = blockCount * sizeof(T);
        const uint32_t bursts = (width / 16) * (paired ? 2 : 1);
        // Compact and residual are consecutive at the same burst cadence in both
        // UB and L1, so a paired publish needs no second descriptor.
        const auto blocks = static_cast<uint16_t>(burstBytes / 32);
        AscendC::DataCopy(l1[sub * blockCount], ub,
                          AscendC::DataCopyParams{static_cast<uint16_t>(bursts), blocks, 0, blocks});
    }

    template <int LANE>
    __aicore__ inline void prep_daqk_scale_impl(int loop_id, uint32_t prep_da_post, uint32_t prep_da_vec,
                                                uint32_t prep_da_raw)
    {
        auto *raw = KdaUBPtr<float>(prep_da_raw, 2 * 1024);
        auto *post = KdaUBPtr<bfloat16_t>(prep_da_post, 2 * 1024);
        auto *nd = KdaUBPtr<float>(prep_da_vec, 64);
        const uint32_t sub = KdaSubBlock();
        __VEC_SCOPE__
        {
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> zero;
            Duplicate(zero, 0.0f, full);
            for (uint16_t row = 0; row < 16; ++row) {
                const uint32_t offset = row * 32;
                RegTensor<float> input, diag;
                LoadAlign(input, raw + offset);
                // fin_intra_x/y consume only the local diagonal. Produce those 16
                // FP32 values directly instead of selecting/scaling/storing 16x32.
                LoadIn<float, true>(diag, raw + offset + sub * 16 + row);
                Muls(diag, diag, scale, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(nd + row, diag, full);
                RegTensor<float> mmadValue, strictInput;
                uint32_t strictCount = sub * 16 + row;
                MaskReg strictLower = UpdateMask<float>(strictCount);
                Select(strictInput, input, zero, strictLower);
                Muls(mmadValue, strictInput, scale, full);
                Muls(mmadValue, mmadValue, 65536.0f, full);
                // Reuse the same values for the paired NZ publication.
                RegTensor<bfloat16_t> high, low, packed, unused;
                RegTensor<float> highFp, residual;
                Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE>(high, mmadValue, full);
                Cast<float, bfloat16_t, ctHalf2Fp32Zero>(highFp, high, full);
                Sub(residual, mmadValue, highFp, full);
                Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE>(low, residual, full);
                RegTensor<uint16_t> column, block;
                MaskReg indexMask = CreateMask<half, MaskPattern::ALL>();
                RegTensor<uint16_t> nzIndex;
                Arange(reinterpret_cast<RegTensor<int16_t> &>(column), int16_t(0));
                ShiftRights(block, column, int16_t(4), indexMask);
                Muls(block, block, uint16_t(240), indexMask);
                Add(nzIndex, column, block, indexMask);
                uint32_t count = 32;
                MaskReg mask = UpdateMask<bfloat16_t>(count);
                DeInterleave(packed, unused, high, high);
                Scatter(post + row * 16, packed, nzIndex, mask);
                DeInterleave(packed, unused, low, low);
                Scatter(post + 512 + row * 16, packed, nzIndex, mask);
            }
        }
    }

    template <int LANE>
    __aicore__ inline void prep_daqk_publish_impl(int loop_id, uint32_t prep_da, uint32_t prep_da_post)
    {
        KdaPublishBands(KdaL1<bfloat16_t>(prep_da, 4 * 1024), KdaUB<bfloat16_t>(prep_da_post, 2 * 1024), 512, true, 16);
    }

    // Dhu AIV state-resident microtasks. No dh/dvScan GM address exists here.
    static constexpr float KDA_LN2 = 0.6931471805599453f;
    static constexpr uint32_t KDA_H65_UB_BYTES = 33 * 512;
    static constexpr uint32_t KDA_H65_FV_STRIDE = 65 * 16;

    template <int LANE>
    __aicore__ inline void dhu_gk_load_impl(int loop_id, uint32_t dhu_gk)
    {
        const int64_t chunk = KdaChunk(loop_id, LANE);
        AscendC::GlobalTensor<float> gm;
        gm.SetGlobalBuffer(ReadTile<float>(gk_gm, chunk, KdaTokenOffset(chunk, 128), KdaBackward::G) + 31 * 128 +
                           KdaSubBlock() * 64);
        auto ub = KdaUB<float>(dhu_gk, 512);
        AscendC::DataCopy(ub, gm, 64);
    }

    template <int LANE>
    __aicore__ inline void dhu_snapshot_impl(int loop_id, uint32_t dhu_dh, uint32_t dhu_rh, uint32_t dhu_state,
                                             uint32_t dhu_h_ub)
    {
        auto *state = KdaUBPtr<bfloat16_t>(dhu_state, 16 * 1024);
        // dhu_dh is a zero-copy alias used to separate PIPE_V state consumers
        // from the PIPE_MTE3_V publisher; no snapshot copy remains.
        auto *h = KdaUBPtr<bfloat16_t>(dhu_h_ub, KDA_H65_UB_BYTES);
        auto *rH = KdaUBPtr<float>(dhu_rh, 256);
        __VEC_SCOPE__
        {
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            MaskReg bfMask = CreateMask<half, MaskPattern::ALL>();
            uint32_t maskCount = 8;
            MaskReg mask8 = AscendC::Reg::UpdateMask<float, AscendC::Reg::RegTraitNumOne>(maskCount);
            for (uint16_t j = 0; j < 4; ++j) {
                for (uint16_t half = 0; half < 2; ++half) {
                    RegTensor<float> acc, pairSum;
                    Duplicate(acc, 0.0f, full);
#pragma unroll 2
                    for (uint16_t fv = 0; fv < 8; ++fv) {
                        const uint32_t hOffset = fv * KDA_H65_FV_STRIDE + j * 256 + half * 128;
                        const uint32_t stateOffset = fv * 1024 + j * 256 + half * 128;
                        RegTensor<bfloat16_t> hb, db;
                        RegTensor<float> h0, h1, d0, d1;
                        LoadIn<bfloat16_t, false>(hb, h + hOffset);
                        LoadIn<bfloat16_t, false>(db, state + stateOffset);
                        CastHalf2Float<bfloat16_t>(h0, h1, hb, bfMask);
                        CastHalf2Float<bfloat16_t>(d0, d1, db, bfMask);
                        Mul(h0, h0, d0, full);
                        Mul(h1, h1, d1, full);
                        // ZERO/ONE casts select even/odd columns. Their lane-wise sum
                        // leaves eight adjacent-column partial sums for each NZ row.
                        Add(pairSum, h0, h1, full);
                        Add(acc, acc, pairSum, full);
                    }
                    // A 32B DataBlock holds eight FP32 values, so each block reduces
                    // to one row dot product and the low eight lanes are stored.
                    AscendC::Reg::ReduceDataBlock<AscendC::Reg::ReduceType::SUM>(acc, acc, full);
                    StoreAlign(rH + j * 16 + half * 8, acc, mask8);
                }
            }
        }
    }

    template <int LANE>
    __aicore__ inline void dhu_rh_publish_impl(int loop_id, uint32_t dhu_rh_l1, uint32_t dhu_rh)
    {
        auto l1 = KdaL1<float>(dhu_rh_l1, 512);
        auto ub = KdaUB<float>(dhu_rh, 256);
        AscendC::DataCopy(l1[KdaSubBlock() * 64], ub, 64);
    }

    template <int LANE>
    __aicore__ inline void dhu_dh_publish_impl(int loop_id, uint32_t dhu_dh_l1, uint32_t dhu_dh)
    {
        KdaPublishBands(KdaL1<bfloat16_t>(dhu_dh_l1, 32 * 1024), KdaUB<bfloat16_t>(dhu_dh, 16 * 1024), 8192, false, 64);
    }

    template <int LANE>
    __aicore__ inline void dhu_dvs_add_impl(int loop_id, uint32_t dhu_dvs, uint32_t dhu_ds_acc, uint32_t prep_dv0_ub)
    {
        auto *acc = KdaUBPtr<bfloat16_t>(dhu_ds_acc, 4 * 1024);
        auto *dv0 = KdaUBPtr<float>(prep_dv0_ub, 8 * 1024);
        auto *out = KdaUBPtr<bfloat16_t>(dhu_dvs, 4 * 1024);
        __VEC_SCOPE__
        {
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            MaskReg bfMask = CreateMask<half, MaskPattern::ALL>();
            for (uint16_t row = 0; row < 16; ++row) {
                const uint32_t offset = row * 128;
                RegTensor<bfloat16_t> accRaw, packed;
                RegTensor<float> a0, a1, b0, b1;
                // Both NZ inputs are fully read before the aliased output is written.
                LoadIn<bfloat16_t, false>(accRaw, acc + offset);
                KdaLoadF32(b0, b1, dv0 + offset, full);
                CastHalf2Float<bfloat16_t>(a0, a1, accRaw, bfMask);
                Add(a0, a0, b0, full);
                Add(a1, a1, b1, full);
                Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE_ONE>(packed, a1, full);
                Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE>(packed, a0, full);
                StoreAlign(out + offset, packed, bfMask);
            }
        }
    }

    template <int LANE>
    __aicore__ inline void dhu_dvs_publish_impl(int loop_id, uint32_t dhu_dvs_l1, uint32_t dhu_dvs)
    {
        KdaPublishBands(KdaL1<bfloat16_t>(dhu_dvs_l1, 8 * 1024), KdaUB<bfloat16_t>(dhu_dvs, 4 * 1024), 2048, false, 16);
    }

    template <int LANE>
    __aicore__ inline void dhu_state_partial_impl(int loop_id, uint32_t dhu_partial, uint32_t dhu_state,
                                                  uint32_t dhu_tq, uint32_t dhu_gk)
    {
        // Both unrolled lanes share slot 30. It holds the previous FP32 dH
        // between chunks and the partial update until termW arrives.
        auto *termQ = KdaUBPtr<float>(dhu_tq, 32 * 1024);
        auto *gate = KdaUBPtr<float>(dhu_gk, 512);
        auto *partial = KdaUBPtr<float>(30, 32 * 1024);
        __VEC_SCOPE__
        {
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            for (uint16_t j = 0; j < 4; ++j) {
                for (uint16_t half = 0; half < 2; ++half) {
                    RegTensor<float> factor;
                    DataCopy<float, LoadDist::DIST_E2B_B32>(factor, gate + j * 16 + half * 8);
                    Muls(factor, factor, KDA_LN2, full);
                    Exp(factor, factor, full);
                    for (uint16_t fv = 0; fv < 8; ++fv) {
                        const uint32_t offset = fv * 1024 + j * 256 + half * 128;
                        RegTensor<float> s0, s1, q0, q1;
                        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(s0, s1, partial + offset);
                        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(q0, q1, termQ + offset);
                        Mul(s0, s0, factor, full);
                        Mul(s1, s1, factor, full);
                        Add(s0, s0, q0, full);
                        Add(s1, s1, q1, full);
                        StoreAlign<float, StoreDist::DIST_INTLV_B32>(partial + offset, s0, s1, full);
                    }
                }
            }
        }
    }

    template <int LANE>
    __aicore__ inline void dhu_state_final_impl(int loop_id, uint32_t dhu_state, uint32_t dhu_partial, uint32_t dhu_tw)
    {
        auto *state = KdaUBPtr<bfloat16_t>(dhu_state, 16 * 1024);
        auto *partial = KdaUBPtr<float>(30, 32 * 1024);
        auto *termW = KdaUBPtr<float>(dhu_tw, 32 * 1024);
        __VEC_SCOPE__
        {
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            MaskReg bfMask = CreateMask<half, MaskPattern::ALL>();
            for (uint16_t j = 0; j < 4; ++j) {
                for (uint16_t fv = 0; fv < 8; ++fv) {
                    for (uint16_t half = 0; half < 2; ++half) {
                        const uint32_t offset = fv * 1024 + j * 256 + half * 128;
                        RegTensor<float> value0, value1, w0, w1;
                        RegTensor<bfloat16_t> packed;
                        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(value0, value1, partial + offset);
                        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(w0, w1, termW + offset);
                        Sub(value0, value0, w0, full);
                        Sub(value1, value1, w1, full);
                        // Keep the recurrence in FP32. dhu_state is the BF16 snapshot for rH and Cube.
                        StoreAlign<float, StoreDist::DIST_INTLV_B32>(partial + offset, value0, value1, full);
                        Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE_ONE>(packed, value1, full);
                        Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE>(packed, value0, full);
                        StoreAlign(state + offset, packed, bfMask);
                    }
                }
            }
        }
    }

    // Finalize AIV input, WY/base and local operand microtasks.
    template <int Lane>
    __aicore__ inline AscendC::LocalTensor<float> RawHi() const
    {
        return AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, (248 + Lane * 4) * 1024, 1024);
    }

    __aicore__ inline uint32_t ValidRows(int loop, int lane) const
    {
        if constexpr (!General)
            return 16;
        const int64_t c = chunkNum - 1 - (2 * loop + lane);
        if (c < 0)
            return 0;
        const int64_t n = int64_t(seq.length) - c * 32 - KdaSubBlock() * 16;
        return n <= 0 ? 0 : (n >= 16 ? 16 : n);
    }

    static constexpr uint32_t FQ = 0;
    static constexpr uint32_t FK = 4096;
    static constexpr uint32_t FV = 8192;
    static constexpr uint32_t FG = 12288;
    static constexpr uint32_t FR = 20480;
    static constexpr uint32_t FB = 24576;
    static constexpr uint32_t FA = 24640;
    static constexpr uint32_t FD = 24672;
    static constexpr uint32_t FL = 25184;
    static constexpr uint32_t FV_BYTES = 27232;
    static constexpr uint32_t FQ_RSTD = 27232;
    static constexpr uint32_t FK_RSTD = 27296;
    static constexpr uint32_t FV_RSTD_BYTES = 27360;
    static_assert(FV_RSTD_BYTES <= 27 * 1024, "rstd must fit the existing fin_vec_in slot");

    template <typename T>
    __aicore__ inline __ubuf__ T *KdaVecPtr(AscendC::LocalTensor<uint8_t> &base, uint32_t offset)
    {
        return reinterpret_cast<__ubuf__ T *>(reinterpret_cast<uint64_t>(base.GetPhyAddr()) + offset);
    }

    __aicore__ inline void KdaLoadF32(RegTensor<float> &v0, RegTensor<float> &v1, __ubuf__ float *src, MaskReg mask)
    {
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(v0, v1, src);
    }

    __aicore__ inline void KdaLoadBF16(RegTensor<float> &v0, RegTensor<float> &v1, __ubuf__ bfloat16_t *src,
                                       MaskReg mask)
    {
        RegTensor<bfloat16_t> raw;
        LoadIn<bfloat16_t, false>(raw, src);
        MaskReg bfMask = CreateMask<half, MaskPattern::ALL>();
        CastHalf2Float<bfloat16_t>(v0, v1, raw, bfMask);
    }

    __aicore__ inline void KdaIntraCenter(__ubuf__ float *g, RegTensor<float> &center0, RegTensor<float> &center1,
                                          MaskReg mask, uint32_t band)
    {
        auto endpoints = reinterpret_cast<__ubuf__ float *>(reinterpret_cast<__ubuf__ uint8_t *>(g) - FG + FL);
        auto first = endpoints + (band == 0 ? 128 : 384);
        auto last = band == 0 ? endpoints + 256 : endpoints;
        RegTensor<float> last0, last1, first0, first1;
        KdaLoadF32(last0, last1, last, mask);
        KdaLoadF32(first0, first1, first, mask);
        Muls(center0, first0, 0.5f, mask);
        Muls(center1, first1, 0.5f, mask);
        Muls(first0, last0, 0.5f, mask);
        Muls(first1, last1, 0.5f, mask);
        Add(center0, center0, first0, mask);
        Add(center1, center1, first1, mask);
    }

    __aicore__ inline void KdaStoreF32(__ubuf__ float *dst, RegTensor<float> &v0, RegTensor<float> &v1, MaskReg mask)
    {
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst, v0, v1, mask);
    }

    __simd_callee__ inline void KdaStorePairNz128(__ubuf__ bfloat16_t *dst, uint32_t row, uint32_t localCount,
                                                  RegTensor<float> &v0, RegTensor<float> &v1,
                                                  RegTensor<uint16_t> &nzIndex, MaskReg &fpMask)
    {
        RegTensor<bfloat16_t> packed;
        Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE_ONE>(packed, v1, fpMask);
        Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE>(packed, v0, fpMask);
        MaskReg all = CreateMask<half, MaskPattern::ALL>();
        Scatter(dst + row * 16, packed, nzIndex, all);
        RegTensor<float> hi0, hi1, low0, low1;
        CastHalf2Float<bfloat16_t>(hi0, hi1, packed, all);
        Sub(low0, v0, hi0, fpMask);
        Sub(low1, v1, hi1, fpMask);
        Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE_ONE>(packed, low1, fpMask);
        Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE>(packed, low0, fpMask);
        Scatter(dst + localCount + row * 16, packed, nzIndex, all);
    }

    __simd_callee__ inline void KdaStoreSingleNz128(__ubuf__ bfloat16_t *dst, uint32_t row, RegTensor<float> &v0,
                                                    RegTensor<float> &v1, RegTensor<uint16_t> &nzIndex, MaskReg &fpMask)
    {
        RegTensor<bfloat16_t> packed;
        Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE_ONE>(packed, v1, fpMask);
        Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE>(packed, v0, fpMask);
        MaskReg all = CreateMask<half, MaskPattern::ALL>();
        Scatter(dst + row * 16, packed, nzIndex, all);
    }

    template <int LANE>
    __aicore__ inline void fin_load_vec_impl(int loop_id, uint32_t fin_vec_in)
    {
        const int64_t chunk = KdaChunk(loop_id, LANE);
        const uint32_t sub = KdaSubBlock();
        auto base = KdaUB<uint8_t>(fin_vec_in, FV_RSTD_BYTES);
        const int64_t token = KdaTokenOffset(chunk, 128);
        AscendC::GlobalTensor<bfloat16_t> q, k, v;
        AscendC::GlobalTensor<float> gk, aLog, dtBias, gkLast, gkFirst, gkMid31, gkMid32;
        q.SetGlobalBuffer(ReadTile<bfloat16_t>(q_gm, chunk, token, KdaBackward::Q) + sub * 16 * 128);
        k.SetGlobalBuffer(ReadTile<bfloat16_t>(k_gm, chunk, token, KdaBackward::K) + sub * 16 * 128);
        v.SetGlobalBuffer(ReadTile<bfloat16_t>(v_gm, chunk, token, KdaBackward::V) + sub * 16 * 128);
        const uint32_t stride = GateStride(chunk);
        const auto gate = KdaGateOffset(chunk);
        gk.SetGlobalBuffer(ReadTile<float>(gk_gm, chunk, token, KdaBackward::G) + sub * 16 * 128);
        AscendC::GlobalTensor<float> betaEff;
        betaEff.SetGlobalBuffer(ReadTile<float>(beta_gm, chunk, KdaTokenOffset(chunk, 1), KdaBackward::BETA) +
                                sub * 16);
        AscendC::DataCopy(base[FB].template ReinterpretCast<float>(), betaEff, 16);
        aLog.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLog_gm) + KdaHead());
        dtBias.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dtBias_gm) + KdaHead() * 128);
        gkLast.SetGlobalBuffer(ReadTile<float>(gk_gm, chunk, KdaTokenOffset(chunk, 128), KdaBackward::G) + 31 * 128);
        gkFirst.SetGlobalBuffer(ReadTile<float>(gk_gm, chunk, KdaTokenOffset(chunk, 128), KdaBackward::G));
        gkMid31.SetGlobalBuffer(ReadTile<float>(gk_gm, chunk, KdaTokenOffset(chunk, 128), KdaBackward::G) + 15 * 128);
        gkMid32.SetGlobalBuffer(ReadTile<float>(gk_gm, chunk, KdaTokenOffset(chunk, 128), KdaBackward::G) + 16 * 128);
        AscendC::DataCopy(base[FQ].template ReinterpretCast<bfloat16_t>(), q, 2048);
        AscendC::DataCopy(base[FK].template ReinterpretCast<bfloat16_t>(), k, 2048);
        AscendC::DataCopy(base[FV].template ReinterpretCast<bfloat16_t>(), v, 2048);
        AscendC::DataCopy(base[FG].template ReinterpretCast<float>(), gk, 2048);
        if constexpr (Wide) {
            // The first eight rows reuse FR. The final 8 KiB of UB holds eight extra rows per lane.
            AscendC::GlobalTensor<float> raw;
            raw.SetGlobalBuffer(ReadTile<float>(rawG_gm, chunk, gate, KdaBackward::RAW) + sub * 16 * stride * 128);
            const AscendC::DataCopyParams params{8, 16, static_cast<uint16_t>((stride - 1) * 16), 0};
            AscendC::DataCopy(base[FR].template ReinterpretCast<float>(), raw, params);
            AscendC::DataCopy(RawHi<LANE>(), raw[8 * stride * 128], params);
        } else {
            AscendC::GlobalTensor<bfloat16_t> raw;
            raw.SetGlobalBuffer(ReadTile<bfloat16_t>(rawG_gm, chunk, gate, KdaBackward::RAW) + sub * 16 * stride * 128);
            AscendC::DataCopy(base[FR].template ReinterpretCast<bfloat16_t>(), raw,
                              AscendC::DataCopyParams{16, 8, static_cast<uint16_t>((stride - 1) * 8), 0});
        }
        AscendC::DataCopyPad(base[FA].template ReinterpretCast<float>(), aLog,
                             AscendC::DataCopyExtParams{1, sizeof(float), 0, 0, 0},
                             AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        AscendC::DataCopy(base[FD].template ReinterpretCast<float>(), dtBias, 128);
        AscendC::DataCopy(base[FL].template ReinterpretCast<float>(), gkLast, 128);
        AscendC::DataCopy(base[FL + 512].template ReinterpretCast<float>(), gkFirst, 128);
        AscendC::DataCopy(base[FL + 1024].template ReinterpretCast<float>(), gkMid31, 128);
        AscendC::DataCopy(base[FL + 1536].template ReinterpretCast<float>(), gkMid32, 128);
        AscendC::GlobalTensor<float> qRstd, kRstd;
        qRstd.SetGlobalBuffer(ReadTile<float>(q_rstd_gm, chunk, KdaTokenOffset(chunk, 1), KdaBackward::QR) + sub * 16);
        kRstd.SetGlobalBuffer(ReadTile<float>(k_rstd_gm, chunk, KdaTokenOffset(chunk, 1), KdaBackward::KR) + sub * 16);
        AscendC::DataCopy(base[FQ_RSTD].template ReinterpretCast<float>(), qRstd, 16);
        AscendC::DataCopy(base[FK_RSTD].template ReinterpretCast<float>(), kRstd, 16);
    }

    template <int LANE>
    __aicore__ inline void fin_dw_cast_impl(int loop_id, uint32_t fin_dw_bf, uint32_t fin_dw)
    {
        auto *src = KdaUBPtr<float>(fin_dw, 8 * 1024);
        auto *out = KdaUBPtr<bfloat16_t>(fin_dw_bf, 8 * 1024);
        __VEC_SCOPE__
        {
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            MaskReg indexMask = CreateMask<half, MaskPattern::ALL>();
            RegTensor<uint16_t> column, block, nzIndex;
            Arange(reinterpret_cast<RegTensor<int16_t> &>(column), int16_t(0));
            ShiftRights(block, column, int16_t(4), indexMask);
            Muls(block, block, uint16_t(240), indexMask);
            Add(nzIndex, column, block, indexMask);
            for (uint16_t row = 0; row < 16; ++row) {
                RegTensor<float> v0, v1;
                KdaLoadF32(v0, v1, src + row * 128, full);
                KdaStorePairNz128(out, row, 2048, v0, v1, nzIndex, full);
            }
        }
    }

    template <int LANE>
    __aicore__ inline void fin_dw_publish_impl(int loop_id, uint32_t fin_dw_l1, uint32_t fin_dw_bf)
    {
        auto l1 = KdaL1<bfloat16_t>(fin_dw_l1, 16 * 1024);
        auto ub = KdaUB<bfloat16_t>(fin_dw_bf, 8 * 1024);
        // The 16 contiguous UB bursts map to uniformly spaced L1 destinations.
        // One descriptor per AIV replaces 16 per-panel DataCopy calls.
        AscendC::DataCopy(l1[KdaSubBlock() * 256], ub, AscendC::DataCopyParams{16, 16, 0, 16});
    }

    template <int LANE>
    __aicore__ inline void fin_local_publish_impl(int loop_id, uint32_t fin_kneg_l1, uint32_t fin_qpos_l1,
                                                  uint32_t fin_bkpos_l1, uint32_t fin_kneg_b1_l1,
                                                  uint32_t fin_qpos_b1_l1, uint32_t fin_bkpos_b1_l1, uint32_t fin_kneg,
                                                  uint32_t fin_qpos, uint32_t fin_bkpos, uint32_t fin_kneg_b1,
                                                  uint32_t fin_qpos_b1, uint32_t fin_bkpos_b1)
    {
        KdaPublishBands(KdaL1<bfloat16_t>(fin_kneg_l1, 16 * 1024), KdaUB<bfloat16_t>(fin_kneg, 8 * 1024), 2048, true,
                        16);
        KdaPublishBands(KdaL1<bfloat16_t>(fin_qpos_l1, 16 * 1024), KdaUB<bfloat16_t>(fin_qpos, 8 * 1024), 2048, true,
                        16);
        KdaPublishBands(KdaL1<bfloat16_t>(fin_bkpos_l1, 16 * 1024), KdaUB<bfloat16_t>(fin_bkpos, 8 * 1024), 2048, true,
                        16);
        KdaPublishBands(KdaL1<bfloat16_t>(fin_kneg_b1_l1, 16 * 1024), KdaUB<bfloat16_t>(fin_kneg_b1, 8 * 1024), 2048,
                        true, 16);
        KdaPublishBands(KdaL1<bfloat16_t>(fin_qpos_b1_l1, 16 * 1024), KdaUB<bfloat16_t>(fin_qpos_b1, 8 * 1024), 2048,
                        true, 16);
        KdaPublishBands(KdaL1<bfloat16_t>(fin_bkpos_b1_l1, 16 * 1024), KdaUB<bfloat16_t>(fin_bkpos_b1, 8 * 1024), 2048,
                        true, 16);
    }

    template <int LANE>
    __aicore__ inline void fin_dak_tril_impl(int loop_id, uint32_t fin_dak, uint32_t fin_dak_raw)
    {
        auto *raw = KdaUBPtr<float>(fin_dak_raw, 2 * 1024);
        auto *nz = KdaUBPtr<bfloat16_t>(fin_dak, 2 * 1024);
        const uint32_t sub = KdaSubBlock();
        __VEC_SCOPE__
        {
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            RegTensor<uint16_t> column, block, nzIndex;
            MaskReg indexMask = CreateMask<half, MaskPattern::ALL>();
            Arange(reinterpret_cast<RegTensor<int16_t> &>(column), int16_t(0));
            ShiftRights(block, column, int16_t(4), indexMask);
            Muls(block, block, uint16_t(240), indexMask);
            Add(nzIndex, column, block, indexMask);
            for (uint16_t row = 0; row < 16; ++row) {
                RegTensor<float> value;
                LoadAlign(value, raw + row * 32);
                uint32_t lowerCount = sub * 16 + row;
                MaskReg lower = UpdateMask<float>(lowerCount);
                RegTensor<float> zero;
                Duplicate(zero, 0.0f, full);
                Select(value, value, zero, lower);
                Muls(value, value, -65536.0f, full);
                RegTensor<bfloat16_t> high, low, packed, unused;
                Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE>(high, value, full);
                RegTensor<float> highFp, residual;
                Cast<float, bfloat16_t, ctHalf2Fp32Zero>(highFp, high, full);
                Sub(residual, value, highFp, full);
                Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE>(low, residual, full);
                uint32_t count = 32;
                MaskReg mask = UpdateMask<bfloat16_t>(count);
                DeInterleave(packed, unused, high, high);
                Scatter(nz + row * 16, packed, nzIndex, mask);
                DeInterleave(packed, unused, low, low);
                Scatter(nz + 512 + row * 16, packed, nzIndex, mask);
            }
        }
    }

    template <int LANE>
    __aicore__ inline void fin_dak_publish_impl(int loop_id, uint32_t fin_dak_l1, uint32_t fin_dak)
    {
        KdaPublishBands(KdaL1<bfloat16_t>(fin_dak_l1, 4 * 1024), KdaUB<bfloat16_t>(fin_dak, 2 * 1024), 512, true, 16);
    }

    template <int LANE>
    __aicore__ inline void fin_gate_state_publish_impl(int loop_id, uint32_t fin_gate_state_l1, uint32_t fin_gate_state)
    {
        if (KdaSubBlock() == 0) {
            AscendC::DataCopy(KdaL1<float>(fin_gate_state_l1, 512), KdaUB<float>(fin_gate_state, 512), 128);
        }
    }

    template <int LANE>
    __aicore__ inline void dhu_bke_compute_impl(int loop_id, uint32_t fin_bke_nz, uint32_t fin_vec_in)
    {
        auto base = KdaUB<uint8_t>(fin_vec_in, FV_BYTES);
        auto *bkeNz = KdaUBPtr<bfloat16_t>(fin_bke_nz, 4 * 1024);
        auto k = KdaVecPtr<bfloat16_t>(base, FK);
        auto g = KdaVecPtr<float>(base, FG);
        const uint32_t sub = KdaSubBlock();
        __VEC_SCOPE__
        {
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            RegTensor<uint16_t> column, block, nzIndex;
            MaskReg bfMask = CreateMask<half, MaskPattern::ALL>();
            Arange(reinterpret_cast<RegTensor<int16_t> &>(column), int16_t(0));
            ShiftRights(block, column, int16_t(4), bfMask);
            Muls(block, block, uint16_t(240), bfMask);
            Add(nzIndex, column, block, bfMask);
            for (uint16_t row = 0; row < 16; ++row) {
                const uint32_t offset = row * 128;
                RegTensor<float> g0, g1, k0, k1;
                KdaLoadF32(g0, g1, g + offset, full);
                KdaLoadBF16(k0, k1, k + offset, full);
                Muls(g0, g0, KDA_LN2, full);
                Muls(g1, g1, KDA_LN2, full);
                Exp(g0, g0, full);
                Exp(g1, g1, full);
                Mul(k0, k0, g0, full);
                Mul(k1, k1, g1, full);
                RegTensor<float> b0, b1;
                auto betaEff = KdaVecPtr<float>(base, FB);
                LoadIn<float, true>(b0, betaEff + row);
                LoadIn<float, true>(b1, betaEff + row);
                Mul(k0, k0, b0, full);
                Mul(k1, k1, b1, full);
                KdaStoreSingleNz128(bkeNz, row, k0, k1, nzIndex, full);
            }
        }
    }

    template <int LANE>
    __aicore__ inline void dhu_bke_publish_impl(int loop_id, uint32_t fin_bke_l1, uint32_t fin_bke_nz)
    {
        KdaPublishBands(KdaL1<bfloat16_t>(fin_bke_l1, 8 * 1024), KdaUB<bfloat16_t>(fin_bke_nz, 4 * 1024), 2048, false,
                        16);
    }

    template <int LANE>
    __aicore__ inline void
    fin_base_vec_impl(int loop_id, uint32_t fin_dv, uint32_t fin_dk_base, uint32_t fin_db_base, uint32_t fin_dg_base,
                      uint32_t fin_gate_state, uint32_t fin_kneg, uint32_t fin_qpos, uint32_t fin_bkpos,
                      uint32_t fin_kneg_b1, uint32_t fin_qpos_b1, uint32_t fin_bkpos_b1, uint32_t fin_dvb,
                      uint32_t fin_dks, uint32_t fin_dkgb, uint32_t fin_vec_in, uint32_t dhu_rh_full)
    {
        auto base = KdaUB<uint8_t>(fin_vec_in, FV_BYTES);
        auto *dvb = KdaUBPtr<float>(fin_dvb, 8 * 1024);
        auto *dks = KdaUBPtr<float>(fin_dks, 8 * 1024);
        auto *dkgb = KdaUBPtr<float>(fin_dkgb, 8 * 1024);
        auto *dv = KdaUBPtr<bfloat16_t>(fin_dv, 4 * 1024);
        auto *dkBase = KdaUBPtr<float>(fin_dk_base, 8 * 1024);
        auto *dbBase = KdaUBPtr<float>(fin_db_base, 512);
        auto *dgBase = KdaUBPtr<float>(fin_dg_base, 8 * 1024);
        auto *kn = KdaUBPtr<bfloat16_t>(fin_kneg, 8 * 1024);
        auto *qp = KdaUBPtr<bfloat16_t>(fin_qpos, 8 * 1024);
        auto *bp = KdaUBPtr<bfloat16_t>(fin_bkpos, 8 * 1024);
        auto *kn1 = KdaUBPtr<bfloat16_t>(fin_kneg_b1, 8 * 1024);
        auto *qp1 = KdaUBPtr<bfloat16_t>(fin_qpos_b1, 8 * 1024);
        auto *bp1 = KdaUBPtr<bfloat16_t>(fin_bkpos_b1, 8 * 1024);
        auto *rH = KdaUBPtr<float>(dhu_rh_full, 512);
        auto *gateState = KdaUBPtr<float>(fin_gate_state, 512);
        const uint32_t sub = KdaSubBlock();
        auto q = KdaVecPtr<bfloat16_t>(base, FQ);
        auto k = KdaVecPtr<bfloat16_t>(base, FK);
        auto v = KdaVecPtr<bfloat16_t>(base, FV);
        auto g = KdaVecPtr<float>(base, FG);
        auto last = KdaVecPtr<float>(base, FL);
        __VEC_SCOPE__
        {
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            RegTensor<uint16_t> column, block, nzIndex;
            MaskReg indexMask = CreateMask<half, MaskPattern::ALL>();
            Arange(reinterpret_cast<RegTensor<int16_t> &>(column), int16_t(0));
            ShiftRights(block, column, int16_t(4), indexMask);
            Muls(block, block, uint16_t(240), indexMask);
            Add(nzIndex, column, block, indexMask);
            RegTensor<float> lastRaw0, lastRaw1, lastExp0, lastExp1;
            KdaLoadF32(lastRaw0, lastRaw1, last, full);
            Muls(lastExp0, lastRaw0, KDA_LN2, full);
            Muls(lastExp1, lastRaw1, KDA_LN2, full);
            Exp(lastExp0, lastExp0, full);
            Exp(lastExp1, lastExp1, full);
            RegTensor<float> gateState0, gateState1;
            Duplicate(gateState0, 0.0f, full);
            Duplicate(gateState1, 0.0f, full);
            for (uint16_t row = 0; row < 16; ++row) {
                const uint32_t offset = row * 128;
                RegTensor<float> g0, g1, e0, e1, k0, k1, q0, q1, v0, v1, b0, b1;
                KdaLoadF32(g0, g1, g + offset, full);
                Muls(e0, g0, KDA_LN2, full);
                Muls(e1, g1, KDA_LN2, full);
                Exp(e0, e0, full);
                Exp(e1, e1, full);
                KdaLoadBF16(k0, k1, k + offset, full);
                KdaLoadBF16(q0, q1, q + offset, full);
                KdaLoadBF16(v0, v1, v + offset, full);
                auto betaEff = KdaVecPtr<float>(base, FB);
                LoadIn<float, true>(b0, betaEff + row);
                LoadIn<float, true>(b1, betaEff + row);
                RegTensor<float> dvb0, dvb1, dks0, dks1, dkg0, dkg1;
                KdaLoadF32(dvb0, dvb1, dvb + offset, full);
                KdaLoadF32(dks0, dks1, dks + offset, full);
                KdaLoadF32(dkg0, dkg1, dkgb + offset, full);
                RegTensor<float> decay0, decay1;
                Sub(decay0, lastRaw0, g0, full);
                Sub(decay1, lastRaw1, g1, full);
                Muls(decay0, decay0, KDA_LN2, full);
                Muls(decay1, decay1, KDA_LN2, full);
                Exp(decay0, decay0, full);
                Exp(decay1, decay1, full);
                Mul(dks0, dks0, decay0, full);
                Mul(dks1, dks1, decay1, full);
                RegTensor<float> gateProduct0, gateProduct1;
                Mul(gateProduct0, dks0, k0, full);
                Mul(gateProduct1, dks1, k1, full);
                Add(gateState0, gateState0, gateProduct0, full);
                Add(gateState1, gateState1, gateProduct1, full);
                // dv = beta * dVb.
                RegTensor<bfloat16_t> packed, unused;
                RegTensor<float> dv0, dv1;
                Mul(dv0, dvb0, b0, full);
                Mul(dv1, dvb1, b1, full);
                Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE_ONE>(packed, dv1, full);
                Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE>(packed, dv0, full);
                MaskReg bfMask = CreateMask<half, MaskPattern::ALL>();
                StoreAlign(dv + offset, packed, bfMask);
                // dk_base = dkState - beta*dKgb*e.
                RegTensor<float> dk0, dk1;
                Mul(dkg0, dkg0, e0, full);
                Mul(dkg1, dkg1, e1, full);
                RegTensor<float> dkTerm0, dkTerm1;
                Mul(dkTerm0, dkg0, b0, full);
                Mul(dkTerm1, dkg1, b1, full);
                Sub(dk0, dks0, dkTerm0, full);
                Sub(dk1, dks1, dkTerm1, full);
                KdaStoreF32(dkBase + offset, dk0, dk1, full);
                // db_base = sum(dVb*v) - sum(dKgb*kE).
                RegTensor<float> p0, p1, sum0, sum1, db;
                Mul(p0, dvb0, v0, full);
                Mul(p1, dvb1, v1, full);
                Add(p0, p0, p1, full);
                ReduceSum(sum0, p0, full);
                Mul(p0, dkg0, k0, full);
                Mul(p1, dkg1, k1, full);
                Add(p0, p0, p1, full);
                ReduceSum(sum1, p0, full);
                Sub(db, sum0, sum1, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbBase + row, db, full);
                // dg_base excludes q*dq_base; Intra adds it with the local correction.
                RegTensor<float> dg0, dg1;
                Mul(dg0, dks0, k0, full);
                Mul(dg1, dks1, k1, full);
                Mul(dkg0, dkg0, k0, full);
                Mul(dkg1, dkg1, k1, full);
                Mul(dkg0, dkg0, b0, full);
                Mul(dkg1, dkg1, b1, full);
                Add(dg0, dg0, dkg0, full);
                Add(dg1, dg1, dkg1, full);
                Muls(dg0, dg0, -1.0f, full);
                Muls(dg1, dg1, -1.0f, full);
                if (sub == 1 && row == 15) {
                    Add(dg0, dg0, gateState0, full);
                    Add(dg1, dg1, gateState1, full);
                    RegTensor<float> rh0, rh1;
                    KdaLoadF32(rh0, rh1, rH, full);
                    Mul(lastExp0, lastExp0, rh0, full);
                    Mul(lastExp1, lastExp1, rh1, full);
                    Add(dg0, dg0, lastExp0, full);
                    Add(dg1, dg1, lastExp1, full);
                }
                KdaStoreF32(dgBase + offset, dg0, dg1, full);
            }
            KdaStoreF32(gateState, gateState0, gateState1, full);
        }

        // Each AIV owns one band. Resolve triangular masks once per panel.
        if (sub == 0) {
            BuildPanels<0>(base, kn, kn1, qp, qp1, bp, bp1);
        } else {
            BuildPanels<1>(base, kn, kn1, qp, qp1, bp, bp1);
        }
    }

    template <int BandId>
    __aicore__ inline void BuildPanels(AscendC::LocalTensor<uint8_t> base, __ubuf__ bfloat16_t *kn,
                                       __ubuf__ bfloat16_t *kn1, __ubuf__ bfloat16_t *qp, __ubuf__ bfloat16_t *qp1,
                                       __ubuf__ bfloat16_t *bp, __ubuf__ bfloat16_t *bp1)
    {
        auto g = KdaVecPtr<float>(base, FG);
        auto q = KdaVecPtr<bfloat16_t>(base, FQ);
        auto k = KdaVecPtr<bfloat16_t>(base, FK);
        __VEC_SCOPE__
        {
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            MaskReg bfMask = CreateMask<half, MaskPattern::ALL>();
            RegTensor<uint16_t> column, block, nzIndex;
            Arange(reinterpret_cast<RegTensor<int16_t> &>(column), int16_t(0));
            ShiftRights(block, column, int16_t(4), bfMask);
            Muls(block, block, uint16_t(240), bfMask);
            Add(nzIndex, column, block, bfMask);
            RegTensor<bfloat16_t> zeroBf;
            Duplicate(zeroBf, static_cast<bfloat16_t>(0), bfMask);
            // Both panels share the same row loads and conversions.
            RegTensor<float> center00, center01, center10, center11;
            KdaIntraCenter(g, center00, center01, full, 0);
            KdaIntraCenter(g, center10, center11, full, 1);
            for (uint16_t row = 0; row < 16; ++row) {
                const uint32_t offset = row * 128;

                RegTensor<float> g0, g1, k0, k1, q0, q1;
                KdaLoadF32(g0, g1, g + offset, full);
                KdaLoadBF16(k0, k1, k + offset, full);
                KdaLoadBF16(q0, q1, q + offset, full);
                RegTensor<float> betaFp;
                auto betaEff = reinterpret_cast<__ubuf__ float *>(reinterpret_cast<uint64_t>(base.GetPhyAddr()) + FB);
                LoadIn<float, true>(betaFp, betaEff + row);
#pragma unroll 2
                for (uint16_t band = 0; band < 2; ++band) {
                    RegTensor<float> &center0 = band == 0 ? center00 : center10;
                    RegTensor<float> &center1 = band == 0 ? center01 : center11;
                    auto *knBand = band == 0 ? kn : kn1;
                    auto *qpBand = band == 0 ? qp : qp1;
                    auto *bpBand = band == 0 ? bp : bp1;
                    if (BandId <= band) {
                        RegTensor<float> inv0, inv1;
                        Sub(inv0, center0, g0, full);
                        Sub(inv1, center1, g1, full);
                        Muls(inv0, inv0, KDA_LN2, full);
                        Muls(inv1, inv1, KDA_LN2, full);
                        Exp(inv0, inv0, full);
                        Exp(inv1, inv1, full);
                        Mul(inv0, inv0, k0, full);
                        Mul(inv1, inv1, k1, full);
                        KdaStorePairNz128(knBand, row, 2048, inv0, inv1, nzIndex, full);
                    } else {
                        StoreAlign(knBand + row * 128, zeroBf, bfMask);
                        StoreAlign(knBand + 2048 + row * 128, zeroBf, bfMask);
                    }
                    if (BandId >= band) {
                        RegTensor<float> pos0, pos1, result0, result1;
                        Sub(pos0, g0, center0, full);
                        Sub(pos1, g1, center1, full);
                        Muls(pos0, pos0, KDA_LN2, full);
                        Muls(pos1, pos1, KDA_LN2, full);
                        Exp(pos0, pos0, full);
                        Exp(pos1, pos1, full);
                        Mul(result0, q0, pos0, full);
                        Mul(result1, q1, pos1, full);
                        KdaStorePairNz128(qpBand, row, 2048, result0, result1, nzIndex, full);
                        Mul(result0, k0, pos0, full);
                        Mul(result1, k1, pos1, full);
                        Mul(result0, result0, betaFp, full);
                        Mul(result1, result1, betaFp, full);
                        KdaStorePairNz128(bpBand, row, 2048, result0, result1, nzIndex, full);
                    } else {
                        StoreAlign(qpBand + row * 128, zeroBf, bfMask);
                        StoreAlign(qpBand + 2048 + row * 128, zeroBf, bfMask);
                        StoreAlign(bpBand + row * 128, zeroBf, bfMask);
                        StoreAlign(bpBand + 2048 + row * 128, zeroBf, bfMask);
                    }
                }
            }
        }
    }

    // Intra x/y/z streamed from L1 through one shared UB work buffer.
    template <int LANE>
    __aicore__ inline void fin_intra_x_impl(int loop_id, uint32_t fin_dq, uint32_t fin_dg_x, uint32_t fin_x_ub,
                                            uint32_t prep_da_vec, uint32_t prep_dq_ub, uint32_t fin_dg_base,
                                            uint32_t fin_vec_in, uint32_t fin_gate_state_remote)
    {
        auto base = KdaUB<uint8_t>(fin_vec_in, FV_BYTES);
        auto *x = KdaUBPtr<float>(fin_x_ub, 8 * 1024);
        auto *da = KdaUBPtr<float>(prep_da_vec, 64);
        auto *dqRaw = KdaUBPtr<float>(prep_dq_ub, 8 * 1024);
        auto *dgBase = KdaUBPtr<float>(fin_dg_base, 8 * 1024);
        auto *gateRemote = KdaUBPtr<float>(fin_gate_state_remote, 512);
        auto *dq = KdaUBPtr<bfloat16_t>(fin_dq, 4 * 1024);
        auto *dg = KdaUBPtr<float>(fin_dg_x, 8 * 1024);
        const uint32_t sub = KdaSubBlock();
        auto q = KdaVecPtr<bfloat16_t>(base, FQ);
        auto k = KdaVecPtr<bfloat16_t>(base, FK);
        auto g = KdaVecPtr<float>(base, FG);
        __VEC_SCOPE__
        {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            MaskReg bfMask = CreateMask<half, MaskPattern::ALL>();
            RegTensor<float> center0, center1;
            KdaIntraCenter(g, center0, center1, full, sub);
            for (uint16_t row = 0; row < 16; ++row) {
                const uint32_t offset = row * 128;
                RegTensor<float> e0, e1, g0, g1;
                KdaLoadF32(g0, g1, g + offset, full);
                Sub(e0, g0, center0, full);
                Sub(e1, g1, center1, full);
                Muls(e0, e0, KDA_LN2, full);
                Muls(e1, e1, KDA_LN2, full);
                Exp(e0, e0, full);
                Exp(e1, e1, full);
                // The final raw g load is in X. Y and Z consume the same centered exponential.
                KdaStoreF32(g + offset, e0, e1, full);
                RegTensor<float> x0, x1, raw0, raw1, dqb0, dqb1, rawE0, rawE1;
                Muls(rawE0, g0, KDA_LN2, full);
                Muls(rawE1, g1, KDA_LN2, full);
                Exp(rawE0, rawE0, full);
                Exp(rawE1, rawE1, full);
                KdaLoadF32(x0, x1, x + offset, full);
                KdaLoadF32(raw0, raw1, dqRaw + offset, full);
                Mul(x0, x0, e0, full);
                Mul(x1, x1, e1, full);
                Muls(x0, x0, 1.0f / 65536.0f, full);
                Muls(x1, x1, 1.0f / 65536.0f, full);
                Muls(dqb0, raw0, scale, full);
                Muls(dqb1, raw1, scale, full);
                Mul(dqb0, dqb0, rawE0, full);
                Mul(dqb1, dqb1, rawE1, full);
                RegTensor<float> q0, q1, k0, k1, diag;
                KdaLoadBF16(q0, q1, q + offset, full);
                KdaLoadBF16(k0, k1, k + offset, full);
                LoadIn<float, true>(diag, da + row);
                RegTensor<float> out0, out1;
                Mul(out0, diag, k0, full);
                Mul(out1, diag, k1, full);
                Add(out0, out0, dqb0, full);
                Add(out1, out1, dqb1, full);
                Add(out0, out0, x0, full);
                Add(out1, out1, x1, full);
                RegTensor<float> dg0, dg1, base0, base1, p0, p1;
                KdaLoadF32(base0, base1, dgBase + offset, full);
                if (sub == 1 && row == 15) {
                    RegTensor<float> remote0, remote1;
                    KdaLoadF32(remote0, remote1, gateRemote, full);
                    Add(base0, base0, remote0, full);
                    Add(base1, base1, remote1, full);
                }
                Mul(p0, q0, dqb0, full);
                Mul(p1, q1, dqb1, full);
                Add(dg0, base0, p0, full);
                Add(dg1, base1, p1, full);
                Mul(p0, q0, x0, full);
                Mul(p1, q1, x1, full);
                Add(dg0, dg0, p0, full);
                Add(dg1, dg1, p1, full);
                KdaStoreF32(dg + offset, dg0, dg1, full);
                {
                    auto qRstd = KdaVecPtr<float>(base, FQ_RSTD);
                    RegTensor<float> dot, broadcast, p0, p1, r;
                    Mul(p0, out0, q0, full);
                    Mul(p1, out1, q1, full);
                    Add(p0, p0, p1, full);
                    ReduceSum(dot, p0, full);
                    Duplicate(broadcast, dot, full);
                    Mul(p0, q0, broadcast, full);
                    Mul(p1, q1, broadcast, full);
                    Sub(out0, out0, p0, full);
                    Sub(out1, out1, p1, full);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(r, qRstd + row);
                    Mul(out0, out0, r, full);
                    Mul(out1, out1, r, full);
                }
                RegTensor<bfloat16_t> packed, unused;
                Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE_ONE>(packed, out1, full);
                Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE>(packed, out0, full);
                StoreAlign(dq + offset, packed, bfMask);
            }
        }
    }

    template <int LANE>
    __aicore__ inline void fin_intra_y_impl(int loop_id, uint32_t fin_dk_y, uint32_t fin_db, uint32_t fin_dg_y,
                                            uint32_t fin_y_ub, uint32_t fin_dg_x, uint32_t fin_dk_base,
                                            uint32_t fin_db_base, uint32_t fin_vec_in, uint32_t prep_da_vec)
    {
        auto base = KdaUB<uint8_t>(fin_vec_in, FV_BYTES);
        auto *y = KdaUBPtr<float>(fin_y_ub, 8 * 1024);
        auto *dkBase = KdaUBPtr<float>(fin_dk_base, 8 * 1024);
        auto *dbBase = KdaUBPtr<float>(fin_db_base, 512);
        auto *dg = KdaUBPtr<float>(fin_dg_y, 8 * 1024);
        auto *dgx = KdaUBPtr<float>(fin_dg_x, 8 * 1024);
        auto *dk = KdaUBPtr<float>(fin_dk_y, 8 * 1024);
        auto *db = KdaUBPtr<float>(fin_db, 512);
        auto *da = KdaUBPtr<float>(prep_da_vec, 64);
        const uint32_t sub = KdaSubBlock();
        auto q = KdaVecPtr<bfloat16_t>(base, FQ);
        auto k = KdaVecPtr<bfloat16_t>(base, FK);
        auto g = KdaVecPtr<float>(base, FG);
        __VEC_SCOPE__
        {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            MaskReg bfMask = CreateMask<half, MaskPattern::ALL>();
            uint32_t scalarCount = 1;
            MaskReg scalarMask = UpdateMask<float>(scalarCount);
            for (uint16_t row = 0; row < 16; ++row) {
                const uint32_t offset = row * 128;
                RegTensor<float> e0, e1;
                KdaLoadF32(e0, e1, g + offset, full);
                RegTensor<float> y0, y1, q0, q1, k0, k1, b0, b1, diag;
                KdaLoadF32(y0, y1, y + offset, full);
                KdaLoadBF16(q0, q1, q + offset, full);
                KdaLoadBF16(k0, k1, k + offset, full);
                auto betaEff = KdaVecPtr<float>(base, FB);
                LoadIn<float, true>(b0, betaEff + row);
                LoadIn<float, true>(b1, betaEff + row);
                LoadIn<float, true>(diag, da + row);
                Mul(y0, y0, e0, full);
                Mul(y1, y1, e1, full);
                Muls(y0, y0, 1.0f / 65536.0f, full);
                Muls(y1, y1, 1.0f / 65536.0f, full);
                RegTensor<float> p0, p1, sum, dbValue;
                Mul(p0, k0, y0, full);
                Mul(p1, k1, y1, full);
                Add(p0, p0, p1, full);
                ReduceSum(sum, p0, full);
                LoadIn<float, true>(dbValue, dbBase + row);
                Add(dbValue, dbValue, sum, full);
                RegTensor<float> factor;
                Duplicate(factor, 1.0f, full);
                Sub(factor, factor, b0, full);
                Mul(factor, factor, b0, full);
                Mul(dbValue, dbValue, factor, full);
                Mul(y0, y0, b0, full);
                Mul(y1, y1, b1, full);
                RegTensor<float> dk0, dk1, out0, out1;
                LoadAlign<float, LoadDist::DIST_DINTLV_B32>(dk0, dk1, dkBase + offset);
                Add(dk0, dk0, y0, full);
                Add(dk1, dk1, y1, full);
                Mul(out0, diag, q0, full);
                Mul(out1, diag, q1, full);
                Add(dk0, dk0, out0, full);
                Add(dk1, dk1, out1, full);
                KdaStoreF32(dk + offset, dk0, dk1, full);
                if constexpr (Wide) {
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(db + row * 8, dbValue, full);
                } else {
                    RegTensor<bfloat16_t> dbPacked;
                    Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE>(dbPacked, dbValue, scalarMask);
                    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(
                        reinterpret_cast<__ubuf__ bfloat16_t *>(db) + row * 16, dbPacked, scalarMask);
                }
                RegTensor<float> dg0, dg1, base0, base1;
                KdaLoadF32(base0, base1, dgx + offset, full);
                Mul(y0, y0, k0, full);
                Mul(y1, y1, k1, full);
                Add(dg0, base0, y0, full);
                Add(dg1, base1, y1, full);
                KdaStoreF32(dg + offset, dg0, dg1, full);
            }
        }
    }

    template <int LANE>
    __aicore__ inline void fin_intra_z_impl(int loop_id, uint32_t fin_dk, uint32_t fin_dg_intra, uint32_t fin_z_ub,
                                            uint32_t fin_dg_y, uint32_t fin_dk_y, uint32_t fin_vec_in)
    {
        auto base = KdaUB<uint8_t>(fin_vec_in, FV_BYTES);
        auto *z = KdaUBPtr<float>(fin_z_ub, 8 * 1024);
        auto *dg = KdaUBPtr<float>(fin_dg_intra, 8 * 1024);
        auto *dgy = KdaUBPtr<float>(fin_dg_y, 8 * 1024);
        auto *dk = KdaUBPtr<float>(fin_dk_y, 8 * 1024);
        auto *dkOut = KdaUBPtr<bfloat16_t>(fin_dk, 4 * 1024);
        const uint32_t sub = KdaSubBlock();
        auto k = KdaVecPtr<bfloat16_t>(base, FK);
        auto g = KdaVecPtr<float>(base, FG);
        __VEC_SCOPE__
        {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            MaskReg full = CreateMask<float, MaskPattern::ALL>();

            for (uint16_t row = 0; row < 16; ++row) {
                const uint32_t offset = row * 128;
                RegTensor<float> inv0, inv1;
                KdaLoadF32(inv0, inv1, g + offset, full);
                RegTensor<float> z0, z1, k0, k1;
                KdaLoadF32(z0, z1, z + offset, full);
                KdaLoadBF16(k0, k1, k + offset, full);
                Div(z0, z0, inv0, full);
                Div(z1, z1, inv1, full);
                Muls(z0, z0, 1.0f / 65536.0f, full);
                Muls(z1, z1, 1.0f / 65536.0f, full);
                RegTensor<float> dk0, dk1;
                KdaLoadF32(dk0, dk1, dk + offset, full);
                Add(dk0, dk0, z0, full);
                Add(dk1, dk1, z1, full);
                {
                    auto kRstd = KdaVecPtr<float>(base, FK_RSTD);
                    RegTensor<float> dot, broadcast, p0, p1, r;
                    Mul(p0, dk0, k0, full);
                    Mul(p1, dk1, k1, full);
                    Add(p0, p0, p1, full);
                    ReduceSum(dot, p0, full);
                    Duplicate(broadcast, dot, full);
                    Mul(p0, k0, broadcast, full);
                    Mul(p1, k1, broadcast, full);
                    Sub(dk0, dk0, p0, full);
                    Sub(dk1, dk1, p1, full);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(r, kRstd + row);
                    Mul(dk0, dk0, r, full);
                    Mul(dk1, dk1, r, full);
                }
                RegTensor<bfloat16_t> packed, unused;
                MaskReg bfMask = CreateMask<half, MaskPattern::ALL>();
                Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE_ONE>(packed, dk1, full);
                Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE>(packed, dk0, full);
                StoreAlign(dkOut + offset, packed, bfMask);
                RegTensor<float> d0, d1;
                KdaLoadF32(d0, d1, dgy + offset, full);
                RegTensor<float> p0, p1;
                Mul(p0, k0, z0, full);
                Mul(p1, k1, z1, full);
                Sub(d0, d0, p0, full);
                Sub(d1, d1, p1, full);
                KdaStoreF32(dg + offset, d0, d1, full);
            }
        }
    }

    // Finalize Intra, Gate and final-output microtasks.
    // gate_out layout: dA at 0, dbias at 16 floats.
    template <int LANE>
    __aicore__ inline void gate_partial_compute_impl(int loop_id, uint32_t gate_suffix, uint32_t gate_suffix_vec,
                                                     uint32_t fin_dg_intra)
    {
        auto *dg = KdaUBPtr<float>(fin_dg_intra, 8 * 1024);
        auto *suffix = KdaUBPtr<float>(gate_suffix, 512);
        auto *suffixVec = KdaUBPtr<float>(gate_suffix_vec, 512);
        __VEC_SCOPE__
        {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> sum0, sum1;
            Duplicate(sum0, 0.0f, full);
            Duplicate(sum1, 0.0f, full);
            for (uint16_t iter = 0; iter < 16; ++iter) {
                const uint32_t row = 15 - iter;
                RegTensor<float> d0, d1;
                KdaLoadF32(d0, d1, dg + row * 128, full);
                Add(sum0, sum0, d0, full);
                Add(sum1, sum1, d1, full);
            }
            KdaStoreF32(suffix, sum0, sum1, full);
            KdaStoreF32(suffixVec, sum0, sum1, full);
        }
    }

    template <int LANE>
    __aicore__ inline void gate_suffix_publish_impl(int loop_id, uint32_t gate_suffix_l1, uint32_t gate_suffix)
    {
        auto l1 = KdaL1<float>(gate_suffix_l1, 512);
        auto ub = KdaUB<float>(gate_suffix, 512);
        AscendC::DataCopy(l1[KdaSubBlock() * 128], ub, 128);
    }

    template <int LANE>
    __aicore__ inline void gate_final_impl(int loop_id, uint32_t gate_out, uint32_t fin_dg, uint32_t gate_suffix_vec,
                                           uint32_t gate_suffix_remote, uint32_t fin_vec_in, uint32_t fin_dg_intra)
    {
        auto base = KdaUB<uint8_t>(fin_vec_in, FV_BYTES);
        auto *out = KdaUBPtr<float>(gate_out, 1024);
        const int64_t chunk = KdaChunk(loop_id, LANE);
        auto *remote = KdaUBPtr<float>(gate_suffix_remote, 512);
        auto *dgPre = KdaUBPtr<float>(fin_dg_intra, 8 * 1024);
        auto *dg = KdaUBPtr<bfloat16_t>(fin_dg, 4 * 1024);
        auto raw = KdaVecPtr<bfloat16_t>(base, FR);
        auto aLog = KdaVecPtr<float>(base, FA);
        auto dt = KdaVecPtr<float>(base, FD);
        const uint32_t sub = KdaSubBlock();
        auto rawHigh = reinterpret_cast<__ubuf__ float *>(RawHi<LANE>().GetPhyAddr());
        auto *dgWide = KdaUBPtr<float>(fin_dg, 8192);
        __VEC_SCOPE__
        {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            MaskReg bfMask = CreateMask<half, MaskPattern::ALL>();
            RegTensor<float> a;
            LoadIn<float, true>(a, aLog);
            Exp(a, a, full);
            RegTensor<float> totalA, dbias0, dbias1, suffix0, suffix1;
            Duplicate(totalA, 0.0f, full);
            Duplicate(dbias0, 0.0f, full);
            Duplicate(dbias1, 0.0f, full);
            // AIV0 starts its reverse scan with the sum from the upper 16 rows.
            if (sub == 0) {
                KdaLoadF32(suffix0, suffix1, remote, full);
            } else {
                Duplicate(suffix0, 0.0f, full);
                Duplicate(suffix1, 0.0f, full);
            }
            RegTensor<float> bias0, bias1, one, negA;
            KdaLoadF32(bias0, bias1, dt, full);
            Duplicate(one, 1.0f, full);
            Muls(negA, a, -1.0f, full);
            for (uint16_t iter = 0; iter < 16; ++iter) {
                const uint32_t row = 15 - iter;
                RegTensor<float> d0, d1;
                KdaLoadF32(d0, d1, dgPre + row * 128, full);
                Add(suffix0, suffix0, d0, full);
                Add(suffix1, suffix1, d1, full);
                RegTensor<float> x0, x1, r0, r1, s0, s1;
                if constexpr (Wide) {
                    auto *lo = reinterpret_cast<__ubuf__ float *>(raw);
                    auto *input = row < 8 ? lo : rawHigh;
                    KdaLoadF32(r0, r1, input + (row % 8) * 128, full);
                } else {
                    KdaLoadBF16(r0, r1, raw + row * 128, full);
                }
                Add(x0, bias0, r0, full);
                Add(x1, bias1, r1, full);
                Mul(s0, x0, negA, full);
                Mul(s1, x1, negA, full);
                Exp(s0, s0, full);
                Exp(s1, s1, full);
                Adds(s0, s0, 1.0f, full);
                Adds(s1, s1, 1.0f, full);
                Div(s0, one, s0, full);
                Div(s1, one, s1, full);
                RegTensor<float> t0, t1;
                Sub(t0, one, s0, full);
                Sub(t1, one, s1, full);
                RegTensor<float> dg0, dg1;
                Muls(dg0, suffix0, lowerBound, full);
                Muls(dg1, suffix1, lowerBound, full);
                Mul(dg0, dg0, a, full);
                Mul(dg1, dg1, a, full);
                Mul(dg0, dg0, s0, full);
                Mul(dg1, dg1, s1, full);
                Mul(dg0, dg0, t0, full);
                Mul(dg1, dg1, t1, full);
                RegTensor<bfloat16_t> packed, unused;
                Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE_ONE>(packed, dg1, full);
                Cast<bfloat16_t, float, KDA_FP32_TO_BF16_RNE>(packed, dg0, full);
                if constexpr (Wide) {
                    KdaStoreF32(dgWide + row * 128, dg0, dg1, full);
                } else {
                    StoreAlign(dg + row * 128, packed, bfMask);
                }
                Add(dbias0, dbias0, dg0, full);
                Add(dbias1, dbias1, dg1, full);
                Mul(x0, x0, dg0, full);
                Mul(x1, x1, dg1, full);
                Add(totalA, totalA, x0, full);
                Add(totalA, totalA, x1, full);
            }
            RegTensor<float> sumA;
            ReduceSum(sumA, totalA, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(out, sumA, full);
            KdaStoreF32(out + 16, dbias0, dbias1, full);
        }
    }

    template <typename T>
    __aicore__ inline void KdaStoreToken(int loop_id, int lane, uint32_t srcId, __gm__ T *dstGm, uint32_t count)
    {
        const auto rows = ValidRows(loop_id, lane);
        if (!rows)
            return;
        const int64_t chunk = KdaChunk(loop_id, lane);
        auto src = KdaUB<T>(srcId, count * sizeof(T));
        AscendC::GlobalTensor<T> dst;
        dst.SetGlobalBuffer(dstGm + KdaTokenOffset(chunk, 128) + KdaSubBlock() * 16 * 128);
        AscendC::DataCopy(dst, src, rows * 128);
    }

    template <typename T>
    __aicore__ inline void KdaStoreGateToken(int loop_id, int lane, uint32_t srcId, __gm__ T *dstGm)
    {
        const auto rows = ValidRows(loop_id, lane);
        if (!rows)
            return;
        const int64_t chunk = KdaChunk(loop_id, lane);
        auto src = KdaUB<T>(srcId, 16 * 128 * sizeof(T));
        AscendC::GlobalTensor<T> dst;
        dst.SetGlobalBuffer(dstGm + KdaGateOffset(chunk) + KdaSubBlock() * 16 * headNum * 128);
        AscendC::DataCopy(dst, src,
                          AscendC::DataCopyParams{static_cast<uint16_t>(rows), uint16_t(4 * sizeof(T)), 0,
                                                  static_cast<uint16_t>((headNum - 1) * 4 * sizeof(T))});
    }

    template <int LANE>
    __aicore__ inline void store_dq_impl(int loop_id, uint32_t fin_dq)
    {
        KdaStoreToken(loop_id, LANE, fin_dq, reinterpret_cast<__gm__ bfloat16_t *>(dq_gm), 2048);
    }
    template <int LANE>
    __aicore__ inline void store_dk_impl(int loop_id, uint32_t fin_dk)
    {
        KdaStoreToken(loop_id, LANE, fin_dk, reinterpret_cast<__gm__ bfloat16_t *>(dk_gm), 2048);
    }
    template <int LANE>
    __aicore__ inline void store_dv_impl(int loop_id, uint32_t fin_dv)
    {
        KdaStoreToken(loop_id, LANE, fin_dv, reinterpret_cast<__gm__ bfloat16_t *>(dv_gm), 2048);
    }
    template <int LANE>
    __aicore__ inline void store_dg_impl(int loop_id, uint32_t fin_dg)
    {
        if constexpr (Wide)
            KdaStoreGateToken(loop_id, LANE, fin_dg, reinterpret_cast<__gm__ float *>(dg_gm));
        else
            KdaStoreGateToken(loop_id, LANE, fin_dg, reinterpret_cast<__gm__ bfloat16_t *>(dg_gm));
    }

    template <int LANE>
    __aicore__ inline void store_db_impl(int loop_id, uint32_t fin_db)
    {
        const auto rows = ValidRows(loop_id, LANE);
        if (!rows)
            return;
        const int64_t chunk = KdaChunk(loop_id, LANE);
        using T = typename std::conditional<Wide, float, bfloat16_t>::type;
        AscendC::GlobalTensor<T> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(db_gm) + KdaGateOffset(chunk) / 128 +
                            KdaSubBlock() * 16 * headNum);
        AscendC::DataCopyPad(dst, KdaUB<T>(fin_db, 512),
                             AscendC::DataCopyExtParams{static_cast<uint16_t>(rows), sizeof(T), 0,
                                                        static_cast<uint32_t>((headNum - 1) * sizeof(T)), 0});
    }

    template <int LANE>
    __aicore__ inline void store_gradients_impl(int loop_id, uint32_t fin_dq, uint32_t fin_dk, uint32_t fin_dv,
                                                uint32_t fin_db, uint32_t fin_dg)
    {
        store_dq_impl<LANE>(loop_id, fin_dq);
        store_dk_impl<LANE>(loop_id, fin_dk);
        store_dv_impl<LANE>(loop_id, fin_dv);
        store_db_impl<LANE>(loop_id, fin_db);
        store_dg_impl<LANE>(loop_id, fin_dg);
    }

    template <int LANE>
    __aicore__ inline void store_gate_impl(int loop_id, uint32_t gate_out)
    {
        if (General && 2 * loop_id + LANE >= chunkNum)
            return;
        auto src = KdaUB<float>(gate_out, 1024);
        AscendC::GlobalTensor<float> dA, dbias;
        dA.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dA_gm) + KdaHead());
        dbias.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dBias_gm) + KdaHead() * 128);
        AscendC::SetAtomicAdd<float>();
        AscendC::DataCopyPad(dA, src, AscendC::DataCopyExtParams{1, sizeof(float), 0, 0, 0});
        AscendC::DataCopy(dbias, src[16], 128);
        AscendC::SetAtomicNone();
    }

    // Define Kernel Process
    enum class Phase {
        Fill,
        Steady,
        Drain
    };

    // Keep mutex ownership balanced even on the first and last iteration.
    template <Phase phase>
    __aicore__ inline void Step(int iter, int pairs)
    {
        AscendC::Mutex::Lock<PIPE_MTE2>(fin_vec_in_u1);
        if constexpr (phase != Phase::Fill) {
            fin_load_vec_impl<1>(iter - 1, fin_vec_in_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(fin_vec_in_u1);

        AscendC::Mutex::Lock<PIPE_MTE3>(fin_bkpos);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_bkpos_b1);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_kneg_b1);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_qpos_b1);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_qpos);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_kneg);
        if constexpr (phase != Phase::Fill) {
            fin_local_publish_impl<0>(iter - 1, fin_kneg_l1, fin_qpos_l1, fin_bkpos_l1, fin_kneg_b1_l1, fin_qpos_b1_l1,
                                      fin_bkpos_b1_l1, fin_kneg, fin_qpos, fin_bkpos, fin_kneg_b1, fin_qpos_b1,
                                      fin_bkpos_b1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_qpos_b1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_kneg);
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_kneg_b1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_bkpos);
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_qpos);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE3toMTE1_L1Ready>();
            syncCV.Signal<MTE3toMTE1_L1Ready>();
            syncCV.Signal<MTE3toMTE1_L1Ready>();
            syncCV.Signal<MTE3toMTE1_L1Ready>();
            syncCV.Signal<MTE3toMTE1_L1Ready>();
            syncCV.Signal<MTE3toFIX_UBRelease>();
            syncCV.Signal<MTE3toFIX_UBRelease>();
            syncCV.Signal<MTE3toFIX_UBRelease>();
            syncCV.Signal<MTE3toFIX_UBRelease>();
        }

        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_bkpos_b1);

        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<FIXtoV_UBReady, 3>();
        }
        AscendC::Mutex::Lock<PIPE_V>(prep_da_raw);
        AscendC::Mutex::Lock<PIPE_V>(prep_da_vec);
        AscendC::Mutex::Lock<PIPE_V>(prep_da_post);
        if constexpr (phase != Phase::Fill) {
            prep_daqk_scale_impl<0>(iter - 1, prep_da_post, prep_da_vec, prep_da_raw);
        }
        AscendC::Mutex::Unlock<PIPE_V>(prep_da_raw);
        AscendC::Mutex::Unlock<PIPE_V>(prep_da_vec);
        AscendC::Mutex::Unlock<PIPE_V>(prep_da_post);

        AscendC::Mutex::Lock<PIPE_V>(fin_dak_raw);
        AscendC::Mutex::Lock<PIPE_V>(fin_dak);
        if constexpr (phase != Phase::Fill) {
            fin_dak_tril_impl<0>(iter - 1, fin_dak, fin_dak_raw);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_dak);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dak_raw);

        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<MTE1toMTE3_L1Release, 1>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_gate_state);
        if constexpr (phase != Phase::Fill) {
            fin_gate_state_publish_impl<0>(iter - 1, fin_gate_state_l1, fin_gate_state);
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_gate_state);

        AscendC::Mutex::Lock<PIPE_MTE3>(prep_da_post);
        if constexpr (phase != Phase::Fill) {
            prep_daqk_publish_impl<0>(iter - 1, prep_da, prep_da_post);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(prep_da_post);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }

        AscendC::Mutex::Lock<PIPE_MTE3>(fin_dak);
        if constexpr (phase != Phase::Fill) {
            fin_dak_publish_impl<0>(iter - 1, fin_dak_l1, fin_dak);
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dak);
        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<FIXtoV_UBReady, 1>();
        }
        AscendC::Mutex::Lock<PIPE_V>(fin_dw_bf_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dvb_u1);
        if constexpr (phase != Phase::Fill) {
            fin_dw_cast_impl<1>(iter - 1, fin_dw_bf_u1, fin_dvb_u1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_dw_bf_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dvb_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_bke_nz_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_vec_in_u1);
        if constexpr (phase != Phase::Fill) {
            dhu_bke_compute_impl<1>(iter - 1, fin_bke_nz_u1, fin_vec_in_u1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_bke_nz_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in_u1);

        AscendC::Mutex::Lock<PIPE_MTE3>(fin_dw_bf_u1);
        if constexpr (phase != Phase::Fill) {
            fin_dw_publish_impl<1>(iter - 1, fin_dw_l1_u1, fin_dw_bf_u1);
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dw_bf_u1);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE3toFIX_UBRelease>();
        }

        AscendC::Mutex::Lock<PIPE_MTE3>(fin_bke_nz_u1);
        if constexpr (phase != Phase::Fill) {
            dhu_bke_publish_impl<1>(iter - 1, fin_bke_l1_u1, fin_bke_nz_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_bke_nz_u1);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE2>(dhu_gk);
        if constexpr (phase != Phase::Drain) {
            dhu_gk_load_impl<0>(iter, dhu_gk);
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(dhu_gk);

        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<FIXtoV_UBReady, 1>();
        }
        AscendC::Mutex::Lock<PIPE_V>(dhu_tw_u1);
        AscendC::Mutex::Lock<PIPE_V>(dhu_state);
        AscendC::Mutex::Lock<PIPE_V>(dhu_partial_u1);
        if constexpr (phase != Phase::Fill) {
            dhu_state_final_impl<1>(iter - 1, dhu_state, dhu_partial_u1, dhu_tw_u1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(dhu_tw_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<VtoFIX_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(dhu_state);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_partial_u1);

        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<MTE1toV_UBReady, 2>();
            syncCV.Wait<FIXtoV_UBReady, 1>();
        }
        AscendC::Mutex::Lock<PIPE_V>(prep_dq_ub);
        AscendC::Mutex::Lock<PIPE_V>(fin_x_ub);
        AscendC::Mutex::Lock<PIPE_V>(fin_gate_state_remote);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_base);
        AscendC::Mutex::Lock<PIPE_V>(fin_vec_in);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_x);
        AscendC::Mutex::Lock<PIPE_V>(fin_dq);
        AscendC::Mutex::Lock<PIPE_V>(prep_da_vec);
        if constexpr (phase != Phase::Fill) {
            fin_intra_x_impl<0>(iter - 1, fin_dq, fin_dg_x, fin_x_ub, prep_da_vec, prep_dq_ub, fin_dg_base, fin_vec_in,
                                fin_gate_state_remote);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_base);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_x);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dq);
        AscendC::Mutex::Unlock<PIPE_V>(fin_gate_state_remote);
        AscendC::Mutex::Unlock<PIPE_V>(prep_dq_ub);
        AscendC::Mutex::Unlock<PIPE_V>(fin_x_ub);
        AscendC::Mutex::Unlock<PIPE_V>(prep_da_vec);
        if constexpr (phase == Phase::Fill) {
            syncCV.Wait<FIXtoV_UBReady, 1>();
        }
        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<FIXtoV_UBReady, 3>();
        }
        AscendC::Mutex::Lock<PIPE_V>(dhu_gk);
        AscendC::Mutex::Lock<PIPE_V>(dhu_partial);
        AscendC::Mutex::Lock<PIPE_V>(dhu_tq);
        AscendC::Mutex::Lock<PIPE_V>(dhu_state);
        if constexpr (phase != Phase::Drain) {
            dhu_state_partial_impl<0>(iter, dhu_partial, dhu_state, dhu_tq, dhu_gk);
            syncCV.Signal<VtoMTE1_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(dhu_partial);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_state);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_tq);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_gk);
        if constexpr (phase == Phase::Drain) {
            syncCV.Wait<FIXtoV_UBReady, 1>();
        }
        AscendC::Mutex::Lock<PIPE_V>(fin_db_base);
        AscendC::Mutex::Lock<PIPE_V>(fin_dk_base);
        AscendC::Mutex::Lock<PIPE_V>(fin_dk_y);
        AscendC::Mutex::Lock<PIPE_V>(fin_vec_in);
        AscendC::Mutex::Lock<PIPE_V>(fin_db);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_y);
        AscendC::Mutex::Lock<PIPE_V>(fin_y_ub);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_x);
        AscendC::Mutex::Lock<PIPE_V>(prep_da_vec);
        if constexpr (phase != Phase::Fill) {
            fin_intra_y_impl<0>(iter - 1, fin_dk_y, fin_db, fin_dg_y, fin_y_ub, fin_dg_x, fin_dk_base, fin_db_base,
                                fin_vec_in, prep_da_vec);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_x);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_y);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<VtoFIX_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_dk_y);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<VtoFIX_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_dk_base);
        AscendC::Mutex::Unlock<PIPE_V>(prep_da_vec);
        AscendC::Mutex::Unlock<PIPE_V>(fin_y_ub);
        AscendC::Mutex::Unlock<PIPE_V>(fin_db);
        AscendC::Mutex::Unlock<PIPE_V>(fin_db_base);
        AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in);

        if constexpr (phase != Phase::Drain) {
            syncCV.Wait<MTE1toV_UBReady, 1>();
        }
        AscendC::Mutex::Lock<PIPE_V>(dhu_h_ub);
        AscendC::Mutex::Lock<PIPE_V>(dhu_rh);
        AscendC::Mutex::Lock<PIPE_V>(dhu_state);
        if constexpr (phase != Phase::Drain) {
            dhu_snapshot_impl<0>(iter, dhu_dh, dhu_rh, dhu_state, dhu_h_ub);
        }
        AscendC::Mutex::Unlock<PIPE_V>(dhu_h_ub);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_rh);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_dh);

        if constexpr (phase == Phase::Drain) {
            syncCV.Wait<FIXtoV_UBReady, 1>();
        }
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_y);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_intra);
        AscendC::Mutex::Lock<PIPE_V>(fin_dk_y);
        AscendC::Mutex::Lock<PIPE_V>(fin_z_ub);
        AscendC::Mutex::Lock<PIPE_V>(fin_dk);
        AscendC::Mutex::Lock<PIPE_V>(fin_vec_in);
        if constexpr (phase != Phase::Fill) {
            fin_intra_z_impl<0>(iter - 1, fin_dk, fin_dg_intra, fin_z_ub, fin_dg_y, fin_dk_y, fin_vec_in);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_z_ub);
        AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_intra);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dk_y);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dk);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_y);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<VtoFIX_UBRelease>();
        }
        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<MTE1toMTE3_L1Release, 1>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(dhu_dh);
        if constexpr (phase != Phase::Drain) {
            dhu_dh_publish_impl<0>(iter, dhu_dh_l1, dhu_dh);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(dhu_dh);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }

        if constexpr (phase == Phase::Fill) {
            syncCV.Wait<MTE1toMTE3_L1Release, 2>();
        }
        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<MTE1toMTE3_L1Release, 5>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(dhu_rh);
        if constexpr (phase != Phase::Drain) {
            dhu_rh_publish_impl<0>(iter, dhu_rh_l1, dhu_rh);
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(dhu_rh);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_intra);
        AscendC::Mutex::Lock<PIPE_V>(gate_suffix);
        AscendC::Mutex::Lock<PIPE_V>(gate_suffix_vec);
        if constexpr (phase != Phase::Fill) {
            gate_partial_compute_impl<0>(iter - 1, gate_suffix, gate_suffix_vec, fin_dg_intra);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gate_suffix);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_intra);
        AscendC::Mutex::Unlock<PIPE_V>(gate_suffix_vec);
        if (phase == Phase::Steady || (phase == Phase::Drain && pairs == 1)) {
            syncCV.Wait<MTE1toMTE3_L1Release, 4>();
        }
        if ((phase == Phase::Drain && pairs > 1)) {
            syncCV.Wait<MTE1toMTE3_L1Release, 6>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(gate_suffix);
        if constexpr (phase != Phase::Fill) {
            gate_suffix_publish_impl<0>(iter - 1, gate_suffix_l1, gate_suffix);
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(gate_suffix);

        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<MTE1toV_UBReady, 1>();
        }
        AscendC::Mutex::Lock<PIPE_V>(fin_vec_in);
        AscendC::Mutex::Lock<PIPE_V>(gate_suffix_remote);
        AscendC::Mutex::Lock<PIPE_V>(gate_suffix_vec);
        AscendC::Mutex::Lock<PIPE_V>(gate_out);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_intra);
        if constexpr (phase != Phase::Fill) {
            gate_final_impl<0>(iter - 1, gate_out, fin_dg, gate_suffix_vec, gate_suffix_remote, fin_vec_in,
                               fin_dg_intra);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_intra);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg);
        AscendC::Mutex::Unlock<PIPE_V>(gate_out);
        AscendC::Mutex::Unlock<PIPE_V>(gate_suffix_remote);
        AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in);
        AscendC::Mutex::Unlock<PIPE_V>(gate_suffix_vec);

        if constexpr (phase == Phase::Fill) {
            syncCV.Wait<FIXtoV_UBReady, 2>();
        }
        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<FIXtoV_UBReady, 3>();
        }

        AscendC::Mutex::Lock<PIPE_V>(prep_dv0_ub);
        AscendC::Mutex::Lock<PIPE_V>(dhu_ds_acc);
        AscendC::Mutex::Lock<PIPE_V>(dhu_dvs);
        if constexpr (phase != Phase::Drain) {
            dhu_dvs_add_impl<0>(iter, dhu_dvs, dhu_ds_acc, prep_dv0_ub);
        }
        AscendC::Mutex::Unlock<PIPE_V>(prep_dv0_ub);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_ds_acc);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_dvs);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_dq);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_dk);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_dg);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_dv);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_db);
        if constexpr (phase != Phase::Fill) {
            store_gradients_impl<0>(iter - 1, fin_dq, fin_dk, fin_dv, fin_db, fin_dg);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dk);
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dv);
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dg);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE3toMTE1_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_db);
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dq);

        if constexpr (phase == Phase::Drain) {
            syncCV.Wait<FIXtoV_UBReady, 1>();
        }
        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<FIXtoV_UBReady, 1>();
        }
        AscendC::Mutex::Lock<PIPE_V>(fin_dv_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_vec_in_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dkgb_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dk_base_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_kneg_b1_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_qpos_b1_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dks_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_db_base_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_base_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_gate_state_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_bkpos_b1_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dvb_u1);
        AscendC::Mutex::Lock<PIPE_V>(dhu_rh_full_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_kneg_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_qpos_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_bkpos_u1);
        if constexpr (phase != Phase::Fill) {
            fin_base_vec_impl<1>(iter - 1, fin_dv_u1, fin_dk_base_u1, fin_db_base_u1, fin_dg_base_u1, fin_gate_state_u1,
                                 fin_kneg_u1, fin_qpos_u1, fin_bkpos_u1, fin_kneg_b1_u1, fin_qpos_b1_u1,
                                 fin_bkpos_b1_u1, fin_dvb_u1, fin_dks_u1, fin_dkgb_u1, fin_vec_in_u1, dhu_rh_full_u1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_dvb_u1);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<VtoFIX_UBRelease>();
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<VtoFIX_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(dhu_rh_full_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_bkpos_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_db_base_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_base_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_gate_state_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_qpos_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_bkpos_b1_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dk_base_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_qpos_b1_u1);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<VtoFIX_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_dv_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_kneg_b1_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_kneg_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dkgb_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dks_u1);

        AscendC::Mutex::Lock<PIPE_MTE3>(dhu_dvs);
        if constexpr (phase != Phase::Drain) {
            dhu_dvs_publish_impl<0>(iter, dhu_dvs_l1, dhu_dvs);
        }
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE3toFIX_UBRelease>();
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(dhu_dvs);
        AscendC::Mutex::Lock<PIPE_MTE3>(gate_out);
        if constexpr (phase != Phase::Fill) {
            store_gate_impl<0>(iter - 1, gate_out);
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE3toMTE1_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(gate_out);

        AscendC::Mutex::Lock<PIPE_MTE2>(fin_vec_in);
        if constexpr (phase != Phase::Drain) {
            fin_load_vec_impl<0>(iter, fin_vec_in);
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(fin_vec_in);
        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<MTE1toMTE3_L1Release, 7>();
        }
        if constexpr (phase == Phase::Drain) {
            syncCV.Wait<MTE1toMTE3_L1Release, 4>();
        }

        AscendC::Mutex::Lock<PIPE_MTE3>(fin_qpos_u1);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_qpos_b1_u1);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_kneg_b1_u1);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_bkpos_u1);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_bkpos_b1_u1);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_kneg_u1);
        if constexpr (phase != Phase::Fill) {
            fin_local_publish_impl<1>(iter - 1, fin_kneg_l1_u1, fin_qpos_l1_u1, fin_bkpos_l1_u1, fin_kneg_b1_l1_u1,
                                      fin_qpos_b1_l1_u1, fin_bkpos_b1_l1_u1, fin_kneg_u1, fin_qpos_u1, fin_bkpos_u1,
                                      fin_kneg_b1_u1, fin_qpos_b1_u1, fin_bkpos_b1_u1);
            syncCV.Signal<MTE3toMTE1_L1Ready>();
            syncCV.Signal<MTE3toFIX_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_qpos_b1_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE3toFIX_UBRelease>();
        }

        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_kneg_b1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_bkpos_b1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_bkpos_u1);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_qpos_u1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_kneg_u1);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE3toMTE1_L1Ready>();
            syncCV.Signal<MTE3toMTE1_L1Ready>();
            syncCV.Signal<MTE3toMTE1_L1Ready>();
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }

        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<FIXtoV_UBReady, 3>();
        }
        AscendC::Mutex::Lock<PIPE_V>(prep_da_post_u1);
        AscendC::Mutex::Lock<PIPE_V>(prep_da_raw_u1);
        AscendC::Mutex::Lock<PIPE_V>(prep_da_vec_u1);
        if constexpr (phase != Phase::Fill) {
            prep_daqk_scale_impl<1>(iter - 1, prep_da_post_u1, prep_da_vec_u1, prep_da_raw_u1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(prep_da_raw_u1);
        AscendC::Mutex::Unlock<PIPE_V>(prep_da_post_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<VtoMTE1_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(prep_da_vec_u1);

        AscendC::Mutex::Lock<PIPE_V>(fin_dak_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dak_raw_u1);
        if constexpr (phase != Phase::Fill) {
            fin_dak_tril_impl<1>(iter - 1, fin_dak_u1, fin_dak_raw_u1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_dak_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dak_raw_u1);

        AscendC::Mutex::Lock<PIPE_MTE3>(fin_gate_state_u1);
        if constexpr (phase != Phase::Fill) {
            fin_gate_state_publish_impl<1>(iter - 1, fin_gate_state_l1_u1, fin_gate_state_u1);
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_gate_state_u1);

        AscendC::Mutex::Lock<PIPE_MTE3>(prep_da_post_u1);
        if constexpr (phase != Phase::Fill) {
            prep_daqk_publish_impl<1>(iter - 1, prep_da_u1, prep_da_post_u1);
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(prep_da_post_u1);

        AscendC::Mutex::Lock<PIPE_MTE3>(fin_dak_u1);
        if constexpr (phase != Phase::Fill) {
            fin_dak_publish_impl<1>(iter - 1, fin_dak_l1_u1, fin_dak_u1);
            syncCV.Signal<MTE3toFIX_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dak_u1);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Wait<FIXtoV_UBReady, 1>();
        }
        AscendC::Mutex::Lock<PIPE_V>(fin_dw_bf);
        AscendC::Mutex::Lock<PIPE_V>(fin_dvb);
        if constexpr (phase != Phase::Drain) {
            fin_dw_cast_impl<0>(iter, fin_dw_bf, fin_dvb);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_dvb);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dw_bf);
        AscendC::Mutex::Lock<PIPE_V>(fin_bke_nz);
        AscendC::Mutex::Lock<PIPE_V>(fin_vec_in);
        if constexpr (phase != Phase::Drain) {
            dhu_bke_compute_impl<0>(iter, fin_bke_nz, fin_vec_in);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_bke_nz);
        AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in);
        if constexpr (phase == Phase::Fill) {
            syncCV.Wait<MTE1toMTE3_L1Release, 4>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_dw_bf);
        if constexpr (phase != Phase::Drain) {
            fin_dw_publish_impl<0>(iter, fin_dw_l1, fin_dw_bf);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dw_bf);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE3toFIX_UBRelease>();
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }

        AscendC::Mutex::Lock<PIPE_MTE3>(fin_bke_nz);
        if constexpr (phase != Phase::Drain) {
            dhu_bke_publish_impl<0>(iter, fin_bke_l1, fin_bke_nz);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_bke_nz);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE2>(dhu_gk_u1);
        if constexpr (phase != Phase::Drain) {
            dhu_gk_load_impl<1>(iter, dhu_gk_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(dhu_gk_u1);

        if constexpr (phase != Phase::Drain) {
            syncCV.Wait<FIXtoV_UBReady, 1>();
        }
        AscendC::Mutex::Lock<PIPE_V>(dhu_tw);
        AscendC::Mutex::Lock<PIPE_V>(dhu_partial);
        AscendC::Mutex::Lock<PIPE_V>(dhu_state_u1);
        if constexpr (phase != Phase::Drain) {
            dhu_state_final_impl<0>(iter, dhu_state_u1, dhu_partial, dhu_tw);
        }
        AscendC::Mutex::Unlock<PIPE_V>(dhu_partial);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_tw);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<VtoFIX_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(dhu_state_u1);

        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<FIXtoV_UBReady, 1>();
        }

        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<MTE1toV_UBReady, 2>();
        }
        if constexpr (phase == Phase::Drain) {
            syncCV.Wait<MTE1toV_UBReady, 1>();
        }
        AscendC::Mutex::Lock<PIPE_V>(prep_da_vec_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_vec_in_u1);
        AscendC::Mutex::Lock<PIPE_V>(prep_dq_ub_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dq_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_x_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_x_ub_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_gate_state_remote_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_base_u1);
        if constexpr (phase != Phase::Fill) {
            fin_intra_x_impl<1>(iter - 1, fin_dq_u1, fin_dg_x_u1, fin_x_ub_u1, prep_da_vec_u1, prep_dq_ub_u1,
                                fin_dg_base_u1, fin_vec_in_u1, fin_gate_state_remote_u1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_base_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dq_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<VtoFIX_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_x_u1);
        AscendC::Mutex::Unlock<PIPE_V>(prep_da_vec_u1);
        AscendC::Mutex::Unlock<PIPE_V>(prep_dq_ub_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_x_ub_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_gate_state_remote_u1);
        if constexpr (phase == Phase::Fill) {
            syncCV.Wait<FIXtoV_UBReady, 1>();
        }
        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<FIXtoV_UBReady, 3>();
        }
        AscendC::Mutex::Lock<PIPE_V>(dhu_tq_u1);
        AscendC::Mutex::Lock<PIPE_V>(dhu_gk_u1);
        AscendC::Mutex::Lock<PIPE_V>(dhu_state_u1);
        AscendC::Mutex::Lock<PIPE_V>(dhu_partial_u1);
        if constexpr (phase != Phase::Drain) {
            dhu_state_partial_impl<1>(iter, dhu_partial_u1, dhu_state_u1, dhu_tq_u1, dhu_gk_u1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(dhu_gk_u1);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_state_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<VtoMTE1_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(dhu_tq_u1);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_partial_u1);
        if constexpr (phase == Phase::Drain) {
            syncCV.Wait<FIXtoV_UBReady, 1>();
        }
        AscendC::Mutex::Lock<PIPE_V>(prep_da_vec_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dk_base_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_db_base_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_y_ub_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_vec_in_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_x_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_y_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dk_y_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_db_u1);
        if constexpr (phase != Phase::Fill) {
            fin_intra_y_impl<1>(iter - 1, fin_dk_y_u1, fin_db_u1, fin_dg_y_u1, fin_y_ub_u1, fin_dg_x_u1, fin_dk_base_u1,
                                fin_db_base_u1, fin_vec_in_u1, prep_da_vec_u1);
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<VtoFIX_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_y_ub_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_db_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_db_base_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<VtoFIX_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_x_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dk_base_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dk_y_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_y_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in_u1);
        AscendC::Mutex::Unlock<PIPE_V>(prep_da_vec_u1);

        if constexpr (phase == Phase::Fill) {
            syncCV.Wait<MTE1toV_UBReady, 2>();
        }
        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<MTE1toV_UBReady, 1>();
        }
        AscendC::Mutex::Lock<PIPE_V>(dhu_h_ub_u1);
        AscendC::Mutex::Lock<PIPE_V>(dhu_rh_u1);
        AscendC::Mutex::Lock<PIPE_V>(dhu_state_u1);
        if constexpr (phase != Phase::Drain) {
            dhu_snapshot_impl<1>(iter, dhu_dh_u1, dhu_rh_u1, dhu_state_u1, dhu_h_ub_u1);
            syncCV.Signal<VtoFIX_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(dhu_h_ub_u1);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_dh_u1);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_rh_u1);

        if constexpr (phase == Phase::Drain) {
            syncCV.Wait<FIXtoV_UBReady, 1>();
        }
        AscendC::Mutex::Lock<PIPE_V>(fin_vec_in_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_intra_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dk_y_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_z_ub_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dk_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_y_u1);
        if constexpr (phase != Phase::Fill) {
            fin_intra_z_impl<1>(iter - 1, fin_dk_u1, fin_dg_intra_u1, fin_z_ub_u1, fin_dg_y_u1, fin_dk_y_u1,
                                fin_vec_in_u1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_z_ub_u1);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<VtoMTE1_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dk_y_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dk_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_y_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_intra_u1);
        if ((phase == Phase::Fill && pairs > 1) || phase == Phase::Steady) {
            syncCV.Wait<MTE1toMTE3_L1Release, 7>();
        }
        if ((phase == Phase::Fill && pairs == 1)) {
            syncCV.Wait<MTE1toMTE3_L1Release, 6>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(dhu_dh_u1);
        if constexpr (phase != Phase::Drain) {
            dhu_dh_publish_impl<1>(iter, dhu_dh_l1_u1, dhu_dh_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(dhu_dh_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }

        if constexpr (phase != Phase::Drain) {
            syncCV.Wait<MTE1toMTE3_L1Release, 5>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(dhu_rh_u1);
        if constexpr (phase != Phase::Drain) {
            dhu_rh_publish_impl<1>(iter, dhu_rh_l1_u1, dhu_rh_u1);
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(dhu_rh_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_intra_u1);
        AscendC::Mutex::Lock<PIPE_V>(gate_suffix_vec_u1);
        AscendC::Mutex::Lock<PIPE_V>(gate_suffix_u1);
        if constexpr (phase != Phase::Fill) {
            gate_partial_compute_impl<1>(iter - 1, gate_suffix_u1, gate_suffix_vec_u1, fin_dg_intra_u1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_intra_u1);
        AscendC::Mutex::Unlock<PIPE_V>(gate_suffix_u1);
        AscendC::Mutex::Unlock<PIPE_V>(gate_suffix_vec_u1);
        if constexpr (phase == Phase::Drain) {
            syncCV.Wait<MTE1toMTE3_L1Release, 1>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(gate_suffix_u1);
        if constexpr (phase != Phase::Fill) {
            gate_suffix_publish_impl<1>(iter - 1, gate_suffix_l1_u1, gate_suffix_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(gate_suffix_u1);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }

        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<MTE1toV_UBReady, 1>();
        }
        AscendC::Mutex::Lock<PIPE_V>(fin_vec_in_u1);
        AscendC::Mutex::Lock<PIPE_V>(gate_out_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_intra_u1);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_u1);
        AscendC::Mutex::Lock<PIPE_V>(gate_suffix_remote_u1);
        AscendC::Mutex::Lock<PIPE_V>(gate_suffix_vec_u1);
        if constexpr (phase != Phase::Fill) {
            gate_final_impl<1>(iter - 1, gate_out_u1, fin_dg_u1, gate_suffix_vec_u1, gate_suffix_remote_u1,
                               fin_vec_in_u1, fin_dg_intra_u1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in_u1);
        AscendC::Mutex::Unlock<PIPE_V>(gate_out_u1);
        AscendC::Mutex::Unlock<PIPE_V>(gate_suffix_remote_u1);
        AscendC::Mutex::Unlock<PIPE_V>(gate_suffix_vec_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_u1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_intra_u1);

        if constexpr (phase != Phase::Drain) {
            syncCV.Wait<FIXtoV_UBReady, 3>();
        }

        AscendC::Mutex::Lock<PIPE_V>(prep_dv0_ub_u1);
        AscendC::Mutex::Lock<PIPE_V>(dhu_dvs_u1);
        AscendC::Mutex::Lock<PIPE_V>(dhu_ds_acc_u1);
        if constexpr (phase != Phase::Drain) {
            dhu_dvs_add_impl<1>(iter, dhu_dvs_u1, dhu_ds_acc_u1, prep_dv0_ub_u1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(prep_dv0_ub_u1);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_dvs_u1);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_ds_acc_u1);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_dq_u1);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_dv_u1);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_dg_u1);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_db_u1);
        AscendC::Mutex::Lock<PIPE_MTE3>(fin_dk_u1);
        if constexpr (phase != Phase::Fill) {
            store_gradients_impl<1>(iter - 1, fin_dq_u1, fin_dk_u1, fin_dv_u1, fin_db_u1, fin_dg_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dv_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE3toFIX_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dg_u1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dq_u1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_db_u1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dk_u1);

        if constexpr (phase != Phase::Drain) {
            syncCV.Wait<FIXtoV_UBReady, 1>();
        }

        AscendC::Mutex::Lock<PIPE_V>(dhu_rh_full);
        AscendC::Mutex::Lock<PIPE_V>(fin_vec_in);
        AscendC::Mutex::Lock<PIPE_V>(fin_dvb);
        AscendC::Mutex::Lock<PIPE_V>(fin_dks);
        AscendC::Mutex::Lock<PIPE_V>(fin_dkgb);
        AscendC::Mutex::Lock<PIPE_V>(fin_dv);
        AscendC::Mutex::Lock<PIPE_V>(fin_dk_base);
        AscendC::Mutex::Lock<PIPE_V>(fin_db_base);
        AscendC::Mutex::Lock<PIPE_V>(fin_dg_base);
        AscendC::Mutex::Lock<PIPE_V>(fin_gate_state);
        AscendC::Mutex::Lock<PIPE_V>(fin_kneg);
        AscendC::Mutex::Lock<PIPE_V>(fin_qpos);
        AscendC::Mutex::Lock<PIPE_V>(fin_bkpos_b1);
        AscendC::Mutex::Lock<PIPE_V>(fin_qpos_b1);
        AscendC::Mutex::Lock<PIPE_V>(fin_kneg_b1);
        AscendC::Mutex::Lock<PIPE_V>(fin_bkpos);
        if constexpr (phase != Phase::Drain) {
            fin_base_vec_impl<0>(iter, fin_dv, fin_dk_base, fin_db_base, fin_dg_base, fin_gate_state, fin_kneg,
                                 fin_qpos, fin_bkpos, fin_kneg_b1, fin_qpos_b1, fin_bkpos_b1, fin_dvb, fin_dks,
                                 fin_dkgb, fin_vec_in, dhu_rh_full);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_dg_base);
        AscendC::Mutex::Unlock<PIPE_V>(fin_bkpos);
        AscendC::Mutex::Unlock<PIPE_V>(fin_qpos);
        AscendC::Mutex::Unlock<PIPE_V>(fin_kneg_b1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dks);
        AscendC::Mutex::Unlock<PIPE_V>(fin_qpos_b1);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dvb);
        AscendC::Mutex::Unlock<PIPE_V>(fin_bkpos_b1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<VtoFIX_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_kneg);
        AscendC::Mutex::Unlock<PIPE_V>(fin_gate_state);
        AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<VtoMTE1_UBRelease>();
            syncCV.Signal<VtoFIX_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_V>(fin_db_base);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dk_base);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dv);
        AscendC::Mutex::Unlock<PIPE_V>(dhu_rh_full);
        AscendC::Mutex::Unlock<PIPE_V>(fin_dkgb);

        AscendC::Mutex::Lock<PIPE_MTE3>(dhu_dvs_u1);
        if constexpr (phase != Phase::Drain) {
            dhu_dvs_publish_impl<1>(iter, dhu_dvs_l1_u1, dhu_dvs_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(dhu_dvs_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE3toFIX_UBRelease>();
            syncCV.Signal<MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(gate_out_u1);
        if constexpr (phase != Phase::Fill) {
            store_gate_impl<1>(iter - 1, gate_out_u1);
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE3toMTE1_UBRelease>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(gate_out_u1);
    }

    __aicore__ inline void Process(int pairs)
    {
        syncCV.Init();
        Step<Phase::Fill>(0, pairs);
        for (int iter = 1; iter < pairs; ++iter) {
            Step<Phase::Steady>(iter, pairs);
        }
        Step<Phase::Drain>(pairs, pairs);
        syncCV.Finalize();
    }
};

} // namespace KdaBackward
