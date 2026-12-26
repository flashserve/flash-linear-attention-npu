/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#ifndef FLASH_GDN_GRAD_VF_H
#define FLASH_GDN_GRAD_VF_H

#include "flash_gdn_grad_common.h"

namespace GdnBwd32 {

using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr CastTrait kCastB162B32   = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait kCastB162B32Hi = {RegLayout::ONE,  SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait kCastB322B16   = {RegLayout::ZERO, SatMode::NO_SAT,  MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait kCastB322B16Hi = {RegLayout::ONE,  SatMode::NO_SAT,  MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__aicore__ inline void LoadBf16Row128(__ubuf__ bfloat16_t *src, RegTensor<float> &f0, RegTensor<float> &f1,
                                      MaskReg &m64)
{
    RegTensor<bfloat16_t> b0, b1;
    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(b0, src);
    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(b1, src + 64U);
    Cast<float, bfloat16_t, kCastB162B32>(f0, b0, m64);
    Cast<float, bfloat16_t, kCastB162B32>(f1, b1, m64);
}

__aicore__ inline void StoreBf16Row128(__ubuf__ bfloat16_t *dst, RegTensor<float> &f0, RegTensor<float> &f1,
                                       MaskReg &m64)
{
    RegTensor<bfloat16_t> b0, b1;
    Cast<bfloat16_t, float, kCastB322B16>(b0, f0, m64);
    Cast<bfloat16_t, float, kCastB322B16>(b1, f1, m64);
    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst, b0, m64);
    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + 64U, b1, m64);
}

// =========================================================================
// Pure-Vector BSN Scalar Compact / Spread (ZERO scalar UB loops!)
// =========================================================================
__aicore__ inline void CompactBsnFp32VF(__ubuf__ float *dst, __ubuf__ float *padBuf,
                                        uint32_t clen, float scaleMul)
{
    __VEC_SCOPE__
    {
        uint32_t n8 = 8;
        MaskReg m8 = UpdateMask<float>(n8);
        RegTensor<int32_t> idxS;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(idxS, 0);
        Add(idxS, idxS, idxS, m8);
        Add(idxS, idxS, idxS, m8);
        Add(idxS, idxS, idxS, m8);
        #pragma unroll 4
        for (uint16_t blk = 0; blk < static_cast<uint16_t>(4); ++blk) {
            RegTensor<float> raw, packed;
            LoadAlign(raw, padBuf + static_cast<uint32_t>(blk) * 64U);
            Gather(packed, raw, (RegTensor<uint32_t> &)idxS);
            Muls(packed, packed, scaleMul, m8);
            StoreAlign(dst + static_cast<uint32_t>(blk) * 8U, packed, m8);
        }
    }
    if (clen < kBt) {
        PipeBarrier<PIPE_V>();
        __VEC_SCOPE__
        {
            uint32_t n32 = 32;
            MaskReg m32 = UpdateMask<float>(n32);
            uint32_t nValid = clen;
            MaskReg mValid = UpdateMask<float>(nValid);
            RegTensor<float> v, zero;
            Duplicate(zero, 0.0f, m32);
            LoadAlign(v, dst);
            Select(v, v, zero, mValid);
            StoreAlign(dst, v, m32);
        }
    }
}

__aicore__ inline void CompactBsnBf16VF(__ubuf__ float *dst, __ubuf__ bfloat16_t *padBuf,
                                        uint32_t clen, float scaleMul)
{
    __VEC_SCOPE__
    {
        uint32_t n8 = 8;
        MaskReg m8 = UpdateMask<float>(n8);
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        RegTensor<int32_t> idxS;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(idxS, 0);
        Add(idxS, idxS, idxS, m8);
        Add(idxS, idxS, idxS, m8);
        Add(idxS, idxS, idxS, m8);
        #pragma unroll 4
        for (uint16_t blk = 0; blk < static_cast<uint16_t>(4); ++blk) {
            RegTensor<bfloat16_t> raw;
            RegTensor<float> even, packed;
            LoadAlign(raw, padBuf + static_cast<uint32_t>(blk) * 128U);
            Cast<float, bfloat16_t, kCastB162B32>(even, raw, m16);
            Gather(packed, even, (RegTensor<uint32_t> &)idxS);
            Muls(packed, packed, scaleMul, m8);
            StoreAlign(dst + static_cast<uint32_t>(blk) * 8U, packed, m8);
        }
    }
    if (clen < kBt) {
        PipeBarrier<PIPE_V>();
        __VEC_SCOPE__
        {
            uint32_t n32 = 32;
            MaskReg m32 = UpdateMask<float>(n32);
            uint32_t nValid = clen;
            MaskReg mValid = UpdateMask<float>(nValid);
            RegTensor<float> v, zero;
            Duplicate(zero, 0.0f, m32);
            LoadAlign(v, dst);
            Select(v, v, zero, mValid);
            StoreAlign(dst, v, m32);
        }
    }
}

// V6: Pure 4-iter vectorized SpreadBsn (ZERO 32-iter scalar loops! Each 32B row only uses elem 0!)
__aicore__ inline void SpreadBsnFp32VF(__ubuf__ float *padBuf, __ubuf__ float *src, uint32_t clen)
{
    (void)clen;
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> v, out;
        LoadAlign(v, src);
        RegTensor<int32_t> rem, idxBase, tmp, remSub;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(rem, 0);
        Duplicate(idxBase, 0, m64);
        MaskReg mGe;
        CompareScalar<int32_t, CMPMODE::GE>(mGe, rem, 32, m64);
        Adds(tmp, idxBase, 4, m64); Select(idxBase, tmp, idxBase, mGe);
        Adds(remSub, rem, -32, m64); Select(rem, remSub, rem, mGe);
        CompareScalar<int32_t, CMPMODE::GE>(mGe, rem, 16, m64);
        Adds(tmp, idxBase, 2, m64); Select(idxBase, tmp, idxBase, mGe);
        Adds(remSub, rem, -16, m64); Select(rem, remSub, rem, mGe);
        CompareScalar<int32_t, CMPMODE::GE>(mGe, rem, 8, m64);
        Adds(tmp, idxBase, 1, m64); Select(idxBase, tmp, idxBase, mGe);
        #pragma unroll 4
        for (uint16_t blk = 0; blk < static_cast<uint16_t>(4); ++blk) {
            RegTensor<int32_t> idx;
            Adds(idx, idxBase, static_cast<int32_t>(blk * 8U), m64);
            Gather(out, v, (RegTensor<uint32_t> &)idx);
            StoreAlign(padBuf + static_cast<uint32_t>(blk) * 64U, out, m64);
        }
    }
}

__aicore__ inline void SpreadBsnBf16VF(__ubuf__ bfloat16_t *padBuf, __ubuf__ float *src, uint32_t clen)
{
    (void)clen;
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> v, out;
        LoadAlign(v, src);
        RegTensor<int32_t> rem, idxBase, tmp, remSub;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(rem, 0);
        Duplicate(idxBase, 0, m64);
        MaskReg mGe;
        CompareScalar<int32_t, CMPMODE::GE>(mGe, rem, 32, m64);
        Adds(tmp, idxBase, 2, m64); Select(idxBase, tmp, idxBase, mGe);
        Adds(remSub, rem, -32, m64); Select(rem, remSub, rem, mGe);
        CompareScalar<int32_t, CMPMODE::GE>(mGe, rem, 16, m64);
        Adds(tmp, idxBase, 1, m64); Select(idxBase, tmp, idxBase, mGe);
        #pragma unroll 8
        for (uint16_t blk = 0; blk < static_cast<uint16_t>(8); ++blk) {
            RegTensor<int32_t> idx;
            Adds(idx, idxBase, static_cast<int32_t>(blk * 4U), m64);
            Gather(out, v, (RegTensor<uint32_t> &)idx);
            RegTensor<bfloat16_t> outB;
            Cast<bfloat16_t, float, kCastB322B16>(outB, out, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(padBuf + static_cast<uint32_t>(blk) * 64U, outB, m64);
        }
    }
}

// =========================================================================
// Core Linear 64-lane Vector Primitives (Zero branch in hot loop, Zero DINTLV!)
// =========================================================================
__aicore__ inline void ZeroFp32VF(__ubuf__ float *dst, uint32_t elems)
{
    __VEC_SCOPE__
    {
        MaskReg preg = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> z;
        Duplicate(z, 0.0f, preg);
        const uint16_t pairs = static_cast<uint16_t>(elems / 128U);
        #pragma unroll 2
        for (uint16_t it = 0; it < pairs; ++it) {
            const uint32_t off = static_cast<uint32_t>(it) * 128U;
            StoreAlign(dst + off, z, preg);
            StoreAlign(dst + off + 64U, z, preg);
        }
    }
}

__aicore__ inline void ZeroBf16VF(__ubuf__ bfloat16_t *dst, uint32_t elems)
{
    __VEC_SCOPE__
    {
        MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
        RegTensor<uint16_t> z;
        Duplicate(z, static_cast<uint16_t>(0), m16);
        const uint16_t n = static_cast<uint16_t>(elems / 128U);
        #pragma unroll 2
        for (uint16_t it = 0; it < n; ++it) {
            StoreAlign(reinterpret_cast<__ubuf__ uint16_t *>(dst) + static_cast<uint32_t>(it) * 128U, z, m16);
        }
    }
}

__aicore__ inline void CastBf16ToFp32VF(__ubuf__ float *dst, __ubuf__ bfloat16_t *src, uint32_t elems)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        const uint16_t n = static_cast<uint16_t>(elems / 128U);
        #pragma unroll 2
        for (uint16_t it = 0; it < n; ++it) {
            const uint32_t i = static_cast<uint32_t>(it) * 128U;
            RegTensor<float> f0, f1;
            LoadBf16Row128(src + i, f0, f1, m64);
            StoreAlign(dst + i, f0, m64);
            StoreAlign(dst + i + 64U, f1, m64);
        }
    }
}

__aicore__ inline void CastFp32ToBf16VF(__ubuf__ bfloat16_t *dst, __ubuf__ float *src, uint32_t elems)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        const uint16_t n = static_cast<uint16_t>(elems / 128U);
        #pragma unroll 2
        for (uint16_t it = 0; it < n; ++it) {
            const uint32_t i = static_cast<uint32_t>(it) * 128U;
            RegTensor<float> f0, f1;
            LoadAlign(f0, src + i);
            LoadAlign(f1, src + i + 64U);
            StoreBf16Row128(dst + i, f0, f1, m64);
        }
    }
}

__aicore__ inline void AddFp32InplaceVF(__ubuf__ float *dst, __ubuf__ float *src, uint32_t elems)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        const uint16_t n = static_cast<uint16_t>(elems / 128U);
        #pragma unroll 2
        for (uint16_t it = 0; it < n; ++it) {
            const uint32_t i = static_cast<uint32_t>(it) * 128U;
            RegTensor<float> a0, a1, b0, b1;
            LoadAlign(a0, dst + i);
            LoadAlign(a1, dst + i + 64U);
            LoadAlign(b0, src + i);
            LoadAlign(b1, src + i + 64U);
            Add(a0, a0, b0, m64);
            Add(a1, a1, b1, m64);
            StoreAlign(dst + i, a0, m64);
            StoreAlign(dst + i + 64U, a1, m64);
        }
    }
}

__aicore__ inline void ComputeGateScalarsVF(__ubuf__ float *gScaled, __ubuf__ float *beta,
                                            __ubuf__ float *gExp, __ubuf__ float *bg,
                                            __ubuf__ float *decay, uint32_t clen)
{
    __VEC_SCOPE__
    {
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        uint32_t nValid = clen;
        MaskReg mValid = UpdateMask<float>(nValid);
        RegTensor<float> g, b, ge, bgv, glast, diff, dec, zero;
        Duplicate(zero, 0.0f, m32);
        LoadAlign(g, gScaled);
        LoadAlign(b, beta);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(glast, gScaled + (clen - 1U));
        Exp(ge, g, mValid);
        Select(ge, ge, zero, mValid);
        Mul(bgv, b, ge, mValid);
        Select(bgv, bgv, zero, mValid);
        Sub(diff, glast, g, mValid);
        Select(diff, diff, zero, mValid);
        Exp(dec, diff, mValid);
        Select(dec, dec, zero, mValid);
        StoreAlign(gExp, ge, m32);
        StoreAlign(bg, bgv, m32);
        StoreAlign(decay, dec, m32);
    }
}

// 2-row-per-iter [32, 32] A_bg = signScale * A * bg[col] and A_beta = A * beta[col] (64-lane full width, branchless!)
__aicore__ inline void PrepAbgAbetaFullVF(__ubuf__ bfloat16_t *aSrc, __ubuf__ float *bg, __ubuf__ float *beta,
                                          __ubuf__ bfloat16_t *aBgDst, __ubuf__ bfloat16_t *aBetaDst, uint32_t clen,
                                          float signScale = 1.0f)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        uint32_t nValid = clen;
        MaskReg mValid = UpdateMask<float>(nValid);
        RegTensor<float> bg32, beta32, zero;
        Duplicate(zero, 0.0f, m64);
        LoadAlign(bg32, bg);
        if (signScale < 0.0f) {
            Muls(bg32, bg32, -1.0f, m32);
        }
        LoadAlign(beta32, beta);
        Select(bg32, bg32, zero, mValid);
        Select(beta32, beta32, zero, mValid);

        RegTensor<int32_t> idxS, idxSub;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(idxS, 0);
        Adds(idxSub, idxS, -32, m64);
        MaskReg mGe32;
        CompareScalar<int32_t, CMPMODE::GE>(mGe32, idxS, 32, m64);
        Select(idxS, idxSub, idxS, mGe32);
        RegTensor<float> bg64, beta64;
        Gather(bg64, bg32, (RegTensor<uint32_t> &)idxS);
        Gather(beta64, beta32, (RegTensor<uint32_t> &)idxS);

        const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);
        #pragma unroll 2
        for (uint16_t rp = 0; rp < fullPairs; ++rp) {
            const uint32_t off = static_cast<uint32_t>(rp) * 64U;
            RegTensor<bfloat16_t> ab, b1, b2;
            RegTensor<float> af, y1, y2;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(ab, aSrc + off);
            Cast<float, bfloat16_t, kCastB162B32>(af, ab, m64);
            Mul(y1, af, bg64, m64);
            Mul(y2, af, beta64, m64);
            Cast<bfloat16_t, float, kCastB322B16>(b1, y1, m64);
            Cast<bfloat16_t, float, kCastB322B16>(b2, y2, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aBgDst + off, b1, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aBetaDst + off, b2, m64);
        }
        if ((clen & 1U) != 0U) {
            const uint32_t off = static_cast<uint32_t>(fullPairs) * 64U;
            RegTensor<bfloat16_t> ab, b1, b2;
            RegTensor<float> af, y1, y2;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(ab, aSrc + off);
            Cast<float, bfloat16_t, kCastB162B32>(af, ab, m32);
            Mul(y1, af, bg64, m32);
            Mul(y2, af, beta64, m32);
            Select(y1, y1, zero, m32);
            Select(y2, y2, zero, m32);
            Cast<bfloat16_t, float, kCastB322B16>(b1, y1, m64);
            Cast<bfloat16_t, float, kCastB322B16>(b2, y2, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aBgDst + off, b1, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aBetaDst + off, b2, m64);
        }
        const uint16_t startZero = static_cast<uint16_t>((clen + 1U) / 2U);
        if (startZero < static_cast<uint16_t>(16)) {
            RegTensor<bfloat16_t> bz;
            Cast<bfloat16_t, float, kCastB322B16>(bz, zero, m64);
            for (uint16_t rp = startZero; rp < static_cast<uint16_t>(16); ++rp) {
                const uint32_t off = static_cast<uint32_t>(rp) * 64U;
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aBgDst + off, bz, m64);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aBetaDst + off, bz, m64);
            }
        }
    }
}

__aicore__ inline void PrepAbgFullVF(__ubuf__ bfloat16_t *aSrc, __ubuf__ float *bg,
                                     __ubuf__ bfloat16_t *aBgDst, uint32_t clen, float signScale = 1.0f)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        uint32_t nValid = clen;
        MaskReg mValid = UpdateMask<float>(nValid);
        RegTensor<float> bg32, zero;
        Duplicate(zero, 0.0f, m64);
        LoadAlign(bg32, bg);
        if (signScale < 0.0f) {
            Muls(bg32, bg32, -1.0f, m32);
        }
        Select(bg32, bg32, zero, mValid);

        RegTensor<int32_t> idxS, idxSub;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(idxS, 0);
        Adds(idxSub, idxS, -32, m64);
        MaskReg mGe32;
        CompareScalar<int32_t, CMPMODE::GE>(mGe32, idxS, 32, m64);
        Select(idxS, idxSub, idxS, mGe32);
        RegTensor<float> bg64;
        Gather(bg64, bg32, (RegTensor<uint32_t> &)idxS);

        const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);
        #pragma unroll 2
        for (uint16_t rp = 0; rp < fullPairs; ++rp) {
            const uint32_t off = static_cast<uint32_t>(rp) * 64U;
            RegTensor<bfloat16_t> ab, b1;
            RegTensor<float> af, y1;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(ab, aSrc + off);
            Cast<float, bfloat16_t, kCastB162B32>(af, ab, m64);
            Mul(y1, af, bg64, m64);
            Cast<bfloat16_t, float, kCastB322B16>(b1, y1, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aBgDst + off, b1, m64);
        }
        if ((clen & 1U) != 0U) {
            const uint32_t off = static_cast<uint32_t>(fullPairs) * 64U;
            RegTensor<bfloat16_t> ab, b1;
            RegTensor<float> af, y1;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(ab, aSrc + off);
            Cast<float, bfloat16_t, kCastB162B32>(af, ab, m32);
            Mul(y1, af, bg64, m32);
            Select(y1, y1, zero, m32);
            Cast<bfloat16_t, float, kCastB322B16>(b1, y1, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aBgDst + off, b1, m64);
        }
        const uint16_t startZero = static_cast<uint16_t>((clen + 1U) / 2U);
        if (startZero < static_cast<uint16_t>(16)) {
            RegTensor<bfloat16_t> bz;
            Cast<bfloat16_t, float, kCastB322B16>(bz, zero, m64);
            for (uint16_t rp = startZero; rp < static_cast<uint16_t>(16); ++rp) {
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(aBgDst + static_cast<uint32_t>(rp) * 64U, bz, m64);
            }
        }
    }
}

// V4 Phase A: v_new is already L0C-fused (A_beta @ V + W_neg @ H)! Just cast + scale by decay!
__aicore__ inline void ComputeVnewDirectVF(__ubuf__ float *vNewFp, __ubuf__ float *decay,
                                           __ubuf__ bfloat16_t *vNewDst, __ubuf__ bfloat16_t *vScaledDst, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        const uint16_t cnt = static_cast<uint16_t>(clen);
        #pragma unroll 2
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> v0, v1, dsc, s0, s1;
            LoadAlign(v0, vNewFp + off);
            LoadAlign(v1, vNewFp + off + 64U);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dsc, decay + r);
            Mul(s0, v0, dsc, m64);
            Mul(s1, v1, dsc, m64);
            StoreBf16Row128(vNewDst + off, v0, v1, m64);
            StoreBf16Row128(vScaledDst + off, s0, s1, m64);
        }
        if (cnt < static_cast<uint16_t>(32)) {
            RegTensor<float> z;
            Duplicate(z, 0.0f, m64);
            for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
                const uint32_t off = static_cast<uint32_t>(r) * 128U;
                StoreBf16Row128(vNewDst + off, z, z, m64);
                StoreBf16Row128(vScaledDst + off, z, z, m64);
            }
        }
    }
}

__aicore__ inline void ComputeVnewAndScaledFullVF(__ubuf__ float *uFp, __ubuf__ float *whFp,
                                                  __ubuf__ float *decay, __ubuf__ bfloat16_t *vNewDst,
                                                  __ubuf__ bfloat16_t *vScaledDst, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        const uint16_t cnt = static_cast<uint16_t>(clen);
        #pragma unroll 2
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> u0, u1, w0, w1, v0, v1, dsc, s0, s1;
            LoadAlign(u0, uFp + off);
            LoadAlign(u1, uFp + off + 64U);
            LoadAlign(w0, whFp + off);
            LoadAlign(w1, whFp + off + 64U);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dsc, decay + r);
            Sub(v0, u0, w0, m64);
            Sub(v1, u1, w1, m64);
            Mul(s0, v0, dsc, m64);
            Mul(s1, v1, dsc, m64);
            StoreBf16Row128(vNewDst + off, v0, v1, m64);
            StoreBf16Row128(vScaledDst + off, s0, s1, m64);
        }
        if (cnt < static_cast<uint16_t>(32)) {
            RegTensor<float> z;
            Duplicate(z, 0.0f, m64);
            for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
                const uint32_t off = static_cast<uint32_t>(r) * 128U;
                StoreBf16Row128(vNewDst + off, z, z, m64);
                StoreBf16Row128(vScaledDst + off, z, z, m64);
            }
        }
    }
}

__aicore__ inline void UpdateStateFwdVF(__ubuf__ float *hFp, __ubuf__ bfloat16_t *hBf,
                                        __ubuf__ float *dhFwd, __ubuf__ float *gExpPtr, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> dec;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dec, gExpPtr + (clen - 1U));
        #pragma unroll 2
        for (uint16_t it = 0; it < static_cast<uint16_t>(128); ++it) {
            const uint32_t i = static_cast<uint32_t>(it) * 128U;
            RegTensor<float> h0, h1, d0, d1;
            LoadAlign(h0, hFp + i);
            LoadAlign(h1, hFp + i + 64U);
            LoadAlign(d0, dhFwd + i);
            LoadAlign(d1, dhFwd + i + 64U);
            Mul(h0, h0, dec, m64);
            Mul(h1, h1, dec, m64);
            Add(h0, h0, d0, m64);
            Add(h1, h1, d1, m64);
            StoreAlign(hFp + i, h0, m64);
            StoreAlign(hFp + i + 64U, h1, m64);
            StoreBf16Row128(hBf + i, h0, h1, m64);
        }
    }
}

__aicore__ inline void UpdateStateBwdVF(__ubuf__ float *dhFp, __ubuf__ bfloat16_t *dhBf,
                                        __ubuf__ float *qdo, __ubuf__ float *wdu,
                                        __ubuf__ float *gExpPtr, uint32_t clen, float scale)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> dec, sc;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dec, gExpPtr + (clen - 1U));
        Duplicate(sc, scale, m64);
        #pragma unroll 2
        for (uint16_t it = 0; it < static_cast<uint16_t>(128); ++it) {
            const uint32_t i = static_cast<uint32_t>(it) * 128U;
            RegTensor<float> h0, h1, q0, q1, w0, w1;
            LoadAlign(h0, dhFp + i);
            LoadAlign(h1, dhFp + i + 64U);
            LoadAlign(q0, qdo + i);
            LoadAlign(q1, qdo + i + 64U);
            LoadAlign(w0, wdu + i);
            LoadAlign(w1, wdu + i + 64U);
            Mul(h0, h0, dec, m64);
            Mul(h1, h1, dec, m64);
            Mul(q0, q0, sc, m64);
            Mul(q1, q1, sc, m64);
            Add(h0, h0, q0, m64);
            Add(h1, h1, q1, m64);
            Sub(h0, h0, w0, m64);
            Sub(h1, h1, w1, m64);
            StoreAlign(dhFp + i, h0, m64);
            StoreAlign(dhFp + i + 64U, h1, m64);
            StoreBf16Row128(dhBf + i, h0, h1, m64);
        }
    }
}

// Fused B+C single-pass dH update (after L0C-fused dH_delta = Q^T @ do_g + W_neg^T @ du!):
// Cuts Fixpipe 128 KiB -> 64 KiB and cuts StateBwd vector passes 2 -> 1!
__aicore__ inline void UpdateStateBwdFusedVF(__ubuf__ float *dhFp, __ubuf__ bfloat16_t *dhBf,
                                             __ubuf__ float *dhDelta, __ubuf__ float *gExpPtr, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> dec;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dec, gExpPtr + (clen - 1U));
        #pragma unroll 2
        for (uint16_t it = 0; it < static_cast<uint16_t>(128); ++it) {
            const uint32_t i = static_cast<uint32_t>(it) * 128U;
            RegTensor<float> h0, h1, d0, d1;
            LoadAlign(h0, dhFp + i);
            LoadAlign(h1, dhFp + i + 64U);
            LoadAlign(d0, dhDelta + i);
            LoadAlign(d1, dhDelta + i + 64U);
            Mul(h0, h0, dec, m64);
            Mul(h1, h1, dec, m64);
            Add(h0, h0, d0, m64);
            Add(h1, h1, d1, m64);
            StoreAlign(dhFp + i, h0, m64);
            StoreAlign(dhFp + i + 64U, h1, m64);
            StoreBf16Row128(dhBf + i, h0, h1, m64);
        }
    }
}

// Fused B+C two-stage dH update (kept for compatibility):
// Stage 1 (after R1 QdO): dhFp = decayLast * dhFp + scale * qdo  (keeps dhBf untouched!)
__aicore__ inline void StateBwdAddQdoVF(__ubuf__ float *dhFp, __ubuf__ float *qdo,
                                        __ubuf__ float *gExpPtr, uint32_t clen, float scale)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> dec, sc;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dec, gExpPtr + (clen - 1U));
        Duplicate(sc, scale, m64);
        #pragma unroll 2
        for (uint16_t it = 0; it < static_cast<uint16_t>(128); ++it) {
            const uint32_t i = static_cast<uint32_t>(it) * 128U;
            RegTensor<float> h0, h1, q0, q1;
            LoadAlign(h0, dhFp + i);
            LoadAlign(h1, dhFp + i + 64U);
            LoadAlign(q0, qdo + i);
            LoadAlign(q1, qdo + i + 64U);
            Mul(h0, h0, dec, m64);
            Mul(h1, h1, dec, m64);
            Mul(q0, q0, sc, m64);
            Mul(q1, q1, sc, m64);
            Add(h0, h0, q0, m64);
            Add(h1, h1, q1, m64);
            StoreAlign(dhFp + i, h0, m64);
            StoreAlign(dhFp + i + 64U, h1, m64);
        }
    }
}

// Stage 2 (after R3 Wdu): dhFp -= wdu; dhBf = BF16(dhFp)
__aicore__ inline void StateBwdSubWduVF(__ubuf__ float *dhFp, __ubuf__ bfloat16_t *dhBf, __ubuf__ float *wdu)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        #pragma unroll 2
        for (uint16_t it = 0; it < static_cast<uint16_t>(128); ++it) {
            const uint32_t i = static_cast<uint32_t>(it) * 128U;
            RegTensor<float> h0, h1, w0, w1;
            LoadAlign(h0, dhFp + i);
            LoadAlign(h1, dhFp + i + 64U);
            LoadAlign(w0, wdu + i);
            LoadAlign(w1, wdu + i + 64U);
            Sub(h0, h0, w0, m64);
            Sub(h1, h1, w1, m64);
            StoreAlign(dhFp + i, h0, m64);
            StoreAlign(dhFp + i + 64U, h1, m64);
            StoreBf16Row128(dhBf + i, h0, h1, m64);
        }
    }
}

__aicore__ inline void ScaleRows128FullVF(__ubuf__ bfloat16_t *src, __ubuf__ float *rowScale,
                                          __ubuf__ bfloat16_t *dst, float extraScale, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> ex;
        Duplicate(ex, extraScale, m64);
        const uint16_t cnt = static_cast<uint16_t>(clen);
        #pragma unroll 2
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> f0, f1, sc;
            LoadBf16Row128(src + off, f0, f1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(sc, rowScale + r);
            Mul(sc, sc, ex, m64);
            Mul(f0, f0, sc, m64);
            Mul(f1, f1, sc, m64);
            StoreBf16Row128(dst + off, f0, f1, m64);
        }
        if (cnt < static_cast<uint16_t>(32)) {
            RegTensor<float> z;
            Duplicate(z, 0.0f, m64);
            for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
                StoreBf16Row128(dst + static_cast<uint32_t>(r) * 128U, z, z, m64);
            }
        }
    }
}

// V4: Single-pass K -> (kbg, kb, k_dec) for L0C-fused du = P_local @ dO + K_dec @ dH!
__aicore__ inline void ScaleKbgKbKdecFullVF(__ubuf__ bfloat16_t *kSrc, __ubuf__ float *bg,
                                            __ubuf__ float *beta, __ubuf__ float *decay,
                                            __ubuf__ bfloat16_t *kbgDst, __ubuf__ bfloat16_t *kbDst,
                                            __ubuf__ bfloat16_t *kdecDst, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        const uint16_t cnt = static_cast<uint16_t>(clen);
        #pragma unroll 2
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> k0, k1, bgs, bs, dcs, e0, e1, o0, o1, d0, d1;
            LoadBf16Row128(kSrc + off, k0, k1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bgs, bg + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bs, beta + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dcs, decay + r);
            Mul(e0, k0, bgs, m64);
            Mul(e1, k1, bgs, m64);
            Mul(o0, k0, bs, m64);
            Mul(o1, k1, bs, m64);
            Mul(d0, k0, dcs, m64);
            Mul(d1, k1, dcs, m64);
            StoreBf16Row128(kbgDst + off, e0, e1, m64);
            StoreBf16Row128(kbDst + off, o0, o1, m64);
            StoreBf16Row128(kdecDst + off, d0, d1, m64);
        }
        if (cnt < static_cast<uint16_t>(32)) {
            RegTensor<float> z;
            Duplicate(z, 0.0f, m64);
            for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
                const uint32_t off = static_cast<uint32_t>(r) * 128U;
                StoreBf16Row128(kbgDst + off, z, z, m64);
                StoreBf16Row128(kbDst + off, z, z, m64);
                StoreBf16Row128(kdecDst + off, z, z, m64);
            }
        }
    }
}

__aicore__ inline void ScaleKbgAndKbFullVF(__ubuf__ bfloat16_t *kSrc, __ubuf__ float *bg, __ubuf__ float *beta,
                                           __ubuf__ bfloat16_t *kbgDst, __ubuf__ bfloat16_t *kbDst, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        const uint16_t cnt = static_cast<uint16_t>(clen);
        #pragma unroll 2
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> k0, k1, bgs, bs, e0, e1, o0, o1;
            LoadBf16Row128(kSrc + off, k0, k1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bgs, bg + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bs, beta + r);
            Mul(e0, k0, bgs, m64);
            Mul(e1, k1, bgs, m64);
            Mul(o0, k0, bs, m64);
            Mul(o1, k1, bs, m64);
            StoreBf16Row128(kbgDst + off, e0, e1, m64);
            StoreBf16Row128(kbDst + off, o0, o1, m64);
        }
        if (cnt < static_cast<uint16_t>(32)) {
            RegTensor<float> z;
            Duplicate(z, 0.0f, m64);
            for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
                const uint32_t off = static_cast<uint32_t>(r) * 128U;
                StoreBf16Row128(kbgDst + off, z, z, m64);
                StoreBf16Row128(kbDst + off, z, z, m64);
            }
        }
    }
}

// 2-row 64-lane upper-triangular P_local[i, j] = (i <= j < clen) ? scale * KQ[i, j] * exp(g[j] - g[i]) : 0
__aicore__ inline void ComputePLocalFullVF(__ubuf__ float *kqFp, __ubuf__ float *gScaled,
                                           __ubuf__ bfloat16_t *pDst, float scale, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        uint32_t n32 = 32;
        MaskReg mLo32 = UpdateMask<float>(n32);
        RegTensor<int32_t> lane64, colMod32, sub32, rowOff64, zInt, oneInt;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(lane64, 0);
        Adds(sub32, lane64, -32, m64);
        MaskReg mHi32;
        CompareScalar<int32_t, CMPMODE::GE>(mHi32, lane64, 32, m64);
        Select(colMod32, sub32, lane64, mHi32);
        Duplicate(zInt, 0, m64);
        Duplicate(oneInt, 1, m64);
        Select(rowOff64, oneInt, zInt, mHi32);

        MaskReg mColLtClen;
        CompareScalar<int32_t, CMPMODE::LT>(mColLtClen, colMod32, static_cast<int32_t>(clen), m64);

        RegTensor<float> gj32, gj64, sc, zero;
        Duplicate(zero, 0.0f, m64);
        Duplicate(sc, scale, m64);
        LoadAlign(gj32, gScaled);
        Gather(gj64, gj32, (RegTensor<uint32_t> &)colMod32);

        const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);
        #pragma unroll 2
        for (uint16_t rp = 0; rp < fullPairs; ++rp) {
            const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
            RegTensor<float> kqv, gi0, gi1, gi64, diff, ge, outF;
            LoadAlign(kqv, kqFp + r0 * 32U);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(gi0, gScaled + r0);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(gi1, gScaled + r0 + 1U);
            Select(gi64, gi1, gi0, mHi32);
            Sub(diff, gj64, gi64, m64);

            RegTensor<int32_t> rowIdx;
            Adds(rowIdx, rowOff64, static_cast<int32_t>(r0), m64);
            MaskReg mGeRow, mKeep;
            Compare<int32_t, CMPMODE::GE>(mGeRow, colMod32, rowIdx, m64);
            And(mKeep, mGeRow, mColLtClen, m64);
            Select(diff, diff, zero, mKeep);
            Exp(ge, diff, m64);
            Mul(outF, kqv, ge, m64);
            Mul(outF, outF, sc, m64);
            Select(outF, outF, zero, mKeep);
            RegTensor<bfloat16_t> outB;
            Cast<bfloat16_t, float, kCastB322B16>(outB, outF, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(pDst + r0 * 32U, outB, m64);
        }
        if ((clen & 1U) != 0U) {
            const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
            RegTensor<float> kqv, gi0, diff, ge, outF;
            LoadAlign(kqv, kqFp + r0 * 32U);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(gi0, gScaled + r0);
            Sub(diff, gj64, gi0, mLo32);
            MaskReg mGeRow, mKeep;
            CompareScalar<int32_t, CMPMODE::GE>(mGeRow, colMod32, static_cast<int32_t>(r0), mLo32);
            And(mKeep, mGeRow, mColLtClen, mLo32);
            And(mKeep, mKeep, mLo32, m64);
            Select(diff, diff, zero, mKeep);
            Exp(ge, diff, m64);
            Mul(outF, kqv, ge, m64);
            Mul(outF, outF, sc, m64);
            Select(outF, outF, zero, mKeep);
            RegTensor<bfloat16_t> outB;
            Cast<bfloat16_t, float, kCastB322B16>(outB, outF, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(pDst + r0 * 32U, outB, m64);
        }
        const uint16_t startZero = static_cast<uint16_t>((clen + 1U) / 2U);
        if (startZero < static_cast<uint16_t>(16)) {
            RegTensor<bfloat16_t> bz;
            Cast<bfloat16_t, float, kCastB322B16>(bz, zero, m64);
            for (uint16_t rp = startZero; rp < static_cast<uint16_t>(16); ++rp) {
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(pDst + static_cast<uint32_t>(rp) * 64U, bz, m64);
            }
        }
    }
}

__aicore__ inline void ComputeDuFullVF(__ubuf__ float *dvLocal, __ubuf__ float *kdh,
                                       __ubuf__ float *decay, __ubuf__ bfloat16_t *duDst, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        const uint16_t cnt = static_cast<uint16_t>(clen);
        #pragma unroll 2
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> d0, d1, k0, k1, dsc;
            LoadAlign(d0, dvLocal + off);
            LoadAlign(d1, dvLocal + off + 64U);
            LoadAlign(k0, kdh + off);
            LoadAlign(k1, kdh + off + 64U);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dsc, decay + r);
            Mul(k0, k0, dsc, m64);
            Mul(k1, k1, dsc, m64);
            Add(d0, d0, k0, m64);
            Add(d1, d1, k1, m64);
            StoreBf16Row128(duDst + off, d0, d1, m64);
        }
        if (cnt < static_cast<uint16_t>(32)) {
            RegTensor<float> z;
            Duplicate(z, 0.0f, m64);
            for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
                StoreBf16Row128(duDst + static_cast<uint32_t>(r) * 128U, z, z, m64);
            }
        }
    }
}

// V4: Streaming 16 KiB half-state dot product so StateTerm runs in Work0..Work1 [120..136K]
// 100% in parallel with AIC heavy Round 2!
__aicore__ inline void StateTermStreamHalfVF(__ubuf__ bfloat16_t *hHalfBf, __ubuf__ bfloat16_t *dhHalfBf,
                                             __ubuf__ float *gExpPtr, __ubuf__ float *outStateTerm,
                                             uint32_t clen, bool secondHalf)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> acc0, acc1;
        Duplicate(acc0, 0.0f, m64);
        Duplicate(acc1, 0.0f, m64);
        #pragma unroll 2
        for (uint16_t it = 0; it < static_cast<uint16_t>(64); ++it) {
            const uint32_t i = static_cast<uint32_t>(it) * 128U;
            RegTensor<float> h0, h1, d0, d1, p0, p1;
            LoadBf16Row128(hHalfBf + i, h0, h1, m64);
            LoadBf16Row128(dhHalfBf + i, d0, d1, m64);
            Mul(p0, h0, d0, m64);
            Mul(p1, h1, d1, m64);
            Add(acc0, acc0, p0, m64);
            Add(acc1, acc1, p1, m64);
        }
        Add(acc0, acc0, acc1, m64);
        RegTensor<float> total;
        ReduceSum(total, acc0, m64);
        if (secondHalf) {
            RegTensor<float> prev, glast;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(prev, outStateTerm);
            Add(total, total, prev, lane0);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(glast, gExpPtr + (clen - 1U));
            Mul(total, total, glast, lane0);
        }
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(outStateTerm, total, lane0);
    }
}

__aicore__ inline void StateTermFullVF(__ubuf__ bfloat16_t *hBf, __ubuf__ bfloat16_t *dhBf,
                                       __ubuf__ float *gExpPtr, __ubuf__ float *outStateTerm, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> acc0, acc1;
        Duplicate(acc0, 0.0f, m64);
        Duplicate(acc1, 0.0f, m64);
        #pragma unroll 2
        for (uint16_t it = 0; it < static_cast<uint16_t>(128); ++it) {
            const uint32_t i = static_cast<uint32_t>(it) * 128U;
            RegTensor<float> h0, h1, d0, d1, p0, p1;
            LoadBf16Row128(hBf + i, h0, h1, m64);
            LoadBf16Row128(dhBf + i, d0, d1, m64);
            Mul(p0, h0, d0, m64);
            Mul(p1, h1, d1, m64);
            Add(acc0, acc0, p0, m64);
            Add(acc1, acc1, p1, m64);
        }
        Add(acc0, acc0, acc1, m64);
        RegTensor<float> total, glast;
        ReduceSum(total, acc0, m64);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(glast, gExpPtr + (clen - 1U));
        Mul(total, total, glast, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(outStateTerm, total, lane0);
    }
}

// 2-row 64-lane fused: d_a0 = BF16(tril(dau - daw0, -1)) AND ds = BF16(tril(ds0 * exp(g_i - g_j), 0) * scale)
__aicore__ inline void ComputeDa0AndDsFullVF(__ubuf__ float *dau, __ubuf__ float *daw0, __ubuf__ float *ds0,
                                             __ubuf__ float *gScaled, __ubuf__ bfloat16_t *da0Dst,
                                             __ubuf__ bfloat16_t *dsDst, float scale, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        uint32_t n32 = 32;
        MaskReg mLo32 = UpdateMask<float>(n32);
        RegTensor<int32_t> lane64, colMod32, sub32, rowOff64, zInt, oneInt;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(lane64, 0);
        Adds(sub32, lane64, -32, m64);
        MaskReg mHi32;
        CompareScalar<int32_t, CMPMODE::GE>(mHi32, lane64, 32, m64);
        Select(colMod32, sub32, lane64, mHi32);
        Duplicate(zInt, 0, m64);
        Duplicate(oneInt, 1, m64);
        Select(rowOff64, oneInt, zInt, mHi32);

        RegTensor<float> gj32, gj64, sc, zero;
        Duplicate(zero, 0.0f, m64);
        Duplicate(sc, scale, m64);
        LoadAlign(gj32, gScaled);
        Gather(gj64, gj32, (RegTensor<uint32_t> &)colMod32);

        const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);
        #pragma unroll 2
        for (uint16_t rp = 0; rp < fullPairs; ++rp) {
            const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
            const uint32_t off = r0 * 32U;
            RegTensor<float> dsv, gi0, gi1, gi64, diff, ge, dsF, u, w, da0F;
            LoadAlign(dsv, ds0 + off);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(gi0, gScaled + r0);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(gi1, gScaled + r0 + 1U);
            Select(gi64, gi1, gi0, mHi32);
            Sub(diff, gi64, gj64, m64);

            RegTensor<int32_t> rowIdx;
            Adds(rowIdx, rowOff64, static_cast<int32_t>(r0), m64);
            MaskReg mLeRow, mLtRow;
            Compare<int32_t, CMPMODE::LE>(mLeRow, colMod32, rowIdx, m64);
            Compare<int32_t, CMPMODE::LT>(mLtRow, colMod32, rowIdx, m64);
            Select(diff, diff, zero, mLeRow);
            Exp(ge, diff, m64);
            Mul(dsF, dsv, ge, m64);
            Mul(dsF, dsF, sc, m64);
            Select(dsF, dsF, zero, mLeRow);

            LoadAlign(u, dau + off);
            LoadAlign(w, daw0 + off);
            Sub(da0F, u, w, m64);
            Select(da0F, da0F, zero, mLtRow);

            RegTensor<bfloat16_t> da0B, dsB;
            Cast<bfloat16_t, float, kCastB322B16>(da0B, da0F, m64);
            Cast<bfloat16_t, float, kCastB322B16>(dsB, dsF, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(da0Dst + off, da0B, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dsDst + off, dsB, m64);
        }
        if ((clen & 1U) != 0U) {
            const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
            const uint32_t off = r0 * 32U;
            RegTensor<float> dsv, gi0, diff, ge, dsF, u, w, da0F;
            LoadAlign(dsv, ds0 + off);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(gi0, gScaled + r0);
            Sub(diff, gi0, gj64, mLo32);
            MaskReg mLeRow, mLtRow;
            CompareScalar<int32_t, CMPMODE::LE>(mLeRow, colMod32, static_cast<int32_t>(r0), mLo32);
            And(mLeRow, mLeRow, mLo32, m64);
            CompareScalar<int32_t, CMPMODE::LT>(mLtRow, colMod32, static_cast<int32_t>(r0), mLo32);
            And(mLtRow, mLtRow, mLo32, m64);
            Select(diff, diff, zero, mLeRow);
            Exp(ge, diff, m64);
            Mul(dsF, dsv, ge, m64);
            Mul(dsF, dsF, sc, m64);
            Select(dsF, dsF, zero, mLeRow);

            LoadAlign(u, dau + off);
            LoadAlign(w, daw0 + off);
            Sub(da0F, u, w, m64);
            Select(da0F, da0F, zero, mLtRow);

            RegTensor<bfloat16_t> da0B, dsB;
            Cast<bfloat16_t, float, kCastB322B16>(da0B, da0F, m64);
            Cast<bfloat16_t, float, kCastB322B16>(dsB, dsF, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(da0Dst + off, da0B, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dsDst + off, dsB, m64);
        }
        const uint16_t startZero = static_cast<uint16_t>((clen + 1U) / 2U);
        if (startZero < static_cast<uint16_t>(16)) {
            RegTensor<bfloat16_t> bz;
            Cast<bfloat16_t, float, kCastB322B16>(bz, zero, m64);
            for (uint16_t rp = startZero; rp < static_cast<uint16_t>(16); ++rp) {
                const uint32_t off = static_cast<uint32_t>(rp) * 64U;
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(da0Dst + off, bz, m64);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dsDst + off, bz, m64);
            }
        }
    }
}

// 2-row 64-lane fused: d_a = BF16(tril(-d_a2 * exp(g_i - g_j), -1)) + dg_ada[t] = rowSum[t] - colSum[t]
__aicore__ inline void ComputeDaAndAdaFullVF(__ubuf__ float *da2, __ubuf__ float *a2,
                                             __ubuf__ float *gScaled, __ubuf__ float *beta,
                                             __ubuf__ bfloat16_t *daDst, __ubuf__ float *dgAdaDst, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
        uint32_t n32 = 32;
        MaskReg mLo32 = UpdateMask<float>(n32);
        RegTensor<int32_t> lane64, colMod32, sub32, rowOff64, zInt, oneInt;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(lane64, 0);
        Adds(sub32, lane64, -32, m64);
        MaskReg mHi32;
        CompareScalar<int32_t, CMPMODE::GE>(mHi32, lane64, 32, m64);
        Select(colMod32, sub32, lane64, mHi32);
        Duplicate(zInt, 0, m64);
        Duplicate(oneInt, 1, m64);
        Select(rowOff64, oneInt, zInt, mHi32);

        RegTensor<float> gj32, gj64, zero, colSum64;
        Duplicate(zero, 0.0f, m64);
        Duplicate(colSum64, 0.0f, m64);
        LoadAlign(gj32, gScaled);
        Gather(gj64, gj32, (RegTensor<uint32_t> &)colMod32);

        const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);
        #pragma unroll 2
        for (uint16_t rp = 0; rp < fullPairs; ++rp) {
            const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
            const uint32_t off = r0 * 32U;
            RegTensor<float> d2v, a2v, gi0, gi1, gi64, bi0, bi1, bi64, diff, ge, daF, ada64, adaLo, adaHi, rs0, rs1;
            LoadAlign(d2v, da2 + off);
            LoadAlign(a2v, a2 + off);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(gi0, gScaled + r0);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(gi1, gScaled + r0 + 1U);
            Select(gi64, gi1, gi0, mHi32);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi0, beta + r0);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi1, beta + r0 + 1U);
            Select(bi64, bi1, bi0, mHi32);

            Sub(diff, gi64, gj64, m64);
            RegTensor<int32_t> rowIdx;
            Adds(rowIdx, rowOff64, static_cast<int32_t>(r0), m64);
            MaskReg mLtRow;
            Compare<int32_t, CMPMODE::LT>(mLtRow, colMod32, rowIdx, m64);
            Select(diff, diff, zero, mLtRow);
            Exp(ge, diff, m64);
            Mul(daF, d2v, ge, m64);
            Muls(daF, daF, -1.0f, m64);
            Select(daF, daF, zero, mLtRow);

            RegTensor<bfloat16_t> daB;
            Cast<bfloat16_t, float, kCastB322B16>(daB, daF, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(daDst + off, daB, m64);

            Mul(ada64, daF, a2v, m64);
            Mul(ada64, ada64, bi64, m64);
            Select(ada64, ada64, zero, mLtRow);
            Add(colSum64, colSum64, ada64, m64);
            Select(adaLo, ada64, zero, mLo32);
            Select(adaHi, ada64, zero, mHi32);
            ReduceSum(rs0, adaLo, m64);
            ReduceSum(rs1, adaHi, m64);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgAdaDst + r0, rs0, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgAdaDst + r0 + 1U, rs1, lane0);
        }
        if ((clen & 1U) != 0U) {
            const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
            const uint32_t off = r0 * 32U;
            RegTensor<float> d2v, a2v, gi0, bi0, diff, ge, daF, ada64, rs0;
            LoadAlign(d2v, da2 + off);
            LoadAlign(a2v, a2 + off);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(gi0, gScaled + r0);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi0, beta + r0);
            Sub(diff, gi0, gj64, mLo32);
            MaskReg mLtRow;
            CompareScalar<int32_t, CMPMODE::LT>(mLtRow, colMod32, static_cast<int32_t>(r0), mLo32);
            And(mLtRow, mLtRow, mLo32, m64);
            Select(diff, diff, zero, mLtRow);
            Exp(ge, diff, m64);
            Mul(daF, d2v, ge, m64);
            Muls(daF, daF, -1.0f, m64);
            Select(daF, daF, zero, mLtRow);

            RegTensor<bfloat16_t> daB;
            Cast<bfloat16_t, float, kCastB322B16>(daB, daF, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(daDst + off, daB, m64);

            Mul(ada64, daF, a2v, m64);
            Mul(ada64, ada64, bi0, m64);
            Select(ada64, ada64, zero, mLtRow);
            Add(colSum64, colSum64, ada64, m64);
            ReduceSum(rs0, ada64, m64);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgAdaDst + r0, rs0, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgAdaDst + r0 + 1U, zero, lane0);
        }
        const uint16_t startZero = static_cast<uint16_t>((clen + 1U) / 2U);
        if (startZero < static_cast<uint16_t>(16)) {
            RegTensor<bfloat16_t> bz;
            Cast<bfloat16_t, float, kCastB322B16>(bz, zero, m64);
            for (uint16_t rp = startZero; rp < static_cast<uint16_t>(16); ++rp) {
                const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(daDst + r0 * 32U, bz, m64);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgAdaDst + r0, zero, lane0);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgAdaDst + r0 + 1U, zero, lane0);
            }
        }
        // Fold high-32 lanes of colSum64 into low-32 lanes -> store at dgAdaDst[32..63]
        RegTensor<int32_t> hiIdx;
        Adds(hiIdx, lane64, 32, mLo32);
        RegTensor<float> colHi;
        Gather(colHi, colSum64, (RegTensor<uint32_t> &)hiIdx);
        Add(colSum64, colSum64, colHi, mLo32);
        StoreAlign(dgAdaDst + 32, colSum64, mLo32);
    }
    PipeBarrier<PIPE_V>();
    __VEC_SCOPE__
    {
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        RegTensor<float> rowSumAll, colSum;
        LoadAlign(rowSumAll, dgAdaDst);
        LoadAlign(colSum, dgAdaDst + 32);
        Sub(rowSumAll, rowSumAll, colSum, m32);
        StoreAlign(dgAdaDst, rowSumAll, m32);
    }
}

__aicore__ inline void FinalizeDvAndDbDg0FullVF(__ubuf__ float *dvbFp, __ubuf__ float *dkbg0Fp,
                                                __ubuf__ bfloat16_t *vBf, __ubuf__ bfloat16_t *kBf,
                                                __ubuf__ float *beta, __ubuf__ float *gExp, __ubuf__ float *bg,
                                                __ubuf__ bfloat16_t *dvDst, __ubuf__ float *dbvDst,
                                                __ubuf__ float *dg0Dst, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
        const uint16_t cnt = static_cast<uint16_t>(clen);
        #pragma unroll 2
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> dvb0, dvb1, v0, v1, k0, k1, dk0, dk1;
            RegTensor<float> bi, gei, bgi, dv0, dv1, p0, p1, sv, sk, dbv, dg0;
            LoadAlign(dvb0, dvbFp + off);
            LoadAlign(dvb1, dvbFp + off + 64U);
            LoadBf16Row128(vBf + off, v0, v1, m64);
            LoadBf16Row128(kBf + off, k0, k1, m64);
            LoadAlign(dk0, dkbg0Fp + off);
            LoadAlign(dk1, dkbg0Fp + off + 64U);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi, beta + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(gei, gExp + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bgi, bg + r);

            Mul(dv0, dvb0, bi, m64);
            Mul(dv1, dvb1, bi, m64);
            StoreBf16Row128(dvDst + off, dv0, dv1, m64);

            Mul(p0, dvb0, v0, m64);
            Mul(p1, dvb1, v1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(sv, p0, m64);

            Mul(p0, dk0, k0, m64);
            Mul(p1, dk1, k1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(sk, p0, m64);

            Mul(dbv, sk, gei, lane0);
            Sub(dbv, sv, dbv, lane0);
            Mul(dg0, sk, bgi, lane0);
            Muls(dg0, dg0, -1.0f, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbvDst + r, dbv, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dg0Dst + r, dg0, lane0);
        }
        if (cnt < static_cast<uint16_t>(32)) {
            RegTensor<float> z;
            Duplicate(z, 0.0f, m64);
            for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
                StoreBf16Row128(dvDst + static_cast<uint32_t>(r) * 128U, z, z, m64);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbvDst + r, z, lane0);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dg0Dst + r, z, lane0);
            }
        }
    }
}

// Shared helper: 5-step Hillis-Steele reverse cumsum on dgFinalDst[0..31] + dgAdaIn + tailAdd
__aicore__ inline void ReverseCumsumDg32VF(__ubuf__ float *dgFinalDst, __ubuf__ float *dgAdaIn, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        uint32_t nValid = clen;
        MaskReg mValid = UpdateMask<float>(nValid);
        RegTensor<float> dg, ada, zero, tailBrc, v, shifted;
        Duplicate(zero, 0.0f, m64);
        LoadAlign(dg, dgFinalDst);
        LoadAlign(ada, dgAdaIn);
        Add(dg, dg, ada, m32);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(tailBrc, dgFinalDst + 32);

        RegTensor<int32_t> laneIdx, idxS;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(laneIdx, 0);
        MaskReg mLast;
        CompareScalar<int32_t, CMPMODE::EQ>(mLast, laneIdx, static_cast<int32_t>(clen - 1U), m32);
        RegTensor<float> dgWithTail;
        Add(dgWithTail, dg, tailBrc, m32);
        Select(dg, dgWithTail, dg, mLast);
        Select(v, dg, zero, mValid);

        Adds(idxS, laneIdx, 1, m32);  Gather(shifted, v, (RegTensor<uint32_t> &)idxS); Add(v, v, shifted, m32); Select(v, v, zero, mValid);
        Adds(idxS, laneIdx, 2, m32);  Gather(shifted, v, (RegTensor<uint32_t> &)idxS); Add(v, v, shifted, m32); Select(v, v, zero, mValid);
        Adds(idxS, laneIdx, 4, m32);  Gather(shifted, v, (RegTensor<uint32_t> &)idxS); Add(v, v, shifted, m32); Select(v, v, zero, mValid);
        Adds(idxS, laneIdx, 8, m32);  Gather(shifted, v, (RegTensor<uint32_t> &)idxS); Add(v, v, shifted, m32); Select(v, v, zero, mValid);
        Adds(idxS, laneIdx, 16, m32); Gather(shifted, v, (RegTensor<uint32_t> &)idxS); Add(v, v, shifted, m32); Select(v, v, zero, mValid);
        StoreAlign(dgFinalDst, v, m32);
    }
}

// Split-Phase Finalize (G > 2): accumulates into dqAcc / dkAcc
__aicore__ inline void FinalizeGradAccAndDgFullVF(
    __ubuf__ float *dkbg0Fp, __ubuf__ float *dkbFp, __ubuf__ float *dkbtFp,
    __ubuf__ float *dqHvFp, __ubuf__ float *dkBaseFp, __ubuf__ float *dkIntraFp,
    __ubuf__ bfloat16_t *qBf, __ubuf__ bfloat16_t *kBf,
    __ubuf__ float *beta, __ubuf__ float *bg, __ubuf__ float *betaRaw,
    __ubuf__ float *dbvIn, __ubuf__ float *dg0In, __ubuf__ float *dgAdaIn, __ubuf__ float *stateTermIn,
    __ubuf__ float *dqAcc, __ubuf__ float *dkAcc,
    __ubuf__ float *dbetaDst, __ubuf__ float *dgFinalDst,
    uint32_t clen, bool useBetaSigmoid)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> zero, one, bdotAcc;
        Duplicate(zero, 0.0f, m64);
        Duplicate(one, 1.0f, lane0);
        Duplicate(bdotAcc, 0.0f, lane0);

        const uint16_t cnt = static_cast<uint16_t>(clen);
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> q0, q1, k0, k1, bi, bgi;
            LoadBf16Row128(qBf + off, q0, q1, m64);
            LoadBf16Row128(kBf + off, k0, k1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi, beta + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bgi, bg + r);

            RegTensor<float> dq0, dq1, aq0, aq1, p0, p1, dqDot;
            LoadAlign(dq0, dqHvFp + off);
            LoadAlign(dq1, dqHvFp + off + 64U);
            LoadAlign(aq0, dqAcc + off);
            LoadAlign(aq1, dqAcc + off + 64U);
            Add(aq0, aq0, dq0, m64);
            Add(aq1, aq1, dq1, m64);
            StoreAlign(dqAcc + off, aq0, m64);
            StoreAlign(dqAcc + off + 64U, aq1, m64);
            Mul(p0, dq0, q0, m64);
            Mul(p1, dq1, q1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(dqDot, p0, m64);

            RegTensor<float> t0_0, t0_1, t1_0, t1_1, t2_0, t2_1, dkbDot;
            LoadAlign(t0_0, dkbg0Fp + off);
            LoadAlign(t0_1, dkbg0Fp + off + 64U);
            LoadAlign(t1_0, dkbFp + off);
            LoadAlign(t1_1, dkbFp + off + 64U);
            LoadAlign(t2_0, dkbtFp + off);
            LoadAlign(t2_1, dkbtFp + off + 64U);
            Mul(p0, t1_0, k0, m64);
            Mul(p1, t1_1, k1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(dkbDot, p0, m64);

            Mul(t0_0, t0_0, bgi, m64);
            Mul(t0_1, t0_1, bgi, m64);
            Mul(t1_0, t1_0, bi, m64);
            Mul(t1_1, t1_1, bi, m64);
            Sub(t1_0, t1_0, t0_0, m64);
            Sub(t1_1, t1_1, t0_1, m64);
            Add(t1_0, t1_0, t2_0, m64);
            Add(t1_1, t1_1, t2_1, m64);

            RegTensor<float> b0, b1, i0, i1, baseDot, intraDot;
            LoadAlign(b0, dkBaseFp + off);
            LoadAlign(b1, dkBaseFp + off + 64U);
            LoadAlign(i0, dkIntraFp + off);
            LoadAlign(i1, dkIntraFp + off + 64U);
            Mul(p0, b0, k0, m64);
            Mul(p1, b1, k1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(baseDot, p0, m64);
            Mul(p0, i0, k0, m64);
            Mul(p1, i1, k1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(intraDot, p0, m64);

            Add(b0, b0, i0, m64);
            Add(b1, b1, i1, m64);
            Add(b0, b0, t1_0, m64);
            Add(b1, b1, t1_1, m64);
            RegTensor<float> ak0, ak1;
            LoadAlign(ak0, dkAcc + off);
            LoadAlign(ak1, dkAcc + off + 64U);
            Add(ak0, ak0, b0, m64);
            Add(ak1, ak1, b1, m64);
            StoreAlign(dkAcc + off, ak0, m64);
            StoreAlign(dkAcc + off + 64U, ak1, m64);

            RegTensor<float> dbv, dbp;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dbv, dbvIn + r);
            Add(dbp, dbv, dkbDot, lane0);
            if (useBetaSigmoid) {
                RegTensor<float> br, nb, eb, sig, oms;
                LoadAlign<float, LoadDist::DIST_BRC_B32>(br, betaRaw + r);
                Muls(nb, br, -1.0f, lane0);
                Exp(eb, nb, lane0);
                Add(eb, one, eb, lane0);
                Div(sig, one, eb, lane0);
                Sub(oms, one, sig, lane0);
                Mul(dbp, dbp, sig, lane0);
                Mul(dbp, dbp, oms, lane0);
            }
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst + r, dbp, lane0);

            RegTensor<float> dg0, dgp;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dg0, dg0In + r);
            Sub(dgp, dqDot, baseDot, lane0);
            Sub(dgp, dgp, intraDot, lane0);
            Add(dgp, dgp, dg0, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinalDst + r, dgp, lane0);
            Add(bdotAcc, bdotAcc, baseDot, lane0);
        }
        if (cnt < static_cast<uint16_t>(32)) {
            for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst + r, zero, lane0);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinalDst + r, zero, lane0);
            }
        }
        RegTensor<float> st, tailAdd;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(st, stateTermIn);
        Add(tailAdd, st, bdotAcc, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinalDst + 32, tailAdd, lane0);
    }
    PipeBarrier<PIPE_V>();
    ReverseCumsumDg32VF(dgFinalDst, dgAdaIn, clen);
}

// Fused B+C Finalize (G <= 2): ZERO dqAcc/dkAcc buffers! Writes dk_hv IN-PLACE into dkBaseFp!
__aicore__ inline void FinalizeFusedGradAndDgVF(
    __ubuf__ float *dkbg0Fp, __ubuf__ float *dkbFp, __ubuf__ float *dkbtFp,
    __ubuf__ float *dqHvFp, __ubuf__ float *dkBaseFp, __ubuf__ float *dkIntraFp,
    __ubuf__ bfloat16_t *qBf, __ubuf__ bfloat16_t *kBf,
    __ubuf__ float *beta, __ubuf__ float *bg, __ubuf__ float *betaRaw,
    __ubuf__ float *dbvIn, __ubuf__ float *dg0In, __ubuf__ float *dgAdaIn, __ubuf__ float *stateTermIn,
    __ubuf__ float *dbetaDst, __ubuf__ float *dgFinalDst,
    uint32_t clen, bool useBetaSigmoid)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> zero, one, bdotAcc;
        Duplicate(zero, 0.0f, m64);
        Duplicate(one, 1.0f, lane0);
        Duplicate(bdotAcc, 0.0f, lane0);

        const uint16_t cnt = static_cast<uint16_t>(clen);
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> q0, q1, k0, k1, bi, bgi;
            LoadBf16Row128(qBf + off, q0, q1, m64);
            LoadBf16Row128(kBf + off, k0, k1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi, beta + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bgi, bg + r);

            RegTensor<float> dq0, dq1, p0, p1, dqDot;
            LoadAlign(dq0, dqHvFp + off);
            LoadAlign(dq1, dqHvFp + off + 64U);
            Mul(p0, dq0, q0, m64);
            Mul(p1, dq1, q1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(dqDot, p0, m64);

            RegTensor<float> t0_0, t0_1, t1_0, t1_1, t2_0, t2_1, dkbDot;
            LoadAlign(t0_0, dkbg0Fp + off);
            LoadAlign(t0_1, dkbg0Fp + off + 64U);
            LoadAlign(t1_0, dkbFp + off);
            LoadAlign(t1_1, dkbFp + off + 64U);
            LoadAlign(t2_0, dkbtFp + off);
            LoadAlign(t2_1, dkbtFp + off + 64U);
            Mul(p0, t1_0, k0, m64);
            Mul(p1, t1_1, k1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(dkbDot, p0, m64);

            Mul(t0_0, t0_0, bgi, m64);
            Mul(t0_1, t0_1, bgi, m64);
            Mul(t1_0, t1_0, bi, m64);
            Mul(t1_1, t1_1, bi, m64);
            Sub(t1_0, t1_0, t0_0, m64);
            Sub(t1_1, t1_1, t0_1, m64);
            Add(t1_0, t1_0, t2_0, m64);
            Add(t1_1, t1_1, t2_1, m64);

            RegTensor<float> b0, b1, i0, i1, baseDot, intraDot;
            LoadAlign(b0, dkBaseFp + off);
            LoadAlign(b1, dkBaseFp + off + 64U);
            LoadAlign(i0, dkIntraFp + off);
            LoadAlign(i1, dkIntraFp + off + 64U);
            Mul(p0, b0, k0, m64);
            Mul(p1, b1, k1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(baseDot, p0, m64);
            Mul(p0, i0, k0, m64);
            Mul(p1, i1, k1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(intraDot, p0, m64);

            Add(b0, b0, i0, m64);
            Add(b1, b1, i1, m64);
            Add(b0, b0, t1_0, m64);
            Add(b1, b1, t1_1, m64);
            StoreAlign(dkBaseFp + off, b0, m64);
            StoreAlign(dkBaseFp + off + 64U, b1, m64);

            RegTensor<float> dbv, dbp;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dbv, dbvIn + r);
            Add(dbp, dbv, dkbDot, lane0);
            if (useBetaSigmoid) {
                RegTensor<float> br, nb, eb, sig, oms;
                LoadAlign<float, LoadDist::DIST_BRC_B32>(br, betaRaw + r);
                Muls(nb, br, -1.0f, lane0);
                Exp(eb, nb, lane0);
                Add(eb, one, eb, lane0);
                Div(sig, one, eb, lane0);
                Sub(oms, one, sig, lane0);
                Mul(dbp, dbp, sig, lane0);
                Mul(dbp, dbp, oms, lane0);
            }
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst + r, dbp, lane0);

            RegTensor<float> dg0, dgp;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dg0, dg0In + r);
            Sub(dgp, dqDot, baseDot, lane0);
            Sub(dgp, dgp, intraDot, lane0);
            Add(dgp, dgp, dg0, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinalDst + r, dgp, lane0);
            Add(bdotAcc, bdotAcc, baseDot, lane0);
        }
        if (cnt < static_cast<uint16_t>(32)) {
            for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst + r, zero, lane0);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinalDst + r, zero, lane0);
            }
        }
        RegTensor<float> st, tailAdd;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(st, stateTermIn);
        Add(tailAdd, st, bdotAcc, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinalDst + 32, tailAdd, lane0);
    }
    PipeBarrier<PIPE_V>();
    ReverseCumsumDg32VF(dgFinalDst, dgAdaIn, clen);
}

// V5: BF16-input FinalizeDvAndDbDg0 (half Fixpipe traffic + half UB!)
__aicore__ inline void FinalizeDvAndDbDg0Bf16VF(__ubuf__ bfloat16_t *dvbBf, __ubuf__ bfloat16_t *dkbg0Bf,
                                                __ubuf__ bfloat16_t *vBf, __ubuf__ bfloat16_t *kBf,
                                                __ubuf__ float *beta, __ubuf__ float *gExp, __ubuf__ float *bg,
                                                __ubuf__ bfloat16_t *dvDst, __ubuf__ float *dbvDst,
                                                __ubuf__ float *dg0Dst, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
        const uint16_t cnt = static_cast<uint16_t>(clen);
        #pragma unroll 2
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> dvb0, dvb1, v0, v1, k0, k1, dk0, dk1;
            RegTensor<float> bi, gei, bgi, dv0, dv1, p0, p1, sv, sk, dbv, dg0;
            LoadBf16Row128(dvbBf + off, dvb0, dvb1, m64);
            LoadBf16Row128(vBf + off, v0, v1, m64);
            LoadBf16Row128(kBf + off, k0, k1, m64);
            LoadBf16Row128(dkbg0Bf + off, dk0, dk1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi, beta + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(gei, gExp + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bgi, bg + r);

            Mul(dv0, dvb0, bi, m64);
            Mul(dv1, dvb1, bi, m64);
            StoreBf16Row128(dvDst + off, dv0, dv1, m64);

            Mul(p0, dvb0, v0, m64);
            Mul(p1, dvb1, v1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(sv, p0, m64);

            Mul(p0, dk0, k0, m64);
            Mul(p1, dk1, k1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(sk, p0, m64);

            Mul(dbv, sk, gei, lane0);
            Sub(dbv, sv, dbv, lane0);
            Mul(dg0, sk, bgi, lane0);
            Muls(dg0, dg0, -1.0f, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbvDst + r, dbv, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dg0Dst + r, dg0, lane0);
        }
        if (cnt < static_cast<uint16_t>(32)) {
            RegTensor<float> z;
            Duplicate(z, 0.0f, m64);
            for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
                StoreBf16Row128(dvDst + static_cast<uint32_t>(r) * 128U, z, z, m64);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbvDst + r, z, lane0);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dg0Dst + r, z, lane0);
            }
        }
    }
}

// V5: Stage 3A (100% hidden behind AIC R3 dkb/dkb_t!):
// Accumulates dq_hv, dk_base + dk_intra into dqAcc/dkAcc AND finishes entire d_g (including reverse cumsum)!
__aicore__ inline void PreAccumulateDqDkAndDgBf16VF(
    __ubuf__ bfloat16_t *dqHvBf, __ubuf__ bfloat16_t *dkBaseBf, __ubuf__ bfloat16_t *dkIntraBf,
    __ubuf__ bfloat16_t *qBf, __ubuf__ bfloat16_t *kBf,
    __ubuf__ float *dg0In, __ubuf__ float *dgAdaIn, __ubuf__ float *stateTermIn,
    __ubuf__ float *dqAcc, __ubuf__ float *dkAcc, __ubuf__ float *dgFinalDst,
    uint32_t clen, bool firstHead)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> zero, bdotAcc;
        Duplicate(zero, 0.0f, m64);
        Duplicate(bdotAcc, 0.0f, lane0);

        const uint16_t cnt = static_cast<uint16_t>(clen);
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> q0, q1, k0, k1, dq0, dq1, b0, b1, i0, i1, p0, p1, dqDot, baseDot, intraDot;
            LoadBf16Row128(qBf + off, q0, q1, m64);
            LoadBf16Row128(kBf + off, k0, k1, m64);
            LoadBf16Row128(dqHvBf + off, dq0, dq1, m64);
            LoadBf16Row128(dkBaseBf + off, b0, b1, m64);
            LoadBf16Row128(dkIntraBf + off, i0, i1, m64);

            Mul(p0, dq0, q0, m64);
            Mul(p1, dq1, q1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(dqDot, p0, m64);

            Mul(p0, b0, k0, m64);
            Mul(p1, b1, k1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(baseDot, p0, m64);

            Mul(p0, i0, k0, m64);
            Mul(p1, i1, k1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(intraDot, p0, m64);

            Add(b0, b0, i0, m64);
            Add(b1, b1, i1, m64);
            if (!firstHead) {
                RegTensor<float> aq0, aq1, ak0, ak1;
                LoadAlign(aq0, dqAcc + off);
                LoadAlign(aq1, dqAcc + off + 64U);
                LoadAlign(ak0, dkAcc + off);
                LoadAlign(ak1, dkAcc + off + 64U);
                Add(dq0, dq0, aq0, m64);
                Add(dq1, dq1, aq1, m64);
                Add(b0, b0, ak0, m64);
                Add(b1, b1, ak1, m64);
            }
            StoreAlign(dqAcc + off, dq0, m64);
            StoreAlign(dqAcc + off + 64U, dq1, m64);
            StoreAlign(dkAcc + off, b0, m64);
            StoreAlign(dkAcc + off + 64U, b1, m64);

            RegTensor<float> dg0, dgp;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dg0, dg0In + r);
            Sub(dgp, dqDot, baseDot, lane0);
            Sub(dgp, dgp, intraDot, lane0);
            Add(dgp, dgp, dg0, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinalDst + r, dgp, lane0);
            Add(bdotAcc, bdotAcc, baseDot, lane0);
        }
        if (cnt < static_cast<uint16_t>(32)) {
            for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinalDst + r, zero, lane0);
            }
        }
        RegTensor<float> st, tailAdd;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(st, stateTermIn);
        Add(tailAdd, st, bdotAcc, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinalDst + 32, tailAdd, lane0);
    }
    PipeBarrier<PIPE_V>();
    ReverseCumsumDg32VF(dgFinalDst, dgAdaIn, clen);
}

// V5: Stage 3B (ultra-light after C2V_3!): accumulates dkb/dkbg0/dkb_t into dkAcc + computes d_beta!
__aicore__ inline void PostAccumulateDkbAndDbetaBf16VF(
    __ubuf__ bfloat16_t *dkbg0Bf, __ubuf__ bfloat16_t *dkbBf, __ubuf__ bfloat16_t *dkbtBf,
    __ubuf__ bfloat16_t *kBf, __ubuf__ float *beta, __ubuf__ float *bg, __ubuf__ float *betaRaw,
    __ubuf__ float *dbvIn, __ubuf__ float *dkAcc, __ubuf__ float *dbetaDst,
    uint32_t clen, bool useBetaSigmoid)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> zero, one;
        Duplicate(zero, 0.0f, m64);
        Duplicate(one, 1.0f, lane0);

        const uint16_t cnt = static_cast<uint16_t>(clen);
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> k0, k1, bi, bgi, t0_0, t0_1, t1_0, t1_1, t2_0, t2_1, ak0, ak1, p0, p1, dkbDot;
            LoadBf16Row128(kBf + off, k0, k1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi, beta + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bgi, bg + r);
            LoadBf16Row128(dkbg0Bf + off, t0_0, t0_1, m64);
            LoadBf16Row128(dkbBf + off, t1_0, t1_1, m64);
            LoadBf16Row128(dkbtBf + off, t2_0, t2_1, m64);

            Mul(p0, t1_0, k0, m64);
            Mul(p1, t1_1, k1, m64);
            Add(p0, p0, p1, m64);
            ReduceSum(dkbDot, p0, m64);

            Mul(t0_0, t0_0, bgi, m64);
            Mul(t0_1, t0_1, bgi, m64);
            Mul(t1_0, t1_0, bi, m64);
            Mul(t1_1, t1_1, bi, m64);
            Sub(t1_0, t1_0, t0_0, m64);
            Sub(t1_1, t1_1, t0_1, m64);
            Add(t1_0, t1_0, t2_0, m64);
            Add(t1_1, t1_1, t2_1, m64);

            LoadAlign(ak0, dkAcc + off);
            LoadAlign(ak1, dkAcc + off + 64U);
            Add(ak0, ak0, t1_0, m64);
            Add(ak1, ak1, t1_1, m64);
            StoreAlign(dkAcc + off, ak0, m64);
            StoreAlign(dkAcc + off + 64U, ak1, m64);

            RegTensor<float> dbv, dbp;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dbv, dbvIn + r);
            Add(dbp, dbv, dkbDot, lane0);
            if (useBetaSigmoid) {
                RegTensor<float> br, nb, eb, sig, oms;
                LoadAlign<float, LoadDist::DIST_BRC_B32>(br, betaRaw + r);
                Muls(nb, br, -1.0f, lane0);
                Exp(eb, nb, lane0);
                Add(eb, one, eb, lane0);
                Div(sig, one, eb, lane0);
                Sub(oms, one, sig, lane0);
                Mul(dbp, dbp, sig, lane0);
                Mul(dbp, dbp, oms, lane0);
            }
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst + r, dbp, lane0);
        }
        if (cnt < static_cast<uint16_t>(32)) {
            for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst + r, zero, lane0);
            }
        }
    }
}

__aicore__ inline void FinalizeL2NormAndCastFullVF(__ubuf__ float *dxAcc, __ubuf__ bfloat16_t *xBf,
                                                   __ubuf__ float *rstd, __ubuf__ bfloat16_t *dxOutBf,
                                                   uint32_t clen, bool useL2Norm)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<uint32_t> zeroIdx;
        Duplicate(zeroIdx, 0U, m64);
        const uint16_t cnt = static_cast<uint16_t>(clen);
        if (useL2Norm) {
            #pragma unroll 2
            for (uint16_t r = 0; r < cnt; ++r) {
                const uint32_t off = static_cast<uint32_t>(r) * 128U;
                RegTensor<float> dx0, dx1, x0, x1, p0, p1, dot, dotBrc, rs;
                LoadAlign(dx0, dxAcc + off);
                LoadAlign(dx1, dxAcc + off + 64U);
                LoadBf16Row128(xBf + off, x0, x1, m64);
                Mul(p0, dx0, x0, m64);
                Mul(p1, dx1, x1, m64);
                Add(p0, p0, p1, m64);
                ReduceSum(dot, p0, m64);
                Gather(dotBrc, dot, zeroIdx);
                Mul(p0, x0, dotBrc, m64);
                Mul(p1, x1, dotBrc, m64);
                Sub(dx0, dx0, p0, m64);
                Sub(dx1, dx1, p1, m64);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(rs, rstd + r);
                Mul(dx0, dx0, rs, m64);
                Mul(dx1, dx1, rs, m64);
                StoreBf16Row128(dxOutBf + off, dx0, dx1, m64);
            }
        } else {
            #pragma unroll 2
            for (uint16_t r = 0; r < cnt; ++r) {
                const uint32_t off = static_cast<uint32_t>(r) * 128U;
                RegTensor<float> dx0, dx1;
                LoadAlign(dx0, dxAcc + off);
                LoadAlign(dx1, dxAcc + off + 64U);
                StoreBf16Row128(dxOutBf + off, dx0, dx1, m64);
            }
        }
        if (cnt < static_cast<uint16_t>(32)) {
            RegTensor<float> z;
            Duplicate(z, 0.0f, m64);
            for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
                StoreBf16Row128(dxOutBf + static_cast<uint32_t>(r) * 128U, z, z, m64);
            }
        }
    }
}

// =========================================================================
// V8 High-Throughput __simd_vf__ Primitives:
//   - LoadEvenOddVf / StoreNdFromEvenOddVf (1x 256B load/store per 128-bf16 row!)
//   - StoreNzEvenOddVf (1-instruction bank-conflict-free padded NZ store for direct UB->L1!)
//   - 100% Generalized Stage 3B/3C Fusion for ALL G in [1, 16] (ZERO G-specific branches!)
// =========================================================================

__simd_callee__ inline void LoadEvenOddVf(__ubuf__ bfloat16_t *src, RegTensor<float> &even, RegTensor<float> &odd,
                                          MaskReg &m16)
{
    RegTensor<bfloat16_t> raw;
    LoadAlign(raw, src);
    Cast<float, bfloat16_t, kCastB162B32>(even, raw, m16);
    Cast<float, bfloat16_t, kCastB162B32Hi>(odd, raw, m16);
}

__simd_callee__ inline void StoreNdFromEvenOddVf(__ubuf__ bfloat16_t *nd, RegTensor<float> &even,
                                                 RegTensor<float> &odd, MaskReg &m16, MaskReg &m128)
{
    RegTensor<bfloat16_t> lo, hi;
    Cast<bfloat16_t, float, kCastB322B16>(lo, even, m16);
    Cast<bfloat16_t, float, kCastB322B16Hi>(hi, odd, m16);
    Or((RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)hi, m16);
    StoreAlign<bfloat16_t, StoreDist::DIST_NORM_B16>(nd, lo, m128);
}

__simd_callee__ inline void StoreNzEvenOddVf(__ubuf__ bfloat16_t *nz, uint32_t row, RegTensor<float> &even,
                                             RegTensor<float> &odd, MaskReg &m16, MaskReg &m128)
{
    RegTensor<bfloat16_t> lo, hi;
    Cast<bfloat16_t, float, kCastB322B16>(lo, even, m16);
    Cast<bfloat16_t, float, kCastB322B16Hi>(hi, odd, m16);
    Or((RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)hi, m16);
    StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(nz + row * 16U, lo, kNz32BlkStride, m128);
}

// V8 Phase A & B: Scale ND [32, 128] -> Padded NZ [32, 128] (8,448 B) for direct UB->L1!
__simd_vf__ inline void ScaleRows128ToPaddedNzV8VF(__ubuf__ bfloat16_t *src, __ubuf__ float *rowScale,
                                                   __ubuf__ bfloat16_t *nzDst, float extraScale, uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<float> ex;
    Duplicate(ex, extraScale, m64);
    const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);
    for (uint16_t rp = 0; rp < fullPairs; ++rp) {
        const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
        RegTensor<float> e0, o0, e1, o1, s0, s1;
        LoadEvenOddVf(src + r0 * 128U, e0, o0, m16);
        LoadEvenOddVf(src + (r0 + 1U) * 128U, e1, o1, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(s0, rowScale + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(s1, rowScale + r0 + 1U);
        Mul(s0, s0, ex, m64); Mul(s1, s1, ex, m64);
        Mul(e0, e0, s0, m64); Mul(o0, o0, s0, m64);
        Mul(e1, e1, s1, m64); Mul(o1, o1, s1, m64);
        StoreNzEvenOddVf(nzDst, r0, e0, o0, m16, m128);
        StoreNzEvenOddVf(nzDst, r0 + 1U, e1, o1, m16, m128);
    }
    if ((clen & 1U) != 0U) {
        const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
        RegTensor<float> e0, o0, s0;
        LoadEvenOddVf(src + r0 * 128U, e0, o0, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(s0, rowScale + r0);
        Mul(s0, s0, ex, m64);
        Mul(e0, e0, s0, m64); Mul(o0, o0, s0, m64);
        StoreNzEvenOddVf(nzDst, r0, e0, o0, m16, m128);
    }
    if (clen < 32U) {
        RegTensor<float> z;
        Duplicate(z, 0.0f, m64);
        for (uint16_t r = static_cast<uint16_t>(clen); r < static_cast<uint16_t>(32); ++r) {
            StoreNzEvenOddVf(nzDst, r, z, z, m16, m128);
        }
    }
}

// V14 Phase C Stage 2B: 2-row interleaved LoadEvenOdd + ReduceSum latency hiding!
__simd_vf__ inline void FinalizeDvAndDbDg0Bf16V8VF(__ubuf__ bfloat16_t *dvbBf, __ubuf__ bfloat16_t *dkbg0Bf,
                                                   __ubuf__ bfloat16_t *vBf, __ubuf__ bfloat16_t *kBf,
                                                   __ubuf__ float *beta, __ubuf__ float *gExp, __ubuf__ float *bg,
                                                   __ubuf__ bfloat16_t *dvDst, __ubuf__ float *dbvDst,
                                                   __ubuf__ float *dg0Dst, uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);
    for (uint16_t rp = 0; rp < fullPairs; ++rp) {
        const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
        const uint32_t off0 = r0 * 128U;
        const uint32_t off1 = off0 + 128U;
        RegTensor<float> dvbE0, dvbO0, vE0, vO0, dvbE1, dvbO1, vE1, vO1;
        RegTensor<float> bi0, bi1, dvE0, dvO0, dvE1, dvO1, pE0, pO0, pE1, pO1, sv0, sv1;
        LoadEvenOddVf(dvbBf + off0, dvbE0, dvbO0, m16);
        LoadEvenOddVf(dvbBf + off1, dvbE1, dvbO1, m16);
        LoadEvenOddVf(vBf + off0, vE0, vO0, m16);
        LoadEvenOddVf(vBf + off1, vE1, vO1, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bi0, beta + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bi1, beta + r0 + 1U);
        Mul(dvE0, dvbE0, bi0, m64); Mul(dvO0, dvbO0, bi0, m64);
        Mul(dvE1, dvbE1, bi1, m64); Mul(dvO1, dvbO1, bi1, m64);
        Mul(pE0, dvbE0, vE0, m64);  Mul(pO0, dvbO0, vO0, m64);
        Mul(pE1, dvbE1, vE1, m64);  Mul(pO1, dvbO1, vO1, m64);
        Add(pE0, pE0, pO0, m64);
        Add(pE1, pE1, pO1, m64);
        ReduceSum(sv0, pE0, m64);
        ReduceSum(sv1, pE1, m64);
        StoreNdFromEvenOddVf(dvDst + off0, dvE0, dvO0, m16, m128);
        StoreNdFromEvenOddVf(dvDst + off1, dvE1, dvO1, m16, m128);

        RegTensor<float> kE0, kO0, dkE0, dkO0, kE1, kO1, dkE1, dkO1;
        RegTensor<float> ge0, ge1, bg0, bg1, sk0, sk1, dbv0, dbv1, dg0_0, dg0_1;
        LoadEvenOddVf(kBf + off0, kE0, kO0, m16);
        LoadEvenOddVf(kBf + off1, kE1, kO1, m16);
        LoadEvenOddVf(dkbg0Bf + off0, dkE0, dkO0, m16);
        LoadEvenOddVf(dkbg0Bf + off1, dkE1, dkO1, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(ge0, gExp + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(ge1, gExp + r0 + 1U);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bg0, bg + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bg1, bg + r0 + 1U);
        Mul(kE0, dkE0, kE0, m64); Mul(kO0, dkO0, kO0, m64);
        Mul(kE1, dkE1, kE1, m64); Mul(kO1, dkO1, kO1, m64);
        Add(kE0, kE0, kO0, m64);
        Add(kE1, kE1, kO1, m64);
        ReduceSum(sk0, kE0, m64);
        ReduceSum(sk1, kE1, m64);
        Mul(dbv0, sk0, ge0, lane0); Mul(dbv1, sk1, ge1, lane0);
        Sub(dbv0, sv0, dbv0, lane0); Sub(dbv1, sv1, dbv1, lane0);
        Mul(dg0_0, sk0, bg0, lane0); Mul(dg0_1, sk1, bg1, lane0);
        Muls(dg0_0, dg0_0, -1.0f, lane0); Muls(dg0_1, dg0_1, -1.0f, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbvDst + r0, dbv0, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbvDst + r0 + 1U, dbv1, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dg0Dst + r0, dg0_0, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dg0Dst + r0 + 1U, dg0_1, lane0);
    }
    if ((clen & 1U) != 0U) {
        const uint32_t r = static_cast<uint32_t>(fullPairs) * 2U;
        const uint32_t off = r * 128U;
        RegTensor<float> dvbE, dvbO, vE, vO, kE, kO, dkE, dkO;
        RegTensor<float> bi, gei, bgi, dvE, dvO, pE, pO, qE, qO, sv, sk, dbv, dg0;
        LoadEvenOddVf(dvbBf + off, dvbE, dvbO, m16);
        LoadEvenOddVf(vBf + off, vE, vO, m16);
        LoadEvenOddVf(kBf + off, kE, kO, m16);
        LoadEvenOddVf(dkbg0Bf + off, dkE, dkO, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bi, beta + r);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(gei, gExp + r);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bgi, bg + r);
        Mul(dvE, dvbE, bi, m64); Mul(dvO, dvbO, bi, m64);
        Mul(pE, dvbE, vE, m64);  Mul(pO, dvbO, vO, m64);
        Mul(qE, dkE, kE, m64);   Mul(qO, dkO, kO, m64);
        StoreNdFromEvenOddVf(dvDst + off, dvE, dvO, m16, m128);
        Add(pE, pE, pO, m64); ReduceSum(sv, pE, m64);
        Add(qE, qE, qO, m64); ReduceSum(sk, qE, m64);
        Mul(dbv, sk, gei, lane0); Sub(dbv, sv, dbv, lane0);
        Mul(dg0, sk, bgi, lane0); Muls(dg0, dg0, -1.0f, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbvDst + r, dbv, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dg0Dst + r, dg0, lane0);
    }
    const uint16_t cnt = static_cast<uint16_t>(clen);
    if (cnt < static_cast<uint16_t>(32)) {
        RegTensor<float> z;
        Duplicate(z, 0.0f, m64);
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            StoreNdFromEvenOddVf(dvDst + static_cast<uint32_t>(r) * 128U, z, z, m16, m128);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbvDst + r, z, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dg0Dst + r, z, lane0);
        }
    }
}

// V8 Phase A & B: 4-tile unrolled FP32 NZ state update from BF16 NZ delta (supports elems in {4096, 8192, 16384} for V-split!)
__simd_vf__ inline void UpdateStateBf16DeltaV8VF(__ubuf__ float *stateF, __ubuf__ bfloat16_t *stateB,
                                                 __ubuf__ bfloat16_t *deltaB, __ubuf__ float *gExpPtr,
                                                 uint32_t clen, uint32_t elems = 128U * 128U)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<float> dec;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(dec, gExpPtr + (clen - 1U));
    const uint16_t iters = static_cast<uint16_t>(elems / 256U);
    // stateF stores even/odd interleaved matching LoadEvenOddVf -> StoreNdFromEvenOddVf restores exact BF16 NZ order!
    for (uint16_t it = 0; it < iters; ++it) {
        const uint32_t i = static_cast<uint32_t>(it) * 256U;
        RegTensor<float> h0, h1, h2, h3, d0, d1, d2, d3;
        LoadAlign(h0, stateF + i);
        LoadAlign(h1, stateF + i + 64U);
        LoadAlign(h2, stateF + i + 128U);
        LoadAlign(h3, stateF + i + 192U);
        LoadEvenOddVf(deltaB + i, d0, d1, m16);
        LoadEvenOddVf(deltaB + i + 128U, d2, d3, m16);
        Mul(h0, h0, dec, m64); Mul(h1, h1, dec, m64);
        Mul(h2, h2, dec, m64); Mul(h3, h3, dec, m64);
        Add(h0, h0, d0, m64);  Add(h1, h1, d1, m64);
        Add(h2, h2, d2, m64);  Add(h3, h3, d3, m64);
        StoreAlign(stateF + i, h0, m64);
        StoreAlign(stateF + i + 64U, h1, m64);
        StoreAlign(stateF + i + 128U, h2, m64);
        StoreAlign(stateF + i + 192U, h3, m64);
        StoreNdFromEvenOddVf(stateB + i, h0, h1, m16, m128);
        StoreNdFromEvenOddVf(stateB + i + 128U, h2, h3, m16, m128);
    }
}

// Helper: Cast BF16 NZ -> even/odd FP32 stateF (for initial_state / dht / checkpoint load!)
__simd_vf__ inline void CastBf16ToEvenOddFp32V8VF(__ubuf__ float *stateF, __ubuf__ bfloat16_t *stateB, uint32_t elems)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    const uint16_t n = static_cast<uint16_t>(elems / 128U);
    for (uint16_t it = 0; it < n; ++it) {
        const uint32_t i = static_cast<uint32_t>(it) * 128U;
        RegTensor<float> e, o;
        LoadEvenOddVf(stateB + i, e, o, m16);
        StoreAlign(stateF + i, e, m64);
        StoreAlign(stateF + i + 64U, o, m64);
    }
}

// Helper: Cast even/odd FP32 stateF -> BF16 NZ stateB (for dhCarry reload!)
__simd_vf__ inline void CastEvenOddFp32ToBf16V8VF(__ubuf__ bfloat16_t *stateB, __ubuf__ float *stateF, uint32_t elems)
{
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    const uint16_t n = static_cast<uint16_t>(elems / 128U);
    for (uint16_t it = 0; it < n; ++it) {
        const uint32_t i = static_cast<uint32_t>(it) * 128U;
        RegTensor<float> e, o;
        LoadAlign(e, stateF + i);
        LoadAlign(o, stateF + i + 64U);
        StoreNdFromEvenOddVf(stateB + i, e, o, m16, m128);
    }
}

// V8 Phase B: 4-way unrolled StateTerm using LoadEvenOddVf (2x UB BW, works identically on NZ layout!)
__simd_vf__ inline void StateTerm4WayV8VF(__ubuf__ bfloat16_t *hBf, __ubuf__ bfloat16_t *dhBf,
                                          __ubuf__ float *gExpPtr, __ubuf__ float *outStateTerm,
                                          uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
    RegTensor<float> acc0, acc1, acc2, acc3;
    Duplicate(acc0, 0.0f, m64); Duplicate(acc1, 0.0f, m64);
    Duplicate(acc2, 0.0f, m64); Duplicate(acc3, 0.0f, m64);
    for (uint16_t it = 0; it < static_cast<uint16_t>(64); ++it) {
        const uint32_t i = static_cast<uint32_t>(it) * 256U;
        RegTensor<float> h0, h1, h2, h3, d0, d1, d2, d3, p0, p1, p2, p3;
        LoadEvenOddVf(hBf + i, h0, h1, m16);
        LoadEvenOddVf(dhBf + i, d0, d1, m16);
        LoadEvenOddVf(hBf + i + 128U, h2, h3, m16);
        LoadEvenOddVf(dhBf + i + 128U, d2, d3, m16);
        Mul(p0, h0, d0, m64); Mul(p1, h1, d1, m64);
        Mul(p2, h2, d2, m64); Mul(p3, h3, d3, m64);
        Add(acc0, acc0, p0, m64); Add(acc1, acc1, p1, m64);
        Add(acc2, acc2, p2, m64); Add(acc3, acc3, p3, m64);
    }
    Add(acc0, acc0, acc1, m64);
    Add(acc2, acc2, acc3, m64);
    Add(acc0, acc0, acc2, m64);
    RegTensor<float> total, glast;
    ReduceSum(total, acc0, m64);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(glast, gExpPtr + (clen - 1U));
    Mul(total, total, glast, lane0);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(outStateTerm, total, lane0);
}

// V8 Phase C Stage 1A: Single fused __simd_vf__ using LoadEvenOddVf + StoreNzEvenOddVf!
// Produces ALL 5 outputs directly in padded NZ (8,448 B each) for direct UB->L1 CopyPaddedNz32ToL1!
// Safe when vbNzDst aliases doSrc and kbgNzDst aliases vNewSrc (Pass 1 finishes reading doSrc/vNewSrc before Pass 2!).
__simd_vf__ inline void PrepPhaseCStage1ANzV8VF(
    __ubuf__ bfloat16_t *doSrc, __ubuf__ bfloat16_t *vNewSrc,
    __ubuf__ bfloat16_t *vSrc, __ubuf__ bfloat16_t *kSrc,
    __ubuf__ float *gExpPtr, __ubuf__ float *decayPtr,
    __ubuf__ float *betaPtr, __ubuf__ float *bgPtr,
    __ubuf__ bfloat16_t *doGNzDst, __ubuf__ bfloat16_t *vDecNzDst,
    __ubuf__ bfloat16_t *vbNzDst, __ubuf__ bfloat16_t *kbgNzDst, __ubuf__ bfloat16_t *kbNzDst,
    float scale, uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<float> scReg;
    Duplicate(scReg, scale, m64);
    const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);

    // Pass 1: dO -> doG (padded NZ), vNew -> vDec (padded NZ)
    for (uint16_t rp = 0; rp < fullPairs; ++rp) {
        const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
        const uint32_t off0 = r0 * 128U;
        const uint32_t off1 = off0 + 128U;
        RegTensor<float> e0, o0, e1, o1, e2, o2, e3, o3, g0, g1, d0, d1;
        LoadEvenOddVf(doSrc + off0, e0, o0, m16);
        LoadEvenOddVf(doSrc + off1, e1, o1, m16);
        LoadEvenOddVf(vNewSrc + off0, e2, o2, m16);
        LoadEvenOddVf(vNewSrc + off1, e3, o3, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g0, gExpPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g1, gExpPtr + r0 + 1U);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(d0, decayPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(d1, decayPtr + r0 + 1U);
        Mul(g0, g0, scReg, m64); Mul(g1, g1, scReg, m64);
        Mul(e0, e0, g0, m64); Mul(o0, o0, g0, m64);
        Mul(e1, e1, g1, m64); Mul(o1, o1, g1, m64);
        Mul(e2, e2, d0, m64); Mul(o2, o2, d0, m64);
        Mul(e3, e3, d1, m64); Mul(o3, o3, d1, m64);
        StoreNzEvenOddVf(doGNzDst, r0, e0, o0, m16, m128);
        StoreNzEvenOddVf(doGNzDst, r0 + 1U, e1, o1, m16, m128);
        StoreNzEvenOddVf(vDecNzDst, r0, e2, o2, m16, m128);
        StoreNzEvenOddVf(vDecNzDst, r0 + 1U, e3, o3, m16, m128);
    }
    if ((clen & 1U) != 0U) {
        const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
        const uint32_t off0 = r0 * 128U;
        RegTensor<float> e0, o0, e2, o2, g0, d0;
        LoadEvenOddVf(doSrc + off0, e0, o0, m16);
        LoadEvenOddVf(vNewSrc + off0, e2, o2, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g0, gExpPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(d0, decayPtr + r0);
        Mul(g0, g0, scReg, m64);
        Mul(e0, e0, g0, m64); Mul(o0, o0, g0, m64);
        Mul(e2, e2, d0, m64); Mul(o2, o2, d0, m64);
        StoreNzEvenOddVf(doGNzDst, r0, e0, o0, m16, m128);
        StoreNzEvenOddVf(vDecNzDst, r0, e2, o2, m16, m128);
    }

    // Ensure all Pass-1 loads from doSrc/vNewSrc complete before Pass-2 writes aliased vbNzDst/kbgNzDst!
    LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();

    // Pass 2: V -> vb (padded NZ), K -> (kbg, kb) (padded NZ)
    for (uint16_t rp = 0; rp < fullPairs; ++rp) {
        const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
        const uint32_t off0 = r0 * 128U;
        const uint32_t off1 = off0 + 128U;
        RegTensor<float> ve0, vo0, ve1, vo1, ke0, ko0, ke1, ko1, ge0, go0, ge1, go1, bt0, bt1, bg0, bg1;
        LoadEvenOddVf(vSrc + off0, ve0, vo0, m16);
        LoadEvenOddVf(vSrc + off1, ve1, vo1, m16);
        LoadEvenOddVf(kSrc + off0, ke0, ko0, m16);
        LoadEvenOddVf(kSrc + off1, ke1, ko1, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bt0, betaPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bt1, betaPtr + r0 + 1U);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bg0, bgPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bg1, bgPtr + r0 + 1U);
        Mul(ve0, ve0, bt0, m64); Mul(vo0, vo0, bt0, m64);
        Mul(ve1, ve1, bt1, m64); Mul(vo1, vo1, bt1, m64);
        Mul(ge0, ke0, bg0, m64); Mul(go0, ko0, bg0, m64);
        Mul(ge1, ke1, bg1, m64); Mul(go1, ko1, bg1, m64);
        Mul(ke0, ke0, bt0, m64); Mul(ko0, ko0, bt0, m64);
        Mul(ke1, ke1, bt1, m64); Mul(ko1, ko1, bt1, m64);
        StoreNzEvenOddVf(vbNzDst, r0, ve0, vo0, m16, m128);
        StoreNzEvenOddVf(vbNzDst, r0 + 1U, ve1, vo1, m16, m128);
        StoreNzEvenOddVf(kbgNzDst, r0, ge0, go0, m16, m128);
        StoreNzEvenOddVf(kbgNzDst, r0 + 1U, ge1, go1, m16, m128);
        StoreNzEvenOddVf(kbNzDst, r0, ke0, ko0, m16, m128);
        StoreNzEvenOddVf(kbNzDst, r0 + 1U, ke1, ko1, m16, m128);
    }
    if ((clen & 1U) != 0U) {
        const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
        const uint32_t off0 = r0 * 128U;
        RegTensor<float> ve0, vo0, ke0, ko0, ge0, go0, bt0, bg0;
        LoadEvenOddVf(vSrc + off0, ve0, vo0, m16);
        LoadEvenOddVf(kSrc + off0, ke0, ko0, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bt0, betaPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bg0, bgPtr + r0);
        Mul(ve0, ve0, bt0, m64); Mul(vo0, vo0, bt0, m64);
        Mul(ge0, ke0, bg0, m64); Mul(go0, ko0, bg0, m64);
        Mul(ke0, ke0, bt0, m64); Mul(ko0, ko0, bt0, m64);
        StoreNzEvenOddVf(vbNzDst, r0, ve0, vo0, m16, m128);
        StoreNzEvenOddVf(kbgNzDst, r0, ge0, go0, m16, m128);
        StoreNzEvenOddVf(kbNzDst, r0, ke0, ko0, m16, m128);
    }
    const uint16_t cnt = static_cast<uint16_t>(clen);
    if (cnt < static_cast<uint16_t>(32)) {
        RegTensor<float> z;
        Duplicate(z, 0.0f, m64);
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            StoreNzEvenOddVf(doGNzDst, r, z, z, m16, m128);
            StoreNzEvenOddVf(vDecNzDst, r, z, z, m16, m128);
            StoreNzEvenOddVf(vbNzDst, r, z, z, m16, m128);
            StoreNzEvenOddVf(kbgNzDst, r, z, z, m16, m128);
            StoreNzEvenOddVf(kbNzDst, r, z, z, m16, m128);
        }
    }
}

// Inline helper: 5-step Hillis-Steele reverse cumsum inside a __simd_vf__!
__simd_callee__ inline void ReverseCumsum32Callee(__ubuf__ float *dgFinal, __ubuf__ float *dgAdaIn,
                                                  uint32_t clen, MaskReg &m32, MaskReg &mValid,
                                                  RegTensor<int32_t> &laneIdx, MaskReg &mLast,
                                                  RegTensor<float> &zero)
{
    RegTensor<float> v, ada, tb, wt, sh;
    RegTensor<int32_t> idxS;
    LoadAlign(v, dgFinal);
    LoadAlign(ada, dgAdaIn);
    Add(v, v, ada, m32);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(tb, dgFinal + 32);
    Add(wt, v, tb, m32);
    Select(v, wt, v, mLast);
    Select(v, v, zero, mValid);
    Adds(idxS, laneIdx, 1, m32);  Gather(sh, v, (RegTensor<uint32_t> &)idxS); Add(v, v, sh, m32); Select(v, v, zero, mValid);
    Adds(idxS, laneIdx, 2, m32);  Gather(sh, v, (RegTensor<uint32_t> &)idxS); Add(v, v, sh, m32); Select(v, v, zero, mValid);
    Adds(idxS, laneIdx, 4, m32);  Gather(sh, v, (RegTensor<uint32_t> &)idxS); Add(v, v, sh, m32); Select(v, v, zero, mValid);
    Adds(idxS, laneIdx, 8, m32);  Gather(sh, v, (RegTensor<uint32_t> &)idxS); Add(v, v, sh, m32); Select(v, v, zero, mValid);
    Adds(idxS, laneIdx, 16, m32); Gather(sh, v, (RegTensor<uint32_t> &)idxS); Add(v, v, sh, m32); Select(v, v, zero, mValid);
    StoreAlign(dgFinal, v, m32);
}

// V8 Phase C Stage 3B (GENERALIZED FOR ALL G in [1, 16] — Pair cnt==2 path!)
// Handles isFirstGp (skip Acc load) AND isLastGp (inline qRstd L2Norm + direct dqOutBf store!).
__simd_vf__ inline void Stage3BPairFusedV8VF(
    __ubuf__ bfloat16_t *dqHv0, __ubuf__ bfloat16_t *dkBase0, __ubuf__ bfloat16_t *dkIntra0,
    __ubuf__ bfloat16_t *dqHv1, __ubuf__ bfloat16_t *dkBase1, __ubuf__ bfloat16_t *dkIntra1,
    __ubuf__ bfloat16_t *qBf, __ubuf__ bfloat16_t *kBf, __ubuf__ float *qRstd,
    __ubuf__ float *dg0In0, __ubuf__ float *dgAdaIn0, __ubuf__ float *stIn0,
    __ubuf__ float *dg0In1, __ubuf__ float *dgAdaIn1, __ubuf__ float *stIn1,
    __ubuf__ float *dqAcc, __ubuf__ float *dkAcc, __ubuf__ bfloat16_t *dqOutBf,
    __ubuf__ float *dgFinal0, __ubuf__ float *dgFinal1,
    uint32_t clen, bool isFirstGp, bool isLastGp, bool useQkL2Norm)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<float> zero, bdotAcc0, bdotAcc1;
    Duplicate(zero, 0.0f, m64);
    Duplicate(bdotAcc0, 0.0f, lane0);
    Duplicate(bdotAcc1, 0.0f, lane0);
    RegTensor<uint32_t> zeroIdx;
    Duplicate(zeroIdx, 0U, m64);

    const uint16_t cnt = static_cast<uint16_t>(clen);
    for (uint16_t r = 0; r < cnt; ++r) {
        const uint32_t off = static_cast<uint32_t>(r) * 128U;
        RegTensor<float> q0, q1, a0, a1, b0, b1, p0, p1, dqDot0, dqDot1;
        LoadEvenOddVf(qBf + off, q0, q1, m16);
        LoadEvenOddVf(dqHv0 + off, a0, a1, m16);
        LoadEvenOddVf(dqHv1 + off, b0, b1, m16);
        Mul(p0, a0, q0, m64); Mul(p1, a1, q1, m64); Add(p0, p0, p1, m64); ReduceSum(dqDot0, p0, m64);
        Mul(p0, b0, q0, m64); Mul(p1, b1, q1, m64); Add(p0, p0, p1, m64); ReduceSum(dqDot1, p0, m64);
        Add(a0, a0, b0, m64); Add(a1, a1, b1, m64);
        if (!isFirstGp) {
            RegTensor<float> aq0, aq1;
            LoadAlign(aq0, dqAcc + off);
            LoadAlign(aq1, dqAcc + off + 64U);
            Add(a0, a0, aq0, m64); Add(a1, a1, aq1, m64);
        }
        if (isLastGp) {
            if (useQkL2Norm) {
                RegTensor<float> qDot, dotBrc, rs;
                if (isFirstGp) {
                    Add(qDot, dqDot0, dqDot1, lane0);
                } else {
                    Mul(p0, a0, q0, m64); Mul(p1, a1, q1, m64); Add(p0, p0, p1, m64); ReduceSum(qDot, p0, m64);
                }
                Gather(dotBrc, qDot, zeroIdx);
                Mul(p0, q0, dotBrc, m64); Mul(p1, q1, dotBrc, m64);
                Sub(a0, a0, p0, m64); Sub(a1, a1, p1, m64);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(rs, qRstd + r);
                Mul(a0, a0, rs, m64); Mul(a1, a1, rs, m64);
            }
            StoreNdFromEvenOddVf(dqOutBf + off, a0, a1, m16, m128);
        } else {
            StoreAlign(dqAcc + off, a0, m64);
            StoreAlign(dqAcc + off + 64U, a1, m64);
        }

        RegTensor<float> k0, k1, baseDot0, intraDot0, baseDot1, intraDot1, ak0, ak1, dg0, dgp;
        LoadEvenOddVf(kBf + off, k0, k1, m16);
        LoadEvenOddVf(dkBase0 + off, a0, a1, m16);
        LoadEvenOddVf(dkIntra0 + off, b0, b1, m16);
        Mul(p0, a0, k0, m64); Mul(p1, a1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(baseDot0, p0, m64);
        Mul(p0, b0, k0, m64); Mul(p1, b1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(intraDot0, p0, m64);
        Add(ak0, a0, b0, m64); Add(ak1, a1, b1, m64);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dg0, dg0In0 + r);
        Sub(dgp, dqDot0, baseDot0, lane0); Sub(dgp, dgp, intraDot0, lane0); Add(dgp, dgp, dg0, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinal0 + r, dgp, lane0);
        Add(bdotAcc0, bdotAcc0, baseDot0, lane0);

        LoadEvenOddVf(dkBase1 + off, a0, a1, m16);
        LoadEvenOddVf(dkIntra1 + off, b0, b1, m16);
        Mul(p0, a0, k0, m64); Mul(p1, a1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(baseDot1, p0, m64);
        Mul(p0, b0, k0, m64); Mul(p1, b1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(intraDot1, p0, m64);
        Add(ak0, ak0, a0, m64); Add(ak1, ak1, a1, m64);
        Add(ak0, ak0, b0, m64); Add(ak1, ak1, b1, m64);
        if (!isFirstGp) {
            LoadAlign(a0, dkAcc + off);
            LoadAlign(a1, dkAcc + off + 64U);
            Add(ak0, ak0, a0, m64); Add(ak1, ak1, a1, m64);
        }
        StoreAlign(dkAcc + off, ak0, m64);
        StoreAlign(dkAcc + off + 64U, ak1, m64);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dg0, dg0In1 + r);
        Sub(dgp, dqDot1, baseDot1, lane0); Sub(dgp, dgp, intraDot1, lane0); Add(dgp, dgp, dg0, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinal1 + r, dgp, lane0);
        Add(bdotAcc1, bdotAcc1, baseDot1, lane0);
    }
    if (cnt < static_cast<uint16_t>(32)) {
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            if (isLastGp) {
                StoreNdFromEvenOddVf(dqOutBf + static_cast<uint32_t>(r) * 128U, zero, zero, m16, m128);
            }
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinal0 + r, zero, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinal1 + r, zero, lane0);
        }
    }
    RegTensor<float> st0, st1, tail0, tail1;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(st0, stIn0);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(st1, stIn1);
    Add(tail0, st0, bdotAcc0, lane0);
    Add(tail1, st1, bdotAcc1, lane0);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinal0 + 32, tail0, lane0);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinal1 + 32, tail1, lane0);

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    uint32_t n32 = 32;
    MaskReg m32 = UpdateMask<float>(n32);
    uint32_t nValid = clen;
    MaskReg mValid = UpdateMask<float>(nValid);
    RegTensor<int32_t> laneIdx;
    Arange<int32_t, IndexOrder::INCREASE_ORDER>(laneIdx, 0);
    MaskReg mLast;
    CompareScalar<int32_t, CMPMODE::EQ>(mLast, laneIdx, static_cast<int32_t>(clen - 1U), m32);
    ReverseCumsum32Callee(dgFinal0, dgAdaIn0, clen, m32, mValid, laneIdx, mLast, zero);
    ReverseCumsum32Callee(dgFinal1, dgAdaIn1, clen, m32, mValid, laneIdx, mLast, zero);
}

// V8 Phase C Stage 3C (GENERALIZED FOR ALL G in [1, 16] — Pair cnt==2 path!)
// Handles isLastGp (inline kRstd L2Norm + direct dkOutBf store!) & vectorized 32-lane sigmoid!
__simd_vf__ inline void Stage3CPairFusedV8VF(
    __ubuf__ bfloat16_t *dkbg0_0, __ubuf__ bfloat16_t *dkb_0, __ubuf__ bfloat16_t *dkbt_0,
    __ubuf__ bfloat16_t *dkbg0_1, __ubuf__ bfloat16_t *dkb_1, __ubuf__ bfloat16_t *dkbt_1,
    __ubuf__ bfloat16_t *kBf, __ubuf__ float *kRstd,
    __ubuf__ float *beta0, __ubuf__ float *bg0, __ubuf__ float *betaRaw0, __ubuf__ float *dbv0,
    __ubuf__ float *beta1, __ubuf__ float *bg1, __ubuf__ float *betaRaw1, __ubuf__ float *dbv1,
    __ubuf__ float *dkAcc, __ubuf__ bfloat16_t *dkOutBf,
    __ubuf__ float *dbetaDst0, __ubuf__ float *dbetaDst1,
    uint32_t clen, bool isLastGp, bool useBetaSigmoid, bool useQkL2Norm)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<float> zero;
    Duplicate(zero, 0.0f, m64);
    RegTensor<uint32_t> zeroIdx;
    Duplicate(zeroIdx, 0U, m64);

    const uint16_t cnt = static_cast<uint16_t>(clen);
    for (uint16_t r = 0; r < cnt; ++r) {
        const uint32_t off = static_cast<uint32_t>(r) * 128U;
        RegTensor<float> k0, k1, ak0, ak1, t0_0, t0_1, t1_0, t1_1, t2_0, t2_1, p0, p1, bi, bgi, dkbDot, dbv, dbp;
        LoadEvenOddVf(kBf + off, k0, k1, m16);
        LoadAlign(ak0, dkAcc + off);
        LoadAlign(ak1, dkAcc + off + 64U);

        LoadAlign<float, LoadDist::DIST_BRC_B32>(bi, beta0 + r);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bgi, bg0 + r);
        LoadEvenOddVf(dkbg0_0 + off, t0_0, t0_1, m16);
        LoadEvenOddVf(dkb_0 + off, t1_0, t1_1, m16);
        LoadEvenOddVf(dkbt_0 + off, t2_0, t2_1, m16);
        Mul(p0, t1_0, k0, m64); Mul(p1, t1_1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(dkbDot, p0, m64);
        Mul(t0_0, t0_0, bgi, m64); Mul(t0_1, t0_1, bgi, m64);
        Mul(t1_0, t1_0, bi, m64);  Mul(t1_1, t1_1, bi, m64);
        Sub(t1_0, t1_0, t0_0, m64); Sub(t1_1, t1_1, t0_1, m64);
        Add(t1_0, t1_0, t2_0, m64); Add(t1_1, t1_1, t2_1, m64);
        Add(ak0, ak0, t1_0, m64); Add(ak1, ak1, t1_1, m64);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dbv, dbv0 + r);
        Add(dbp, dbv, dkbDot, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst0 + r, dbp, lane0);

        LoadAlign<float, LoadDist::DIST_BRC_B32>(bi, beta1 + r);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bgi, bg1 + r);
        LoadEvenOddVf(dkbg0_1 + off, t0_0, t0_1, m16);
        LoadEvenOddVf(dkb_1 + off, t1_0, t1_1, m16);
        LoadEvenOddVf(dkbt_1 + off, t2_0, t2_1, m16);
        Mul(p0, t1_0, k0, m64); Mul(p1, t1_1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(dkbDot, p0, m64);
        Mul(t0_0, t0_0, bgi, m64); Mul(t0_1, t0_1, bgi, m64);
        Mul(t1_0, t1_0, bi, m64);  Mul(t1_1, t1_1, bi, m64);
        Sub(t1_0, t1_0, t0_0, m64); Sub(t1_1, t1_1, t0_1, m64);
        Add(t1_0, t1_0, t2_0, m64); Add(t1_1, t1_1, t2_1, m64);
        Add(ak0, ak0, t1_0, m64); Add(ak1, ak1, t1_1, m64);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dbv, dbv1 + r);
        Add(dbp, dbv, dkbDot, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst1 + r, dbp, lane0);

        if (isLastGp) {
            if (useQkL2Norm) {
                RegTensor<float> dot, dotBrc, rs;
                Mul(p0, ak0, k0, m64); Mul(p1, ak1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(dot, p0, m64);
                Gather(dotBrc, dot, zeroIdx);
                Mul(p0, k0, dotBrc, m64); Mul(p1, k1, dotBrc, m64);
                Sub(ak0, ak0, p0, m64); Sub(ak1, ak1, p1, m64);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(rs, kRstd + r);
                Mul(ak0, ak0, rs, m64); Mul(ak1, ak1, rs, m64);
            }
            StoreNdFromEvenOddVf(dkOutBf + off, ak0, ak1, m16, m128);
        } else {
            StoreAlign(dkAcc + off, ak0, m64);
            StoreAlign(dkAcc + off + 64U, ak1, m64);
        }
    }
    if (cnt < static_cast<uint16_t>(32)) {
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            if (isLastGp) {
                StoreNdFromEvenOddVf(dkOutBf + static_cast<uint32_t>(r) * 128U, zero, zero, m16, m128);
            }
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst0 + r, zero, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst1 + r, zero, lane0);
        }
    }
    if (useBetaSigmoid) {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        RegTensor<float> one, br0, br1, e0, e1, s0, s1, o0, o1, db0, db1;
        Duplicate(one, 1.0f, m32);
        LoadAlign(db0, dbetaDst0); LoadAlign(br0, betaRaw0);
        LoadAlign(db1, dbetaDst1); LoadAlign(br1, betaRaw1);
        Muls(e0, br0, -1.0f, m32); Muls(e1, br1, -1.0f, m32);
        Exp(e0, e0, m32); Exp(e1, e1, m32);
        Add(e0, one, e0, m32); Add(e1, one, e1, m32);
        Div(s0, one, e0, m32); Div(s1, one, e1, m32);
        Sub(o0, one, s0, m32); Sub(o1, one, s1, m32);
        Mul(db0, db0, s0, m32); Mul(db1, db1, s1, m32);
        Mul(db0, db0, o0, m32); Mul(db1, db1, o1, m32);
        StoreAlign(dbetaDst0, db0, m32);
        StoreAlign(dbetaDst1, db1, m32);
    }
}

// V8 Phase C Stage 3B (GENERALIZED Single cnt==1 path: G==1 or odd tail head of odd G!)
__simd_vf__ inline void Stage3BSingleFusedV8VF(
    __ubuf__ bfloat16_t *dqHv0, __ubuf__ bfloat16_t *dkBase0, __ubuf__ bfloat16_t *dkIntra0,
    __ubuf__ bfloat16_t *qBf, __ubuf__ bfloat16_t *kBf, __ubuf__ float *qRstd,
    __ubuf__ float *dg0In0, __ubuf__ float *dgAdaIn0, __ubuf__ float *stIn0,
    __ubuf__ float *dqAcc, __ubuf__ float *dkAcc, __ubuf__ bfloat16_t *dqOutBf,
    __ubuf__ float *dgFinal0,
    uint32_t clen, bool isFirstGp, bool isLastGp, bool useQkL2Norm)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<float> zero, bdotAcc0;
    Duplicate(zero, 0.0f, m64);
    Duplicate(bdotAcc0, 0.0f, lane0);
    RegTensor<uint32_t> zeroIdx;
    Duplicate(zeroIdx, 0U, m64);

    const uint16_t cnt = static_cast<uint16_t>(clen);
    for (uint16_t r = 0; r < cnt; ++r) {
        const uint32_t off = static_cast<uint32_t>(r) * 128U;
        RegTensor<float> q0, q1, a0, a1, b0, b1, p0, p1, dqDot0;
        LoadEvenOddVf(qBf + off, q0, q1, m16);
        LoadEvenOddVf(dqHv0 + off, a0, a1, m16);
        Mul(p0, a0, q0, m64); Mul(p1, a1, q1, m64); Add(p0, p0, p1, m64); ReduceSum(dqDot0, p0, m64);
        if (!isFirstGp) {
            RegTensor<float> aq0, aq1;
            LoadAlign(aq0, dqAcc + off); LoadAlign(aq1, dqAcc + off + 64U);
            Add(a0, a0, aq0, m64); Add(a1, a1, aq1, m64);
        }
        if (isLastGp) {
            if (useQkL2Norm) {
                RegTensor<float> qDot, dotBrc, rs;
                if (isFirstGp) {
                    qDot = dqDot0;
                } else {
                    Mul(p0, a0, q0, m64); Mul(p1, a1, q1, m64); Add(p0, p0, p1, m64); ReduceSum(qDot, p0, m64);
                }
                Gather(dotBrc, qDot, zeroIdx);
                Mul(p0, q0, dotBrc, m64); Mul(p1, q1, dotBrc, m64);
                Sub(a0, a0, p0, m64); Sub(a1, a1, p1, m64);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(rs, qRstd + r);
                Mul(a0, a0, rs, m64); Mul(a1, a1, rs, m64);
            }
            StoreNdFromEvenOddVf(dqOutBf + off, a0, a1, m16, m128);
        } else {
            StoreAlign(dqAcc + off, a0, m64);
            StoreAlign(dqAcc + off + 64U, a1, m64);
        }

        RegTensor<float> k0, k1, baseDot0, intraDot0, ak0, ak1, dg0, dgp;
        LoadEvenOddVf(kBf + off, k0, k1, m16);
        LoadEvenOddVf(dkBase0 + off, a0, a1, m16);
        LoadEvenOddVf(dkIntra0 + off, b0, b1, m16);
        Mul(p0, a0, k0, m64); Mul(p1, a1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(baseDot0, p0, m64);
        Mul(p0, b0, k0, m64); Mul(p1, b1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(intraDot0, p0, m64);
        Add(ak0, a0, b0, m64); Add(ak1, a1, b1, m64);
        if (!isFirstGp) {
            LoadAlign(a0, dkAcc + off); LoadAlign(a1, dkAcc + off + 64U);
            Add(ak0, ak0, a0, m64); Add(ak1, ak1, a1, m64);
        }
        StoreAlign(dkAcc + off, ak0, m64);
        StoreAlign(dkAcc + off + 64U, ak1, m64);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dg0, dg0In0 + r);
        Sub(dgp, dqDot0, baseDot0, lane0); Sub(dgp, dgp, intraDot0, lane0); Add(dgp, dgp, dg0, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinal0 + r, dgp, lane0);
        Add(bdotAcc0, bdotAcc0, baseDot0, lane0);
    }
    if (cnt < static_cast<uint16_t>(32)) {
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            if (isLastGp) {
                StoreNdFromEvenOddVf(dqOutBf + static_cast<uint32_t>(r) * 128U, zero, zero, m16, m128);
            }
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinal0 + r, zero, lane0);
        }
    }
    RegTensor<float> st0, tail0;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(st0, stIn0);
    Add(tail0, st0, bdotAcc0, lane0);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinal0 + 32, tail0, lane0);

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    uint32_t n32 = 32;
    MaskReg m32 = UpdateMask<float>(n32);
    uint32_t nValid = clen;
    MaskReg mValid = UpdateMask<float>(nValid);
    RegTensor<int32_t> laneIdx;
    Arange<int32_t, IndexOrder::INCREASE_ORDER>(laneIdx, 0);
    MaskReg mLast;
    CompareScalar<int32_t, CMPMODE::EQ>(mLast, laneIdx, static_cast<int32_t>(clen - 1U), m32);
    ReverseCumsum32Callee(dgFinal0, dgAdaIn0, clen, m32, mValid, laneIdx, mLast, zero);
}

// V12b Phase C Stage 3C (Zero-Branch Hot Loops for ALL G in [1, 16]!)
__simd_vf__ inline void Stage3CSingleFusedV8VF(
    __ubuf__ bfloat16_t *dkbg0_0, __ubuf__ bfloat16_t *dkb_0, __ubuf__ bfloat16_t *dkbt_0,
    __ubuf__ bfloat16_t *kBf, __ubuf__ float *kRstd,
    __ubuf__ float *beta0, __ubuf__ float *bg0, __ubuf__ float *betaRaw0, __ubuf__ float *dbv0,
    __ubuf__ float *dkAcc, __ubuf__ bfloat16_t *dkOutBf, __ubuf__ float *dbetaDst0,
    uint32_t clen, bool isLastGp, bool useBetaSigmoid, bool useQkL2Norm)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<float> zero;
    Duplicate(zero, 0.0f, m64);
    RegTensor<uint32_t> zeroIdx;
    Duplicate(zeroIdx, 0U, m64);

    const uint16_t cnt = static_cast<uint16_t>(clen);
    if (!isLastGp) {
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> k0, k1, ak0, ak1, t0_0, t0_1, t1_0, t1_1, t2_0, t2_1, p0, p1, bi, bgi, dkbDot, dbv, dbp;
            LoadEvenOddVf(kBf + off, k0, k1, m16);
            LoadEvenOddVf(dkb_0 + off, t1_0, t1_1, m16);
            Mul(p0, t1_0, k0, m64); Mul(p1, t1_1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(dkbDot, p0, m64);
            LoadAlign(ak0, dkAcc + off); LoadAlign(ak1, dkAcc + off + 64U);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi, beta0 + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bgi, bg0 + r);
            LoadEvenOddVf(dkbg0_0 + off, t0_0, t0_1, m16);
            LoadEvenOddVf(dkbt_0 + off, t2_0, t2_1, m16);
            Mul(t0_0, t0_0, bgi, m64); Mul(t0_1, t0_1, bgi, m64);
            Mul(t1_0, t1_0, bi, m64);  Mul(t1_1, t1_1, bi, m64);
            Sub(t1_0, t1_0, t0_0, m64); Sub(t1_1, t1_1, t0_1, m64);
            Add(t1_0, t1_0, t2_0, m64); Add(t1_1, t1_1, t2_1, m64);
            Add(ak0, ak0, t1_0, m64); Add(ak1, ak1, t1_1, m64);
            StoreAlign(dkAcc + off, ak0, m64);
            StoreAlign(dkAcc + off + 64U, ak1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dbv, dbv0 + r);
            Add(dbp, dbv, dkbDot, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst0 + r, dbp, lane0);
        }
    } else if (useQkL2Norm) {
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> k0, k1, ak0, ak1, t0_0, t0_1, t1_0, t1_1, t2_0, t2_1, p0, p1, bi, bgi, dkbDot, dbv, dbp;
            RegTensor<float> dot, dotBrc, rs;
            LoadEvenOddVf(kBf + off, k0, k1, m16);
            LoadEvenOddVf(dkb_0 + off, t1_0, t1_1, m16);
            Mul(p0, t1_0, k0, m64); Mul(p1, t1_1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(dkbDot, p0, m64);
            LoadAlign(ak0, dkAcc + off); LoadAlign(ak1, dkAcc + off + 64U);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi, beta0 + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bgi, bg0 + r);
            LoadEvenOddVf(dkbg0_0 + off, t0_0, t0_1, m16);
            LoadEvenOddVf(dkbt_0 + off, t2_0, t2_1, m16);
            Mul(t0_0, t0_0, bgi, m64); Mul(t0_1, t0_1, bgi, m64);
            Mul(t1_0, t1_0, bi, m64);  Mul(t1_1, t1_1, bi, m64);
            Sub(t1_0, t1_0, t0_0, m64); Sub(t1_1, t1_1, t0_1, m64);
            Add(t1_0, t1_0, t2_0, m64); Add(t1_1, t1_1, t2_1, m64);
            Add(ak0, ak0, t1_0, m64); Add(ak1, ak1, t1_1, m64);
            Mul(p0, ak0, k0, m64); Mul(p1, ak1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(dot, p0, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dbv, dbv0 + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rs, kRstd + r);
            Add(dbp, dbv, dkbDot, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst0 + r, dbp, lane0);
            Gather(dotBrc, dot, zeroIdx);
            Mul(p0, k0, dotBrc, m64); Mul(p1, k1, dotBrc, m64);
            Sub(ak0, ak0, p0, m64); Sub(ak1, ak1, p1, m64);
            Mul(ak0, ak0, rs, m64); Mul(ak1, ak1, rs, m64);
            StoreNdFromEvenOddVf(dkOutBf + off, ak0, ak1, m16, m128);
        }
    } else {
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> k0, k1, ak0, ak1, t0_0, t0_1, t1_0, t1_1, t2_0, t2_1, p0, p1, bi, bgi, dkbDot, dbv, dbp;
            LoadEvenOddVf(kBf + off, k0, k1, m16);
            LoadAlign(ak0, dkAcc + off); LoadAlign(ak1, dkAcc + off + 64U);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi, beta0 + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bgi, bg0 + r);
            LoadEvenOddVf(dkbg0_0 + off, t0_0, t0_1, m16);
            LoadEvenOddVf(dkb_0 + off, t1_0, t1_1, m16);
            LoadEvenOddVf(dkbt_0 + off, t2_0, t2_1, m16);
            Mul(p0, t1_0, k0, m64); Mul(p1, t1_1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(dkbDot, p0, m64);
            Mul(t0_0, t0_0, bgi, m64); Mul(t0_1, t0_1, bgi, m64);
            Mul(t1_0, t1_0, bi, m64);  Mul(t1_1, t1_1, bi, m64);
            Sub(t1_0, t1_0, t0_0, m64); Sub(t1_1, t1_1, t0_1, m64);
            Add(t1_0, t1_0, t2_0, m64); Add(t1_1, t1_1, t2_1, m64);
            Add(ak0, ak0, t1_0, m64); Add(ak1, ak1, t1_1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dbv, dbv0 + r);
            Add(dbp, dbv, dkbDot, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst0 + r, dbp, lane0);
            StoreNdFromEvenOddVf(dkOutBf + off, ak0, ak1, m16, m128);
        }
    }
    if (cnt < static_cast<uint16_t>(32)) {
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            if (isLastGp) {
                StoreNdFromEvenOddVf(dkOutBf + static_cast<uint32_t>(r) * 128U, zero, zero, m16, m128);
            }
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst0 + r, zero, lane0);
        }
    }
    if (useBetaSigmoid) {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        RegTensor<float> one, br0, e0, s0, o0, db0;
        Duplicate(one, 1.0f, m32);
        LoadAlign(db0, dbetaDst0); LoadAlign(br0, betaRaw0);
        Muls(e0, br0, -1.0f, m32);
        Exp(e0, e0, m32);
        Add(e0, one, e0, m32);
        Div(s0, one, e0, m32);
        Sub(o0, one, s0, m32);
        Mul(db0, db0, s0, m32);
        Mul(db0, db0, o0, m32);
        StoreAlign(dbetaDst0, db0, m32);
    }
}

// =========================================================================
// V9 Fused Phase (B + C) Single-Pass Backward __simd_vf__ Primitives
//   - Prep1: K -> K_dec_nz, dO -> do_g_nz (before R1)
//   - Prep2: v_new -> v_dec_nz, V -> vb_nz, K -> (kbg_nz, kb_nz) (behind R1)
//   - Stage3B/3C + Symmetric Pair Reduce + L2Norm (G==1 direct, G==2 L2-exch!)
// =========================================================================
__simd_vf__ inline void PrepFusedBCPrep1NzV9VF(
    __ubuf__ bfloat16_t *kSrc, __ubuf__ bfloat16_t *doSrc,
    __ubuf__ float *decayPtr, __ubuf__ float *gExpPtr,
    __ubuf__ bfloat16_t *kDecNzDst, __ubuf__ bfloat16_t *doGNzDst,
    float scale, uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<float> scReg;
    Duplicate(scReg, scale, m64);
    const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);
    for (uint16_t rp = 0; rp < fullPairs; ++rp) {
        const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
        const uint32_t off0 = r0 * 128U;
        const uint32_t off1 = off0 + 128U;
        RegTensor<float> ke0, ko0, ke1, ko1, de0, do0, de1, do1, dc0, dc1, g0, g1;
        LoadEvenOddVf(kSrc + off0, ke0, ko0, m16);
        LoadEvenOddVf(kSrc + off1, ke1, ko1, m16);
        LoadEvenOddVf(doSrc + off0, de0, do0, m16);
        LoadEvenOddVf(doSrc + off1, de1, do1, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dc0, decayPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dc1, decayPtr + r0 + 1U);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g0, gExpPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g1, gExpPtr + r0 + 1U);
        Mul(g0, g0, scReg, m64); Mul(g1, g1, scReg, m64);
        Mul(ke0, ke0, dc0, m64); Mul(ko0, ko0, dc0, m64);
        Mul(ke1, ke1, dc1, m64); Mul(ko1, ko1, dc1, m64);
        Mul(de0, de0, g0, m64);  Mul(do0, do0, g0, m64);
        Mul(de1, de1, g1, m64);  Mul(do1, do1, g1, m64);
        StoreNzEvenOddVf(kDecNzDst, r0, ke0, ko0, m16, m128);
        StoreNzEvenOddVf(kDecNzDst, r0 + 1U, ke1, ko1, m16, m128);
        StoreNzEvenOddVf(doGNzDst, r0, de0, do0, m16, m128);
        StoreNzEvenOddVf(doGNzDst, r0 + 1U, de1, do1, m16, m128);
    }
    if ((clen & 1U) != 0U) {
        const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
        const uint32_t off0 = r0 * 128U;
        RegTensor<float> ke0, ko0, de0, do0, dc0, g0;
        LoadEvenOddVf(kSrc + off0, ke0, ko0, m16);
        LoadEvenOddVf(doSrc + off0, de0, do0, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dc0, decayPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g0, gExpPtr + r0);
        Mul(g0, g0, scReg, m64);
        Mul(ke0, ke0, dc0, m64); Mul(ko0, ko0, dc0, m64);
        Mul(de0, de0, g0, m64);  Mul(do0, do0, g0, m64);
        StoreNzEvenOddVf(kDecNzDst, r0, ke0, ko0, m16, m128);
        StoreNzEvenOddVf(doGNzDst, r0, de0, do0, m16, m128);
    }
    if (clen < 32U) {
        RegTensor<float> z;
        Duplicate(z, 0.0f, m64);
        for (uint16_t r = static_cast<uint16_t>(clen); r < static_cast<uint16_t>(32); ++r) {
            StoreNzEvenOddVf(kDecNzDst, r, z, z, m16, m128);
            StoreNzEvenOddVf(doGNzDst, r, z, z, m16, m128);
        }
    }
}

// Safe when kbgNzDst aliases vNewSrc (Pass 1 reads vNewSrc -> vDecNzDst, LocalMemBar, Pass 2 writes vb/kbg/kb!)
__simd_vf__ inline void PrepFusedBCPrep2NzV9VF(
    __ubuf__ bfloat16_t *vNewSrc, __ubuf__ bfloat16_t *vSrc, __ubuf__ bfloat16_t *kSrc,
    __ubuf__ float *decayPtr, __ubuf__ float *betaPtr, __ubuf__ float *bgPtr,
    __ubuf__ bfloat16_t *vDecNzDst, __ubuf__ bfloat16_t *vbNzDst,
    __ubuf__ bfloat16_t *kbgNzDst, __ubuf__ bfloat16_t *kbNzDst,
    uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);

    // Pass 1: v_new -> v_dec (padded NZ)
    for (uint16_t rp = 0; rp < fullPairs; ++rp) {
        const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
        const uint32_t off0 = r0 * 128U;
        const uint32_t off1 = off0 + 128U;
        RegTensor<float> e0, o0, e1, o1, d0, d1;
        LoadEvenOddVf(vNewSrc + off0, e0, o0, m16);
        LoadEvenOddVf(vNewSrc + off1, e1, o1, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(d0, decayPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(d1, decayPtr + r0 + 1U);
        Mul(e0, e0, d0, m64); Mul(o0, o0, d0, m64);
        Mul(e1, e1, d1, m64); Mul(o1, o1, d1, m64);
        StoreNzEvenOddVf(vDecNzDst, r0, e0, o0, m16, m128);
        StoreNzEvenOddVf(vDecNzDst, r0 + 1U, e1, o1, m16, m128);
    }
    if ((clen & 1U) != 0U) {
        const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
        RegTensor<float> e0, o0, d0;
        LoadEvenOddVf(vNewSrc + r0 * 128U, e0, o0, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(d0, decayPtr + r0);
        Mul(e0, e0, d0, m64); Mul(o0, o0, d0, m64);
        StoreNzEvenOddVf(vDecNzDst, r0, e0, o0, m16, m128);
    }

    LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();

    // Pass 2: V -> vb, K -> (kbg, kb) (padded NZ)
    for (uint16_t rp = 0; rp < fullPairs; ++rp) {
        const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
        const uint32_t off0 = r0 * 128U;
        const uint32_t off1 = off0 + 128U;
        RegTensor<float> ve0, vo0, ve1, vo1, ke0, ko0, ke1, ko1, ge0, go0, ge1, go1, bt0, bt1, bg0, bg1;
        LoadEvenOddVf(vSrc + off0, ve0, vo0, m16);
        LoadEvenOddVf(vSrc + off1, ve1, vo1, m16);
        LoadEvenOddVf(kSrc + off0, ke0, ko0, m16);
        LoadEvenOddVf(kSrc + off1, ke1, ko1, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bt0, betaPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bt1, betaPtr + r0 + 1U);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bg0, bgPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bg1, bgPtr + r0 + 1U);
        Mul(ve0, ve0, bt0, m64); Mul(vo0, vo0, bt0, m64);
        Mul(ve1, ve1, bt1, m64); Mul(vo1, vo1, bt1, m64);
        Mul(ge0, ke0, bg0, m64); Mul(go0, ko0, bg0, m64);
        Mul(ge1, ke1, bg1, m64); Mul(go1, ko1, bg1, m64);
        Mul(ke0, ke0, bt0, m64); Mul(ko0, ko0, bt0, m64);
        Mul(ke1, ke1, bt1, m64); Mul(ko1, ko1, bt1, m64);
        StoreNzEvenOddVf(vbNzDst, r0, ve0, vo0, m16, m128);
        StoreNzEvenOddVf(vbNzDst, r0 + 1U, ve1, vo1, m16, m128);
        StoreNzEvenOddVf(kbgNzDst, r0, ge0, go0, m16, m128);
        StoreNzEvenOddVf(kbgNzDst, r0 + 1U, ge1, go1, m16, m128);
        StoreNzEvenOddVf(kbNzDst, r0, ke0, ko0, m16, m128);
        StoreNzEvenOddVf(kbNzDst, r0 + 1U, ke1, ko1, m16, m128);
    }
    if ((clen & 1U) != 0U) {
        const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
        const uint32_t off0 = r0 * 128U;
        RegTensor<float> ve0, vo0, ke0, ko0, ge0, go0, bt0, bg0;
        LoadEvenOddVf(vSrc + off0, ve0, vo0, m16);
        LoadEvenOddVf(kSrc + off0, ke0, ko0, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bt0, betaPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bg0, bgPtr + r0);
        Mul(ve0, ve0, bt0, m64); Mul(vo0, vo0, bt0, m64);
        Mul(ge0, ke0, bg0, m64); Mul(go0, ko0, bg0, m64);
        Mul(ke0, ke0, bt0, m64); Mul(ko0, ko0, bt0, m64);
        StoreNzEvenOddVf(vbNzDst, r0, ve0, vo0, m16, m128);
        StoreNzEvenOddVf(kbgNzDst, r0, ge0, go0, m16, m128);
        StoreNzEvenOddVf(kbNzDst, r0, ke0, ko0, m16, m128);
    }
    if (clen < 32U) {
        RegTensor<float> z;
        Duplicate(z, 0.0f, m64);
        for (uint16_t r = static_cast<uint16_t>(clen); r < static_cast<uint16_t>(32); ++r) {
            StoreNzEvenOddVf(vDecNzDst, r, z, z, m16, m128);
            StoreNzEvenOddVf(vbNzDst, r, z, z, m16, m128);
            StoreNzEvenOddVf(kbgNzDst, r, z, z, m16, m128);
            StoreNzEvenOddVf(kbNzDst, r, z, z, m16, m128);
        }
    }
}

// V16 Fused B+C DisableRecomp Stage 1B: 3-matrix Prep2 ONLY (V -> vb, K -> kbg, kb)!
// v_dec was already pre-uploaded into ping-pong L1(Vdec[par]) during NextPrep/Prologue!
__simd_vf__ inline void PrepFusedBCPrep2NoVdecV9VF(
    __ubuf__ bfloat16_t *vSrc, __ubuf__ bfloat16_t *kSrc,
    __ubuf__ float *betaPtr, __ubuf__ float *bgPtr,
    __ubuf__ bfloat16_t *vbNzDst, __ubuf__ bfloat16_t *kbgNzDst, __ubuf__ bfloat16_t *kbNzDst,
    uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);

    for (uint16_t rp = 0; rp < fullPairs; ++rp) {
        const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
        const uint32_t off0 = r0 * 128U;
        const uint32_t off1 = off0 + 128U;
        RegTensor<float> ve0, vo0, ve1, vo1, ke0, ko0, ke1, ko1, ge0, go0, ge1, go1, bt0, bt1, bg0, bg1;
        LoadEvenOddVf(vSrc + off0, ve0, vo0, m16);
        LoadEvenOddVf(vSrc + off1, ve1, vo1, m16);
        LoadEvenOddVf(kSrc + off0, ke0, ko0, m16);
        LoadEvenOddVf(kSrc + off1, ke1, ko1, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bt0, betaPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bt1, betaPtr + r0 + 1U);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bg0, bgPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bg1, bgPtr + r0 + 1U);
        Mul(ve0, ve0, bt0, m64); Mul(vo0, vo0, bt0, m64);
        Mul(ve1, ve1, bt1, m64); Mul(vo1, vo1, bt1, m64);
        Mul(ge0, ke0, bg0, m64); Mul(go0, ko0, bg0, m64);
        Mul(ge1, ke1, bg1, m64); Mul(go1, ko1, bg1, m64);
        Mul(ke0, ke0, bt0, m64); Mul(ko0, ko0, bt0, m64);
        Mul(ke1, ke1, bt1, m64); Mul(ko1, ko1, bt1, m64);
        StoreNzEvenOddVf(vbNzDst, r0, ve0, vo0, m16, m128);
        StoreNzEvenOddVf(vbNzDst, r0 + 1U, ve1, vo1, m16, m128);
        StoreNzEvenOddVf(kbgNzDst, r0, ge0, go0, m16, m128);
        StoreNzEvenOddVf(kbgNzDst, r0 + 1U, ge1, go1, m16, m128);
        StoreNzEvenOddVf(kbNzDst, r0, ke0, ko0, m16, m128);
        StoreNzEvenOddVf(kbNzDst, r0 + 1U, ke1, ko1, m16, m128);
    }
    if ((clen & 1U) != 0U) {
        const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
        const uint32_t off0 = r0 * 128U;
        RegTensor<float> ve0, vo0, ke0, ko0, ge0, go0, bt0, bg0;
        LoadEvenOddVf(vSrc + off0, ve0, vo0, m16);
        LoadEvenOddVf(kSrc + off0, ke0, ko0, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bt0, betaPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bg0, bgPtr + r0);
        Mul(ve0, ve0, bt0, m64); Mul(vo0, vo0, bt0, m64);
        Mul(ge0, ke0, bg0, m64); Mul(go0, ko0, bg0, m64);
        Mul(ke0, ke0, bt0, m64); Mul(ko0, ko0, bt0, m64);
        StoreNzEvenOddVf(vbNzDst, r0, ve0, vo0, m16, m128);
        StoreNzEvenOddVf(kbgNzDst, r0, ge0, go0, m16, m128);
        StoreNzEvenOddVf(kbNzDst, r0, ke0, ko0, m16, m128);
    }
    if (clen < 32U) {
        RegTensor<float> z;
        Duplicate(z, 0.0f, m64);
        for (uint16_t r = static_cast<uint16_t>(clen); r < static_cast<uint16_t>(32); ++r) {
            StoreNzEvenOddVf(vbNzDst, r, z, z, m16, m128);
            StoreNzEvenOddVf(kbgNzDst, r, z, z, m16, m128);
            StoreNzEvenOddVf(kbNzDst, r, z, z, m16, m128);
        }
    }
}

// V9 Fused B+C Stage 3B: Per-head dq_hv + dk_partial + dgFinal (reverse cumsum).
// When directFinalizeQ=true (G==1), applies L2Norm & writes ND BF16 dqOutBf directly!
// When DirectFinalizeQ=false (G>=2), writes even/odd FP32 dq_hv to dqFpDst for symmetric pair exchange!
template <bool DirectFinalizeQ, bool UseQkL2>
__simd_vf__ inline void Stage3BFusedBCV9VF(
    __ubuf__ bfloat16_t *dqHv, __ubuf__ bfloat16_t *dkBase, __ubuf__ bfloat16_t *dkIntra,
    __ubuf__ bfloat16_t *qBf, __ubuf__ bfloat16_t *kBf, __ubuf__ float *qRstd,
    __ubuf__ float *dg0In, __ubuf__ float *dgAdaIn, __ubuf__ float *stIn,
    __ubuf__ float *dqFpDst, __ubuf__ float *dkFpDst, __ubuf__ bfloat16_t *dqOutBf,
    __ubuf__ float *dgFinal, uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<float> zero, bdotAcc;
    Duplicate(zero, 0.0f, m64);
    Duplicate(bdotAcc, 0.0f, lane0);
    RegTensor<uint32_t> zeroIdx;
    Duplicate(zeroIdx, 0U, m64);

    const uint16_t cnt = static_cast<uint16_t>(clen);
    if constexpr (!DirectFinalizeQ) {
        (void)qRstd;
        (void)dqOutBf;
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> q0, q1, a0, a1, b0, b1, p0, p1, dqDot;
            RegTensor<float> k0, k1, baseDot, intraDot, ak0, ak1, dg0, dgp;
            LoadEvenOddVf(qBf + off, q0, q1, m16);
            LoadEvenOddVf(dqHv + off, a0, a1, m16);
            LoadEvenOddVf(kBf + off, k0, k1, m16);
            Mul(p0, a0, q0, m64); Mul(p1, a1, q1, m64);
            StoreAlign(dqFpDst + off, a0, m64);
            StoreAlign(dqFpDst + off + 64U, a1, m64);
            Add(p0, p0, p1, m64); ReduceSum(dqDot, p0, m64);

            LoadEvenOddVf(dkBase + off, a0, a1, m16);
            LoadEvenOddVf(dkIntra + off, b0, b1, m16);
            Mul(p0, a0, k0, m64); Mul(p1, a1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(baseDot, p0, m64);
            Add(ak0, a0, b0, m64); Add(ak1, a1, b1, m64);
            Mul(p0, b0, k0, m64); Mul(p1, b1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(intraDot, p0, m64);
            StoreAlign(dkFpDst + off, ak0, m64);
            StoreAlign(dkFpDst + off + 64U, ak1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dg0, dg0In + r);
            Sub(dgp, dqDot, baseDot, lane0); Sub(dgp, dgp, intraDot, lane0); Add(dgp, dgp, dg0, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinal + r, dgp, lane0);
            Add(bdotAcc, bdotAcc, baseDot, lane0);
        }
    } else if constexpr (UseQkL2) {
        (void)dqFpDst;
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> q0, q1, a0, a1, b0, b1, p0, p1, dqDot, dotBrc, rs;
            RegTensor<float> k0, k1, baseDot, intraDot, ak0, ak1, dg0, dgp;
            LoadEvenOddVf(qBf + off, q0, q1, m16);
            LoadEvenOddVf(dqHv + off, a0, a1, m16);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rs, qRstd + r);
            Mul(p0, a0, q0, m64); Mul(p1, a1, q1, m64); Add(p0, p0, p1, m64); ReduceSum(dqDot, p0, m64);
            LoadEvenOddVf(kBf + off, k0, k1, m16);
            Gather(dotBrc, dqDot, zeroIdx);
            Mul(p0, q0, dotBrc, m64); Mul(p1, q1, dotBrc, m64);
            Sub(a0, a0, p0, m64); Sub(a1, a1, p1, m64);
            Mul(a0, a0, rs, m64); Mul(a1, a1, rs, m64);
            StoreNdFromEvenOddVf(dqOutBf + off, a0, a1, m16, m128);

            LoadEvenOddVf(dkBase + off, a0, a1, m16);
            LoadEvenOddVf(dkIntra + off, b0, b1, m16);
            Mul(p0, a0, k0, m64); Mul(p1, a1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(baseDot, p0, m64);
            Add(ak0, a0, b0, m64); Add(ak1, a1, b1, m64);
            Mul(p0, b0, k0, m64); Mul(p1, b1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(intraDot, p0, m64);
            StoreAlign(dkFpDst + off, ak0, m64);
            StoreAlign(dkFpDst + off + 64U, ak1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dg0, dg0In + r);
            Sub(dgp, dqDot, baseDot, lane0); Sub(dgp, dgp, intraDot, lane0); Add(dgp, dgp, dg0, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinal + r, dgp, lane0);
            Add(bdotAcc, bdotAcc, baseDot, lane0);
        }
    } else {
        (void)dqFpDst;
        (void)qRstd;
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> q0, q1, a0, a1, b0, b1, p0, p1, dqDot;
            LoadEvenOddVf(qBf + off, q0, q1, m16);
            LoadEvenOddVf(dqHv + off, a0, a1, m16);
            Mul(p0, a0, q0, m64); Mul(p1, a1, q1, m64); Add(p0, p0, p1, m64); ReduceSum(dqDot, p0, m64);
            StoreNdFromEvenOddVf(dqOutBf + off, a0, a1, m16, m128);

            RegTensor<float> k0, k1, baseDot, intraDot, ak0, ak1, dg0, dgp;
            LoadEvenOddVf(kBf + off, k0, k1, m16);
            LoadEvenOddVf(dkBase + off, a0, a1, m16);
            LoadEvenOddVf(dkIntra + off, b0, b1, m16);
            Mul(p0, a0, k0, m64); Mul(p1, a1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(baseDot, p0, m64);
            Mul(p0, b0, k0, m64); Mul(p1, b1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(intraDot, p0, m64);
            Add(ak0, a0, b0, m64); Add(ak1, a1, b1, m64);
            StoreAlign(dkFpDst + off, ak0, m64);
            StoreAlign(dkFpDst + off + 64U, ak1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dg0, dg0In + r);
            Sub(dgp, dqDot, baseDot, lane0); Sub(dgp, dgp, intraDot, lane0); Add(dgp, dgp, dg0, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinal + r, dgp, lane0);
            Add(bdotAcc, bdotAcc, baseDot, lane0);
        }
    }
    if (cnt < static_cast<uint16_t>(32)) {
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            if constexpr (DirectFinalizeQ) {
                StoreNdFromEvenOddVf(dqOutBf + static_cast<uint32_t>(r) * 128U, zero, zero, m16, m128);
            }
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinal + r, zero, lane0);
        }
    }
    RegTensor<float> st, tail;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(st, stIn);
    Add(tail, st, bdotAcc, lane0);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dgFinal + 32, tail, lane0);

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    uint32_t n32 = 32;
    MaskReg m32 = UpdateMask<float>(n32);
    uint32_t nValid = clen;
    MaskReg mValid = UpdateMask<float>(nValid);
    RegTensor<int32_t> laneIdx;
    Arange<int32_t, IndexOrder::INCREASE_ORDER>(laneIdx, 0);
    MaskReg mLast;
    CompareScalar<int32_t, CMPMODE::EQ>(mLast, laneIdx, static_cast<int32_t>(clen - 1U), m32);
    ReverseCumsum32Callee(dgFinal, dgAdaIn, clen, m32, mValid, laneIdx, mLast, zero);
}

// V9 Symmetric Pair Reduce + Optional L2Norm + BF16 ND Output (used by BOTH sub0 for dq and sub1 for dk!)
template <bool UseQkL2>
__simd_vf__ inline void ReducePairAndL2NormV9VF(
    __ubuf__ float *acc0, __ubuf__ float *acc1, __ubuf__ bfloat16_t *xBf,
    __ubuf__ float *rstd, __ubuf__ bfloat16_t *outBf, uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<uint32_t> zeroIdx;
    Duplicate(zeroIdx, 0U, m64);
    const uint16_t cnt = static_cast<uint16_t>(clen);
    if constexpr (UseQkL2) {
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> a0, a1, b0, b1, x0, x1, p0, p1, dot, dotBrc, rs;
            LoadAlign(a0, acc0 + off); LoadAlign(a1, acc0 + off + 64U);
            LoadAlign(b0, acc1 + off); LoadAlign(b1, acc1 + off + 64U);
            LoadEvenOddVf(xBf + off, x0, x1, m16);
            Add(a0, a0, b0, m64); Add(a1, a1, b1, m64);
            Mul(p0, a0, x0, m64); Mul(p1, a1, x1, m64); Add(p0, p0, p1, m64); ReduceSum(dot, p0, m64);
            Gather(dotBrc, dot, zeroIdx);
            Mul(p0, x0, dotBrc, m64); Mul(p1, x1, dotBrc, m64);
            Sub(a0, a0, p0, m64); Sub(a1, a1, p1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rs, rstd + r);
            Mul(a0, a0, rs, m64); Mul(a1, a1, rs, m64);
            StoreNdFromEvenOddVf(outBf + off, a0, a1, m16, m128);
        }
    } else {
        (void)xBf;
        (void)rstd;
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> a0, a1, b0, b1;
            LoadAlign(a0, acc0 + off); LoadAlign(a1, acc0 + off + 64U);
            LoadAlign(b0, acc1 + off); LoadAlign(b1, acc1 + off + 64U);
            Add(a0, a0, b0, m64); Add(a1, a1, b1, m64);
            StoreNdFromEvenOddVf(outBf + off, a0, a1, m16, m128);
        }
    }
    if (cnt < static_cast<uint16_t>(32)) {
        RegTensor<float> zero;
        Duplicate(zero, 0.0f, m64);
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            StoreNdFromEvenOddVf(outBf + static_cast<uint32_t>(r) * 128U, zero, zero, m16, m128);
        }
    }
}

// V11a-fix: Hardware-vectorized 128x128 BF16 ND <-> Tight NZ (stride = 128 blocks = 2048 bf16)
// Eliminates 16,384 scalar loop iterations (~160 us -> < 0.3 us per state load/store!)
__simd_vf__ inline void Nd128ToNz128NoTransVF(__ubuf__ bfloat16_t *nzDst, __ubuf__ bfloat16_t *ndSrc)
{
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    for (uint16_t r = 0; r < static_cast<uint16_t>(128); ++r) {
        RegTensor<bfloat16_t> row;
        LoadAlign(row, ndSrc + static_cast<uint32_t>(r) * 128U);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(nzDst + static_cast<uint32_t>(r) * 16U, row, 128U, m128);
    }
}

__simd_vf__ inline void Nz128ToNd128NoTransVF(__ubuf__ bfloat16_t *ndDst, __ubuf__ bfloat16_t *nzSrc)
{
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    for (uint16_t r = 0; r < static_cast<uint16_t>(128); ++r) {
        RegTensor<bfloat16_t> row;
        LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(row, nzSrc + static_cast<uint32_t>(r) * 16U, 128U, m128);
        StoreAlign<bfloat16_t, StoreDist::DIST_NORM_B16>(ndDst + static_cast<uint32_t>(r) * 128U, row, m128);
    }
}

// V11a-fix: Branch-free Multi-G (ALL G in [1, 16]) Accumulate & Finalize VFs!
// Zero runtime branches inside the 32-row hot loop -> full compiler software pipelining!
__simd_vf__ inline void ReducePairStoreAccV11VF(
    __ubuf__ float *acc0, __ubuf__ float *peerAcc, uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    const uint16_t cnt = static_cast<uint16_t>(clen);
    for (uint16_t r = 0; r < cnt; ++r) {
        const uint32_t off = static_cast<uint32_t>(r) * 128U;
        RegTensor<float> a0, a1, b0, b1;
        LoadAlign(a0, acc0 + off); LoadAlign(a1, acc0 + off + 64U);
        LoadAlign(b0, peerAcc + off); LoadAlign(b1, peerAcc + off + 64U);
        Add(a0, a0, b0, m64); Add(a1, a1, b1, m64);
        StoreAlign(acc0 + off, a0, m64); StoreAlign(acc0 + off + 64U, a1, m64);
    }
}

__simd_vf__ inline void AccumPairStoreAccV11VF(
    __ubuf__ float *acc0, __ubuf__ float *peerAcc, __ubuf__ float *prevAcc, uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    const uint16_t cnt = static_cast<uint16_t>(clen);
    for (uint16_t r = 0; r < cnt; ++r) {
        const uint32_t off = static_cast<uint32_t>(r) * 128U;
        RegTensor<float> a0, a1, b0, b1, p0, p1;
        LoadAlign(a0, acc0 + off); LoadAlign(a1, acc0 + off + 64U);
        LoadAlign(b0, peerAcc + off); LoadAlign(b1, peerAcc + off + 64U);
        LoadAlign(p0, prevAcc + off); LoadAlign(p1, prevAcc + off + 64U);
        Add(a0, a0, b0, m64); Add(a1, a1, b1, m64);
        Add(a0, a0, p0, m64); Add(a1, a1, p1, m64);
        StoreAlign(acc0 + off, a0, m64); StoreAlign(acc0 + off + 64U, a1, m64);
    }
}

template <bool UseQkL2>
__simd_vf__ inline void AccumPairFinalizeV11VF(
    __ubuf__ float *acc0, __ubuf__ float *peerAcc, __ubuf__ float *prevAcc,
    __ubuf__ bfloat16_t *xBf, __ubuf__ float *rstd, __ubuf__ bfloat16_t *outBf,
    uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<uint32_t> zeroIdx;
    Duplicate(zeroIdx, 0U, m64);
    const uint16_t cnt = static_cast<uint16_t>(clen);
    if constexpr (UseQkL2) {
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> a0, a1, b0, b1, p0, p1, x0, x1, q0, q1, dot, dotBrc, rs;
            LoadAlign(a0, acc0 + off); LoadAlign(a1, acc0 + off + 64U);
            LoadAlign(b0, peerAcc + off); LoadAlign(b1, peerAcc + off + 64U);
            LoadAlign(p0, prevAcc + off); LoadAlign(p1, prevAcc + off + 64U);
            LoadEvenOddVf(xBf + off, x0, x1, m16);
            Add(a0, a0, b0, m64); Add(a1, a1, b1, m64);
            Add(a0, a0, p0, m64); Add(a1, a1, p1, m64);
            Mul(q0, a0, x0, m64); Mul(q1, a1, x1, m64); Add(q0, q0, q1, m64); ReduceSum(dot, q0, m64);
            Gather(dotBrc, dot, zeroIdx);
            Mul(q0, x0, dotBrc, m64); Mul(q1, x1, dotBrc, m64);
            Sub(a0, a0, q0, m64); Sub(a1, a1, q1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rs, rstd + r);
            Mul(a0, a0, rs, m64); Mul(a1, a1, rs, m64);
            StoreNdFromEvenOddVf(outBf + off, a0, a1, m16, m128);
        }
    } else {
        (void)xBf;
        (void)rstd;
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> a0, a1, b0, b1, p0, p1;
            LoadAlign(a0, acc0 + off); LoadAlign(a1, acc0 + off + 64U);
            LoadAlign(b0, peerAcc + off); LoadAlign(b1, peerAcc + off + 64U);
            LoadAlign(p0, prevAcc + off); LoadAlign(p1, prevAcc + off + 64U);
            Add(a0, a0, b0, m64); Add(a1, a1, b1, m64);
            Add(a0, a0, p0, m64); Add(a1, a1, p1, m64);
            StoreNdFromEvenOddVf(outBf + off, a0, a1, m16, m128);
        }
    }
    if (cnt < static_cast<uint16_t>(32)) {
        RegTensor<float> zero;
        Duplicate(zero, 0.0f, m64);
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            StoreNdFromEvenOddVf(outBf + static_cast<uint32_t>(r) * 128U, zero, zero, m16, m128);
        }
    }
}

template <bool UseQkL2>
__simd_vf__ inline void AccumSingleFinalizeV11VF(
    __ubuf__ float *acc0, __ubuf__ float *prevAcc,
    __ubuf__ bfloat16_t *xBf, __ubuf__ float *rstd, __ubuf__ bfloat16_t *outBf,
    uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<uint32_t> zeroIdx;
    Duplicate(zeroIdx, 0U, m64);
    const uint16_t cnt = static_cast<uint16_t>(clen);
    if constexpr (UseQkL2) {
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> a0, a1, p0, p1, x0, x1, q0, q1, dot, dotBrc, rs;
            LoadAlign(a0, acc0 + off); LoadAlign(a1, acc0 + off + 64U);
            LoadAlign(p0, prevAcc + off); LoadAlign(p1, prevAcc + off + 64U);
            LoadEvenOddVf(xBf + off, x0, x1, m16);
            Add(a0, a0, p0, m64); Add(a1, a1, p1, m64);
            Mul(q0, a0, x0, m64); Mul(q1, a1, x1, m64); Add(q0, q0, q1, m64); ReduceSum(dot, q0, m64);
            Gather(dotBrc, dot, zeroIdx);
            Mul(q0, x0, dotBrc, m64); Mul(q1, x1, dotBrc, m64);
            Sub(a0, a0, q0, m64); Sub(a1, a1, q1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rs, rstd + r);
            Mul(a0, a0, rs, m64); Mul(a1, a1, rs, m64);
            StoreNdFromEvenOddVf(outBf + off, a0, a1, m16, m128);
        }
    } else {
        (void)xBf;
        (void)rstd;
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> a0, a1, p0, p1;
            LoadAlign(a0, acc0 + off); LoadAlign(a1, acc0 + off + 64U);
            LoadAlign(p0, prevAcc + off); LoadAlign(p1, prevAcc + off + 64U);
            Add(a0, a0, p0, m64); Add(a1, a1, p1, m64);
            StoreNdFromEvenOddVf(outBf + off, a0, a1, m16, m128);
        }
    }
    if (cnt < static_cast<uint16_t>(32)) {
        RegTensor<float> zero;
        Duplicate(zero, 0.0f, m64);
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            StoreNdFromEvenOddVf(outBf + static_cast<uint32_t>(r) * 128U, zero, zero, m16, m128);
        }
    }
}

// =========================================================================
// FlashGdnGrad V13 Extensions:
//   1. Contiguous BNSD scalar load/store (BF16/FP32 -> FP32[32] & inverse)
//   2. Fused L2NormRows128VF (ND + rstd + optional Padded NZ in one pass)
//   3. ComputeFlashGateScalarsVF (softplus + 32-lane prefix cumsum + gate/beta derivs)
//   4. ComputeCachedScalarsVF (disable_recompute=1 zero-recompute scalar unpack)
//   5. ApplyGateGradAndAccumVF (dg_out = dg_step * gate_deriv + dA_log / ddt_bias accum)
//   6. Fp32TightNz <-> Even/Odd FP32 StateF + BF16 StateB (bit-exact FP32 states!)
//   7. FP32 cache row/mat -> BF16 ND (+ optional Padded NZ) converters
//   8. Stage3CSingleFlashV12VF (zero-branch Stage3C using precomputed betaDeriv)
// =========================================================================

__aicore__ inline void ConvertContigScalarToFp32VF(__ubuf__ float *dst, __ubuf__ uint8_t *srcRaw,
                                                   uint32_t clen, bool isFp32)
{
    __VEC_SCOPE__
    {
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        uint32_t nValid = clen;
        MaskReg mValid = UpdateMask<float>(nValid);
        RegTensor<float> v, zero;
        Duplicate(zero, 0.0f, m32);
        if (isFp32) {
            LoadAlign(v, reinterpret_cast<__ubuf__ float *>(srcRaw));
        } else {
            RegTensor<bfloat16_t> b;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(b, reinterpret_cast<__ubuf__ bfloat16_t *>(srcRaw));
            Cast<float, bfloat16_t, kCastB162B32>(v, b, m32);
        }
        Select(v, v, zero, mValid);
        StoreAlign(dst, v, m32);
    }
}

__aicore__ inline void ConvertFp32ToContigScalarVF(__ubuf__ uint8_t *dstRaw, __ubuf__ float *src,
                                                   uint32_t clen, bool isFp32)
{
    __VEC_SCOPE__
    {
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        uint32_t nValid = clen;
        MaskReg mValid = UpdateMask<float>(nValid);
        RegTensor<float> v, zero;
        Duplicate(zero, 0.0f, m32);
        LoadAlign(v, src);
        Select(v, v, zero, mValid);
        if (isFp32) {
            StoreAlign(reinterpret_cast<__ubuf__ float *>(dstRaw), v, m32);
        } else {
            RegTensor<bfloat16_t> b;
            Cast<bfloat16_t, float, kCastB322B16>(b, v, m32);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(reinterpret_cast<__ubuf__ bfloat16_t *>(dstRaw), b, m32);
        }
    }
}

// In-kernel forward L2Norm for raw Q/K: rstd = rsqrt(sum(x^2) + 1e-6), x_hat = (x * rstd).to(bf16).
// Safe when dstNd aliases src. Optionally also writes Padded NZ [32, 128] in the same pass!
__simd_vf__ inline void L2NormRows128VF(__ubuf__ bfloat16_t *src, __ubuf__ bfloat16_t *dstNd,
                                        __ubuf__ float *rstdOut, __ubuf__ bfloat16_t *dstNz,
                                        uint32_t clen, bool writePaddedNz)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<float> one, zero;
    Duplicate(one, 1.0f, lane0);
    Duplicate(zero, 0.0f, m64);
    RegTensor<uint32_t> zeroIdx;
    Duplicate(zeroIdx, 0U, m64);

    const uint16_t cnt = static_cast<uint16_t>(clen);
    for (uint16_t r = 0; r < cnt; ++r) {
        const uint32_t off = static_cast<uint32_t>(r) * 128U;
        RegTensor<float> e, o, p0, p1, sum, norm, rs, rsBrc;
        LoadEvenOddVf(src + off, e, o, m16);
        Mul(p0, e, e, m64);
        Mul(p1, o, o, m64);
        Add(p0, p0, p1, m64);
        ReduceSum(sum, p0, m64);
        Adds(sum, sum, kL2NormEps, lane0);
        Sqrt(norm, sum, lane0);
        Div(rs, one, norm, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdOut + r, rs, lane0);
        Gather(rsBrc, rs, zeroIdx);
        Mul(e, e, rsBrc, m64);
        Mul(o, o, rsBrc, m64);
        StoreNdFromEvenOddVf(dstNd + off, e, o, m16, m128);
        if (writePaddedNz) {
            StoreNzEvenOddVf(dstNz, r, e, o, m16, m128);
        }
    }
    if (cnt < static_cast<uint16_t>(32)) {
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdOut + r, zero, lane0);
            StoreNdFromEvenOddVf(dstNd + static_cast<uint32_t>(r) * 128U, zero, zero, m16, m128);
            if (writePaddedNz) {
                StoreNzEvenOddVf(dstNz, r, zero, zero, m16, m128);
            }
        }
    }
}

// Convert BF16 ND [32, 128] -> Padded NZ [32, 128] (with tail zeroing)
__simd_vf__ inline void Nd32x128ToPaddedNzBf16VF(__ubuf__ bfloat16_t *srcNd, __ubuf__ bfloat16_t *dstNz, uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    const uint16_t cnt = static_cast<uint16_t>(clen);
    for (uint16_t r = 0; r < cnt; ++r) {
        RegTensor<float> e, o;
        LoadEvenOddVf(srcNd + static_cast<uint32_t>(r) * 128U, e, o, m16);
        StoreNzEvenOddVf(dstNz, r, e, o, m16, m128);
    }
    if (cnt < static_cast<uint16_t>(32)) {
        RegTensor<float> z;
        Duplicate(z, 0.0f, m64);
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            StoreNzEvenOddVf(dstNz, r, z, z, m16, m128);
        }
    }
}

// V17 FusedBC Recomp: single-pass BF16 ND v_new [32, 128] -> BOTH Vnew (padded NZ) AND Vdec (padded NZ)!
__simd_vf__ inline void PackVnewAndScaleVdecToPaddedNzVF(__ubuf__ bfloat16_t *vNewNd, __ubuf__ float *decayPtr,
                                                         __ubuf__ bfloat16_t *vNewNzDst, __ubuf__ bfloat16_t *vDecNzDst,
                                                         uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);
    for (uint16_t rp = 0; rp < fullPairs; ++rp) {
        const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
        const uint32_t off0 = r0 * 128U;
        const uint32_t off1 = off0 + 128U;
        RegTensor<bfloat16_t> raw0, raw1;
        RegTensor<float> e0, o0, e1, o1, d0, d1;
        LoadAlign(raw0, vNewNd + off0);
        LoadAlign(raw1, vNewNd + off1);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(vNewNzDst + r0 * 16U, raw0, kNz32BlkStride, m128);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(vNewNzDst + (r0 + 1U) * 16U, raw1, kNz32BlkStride, m128);
        Cast<float, bfloat16_t, kCastB162B32>(e0, raw0, m16);
        Cast<float, bfloat16_t, kCastB162B32Hi>(o0, raw0, m16);
        Cast<float, bfloat16_t, kCastB162B32>(e1, raw1, m16);
        Cast<float, bfloat16_t, kCastB162B32Hi>(o1, raw1, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(d0, decayPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(d1, decayPtr + r0 + 1U);
        Mul(e0, e0, d0, m64); Mul(o0, o0, d0, m64);
        Mul(e1, e1, d1, m64); Mul(o1, o1, d1, m64);
        StoreNzEvenOddVf(vDecNzDst, r0, e0, o0, m16, m128);
        StoreNzEvenOddVf(vDecNzDst, r0 + 1U, e1, o1, m16, m128);
    }
    if ((clen & 1U) != 0U) {
        const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
        RegTensor<bfloat16_t> raw0;
        RegTensor<float> e0, o0, d0;
        LoadAlign(raw0, vNewNd + r0 * 128U);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(vNewNzDst + r0 * 16U, raw0, kNz32BlkStride, m128);
        Cast<float, bfloat16_t, kCastB162B32>(e0, raw0, m16);
        Cast<float, bfloat16_t, kCastB162B32Hi>(o0, raw0, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(d0, decayPtr + r0);
        Mul(e0, e0, d0, m64); Mul(o0, o0, d0, m64);
        StoreNzEvenOddVf(vDecNzDst, r0, e0, o0, m16, m128);
    }
    if (clen < 32U) {
        RegTensor<float> z;
        Duplicate(z, 0.0f, m64);
        for (uint16_t r = static_cast<uint16_t>(clen); r < static_cast<uint16_t>(32); ++r) {
            StoreNzEvenOddVf(vNewNzDst, r, z, z, m16, m128);
            StoreNzEvenOddVf(vDecNzDst, r, z, z, m16, m128);
        }
    }
}

// Convert full [128, 128] FP32 state split across two 32 KiB UB halves (half0 = rows 0..63, half1 = rows 64..127)
// into Tight NZ BF16 [128, 128] inside half1!
// V15 ZERO Bank Conflict: packs BF16 rows with odd stride=9 blocks (144 bf16 = 288 B/row, 36,864 B <= kUbBC_A2 - kUbBC_DkBase),
// then Pass 2 gathers 8 rows per panel with bank-conflict-free DATA_BLOCK_COPY(stride=9) and contiguous 256B stores!
__simd_vf__ inline void CastFp32TwoHalvesToTightNzBf16VF(__ubuf__ bfloat16_t *dstTightNzAndHalf1,
                                                         __ubuf__ float *half0AndTmpBf36K)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    __ubuf__ float *half1Fp = reinterpret_cast<__ubuf__ float *>(dstTightNzAndHalf1);
    __ubuf__ bfloat16_t *tmpBf = reinterpret_cast<__ubuf__ bfloat16_t *>(half0AndTmpBf36K);
    constexpr uint32_t kPadRowBf = 144U;  // 9 blocks * 16 bf16 (odd stride -> 0 bank conflict!)
    constexpr uint16_t kPadBlkStride = 9U;

    // Pass 1a: In-place rows 0..63 FP32 [32 KiB] -> Padded BF16 [r * 288 B] (r*288+256 <= (r+1)*512, 100% hazard-free!)
    for (uint16_t r = 0; r < static_cast<uint16_t>(64); ++r) {
        const uint32_t srcOff = static_cast<uint32_t>(r) * 128U;
        const uint32_t dstOff = static_cast<uint32_t>(r) * kPadRowBf;
        RegTensor<float> f0, f1;
        RegTensor<bfloat16_t> b0, b1;
        LoadAlign(f0, half0AndTmpBf36K + srcOff);
        LoadAlign(f1, half0AndTmpBf36K + srcOff + 64U);
        Cast<bfloat16_t, float, kCastB322B16>(b0, f0, m64);
        Cast<bfloat16_t, float, kCastB322B16>(b1, f1, m64);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(tmpBf + dstOff, b0, m64);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(tmpBf + dstOff + 64U, b1, m64);
    }
    // Pass 1b: Rows 64..127 FP32 [32 KiB in half1] -> Padded BF16 [(64 + r) * 288 B]
    for (uint16_t r = 0; r < static_cast<uint16_t>(64); ++r) {
        const uint32_t srcOff = static_cast<uint32_t>(r) * 128U;
        const uint32_t dstOff = static_cast<uint32_t>(64U + r) * kPadRowBf;
        RegTensor<float> f0, f1;
        RegTensor<bfloat16_t> b0, b1;
        LoadAlign(f0, half1Fp + srcOff);
        LoadAlign(f1, half1Fp + srcOff + 64U);
        Cast<bfloat16_t, float, kCastB322B16>(b0, f0, m64);
        Cast<bfloat16_t, float, kCastB322B16>(b1, f1, m64);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(tmpBf + dstOff, b0, m64);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(tmpBf + dstOff + 64U, b1, m64);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    // Pass 2: 0-bank-conflict gather (stride=9 blocks) + contiguous 256B store into Tight NZ [8 panels x 128 rows x 16 bf16]!
    for (uint16_t p = 0; p < static_cast<uint16_t>(8); ++p) {
        const uint32_t panelSrcOff = static_cast<uint32_t>(p) * 16U;
        const uint32_t panelDstOff = static_cast<uint32_t>(p) * 2048U;
        for (uint16_t rb = 0; rb < static_cast<uint16_t>(16); ++rb) {
            const uint32_t r0 = static_cast<uint32_t>(rb) * 8U;
            RegTensor<bfloat16_t> col8;
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
                col8, tmpBf + r0 * kPadRowBf + panelSrcOff, kPadBlkStride, m128);
            StoreAlign<bfloat16_t, StoreDist::DIST_NORM_B16>(
                dstTightNzAndHalf1 + panelDstOff + r0 * 16U, col8, m128);
        }
    }
}

// V16 FUSED CastFp32TwoHalvesToTightNz + StateTerm4Way (ZERO 32 KiB H_nz re-read + ZERO bank conflict!):
// Pass 1: FP32 [128, 128] (half0 + half1) -> odd-stride=9 padded BF16 (36 KiB <= kUbBC_A2 - kUbBC_DkBase).
// Pass 2: 0-bank-conflict DATA_BLOCK_COPY(stride=9) -> Tight NZ H_nz in half1, simultaneously computing
//         4-way FP32 dot product sum(H_nz * dH_nz) * g_exp[clen-1] directly from registers!
__simd_vf__ inline void CastFp32TwoHalvesToTightNzAndStateTermVF(
    __ubuf__ bfloat16_t *dstTightNzAndHalf1, __ubuf__ float *half0AndTmpBf36K,
    __ubuf__ bfloat16_t *dhTightNz, __ubuf__ float *gExpPtr, __ubuf__ float *outStateTerm, uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    __ubuf__ float *half1Fp = reinterpret_cast<__ubuf__ float *>(dstTightNzAndHalf1);
    __ubuf__ bfloat16_t *tmpBf = reinterpret_cast<__ubuf__ bfloat16_t *>(half0AndTmpBf36K);
    constexpr uint32_t kPadRowBf = 144U;
    constexpr uint16_t kPadBlkStride = 9U;

    for (uint16_t r = 0; r < static_cast<uint16_t>(64); ++r) {
        const uint32_t srcOff = static_cast<uint32_t>(r) * 128U;
        const uint32_t dstOff = static_cast<uint32_t>(r) * kPadRowBf;
        RegTensor<float> f0, f1;
        RegTensor<bfloat16_t> b0, b1;
        LoadAlign(f0, half0AndTmpBf36K + srcOff);
        LoadAlign(f1, half0AndTmpBf36K + srcOff + 64U);
        Cast<bfloat16_t, float, kCastB322B16>(b0, f0, m64);
        Cast<bfloat16_t, float, kCastB322B16>(b1, f1, m64);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(tmpBf + dstOff, b0, m64);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(tmpBf + dstOff + 64U, b1, m64);
    }
    for (uint16_t r = 0; r < static_cast<uint16_t>(64); ++r) {
        const uint32_t srcOff = static_cast<uint32_t>(r) * 128U;
        const uint32_t dstOff = static_cast<uint32_t>(64U + r) * kPadRowBf;
        RegTensor<float> f0, f1;
        RegTensor<bfloat16_t> b0, b1;
        LoadAlign(f0, half1Fp + srcOff);
        LoadAlign(f1, half1Fp + srcOff + 64U);
        Cast<bfloat16_t, float, kCastB322B16>(b0, f0, m64);
        Cast<bfloat16_t, float, kCastB322B16>(b1, f1, m64);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(tmpBf + dstOff, b0, m64);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(tmpBf + dstOff + 64U, b1, m64);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<float> acc0, acc1, acc2, acc3;
    Duplicate(acc0, 0.0f, m64); Duplicate(acc1, 0.0f, m64);
    Duplicate(acc2, 0.0f, m64); Duplicate(acc3, 0.0f, m64);
    for (uint16_t p = 0; p < static_cast<uint16_t>(8); ++p) {
        const uint32_t panelSrcOff = static_cast<uint32_t>(p) * 16U;
        const uint32_t panelDstOff = static_cast<uint32_t>(p) * 2048U;
        for (uint16_t rp = 0; rp < static_cast<uint16_t>(8); ++rp) {
            const uint32_t r0 = static_cast<uint32_t>(rp) * 16U;
            const uint32_t nzOff0 = panelDstOff + r0 * 16U;
            const uint32_t nzOff1 = nzOff0 + 128U;
            RegTensor<bfloat16_t> col0, col1;
            RegTensor<float> h0, h1, h2, h3, d0, d1, d2, d3, p0, p1, p2, p3;
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
                col0, tmpBf + r0 * kPadRowBf + panelSrcOff, kPadBlkStride, m128);
            LoadAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
                col1, tmpBf + (r0 + 8U) * kPadRowBf + panelSrcOff, kPadBlkStride, m128);
            StoreAlign<bfloat16_t, StoreDist::DIST_NORM_B16>(dstTightNzAndHalf1 + nzOff0, col0, m128);
            StoreAlign<bfloat16_t, StoreDist::DIST_NORM_B16>(dstTightNzAndHalf1 + nzOff1, col1, m128);
            Cast<float, bfloat16_t, kCastB162B32>(h0, col0, m16);
            Cast<float, bfloat16_t, kCastB162B32Hi>(h1, col0, m16);
            Cast<float, bfloat16_t, kCastB162B32>(h2, col1, m16);
            Cast<float, bfloat16_t, kCastB162B32Hi>(h3, col1, m16);
            LoadEvenOddVf(dhTightNz + nzOff0, d0, d1, m16);
            LoadEvenOddVf(dhTightNz + nzOff1, d2, d3, m16);
            Mul(p0, h0, d0, m64); Mul(p1, h1, d1, m64);
            Mul(p2, h2, d2, m64); Mul(p3, h3, d3, m64);
            Add(acc0, acc0, p0, m64); Add(acc1, acc1, p1, m64);
            Add(acc2, acc2, p2, m64); Add(acc3, acc3, p3, m64);
        }
    }
    Add(acc0, acc0, acc1, m64);
    Add(acc2, acc2, acc3, m64);
    Add(acc0, acc0, acc2, m64);
    RegTensor<float> total, glast;
    ReduceSum(total, acc0, m64);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(glast, gExpPtr + (clen - 1U));
    Mul(total, total, glast, lane0);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(outStateTerm, total, lane0);
}

// Convert FP32 ND [32, 128] -> BF16 ND [32, 128] + optional Padded NZ [32, 128] (Gather-free 2-pass, 5x faster!)
__simd_vf__ inline void CastFp32Rows128ToBf16VF(__ubuf__ float *srcFp, __ubuf__ bfloat16_t *dstNd,
                                                __ubuf__ bfloat16_t *dstNz, uint32_t clen, bool writePaddedNz)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);

    const uint16_t cnt = static_cast<uint16_t>(clen);
    for (uint16_t r = 0; r < cnt; ++r) {
        const uint32_t off = static_cast<uint32_t>(r) * 128U;
        RegTensor<float> f0, f1;
        RegTensor<bfloat16_t> b0, b1;
        LoadAlign(f0, srcFp + off);
        LoadAlign(f1, srcFp + off + 64U);
        Cast<bfloat16_t, float, kCastB322B16>(b0, f0, m64);
        Cast<bfloat16_t, float, kCastB322B16>(b1, f1, m64);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstNd + off, b0, m64);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstNd + off + 64U, b1, m64);
    }
    if (cnt < static_cast<uint16_t>(32)) {
        RegTensor<float> z;
        RegTensor<bfloat16_t> bz;
        Duplicate(z, 0.0f, m64);
        Cast<bfloat16_t, float, kCastB322B16>(bz, z, m64);
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstNd + off, bz, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstNd + off + 64U, bz, m64);
        }
    }
    if (writePaddedNz) {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        for (uint16_t r = 0; r < static_cast<uint16_t>(32); ++r) {
            RegTensor<bfloat16_t> rowBf;
            LoadAlign(rowBf, dstNd + static_cast<uint32_t>(r) * 128U);
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
                dstNz + static_cast<uint32_t>(r) * 16U, rowBf, kNz32BlkStride, m128);
        }
    }
}

// Scale BF16 ND [32, 128] by cached FP32 rstd[r] -> BF16 ND [32, 128] (in-place safe!) + optional Padded NZ [32, 128].
// Single-pass 2-row interleaved LoadEvenOddVf + compile-time WritePaddedNz (ZERO runtime branch in __simd_vf__!).
template <bool WritePaddedNz>
__simd_vf__ inline void ScaleBf16Rows128ToNdAndNzVF(__ubuf__ bfloat16_t *srcBf, __ubuf__ float *rstdFp,
                                                    __ubuf__ bfloat16_t *dstNd, __ubuf__ bfloat16_t *dstNz,
                                                    uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);
    for (uint16_t rp = 0; rp < fullPairs; ++rp) {
        const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
        const uint32_t off0 = r0 * 128U;
        const uint32_t off1 = off0 + 128U;
        RegTensor<float> e0, o0, e1, o1, s0, s1;
        LoadEvenOddVf(srcBf + off0, e0, o0, m16);
        LoadEvenOddVf(srcBf + off1, e1, o1, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(s0, rstdFp + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(s1, rstdFp + r0 + 1U);
        Mul(e0, e0, s0, m64); Mul(o0, o0, s0, m64);
        Mul(e1, e1, s1, m64); Mul(o1, o1, s1, m64);
        RegTensor<bfloat16_t> lo0, hi0, lo1, hi1;
        Cast<bfloat16_t, float, kCastB322B16>(lo0, e0, m16);
        Cast<bfloat16_t, float, kCastB322B16Hi>(hi0, o0, m16);
        Cast<bfloat16_t, float, kCastB322B16>(lo1, e1, m16);
        Cast<bfloat16_t, float, kCastB322B16Hi>(hi1, o1, m16);
        Or((RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)hi0, m16);
        Or((RegTensor<uint16_t> &)lo1, (RegTensor<uint16_t> &)lo1, (RegTensor<uint16_t> &)hi1, m16);
        StoreAlign<bfloat16_t, StoreDist::DIST_NORM_B16>(dstNd + off0, lo0, m128);
        StoreAlign<bfloat16_t, StoreDist::DIST_NORM_B16>(dstNd + off1, lo1, m128);
        if constexpr (WritePaddedNz) {
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(dstNz + r0 * 16U, lo0, kNz32BlkStride, m128);
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(dstNz + (r0 + 1U) * 16U, lo1, kNz32BlkStride, m128);
        }
    }
    if ((clen & 1U) != 0U) {
        const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
        const uint32_t off0 = r0 * 128U;
        RegTensor<float> e0, o0, s0;
        LoadEvenOddVf(srcBf + off0, e0, o0, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(s0, rstdFp + r0);
        Mul(e0, e0, s0, m64); Mul(o0, o0, s0, m64);
        RegTensor<bfloat16_t> lo0, hi0;
        Cast<bfloat16_t, float, kCastB322B16>(lo0, e0, m16);
        Cast<bfloat16_t, float, kCastB322B16Hi>(hi0, o0, m16);
        Or((RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)hi0, m16);
        StoreAlign<bfloat16_t, StoreDist::DIST_NORM_B16>(dstNd + off0, lo0, m128);
        if constexpr (WritePaddedNz) {
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(dstNz + r0 * 16U, lo0, kNz32BlkStride, m128);
        }
    }
    if (clen < 32U) {
        RegTensor<float> z;
        Duplicate(z, 0.0f, m64);
        for (uint16_t r = static_cast<uint16_t>(clen); r < static_cast<uint16_t>(32); ++r) {
            StoreNdFromEvenOddVf(dstNd + static_cast<uint32_t>(r) * 128U, z, z, m16, m128);
            if constexpr (WritePaddedNz) {
                StoreNzEvenOddVf(dstNz, r, z, z, m16, m128);
            }
        }
    }
}

// Ultra-light Phase B-Lite NZ-only row scale (ZERO ND writeback, 2-row interleaved LoadEvenOddVf!)
__simd_vf__ inline void ScaleRows128ToPaddedNzOnlyVF(__ubuf__ bfloat16_t *srcBf, __ubuf__ float *rstdFp,
                                                     __ubuf__ bfloat16_t *dstNz, uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);
    for (uint16_t rp = 0; rp < fullPairs; ++rp) {
        const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
        const uint32_t off0 = r0 * 128U;
        const uint32_t off1 = off0 + 128U;
        RegTensor<float> e0, o0, e1, o1, s0, s1;
        LoadEvenOddVf(srcBf + off0, e0, o0, m16);
        LoadEvenOddVf(srcBf + off1, e1, o1, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(s0, rstdFp + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(s1, rstdFp + r0 + 1U);
        Mul(e0, e0, s0, m64); Mul(o0, o0, s0, m64);
        Mul(e1, e1, s1, m64); Mul(o1, o1, s1, m64);
        StoreNzEvenOddVf(dstNz, r0, e0, o0, m16, m128);
        StoreNzEvenOddVf(dstNz, r0 + 1U, e1, o1, m16, m128);
    }
    if ((clen & 1U) != 0U) {
        const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
        RegTensor<float> e0, o0, s0;
        LoadEvenOddVf(srcBf + r0 * 128U, e0, o0, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(s0, rstdFp + r0);
        Mul(e0, e0, s0, m64); Mul(o0, o0, s0, m64);
        StoreNzEvenOddVf(dstNz, r0, e0, o0, m16, m128);
    }
    if (clen < 32U) {
        RegTensor<float> z;
        Duplicate(z, 0.0f, m64);
        for (uint16_t r = static_cast<uint16_t>(clen); r < static_cast<uint16_t>(32); ++r) {
            StoreNzEvenOddVf(dstNz, r, z, z, m16, m128);
        }
    }
}

// Single-pass fused K_raw -> K_hat (optional ND + Padded NZ) AND K_dec (Padded NZ, bit-exact BF16 K_hat * decay)!
// Cuts UB reads in half and eliminates a whole 32x128 vector pass for sub=1 symmetric split & Phase B-Lite!
template <bool WriteNd>
__simd_vf__ inline void ScaleKAndKdecToNdNzVF(__ubuf__ bfloat16_t *kRawSrc, __ubuf__ float *kRstdFp,
                                              __ubuf__ float *decayFp, __ubuf__ bfloat16_t *kHatNdDst,
                                              __ubuf__ bfloat16_t *kHatNzDst, __ubuf__ bfloat16_t *kDecNzDst,
                                              uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);
    for (uint16_t rp = 0; rp < fullPairs; ++rp) {
        const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
        const uint32_t off0 = r0 * 128U;
        const uint32_t off1 = off0 + 128U;
        RegTensor<float> e0, o0, e1, o1, rs0, rs1, dc0, dc1;
        LoadEvenOddVf(kRawSrc + off0, e0, o0, m16);
        LoadEvenOddVf(kRawSrc + off1, e1, o1, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rs0, kRstdFp + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rs1, kRstdFp + r0 + 1U);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dc0, decayFp + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dc1, decayFp + r0 + 1U);
        Mul(e0, e0, rs0, m64); Mul(o0, o0, rs0, m64);
        Mul(e1, e1, rs1, m64); Mul(o1, o1, rs1, m64);
        RegTensor<bfloat16_t> lo0, hi0, lo1, hi1;
        Cast<bfloat16_t, float, kCastB322B16>(lo0, e0, m16);
        Cast<bfloat16_t, float, kCastB322B16Hi>(hi0, o0, m16);
        Cast<bfloat16_t, float, kCastB322B16>(lo1, e1, m16);
        Cast<bfloat16_t, float, kCastB322B16Hi>(hi1, o1, m16);
        Or((RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)hi0, m16);
        Or((RegTensor<uint16_t> &)lo1, (RegTensor<uint16_t> &)lo1, (RegTensor<uint16_t> &)hi1, m16);
        if constexpr (WriteNd) {
            StoreAlign<bfloat16_t, StoreDist::DIST_NORM_B16>(kHatNdDst + off0, lo0, m128);
            StoreAlign<bfloat16_t, StoreDist::DIST_NORM_B16>(kHatNdDst + off1, lo1, m128);
        }
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(kHatNzDst + r0 * 16U, lo0, kNz32BlkStride, m128);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(kHatNzDst + (r0 + 1U) * 16U, lo1, kNz32BlkStride, m128);
        Cast<float, bfloat16_t, kCastB162B32>(e0, lo0, m16);
        Cast<float, bfloat16_t, kCastB162B32Hi>(o0, lo0, m16);
        Cast<float, bfloat16_t, kCastB162B32>(e1, lo1, m16);
        Cast<float, bfloat16_t, kCastB162B32Hi>(o1, lo1, m16);
        Mul(e0, e0, dc0, m64); Mul(o0, o0, dc0, m64);
        Mul(e1, e1, dc1, m64); Mul(o1, o1, dc1, m64);
        StoreNzEvenOddVf(kDecNzDst, r0, e0, o0, m16, m128);
        StoreNzEvenOddVf(kDecNzDst, r0 + 1U, e1, o1, m16, m128);
    }
    if ((clen & 1U) != 0U) {
        const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
        const uint32_t off0 = r0 * 128U;
        RegTensor<float> e0, o0, rs0, dc0;
        LoadEvenOddVf(kRawSrc + off0, e0, o0, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rs0, kRstdFp + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dc0, decayFp + r0);
        Mul(e0, e0, rs0, m64); Mul(o0, o0, rs0, m64);
        RegTensor<bfloat16_t> lo0, hi0;
        Cast<bfloat16_t, float, kCastB322B16>(lo0, e0, m16);
        Cast<bfloat16_t, float, kCastB322B16Hi>(hi0, o0, m16);
        Or((RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)hi0, m16);
        if constexpr (WriteNd) {
            StoreAlign<bfloat16_t, StoreDist::DIST_NORM_B16>(kHatNdDst + off0, lo0, m128);
        }
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(kHatNzDst + r0 * 16U, lo0, kNz32BlkStride, m128);
        Cast<float, bfloat16_t, kCastB162B32>(e0, lo0, m16);
        Cast<float, bfloat16_t, kCastB162B32Hi>(o0, lo0, m16);
        Mul(e0, e0, dc0, m64); Mul(o0, o0, dc0, m64);
        StoreNzEvenOddVf(kDecNzDst, r0, e0, o0, m16, m128);
    }
    if (clen < 32U) {
        RegTensor<float> z;
        Duplicate(z, 0.0f, m64);
        for (uint16_t r = static_cast<uint16_t>(clen); r < static_cast<uint16_t>(32); ++r) {
            if constexpr (WriteNd) {
                StoreNdFromEvenOddVf(kHatNdDst + static_cast<uint32_t>(r) * 128U, z, z, m16, m128);
            }
            StoreNzEvenOddVf(kHatNzDst, r, z, z, m16, m128);
            StoreNzEvenOddVf(kDecNzDst, r, z, z, m16, m128);
        }
    }
}

// Single-pass fused Prep1 for sub=0 symmetric split (when sub=1 owns K_hat L1/L2):
// Computes K_dec = bf16(k_raw * k_rstd) * decay -> kDecNzDst AND do_g = do * (scale * g_exp) -> doGNzDst!
__simd_vf__ inline void ScaleKrawAndDoToPrep1NzVF(
    __ubuf__ bfloat16_t *kRawSrc, __ubuf__ bfloat16_t *doSrc,
    __ubuf__ float *kRstdFp, __ubuf__ float *decayPtr, __ubuf__ float *gExpPtr,
    __ubuf__ bfloat16_t *kDecNzDst, __ubuf__ bfloat16_t *doGNzDst,
    float scale, uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<float> scReg;
    Duplicate(scReg, scale, m64);
    const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);
    for (uint16_t rp = 0; rp < fullPairs; ++rp) {
        const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
        const uint32_t off0 = r0 * 128U;
        const uint32_t off1 = off0 + 128U;
        RegTensor<float> ke0, ko0, ke1, ko1, de0, do0, de1, do1, rs0, rs1, dc0, dc1, g0, g1;
        LoadEvenOddVf(kRawSrc + off0, ke0, ko0, m16);
        LoadEvenOddVf(kRawSrc + off1, ke1, ko1, m16);
        LoadEvenOddVf(doSrc + off0, de0, do0, m16);
        LoadEvenOddVf(doSrc + off1, de1, do1, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rs0, kRstdFp + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rs1, kRstdFp + r0 + 1U);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dc0, decayPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dc1, decayPtr + r0 + 1U);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g0, gExpPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g1, gExpPtr + r0 + 1U);
        Mul(ke0, ke0, rs0, m64); Mul(ko0, ko0, rs0, m64);
        Mul(ke1, ke1, rs1, m64); Mul(ko1, ko1, rs1, m64);
        RegTensor<bfloat16_t> lo0, hi0, lo1, hi1;
        Cast<bfloat16_t, float, kCastB322B16>(lo0, ke0, m16);
        Cast<bfloat16_t, float, kCastB322B16Hi>(hi0, ko0, m16);
        Cast<bfloat16_t, float, kCastB322B16>(lo1, ke1, m16);
        Cast<bfloat16_t, float, kCastB322B16Hi>(hi1, ko1, m16);
        Or((RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)hi0, m16);
        Or((RegTensor<uint16_t> &)lo1, (RegTensor<uint16_t> &)lo1, (RegTensor<uint16_t> &)hi1, m16);
        Cast<float, bfloat16_t, kCastB162B32>(ke0, lo0, m16);
        Cast<float, bfloat16_t, kCastB162B32Hi>(ko0, lo0, m16);
        Cast<float, bfloat16_t, kCastB162B32>(ke1, lo1, m16);
        Cast<float, bfloat16_t, kCastB162B32Hi>(ko1, lo1, m16);
        Mul(g0, g0, scReg, m64); Mul(g1, g1, scReg, m64);
        Mul(ke0, ke0, dc0, m64); Mul(ko0, ko0, dc0, m64);
        Mul(ke1, ke1, dc1, m64); Mul(ko1, ko1, dc1, m64);
        Mul(de0, de0, g0, m64);  Mul(do0, do0, g0, m64);
        Mul(de1, de1, g1, m64);  Mul(do1, do1, g1, m64);
        StoreNzEvenOddVf(kDecNzDst, r0, ke0, ko0, m16, m128);
        StoreNzEvenOddVf(kDecNzDst, r0 + 1U, ke1, ko1, m16, m128);
        StoreNzEvenOddVf(doGNzDst, r0, de0, do0, m16, m128);
        StoreNzEvenOddVf(doGNzDst, r0 + 1U, de1, do1, m16, m128);
    }
    if ((clen & 1U) != 0U) {
        const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
        const uint32_t off0 = r0 * 128U;
        RegTensor<float> ke0, ko0, de0, do0, rs0, dc0, g0;
        LoadEvenOddVf(kRawSrc + off0, ke0, ko0, m16);
        LoadEvenOddVf(doSrc + off0, de0, do0, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rs0, kRstdFp + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dc0, decayPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g0, gExpPtr + r0);
        Mul(ke0, ke0, rs0, m64); Mul(ko0, ko0, rs0, m64);
        RegTensor<bfloat16_t> lo0, hi0;
        Cast<bfloat16_t, float, kCastB322B16>(lo0, ke0, m16);
        Cast<bfloat16_t, float, kCastB322B16Hi>(hi0, ko0, m16);
        Or((RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)hi0, m16);
        Cast<float, bfloat16_t, kCastB162B32>(ke0, lo0, m16);
        Cast<float, bfloat16_t, kCastB162B32Hi>(ko0, lo0, m16);
        Mul(g0, g0, scReg, m64);
        Mul(ke0, ke0, dc0, m64); Mul(ko0, ko0, dc0, m64);
        Mul(de0, de0, g0, m64);  Mul(do0, do0, g0, m64);
        StoreNzEvenOddVf(kDecNzDst, r0, ke0, ko0, m16, m128);
        StoreNzEvenOddVf(doGNzDst, r0, de0, do0, m16, m128);
    }
    if (clen < 32U) {
        RegTensor<float> z;
        Duplicate(z, 0.0f, m64);
        for (uint16_t r = static_cast<uint16_t>(clen); r < static_cast<uint16_t>(32); ++r) {
            StoreNzEvenOddVf(kDecNzDst, r, z, z, m16, m128);
            StoreNzEvenOddVf(doGNzDst, r, z, z, m16, m128);
        }
    }
}

// Single-pass K_raw -> K_dec Padded NZ only (used in Phase B-Lite when vCols < 128 & sub=0 skips PrepK!)
__simd_vf__ inline void ScaleKrawToKdecNzOnlyVF(__ubuf__ bfloat16_t *kRawSrc, __ubuf__ float *kRstdFp,
                                                __ubuf__ float *decayPtr, __ubuf__ bfloat16_t *kDecNzDst,
                                                uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);
    for (uint16_t rp = 0; rp < fullPairs; ++rp) {
        const uint32_t r0 = static_cast<uint32_t>(rp) * 2U;
        const uint32_t off0 = r0 * 128U;
        const uint32_t off1 = off0 + 128U;
        RegTensor<float> ke0, ko0, ke1, ko1, rs0, rs1, dc0, dc1;
        LoadEvenOddVf(kRawSrc + off0, ke0, ko0, m16);
        LoadEvenOddVf(kRawSrc + off1, ke1, ko1, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rs0, kRstdFp + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rs1, kRstdFp + r0 + 1U);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dc0, decayPtr + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dc1, decayPtr + r0 + 1U);
        Mul(ke0, ke0, rs0, m64); Mul(ko0, ko0, rs0, m64);
        Mul(ke1, ke1, rs1, m64); Mul(ko1, ko1, rs1, m64);
        RegTensor<bfloat16_t> lo0, hi0, lo1, hi1;
        Cast<bfloat16_t, float, kCastB322B16>(lo0, ke0, m16);
        Cast<bfloat16_t, float, kCastB322B16Hi>(hi0, ko0, m16);
        Cast<bfloat16_t, float, kCastB322B16>(lo1, ke1, m16);
        Cast<bfloat16_t, float, kCastB322B16Hi>(hi1, ko1, m16);
        Or((RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)hi0, m16);
        Or((RegTensor<uint16_t> &)lo1, (RegTensor<uint16_t> &)lo1, (RegTensor<uint16_t> &)hi1, m16);
        Cast<float, bfloat16_t, kCastB162B32>(ke0, lo0, m16);
        Cast<float, bfloat16_t, kCastB162B32Hi>(ko0, lo0, m16);
        Cast<float, bfloat16_t, kCastB162B32>(ke1, lo1, m16);
        Cast<float, bfloat16_t, kCastB162B32Hi>(ko1, lo1, m16);
        Mul(ke0, ke0, dc0, m64); Mul(ko0, ko0, dc0, m64);
        Mul(ke1, ke1, dc1, m64); Mul(ko1, ko1, dc1, m64);
        StoreNzEvenOddVf(kDecNzDst, r0, ke0, ko0, m16, m128);
        StoreNzEvenOddVf(kDecNzDst, r0 + 1U, ke1, ko1, m16, m128);
    }
    if ((clen & 1U) != 0U) {
        const uint32_t r0 = static_cast<uint32_t>(fullPairs) * 2U;
        RegTensor<float> ke0, ko0, rs0, dc0;
        LoadEvenOddVf(kRawSrc + r0 * 128U, ke0, ko0, m16);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rs0, kRstdFp + r0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dc0, decayPtr + r0);
        Mul(ke0, ke0, rs0, m64); Mul(ko0, ko0, rs0, m64);
        RegTensor<bfloat16_t> lo0, hi0;
        Cast<bfloat16_t, float, kCastB322B16>(lo0, ke0, m16);
        Cast<bfloat16_t, float, kCastB322B16Hi>(hi0, ko0, m16);
        Or((RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)lo0, (RegTensor<uint16_t> &)hi0, m16);
        Cast<float, bfloat16_t, kCastB162B32>(ke0, lo0, m16);
        Cast<float, bfloat16_t, kCastB162B32Hi>(ko0, lo0, m16);
        Mul(ke0, ke0, dc0, m64); Mul(ko0, ko0, dc0, m64);
        StoreNzEvenOddVf(kDecNzDst, r0, ke0, ko0, m16, m128);
    }
    if (clen < 32U) {
        RegTensor<float> z;
        Duplicate(z, 0.0f, m64);
        for (uint16_t r = static_cast<uint16_t>(clen); r < static_cast<uint16_t>(32); ++r) {
            StoreNzEvenOddVf(kDecNzDst, r, z, z, m16, m128);
        }
    }
}

// Convert FP32 ND [32, 128] -> Padded NZ BF16 [32, 128] only (dstNz MUST NOT alias srcFp!)
__simd_vf__ inline void CastFp32Rows128ToPaddedNzBf16VF(__ubuf__ float *srcFp, __ubuf__ bfloat16_t *dstNz,
                                                        uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<int32_t> lane64, sub32, idxE, idxO;
    Arange<int32_t, IndexOrder::INCREASE_ORDER>(lane64, 0);
    Adds(sub32, lane64, -32, m64);
    MaskReg mHi32;
    CompareScalar<int32_t, CMPMODE::GE>(mHi32, lane64, 32, m64);
    Select(idxE, sub32, lane64, mHi32);
    Add(idxE, idxE, idxE, m64);
    Adds(idxO, idxE, 1, m64);

    const uint16_t cnt = static_cast<uint16_t>(clen);
    for (uint16_t r = 0; r < cnt; ++r) {
        const uint32_t off = static_cast<uint32_t>(r) * 128U;
        RegTensor<float> f0, f1, eLo, eHi, oLo, oHi, even, odd;
        LoadAlign(f0, srcFp + off);
        LoadAlign(f1, srcFp + off + 64U);
        Gather(eLo, f0, (RegTensor<uint32_t> &)idxE);
        Gather(eHi, f1, (RegTensor<uint32_t> &)idxE);
        Select(even, eHi, eLo, mHi32);
        Gather(oLo, f0, (RegTensor<uint32_t> &)idxO);
        Gather(oHi, f1, (RegTensor<uint32_t> &)idxO);
        Select(odd, oHi, oLo, mHi32);
        StoreNzEvenOddVf(dstNz, r, even, odd, m16, m128);
    }
    if (cnt < static_cast<uint16_t>(32)) {
        RegTensor<float> z;
        Duplicate(z, 0.0f, m64);
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            StoreNzEvenOddVf(dstNz, r, z, z, m16, m128);
        }
    }
}

// V18: 4-row interleaved row-wise sum-of-squares for 32x128 BF16 -> 32-float UB buffer!
// Followed by a single 32-lane vectorized Sqrt + Div (eliminates 31/32 serial Sqrt+Div stalls, 0 ULP diff!)
__simd_vf__ inline void L2NormSumSq32VF(__ubuf__ bfloat16_t *src, __ubuf__ float *sumOut, uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
    const uint16_t fullQuads = static_cast<uint16_t>(clen / 4U);
    for (uint16_t rq = 0; rq < fullQuads; ++rq) {
        const uint32_t r0 = static_cast<uint32_t>(rq) * 4U;
        const uint32_t off0 = r0 * 128U;
        RegTensor<float> e0, o0, e1, o1, e2, o2, e3, o3;
        RegTensor<float> p0, q0, p1, q1, p2, q2, p3, q3, s0, s1, s2, s3;
        LoadEvenOddVf(src + off0, e0, o0, m16);
        LoadEvenOddVf(src + off0 + 128U, e1, o1, m16);
        LoadEvenOddVf(src + off0 + 256U, e2, o2, m16);
        LoadEvenOddVf(src + off0 + 384U, e3, o3, m16);
        Mul(p0, e0, e0, m64); Mul(q0, o0, o0, m64); Add(p0, p0, q0, m64);
        Mul(p1, e1, e1, m64); Mul(q1, o1, o1, m64); Add(p1, p1, q1, m64);
        Mul(p2, e2, e2, m64); Mul(q2, o2, o2, m64); Add(p2, p2, q2, m64);
        Mul(p3, e3, e3, m64); Mul(q3, o3, o3, m64); Add(p3, p3, q3, m64);
        ReduceSum(s0, p0, m64);
        ReduceSum(s1, p1, m64);
        ReduceSum(s2, p2, m64);
        ReduceSum(s3, p3, m64);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sumOut + r0,      s0, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sumOut + r0 + 1U, s1, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sumOut + r0 + 2U, s2, lane0);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sumOut + r0 + 3U, s3, lane0);
    }
    for (uint32_t r = static_cast<uint32_t>(fullQuads) * 4U; r < clen; ++r) {
        RegTensor<float> e0, o0, p0, q0, s0;
        LoadEvenOddVf(src + r * 128U, e0, o0, m16);
        Mul(p0, e0, e0, m64); Mul(q0, o0, o0, m64); Add(p0, p0, q0, m64);
        ReduceSum(s0, p0, m64);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sumOut + r, s0, lane0);
    }
}

__aicore__ inline void ComputeBatchRstd32VF(__ubuf__ float *rstdBuf, uint32_t clen)
{
    __VEC_SCOPE__
    {
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        uint32_t nValid = clen;
        MaskReg mValid = UpdateMask<float>(nValid);
        RegTensor<float> sums, norms, rstd, one, zero;
        Duplicate(one, 1.0f, m32);
        Duplicate(zero, 0.0f, m32);
        LoadAlign(sums, rstdBuf);
        Select(sums, sums, zero, mValid);
        Adds(sums, sums, kL2NormEps, m32);
        Sqrt(norms, sums, m32);
        Div(rstd, one, norms, m32);
        Select(rstd, rstd, zero, mValid);
        StoreAlign(rstdBuf, rstd, m32);
    }
}

template <bool WriteNd, bool WriteNz>
__aicore__ inline void L2NormRows128FastVF(__ubuf__ bfloat16_t *src, __ubuf__ bfloat16_t *dstNd,
                                           __ubuf__ float *rstdOut, __ubuf__ bfloat16_t *dstNz,
                                           uint32_t clen)
{
    L2NormSumSq32VF(src, rstdOut, clen);
    PipeBarrier<PIPE_V>();
    ComputeBatchRstd32VF(rstdOut, clen);
    PipeBarrier<PIPE_V>();
    if constexpr (WriteNd && WriteNz) {
        ScaleBf16Rows128ToNdAndNzVF<true>(src, rstdOut, dstNd, dstNz, clen);
    } else if constexpr (!WriteNd && WriteNz) {
        ScaleRows128ToPaddedNzOnlyVF(src, rstdOut, dstNz, clen);
    } else if constexpr (WriteNd && !WriteNz) {
        ScaleBf16Rows128ToNdAndNzVF<false>(src, rstdOut, dstNd, dstNz, clen);
    }
}

template <bool WriteKhatNz>
__aicore__ inline void L2NormKToKdecNzVF(__ubuf__ bfloat16_t *kSrc, __ubuf__ float *decayPtr,
                                         __ubuf__ float *rstdTmp,
                                         __ubuf__ bfloat16_t *kHatNzDst, __ubuf__ bfloat16_t *kDecNzDst,
                                         uint32_t clen)
{
    L2NormSumSq32VF(kSrc, rstdTmp, clen);
    PipeBarrier<PIPE_V>();
    ComputeBatchRstd32VF(rstdTmp, clen);
    PipeBarrier<PIPE_V>();
    if constexpr (WriteKhatNz) {
        ScaleKAndKdecToNdNzVF<false>(kSrc, rstdTmp, decayPtr, kSrc, kHatNzDst, kDecNzDst, clen);
    } else {
        ScaleKrawToKdecNzOnlyVF(kSrc, rstdTmp, decayPtr, kDecNzDst, clen);
    }
}

// Convert FP32 [32, 32] (1024 floats) -> BF16 [32, 32] with optional tail zeroing for rows >= clen.
__aicore__ inline void CastFp32Mat32ToBf16VF(__ubuf__ bfloat16_t *dstBf, __ubuf__ float *srcFp, uint32_t clen)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        RegTensor<float> zero;
        Duplicate(zero, 0.0f, m64);
        const uint16_t fullPairs = static_cast<uint16_t>(clen / 2U);
        #pragma unroll 4
        for (uint16_t rp = 0; rp < fullPairs; ++rp) {
            const uint32_t off = static_cast<uint32_t>(rp) * 64U;
            RegTensor<float> f;
            RegTensor<bfloat16_t> b;
            LoadAlign(f, srcFp + off);
            Cast<bfloat16_t, float, kCastB322B16>(b, f, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstBf + off, b, m64);
        }
        if ((clen & 1U) != 0U) {
            const uint32_t off = static_cast<uint32_t>(fullPairs) * 64U;
            RegTensor<float> f;
            RegTensor<bfloat16_t> b;
            LoadAlign(f, srcFp + off);
            Select(f, f, zero, m32);
            Cast<bfloat16_t, float, kCastB322B16>(b, f, m64);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstBf + off, b, m64);
        }
        const uint16_t startZero = static_cast<uint16_t>((clen + 1U) / 2U);
        if (startZero < static_cast<uint16_t>(16)) {
            RegTensor<bfloat16_t> bz;
            Cast<bfloat16_t, float, kCastB322B16>(bz, zero, m64);
            for (uint16_t rp = startZero; rp < static_cast<uint16_t>(16); ++rp) {
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstBf + static_cast<uint32_t>(rp) * 64U, bz, m64);
            }
        }
    }
}

// Fused 32-lane FlashGDN scalar prep (recompute path):
//   In:  gBuf[0..31] = raw g, betaBuf[0..31] = raw beta
//   Out: gBuf = g_cumsum, betaBuf = beta_eff, gExpOut, bgOut, decayOut, gateStepOut, gateDerivOut, betaDerivOut
__aicore__ inline void ComputeFlashGateScalarsVF(
    __ubuf__ float *gBuf, __ubuf__ float *betaBuf,
    __ubuf__ float *gExpOut, __ubuf__ float *bgOut, __ubuf__ float *decayOut,
    __ubuf__ float *gateStepOut, __ubuf__ float *gateDerivOut, __ubuf__ float *betaDerivOut,
    float aLogVal, float dtBiasVal, bool useGate, bool useBetaSigmoid, bool allowNegEigval, uint32_t clen)
{
    __VEC_SCOPE__
    {
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        uint32_t nValid = clen;
        MaskReg mValid = UpdateMask<float>(nValid);
        RegTensor<float> gRaw, bRaw, zero, one, gStep, gDeriv, gCum, gExp, decay, bEff, bDeriv, bg;
        Duplicate(zero, 0.0f, m32);
        Duplicate(one, 1.0f, m32);
        LoadAlign(gRaw, gBuf);
        LoadAlign(bRaw, betaBuf);

        if (useGate) {
            RegTensor<float> shifted, ax, negAx, em, onePlusEm, lnVal, posX, sp, sigPos, sigNeg, sigG, rate;
            Adds(shifted, gRaw, dtBiasVal, m32);
            Abs(ax, shifted, m32);
            Muls(negAx, ax, -1.0f, m32);
            Exp(em, negAx, m32);
            Adds(onePlusEm, em, 1.0f, m32);
            Ln(lnVal, onePlusEm, m32);
            MaskReg mSmall;
            CompareScalar<float, CMPMODE::LT>(mSmall, em, 1e-4f, m32);
            Select(lnVal, em, lnVal, mSmall);
            Max(posX, shifted, zero, m32);
            Add(sp, posX, lnVal, m32);

            Div(sigPos, one, onePlusEm, m32);
            Div(sigNeg, em, onePlusEm, m32);
            MaskReg mGe0;
            CompareScalar<float, CMPMODE::GE>(mGe0, shifted, 0.0f, m32);
            Select(sigG, sigPos, sigNeg, mGe0);

            Duplicate(rate, aLogVal, m32);
            Exp(rate, rate, m32);
            Muls(rate, rate, -1.0f, m32);
            Mul(gStep, rate, sp, m32);
            Mul(gDeriv, rate, sigG, m32);
        } else {
            gStep = gRaw;
            gDeriv = one;
        }
        Select(gStep, gStep, zero, mValid);
        Select(gDeriv, gDeriv, zero, mValid);
        StoreAlign(gateStepOut, gStep, m32);
        StoreAlign(gateDerivOut, gDeriv, m32);

        // 5-step Hillis-Steele inclusive prefix sum across 32 lanes
        gCum = gStep;
        RegTensor<int32_t> laneIdx, idxS, zeroInt;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(laneIdx, 0);
        Duplicate(zeroInt, 0, m32);
        RegTensor<float> sh;
        MaskReg mShift;
        CompareScalar<int32_t, CMPMODE::GE>(mShift, laneIdx, 1, m32);
        Adds(idxS, laneIdx, -1, m32); Select(idxS, idxS, zeroInt, mShift);
        Gather(sh, gCum, (RegTensor<uint32_t> &)idxS); Select(sh, sh, zero, mShift); Add(gCum, gCum, sh, m32);

        CompareScalar<int32_t, CMPMODE::GE>(mShift, laneIdx, 2, m32);
        Adds(idxS, laneIdx, -2, m32); Select(idxS, idxS, zeroInt, mShift);
        Gather(sh, gCum, (RegTensor<uint32_t> &)idxS); Select(sh, sh, zero, mShift); Add(gCum, gCum, sh, m32);

        CompareScalar<int32_t, CMPMODE::GE>(mShift, laneIdx, 4, m32);
        Adds(idxS, laneIdx, -4, m32); Select(idxS, idxS, zeroInt, mShift);
        Gather(sh, gCum, (RegTensor<uint32_t> &)idxS); Select(sh, sh, zero, mShift); Add(gCum, gCum, sh, m32);

        CompareScalar<int32_t, CMPMODE::GE>(mShift, laneIdx, 8, m32);
        Adds(idxS, laneIdx, -8, m32); Select(idxS, idxS, zeroInt, mShift);
        Gather(sh, gCum, (RegTensor<uint32_t> &)idxS); Select(sh, sh, zero, mShift); Add(gCum, gCum, sh, m32);

        CompareScalar<int32_t, CMPMODE::GE>(mShift, laneIdx, 16, m32);
        Adds(idxS, laneIdx, -16, m32); Select(idxS, idxS, zeroInt, mShift);
        Gather(sh, gCum, (RegTensor<uint32_t> &)idxS); Select(sh, sh, zero, mShift); Add(gCum, gCum, sh, m32);

        Select(gCum, gCum, zero, mValid);
        StoreAlign(gBuf, gCum, m32);

        // g_exp = exp(g_cumsum), decay = exp(g_last - g_cumsum)
        RegTensor<int32_t> lastIdx;
        Duplicate(lastIdx, static_cast<int32_t>(clen - 1U), m32);
        RegTensor<float> gLast, diff;
        Gather(gLast, gCum, (RegTensor<uint32_t> &)lastIdx);
        Exp(gExp, gCum, m32);
        Select(gExp, gExp, zero, mValid);
        Sub(diff, gLast, gCum, m32);
        Select(diff, diff, zero, mValid);
        Exp(decay, diff, m32);
        Select(decay, decay, zero, mValid);
        StoreAlign(gExpOut, gExp, m32);
        StoreAlign(decayOut, decay, m32);

        if (useBetaSigmoid) {
            RegTensor<float> ab, negAb, eb, onePlusEb, sPos, sNeg, sb, factor, oneMinus;
            Abs(ab, bRaw, m32);
            Muls(negAb, ab, -1.0f, m32);
            Exp(eb, negAb, m32);
            Adds(onePlusEb, eb, 1.0f, m32);
            Div(sPos, one, onePlusEb, m32);
            Mul(sNeg, eb, sPos, m32);
            MaskReg mGe0;
            CompareScalar<float, CMPMODE::GE>(mGe0, bRaw, 0.0f, m32);
            Select(sb, sPos, sNeg, mGe0);
            if (allowNegEigval) {
                Muls(bEff, sb, 2.0f, m32);
                Muls(factor, bEff, 0.5f, m32);
                Sub(oneMinus, one, factor, m32);
                Mul(bDeriv, bEff, oneMinus, m32);
            } else {
                bEff = sb;
                Sub(oneMinus, one, bEff, m32);
                Mul(bDeriv, bEff, oneMinus, m32);
            }
        } else {
            bEff = bRaw;
            bDeriv = one;
        }
        Select(bEff, bEff, zero, mValid);
        Select(bDeriv, bDeriv, zero, mValid);
        Mul(bg, bEff, gExp, m32);
        StoreAlign(betaBuf, bEff, m32);
        StoreAlign(bgOut, bg, m32);
        StoreAlign(betaDerivOut, bDeriv, m32);
    }
}

// V17 Lite FlashGate scalar prep for Pass 1/2 Phase A (!inWin) & Phase B-Lite Recomp:
// Skips gateStepOut, gateDerivOut, sigPos/sigNeg (2 Divs!), and betaDerivOut!
__aicore__ inline void ComputeFlashGateScalarsLiteVF(
    __ubuf__ float *gBuf, __ubuf__ float *betaBuf,
    __ubuf__ float *gExpOut, __ubuf__ float *bgOut, __ubuf__ float *decayOut,
    float aLogVal, float dtBiasVal, bool useGate, bool useBetaSigmoid, bool allowNegEigval, uint32_t clen)
{
    __VEC_SCOPE__
    {
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        uint32_t nValid = clen;
        MaskReg mValid = UpdateMask<float>(nValid);
        RegTensor<float> gRaw, bRaw, zero, one, gStep, gCum, gExp, decay, bEff, bg;
        Duplicate(zero, 0.0f, m32);
        Duplicate(one, 1.0f, m32);
        LoadAlign(gRaw, gBuf);
        LoadAlign(bRaw, betaBuf);

        if (useGate) {
            RegTensor<float> shifted, ax, negAx, em, onePlusEm, lnVal, posX, sp, rate;
            Adds(shifted, gRaw, dtBiasVal, m32);
            Abs(ax, shifted, m32);
            Muls(negAx, ax, -1.0f, m32);
            Exp(em, negAx, m32);
            Adds(onePlusEm, em, 1.0f, m32);
            Ln(lnVal, onePlusEm, m32);
            MaskReg mSmall;
            CompareScalar<float, CMPMODE::LT>(mSmall, em, 1e-4f, m32);
            Select(lnVal, em, lnVal, mSmall);
            Max(posX, shifted, zero, m32);
            Add(sp, posX, lnVal, m32);
            Duplicate(rate, aLogVal, m32);
            Exp(rate, rate, m32);
            Muls(rate, rate, -1.0f, m32);
            Mul(gStep, rate, sp, m32);
        } else {
            gStep = gRaw;
        }
        Select(gStep, gStep, zero, mValid);

        gCum = gStep;
        RegTensor<int32_t> laneIdx, idxS, zeroInt;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(laneIdx, 0);
        Duplicate(zeroInt, 0, m32);
        RegTensor<float> sh;
        MaskReg mShift;
        CompareScalar<int32_t, CMPMODE::GE>(mShift, laneIdx, 1, m32);
        Adds(idxS, laneIdx, -1, m32); Select(idxS, idxS, zeroInt, mShift);
        Gather(sh, gCum, (RegTensor<uint32_t> &)idxS); Select(sh, sh, zero, mShift); Add(gCum, gCum, sh, m32);

        CompareScalar<int32_t, CMPMODE::GE>(mShift, laneIdx, 2, m32);
        Adds(idxS, laneIdx, -2, m32); Select(idxS, idxS, zeroInt, mShift);
        Gather(sh, gCum, (RegTensor<uint32_t> &)idxS); Select(sh, sh, zero, mShift); Add(gCum, gCum, sh, m32);

        CompareScalar<int32_t, CMPMODE::GE>(mShift, laneIdx, 4, m32);
        Adds(idxS, laneIdx, -4, m32); Select(idxS, idxS, zeroInt, mShift);
        Gather(sh, gCum, (RegTensor<uint32_t> &)idxS); Select(sh, sh, zero, mShift); Add(gCum, gCum, sh, m32);

        CompareScalar<int32_t, CMPMODE::GE>(mShift, laneIdx, 8, m32);
        Adds(idxS, laneIdx, -8, m32); Select(idxS, idxS, zeroInt, mShift);
        Gather(sh, gCum, (RegTensor<uint32_t> &)idxS); Select(sh, sh, zero, mShift); Add(gCum, gCum, sh, m32);

        CompareScalar<int32_t, CMPMODE::GE>(mShift, laneIdx, 16, m32);
        Adds(idxS, laneIdx, -16, m32); Select(idxS, idxS, zeroInt, mShift);
        Gather(sh, gCum, (RegTensor<uint32_t> &)idxS); Select(sh, sh, zero, mShift); Add(gCum, gCum, sh, m32);

        Select(gCum, gCum, zero, mValid);
        StoreAlign(gBuf, gCum, m32);

        RegTensor<int32_t> lastIdx;
        Duplicate(lastIdx, static_cast<int32_t>(clen - 1U), m32);
        RegTensor<float> gLast, diff;
        Gather(gLast, gCum, (RegTensor<uint32_t> &)lastIdx);
        Exp(gExp, gCum, m32);
        Select(gExp, gExp, zero, mValid);
        Sub(diff, gLast, gCum, m32);
        Select(diff, diff, zero, mValid);
        Exp(decay, diff, m32);
        Select(decay, decay, zero, mValid);
        StoreAlign(gExpOut, gExp, m32);
        StoreAlign(decayOut, decay, m32);

        if (useBetaSigmoid) {
            RegTensor<float> ab, negAb, eb, onePlusEb, sPos, sNeg, sb;
            Abs(ab, bRaw, m32);
            Muls(negAb, ab, -1.0f, m32);
            Exp(eb, negAb, m32);
            Adds(onePlusEb, eb, 1.0f, m32);
            Div(sPos, one, onePlusEb, m32);
            Mul(sNeg, eb, sPos, m32);
            MaskReg mGe0;
            CompareScalar<float, CMPMODE::GE>(mGe0, bRaw, 0.0f, m32);
            Select(sb, sPos, sNeg, mGe0);
            if (allowNegEigval) {
                Muls(bEff, sb, 2.0f, m32);
            } else {
                bEff = sb;
            }
        } else {
            bEff = bRaw;
        }
        Select(bEff, bEff, zero, mValid);
        Mul(bg, bEff, gExp, m32);
        StoreAlign(betaBuf, bEff, m32);
        StoreAlign(bgOut, bg, m32);
    }
}

// Ultra-light Phase B-Lite cached scalar prep (ONLY gExp, bg, decay — ZERO gGm read, ZERO softplus/Ln/Div/derivs!)
__aicore__ inline void ComputeBLiteCachedScalarsVF(
    __ubuf__ float *gCumBuf, __ubuf__ float *betaBuf,
    __ubuf__ float *gExpOut, __ubuf__ float *bgOut, __ubuf__ float *decayOut, uint32_t clen)
{
    __VEC_SCOPE__
    {
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        uint32_t nValid = clen;
        MaskReg mValid = UpdateMask<float>(nValid);
        RegTensor<float> gCum, bEff, zero, gExp, decay, bg;
        Duplicate(zero, 0.0f, m32);
        LoadAlign(gCum, gCumBuf);
        LoadAlign(bEff, betaBuf);
        Select(gCum, gCum, zero, mValid);
        Select(bEff, bEff, zero, mValid);
        StoreAlign(gCumBuf, gCum, m32);
        RegTensor<int32_t> lastIdx;
        Duplicate(lastIdx, static_cast<int32_t>(clen - 1U), m32);
        RegTensor<float> gLast, diff;
        Gather(gLast, gCum, (RegTensor<uint32_t> &)lastIdx);
        Exp(gExp, gCum, m32);
        Select(gExp, gExp, zero, mValid);
        Sub(diff, gLast, gCum, m32);
        Select(diff, diff, zero, mValid);
        Exp(decay, diff, m32);
        Select(decay, decay, zero, mValid);
        Mul(bg, bEff, gExp, m32);
        StoreAlign(gExpOut, gExp, m32);
        StoreAlign(decayOut, decay, m32);
        StoreAlign(bgOut, bg, m32);
    }
}

// Fused 32-lane FlashGDN scalar unpack (disable_recompute=1 zero-recompute path):
//   In:  gCumBuf[0..31] = cached g_cumsum, betaBuf[0..31] = cached beta_sigmoid (already beta_eff),
//        gRawBuf[0..31] = raw g (used only when useGate == true to compute exact gate_step & gate_deriv!)
//   Out: gExpOut, bgOut, decayOut, gateStepOut, gateDerivOut, betaDerivOut (gCumBuf & betaBuf masked for tail)
__aicore__ inline void ComputeCachedScalarsVF(
    __ubuf__ float *gCumBuf, __ubuf__ float *betaBuf, __ubuf__ float *gRawBuf,
    __ubuf__ float *gExpOut, __ubuf__ float *bgOut, __ubuf__ float *decayOut,
    __ubuf__ float *gateStepOut, __ubuf__ float *gateDerivOut, __ubuf__ float *betaDerivOut,
    float aLogVal, float dtBiasVal, bool useGate, bool useBetaSigmoid, bool allowNegEigval, uint32_t clen)
{
    __VEC_SCOPE__
    {
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        uint32_t nValid = clen;
        MaskReg mValid = UpdateMask<float>(nValid);
        RegTensor<float> gCum, bEff, zero, one, gExp, decay, bg, gStep, gDeriv, bDeriv;
        Duplicate(zero, 0.0f, m32);
        Duplicate(one, 1.0f, m32);
        LoadAlign(gCum, gCumBuf);
        LoadAlign(bEff, betaBuf);
        Select(gCum, gCum, zero, mValid);
        Select(bEff, bEff, zero, mValid);
        StoreAlign(gCumBuf, gCum, m32);
        StoreAlign(betaBuf, bEff, m32);

        RegTensor<int32_t> lastIdx;
        Duplicate(lastIdx, static_cast<int32_t>(clen - 1U), m32);
        RegTensor<float> gLast, diff;
        Gather(gLast, gCum, (RegTensor<uint32_t> &)lastIdx);
        Exp(gExp, gCum, m32);
        Select(gExp, gExp, zero, mValid);
        Sub(diff, gLast, gCum, m32);
        Select(diff, diff, zero, mValid);
        Exp(decay, diff, m32);
        Select(decay, decay, zero, mValid);
        Mul(bg, bEff, gExp, m32);
        StoreAlign(gExpOut, gExp, m32);
        StoreAlign(decayOut, decay, m32);
        StoreAlign(bgOut, bg, m32);

        if (useGate) {
            RegTensor<float> gRaw, shifted, ax, negAx, em, onePlusEm, lnVal, posX, sp, sigPos, sigNeg, sigG, rate;
            LoadAlign(gRaw, gRawBuf);
            Adds(shifted, gRaw, dtBiasVal, m32);
            Abs(ax, shifted, m32);
            Muls(negAx, ax, -1.0f, m32);
            Exp(em, negAx, m32);
            Adds(onePlusEm, em, 1.0f, m32);
            Ln(lnVal, onePlusEm, m32);
            MaskReg mSmall;
            CompareScalar<float, CMPMODE::LT>(mSmall, em, 1e-4f, m32);
            Select(lnVal, em, lnVal, mSmall);
            Max(posX, shifted, zero, m32);
            Add(sp, posX, lnVal, m32);

            Div(sigPos, one, onePlusEm, m32);
            Div(sigNeg, em, onePlusEm, m32);
            MaskReg mGe0;
            CompareScalar<float, CMPMODE::GE>(mGe0, shifted, 0.0f, m32);
            Select(sigG, sigPos, sigNeg, mGe0);

            Duplicate(rate, aLogVal, m32);
            Exp(rate, rate, m32);
            Muls(rate, rate, -1.0f, m32);
            Mul(gStep, rate, sp, m32);
            Mul(gDeriv, rate, sigG, m32);
        } else {
            gStep = zero;
            gDeriv = one;
        }
        Select(gStep, gStep, zero, mValid);
        Select(gDeriv, gDeriv, zero, mValid);
        StoreAlign(gateStepOut, gStep, m32);
        StoreAlign(gateDerivOut, gDeriv, m32);

        if (useBetaSigmoid) {
            RegTensor<float> factor, oneMinus;
            if (allowNegEigval) {
                Muls(factor, bEff, 0.5f, m32);
                Sub(oneMinus, one, factor, m32);
            } else {
                Sub(oneMinus, one, bEff, m32);
            }
            Mul(bDeriv, bEff, oneMinus, m32);
        } else {
            bDeriv = one;
        }
        Select(bDeriv, bDeriv, zero, mValid);
        StoreAlign(betaDerivOut, bDeriv, m32);
    }
}

// Apply gate derivative chain rule: dg_out = dg_step * gate_deriv;
// accumulate sum(dg_step * gate_step) -> paramAcc[0] (dA_log) and sum(dg_out) -> paramAcc[1] (ddt_bias).
__aicore__ inline void ApplyGateGradAndAccumVF(
    __ubuf__ float *dgBuf, __ubuf__ float *gateStepBuf, __ubuf__ float *gateDerivBuf,
    __ubuf__ float *paramAcc, uint32_t clen, bool hasALog, bool hasDtBias)
{
    __VEC_SCOPE__
    {
        uint32_t n32 = 32;
        MaskReg m32 = UpdateMask<float>(n32);
        uint32_t nValid = clen;
        MaskReg mValid = UpdateMask<float>(nValid);
        MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> dgStep, gStep, gDeriv, dgOut, zero;
        Duplicate(zero, 0.0f, m32);
        LoadAlign(dgStep, dgBuf);
        LoadAlign(gDeriv, gateDerivBuf);
        Select(dgStep, dgStep, zero, mValid);
        Mul(dgOut, dgStep, gDeriv, m32);
        Select(dgOut, dgOut, zero, mValid);
        StoreAlign(dgBuf, dgOut, m32);

        if (hasALog) {
            RegTensor<float> prod, sumA, prevA;
            LoadAlign(gStep, gateStepBuf);
            Mul(prod, dgStep, gStep, m32);
            Select(prod, prod, zero, mValid);
            ReduceSum(sumA, prod, m32);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(prevA, paramAcc);
            Add(prevA, prevA, sumA, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(paramAcc, prevA, lane0);
        }
        if (hasDtBias) {
            RegTensor<float> sumB, prevB;
            ReduceSum(sumB, dgOut, m32);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(prevB, paramAcc + 1U);
            Add(prevB, prevB, sumB, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(paramAcc + 1U, prevB, lane0);
        }
    }
}

// Bit-exact FP32 Tight NZ [128, vCols] -> Even/Odd FP32 StateF + Tight NZ BF16 StateB (supports V-split elems in {4096, 8192, 16384}!)
__simd_vf__ inline void Fp32TightNzToStateFBFV8VF(__ubuf__ float *stateF, __ubuf__ bfloat16_t *stateB,
                                                  __ubuf__ float *fp32TightNz, uint32_t elems = 128U * 128U)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<int32_t> lane64, sub32, idxE, idxO;
    Arange<int32_t, IndexOrder::INCREASE_ORDER>(lane64, 0);
    Adds(sub32, lane64, -32, m64);
    MaskReg mHi32;
    CompareScalar<int32_t, CMPMODE::GE>(mHi32, lane64, 32, m64);
    Select(idxE, sub32, lane64, mHi32);
    Add(idxE, idxE, idxE, m64);
    Adds(idxO, idxE, 1, m64);

    const uint16_t iters = static_cast<uint16_t>(elems / 128U);
    for (uint16_t it = 0; it < iters; ++it) {
        const uint32_t i = static_cast<uint32_t>(it) * 128U;
        RegTensor<float> a0, a1, eLo, eHi, oLo, oHi, even, odd;
        LoadAlign(a0, fp32TightNz + i);
        LoadAlign(a1, fp32TightNz + i + 64U);
        Gather(eLo, a0, (RegTensor<uint32_t> &)idxE);
        Gather(eHi, a1, (RegTensor<uint32_t> &)idxE);
        Select(even, eHi, eLo, mHi32);
        Gather(oLo, a0, (RegTensor<uint32_t> &)idxO);
        Gather(oHi, a1, (RegTensor<uint32_t> &)idxO);
        Select(odd, oHi, oLo, mHi32);
        StoreAlign(stateF + i, even, m64);
        StoreAlign(stateF + i + 64U, odd, m64);
        StoreNdFromEvenOddVf(stateB + i, even, odd, m16, m128);
    }
}

// Bit-exact Even/Odd FP32 StateF (64 KiB) -> FP32 Tight NZ [128, 128] (for dh0 FP32 store!)
__simd_vf__ inline void StateFToFp32TightNzV8VF(__ubuf__ float *fp32TightNz, __ubuf__ float *stateF)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    RegTensor<int32_t> lane64, rem, idxLo, idxHi, tmp, remSub, twice;
    Arange<int32_t, IndexOrder::INCREASE_ORDER>(lane64, 0);
    rem = lane64;
    Duplicate(idxLo, 0, m64);
    MaskReg mGe;
    CompareScalar<int32_t, CMPMODE::GE>(mGe, rem, 32, m64);
    Adds(tmp, idxLo, 16, m64); Select(idxLo, tmp, idxLo, mGe);
    Adds(remSub, rem, -32, m64); Select(rem, remSub, rem, mGe);
    CompareScalar<int32_t, CMPMODE::GE>(mGe, rem, 16, m64);
    Adds(tmp, idxLo, 8, m64); Select(idxLo, tmp, idxLo, mGe);
    Adds(remSub, rem, -16, m64); Select(rem, remSub, rem, mGe);
    CompareScalar<int32_t, CMPMODE::GE>(mGe, rem, 8, m64);
    Adds(tmp, idxLo, 4, m64); Select(idxLo, tmp, idxLo, mGe);
    Adds(remSub, rem, -8, m64); Select(rem, remSub, rem, mGe);
    CompareScalar<int32_t, CMPMODE::GE>(mGe, rem, 4, m64);
    Adds(tmp, idxLo, 2, m64); Select(idxLo, tmp, idxLo, mGe);
    Adds(remSub, rem, -4, m64); Select(rem, remSub, rem, mGe);
    CompareScalar<int32_t, CMPMODE::GE>(mGe, rem, 2, m64);
    Adds(tmp, idxLo, 1, m64); Select(idxLo, tmp, idxLo, mGe);
    Adds(idxHi, idxLo, 32, m64);
    Add(twice, idxLo, idxLo, m64);
    MaskReg mOdd;
    Compare<int32_t, CMPMODE::NE>(mOdd, lane64, twice, m64);

    for (uint16_t it = 0; it < static_cast<uint16_t>(128); ++it) {
        const uint32_t i = static_cast<uint32_t>(it) * 128U;
        RegTensor<float> e, o, e0, o0, e1, o1, a0, a1;
        LoadAlign(e, stateF + i);
        LoadAlign(o, stateF + i + 64U);
        Gather(e0, e, (RegTensor<uint32_t> &)idxLo);
        Gather(o0, o, (RegTensor<uint32_t> &)idxLo);
        Select(a0, o0, e0, mOdd);
        Gather(e1, e, (RegTensor<uint32_t> &)idxHi);
        Gather(o1, o, (RegTensor<uint32_t> &)idxHi);
        Select(a1, o1, e1, mOdd);
        StoreAlign(fp32TightNz + i, a0, m64);
        StoreAlign(fp32TightNz + i + 64U, a1, m64);
    }
}

// FlashGdnGrad V12b Stage 3C (Compile-Time Templated Zero-Branch Hot Loops + Precomputed betaDeriv!)
template <bool DirectFinalizeK, bool UseQkL2>
__simd_vf__ inline void Stage3CSingleFlashV12VF(
    __ubuf__ bfloat16_t *dkbg0_0, __ubuf__ bfloat16_t *dkb_0, __ubuf__ bfloat16_t *dkbt_0,
    __ubuf__ bfloat16_t *kBf, __ubuf__ float *kRstd,
    __ubuf__ float *beta0, __ubuf__ float *bg0, __ubuf__ float *betaDeriv0, __ubuf__ float *dbv0,
    __ubuf__ float *dkAcc, __ubuf__ bfloat16_t *dkOutBf, __ubuf__ float *dbetaDst0,
    uint32_t clen)
{
    MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
    MaskReg m16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
    uint32_t n128 = 128;
    MaskReg m128 = UpdateMask<bfloat16_t>(n128);
    RegTensor<float> zero;
    Duplicate(zero, 0.0f, m64);
    RegTensor<uint32_t> zeroIdx;
    Duplicate(zeroIdx, 0U, m64);

    const uint16_t cnt = static_cast<uint16_t>(clen);
    if constexpr (!DirectFinalizeK) {
        (void)kRstd;
        (void)dkOutBf;
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> k0, k1, ak0, ak1, t0_0, t0_1, t1_0, t1_1, t2_0, t2_1, p0, p1, bi, bgi, dkbDot, dbv, dbp;
            LoadEvenOddVf(kBf + off, k0, k1, m16);
            LoadEvenOddVf(dkb_0 + off, t1_0, t1_1, m16);
            Mul(p0, t1_0, k0, m64); Mul(p1, t1_1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(dkbDot, p0, m64);
            LoadAlign(ak0, dkAcc + off); LoadAlign(ak1, dkAcc + off + 64U);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi, beta0 + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bgi, bg0 + r);
            LoadEvenOddVf(dkbg0_0 + off, t0_0, t0_1, m16);
            LoadEvenOddVf(dkbt_0 + off, t2_0, t2_1, m16);
            Mul(t0_0, t0_0, bgi, m64); Mul(t0_1, t0_1, bgi, m64);
            Mul(t1_0, t1_0, bi, m64);  Mul(t1_1, t1_1, bi, m64);
            Sub(t1_0, t1_0, t0_0, m64); Sub(t1_1, t1_1, t0_1, m64);
            Add(t1_0, t1_0, t2_0, m64); Add(t1_1, t1_1, t2_1, m64);
            Add(ak0, ak0, t1_0, m64); Add(ak1, ak1, t1_1, m64);
            StoreAlign(dkAcc + off, ak0, m64);
            StoreAlign(dkAcc + off + 64U, ak1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dbv, dbv0 + r);
            Add(dbp, dbv, dkbDot, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst0 + r, dbp, lane0);
        }
    } else if constexpr (UseQkL2) {
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> k0, k1, ak0, ak1, t0_0, t0_1, t1_0, t1_1, t2_0, t2_1, p0, p1, bi, bgi, dkbDot, dbv, dbp;
            RegTensor<float> dot, dotBrc, rs;
            LoadEvenOddVf(kBf + off, k0, k1, m16);
            LoadEvenOddVf(dkb_0 + off, t1_0, t1_1, m16);
            Mul(p0, t1_0, k0, m64); Mul(p1, t1_1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(dkbDot, p0, m64);
            LoadAlign(ak0, dkAcc + off); LoadAlign(ak1, dkAcc + off + 64U);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi, beta0 + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bgi, bg0 + r);
            LoadEvenOddVf(dkbg0_0 + off, t0_0, t0_1, m16);
            LoadEvenOddVf(dkbt_0 + off, t2_0, t2_1, m16);
            Mul(t0_0, t0_0, bgi, m64); Mul(t0_1, t0_1, bgi, m64);
            Mul(t1_0, t1_0, bi, m64);  Mul(t1_1, t1_1, bi, m64);
            Sub(t1_0, t1_0, t0_0, m64); Sub(t1_1, t1_1, t0_1, m64);
            Add(t1_0, t1_0, t2_0, m64); Add(t1_1, t1_1, t2_1, m64);
            Add(ak0, ak0, t1_0, m64); Add(ak1, ak1, t1_1, m64);
            Mul(p0, ak0, k0, m64); Mul(p1, ak1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(dot, p0, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dbv, dbv0 + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rs, kRstd + r);
            Add(dbp, dbv, dkbDot, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst0 + r, dbp, lane0);
            Gather(dotBrc, dot, zeroIdx);
            Mul(p0, k0, dotBrc, m64); Mul(p1, k1, dotBrc, m64);
            Sub(ak0, ak0, p0, m64); Sub(ak1, ak1, p1, m64);
            Mul(ak0, ak0, rs, m64); Mul(ak1, ak1, rs, m64);
            StoreNdFromEvenOddVf(dkOutBf + off, ak0, ak1, m16, m128);
        }
    } else {
        (void)kRstd;
        for (uint16_t r = 0; r < cnt; ++r) {
            const uint32_t off = static_cast<uint32_t>(r) * 128U;
            RegTensor<float> k0, k1, ak0, ak1, t0_0, t0_1, t1_0, t1_1, t2_0, t2_1, p0, p1, bi, bgi, dkbDot, dbv, dbp;
            LoadEvenOddVf(kBf + off, k0, k1, m16);
            LoadAlign(ak0, dkAcc + off); LoadAlign(ak1, dkAcc + off + 64U);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bi, beta0 + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(bgi, bg0 + r);
            LoadEvenOddVf(dkbg0_0 + off, t0_0, t0_1, m16);
            LoadEvenOddVf(dkb_0 + off, t1_0, t1_1, m16);
            LoadEvenOddVf(dkbt_0 + off, t2_0, t2_1, m16);
            Mul(p0, t1_0, k0, m64); Mul(p1, t1_1, k1, m64); Add(p0, p0, p1, m64); ReduceSum(dkbDot, p0, m64);
            Mul(t0_0, t0_0, bgi, m64); Mul(t0_1, t0_1, bgi, m64);
            Mul(t1_0, t1_0, bi, m64);  Mul(t1_1, t1_1, bi, m64);
            Sub(t1_0, t1_0, t0_0, m64); Sub(t1_1, t1_1, t0_1, m64);
            Add(t1_0, t1_0, t2_0, m64); Add(t1_1, t1_1, t2_1, m64);
            Add(ak0, ak0, t1_0, m64); Add(ak1, ak1, t1_1, m64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(dbv, dbv0 + r);
            Add(dbp, dbv, dkbDot, lane0);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst0 + r, dbp, lane0);
            StoreNdFromEvenOddVf(dkOutBf + off, ak0, ak1, m16, m128);
        }
    }
    if (cnt < static_cast<uint16_t>(32)) {
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            if constexpr (DirectFinalizeK) {
                StoreNdFromEvenOddVf(dkOutBf + static_cast<uint32_t>(r) * 128U, zero, zero, m16, m128);
            }
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dbetaDst0 + r, zero, lane0);
        }
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    uint32_t n32 = 32;
    MaskReg m32 = UpdateMask<float>(n32);
    uint32_t nValid = clen;
    MaskReg mValid = UpdateMask<float>(nValid);
    RegTensor<float> db0, bd0;
    LoadAlign(db0, dbetaDst0);
    LoadAlign(bd0, betaDeriv0);
    Mul(db0, db0, bd0, m32);
    Select(db0, db0, zero, mValid);
    StoreAlign(dbetaDst0, db0, m32);
}

// Pure-PIPE_V small FP32 zeroing (count <= 64) - eliminates PIPE_S hazards under --cce-auto-sync=off
__aicore__ inline void ZeroFp32SmallVF(__ubuf__ float *dst, uint32_t count)
{
    __VEC_SCOPE__
    {
        uint32_t n = count;
        MaskReg m = UpdateMask<float>(n);
        RegTensor<float> z;
        Duplicate(z, 0.0f, m);
        StoreAlign(dst, z, m);
    }
}

// Pure-PIPE_V pair addition: dst[0..1] += add[0..1]
__aicore__ inline void AddFp32PairVF(__ubuf__ float *dst, __ubuf__ float *add)
{
    __VEC_SCOPE__
    {
        uint32_t n2 = 2;
        MaskReg m2 = UpdateMask<float>(n2);
        RegTensor<float> a, b;
        LoadAlign(a, dst);
        LoadAlign(b, add);
        Add(a, a, b, m2);
        StoreAlign(dst, a, m2);
    }
}

// Pure-PIPE_V deinterleave: dstA[h] = interleaved[2*h], dstB[h] = interleaved[2*h + 1] for h in [0, hv)
__aicore__ inline void SplitInterleavedPairVF(__ubuf__ float *dstA, __ubuf__ float *dstB,
                                              __ubuf__ float *interleaved, uint32_t hv)
{
    __VEC_SCOPE__
    {
        MaskReg m64 = CreateMask<float, MaskPattern::ALL>();
        RegTensor<int32_t> lane64, sub32, idxE, idxO;
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(lane64, 0);
        Adds(sub32, lane64, -32, m64);
        MaskReg mHi32;
        CompareScalar<int32_t, CMPMODE::GE>(mHi32, lane64, 32, m64);
        Select(idxE, sub32, lane64, mHi32);
        Add(idxE, idxE, idxE, m64);
        Adds(idxO, idxE, 1, m64);

        const uint16_t blocks = static_cast<uint16_t>((hv + 63U) / 64U);
        for (uint16_t b = 0; b < blocks; ++b) {
            const uint32_t hOff = static_cast<uint32_t>(b) * 64U;
            const uint32_t rem = hv - hOff;
            uint32_t cnt = (rem < 64U) ? rem : 64U;
            MaskReg mOut = UpdateMask<float>(cnt);
            RegTensor<float> a0, a1, eLo, eHi, oLo, oHi, even, odd;
            LoadAlign(a0, interleaved + hOff * 2U);
            LoadAlign(a1, interleaved + hOff * 2U + 64U);
            Gather(eLo, a0, (RegTensor<uint32_t> &)idxE);
            Gather(eHi, a1, (RegTensor<uint32_t> &)idxE);
            Select(even, eHi, eLo, mHi32);
            Gather(oLo, a0, (RegTensor<uint32_t> &)idxO);
            Gather(oHi, a1, (RegTensor<uint32_t> &)idxO);
            Select(odd, oHi, oLo, mHi32);
            StoreAlign(dstA + hOff, even, mOut);
            StoreAlign(dstB + hOff, odd, mOut);
        }
    }
}

// Scale tight ND BF16 [32, vCols] (vCols in {32, 64}) by rowScale * extraScale in-place -> Padded NZ [32, vCols].
// Gather-free 2-pass VF for V-dimension split Phase A-Lite / B-Lite!
__simd_vf__ inline void ScaleRowsSmallColsToPaddedNzVF(__ubuf__ bfloat16_t *srcInPlace, __ubuf__ float *rowScale,
                                                       __ubuf__ bfloat16_t *nzDst, float extraScale,
                                                       uint32_t clen, uint32_t vCols)
{
    uint32_t nCols = vCols;
    MaskReg mF = UpdateMask<float>(nCols);
    uint32_t nColsBf = vCols;
    MaskReg mBf = UpdateMask<bfloat16_t>(nColsBf);
    RegTensor<float> ex;
    Duplicate(ex, extraScale, mF);
    const uint16_t cnt = static_cast<uint16_t>(clen);
    for (uint16_t r = 0; r < cnt; ++r) {
        const uint32_t off = static_cast<uint32_t>(r) * vCols;
        RegTensor<bfloat16_t> bIn, bOut;
        RegTensor<float> f, s;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(bIn, srcInPlace + off);
        Cast<float, bfloat16_t, kCastB162B32>(f, bIn, mF);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(s, rowScale + r);
        Mul(s, s, ex, mF);
        Mul(f, f, s, mF);
        Cast<bfloat16_t, float, kCastB322B16>(bOut, f, mF);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(srcInPlace + off, bOut, mF);
    }
    if (cnt < static_cast<uint16_t>(32)) {
        RegTensor<float> z;
        RegTensor<bfloat16_t> bz;
        Duplicate(z, 0.0f, mF);
        Cast<bfloat16_t, float, kCastB322B16>(bz, z, mF);
        for (uint16_t r = cnt; r < static_cast<uint16_t>(32); ++r) {
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(srcInPlace + static_cast<uint32_t>(r) * vCols, bz, mF);
        }
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t r = 0; r < static_cast<uint16_t>(32); ++r) {
        RegTensor<bfloat16_t> rowBf;
        LoadAlign(rowBf, srcInPlace + static_cast<uint32_t>(r) * vCols);
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
            nzDst + static_cast<uint32_t>(r) * 16U, rowBf, kNz32BlkStride, mBf);
    }
}

}  // namespace GdnBwd32

#endif  // FLASH_GDN_GRAD_VF_H
