#pragma once
#include "projection_types.h"
#include "recurrence.h"
#include "catlass/gemm/block/block_mmad_mx_tla.hpp"

namespace kda {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
namespace quant_simd {
using namespace AscendC::MicroAPI;

__simd_vf__ inline void ZeroBlock1024Vf(__ubuf__ uint16_t *dst)
{
    auto m = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint16_t> z;
    Duplicate(z, uint16_t(0), m);
#pragma unroll
    for (uint16_t k = 0; k < 8; ++k) {
        StoreAlign(dst + k * 128, z, m);
    }
}

__simd_callee__ inline void QuantizeHalfLane(
    RegTensor<uint16_t> &codeOut, RegTensor<uint16_t> &raw, RegTensor<int16_t> &mag, RegTensor<int16_t> &sk,
    RegTensor<int16_t> &c127, RegTensor<int16_t> &cFive, RegTensor<int16_t> &cOne, RegTensor<int16_t> &cZero,
    RegTensor<uint16_t> &u128, uint32_t algorithm, MaskReg &m16, MaskReg &mU16)
{
    using I16 = RegTensor<int16_t>;
    using U16 = RegTensor<uint16_t>;
    I16 exp, low7, mant, t, te;
    MaskReg mCond;
    ShiftRights(exp, mag, int16_t(7), m16);
    And(low7, mag, c127, m16);
    Adds(t, low7, int16_t(128), m16);
    Compares<int16_t, AscendC::CMPMODE::EQ>(mCond, exp, int16_t(0), m16);
    Select(mant, low7, t, mCond);
    Select(exp, cOne, exp, mCond);

    Compares<int16_t, AscendC::CMPMODE::LT>(mCond, mant, int16_t(16), m16);
    ShiftLefts(t, mant, int16_t(4), m16);
    Select(mant, t, mant, mCond);
    Adds(te, exp, int16_t(-4), m16);
    Select(exp, te, exp, mCond);

    Compares<int16_t, AscendC::CMPMODE::LT>(mCond, mant, int16_t(64), m16);
    ShiftLefts(t, mant, int16_t(2), m16);
    Select(mant, t, mant, mCond);
    Adds(te, exp, int16_t(-2), m16);
    Select(exp, te, exp, mCond);

    Compares<int16_t, AscendC::CMPMODE::LT>(mCond, mant, int16_t(128), m16);
    ShiftLefts(t, mant, int16_t(1), m16);
    Select(mant, t, mant, mCond);
    Adds(te, exp, int16_t(-1), m16);
    Select(exp, te, exp, mCond);

    I16 fp8Exp, shift, safeShift, whole, rest, halfStep, val;
    Sub(fp8Exp, exp, sk, m16);
    Adds(fp8Exp, fp8Exp, int16_t(7), m16);
    Sub(t, cFive, fp8Exp, m16);
    Duplicate(te, int16_t(4), m16);
    Compares<int16_t, AscendC::CMPMODE::GT>(mCond, fp8Exp, int16_t(0), m16);
    Select(shift, te, t, mCond);
    Mins(safeShift, shift, int16_t(8), m16);

    ShiftRight(whole, mant, safeShift, m16);
    ShiftLeft(t, whole, safeShift, m16);
    Sub(rest, mant, t, m16);
    Adds(te, safeShift, int16_t(-1), m16);
    ShiftLeft(halfStep, cOne, te, m16);
    And(t, whole, cOne, m16);
    Add(rest, rest, t, m16);
    Compare<int16_t, AscendC::CMPMODE::GT>(mCond, rest, halfStep, m16);
    Select(t, cOne, cZero, mCond);
    Add(whole, whole, t, m16);

    Adds(t, fp8Exp, int16_t(-1), m16);
    Maxs(t, t, int16_t(0), m16);
    ShiftLefts(t, t, int16_t(3), m16);
    Add(val, t, whole, m16);
    Mins(val, val, int16_t(126), m16);

    Compares<int16_t, AscendC::CMPMODE::EQ>(mCond, mant, int16_t(0), m16);
    Select(val, cZero, val, mCond);
    Compares<int16_t, AscendC::CMPMODE::GE>(mCond, shift, int16_t(9), m16);
    Select(val, cZero, val, mCond);
    Compares<int16_t, AscendC::CMPMODE::EQ>(mCond, sk, int16_t(255), m16);
    Select(val, cZero, val, mCond);
    if (!algorithm) {
        Compares<int16_t, AscendC::CMPMODE::EQ>(mCond, sk, int16_t(0), m16);
        Select(val, cZero, val, mCond);
    }

    U16 sign16;
    ShiftRights(sign16, raw, int16_t(8), mU16);
    And(sign16, sign16, u128, mU16);
    Or(codeOut, sign16, (U16 &)val, mU16);
}

// Pure SIMD RegBase BF16 -> MXFP8 (E4M3FN codes + E8M0 scales) quantization over 1024-element blocks (32 MX groups).
// Uses Ascend 950 hardware DIST_DINTLV_B16 dual-load + ReduceDataBlock<MAX> (vcgmax) + Gather (vselr) + ShiftLefts(8)|Or
// with named RegTensor variables (never C arrays of RegTensor!), achieving 100.000% bitwise identity across all 65,536 BF16 values.
__simd_vf__ inline void QuantizeBlocksVf(__ubuf__ uint16_t *in, __ubuf__ uint8_t *outCodes,
                                         __ubuf__ uint8_t *outScales, uint16_t numBlocks, uint32_t algorithm)
{
    using I16 = RegTensor<int16_t>;
    using U16 = RegTensor<uint16_t>;
    using I8 = RegTensor<int8_t>;
    using U8 = RegTensor<uint8_t>;
    auto m16 = CreateMask<int16_t, MaskPattern::ALL>();
    auto mU16 = CreateMask<uint16_t, MaskPattern::ALL>();
    auto m8All = CreateMask<uint8_t, MaskPattern::ALL>();
    auto m8_32 = CreateMask<uint8_t, MaskPattern::VL32>();

    I16 c7fff, c127, c255, cFive, cOne, cZero;
    U16 u128, uSeven, seq16, brcIdx16, mod8Idx16, grp8Idx16;
    U8 evenByteIdx8;
    Duplicate(c7fff, int16_t(0x7fff), m16);
    Duplicate(c127, int16_t(127), m16);
    Duplicate(c255, int16_t(255), m16);
    Duplicate(cFive, int16_t(5), m16);
    Duplicate(cOne, int16_t(1), m16);
    Duplicate(cZero, int16_t(0), m16);
    Duplicate(u128, uint16_t(128), mU16);
    Duplicate(uSeven, uint16_t(7), mU16);

    Arange((I16 &)seq16, int16_t(0));
    ShiftRights(brcIdx16, seq16, int16_t(4), mU16); // [0x16, 1x16, ..., 7x16]
    And(mod8Idx16, seq16, uSeven, mU16);            // [0..7, 0..7, ...]
    ShiftRights(grp8Idx16, seq16, int16_t(3), mU16); // [0x8, 1x8, 2x8, 3x8, ...]

    Arange((I8 &)evenByteIdx8, int8_t(0));
    ShiftLefts(evenByteIdx8, evenByteIdx8, int16_t(1), m8All); // [0, 2, 4, ..., 62, ...]

    for (uint16_t blk = 0; blk < numBlocks; ++blk) {
        __ubuf__ uint16_t *baseIn = in + uint32_t(blk) * 1024;
        __ubuf__ uint8_t *baseOut = outCodes + uint32_t(blk) * 1024;
        I16 sc32;
        Duplicate(sc32, int16_t(0), m16);

        for (uint16_t p = 0; p < 4; ++p) {
            U16 raw0, raw1;
            LoadAlign<uint16_t, LoadDist::DIST_DINTLV_B16>(raw0, raw1, baseIn + uint32_t(p) * 256);

            I16 mag0, mag1, mMax, gmax;
            And(mag0, (I16 &)raw0, c7fff, m16);
            And(mag1, (I16 &)raw1, c7fff, m16);
            Max(mMax, mag0, mag1, m16);
            ReduceDataBlock<ReduceType::MAX>(gmax, mMax, m16); // lanes 0..7 = exact 8 group maxima

            I16 scale8;
            ShiftRights(scale8, gmax, int16_t(7), m16);
            Adds(scale8, scale8, int16_t(-8), m16);
            if (algorithm) {
                I16 rem, bump;
                MaskReg gt96;
                And(rem, gmax, c127, m16);
                Compares<int16_t, AscendC::CMPMODE::GT>(gt96, rem, int16_t(96), m16);
                Select(bump, cOne, cZero, gt96);
                Add(scale8, scale8, bump, m16);
            }
            Maxs(scale8, scale8, int16_t(0), m16);
            {
                MaskReg isInfNan;
                Compares<int16_t, AscendC::CMPMODE::GE>(isInfNan, gmax, int16_t(0x7f80), m16);
                Select(scale8, c255, scale8, isInfNan);
            }

            U16 scRep, skU16;
            Gather(scRep, (U16 &)scale8, mod8Idx16);
            {
                MaskReg mPutP;
                Compares<int16_t, AscendC::CMPMODE::EQ>(mPutP, (I16 &)grp8Idx16, int16_t(p), m16);
                Select(sc32, (I16 &)scRep, sc32, mPutP);
            }
            Gather(skU16, (U16 &)scale8, brcIdx16);
            I16 sk = (I16 &)skU16;

            U16 code0, code1, odHi, packed16;
            QuantizeHalfLane(code0, raw0, mag0, sk, c127, cFive, cOne, cZero, u128, algorithm, m16, mU16);
            QuantizeHalfLane(code1, raw1, mag1, sk, c127, cFive, cOne, cZero, u128, algorithm, m16, mU16);
            ShiftLefts(odHi, code1, int16_t(8), mU16);
            Or(packed16, code0, odHi, mU16);
            StoreAlign(baseOut + uint32_t(p) * 256, (U8 &)packed16, m8All);
        }

        U8 scaleOut8;
        Gather(scaleOut8, (U8 &)sc32, evenByteIdx8);
        StoreAlign(outScales + uint32_t(blk) * 32, scaleOut8, m8_32);
    }
}
} // namespace quant_simd

CATLASS_DEVICE void QuantizeHiddenSimd(Catlass::Arch::Resource<Arch> &resource, GM_ADDR hiddenAddr,
                                              GM_ADDR codesAddr, GM_ADDR scalesAddr, uint32_t rows,
                                              uint32_t hiddenWidth, uint32_t core, uint32_t cores, uint32_t algorithm)
{
    constexpr uint32_t kBatchBlocks = 8; // 8 * 1024 elements = 16 KiB BF16 in, 8 KiB FP8 codes, 256 B scales per slot
    constexpr uint32_t kSlotStride = 32768;
    static_assert(kMxUbOffset + 2 * kSlotStride <= Arch::UB_SIZE, "QuantizeHiddenSimd UB footprint exceeds UB_SIZE");

    const uint64_t elements = uint64_t(rows) * hiddenWidth;
    const uint64_t fullBlocks = elements / 1024;
    const uint64_t b0 = fullBlocks * core / cores;
    const uint64_t b1 = fullBlocks * (core + 1) / cores;
    const uint32_t tailElem = static_cast<uint32_t>(elements - fullBlocks * 1024);
    const uint32_t tailOwner = fullBlocks < cores ? static_cast<uint32_t>(fullBlocks) : (cores - 1);
    const bool hasTail = tailElem > 0 && core == tailOwner;
    if (b0 >= b1 && !hasTail) {
        return;
    }

    AscendC::GlobalTensor<uint16_t> hiddenGm;
    AscendC::GlobalTensor<uint8_t> codesGm, scalesGm;
    hiddenGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(hiddenAddr));
    codesGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(codesAddr));
    scalesGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(scalesAddr));

    if (b0 < b1) {
        auto *pipe = GetTPipePtr();
        AscendC::TEventID evM2V = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
        AscendC::TEventID evVM3 = pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
        AscendC::TEventID evVM2[2] = {
            pipe->AllocEventID<AscendC::HardEvent::V_MTE2>(),
            pipe->AllocEventID<AscendC::HardEvent::V_MTE2>(),
        };
        AscendC::TEventID evM3V[2] = {
            pipe->AllocEventID<AscendC::HardEvent::MTE3_V>(),
            pipe->AllocEventID<AscendC::HardEvent::MTE3_V>(),
        };
        bool pendVM2[2] = {false, false};
        bool pendM3V[2] = {false, false};

        const uint64_t totalBlocks = b1 - b0;
        const uint64_t numChunks = (totalBlocks + kBatchBlocks - 1) / kBatchBlocks;

        // Preload chunk 0 into slot 0
        {
            const uint32_t cnt0 = totalBlocks < kBatchBlocks ? static_cast<uint32_t>(totalBlocks) : kBatchBlocks;
            auto in0 = resource.ubBuf.template GetBufferByByte<uint16_t>(kMxUbOffset);
            AscendC::DataCopy(in0, hiddenGm[b0 * 1024], cnt0 * 1024);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evM2V);
        }

        for (uint64_t c = 0; c < numChunks; ++c) {
            const uint32_t s = static_cast<uint32_t>(c & 1u);
            const uint32_t ns = s ^ 1u;
            const uint64_t curBlk = b0 + c * kBatchBlocks;
            const uint32_t cnt = (b1 - curBlk) < kBatchBlocks ? static_cast<uint32_t>(b1 - curBlk) : kBatchBlocks;

            // Wait current chunk's MTE2 load before queuing next chunk's MTE2 prefetch
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evM2V);
            if (c + 1 < numChunks) {
                const uint64_t nextBlk = curBlk + kBatchBlocks;
                const uint32_t nextCnt =
                    (b1 - nextBlk) < kBatchBlocks ? static_cast<uint32_t>(b1 - nextBlk) : kBatchBlocks;
                if (pendVM2[ns]) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVM2[ns]);
                    pendVM2[ns] = false;
                }
                auto inNext = resource.ubBuf.template GetBufferByByte<uint16_t>(kMxUbOffset + ns * kSlotStride);
                AscendC::DataCopy(inNext, hiddenGm[nextBlk * 1024], nextCnt * 1024);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evM2V);
            }

            if (pendM3V[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evM3V[s]);
                pendM3V[s] = false;
            }
            const uint32_t baseOff = kMxUbOffset + s * kSlotStride;
            auto inCur = resource.ubBuf.template GetBufferByByte<uint16_t>(baseOff);
            auto codeCur = resource.ubBuf.template GetBufferByByte<uint8_t>(baseOff + 16384);
            auto scaleCur = resource.ubBuf.template GetBufferByByte<uint8_t>(baseOff + 24576);

            quant_simd::QuantizeBlocksVf((__ubuf__ uint16_t *)inCur.GetPhyAddr(),
                                         (__ubuf__ uint8_t *)codeCur.GetPhyAddr(),
                                         (__ubuf__ uint8_t *)scaleCur.GetPhyAddr(), static_cast<uint16_t>(cnt),
                                         algorithm);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVM2[s]);
            pendVM2[s] = true;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVM3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVM3);

            AscendC::DataCopy(codesGm[curBlk * 1024], codeCur, cnt * 1024);
            AscendC::DataCopy(scalesGm[curBlk * 32], scaleCur, cnt * 32);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evM3V[s]);
            pendM3V[s] = true;
        }

        for (uint32_t s = 0; s < 2; ++s) {
            if (pendVM2[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVM2[s]);
            }
            if (pendM3V[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evM3V[s]);
            }
            pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evVM2[s]);
            pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evM3V[s]);
        }
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evM2V);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evVM3);
    }

    if (hasTail) {
        auto in0 = resource.ubBuf.template GetBufferByByte<uint16_t>(kMxUbOffset);
        auto code0 = resource.ubBuf.template GetBufferByByte<uint8_t>(kMxUbOffset + 16384);
        auto scale0 = resource.ubBuf.template GetBufferByByte<uint8_t>(kMxUbOffset + 24576);
        quant_simd::ZeroBlock1024Vf((__ubuf__ uint16_t *)in0.GetPhyAddr());
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(in0, hiddenGm[fullBlocks * 1024],
                             AscendC::DataCopyExtParams{1, tailElem * 2u, 0, 0, 0},
                             AscendC::DataCopyPadExtParams<uint16_t>{});
        AscendC::PipeBarrier<PIPE_ALL>();
        quant_simd::QuantizeBlocksVf((__ubuf__ uint16_t *)in0.GetPhyAddr(),
                                     (__ubuf__ uint8_t *)code0.GetPhyAddr(),
                                     (__ubuf__ uint8_t *)scale0.GetPhyAddr(), 1, algorithm);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(codesGm[fullBlocks * 1024], code0,
                             AscendC::DataCopyExtParams{1, tailElem, 0, 0, 0});
        AscendC::DataCopyPad(scalesGm[fullBlocks * 32], scale0,
                             AscendC::DataCopyExtParams{1, (tailElem + 31u) / 32u, 0, 0, 0});
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}
#endif

template <uint32_t maxRows, uint32_t ForceCols = 0>
__aicore__ __attribute__((noinline)) void ProjectMxQkvTile(Catlass::Arch::Resource<Arch> &resource, GM_ADDR codes, GM_ADDR scales,
                                 GM_ADDR weights, GM_ADDR weightScales, GM_ADDR projected, uint32_t rows,
                                 uint32_t channels, uint32_t tileRows, uint32_t K,
                                 uint32_t firstHead = 0, uint32_t headCount = 0, uint32_t workerLimit = 0)
{
    const uint32_t workers = workerLimit ? workerLimit : uint32_t(AscendC::GetBlockNum());
    if (AscendC::GetBlockIdx() >= workers) {
        return;
    }
    using F8 = float8_e4m3_t;
    using S8 = float8_e8m0_t;
    using NZ = Catlass::layout::zN;
    const uint32_t groups = K / 32;
    auto layoutA = tla::MakeLayout<F8, Row>(rows, K);
    auto layoutB = tla::MakeLayout<F8, NZ>(K, channels);
    auto layoutSA = tla::MakeMxScaleLayout<S8, Row, false>(rows, groups);
    auto layoutSB = tla::MakeMxScaleLayout<S8, Row, true>(groups, channels);
    auto layoutC = tla::MakeLayout<Bf, Row>(rows, channels);
    using MxCopy = Catlass::Gemm::Tile::PackedMxTileCopyTla<Arch, F8, Row, F8, NZ, S8, decltype(layoutSA),
                                                            S8, decltype(layoutSB), Bf, Row>;
    using MxTile = Catlass::Gemm::Tile::TileMmadTla<Arch, F8, typename MxCopy::LayoutTagL1A>;
    constexpr uint32_t tileCols = ForceCols ? ForceCols : ((maxRows <= 192 || maxRows > 288) ? 128 : 192);
    // Micro-batch TileM=16: K=7168 = 7 * 1024 (zero tail), L1 = 2*(16+128)*1024*(33/32) = 297 KiB (128 cols)
    // or 2*(16+160)*1024*(33/32) = 363 KiB (160 cols) <= 512 KiB; L0B = 64 KiB (128x256) or 40 KiB (160x128).
    constexpr uint32_t tileK = ForceCols == 288 ? (maxRows <= 96 ? 512 : 384)
                                                : (ForceCols == 256 ? (maxRows <= 16 ? 768 : 512)
                                                : (ForceCols == 192 ? (maxRows <= 16 ? 1024 : 512)
                                                                    : (maxRows <= 64 ? 1024
                                                                                     : (maxRows <= 192 ? 768 : (maxRows <= 288 ? 512 : 384)))));
    constexpr uint32_t tileL0K = ForceCols == 288 ? 64
                                                  : ((ForceCols == 256 || ForceCols == 192 || ForceCols == 160) ? 128
                                                                                            : (maxRows <= 128 ? 256 : (maxRows <= 256 ? 128 : 64)));
    using MxBlock = Catlass::Gemm::Block::BlockMmadTla<Catlass::Gemm::MmadMx<Arch, true, 2>,
        tla::Shape<tla::Int<maxRows>, tla::Int<tileCols>, tla::Int<tileK>>,
        tla::Shape<tla::Int<maxRows>, tla::Int<tileCols>, tla::Int<tileL0K>>,
        F8, F8, Bf, void, MxCopy, MxTile>;
    AscendC::GlobalTensor<F8> x, w;
    AscendC::GlobalTensor<S8> sx, sw;
    AscendC::GlobalTensor<Bf> y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ F8 *>(codes));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ F8 *>(weights));
    sx.SetGlobalBuffer(reinterpret_cast<__gm__ S8 *>(scales));
    sw.SetGlobalBuffer(reinterpret_cast<__gm__ S8 *>(weightScales));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(projected));
    // Conditional L2 Cache Hint: keep CACHE_MODE_NORMAL for N <= 6 (41.2 MB fits in 128 MiB L2) and whenever
    // M-split > 1 (rows > tileRows, e.g. N <= 12 large-T 2D tiles sharing weights across M-groups in L2);
    // keep CACHE_MODE_DISABLE when rowTiles == 1 and N > 6 (80.5 MB / 617 MB one-use weights would evict activations).
    if (rows <= tileRows && channels > 6 * 384) {
        w.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        sw.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    auto a = tla::MakeTensor(x, layoutA, Catlass::Arch::PositionGM{});
    auto b = tla::MakeTensor(w, layoutB, Catlass::Arch::PositionGM{});
    auto sa = tla::MakeTensor(sx, layoutSA, Catlass::Arch::PositionGM{});
    auto sb = tla::MakeTensor(sw, layoutSB, Catlass::Arch::PositionGM{});
    auto c = tla::MakeTensor(y, layoutC, Catlass::Arch::PositionGM{});
    const uint32_t regularPanels = (uint64_t(channels) + tileCols - 1) / tileCols;
    const uint64_t rowTiles = (uint64_t(rows) + tileRows - 1) / tileRows;
    const uint32_t nzBlocks = channels / 32;
    const uint32_t rawPerPlane = (headCount > 0 && ((headCount * 128) % tileCols == 0)) ? ((headCount * 128) / tileCols) : 0;
    const bool fullHeadPanels = rawPerPlane > 0 && (3 * rawPerPlane >= workers);
    const uint32_t perPlanePanels = fullHeadPanels ? rawPerPlane : 0;
    const bool distribute = !headCount && rowTiles == 1 && regularPanels < workers && nzBlocks >= workers;
    const uint32_t headTeamPanels = (headCount && rowTiles > 1 && workers >= rowTiles * 3)
                                        ? static_cast<uint32_t>(workers / rowTiles)
                                        : workers;
    const uint32_t panels = fullHeadPanels ? (3 * perPlanePanels)
                                           : ((headCount || distribute) ? headTeamPanels : regularPanels);
    MxBlock op(resource);
    for (uint64_t tile = AscendC::GetBlockIdx(); tile < rowTiles * panels;
         tile += workers) {
        const uint32_t row = tile / panels * tileRows;
        const uint32_t panel = tile % panels;
        uint32_t col = distribute ? uint64_t(nzBlocks) * panel / panels * 32 : panel * tileCols;
        const uint32_t m = rows - row < tileRows ? rows - row : tileRows;
        uint32_t n = distribute ? uint64_t(nzBlocks) * (panel + 1) / panels * 32 - col
                                      : (channels - col < tileCols ? channels - col : tileCols);
        if (fullHeadPanels) {
            const uint32_t plane = panel / perPlanePanels;
            const uint32_t localIdx = panel % perPlanePanels;
            col = plane * (channels / 3) + firstHead * 128 + localIdx * tileCols;
            n = tileCols;
        } else if (headCount) {
            const uint32_t plane = panel % 3, rank = panel / 3, team = (panels + 2 - plane) / 3;
            const uint32_t blocks = headCount * 4;
            const uint32_t start = uint64_t(blocks) * rank / team * 32;
            n = uint64_t(blocks) * (rank + 1) / team * 32 - start;
            col = plane * (channels / 3) + firstHead * 128 + start;
            if (!n) {
                continue;
            }
        }
        for (uint32_t subCol = col; subCol < col + n; subCol += tileCols) {
            const uint32_t subN = col + n - subCol < tileCols ? col + n - subCol : tileCols;
            auto aa = GetTile(a, tla::MakeCoord(row, 0), tla::MakeShape(m, K));
            auto bb = GetTile(b, tla::MakeCoord(0, subCol), tla::MakeShape(K, subN));
            auto cc = GetTile(c, tla::MakeCoord(row, subCol), tla::MakeShape(m, subN));
            auto as = GetTile(sa, tla::MakeCoord(row, 0), tla::MakeShape(m, groups));
            auto bs = GetTile(sb, tla::MakeCoord(0, subCol), tla::MakeShape(groups, subN));
            op(aa, bb, cc, Catlass::GemmCoord(m, subN, K), as, bs);
        }
    }
}
CATLASS_DEVICE void ProjectMxCoScheduledQkv18(Catlass::Arch::Resource<Arch> &resource, GM_ADDR codes, GM_ADDR weights,
                                              GM_ADDR weightScales, GM_ADDR result, uint32_t rows, uint32_t heads,
                                              uint32_t hidden, uint32_t firstHead)
{
    if (AscendC::GetBlockIdx() >= 18u) {
        return;
    }
    GM_ADDR scales = codes + uint64_t(rows) * hidden;
    // 6 heads = 2,304 cols = 18 AIC cores x 128 cols (ForceCols = 128, 946.2 KB/core)
    if (rows <= 16) {
        ProjectMxQkvTile<16, 128>(resource, codes, scales, weights, weightScales, result, rows, heads * 384, 16,
                                  hidden, firstHead, 6, 18);
    } else if (rows <= 32) {
        ProjectMxQkvTile<32, 128>(resource, codes, scales, weights, weightScales, result, rows, heads * 384, 32,
                                  hidden, firstHead, 6, 18);
    } else if (rows <= 64) {
        ProjectMxQkvTile<64, 128>(resource, codes, scales, weights, weightScales, result, rows, heads * 384, 64,
                                  hidden, firstHead, 6, 18);
    } else if (rows <= 128) {
        ProjectMxQkvTile<128, 128>(resource, codes, scales, weights, weightScales, result, rows, heads * 384, 128,
                                   hidden, firstHead, 6, 18);
    } else {
        ProjectMxQkvTile<192, 128>(resource, codes, scales, weights, weightScales, result, rows, heads * 384, 192,
                                   hidden, firstHead, 6, 18);
    }
}

CATLASS_DEVICE void ProjectMxHeads(Catlass::Arch::Resource<Arch> &resource, GM_ADDR codes, GM_ADDR weights,
                                  GM_ADDR weightScales, GM_ADDR result, uint32_t rows, uint32_t heads,
                                  uint32_t hidden, uint32_t first, uint32_t count)
{
    GM_ADDR scales = codes + uint64_t(rows) * hidden;
    if (count > 0 && count <= 8 && rows >= 256 && rows <= 384 && hidden == 7168 && AscendC::GetBlockNum() == 32) {
        const uint32_t tileRows = ((rows + 1) / 2 + 15) / 16 * 16; // 2 M-tiles x 16 N-panels = 32 cores single-wave!
        ProjectMxQkvTile<192, 192>(resource, codes, scales, weights, weightScales, result, rows, heads * 384,
                                   tileRows, hidden, first, count);
        return;
    }
    if (rows <= 16) {
        ProjectMxQkvTile<16>(resource, codes, scales, weights, weightScales, result, rows, heads * 384, 16,
                             hidden, first, count);
    } else if (rows <= 128) {
        ProjectMxQkvTile<128>(resource, codes, scales, weights, weightScales, result, rows, heads * 384, 128,
                              hidden, first, count);
    } else if (rows <= 192) {
        ProjectMxQkvTile<192>(resource, codes, scales, weights, weightScales, result, rows, heads * 384, 192,
                              hidden, first, count);
    } else if (rows <= 256) {
        ProjectMxQkvTile<256>(resource, codes, scales, weights, weightScales, result, rows, heads * 384, 256,
                              hidden, first, count);
    } else if (rows <= 288) {
        ProjectMxQkvTile<288>(resource, codes, scales, weights, weightScales, result, rows, heads * 384, 288,
                              hidden, first, count);
    } else {
        ProjectMxQkvTile<384>(resource, codes, scales, weights, weightScales, result, rows, heads * 384, 384,
                              hidden, first, count);
    }
}
CATLASS_DEVICE void ProjectMxQkv(Catlass::Arch::Resource<Arch> &resource, GM_ADDR codes, GM_ADDR scales,
                                 GM_ADDR weights, GM_ADDR weightScales, GM_ADDR projected, uint32_t rows,
                                 uint32_t channels, uint32_t hidden)
{
    const uint32_t panels = (channels + 127) / 128, workers = AscendC::GetBlockNum();
    const uint32_t largePanels = (channels + 191) / 192;
    const uint64_t defaultTiles = (uint64_t(rows) + 127) / 128;
    const uint64_t defaultWaves = (defaultTiles * panels + workers - 1) / workers;
    // Exact analytical 2D (M x N) full-chip crossovers: N=6 at rows > 192 (eliminating T=252->256 -12.80 us cliff), N=12 at rows >= 256:
    if ((workers == 32 || workers == 28) && hidden == 7168 && rows <= 16) {
        if (channels == 12 * 384) {
            if (workers == 32) {
                // 32/32 cores 1D distribute: 144 NZ blocks -> 16 even cores x 128 cols + 16 odd cores x 160 cols
                ProjectMxQkvTile<16, 160>(resource, codes, scales, weights, weightScales, projected, rows, channels, 16, hidden);
            } else {
                // 28/28 cores 1D distribute: 144 NZ blocks -> 24 cores x 160 cols + 4 cores x 192 cols
                ProjectMxQkvTile<16, 192>(resource, codes, scales, weights, weightScales, projected, rows, channels, 16, hidden);
            }
            return;
        }
        ProjectMxQkvTile<16>(resource, codes, scales, weights, weightScales, projected, rows, channels, 16, hidden);
        return;
    }
    if ((workers == 32 || workers == 28) && hidden == 7168 && rows <= 384) {
        if (channels == 6 * 384) {
            if (rows <= 32) {
                ProjectMxQkvTile<32>(resource, codes, scales, weights, weightScales, projected, rows, channels, 32, hidden);
                return;
            }
            if (rows <= 64) {
                ProjectMxQkvTile<64>(resource, codes, scales, weights, weightScales, projected, rows, channels, 64, hidden);
                return;
            }
            if (rows > 192) {
                if (workers == 32) {
                    const uint32_t tileRows = ((rows + 3) / 4 + 15) / 16 * 16; // <= 96 rows x 4 M-tiles x 8 N-panels = 32/32 cores!
                    ProjectMxQkvTile<96, 288>(resource, codes, scales, weights, weightScales, projected, rows, channels, tileRows, hidden);
                } else {
                    const uint32_t tileRows = ((rows + 2) / 3 + 15) / 16 * 16; // <= 128 rows x 3 M-tiles x 9 N-panels (256 cols) = 27/28 cores!
                    ProjectMxQkvTile<128, 256>(resource, codes, scales, weights, weightScales, projected, rows, channels, tileRows, hidden);
                }
                return;
            }
            if (rows > 128) {
                // 28/32 cores 1D distribute with tileK=768, tileL0K=128
                ProjectMxQkvTile<192>(resource, codes, scales, weights, weightScales, projected, rows, channels, 192, hidden);
                return;
            }
        }
        if (workers == 32 && channels == 12 * 384 && rows >= 256) {
            const uint32_t tileRows = ((rows + 1) / 2 + 15) / 16 * 16; // <= 192 rows x 2 M-tiles x 16 N-panels = 32/32 cores!
            ProjectMxQkvTile<192, 288>(resource, codes, scales, weights, weightScales, projected, rows, channels, tileRows, hidden);
            return;
        }
    }
    if (rows > 288 && rows <= 384 && panels >= workers) {
        ProjectMxQkvTile<384>(resource, codes, scales, weights, weightScales, projected, rows, channels, 384, hidden);
        return;
    }
    constexpr uint32_t maxRows = 288;
    const uint64_t minTiles = (uint64_t(rows) + maxRows - 1) / maxRows;
    const uint64_t minWaves = (minTiles * largePanels + workers - 1) / workers;
    if (minWaves < defaultWaves) {
        const uint64_t tiles = minWaves * workers / largePanels;
        const uint32_t tileRows = ((rows + tiles - 1) / tiles + 15) / 16 * 16;
        ProjectMxQkvTile<maxRows>(resource, codes, scales, weights, weightScales, projected, rows, channels, tileRows, hidden);
    } else {
        ProjectMxQkvTile<128>(resource, codes, scales, weights, weightScales, projected, rows, channels, 128, hidden);
    }
}
} // namespace kda
