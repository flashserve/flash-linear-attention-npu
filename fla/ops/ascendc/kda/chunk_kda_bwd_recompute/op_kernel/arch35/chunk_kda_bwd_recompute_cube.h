/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_KDA_BWD_RECOMPUTE_ARCH35_CUBE_H
#define CHUNK_KDA_BWD_RECOMPUTE_ARCH35_CUBE_H

#ifndef CATLASS_ARCH
#define CATLASS_ARCH 3510
#endif

#include "../chunk_kda_bwd_recompute_struct.h"
#include "../chunk_kda_bwd_recompute_common.h"
#include "chunk_kda_bwd_recompute_common.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

using namespace Catlass;
using namespace tla;

namespace KDA {

template <typename QkType>
class ChunkKdaBwdRecomputeCubeProcess {
public:
    using ArchTag = Catlass::Arch::Ascend950;
    using LayoutTagA = layout::RowMajor;
    using LayoutTagB = layout::RowMajor;
    using LayoutTagC = layout::RowMajor;
    using TileCopy =
        Gemm::Tile::PackedTileCopyTla<ArchTag, QkType, LayoutTagA, QkType, LayoutTagB, QkType, LayoutTagC>;
    using LayoutTagL1A = typename TileCopy::LayoutTagL1A;
    using LayoutTagL1B = typename TileCopy::LayoutTagL1B;
    using LayoutTagL0A = typename TileCopy::LayoutTagL0A;
    using LayoutTagL0B = typename TileCopy::LayoutTagL0B;
    using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;
    using TileMmad = Gemm::Tile::TileMmadTla<ArchTag, QkType, LayoutTagL1A>;
    using ElementAcc = typename TileCopy::ElementAccumulator;

    __aicore__ inline ChunkKdaBwdRecomputeCubeProcess(
        GM_ADDR a, GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR w, GM_ADDR u, GM_ADDR workspace)
        : a_(a), cuSeqlens_(cuSeqlens), chunkIndices_(chunkIndices), w_(w), u_(u), workspace_(workspace)
    {
        (void)workspace_;
    }

    __aicore__ inline void Init(const ChunkKdaBwdRecomputeTilingData *tiling)
    {
        B_ = static_cast<uint64_t>(tiling->B);
        Hv_ = static_cast<uint64_t>(tiling->Hv);
        T_ = static_cast<uint64_t>(tiling->T);
        K_ = static_cast<uint64_t>(tiling->K);
        V_ = static_cast<uint64_t>(tiling->V);
        chunkNum_ = static_cast<uint64_t>(tiling->chunkNum);
        chunkSize_ = static_cast<uint64_t>(tiling->chunkSize);
        isVariable_ = tiling->isVariable;
        usedCoreNum_ = tiling->usedAic > 0 ? static_cast<uint32_t>(tiling->usedAic)
                                          : static_cast<uint32_t>(1);
    }

    __aicore__ inline void Process()
    {
        Arch::Resource<ArchTag> resource;
        AscendC::LocalTensor<QkType> aL1 = resource.l1Buf.template GetBufferByByte<QkType>(
            KdaBwdRecomputeArch35::kL1AOffset);
        AscendC::LocalTensor<QkType> l0A = resource.l0ABuf.template GetBufferByByte<QkType>(0);
        AscendC::LocalTensor<QkType> l0B = resource.l0BBuf.template GetBufferByByte<QkType>(0);
        AscendC::LocalTensor<ElementAcc> l0C0 = resource.l0CBuf.template GetBufferByByte<ElementAcc>(0);
        AscendC::LocalTensor<ElementAcc> l0C1 = resource.l0CBuf.template GetBufferByByte<ElementAcc>(
            KdaBwdRecomputeArch35::kL0CTileBytes);

        const uint32_t bt = KdaBwdRecomputeArch35::kBt;
        auto layoutL1A = tla::MakeLayout<QkType, LayoutTagL1A>(bt, bt);
        auto layoutL1B = tla::MakeLayout<QkType, LayoutTagL1B>(bt, KdaBwdRecomputeArch35::kPairN);

        CopyL1ToL0A copyL1ToL0A;
        CopyL1ToL0B copyL1ToL0B;
        TileMmad tileMmad;

        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(KdaBwdRecomputeArch35::kEventA);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(KdaBwdRecomputeArch35::kEventL0Inputs);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(KdaBwdRecomputeArch35::kEventL0C0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(KdaBwdRecomputeArch35::kEventL0C1);
        // Catlass CopyL0CToGm writes LOOP3_PARA before every FIX_L0C_TO_DST.
        // Program it once; local CopyL0CToGmNd does not repeat the SPR.
        AscendC::SetFixpipeNz2ndFlag(1, 1, 1);

        const uint32_t coreIdx = AscendC::GetBlockIdx();
        const uint32_t coreNum = usedCoreNum_ == 0 ? AscendC::GetBlockNum() : usedCoreNum_;
        LayoutTagA tagA = LayoutTagA::template MakeLayout<QkType>(chunkSize_, chunkSize_);
        LayoutTagC tagU = LayoutTagC::template MakeLayout<QkType>(chunkSize_, V_);
        LayoutTagC tagW = LayoutTagC::template MakeLayout<QkType>(chunkSize_, K_);
        auto layoutA = MakeLayoutFromTag(tagA);
        auto layoutU = MakeLayoutFromTag(tagU);
        auto layoutW = MakeLayoutFromTag(tagW);

        const uint64_t hv = (Hv_ == 0) ? 1 : Hv_;
        const uint64_t totalTasks = chunkNum_ * hv;
        uint64_t taskBegin = 0;
        uint64_t taskEnd = 0;
        KdaBwdRecomputeArch35::CoreTaskRange(
            coreIdx, coreNum, totalTasks, taskBegin, taskEnd);
        bool skipLoadA = false;
        if (taskBegin < taskEnd) {
            const uint64_t firstLoop = taskBegin / hv;
            const uint64_t lastLoop = (taskEnd - 1U) / hv;
            for (uint64_t loopIdx = firstLoop; loopIdx <= lastLoop; ++loopIdx) {
                uint32_t bos = 0;
                uint32_t eos = 0;
                KdaBwdRecomputeGetChunkOffset(
                    cuSeqlens_, chunkIndices_, B_, Hv_, T_, chunkSize_,
                    static_cast<uint32_t>(loopIdx), bos, eos, isVariable_);
                const uint32_t curChunkSize = eos - bos;
                uint32_t mActual = curChunkSize;
                if (mActual == 1) {
                    mActual = 16;
                }
                uint64_t hStart = 0;
                uint64_t hEnd = 0;
                KdaBwdRecomputeArch35::HeadsOnChunk(
                    taskBegin, taskEnd, hv, loopIdx, firstLoop, lastLoop, hStart, hEnd);
                for (uint64_t h = hStart; h < hEnd; ++h) {
                    const uint32_t slot = static_cast<uint32_t>(h & 1U);

                    AscendC::GlobalTensor<QkType> gmA;
                    AscendC::GlobalTensor<QkType> gmU;
                    AscendC::GlobalTensor<QkType> gmW;
                    gmA.SetGlobalBuffer((__gm__ QkType *)a_ + (h * T_ + bos) * chunkSize_);
                    gmU.SetGlobalBuffer((__gm__ QkType *)u_ + (h * T_ + bos) * V_);
                    gmW.SetGlobalBuffer((__gm__ QkType *)w_ + (h * T_ + bos) * K_);
                    // A keep L2 NORMAL. w/u stay in L2 NORMAL when w+u <= 96 MiB (75% of L2,
                    // leaving L2 headroom for A) to offload Fixpipe HBM writes; else BypassL2.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
                    const uint64_t wuTotalBytes = 2ULL * B_ * Hv_ * T_ * K_ * sizeof(QkType);
                    if (wuTotalBytes > KdaBwdRecomputeArch35::kL2WuKeepMaxBytes) {
                        KdaBwdRecomputeArch35::BypassL2(gmU);
                        KdaBwdRecomputeArch35::BypassL2(gmW);
                    }
#else
                    KdaBwdRecomputeArch35::BypassL2(gmU);
                    KdaBwdRecomputeArch35::BypassL2(gmW);
#endif

                    auto tensorAGm = tla::MakeTensor(gmA, layoutA, Arch::PositionGM{});
                    auto tensorUGm = tla::MakeTensor(gmU, layoutU, Arch::PositionGM{});
                    auto tensorWGm = tla::MakeTensor(gmW, layoutW, Arch::PositionGM{});
                    auto blockA = GetTile(
                        tensorAGm, tla::MakeCoord(0, 0), tla::MakeShape(curChunkSize, curChunkSize));
                    auto blockU = GetTile(
                        tensorUGm, tla::MakeCoord(0, 0),
                        tla::MakeShape(curChunkSize, static_cast<uint32_t>(V_)));
                    auto blockW = GetTile(
                        tensorWGm, tla::MakeCoord(0, 0),
                        tla::MakeShape(curChunkSize, static_cast<uint32_t>(K_)));

                    using CopyGmToL1A = typename TileCopy::template CopyGmToL1A<decltype(blockA)>;
                    CopyGmToL1A copyGmToL1A;

                    auto tensorL1A = tla::MakeTensor(aL1, layoutL1A, Arch::PositionL1{});
                    if (!skipLoadA) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(KdaBwdRecomputeArch35::kEventA);
                        copyGmToL1A(tensorL1A, blockA);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(KdaBwdRecomputeArch35::kEventA);
                    }
                    KdaBwdRecomputeArch35::AicWaitChunkReady<PIPE_MTE1>(slot);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(KdaBwdRecomputeArch35::kEventA);

                    auto rhs = resource.l1Buf.template GetBufferByByte<QkType>(
                        KdaBwdRecomputeArch35::VbSlotOffset(slot));
                    auto tensorL1B = tla::MakeTensor(rhs, layoutL1B, Arch::PositionL1{});
                    auto acc = slot == 0 ? l0C0 : l0C1;
                    const int32_t event = slot == 0 ? KdaBwdRecomputeArch35::kEventL0C0 :
                                                      KdaBwdRecomputeArch35::kEventL0C1;
                    auto tensorL0C = tla::MakeTensor(
                        acc, tla::MakeLayoutL0C(mActual, KdaBwdRecomputeArch35::kPairN), Arch::PositionL0C{});
                    ComputePair(copyL1ToL0A, copyL1ToL0B, tileMmad, tensorL1A, tensorL1B,
                                l0A, l0B, tensorL0C, mActual, curChunkSize, slot, event);

                    // A is free after its single L0 load. Queue the next head
                    // before FIX waits for this head's combined accumulator.
                    uint64_t nxtLoop = 0;
                    uint64_t nxtH = 0;
                    if (KdaBwdRecomputeArch35::NextChunkHead(
                            loopIdx, h, hEnd, lastLoop, nxtLoop, nxtH)) {
                        uint32_t nxtBos = bos;
                        uint32_t nxtEos = eos;
                        if (nxtLoop != loopIdx) {
                            KdaBwdRecomputeGetChunkOffset(
                                cuSeqlens_, chunkIndices_, B_, Hv_, T_, chunkSize_,
                                static_cast<uint32_t>(nxtLoop), nxtBos, nxtEos, isVariable_);
                        }
                        const uint32_t nxtChunk = nxtEos - nxtBos;
                        AscendC::GlobalTensor<QkType> gmANxt;
                        gmANxt.SetGlobalBuffer((__gm__ QkType *)a_ + (nxtH * T_ + nxtBos) * chunkSize_);
                        auto tensorAGmNxt = tla::MakeTensor(gmANxt, layoutA, Arch::PositionGM{});
                        auto blockANxt = GetTile(
                            tensorAGmNxt, tla::MakeCoord(0, 0),
                            tla::MakeShape(nxtChunk, nxtChunk));
                        using CopyGmToL1ANxt = typename TileCopy::template CopyGmToL1A<decltype(blockANxt)>;
                        CopyGmToL1ANxt copyGmToL1ANxt;
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(KdaBwdRecomputeArch35::kEventA);
                        copyGmToL1ANxt(tensorL1A, blockANxt);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(KdaBwdRecomputeArch35::kEventA);
                        skipLoadA = true;
                    } else {
                        skipLoadA = false;
                    }
                    StorePair(blockU, blockW, tensorL0C, curChunkSize, event);
                }
            }
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(KdaBwdRecomputeArch35::kEventA);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(KdaBwdRecomputeArch35::kEventL0Inputs);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(KdaBwdRecomputeArch35::kEventL0C0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(KdaBwdRecomputeArch35::kEventL0C1);
    }

private:
    template <typename TensorC, typename TensorL0C>
    __aicore__ inline void CopyL0CToGmNd(
        TensorC const &tensorC, TensorL0C const &tensorL0C, uint8_t unitFlag)
    {
        AscendC::DataCopyCO12DstParams params;
        params.nSize = tla::get<1>(tensorC.originShape());
        params.mSize = tla::get<0>(tensorC.originShape());
        params.dstStride = tla::get<0>(tensorC.stride());
        params.srcStride = tla::get<1, 1>(tensorL0C.stride()) / tla::get<0, 0>(tensorL0C.stride());
        params.quantPre = Gemm::Tile::CopyL0CToDstQuantMode<
            ArchTag, ElementAcc, QkType, Gemm::Tile::ScaleGranularity::NO_QUANT>::VALUE;
        params.nz2ndEn = true;
        params.reluPre = false;
        params.unitFlag = unitFlag;
        auto dstOffset = tensorC.layout()(tensorC.coord());
        auto srcOffset = tensorL0C.layout()(tensorL0C.coord());
        AscendC::DataCopy(tensorC.data()[dstOffset], tensorL0C.data()[srcOffset], params);
    }

    template <typename TensorL1A, typename TensorL1B, typename TensorL0C>
    __aicore__ inline void ComputePair(
        CopyL1ToL0A &copyA, CopyL1ToL0B &copyB, TileMmad &mmad,
        TensorL1A &a, TensorL1B &rhs, AscendC::LocalTensor<QkType> &l0A, AscendC::LocalTensor<QkType> &l0B,
        TensorL0C &acc, uint32_t m, uint32_t k, uint16_t slot, int32_t event)
    {
        using namespace KdaBwdRecomputeArch35;
        auto a0 = tla::MakeTensor(l0A, tla::MakeLayout<QkType, LayoutTagL0A>(m, k), Arch::PositionL0A{});
        auto b0 = tla::MakeTensor(l0B, tla::MakeLayout<QkType, LayoutTagL0B>(k, kPairN), Arch::PositionL0B{});
        auto tileA = GetTile(a, tla::MakeCoord(0, 0), tla::MakeShape(m, k));
        auto tileB = GetTile(rhs, tla::MakeCoord(0, 0), tla::MakeShape(k, kPairN));

        // The MMAD reads A and B together, so one event protects both L0 inputs.
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kEventL0Inputs);
        copyA(a0, tileA);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(kEventA);
        copyB(b0, tileB);
        AicSetChunkFree<PIPE_MTE1>(slot);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kEventMte1M);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kEventMte1M);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(event);
        mmad(acc, a0, b0, m, kPairN, k, true, 0b11);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kEventL0Inputs);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(event);
    }

    template <typename TensorU, typename TensorW, typename TensorL0C>
    __aicore__ inline void StorePair(TensorU &u, TensorW &w, TensorL0C &acc, uint32_t rows, int32_t event)
    {
        using namespace KdaBwdRecomputeArch35;
        // L0C's column pitch depends on the actual M tile. FIX writes only
        // valid rows, including the M=1 case with a physical 16-row MMAD.
        auto wTile = GetTile(acc, tla::MakeCoord(0, kV), tla::MakeShape(rows, kK));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(event);
        CopyL0CToGmNd(u, acc, 0b11);
        CopyL0CToGmNd(w, wTile, 0b11);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(event);
    }

    GM_ADDR a_;
    GM_ADDR cuSeqlens_;
    GM_ADDR chunkIndices_;
    GM_ADDR w_;
    GM_ADDR u_;
    GM_ADDR workspace_;
    uint64_t B_ = 0;
    uint64_t Hv_ = 0;
    uint64_t T_ = 0;
    uint64_t K_ = 128;
    uint64_t V_ = 128;
    uint64_t chunkNum_ = 0;
    uint64_t chunkSize_ = 64;
    uint32_t usedCoreNum_ = 1;
    int64_t isVariable_ = 0;
};

} // namespace KDA

#endif // CHUNK_KDA_BWD_RECOMPUTE_ARCH35_CUBE_H
