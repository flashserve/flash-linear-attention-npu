// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "catlass/arch/resource.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/gemm/tile/copy_l0c_to_gm.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace KcpShmem {

// Multiply a row-major FP32 transition by a state or a packed [E | M].
// The result goes to separate GM scratch so Vector can apply the residual.
class AffineProductArch22 {
    using Arch = Catlass::Arch::AtlasA2;
    using RowMajor = Catlass::layout::RowMajor;
    using TileCopy = Catlass::Gemm::Tile::PackedTileCopyTla<Arch, float, RowMajor, float, RowMajor, float, RowMajor>;
    using Mmad = Catlass::Gemm::Tile::TileMmadTla<Arch, float, typename TileCopy::LayoutTagL1A>;
    static constexpr uint32_t kWidth = 128;
    static constexpr uint32_t kRows = 64;
    static constexpr uint32_t kL1B = kRows * kWidth * sizeof(float);

public:
    template<uint32_t Cols>
    __aicore__ inline void Run(GM_ADDR lhs, GM_ADDR rhs, GM_ADDR output)
    {
        static_assert(Cols == kWidth || Cols == 2 * kWidth);
        using namespace AscendC;
        namespace ArchPosition = Catlass::Arch;
        SetHF32Mode(false);

        Catlass::Arch::Resource<Arch> resource;
        auto l1A = tla::MakeTensor(resource.l1Buf.GetBufferByByte<float>(0),
            tla::MakeLayout<float, typename TileCopy::LayoutTagL1A>(kRows, kWidth), ArchPosition::PositionL1{});
        auto l1B = tla::MakeTensor(resource.l1Buf.GetBufferByByte<float>(kL1B),
            tla::MakeLayout<float, typename TileCopy::LayoutTagL1B>(kWidth, kWidth), ArchPosition::PositionL1{});
        auto l0A = tla::MakeTensor(resource.l0ABuf.GetBufferByByte<float>(0),
            tla::MakeLayout<float, typename TileCopy::LayoutTagL0A>(kRows, kRows), ArchPosition::PositionL0A{});
        auto l0B = tla::MakeTensor(resource.l0BBuf.GetBufferByByte<float>(0),
            tla::MakeLayout<float, typename TileCopy::LayoutTagL0B>(kRows, kWidth), ArchPosition::PositionL0B{});
        auto l0C = tla::MakeTensor(resource.l0CBuf.GetBufferByByte<float>(0),
            tla::MakeLayoutL0C(kRows, kWidth), ArchPosition::PositionL0C{});

        const auto aLayout = tla::MakeLayoutFromTag(RowMajor(kRows, kWidth, 2 * kWidth));
        const auto bLayout = tla::MakeLayoutFromTag(RowMajor(kWidth, kWidth, Cols));
        typename TileCopy::CopyL1ToL0A copyA;
        typename TileCopy::CopyL1ToL0B copyB;
        Mmad multiply;
        for (uint32_t row = 0; row < kWidth; row += kRows) {
            auto a = tla::MakeTensor(Global(lhs, row * 2 * kWidth), aLayout, ArchPosition::PositionGM{});
            for (uint32_t col = 0; col < Cols; col += kWidth) {
                auto b = tla::MakeTensor(Global(rhs, col), bLayout, ArchPosition::PositionGM{});
                typename TileCopy::template CopyGmToL1A<decltype(a)>{}(l1A, a);
                typename TileCopy::template CopyGmToL1B<decltype(b)>{}(l1B, b);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                for (uint32_t inner = 0; inner < kWidth; inner += kRows) {
                    copyA(l0A, tla::GetTile(l1A, tla::MakeCoord(0, inner), tla::MakeShape(kRows, kRows)));
                    copyB(l0B, tla::GetTile(l1B, tla::MakeCoord(inner, 0), tla::MakeShape(kRows, kWidth)));
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    const bool first = inner == 0;
                    multiply(l0C, l0A, l0B, kRows, kWidth, kRows, first, first ? 0b10 : 0b11);
                    if (first) {
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    }
                }
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                FixpipeParamsV220 fix;
                fix.nSize = kWidth;
                fix.mSize = kRows;
                fix.srcStride = tla::get<1, 1>(l0C.stride()) / tla::get<0, 0>(l0C.stride());
                fix.dstStride = Cols;
                fix.quantPre = QuantMode_t::NoQuant;
                fix.reluEn = false;
                fix.unitFlag = 0b11;
                Fixpipe<float, float, CFG_ROW_MAJOR>(Global(output, row * Cols + col), l0C.data()[0], fix);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    __aicore__ inline AscendC::GlobalTensor<float> Global(GM_ADDR address, uint32_t offset)
    {
        AscendC::GlobalTensor<float> result;
        result.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(address) + offset);
        result.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        return result;
    }
};

} // namespace KcpShmem
