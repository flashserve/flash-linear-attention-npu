// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// BSD-3-Clause. BT32 原始 KK/QK 的独立 AIC 生产者。
#ifndef FLA_FLASHGDN_PIPE_SCORE_H
#define FLA_FLASHGDN_PIPE_SCORE_H

#if defined(__DAV_C220_CUBE__)
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 2201
#endif
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace FlashGdn {
namespace Stream32 {

struct ScoreCube {
    using Arch = Catlass::Arch::AtlasA2;
    using Copy = Catlass::Gemm::Tile::PackedTileCopyTla<Arch,
        bfloat16_t, Catlass::layout::RowMajor,
        bfloat16_t, Catlass::layout::ColumnMajor,
        float, Catlass::layout::RowMajor>;

    AscendC::LocalTensor<bfloat16_t> left_, right_, l0a_, l0b_;
    AscendC::LocalTensor<float> l0c_;

    __aicore__ inline void Init()
    {
        // L1 [0,16 KiB) 为 [K;Q]，后 8 KiB 为共享 K 转置视图。
        left_ = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::A1, 0, 64 * 128);
        right_ = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::A1,
            64 * 128 * sizeof(bfloat16_t), 128 * 32);
        l0a_ = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::A2, 0, 64 * 128);
        l0b_ = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::B2, 0, 128 * 32);
        l0c_ = AscendC::LocalTensor<float>(AscendC::TPosition::CO1, 0, 64 * 32);
    }

    __aicore__ inline void Run(const Job &j)
    {
        const uint32_t valid = j.valid < 32 ? j.valid : 32;
        auto left = tla::MakeTensor(left_,
            tla::MakeLayout<bfloat16_t, typename Copy::LayoutTagL1A>(uint32_t{64}, uint32_t{128}),
            Catlass::Arch::PositionL1{});
        auto right = tla::MakeTensor(right_,
            tla::MakeLayout<bfloat16_t, typename Copy::LayoutTagL1B>(uint32_t{128}, uint32_t{32}),
            Catlass::Arch::PositionL1{});

        if (valid < 32) {
            // 两个输入都补零，完整 64x32 输出的无效行列也定义为有限值。
            AscendC::InitConstValueParams<bfloat16_t> clearA(1,
                64 * 128 * sizeof(bfloat16_t) / 32, 0, static_cast<bfloat16_t>(0));
            AscendC::InitConstValueParams<bfloat16_t> clearB(1,
                128 * 32 * sizeof(bfloat16_t) / 32, 0, static_cast<bfloat16_t>(0));
            AscendC::InitConstValue(left_, clearA);
            AscendC::InitConstValue(right_, clearB);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        if (valid != 0) {
            AscendC::GlobalTensor<bfloat16_t> gmK, gmQ;
            gmK.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(j.k));
            gmQ.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(j.q));
            auto kA = tla::MakeTensor(gmK,
                tla::MakeLayoutFromTag(Catlass::layout::RowMajor(valid, 128, j.kStride)),
                Catlass::Arch::PositionGM{});
            auto qA = tla::MakeTensor(gmQ,
                tla::MakeLayoutFromTag(Catlass::layout::RowMajor(valid, 128, j.qStride)),
                Catlass::Arch::PositionGM{});
            auto kB = tla::MakeTensor(gmK,
                tla::MakeLayoutFromTag(Catlass::layout::ColumnMajor(128, valid, j.kStride)),
                Catlass::Arch::PositionGM{});
            auto top = tla::GetTile(left, tla::MakeCoord(0, 0),
                tla::MakeShape(valid, uint32_t{128}));
            auto bottom = tla::GetTile(left, tla::MakeCoord(32, 0),
                tla::MakeShape(valid, uint32_t{128}));
            auto key = tla::GetTile(right, tla::MakeCoord(0, 0),
                tla::MakeShape(uint32_t{128}, valid));
            typename Copy::template CopyGmToL1A<decltype(kA)> copyA;
            typename Copy::template CopyGmToL1B<decltype(kB)> copyB;
            copyA(top, kA);
            copyA(bottom, qA);
            copyB(key, kB);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

        auto a0 = tla::MakeTensor(l0a_,
            tla::MakeLayout<bfloat16_t, typename Copy::LayoutTagL0A>(uint32_t{64}, uint32_t{128}),
            Catlass::Arch::PositionL0A{});
        auto b0 = tla::MakeTensor(l0b_,
            tla::MakeLayout<bfloat16_t, typename Copy::LayoutTagL0B>(uint32_t{128}, uint32_t{32}),
            Catlass::Arch::PositionL0B{});
        auto c0 = tla::MakeTensor(l0c_, tla::MakeLayoutL0C(uint32_t{64}, uint32_t{32}),
            Catlass::Arch::PositionL0C{});
        typename Copy::CopyL1ToL0A loadA;
        typename Copy::CopyL1ToL0B loadB;
        loadA(a0, left);
        loadB(b0, right);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
        Catlass::Gemm::Tile::TileMmadTla<Arch, bfloat16_t, typename Copy::LayoutTagL1A> mm;
        mm(c0, a0, b0, uint32_t{64}, uint32_t{32}, uint32_t{128}, true, uint8_t{0});
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);

        AscendC::GlobalTensor<float> gmScore;
        gmScore.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(j.score), 2 * 32 * 32);
        auto scores = tla::MakeTensor(gmScore,
            tla::MakeLayoutFromTag(Catlass::layout::RowMajor(64, 32)), Catlass::Arch::PositionGM{});
        typename Copy::template CopyL0CToGm<decltype(scores)> store;
        store(scores, c0, uint8_t{0});
        // 返回后调度者发布就绪标记；所有片上视图可立即复用。
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
    }
};

} // namespace Stream32
} // namespace FlashGdn
#endif // __DAV_C220_CUBE__
#endif // FLA_FLASHGDN_PIPE_SCORE_H
