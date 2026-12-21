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

    // 两组独立视图，每组 L1/L0A/L0B/L0C 用量分别为 16/16/8/8 KiB。
    // 只保留上一份尚待发布的标志。连续编号按实际任务推进，跳过的空段不占槽。
    DeviceAddress pendingFlag = nullptr;
    uint32_t bank = 0;

    __aicore__ inline void PublishPending()
    {
        if (pendingFlag != nullptr) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(bank ^ 1U));
            Post(pendingFlag, 1);
        }
    }

    __aicore__ inline void Run(const Job &j)
    {
        const event_t event = static_cast<event_t>(bank);
        auto left_ = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::A1, bank * 16384, 64 * 128);
        auto l0a_ = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::A2, bank * 16384, 64 * 128);
        auto l0b_ = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::B2, bank * 8192, 128 * 32);
        auto l0c_ = AscendC::LocalTensor<float>(AscendC::TPosition::CO1, bank * 8192, 64 * 32);
        const uint32_t valid = j.valid < 32 ? j.valid : 32;
        auto left = tla::MakeTensor(left_,
            tla::MakeLayout<bfloat16_t, typename Copy::LayoutTagL1A>(uint32_t{64}, uint32_t{128}),
            Catlass::Arch::PositionL1{});
        if (valid < 32) {
            // 同时补零 K、Q 的尾行，右矩阵与左矩阵共享 K 的补零区。
            AscendC::InitConstValueParams<bfloat16_t> clearA(1,
                64 * 128 * sizeof(bfloat16_t) / 32, 0, static_cast<bfloat16_t>(0));
            AscendC::InitConstValue(left_, clearA);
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
            auto top = tla::GetTile(left, tla::MakeCoord(0, 0),
                tla::MakeShape(valid, uint32_t{128}));
            auto bottom = tla::GetTile(left, tla::MakeCoord(32, 0),
                tla::MakeShape(valid, uint32_t{128}));
            typename Copy::template CopyGmToL1A<decltype(kA)> copyA;
            copyA(top, kA);
            copyA(bottom, qA);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(event);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(event);

        auto a0 = tla::MakeTensor(l0a_,
            tla::MakeLayout<bfloat16_t, typename Copy::LayoutTagL0A>(uint32_t{64}, uint32_t{128}),
            Catlass::Arch::PositionL0A{});
        auto b0 = tla::MakeTensor(l0b_,
            tla::MakeLayout<bfloat16_t, typename Copy::LayoutTagL0B>(uint32_t{128}, uint32_t{32}),
            Catlass::Arch::PositionL0B{});
        auto c0 = tla::MakeTensor(l0c_, tla::MakeLayoutL0C(uint32_t{64}, uint32_t{32}),
            Catlass::Arch::PositionL0C{});
        typename Copy::CopyL1ToL0A loadA;
        loadA(a0, left);
        // 每 16 列有 K0、K1、Q0、Q1 四个 16×16 块。L0B 只取前两个。
        // nZ 的 Kᵀ 与 zN 的 K 块内字节相同，无需再转置。
        AscendC::LoadData2DParams key{};
        key.repeatTimes = 8;
        key.srcStride = 4;
        key.dstGap = 1;
        key.ifTranspose = false;
        AscendC::LoadData(l0b_, left_, key);
        AscendC::LoadData(l0b_[256], left_[256], key);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(event);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(event);
        Catlass::Gemm::Tile::TileMmadTla<Arch, bfloat16_t, typename Copy::LayoutTagL1A> mm;
        mm(c0, a0, b0, uint32_t{64}, uint32_t{32}, uint32_t{128}, true, uint8_t{0});
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(event);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(event);

        AscendC::GlobalTensor<float> gmScore;
        gmScore.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(j.score), 2 * 32 * 32);
        auto scores = tla::MakeTensor(gmScore,
            tla::MakeLayoutFromTag(Catlass::layout::RowMajor(64, 32)), Catlass::Arch::PositionGM{});
        typename Copy::template CopyL0CToGm<decltype(scores)> store;
        store(scores, c0, uint8_t{0});
        // 本块整条指令链已发出，此时才等待上一块写回。下轮才复用上一块空间。
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(event);
        PublishPending();
        pendingFlag = j.scoreFlag;
        bank ^= 1U;
    }

    __aicore__ inline void Finish()
    {
        PublishPending();
        pendingFlag = nullptr;
    }
};

} // namespace Stream32
} // namespace FlashGdn
#endif // __DAV_C220_CUBE__
#endif // FLA_FLASHGDN_PIPE_SCORE_H
