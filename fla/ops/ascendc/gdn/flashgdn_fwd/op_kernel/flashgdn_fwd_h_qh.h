// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// BSD-3-Clause. 原 WH 双链发布之后，用独立 MMAD 消费同一 L1 H 生成 FP32 QH。
#ifndef FLA_FLASHGDN_FWD_H_QH_H
#define FLA_FLASHGDN_FWD_H_QH_H

namespace FlashGdn {

template <class Original>
class HDeferredQHMmad : public Original {
    using Base = Original;
    using Copy = typename Base::TileCopy;
    using ElementA = typename Base::ElementA;
    using ElementB = typename Base::ElementB;
    using ElementAccumulator = typename Base::ElementAccumulator;
    uint32_t entryHSlot_[2] = {0, 0};

public:
    static_assert(std::is_same_v<typename Base::ArchTag, Catlass::Arch::AtlasA2> &&
        Base::L1_TILE_K == 128 && Base::L0_TILE_K == 128 &&
        Base::L1_TILE_N == 128 && Base::L0_TILE_N == 128 &&
        Base::L1_TILE_M >= 32 && Base::L0_TILE_M >= 32 && Base::ENABLE_UNIT_FLAG &&
        Base::L1B_STAGES >= 2 && Base::L0C_STAGES == 1 &&
        !Base::HAS_BIAS && !Base::USE_HF32_MODE && !Base::ENABLE_L1_RESIDENT &&
        !Base::DispatchPolicy::WAIT_A_BEFORE_LOAD && sizeof(ElementA) == 2 && sizeof(ElementB) == 2 &&
        std::is_same_v<typename Base::ElementC, float> && std::is_same_v<ElementAccumulator, float> &&
        std::is_same_v<typename Copy::LayoutTagA, Catlass::layout::RowMajor> &&
        std::is_same_v<typename Copy::LayoutTagB, Catlass::layout::RowMajor>,
        "Deferred QH requires the private A2 BF16 K128 KV-state WH block");

    CATLASS_DEVICE explicit HDeferredQHMmad(Catlass::Arch::Resource<typename Base::ArchTag> &resource)
        : Base(resource)
    {
        // 原 unitFlag 构造函数未初始化此数组；本实例的单 L0C 统一使用 event 0。
        this->l0CEventList[0] = EVENT_ID0;
    }

    CATLASS_DEVICE void RetainEntryH(uint32_t physicalSlot)
    {
        // 必须在原 WH 调用之前记录；一次 K128 WH 恰好推进一个 B 槽。
        entryHSlot_[physicalSlot] = this->l1BListId;
    }

    template <class TensorQ, class TensorQH>
    CATLASS_DEVICE void RunQH(TensorQ &q, TensorQH &qh, const Catlass::GemmCoord &shape,
                             uint32_t physicalSlot)
    {
        typename Copy::template CopyGmToL1A<TensorQ> copyQ;
        typename Copy::template CopyL0CToGm<TensorQH> copyQH;
        const uint32_t a1 = this->l1AListId, b1 = entryHSlot_[physicalSlot];
        const uint32_t a0 = this->l0AListId, b0 = this->l0BListId;
        const uint32_t valid = shape.m();
        const uint32_t m = valid == 1 ? 16 : valid; // 沿用原 O/WH 的 GEMV 规避。
        auto l1A = tla::MakeTensor(this->l1ATensorList[a1], Base::L1A_LAYOUT, Catlass::Arch::PositionL1{});
        auto l1B = tla::MakeTensor(this->l1BTensorList[b1], Base::L1B_LAYOUT, Catlass::Arch::PositionL1{});
        auto l0A = tla::MakeTensor(this->l0ATensorList[a0],
            tla::MakeLayout<ElementA, typename Base::LayoutTagL0A>(m, uint32_t{128}),
            Catlass::Arch::PositionL0A{});
        auto l0B = tla::MakeTensor(this->l0BTensorList[b0],
            tla::MakeLayout<ElementB, typename Base::LayoutTagL0B>(uint32_t{128}, uint32_t{128}),
            Catlass::Arch::PositionL0B{});
        auto l0C = tla::MakeTensor(this->l0CTensorList[0],
            tla::MakeLayoutL0C(m, uint32_t{128}), Catlass::Arch::PositionL0C{});
        auto blockL1A = GetTile(l1A, tla::MakeCoord(0, 0), tla::MakeShape(m, uint32_t{128}));
        auto blockL1B = GetTile(l1B, tla::MakeCoord(0, 0), tla::MakeShape(uint32_t{128}, uint32_t{128}));

        // 两条原 WH 已分别发出 cube1Done。只装 Q，不等待或再次消费 vec2Done。
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(this->l1AEventList[a1]);
        copyQ(l1A, q);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(this->l1AEventList[a1]);
        // 原 WH 的 MTE1 已读完此 L1 B 槽，MTE2 不写入，桥接信用后保留原 H。
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(this->l1BEventList[b1]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(this->l1BEventList[b1]);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(this->l0AEventList[a0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(this->l1AEventList[a1]);
        this->copyL1ToL0A(l0A, blockL1A);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(this->l1AEventList[a1]);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(this->l0BEventList[b0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(this->l1BEventList[b1]);
        this->copyL1ToL0B(l0B, blockL1B);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(this->l1BEventList[b1]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
        // WH 发布已在前面完成；此处仅保护共享单 L0C 的上一笔 Fixpipe。
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        this->tileMmad(l0C, l0A, l0B, m, uint32_t{128}, uint32_t{128}, true, uint8_t{0b11});
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(this->l0AEventList[a0]);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(this->l0BEventList[b0]);
        copyQH(qh, l0C, 0b11); // 目标只含 valid 行；原始 FP32，不施加门控或 scale。
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);

        this->l1AListId = (a1 + 1) % Base::L1A_STAGES;
        // L1 B 未分配新槽；保留原 WH 已推进的 l1BListId。
        this->l0AListId = (a0 + 1) % Base::L0A_STAGES;
        this->l0BListId = (b0 + 1) % Base::L0B_STAGES;
    }
};

template <bool QTokenMajor>
class HDeferredQHProcessor {
    uint32_t batch, keyHeads, valueHeads, tokens;
    AscendC::GlobalTensor<bfloat16_t> gmQ;
    AscendC::GlobalTensor<float> gmQH;

public:
    static constexpr bool ENABLED = true;
    static constexpr bool ALIAS_ENTRY_H = true;
    template <class Original> using Block = HDeferredQHMmad<Original>;

    __aicore__ inline HDeferredQHProcessor(const __gm__ FlashGdnFwdTilingData &t, GM_ADDR user, GM_ADDR q)
        : batch(t.batch), keyHeads(t.keyHeads), valueHeads(t.valueHeads), tokens(t.tokens)
    {
        gmQ.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q));
        // 每个 H 槽 32 KiB，QH 的有效 FP32 载荷最多 16 KiB，槽步长保持。
        gmQH.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(user + t.hOffset));
    }

    template <class Mmad, class Stream, class Scheduler>
    __aicore__ inline void ProcessQH(Mmad &mmad, const Catlass::GemmCoord &shape,
        const Stream &stream, Scheduler &scheduler, uint32_t physicalSlot)
    {
        const auto &offset = scheduler.GetCurTaskOffsets(stream);
        const uint64_t token = stream.tokenOffset + static_cast<uint64_t>(stream.chunkIdx) * 32;
        const uint64_t row = QTokenMajor
            ? (static_cast<uint64_t>(stream.shapeBatchIdx) * tokens + token) * keyHeads + stream.kHeadIdx
            : (static_cast<uint64_t>(stream.shapeBatchIdx) * keyHeads + stream.kHeadIdx) * tokens + token;
        const uint32_t qStride = QTokenMajor ? keyHeads * 128 : 128;
        auto qLayout = tla::MakeLayoutFromTag(Catlass::layout::RowMajor(
            static_cast<uint64_t>(batch) * keyHeads * tokens, uint32_t{128}, qStride));
        auto qhLayout = tla::MakeLayout<float, Catlass::layout::RowMajor>(shape.m(), shape.n());
        auto q = tla::MakeTensor(gmQ[row * 128], qLayout, Catlass::Arch::PositionGM{});
        static_assert(sizeof(float) == 2 * sizeof(bfloat16_t), "BF16 H / FP32 QH address units");
        auto qh = tla::MakeTensor(gmQH[offset.hSrcOffset / 2], qhLayout, Catlass::Arch::PositionGM{});
        auto blockQ = GetTile(q, tla::MakeCoord(0, 0), tla::MakeShape(shape.m(), shape.k()));
        auto blockQH = GetTile(qh, tla::MakeCoord(0, 0), tla::MakeShape(shape.m(), shape.n()));
        // 此处没有跨核 Set/Wait；V1 的发布和 C2 的消费保持原数量与次序。
        mmad.RunQH(blockQ, blockQH, shape, physicalSlot);
    }
};

} // namespace FlashGdn
#endif
