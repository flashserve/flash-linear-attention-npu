// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// BSD-3-Clause. 仅接管原生 O 的最终地址/尾行编排，复用原有计算和 epilogue。
#ifndef FLA_FLASHGDN_FWD_OUTPUT_H
#define FLA_FLASHGDN_FWD_OUTPUT_H

#include "flashgdn_fwd_pack.h"

namespace FlashGdn {

// 公共 O 没有传入 wave/cu 上下文的接口；继承其资源和 AIC 计算，AIV 只改写回地址。
// 原 O 头由 flashgdn_fwd.cpp 先行包含一次，这里不重新定义公共类型或扩展宏。
class DirectOutputKernel : public Catlass::Gemm::Kernel::GDNFwdOKernel<bfloat16_t, float, float, false> {
    using Base = Catlass::Gemm::Kernel::GDNFwdOKernel<bfloat16_t, float, float, false>;
    const __gm__ FlashGdnFwdTilingData *tiling_{};
    GM_ADDR cu_{};
    GM_ADDR output_{};
    uint64_t wave_{};
    uint64_t window_{};

    __aicore__ inline void Store(const Catlass::Gemm::Block::GDNFwdOOffsets &offsets,
                                 uint32_t &pingpongFlag)
    {
        const auto &t = *tiling_;
        const Chain chain = DecodeChain(t, cu_, wave_ + offsets.headIdx);
        const uint64_t position = window_ + static_cast<uint64_t>(offsets.chunkIdx) * kChunkSize;
        if (!chain.active || position >= chain.length) return;
        const uint32_t rows = static_cast<uint32_t>(Smaller(offsets.blockTokens, chain.length - position));
        const uint64_t token = chain.batch * t.tokens + chain.begin + position;
        const uint64_t destination = (token * t.valueHeads + chain.head) * kHeadDim + offsets.vBlockOffset;
        const uint64_t stride = t.valueHeads * kHeadDim;
        auto output = Global<bfloat16_t>(output_);
        EpilogueGDNFwdOOutput epilogue(resource);
        if (stride <= UINT32_MAX && (stride - offsets.vBlockDim) <= UINT32_MAX / sizeof(bfloat16_t)) {
            epilogue.template operator()<true>(
                output[destination], gmG[offsets.gOffset],
                gmVWorkspace[offsets.hvWorkOffset], gmHWorkspace[offsets.hvWorkOffset],
                scale, rows, kHeadDim, offsets.vBlockDim, static_cast<uint32_t>(stride), pingpongFlag,
                offsets.batchIdx, offsets.headIdx, offsets.chunkIdx);
        } else {
            // DMA gap 超出字段范围时逐行发出相同 epilogue；每行由 AIV0 处理，AIV1 仍发完成信号。
            for (uint32_t row = 0; row < rows; ++row) {
                const uint64_t input = offsets.hvWorkOffset + static_cast<uint64_t>(row) * offsets.vBlockDim;
                epilogue.template operator()<true>(
                    output[destination + static_cast<uint64_t>(row) * stride], gmG[offsets.gOffset + row],
                    gmVWorkspace[input], gmHWorkspace[input], scale, 1, kHeadDim, offsets.vBlockDim,
                    offsets.vBlockDim, pingpongFlag, offsets.batchIdx, offsets.headIdx, offsets.chunkIdx);
            }
        }
    }

public:
    __aicore__ inline DirectOutputKernel() : Base() {}

    __aicore__ inline void SetOutput(const __gm__ FlashGdnFwdTilingData &tiling,
                                     GM_ADDR cu, GM_ADDR output, uint64_t wave, uint64_t window)
    {
        tiling_ = &tiling;
        cu_ = cu;
        output_ = output;
        wave_ = wave;
        window_ = window;
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIC {
            // 原 overlap 只消费 scheduler 的 offset，不依赖 cu/变长元数据。
            // 局部 BNSD 池的 BT64/K128/V128 也满足每个乘法仅一个 L1 K tile。
            constexpr uint32_t part = BlockMmadQKOvl::L1A_TILE_SIZE + BlockMmadQKOvl::L1B_TILE_SIZE;
            constexpr uint32_t qhOffset = BlockMmadQKOvl::L0C_TILE_SIZE;
            constexpr uint32_t avOffset = 2 * BlockMmadQKOvl::L0C_TILE_SIZE;
            static_assert(3 * part <= ArchTag::L1_SIZE, "Three O overlap instances must fit L1");
            static_assert(BlockMmadQHOvl::L1A_TILE_SIZE + BlockMmadQHOvl::L1B_TILE_SIZE <= part &&
                          BlockMmadAttenVNEWOvl::L1A_TILE_SIZE + BlockMmadAttenVNEWOvl::L1B_TILE_SIZE <= part,
                          "Each O overlap instance must fit its L1 partition");
            static_assert(FlashGdn::kHeadDim <= BlockMmadQKOvl::L1_TILE_K &&
                          FlashGdn::kHeadDim <= BlockMmadQHOvl::L1_TILE_K &&
                          FlashGdn::kChunkSize <= BlockMmadAttenVNEWOvl::L1_TILE_K,
                          "Split preload/compute requires one L1 K tile");
            static_assert(qhOffset + BlockMmadQHOvl::L0C_TILE_SIZE <= avOffset &&
                          avOffset + BlockMmadAttenVNEWOvl::L0C_TILE_SIZE <= ArchTag::L0C_SIZE,
                          "QK/QH/AV must own disjoint L0C slots");
            Base::ProcessOverlapVarlen<BlockMmadQKOvl, BlockMmadQHOvl, BlockMmadAttenVNEWOvl,
                part, qhOffset, avOffset>(AscendC::GetBlockIdx(), AscendC::GetBlockNum());
        }
        if ASCEND_IS_AIV {
            // 与原 O Process 的 AIV 编排保持同一 stream/flag 顺序。
            const uint32_t coreIdx = AscendC::GetBlockIdx();
            const uint32_t coreNum = AscendC::GetBlockNum();
            const uint32_t subBlockNum = AscendC::GetSubBlockNum();
            Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecBlockScheduler.vec2Done[0]);
            Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecBlockScheduler.vec2Done[1]);
            auto mask = resource.ubBuf.template GetBufferByByte<float>(0);
            AscendC::Duplicate<float>(mask, 0.0f, 64 * 64);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < 64; ++i) AscendC::Duplicate<float>(mask[i * 64], 1.0f, i + 1);
            AscendC::PipeBarrier<PIPE_V>();
            bool needRun = false;
            uint32_t pingpongFlag = 0;
            const uint32_t hvTimesBatch = static_cast<uint32_t>(vNumHead * (isVariedLen ? tokenBatch : shapeBatch));
            while (vecBlockScheduler.isRunning) {
                vecBlockScheduler.InitTask();
                if (vecBlockScheduler.isRunning && coreIdx < coreNum * subBlockNum) {
                    const uint32_t stream = vecBlockScheduler.GetCurStageId();
                    Catlass::Arch::CrossCoreWaitFlag(vecBlockScheduler.cube1Done[stream]);
                    auto &offsets = vecBlockScheduler.GetVec1Offsets();
                    EpilogueGDNFwdOQkmask maskEpilogue(resource);
                    maskEpilogue(
                        gmAftermaskWorkspace[offsets.attnWorkOffset], gmG[offsets.gOffset],
                        gmAttnWorkspace[offsets.attnWorkOffset], gmMask, chunkSize, offsets.blockTokens,
                        kHeadDim, vHeadDim, pingpongFlag, offsets.batchIdx, offsets.headIdx,
                        offsets.chunkIdx, hvTimesBatch);
                    Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecBlockScheduler.vec1Done[stream]);
                }
                if (needRun && coreIdx < coreNum * subBlockNum) {
                    const uint32_t stream = vecBlockScheduler.GetPrevStageId();
                    Catlass::Arch::CrossCoreWaitFlag(vecBlockScheduler.cube3Done[stream]);
                    Store(vecBlockScheduler.GetVec2Offsets(), pingpongFlag);
                    // 无效槽/尾行也释放同一流；不得跳过原有 vec2Done。
                    Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecBlockScheduler.vec2Done[stream]);
                }
                needRun = true;
            }
        }
    }
};

} // namespace FlashGdn
#endif
