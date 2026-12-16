/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#define CATLASS_ARCH 3510

#include "../../../../../common/qkv_input_layout.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "../../epilogue/block/block_epilogue_gdn_fwdo_qkmask.hpp"
#include "../../epilogue/block/block_epilogue_gdn_fwdo_output.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "kernel_utils/block/block_mmad_pingpong_tla_multi.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "../block/block_scheduler_gdn_fwd_o.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm_coord.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

using _0 = tla::Int<0>;
using _1 = tla::Int<1>;
using _2 = tla::Int<2>;
using _4 = tla::Int<4>;
using _8 = tla::Int<8>;
using _16 = tla::Int<16>;
using _32 = tla::Int<32>;
using _64 = tla::Int<64>;
using _128 = tla::Int<128>;
using _256 = tla::Int<256>;
using _512 = tla::Int<512>;
using _1024 = tla::Int<1024>;
using _2048 = tla::Int<2048>;
using _4096 = tla::Int<4096>;
using _8192 = tla::Int<8192>;
using _16384 = tla::Int<16384>;
using _32768 = tla::Int<32768>;
using _65536 = tla::Int<65536>;

#else
#define CATLASS_ARCH 2201

#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "../../epilogue/block/block_epilogue_gdn_fwdo_qkmask.hpp"
#include "../../epilogue/block/block_epilogue_gdn_fwdo_output.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "kernel_utils/block/block_mmad_pingpong_tla_multi.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "../block/block_scheduler_gdn_fwd_o.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm_coord.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#endif

#include "kernel_operator.h"
#include "../../../../../../common/gdn_core_budget_policy.h"
#include "../../../../../pipeline/chunk_gated_delta_rule_ho_pipeline.h"
#include "../../chunk_fwd_o_struct.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
#include "../block/block_mmad_qkh_concat.hpp"
#endif
using namespace Catlass;
using namespace tla;

// template <>
namespace Catlass::Gemm::Kernel {

template<
    typename INPUT_TYPE,
    typename G_TYPE,
    typename WORKSPACE_TYPE,
    bool kChunkPipeline = false,
    int kStaticV = 0, int kStaticBT = 0, int kQkvLayout = -1, int kOLayout = -1
>
class GDNFwdOKernel {
public:

    static constexpr uint32_t HO_PIPELINE_CHUNK_SIZE = 64;
    static constexpr uint32_t HO_PIPELINE_VALUE_DIM = 128;
    static constexpr uint32_t HO_PIPELINE_EVENT_COUNT = 2;
    static constexpr uint32_t HO_PIPELINE_SYNC_UB_OFFSET = 188 * 1024;
    static constexpr uint64_t HO_PIPELINE_WORKSPACE_ALIGNMENT = 512;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    using ArchTag = Arch::Ascend950;
#else
    using ArchTag = Arch::AtlasA2;
#endif
    using GDNFwdOOffsets = Catlass::Gemm::Block::GDNFwdOOffsets;

    using CubeScheduler = typename Catlass::Gemm::Block::BlockSchedulerGdnFwdOCube<kStaticV, kStaticBT>;
    using VecScheduler = typename Catlass::Gemm::Block::BlockSchedulerGdnFwdOVec<kStaticV, kStaticBT>;

    using DispatchPolicyTla = Gemm::MmadPingpongTlaMulti<ArchTag, true, false>;
    using L1TileShapeQKTla = Shape<_128, _128, _128>;
    using L0TileShapeQKTla = L1TileShapeQKTla;
    using L1TileShapeV128Tla = Shape<_128, _128, _128>;
    using L0TileShapeV128Tla = L1TileShapeV128Tla;
    using L1TileShapeV256Tla = Shape<_128, _256, _128>;
    using L0TileShapeV256Tla = Shape<_128, _256, _64>;
    using QType = Gemm::GemmType<INPUT_TYPE, layout::RowMajor>;
    using KType = Gemm::GemmType<INPUT_TYPE, layout::ColumnMajor>;
    using AttenType = Gemm::GemmType<WORKSPACE_TYPE, layout::RowMajor>;
    using AttenMaskedType = Gemm::GemmType<INPUT_TYPE, layout::RowMajor>;
    using HType = Gemm::GemmType<INPUT_TYPE, layout::RowMajor>;
    using OinterType = Gemm::GemmType<WORKSPACE_TYPE, layout::RowMajor>;
    using VNEWType = Gemm::GemmType<INPUT_TYPE, layout::RowMajor>;

    using GType = Gemm::GemmType<G_TYPE, layout::RowMajor>;
    using OType = Gemm::GemmType<INPUT_TYPE, layout::RowMajor>;
    using MaskType = Gemm::GemmType<bool, layout::RowMajor>;

    // cube 1
    using TileCopyQK = Catlass::Gemm::Tile::PackedTileCopyTla<ArchTag, INPUT_TYPE, layout::RowMajor, INPUT_TYPE, layout::ColumnMajor, WORKSPACE_TYPE, layout::RowMajor>;
    using BlockMmadQK = Gemm::Block::BlockMmadTla<DispatchPolicyTla, L1TileShapeQKTla, L0TileShapeQKTla, INPUT_TYPE, INPUT_TYPE, WORKSPACE_TYPE, void, TileCopyQK>;

    // cube 2
    using TileCopyQH = Catlass::Gemm::Tile::PackedTileCopyTla<ArchTag, INPUT_TYPE, layout::RowMajor, INPUT_TYPE, layout::RowMajor, WORKSPACE_TYPE, layout::RowMajor>;
    using BlockMmadQH128 = Gemm::Block::BlockMmadTla<DispatchPolicyTla, L1TileShapeV128Tla, L0TileShapeV128Tla, INPUT_TYPE, INPUT_TYPE, WORKSPACE_TYPE, void, TileCopyQH>;
    using BlockMmadQH256 = Gemm::Block::BlockMmadTla<DispatchPolicyTla, L1TileShapeV256Tla, L0TileShapeV256Tla, INPUT_TYPE, INPUT_TYPE, WORKSPACE_TYPE, void, TileCopyQH>;

    // cube 3
    using TileCopyAttenVNEW = Catlass::Gemm::Tile::PackedTileCopyTla<ArchTag, INPUT_TYPE, layout::RowMajor, INPUT_TYPE, layout::RowMajor, WORKSPACE_TYPE, layout::RowMajor>;
    using BlockMmadAttenVNEW128 = Gemm::Block::BlockMmadTla<DispatchPolicyTla, L1TileShapeV128Tla, L0TileShapeV128Tla, INPUT_TYPE, INPUT_TYPE, WORKSPACE_TYPE, void, TileCopyAttenVNEW>;
    using BlockMmadAttenVNEW256 = Gemm::Block::BlockMmadTla<DispatchPolicyTla, L1TileShapeV256Tla, L0TileShapeV256Tla, INPUT_TYPE, INPUT_TYPE, WORKSPACE_TYPE, void, TileCopyAttenVNEW>;

    // vec 1
    using DispatchPolicyGDNFwdOQkmask = Epilogue::EpilogueAtlasGDNFwdOQkmask;
    using EpilogueGDNFwdOQkmask = Epilogue::Block::BlockEpilogue<DispatchPolicyGDNFwdOQkmask, AttenMaskedType, GType, AttenType, MaskType>;

    // vec 2
    using DispatchPolicyGDNFwdOOutput = Epilogue::EpilogueAtlasGDNFwdOOutput;
    using EpilogueGDNFwdOOutput = Epilogue::Block::BlockEpilogue<DispatchPolicyGDNFwdOOutput, OType, GType, OinterType, OinterType>;

    using ElementQ = typename BlockMmadQK::ElementA;
    using LayoutQ = Catlass::layout::RowMajor;

    using ElementK =  typename BlockMmadQK::ElementB;
    using LayoutK = Catlass::layout::ColumnMajor;

    using ElementAtten = typename BlockMmadQK::ElementC;
    using LayoutAtten = Catlass::layout::RowMajor;

    using ElementAttenMasked = typename BlockMmadQH128::ElementA;
    using LayoutAttenMasked = Catlass::layout::RowMajor;

    using ElementH = typename BlockMmadQH128::ElementB;
    using LayoutH = Catlass::layout::RowMajor;

    using ElementOinter = typename BlockMmadQH128::ElementC;
    using LayoutOinter = Catlass::layout::RowMajor;


    using ElementVNEW = typename BlockMmadAttenVNEW128::ElementB;
    using LayoutVNEW = Catlass::layout::RowMajor;


    using ElementG = G_TYPE;
    using ElementMask = bool;

    using L1TileShape = typename BlockMmadQK::L1TileShape;

    uint32_t shapeBatch;
    __aicore__ inline bool InputSequenceMajor() const
    {
        if constexpr (kQkvLayout >= 0) {
            return kQkvLayout == 1;
        } else {
            return inputSequenceMajorRuntime_;
        }
    }

    bool inputSequenceMajorRuntime_{false};
    __aicore__ inline bool OutputSequenceMajor() const
    {
        if constexpr (kOLayout >= 0) {
            return kOLayout == 1;
        } else {
            return outputSequenceMajorRuntime_;
        }
    }

    bool outputSequenceMajorRuntime_{false};
    __aicore__ inline void ConfigureOutputLayout(bool sequenceMajor)
    {
        if constexpr (kOLayout < 0) {
            outputSequenceMajorRuntime_ = sequenceMajor;
        }
    }
    __aicore__ inline void ConfigureInputLayout(bool sequenceMajor)
    {
        if constexpr (kQkvLayout < 0) {
            inputSequenceMajorRuntime_ = sequenceMajor;
        }
    }
    __aicore__ inline uint64_t RawQkOffset(uint64_t offset) const
    {
        return InputSequenceMajor() ? GDN::QkvSequenceMajorOffset(offset, seqlen, kNumHead, kHeadDim) : offset;
    }
    uint32_t seqlen;
    uint32_t kNumHead;
    uint32_t vNumHead;
    uint32_t kHeadDim;
    __aicore__ inline uint32_t ValueDim() const
    {
        if constexpr (kStaticV != 0) {
            return static_cast<uint32_t>(kStaticV);
        } else {
            return vHeadDimRuntime_;
        }
    }

    uint32_t vHeadDimRuntime_;
    __aicore__ inline uint32_t ChunkSize() const
    {
        if constexpr (kStaticBT != 0) {
            return static_cast<uint32_t>(kStaticBT);
        } else {
            return chunkSizeRuntime_;
        }
    }

    uint32_t chunkSizeRuntime_;
    float scale;
    uint32_t numChunks;
    uint32_t isVariedLen;
    uint32_t tokenBatch;
    int64_t vWorkspaceOffset;
    int64_t hWorkspaceOffset;
    int64_t attnWorkspaceOffset;
    int64_t aftermaskWorkspaceOffset;
    int64_t maskWorkspaceOffset;

    AscendC::GlobalTensor<ElementQ> gmQ;
    AscendC::GlobalTensor<ElementK> gmK;
    AscendC::GlobalTensor<ElementVNEW> gmV;
    AscendC::GlobalTensor<ElementH> gmH;
    AscendC::GlobalTensor<ElementG> gmG;
    AscendC::GlobalTensor<ElementVNEW> gmO;
    AscendC::GlobalTensor<ElementOinter> gmVWorkspace;
    AscendC::GlobalTensor<ElementOinter> gmHWorkspace;
    AscendC::GlobalTensor<ElementAtten> gmAttnWorkspace;
    AscendC::GlobalTensor<ElementAttenMasked> gmAftermaskWorkspace;
    AscendC::GlobalTensor<ElementMask> gmMask;
    AscendC::GlobalTensor<int32_t> gmPipelineSync;

    bool chunkPipelineEnabled{false};
    bool taskAffinityEnabled{false};

    // Ho idle pipeline: default {} keeps it off until the mega entry configures it.
    GdnHoPipeline::HoPipelineConfig idleCfg{};
    bool idlePipelineEnabled{false};
    AscendC::GlobalTensor<int32_t> gmHoReady;

    CubeScheduler cubeBlockScheduler;
    VecScheduler vecBlockScheduler;

    Arch::Resource<ArchTag> &resource;

    __aicore__ inline uint64_t PipelineVNewBytes() const
    {
        const uint64_t bytes = static_cast<uint64_t>(shapeBatch) * vNumHead * seqlen * ValueDim() *
                               sizeof(ElementVNEW);
        return (bytes + HO_PIPELINE_WORKSPACE_ALIGNMENT - 1) / HO_PIPELINE_WORKSPACE_ALIGNMENT *
               HO_PIPELINE_WORKSPACE_ALIGNMENT;
    }

    __aicore__ inline bool CanRunChunkPipeline() const
    {
        if constexpr (!kChunkPipeline) {
            return false;
        }
        // 与 FwdH 使用同一动态几何条件（不依赖固定核数或固定 Hv）：
        //   生产者 H、有效 lane L=min(N, READY_BANKS)、消费者 H*L，要求 C >= H + H*L。
        // C 取实际启动规模 GetBlockNum()；资源不足时走已验证的通用回退路径。
        const uint32_t cores = AscendC::GetBlockNum();
        if (isVariedLen != 0 || shapeBatch != 1 ||
            ValueDim() != HO_PIPELINE_VALUE_DIM ||
            !(ChunkSize() == HO_PIPELINE_CHUNK_SIZE || ChunkSize() == 2 * HO_PIPELINE_CHUNK_SIZE)) {
            return false;
        }
        const uint32_t chunkNum = (seqlen + ChunkSize() - 1) / ChunkSize();
        const uint32_t lanes = chunkNum < GDN::GDN_HO_READY_BANKS ? chunkNum : GDN::GDN_HO_READY_BANKS;
        const uint32_t producers = vNumHead;
        return lanes > 0 && cores > producers && producers <= (cores - producers) / lanes;
    }

    __aicore__ inline AscendC::LocalTensor<int32_t> GetPipelineSyncLocal()
    {
        return resource.ubBuf.template GetBufferByByte<int32_t>(HO_PIPELINE_SYNC_UB_OFFSET);
    }

    __aicore__ inline void WaitChunkReady(const GDNFwdOOffsets &offsets)
    {
        if (idlePipelineEnabled) {
            GdnHoPipeline::HoNotifyPipeline notifyPipeline(idleCfg, gmHoReady);
            notifyPipeline.Wait(offsets.compactSequence, offsets.headIdx, offsets.localChunk,
                                GetPipelineSyncLocal());
            return;
        }
        if (!chunkPipelineEnabled) {
            return;
        }
        const uint32_t producerAivIdx = offsets.headIdx * AscendC::GetSubBlockNum() +
                                        AscendC::GetSubBlockIdx();
        const uint32_t eventId = offsets.chunkIdx % HO_PIPELINE_EVENT_COUNT;
        AscendC::IBWait<false>(gmPipelineSync, GetPipelineSyncLocal(), producerAivIdx, eventId);
    }

    __aicore__ inline explicit GDNFwdOKernel(Arch::Resource<ArchTag> &sharedResource)
        : resource(sharedResource) {}

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR h, GM_ADDR g,
        GM_ADDR cu_seqlens, GM_ADDR chunk_offsets, GM_ADDR o, const GDN::GdnMegaArch22FwdOTilingData *tilingData, GM_ADDR user) {

        shapeBatch = tilingData->shapeBatch;
        seqlen = tilingData->seqlen;
        kNumHead = tilingData->kNumHead;
        vNumHead = tilingData->vNumHead;
        kHeadDim = tilingData->kHeadDim;
        if constexpr (kStaticV == 0) {
            vHeadDimRuntime_ = tilingData->vHeadDim;
        }
        scale = tilingData->scale;
        if constexpr (kStaticBT == 0) {
            chunkSizeRuntime_ = tilingData->chunkSize;
        }
        isVariedLen = tilingData->isVariedLen;
        tokenBatch = tilingData->tokenBatch;
        vWorkspaceOffset = tilingData->vWorkspaceOffset;
        hWorkspaceOffset = tilingData->hWorkspaceOffset;
        attnWorkspaceOffset = tilingData->attnWorkspaceOffset;
        aftermaskWorkspaceOffset = tilingData->aftermaskWorkspaceOffset;
        maskWorkspaceOffset = tilingData->maskWorkspaceOffset;

        gmQ.SetGlobalBuffer((__gm__ ElementQ *)q);
        gmK.SetGlobalBuffer((__gm__ ElementK *)k);
        gmV.SetGlobalBuffer((__gm__ ElementVNEW *)v);
        gmH.SetGlobalBuffer((__gm__ ElementH *)h);
        gmG.SetGlobalBuffer((__gm__ ElementG *)g);
        gmO.SetGlobalBuffer((__gm__ ElementVNEW *)o);
        gmVWorkspace.SetGlobalBuffer((__gm__ ElementOinter *)(user + vWorkspaceOffset));
        gmHWorkspace.SetGlobalBuffer((__gm__ ElementOinter *)(user + hWorkspaceOffset));
        gmAttnWorkspace.SetGlobalBuffer((__gm__ ElementAtten *)(user + attnWorkspaceOffset));
        gmAftermaskWorkspace.SetGlobalBuffer((__gm__ ElementAttenMasked *)(user + aftermaskWorkspaceOffset));
        gmMask.SetGlobalBuffer((__gm__ ElementMask *)(user + maskWorkspaceOffset));

        chunkPipelineEnabled = CanRunChunkPipeline();
#if defined(GDN_CHUNK_RECOMPUTE_WU_FWD_HO_IMPL_ONLY) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        // The A2 mega entry executes a full H->O barrier on this fallback path.
        // Spread independent O tasks over all physical Cube core groups.
        taskAffinityEnabled = false;
#else
        // The standalone H/O composite has no equivalent dense-path barrier;
        // retain head ownership so O only consumes H published by this group.
        taskAffinityEnabled = kChunkPipeline && !chunkPipelineEnabled && (isVariedLen == 0);
#endif
        if (chunkPipelineEnabled) {
            gmPipelineSync.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(v + PipelineVNewBytes()));
        }

        if ASCEND_IS_AIC {
            cubeBlockScheduler.Init(cu_seqlens, chunk_offsets, tilingData,
                                    chunkPipelineEnabled, taskAffinityEnabled);
        }

        if ASCEND_IS_AIV {
            vecBlockScheduler.Init(cu_seqlens, chunk_offsets, tilingData,
                                   chunkPipelineEnabled, taskAffinityEnabled);
        }
    }

    __aicore__ inline void ConfigureIdlePipeline(const GdnHoPipeline::HoPipelineConfig &config,
                                                 GM_ADDR readyAddr) {
        // Entry calls this after Init and before Process. Default {} keeps the
        // idle pipeline off; an enabled config is honored only when valid.
        if (!config.enabled || !GdnHoPipeline::HoPipelineValid(config)) {
            return;
        }
        idleCfg = config;
        gmHoReady.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(readyAddr));
        idlePipelineEnabled = true;
        chunkPipelineEnabled = false;
        taskAffinityEnabled = false;
        if ASCEND_IS_AIC {
            cubeBlockScheduler.ConfigureIdlePipeline(idleCfg.producerCount);
        }
        if ASCEND_IS_AIV {
            vecBlockScheduler.ConfigureIdlePipeline(idleCfg.producerCount);
        }
    }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
private:
    __aicore__ inline bool HasH4WorkspaceCapacity() const
    {
        // 旧/低层 tiling 不保证 host 分配资格与此模板相同，以真实专用区为准。
        if (hWorkspaceOffset < 0 || attnWorkspaceOffset < hWorkspaceOffset) {
            return false;
        }
        const uint64_t coreNum = AscendC::GetBlockNum();
        constexpr uint64_t bytesPerCore = 4ULL * 64 * 128 * sizeof(float);
        constexpr uint64_t maxOffset = 0x7fffffffffffffffULL;
        if (coreNum == 0 || coreNum > maxOffset / bytesPerCore) {
            return false;
        }
        const uint64_t hBytes = static_cast<uint64_t>(attnWorkspaceOffset) -
                               static_cast<uint64_t>(hWorkspaceOffset);
        return hBytes >= coreNum * bytesPerCore;
    }

    __aicore__ inline static void RetireQkhInputCredits()
    {
        // 将旧final的信用消费反馈到下一pre，避免二值free票跨调用合并。
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    }

public:
    template <class BlockMmadQKH, uint32_t HWorkStages>
    __aicore__ inline void ProcessQkhConcat()
    {
        static_assert(HWorkStages == 2 || HWorkStages == 4);
        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();
        BlockMmadQKH blockMmadQKH(resource);
        BlockMmadAttenVNEW128 blockMmadAttenVNEW128(resource);
        const int64_t qkStride = static_cast<int64_t>(kHeadDim) * (InputSequenceMajor() ? kNumHead : 1);
        auto qLayout = tla::MakeLayoutFromTag(LayoutQ(shapeBatch * kNumHead * seqlen, kHeadDim, qkStride));
        auto kLayout = tla::MakeLayoutFromTag(LayoutK(kHeadDim, shapeBatch * kNumHead * seqlen, qkStride));
        auto hLayout = tla::MakeLayout<ElementH, LayoutH>(shapeBatch * vNumHead * seqlen * kHeadDim, ValueDim());
        auto ointerLayout = tla::MakeLayout<ElementOinter, LayoutOinter>(
            coreNum * ChunkSize() * GDN_FWD_O_PING_PONG_STAGES, cubeBlockScheduler.vBlockSize);
        auto vnewLayout = tla::MakeLayout<ElementVNEW, LayoutVNEW>(shapeBatch * vNumHead * seqlen, ValueDim());
        bool needRun = false;
        while (cubeBlockScheduler.isRunning) {
            cubeBlockScheduler.InitTask();
            if (cubeBlockScheduler.isRunning && coreIdx < coreNum) {
                uint32_t streamId = cubeBlockScheduler.GetCurStageId();
                GDNFwdOOffsets& offsets = cubeBlockScheduler.GetCube1Offsets();
                auto attenLayout = tla::MakeLayout<ElementAtten, LayoutAtten>(
                    coreNum * ChunkSize() * GDN_FWD_O_PING_PONG_STAGES, offsets.blockTokens);
                auto tensorQ = tla::MakeTensor(gmQ[RawQkOffset(offsets.qkOffset)], qLayout, Catlass::Arch::PositionGM{});
                auto tensorK = tla::MakeTensor(gmK[RawQkOffset(offsets.qkOffset)], kLayout, Catlass::Arch::PositionGM{});
                auto tensorH = tla::MakeTensor(gmH[offsets.hOffset], hLayout, Catlass::Arch::PositionGM{});
                auto tensorRaw = tla::MakeTensor(gmAttnWorkspace[offsets.attnWorkOffset],
                                                 attenLayout, Catlass::Arch::PositionGM{});
                auto tensorHWork = tla::MakeTensor(gmHWorkspace[offsets.hWorkOffset],
                                                   ointerLayout, Catlass::Arch::PositionGM{});
                blockMmadQKH.preSetFlags();
                blockMmadQKH.RunRaw(tensorQ, tensorK, tensorH, tensorRaw, offsets.blockTokens);
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(cubeBlockScheduler.cube1Done[streamId]);
                if constexpr (HWorkStages == 2) {
                    // 两槽保留 8ef 的 current 写权消费位置。
                    Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec2Done[streamId]);
                }
                blockMmadQKH.StoreH(tensorHWork, offsets.blockTokens);
                blockMmadQKH.finalWaitFlags();
                RetireQkhInputCredits();
            }

            if (needRun && coreIdx < coreNum) {
                uint32_t streamId = cubeBlockScheduler.GetPrevStageId();
                Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec1Done[streamId]);
                if constexpr (HWorkStages == 4) {
                    // H(t) 与 H(t-2) 分槽；prev 消费原 V 写权也退休 H(t-4) 读者。
                    Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec2Done[streamId]);
                }
            }
            AscendC::PipeBarrier<PIPE_MTE2>();
            AscendC::PipeBarrier<PIPE_FIX>();
            if (needRun && coreIdx < coreNum) {
                uint32_t streamId = cubeBlockScheduler.GetPrevStageId();
                GDNFwdOOffsets& cube3Offsets = cubeBlockScheduler.GetCube23Offsets();
                int64_t cube3OffsetAttnMask = cube3Offsets.attnWorkOffset;
                int64_t cube3OffsetV = cube3Offsets.ovOffset;
                int64_t cube3OffsetVWork = cube3Offsets.hvWorkOffset;
                auto attenLayout = tla::MakeLayout<ElementAtten, LayoutAtten>(
                    coreNum * ChunkSize() * GDN_FWD_O_PING_PONG_STAGES, cube3Offsets.blockTokens);
                auto tensorAttnMask = tla::MakeTensor(gmAftermaskWorkspace[cube3OffsetAttnMask], attenLayout, Catlass::Arch::PositionGM{});
                auto tensorV = tla::MakeTensor(gmV[cube3OffsetV], vnewLayout, Catlass::Arch::PositionGM{});
                auto tensorVWork = tla::MakeTensor(gmVWorkspace[cube3OffsetVWork], ointerLayout, Catlass::Arch::PositionGM{});
                GemmCoord cube3Shape{cube3Offsets.blockTokens, cube3Offsets.vBlockDim, cube3Offsets.blockTokens};
                auto tensorBlockAttnMask = GetTile(tensorAttnMask, tla::MakeCoord(0, 0), tla::MakeShape(cube3Shape.m(), cube3Shape.k()));
                auto tensorBlockV = GetTile(tensorV, tla::MakeCoord(0, 0), tla::MakeShape(cube3Shape.k(), cube3Shape.n()));
                auto tensorBlockVWork = GetTile(tensorVWork, tla::MakeCoord(0, 0), tla::MakeShape(cube3Shape.m(), cube3Shape.n()));
                blockMmadAttenVNEW128.preSetFlags();
                blockMmadAttenVNEW128(tensorBlockAttnMask, tensorBlockV, tensorBlockVWork, cube3Shape);
                blockMmadAttenVNEW128.finalWaitFlags();
                RetireQkhInputCredits();
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(cubeBlockScheduler.cube3Done[streamId]);
            }
            needRun = true;
        }
        // 最后空current轮只排prev的AttV；两slot的最终output票仍由原收尾消费。
        Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec2Done[0]);
        Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec2Done[1]);
    }
#endif

    __aicore__ inline void Process() {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        bool useQkhConcat = false;
        if constexpr (kStaticBT == 64 && kStaticV == 128 && sizeof(INPUT_TYPE) == 2 &&
                      std::is_same_v<WORKSPACE_TYPE, float>) {
            useQkhConcat = kHeadDim == 128 && !chunkPipelineEnabled && !idlePipelineEnabled;
        }
        const bool useH4 = useQkhConcat && HasH4WorkspaceCapacity();
        if ASCEND_IS_AIC {
            cubeBlockScheduler.ConfigureHWorkRing(useH4);
        }
        if ASCEND_IS_AIV {
            vecBlockScheduler.ConfigureHWorkRing(useH4);
        }
#endif
        if ASCEND_IS_AIC {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
            if constexpr (kStaticBT == 64 && kStaticV == 128 && sizeof(INPUT_TYPE) == 2 &&
                          std::is_same_v<WORKSPACE_TYPE, float>) {
                // 入口只分派一次；pipeline仍沿用完整原路径。
                if (useQkhConcat) {
                    using BlockMmadQKH = Gemm::Block::GDNFwdOQKHConcatMmad<BlockMmadQK, TileCopyQH>;
                    if (useH4) {
                        ProcessQkhConcat<BlockMmadQKH, 4>();
                    } else {
                        ProcessQkhConcat<BlockMmadQKH, 2>();
                    }
                    return;
                }
            }
#endif
            uint32_t coreIdx = AscendC::GetBlockIdx();
            uint32_t coreNum = AscendC::GetBlockNum();

            BlockMmadQK blockMmadQK(resource);
            BlockMmadQH128 blockMmadQH128(resource);
            BlockMmadQH256 blockMmadQH256(resource);
            BlockMmadAttenVNEW128 blockMmadAttenVNEW128(resource);
            BlockMmadAttenVNEW256 blockMmadAttenVNEW256(resource);

            const int64_t qkStride = static_cast<int64_t>(kHeadDim) * (InputSequenceMajor() ? kNumHead : 1);
            auto qLayout = tla::MakeLayoutFromTag(LayoutQ(shapeBatch * kNumHead * seqlen, kHeadDim, qkStride));
            auto kLayout = tla::MakeLayoutFromTag(LayoutK(kHeadDim, shapeBatch * kNumHead * seqlen, qkStride));
            auto hLayout = tla::MakeLayout<ElementH, LayoutH>(shapeBatch * vNumHead * seqlen * kHeadDim, ValueDim());
            auto ointerLayout = tla::MakeLayout<ElementOinter, LayoutOinter>(
                coreNum * ChunkSize() * GDN_FWD_O_PING_PONG_STAGES, cubeBlockScheduler.vBlockSize);
            auto vnewLayout = tla::MakeLayout<ElementVNEW, LayoutVNEW>(shapeBatch * vNumHead * seqlen, ValueDim());

            bool needRun = false;

            while (cubeBlockScheduler.isRunning) {
                cubeBlockScheduler.InitTask();

                if (cubeBlockScheduler.isRunning && coreIdx < coreNum) {
                    uint32_t streamId = cubeBlockScheduler.GetCurStageId();

                    GDNFwdOOffsets& cube1Offsets = cubeBlockScheduler.GetCube1Offsets();
                    int64_t cube1OffsetQ = cube1Offsets.qkOffset;
                    int64_t cube1OffsetK = cube1Offsets.qkOffset;
                    int64_t cube1OffsetAttn = cube1Offsets.attnWorkOffset;
                    auto attenLayout = tla::MakeLayout<ElementAtten, LayoutAtten>(
                        coreNum * ChunkSize() * GDN_FWD_O_PING_PONG_STAGES, cube1Offsets.blockTokens);
                    auto tensorQ = tla::MakeTensor(gmQ[RawQkOffset(cube1OffsetQ)], qLayout, Catlass::Arch::PositionGM{});
                    auto tensorK = tla::MakeTensor(gmK[RawQkOffset(cube1OffsetK)], kLayout, Catlass::Arch::PositionGM{});
                    auto tensorAttn = tla::MakeTensor(gmAttnWorkspace[cube1OffsetAttn], attenLayout, Catlass::Arch::PositionGM{});
                    GemmCoord cube1Shape{cube1Offsets.blockTokens, cube1Offsets.blockTokens, kHeadDim};
                    auto tensorBlockQ = GetTile(tensorQ, tla::MakeCoord(0, 0), tla::MakeShape(cube1Shape.m(), cube1Shape.k()));
                    auto tensorBlockK = GetTile(tensorK, tla::MakeCoord(0, 0), tla::MakeShape(cube1Shape.k(), cube1Shape.n()));
                    auto tensorBlockAttn = GetTile(tensorAttn, tla::MakeCoord(0, 0), tla::MakeShape(cube1Shape.m(), cube1Shape.n()));
                    blockMmadQK.preSetFlags();
                    blockMmadQK(tensorBlockQ, tensorBlockK, tensorBlockAttn, cube1Shape);
                    blockMmadQK.finalWaitFlags();
                    Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(cubeBlockScheduler.cube1Done[streamId]);

                }

                if (needRun && coreIdx < coreNum) {
                    uint32_t streamId = cubeBlockScheduler.GetPrevStageId();
                    Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec1Done[streamId]);
                    // vec2Done protects the H/V workspace consumed by Cube2/3; Cube1 uses a separate slot.
                    Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec2Done[streamId]);
                    GDNFwdOOffsets& cube2Offsets = cubeBlockScheduler.GetCube23Offsets();
                    int64_t cube2OffsetQ = cube2Offsets.qkOffset;
                    int64_t cube2OffsetH = cube2Offsets.hOffset;
                    int64_t cube2OffsetHWork = cube2Offsets.hvWorkOffset;
                    auto tensorQ = tla::MakeTensor(gmQ[RawQkOffset(cube2OffsetQ)], qLayout, Catlass::Arch::PositionGM{});
                    auto tensorH = tla::MakeTensor(gmH[cube2OffsetH], hLayout, Catlass::Arch::PositionGM{});
                    auto tensorHWork = tla::MakeTensor(gmHWorkspace[cube2OffsetHWork], ointerLayout, Catlass::Arch::PositionGM{});
                    GemmCoord cube2Shape{cube2Offsets.blockTokens, cube2Offsets.vBlockDim, kHeadDim};
                    auto tensorBlockQ = GetTile(tensorQ, tla::MakeCoord(0, 0), tla::MakeShape(cube2Shape.m(), cube2Shape.k()));
                    auto tensorBlockH = GetTile(tensorH, tla::MakeCoord(0, 0), tla::MakeShape(cube2Shape.k(), cube2Shape.n()));
                    auto tensorBlockHWork = GetTile(tensorHWork, tla::MakeCoord(0, 0), tla::MakeShape(cube2Shape.m(), cube2Shape.n()));
                    if (cube2Offsets.vBlockDim <= 128) {
                        blockMmadQH128.preSetFlags();
                        blockMmadQH128(tensorBlockQ, tensorBlockH, tensorBlockHWork, cube2Shape);
                        blockMmadQH128.finalWaitFlags();
                    } else {
                        blockMmadQH256.preSetFlags();
                        blockMmadQH256(tensorBlockQ, tensorBlockH, tensorBlockHWork, cube2Shape);
                        blockMmadQH256.finalWaitFlags();
                    }
                }

                AscendC::PipeBarrier<PIPE_MTE2>();
                AscendC::PipeBarrier<PIPE_FIX>();

                if (needRun && coreIdx < coreNum) {
                    uint32_t streamId = cubeBlockScheduler.GetPrevStageId();
                    GDNFwdOOffsets& cube3Offsets = cubeBlockScheduler.GetCube23Offsets();
                    int64_t cube3OffsetAttnMask = cube3Offsets.attnWorkOffset;
                    int64_t cube3OffsetV = cube3Offsets.ovOffset;
                    int64_t cube3OffsetVWork = cube3Offsets.hvWorkOffset;
                    auto attenLayout = tla::MakeLayout<ElementAtten, LayoutAtten>(
                        coreNum * ChunkSize() * GDN_FWD_O_PING_PONG_STAGES, cube3Offsets.blockTokens);
                    auto tensorAttnMask = tla::MakeTensor(gmAftermaskWorkspace[cube3OffsetAttnMask], attenLayout, Catlass::Arch::PositionGM{});
                    auto tensorV = tla::MakeTensor(gmV[cube3OffsetV], vnewLayout, Catlass::Arch::PositionGM{});
                    auto tensorVWork = tla::MakeTensor(gmVWorkspace[cube3OffsetVWork], ointerLayout, Catlass::Arch::PositionGM{});
                    GemmCoord cube3Shape{cube3Offsets.blockTokens, cube3Offsets.vBlockDim, cube3Offsets.blockTokens};
                    auto tensorBlockAttnMask = GetTile(tensorAttnMask, tla::MakeCoord(0, 0), tla::MakeShape(cube3Shape.m(), cube3Shape.k()));
                    auto tensorBlockV = GetTile(tensorV, tla::MakeCoord(0, 0), tla::MakeShape(cube3Shape.k(), cube3Shape.n()));
                    auto tensorBlockVWork = GetTile(tensorVWork, tla::MakeCoord(0, 0), tla::MakeShape(cube3Shape.m(), cube3Shape.n()));
                    if (cube3Offsets.vBlockDim <= 128) {
                        blockMmadAttenVNEW128.preSetFlags();
                        blockMmadAttenVNEW128(tensorBlockAttnMask, tensorBlockV, tensorBlockVWork, cube3Shape);
                        blockMmadAttenVNEW128.finalWaitFlags();
                    } else {
                        blockMmadAttenVNEW256.preSetFlags();
                        blockMmadAttenVNEW256(tensorBlockAttnMask, tensorBlockV, tensorBlockVWork, cube3Shape);
                        blockMmadAttenVNEW256.finalWaitFlags();
                    }
                    Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(cubeBlockScheduler.cube3Done[streamId]);
                }
                needRun = true;
            }
            Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec2Done[0]);
            Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec2Done[1]);
        }

        if ASCEND_IS_AIV {

            uint32_t coreIdx = AscendC::GetBlockIdx();
            uint32_t coreNum = AscendC::GetBlockNum();
            uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
            uint32_t subBlockNum = AscendC::GetSubBlockNum();

            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecBlockScheduler.vec2Done[0]);
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecBlockScheduler.vec2Done[1]);

            AscendC::LocalTensor<float> maskUbTensor = resource.ubBuf.template GetBufferByByte<float>(0);
            AscendC::Duplicate<float>(maskUbTensor, (float)0.0, 64*64);
            AscendC::PipeBarrier<PIPE_V>();
            for(uint32_t i = 0; i < 64; ++ i) AscendC::Duplicate<float>(maskUbTensor[i * 64], (float)1.0, i + 1);
            AscendC::PipeBarrier<PIPE_V>();

            bool needRun = false;
            uint32_t pingpongFlag = 0;

            while (vecBlockScheduler.isRunning) {
                vecBlockScheduler.InitTask();

                if (vecBlockScheduler.isRunning && coreIdx < coreNum * subBlockNum) {
                    uint32_t streamId = vecBlockScheduler.GetCurStageId();
                    Arch::CrossCoreWaitFlag(vecBlockScheduler.cube1Done[streamId]);
                    GDNFwdOOffsets& vec1Offsets = vecBlockScheduler.GetVec1Offsets();
                    WaitChunkReady(vec1Offsets);
                    int64_t vec1OffsetAttnMask = vec1Offsets.attnWorkOffset;
                    int64_t vec1OffsetG = vec1Offsets.gOffset;
                    int64_t vec1OffsetAttn = vec1Offsets.attnWorkOffset;
                    EpilogueGDNFwdOQkmask epilogueGDNFwdOQkmask(resource);
                    epilogueGDNFwdOQkmask(
                        gmAftermaskWorkspace[vec1OffsetAttnMask],
                        gmG[vec1OffsetG], gmAttnWorkspace[vec1OffsetAttn], gmMask,
                        ChunkSize(), vec1Offsets.blockTokens, kHeadDim, ValueDim(), pingpongFlag, vec1Offsets.batchIdx, vec1Offsets.headIdx, vec1Offsets.chunkIdx
                    );
                    // Dense mode uses the paired AIV mode-2 flags, as in the
                    // standalone O kernel. Keep the explicit join for varlen tails.
                    if (isVariedLen != 0) {
                        Catlass::Arch::CrossCoreBarrier<0x1, PIPE_MTE3>();
                    }
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecBlockScheduler.vec1Done[streamId]);
                }


                if (needRun && coreIdx < coreNum * subBlockNum) {
                    uint32_t streamId = vecBlockScheduler.GetPrevStageId();
                    Arch::CrossCoreWaitFlag(vecBlockScheduler.cube3Done[streamId]);
                    GDNFwdOOffsets& vec2Offsets = vecBlockScheduler.GetVec2Offsets();
                    const uint64_t vec2OffsetO = OutputSequenceMajor() ?
                        GDN::QkvSequenceMajorOffset(vec2Offsets.ovOffset, seqlen, vNumHead, ValueDim()) :
                        static_cast<uint64_t>(vec2Offsets.ovOffset);
                    const uint64_t outputStride = OutputSequenceMajor() ?
                        static_cast<uint64_t>(vNumHead) * ValueDim() : ValueDim();
                    int64_t vec2OffsetG = vec2Offsets.gOffset;
                    int64_t vec2OffsetVWork = vec2Offsets.hvWorkOffset;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
                    int64_t vec2OffsetHWork = vec2Offsets.hWorkOffset;
#else
                    int64_t vec2OffsetHWork = vec2Offsets.hvWorkOffset;
#endif
                    EpilogueGDNFwdOOutput epilogueGDNFwdOOutput(resource);
                    epilogueGDNFwdOOutput(
                        gmO[vec2OffsetO],
                        gmG[vec2OffsetG], gmVWorkspace[vec2OffsetVWork], gmHWorkspace[vec2OffsetHWork],
                        scale, vec2Offsets.blockTokens, kHeadDim, vec2Offsets.vBlockDim, outputStride, pingpongFlag, vec2Offsets.batchIdx, vec2Offsets.headIdx, vec2Offsets.chunkIdx
                    );
                    // Keep each subblock's MTE3 completion and Cube wait;
                    // they also close varlen H/V workspace reuse on A2 mega.
#if !defined(GDN_CHUNK_RECOMPUTE_WU_FWD_HO_IMPL_ONLY) || !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 2201)
                    if (isVariedLen != 0) {
                        Catlass::Arch::CrossCoreBarrier<0x1, PIPE_MTE3>();
                    }
#endif
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecBlockScheduler.vec2Done[streamId]);
                }
                needRun = true;
            }
        }
    }

};

}
