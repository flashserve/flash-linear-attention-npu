/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#ifndef CHUNK_KDA_FWD_FINALIZE_CUBE_H
#define CHUNK_KDA_FWD_FINALIZE_CUBE_H

#include <type_traits>
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 9201
#endif
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 3510
#endif
#else
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 2201
#endif
#endif
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/layout/layout.hpp"
#include "kernel_operator.h"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#include "chunk_kda_fwd_finalize_struct.h"

namespace KdaFinalize {

using namespace AscendC;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
using FinalizeArch = Catlass::Arch::Ascend960DT;
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
using FinalizeArch = Catlass::Arch::Ascend950;
#else
using FinalizeArch = Catlass::Arch::AtlasA2;
#endif
constexpr bool kFinalizeA5 = FinalizePlatform::isNonArch22;

template <bool StateVFirst, bool OutputSequenceMajor, bool UseAivInputMover>
class FinalizeCube {
    using Element = bfloat16_t;
    using LayoutRM = Catlass::layout::RowMajor;
    using LayoutCM = Catlass::layout::ColumnMajor;
    using HLayout = std::conditional_t<StateVFirst, LayoutCM, LayoutRM>;
    using TileCopyQH = Catlass::Gemm::Tile::PackedTileCopyTla<
        FinalizeArch, Element, LayoutRM, Element, HLayout, float, LayoutRM>;
    using TileCopyAV = Catlass::Gemm::Tile::PackedTileCopyTla<
        FinalizeArch, Element, LayoutRM, Element, LayoutRM, float, LayoutRM>;

    static constexpr uint32_t kQOffset = 0;
    static constexpr uint32_t kHOffset = kQOffset + 16 * 1024;
    static constexpr uint32_t kAOffset = kHOffset + 32 * 1024;
    static constexpr uint32_t kVOffset = kAOffset + 8 * 1024;
    static constexpr uint32_t kL1HeadBytes = 72 * 1024;
    static constexpr uint32_t kL0AOffset[2] = {0, 16 * 1024};
    static constexpr uint32_t kL0BOffset[2] = {0, 32 * 1024};
    static constexpr uint8_t kL0CMutexBase = 2;

public:
    __aicore__ inline void Init(const FinalizeArgs &args)
    {
        args_ = args;
        core_ = WorkgroupId();
        q_.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(args.qgScaled));
        a_.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(args.aqk));
        v_.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(args.vNew));
        h_.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(args.h));
        out_.SetGlobalBuffer(reinterpret_cast<__gm__ Element *>(args.attnOut));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 2201)
        if ASCEND_IS_AIC {
            SetLoadDataPaddingValue<Element>(static_cast<Element>(0));
        }
#endif
    }

    __aicore__ inline void Process()
    {
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ == 2201
        ProcessA2A3();
#else
        if (core_ >= args_.tiling.usedCoreNum || args_.tiling.usedCoreNum == 0) {
            return;
        }
        const uint32_t partitions = CeilDiv(args_.tiling.valueHeadNum,
                                            args_.tiling.headsPerPartition);
        const uint32_t total = TotalWorkItems(args_);
        const uint32_t begin = WorkBegin(total, core_, args_.tiling.usedCoreNum);
        const uint32_t end = WorkEnd(total, core_, args_.tiling.usedCoreNum);
        // 主体只分 chunk；余下不足一轮核数的 chunk 才按 4-head 组均摊。
        const uint32_t cores = args_.tiling.usedCoreNum;
        const bool balanceTail = kFinalizeA5 && partitions == 1 && total >= cores && total % cores != 0;
        const uint32_t fullChunksPerCore = total / cores;
        const uint32_t headGroups = CeilDiv(args_.tiling.valueHeadNum, Shape::kHeadsPerGroup);
        const uint32_t tailGroups = (total % cores) * headGroups;
        const uint32_t tailBegin = WorkBegin(tailGroups, core_, cores);
        const uint32_t tailEnd = WorkEnd(tailGroups, core_, cores);
        const uint32_t workCount = balanceTail
            ? fullChunksPerCore + tailEnd - tailBegin : end - begin;
        uint32_t outputSlot = 0;
        bool outputSlotUsed[2] = {false, false};
        for (uint32_t index = 0; index < workCount; ++index) {
            const uint32_t work = begin + index;
            uint32_t chunkId = work / partitions;
            uint32_t headBegin = (work % partitions) * args_.tiling.headsPerPartition;
            uint32_t headEnd = headBegin + args_.tiling.headsPerPartition;
            if (balanceTail) {
                if (index < fullChunksPerCore) {
                    chunkId = core_ * fullChunksPerCore + index;
                    headBegin = 0;
                    headEnd = args_.tiling.valueHeadNum;
                } else {
                    const uint32_t tail = tailBegin + index - fullChunksPerCore;
                    chunkId = fullChunksPerCore * cores + tail / headGroups;
                    headBegin = (tail % headGroups) * Shape::kHeadsPerGroup;
                    headEnd = headBegin + Shape::kHeadsPerGroup;
                }
            }
            FinalizeChunk chunk{};
            if (!ResolveChunk(args_, chunkId, chunk)) {
                continue;
            }
            if (headEnd > args_.tiling.valueHeadNum) {
                headEnd = args_.tiling.valueHeadNum;
            }
            for (uint32_t group = headBegin; group < headEnd; group += Shape::kHeadsPerGroup) {
                uint32_t active = headEnd - group;
                if (active > Shape::kHeadsPerGroup) {
                    active = Shape::kHeadsPerGroup;
                }
                for (uint32_t localHead = 0; localHead < active; ++localHead) {
                    StageC0(chunk, group + localHead, localHead, outputSlot);
                    outputSlotUsed[outputSlot] = true;
                    outputSlot ^= 1;
                }
            }
        }
        if constexpr (kFinalizeA5) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 2201)
            // 最后一轮 Fixpipe 没有后继 MMAD 消费互斥量，在 M pipe 侧等待写回完成。
            for (uint32_t slot = 0; slot < 2; ++slot) {
                if (outputSlotUsed[slot]) {
                    const uint8_t mutexId = static_cast<uint8_t>(kL0CMutexBase + slot);
                    Mutex::Lock<PIPE_M>(mutexId);
                    Mutex::Unlock<PIPE_M>(mutexId);
                }
            }
#endif
        } else {
            for (uint32_t plane = 0; plane < 2; ++plane) {
                if (l0OperandInFlight_[plane]) {
                    WaitFlag<HardEvent::M_MTE1>(plane);
                }
                if (l0OutputInFlight_[plane]) {
                    WaitFlag<HardEvent::FIX_M>(plane);
                }
            }
        }
#endif
    }

private:
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ == 2201
    __aicore__ inline bool NextHead(uint64_t &work, uint64_t total,
                                    FinalizeChunk &chunk, uint32_t &head)
    {
        // Host fixes CG=1. Advance only the work cursor when an invalid chunk is skipped.
        while (work < total) {
            const uint64_t current = work;
            work += args_.tiling.usedCoreNum;
            if (ResolveChunk(args_, static_cast<uint32_t>(current / args_.tiling.valueHeadNum), chunk)) {
                head = static_cast<uint32_t>(current % args_.tiling.valueHeadNum);
                return true;
            }
        }
        return false;
    }

    __aicore__ inline void PrefetchHead(const FinalizeChunk &chunk,
                                       uint32_t head, uint32_t inputSlot)
    {
        if (l1InputInFlight_[inputSlot]) {
            WaitFlag<HardEvent::MTE1_MTE2>(inputSlot);
            l1InputInFlight_[inputSlot] = false;
        }
        const uint32_t lane = inputSlot * kL1HeadBytes;
        const uint64_t qOffset = InputOffset(args_, chunk, head, Shape::kHeadDim);
        LoadOperands<TileCopyQH, HLayout>(
            q_, h_, qOffset, StateOffset(args_, chunk, head), lane + kQOffset, lane + kHOffset,
            chunk.validRows, Shape::kHeadDim, Shape::kHeadDim,
            Shape::kHeadDim, Shape::kHeadDim);
        LoadOperands<TileCopyAV, LayoutRM>(
            a_, v_, InputOffset(args_, chunk, head, Shape::kChunkRows), qOffset,
            lane + kAOffset, lane + kVOffset, chunk.validRows, chunk.validRows,
            Shape::kChunkRows, Shape::kChunkRows, Shape::kHeadDim);
        SetFlag<HardEvent::MTE2_MTE1>(inputSlot);
    }

    __aicore__ inline void ConsumeHead(const FinalizeChunk &chunk, uint32_t head,
                                      uint32_t inputSlot, uint32_t outputSlot)
    {
        WaitFlag<HardEvent::MTE2_MTE1>(inputSlot);
        if (l0OutputInFlight_[outputSlot]) {
            WaitFlag<HardEvent::FIX_M>(outputSlot);
            l0OutputInFlight_[outputSlot] = false;
        }
        const uint32_t lane = inputSlot * kL1HeadBytes;
        ComputeProduct<TileCopyQH, true, false>(lane + kQOffset, lane + kHOffset,
            chunk.validRows, Shape::kHeadDim, Shape::kHeadDim,
            Shape::kHeadDim, Shape::kHeadDim, 0, outputSlot);
        ComputeProduct<TileCopyAV, false, false>(lane + kAOffset, lane + kVOffset,
            chunk.validRows, chunk.validRows, Shape::kChunkRows,
            Shape::kChunkRows, Shape::kHeadDim, 1, outputSlot);
        // Both MTE1 copies precede this event. L1 can be reused while Cube/Fixpipe continue.
        SetFlag<HardEvent::MTE1_MTE2>(inputSlot);
        l1InputInFlight_[inputSlot] = true;
        SetFlag<HardEvent::M_FIX>(outputSlot);
        StoreOutput(chunk, head, outputSlot);
    }

    __aicore__ inline void ProcessA2A3()
    {
        const uint32_t cores = args_.tiling.usedCoreNum;
        if (cores == 0 || core_ >= cores) {
            return;
        }
        static_assert(2 * kL1HeadBytes <= 512 * 1024, "L1 input slots exceed A2/A3 capacity");
        const uint64_t chunks = args_.tiling.isVarLen
            ? args_.tiling.totalChunks
            : static_cast<uint64_t>(args_.tiling.batch) * args_.tiling.totalChunks;
        const uint64_t total = chunks * args_.tiling.valueHeadNum;
        uint64_t work = core_;
        FinalizeChunk current{};
        uint32_t currentHead = 0;
        uint32_t inputSlot = 0;
        uint32_t outputSlot = 0;
        if (NextHead(work, total, current, currentHead)) {
            PrefetchHead(current, currentHead, inputSlot);
            while (true) {
                FinalizeChunk next{};
                uint32_t nextHead = 0;
                const bool hasNext = NextHead(work, total, next, nextHead);
                // Queue the other slot before consuming this one, without waiting for Cube/Fixpipe.
                if (hasNext) {
                    PrefetchHead(next, nextHead, inputSlot ^ 1);
                }
                ConsumeHead(current, currentHead, inputSlot, outputSlot);
                if (!hasNext) {
                    break;
                }
                current = next;
                currentHead = nextHead;
                inputSlot ^= 1;
                outputSlot ^= 1;
            }
        }
        for (uint32_t slot = 0; slot < 2; ++slot) {
            if (l1InputInFlight_[slot]) {
                WaitFlag<HardEvent::MTE1_MTE2>(slot);
            }
            if (l0OperandInFlight_[slot]) {
                WaitFlag<HardEvent::M_MTE1>(slot);
            }
            if (l0OutputInFlight_[slot]) {
                WaitFlag<HardEvent::FIX_M>(slot);
            }
        }
    }
#endif

    template <typename TileCopy, typename LayoutB>
    __aicore__ inline void LoadOperands(GlobalTensor<Element> &sourceA,
                                        GlobalTensor<Element> &sourceB,
                                        uint64_t offsetA, uint64_t offsetB,
                                        uint32_t l1AOffset, uint32_t l1BOffset,
                                        uint32_t m, uint32_t k, uint32_t aStride,
                                        uint32_t bRows, uint32_t n)
    {
        using L1A = typename TileCopy::LayoutTagL1A;
        using L1B = typename TileCopy::LayoutTagL1B;
        auto gmALayout = tla::MakeLayout<Element, LayoutRM>(Shape::kChunkRows, aStride);
        auto gmBLayout = tla::MakeLayout<Element, LayoutB>(bRows, n);
        auto gmATensor = tla::MakeTensor(sourceA[offsetA], gmALayout, Catlass::Arch::PositionGM{});
        auto gmBTensor = tla::MakeTensor(sourceB[offsetB], gmBLayout, Catlass::Arch::PositionGM{});
        auto gmABlock = GetTile(gmATensor, tla::MakeCoord(0, 0), tla::MakeShape(m, k));
        auto gmBBlock = GetTile(gmBTensor, tla::MakeCoord(0, 0), tla::MakeShape(k, n));
        using CopyGmA = typename TileCopy::template CopyGmToL1A<decltype(gmABlock)>;
        using CopyGmB = typename TileCopy::template CopyGmToL1B<decltype(gmBBlock)>;
        auto l1A = resource_.l1Buf.template GetBufferByByte<Element>(l1AOffset);
        auto l1B = resource_.l1Buf.template GetBufferByByte<Element>(l1BOffset);
        auto l1ATensor = tla::MakeTensor(l1A, tla::MakeLayout<Element, L1A>(Shape::kChunkRows, aStride),
                                        Catlass::Arch::PositionL1{});
        auto l1BTensor = tla::MakeTensor(l1B, tla::MakeLayout<Element, L1B>(bRows, n),
                                        Catlass::Arch::PositionL1{});
        CopyGmA{}(l1ATensor, gmABlock);
        if constexpr (!kFinalizeA5) {
            if (m < 16) {
                // A2/A3 MMAD 最少读取 16 行；zN 每个 K 分形占 64 个 32B 块。
                Fill(l1A[m * 16], InitConstValueParams<Element>(
                    static_cast<uint16_t>(CeilDiv(k, 16)), static_cast<uint16_t>(16 - m),
                    static_cast<uint16_t>(48 + m), static_cast<Element>(0.0f)));
            }
        }
        CopyGmB{}(l1BTensor, gmBBlock);
    }

    template <typename TileCopy, bool InitC
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ == 2201
              , bool ReleaseL1 = true
#endif
              >
    __aicore__ inline void ComputeProduct(uint32_t l1AOffset, uint32_t l1BOffset,
                                          uint32_t m, uint32_t k, uint32_t aStride,
                                          uint32_t bRows, uint32_t n,
                                          uint32_t operandPlane, uint32_t outputSlot)
    {
        using L1A = typename TileCopy::LayoutTagL1A;
        using L1B = typename TileCopy::LayoutTagL1B;
        using L0A = typename TileCopy::LayoutTagL0A;
        using L0B = typename TileCopy::LayoutTagL0B;
        using CopyA = typename TileCopy::CopyL1ToL0A;
        using CopyB = typename TileCopy::CopyL1ToL0B;
        using Mmad = Catlass::Gemm::Tile::TileMmadTla<FinalizeArch, Element, L1A>;

        auto l1A = resource_.l1Buf.template GetBufferByByte<Element>(l1AOffset);
        auto l1B = resource_.l1Buf.template GetBufferByByte<Element>(l1BOffset);
        auto l1ATensor = tla::MakeTensor(l1A, tla::MakeLayout<Element, L1A>(Shape::kChunkRows, aStride),
                                        Catlass::Arch::PositionL1{});
        auto l1BTensor = tla::MakeTensor(l1B, tla::MakeLayout<Element, L1B>(bRows, n),
                                        Catlass::Arch::PositionL1{});
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 2201)
        Mutex::Lock<PIPE_MTE1>(static_cast<uint8_t>(4 + operandPlane));
#endif
        auto l0A = resource_.l0ABuf.template GetBufferByByte<Element>(kL0AOffset[operandPlane]);
        auto l0B = resource_.l0BBuf.template GetBufferByByte<Element>(kL0BOffset[operandPlane]);
        auto l0C = resource_.l0CBuf.template GetBufferByByte<float>(
            outputSlot * Shape::kProductBytes);
        // 尾块的 L0 分形必须按真实 M/K 紧凑排列；以 64 行布局裁成 1 行
        // 会让 MMAD 把后续 K 分形误读为尚未写入的 L0 地址。
        auto tensorL0A = tla::MakeTensor(l0A, tla::MakeLayout<Element, L0A>(m, k),
                                        Catlass::Arch::PositionL0A{});
        auto tensorL0B = tla::MakeTensor(l0B, tla::MakeLayout<Element, L0B>(k, n),
                                        Catlass::Arch::PositionL0B{});
        auto tensorL0C = tla::MakeTensor(l0C, tla::MakeLayoutL0C(m, n),
                                        Catlass::Arch::PositionL0C{});
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ == 2201
        if (l0OperandInFlight_[operandPlane]) {
            WaitFlag<HardEvent::M_MTE1>(operandPlane);
        }
#endif
        auto tileL1A = GetTile(l1ATensor, tla::MakeCoord(0, 0), tla::MakeShape(m, k));
        auto tileL1B = GetTile(l1BTensor, tla::MakeCoord(0, 0), tla::MakeShape(k, n));
        auto tileL0A = GetTile(tensorL0A, tla::MakeCoord(0, 0), tla::MakeShape(m, k));
        auto tileL0B = GetTile(tensorL0B, tla::MakeCoord(0, 0), tla::MakeShape(k, n));
        CopyA{}(tileL0A, tileL1A);
        CopyB{}(tileL0B, tileL1B);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 2201)
        Mutex::Unlock<PIPE_MTE1>(static_cast<uint8_t>(4 + operandPlane));
        Mutex::Lock<PIPE_M>(static_cast<uint8_t>(4 + operandPlane));
#else
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        if constexpr (ReleaseL1) {
            SetFlag<HardEvent::MTE1_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(0);
        }
#endif
        auto tileL0C = GetTile(tensorL0C, tla::MakeCoord(0, 0), tla::MakeShape(m, n));
        // A2/A3 的 MMAD 至少处理一个 16 行分形，尾块仍只写回有效行。
        const uint32_t madM = kFinalizeA5 ? m : (m < 16 ? 16 : m);
        Mmad{}(tileL0C, tileL0A, tileL0B, madM, n, k, InitC, 0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 2201)
        Mutex::Unlock<PIPE_M>(static_cast<uint8_t>(4 + operandPlane));
#else
        SetFlag<HardEvent::M_MTE1>(operandPlane);
        l0OperandInFlight_[operandPlane] = true;
#endif
    }

    __aicore__ inline void StoreOutput(const FinalizeChunk &chunk,
                                       uint32_t head, uint32_t outputSlot)
    {
        auto l0C = resource_.l0CBuf.template GetBufferByByte<float>(
            outputSlot * Shape::kProductBytes);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 2201)
        Mutex::Lock<PIPE_FIX>(static_cast<uint8_t>(kL0CMutexBase + outputSlot));
#else
        WaitFlag<HardEvent::M_FIX>(outputSlot);
#endif
        constexpr uint32_t n = Shape::kHeadDim;
        const uint32_t dstStride = OutputSequenceMajor
                                       ? args_.tiling.valueHeadNum * n
                                       : n;
        auto fix = FixpipeParamsV220(
            n, chunk.validRows, CeilDiv(chunk.validRows, 16) * 16,
            dstStride, false);
        fix.quantPre = QuantMode_t::F322BF16;
        Fixpipe<Element, float, CFG_ROW_MAJOR>(
            out_[OutputOffset(args_, chunk, head, 0)], l0C, fix);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 2201)
        Mutex::Unlock<PIPE_FIX>(static_cast<uint8_t>(kL0CMutexBase + outputSlot));
#else
        SetFlag<HardEvent::FIX_M>(outputSlot);
        l0OutputInFlight_[outputSlot] = true;
#endif
    }

    __aicore__ inline void StageC0(const FinalizeChunk &chunk,
                                    uint32_t head, uint32_t localHead,
                                    uint32_t outputSlot)
    {
        const uint32_t lane = localHead * kL1HeadBytes;
        if constexpr (!UseAivInputMover) {
            const uint64_t qOffset = InputOffset(args_, chunk, head, Shape::kHeadDim);
            const uint64_t aOffset = InputOffset(args_, chunk, head, Shape::kChunkRows);
            const uint64_t hOffset = StateOffset(args_, chunk, head);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 2201)
            Mutex::Lock<PIPE_MTE2>(0);
#endif
            LoadOperands<TileCopyQH, HLayout>(
                q_, h_, qOffset, hOffset, lane + kQOffset, lane + kHOffset,
                chunk.validRows, Shape::kHeadDim, Shape::kHeadDim,
                Shape::kHeadDim, Shape::kHeadDim);
            LoadOperands<TileCopyAV, LayoutRM>(
                a_, v_, aOffset, qOffset, lane + kAOffset, lane + kVOffset,
                chunk.validRows, chunk.validRows, Shape::kChunkRows,
                Shape::kChunkRows, Shape::kHeadDim);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 2201)
            Mutex::Unlock<PIPE_MTE2>(0);
            Mutex::Lock<PIPE_MTE1>(0);
#else
            SetFlag<HardEvent::MTE2_MTE1>(0);
            WaitFlag<HardEvent::MTE2_MTE1>(0);
            if (l0OutputInFlight_[outputSlot]) {
                WaitFlag<HardEvent::FIX_M>(outputSlot);
                l0OutputInFlight_[outputSlot] = false;
            }
#endif
        } else {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 2201)
            // Q/H 先 ready，第一路 MTE1/MMAD 可与 AIV 的 Aqk/V 搬运重叠。
            CrossCoreWaitFlag<FinalizeSync::kCrossCoreMode, PIPE_MTE1>(
                FinalizeSync::kAicQhReadyFlagId[localHead]);
            Mutex::Lock<PIPE_MTE1>(0);
#endif
        }
        // 第一项初始化 L0C，第二项直接累加；两个槽仅用于跨 head 的 MMAD/Fixpipe 流水。
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 2201)
        Mutex::Lock<PIPE_M>(static_cast<uint8_t>(kL0CMutexBase + outputSlot));
#endif
        ComputeProduct<TileCopyQH, true>(lane + kQOffset, lane + kHOffset,
                                         chunk.validRows, Shape::kHeadDim,
                                         Shape::kHeadDim, Shape::kHeadDim,
                                         Shape::kHeadDim, 0, outputSlot);
        if constexpr (UseAivInputMover) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 2201)
            CrossCoreWaitFlag<FinalizeSync::kCrossCoreMode, PIPE_MTE1>(
                FinalizeSync::kAicAvReadyFlagId[localHead]);
#endif
        }
        ComputeProduct<TileCopyAV, false>(lane + kAOffset, lane + kVOffset,
                                          chunk.validRows, chunk.validRows,
                                          Shape::kChunkRows, Shape::kChunkRows,
                                          Shape::kHeadDim, 1, outputSlot);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 2201)
        Mutex::Unlock<PIPE_MTE1>(0);
        if constexpr (UseAivInputMover) {
            // Q/H 与 Aqk/V 均已离开 L1，AIV 可提前复用该 head 槽。
            CrossCoreSetFlag<FinalizeSync::kCrossCoreMode, PIPE_MTE1>(
                FinalizeSync::kAicL1ReusableFlagId[localHead]);
        }
        Mutex::Unlock<PIPE_M>(static_cast<uint8_t>(kL0CMutexBase + outputSlot));
#else
        SetFlag<HardEvent::M_FIX>(outputSlot);
#endif
        StoreOutput(chunk, head, outputSlot);
    }

#if !defined(__NPU_ARCH__) || __NPU_ARCH__ == 2201
    bool l1InputInFlight_[2] = {false, false};
#endif
    FinalizeArgs args_{};
    uint32_t core_ = 0;
    bool l0OperandInFlight_[2] = {false, false};
    bool l0OutputInFlight_[2] = {false, false};
    GlobalTensor<Element> q_;
    GlobalTensor<Element> a_;
    GlobalTensor<Element> v_;
    GlobalTensor<Element> h_;
    GlobalTensor<Element> out_;
    Catlass::Arch::Resource<FinalizeArch> resource_;
};

} // namespace KdaFinalize

// KV256 C64 implementation.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
namespace KdaFinalize::P32 {
using namespace AscendC;

// FP32 packet Cube: 64x64 packets, full K reduction + AV accumulated in one L0C
// bank, direct hardware Fixpipe (F322F16/F322BF16/NoQuant) to public attnOut
// without AIV GM relay. Double-buffered resident Q+Aqk, H packets, and Vnew.
class FinalizeCube {
    TPipe &pipe_;
    TBuf<TPosition::A1> l1_;
    TBuf<TPosition::A2> a_;
    TBuf<TPosition::B2> b_;
    TBuf<TPosition::CO1> c_;
    event_t l1Free_[2], l1Ready_[2], resFree_[2], resReady_[2], vnFree_[2], vnReady_[2];
    event_t abFree_[2], abReady_[2], cFree_[2], cReady_[2];
    bool headOnly_ = false;

    __aicore__ inline void ZeroL1(LocalTensor<float> dst, uint32_t blockCount)
    {
        InitConstValueParams<float> zero(1, blockCount, 0, 0.f);
        InitConstValue(dst, zero);
        PipeBarrier<PIPE_MTE2>();
    }

    __aicore__ inline LocalTensor<float> L1At(uint32_t byteOff)
    {
        return l1_.Get<float>()[byteOff / sizeof(float)];
    }
    __aicore__ inline uint32_t PktOff(uint32_t slot) const
    {
        return headOnly_ ? (kHOPktBankBase + slot * kPacketBytes)
                         : (kPktBankBase + slot * kPacketSlotBytes);
    }
    __aicore__ inline uint32_t AqkOff(uint32_t resSlot = 0) const
    {
        return headOnly_ ? (resSlot * kHOResSlotBytes + kQResidentBytes) : kAqkOff;
    }
    __aicore__ inline uint32_t VnewOff(uint32_t vnSlot = 0) const
    {
        return headOnly_ ? (kHOVnewOff + vnSlot * kVnewBytes) : kVSplitVnewOff;
    }
    __aicore__ inline uint32_t QResOff(uint32_t resSlot, uint32_t slice) const
    {
        return resSlot * kHOResSlotBytes + slice * kPacketBytes;
    }

public:
    __aicore__ inline void LoadPacket(GM_ADDR ap, GM_ADDR bp, uint32_t as, uint32_t bs,
                                      uint32_t mp, uint32_t validM, uint32_t validK,
                                      uint32_t nB, uint64_t offA, uint64_t offB,
                                      bool bTrans, uint32_t slot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[slot]);
        auto al = L1At(PktOff(slot));
        auto bl = al[kPacketFloats];
        if (validM != mp || validK != kTile || nB != kTile) {
            ZeroL1(al, kPacketSlotBytes / 32);
        }
        GlobalTensor<float> ag, bg;
        ag.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ap));
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bp));
        Nd2NzParams cp{};
        cp.ndNum = 1;
        cp.dstNzNStride = 1;
        cp.nValue = validM;
        cp.dValue = validK;
        cp.srcDValue = as;
        cp.dstNzC0Stride = mp;
        DataCopy(al, ag[offA], cp);
        cp.nValue = bTrans ? nB : validK;
        cp.dValue = bTrans ? (validK < kTile ? validK : kTile) : nB;
        cp.srcDValue = bs;
        cp.dstNzC0Stride = kTile;
        DataCopy(bl, bg[offB], cp);
        SetFlag<HardEvent::MTE2_MTE1>(l1Ready_[slot]);
    }

    __aicore__ explicit FinalizeCube(TPipe &pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(bool headOnly)
    {
        headOnly_ = headOnly;
        pipe_.InitBuffer(l1_, headOnly ? kHOArenaBytes : kVSplitArenaBytes);
        pipe_.InitBuffer(a_, 2 * kPacketBytes);
        pipe_.InitBuffer(b_, 2 * kPacketBytes);
        pipe_.InitBuffer(c_, 2 * kPacketBytes);
        SetHF32Mode(false);
        for (uint32_t i = 0; i < 2; ++i) {
            l1Free_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
            l1Ready_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
            resFree_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
            resReady_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
            vnFree_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
            vnReady_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
            abFree_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_MTE1>());
            abReady_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_M>());
            cFree_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::FIX_M>());
            cReady_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_FIX>());
            SetFlag<HardEvent::MTE1_MTE2>(l1Free_[i]);
            SetFlag<HardEvent::MTE1_MTE2>(resFree_[i]);
            SetFlag<HardEvent::MTE1_MTE2>(vnFree_[i]);
            SetFlag<HardEvent::M_MTE1>(abFree_[i]);
            SetFlag<HardEvent::FIX_M>(cFree_[i]);
        }
    }

    __aicore__ inline void LoadAv(GM_ADDR ap, GM_ADDR bp, uint32_t as, uint32_t bs,
                                  uint32_t mp, uint32_t validM, uint32_t n,
                                  uint64_t offA, uint64_t offB)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(resFree_[0]);
        auto al = L1At(AqkOff(0));
        auto bl = L1At(VnewOff(0));
        if (validM != mp) {
            ZeroL1(al, kPacketBytes / 32);
        }
        if (validM < kRows || n != kTile) {
            ZeroL1(bl, kPacketBytes / 32);
        }
        GlobalTensor<float> ag, bg;
        ag.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ap));
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bp));
        Nd2NzParams cp{};
        cp.ndNum = 1;
        cp.dstNzNStride = 1;
        cp.nValue = validM;
        cp.dValue = kTile;
        cp.srcDValue = as;
        cp.dstNzC0Stride = mp;
        DataCopy(al, ag[offA], cp);
        cp.nValue = validM;
        cp.dValue = n;
        cp.srcDValue = bs;
        cp.dstNzC0Stride = kTile;
        DataCopy(bl, bg[offB], cp);
        SetFlag<HardEvent::MTE2_MTE1>(resReady_[0]);
    }

    __aicore__ inline void MmadStep(LocalTensor<float> l1A, LocalTensor<float> l1B,
                                    uint32_t slot, uint32_t cBank, uint32_t mp,
                                    uint32_t k, bool initC, event_t releaseEvt)
    {
        WaitFlag<HardEvent::M_MTE1>(abFree_[slot]);
        auto a2 = a_.Get<float>()[slot * kPacketFloats];
        auto b2 = b_.Get<float>()[slot * kPacketFloats];
        LoadData2DParams ld{};
        ld.repeatTimes = 8;
        ld.srcStride = mp / 16;
        for (uint32_t r = 0; r < mp / 16; ++r) {
            LoadData(a2[r * 1024], l1A[r * 128], ld);
            PipeBarrier<PIPE_MTE1>();
        }
        LoadData3DParamsV2<float> tr{};
        tr.l1H = 1;
        tr.l1W = kTile;
        tr.strideW = tr.strideH = tr.filterW = tr.filterH = 1;
        tr.dilationFilterW = tr.dilationFilterH = 1;
        tr.enTranspose = false;
        tr.mExtension = kTile;
        tr.channelSize = kTile;
        tr.kExtension = kTile;
        LoadData(b2, l1B, tr);
        SetFlag<HardEvent::MTE1_MTE2>(releaseEvt);
        SetFlag<HardEvent::MTE1_M>(abReady_[slot]);
        WaitFlag<HardEvent::MTE1_M>(abReady_[slot]);
        MmadParams mm{};
        mm.m = mp;
        mm.n = kTile;
        mm.k = k;
        mm.cmatrixInitVal = initC;
        mm.kDirectionAlign = false;
        Mmad(c_.Get<float>()[cBank * kPacketFloats], a2, b2, mm);
        SetFlag<HardEvent::M_MTE1>(abFree_[slot]);
    }

    __aicore__ inline void BeginAccum(uint32_t cBank)
    {
        WaitFlag<HardEvent::FIX_M>(cFree_[cBank]);
    }

    __aicore__ inline void FixTo(GM_ADDR dst, uint32_t mp, uint32_t dstStride, uint32_t cBank)
    {
        SetFlag<HardEvent::M_FIX>(cReady_[cBank]);
        WaitFlag<HardEvent::M_FIX>(cReady_[cBank]);
        GlobalTensor<float> out;
        out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        auto fp = FixpipeParamsV220(kTile, mp, mp, dstStride, false);
        Fixpipe<float, float, CFG_ROW_MAJOR>(out, c_.Get<float>()[cBank * kPacketFloats], fp);
        SetFlag<HardEvent::FIX_M>(cFree_[cBank]);
    }

    template <class OutputT>
    __aicore__ inline void FixToOut(GM_ADDR outGm, uint64_t outOff, uint32_t n,
                                    uint32_t rows, uint32_t mp, uint32_t dstStride,
                                    uint32_t cBank)
    {
        SetFlag<HardEvent::M_FIX>(cReady_[cBank]);
        WaitFlag<HardEvent::M_FIX>(cReady_[cBank]);
        GlobalTensor<OutputT> out;
        out.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT *>(outGm) + outOff);
        auto fp = FixpipeParamsV220(n, rows, mp, dstStride, false);
        if constexpr (std::is_same<OutputT, half>::value) {
            fp.quantPre = QuantMode_t::F322F16;
        } else if constexpr (std::is_same<OutputT, bfloat16_t>::value) {
            fp.quantPre = QuantMode_t::F322BF16;
        } else {
            fp.quantPre = QuantMode_t::NoQuant;
        }
        Fixpipe<OutputT, float, CFG_ROW_MAJOR>(out, c_.Get<float>()[cBank * kPacketFloats], fp);
        SetFlag<HardEvent::FIX_M>(cFree_[cBank]);
    }

    __aicore__ inline void End()
    {
        for (uint32_t i = 0; i < 2; ++i) {
            WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[i]);
            WaitFlag<HardEvent::MTE1_MTE2>(resFree_[i]);
            WaitFlag<HardEvent::MTE1_MTE2>(vnFree_[i]);
            WaitFlag<HardEvent::M_MTE1>(abFree_[i]);
            WaitFlag<HardEvent::FIX_M>(cFree_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(l1Free_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(l1Ready_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(resFree_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(resReady_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(vnFree_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(vnReady_[i]);
            pipe_.ReleaseEventID<HardEvent::M_MTE1>(abFree_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE1_M>(abReady_[i]);
            pipe_.ReleaseEventID<HardEvent::FIX_M>(cFree_[i]);
            pipe_.ReleaseEventID<HardEvent::M_FIX>(cReady_[i]);
        }
    }

    template <class OutputT>
    __aicore__ inline void ProcessWorkDirect(const P32Tiling &t, const Work &w, uint32_t slot,
                                             GM_ADDR q, GM_ADDR aqk, GM_ADDR vNew, GM_ADDR h,
                                             GM_ADDR outGm)
    {
        const uint32_t cBank = slot;
        BeginAccum(cBank);
        LoadAv(aqk, vNew, kRows, t.valueDim, w.mp, w.rows, w.n, w.aqkOff, w.vOff);
        const uint32_t packets = (t.keyDim + kTile - 1) / kTile;
        const uint32_t bStride = t.stateVFirst ? t.keyDim : t.valueDim;
        const uint64_t q0 = w.qOff;
        const uint64_t h0 = w.hOff;
        const uint32_t validK0 = t.keyDim < kTile ? t.keyDim : kTile;
        LoadPacket(q, h, t.keyDim, bStride, w.mp, w.rows, validK0, w.n, q0, h0,
                   t.stateVFirst, 0);
        for (uint32_t p = 0; p < packets; ++p) {
            const uint32_t slotP = p % 2;
            const uint64_t k0 = p * kTile;
            if (p + 1 < packets) {
                const uint64_t kNext = k0 + kTile;
                const uint32_t validKNext =
                    t.keyDim - kNext < kTile ? t.keyDim - kNext : kTile;
                LoadPacket(q, h, t.keyDim, bStride, w.mp, w.rows, validKNext, w.n,
                           q0 + kNext,
                           h0 + (t.stateVFirst ? kNext : kNext * t.valueDim),
                           t.stateVFirst, (p + 1) % 2);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(l1Ready_[slotP]);
            auto l1A = L1At(PktOff(slotP));
            MmadStep(l1A, l1A[kPacketFloats], slotP, cBank, w.mp, kTile, p == 0, l1Free_[slotP]);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(resReady_[0]);
        const uint32_t avSlot = packets % 2;
        MmadStep(L1At(AqkOff(0)), L1At(VnewOff(0)), avSlot, cBank, w.mp,
                 kRows, false, resFree_[0]);
        FixToOut<OutputT>(outGm, w.outOff, w.n, w.rows, w.mp, w.outRowStride, cBank);
    }

    __aicore__ inline void LoadResident(GM_ADDR q, GM_ADDR aqk, uint32_t as,
                                        uint32_t mp, uint32_t validM, uint32_t k,
                                        uint64_t qOff, uint64_t aqkOff, uint32_t resSlot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(resFree_[resSlot]);
        const uint32_t packets = (k + kTile - 1) / kTile;
        for (uint32_t p = 0; p < packets; ++p) {
            const uint32_t validK = k - p * kTile < kTile ? k - p * kTile : kTile;
            auto al = L1At(QResOff(resSlot, p));
            if (validM != mp || validK != kTile) {
                ZeroL1(al, kPacketBytes / 32);
            }
            GlobalTensor<float> ag;
            ag.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(q));
            Nd2NzParams cp{};
            cp.ndNum = 1;
            cp.dstNzNStride = 1;
            cp.nValue = validM;
            cp.dValue = validK;
            cp.srcDValue = as;
            cp.dstNzC0Stride = mp;
            DataCopy(al, ag[qOff + p * kTile], cp);
        }
        auto aqkL1 = L1At(AqkOff(resSlot));
        if (validM != mp) {
            ZeroL1(aqkL1, kPacketBytes / 32);
        }
        GlobalTensor<float> bg;
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aqk));
        Nd2NzParams cp{};
        cp.ndNum = 1;
        cp.dstNzNStride = 1;
        cp.nValue = validM;
        cp.dValue = kTile;
        cp.srcDValue = kRows;
        cp.dstNzC0Stride = mp;
        DataCopy(aqkL1, bg[aqkOff], cp);
        SetFlag<HardEvent::MTE2_MTE1>(resReady_[resSlot]);
    }

    __aicore__ inline void LoadHPacket(GM_ADDR h, uint32_t bs, uint32_t mp,
                                       uint32_t validM, uint32_t validK, uint32_t nB,
                                       uint64_t offB, bool bTrans, uint32_t slot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[slot]);
        auto bl = L1At(PktOff(slot));
        if (validM != mp || validK != kTile || nB != kTile) {
            ZeroL1(bl, kPacketBytes / 32);
        }
        GlobalTensor<float> bg;
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(h));
        Nd2NzParams cp{};
        cp.ndNum = 1;
        cp.dstNzNStride = 1;
        cp.nValue = bTrans ? nB : validK;
        cp.dValue = bTrans ? (validK < kTile ? validK : kTile) : nB;
        cp.srcDValue = bs;
        cp.dstNzC0Stride = kTile;
        DataCopy(bl, bg[offB], cp);
        SetFlag<HardEvent::MTE2_MTE1>(l1Ready_[slot]);
    }

    __aicore__ inline void LoadVnewTile(GM_ADDR vNew, uint32_t bs, uint32_t mp,
                                        uint32_t validM, uint32_t n, uint64_t offB,
                                        uint32_t vnSlot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(vnFree_[vnSlot]);
        auto bl = L1At(VnewOff(vnSlot));
        if (validM < kRows || n != kTile) {
            ZeroL1(bl, kPacketBytes / 32);
        }
        GlobalTensor<float> bg;
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(vNew));
        Nd2NzParams cp{};
        cp.ndNum = 1;
        cp.dstNzNStride = 1;
        cp.nValue = validM;
        cp.dValue = n;
        cp.srcDValue = bs;
        cp.dstNzC0Stride = kTile;
        DataCopy(bl, bg[offB], cp);
        SetFlag<HardEvent::MTE2_MTE1>(vnReady_[vnSlot]);
    }

    template <class OutputT>
    __aicore__ inline void ConsumeWorkHeadOnly(const P32Tiling &t, Work &w,
                                               uint32_t resSlot, uint32_t firstGen,
                                               GM_ADDR vNew, GM_ADDR h, GM_ADDR outGm,
                                               bool hasNext, const Work &wNext,
                                               GM_ADDR q, GM_ADDR aqk)
    {
        WaitFlag<HardEvent::MTE2_MTE1>(resReady_[resSlot]);
        const uint32_t packets = (t.keyDim + kTile - 1) / kTile;
        const uint32_t bStride = t.stateVFirst ? t.keyDim : t.valueDim;
        const uint64_t hBase = ((static_cast<uint64_t>(w.batch) * t.totalChunks +
                                 w.chunk) * t.heads + w.head) *
                               t.keyDim * t.valueDim;
        const uint32_t validK0 = t.keyDim < kTile ? t.keyDim : kTile;
        w.SetVt(0, t);
        uint32_t hSlot = 0;
        LoadVnewTile(vNew, t.valueDim, w.mp, w.rows, w.n, w.vOff, 0);
        LoadHPacket(h, bStride, w.mp, w.rows, validK0, w.n, hBase, t.stateVFirst, hSlot);
        for (uint32_t vt = 0; vt < t.valueTiles; ++vt) {
            w.SetVt(vt, t);
            const uint32_t vnSlot = vt % 2;
            const uint32_t gen = firstGen + vt;
            const uint32_t slot = gen % 2;
            BeginAccum(slot);
            const uint64_t h0 = hBase + (t.stateVFirst ? uint64_t(vt) * kTile * t.keyDim
                                                       : uint64_t(vt) * kTile);
            if (vt == 0 && hasNext) {
                LoadResident(q, aqk, t.keyDim, wNext.mp, wNext.rows, t.keyDim,
                             wNext.qOff, wNext.aqkOff, resSlot ^ 1);
            }
            for (uint32_t p = 0; p < packets; ++p) {
                const uint32_t curSlot = hSlot;
                const uint32_t nextSlot = hSlot ^ 1;
                const uint64_t k0 = p * kTile;
                if (p + 1 < packets) {
                    const uint64_t kNext = k0 + kTile;
                    const uint32_t validKNext =
                        t.keyDim - kNext < kTile ? t.keyDim - kNext : kTile;
                    LoadHPacket(h, bStride, w.mp, w.rows, validKNext, w.n,
                                h0 + (t.stateVFirst ? kNext : kNext * t.valueDim),
                                t.stateVFirst, nextSlot);
                } else if (vt + 1 < t.valueTiles) {
                    Work wNextVt = w;
                    wNextVt.SetVt(vt + 1, t);
                    LoadVnewTile(vNew, t.valueDim, wNextVt.mp, wNextVt.rows,
                                 wNextVt.n, wNextVt.vOff, (vt + 1) % 2);
                    const uint64_t hNext0 =
                        hBase + (t.stateVFirst ? uint64_t(vt + 1) * kTile * t.keyDim
                                               : uint64_t(vt + 1) * kTile);
                    LoadHPacket(h, bStride, wNextVt.mp, wNextVt.rows, validK0, wNextVt.n,
                                hNext0, t.stateVFirst, nextSlot);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(l1Ready_[curSlot]);
                auto l1A = L1At(QResOff(resSlot, p));
                auto l1B = L1At(PktOff(curSlot));
                MmadStep(l1A, l1B, curSlot, slot, w.mp, kTile, p == 0, l1Free_[curSlot]);
                hSlot = nextSlot;
            }
            WaitFlag<HardEvent::MTE2_MTE1>(vnReady_[vnSlot]);
            const uint32_t avSlot = hSlot;
            MmadStep(L1At(AqkOff(resSlot)), L1At(VnewOff(vnSlot)), avSlot, slot, w.mp,
                     kRows, false, vnFree_[vnSlot]);
            FixToOut<OutputT>(outGm, w.outOff, w.n, w.rows, w.mp, w.outRowStride, slot);
        }
        SetFlag<HardEvent::MTE1_MTE2>(resFree_[resSlot]);
    }

    __aicore__ inline void ProcessWorkPair(const P32Tiling &t, const Work &w, uint32_t slot,
                                           GM_ADDR q, GM_ADDR aqk, GM_ADDR vNew, GM_ADDR h,
                                           GM_ADDR pairQh, GM_ADDR pairAv)
    {
        BeginAccum(0);
        LoadAv(aqk, vNew, kRows, t.valueDim, w.mp, w.rows, w.n, w.aqkOff, w.vOff);
        const uint32_t packets = (t.keyDim + kTile - 1) / kTile;
        const uint32_t bStride = t.stateVFirst ? t.keyDim : t.valueDim;
        const uint64_t q0 = w.qOff;
        const uint64_t h0 = w.hOff;
        const uint32_t validK0 = t.keyDim < kTile ? t.keyDim : kTile;
        LoadPacket(q, h, t.keyDim, bStride, w.mp, w.rows, validK0, w.n, q0, h0,
                   t.stateVFirst, 0);
        for (uint32_t p = 0; p < packets; ++p) {
            const uint32_t slotP = p % 2;
            const uint64_t k0 = p * kTile;
            if (p + 1 < packets) {
                const uint64_t kNext = k0 + kTile;
                const uint32_t validKNext =
                    t.keyDim - kNext < kTile ? t.keyDim - kNext : kTile;
                LoadPacket(q, h, t.keyDim, bStride, w.mp, w.rows, validKNext, w.n,
                           q0 + kNext,
                           h0 + (t.stateVFirst ? kNext : kNext * t.valueDim),
                           t.stateVFirst, (p + 1) % 2);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(l1Ready_[slotP]);
            auto l1A = L1At(PktOff(slotP));
            MmadStep(l1A, l1A[kPacketFloats], slotP, 0, w.mp, kTile, p == 0, l1Free_[slotP]);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(resReady_[0]);
        const uint32_t avSlot = packets % 2;
        BeginAccum(1);
        MmadStep(L1At(AqkOff(0)), L1At(VnewOff(0)), avSlot, 1, w.mp,
                 kRows, true, resFree_[0]);
        CrossCoreWaitFlag<0x2, PIPE_FIX>(kFreeFlag[slot]);
        FixTo(pairQh, w.mp, kTile, 0);
        if (t.staggerFix != 0) {
            for (volatile uint32_t d = 0; d < t.staggerFix; ++d) {
            }
        }
        FixTo(pairAv, w.mp, kTile, 1);
        CrossCoreSetFlag<0x2, PIPE_FIX>(kReadyFlag[slot]);
    }
};

__aicore__ inline void BusyWait(uint32_t n)
{
    for (volatile uint32_t i = 0; i < n; ++i) {
    }
}

} // namespace KdaFinalize::P32
#endif


#endif // CHUNK_KDA_FWD_FINALIZE_CUBE_H
