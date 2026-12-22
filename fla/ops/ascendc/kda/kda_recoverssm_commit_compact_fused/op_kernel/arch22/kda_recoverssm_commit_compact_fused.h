// A2/A3 状态重放与卷积历史压缩实现，每个层和请求的组合由两个 AIV 共同处理。

#pragma once

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "../kda_recoverssm_strided_io.h"
#include "../kda_recoverssm_commit_compact_fused_tiling.h"

namespace KdaRecoverssm
{
using namespace AscendC;

template <uint32_t Mode> class CommitKernel
{
    static constexpr uint32_t RowsPerHeadTile = A2A3Rows;
    static constexpr uint32_t SingleCoeffSlotBytes =
        A2CoefficientOffset + A2A3TokenTile * KeyDim * (sizeof(float) + sizeof(bfloat16_t));
    static_assert(2U * SingleCoeffSlotBytes == A2CoefficientPairBytes);
    using State = std::conditional_t<(Mode & StateBf16Mask) != 0, bfloat16_t, float>;
    using Correction = float;
    using Key = bfloat16_t;
    using Decay = bfloat16_t;
    // 两种卷积数据类型均按原始位模式搬运，保留有符号零和 NaN 的载荷位。
    using Conv = uint16_t;
    static constexpr uint32_t ConvBufBytes =
        std::is_same_v<State, bfloat16_t> ? A2Bf16ConvUbBytes : A2Fp32ConvUbBytes;

public:
    // 绑定设备侧页表与请求向量，按自适应 L2 策略计算 State bypass 偏移，并为当前 AIV 申请 UB。
    __aicore__ inline void Init(const CommitTiling &tiling, GM_ADDR state, GM_ADDR correction, GM_ADDR conv,
                                GM_ADDR key, GM_ADDR decay, GM_ADDR stateIndices, GM_ADDR commitLens,
                                GM_ADDR finalIndices, GM_ADDR boundaryCommit,
                                GM_ADDR boundaryIndices, GM_ADDR boundaryLens)
    {
#if !defined(ASCENDC_CPU_DEBUG)
        // 入口即流式预热整个 DirectCommit 热路径（~6KB，小于 14KB 预取窗口），与页表头冷读完全重叠。
        ICachePreLoad(7);
#endif
        data_ = &tiling;
        boundaryCommit_ = reinterpret_cast<__gm__ const int32_t *>(boundaryCommit);
        stateIndices_ = reinterpret_cast<__gm__ const int32_t *>(stateIndices);
        commitLens_ = reinterpret_cast<__gm__ const int32_t *>(commitLens);
        finalIndices_ = reinterpret_cast<__gm__ const int32_t *>(finalIndices);
        boundaryIndices_ = reinterpret_cast<__gm__ const int32_t *>(boundaryIndices);
        boundaryLens_ = reinterpret_cast<__gm__ const int32_t *>(boundaryLens);

        // 直接按 ListTensorDesc 头偏移定位 5 路 uint64_t 层指针表，省去 5 次 SDK 初始化与多余 GM 访存。
        stateTbl_ = reinterpret_cast<__gm__ const uint64_t *>(state + *reinterpret_cast<__gm__ const uint64_t *>(state));
        corrTbl_ = reinterpret_cast<__gm__ const uint64_t *>(
            correction + *reinterpret_cast<__gm__ const uint64_t *>(correction));
        convTbl_ = reinterpret_cast<__gm__ const uint64_t *>(conv + *reinterpret_cast<__gm__ const uint64_t *>(conv));
        keyTbl_ = reinterpret_cast<__gm__ const uint64_t *>(key + *reinterpret_cast<__gm__ const uint64_t *>(key));
        decayTbl_ = reinterpret_cast<__gm__ const uint64_t *>(decay + *reinterpret_cast<__gm__ const uint64_t *>(decay));

        stateReadOffset_ = 0;
        if (data_->canBypassStateL2 != 0) {
            auto *base = reinterpret_cast<__gm__ State *>(stateTbl_[0]);
            GlobalTensor<State> uncached;
            uncached.SetGlobalBuffer(base);
            uncached.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            stateReadOffset_ = reinterpret_cast<uint64_t>(uncached.GetPhyAddr()) -
                               reinterpret_cast<uint64_t>(base);
        }

        constexpr uint32_t correctionBytes = A2A3TokenTile * A2A3Rows * sizeof(float);
        pipe_.InitBuffer(k0_, SingleCoeffSlotBytes);
        pipe_.InitBuffer(g0_, SingleCoeffSlotBytes);
        pipe_.InitBuffer(c0_, correctionBytes);
        pipe_.InitBuffer(k1_, SingleCoeffSlotBytes);
        pipe_.InitBuffer(g1_, SingleCoeffSlotBytes);
        pipe_.InitBuffer(c1_, correctionBytes);
        pipe_.InitBuffer(state0_, A2LiveSlotBytes);
        if constexpr (std::is_same_v<State, float>) {
            pipe_.InitBuffer(state1_, A2LiveSlotBytes);
            pipe_.InitBuffer(final0_, A2LiveSlotBytes);
            pipe_.InitBuffer(final1_, A2LiveSlotBytes);
        } else {
            pipe_.InitBuffer(final0_, A2A3Rows * PackedStateRowBytes);
            pipe_.InitBuffer(final1_, A2A3Rows * PackedStateRowBytes);
            pipe_.InitBuffer(boundary_, 2 * A2A3Rows * PackedStateRowBytes);
            pipe_.InitBuffer(bndPacked_, 2 * A2A3Rows * PackedStateRowBytes);
        }
        pipe_.InitBuffer(scratch_, ScratchBytes);
        pipe_.InitBuffer(conv_, ConvBufBytes);

        cachedReqId_ = UINT64_MAX;
        prevOffByteOffset_ = 0;
        convOffValid_ = false;
        convOffPendingV_ = false;
        stateMte3Pending_[0] = false;
        stateMte3Pending_[1] = false;
        InitShortHeadEvents();
    }

    // 将状态行和卷积通道分到两个 AIV。
    // 小/中等规模按 (layer, request, head) 连续切片拉满 20 组（40 AIV），大规模保持整任务零拆分开销路径。
    __aicore__ inline void Process()
    {
        const uint64_t block = GetBlockIdx();
        const uint64_t group = block / 2;
        const uint64_t lane = block % 2;
        const uint32_t rowStart = static_cast<uint32_t>(lane * data_->rowsPerAiv);
        BuildActiveRequests(group);
        bool primed = false;
        bool firstSlot = false;

        const bool layerFirst = data_->layers >= data_->groups;
        uint64_t cursor = 0ULL;
        uint64_t cursorLimit = 0ULL;
        uint64_t stepStride = 1ULL;
        if (useHeadSplit_) {
            const uint64_t baseWorkCount = useDirectHeadSplit_ ? data_->workCount : activeWorkCount_;
            const uint64_t totalUnits = baseWorkCount * data_->heads;
            const uint64_t activeGroups = data_->groups < totalUnits ? data_->groups : totalUnits;
            if (group < activeGroups) {
                cursor = (group * totalUnits) / activeGroups;
                cursorLimit = ((group + 1ULL) * totalUnits) / activeGroups;
            }
        } else {
            cursorLimit = useCompactSchedule_ ? groupWorkCount_ : activeWorkCount_;
            stepStride = useCompactSchedule_ ? 1ULL : data_->groups;
            cursor = useCompactSchedule_ ? 0ULL : group;
        }

        while (cursor < cursorLimit) {
            uint64_t headBegin = 0ULL;
            uint64_t headCount = data_->heads;
            uint64_t nextCursor = cursor + stepStride;
            AssignedWork assigned;
            if (useHeadSplit_) {
                const uint64_t workIdx = cursor / data_->heads;
                headBegin = cursor % data_->heads;
                const uint64_t remInWork = data_->heads - headBegin;
                const uint64_t remUnits = cursorLimit - cursor;
                headCount = remInWork < remUnits ? remInWork : remUnits;
                nextCursor = cursor + headCount;
                assigned = SplitWorkAssignment(workIdx);
            } else {
                assigned = WorkAssignment(cursor, layerFirst);
            }
            const uint64_t headEnd = headBegin + headCount;
            const uint64_t layer = assigned.layer;
            Request current;
            if (!FetchRequest(assigned.request, current)) {
                cursor = nextCursor;
                primed = false;
                firstSlot = false;
                continue;
            }
            const auto tokens = current.tokens;
            SetRequestLayout(layer, current, ReadStateLayout(layer));
            ConvCursor convCursor;
            if (static_cast<uint32_t>(tokens) <= data_->tokensPerSlot) {
                const bool wasPrimed = primed;
                const uint32_t currentSlot = firstSlot ? 1U : 0U;
                if (!wasPrimed) {
                    LoadShortHead(current, headBegin, rowStart, currentSlot);
                }
                InitConvCursor(convCursor, layer, current, lane, headBegin, headEnd);
                StepConvLoad(convCursor);
                if (convCursor.inflight && !convCursor.useBulk1D) {
                    StepConvStore(convCursor);
                }
                primed = false;
                PrefetchPlan prefetch;
                if (nextCursor < cursorLimit) {
                    uint64_t nextHeadBegin = 0ULL;
                    AssignedWork nextAssigned;
                    if (useHeadSplit_) {
                        nextHeadBegin = nextCursor % data_->heads;
                        nextAssigned = SplitWorkAssignment(nextCursor / data_->heads);
                    } else {
                        nextAssigned = WorkAssignment(nextCursor, layerFirst);
                    }
                    Request next;
                    if (FetchRequest(nextAssigned.request, next) &&
                        static_cast<uint32_t>(next.tokens) <= data_->tokensPerSlot) {
                        prefetch = {next, ReadStateLayout(nextAssigned.layer), nextAssigned.layer, nextHeadBegin};
                        primed = CanPrefetch(current, prefetch);
                    }
                }
                // 下一个切片从当前切片最后一个头的另一侧缓冲槽开始。
                firstSlot = (currentSlot != 0U) ^ static_cast<bool>(headCount & 1U);
                ReplayShortHeads(current, headBegin, headEnd, rowStart, currentSlot, convCursor,
                                 primed ? &prefetch : nullptr);
                if (!primed) {
                    firstSlot = false;
                }
            } else {
                InitConvCursor(convCursor, layer, current, lane, headBegin, headEnd);
                ReplayHeads(layer, current, headBegin, headEnd, rowStart, convCursor);
                primed = false;
                firstSlot = false;
            }
            cursor = nextCursor;
            if (convCursor.HasMore()) {
                DrainConv(convCursor);
            }
            FinishConvCursor(convCursor);
        }
        ReleaseShortHeadEvents();
        // 重复执行的 FP32 向量指令使用 64 个 lane，并会清除掩码高位。
        ResetMask();
    }

private:
    struct AssignedWork {
        uint64_t layer;
        uint64_t request;
    };

    static constexpr uint32_t MaxCompactRequests = 256;

    // 预扫描有效请求表：
    // 1) workCount < maxGroups（groups > workCount）时完全跳过全表预扫，直接按 (work, head) 连续切片并按需读取本组请求，
    //    既拉满 40 AIV 又避免 40 核同时扫请求表产生标量 GM 争抢；
    // 2) workCount == groups 时同样跳过全扫，单组单任务直达；
    // 3) B=1 中等层数（如 L32_B1）仅 1 次请求读取，按 (layer, head) 均分消除尾波；
    // 4) 其余中大规模保持整任务 CompactWorkIndex，最大化单核跨层请求与 Gather 偏移表复用。
    __aicore__ inline void BuildActiveRequests(uint64_t group)
    {
        group_ = group;
        useHeadSplit_ = false;
        useDirectHeadSplit_ = false;
        if (data_->groups > data_->workCount && data_->heads > 1ULL) {
            useCompactSchedule_ = false;
            useHeadSplit_ = true;
            useDirectHeadSplit_ = true;
            activeCount_ = 0;
            activeWorkCount_ = data_->workCount;
            groupWorkCount_ = 0;
            groupStartStep_ = 0;
            return;
        }
        if (data_->workCount <= data_->groups) {
            useCompactSchedule_ = false;
            activeCount_ = 0;
            activeWorkCount_ = data_->workCount;
            groupWorkCount_ = group < data_->workCount ? 1ULL : 0ULL;
            groupStartStep_ = 0;
            return;
        }
        if (data_->requests == 1ULL) {
            useCompactSchedule_ = true;
            Request probe;
            if (ReadRequest(0ULL, probe)) {
                cachedReq_ = probe;
                cachedReqId_ = 0ULL;
                activeRequests_[0] = 0;
                activeCount_ = 1U;
                activeWorkCount_ = data_->layers;
            } else {
                activeCount_ = 0U;
                activeWorkCount_ = 0ULL;
            }
            if (data_->heads > 1ULL && activeWorkCount_ > 0ULL && activeWorkCount_ < data_->groups * 4ULL) {
                useHeadSplit_ = true;
                groupWorkCount_ = 0;
                groupStartStep_ = 0;
                return;
            }
        } else {
            useCompactSchedule_ = data_->requests <= MaxCompactRequests;
            if (!useCompactSchedule_) {
                activeCount_ = 0;
                activeWorkCount_ = data_->workCount;
                groupWorkCount_ = data_->workCount;
                groupStartStep_ = 0;
                return;
            }
            uint32_t count = 0;
            Request probe;
            for (uint64_t r = 0; r < data_->requests; ++r) {
                if (ReadRequest(r, probe)) {
                    if (count == 0) {
                        cachedReq_ = probe;
                        cachedReqId_ = r;
                    }
                    activeRequests_[count++] = static_cast<uint16_t>(r);
                }
            }
            activeCount_ = count;
            activeWorkCount_ = data_->layers * static_cast<uint64_t>(count);
        }
        if (activeWorkCount_ > group) {
            if (activeWorkCount_ <= data_->groups) {
                groupWorkCount_ = 1ULL;
                groupStartStep_ = 0ULL;
            } else {
                groupWorkCount_ = (activeWorkCount_ - 1ULL - group) / data_->groups + 1ULL;
                groupStartStep_ = (group * groupWorkCount_) / data_->groups;
            }
        } else {
            groupWorkCount_ = 0;
            groupStartStep_ = 0;
        }
    }

    __aicore__ inline AssignedWork SplitWorkAssignment(uint64_t workIdx) const
    {
        const uint64_t layer = (data_->layers == 1ULL) ? 0ULL : (workIdx % data_->layers);
        const uint64_t q = (data_->layers == 1ULL) ? workIdx : (workIdx / data_->layers);
        return {layer, useDirectHeadSplit_ ? q : static_cast<uint64_t>(activeRequests_[q])};
    }

    __aicore__ inline uint64_t CompactWorkIndex(uint64_t iter) const
    {
        uint64_t step = groupStartStep_ + iter;
        if (step >= groupWorkCount_) {
            step -= groupWorkCount_;
        }
        return group_ + step * data_->groups;
    }

    // 将逻辑任务编号映射到层和请求，在工作组之间均衡计算量与访存节奏。
    __aicore__ inline AssignedWork WorkAssignment(uint64_t work, bool layerFirst) const
    {
        if (useCompactSchedule_) {
            if (work >= groupWorkCount_) {
                return {0, 0};
            }
            const uint64_t idx = CompactWorkIndex(work);
            const uint64_t layer = (data_->layers == 1ULL) ? 0ULL : (idx % data_->layers);
            const uint64_t q = (data_->layers == 1ULL) ? idx : (idx / data_->layers);
            return {layer, activeRequests_[q]};
        }
        if (data_->layers == 1ULL) {
            return {0ULL, work};
        }
        if constexpr (std::is_same_v<State, float>) {
            if (data_->alignMode && layerFirst) {
                const uint64_t fullLayers = (data_->layers / data_->groups) * data_->groups;
                const uint64_t fullWork = fullLayers * data_->requests;
                if (work < fullWork) {
                    const uint64_t local = work / data_->groups;
                    const uint64_t layer = (local / data_->requests) * data_->groups + work % data_->groups;
                    return {layer, (local % data_->requests + layer) % data_->requests};
                }
                const uint64_t tailLayers = data_->layers - fullLayers;
                const uint64_t tailWork = tailLayers * data_->requests;
                const uint64_t offset = work - fullWork;
                const uint64_t wave = offset / data_->groups;
                const uint64_t begin = wave * data_->groups;
                const uint64_t remain = tailWork - begin;
                const uint64_t width = remain < data_->groups ? remain : data_->groups;
                const uint64_t lane = offset % data_->groups;
                const uint64_t index = begin + ((wave & 1U) == 0 ? lane : width - 1 - lane);
                return {fullLayers + index % tailLayers, index / tailLayers};
            }
        }
        const uint64_t layer = layerFirst ? work % data_->layers : work / data_->requests;
        return {layer, layerFirst ? RequestForLayer(work, layer) : work % data_->requests};
    }

    // 确定层内请求编号，FP32 路径按层号轮转请求顺序。
    __aicore__ inline uint64_t RequestForLayer(uint64_t work, uint64_t layer) const
    {
        const uint64_t request = work / data_->layers;
        if constexpr (std::is_same_v<State, float>) {
            return (request + layer) % data_->requests;
        }
        return request;
    }

    // 排除空块标记、负索引和超出页池范围的索引。
    __aicore__ inline bool ValidBlock(int32_t block) const
    {
        return block >= 0 && block > data_->nullBlockId && static_cast<uint64_t>(block) < data_->blocks;
    }

    struct StateLayout {
        uint64_t base;
    };

    static constexpr uint64_t StateHeadElems = static_cast<uint64_t>(ValueDim) * KeyDim;

    __aicore__ inline StateLayout ReadStateLayout(uint64_t layer)
    {
        return {stateTbl_[layer]};
    }

    __aicore__ inline uint64_t StateAddress(int32_t block, uint64_t head, uint32_t rowStart) const
    {
        const auto &st = data_->stride.state;
        const uint64_t elemOffset =
            static_cast<uint64_t>(block) * st[OuterAxis] + head * st[HeadAxis] +
            static_cast<uint64_t>(rowStart) * st[RowAxis];
        return stateLayout_.base + sizeof(State) * elemOffset;
    }

    __aicore__ inline uint64_t KeyHead(uint64_t valueHead) const
    {
        return data_->valueHeadsPerKeyHead == 1 ? valueHead : valueHead / data_->valueHeadsPerKeyHead;
    }

    __aicore__ inline void BindRecords(uint64_t layer, uint64_t record)
    {
        const auto &pages = data_->stride;
        correctionBlockBase_ = corrTbl_[layer] + sizeof(Correction) * record * pages.correction[OuterAxis];
        k_.SetGlobalBuffer(reinterpret_cast<__gm__ Key *>(keyTbl_[layer]) + record * pages.key[OuterAxis]);
        g_.SetGlobalBuffer(reinterpret_cast<__gm__ Decay *>(decayTbl_[layer]) + record * pages.decay[OuterAxis]);
    }

    // 连续 stride=1 且 32B 对齐状态块直接使用 DataCopy 快路径，非连续或非对齐视图回退到 DataCopyPad。
    template <bool Load>
    __aicore__ inline void TransferState(GlobalTensor<State> gm, LocalTensor<State> ub, uint32_t rows)
    {
        const uint64_t rowStride = data_->stride.state[RowAxis];
        const bool aligned = (reinterpret_cast<uint64_t>(gm.GetPhyAddr()) & (CopyBlockBytes - 1ULL)) == 0ULL;
        if (rowStride == KeyDim && aligned) {
            if constexpr (std::is_same_v<State, bfloat16_t>) {
                constexpr uint32_t elems = A2A3Rows * KeyDim;
                if constexpr (Load) {
                    DataCopy(ub, gm, elems);
                } else {
                    DataCopy(gm, ub, elems);
                }
            } else {
                constexpr uint16_t rowBlocks = KeyDim * sizeof(float) / CopyBlockBytes;
                constexpr uint16_t ubGapBlocks = (StateRowBytes - KeyDim * sizeof(float)) / CopyBlockBytes;
                const DataCopyParams params{static_cast<uint16_t>(rows), rowBlocks,
                                            Load ? static_cast<uint16_t>(0) : ubGapBlocks,
                                            Load ? ubGapBlocks : static_cast<uint16_t>(0)};
                if constexpr (Load) {
                    DataCopy(ub, gm, params);
                } else {
                    DataCopy(gm, ub, params);
                }
            }
            return;
        }
        if (TransferStateRows<Load>(gm, ub, rows, rowStride)) {
            return;
        }
        constexpr uint32_t ubPitch = std::is_same_v<State, float> ? StateRowFloats : KeyDim;
        for (uint32_t r = 0; r < rows; ++r) {
            TransferVector<Load>(gm[r * rowStride], ub[r * ubPitch], KeyDim);
        }
    }

    __aicore__ inline void ReadState(uint64_t address, LocalTensor<float> destination)
    {
        GlobalTensor<State> source;
        if (address % CopyBlockBytes == 0) {
            address += requestReadOffset_;
        }
        source.SetGlobalBuffer(reinterpret_cast<__gm__ State *>(address));
        TransferState<true>(source, destination, data_->rowsPerAiv);
    }

    template <bool Pack, bool WithBarrier = true>
    __aicore__ inline void CastState(LocalTensor<float> live, LocalTensor<bfloat16_t> packed)
    {
        constexpr uint32_t packedRowBlocks = PackedStateRowBytes / CopyBlockBytes;
        constexpr uint32_t lanes = KeyDim / 2;
        for (uint32_t col = 0; col < KeyDim; col += lanes) {
            if constexpr (Pack) {
                Cast(packed[col], live[col], RoundMode::CAST_RINT, lanes, A2A3Rows,
                     {1, 1, packedRowBlocks, StateRowBlocks});
            } else {
                Cast(live[col], packed[col], RoundMode::CAST_NONE, lanes, A2A3Rows,
                     {1, 1, StateRowBlocks, packedRowBlocks});
            }
        }
        if constexpr (WithBarrier) {
            PipeBarrier<PIPE_V>();
        }
    }

    struct Request {
        uint64_t record;
        int32_t source, tokens, destination, boundary, boundaryStep;
    };

    struct PrefetchPlan {
        Request item;
        StateLayout layout;
        uint64_t layer;
        uint64_t headBegin;
    };

    __aicore__ inline void SetRequestLayout(uint64_t layer, const Request &item, const StateLayout &layout)
    {
        layer_ = layer;
        stateLayout_ = layout;
        requestReadOffset_ = stateReadOffset_;
        if constexpr (std::is_same_v<State, bfloat16_t>) {
            requestWriteOffset_ = stateReadOffset_;
        } else {
            requestWriteOffset_ = item.boundary < 0 ? stateReadOffset_ : 0;
        }
        BindRecords(layer, item.record);
    }

    __aicore__ inline bool CanPrefetch(const Request &current, const PrefetchPlan &next) const
    {
        if (next.layout.base != stateLayout_.base) {
            const auto &st = data_->stride.state;
            const uint64_t denseHead = StateHeadElems;
            if (st[RowAxis] != KeyDim || st[HeadAxis] != denseHead || st[OuterAxis] < data_->heads * denseHead) {
                return false;
            }
            const uint64_t blockSpan = st[OuterAxis] * sizeof(State);
            const uint64_t headBytes = denseHead * sizeof(State);
            const uint64_t readBegin =
                next.layout.base + static_cast<uint64_t>(next.item.source) * blockSpan + next.headBegin * headBytes;
            const uint64_t finalBegin = StateAddress(current.destination, 0, 0);
            if (readBegin < finalBegin + blockSpan && finalBegin < readBegin + headBytes) {
                return false;
            }
            if (current.boundary >= 0) {
                const uint64_t boundaryBegin = StateAddress(current.boundary, 0, 0);
                if (readBegin < boundaryBegin + blockSpan && boundaryBegin < readBegin + headBytes) {
                    return false;
                }
            }
            return true;
        }
        return next.item.source != current.destination && next.item.source != current.boundary;
    }

    __aicore__ inline bool ReadRequest(uint64_t request, Request &item)
    {
        item.record = request;
        item.tokens = commitLens_[request * data_->requestPitch[1]];
        if (item.tokens <= 0 || static_cast<uint32_t>(item.tokens) > data_->cacheTokens) {
            return false;
        }
        item.source = stateIndices_[request * data_->requestPitch[0]];
        item.destination = finalIndices_[request * data_->requestPitch[2]];
        if (!ValidBlock(item.source) || !ValidBlock(item.destination)) {
            return false;
        }
        item.boundary = NoBoundary;
        item.boundaryStep = 0;
        if (!data_->alignMode) {
            return true;
        }
        const auto aligned = boundaryCommit_[request * data_->requestPitch[3]];
        if (aligned == 0) {
            return true;
        }
        if (aligned != item.tokens) {
            return false;
        }
        const auto target = boundaryIndices_[request * data_->requestPitch[4]];
        const auto cut = boundaryLens_[request * data_->requestPitch[5]];
        if (!ValidBlock(target) || cut <= 0 || cut > item.tokens) {
            return false;
        }
        if (target == item.destination) {
            return cut == item.tokens;
        }
        item.boundary = target;
        item.boundaryStep = cut;
        return true;
    }

    __aicore__ inline bool FetchRequest(uint64_t request, Request &item)
    {
        if (request == cachedReqId_) {
            item = cachedReq_;
            return true;
        }
        if (!ReadRequest(request, item)) {
            return false;
        }
        cachedReqId_ = request;
        cachedReq_ = item;
        return true;
    }

    __aicore__ inline void FinishStateLoad(LocalTensor<float> destination, uint32_t stateSlot)
    {
        SetFlag<HardEvent::MTE2_V>(mte2ToV_);
        WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
        if constexpr (std::is_same_v<State, bfloat16_t>) {
            CastState<false>(destination, PackedStateSlot(stateSlot));
        }
    }

    // 将已转成目标类型的状态块写回 GM，并按调用方要求同步写前依赖或等待写回完成。
    template <bool WaitForWrite = true, bool WaitForVector = true>
    __aicore__ inline void WriteState(int32_t block, uint64_t head, uint32_t rowStart, LocalTensor<State> source)
    {
        uint64_t address = StateAddress(block, head, rowStart);
        if (address % CopyBlockBytes == 0) {
            address += requestWriteOffset_;
        }
        GlobalTensor<State> destination;
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ State *>(address));
        if constexpr (WaitForVector) {
            SetFlag<HardEvent::V_MTE3>(vToMte3_);
            WaitFlag<HardEvent::V_MTE3>(vToMte3_);
        }
        TransferState<false>(destination, source, data_->rowsPerAiv);
        if constexpr (WaitForWrite) {
            SetFlag<HardEvent::MTE3_S>(mte3ToS_);
            WaitFlag<HardEvent::MTE3_S>(mte3ToS_);
        }
    }

    // 从独立 key 缓冲槽的 bank 错位偏移处取得 FP32 key 视图（BG 8）。
    __aicore__ inline LocalTensor<float> KeyCoefficient(uint32_t slot)
    {
        return (slot == 0 ? k0_ : k1_).Get<float>()[A2CoefficientOffset / sizeof(float)];
    }

    // g0_/g1_ 紧跟 6400B 的 k0_/k1_，基址天然落在 +256B (BG 8)，直接取得 FP32 decay 视图。
    __aicore__ inline LocalTensor<float> DecayCoefficient(uint32_t slot)
    {
        return (slot == 0 ? g0_ : g1_).Get<float>();
    }

    // 预取指定 token 范围的 key、decay（分槽定长偏移）以及当前 AIV 所负责行的 FP32 correction。
    __aicore__ inline void LoadBatch(uint64_t head, uint32_t tokenStart, uint32_t count, uint32_t slot,
                                     uint32_t rowStart)
    {
        auto key = KeyCoefficient(slot);
        auto gate = DecayCoefficient(slot);
        const auto correctionInput = slot == 0 ? c0_.Get<Correction>() : c1_.Get<Correction>();
        constexpr uint32_t maxElems = A2A3TokenTile * KeyDim;
        const auto keyInput = key[maxElems].template ReinterpretCast<bfloat16_t>();
        const auto decayInput = gate[maxElems].template ReinterpretCast<bfloat16_t>();
        const uint64_t keyHead = KeyHead(head);
        const auto &kSt = data_->stride.key;
        const auto &gSt = data_->stride.decay;
        const auto &cSt = data_->stride.correction;
        const uint64_t keyOffset = keyHead * kSt[HeadAxis] + static_cast<uint64_t>(tokenStart) * kSt[RowAxis];
        const uint64_t decayOffset = keyHead * gSt[HeadAxis] + static_cast<uint64_t>(tokenStart) * gSt[RowAxis];
        const uint64_t corrOffset =
            head * cSt[HeadAxis] + static_cast<uint64_t>(tokenStart) * cSt[RowAxis] + rowStart;
        GlobalTensor<Correction> corrSrc;
        corrSrc.SetGlobalBuffer(reinterpret_cast<__gm__ Correction *>(correctionBlockBase_) + corrOffset);
        const uint32_t elements = count * KeyDim;
        const bool keyAligned =
            (reinterpret_cast<uint64_t>(k_[keyOffset].GetPhyAddr()) & (CopyBlockBytes - 1ULL)) == 0ULL;
        const bool decayAligned =
            (reinterpret_cast<uint64_t>(g_[decayOffset].GetPhyAddr()) & (CopyBlockBytes - 1ULL)) == 0ULL;
        const bool corrAligned =
            (reinterpret_cast<uint64_t>(corrSrc.GetPhyAddr()) & (CopyBlockBytes - 1ULL)) == 0ULL;
        if (kSt[RowAxis] == KeyDim && keyAligned) {
            DataCopy(keyInput, k_[keyOffset], elements);
        } else {
            for (uint32_t t = 0; t < count; ++t) {
                TransferVector<true>(k_[keyOffset + static_cast<uint64_t>(t) * kSt[RowAxis]], keyInput[t * KeyDim],
                                     KeyDim);
            }
        }
        if (gSt[RowAxis] == KeyDim && decayAligned) {
            DataCopy(decayInput, g_[decayOffset], elements);
        } else {
            for (uint32_t t = 0; t < count; ++t) {
                TransferVector<true>(g_[decayOffset + static_cast<uint64_t>(t) * gSt[RowAxis]], decayInput[t * KeyDim],
                                     KeyDim);
            }
        }
        if (cSt[RowAxis] == ValueDim && corrAligned) {
            constexpr uint16_t rowBlocks = A2A3Rows * sizeof(Correction) / CopyBlockBytes;
            constexpr uint16_t gapBlocks = (ValueDim - A2A3Rows) * sizeof(Correction) / CopyBlockBytes;
            DataCopy(correctionInput, corrSrc, {static_cast<uint16_t>(count), rowBlocks, gapBlocks, 0});
        } else {
            for (uint32_t t = 0; t < count; ++t) {
                TransferVector<true>(corrSrc[static_cast<uint64_t>(t) * cSt[RowAxis]],
                                     correctionInput[t * A2A3Rows], A2A3Rows);
            }
        }
    }

    __aicore__ inline void DecodeBatch(uint32_t slot, uint32_t count)
    {
        auto key = KeyCoefficient(slot);
        auto gate = DecayCoefficient(slot);
        constexpr uint32_t maxElems = A2A3TokenTile * KeyDim;
        const uint32_t elements = count * KeyDim;
        Cast(key, key[maxElems].template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, elements);
        Cast(gate, gate[maxElems].template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, elements);
        // 等待两条系数转换完成后再读取 FP32 视图进行重放。
        PipeBarrier<PIPE_V>();
    }

    // 提交单个头的初始状态块和第一批系数的读入。
    __aicore__ inline void LoadHead(const Request &item, uint64_t head, uint32_t rowStart,
                                     uint32_t stateSlot, uint32_t inputSlot)
    {
        if constexpr (std::is_same_v<State, bfloat16_t>) {
            uint64_t addr = StateAddress(item.source, head, rowStart);
            if (addr % CopyBlockBytes == 0) {
                addr += requestReadOffset_;
            }
            GlobalTensor<State> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ State *>(addr));
            TransferState<true>(source, PackedStateSlot(stateSlot), data_->rowsPerAiv);
        } else {
            auto live = stateSlot == 0 ? state0_.Get<float>() : state1_.Get<float>();
            ReadState(StateAddress(item.source, head, rowStart), live);
        }
        const uint32_t tokens = static_cast<uint32_t>(item.tokens);
        const uint32_t count = tokens < data_->tokensPerSlot ? tokens : data_->tokensPerSlot;
        LoadBatch(head, 0, count, inputSlot, rowStart);
    }

    // 选取 BF16 双缓冲槽对应的紧凑输入半槽（仅作 MTE2 输入，与 final 写出解耦）。
    __aicore__ inline LocalTensor<State> PackedStateSlot(uint32_t slot)
    {
        return boundary_.Get<State>()[slot * data_->rowsPerAiv * KeyDim];
    }

    // 选取独立终态输出槽（FP32 为 64x544B 槽，BF16 为 64x256B 紧凑槽）。
    __aicore__ inline LocalTensor<State> FinalStateSlot(uint32_t slot)
    {
        return (slot == 0 ? final0_ : final1_).Get<State>();
    }

    // 选取 BF16 独立的 boundary 打包槽（全窗口常驻，与 final 写出解耦）。
    __aicore__ inline LocalTensor<State> BndPackedSlot(uint32_t slot)
    {
        return bndPacked_.Get<State>()[slot * data_->rowsPerAiv * KeyDim];
    }

    struct ConvCursor {
        __gm__ Conv *sourceBase;
        __gm__ Conv *finalBase;
        __gm__ Conv *boundaryBase;
        uint64_t channelStride;
        uint64_t tokenStride;
        uint32_t channel;
        uint32_t channelEnd;
        uint32_t begin;
        uint32_t prefix;
        uint32_t tokenTile;
        uint32_t maxChannels;
        uint32_t finalShift;
        uint32_t boundaryShift;
        uint32_t windowOffsetElems;
        uint32_t bulkSubElems;
        uint32_t offFinalByteOffset;
        uint32_t offBndByteOffset;
        bool hasBoundary;
        bool dstEqSrc;
        bool bndEqSrc;
        bool useBulk1D;
        bool isGeneralConv;
        bool inflight;
        uint32_t curChannel;
        uint32_t curCh;
        uint32_t curBegin;
        uint32_t curCount;

        __aicore__ inline bool HasMore() const
        {
            return channel < channelEnd;
        }
    };

    // 为短窗口的两个槽分配就绪和空闲事件，并将输入/终态/边界槽均标记为空闲。
    __aicore__ inline void InitShortHeadEvents()
    {
        for (uint32_t slot = 0; slot < 2; ++slot) {
            inputReady_[slot] = pipe_.AllocEventID<HardEvent::MTE2_V>();
            kgFree_[slot] = pipe_.AllocEventID<HardEvent::V_MTE2>();
            SetFlag<HardEvent::V_MTE2>(kgFree_[slot]);
            finalFree_[slot] = pipe_.AllocEventID<HardEvent::MTE3_V>();
            SetFlag<HardEvent::MTE3_V>(finalFree_[slot]);
            convReady_[slot] = pipe_.AllocEventID<HardEvent::MTE2_MTE3>();
            convFree_[slot] = pipe_.AllocEventID<HardEvent::MTE3_MTE2>();
            SetFlag<HardEvent::MTE3_MTE2>(convFree_[slot]);
            if constexpr (std::is_same_v<State, float>) {
                stateMte3Free_[slot] = pipe_.AllocEventID<HardEvent::MTE3_MTE2>();
            } else {
                bndPackedFree_[slot] = pipe_.AllocEventID<HardEvent::MTE3_V>();
                SetFlag<HardEvent::MTE3_V>(bndPackedFree_[slot]);
            }
        }
        convMte2V_ = pipe_.AllocEventID<HardEvent::MTE2_V>();
        convVMte3_ = pipe_.AllocEventID<HardEvent::V_MTE3>();
        convOffFree_ = pipe_.AllocEventID<HardEvent::V_S>();
        convSV_ = pipe_.AllocEventID<HardEvent::S_V>();
        vToMte3_ = pipe_.AllocEventID<HardEvent::V_MTE3>();
        mte2ToV_ = pipe_.AllocEventID<HardEvent::MTE2_V>();
        vToMte2_ = pipe_.AllocEventID<HardEvent::V_MTE2>();
        mte3ToS_ = pipe_.AllocEventID<HardEvent::MTE3_S>();
    }

    // 等待尚未完成的状态写回，再释放各槽对应的事件。
    __aicore__ inline void ReleaseShortHeadEvents()
    {
        for (uint32_t slot = 0; slot < 2; ++slot) {
            WaitFlag<HardEvent::V_MTE2>(kgFree_[slot]);
            pipe_.ReleaseEventID<HardEvent::V_MTE2>(kgFree_[slot]);
            pipe_.ReleaseEventID<HardEvent::MTE2_V>(inputReady_[slot]);
            WaitFlag<HardEvent::MTE3_V>(finalFree_[slot]);
            pipe_.ReleaseEventID<HardEvent::MTE3_V>(finalFree_[slot]);
            WaitFlag<HardEvent::MTE3_MTE2>(convFree_[slot]);
            pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(convFree_[slot]);
            pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(convReady_[slot]);
            if constexpr (std::is_same_v<State, float>) {
                if (stateMte3Pending_[slot]) {
                    WaitFlag<HardEvent::MTE3_MTE2>(stateMte3Free_[slot]);
                    stateMte3Pending_[slot] = false;
                }
                pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(stateMte3Free_[slot]);
            } else {
                WaitFlag<HardEvent::MTE3_V>(bndPackedFree_[slot]);
                pipe_.ReleaseEventID<HardEvent::MTE3_V>(bndPackedFree_[slot]);
            }
        }
        pipe_.ReleaseEventID<HardEvent::MTE2_V>(convMte2V_);
        pipe_.ReleaseEventID<HardEvent::V_MTE3>(convVMte3_);
        if (convOffPendingV_) {
            WaitFlag<HardEvent::V_S>(convOffFree_);
            convOffPendingV_ = false;
        }
        pipe_.ReleaseEventID<HardEvent::V_S>(convOffFree_);
        pipe_.ReleaseEventID<HardEvent::S_V>(convSV_);
        pipe_.ReleaseEventID<HardEvent::V_MTE3>(vToMte3_);
        pipe_.ReleaseEventID<HardEvent::MTE2_V>(mte2ToV_);
        pipe_.ReleaseEventID<HardEvent::V_MTE2>(vToMte2_);
        pipe_.ReleaseEventID<HardEvent::MTE3_S>(mte3ToS_);
    }

    // 合并装入单头的 State 与 commit 系数（4 路 MTE2 子通道并发聚合），消除分拆等待开销。
    __aicore__ inline void LoadShortHead(const Request &item, uint64_t head, uint32_t rowStart, uint32_t slot)
    {
        WaitFlag<HardEvent::V_MTE2>(kgFree_[slot]);
        if constexpr (std::is_same_v<State, float>) {
            if (stateMte3Pending_[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(stateMte3Free_[slot]);
                stateMte3Pending_[slot] = false;
            }
        }
        LoadHead(item, head, rowStart, slot, slot);
        SetFlag<HardEvent::MTE2_V>(inputReady_[slot]);
    }

    __aicore__ inline void PrefetchNextShortHead(const Request &item, uint64_t head, uint64_t headEnd,
                                                 uint32_t rowStart, uint32_t nextSlot, ConvCursor &convCursor,
                                                 const PrefetchPlan *prefetch)
    {
        if (head + 1 < headEnd) {
            LoadShortHead(item, head + 1, rowStart, nextSlot);
        } else if (prefetch != nullptr) {
            const auto currentLayout = stateLayout_;
            const uint64_t currentLayer = layer_;
            SetRequestLayout(prefetch->layer, prefetch->item, prefetch->layout);
            LoadShortHead(prefetch->item, prefetch->headBegin, rowStart, nextSlot);
            SetRequestLayout(currentLayer, item, currentLayout);
        }
        if (!convCursor.inflight && convCursor.HasMore()) {
            StepConvLoad(convCursor);
            if (convCursor.inflight && !convCursor.useBulk1D) {
                StepConvStore(convCursor);
            }
        }
    }

    // 去模板复制以减半热循环 I-Cache 体积；在已预热 I-Cache 下零气泡衔接 Head 0..N。
    __aicore__ inline void ReplayShortHead(const Request &item, uint64_t head, uint64_t headEnd, uint32_t rowStart,
                                           uint32_t slot, ConvCursor &convCursor, const PrefetchPlan *prefetch)
    {
        const uint32_t tokens = static_cast<uint32_t>(item.tokens);
        const uint32_t nextSlot = slot ^ 1U;
        WaitFlag<HardEvent::MTE2_V>(inputReady_[slot]);
        if constexpr (std::is_same_v<State, bfloat16_t>) {
            CastState<false, false>(state0_.Get<float>(), PackedStateSlot(slot));
        }
        DecodeBatch(slot, tokens);
        if constexpr (std::is_same_v<State, bfloat16_t>) {
            PrefetchNextShortHead(item, head, headEnd, rowStart, nextSlot, convCursor, prefetch);
        }
        auto key = KeyCoefficient(slot);
        auto gate = DecayCoefficient(slot);
        auto correction = slot == 0 ? c0_.Get<float>() : c1_.Get<float>();
        if constexpr (std::is_same_v<State, float>) {
            auto inState = slot == 0 ? state0_.Get<float>() : state1_.Get<float>();
            if (item.boundary >= 0) {
                ReplayShortFp32Snapshots(item, head, headEnd, rowStart, slot, nextSlot, inState, key, gate, correction,
                                         convCursor, prefetch);
                if (convCursor.inflight) {
                    StepConvStore(convCursor);
                }
                return;
            }
            auto finalOut = FinalStateSlot(slot);
            WaitFlag<HardEvent::MTE3_V>(finalFree_[slot]);
            ReplaySegment(finalOut, inState, key, gate, correction, 0, tokens);
            PrefetchNextShortHead(item, head, headEnd, rowStart, nextSlot, convCursor, prefetch);
            SetFlag<HardEvent::V_MTE2>(kgFree_[slot]);
            if (convCursor.inflight) {
                StepConvStore(convCursor);
            }
            WriteState<false>(item.destination, head, rowStart, finalOut);
            SetFlag<HardEvent::MTE3_V>(finalFree_[slot]);
        } else {
            auto live = state0_.Get<float>();
            const bool cutAtEnd = item.boundary >= 0 && static_cast<uint32_t>(item.boundaryStep) == tokens;
            if (cutAtEnd) {
                ReplaySegment(live, live, key, gate, correction, 0, tokens);
            } else {
                ReplayToken(live, key, gate, correction, 0, tokens, item.boundary, item.boundaryStep, head, rowStart,
                            slot);
            }
            SetFlag<HardEvent::V_MTE2>(kgFree_[slot]);
            if (convCursor.inflight) {
                StepConvStore(convCursor);
            }
            auto packedFinal = FinalStateSlot(slot);
            WaitFlag<HardEvent::MTE3_V>(finalFree_[slot]);
            CastState<true, true>(live, packedFinal);
            if (cutAtEnd) {
                WriteState<false>(item.boundary, head, rowStart, packedFinal);
                WriteState<false, false>(item.destination, head, rowStart, packedFinal);
            } else {
                WriteState<false>(item.destination, head, rowStart, packedFinal);
            }
            SetFlag<HardEvent::MTE3_V>(finalFree_[slot]);
        }
    }

    // 首头（及紧随的 Conv 搬入与提前 MTE3 写回）已在入口发出，循环内用单份实例交替消费双槽。
    __aicore__ inline void ReplayShortHeads(const Request &item, uint64_t headBegin, uint64_t headEnd,
                                            uint32_t rowStart, uint32_t firstSlot, ConvCursor &convCursor,
                                            const PrefetchPlan *prefetch)
    {
        uint32_t slot = firstSlot;
        for (uint64_t head = headBegin; head < headEnd; ++head) {
            ReplayShortHead(item, head, headEnd, rowStart, slot, convCursor, prefetch);
            slot ^= 1U;
        }
    }

    // 将长请求（tokens > 8）拆成多批 token 重放（独立 noinline 移出短窗热函数体，压缩 DirectCommit I-Cache 与栈帧）。
    __attribute__((noinline)) __aicore__ void ReplayHeads(uint64_t layer, const Request &item, uint64_t headBegin,
                                                          uint64_t headEnd, uint32_t rowStart, ConvCursor &convCursor)
    {
        layer_ = layer;
        const uint32_t tokens = static_cast<uint32_t>(item.tokens);
        const uint32_t firstStateSlot = 0;
        uint32_t inputSlot = firstStateSlot;
        WaitFlag<HardEvent::V_MTE2>(kgFree_[firstStateSlot]);
        if constexpr (std::is_same_v<State, float>) {
            if (stateMte3Pending_[firstStateSlot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(stateMte3Free_[firstStateSlot]);
                stateMte3Pending_[firstStateSlot] = false;
            }
        }
        LoadHead(item, headBegin, rowStart, firstStateSlot, inputSlot);
        StepConvLoad(convCursor);
        if (convCursor.inflight && !convCursor.useBulk1D) {
            StepConvStore(convCursor);
        }
        for (uint64_t head = headBegin; head < headEnd; ++head) {
            const uint32_t liveSlot = firstStateSlot ^ static_cast<uint32_t>((head - headBegin) & 1U);
            auto live = std::is_same_v<State, bfloat16_t> ? state0_.Get<float>()
                                                          : (liveSlot == 0 ? state0_.Get<float>() : state1_.Get<float>());
            FinishStateLoad(live, liveSlot);
            LocalTensor<float> finalBuf;
            LocalTensor<float> result = live;
            if constexpr (std::is_same_v<State, float>) {
                WaitFlag<HardEvent::MTE3_V>(finalFree_[liveSlot]);
                finalBuf = FinalStateSlot(liveSlot);
                result = item.boundary >= 0 ? live : finalBuf;
            }
            if (!convCursor.inflight) {
                StepConvLoad(convCursor);
                if (convCursor.inflight && !convCursor.useBulk1D) {
                    StepConvStore(convCursor);
                }
            }
            for (uint32_t start = 0; start < tokens;) {
                const uint32_t remaining = tokens - start;
                const uint32_t count = remaining < data_->tokensPerSlot ? remaining : data_->tokensPerSlot;
                const uint32_t nextStart = start + count;
                if (start != 0) {
                    SetFlag<HardEvent::MTE2_V>(mte2ToV_);
                    WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
                }
                const uint32_t nextSlot = inputSlot ^ 1U;
                if (nextStart < tokens) {
                    const uint32_t nextRemaining = tokens - nextStart;
                    const uint32_t nextCount = nextRemaining < data_->tokensPerSlot ? nextRemaining : data_->tokensPerSlot;
                    LoadBatch(head, nextStart, nextCount, nextSlot, rowStart);
                } else if (head + 1 < headEnd) {
                    const uint32_t nextStateSlot = liveSlot ^ 1U;
                    WaitFlag<HardEvent::V_MTE2>(kgFree_[nextStateSlot]);
                    if constexpr (std::is_same_v<State, float>) {
                        if (stateMte3Pending_[nextStateSlot]) {
                            WaitFlag<HardEvent::MTE3_MTE2>(stateMte3Free_[nextStateSlot]);
                            stateMte3Pending_[nextStateSlot] = false;
                        }
                    }
                    LoadHead(item, head + 1, rowStart, nextStateSlot, nextSlot);
                }
                DecodeBatch(inputSlot, count);
                auto key = KeyCoefficient(inputSlot);
                auto gate = DecayCoefficient(inputSlot);
                auto correction = inputSlot == 0 ? c0_.Get<float>() : c1_.Get<float>();
                if constexpr (std::is_same_v<State, float>) {
                    auto prev = (start == 0) ? live : result;
                    ReplayLongFp32Batch(result, prev, finalBuf, key, gate, correction, start, count, item);
                } else {
                    ReplayToken(live, key, gate, correction, start, count, item.boundary, item.boundaryStep, head,
                                rowStart, liveSlot);
                }
                SetFlag<HardEvent::V_MTE2>(vToMte2_);
                WaitFlag<HardEvent::V_MTE2>(vToMte2_);
                inputSlot = nextSlot;
                start = nextStart;
            }
            SetFlag<HardEvent::V_MTE2>(kgFree_[liveSlot]);
            StepConvStore(convCursor);
            if constexpr (std::is_same_v<State, float>) {
                if (item.boundary >= 0) {
                    WriteState<false>(item.boundary, head, rowStart, live);
                    WriteState<false, false>(item.destination, head, rowStart, result);
                    SetFlag<HardEvent::MTE3_MTE2>(stateMte3Free_[liveSlot]);
                    stateMte3Pending_[liveSlot] = true;
                    SetFlag<HardEvent::MTE3_V>(finalFree_[liveSlot]);
                } else {
                    WriteState<false>(item.destination, head, rowStart, finalBuf);
                    SetFlag<HardEvent::MTE3_V>(finalFree_[liveSlot]);
                }
            } else {
                auto packedFinal = FinalStateSlot(liveSlot);
                WaitFlag<HardEvent::MTE3_V>(finalFree_[liveSlot]);
                CastState<true, true>(live, packedFinal);
                WriteState<false>(item.destination, head, rowStart, packedFinal);
                SetFlag<HardEvent::MTE3_V>(finalFree_[liveSlot]);
            }
        }
        SetFlag<HardEvent::MTE3_S>(mte3ToS_);
        WaitFlag<HardEvent::MTE3_S>(mte3ToS_);
    }

    // 重放到接受前缀末尾时，将 BF16 边界状态转为紧凑格式。
    // 重放一批 token，到达接受前缀末尾时写出边界快照。
    __aicore__ inline void ReplayToken(LocalTensor<float> live, LocalTensor<float> key, LocalTensor<float> gate,
                                       LocalTensor<float> correction, uint32_t start, uint32_t count,
                                       int32_t boundary, uint32_t boundaryStep, uint64_t head, uint32_t rowStart,
                                       uint32_t stateSlot = 0)
    {
        const bool hasCut = boundary >= 0 && boundaryStep > start && boundaryStep - start <= count;
        if (!hasCut) {
            ReplaySegment(live, live, key, gate, correction, 0, count);
            return;
        }
        const uint32_t cut = boundaryStep - start;
        ReplaySegment(live, live, key, gate, correction, 0, cut);
        if constexpr (std::is_same_v<State, bfloat16_t>) {
            WaitFlag<HardEvent::MTE3_V>(bndPackedFree_[stateSlot]);
            auto packed = BndPackedSlot(stateSlot);
            CastState<true, true>(live, packed);
            WriteState<false>(boundary, head, rowStart, packed);
            SetFlag<HardEvent::MTE3_V>(bndPackedFree_[stateSlot]);
        } else {
            WriteState<false>(boundary, head, rowStart, live);
        }
        ReplaySegment(live, live, key, gate, correction, cut, count);
    }

    // 从后缀的第一个 token 开始，将 FP32 当前结果写到独立 finalBuf；live 保留边界值供后续写回。
    __aicore__ inline void ReplayLongFp32Batch(LocalTensor<float> &live, LocalTensor<float> previous,
                                              LocalTensor<float> finalBuf, LocalTensor<float> key,
                                              LocalTensor<float> gate, LocalTensor<float> correction,
                                              uint32_t start, uint32_t count, const Request &item)
    {
        const bool splitsHere = item.boundary >= 0 && item.boundaryStep >= start && item.boundaryStep < start + count;
        if (!splitsHere) {
            ReplaySegment(live, previous, key, gate, correction, 0, count);
            return;
        }
        const uint32_t cut = item.boundaryStep - start;
        if (cut > 0) {
            ReplaySegment(live, previous, key, gate, correction, 0, cut);
            ReplaySegment(finalBuf, live, key, gate, correction, cut, count);
        } else {
            ReplaySegment(finalBuf, previous, key, gate, correction, 0, count);
        }
        live = finalBuf;
    }

    // 在 UB 中用 inState 保留 FP32 边界状态并立刻异步发射 boundary MTE3，
    // 利用前缀向量与 boundary MTE3 已入队的执行窗口发起下一头 MTE2 预取，后缀重放写入独立双槽 final0_/final1_。
    __aicore__ inline void ReplayShortFp32Snapshots(const Request &item, uint64_t head, uint64_t headEnd,
                                                   uint32_t rowStart, uint32_t slot, uint32_t nextSlot,
                                                   LocalTensor<float> inState, LocalTensor<float> key,
                                                   LocalTensor<float> gate, LocalTensor<float> correction,
                                                   ConvCursor &convCursor, const PrefetchPlan *prefetch)
    {
        const uint32_t cut = static_cast<uint32_t>(item.boundaryStep);
        const uint32_t tokens = static_cast<uint32_t>(item.tokens);
        ReplaySegment(inState, inState, key, gate, correction, 0, cut);
        if (cut == tokens) {
            WriteState<false>(item.boundary, head, rowStart, inState);
            WriteState<false, false>(item.destination, head, rowStart, inState);
            SetFlag<HardEvent::MTE3_MTE2>(stateMte3Free_[slot]);
            stateMte3Pending_[slot] = true;
            PrefetchNextShortHead(item, head, headEnd, rowStart, nextSlot, convCursor, prefetch);
            SetFlag<HardEvent::V_MTE2>(kgFree_[slot]);
            return;
        }
        // 前缀算完立刻异步写出 boundary（只读 inState），紧接发起下一头预取，并与后缀写入 finalOut 并行重叠。
        WriteState<false>(item.boundary, head, rowStart, inState);
        SetFlag<HardEvent::MTE3_MTE2>(stateMte3Free_[slot]);
        stateMte3Pending_[slot] = true;
        PrefetchNextShortHead(item, head, headEnd, rowStart, nextSlot, convCursor, prefetch);
        auto finalOut = FinalStateSlot(slot);
        WaitFlag<HardEvent::MTE3_V>(finalFree_[slot]);
        ReplaySegment(finalOut, inState, key, gate, correction, cut, tokens);
        SetFlag<HardEvent::V_MTE2>(kgFree_[slot]);
        WriteState<false>(item.destination, head, rowStart, finalOut);
        SetFlag<HardEvent::MTE3_V>(finalFree_[slot]);
    }

    // 后缀累积衰减合并：将 [begin, end) 的 T 次整矩阵 VMUL 缩减为 1 次 VMUL + T 次 VMLA。
    __aicore__ inline void ReplaySegment(LocalTensor<float> live, LocalTensor<float> previous,
                                         LocalTensor<float> key, LocalTensor<float> gate,
                                         LocalTensor<float> correction, uint32_t begin, uint32_t end)
    {
        if (begin >= end) {
            return;
        }
        const uint32_t segLen = end - begin;
        if (segLen == 1) {
            ReplayOneToken(live, previous, key[begin * KeyDim], gate[begin * KeyDim],
                           correction[begin * data_->rowsPerAiv]);
            return;
        }
        // 先在 128 元素宽度上倒推 gate 后缀累积乘积，再一次性批量缩放 (segLen - 1) 个 token 的 key：
        // gate[t] <- prod_{j=t}^{end-1} gate[j]
        // key[t]  <- key[t] * gate[t+1]
        for (uint32_t t = end - 1; t > begin; --t) {
            const uint32_t prev = t - 1;
            Mul(gate[prev * KeyDim], gate[prev * KeyDim], gate[t * KeyDim], KeyDim);
            PipeBarrier<PIPE_V>();
        }
        Mul(key[begin * KeyDim], key[begin * KeyDim], gate[(begin + 1) * KeyDim], (segLen - 1) * KeyDim);
        auto scratch = scratch_.Get<float>();
        constexpr uint32_t floatsPerBlock = FloatsPerCopyBlock;
        constexpr uint32_t lanes = KeyDim / 2;
        constexpr uint8_t rowBlocks = StateRowBlocks;
        // ping/pong 两套 (bg8 给 col=0 避开 live[0], bg0 给 col=64 避开 live[64])，彻底消除 live vs rf bank 冲突
        auto rf0_c1 = scratch[0];                     // +0 B    (BG 0, 避开 live[64])
        auto rf0_c0 = scratch[576];                   // +2304 B (BG 8, 避开 live[0])
        auto rf1_c1 = scratch[1152];                  // +4608 B (BG 0, 避开 live[64])
        auto rf1_c0 = scratch[1728];                  // +6912 B (BG 8, 避开 live[0])
        const uint32_t rows = data_->rowsPerAiv;
        // 整段仅做 1 次 64x128 VMUL，同时与批量 key 缩放及首步 Brcb 共用一个 barrier
        Brcb(rf0_c0, correction[begin * rows], A2A3Rows / floatsPerBlock, {1, floatsPerBlock});
        Brcb(rf0_c1, correction[begin * rows], A2A3Rows / floatsPerBlock, {1, floatsPerBlock});
        auto totalDecay = gate[begin * KeyDim];
        for (uint32_t col = 0; col < KeyDim; col += lanes) {
            Mul(live[col], previous[col], totalDecay[col], lanes, A2A3Rows, {1, 1, 1, rowBlocks, rowBlocks, 0});
        }
        PipeBarrier<PIPE_V>();
        // 剥离尾步消除热循环内 if 分支，保证干净的硬件循环发射。
        for (uint32_t t = begin; t + 1 < end; ++t) {
            const uint32_t cur = (t - begin) & 1U;
            auto rf_c0 = cur == 0 ? rf0_c0 : rf1_c0;
            auto rf_c1 = cur == 0 ? rf0_c1 : rf1_c1;
            auto next_c0 = cur == 0 ? rf1_c0 : rf0_c0;
            auto next_c1 = cur == 0 ? rf1_c1 : rf0_c1;
            auto tk = key[t * KeyDim];
            MulAddDst(live[0], tk[0], rf_c0, lanes, A2A3Rows, {1, 1, 0, rowBlocks, 0, 1});
            MulAddDst(live[lanes], tk[lanes], rf_c1, lanes, A2A3Rows, {1, 1, 0, rowBlocks, 0, 1});
            Brcb(next_c0, correction[(t + 1) * rows], A2A3Rows / floatsPerBlock, {1, floatsPerBlock});
            Brcb(next_c1, correction[(t + 1) * rows], A2A3Rows / floatsPerBlock, {1, floatsPerBlock});
            PipeBarrier<PIPE_V>();
        }
        const uint32_t lastIdx = end - 1;
        const uint32_t lastCur = (lastIdx - begin) & 1U;
        auto lastRf0 = lastCur == 0 ? rf0_c0 : rf1_c0;
        auto lastRf1 = lastCur == 0 ? rf0_c1 : rf1_c1;
        auto lastTk = key[lastIdx * KeyDim];
        MulAddDst(live[0], lastTk[0], lastRf0, lanes, A2A3Rows, {1, 1, 0, rowBlocks, 0, 1});
        MulAddDst(live[lanes], lastTk[lanes], lastRf1, lanes, A2A3Rows, {1, 1, 0, rowBlocks, 0, 1});
        PipeBarrier<PIPE_V>();
    }

    // 对当前 AIV 负责的 FP32 状态行逐 key 衰减，再加上 correction 与 key 的外积。
    __aicore__ inline void ReplayOneToken(LocalTensor<float> live, LocalTensor<float> previous,
                                          LocalTensor<float> key, LocalTensor<float> gate,
                                          LocalTensor<float> correction)
    {
        auto scratch = scratch_.Get<float>();
        auto decay = gate;
        constexpr uint32_t floatsPerBlock = FloatsPerCopyBlock;
        constexpr uint32_t lanes = KeyDim / 2;
        constexpr uint8_t rowBlocks = StateRowBlocks;
        auto rf_c1 = scratch[0];
        auto rf_c0 = scratch[576];
        Brcb(rf_c0, correction, A2A3Rows / floatsPerBlock, {1, floatsPerBlock});
        Brcb(rf_c1, correction, A2A3Rows / floatsPerBlock, {1, floatsPerBlock});
        for (uint32_t col = 0; col < KeyDim; col += lanes) {
            Mul(live[col], previous[col], decay[col], lanes, A2A3Rows, {1, 1, 1, rowBlocks, rowBlocks, 0});
        }
        PipeBarrier<PIPE_V>();
        MulAddDst(live[0], key[0], rf_c0, lanes, A2A3Rows, {1, 1, 0, rowBlocks, 0, 1});
        MulAddDst(live[lanes], key[lanes], rf_c1, lanes, A2A3Rows, {1, 1, 0, rowBlocks, 0, 1});
        PipeBarrier<PIPE_V>();
    }

    // 卷积通道数为奇数时，第一个 AIV 多处理一个通道。
    __aicore__ inline uint32_t ChannelsPerAiv() const
    {
        return (data_->channels + 1) / 2;
    }

    __aicore__ inline void ComputeConvTile(uint32_t prefix, uint32_t windowCap, uint32_t &tokenTile,
                                           uint32_t &maxChannels) const
    {
        const uint32_t maxElems = windowCap / sizeof(Conv);
        tokenTile = prefix < maxElems ? prefix : maxElems;
        const uint32_t tileBytes = tokenTile * sizeof(Conv);
        const uint32_t alignedRowBytes = (tileBytes + CopyBlockBytes - 1) / CopyBlockBytes * CopyBlockBytes;
        uint32_t ch = windowCap / alignedRowBytes;
        if (ch == 0) {
            ch = 1;
        }
        if (ch > UINT16_MAX) {
            ch = UINT16_MAX;
        }
        maxChannels = ch;
    }

    __aicore__ inline uint32_t AlignChStep(uint32_t width) const
    {
        uint32_t g = 16U;
        uint32_t w = width;
        while (w != 0) {
            const uint32_t t = g % w;
            g = w;
            w = t;
        }
        return 16U / g;
    }

    __aicore__ inline void BuildGatherOffset(uint32_t offByteOffset, uint32_t maxCh, uint32_t width, uint32_t prefix,
                                             uint32_t shift, uint32_t tailBaseBytes)
    {
        auto offU32 = conv_.Get<uint32_t>()[offByteOffset / sizeof(uint32_t)];
        auto offPtr = reinterpret_cast<__ubuf__ uint32_t *>(offU32.GetPhyAddr());
        const uint32_t baseCh = maxCh < 8U ? maxCh : 8U;
        for (uint32_t c = 0; c < baseCh; ++c) {
            const uint32_t row = c * width;
            for (uint32_t j = 0; j < prefix; ++j) {
                offPtr[row + j] = (row + j + shift) * sizeof(Conv);
            }
            for (uint32_t j = prefix; j < width; ++j) {
                offPtr[row + j] = tailBaseBytes + (row + j) * sizeof(Conv);
            }
        }
        SetFlag<HardEvent::S_V>(convSV_);
        WaitFlag<HardEvent::S_V>(convSV_);
        auto offI32 = offU32.ReinterpretCast<int32_t>();
        uint32_t done = baseCh;
        while (done < maxCh) {
            const uint32_t rem = maxCh - done;
            const uint32_t step = done < rem ? done : rem;
            const int32_t delta = static_cast<int32_t>(done * width * sizeof(Conv));
            Adds(offI32[done * width], offI32, delta, step * width);
            PipeBarrier<PIPE_V>();
            done += step;
        }
    }

    __attribute__((noinline)) __aicore__ void InitBulkConvCursor(ConvCursor &c, uint32_t myChannels)
    {
        c.tokenTile = c.prefix;
        const uint32_t numOffs = c.hasBoundary ? 2U : 1U;
        const uint32_t numDataBufs = (!c.hasBoundary) ? (c.dstEqSrc ? 2U : 3U)
                                                      : ((c.dstEqSrc || c.bndEqSrc) ? 3U : 4U);
        const uint32_t bytesPerElem = numOffs * sizeof(uint32_t) + numDataBufs * sizeof(Conv);
        c.bulkSubElems = (ConvBufBytes / bytesPerElem) & ~15U;
        const uint32_t alignStep = AlignChStep(data_->history);
        uint32_t ch = c.bulkSubElems / data_->history;
        if (ch >= alignStep) {
            ch = (ch / alignStep) * alignStep;
        }
        if (ch == 0) {
            ch = 1;
        }
        c.maxChannels = ch;
        const uint32_t subBytes = c.bulkSubElems * sizeof(Conv);
        c.offFinalByteOffset = numDataBufs * subBytes;
        c.offBndByteOffset = c.offFinalByteOffset + c.bulkSubElems * sizeof(uint32_t);
        const uint32_t buildCh = myChannels < ch ? myChannels : ch;
        const uint32_t finalTailBase = c.dstEqSrc ? 0U : subBytes;
        const uint32_t bndTailBase = c.hasBoundary ? (c.bndEqSrc ? 0U : (c.dstEqSrc ? subBytes : 2U * subBytes)) : 0U;
        const bool reuseOff = convOffValid_ && cachedHasBnd_ == c.hasBoundary &&
                              cachedOffFinalByte_ == c.offFinalByteOffset &&
                              cachedOffBndByte_ == c.offBndByteOffset && cachedBuildCh_ >= buildCh &&
                              cachedFinalShift_ == c.finalShift && cachedBndShift_ == c.boundaryShift &&
                              cachedFinalTailBase_ == finalTailBase && cachedBndTailBase_ == bndTailBase;
        if (!reuseOff) {
            if (convOffPendingV_) {
                WaitFlag<HardEvent::V_S>(convOffFree_);
                convOffPendingV_ = false;
            }
            if (!convOffValid_ || prevOffByteOffset_ != c.offFinalByteOffset) {
                SetFlag<HardEvent::MTE3_S>(mte3ToS_);
                WaitFlag<HardEvent::MTE3_S>(mte3ToS_);
            }
            prevOffByteOffset_ = c.offFinalByteOffset;
            BuildGatherOffset(c.offFinalByteOffset, buildCh, data_->history, c.prefix, c.finalShift, finalTailBase);
            if (c.hasBoundary) {
                BuildGatherOffset(c.offBndByteOffset, buildCh, data_->history, c.prefix, c.boundaryShift, bndTailBase);
            }
            cachedHasBnd_ = c.hasBoundary;
            cachedOffFinalByte_ = c.offFinalByteOffset;
            cachedOffBndByte_ = c.offBndByteOffset;
            cachedBuildCh_ = buildCh;
            cachedFinalShift_ = c.finalShift;
            cachedBndShift_ = c.boundaryShift;
            cachedFinalTailBase_ = finalTailBase;
            cachedBndTailBase_ = bndTailBase;
            convOffValid_ = true;
        }
    }

    __aicore__ inline void InitConvCursor(ConvCursor &c, uint64_t layer, const Request &item, uint64_t lane,
                                          uint64_t headBegin, uint64_t headEnd)
    {
        const uint32_t alignStep = AlignChStep(data_->history);
        uint32_t gChBegin = 0U;
        uint32_t gChEnd = data_->channels;
        if (headBegin > 0ULL || headEnd < data_->heads) {
            if (static_cast<uint64_t>(data_->channels) >= 2ULL * data_->heads * alignStep) {
                gChBegin = headBegin == 0ULL
                    ? 0U
                    : static_cast<uint32_t>(((headBegin * data_->channels) / data_->heads / alignStep) * alignStep);
                gChEnd = headEnd >= data_->heads
                    ? data_->channels
                    : static_cast<uint32_t>(((headEnd * data_->channels) / data_->heads / alignStep) * alignStep);
            } else if (headBegin > 0ULL) {
                gChBegin = 0U;
                gChEnd = 0U;
            }
        }
        const uint32_t gTotal = gChEnd > gChBegin ? (gChEnd - gChBegin) : 0U;
        uint32_t lane0Ch = (gTotal + 1U) / 2U;
        if (gTotal >= 2U * alignStep) {
            lane0Ch = ((gTotal / 2U) / alignStep) * alignStep;
        }
        const uint32_t chBegin = lane == 0ULL ? gChBegin : (gChBegin + lane0Ch);
        const uint32_t chEnd = lane == 0ULL ? (gChBegin + lane0Ch) : gChEnd;
        auto layerBase = reinterpret_cast<__gm__ Conv *>(convTbl_[layer]);
        const uint64_t blockStride = data_->stride.conv[BlockAxis];
        const uint64_t channelStride = data_->stride.conv[ChannelAxis];
        const uint64_t tokenStride = data_->stride.conv[TokenAxis];
        c.sourceBase = layerBase + item.source * blockStride;
        c.finalBase = layerBase + item.destination * blockStride;
        c.boundaryBase = item.boundary >= 0 ? layerBase + item.boundary * blockStride : nullptr;
        c.channelStride = channelStride;
        c.tokenStride = tokenStride;
        c.channel = chBegin;
        c.channelEnd = chBegin < chEnd ? chEnd : chBegin;
        c.begin = 0;
        c.prefix = data_->history - data_->cacheTokens + 1;
        c.finalShift = static_cast<uint32_t>(item.tokens - 1);
        c.boundaryShift = item.boundary >= 0 ? static_cast<uint32_t>(item.boundaryStep - 1) : 0;
        c.hasBoundary = item.boundary >= 0;
        c.dstEqSrc = item.destination == item.source;
        c.bndEqSrc = c.hasBoundary && (item.boundary == item.source);
        c.windowOffsetElems = ConvBufBytes / (2 * sizeof(Conv));
        const uint32_t myChannels = c.channelEnd - c.channel;
        c.isGeneralConv = (tokenStride != 1ULL);
        c.useBulk1D = !c.isGeneralConv && (channelStride == data_->history) &&
                      (c.prefix * sizeof(Conv) < CopyBlockBytes) && (data_->history <= 32U) &&
                      (myChannels >= 16U);
        if (c.useBulk1D) {
            InitBulkConvCursor(c, myChannels);
        } else {
            if (convOffValid_) {
                if (convOffPendingV_) {
                    WaitFlag<HardEvent::V_S>(convOffFree_);
                    convOffPendingV_ = false;
                }
                convOffValid_ = false;
            }
            c.bulkSubElems = 0;
            c.offFinalByteOffset = 0;
            c.offBndByteOffset = 0;
            const uint32_t windowCap = c.hasBoundary ? (ConvBufBytes / 2) : ConvBufBytes;
            ComputeConvTile(c.prefix, windowCap, c.tokenTile, c.maxChannels);
        }
        c.inflight = false;
        c.curChannel = 0;
        c.curCh = 0;
        c.curBegin = 0;
        c.curCount = 0;
    }

    __aicore__ inline void FinishConvCursor(const ConvCursor &c)
    {
        if (c.useBulk1D) {
            if (convOffPendingV_) {
                WaitFlag<HardEvent::V_S>(convOffFree_);
            }
            SetFlag<HardEvent::V_S>(convOffFree_);
            convOffPendingV_ = true;
        }
    }

    template <bool Load>
    __aicore__ inline void TransferBulk1D(__gm__ Conv *gmBase, uint32_t channelBegin, uint32_t channels,
                                          uint32_t ubOffsetElems)
    {
        const uint32_t elems = channels * data_->history;
        const uint32_t bytes = elems * sizeof(Conv);
        __gm__ Conv *ptr = gmBase + static_cast<uint64_t>(channelBegin) * data_->history;
        auto ub = conv_.Get<Conv>()[ubOffsetElems];
        GlobalTensor<Conv> gm;
        gm.SetGlobalBuffer(ptr);
        const bool aligned = ((reinterpret_cast<uint64_t>(ptr) & (CopyBlockBytes - 1ULL)) == 0) &&
                             ((bytes & (CopyBlockBytes - 1U)) == 0);
        if constexpr (Load) {
            if (aligned) {
                DataCopy(ub, gm, elems);
            } else {
                DataCopyExtParams params{1, bytes, 0, 0, 0};
                DataCopyPad(ub, gm, params, {false, 0, 0, 0});
            }
        } else {
            if (aligned) {
                DataCopy(gm, ub, elems);
            } else {
                DataCopyExtParams params{1, bytes, 0, 0, 0};
                DataCopyPad(gm, ub, params);
            }
        }
    }

    __aicore__ inline void LoadBulkConv(const ConvCursor &c, uint32_t chBegin, uint32_t ch)
    {
        const uint32_t sub = c.bulkSubElems;
        TransferBulk1D<true>(c.sourceBase, chBegin, ch, 0);
        if (!c.hasBoundary) {
            if (!c.dstEqSrc) {
                TransferBulk1D<true>(c.finalBase, chBegin, ch, sub);
            }
        } else if (c.dstEqSrc) {
            TransferBulk1D<true>(c.boundaryBase, chBegin, ch, sub);
        } else if (c.bndEqSrc) {
            TransferBulk1D<true>(c.finalBase, chBegin, ch, sub);
        } else {
            TransferBulk1D<true>(c.finalBase, chBegin, ch, sub);
            TransferBulk1D<true>(c.boundaryBase, chBegin, ch, 2 * sub);
        }
    }

    __aicore__ inline void GatherBulkConv(const ConvCursor &c, uint32_t ch)
    {
        const uint32_t sub = c.bulkSubElems;
        const uint32_t elems = ch * data_->history;
        auto buf0 = conv_.Get<Conv>();
        auto offFinal = conv_.Get<uint32_t>()[c.offFinalByteOffset / sizeof(uint32_t)];
        if (!c.hasBoundary) {
            const uint32_t outOff = c.dstEqSrc ? sub : (2 * sub);
            Gather(buf0[outOff], buf0, offFinal, 0U, elems);
        } else {
            auto offBnd = conv_.Get<uint32_t>()[c.offBndByteOffset / sizeof(uint32_t)];
            if (c.dstEqSrc) {
                Gather(buf0[2 * sub], buf0, offBnd, 0U, elems);
                PipeBarrier<PIPE_V>();
                Gather(buf0[sub], buf0, offFinal, 0U, elems);
            } else if (c.bndEqSrc) {
                Gather(buf0[2 * sub], buf0, offFinal, 0U, elems);
                PipeBarrier<PIPE_V>();
                Gather(buf0[sub], buf0, offBnd, 0U, elems);
            } else {
                Gather(buf0[3 * sub], buf0, offFinal, 0U, elems);
                PipeBarrier<PIPE_V>();
                Gather(buf0[sub], buf0, offBnd, 0U, elems);
            }
        }
    }

    __aicore__ inline void StoreBulkConv(const ConvCursor &c, uint32_t chBegin, uint32_t ch)
    {
        const uint32_t sub = c.bulkSubElems;
        if (!c.hasBoundary) {
            TransferBulk1D<false>(c.finalBase, chBegin, ch, c.dstEqSrc ? sub : (2 * sub));
        } else if (c.dstEqSrc) {
            TransferBulk1D<false>(c.boundaryBase, chBegin, ch, 2 * sub);
            TransferBulk1D<false>(c.finalBase, chBegin, ch, sub);
        } else if (c.bndEqSrc) {
            TransferBulk1D<false>(c.finalBase, chBegin, ch, 2 * sub);
            TransferBulk1D<false>(c.boundaryBase, chBegin, ch, sub);
        } else {
            TransferBulk1D<false>(c.boundaryBase, chBegin, ch, sub);
            TransferBulk1D<false>(c.finalBase, chBegin, ch, 3 * sub);
        }
    }

    __aicore__ inline void LoadConvChunk(__gm__ Conv *source, uint64_t channelStride, uint32_t shift, uint32_t begin,
                                         uint32_t count, uint32_t channelBegin, uint32_t channels,
                                         uint32_t ubOffsetElems)
    {
        auto ub = conv_.Get<Conv>()[ubOffsetElems];
        const uint32_t bytes = count * sizeof(Conv);
        if (channels == 1U || (channelStride >= count && (channelStride - count) <= UINT32_MAX / sizeof(Conv))) {
            const uint32_t gap =
                channels == 1U ? 0U : static_cast<uint32_t>((channelStride - count) * sizeof(Conv));
            const uint64_t offset = static_cast<uint64_t>(channelBegin) * channelStride + begin + shift;
            GlobalTensor<Conv> src;
            src.SetGlobalBuffer(source + offset);
            DataCopyExtParams params{static_cast<uint16_t>(channels), bytes, gap, 0, 0};
            DataCopyPad(ub, src, params, {false, 0, 0, 0});
            return;
        }
        const uint32_t rowPitch =
            ((bytes + CopyBlockBytes - 1U) / CopyBlockBytes * CopyBlockBytes) / sizeof(Conv);
        DataCopyExtParams single{1, bytes, 0, 0, 0};
        for (uint32_t ch = 0; ch < channels; ++ch) {
            const uint64_t offset = static_cast<uint64_t>(channelBegin + ch) * channelStride + begin + shift;
            GlobalTensor<Conv> src;
            src.SetGlobalBuffer(source + offset);
            DataCopyPad(ub[ch * rowPitch], src, single, {false, 0, 0, 0});
        }
    }

    __aicore__ inline void StoreConvChunk(__gm__ Conv *destination, uint64_t channelStride, uint32_t begin,
                                          uint32_t count, uint32_t channelBegin, uint32_t channels,
                                          uint32_t ubOffsetElems)
    {
        auto ub = conv_.Get<Conv>()[ubOffsetElems];
        const uint32_t bytes = count * sizeof(Conv);
        if (channels == 1U || (channelStride >= count && (channelStride - count) <= UINT32_MAX / sizeof(Conv))) {
            const uint32_t gap =
                channels == 1U ? 0U : static_cast<uint32_t>((channelStride - count) * sizeof(Conv));
            const uint64_t offset = static_cast<uint64_t>(channelBegin) * channelStride + begin;
            GlobalTensor<Conv> dst;
            dst.SetGlobalBuffer(destination + offset);
            DataCopyExtParams params{static_cast<uint16_t>(channels), bytes, 0, gap, 0};
            DataCopyPad(dst, ub, params);
            return;
        }
        const uint32_t rowPitch =
            ((bytes + CopyBlockBytes - 1U) / CopyBlockBytes * CopyBlockBytes) / sizeof(Conv);
        DataCopyExtParams single{1, bytes, 0, 0, 0};
        for (uint32_t ch = 0; ch < channels; ++ch) {
            const uint64_t offset = static_cast<uint64_t>(channelBegin + ch) * channelStride + begin;
            GlobalTensor<Conv> dst;
            dst.SetGlobalBuffer(destination + offset);
            DataCopyPad(dst, ub[ch * rowPitch], single);
        }
    }

    __attribute__((noinline)) __aicore__ void StepBulkConvLoad(const ConvCursor &c)
    {
        LoadBulkConv(c, c.curChannel, c.curCh);
        SetFlag<HardEvent::MTE2_V>(convMte2V_);
    }

    __attribute__((noinline)) __aicore__ void StepBulkConvStore(const ConvCursor &c)
    {
        WaitFlag<HardEvent::MTE2_V>(convMte2V_);
        GatherBulkConv(c, c.curCh);
        SetFlag<HardEvent::V_MTE3>(convVMte3_);
        WaitFlag<HardEvent::V_MTE3>(convVMte3_);
        StoreBulkConv(c, c.curChannel, c.curCh);
        SetFlag<HardEvent::MTE3_MTE2>(convFree_[0]);
    }

    __aicore__ inline void StepConvLoad(ConvCursor &c)
    {
        if (c.isGeneralConv || c.channel >= c.channelEnd) {
            return;
        }
        const uint32_t remC = c.channelEnd - c.channel;
        const uint32_t ch = c.maxChannels < remC ? c.maxChannels : remC;
        const uint32_t remT = c.prefix - c.begin;
        const uint32_t count = c.tokenTile < remT ? c.tokenTile : remT;
        c.curChannel = c.channel;
        c.curCh = ch;
        c.curBegin = c.begin;
        c.curCount = count;
        c.inflight = true;
        c.begin += count;
        if (c.begin >= c.prefix) {
            c.begin = 0;
            c.channel += ch;
        }
        WaitFlag<HardEvent::MTE3_MTE2>(convFree_[0]);
        if (c.useBulk1D) {
            StepBulkConvLoad(c);
        } else {
            LoadConvChunk(c.sourceBase, c.channelStride, c.finalShift, c.curBegin, c.curCount, c.curChannel, c.curCh,
                          0);
            if (c.hasBoundary) {
                LoadConvChunk(c.sourceBase, c.channelStride, c.boundaryShift, c.curBegin, c.curCount, c.curChannel,
                              c.curCh, c.windowOffsetElems);
            }
            SetFlag<HardEvent::MTE2_MTE3>(convReady_[0]);
        }
    }

    __aicore__ inline void StepConvStore(ConvCursor &c)
    {
        if (!c.inflight) {
            return;
        }
        if (c.useBulk1D) {
            StepBulkConvStore(c);
        } else {
            WaitFlag<HardEvent::MTE2_MTE3>(convReady_[0]);
            if (c.hasBoundary) {
                StoreConvChunk(c.boundaryBase, c.channelStride, c.curBegin, c.curCount, c.curChannel, c.curCh,
                               c.windowOffsetElems);
            }
            StoreConvChunk(c.finalBase, c.channelStride, c.curBegin, c.curCount, c.curChannel, c.curCh, 0);
            SetFlag<HardEvent::MTE3_MTE2>(convFree_[0]);
        }
        c.inflight = false;
    }

    __aicore__ inline bool PopConvChunk(ConvCursor &c, uint32_t maxChannels, uint32_t tokenTile,
                                        uint32_t &outChBegin, uint32_t &outCh, uint32_t &outBegin,
                                        uint32_t &outCount) const
    {
        if (c.channel >= c.channelEnd) {
            return false;
        }
        const uint32_t remC = c.channelEnd - c.channel;
        outCh = maxChannels < remC ? maxChannels : remC;
        const uint32_t remT = c.prefix - c.begin;
        outCount = tokenTile < remT ? tokenTile : remT;
        outChBegin = c.channel;
        outBegin = c.begin;
        c.begin += outCount;
        if (c.begin >= c.prefix) {
            c.begin = 0;
            c.channel += outCh;
        }
        return true;
    }

    // 通用卷积窗口回退路径：支持 PWC（channelStride == 1）与任意非连续步长，原地写回顺序严格安全。
    __attribute__((noinline)) __aicore__ void CopyGeneralConvWindow(
        __gm__ Conv *source, __gm__ Conv *destination, uint64_t channelStride, uint64_t tokenStride,
        uint32_t sourceBegin, uint32_t begin, uint32_t count, uint32_t channelBegin, uint32_t channels)
    {
        auto temp = conv_.Get<Conv>();
        constexpr uint32_t elemBytes = sizeof(Conv);
        GlobalTensor<Conv> src, dst;
        if (channelStride == 1ULL) {
            const uint32_t bytes = channels * elemBytes;
            const uint32_t rowPitch =
                ((bytes + CopyBlockBytes - 1U) / CopyBlockBytes * CopyBlockBytes) / elemBytes;
            DataCopyExtParams params{1, bytes, 0, 0, 0};
            src.SetGlobalBuffer(source + channelBegin + static_cast<uint64_t>(sourceBegin + begin) * tokenStride);
            dst.SetGlobalBuffer(destination + channelBegin + static_cast<uint64_t>(begin) * tokenStride);
            for (uint32_t t = 0; t < count; ++t) {
                DataCopyPad(temp[t * rowPitch], src[static_cast<uint64_t>(t) * tokenStride], params, {false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_MTE3>(convReady_[0]);
            WaitFlag<HardEvent::MTE2_MTE3>(convReady_[0]);
            for (uint32_t t = 0; t < count; ++t) {
                DataCopyPad(dst[static_cast<uint64_t>(t) * tokenStride], temp[t * rowPitch], params);
            }
            SetFlag<HardEvent::MTE3_MTE2>(convFree_[0]);
            WaitFlag<HardEvent::MTE3_MTE2>(convFree_[0]);
            return;
        }
        constexpr uint32_t slotStride = CopyBlockBytes / elemBytes;
        for (uint32_t ch = 0; ch < channels; ++ch) {
            const uint64_t chOff = static_cast<uint64_t>(channelBegin + ch) * channelStride;
            for (uint32_t t = 0; t < count; ++t) {
                src.SetGlobalBuffer(source + chOff + static_cast<uint64_t>(sourceBegin + begin + t) * tokenStride);
                TransferVector<true>(src, temp[(ch * count + t) * slotStride], 1U);
            }
        }
        SetFlag<HardEvent::MTE2_MTE3>(convReady_[0]);
        WaitFlag<HardEvent::MTE2_MTE3>(convReady_[0]);
        for (uint32_t ch = 0; ch < channels; ++ch) {
            const uint64_t chOff = static_cast<uint64_t>(channelBegin + ch) * channelStride;
            for (uint32_t t = 0; t < count; ++t) {
                dst.SetGlobalBuffer(destination + chOff + static_cast<uint64_t>(begin + t) * tokenStride);
                TransferVector<false>(dst, temp[(ch * count + t) * slotStride], 1U);
            }
        }
        SetFlag<HardEvent::MTE3_MTE2>(convFree_[0]);
        WaitFlag<HardEvent::MTE3_MTE2>(convFree_[0]);
    }

    __attribute__((noinline)) __aicore__ void DrainGeneralConv(ConvCursor &c)
    {
        WaitFlag<HardEvent::MTE3_MTE2>(convFree_[0]);
        const uint32_t channelTile = (c.channelStride == 1ULL) ? 64U : 8U;
        const uint32_t maxSlots = ConvBufBytes / CopyBlockBytes;
        const uint32_t tokenTile = (c.channelStride == 1ULL)
            ? (ConvBufBytes / (((channelTile * sizeof(Conv) + CopyBlockBytes - 1U) / CopyBlockBytes) * CopyBlockBytes))
            : (maxSlots / channelTile);
        const uint32_t safeTokenTile = tokenTile > 0U ? tokenTile : 1U;
        for (uint32_t ch = c.channel; ch < c.channelEnd; ch += channelTile) {
            const uint32_t remC = c.channelEnd - ch;
            const uint32_t chCount = channelTile < remC ? channelTile : remC;
            for (uint32_t begin = 0; begin < c.prefix; begin += safeTokenTile) {
                const uint32_t remT = c.prefix - begin;
                const uint32_t count = safeTokenTile < remT ? safeTokenTile : remT;
                if (c.dstEqSrc && c.hasBoundary) {
                    CopyGeneralConvWindow(c.sourceBase, c.boundaryBase, c.channelStride, c.tokenStride,
                                          c.boundaryShift, begin, count, ch, chCount);
                    CopyGeneralConvWindow(c.sourceBase, c.finalBase, c.channelStride, c.tokenStride,
                                          c.finalShift, begin, count, ch, chCount);
                } else {
                    CopyGeneralConvWindow(c.sourceBase, c.finalBase, c.channelStride, c.tokenStride,
                                          c.finalShift, begin, count, ch, chCount);
                    if (c.hasBoundary) {
                        CopyGeneralConvWindow(c.sourceBase, c.boundaryBase, c.channelStride, c.tokenStride,
                                              c.boundaryShift, begin, count, ch, chCount);
                    }
                }
            }
        }
        c.channel = c.channelEnd;
        SetFlag<HardEvent::MTE3_MTE2>(convFree_[0]);
    }

    __attribute__((noinline)) __aicore__ void DrainConv(ConvCursor &c)
    {
        if (c.isGeneralConv) {
            DrainGeneralConv(c);
            return;
        }
        if (c.useBulk1D) {
            uint32_t chBegin = 0, ch = 0, begin = 0, count = 0;
            while (PopConvChunk(c, c.maxChannels, c.prefix, chBegin, ch, begin, count)) {
                WaitFlag<HardEvent::MTE3_MTE2>(convFree_[0]);
                LoadBulkConv(c, chBegin, ch);
                SetFlag<HardEvent::MTE2_V>(convMte2V_);
                WaitFlag<HardEvent::MTE2_V>(convMte2V_);
                GatherBulkConv(c, ch);
                SetFlag<HardEvent::V_MTE3>(convVMte3_);
                WaitFlag<HardEvent::V_MTE3>(convVMte3_);
                StoreBulkConv(c, chBegin, ch);
                SetFlag<HardEvent::MTE3_MTE2>(convFree_[0]);
            }
            return;
        }

        constexpr uint32_t halfElems = ConvBufBytes / (2 * sizeof(Conv));
        constexpr uint32_t quarterElems = ConvBufBytes / (4 * sizeof(Conv));
        const uint32_t ppWindowCap = c.hasBoundary ? (ConvBufBytes / 4) : (ConvBufBytes / 2);
        uint32_t ppTokenTile = 0;
        uint32_t ppMaxChannels = 0;
        ComputeConvTile(c.prefix, ppWindowCap, ppTokenTile, ppMaxChannels);

        uint32_t curChBegin = 0, curCh = 0, curBegin = 0, curCount = 0;
        if (!PopConvChunk(c, ppMaxChannels, ppTokenTile, curChBegin, curCh, curBegin, curCount)) {
            return;
        }
        WaitFlag<HardEvent::MTE3_MTE2>(convFree_[0]);
        LoadConvChunk(c.sourceBase, c.channelStride, c.finalShift, curBegin, curCount, curChBegin, curCh, 0);
        if (c.hasBoundary) {
            LoadConvChunk(c.sourceBase, c.channelStride, c.boundaryShift, curBegin, curCount, curChBegin, curCh,
                          quarterElems);
        }
        SetFlag<HardEvent::MTE2_MTE3>(convReady_[0]);

        uint32_t pp = 0;
        bool usedSlot1 = false;
        uint32_t nextChBegin = 0, nextCh = 0, nextBegin = 0, nextCount = 0;
        while (PopConvChunk(c, ppMaxChannels, ppTokenTile, nextChBegin, nextCh, nextBegin, nextCount)) {
            const uint32_t nextPp = pp ^ 1U;
            usedSlot1 = true;
            const uint32_t nextBase = nextPp * halfElems;
            WaitFlag<HardEvent::MTE3_MTE2>(convFree_[nextPp]);
            LoadConvChunk(c.sourceBase, c.channelStride, c.finalShift, nextBegin, nextCount, nextChBegin, nextCh,
                          nextBase);
            if (c.hasBoundary) {
                LoadConvChunk(c.sourceBase, c.channelStride, c.boundaryShift, nextBegin, nextCount, nextChBegin,
                              nextCh, nextBase + quarterElems);
            }
            SetFlag<HardEvent::MTE2_MTE3>(convReady_[nextPp]);

            const uint32_t curBase = pp * halfElems;
            WaitFlag<HardEvent::MTE2_MTE3>(convReady_[pp]);
            if (c.hasBoundary) {
                StoreConvChunk(c.boundaryBase, c.channelStride, curBegin, curCount, curChBegin, curCh,
                               curBase + quarterElems);
            }
            StoreConvChunk(c.finalBase, c.channelStride, curBegin, curCount, curChBegin, curCh, curBase);
            SetFlag<HardEvent::MTE3_MTE2>(convFree_[pp]);

            curChBegin = nextChBegin;
            curCh = nextCh;
            curBegin = nextBegin;
            curCount = nextCount;
            pp = nextPp;
        }

        const uint32_t lastBase = pp * halfElems;
        WaitFlag<HardEvent::MTE2_MTE3>(convReady_[pp]);
        if (c.hasBoundary) {
            StoreConvChunk(c.boundaryBase, c.channelStride, curBegin, curCount, curChBegin, curCh,
                           lastBase + quarterElems);
        }
        StoreConvChunk(c.finalBase, c.channelStride, curBegin, curCount, curChBegin, curCh, lastBase);
        SetFlag<HardEvent::MTE3_MTE2>(convFree_[pp]);

        if (usedSlot1) {
            WaitFlag<HardEvent::MTE3_MTE2>(convFree_[1]);
            SetFlag<HardEvent::MTE3_MTE2>(convFree_[1]);
        }
    }

    StateLayout stateLayout_;
    const CommitTiling *data_;
    uint64_t layer_;
    uint64_t group_;
    uint64_t groupWorkCount_;
    uint64_t groupStartStep_;
    uint64_t activeWorkCount_;
    uint32_t activeCount_;
    bool useCompactSchedule_;
    bool useHeadSplit_;
    bool useDirectHeadSplit_;
    uint16_t activeRequests_[MaxCompactRequests];
    Request cachedReq_;
    uint64_t cachedReqId_;
    uint64_t correctionBlockBase_;
    TPipe pipe_;
    TEventID inputReady_[2];
    TEventID kgFree_[2];
    TEventID finalFree_[2];
    TEventID stateMte3Free_[2];
    TEventID bndPackedFree_[2];
    bool stateMte3Pending_[2];
    TEventID vToMte3_;
    TEventID mte2ToV_;
    TEventID vToMte2_;
    TEventID mte3ToS_;
    TEventID convReady_[2];
    TEventID convFree_[2];
    TEventID convMte2V_;
    TEventID convVMte3_;
    TEventID convOffFree_;
    TEventID convSV_;
    uint32_t prevOffByteOffset_;
    bool convOffValid_;
    bool convOffPendingV_;
    bool cachedHasBnd_;
    uint32_t cachedOffFinalByte_;
    uint32_t cachedOffBndByte_;
    uint32_t cachedBuildCh_;
    uint32_t cachedFinalShift_;
    uint32_t cachedBndShift_;
    uint32_t cachedFinalTailBase_;
    uint32_t cachedBndTailBase_;
    TBuf<TPosition::VECCALC> state0_, state1_, final0_, final1_, boundary_, bndPacked_, k0_, g0_, c0_, k1_, g1_, c1_;
    TBuf<TPosition::VECCALC> scratch_, conv_;
    __gm__ const uint64_t *stateTbl_;
    __gm__ const uint64_t *corrTbl_;
    __gm__ const uint64_t *convTbl_;
    __gm__ const uint64_t *keyTbl_;
    __gm__ const uint64_t *decayTbl_;
    GlobalTensor<Key> k_;
    GlobalTensor<Decay> g_;
    __gm__ const int32_t *boundaryCommit_;
    __gm__ const int32_t *stateIndices_;
    __gm__ const int32_t *commitLens_;
    __gm__ const int32_t *finalIndices_;
    __gm__ const int32_t *boundaryIndices_;
    __gm__ const int32_t *boundaryLens_;
    uint64_t stateReadOffset_;
    uint64_t requestReadOffset_;
    uint64_t requestWriteOffset_;
};
} // 命名空间 KdaRecoverssm
