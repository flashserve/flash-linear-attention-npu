// A5 使用基于寄存器的向量函数重放整头状态，并压缩卷积历史。

#pragma once

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "../kda_recoverssm_strided_io.h"
#include "../kda_recoverssm_commit_compact_fused_tiling.h"

namespace KdaRecoverssm
{
namespace ReplayVector
{
using namespace AscendC::Reg;
constexpr uint16_t Lanes = 64;
static_assert(KeyDim == 2 * Lanes);
constexpr CastTrait ToBf16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                              AscendC::RoundMode::CAST_RINT};

constexpr CastTrait ToFloat = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                               AscendC::RoundMode::CAST_NONE};

// 每组状态行在寄存器内连续重放，批内 token 之间不读写 UB 工作状态。
constexpr uint16_t RegisterRows = 4;
static_assert(RowsPerAiv % RegisterRows == 0);
using RowGroup = RegTensor<float>[RegisterRows];

// statePool_（2 槽）专用于只读输入状态，finalPool_（2 槽）专用于终态输出，boundaryPool_（2 槽）专用于 boundary 快照；
// 输入状态槽在 VF 结束后立刻通过 Mutex::Unlock<PIPE_V> 释放，与 MTE3 写回完全解耦。
// 外层保留 (half=0/1, row=0..60 step 4) 仿射双层循环以确保编译器保持 colOff 不变量与地址自增，
// 拆掉 range 环与 token 内 4 行 i 环（5 层降为 3 层），并用独立 factor 寄存器保持 4 行流水并行与零溢出。
template <bool PackedInput, bool PackedOutput, bool Capture, bool HasSuffix, typename State>
__simd_vf__ inline void UpdateStateBatch(__ubuf__ float *stateIn,
                                         __ubuf__ bfloat16_t *__restrict__ keyBf16,
                                         __ubuf__ bfloat16_t *__restrict__ gateBf16,
                                         __ubuf__ float *__restrict__ correction, __ubuf__ State *__restrict__ snapshot,
                                         uint64_t packedMeta)
{
    static_assert(RegisterRows == 4);
    const int32_t outByteDelta = static_cast<int32_t>(static_cast<uint32_t>(packedMeta >> 32));
    auto *stateOut =
        reinterpret_cast<__ubuf__ float *>(reinterpret_cast<__ubuf__ uint8_t *>(stateIn) + outByteDelta);
    const uint16_t prefixCount = static_cast<uint16_t>(packedMeta & 0xFFFFU);
    const uint16_t suffixCount = static_cast<uint16_t>((packedMeta >> 16) & 0xFFFFU);
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
#pragma unroll 1
    for (uint16_t half = 0; half < 2; ++half) {
        const uint16_t colOff = half * Lanes;
#pragma unroll 1
        for (uint16_t row = 0; row < RowsPerAiv; row += RegisterRows) {
            RowGroup acc;
            RegTensor<bfloat16_t> packed;
#pragma unroll
            for (uint16_t i = 0; i < RegisterRows; ++i) {
                if constexpr (PackedInput) {
                    auto *inPtr = reinterpret_cast<__ubuf__ State *>(stateIn) + (row + i) * KeyDim + colOff;
                    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, inPtr);
                    Cast<float, bfloat16_t, ToFloat>(acc[i], packed, mask);
                } else {
                    auto *inPtr = stateIn + (row + i) * A5StateRowFloats + colOff;
                    LoadAlign(acc[i], inPtr);
                }
            }
            auto *__restrict__ gPtr = gateBf16 + colOff;
            auto *__restrict__ kPtr = keyBf16 + colOff;
            auto *__restrict__ cPtr = correction + row;
#pragma unroll 1
            for (uint16_t t = 0; t < prefixCount; ++t) {
                RegTensor<bfloat16_t> p0;
                RegTensor<bfloat16_t> p1;
                RegTensor<float> gateVec;
                RegTensor<float> keyVec;
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(p0, gPtr);
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(p1, kPtr);
                Cast<float, bfloat16_t, ToFloat>(gateVec, p0, mask);
                Cast<float, bfloat16_t, ToFloat>(keyVec, p1, mask);
                RegTensor<float> f0;
                RegTensor<float> f1;
                RegTensor<float> f2;
                RegTensor<float> f3;
                LoadAlign<float, LoadDist::DIST_BRC_B32>(f0, cPtr + 0);
                Mul(acc[0], acc[0], gateVec, mask);
                MulAddDst(acc[0], f0, keyVec, mask);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(f1, cPtr + 1);
                Mul(acc[1], acc[1], gateVec, mask);
                MulAddDst(acc[1], f1, keyVec, mask);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(f2, cPtr + 2);
                Mul(acc[2], acc[2], gateVec, mask);
                MulAddDst(acc[2], f2, keyVec, mask);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(f3, cPtr + 3);
                Mul(acc[3], acc[3], gateVec, mask);
                MulAddDst(acc[3], f3, keyVec, mask);
                gPtr += KeyDim;
                kPtr += KeyDim;
                cPtr += RowsPerAiv;
            }
            if constexpr (Capture) {
#pragma unroll
                for (uint16_t i = 0; i < RegisterRows; ++i) {
                    if constexpr (std::is_same_v<State, float>) {
                        auto *snapPtr = snapshot + (row + i) * A5StateRowFloats + colOff;
                        StoreAlign(snapPtr, acc[i], mask);
                    } else {
                        auto *snapPtr = snapshot + (row + i) * KeyDim + colOff;
                        Cast<bfloat16_t, float, ToBf16>(packed, acc[i], mask);
                        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(snapPtr, packed, mask);
                    }
                }
                if constexpr (HasSuffix) {
#pragma unroll 1
                    for (uint16_t t = 0; t < suffixCount; ++t) {
                        RegTensor<bfloat16_t> p0;
                        RegTensor<bfloat16_t> p1;
                        RegTensor<float> gateVec;
                        RegTensor<float> keyVec;
                        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(p0, gPtr);
                        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(p1, kPtr);
                        Cast<float, bfloat16_t, ToFloat>(gateVec, p0, mask);
                        Cast<float, bfloat16_t, ToFloat>(keyVec, p1, mask);
                        RegTensor<float> f0;
                        RegTensor<float> f1;
                        RegTensor<float> f2;
                        RegTensor<float> f3;
                        LoadAlign<float, LoadDist::DIST_BRC_B32>(f0, cPtr + 0);
                        Mul(acc[0], acc[0], gateVec, mask);
                        MulAddDst(acc[0], f0, keyVec, mask);
                        LoadAlign<float, LoadDist::DIST_BRC_B32>(f1, cPtr + 1);
                        Mul(acc[1], acc[1], gateVec, mask);
                        MulAddDst(acc[1], f1, keyVec, mask);
                        LoadAlign<float, LoadDist::DIST_BRC_B32>(f2, cPtr + 2);
                        Mul(acc[2], acc[2], gateVec, mask);
                        MulAddDst(acc[2], f2, keyVec, mask);
                        LoadAlign<float, LoadDist::DIST_BRC_B32>(f3, cPtr + 3);
                        Mul(acc[3], acc[3], gateVec, mask);
                        MulAddDst(acc[3], f3, keyVec, mask);
                        gPtr += KeyDim;
                        kPtr += KeyDim;
                        cPtr += RowsPerAiv;
                    }
                }
            }
#pragma unroll
            for (uint16_t i = 0; i < RegisterRows; ++i) {
                if constexpr (PackedOutput) {
                    auto *outPtr = reinterpret_cast<__ubuf__ State *>(stateOut) + (row + i) * KeyDim + colOff;
                    Cast<bfloat16_t, float, ToBf16>(packed, acc[i], mask);
                    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(outPtr, packed, mask);
                } else {
                    auto *outPtr = stateOut + (row + i) * A5StateRowFloats + colOff;
                    StoreAlign(outPtr, acc[i], mask);
                }
            }
        }
    }
}
} // 命名空间 ReplayVector

using namespace AscendC;

template <uint32_t Mode> class CommitKernel
{
    static constexpr uint32_t RowsPerHeadTile = RowsPerAiv;
    using State = std::conditional_t<(Mode & StateBf16Mask) != 0, bfloat16_t, float>;
    using Correction = float;
    using Key = bfloat16_t;
    using Decay = bfloat16_t;
    // 两种卷积数据类型均按原始位模式搬运，保留有符号零和 NaN 的载荷位。
    using Conv = uint16_t;
    static constexpr uint32_t ConvBufBytes =
        std::is_same_v<State, bfloat16_t> ? A5Bf16ConvUbBytes : A5Fp32ConvUbBytes;


public:
    // 绑定页列表和请求向量（Wave 0 页表头已在入口与 GET_TILING_DATA 并行预取，Wave 1 元数据已与 InitSocState 并行预取）。
    __aicore__ inline void Init(const CommitTiling &tiling, GM_ADDR state, GM_ADDR correction, GM_ADDR conv,
                                GM_ADDR key, GM_ADDR decay, GM_ADDR stateIndices, GM_ADDR stateCommitLens,
                                GM_ADDR finalIndices, GM_ADDR boundaryCommit,
                                GM_ADDR boundaryIndices, GM_ADDR boundaryLens)
    {
        data_ = &tiling;
        boundaryCommit_ = reinterpret_cast<__gm__ const int32_t *>(boundaryCommit);
        stateIndices_ = reinterpret_cast<__gm__ const int32_t *>(stateIndices);
        stateCommitLens_ = reinterpret_cast<__gm__ const int32_t *>(stateCommitLens);
        finalIndices_ = reinterpret_cast<__gm__ const int32_t *>(finalIndices);
        boundaryIndices_ = reinterpret_cast<__gm__ const int32_t *>(boundaryIndices);
        boundaryLens_ = reinterpret_cast<__gm__ const int32_t *>(boundaryLens);

        // 直接按 ListTensorDesc 头偏移定位 5 路 uint64_t 层指针表，省去 5 次 SDK 重初始化与多余 GM 访存。
        stateTbl_ = reinterpret_cast<__gm__ const uint64_t *>(state + *reinterpret_cast<__gm__ const uint64_t *>(state));
        corrTbl_ = reinterpret_cast<__gm__ const uint64_t *>(
            correction + *reinterpret_cast<__gm__ const uint64_t *>(correction));
        convTbl_ = reinterpret_cast<__gm__ const uint64_t *>(conv + *reinterpret_cast<__gm__ const uint64_t *>(conv));
        keyTbl_ = reinterpret_cast<__gm__ const uint64_t *>(key + *reinterpret_cast<__gm__ const uint64_t *>(key));
        decayTbl_ = reinterpret_cast<__gm__ const uint64_t *>(decay + *reinterpret_cast<__gm__ const uint64_t *>(decay));

        cachedReqId_ = UINT64_MAX;
        prevOffByteOffset_ = 0;
        convOffValid_ = false;
        convOffPendingV_ = false;
        hasNextConvBase_ = false;
    }

    // 2 个 AIV 协同处理同一层同一请求（各负责 64 行状态与一半卷积通道），2 状态槽 + 2 boundary 槽双缓冲轮转。
    __aicore__ inline void Process()
    {
        const uint64_t block = GetBlockIdx();
        const uint64_t group = block / 2;
        const uint64_t lane = block % 2;
        const uint32_t rowStart = static_cast<uint32_t>(lane * data_->rowsPerAiv);
        uint32_t stateSlot = 0;
        uint32_t finalSlot = 0;
        uint32_t inputSlot = 0;
        uint32_t bndSlot = 0;
        uint32_t primedHeads = 0;
        BuildActiveRequests(group);
        const uint64_t workLimit = useCompactSchedule_ ? groupWorkCount_ : activeWorkCount_;
        const uint64_t firstStep = useCompactSchedule_ ? 0ULL : group;
        // Wave 2（5 路首层指针 <= 8 MSHR）：紧接 BuildActiveRequests 发起，与后续 InitBuffer x7 + Event 初始化完全重叠。
        if (firstStep < workLimit) {
            PreloadLayerPtrs(WorkLayer(firstStep));
        }
        constexpr uint32_t correctionBytes = TokenTile * RowsPerAiv * sizeof(float);
        constexpr uint32_t liveBytes = std::is_same_v<State, float> ? A5LiveSlotBytes : A5PackedStateSlotBytes;
        pipe_.InitBuffer(kPool_, A5InputSlots * A5CoefficientSlotBytes);
        pipe_.InitBuffer(gPool_, A5InputSlots * A5CoefficientSlotBytes);
        pipe_.InitBuffer(cPool_, A5InputSlots * correctionBytes);
        pipe_.InitBuffer(statePool_, A5StateSlots * liveBytes);
        pipe_.InitBuffer(finalPool_, A5FinalSlots * liveBytes);
        pipe_.InitBuffer(boundaryPool_, A5BndSlots * RowsPerAiv * A5StateRowBytes);
        pipe_.InitBuffer(conv_, ConvBufBytes);
        for (uint32_t s = 0; s < A5StateSlots; ++s) {
            stateMutex_[s] = AllocMutexID();
        }
        for (uint32_t s = 0; s < A5FinalSlots; ++s) {
            finalMutex_[s] = AllocMutexID();
        }
        for (uint32_t s = 0; s < A5InputSlots; ++s) {
            inputMutex_[s] = AllocMutexID();
        }
        for (uint32_t s = 0; s < A5BndSlots; ++s) {
            bndMutex_[s] = AllocMutexID();
        }
        for (uint32_t s = 0; s < 2; ++s) {
            convMutex_[s] = AllocMutexID();
        }
        convOffFree_ = pipe_.AllocEventID<HardEvent::V_S>();
        convSV_ = pipe_.AllocEventID<HardEvent::S_V>();
        uint64_t work = FindNextWork(firstStep);
        while (work < workLimit) {
            const uint64_t layer = WorkLayer(work);
            const Request current = nextRequest_;
            stateLayout_ = nextLayout_;
            const auto tokens = current.tokens;
            if (primedHeads == 0 || !data_->streamStates) {
                if (!hasNextConvBase_) {
                    nextConvBase_ = convTbl_[layer];
                    hasNextConvBase_ = true;
                }
                BindRecords(layer, current.record);
            }
            ConvCursor convCursor;
            if (static_cast<uint32_t>(tokens) <= data_->tokensPerSlot) {
                ReplayHeads<true>(layer, current, rowStart, lane, convCursor, work, stateSlot, finalSlot, inputSlot,
                                  bndSlot, primedHeads);
            } else {
                InitConvCursor(convCursor, layer, current, lane);
                ReplayHeads<false>(layer, current, rowStart, lane, convCursor, work, stateSlot, finalSlot, inputSlot,
                                   bndSlot, primedHeads);
            }
            primedHeads = nextPrimedHeads_;
            work = nextWork_;
            if (convCursor.HasMore()) {
                DrainConv(convCursor);
            }
            FinishConvCursor(convCursor);
        }
        for (uint32_t s = 0; s < A5StateSlots; ++s) {
            Mutex::Lock<PIPE_MTE2>(stateMutex_[s]);
            Mutex::Unlock<PIPE_MTE2>(stateMutex_[s]);
            ReleaseMutexID(stateMutex_[s]);
        }
        for (uint32_t s = 0; s < A5FinalSlots; ++s) {
            Mutex::Lock<PIPE_V>(finalMutex_[s]);
            Mutex::Unlock<PIPE_V>(finalMutex_[s]);
            ReleaseMutexID(finalMutex_[s]);
        }
        for (uint32_t s = 0; s < A5InputSlots; ++s) {
            Mutex::Lock<PIPE_MTE2>(inputMutex_[s]);
            Mutex::Unlock<PIPE_MTE2>(inputMutex_[s]);
            ReleaseMutexID(inputMutex_[s]);
        }
        for (uint32_t s = 0; s < A5BndSlots; ++s) {
            Mutex::Lock<PIPE_V>(bndMutex_[s]);
            Mutex::Unlock<PIPE_V>(bndMutex_[s]);
            ReleaseMutexID(bndMutex_[s]);
        }
        for (uint32_t s = 0; s < 2; ++s) {
            Mutex::Lock<PIPE_MTE2>(convMutex_[s]);
            Mutex::Unlock<PIPE_MTE2>(convMutex_[s]);
            ReleaseMutexID(convMutex_[s]);
        }
        pipe_.ReleaseEventID<HardEvent::V_S>(convOffFree_);
        pipe_.ReleaseEventID<HardEvent::S_V>(convSV_);
    }

private:
    __aicore__ static inline void PreloadGmLine(const __gm__ void *addr, int64_t byteOffset = 0)
    {
        dc_preload(reinterpret_cast<__gm__ uint64_t *>(const_cast<__gm__ void *>(addr)), byteOffset);
    }

    __aicore__ inline void PreloadLayerPtrs(uint64_t layer) const
    {
        const int64_t off = static_cast<int64_t>(layer * sizeof(uint64_t));
        PreloadGmLine(stateTbl_, off);
        PreloadGmLine(convTbl_, off);
        PreloadGmLine(corrTbl_, off);
        PreloadGmLine(keyTbl_, off);
        PreloadGmLine(decayTbl_, off);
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
        const uint64_t elemOffset =
            static_cast<uint64_t>(block) * data_->stateBlockStride +
            head * data_->stateHeadStride +
            static_cast<uint64_t>(rowStart) * data_->stateRowStride;
        return stateLayout_.base + sizeof(State) * elemOffset;
    }

    __aicore__ inline uint64_t KeyHead(uint64_t valueHead) const
    {
        return data_->valueHeadsPerKeyHead == 1 ? valueHead : valueHead / data_->valueHeadsPerKeyHead;
    }

    __aicore__ inline void ComputeRecordBases(uint64_t layer, uint64_t record, uint64_t &corrBase, uint64_t &keyBase,
                                              uint64_t &decayBase)
    {
        const uint64_t corrPtr = corrTbl_[layer];
        const uint64_t keyPtr = keyTbl_[layer];
        const uint64_t decayPtr = decayTbl_[layer];
        corrBase = corrPtr + sizeof(Correction) * record * data_->corrRecordStride;
        keyBase = keyPtr + sizeof(Key) * record * data_->keyRecordStride;
        decayBase = decayPtr + sizeof(Decay) * record * data_->decayRecordStride;
    }

    __aicore__ inline void BindRecords(uint64_t layer, uint64_t record)
    {
        ComputeRecordBases(layer, record, correctionBlockBase_, keyBlockBase_, decayBlockBase_);
    }

    template <bool Load>
    __aicore__ inline void TransferState(GlobalTensor<State> gm, LocalTensor<State> ub)
    {
        // A5 L2 cache line 为 64B：仅当行字节步长按 64B 对齐时启用 bypass，
        // 非 64B 对齐（如 BF16 stride=144 -> 288B 或非对齐 stride=131）保留 L2 写合并。
        constexpr uint64_t l2CacheLineBytes = 64ULL;
        const bool lineAligned = (data_->stateRowStride * sizeof(State)) % l2CacheLineBytes == 0ULL;
        if (data_->canBypassStateL2 != 0 && lineAligned) {
            gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        constexpr uint32_t ubRowBytes = std::is_same_v<State, bfloat16_t> ? PackedStateRowBytes : A5StateRowBytes;
        TransferStateRows<Load, ubRowBytes>(gm, ub, RowsPerAiv, data_->stateRowStride);
    }

    __aicore__ inline void ReadState(uint64_t address, LocalTensor<float> destination)
    {
        GlobalTensor<State> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ State *>(address));
        TransferState<true>(source, destination.ReinterpretCast<State>());
    }

    struct Request {
        uint64_t record;
        int32_t source, tokens, destination, boundary, boundaryStep;
    };

    __aicore__ inline bool ReadRequest(uint64_t request, Request &item)
    {
        item.record = request;
        item.tokens = stateCommitLens_[request];
        if (item.tokens <= 0 || static_cast<uint32_t>(item.tokens) > data_->cacheTokens) {
            return false;
        }
        item.source = stateIndices_[request];
        item.destination = finalIndices_[request];
        if (!ValidBlock(item.source) || !ValidBlock(item.destination)) {
            return false;
        }
        item.boundary = NoBoundary;
        item.boundaryStep = 0;
        if (!data_->alignMode) {
            return true;
        }
        const auto aligned = boundaryCommit_[request];
        if (aligned == 0) {
            return true;
        }
        if (aligned != item.tokens) {
            return false;
        }
        const auto target = boundaryIndices_[request];
        const auto cut = boundaryLens_[request];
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

    static constexpr uint32_t MaxCompactRequests = 256;

    // 预扫描有效请求表，并计算本工作组的循环起始偏移：
    // 各组遍历各自互不相交的 strided 子集（保持精确双射与负载均衡），同时在 t=0 均匀错开到不同请求，
    // 消除多核同打同一 block 的 HBM 通道热点，并保持单核连续多层复用同一请求的 Gather 偏移表与 plan 元数据。
    __aicore__ inline void BuildActiveRequests(uint64_t group)
    {
        group_ = group;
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
                    nextRequest_ = probe;
                    cachedReqId_ = r;
                }
                activeRequests_[count++] = static_cast<uint16_t>(r);
            }
        }
        activeCount_ = count;
        activeWorkCount_ = data_->layers * static_cast<uint64_t>(count);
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

    __aicore__ inline uint64_t CompactWorkIndex(uint64_t iter) const
    {
        uint64_t step = groupStartStep_ + iter;
        if (step >= groupWorkCount_) {
            step -= groupWorkCount_;
        }
        return group_ + step * data_->groups;
    }

    __aicore__ inline uint64_t WorkLayer(uint64_t work) const
    {
        if (data_->layers == 1ULL) {
            return 0ULL;
        }
        return useCompactSchedule_ ? (CompactWorkIndex(work) % data_->layers) : (work / data_->requests);
    }

    // 按工作组查找下一条有效请求，并解析其 State 布局以供预取。
    __aicore__ inline uint64_t FindNextWork(uint64_t first)
    {
        if (useCompactSchedule_) {
            if (first >= groupWorkCount_) {
                return groupWorkCount_;
            }
            const uint64_t idx = CompactWorkIndex(first);
            const uint64_t layer = (data_->layers == 1ULL) ? 0ULL : (idx % data_->layers);
            const uint64_t q = (data_->layers == 1ULL) ? idx : (idx / data_->layers);
            const uint64_t req = activeRequests_[q];
            if (req != cachedReqId_) {
                ReadRequest(req, nextRequest_);
                cachedReqId_ = req;
            }
            nextLayout_ = ReadStateLayout(layer);
            return first;
        }
        for (uint64_t next = first; next < data_->workCount; next += data_->groups) {
            const uint64_t layer = next / data_->requests;
            uint64_t request = next % data_->requests;
            if (data_->streamStates) {
                const uint64_t shift = layer % data_->requests;
                const uint64_t wrap = data_->requests - shift;
                request = request < wrap ? request + shift : request - wrap;
            }
            if (ReadRequest(request, nextRequest_)) {
                nextLayout_ = ReadStateLayout(layer);
                return next;
            }
        }
        return data_->workCount;
    }

    __aicore__ inline uint64_t StateBlockSpanBytes() const
    {
        const uint64_t spanElems =
            (data_->heads - 1ULL) * data_->stateHeadStride +
            static_cast<uint64_t>(ValueDim - 1U) * data_->stateRowStride +
            static_cast<uint64_t>(KeyDim);
        return spanElems * sizeof(State);
    }

    // 仅当下一请求所读块与当前请求写入范围互不重叠时才允许跨层预取（单头 ping-pong 无缝跨层预取）。
    __aicore__ inline bool CanPrefetch(const Request &current, const Request &next, const StateLayout &nextLayout) const
    {
        if (nextLayout.base != stateLayout_.base) {
            const uint64_t blockBytes = StateBlockSpanBytes();
            const uint64_t readBegin =
                nextLayout.base + static_cast<uint64_t>(next.source) * data_->stateBlockStride * sizeof(State);
            const uint64_t finalBegin = StateAddress(current.destination, 0, 0);
            if (readBegin > UINT64_MAX - blockBytes || finalBegin > UINT64_MAX - blockBytes) {
                return false;
            }
            if (readBegin < finalBegin + blockBytes && finalBegin < readBegin + blockBytes) {
                return false;
            }
            if (current.boundary >= 0) {
                const uint64_t boundaryBegin = StateAddress(current.boundary, 0, 0);
                if (boundaryBegin > UINT64_MAX - blockBytes) {
                    return false;
                }
                if (readBegin < boundaryBegin + blockBytes && boundaryBegin < readBegin + blockBytes) {
                    return false;
                }
            }
            return true;
        }
        return next.source != current.destination && next.source != current.boundary;
    }

    __aicore__ inline void WriteState(int32_t block, uint64_t head, uint32_t rowStart, LocalTensor<State> source)
    {
        const uint64_t address = StateAddress(block, head, rowStart);
        GlobalTensor<State> destination;
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ State *>(address));
        TransferState<false>(destination, source);
    }

    __aicore__ inline LocalTensor<bfloat16_t> KeySlotTensor(uint32_t slot)
    {
        constexpr uint32_t slotElems = A5CoefficientSlotBytes / sizeof(bfloat16_t);
        return kPool_.Get<bfloat16_t>()[slot * slotElems];
    }

    __aicore__ inline LocalTensor<bfloat16_t> DecaySlotTensor(uint32_t slot)
    {
        constexpr uint32_t slotElems = A5CoefficientSlotBytes / sizeof(bfloat16_t);
        return gPool_.Get<bfloat16_t>()[slot * slotElems];
    }

    __aicore__ inline LocalTensor<Correction> CorrectionSlotTensor(uint32_t slot)
    {
        constexpr uint32_t slotElems = TokenTile * RowsPerAiv;
        return cPool_.Get<Correction>()[slot * slotElems];
    }

    // 预取当前头在指定 token 范围内的紧凑 BF16 key、decay 和当前 AIV 负责的 64 行 FP32 correction。
    __aicore__ inline void LoadBatch(uint64_t head, uint32_t tokenStart, uint32_t count, uint32_t slot,
                                     uint32_t rowStart)
    {
        const auto keyInput = KeySlotTensor(slot);
        const auto decayInput = DecaySlotTensor(slot);
        const auto correctionInput = CorrectionSlotTensor(slot);
        const uint64_t keyHead = KeyHead(head);
        const uint64_t keyOffset =
            keyHead * data_->keyHeadStride + static_cast<uint64_t>(tokenStart) * data_->keyTokenStride;
        const uint64_t decayOffset =
            keyHead * data_->decayHeadStride + static_cast<uint64_t>(tokenStart) * data_->decayTokenStride;
        const uint64_t corrOffset =
            head * data_->corrHeadStride + static_cast<uint64_t>(tokenStart) * data_->corrTokenStride + rowStart;
        GlobalTensor<Key> keySource;
        GlobalTensor<Decay> decaySource;
        GlobalTensor<Correction> correctionSource;
        keySource.SetGlobalBuffer(reinterpret_cast<__gm__ Key *>(keyBlockBase_) + keyOffset);
        decaySource.SetGlobalBuffer(reinterpret_cast<__gm__ Decay *>(decayBlockBase_) + decayOffset);
        correctionSource.SetGlobalBuffer(reinterpret_cast<__gm__ Correction *>(correctionBlockBase_) + corrOffset);
        LoadStridedTokens<RowsPerAiv>(correctionSource, correctionInput, count, data_->corrTokenStride);
        LoadStridedTokens<KeyDim>(keySource, keyInput, count, data_->keyTokenStride);
        LoadStridedTokens<KeyDim>(decaySource, decayInput, count, data_->decayTokenStride);
    }

    __aicore__ inline LocalTensor<float> StateSlotTensor(uint32_t slot)
    {
        constexpr uint32_t slotFloats =
            (std::is_same_v<State, float> ? A5LiveSlotBytes : A5PackedStateSlotBytes) / sizeof(float);
        return statePool_.Get<float>()[slot * slotFloats];
    }

    __aicore__ inline LocalTensor<float> FinalSlotTensor(uint32_t slot)
    {
        constexpr uint32_t slotFloats =
            (std::is_same_v<State, float> ? A5LiveSlotBytes : A5PackedStateSlotBytes) / sizeof(float);
        return finalPool_.Get<float>()[slot * slotFloats];
    }

    __aicore__ inline LocalTensor<float> BoundarySlotTensor(uint32_t slot)
    {
        return boundaryPool_.Get<float>()[slot * (RowsPerAiv * A5StateRowFloats)];
    }

    // 准备当前头的状态和第一批系数，状态已预取时直接复用。
    __aicore__ inline void LoadHead(const Request &item, uint64_t head, uint32_t rowStart,
                                     uint32_t stateSlot, uint32_t inputSlot, bool readState)
    {
        if (readState) {
            Mutex::Lock<PIPE_MTE2>(stateMutex_[stateSlot]);
            ReadState(StateAddress(item.source, head, rowStart), StateSlotTensor(stateSlot));
            Mutex::Unlock<PIPE_MTE2>(stateMutex_[stateSlot]);
        }
        const uint32_t tokens = static_cast<uint32_t>(item.tokens);
        const uint32_t count = tokens < data_->tokensPerSlot ? tokens : data_->tokensPerSlot;
        Mutex::Lock<PIPE_MTE2>(inputMutex_[inputSlot]);
        LoadBatch(head, 0, count, inputSlot, rowStart);
        Mutex::Unlock<PIPE_MTE2>(inputMutex_[inputSlot]);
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
        bool isPwc;
        bool useBulk1D;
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

    // 2 输入状态槽（只读）+ 2 终态输出槽 + 2 输入系数槽 + 2 boundary 槽（统一使用 A5 硬件 Mutex 管线锁）：
    // 1) statePool_ 仅保存输入状态，VF 结束后立即通过 Mutex::Unlock<PIPE_V> 释放，下一头 State 与 k/g/c 同步启动，彻底消除 MTE3 等槽气泡；
    // 2) head 0 的 commit 数据一搬完立刻启动 Conv 搬运，非 Bulk1D 路径紧随发射 MTE3 写回，使 MTE3 在 VF0 期间即提前开工。
    template <bool SingleBatch>
    __aicore__ inline void ReplayHeads(uint64_t layer, const Request &item, uint32_t rowStart, uint64_t lane,
                                       ConvCursor &convCursor, uint64_t work, uint32_t &stateSlot,
                                       uint32_t &finalSlot, uint32_t &inputSlot, uint32_t &bndSlot,
                                       uint32_t primedHeads)
    {
        layer_ = layer;
        const uint32_t tokens = static_cast<uint32_t>(item.tokens);
        uint32_t liveSlot = stateSlot;
        uint32_t outSlot = finalSlot;
        if constexpr (SingleBatch) {
            bool convPrimed = false;
            if (primedHeads == 0U || !data_->streamStates) {
                LoadHead(item, 0, rowStart, liveSlot, inputSlot, primedHeads == 0U);
            }
            if (primedHeads == 0U) {
                ICachePreLoad(7);
                // 不等待 head 0 MTE2 完成，紧跟其后立刻发射 Conv MTE2（保留 StepConvStore 在 ReplayToken 后避免膨胀取指），
                // 使 Conv MTE2 与 head 0 MTE2 连续流水并在 VF0 中段触发 Conv MTE3，同时不推迟 VF0 启动。
                InitConvCursor(convCursor, layer, item, lane);
                StepConvLoad(convCursor);
                convPrimed = true;
            }
            const uint64_t resolveHead = data_->heads > 2ULL ? (data_->heads - 2ULL) : (data_->heads - 1ULL);
            const uint64_t workLimit = useCompactSchedule_ ? groupWorkCount_ : activeWorkCount_;
            const uint64_t nextStep = useCompactSchedule_ ? (work + 1ULL) : (work + data_->groups);
            const bool isColdRound =
                (useCompactSchedule_ && ((data_->layers & (data_->groups - 1ULL)) == 0ULL))
                    ? (work * data_->groups < data_->layers)
                    : (work < 16ULL);
            bool nextResolved = false;
            bool nextCanPrefetch = false;
            uint64_t nextCorrBase = 0;
            uint64_t nextKeyBase = 0;
            uint64_t nextDecayBase = 0;
            nextPrimedHeads_ = 0;
            for (uint64_t head = 0; head < data_->heads; ++head) {
                auto liveIn = StateSlotTensor(liveSlot);
                const uint32_t curOut = outSlot;
                auto finalOut = FinalSlotTensor(curOut);
                const uint32_t curBnd = bndSlot;
                auto snapshot = BoundarySlotTensor(curBnd).template ReinterpretCast<State>();
                const uint32_t curIn = inputSlot;
                const uint32_t nextSlot = liveSlot ^ 1U;
                const uint32_t nextIn = curIn ^ 1U;
                Mutex::Lock<PIPE_V>(inputMutex_[curIn]);
                Mutex::Lock<PIPE_V>(stateMutex_[liveSlot]);
                Mutex::Lock<PIPE_V>(finalMutex_[curOut]);
                if (item.boundary >= 0) {
                    Mutex::Lock<PIPE_V>(bndMutex_[curBnd]);
                }
                auto key = KeySlotTensor(curIn);
                auto gate = DecaySlotTensor(curIn);
                auto correction = CorrectionSlotTensor(curIn);
                ReplayToken(liveIn, finalOut, key, gate, correction, 0, tokens, item.boundary, item.boundaryStep,
                            snapshot, true);
                Mutex::Unlock<PIPE_V>(inputMutex_[curIn]);
                Mutex::Unlock<PIPE_V>(stateMutex_[liveSlot]);
                Mutex::Unlock<PIPE_V>(finalMutex_[curOut]);
                if (item.boundary >= 0) {
                    Mutex::Unlock<PIPE_V>(bndMutex_[curBnd]);
                }

                if (head == 0ULL && !convPrimed) {
                    InitConvCursor(convCursor, layer, item, lane);
                }
                if (head > 0ULL || !convPrimed) {
                    StepConvLoad(convCursor);
                }
                if (convCursor.inflight && !convCursor.useBulk1D) {
                    StepConvStore(convCursor);
                }

                if (head + 1ULL < data_->heads) {
                    Mutex::Lock<PIPE_MTE2>(inputMutex_[nextIn]);
                    LoadBatch(head + 1ULL, 0, tokens, nextIn, rowStart);
                    Mutex::Unlock<PIPE_MTE2>(inputMutex_[nextIn]);
                    Mutex::Lock<PIPE_MTE2>(stateMutex_[nextSlot]);
                    ReadState(StateAddress(item.source, head + 1ULL, rowStart), StateSlotTensor(nextSlot));
                    Mutex::Unlock<PIPE_MTE2>(stateMutex_[nextSlot]);
                } else {
                    if (!nextResolved) {
                        nextResolved = true;
                        nextWork_ = FindNextWork(nextStep);
                        if (nextWork_ < workLimit) {
                            const uint64_t nextLayer = WorkLayer(nextWork_);
                            nextCanPrefetch = CanPrefetch(item, nextRequest_, nextLayout_);
                            nextConvBase_ = convTbl_[nextLayer];
                            hasNextConvBase_ = true;
                            if (nextCanPrefetch && data_->streamStates) {
                                ComputeRecordBases(nextLayer, nextRequest_.record, nextCorrBase, nextKeyBase,
                                                   nextDecayBase);
                            }
                        }
                    }
                    if (nextCanPrefetch) {
                        if (data_->streamStates) {
                            correctionBlockBase_ = nextCorrBase;
                            keyBlockBase_ = nextKeyBase;
                            decayBlockBase_ = nextDecayBase;
                            const uint32_t nextTokens = static_cast<uint32_t>(nextRequest_.tokens);
                            const uint32_t nextCount =
                                nextTokens < data_->tokensPerSlot ? nextTokens : data_->tokensPerSlot;
                            Mutex::Lock<PIPE_MTE2>(inputMutex_[nextIn]);
                            LoadBatch(0, 0, nextCount, nextIn, rowStart);
                            Mutex::Unlock<PIPE_MTE2>(inputMutex_[nextIn]);
                        }
                        const uint64_t nextElemOffset =
                            static_cast<uint64_t>(nextRequest_.source) * data_->stateBlockStride +
                            static_cast<uint64_t>(rowStart) * data_->stateRowStride;
                        Mutex::Lock<PIPE_MTE2>(stateMutex_[nextSlot]);
                        ReadState(nextLayout_.base + sizeof(State) * nextElemOffset,
                                  StateSlotTensor(nextSlot));
                        Mutex::Unlock<PIPE_MTE2>(stateMutex_[nextSlot]);
                        nextPrimedHeads_ = 1U;
                    }
                }

                Mutex::Lock<PIPE_MTE3>(finalMutex_[curOut]);
                WriteState(item.destination, head, rowStart, finalOut.template ReinterpretCast<State>());
                Mutex::Unlock<PIPE_MTE3>(finalMutex_[curOut]);
                if (item.boundary >= 0) {
                    Mutex::Lock<PIPE_MTE3>(bndMutex_[curBnd]);
                    WriteState(item.boundary, head, rowStart, snapshot);
                    Mutex::Unlock<PIPE_MTE3>(bndMutex_[curBnd]);
                    bndSlot ^= 1U;
                }
                if (convCursor.inflight) {
                    StepConvStore(convCursor);
                }

                if (head == 0ULL && isColdRound && nextStep < workLimit) {
                    PreloadLayerPtrs(WorkLayer(nextStep));
                }

                // 在倒数第二头解析下一层 5 路页表指针，命中已预热的 L1 D-Cache，隐藏 GM 延迟。
                if (!nextResolved && head == resolveHead) {
                    nextResolved = true;
                    nextWork_ = FindNextWork(nextStep);
                    if (nextWork_ < workLimit) {
                        const uint64_t nextLayer = WorkLayer(nextWork_);
                        nextCanPrefetch = CanPrefetch(item, nextRequest_, nextLayout_);
                        nextConvBase_ = convTbl_[nextLayer];
                        hasNextConvBase_ = true;
                        if (nextCanPrefetch && data_->streamStates) {
                            ComputeRecordBases(nextLayer, nextRequest_.record, nextCorrBase, nextKeyBase,
                                               nextDecayBase);
                        }
                    }
                }

                liveSlot = nextSlot;
                outSlot ^= 1U;
                inputSlot = nextIn;
            }
            stateSlot = liveSlot;
            finalSlot = outSlot;
            if (nextPrimedHeads_ == 0 && nextWork_ < workLimit) {
                const auto eventId = pipe_.AllocEventID<HardEvent::MTE3_S>();
                SetFlag<HardEvent::MTE3_S>(eventId);
                WaitFlag<HardEvent::MTE3_S>(eventId);
                pipe_.ReleaseEventID<HardEvent::MTE3_S>(eventId);
            }
            return;
        }
        (void)lane;

        if constexpr (std::is_same_v<State, bfloat16_t>) {
            Mutex::Lock<PIPE_V>(bndMutex_[0]);
        }
        if (primedHeads == 0 || !data_->streamStates) {
            LoadHead(item, 0, rowStart, liveSlot, inputSlot, primedHeads == 0);
        }
        for (uint64_t head = 0; head < data_->heads; ++head) {
            auto liveIn = StateSlotTensor(liveSlot);
            const uint32_t curOut = outSlot;
            auto finalOut = FinalSlotTensor(curOut);
            const uint32_t curBnd = bndSlot;
            auto snapshot = BoundarySlotTensor(curBnd).template ReinterpretCast<State>();
            Mutex::Lock<PIPE_V>(finalMutex_[curOut]);
            if constexpr (std::is_same_v<State, bfloat16_t>) {
                if (item.boundary >= 0) {
                    Mutex::Lock<PIPE_V>(bndMutex_[1]);
                }
            } else {
                if (item.boundary >= 0) {
                    Mutex::Lock<PIPE_V>(bndMutex_[curBnd]);
                }
            }
            const uint32_t nextStateSlot = (liveSlot + 1U) & (A5StateSlots - 1U);
            for (uint32_t start = 0; start < tokens;) {
                const uint32_t remaining = tokens - start;
                const uint32_t count = remaining < data_->tokensPerSlot ? remaining : data_->tokensPerSlot;
                const uint32_t nextStart = start + count;
                const uint32_t nextSlot = (inputSlot + 1U) & (A5InputSlots - 1U);
                auto key = KeySlotTensor(inputSlot);
                auto gate = DecaySlotTensor(inputSlot);
                auto correction = CorrectionSlotTensor(inputSlot);
                Mutex::Lock<PIPE_V>(inputMutex_[inputSlot]);
                if (start == 0) {
                    Mutex::Lock<PIPE_V>(stateMutex_[liveSlot]);
                }
                if constexpr (std::is_same_v<State, bfloat16_t>) {
                    auto tileIn = (start == 0) ? liveIn : BoundarySlotTensor(0);
                    auto tileOut = (nextStart == tokens) ? finalOut : BoundarySlotTensor(0);
                    auto bndSnap = BoundarySlotTensor(1).template ReinterpretCast<State>();
                    ReplayToken(tileIn, tileOut, key, gate, correction, start, count, item.boundary, item.boundaryStep,
                                bndSnap, nextStart == tokens);
                } else {
                    auto tileIn = (start == 0) ? liveIn : finalOut;
                    ReplayToken(tileIn, finalOut, key, gate, correction, start, count, item.boundary,
                                item.boundaryStep, snapshot, nextStart == tokens);
                }
                Mutex::Unlock<PIPE_V>(inputMutex_[inputSlot]);
                if (start == 0) {
                    Mutex::Unlock<PIPE_V>(stateMutex_[liveSlot]);
                    StepConvLoad(convCursor);
                    if (convCursor.inflight && !convCursor.useBulk1D) {
                        StepConvStore(convCursor);
                    }
                }
                if (nextStart < tokens) {
                    const uint32_t nextRemaining = tokens - nextStart;
                    const uint32_t nextCount = nextRemaining < data_->tokensPerSlot ? nextRemaining : data_->tokensPerSlot;
                    Mutex::Lock<PIPE_MTE2>(inputMutex_[nextSlot]);
                    LoadBatch(head, nextStart, nextCount, nextSlot, rowStart);
                    Mutex::Unlock<PIPE_MTE2>(inputMutex_[nextSlot]);
                } else if (head + 1 < data_->heads) {
                    LoadHead(item, head + 1, rowStart, nextStateSlot, nextSlot, true);
                } else {
                    const uint64_t nextStep = useCompactSchedule_ ? (work + 1ULL) : (work + data_->groups);
                    const uint64_t workLimit = useCompactSchedule_ ? groupWorkCount_ : activeWorkCount_;
                    nextPrimedHeads_ = 0;
                    nextWork_ = FindNextWork(nextStep);
                    if (nextWork_ < workLimit) {
                        if (CanPrefetch(item, nextRequest_, nextLayout_)) {
                            const uint64_t nextElemOffset =
                                static_cast<uint64_t>(nextRequest_.source) * data_->stateBlockStride +
                                static_cast<uint64_t>(rowStart) * data_->stateRowStride;
                            Mutex::Lock<PIPE_MTE2>(stateMutex_[nextStateSlot]);
                            ReadState(nextLayout_.base + sizeof(State) * nextElemOffset,
                                      StateSlotTensor(nextStateSlot));
                            Mutex::Unlock<PIPE_MTE2>(stateMutex_[nextStateSlot]);
                            nextPrimedHeads_ = 1;
                        }
                    }
                    stateSlot = nextStateSlot;
                }
                inputSlot = nextSlot;
                start = nextStart;
            }

            Mutex::Unlock<PIPE_V>(finalMutex_[curOut]);
            Mutex::Lock<PIPE_MTE3>(finalMutex_[curOut]);
            WriteState(item.destination, head, rowStart, finalOut.template ReinterpretCast<State>());
            Mutex::Unlock<PIPE_MTE3>(finalMutex_[curOut]);
            if constexpr (std::is_same_v<State, bfloat16_t>) {
                if (item.boundary >= 0) {
                    Mutex::Unlock<PIPE_V>(bndMutex_[1]);
                    Mutex::Lock<PIPE_MTE3>(bndMutex_[1]);
                    WriteState(item.boundary, head, rowStart,
                               BoundarySlotTensor(1).template ReinterpretCast<State>());
                    Mutex::Unlock<PIPE_MTE3>(bndMutex_[1]);
                }
            } else {
                if (item.boundary >= 0) {
                    Mutex::Unlock<PIPE_V>(bndMutex_[curBnd]);
                    Mutex::Lock<PIPE_MTE3>(bndMutex_[curBnd]);
                    WriteState(item.boundary, head, rowStart, snapshot);
                    Mutex::Unlock<PIPE_MTE3>(bndMutex_[curBnd]);
                    bndSlot ^= 1U;
                }
            }
            if (convCursor.inflight) {
                StepConvStore(convCursor);
            }
            liveSlot = nextStateSlot;
            outSlot ^= 1U;
        }
        finalSlot = outSlot;
        if constexpr (std::is_same_v<State, bfloat16_t>) {
            Mutex::Unlock<PIPE_V>(bndMutex_[0]);
        }
        const uint64_t workLimit = useCompactSchedule_ ? groupWorkCount_ : activeWorkCount_;
        if (nextPrimedHeads_ == 0 && nextWork_ < workLimit) {
            const auto eventId = pipe_.AllocEventID<HardEvent::MTE3_S>();
            SetFlag<HardEvent::MTE3_S>(eventId);
            WaitFlag<HardEvent::MTE3_S>(eventId);
            pipe_.ReleaseEventID<HardEvent::MTE3_S>(eventId);
        }
    }
    template <bool PackedInput, bool PackedOutput>
    __aicore__ inline void DispatchBatch(__ubuf__ bfloat16_t *keyBf16, __ubuf__ bfloat16_t *gateBf16,
                                         __ubuf__ float *stateIn, int32_t outByteDelta,
                                         __ubuf__ float *correction, __ubuf__ State *snapshot, uint16_t count,
                                         uint16_t boundaryToken)
    {
        const uint64_t deltaHi = static_cast<uint64_t>(static_cast<uint32_t>(outByteDelta)) << 32;
        if (boundaryToken == 0) {
            ReplayVector::UpdateStateBatch<PackedInput, PackedOutput, false, false>(
                stateIn, keyBf16, gateBf16, correction, snapshot, deltaHi | static_cast<uint64_t>(count));
        } else if (boundaryToken < count) {
            const uint64_t packedCounts =
                static_cast<uint64_t>(boundaryToken) | (static_cast<uint64_t>(count - boundaryToken) << 16);
            ReplayVector::UpdateStateBatch<PackedInput, PackedOutput, true, true>(
                stateIn, keyBf16, gateBf16, correction, snapshot, deltaHi | packedCounts);
        } else {
            ReplayVector::UpdateStateBatch<PackedInput, PackedOutput, true, false>(
                stateIn, keyBf16, gateBf16, correction, snapshot, deltaHi | static_cast<uint64_t>(count));
        }
    }

    __aicore__ inline void ReplayToken(LocalTensor<float> liveIn, LocalTensor<float> liveOut,
                                       LocalTensor<bfloat16_t> key, LocalTensor<bfloat16_t> gate,
                                       LocalTensor<float> correction, uint32_t start, uint32_t count, int32_t boundary,
                                       uint32_t boundaryStep, LocalTensor<State> snapshot,
                                       bool lastBatch)
    {
        const bool capture = boundary >= 0 && boundaryStep > start && boundaryStep - start <= count;
        const uint16_t boundaryToken = capture ? static_cast<uint16_t>(boundaryStep - start) : 0;
        const uint64_t inAddr = liveIn.GetPhyAddr();
        const uint64_t outAddr = liveOut.GetPhyAddr();
        auto stateIn = reinterpret_cast<__ubuf__ float *>(inAddr);
        const int32_t outByteDelta = static_cast<int32_t>(outAddr - inAddr);
        auto keyPtr = reinterpret_cast<__ubuf__ bfloat16_t *>(key.GetPhyAddr());
        auto gatePtr = reinterpret_cast<__ubuf__ bfloat16_t *>(gate.GetPhyAddr());
        auto corr = reinterpret_cast<__ubuf__ float *>(correction.GetPhyAddr());
        auto saved = reinterpret_cast<__ubuf__ State *>(snapshot.GetPhyAddr());
        const uint16_t size = static_cast<uint16_t>(count);
        if constexpr (std::is_same_v<State, float>) {
            DispatchBatch<false, false>(keyPtr, gatePtr, stateIn, outByteDelta, corr, saved, size, boundaryToken);
        } else if (start == 0 && lastBatch) {
            DispatchBatch<true, true>(keyPtr, gatePtr, stateIn, outByteDelta, corr, saved, size, boundaryToken);
        } else if (start == 0) {
            DispatchBatch<true, false>(keyPtr, gatePtr, stateIn, outByteDelta, corr, saved, size, boundaryToken);
        } else if (lastBatch) {
            DispatchBatch<false, true>(keyPtr, gatePtr, stateIn, outByteDelta, corr, saved, size, boundaryToken);
        } else {
            DispatchBatch<false, false>(keyPtr, gatePtr, stateIn, outByteDelta, corr, saved, size, boundaryToken);
        }
        PipeBarrier<PIPE_V>();
    }

    // 两个 AIV 平分卷积通道，奇数通道时第 0 个 AIV 多处理 1 个通道。
    __aicore__ inline uint32_t ChannelsPerAiv() const
    {
        return (data_->channels + 1U) / 2U;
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

    // 仅在请求开始时构造一次 Gather 字节偏移表：前 <=8 通道标量填充 + log2 轮 Vector Adds 倍增。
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

    __attribute__((noinline)) __aicore__ void InitBulkConvCursor(ConvCursor &c, uint32_t laneChannels)
    {
        c.tokenTile = c.prefix;
        const uint32_t bulkWidth = static_cast<uint32_t>(c.channelStride);
        const uint32_t numOffs = c.hasBoundary ? 2U : 1U;
        const uint32_t numDataBufs = (!c.hasBoundary) ? (c.dstEqSrc ? 2U : 3U)
                                                      : ((c.dstEqSrc || c.bndEqSrc) ? 3U : 4U);
        const uint32_t bytesPerElem = numOffs * sizeof(uint32_t) + numDataBufs * sizeof(Conv);
        c.bulkSubElems = (ConvBufBytes / bytesPerElem) & ~15U;
        const uint32_t alignStep = AlignChStep(bulkWidth);
        uint32_t ch = c.bulkSubElems / bulkWidth;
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
        const uint32_t buildCh = laneChannels < ch ? laneChannels : ch;
        const uint32_t finalTailBase = c.dstEqSrc ? 0U : subBytes;
        const uint32_t bndTailBase = c.hasBoundary ? (c.bndEqSrc ? 0U : (c.dstEqSrc ? subBytes : 2U * subBytes)) : 0U;
        const bool finalHit = convOffValid_ && (c.offFinalByteOffset == cachedOffFinalByte_) &&
                              (buildCh == cachedBuildCh_) && (c.finalShift == cachedFinalShift_) &&
                              (finalTailBase == cachedFinalTailBase_);
        const bool bndHit = !c.hasBoundary ||
                            (convOffValid_ && cachedHasBnd_ && (c.offBndByteOffset == cachedOffBndByte_) &&
                             (buildCh == cachedBuildCh_) && (c.boundaryShift == cachedBndShift_) &&
                             (bndTailBase == cachedBndTailBase_));
        if (!finalHit || !bndHit) {
            if (convOffPendingV_) {
                SetFlag<HardEvent::V_S>(convOffFree_);
                WaitFlag<HardEvent::V_S>(convOffFree_);
                convOffPendingV_ = false;
            }
            if (!convOffValid_ || prevOffByteOffset_ != c.offFinalByteOffset) {
                const auto ev = pipe_.AllocEventID<HardEvent::MTE3_S>();
                SetFlag<HardEvent::MTE3_S>(ev);
                WaitFlag<HardEvent::MTE3_S>(ev);
                pipe_.ReleaseEventID<HardEvent::MTE3_S>(ev);
            }
            prevOffByteOffset_ = c.offFinalByteOffset;
            if (!finalHit) {
                BuildGatherOffset(c.offFinalByteOffset, buildCh, bulkWidth, c.prefix, c.finalShift, finalTailBase);
                cachedOffFinalByte_ = c.offFinalByteOffset;
                cachedFinalShift_ = c.finalShift;
                cachedFinalTailBase_ = finalTailBase;
            }
            if (c.hasBoundary && !bndHit) {
                BuildGatherOffset(c.offBndByteOffset, buildCh, bulkWidth, c.prefix, c.boundaryShift, bndTailBase);
                cachedOffBndByte_ = c.offBndByteOffset;
                cachedBndShift_ = c.boundaryShift;
                cachedBndTailBase_ = bndTailBase;
                cachedHasBnd_ = true;
            } else if (!c.hasBoundary) {
                cachedHasBnd_ = false;
            }
            cachedBuildCh_ = buildCh;
            convOffValid_ = true;
        }
    }

    __aicore__ inline void ComputePwcConvTile(uint32_t prefix, uint32_t laneChannels, uint32_t windowCap,
                                              uint32_t maxRowCap, uint32_t &tokenTile, uint32_t &maxChannels) const
    {
        const uint32_t rowCapBytes = maxRowCap & ~(CopyBlockBytes - 1U);
        const uint32_t capChannels = rowCapBytes / sizeof(Conv);
        uint32_t ch = laneChannels < capChannels ? laneChannels : capChannels;
        constexpr uint32_t alignElems = CopyBlockBytes / sizeof(Conv);
        if (ch > alignElems && ch < laneChannels) {
            ch = (ch / alignElems) * alignElems;
        }
        if (ch == 0U) {
            ch = 1U;
        }
        const uint32_t alignedRowBytes =
            ((ch * sizeof(Conv) + CopyBlockBytes - 1U) / CopyBlockBytes) * CopyBlockBytes;
        uint32_t t = windowCap / alignedRowBytes;
        if (t == 0U) {
            t = 1U;
        }
        if (t > prefix) {
            t = prefix;
        }
        if (t > UINT16_MAX) {
            t = UINT16_MAX;
        }
        maxChannels = ch;
        tokenTile = t;
    }

    __aicore__ inline void InitConvCursor(ConvCursor &c, uint64_t layer, const Request &item, uint64_t lane)
    {
        auto layerBase =
            hasNextConvBase_ ? reinterpret_cast<__gm__ Conv *>(nextConvBase_) : reinterpret_cast<__gm__ Conv *>(convTbl_[layer]);
        hasNextConvBase_ = false;
        const uint64_t channelStride = data_->convChannelStride;
        const uint64_t tokenStride = data_->convTokenStride;
        const uint64_t blockStride = data_->convBlockStride;
        const bool isPwc = (channelStride == 1ULL) && (tokenStride != 1ULL);
        c.sourceBase = layerBase + item.source * blockStride;
        c.finalBase = layerBase + item.destination * blockStride;
        c.boundaryBase = item.boundary >= 0 ? layerBase + item.boundary * blockStride : nullptr;
        c.channelStride = channelStride;
        c.tokenStride = tokenStride;
        constexpr uint32_t pwcAlignStep = CopyBlockBytes / sizeof(Conv);
        const uint32_t gTotal = data_->channels;
        uint32_t lane0Ch = ChannelsPerAiv();
        if (isPwc && gTotal >= 2U * pwcAlignStep) {
            lane0Ch = ((gTotal / 2U) / pwcAlignStep) * pwcAlignStep;
        }
        const uint32_t chBegin = lane == 0ULL ? 0U : lane0Ch;
        const uint32_t chEnd = lane == 0ULL ? lane0Ch : gTotal;
        c.channel = chBegin;
        c.channelEnd = chBegin < chEnd ? chEnd : chBegin;
        c.begin = 0;
        // A5 采用 2-AIV 按通道切分，当 channels == 1 时 lane == 1 存在空分片，需保留保护。
        if (c.channel >= c.channelEnd) {
            c.isPwc = isPwc;
            c.useBulk1D = false;
            c.inflight = false;
            return;
        }
        const uint32_t laneChannels = c.channelEnd - c.channel;
        c.prefix = data_->history - data_->cacheTokens + 1;
        c.finalShift = static_cast<uint32_t>(item.tokens - 1);
        c.boundaryShift = item.boundary >= 0 ? static_cast<uint32_t>(item.boundaryStep - 1) : 0;
        c.hasBoundary = item.boundary >= 0;
        c.dstEqSrc = item.destination == item.source;
        c.bndEqSrc = c.hasBoundary && (item.boundary == item.source);
        c.isPwc = isPwc;
        c.windowOffsetElems = ConvBufBytes / (2 * sizeof(Conv));
        const bool convBulkSafe =
            !isPwc && (channelStride >= data_->history) && (channelStride <= 32U) &&
            (data_->blocks <= 1ULL || blockStride >= static_cast<uint64_t>(data_->channels) * channelStride);
        c.useBulk1D = convBulkSafe && (c.prefix * sizeof(Conv) < CopyBlockBytes) && (laneChannels >= 16U);
        if (c.useBulk1D) {
            InitBulkConvCursor(c, laneChannels);
        } else {
            convOffValid_ = false;
            c.bulkSubElems = 0;
            c.offFinalByteOffset = 0;
            c.offBndByteOffset = 0;
            const uint32_t windowCap = c.hasBoundary ? (ConvBufBytes / 2) : ConvBufBytes;
            if (isPwc) {
                ComputePwcConvTile(c.prefix, laneChannels, windowCap, windowCap / 2U, c.tokenTile, c.maxChannels);
            } else {
                ComputeConvTile(c.prefix, windowCap, c.tokenTile, c.maxChannels);
            }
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
            convOffPendingV_ = true;
        }
    }

    __aicore__ inline uint32_t BulkConvElems(uint32_t channelBegin, uint32_t channels, uint32_t bulkWidth) const
    {
        const bool touchesLast = (channelBegin + channels >= data_->channels) && (bulkWidth > data_->history);
        return touchesLast ? ((channels - 1U) * bulkWidth + data_->history) : (channels * bulkWidth);
    }

    template <bool Load>
    __aicore__ inline void TransferBulk1D(__gm__ Conv *gmBase, uint32_t channelBegin, uint32_t channels,
                                          uint32_t bulkWidth, uint32_t ubOffsetElems)
    {
        const uint32_t elems = BulkConvElems(channelBegin, channels, bulkWidth);
        const uint32_t bytes = elems * sizeof(Conv);
        __gm__ Conv *ptr = gmBase + static_cast<uint64_t>(channelBegin) * bulkWidth;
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

    __attribute__((noinline)) __aicore__ void LoadBulkConv(const ConvCursor &c, uint32_t chBegin, uint32_t ch)
    {
        const uint32_t sub = c.bulkSubElems;
        const uint32_t w = static_cast<uint32_t>(c.channelStride);
        TransferBulk1D<true>(c.sourceBase, chBegin, ch, w, 0);
        if (!c.hasBoundary) {
            if (!c.dstEqSrc) {
                TransferBulk1D<true>(c.finalBase, chBegin, ch, w, sub);
            }
        } else if (c.dstEqSrc) {
            TransferBulk1D<true>(c.boundaryBase, chBegin, ch, w, sub);
        } else if (c.bndEqSrc) {
            TransferBulk1D<true>(c.finalBase, chBegin, ch, w, sub);
        } else {
            TransferBulk1D<true>(c.finalBase, chBegin, ch, w, sub);
            TransferBulk1D<true>(c.boundaryBase, chBegin, ch, w, 2 * sub);
        }
    }

    __aicore__ inline void GatherBulkConv(const ConvCursor &c, uint32_t chBegin, uint32_t ch)
    {
        const uint32_t sub = c.bulkSubElems;
        const uint32_t elems = BulkConvElems(chBegin, ch, static_cast<uint32_t>(c.channelStride));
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
        const uint32_t w = static_cast<uint32_t>(c.channelStride);
        if (!c.hasBoundary) {
            TransferBulk1D<false>(c.finalBase, chBegin, ch, w, c.dstEqSrc ? sub : (2 * sub));
        } else if (c.dstEqSrc) {
            TransferBulk1D<false>(c.boundaryBase, chBegin, ch, w, 2 * sub);
            TransferBulk1D<false>(c.finalBase, chBegin, ch, w, sub);
        } else if (c.bndEqSrc) {
            TransferBulk1D<false>(c.finalBase, chBegin, ch, w, 2 * sub);
            TransferBulk1D<false>(c.boundaryBase, chBegin, ch, w, sub);
        } else {
            TransferBulk1D<false>(c.boundaryBase, chBegin, ch, w, sub);
            TransferBulk1D<false>(c.finalBase, chBegin, ch, w, 3 * sub);
        }
    }

    __aicore__ inline void LoadConvChunk(__gm__ Conv *source, uint64_t channelStride, uint32_t shift, uint32_t begin,
                                         uint32_t count, uint32_t channelBegin, uint32_t channels,
                                         uint32_t ubOffsetElems)
    {
        auto ub = conv_.Get<Conv>()[ubOffsetElems];
        const uint32_t bytes = count * sizeof(Conv);
        const uint64_t offset = static_cast<uint64_t>(channelBegin) * channelStride + begin + shift;
        GlobalTensor<Conv> src;
        src.SetGlobalBuffer(source + offset);
        if (channels == 1U) {
            DataCopyExtParams params{1, bytes, 0, 0, 0};
            DataCopyPad(ub, src, params, {false, 0, 0, 0});
            return;
        }
        if (channelStride >= count && (channelStride - count) <= UINT32_MAX / sizeof(Conv)) {
            const uint32_t gap = static_cast<uint32_t>((channelStride - count) * sizeof(Conv));
            DataCopyExtParams params{static_cast<uint16_t>(channels), bytes, gap, 0, 0};
            DataCopyPad(ub, src, params, {false, 0, 0, 0});
            return;
        }
        const uint32_t ubRowElems =
            ((bytes + CopyBlockBytes - 1U) / CopyBlockBytes) * (CopyBlockBytes / sizeof(Conv));
        for (uint32_t ch = 0; ch < channels; ++ch) {
            TransferVector<true>(src[static_cast<uint64_t>(ch) * channelStride], ub[ch * ubRowElems], count);
        }
    }

    __aicore__ inline void StoreConvChunk(__gm__ Conv *destination, uint64_t channelStride, uint32_t begin,
                                          uint32_t count, uint32_t channelBegin, uint32_t channels,
                                          uint32_t ubOffsetElems)
    {
        auto ub = conv_.Get<Conv>()[ubOffsetElems];
        const uint32_t bytes = count * sizeof(Conv);
        const uint64_t offset = static_cast<uint64_t>(channelBegin) * channelStride + begin;
        GlobalTensor<Conv> dst;
        dst.SetGlobalBuffer(destination + offset);
        if (channels == 1U) {
            DataCopyExtParams params{1, bytes, 0, 0, 0};
            DataCopyPad(dst, ub, params);
            return;
        }
        if (channelStride >= count && (channelStride - count) <= UINT32_MAX / sizeof(Conv)) {
            const uint32_t gap = static_cast<uint32_t>((channelStride - count) * sizeof(Conv));
            DataCopyExtParams params{static_cast<uint16_t>(channels), bytes, 0, gap, 0};
            DataCopyPad(dst, ub, params);
            return;
        }
        const uint32_t ubRowElems =
            ((bytes + CopyBlockBytes - 1U) / CopyBlockBytes) * (CopyBlockBytes / sizeof(Conv));
        for (uint32_t ch = 0; ch < channels; ++ch) {
            TransferVector<false>(dst[static_cast<uint64_t>(ch) * channelStride], ub[ch * ubRowElems], count);
        }
    }

    __aicore__ inline void LoadPwcConvChunk(__gm__ Conv *source, uint64_t tokenStride, uint32_t shift, uint32_t begin,
                                            uint32_t count, uint32_t channelBegin, uint32_t channels,
                                            uint32_t ubOffsetElems)
    {
        auto ub = conv_.Get<Conv>()[ubOffsetElems];
        const uint32_t bytes = channels * sizeof(Conv);
        const uint64_t offset = static_cast<uint64_t>(channelBegin) +
                                static_cast<uint64_t>(begin + shift) * tokenStride;
        __gm__ Conv *ptr = source + offset;
        GlobalTensor<Conv> src;
        src.SetGlobalBuffer(ptr);
        const bool ptrAligned = (reinterpret_cast<uint64_t>(ptr) & (CopyBlockBytes - 1ULL)) == 0ULL;
        const bool bytesAligned = (bytes & (CopyBlockBytes - 1U)) == 0U;
        if (count == 1U) {
            if (ptrAligned && bytesAligned) {
                DataCopy(ub, src, channels);
            } else {
                DataCopyExtParams params{1, bytes, 0, 0, 0};
                DataCopyPad(ub, src, params, {false, 0, 0, 0});
            }
            return;
        }
        if (tokenStride >= channels && (tokenStride - channels) <= UINT32_MAX / sizeof(Conv)) {
            const uint32_t gapBytes = static_cast<uint32_t>((tokenStride - channels) * sizeof(Conv));
            if (ptrAligned && bytesAligned && (gapBytes & (CopyBlockBytes - 1U)) == 0U &&
                (gapBytes / CopyBlockBytes) <= UINT16_MAX) {
                DataCopy(ub, src,
                         {static_cast<uint16_t>(count), static_cast<uint16_t>(bytes / CopyBlockBytes),
                          static_cast<uint16_t>(gapBytes / CopyBlockBytes), 0});
                return;
            }
            DataCopyExtParams params{static_cast<uint16_t>(count), bytes, gapBytes, 0, 0};
            DataCopyPad(ub, src, params, {false, 0, 0, 0});
            return;
        }
        const uint32_t ubRowElems =
            ((bytes + CopyBlockBytes - 1U) / CopyBlockBytes) * (CopyBlockBytes / sizeof(Conv));
        for (uint32_t t = 0; t < count; ++t) {
            TransferVector<true>(src[static_cast<uint64_t>(t) * tokenStride], ub[t * ubRowElems], channels);
        }
    }

    __aicore__ inline void StorePwcConvChunk(__gm__ Conv *destination, uint64_t tokenStride, uint32_t begin,
                                             uint32_t count, uint32_t channelBegin, uint32_t channels,
                                             uint32_t ubOffsetElems)
    {
        auto ub = conv_.Get<Conv>()[ubOffsetElems];
        const uint32_t bytes = channels * sizeof(Conv);
        const uint64_t offset = static_cast<uint64_t>(channelBegin) + static_cast<uint64_t>(begin) * tokenStride;
        __gm__ Conv *ptr = destination + offset;
        GlobalTensor<Conv> dst;
        dst.SetGlobalBuffer(ptr);
        const bool ptrAligned = (reinterpret_cast<uint64_t>(ptr) & (CopyBlockBytes - 1ULL)) == 0ULL;
        const bool bytesAligned = (bytes & (CopyBlockBytes - 1U)) == 0U;
        if (count == 1U) {
            if (ptrAligned && bytesAligned) {
                DataCopy(dst, ub, channels);
            } else {
                DataCopyExtParams params{1, bytes, 0, 0, 0};
                DataCopyPad(dst, ub, params);
            }
            return;
        }
        if (tokenStride >= channels && (tokenStride - channels) <= UINT32_MAX / sizeof(Conv)) {
            const uint32_t gapBytes = static_cast<uint32_t>((tokenStride - channels) * sizeof(Conv));
            if (ptrAligned && bytesAligned && (gapBytes & (CopyBlockBytes - 1U)) == 0U &&
                (gapBytes / CopyBlockBytes) <= UINT16_MAX) {
                DataCopy(dst, ub,
                         {static_cast<uint16_t>(count), static_cast<uint16_t>(bytes / CopyBlockBytes), 0,
                          static_cast<uint16_t>(gapBytes / CopyBlockBytes)});
                return;
            }
            DataCopyExtParams params{static_cast<uint16_t>(count), bytes, 0, gapBytes, 0};
            DataCopyPad(dst, ub, params);
            return;
        }
        const uint32_t ubRowElems =
            ((bytes + CopyBlockBytes - 1U) / CopyBlockBytes) * (CopyBlockBytes / sizeof(Conv));
        for (uint32_t t = 0; t < count; ++t) {
            TransferVector<false>(dst[static_cast<uint64_t>(t) * tokenStride], ub[t * ubRowElems], channels);
        }
    }

    __aicore__ inline void LoadConvChunk(const ConvCursor &c, uint32_t shift, uint32_t begin, uint32_t count,
                                         uint32_t channelBegin, uint32_t channels, uint32_t ubOffsetElems)
    {
        if (c.isPwc) {
            LoadPwcConvChunk(c.sourceBase, c.tokenStride, shift, begin, count, channelBegin, channels, ubOffsetElems);
            return;
        }
        LoadConvChunk(c.sourceBase, c.channelStride, shift, begin, count, channelBegin, channels, ubOffsetElems);
    }

    __aicore__ inline void StoreConvChunk(const ConvCursor &c, __gm__ Conv *destination, uint32_t begin,
                                          uint32_t count, uint32_t channelBegin, uint32_t channels,
                                          uint32_t ubOffsetElems)
    {
        if (c.isPwc) {
            StorePwcConvChunk(destination, c.tokenStride, begin, count, channelBegin, channels, ubOffsetElems);
            return;
        }
        StoreConvChunk(destination, c.channelStride, begin, count, channelBegin, channels, ubOffsetElems);
    }

    __aicore__ inline void StepConvLoad(ConvCursor &c)
    {
        if (c.channel >= c.channelEnd) {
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
        Mutex::Lock<PIPE_MTE2>(convMutex_[0]);
        if (c.useBulk1D) {
            LoadBulkConv(c, c.curChannel, c.curCh);
        } else {
            LoadConvChunk(c, c.finalShift, c.curBegin, c.curCount, c.curChannel, c.curCh, 0);
            if (c.hasBoundary) {
                LoadConvChunk(c, c.boundaryShift, c.curBegin, c.curCount, c.curChannel, c.curCh, c.windowOffsetElems);
            }
        }
        Mutex::Unlock<PIPE_MTE2>(convMutex_[0]);
    }

    __aicore__ inline void StepConvStore(ConvCursor &c)
    {
        if (!c.inflight) {
            return;
        }
        if (c.useBulk1D) {
            Mutex::Lock<PIPE_V>(convMutex_[0]);
            GatherBulkConv(c, c.curChannel, c.curCh);
            Mutex::Unlock<PIPE_V>(convMutex_[0]);
            Mutex::Lock<PIPE_MTE3>(convMutex_[0]);
            StoreBulkConv(c, c.curChannel, c.curCh);
            Mutex::Unlock<PIPE_MTE3>(convMutex_[0]);
        } else {
            Mutex::Lock<PIPE_MTE3>(convMutex_[0]);
            if (c.hasBoundary) {
                StoreConvChunk(c, c.boundaryBase, c.curBegin, c.curCount, c.curChannel, c.curCh, c.windowOffsetElems);
            }
            StoreConvChunk(c, c.finalBase, c.curBegin, c.curCount, c.curChannel, c.curCh, 0);
            Mutex::Unlock<PIPE_MTE3>(convMutex_[0]);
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

    __aicore__ inline void DrainConv(ConvCursor &c)
    {
        if (c.useBulk1D) {
            uint32_t chBegin = 0, ch = 0, begin = 0, count = 0;
            while (PopConvChunk(c, c.maxChannels, c.prefix, chBegin, ch, begin, count)) {
                Mutex::Lock<PIPE_MTE2>(convMutex_[0]);
                LoadBulkConv(c, chBegin, ch);
                Mutex::Unlock<PIPE_MTE2>(convMutex_[0]);
                Mutex::Lock<PIPE_V>(convMutex_[0]);
                GatherBulkConv(c, chBegin, ch);
                Mutex::Unlock<PIPE_V>(convMutex_[0]);
                Mutex::Lock<PIPE_MTE3>(convMutex_[0]);
                StoreBulkConv(c, chBegin, ch);
                Mutex::Unlock<PIPE_MTE3>(convMutex_[0]);
            }
            return;
        }

        constexpr uint32_t halfElems = ConvBufBytes / (2 * sizeof(Conv));
        constexpr uint32_t quarterElems = ConvBufBytes / (4 * sizeof(Conv));
        const uint32_t ppWindowCap = c.hasBoundary ? (ConvBufBytes / 4) : (ConvBufBytes / 2);
        uint32_t ppTokenTile = 0;
        uint32_t ppMaxChannels = 0;
        if (c.isPwc) {
            ppMaxChannels = c.maxChannels;
            const uint32_t alignedRowBytes =
                ((ppMaxChannels * sizeof(Conv) + CopyBlockBytes - 1U) / CopyBlockBytes) * CopyBlockBytes;
            ppTokenTile = ppWindowCap / alignedRowBytes;
            if (ppTokenTile == 0U) {
                ppTokenTile = 1U;
            }
            if (ppTokenTile > c.prefix) {
                ppTokenTile = c.prefix;
            }
            if (ppTokenTile > UINT16_MAX) {
                ppTokenTile = UINT16_MAX;
            }
        } else {
            ComputeConvTile(c.prefix, ppWindowCap, ppTokenTile, ppMaxChannels);
        }

        uint32_t curChBegin = 0, curCh = 0, curBegin = 0, curCount = 0;
        if (!PopConvChunk(c, ppMaxChannels, ppTokenTile, curChBegin, curCh, curBegin, curCount)) {
            return;
        }
        Mutex::Lock<PIPE_MTE2>(convMutex_[0]);
        LoadConvChunk(c, c.finalShift, curBegin, curCount, curChBegin, curCh, 0);
        if (c.hasBoundary) {
            LoadConvChunk(c, c.boundaryShift, curBegin, curCount, curChBegin, curCh, quarterElems);
        }
        Mutex::Unlock<PIPE_MTE2>(convMutex_[0]);

        uint32_t pp = 0;
        bool usedSlot1 = false;
        uint32_t nextChBegin = 0, nextCh = 0, nextBegin = 0, nextCount = 0;
        while (PopConvChunk(c, ppMaxChannels, ppTokenTile, nextChBegin, nextCh, nextBegin, nextCount)) {
            const uint32_t nextPp = pp ^ 1U;
            usedSlot1 = true;
            const uint32_t nextBase = nextPp * halfElems;
            Mutex::Lock<PIPE_MTE2>(convMutex_[nextPp]);
            LoadConvChunk(c, c.finalShift, nextBegin, nextCount, nextChBegin, nextCh, nextBase);
            if (c.hasBoundary) {
                LoadConvChunk(c, c.boundaryShift, nextBegin, nextCount, nextChBegin, nextCh, nextBase + quarterElems);
            }
            Mutex::Unlock<PIPE_MTE2>(convMutex_[nextPp]);

            const uint32_t curBase = pp * halfElems;
            Mutex::Lock<PIPE_MTE3>(convMutex_[pp]);
            if (c.hasBoundary) {
                StoreConvChunk(c, c.boundaryBase, curBegin, curCount, curChBegin, curCh, curBase + quarterElems);
            }
            StoreConvChunk(c, c.finalBase, curBegin, curCount, curChBegin, curCh, curBase);
            Mutex::Unlock<PIPE_MTE3>(convMutex_[pp]);

            curChBegin = nextChBegin;
            curCh = nextCh;
            curBegin = nextBegin;
            curCount = nextCount;
            pp = nextPp;
        }

        const uint32_t lastBase = pp * halfElems;
        Mutex::Lock<PIPE_MTE3>(convMutex_[pp]);
        if (c.hasBoundary) {
            StoreConvChunk(c, c.boundaryBase, curBegin, curCount, curChBegin, curCh, lastBase + quarterElems);
        }
        StoreConvChunk(c, c.finalBase, curBegin, curCount, curChBegin, curCh, lastBase);
        Mutex::Unlock<PIPE_MTE3>(convMutex_[pp]);

        if (usedSlot1) {
            Mutex::Lock<PIPE_MTE2>(convMutex_[1]);
            Mutex::Unlock<PIPE_MTE2>(convMutex_[1]);
        }
    }

    Request nextRequest_;
    uint64_t cachedReqId_;
    uint64_t nextWork_;
    uint64_t group_;
    uint64_t groupWorkCount_;
    uint64_t groupStartStep_;
    uint64_t activeWorkCount_;
    uint32_t activeCount_;
    bool useCompactSchedule_;
    uint16_t activeRequests_[MaxCompactRequests];
    uint32_t nextPrimedHeads_;
    MutexID stateMutex_[A5StateSlots];
    MutexID finalMutex_[A5FinalSlots];
    MutexID inputMutex_[A5InputSlots];
    MutexID bndMutex_[A5BndSlots];
    MutexID convMutex_[2];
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
    StateLayout nextLayout_, stateLayout_;
    const CommitTiling *data_;
    uint64_t layer_;
    uint64_t correctionBlockBase_;
    uint64_t keyBlockBase_;
    uint64_t decayBlockBase_;
    uint64_t nextConvBase_;
    bool hasNextConvBase_;
    TPipe pipe_;
    TBuf<TPosition::VECCALC> statePool_, finalPool_, boundaryPool_, kPool_, gPool_, cPool_;
    TBuf<TPosition::VECCALC> conv_;
    __gm__ const uint64_t *stateTbl_;
    __gm__ const uint64_t *corrTbl_;
    __gm__ const uint64_t *convTbl_;
    __gm__ const uint64_t *keyTbl_;
    __gm__ const uint64_t *decayTbl_;
    __gm__ const int32_t *boundaryCommit_;
    __gm__ const int32_t *stateIndices_;
    __gm__ const int32_t *stateCommitLens_;
    __gm__ const int32_t *finalIndices_;
    __gm__ const int32_t *boundaryIndices_;
    __gm__ const int32_t *boundaryLens_;
};
} // 命名空间 KdaRecoverssm
