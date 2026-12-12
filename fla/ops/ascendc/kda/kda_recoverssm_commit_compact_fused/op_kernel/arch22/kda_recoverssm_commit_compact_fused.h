#pragma once

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "../kda_recoverssm_strided_io.h"
#include "../kda_recoverssm_bf16.h"
#include "../kda_recoverssm_commit_compact_fused_tiling.h"

namespace KdaRecoverssm
{
using namespace AscendC;

template <uint32_t Mode> class CommitKernel
{
    static constexpr uint32_t RowsPerHeadTile = A2A3Rows;
    static constexpr uint32_t CoefficientsPerBatch = 2;
    static constexpr uint32_t CoefficientPairBytes = CoefficientsPerBatch * A2CoefficientSlotBytes;
    static constexpr uint32_t Fp32ShortTokens = A2A3TokenTile / 2;
    static_assert(A2CoefficientOffset + CoefficientsPerBatch * Fp32ShortTokens * KeyDim *
                  (sizeof(float) + sizeof(bfloat16_t)) <= CoefficientPairBytes);
    using State = std::conditional_t<(Mode & StateBf16Mask) != 0, bfloat16_t, float>;
    using Correction = float;
    using Key = bfloat16_t;
    using Decay = bfloat16_t;
    // Both convolution formats are copied verbatim, including signed zero and NaN payloads.
    using Conv = uint16_t;

public:
    __aicore__ inline void Init(const CommitTiling &tiling, GM_ADDR state, GM_ADDR correction, GM_ADDR conv,
                                GM_ADDR key, GM_ADDR decay, GM_ADDR stateIndices, GM_ADDR commitLens,
                                GM_ADDR finalIndices, GM_ADDR stateLens, GM_ADDR boundaryCommit,
                                GM_ADDR boundaryIndices, GM_ADDR boundaryLens, GM_ADDR workspace)
    {
        data_ = tiling;
        strideWorkspace_ = workspace + static_cast<uint64_t>(GetBlockIdx()) * StrideWorkspaceBytes;

        statePages_.Init(state);
        if constexpr (std::is_same_v<State, float>) {
            if (data_.alignMode && UseFp32ShortWindow() &&
                data_.stride.state[ColumnAxis] == 1 && data_.stride.state[RowAxis] == KeyDim) {
                auto *base = statePages_.GetDataPtr<State>(0);
                GlobalTensor<State> uncached;
                uncached.SetGlobalBuffer(base);
                uncached.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                stateReadOffset_ = reinterpret_cast<uint64_t>(uncached.GetPhyAddr()) -
                                   reinterpret_cast<uint64_t>(base);
            }
        }
        correctionPages_.Init(correction);
        convPages_.Init(conv);
        keyPages_.Init(key);
        decayPages_.Init(decay);
        stateLens_ = reinterpret_cast<__gm__ const int32_t *>(stateLens);
        boundaryCommit_ = reinterpret_cast<__gm__ const int32_t *>(boundaryCommit);
        stateIndices_ = reinterpret_cast<__gm__ const int32_t *>(stateIndices);
        commitLens_ = reinterpret_cast<__gm__ const int32_t *>(commitLens);
        finalIndices_ = reinterpret_cast<__gm__ const int32_t *>(finalIndices);
        boundaryIndices_ = reinterpret_cast<__gm__ const int32_t *>(boundaryIndices);
        boundaryLens_ = reinterpret_cast<__gm__ const int32_t *>(boundaryLens);

        constexpr uint32_t correctionBytes = A2A3TokenTile * A2A3Rows * sizeof(float);
        const bool needsPackedInput = std::is_same_v<State, bfloat16_t> && !UsesPackedStateSlots();
        const uint32_t stateBytes = needsPackedInput ? A2LiveSlotWithPackedInputBytes : A2LiveSlotBytes;
        pipe_.InitBuffer(kg0_, CoefficientPairBytes);
        pipe_.InitBuffer(c0_, correctionBytes);
        pipe_.InitBuffer(kg1_, CoefficientPairBytes);
        pipe_.InitBuffer(c1_, correctionBytes);
        pipe_.InitBuffer(state0_, stateBytes);
        pipe_.InitBuffer(state1_, stateBytes);
        pipe_.InitBuffer(boundary_, A2A3Rows * StateRowBytes);
        pipe_.InitBuffer(scratch_, ScratchBytes);
        pipe_.InitBuffer(conv_, ConvUbBytes);
        pipe_.InitBuffer(strideTile_, StrideTileBytes);
    }

    __aicore__ inline void Process()
    {
        const uint64_t block = GetBlockIdx();
        const uint64_t group = block / 2;
        const uint64_t lane = block % 2;
        uint64_t work = group;
        bool primed = false;
        bool firstSlot = false;
        InitShortHeadEvents();

        while (work < data_.workCount) {
            // With enough layers, spread each request over all groups.
            const bool layerFirst = data_.layers >= data_.groups;
            const auto [layer, request] = WorkAssignment(work, layerFirst);
            Request current;
            if (!ReadRequest(request, current)) {
                work += data_.groups;
                continue;
            }
            const auto source = current.source;
            const auto tokens = current.tokens;
            const auto destination = current.destination;
            const auto boundary = current.boundary;
            const uint32_t rowStart = static_cast<uint32_t>(lane * data_.rowsPerAiv);
            SetRequestLayout(layer, current, ReadStateLayout(layer));
            const uint32_t prefix = data_.history - data_.cacheTokens + 1;
            const uint64_t slotBytes = (prefix * sizeof(Conv) + CopyBlockBytes - 1) / CopyBlockBytes * CopyBlockBytes;
            const uint32_t windows = boundary < 0 ? 1U : 2U;
            const bool stagedConv = slotBytes * ChannelsPerAiv() <= ConvUbBytes / windows &&
                                    data_.stride.conv[TokenAxis] == 1;
            if (static_cast<uint32_t>(tokens) <= data_.tokensPerSlot) {
                const bool wasPrimed = primed;
                const bool currentSlot = firstSlot;
                primed = false;
                const uint64_t nextWork = work + data_.groups;
                const auto [nextLayer, nextIndex] = WorkAssignment(nextWork, layerFirst);
                Request next;
                const bool hasNext = nextWork < data_.workCount && ReadRequest(nextIndex, next) &&
                                     static_cast<uint32_t>(next.tokens) <= data_.tokensPerSlot;
                PrefetchPlan prefetch{};
                if (hasNext) {
                    prefetch = {next, ReadStateLayout(nextLayer), nextLayer};
                    primed = CanPrefetch(current, prefetch);
                }
                // The next request starts in the slot opposite this request's last head.
                firstSlot = currentSlot ^ static_cast<bool>(data_.heads & 1U);
                if (currentSlot) {
                    ReplayShortHeads<1>(current, rowStart, stagedConv, wasPrimed, primed ? &prefetch : nullptr);
                } else {
                    ReplayShortHeads<0>(current, rowStart, stagedConv, wasPrimed, primed ? &prefetch : nullptr);
                }
                if (!primed) {
                    firstSlot = false;
                }
            } else {
                ReplayHeads(layer, current, rowStart, stagedConv);
            }
            work += data_.groups;
            if (stagedConv) {
                // Both staged input windows are ready before either GM write, including in-place commits.
                Sync<HardEvent::MTE2_MTE3>();
                if (boundary >= 0) {
                    StageConvWindow<false>(layer, boundary, 0, rowStart, true);
                }
                StageConvWindow<false>(layer, destination, 0, rowStart);
                Sync<HardEvent::MTE3_MTE2>();
            } else {
                Compact(layer, source, destination, boundary, tokens, current.boundaryStep, lane);
            }
        }
        ReleaseShortHeadEvents();
        // Repeated FP32 vector instructions use 64 lanes and clear the high mask word.
        ResetMask();
    }

private:
    template <HardEvent Event> __aicore__ inline void Sync()
    {
        const auto event = pipe_.AllocEventID<Event>();
        SetFlag<Event>(event);
        WaitFlag<Event>(event);
        pipe_.ReleaseEventID<Event>(event);
    }

    struct AssignedWork {
        uint64_t layer;
        uint64_t request;
    };

    __aicore__ inline AssignedWork WorkAssignment(uint64_t work, bool layerFirst) const
    {
        if constexpr (std::is_same_v<State, float>) {
            if (data_.alignMode && layerFirst && work < data_.workCount) {
                const uint64_t fullLayers = (data_.layers / data_.groups) * data_.groups;
                const uint64_t fullWork = fullLayers * data_.requests;
                if (work < fullWork) {
                    const uint64_t local = work / data_.groups;
                    const uint64_t layer = (local / data_.requests) * data_.groups + work % data_.groups;
                    return {layer, (local % data_.requests + layer) % data_.requests};
                }
                const uint64_t tailLayers = data_.layers - fullLayers;
                const uint64_t tailWork = tailLayers * data_.requests;
                const uint64_t offset = work - fullWork;
                const uint64_t wave = offset / data_.groups;
                const uint64_t begin = wave * data_.groups;
                const uint64_t remain = tailWork - begin;
                const uint64_t width = remain < data_.groups ? remain : data_.groups;
                const uint64_t lane = offset % data_.groups;
                const uint64_t index = begin + ((wave & 1U) == 0 ? lane : width - 1 - lane);
                return {fullLayers + index % tailLayers, index / tailLayers};
            }
        }
        const uint64_t layer = layerFirst ? work % data_.layers : work / data_.requests;
        return {layer, layerFirst ? RequestForLayer(work, layer) : work % data_.requests};
    }

    __aicore__ inline uint64_t RequestForLayer(uint64_t work, uint64_t layer) const
    {
        const uint64_t request = work / data_.layers;
        if constexpr (std::is_same_v<State, float>) {
            return (request + layer) % data_.requests;
        }
        return request;
    }

    __aicore__ inline bool ValidBlock(int32_t block) const
    {
        return block >= 0 && block > data_.nullBlockId && static_cast<uint64_t>(block) < data_.blocks;
    }

    struct StateLayout {
        uint64_t base, block, head, row, column;
    };

    __aicore__ inline StateLayout ReadStateLayout(uint64_t layer)
    {
        const auto &p = data_.stride.state;
        return {reinterpret_cast<uint64_t>(statePages_.GetDataPtr<State>(layer)),
                p[OuterAxis], p[HeadAxis], p[RowAxis], p[ColumnAxis]};
    }

    __aicore__ inline uint64_t StateAddress(int32_t block, uint64_t head, uint32_t rowStart) const
    {
        return stateLayout_.base +
               sizeof(State) * (block * stateLayout_.block + head * stateLayout_.head + rowStart * stateLayout_.row);
    }

    __aicore__ inline uint64_t KeyHead(uint64_t valueHead) const
    {
        return data_.valueHeadsPerKeyHead == 1 ? valueHead : valueHead / data_.valueHeadsPerKeyHead;
    }

    __aicore__ inline void BindRecords(uint64_t layer, uint64_t record)
    {
        const auto &pages = data_.stride;
        const auto &corr = pages.correction;
        correctionBlockBase_ = reinterpret_cast<uint64_t>(correctionPages_.GetDataPtr<Correction>(layer)) + sizeof(Correction) * record * corr[OuterAxis];
        correctionHeadStride_ = corr[HeadAxis];
        correctionTokenStride_ = corr[RowAxis];
        correctionVStride_ = corr[ColumnAxis];
        const auto &key = pages.key;
        k_.SetGlobalBuffer(keyPages_.GetDataPtr<Key>(layer) + record * key[OuterAxis]);
        keyHeadStride_ = key[HeadAxis];
        keyTokenStride_ = key[RowAxis];
        keyColumnStride_ = key[ColumnAxis];
        const auto &decay = pages.decay;
        g_.SetGlobalBuffer(decayPages_.GetDataPtr<Decay>(layer) + record * decay[OuterAxis]);
        decayHeadStride_ = decay[HeadAxis];
        decayTokenStride_ = decay[RowAxis];
        decayColumnStride_ = decay[ColumnAxis];
    }

    template <bool Load, typename T>
    __aicore__ inline void TransferVector(GlobalTensor<T> gm, LocalTensor<T> ub, uint32_t count, uint64_t stride)
    {
        if (stride == 1) {
            const DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            if constexpr (Load) {
                DataCopyPad(ub, gm, params, {false, 0, 0, 0});
            } else {
                DataCopyPad(gm, ub, params);
            }
            return;
        }
        TransferStrided<Load>(gm, ub, count, stride, strideWorkspace_, strideTile_.Get<T>(), pipe_);
    }

    template <bool Load>
    __aicore__ inline void TransferState(GlobalTensor<State> gm, LocalTensor<State> ub, uint32_t rows,
                                         const StateLayout &layout)
    {
        if constexpr (std::is_same_v<State, float>) {
            if (requestReadOffset_ != 0 && reinterpret_cast<uint64_t>(gm.GetPhyAddr()) % CopyBlockBytes == 0) {
                constexpr uint16_t rowBlocks = KeyDim * sizeof(State) / CopyBlockBytes;
                constexpr uint16_t paddingBlocks = StateRowBlocks - rowBlocks;
                const DataCopyParams params{
                    static_cast<uint16_t>(rows), rowBlocks, Load ? 0 : paddingBlocks, Load ? paddingBlocks : 0};
                if constexpr (Load) {
                    DataCopy(ub, gm, params);
                } else {
                    DataCopy(gm, ub, params);
                }
                return;
            }
        }
        if (TransferStateRows<Load>(gm, ub, rows, layout.row, layout.column)) {
            return;
        }
        constexpr uint32_t ubPitch = std::is_same_v<State, float> ? StateRowFloats : KeyDim;
        for (uint32_t r = 0; r < rows; ++r) {
            TransferVector<Load>(gm[r * layout.row], ub[r * ubPitch], KeyDim, layout.column);
        }
    }

    __aicore__ inline void ReadState(uint64_t address, LocalTensor<float> destination, const StateLayout &layout)
    {
        GlobalTensor<State> source;
        if constexpr (std::is_same_v<State, float>) {
            if (address % CopyBlockBytes == 0) {
                address += requestReadOffset_;
            }
        }
        source.SetGlobalBuffer(reinterpret_cast<__gm__ State *>(address));

        if constexpr (std::is_same_v<State, bfloat16_t>) {
            TransferState<true>(source, PackedInput(destination), data_.rowsPerAiv, layout);
        } else {
            TransferState<true>(source, destination, data_.rowsPerAiv, layout);
        }
    }

    __aicore__ inline LocalTensor<bfloat16_t> PackedInput(LocalTensor<float> live)
    {
        return live[A2A3Rows * StateRowFloats].ReinterpretCast<bfloat16_t>();
    }

    template <bool Pack>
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
        PipeBarrier<PIPE_V>();
    }

    struct Request {
        uint64_t record;
        int32_t source, tokens, destination, boundary, boundaryStep;
    };

    struct PrefetchPlan {
        Request item;
        StateLayout layout;
        uint64_t layer;
    };

    __aicore__ inline void SetRequestLayout(uint64_t layer, const Request &item, const StateLayout &layout)
    {
        layer_ = layer;
        stateLayout_ = layout;
        if constexpr (std::is_same_v<State, float>) {
            // ReadRequest sets boundary only when this request writes a separate snapshot.
            requestReadOffset_ = item.boundary >= 0 ? stateReadOffset_ : 0;
        }
        BindRecords(layer, item.record);
    }

    __aicore__ inline bool CanPrefetch(const Request &current, const PrefetchPlan &next) const
    {
        // Only head 0 is prefetched. Compare its span against every head in each write target.
        const uint64_t readBegin = next.layout.base + next.item.source * next.layout.block * sizeof(State);
        const uint64_t readBytes =
            ((ValueDim - 1) * next.layout.row + (KeyDim - 1) * next.layout.column + 1) * sizeof(State);
        const uint64_t writeBytes = ((data_.heads - 1) * stateLayout_.head +
            (ValueDim - 1) * stateLayout_.row + (KeyDim - 1) * stateLayout_.column + 1) * sizeof(State);
        const uint64_t finalBegin = StateAddress(current.destination, 0, 0);
        if (readBegin < finalBegin + writeBytes && finalBegin < readBegin + readBytes) {
            return false;
        }
        if (current.boundary >= 0) {
            const uint64_t boundaryBegin = StateAddress(current.boundary, 0, 0);
            if (readBegin < boundaryBegin + writeBytes && boundaryBegin < readBegin + readBytes) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline bool ReadRequest(uint64_t request, Request &item)
    {
        item.record = request;
        item.tokens = commitLens_[request * data_.requestPitch[1]];
        if (item.tokens <= 0 || static_cast<uint32_t>(item.tokens) > data_.cacheTokens) {
            return false;
        }
        item.source = stateIndices_[request * data_.requestPitch[0]];
        item.destination = finalIndices_[request * data_.requestPitch[2]];
        if (!ValidBlock(item.source) || !ValidBlock(item.destination)) {
            return false;
        }
        item.boundary = NoBoundary;
        item.boundaryStep = 0;
        if (!data_.alignMode) {
            return true;
        }
        const auto ordinary = stateLens_[request * data_.requestPitch[3]];
        const auto aligned = boundaryCommit_[request * data_.requestPitch[4]];
        if (ordinary == item.tokens && aligned == 0) {
            return true;
        }
        if (ordinary != 0 || aligned != item.tokens) {
            return false;
        }
        const auto target = boundaryIndices_[request * data_.requestPitch[5]];
        const auto cut = boundaryLens_[request * data_.requestPitch[6]];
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

    __aicore__ inline void FinishStateLoad(LocalTensor<float> destination)
    {
        Sync<HardEvent::MTE2_V>();
        if constexpr (std::is_same_v<State, bfloat16_t>) {
            CastState<false>(destination, PackedInput(destination));
        }
    }

    template <bool WaitForWrite = true, bool WaitForVector = true>
    __aicore__ inline void WriteState(int32_t block, uint64_t head, uint32_t rowStart, LocalTensor<State> source)
    {
        const uint64_t address = StateAddress(block, head, rowStart);
        GlobalTensor<State> destination;
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ State *>(address));
        if constexpr (WaitForVector) {
            Sync<HardEvent::V_MTE3>();
            Sync<HardEvent::MTE2_MTE3>();
        }
        TransferState<false>(destination, source, data_.rowsPerAiv, stateLayout_);
        if constexpr (WaitForWrite) {
            Sync<HardEvent::MTE3_S>();
        }
    }

    template <bool WaitForWrite = true>
    __aicore__ inline void StoreState(int32_t block, uint64_t head, uint32_t rowStart, LocalTensor<float> source)
    {
        if constexpr (std::is_same_v<State, bfloat16_t>) {
            // The shared snapshot/packing buffer may still be read by MTE3.
            Sync<HardEvent::MTE3_V>();
            auto packed = boundary_.Get<State>();
            CastState<true>(source, packed);
            WriteState<WaitForWrite>(block, head, rowStart, packed);
        } else {
            WriteState<WaitForWrite>(block, head, rowStart, source);
        }
    }

    __aicore__ inline bool UseFp32ShortWindow() const
    {
        if constexpr (std::is_same_v<State, float>) {
            return data_.cacheTokens <= Fp32ShortTokens;
        }
        return false;
    }

    // Use spare capacity after the FP32 destination to expand a short coefficient batch in one Cast.
    __aicore__ inline bool HasSeparateCoefficientInput(uint32_t tokens) const
    {
        constexpr uint32_t packedPerFloat = sizeof(float) / sizeof(bfloat16_t);
        return tokens * (packedPerFloat + 1) <= data_.tokensPerSlot * packedPerFloat;
    }

    __aicore__ inline LocalTensor<float> Coefficient(uint32_t slot)
    {
        return (slot == 0 ? kg0_ : kg1_).Get<float>()[A2CoefficientOffset / sizeof(float)];
    }

    __aicore__ inline LocalTensor<float> DecayCoefficient(LocalTensor<float> key, uint32_t count)
    {
        const uint32_t gateOffset = UseFp32ShortWindow() ? count * KeyDim :
                                    A2CoefficientSlotBytes / sizeof(float);
        return key[gateOffset];
    }

    __aicore__ inline LocalTensor<bfloat16_t> CoefficientInput(LocalTensor<float> slot, uint32_t tokens)
    {
        const uint32_t elements = tokens * KeyDim;
        if (HasSeparateCoefficientInput(tokens)) {
            return slot[elements].ReinterpretCast<bfloat16_t>();
        }
        return InputView<bfloat16_t>(slot, elements);
    }

    __aicore__ inline void DecodeCoefficient(LocalTensor<float> slot, uint32_t tokens)
    {
        if (HasSeparateCoefficientInput(tokens)) {
            Cast(slot, CoefficientInput(slot, tokens), RoundMode::CAST_NONE, tokens * KeyDim);
        } else {
            ExpandBf16(slot, tokens * KeyDim);
        }
    }

    __aicore__ inline void LoadBatch(uint64_t head, uint32_t tokenStart, uint32_t count, uint32_t slot,
                                     uint32_t rowStart)
    {
        auto key = Coefficient(slot);
        auto gate = DecayCoefficient(key, count);
        auto correction = slot == 0 ? c0_.Get<float>() : c1_.Get<float>();
        // Pack the two BF16 inputs after their non-overlapping FP32 output views.
        const bool combined = UseFp32ShortWindow();
        const uint32_t elements = count * KeyDim;
        const auto keyInput = combined ? key[CoefficientsPerBatch * elements].template ReinterpretCast<bfloat16_t>() :
                                        CoefficientInput(key, count);
        const auto decayInput = combined ? keyInput[elements] : CoefficientInput(gate, count);
        const auto correctionInput = InputView<Correction>(correction, count * data_.rowsPerAiv);
        const uint64_t keyHead = KeyHead(head);
        const uint64_t firstCorrection =
            correctionBlockBase_ +
            sizeof(Correction) * (head * correctionHeadStride_ + tokenStart * correctionTokenStride_ +
                                  rowStart * correctionVStride_);
        const uint32_t rows = data_.rowsPerAiv;
        if (keyColumnStride_ == 1 && keyTokenStride_ == KeyDim &&
            decayColumnStride_ == 1 && decayTokenStride_ == KeyDim &&
            correctionVStride_ == 1 && correctionTokenStride_ >= rows &&
            correctionTokenStride_ - rows <= UINT32_MAX / sizeof(Correction)) {
            const uint64_t tokenOffset = static_cast<uint64_t>(tokenStart) * KeyDim;
            TransferVector<true>(k_[keyHead * keyHeadStride_ + tokenOffset], keyInput, count * KeyDim, 1);
            TransferVector<true>(g_[keyHead * decayHeadStride_ + tokenOffset], decayInput, count * KeyDim, 1);
            GlobalTensor<Correction> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ Correction *>(firstCorrection));
            const DataCopyExtParams params{static_cast<uint16_t>(count), static_cast<uint32_t>(rows * sizeof(Correction)),
                static_cast<uint32_t>((correctionTokenStride_ - rows) * sizeof(Correction)), 0, 0};
            DataCopyPad(correctionInput, source, params, {false, 0, 0, 0});
            return;
        }

        for (uint32_t token = 0; token < count; ++token) {
            auto kSource = k_[keyHead * keyHeadStride_ + (tokenStart + token) * keyTokenStride_];
            auto gSource = g_[keyHead * decayHeadStride_ + (tokenStart + token) * decayTokenStride_];
            TransferVector<true>(kSource, keyInput[token * KeyDim], KeyDim, keyColumnStride_);
            TransferVector<true>(gSource, decayInput[token * KeyDim], KeyDim, decayColumnStride_);
            GlobalTensor<Correction> correctionSource;
            const uint64_t corrAddress = firstCorrection + token * correctionTokenStride_ * sizeof(Correction);
            correctionSource.SetGlobalBuffer(reinterpret_cast<__gm__ Correction *>(corrAddress));
            TransferVector<true>(correctionSource, correctionInput[token * data_.rowsPerAiv], data_.rowsPerAiv,
                                 correctionVStride_);
        }
    }

    template <typename T> __aicore__ inline void DecodeFloat(LocalTensor<float> values, uint32_t count)
    {
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            ExpandBf16(values, count);
        }
    }

    __aicore__ inline void DecodeBatch(uint32_t slot, uint32_t count)
    {
        auto key = Coefficient(slot);
        auto correction = slot == 0 ? c0_.Get<float>() : c1_.Get<float>();
        if (UseFp32ShortWindow()) {
            const uint32_t elements = CoefficientsPerBatch * count * KeyDim;
            Cast(key, key[elements].template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, elements);
        } else {
            DecodeCoefficient(key, count);
            DecodeCoefficient(DecayCoefficient(key, count), count);
        }
        DecodeFloat<Correction>(correction, count * data_.rowsPerAiv);
        // Coefficient conversion completes before replay reads the FP32 views.
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadHead(const Request &item, uint64_t head, uint32_t rowStart,
                                     uint32_t stateSlot, uint32_t inputSlot)
    {
        auto live = stateSlot == 0 ? state0_.Get<float>() : state1_.Get<float>();
        if constexpr (std::is_same_v<State, bfloat16_t>) {
            if (UsesPackedStateSlots()) {
                GlobalTensor<State> source;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ State *>(StateAddress(item.source, head, rowStart)));
                TransferState<true>(source, PackedStateSlot(stateSlot), data_.rowsPerAiv, stateLayout_);
            } else {
                ReadState(StateAddress(item.source, head, rowStart), live, stateLayout_);
            }
        } else {
            ReadState(StateAddress(item.source, head, rowStart), live, stateLayout_);
        }
        const uint32_t tokens = static_cast<uint32_t>(item.tokens);
        const uint32_t count = tokens < data_.tokensPerSlot ? tokens : data_.tokensPerSlot;
        LoadBatch(head, 0, count, inputSlot, rowStart);
    }

    // Short heads use the two BF16 halves of the existing snapshot buffer.
    // Each half follows its matching state slot's MTE3 -> MTE2 -> V reuse events.
    __aicore__ inline bool UsesPackedStateSlots() const
    {
        return data_.cacheTokens <= data_.tokensPerSlot;
    }

    __aicore__ inline LocalTensor<State> PackedStateSlot(uint32_t slot)
    {
        return boundary_.Get<State>()[slot * data_.rowsPerAiv * KeyDim];
    }

    __aicore__ inline void InitShortHeadEvents()
    {
        for (uint32_t slot = 0; slot < 2; ++slot) {
            inputReady_[slot] = pipe_.AllocEventID<HardEvent::MTE2_V>();
            slotFree_[slot] = pipe_.AllocEventID<HardEvent::MTE3_MTE2>();
            SetFlag<HardEvent::MTE3_MTE2>(slotFree_[slot]);
        }
    }

    __aicore__ inline void ReleaseShortHeadEvents()
    {
        for (uint32_t slot = 0; slot < 2; ++slot) {
            WaitFlag<HardEvent::MTE3_MTE2>(slotFree_[slot]);
            pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(slotFree_[slot]);
            pipe_.ReleaseEventID<HardEvent::MTE2_V>(inputReady_[slot]);
        }
    }

    template <uint32_t Slot>
    __aicore__ inline void LoadShortHead(const Request &item, uint64_t head, uint32_t rowStart)
    {
        WaitFlag<HardEvent::MTE3_MTE2>(slotFree_[Slot]);
        LoadHead(item, head, rowStart, Slot, Slot);
        SetFlag<HardEvent::MTE2_V>(inputReady_[Slot]);
    }

    template <uint32_t Slot>
    __aicore__ inline void ReplayShortHead(const Request &item, uint64_t head, uint32_t rowStart, bool stagedConv,
                                           const PrefetchPlan *prefetch)
    {
        const uint32_t tokens = static_cast<uint32_t>(item.tokens);
        auto live = Slot == 0 ? state0_.Get<float>() : state1_.Get<float>();
        WaitFlag<HardEvent::MTE2_V>(inputReady_[Slot]);
        if constexpr (std::is_same_v<State, bfloat16_t>) {
            if (UsesPackedStateSlots()) {
                CastState<false>(live, PackedStateSlot(Slot));
            } else {
                CastState<false>(live, PackedInput(live));
            }
        }
        if (stagedConv) {
            StageConvWindow<true>(layer_, item.source, tokens - 1, rowStart);
            if (item.boundary >= 0) {
                StageConvWindow<true>(layer_, item.source, item.boundaryStep - 1, rowStart, true);
            }
        }
        if (head + 1 < data_.heads) {
            LoadShortHead<Slot ^ 1U>(item, head + 1, rowStart);
        } else if (prefetch != nullptr) {
            const auto currentLayout = stateLayout_;
            const uint64_t currentLayer = layer_;
            SetRequestLayout(prefetch->layer, prefetch->item, prefetch->layout);
            LoadShortHead<Slot ^ 1U>(prefetch->item, 0, rowStart);
            SetRequestLayout(currentLayer, item, currentLayout);
        }
        DecodeBatch(Slot, tokens);
        auto key = Coefficient(Slot);
        auto gate = DecayCoefficient(key, tokens);
        auto correction = Slot == 0 ? c0_.Get<float>() : c1_.Get<float>();
        if constexpr (std::is_same_v<State, float>) {
            if (item.boundary >= 0) {
                ReplayShortFp32Snapshots(item, head, rowStart, live, key, gate, correction);
                SetFlag<HardEvent::MTE3_MTE2>(slotFree_[Slot]);
                return;
            }
        }
        ReplayToken(live, key, gate, correction, 0, tokens, item.boundary, item.boundaryStep, head, rowStart, Slot);
        if constexpr (std::is_same_v<State, bfloat16_t>) {
            if (UsesPackedStateSlots()) {
                if (item.boundary >= 0) {
                    Sync<HardEvent::MTE3_V>();
                }
                auto packed = PackedStateSlot(Slot);
                CastState<true>(live, packed);
                WriteState<false>(item.destination, head, rowStart, packed);
            } else {
                StoreState<false>(item.destination, head, rowStart, live);
            }
        } else {
            StoreState<false>(item.destination, head, rowStart, live);
        }
        SetFlag<HardEvent::MTE3_MTE2>(slotFree_[Slot]);
    }

    template <uint32_t FirstSlot>
    __aicore__ inline void ReplayShortHeads(const Request &item, uint32_t rowStart, bool stagedConv, bool primed,
                                            const PrefetchPlan *prefetch)
    {
        if (!primed) {
            LoadShortHead<FirstSlot>(item, 0, rowStart);
        }
        // Keep the two live state addresses distinct in the generated code.
        for (uint64_t head = 0; head < data_.heads; head += 2) {
            ReplayShortHead<FirstSlot>(item, head, rowStart, stagedConv && head == 0, prefetch);
            if (head + 1 < data_.heads) {
                ReplayShortHead<FirstSlot ^ 1U>(item, head + 1, rowStart, false, prefetch);
            }
        }
        if (!stagedConv) {
            Sync<HardEvent::MTE3_S>();
        }
    }

    __aicore__ inline void ReplayHeads(uint64_t layer, const Request &item, uint32_t rowStart, bool stagedConv)
    {
        layer_ = layer;
        const uint32_t tokens = static_cast<uint32_t>(item.tokens);
        const uint32_t firstStateSlot = 0;
        uint32_t inputSlot = firstStateSlot;
        LoadHead(item, 0, rowStart, firstStateSlot, inputSlot);
        for (uint64_t head = 0; head < data_.heads; ++head) {
            const uint32_t liveSlot = firstStateSlot ^ (head & 1U);
            auto live = liveSlot == 0 ? state0_.Get<float>() : state1_.Get<float>();
            FinishStateLoad(live);
            auto result = live;
            if (stagedConv && head == 0) {
                StageConvWindow<true>(layer, item.source, tokens - 1, rowStart);
                if (item.boundary >= 0) {
                    StageConvWindow<true>(layer, item.source, item.boundaryStep - 1, rowStart, true);
                }
            }
            for (uint32_t start = 0; start < tokens;) {
                const uint32_t remaining = tokens - start;
                const uint32_t count = remaining < data_.tokensPerSlot ? remaining : data_.tokensPerSlot;
                const uint32_t nextStart = start + count;
                if (start != 0) {
                    Sync<HardEvent::MTE2_V>();
                }
                const uint32_t nextSlot = inputSlot ^ 1U;
                if (nextStart < tokens) {
                    const uint32_t nextRemaining = tokens - nextStart;
                    const uint32_t nextCount = nextRemaining < data_.tokensPerSlot ? nextRemaining : data_.tokensPerSlot;
                    LoadBatch(head, nextStart, nextCount, nextSlot, rowStart);
                } else if (head + 1 < data_.heads) {
                    // The alternate state slot belongs to the preceding head until its writeback completes.
                    if (head != 0) {
                        Sync<HardEvent::MTE3_MTE2>();
                    }
                    LoadHead(item, head + 1, rowStart, liveSlot ^ 1U, nextSlot);
                }
                DecodeBatch(inputSlot, count);
                auto key = Coefficient(inputSlot);
                auto gate = DecayCoefficient(key, count);
                auto correction = inputSlot == 0 ? c0_.Get<float>() : c1_.Get<float>();
                if constexpr (std::is_same_v<State, float>) {
                    ReplayLongFp32Batch(result, key, gate, correction, start, count, item);
                } else {
                    ReplayToken(live, key, gate, correction, start, count, item.boundary, item.boundaryStep, head, rowStart);
                }
                Sync<HardEvent::V_MTE2>();
                inputSlot = nextSlot;
                start = nextStart;
            }
            if constexpr (std::is_same_v<State, float>) {
                if (item.boundary >= 0) {
                    WriteState<false>(item.boundary, head, rowStart, live);
                    WriteState<false, false>(item.destination, head, rowStart, result);
                    continue;
                }
            }
            StoreState<false>(item.destination, head, rowStart, live);
        }
        Sync<HardEvent::MTE3_S>();
    }

    // A BF16 boundary is packed at the end of its accepted prefix.
    __aicore__ inline void ReplayToken(LocalTensor<float> live, LocalTensor<float> key, LocalTensor<float> gate,
                                       LocalTensor<float> correction, uint32_t start, uint32_t count,
                                       int32_t boundary, uint32_t boundaryStep, uint64_t head, uint32_t rowStart,
                                       uint32_t stateSlot = 0)
    {
        const uint32_t rows = data_.rowsPerAiv;
        for (uint32_t token = 0; token < count; ++token) {
            ReplayOneToken(live, live, key[token * KeyDim], gate[token * KeyDim], correction[token * rows]);
            if (boundary < 0 || start + token + 1 != boundaryStep) {
                continue;
            }
            if constexpr (std::is_same_v<State, bfloat16_t>) {
                if (UsesPackedStateSlots()) {
                    auto packed = PackedStateSlot(stateSlot);
                    CastState<true>(live, packed);
                    WriteState<false>(boundary, head, rowStart, packed);
                    continue;
                }
            }
            StoreState<false>(boundary, head, rowStart, live);
            Sync<HardEvent::MTE3_MTE2>();
        }
    }

    __aicore__ inline void ReplayLongFp32Batch(LocalTensor<float> &live, LocalTensor<float> key,
                                              LocalTensor<float> gate, LocalTensor<float> correction,
                                              uint32_t start, uint32_t count, const Request &item)
    {
        const uint32_t rows = data_.rowsPerAiv;
        for (uint32_t token = 0; token < count; ++token) {
            if (item.boundary >= 0 && start + token == item.boundaryStep) {
                // Keep the boundary in the original state slot while computing the suffix.
                Sync<HardEvent::MTE3_V>();
                auto result = boundary_.Get<float>();
                ReplayOneToken(result, live, key[token * KeyDim], gate[token * KeyDim], correction[token * rows]);
                live = result;
            } else {
                ReplayOneToken(live, live, key[token * KeyDim], gate[token * KeyDim], correction[token * rows]);
            }
        }
    }

    __aicore__ inline void ReplayShortFp32Snapshots(const Request &item, uint64_t head, uint32_t rowStart,
                                                   LocalTensor<float> live, LocalTensor<float> key,
                                                   LocalTensor<float> gate, LocalTensor<float> correction)
    {
        const uint32_t cut = static_cast<uint32_t>(item.boundaryStep);
        const uint32_t tokens = static_cast<uint32_t>(item.tokens);
        const uint32_t rows = data_.rowsPerAiv;
        for (uint32_t t = 0; t < cut; ++t) {
            ReplayOneToken(live, live, key[t * KeyDim], gate[t * KeyDim], correction[t * rows]);
        }
        if (cut == tokens) {
            WriteState<false>(item.boundary, head, rowStart, live);
            WriteState<false, false>(item.destination, head, rowStart, live);
            return;
        }
        // The boundary stays in live while the suffix uses the spare FP32 slot.
        Sync<HardEvent::MTE3_V>();
        auto final = boundary_.Get<float>();
        ReplayOneToken(final, live, key[cut * KeyDim], gate[cut * KeyDim], correction[cut * rows]);
        for (uint32_t t = cut + 1; t < tokens; ++t) {
            ReplayOneToken(final, final, key[t * KeyDim], gate[t * KeyDim], correction[t * rows]);
        }
        WriteState<false>(item.boundary, head, rowStart, live);
        WriteState<false, false>(item.destination, head, rowStart, final);
    }

    __aicore__ inline void ReplayOneToken(LocalTensor<float> live, LocalTensor<float> previous,
                                          LocalTensor<float> key, LocalTensor<float> gate,
                                          LocalTensor<float> correction)
    {
        auto scratch = scratch_.Get<float>();
        auto decay = gate;
        constexpr uint32_t floatsPerBlock = FloatsPerCopyBlock;
        constexpr uint32_t lanes = KeyDim / 2;
        constexpr uint8_t rowBlocks = StateRowBlocks;
        auto rowFactors = scratch[KeyDim];
        // Brcb and Mul write disjoint tensors; MulAddDst consumes both after the barrier.
        Brcb(rowFactors, correction, A2A3Rows / floatsPerBlock, {1, floatsPerBlock});
        for (uint32_t col = 0; col < KeyDim; col += lanes) {
            Mul(live[col], previous[col], decay[col], lanes, A2A3Rows, {1, 1, 1, rowBlocks, rowBlocks, 0});
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < KeyDim; col += lanes) {
            MulAddDst(live[col], key[col], rowFactors, lanes, A2A3Rows, {1, 1, 0, rowBlocks, 0, 1});
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline uint32_t ChannelsPerAiv() const
    {
        return (data_.channels + 1) / 2;
    }

    // Keep one complete PCW window per owned channel in dedicated UB during replay.
    template <bool Load>
    __aicore__ inline void StageConvWindow(uint64_t layer, int32_t block, uint32_t time, uint32_t rowStart,
                                          bool boundaryWindow = false)
    {
        const uint32_t prefix = data_.history - data_.cacheTokens + 1;
        const uint32_t bytes = prefix * sizeof(Conv);
        const uint32_t pitch = (bytes + CopyBlockBytes - 1) / CopyBlockBytes * CopyBlockBytes / sizeof(Conv);
        const uint32_t perLane = ChannelsPerAiv();
        const uint32_t first = rowStart == 0 ? 0 : perLane;
        const uint32_t end = first == 0 ? perLane : data_.channels;
        const uint64_t stride = data_.stride.conv[ChannelAxis];
        auto base = convPages_.GetDataPtr<Conv>(layer) +
                    block * data_.stride.conv[BlockAxis] + time;
        const uint32_t offset = boundaryWindow ? pitch * perLane : 0;
        auto slots = conv_.Get<Conv>()[offset];
        if (first == end) {
            return;
        }
        if (stride >= prefix && stride - prefix <= UINT32_MAX / sizeof(Conv)) {
            const uint32_t gap = (stride - prefix) * sizeof(Conv);
            const DataCopyExtParams params{static_cast<uint16_t>(end - first), bytes,
                                           Load ? gap : 0, Load ? 0 : gap, 0};
            GlobalTensor<Conv> window;
            window.SetGlobalBuffer(base + first * stride);
            if constexpr (Load) {
                DataCopyPad(slots, window, params, {false, 0, 0, 0});
            } else {
                DataCopyPad(window, slots, params);
            }
            return;
        }
        DataCopyParams params{1, static_cast<uint16_t>(bytes), 0, 0};
        for (uint32_t c = first; c < end; ++c) {
            GlobalTensor<Conv> window;
            window.SetGlobalBuffer(base + c * stride);
            auto slot = slots[(c - first) * pitch];
            if constexpr (Load) {
                DataCopyPad(slot, window, params, {false, 0, 0, 0});
            } else {
                DataCopyPad(window, slot, params);
            }
        }
    }

    __aicore__ inline void Compact(uint64_t layer, int32_t source, int32_t destination, int32_t boundary,
                                   uint32_t tokens, uint32_t boundaryStep, uint64_t lane)
    {
        const uint32_t prefix = data_.history - data_.cacheTokens + 1;
        // A single lane owns small dense PWC windows, including both snapshots.
        const uint32_t maxBytes = ConvUbBytes / (boundary >= 0 ? 2 : 1);
        if (static_cast<uint64_t>(prefix) * data_.channels <= maxBytes / sizeof(Conv) &&
            data_.stride.conv[ChannelAxis] == 1 &&
            data_.stride.conv[TokenAxis] == data_.channels) {
            if (lane == 0) {
                CopyDenseHistory(layer, source, destination, boundary, tokens, boundaryStep, prefix);
            }
            return;
        }
        uint32_t channelBegin = 0;
        uint32_t channelEnd = data_.channels;
        const uint32_t perAiv = (data_.channels + 1) / 2;
        channelBegin = static_cast<uint32_t>(lane) * perAiv;
        const uint32_t channelLimit = channelBegin + perAiv;
        channelEnd = data_.channels < channelLimit ? data_.channels : channelLimit;
        if (channelBegin >= channelEnd) {
            return;
        }
        auto layerBase = convPages_.GetDataPtr<Conv>(layer);
        const uint64_t blockStride = data_.stride.conv[BlockAxis];
        const uint64_t channelStride = data_.stride.conv[ChannelAxis];
        const uint64_t tokenStride = data_.stride.conv[TokenAxis];
        auto sourceBase = layerBase + source * blockStride;
        auto finalBase = layerBase + destination * blockStride;
        auto boundaryBase = boundary >= 0 ? layerBase + boundary * blockStride : nullptr;
        const uint32_t channelTile = 16;
        const uint32_t tokenTile = ConvTileBytes / sizeof(Conv);
        for (uint32_t channel = channelBegin; channel < channelEnd; channel += channelTile) {
            const uint32_t channelRemaining = channelEnd - channel;
            const uint32_t channels = channelTile < channelRemaining ? channelTile : channelRemaining;
            for (uint32_t begin = 0; begin < prefix; begin += tokenTile) {
                const uint32_t tokenRemaining = prefix - begin;
                const uint32_t count = tokenTile < tokenRemaining ? tokenTile : tokenRemaining;
                if (destination == source && boundary >= 0) {
                    CopyWindow(sourceBase, boundaryBase, channelStride, tokenStride, boundaryStep - 1, begin, count,
                               channel, channels);
                    CopyWindow(sourceBase, finalBase, channelStride, tokenStride, tokens - 1, begin, count, channel,
                               channels);
                } else {
                    CopyWindow(sourceBase, finalBase, channelStride, tokenStride, tokens - 1, begin, count, channel,
                               channels);
                    if (boundary >= 0) {
                        CopyWindow(sourceBase, boundaryBase, channelStride, tokenStride, boundaryStep - 1, begin, count,
                                   channel, channels);
                    }
                }
            }
        }
    }

    __aicore__ inline void CopyDenseHistory(uint64_t layer, int32_t source, int32_t destination, int32_t boundary,
                                            uint32_t tokens, uint32_t boundaryStep, uint32_t prefix)
    {
        auto base = convPages_.GetDataPtr<Conv>(layer);
        const uint64_t stride = data_.stride.conv[BlockAxis];
        const uint64_t channels = data_.channels;
        auto src = base + source * stride;
        GlobalTensor<Conv> finalSrc, finalDst, boundarySrc, boundaryDst;
        finalSrc.SetGlobalBuffer(src + (tokens - 1) * channels);
        finalDst.SetGlobalBuffer(base + destination * stride);
        const DataCopyParams params{1, static_cast<uint16_t>(prefix * channels * sizeof(Conv)), 0, 0};
        auto finalWindow = conv_.Get<Conv>();
        DataCopyPad(finalWindow, finalSrc, params, {false, 0, 0, 0});
        if (boundary >= 0) {
            auto boundaryWindow = finalWindow[ConvUbBytes / (2 * sizeof(Conv))];
            boundarySrc.SetGlobalBuffer(src + (boundaryStep - 1) * channels);
            boundaryDst.SetGlobalBuffer(base + boundary * stride);
            DataCopyPad(boundaryWindow, boundarySrc, params, {false, 0, 0, 0});
            Sync<HardEvent::MTE2_MTE3>();
            DataCopyPad(boundaryDst, boundaryWindow, params);
        } else {
            Sync<HardEvent::MTE2_MTE3>();
        }
        DataCopyPad(finalDst, finalWindow, params);
        Sync<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void CopyWindow(__gm__ Conv *source, __gm__ Conv *destination, uint64_t channelStride,
                                      uint64_t tokenStride, uint32_t sourceBegin, uint32_t begin, uint32_t count,
                                      uint32_t channelBegin, uint32_t channels)
    {
        auto temp = conv_.Get<Conv>();
        const uint32_t elemBytes = sizeof(Conv);
        const uint32_t pitch = ConvTileBytes / elemBytes;
        GlobalTensor<Conv> src, dst;
        // In PWC, channels at the same history position are contiguous.
        // Stage the entire tile before storing, including for in-place windows.
        if (channelStride == 1 && tokenStride != 1) {
            const uint32_t bytes = channels * elemBytes;
            const uint32_t rowPitch = (bytes + CopyBlockBytes - 1) / CopyBlockBytes * CopyBlockBytes / elemBytes;
            const DataCopyParams params{1, static_cast<uint16_t>(bytes), 0, 0};
            src.SetGlobalBuffer(source + channelBegin + (sourceBegin + begin) * tokenStride);
            dst.SetGlobalBuffer(destination + channelBegin + begin * tokenStride);
            for (uint32_t t = 0; t < count; ++t) {
                DataCopyPad(temp[t * rowPitch], src[t * tokenStride], params, {false, 0, 0, 0});
            }
            Sync<HardEvent::MTE2_MTE3>();
            for (uint32_t t = 0; t < count; ++t) {
                DataCopyPad(dst[t * tokenStride], temp[t * rowPitch], params);
            }
            Sync<HardEvent::MTE3_MTE2>();
            return;
        }
        for (uint32_t channel = 0; channel < channels; ++channel) {
            const uint64_t offset = (channelBegin + channel) * channelStride + begin * tokenStride;
            src.SetGlobalBuffer(source + offset + sourceBegin * tokenStride);
            dst.SetGlobalBuffer(destination + offset);
            // A contiguous time window fits in one aligned channel slot.
            const uint32_t width = tokenStride == 1 ? count : 1;
            const DataCopyParams params{1, static_cast<uint16_t>(width * elemBytes), 0, 0};
            auto alignedSlot = temp[channel * pitch];
            for (uint32_t item = 0; item < count; item += width) {
                const uint64_t tokenOffset = item * tokenStride;
                DataCopyPad(alignedSlot, src[tokenOffset], params, {false, 0, 0, 0});
                Sync<HardEvent::MTE2_MTE3>();
                DataCopyPad(dst[tokenOffset], alignedSlot, params);
                Sync<HardEvent::MTE3_MTE2>();
            }
        }
    }

    StateLayout stateLayout_{};
    CommitTiling data_{};
    uint64_t layer_{};
    uint64_t correctionBlockBase_{};
    TPipe pipe_;
    TEventID inputReady_[2];
    TEventID slotFree_[2];
    TBuf<TPosition::VECCALC> state0_, state1_, boundary_, kg0_, c0_, kg1_, c1_;
    TBuf<TPosition::VECCALC> scratch_, conv_, strideTile_;
    GM_ADDR strideWorkspace_;
    ListTensorDesc statePages_;
    ListTensorDesc correctionPages_;
    ListTensorDesc convPages_;
    ListTensorDesc keyPages_;
    ListTensorDesc decayPages_;
    uint64_t correctionHeadStride_, correctionTokenStride_, correctionVStride_;
    uint64_t keyHeadStride_, keyTokenStride_, keyColumnStride_;
    uint64_t decayHeadStride_, decayTokenStride_, decayColumnStride_;
    GlobalTensor<Key> k_;
    GlobalTensor<Decay> g_;
    __gm__ const int32_t *stateLens_;
    __gm__ const int32_t *boundaryCommit_;
    __gm__ const int32_t *stateIndices_;
    __gm__ const int32_t *commitLens_;
    __gm__ const int32_t *finalIndices_;
    __gm__ const int32_t *boundaryIndices_;
    __gm__ const int32_t *boundaryLens_;
    uint64_t stateReadOffset_{};
    uint64_t requestReadOffset_{};
};
} // namespace KdaRecoverssm
