#pragma once

#include <type_traits>

#include "kernel_operator.h"
#include "kda_recoverssm_commit_compact_fused_tiling.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/kda_recoverssm_replay.h"
#endif

namespace KdaRecoverssm
{
using namespace AscendC;

template <uint32_t Mode> class CommitKernel
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    static constexpr bool SplitRows = false;
#else
    static constexpr bool SplitRows = true;
#endif
    static constexpr uint32_t RowsPerHeadTile = SplitRows ? A2A3Rows : A5Rows;
    using State = std::conditional_t<(Mode & StateBf16Mask) != 0, bfloat16_t, float>;
    using Correction = std::conditional_t<(Mode & CorrectionBf16Mask) != 0, bfloat16_t, float>;
    using Kg = std::conditional_t<(Mode & KgBf16Mask) != 0, bfloat16_t, float>;
    using Conv = std::conditional_t<(Mode & ConvBf16Mask) != 0, bfloat16_t, float>;

public:
    __aicore__ inline void Init(const CommitTiling &tiling, GM_ADDR initialState, GM_ADDR correctionBases,
                                GM_ADDR correctionBlockStrides, GM_ADDR convBases, GM_ADDR convBlockStrides,
                                GM_ADDR convChannelStrides, GM_ADDR convTokenStrides, GM_ADDR k, GM_ADDR g,
                                GM_ADDR stateIndices, GM_ADDR commitLens, GM_ADDR finalIndices, GM_ADDR boundaryIndices,
                                GM_ADDR boundaryLens)
    {
        data_ = tiling;
        if constexpr (!SplitRows && Mode == 0) {
            streamStates_ =
                data_.cacheTokens <= A5TokenTile && data_.layers >= data_.groups && data_.workCount > data_.groups;
        }
        initialStateBases_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(initialState));
        correctionBases_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(correctionBases));
        correctionBlockStrides_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(correctionBlockStrides));
        convBases_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(convBases));
        convBlockStrides_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(convBlockStrides));
        convChannelStrides_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(convChannelStrides));
        convTokenStrides_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(convTokenStrides));
        k_.SetGlobalBuffer(reinterpret_cast<__gm__ Kg *>(k));
        g_.SetGlobalBuffer(reinterpret_cast<__gm__ Kg *>(g));
        stateIndices_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(stateIndices));
        commitLens_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(commitLens));
        finalIndices_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(finalIndices));
        boundaryIndices_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(boundaryIndices));
        boundaryLens_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(boundaryLens));

        pipe_.InitBuffer(k0_, data_.tokensPerSlot * KeyDim * sizeof(float));
        pipe_.InitBuffer(g0_, data_.tokensPerSlot * KeyDim * sizeof(float));
        pipe_.InitBuffer(c0_, data_.tokensPerSlot * data_.rowsPerAiv * sizeof(float));
        pipe_.InitBuffer(k1_, data_.tokensPerSlot * KeyDim * sizeof(float));
        pipe_.InitBuffer(g1_, data_.tokensPerSlot * KeyDim * sizeof(float));
        pipe_.InitBuffer(c1_, data_.tokensPerSlot * data_.rowsPerAiv * sizeof(float));
        pipe_.InitBuffer(state0_, data_.rowsPerAiv * KeyDim * sizeof(float));
        pipe_.InitBuffer(state1_, data_.rowsPerAiv * KeyDim * sizeof(float));
        pipe_.InitBuffer(boundary_, data_.rowsPerAiv * KeyDim * sizeof(float));
        pipe_.InitBuffer(scratch_, ScratchBytes);
        pipe_.InitBuffer(conv_, ConvUbBytes);
        pipe_.InitBuffer(strideTile_, StrideTileBytes);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        if constexpr (std::is_same_v<State, float>) {
            A5Decay::InitTable(scratch_.Get<int32_t>()[A5Decay::TableOffset]);
            Sync<HardEvent::S_V>();
        }
#endif
    }

    __aicore__ inline void Process()
    {
        const uint64_t block = GetBlockIdx();
        const uint64_t group = SplitRows ? block / 2 : block;
        const uint64_t lane = SplitRows ? block % 2 : 0;
        bool stateSlot = false;
        bool primed = false;
        uint64_t work = group;
        if constexpr (!SplitRows) {
            work = FindNextWork(group);
        }
        while (work < data_.workCount) {
            // With enough layers, spread each request over all groups.
            const bool layerFirst = SplitRows && data_.layers >= data_.groups;
            const uint64_t layer = layerFirst ? work % data_.layers : work / data_.requests;
            Request current;
            if constexpr (SplitRows) {
                const uint64_t request = layerFirst ? work / data_.layers : work % data_.requests;
                if (!ReadRequest(request, current)) {
                    work += data_.groups;
                    stateSlot = !stateSlot;
                    continue;
                }
                stateLayout_ = ReadStateLayout(layer);
            } else {
                current = nextRequest_;
                stateLayout_ = nextLayout_;
            }
            const auto source = current.source;
            const auto tokens = current.tokens;
            const auto destination = current.destination;
            const auto boundary = current.boundary;
            const auto boundaryStep = current.boundaryStep;
            const uint32_t rowStart = static_cast<uint32_t>(lane * data_.rowsPerAiv);
            LocalTensor<float> live = stateSlot ? state1_.Get<float>() : state0_.Get<float>();
            const uint64_t corr = layer * data_.tablePitch[2];
            correctionBlockBase_ = correctionBases_.GetValue(layer * data_.tablePitch[1]) +
                                   source * correctionBlockStrides_.GetValue(corr) * sizeof(Correction);
            if (data_.correctionFields == 4) {
                const uint64_t pitch = data_.correctionFieldPitch;
                data_.correctionHeadStride = correctionBlockStrides_.GetValue(corr + pitch);
                data_.correctionTokenStride = correctionBlockStrides_.GetValue(corr + 2 * pitch);
                data_.correctionVStride = correctionBlockStrides_.GetValue(corr + 3 * pitch);
            }
            const uint32_t prefix = data_.history - data_.cacheTokens + 1;
            const uint64_t slotBytes = (prefix * sizeof(Conv) + CopyBlockBytes - 1) / CopyBlockBytes * CopyBlockBytes;
            const bool stagedConv = data_.convLayout == 0 && boundary < 0 &&
                                    slotBytes * ChannelsPerAiv() <= ConvUbBytes &&
                                    convTokenStrides_.GetValue(layer * data_.tablePitch[6]) == 1;
            if (Mode == 0 && tokens <= data_.tokensPerSlot) {
                ReplayShortHeads(layer, current, rowStart, stagedConv, work, stateSlot, primed);
            } else {
                for (uint64_t head = 0; head < data_.heads; ++head) {
                    if (!primed || head != 0) {
                        ReadState(StateAddress(source, head, rowStart), live, stateLayout_);
                    }
                    FinishStateLoad(live);
                    ReplayHead(layer, source, destination, boundary, boundaryStep, tokens, head, rowStart, live,
                               stagedConv && head == 0, work, stateSlot);
                }
            }
            if constexpr (SplitRows) {
                work += data_.groups;
            } else {
                primed = true;
                work = nextWork_;
            }
            if (!stagedConv) {
                Compact(layer, source, destination, boundary, tokens, boundaryStep, lane);
            }
            stateSlot = !stateSlot;
        }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        // Repeated FP32 vector instructions use 64 lanes and clear the high mask word.
        ResetMask();
#endif
    }

private:
    template <HardEvent Event> __aicore__ inline void Sync()
    {
        const auto event = pipe_.AllocEventID<Event>();
        SetFlag<Event>(event);
        WaitFlag<Event>(event);
        pipe_.ReleaseEventID<Event>(event);
    }

    __aicore__ inline bool ValidBlock(int32_t block) const
    {
        return block >= 0 && static_cast<uint64_t>(block) < data_.blocks;
    }

    __aicore__ inline bool ValidRequest(int32_t source, int32_t tokens, int32_t destination, int32_t boundary,
                                        int32_t boundaryStep) const
    {
        if (tokens < 0 || static_cast<uint64_t>(tokens) > data_.cacheTokens) {
            return false;
        }
        if (tokens == 0) {
            return true;
        }
        if (!ValidBlock(source) || !ValidBlock(destination)) {
            return false;
        }
        if (boundary == NoBoundary) {
            return boundaryStep == 0;
        }
        return ValidBlock(boundary) && boundary != destination && boundaryStep > 0 && boundaryStep <= tokens;
    }

    struct StateLayout {
        uint64_t base, block, head, row, column;
    };

    __aicore__ inline StateLayout ReadStateLayout(uint64_t layer) const
    {
        const uint64_t pos = layer * data_.tablePitch[0];
        const uint64_t base = initialStateBases_.GetValue(pos);
        if (data_.stateFields == 1) {
            return {base, data_.stateBlockStride, data_.stateHeadStride, data_.stateVStride, data_.stateKStride};
        }
        const uint64_t pitch = data_.stateFieldPitch;
        return {base, initialStateBases_.GetValue(pos + pitch), initialStateBases_.GetValue(pos + 2 * pitch),
                initialStateBases_.GetValue(pos + 3 * pitch), initialStateBases_.GetValue(pos + 4 * pitch)};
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

    __aicore__ inline uint64_t CacheOffset(const uint64_t *pitch, int32_t block, uint64_t head, uint32_t token) const
    {
        return layer_ * pitch[0] + block * pitch[1] + head * pitch[2] + token * pitch[3];
    }

    // Each non-unit-stride GM element occupies one aligned DMA block in temporary UB.
    // Pack/unpack raw bits locally so writes leave holes and adjacent views untouched.
    template <bool Load, typename T>
    __aicore__ inline void TransferVector(GlobalTensor<T> gm, LocalTensor<T> ub, uint32_t count, uint64_t stride)
    {
        if (stride == 1) {
            if constexpr (Load) {
                DataCopy(ub, gm, count);
            } else {
                DataCopy(gm, ub, count);
            }
            return;
        }
        using Bits = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
        auto slots = strideTile_.Get<T>();
        auto raw = slots.template ReinterpretCast<Bits>();
        auto values = ub.template ReinterpretCast<Bits>();
        constexpr uint32_t perTile = StrideTileBytes / CopyBlockBytes;
        constexpr uint32_t slot = CopyBlockBytes / sizeof(T);
        for (uint32_t start = 0; start < count; start += perTile) {
            const uint32_t n = count - start < perTile ? count - start : perTile;
            const bool batched = stride > 0 && stride - 1 <= UINT32_MAX / sizeof(T);
            DataCopyExtParams params{static_cast<uint16_t>(batched ? n : 1), sizeof(T), 0, 0, 0};
            if constexpr (Load) {
                if (batched) {
                    params.srcStride = (stride - 1) * sizeof(T);
                    DataCopyPad(slots, gm[start * stride], params, {false, 0, 0, 0});
                } else {
                    for (uint32_t i = 0; i < n; ++i) {
                        DataCopyPad(slots[i * slot], gm[(start + i) * stride], params, {false, 0, 0, 0});
                    }
                }
                Sync<HardEvent::MTE2_S>();
                for (uint32_t i = 0; i < n; ++i) {
                    values.SetValue(start + i, raw.GetValue(i * slot));
                }
                Sync<HardEvent::S_MTE2>();
                Sync<HardEvent::S_V>();
            } else {
                Sync<HardEvent::V_S>();
                for (uint32_t i = 0; i < n; ++i) {
                    raw.SetValue(i * slot, values.GetValue(start + i));
                }
                Sync<HardEvent::S_MTE3>();
                if (batched) {
                    params.dstStride = (stride - 1) * sizeof(T);
                    DataCopyPad(gm[start * stride], slots, params);
                } else {
                    for (uint32_t i = 0; i < n; ++i) {
                        DataCopyPad(gm[(start + i) * stride], slots[i * slot], params);
                    }
                }
                Sync<HardEvent::MTE3_S>();
            }
        }
    }

    template <bool Load>
    __aicore__ inline void TransferState(GlobalTensor<State> gm, LocalTensor<State> ub, uint32_t rows,
                                         const StateLayout &layout)
    {
        if (layout.column == 1 && layout.row == KeyDim) {
            if constexpr (Load) {
                DataCopy(ub, gm, rows * KeyDim);
            } else {
                DataCopy(gm, ub, rows * KeyDim);
            }
            return;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            TransferVector<Load>(gm[r * layout.row], ub[r * KeyDim], KeyDim, layout.column);
        }
    }

    __aicore__ inline void ReadState(uint64_t address, LocalTensor<float> destination, const StateLayout &layout)
    {
        GlobalTensor<State> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ State *>(address));
        if constexpr (!SplitRows && Mode == 0) {
            if (streamStates_) {
                source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
        }
        TransferState<true>(source, destination.template ReinterpretCast<State>(), data_.rowsPerAiv, layout);
    }

    struct Request {
        int32_t source, tokens, destination, boundary, boundaryStep;
    };

    __aicore__ inline bool ReadRequest(uint64_t request, Request &item)
    {
        item.tokens = commitLens_.GetValue(request * data_.requestPitch[1]);
        if (item.tokens == 0) {
            return false;
        }
        item.source = stateIndices_.GetValue(request * data_.requestPitch[0]);
        item.destination = finalIndices_.GetValue(request * data_.requestPitch[2]);
        item.boundary = boundaryIndices_.GetValue(request * data_.requestPitch[3]);
        item.boundaryStep = boundaryLens_.GetValue(request * data_.requestPitch[4]);
        return ValidRequest(item.source, item.tokens, item.destination, item.boundary, item.boundaryStep);
    }

    __aicore__ inline uint64_t FindNextWork(uint64_t first)
    {
        for (uint64_t next = first; next < data_.workCount; next += data_.groups) {
            const uint64_t layer = next / data_.requests;
            uint64_t request = next % data_.requests;
            if constexpr (Mode == 0) {
                if (streamStates_) {
                    // Rotate the requests in each layer so grid-stride workers share long replays.
                    const uint64_t shift = layer % data_.requests;
                    const uint64_t wrap = data_.requests - shift;
                    request = request < wrap ? request + shift : request - wrap;
                }
            }
            if (ReadRequest(request, nextRequest_)) {
                nextLayout_ = ReadStateLayout(layer);
                return next;
            }
        }
        return data_.workCount;
    }

    __aicore__ inline void PrefetchNextState(uint64_t work, bool stateSlot)
    {
        nextWork_ = FindNextWork(work + data_.groups);
        if (nextWork_ < data_.workCount) {
            ReadState(nextLayout_.base + static_cast<uint64_t>(nextRequest_.source) * nextLayout_.block * sizeof(State),
                      stateSlot ? state0_.Get<float>() : state1_.Get<float>(), nextLayout_);
        }
    }

    __aicore__ inline void FinishStateLoad(LocalTensor<float> destination)
    {
        Sync<HardEvent::MTE2_V>();
        if constexpr (std::is_same_v<State, bfloat16_t>) {
            const uint32_t elements = data_.rowsPerAiv * KeyDim;
            auto packed = destination.template ReinterpretCast<State>();
            if constexpr (!SplitRows) {
                ExpandBf16A5(destination, elements);
                return;
            }
            for (uint32_t end = elements; end > 0;) {
                const uint32_t count = end < 256U ? end : 256U;
                end -= count;
                Cast(destination[end], packed[end], RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    template <bool WaitForWrite = true>
    __aicore__ inline void StoreState(int32_t block, uint64_t head, uint32_t rowStart, LocalTensor<float> source)
    {
        const uint64_t address = StateAddress(block, head, rowStart);
        const uint32_t elements = data_.rowsPerAiv * KeyDim;
        if constexpr (std::is_same_v<State, float>) {
            GlobalTensor<float> destination;
            destination.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(address));
            if constexpr (!SplitRows && Mode == 0) {
                if (streamStates_) {
                    destination.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                }
            }
            Sync<HardEvent::V_MTE3>();
            TransferState<false>(destination, source, data_.rowsPerAiv, stateLayout_);
            if constexpr (WaitForWrite) {
                Sync<HardEvent::MTE3_S>();
            }
        } else {
            GlobalTensor<State> destination;
            destination.SetGlobalBuffer(reinterpret_cast<__gm__ State *>(address));
            auto staging = scratch_.Get<uint8_t>().template ReinterpretCast<State>();
            for (uint32_t offset = 0; offset < elements; offset += StateCastRows * KeyDim) {
                const uint32_t remaining = elements - offset;
                const uint32_t count = remaining < StateCastRows * KeyDim ? remaining : StateCastRows * KeyDim;
                Cast(staging, source[offset], RoundMode::CAST_RINT, count);
                PipeBarrier<PIPE_V>();
                Sync<HardEvent::V_MTE3>();
                TransferState<false>(destination[(offset / KeyDim) * stateLayout_.row], staging, count / KeyDim,
                                     stateLayout_);
                Sync<HardEvent::MTE3_S>();
            }
        }
    }

    __aicore__ inline void LoadBatch(int32_t source, uint64_t head, uint32_t tokenStart, uint32_t count, uint32_t slot,
                                     uint32_t rowStart)
    {
        auto key = slot == 0 ? k0_.Get<float>() : k1_.Get<float>();
        auto gate = slot == 0 ? g0_.Get<float>() : g1_.Get<float>();
        auto correction = slot == 0 ? c0_.Get<float>() : c1_.Get<float>();
        const uint64_t keyHead = KeyHead(head);
        const uint64_t firstCorrection =
            correctionBlockBase_ +
            sizeof(Correction) * (head * data_.correctionHeadStride + tokenStart * data_.correctionTokenStride +
                                  rowStart * data_.correctionVStride);
        for (uint32_t token = 0; token < count; ++token) {
            auto kSource = k_[CacheOffset(data_.keyPitch, source, keyHead, tokenStart + token)];
            auto gSource = g_[CacheOffset(data_.gatePitch, source, keyHead, tokenStart + token)];
            const uint32_t keyOffset = std::is_same_v<Kg, bfloat16_t> ? token * KeyDim / 2 : token * KeyDim;
            TransferVector<true>(kSource, key[keyOffset].template ReinterpretCast<Kg>(), KeyDim, data_.keyPitch[4]);
            TransferVector<true>(gSource, gate[keyOffset].template ReinterpretCast<Kg>(), KeyDim, data_.gatePitch[4]);
            GlobalTensor<Correction> correctionSource;
            const uint64_t corrAddress = firstCorrection + token * data_.correctionTokenStride * sizeof(Correction);
            correctionSource.SetGlobalBuffer(reinterpret_cast<__gm__ Correction *>(corrAddress));
            const uint32_t correctionOffset =
                std::is_same_v<Correction, bfloat16_t> ? token * data_.rowsPerAiv / 2 : token * data_.rowsPerAiv;
            TransferVector<true>(correctionSource, correction[correctionOffset].template ReinterpretCast<Correction>(),
                                 data_.rowsPerAiv, data_.correctionVStride);
        }
    }

    __aicore__ inline void ExpandBf16A5(LocalTensor<float> destination, uint32_t count)
    {
        auto packed = destination.template ReinterpretCast<bfloat16_t>();
        // Expand high addresses first. Each Cast reads and writes disjoint ranges.
        while (count > 64) {
            const uint32_t first = ((count + 63) / 64) * 32;
            Cast(destination[first], packed[first], RoundMode::CAST_NONE, count - first);
            PipeBarrier<PIPE_V>();
            count = first;
        }
        auto low = scratch_.Get<bfloat16_t>();
        DataCopy(low, packed, count);
        PipeBarrier<PIPE_V>();
        Cast(destination, low, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
    }

    template <typename T> __aicore__ inline void DecodeFloat(LocalTensor<float> values, uint32_t count)
    {
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            if constexpr (!SplitRows) {
                ExpandBf16A5(values, count);
                return;
            }
            auto packed = values.template ReinterpretCast<bfloat16_t>();
            for (uint32_t end = count; end > 0;) {
                const uint32_t part = end < 32U ? end : 32U;
                end -= part;
                Cast(values[end], packed[end], RoundMode::CAST_NONE, part);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void DecodeBatch(uint32_t slot, uint32_t count)
    {
        auto key = slot == 0 ? k0_.Get<float>() : k1_.Get<float>();
        auto gate = slot == 0 ? g0_.Get<float>() : g1_.Get<float>();
        auto correction = slot == 0 ? c0_.Get<float>() : c1_.Get<float>();
        DecodeFloat<Kg>(key, count * KeyDim);
        DecodeFloat<Kg>(gate, count * KeyDim);
        DecodeFloat<Correction>(correction, count * data_.rowsPerAiv);
    }

    __aicore__ inline void LoadShortHead(const Request &item, uint64_t head, uint32_t rowStart, uint32_t slot,
                                         bool readState)
    {
        if (readState) {
            auto state = slot == 0 ? state0_.Get<float>() : state1_.Get<float>();
            ReadState(StateAddress(item.source, head, rowStart), state, stateLayout_);
        }
        if (data_.keyPitch[3] != 2 * KeyDim || data_.gatePitch[3] != 2 * KeyDim || data_.keyPitch[4] != 1 ||
            data_.gatePitch[4] != 1 || data_.correctionTokenStride != A5Rows || data_.correctionVStride != 1) {
            LoadBatch(item.source, head, 0, item.tokens, slot, rowStart);
            return;
        }
        const uint64_t keyHead = KeyHead(head);
        GlobalTensor<float> keys, gates, corrections;
        keys.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(reinterpret_cast<uint64_t>(k_.GetPhyAddr())) +
                             CacheOffset(data_.keyPitch, item.source, keyHead, 0));
        gates.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(reinterpret_cast<uint64_t>(g_.GetPhyAddr())) +
                              CacheOffset(data_.gatePitch, item.source, keyHead, 0));
        corrections.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(correctionBlockBase_) +
                                    head * data_.correctionHeadStride + rowStart * data_.correctionVStride);
        const auto count = static_cast<uint16_t>(item.tokens);
        const DataCopyParams kgCopy{count, KeyDim / FloatsPerCopyBlock, KeyDim / FloatsPerCopyBlock, 0};
        const DataCopyParams corrCopy{count, RowsPerHeadTile / FloatsPerCopyBlock, (A5Rows - RowsPerHeadTile) / FloatsPerCopyBlock, 0};
        DataCopy(slot == 0 ? k0_.Get<float>() : k1_.Get<float>(), keys, kgCopy);
        DataCopy(slot == 0 ? g0_.Get<float>() : g1_.Get<float>(), gates, kgCopy);
        DataCopy(slot == 0 ? c0_.Get<float>() : c1_.Get<float>(), corrections, corrCopy);
    }

    __aicore__ inline void ReplayShortHeads(uint64_t layer, const Request &item, uint32_t rowStart, bool stagedConv,
                                            uint64_t work, bool &stateSlot, bool primed)
    {
        layer_ = layer;
        const uint32_t firstSlot = SplitRows ? 0U : static_cast<uint32_t>(stateSlot);
        LoadShortHead(item, 0, rowStart, firstSlot, !primed);
        for (uint64_t head = 0; head < data_.heads; ++head) {
            const uint32_t slot = firstSlot ^ (head & 1U);
            auto live = slot == 0 ? state0_.Get<float>() : state1_.Get<float>();
            auto key = slot == 0 ? k0_.Get<float>() : k1_.Get<float>();
            auto gate = slot == 0 ? g0_.Get<float>() : g1_.Get<float>();
            auto correction = slot == 0 ? c0_.Get<float>() : c1_.Get<float>();
            Sync<HardEvent::MTE2_V>();
            if (head + 1 < data_.heads) {
                // The previous head may still be writing from the slot we will refill.
                if (head != 0) {
                    Sync<HardEvent::MTE3_MTE2>();
                }
                LoadShortHead(item, head + 1, rowStart, slot ^ 1U, true);
            } else if constexpr (!SplitRows) {
                // The next work item starts in the slot opposite this last head.
                if (head != 0) {
                    Sync<HardEvent::MTE3_MTE2>();
                }
                stateSlot = slot != 0;
                PrefetchNextState(work, stateSlot);
            }
            if (stagedConv && head == 0) {
                StageConvWindow<true>(layer, item.source, item.tokens - 1, rowStart);
            }
            for (uint32_t t = 0; t < static_cast<uint32_t>(item.tokens); ++t) {
                ReplayToken(live, key[t * KeyDim], gate[t * KeyDim], correction[t * RowsPerHeadTile]);
                if (item.boundary >= 0 && t + 1 == static_cast<uint32_t>(item.boundaryStep)) {
                    if (item.boundaryStep == item.tokens) {
                        StoreState<false>(item.boundary, head, rowStart, live);
                    } else {
                        auto snapshot = boundary_.Get<float>();
                        if (head != 0) {
                            Sync<HardEvent::MTE3_V>();
                        }
                        DataCopy(snapshot, live, RowsPerHeadTile * KeyDim);
                        PipeBarrier<PIPE_V>();
                        StoreState<false>(item.boundary, head, rowStart, snapshot);
                    }
                }
            }
            if (stagedConv && head == 0) {
                StageConvWindow<false>(layer, item.destination, 0, rowStart);
            }
            StoreState<false>(item.destination, head, rowStart, live);
        }
        Sync<HardEvent::MTE3_S>();
    }

    __aicore__ inline void ReplayHead(uint64_t layer, int32_t source, int32_t destination, int32_t boundary,
                                      uint32_t boundaryStep, uint32_t tokens, uint64_t head, uint32_t rowStart,
                                      LocalTensor<float> live, bool stagedConv, uint64_t work, bool stateSlot)
    {
        layer_ = layer;
        const uint32_t firstBatch = data_.tokensPerSlot < tokens ? data_.tokensPerSlot : tokens;
        LoadBatch(source, head, 0, firstBatch, 0, rowStart);
        Sync<HardEvent::MTE2_V>();
        DecodeBatch(0, firstBatch);
        if constexpr (!SplitRows) {
            if (head + 1 == data_.heads) {
                PrefetchNextState(work, stateSlot);
            }
        }
        if (stagedConv) {
            StageConvWindow<true>(layer, source, tokens - 1, rowStart);
        }
        for (uint32_t start = 0; start < tokens; start += data_.tokensPerSlot) {
            const uint32_t remaining = tokens - start;
            const uint32_t count = data_.tokensPerSlot < remaining ? data_.tokensPerSlot : remaining;
            const uint32_t slot = (start / data_.tokensPerSlot) & 1;
            if (start != 0) {
                Sync<HardEvent::MTE2_V>();
                DecodeBatch(slot, count);
            }
            const uint32_t nextStart = start + count;
            const bool hasNext = nextStart < tokens;
            if (hasNext) {
                const uint32_t nextRemaining = tokens - nextStart;
                const uint32_t nextCount = data_.tokensPerSlot < nextRemaining ? data_.tokensPerSlot : nextRemaining;
                LoadBatch(source, head, nextStart, nextCount, slot ^ 1U, rowStart);
            }
            auto key = slot == 0 ? k0_.Get<float>() : k1_.Get<float>();
            auto gate = slot == 0 ? g0_.Get<float>() : g1_.Get<float>();
            auto correction = slot == 0 ? c0_.Get<float>() : c1_.Get<float>();
            for (uint32_t token = 0; token < count; ++token) {
                ReplayToken(live, key[token * KeyDim], gate[token * KeyDim], correction[token * data_.rowsPerAiv]);
                if (boundary >= 0 && start + token + 1 == static_cast<uint32_t>(boundaryStep)) {
                    if constexpr (SplitRows && std::is_same_v<State, float>) {
                        // StoreState waits for MTE3 before the next token updates live.
                        StoreState(boundary, head, rowStart, live);
                    } else {
                        DataCopy(boundary_.Get<float>(), live, data_.rowsPerAiv * KeyDim);
                        PipeBarrier<PIPE_V>();
                        StoreState(boundary, head, rowStart, boundary_.Get<float>());
                    }
                }
            }
            Sync<HardEvent::V_MTE2>();
        }
        if (stagedConv) {
            StageConvWindow<false>(layer, destination, 0, rowStart);
        }
        StoreState(destination, head, rowStart, live);
    }

    __aicore__ inline void ReplayToken(LocalTensor<float> live, LocalTensor<float> key, LocalTensor<float> gate,
                                       LocalTensor<float> correction)
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        ReplayTokenA5<std::is_same_v<State, float>>(
            reinterpret_cast<__ubuf__ float *>(live.GetPhyAddr()), reinterpret_cast<__ubuf__ float *>(key.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(gate.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(correction.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t *>(scratch_.Get<int32_t>()[A5Decay::TableOffset].GetPhyAddr()));
        PipeBarrier<PIPE_V>();
#else
        auto scratch = scratch_.Get<float>();
        auto decay = scratch;
        Exp(decay, gate, KeyDim);
        constexpr uint32_t floatsPerBlock = FloatsPerCopyBlock;
        constexpr uint32_t lanes = 64;
        constexpr uint8_t rowBlocks = KeyDim / floatsPerBlock;
        auto rowFactors = scratch[KeyDim];
        Brcb(rowFactors, correction, A2A3Rows / floatsPerBlock, {1, 8});
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < KeyDim; col += lanes) {
            Mul(live[col], live[col], decay[col], lanes, A2A3Rows, {1, 1, 1, rowBlocks, rowBlocks, 0});
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < KeyDim; col += lanes) {
            MulAddDst(live[col], key[col], rowFactors, lanes, A2A3Rows, {1, 1, 0, rowBlocks, 0, 1});
        }
        PipeBarrier<PIPE_V>();
#endif
    }

    __aicore__ inline uint32_t ChannelsPerAiv() const
    {
        return SplitRows ? (data_.channels + 1) / 2 : data_.channels;
    }

    // Keep one complete PCW window per owned channel in dedicated UB during replay.
    template <bool Load>
    __aicore__ inline void StageConvWindow(uint64_t layer, int32_t block, uint32_t time, uint32_t rowStart)
    {
        const uint32_t prefix = data_.history - data_.cacheTokens + 1;
        const uint32_t bytes = prefix * sizeof(Conv);
        const uint32_t pitch = (bytes + CopyBlockBytes - 1) / CopyBlockBytes * CopyBlockBytes / sizeof(Conv);
        const uint32_t perLane = ChannelsPerAiv();
        const uint32_t first = rowStart == 0 ? 0 : perLane;
        const uint32_t end = first == 0 ? perLane : data_.channels;
        const uint64_t stride = convChannelStrides_.GetValue(layer * data_.tablePitch[5]);
        auto base = reinterpret_cast<__gm__ Conv *>(convBases_.GetValue(layer * data_.tablePitch[3])) +
                    block * convBlockStrides_.GetValue(layer * data_.tablePitch[4]) + time;
        auto slots = conv_.Get<Conv>();
        DataCopyParams params{1, static_cast<uint16_t>(bytes), 0, 0};
        if constexpr (!Load) {
            Sync<HardEvent::MTE2_MTE3>();
        }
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
        if constexpr (!Load) {
            Sync<HardEvent::MTE3_MTE2>();
        }
    }

    __aicore__ inline void Compact(uint64_t layer, int32_t source, int32_t destination, int32_t boundary,
                                   uint32_t tokens, uint32_t boundaryStep, uint64_t lane)
    {
        const uint32_t prefix = data_.history - data_.cacheTokens + 1;
        // A single lane owns small dense PWC windows, including both snapshots.
        const uint32_t maxBytes = ConvUbBytes / (boundary >= 0 ? 2 : 1);
        if (data_.convLayout == 1 && static_cast<uint64_t>(prefix) * data_.channels <= maxBytes / sizeof(Conv) &&
            convChannelStrides_.GetValue(layer * data_.tablePitch[5]) == 1 &&
            convTokenStrides_.GetValue(layer * data_.tablePitch[6]) == data_.channels) {
            if (lane == 0) {
                CopyDenseHistory(layer, source, destination, boundary, tokens, boundaryStep, prefix);
            }
            return;
        }
        uint32_t channelBegin = 0;
        uint32_t channelEnd = data_.channels;
        if constexpr (SplitRows) {
            const uint32_t perAiv = (data_.channels + 1) / 2;
            channelBegin = static_cast<uint32_t>(lane) * perAiv;
            const uint32_t channelLimit = channelBegin + perAiv;
            channelEnd = data_.channels < channelLimit ? data_.channels : channelLimit;
        }
        if (channelBegin >= channelEnd) {
            return;
        }
        auto layerBase = reinterpret_cast<__gm__ Conv *>(convBases_.GetValue(layer * data_.tablePitch[3]));
        const uint64_t blockStride = convBlockStrides_.GetValue(layer * data_.tablePitch[4]);
        const uint64_t channelStride = convChannelStrides_.GetValue(layer * data_.tablePitch[5]);
        const uint64_t tokenStride = convTokenStrides_.GetValue(layer * data_.tablePitch[6]);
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
        auto base = reinterpret_cast<__gm__ Conv *>(convBases_.GetValue(layer * data_.tablePitch[3]));
        const uint64_t stride = convBlockStrides_.GetValue(layer * data_.tablePitch[4]);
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

    Request nextRequest_;
    bool streamStates_ = false;
    uint64_t nextWork_;
    StateLayout nextLayout_{}, stateLayout_{};
    CommitTiling data_{};
    uint64_t layer_{};
    uint64_t correctionBlockBase_{};
    TPipe pipe_;
    TBuf<TPosition::VECCALC> state0_, state1_, boundary_, k0_, g0_, c0_, k1_, g1_, c1_;
    TBuf<TPosition::VECCALC> scratch_, conv_, strideTile_;
    GlobalTensor<uint64_t> initialStateBases_;
    GlobalTensor<uint64_t> correctionBases_, correctionBlockStrides_;
    GlobalTensor<uint64_t> convBases_, convBlockStrides_, convChannelStrides_, convTokenStrides_;
    GlobalTensor<Kg> k_, g_;
    GlobalTensor<int32_t> stateIndices_, commitLens_, finalIndices_, boundaryIndices_, boundaryLens_;
};
} // namespace KdaRecoverssm
