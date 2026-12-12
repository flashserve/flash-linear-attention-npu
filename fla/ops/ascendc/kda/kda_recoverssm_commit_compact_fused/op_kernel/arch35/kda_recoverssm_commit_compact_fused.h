#pragma once

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "../kda_recoverssm_strided_io.h"
#include "../kda_recoverssm_bf16.h"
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

__simd_callee__ inline void LoadCoefficient(RegTensor<float> &value, __ubuf__ bfloat16_t *source, MaskReg &mask)
{
    RegTensor<bfloat16_t> packed;
    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, source);
    Cast<float, bfloat16_t, ToFloat>(value, packed, mask);
}

template <typename State>
__simd_callee__ inline void StoreSnapshot(__ubuf__ State *dst, RegTensor<float> &value, MaskReg &mask)
{
    if constexpr (std::is_same_v<State, float>) {
        StoreAlign(dst, value, mask);
    } else {
        RegTensor<State> packed;
        Cast<State, float, ToBf16>(packed, value, mask);
        StoreAlign<State, StoreDist::DIST_PACK_B32>(dst, packed, mask);
    }
}

template <bool Capture, bool PackedInput = false, bool PackedOutput = false, typename State>
__simd_callee__ inline void ReplayStep(__ubuf__ float *state, __ubuf__ bfloat16_t *key, __ubuf__ bfloat16_t *decay,
                                       __ubuf__ float *correction, __ubuf__ State *snapshot, MaskReg &mask)
{
    RegTensor<float> keyLeft;
    RegTensor<float> keyRight;
    RegTensor<float> decayLeft;
    RegTensor<float> decayRight;
    LoadCoefficient(keyLeft, key, mask);
    LoadCoefficient(keyRight, key + Lanes, mask);
    LoadCoefficient(decayLeft, decay, mask);
    LoadCoefficient(decayRight, decay + Lanes, mask);
#pragma unroll 1
    for (uint16_t row = 0; row < A5Rows; ++row) {
        auto source = state + row * StateRowFloats;
        RegTensor<float> left;
        RegTensor<float> right;
        RegTensor<float> factor;
        if constexpr (PackedInput) {
            auto input = snapshot + row * KeyDim;
            LoadCoefficient(left, input, mask);
            LoadCoefficient(right, input + Lanes, mask);
        } else {
            LoadAlign(left, source);
            LoadAlign(right, source + Lanes);
        }
        LoadAlign<float, LoadDist::DIST_BRC_B32>(factor, correction + row);
        Mul(left, left, decayLeft, mask);
        Mul(right, right, decayRight, mask);
        MulAddDst(left, factor, keyLeft, mask);
        MulAddDst(right, factor, keyRight, mask);
        if constexpr (PackedOutput) {
            auto final = snapshot + A5Rows * KeyDim + row * KeyDim;
            StoreSnapshot(final, left, mask);
            StoreSnapshot(final + Lanes, right, mask);
        } else {
            StoreAlign(source, left, mask);
            StoreAlign(source + Lanes, right, mask);
        }
        if constexpr (Capture) {
            constexpr uint32_t snapshotPitch = std::is_same_v<State, float> ? StateRowFloats : KeyDim;
            auto dst = snapshot + row * snapshotPitch;
            StoreSnapshot(dst, left, mask);
            StoreSnapshot(dst + Lanes, right, mask);
        }
    }
}

template <typename State>
__simd_vf__ inline void UpdateStateBatch(__ubuf__ float *state, __ubuf__ bfloat16_t *key, __ubuf__ bfloat16_t *decay,
                                         __ubuf__ float *correction, __ubuf__ State *snapshot,
                                         uint32_t count, uint32_t boundaryToken, bool firstBatch, bool lastBatch)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    uint16_t first = 0;
    if constexpr (std::is_same_v<State, bfloat16_t>) {
        if (firstBatch && lastBatch && count == 1) {
            if (boundaryToken == 1) {
                ReplayStep<true, true, true>(state, key, decay, correction, snapshot, mask);
            } else {
                ReplayStep<false, true, true>(state, key, decay, correction, snapshot, mask);
            }
            return;
        }
        if (firstBatch) {
            if (boundaryToken == 1) {
                ReplayStep<true, true>(state, key, decay, correction, snapshot, mask);
            } else {
                ReplayStep<false, true>(state, key, decay, correction, snapshot, mask);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            first = 1;
        }
    }
    uint16_t stop = static_cast<uint16_t>(count);
    if constexpr (std::is_same_v<State, bfloat16_t>) {
        if (lastBatch) {
            --stop;
        }
    }
#pragma unroll 1
    for (uint16_t t = first; t < stop; ++t) {
        if (t + 1 == boundaryToken) {
            ReplayStep<true>(state, key + t * KeyDim, decay + t * KeyDim, correction + t * A5Rows, snapshot, mask);
        } else {
            ReplayStep<false>(state, key + t * KeyDim, decay + t * KeyDim, correction + t * A5Rows, snapshot, mask);
        }
        // The next token reads the FP32 state written by this pass.
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    if constexpr (std::is_same_v<State, bfloat16_t>) {
        if (lastBatch) {
            auto lastKey = key + stop * KeyDim;
            auto lastDecay = decay + stop * KeyDim;
            auto lastCorrection = correction + stop * A5Rows;
            if (boundaryToken == count) {
                ReplayStep<true, false, true>(state, lastKey, lastDecay, lastCorrection, snapshot, mask);
            } else {
                ReplayStep<false, false, true>(state, lastKey, lastDecay, lastCorrection, snapshot, mask);
            }
        }
    }
}
} // namespace ReplayVector

using namespace AscendC;

template <uint32_t Mode> class CommitKernel
{
    static constexpr uint32_t RowsPerHeadTile = A5Rows;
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
        streamStates_ =
            data_.cacheTokens <= A5TokenTile && data_.layers >= data_.groups && data_.workCount > data_.groups;
        statePages_.Init(state);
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

        constexpr uint32_t correctionBytes = A5TokenTile * A5Rows * sizeof(float);
        constexpr uint32_t liveBytes = std::is_same_v<State, float> ? A5LiveSlotBytes : A5PackedStateSlotBytes;
        pipe_.InitBuffer(k0_, A5CoefficientSlotBytes);
        pipe_.InitBuffer(g0_, A5CoefficientSlotBytes);
        pipe_.InitBuffer(c0_, correctionBytes);
        pipe_.InitBuffer(k1_, A5CoefficientSlotBytes);
        pipe_.InitBuffer(g1_, A5CoefficientSlotBytes);
        pipe_.InitBuffer(c1_, correctionBytes);
        pipe_.InitBuffer(state0_, liveBytes);
        pipe_.InitBuffer(state1_, liveBytes);
        pipe_.InitBuffer(boundary_, A5Rows * StateRowBytes + CopyBlockBytes);
        pipe_.InitBuffer(conv_, ConvUbBytes);
        pipe_.InitBuffer(strideTile_, StrideTileBytes);
    }

    __aicore__ inline void Process()
    {
        const uint64_t block = GetBlockIdx();
        const uint64_t group = block;
        const uint64_t lane = 0;
        bool stateSlot = false;
        bool primed = false;
        uint64_t work = group;
        work = FindNextWork(group);
        while (work < data_.workCount) {
            const uint64_t layer = work / data_.requests;
            Request current;
            current = nextRequest_;
            stateLayout_ = nextLayout_;
            const auto source = current.source;
            const auto tokens = current.tokens;
            const auto destination = current.destination;
            const auto boundary = current.boundary;
            const uint32_t rowStart = static_cast<uint32_t>(lane * data_.rowsPerAiv);
            if (!primed || !streamStates_) {
                BindRecords(layer, current.record);
            }
            const bool stagedConv = CanStageConv(boundary);
            if (static_cast<uint32_t>(tokens) <= data_.tokensPerSlot) {
                ReplayHeads<true>(layer, current, rowStart, stagedConv, work, stateSlot, primed);
            } else {
                ReplayHeads<false>(layer, current, rowStart, stagedConv, work, stateSlot, primed);
            }
            primed = true;
            work = nextWork_;
            if (!stagedConv) {
                Compact(layer, source, destination, boundary, tokens, current.boundaryStep, lane);
            }
            stateSlot = !stateSlot;
        }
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
        // Compact mode packs all DMA blocks consecutively at the UB endpoint.
        if (stride > 0 && stride - 1 <= UINT32_MAX / sizeof(T)) {
            DataCopyExtParams params{static_cast<uint16_t>(count), sizeof(T), 0, 0, 0};
            if constexpr (Load) {
                params.srcStride = (stride - 1) * sizeof(T);
                DataCopyPad<T, PaddingMode::Compact>(ub, gm, params, {false, 0, 0, 0});
            } else {
                params.dstStride = (stride - 1) * sizeof(T);
                DataCopyPad<T, PaddingMode::Compact>(gm, ub, params);
            }
            return;
        }
        TransferStrided<Load>(gm, ub, count, stride, strideWorkspace_, strideTile_.Get<T>(), pipe_);
    }

    template <bool Load>
    __aicore__ inline void TransferState(GlobalTensor<State> gm, LocalTensor<State> ub, uint32_t rows,
                                         const StateLayout &layout, bool fastStateIo)
    {
        if constexpr (std::is_same_v<State, float>) {
            if (fastStateIo && reinterpret_cast<uint64_t>(gm.GetPhyAddr()) % CopyBlockBytes == 0) {
                constexpr uint16_t rowBlocks = KeyDim * sizeof(State) / CopyBlockBytes;
                constexpr uint16_t paddingBlocks = StateRowBlocks - rowBlocks;
                const DataCopyParams params{
                    static_cast<uint16_t>(rows), rowBlocks, Load ? 0 : paddingBlocks, Load ? paddingBlocks : 0};
                gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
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
        // Loop-mode GM pitches are 40-bit byte offsets. The UB view has its own row pitch.
        constexpr uint64_t maxGmPitchBytes = (uint64_t{1} << 40) - 1;
        constexpr uint64_t ubRowBytes = std::is_same_v<State, float> ? StateRowBytes : PackedStateRowBytes;
        static_assert(ubRowBytes % CopyBlockBytes == 0);
        if (layout.row <= maxGmPitchBytes / sizeof(State) && layout.column > 0 &&
            layout.column - 1 <= UINT32_MAX / sizeof(State)) {
            constexpr auto direction = Load ? DataCopyMVType::OUT_TO_UB : DataCopyMVType::UB_TO_OUT;
            const uint64_t gmRowBytes = layout.row * sizeof(State);
            const LoopModeParams loop{rows, 1, Load ? gmRowBytes : ubRowBytes, Load ? ubRowBytes : gmRowBytes, 0, 0};
            SetLoopModePara(loop, direction);
            TransferVector<Load>(gm, ub, KeyDim, layout.column);
            ResetLoopModePara(direction);
            return;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            TransferVector<Load>(gm[r * layout.row], ub[r * (ubRowBytes / sizeof(State))], KeyDim, layout.column);
        }
    }

    __aicore__ inline void ReadState(uint64_t address, LocalTensor<float> destination, const StateLayout &layout,
                                     bool fastStateIo)
    {
        GlobalTensor<State> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ State *>(address));
        TransferState<true>(source, destination.ReinterpretCast<State>(), data_.rowsPerAiv, layout, fastStateIo);
    }

    struct Request {
        uint64_t record;
        int32_t source, tokens, destination, boundary, boundaryStep;
        bool fastStateIo;
    };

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
        item.fastStateIo = false;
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
        if constexpr (std::is_same_v<State, float>) {
            item.fastStateIo = data_.cacheTokens <= A5TokenTile &&
                               data_.stride.state[ColumnAxis] == 1 && data_.stride.state[RowAxis] == KeyDim;
        }
        return true;
    }

    __aicore__ inline uint64_t FindNextWork(uint64_t first)
    {
        for (uint64_t next = first; next < data_.workCount; next += data_.groups) {
            const uint64_t layer = next / data_.requests;
            uint64_t request = next % data_.requests;
            if (streamStates_) {
                // Rotate the requests in each layer so grid-stride workers share long replays.
                const uint64_t shift = layer % data_.requests;
                const uint64_t wrap = data_.requests - shift;
                request = request < wrap ? request + shift : request - wrap;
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
            if (streamStates_) {
                BindRecords(nextWork_ / data_.requests, nextRequest_.record);
                const uint32_t slot = stateSlot ? 0 : 1;
                LoadBatch(0, 0, static_cast<uint32_t>(nextRequest_.tokens), slot, 0);
            }
            ReadState(nextLayout_.base + static_cast<uint64_t>(nextRequest_.source) * nextLayout_.block * sizeof(State),
                      stateSlot ? state0_.Get<float>() : state1_.Get<float>(), nextLayout_, nextRequest_.fastStateIo);
        }
    }

    template <bool WaitForWrite = true>
    __aicore__ inline void WriteState(int32_t block, uint64_t head, uint32_t rowStart, LocalTensor<State> source,
                                      bool fastStateIo)
    {
        const uint64_t address = StateAddress(block, head, rowStart);
        GlobalTensor<State> destination;
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ State *>(address));
        Sync<HardEvent::V_MTE3>();
        TransferState<false>(destination, source, data_.rowsPerAiv, stateLayout_, fastStateIo);
        if constexpr (WaitForWrite) {
            Sync<HardEvent::MTE3_S>();
        }
    }

    __aicore__ inline void LoadBatch(uint64_t head, uint32_t tokenStart, uint32_t count, uint32_t slot,
                                     uint32_t rowStart)
    {
        auto key = slot == 0 ? k0_.Get<float>() : k1_.Get<float>();
        auto gate = slot == 0 ? g0_.Get<float>() : g1_.Get<float>();
        auto correction = slot == 0 ? c0_.Get<float>() : c1_.Get<float>();
        const auto keyInput = key.ReinterpretCast<Key>();
        const auto decayInput = gate.ReinterpretCast<Decay>();
        const auto correctionInput = InputView<Correction>(correction, count * data_.rowsPerAiv);
        const uint64_t keyHead = KeyHead(head);
        const uint64_t firstCorrection =
            correctionBlockBase_ +
            sizeof(Correction) * (head * correctionHeadStride_ + tokenStart * correctionTokenStride_ +
                                  rowStart * correctionVStride_);
        if (keyColumnStride_ == 1 && keyTokenStride_ == KeyDim &&
            decayColumnStride_ == 1 && decayTokenStride_ == KeyDim &&
            correctionVStride_ == 1 && correctionTokenStride_ == data_.rowsPerAiv) {
            auto keySource = k_[keyHead * keyHeadStride_ + tokenStart * keyTokenStride_];
            auto decaySource = g_[keyHead * decayHeadStride_ + tokenStart * decayTokenStride_];
            GlobalTensor<Correction> correctionSource;
            correctionSource.SetGlobalBuffer(reinterpret_cast<__gm__ Correction *>(firstCorrection));
            TransferVector<true>(keySource, keyInput, count * KeyDim, 1);
            TransferVector<true>(decaySource, decayInput, count * KeyDim, 1);
            TransferVector<true>(correctionSource, correctionInput, count * data_.rowsPerAiv, 1);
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

    __aicore__ inline void LoadHead(const Request &item, uint64_t head, uint32_t rowStart,
                                     uint32_t stateSlot, uint32_t inputSlot, bool readState)
    {
        auto live = stateSlot == 0 ? state0_.Get<float>() : state1_.Get<float>();
        if (readState) {
            ReadState(StateAddress(item.source, head, rowStart), live, stateLayout_, item.fastStateIo);
        }
        const uint32_t tokens = static_cast<uint32_t>(item.tokens);
        const uint32_t count = tokens < data_.tokensPerSlot ? tokens : data_.tokensPerSlot;
        LoadBatch(head, 0, count, inputSlot, rowStart);
    }

    template <bool SingleBatch>
    __aicore__ inline void ReplayHeads(uint64_t layer, const Request &item, uint32_t rowStart, bool stagedConv,
                                       uint64_t work, bool &stateSlot, bool primed)
    {
        layer_ = layer;
        const uint32_t tokens = static_cast<uint32_t>(item.tokens);
        const uint32_t firstStateSlot = static_cast<uint32_t>(stateSlot);
        uint32_t inputSlot = firstStateSlot;
        if (!primed || !streamStates_) {
            LoadHead(item, 0, rowStart, firstStateSlot, inputSlot, !primed);
        }
        for (uint64_t head = 0; head < data_.heads; ++head) {
            const uint32_t liveSlot = firstStateSlot ^ (head & 1U);
            auto live = liveSlot == 0 ? state0_.Get<float>() : state1_.Get<float>();
            auto snapshot = boundary_.Get<float>()[FloatsPerCopyBlock].ReinterpretCast<State>();
            Sync<HardEvent::MTE2_V>();
            if constexpr (std::is_same_v<State, bfloat16_t>) {
                // Each ping-pong slot holds the packed input, then its boundary and final outputs.
                // One shared FP32 tile is sufficient because heads are replayed sequentially.
                snapshot = live.ReinterpretCast<State>();
                live = boundary_.Get<float>()[FloatsPerCopyBlock];
            }
            if (stagedConv && head == 0) {
                StageConvWindow<true>(layer, item.source, tokens - 1, false);
                if (item.boundary >= 0) {
                    StageConvWindow<true>(layer, item.source, item.boundaryStep - 1, true);
                }
            }
            for (uint32_t start = 0; start < tokens;) {
                const uint32_t remaining = tokens - start;
                const uint32_t count = SingleBatch || remaining < data_.tokensPerSlot ? remaining : data_.tokensPerSlot;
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
                    LoadHead(item, head + 1, rowStart, liveSlot ^ 1U, nextSlot, true);
                } else {
                    if (head != 0) {
                        Sync<HardEvent::MTE3_MTE2>();
                    }
                    stateSlot = liveSlot != 0;
                    PrefetchNextState(work, stateSlot);
                }
                auto key = inputSlot == 0 ? k0_.Get<float>() : k1_.Get<float>();
                auto gate = inputSlot == 0 ? g0_.Get<float>() : g1_.Get<float>();
                auto correction = inputSlot == 0 ? c0_.Get<float>() : c1_.Get<float>();
                ReplayToken(live, key, gate, correction, start, count, item.boundary, item.boundaryStep, head, snapshot, nextStart == tokens);
                if constexpr (!SingleBatch) {
                    Sync<HardEvent::V_MTE2>();
                }
                inputSlot = nextSlot;
                start = nextStart;
            }
            // Finish state prefetch and both convolution reads before starting any GM writes.
            Sync<HardEvent::MTE2_MTE3>();
            if (stagedConv && head == 0) {
                if (item.boundary >= 0) {
                    StageConvWindow<false>(layer, item.boundary, 0, true);
                }
                StageConvWindow<false>(layer, item.destination, 0, false);
            }
            if (item.boundary >= 0) {
                WriteState<false>(item.boundary, head, rowStart, snapshot, item.fastStateIo);
            }
            if constexpr (std::is_same_v<State, bfloat16_t>) {
                const uint32_t elements = data_.rowsPerAiv * KeyDim;
                auto final = snapshot[elements];
                WriteState<false>(item.destination, head, rowStart, final, item.fastStateIo);
            } else {
                WriteState<false>(item.destination, head, rowStart, live, item.fastStateIo);
            }
        }
        Sync<HardEvent::MTE3_S>();
    }

    // Replay the token tile in one VF. The live state stays in FP32 in UB between tokens.
    __aicore__ inline void ReplayToken(LocalTensor<float> live, LocalTensor<float> key, LocalTensor<float> gate,
                                       LocalTensor<float> correction, uint32_t start, uint32_t count,
                                       int32_t boundary, uint32_t boundaryStep, uint64_t head, LocalTensor<State> snapshot, bool lastBatch)
    {
        const bool capture = boundary >= 0 && boundaryStep > start && boundaryStep - start <= count;
        if constexpr (std::is_same_v<State, float>) {
            if (capture && head != 0) {
                Sync<HardEvent::MTE3_V>();
            }
        }
        const uint32_t boundaryToken = capture ? boundaryStep - start : 0;
        ReplayVector::UpdateStateBatch<State>(
            reinterpret_cast<__ubuf__ float *>(live.GetPhyAddr()), reinterpret_cast<__ubuf__ bfloat16_t *>(key.GetPhyAddr()),
            reinterpret_cast<__ubuf__ bfloat16_t *>(gate.GetPhyAddr()), reinterpret_cast<__ubuf__ float *>(correction.GetPhyAddr()),
            reinterpret_cast<__ubuf__ State *>(snapshot.GetPhyAddr()), count, boundaryToken, start == 0, lastBatch);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline uint32_t ChannelsPerAiv() const
    {
        return data_.channels;
    }

    __aicore__ inline bool CanStageConv(int32_t boundary) const
    {
        const uint64_t prefix = data_.history - data_.cacheTokens + 1;
        const uint64_t channelStride = data_.stride.conv[ChannelAxis];
        const uint64_t capacity = boundary < 0 ? ConvUbBytes : ConvUbBytes / 2;
        const uint64_t rowBytes = prefix * sizeof(Conv);
        const uint64_t alignedBytes = (rowBytes + CopyBlockBytes - 1) / CopyBlockBytes * CopyBlockBytes;
        return data_.stride.conv[TokenAxis] == 1 && channelStride >= prefix &&
               channelStride - prefix <= UINT32_MAX / sizeof(Conv) && data_.channels <= UINT16_MAX &&
               data_.channels <= capacity / alignedBytes;
    }

    template <bool Load>
    __aicore__ inline void StageConvWindow(uint64_t layer, int32_t block, uint32_t time, bool boundaryWindow)
    {
        const uint32_t prefix = data_.history - data_.cacheTokens + 1;
        const uint32_t gap = (data_.stride.conv[ChannelAxis] - prefix) * sizeof(Conv);
        const uint32_t bytes = prefix * sizeof(Conv);
        DataCopyExtParams params{static_cast<uint16_t>(data_.channels), bytes, 0, 0, 0};
        GlobalTensor<Conv> page;
        page.SetGlobalBuffer(convPages_.GetDataPtr<Conv>(layer) + block * data_.stride.conv[BlockAxis] + time);
        auto window = conv_.Get<Conv>();
        if (boundaryWindow) {
            window = window[ConvUbBytes / (2 * sizeof(Conv))];
        }
        if constexpr (Load) {
            params.srcStride = gap;
            DataCopyPad(window, page, params, {false, 0, 0, 0});
        } else {
            params.dstStride = gap;
            DataCopyPad(page, window, params);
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

    Request nextRequest_;
    bool streamStates_ = false;
    uint64_t nextWork_;
    StateLayout nextLayout_{}, stateLayout_{};
    CommitTiling data_{};
    uint64_t layer_{};
    uint64_t correctionBlockBase_{};
    TPipe pipe_;
    TBuf<TPosition::VECCALC> state0_, state1_, boundary_, k0_, g0_, c0_, k1_, g1_, c1_;
    TBuf<TPosition::VECCALC> conv_, strideTile_;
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
};
} // namespace KdaRecoverssm
