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

// 将紧凑 BF16 系数向量解包并转换到 FP32 寄存器。
__simd_callee__ inline void LoadCoefficient(RegTensor<float> &value, __ubuf__ bfloat16_t *source, MaskReg &mask)
{
    RegTensor<bfloat16_t> packed;
    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, source);
    Cast<float, bfloat16_t, ToFloat>(value, packed, mask);
}

// 将寄存器状态按 FP32 写入快照区，或舍入并打包为 BF16 后写入。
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

// 更新一个 token 对应的所有状态行，并按需在 UB 中生成边界快照或紧凑的最终状态。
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

// 首尾转换和边界位置由标量侧选择，普通 token 循环不再分支。
enum class CaptureStep { None, First, Interior, Last };

template <typename State>
__simd_callee__ inline void ReplayRange(__ubuf__ float *state, __ubuf__ bfloat16_t *key, __ubuf__ bfloat16_t *decay,
                                        __ubuf__ float *correction, __ubuf__ State *snapshot, MaskReg &mask,
                                        uint16_t begin, uint16_t end)
{
#pragma unroll 1
    for (uint16_t t = begin; t < end; ++t) {
        ReplayStep<false>(state, key + t * KeyDim, decay + t * KeyDim, correction + t * A5Rows, snapshot, mask);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
}

// BF16 单 token 请求同时读取紧凑初值并生成最终状态，只递推一次。
template <bool Capture>
__simd_vf__ inline void UpdateSingle(__ubuf__ float *state, __ubuf__ bfloat16_t *key, __ubuf__ bfloat16_t *decay,
                                     __ubuf__ float *correction, __ubuf__ bfloat16_t *snapshot)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    ReplayStep<Capture, true, true>(state, key, decay, correction, snapshot, mask);
}

template <bool PackedInput, bool PackedOutput, CaptureStep Capture, typename State>
__simd_vf__ inline void UpdateStateBatch(__ubuf__ float *state, __ubuf__ bfloat16_t *key, __ubuf__ bfloat16_t *decay,
                                         __ubuf__ float *correction, __ubuf__ State *snapshot,
                                         uint16_t count, uint16_t boundaryIndex)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    if constexpr (PackedInput) {
        ReplayStep<Capture == CaptureStep::First, true>(state, key, decay, correction, snapshot, mask);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    constexpr uint16_t begin = PackedInput ? 1 : 0;
    const uint16_t end = PackedOutput ? count - 1 : count;
    if constexpr (Capture == CaptureStep::Interior) {
        ReplayRange(state, key, decay, correction, snapshot, mask, begin, boundaryIndex);
        ReplayStep<true>(state, key + boundaryIndex * KeyDim, decay + boundaryIndex * KeyDim,
                         correction + boundaryIndex * A5Rows, snapshot, mask);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        ReplayRange(state, key, decay, correction, snapshot, mask, boundaryIndex + 1, end);
    } else {
        ReplayRange(state, key, decay, correction, snapshot, mask, begin, end);
    }
    if constexpr (PackedOutput) {
        ReplayStep<Capture == CaptureStep::Last, false, true>(
            state, key + end * KeyDim, decay + end * KeyDim, correction + end * A5Rows, snapshot, mask);
    }
}

// boundaryToken 是批内从 1 开始的步号，0 表示本批不保存边界。
template <bool PackedInput, bool PackedOutput, typename State>
__aicore__ inline void DispatchBatch(__ubuf__ float *state, __ubuf__ bfloat16_t *key, __ubuf__ bfloat16_t *decay,
                                     __ubuf__ float *correction, __ubuf__ State *snapshot,
                                     uint16_t count, uint16_t boundaryToken)
{
    if (boundaryToken == 0) {
        UpdateStateBatch<PackedInput, PackedOutput, CaptureStep::None>(
            state, key, decay, correction, snapshot, count, 0);
        return;
    }
    if constexpr (PackedInput) {
        if (boundaryToken == 1) {
            UpdateStateBatch<true, PackedOutput, CaptureStep::First>(
                state, key, decay, correction, snapshot, count, 0);
            return;
        }
    }
    if constexpr (PackedOutput) {
        if (boundaryToken == count) {
            UpdateStateBatch<PackedInput, true, CaptureStep::Last>(
                state, key, decay, correction, snapshot, count, 0);
            return;
        }
    }
    UpdateStateBatch<PackedInput, PackedOutput, CaptureStep::Interior>(
        state, key, decay, correction, snapshot, count, boundaryToken - 1);
}
} // 命名空间 ReplayVector

using namespace AscendC;

template <uint32_t Mode> class CommitKernel
{
    static constexpr uint32_t RowsPerHeadTile = A5Rows;
    using State = std::conditional_t<(Mode & StateBf16Mask) != 0, bfloat16_t, float>;
    using Correction = float;
    using Key = bfloat16_t;
    using Decay = bfloat16_t;
    // 两种卷积数据类型均按原始位模式搬运，保留有符号零和 NaN 的载荷位。
    using Conv = uint16_t;


public:
    // 绑定页列表和请求向量，并为双缓冲状态、输入和快照申请 UB。
    __aicore__ inline void Init(const CommitTiling &tiling, GM_ADDR state, GM_ADDR correction, GM_ADDR conv,
                                GM_ADDR key, GM_ADDR decay, GM_ADDR stateIndices, GM_ADDR commitLens,
                                GM_ADDR finalIndices, GM_ADDR stateLens, GM_ADDR boundaryCommit,
                                GM_ADDR boundaryIndices, GM_ADDR boundaryLens)
    {
        data_ = tiling;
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
    }

    // 遍历分配到的层和请求，按 token 数选择单批或多批状态重放。
    __aicore__ inline void Process()
    {
        constexpr uint32_t rowStart = 0;
        bool stateSlot = false;
        bool primed = false;
        uint64_t work = FindNextWork(GetBlockIdx());
        while (work < data_.workCount) {
            const uint64_t layer = work / data_.requests;
            const Request current = nextRequest_;
            stateLayout_ = nextLayout_;
            const auto source = current.source;
            const auto tokens = current.tokens;
            const auto destination = current.destination;
            const auto boundary = current.boundary;
            if (!primed || !data_.streamStates) {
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
                Compact(layer, source, destination, boundary, tokens, current.boundaryStep);
            }
            stateSlot = !stateSlot;
        }
    }

private:
    // 排除空块标记、负索引和超出页池范围的索引。
    __aicore__ inline bool ValidBlock(int32_t block) const
    {
        return block >= 0 && block > data_.nullBlockId && static_cast<uint64_t>(block) < data_.blocks;
    }

    struct StateLayout {
        uint64_t base, block, head, row;
    };

    // 取得指定层的 State 基地址和以元素计的步长。
    __aicore__ inline StateLayout ReadStateLayout(uint64_t layer)
    {
        const auto &p = data_.stride.state;
        return {reinterpret_cast<uint64_t>(statePages_.GetDataPtr<State>(layer)),
                p[OuterAxis], p[HeadAxis], p[RowAxis]};
    }

    // 根据页号、头号和起始行计算 GM 字节地址。
    __aicore__ inline uint64_t StateAddress(int32_t block, uint64_t head, uint32_t rowStart) const
    {
        return stateLayout_.base +
               sizeof(State) * (block * stateLayout_.block + head * stateLayout_.head + rowStart * stateLayout_.row);
    }

    // 将 value 头映射到与同组 value 头共享的 key 和 decay 头。
    __aicore__ inline uint64_t KeyHead(uint64_t valueHead) const
    {
        return data_.valueHeadsPerKeyHead == 1 ? valueHead : valueHead / data_.valueHeadsPerKeyHead;
    }

    // 按请求在批次中的记录编号绑定 key、decay 和 correction 的数据地址。
    __aicore__ inline void BindRecords(uint64_t layer, uint64_t record)
    {
        const auto &pages = data_.stride;
        const auto &corr = pages.correction;
        correctionBlockBase_ = reinterpret_cast<uint64_t>(correctionPages_.GetDataPtr<Correction>(layer)) + sizeof(Correction) * record * corr[OuterAxis];
        correctionHeadStride_ = corr[HeadAxis];
        correctionTokenStride_ = corr[RowAxis];
        const auto &key = pages.key;
        k_.SetGlobalBuffer(keyPages_.GetDataPtr<Key>(layer) + record * key[OuterAxis]);
        keyHeadStride_ = key[HeadAxis];
        keyTokenStride_ = key[RowAxis];
        const auto &decay = pages.decay;
        g_.SetGlobalBuffer(decayPages_.GetDataPtr<Decay>(layer) + record * decay[OuterAxis]);
        decayHeadStride_ = decay[HeadAxis];
        decayTokenStride_ = decay[RowAxis];
    }

    // 符合条件的 FP32 状态使用 L2 绕过提示，并根据行步长选择跨行 DMA、循环模式 DMA 或逐行搬运。
    template <bool Load>
    __aicore__ inline void TransferState(GlobalTensor<State> gm, LocalTensor<State> ub, uint32_t rows,
                                         const StateLayout &layout, bool bypassStateL2)
    {
        if constexpr (std::is_same_v<State, float>) {
            if (bypassStateL2 && reinterpret_cast<uint64_t>(gm.GetPhyAddr()) % CopyBlockBytes == 0) {
                gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
        }
        if (TransferStateRows<Load>(gm, ub, rows, layout.row)) {
            return;
        }
        // 循环模式的 GM 步长是 40 位字节偏移，UB 视图使用自己的行步长。
        constexpr uint64_t maxGmPitchBytes = (uint64_t{1} << 40) - 1;
        constexpr uint64_t ubRowBytes = std::is_same_v<State, float> ? StateRowBytes : PackedStateRowBytes;
        static_assert(ubRowBytes % CopyBlockBytes == 0);
        if (layout.row <= maxGmPitchBytes / sizeof(State)) {
            constexpr auto direction = Load ? DataCopyMVType::OUT_TO_UB : DataCopyMVType::UB_TO_OUT;
            const uint64_t gmRowBytes = layout.row * sizeof(State);
            const LoopModeParams loop{rows, 1, Load ? gmRowBytes : ubRowBytes, Load ? ubRowBytes : gmRowBytes, 0, 0};
            SetLoopModePara(loop, direction);
            TransferVector<Load>(gm, ub, KeyDim);
            ResetLoopModePara(direction);
            return;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            TransferVector<Load>(gm[r * layout.row], ub[r * (ubRowBytes / sizeof(State))], KeyDim);
        }
    }

    // 将初始状态读入当前头所用缓冲槽的 UB 视图。
    __aicore__ inline void ReadState(uint64_t address, LocalTensor<float> destination, const StateLayout &layout,
                                     bool bypassStateL2)
    {
        GlobalTensor<State> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ State *>(address));
        TransferState<true>(source, destination.ReinterpretCast<State>(), data_.rowsPerAiv, layout, bypassStateL2);
    }

    struct Request {
        uint64_t record;
        int32_t source, tokens, destination, boundary, boundaryStep;
        bool bypassStateL2;
    };

    // 解析请求，仅在需要独立快照时才考虑为 FP32 状态绕过 L2。
    // tiling 已根据状态类型、窗口长度和行步长确定静态条件。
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
        item.bypassStateL2 = false;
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
        item.bypassStateL2 = data_.canBypassStateL2;
        return true;
    }

    // 按工作组跨度查找下一条有效请求，并解析其 State 布局以供预取。
    __aicore__ inline uint64_t FindNextWork(uint64_t first)
    {
        for (uint64_t next = first; next < data_.workCount; next += data_.groups) {
            const uint64_t layer = next / data_.requests;
            uint64_t request = next % data_.requests;
            if (data_.streamStates) {
                // 轮转各层的请求顺序，把较长的重放任务分散到不同 AIV。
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

    // 提交下一请求的初始状态读入，流式路径同时预取其第一批系数。
    __aicore__ inline void PrefetchNextState(uint64_t work, bool stateSlot)
    {
        nextWork_ = FindNextWork(work + data_.groups);
        if (nextWork_ < data_.workCount) {
            if (data_.streamStates) {
                BindRecords(nextWork_ / data_.requests, nextRequest_.record);
                const uint32_t slot = stateSlot ? 0 : 1;
                LoadBatch(0, 0, static_cast<uint32_t>(nextRequest_.tokens), slot, 0);
            }
            ReadState(nextLayout_.base + static_cast<uint64_t>(nextRequest_.source) * nextLayout_.block * sizeof(State),
                      stateSlot ? state0_.Get<float>() : state1_.Get<float>(), nextLayout_, nextRequest_.bypassStateL2);
        }
    }

    // 等待向量结果就绪后按 State 类型提交快照写回，并按需等待写回完成。
    template <bool WaitForWrite = true>
    __aicore__ inline void WriteState(int32_t block, uint64_t head, uint32_t rowStart, LocalTensor<State> source,
                                      bool bypassStateL2)
    {
        const uint64_t address = StateAddress(block, head, rowStart);
        GlobalTensor<State> destination;
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ State *>(address));
        {
            const auto eventId = pipe_.AllocEventID<HardEvent::V_MTE3>();
            SetFlag<HardEvent::V_MTE3>(eventId);
            WaitFlag<HardEvent::V_MTE3>(eventId);
            pipe_.ReleaseEventID<HardEvent::V_MTE3>(eventId);
        }
        TransferState<false>(destination, source, data_.rowsPerAiv, stateLayout_, bypassStateL2);
        if constexpr (WaitForWrite) {
            {
                const auto eventId = pipe_.AllocEventID<HardEvent::MTE3_S>();
                SetFlag<HardEvent::MTE3_S>(eventId);
                WaitFlag<HardEvent::MTE3_S>(eventId);
                pipe_.ReleaseEventID<HardEvent::MTE3_S>(eventId);
            }
        }
    }

    // 预取当前头在指定 token 范围内的 BF16 key、decay 和 FP32 correction。
    __aicore__ inline void LoadBatch(uint64_t head, uint32_t tokenStart, uint32_t count, uint32_t slot,
                                     uint32_t rowStart)
    {
        auto key = slot == 0 ? k0_.Get<float>() : k1_.Get<float>();
        auto gate = slot == 0 ? g0_.Get<float>() : g1_.Get<float>();
        const auto correctionInput = slot == 0 ? c0_.Get<Correction>() : c1_.Get<Correction>();
        const auto keyInput = key.ReinterpretCast<Key>();
        const auto decayInput = gate.ReinterpretCast<Decay>();
        const uint64_t keyHead = KeyHead(head);
        const uint64_t firstCorrection =
            correctionBlockBase_ +
            sizeof(Correction) * (head * correctionHeadStride_ + tokenStart * correctionTokenStride_ +
                                  rowStart);
        if (keyTokenStride_ == KeyDim &&
            decayTokenStride_ == KeyDim &&
            correctionTokenStride_ == data_.rowsPerAiv) {
            auto keySource = k_[keyHead * keyHeadStride_ + tokenStart * keyTokenStride_];
            auto decaySource = g_[keyHead * decayHeadStride_ + tokenStart * decayTokenStride_];
            GlobalTensor<Correction> correctionSource;
            correctionSource.SetGlobalBuffer(reinterpret_cast<__gm__ Correction *>(firstCorrection));
            TransferVector<true>(keySource, keyInput, count * KeyDim);
            TransferVector<true>(decaySource, decayInput, count * KeyDim);
            TransferVector<true>(correctionSource, correctionInput, count * data_.rowsPerAiv);
            return;
        }
        for (uint32_t token = 0; token < count; ++token) {
            auto kSource = k_[keyHead * keyHeadStride_ + (tokenStart + token) * keyTokenStride_];
            auto gSource = g_[keyHead * decayHeadStride_ + (tokenStart + token) * decayTokenStride_];
            TransferVector<true>(kSource, keyInput[token * KeyDim], KeyDim);
            TransferVector<true>(gSource, decayInput[token * KeyDim], KeyDim);
            GlobalTensor<Correction> correctionSource;
            const uint64_t corrAddress = firstCorrection + token * correctionTokenStride_ * sizeof(Correction);
            correctionSource.SetGlobalBuffer(reinterpret_cast<__gm__ Correction *>(corrAddress));
            TransferVector<true>(correctionSource, correctionInput[token * data_.rowsPerAiv], data_.rowsPerAiv);
        }
    }

    // 准备当前头的状态和第一批系数，状态已预取时直接复用。
    __aicore__ inline void LoadHead(const Request &item, uint64_t head, uint32_t rowStart,
                                     uint32_t stateSlot, uint32_t inputSlot, bool readState)
    {
        auto live = stateSlot == 0 ? state0_.Get<float>() : state1_.Get<float>();
        if (readState) {
            ReadState(StateAddress(item.source, head, rowStart), live, stateLayout_, item.bypassStateL2);
        }
        const uint32_t tokens = static_cast<uint32_t>(item.tokens);
        const uint32_t count = tokens < data_.tokensPerSlot ? tokens : data_.tokensPerSlot;
        LoadBatch(head, 0, count, inputSlot, rowStart);
    }

    // 交替使用两个工作状态槽，协调状态重放与卷积窗口暂存。
    // 状态和卷积结果按流水依赖异步写回。
    template <bool SingleBatch>
    __aicore__ inline void ReplayHeads(uint64_t layer, const Request &item, uint32_t rowStart, bool stagedConv,
                                       uint64_t work, bool &stateSlot, bool primed)
    {
        layer_ = layer;
        const uint32_t tokens = static_cast<uint32_t>(item.tokens);
        const uint32_t firstStateSlot = static_cast<uint32_t>(stateSlot);
        uint32_t inputSlot = firstStateSlot;
        if (!primed || !data_.streamStates) {
            LoadHead(item, 0, rowStart, firstStateSlot, inputSlot, !primed);
        }
        for (uint64_t head = 0; head < data_.heads; ++head) {
            const uint32_t liveSlot = firstStateSlot ^ (head & 1U);
            auto live = liveSlot == 0 ? state0_.Get<float>() : state1_.Get<float>();
            auto snapshot = boundary_.Get<float>()[FloatsPerCopyBlock].ReinterpretCast<State>();
            {
                const auto eventId = pipe_.AllocEventID<HardEvent::MTE2_V>();
                SetFlag<HardEvent::MTE2_V>(eventId);
                WaitFlag<HardEvent::MTE2_V>(eventId);
                pipe_.ReleaseEventID<HardEvent::MTE2_V>(eventId);
            }
            if constexpr (std::is_same_v<State, bfloat16_t>) {
                // 每个双缓冲槽先保存紧凑输入，随后用于保存边界和最终输出。
                // 各头顺序重放，因此可以共用一个 FP32 工作状态块。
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
                    {
                        const auto eventId = pipe_.AllocEventID<HardEvent::MTE2_V>();
                        SetFlag<HardEvent::MTE2_V>(eventId);
                        WaitFlag<HardEvent::MTE2_V>(eventId);
                        pipe_.ReleaseEventID<HardEvent::MTE2_V>(eventId);
                    }
                }
                const uint32_t nextSlot = inputSlot ^ 1U;
                if (nextStart < tokens) {
                    const uint32_t nextRemaining = tokens - nextStart;
                    const uint32_t nextCount = nextRemaining < data_.tokensPerSlot ? nextRemaining : data_.tokensPerSlot;
                    LoadBatch(head, nextStart, nextCount, nextSlot, rowStart);
                } else if (head + 1 < data_.heads) {
                    // 上一头写回完成之后才可复用另一侧状态槽。
                    if (head != 0) {
                        {
                            const auto eventId = pipe_.AllocEventID<HardEvent::MTE3_MTE2>();
                            SetFlag<HardEvent::MTE3_MTE2>(eventId);
                            WaitFlag<HardEvent::MTE3_MTE2>(eventId);
                            pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(eventId);
                        }
                    }
                    LoadHead(item, head + 1, rowStart, liveSlot ^ 1U, nextSlot, true);
                } else {
                    if (head != 0) {
                        {
                            const auto eventId = pipe_.AllocEventID<HardEvent::MTE3_MTE2>();
                            SetFlag<HardEvent::MTE3_MTE2>(eventId);
                            WaitFlag<HardEvent::MTE3_MTE2>(eventId);
                            pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(eventId);
                        }
                    }
                    stateSlot = liveSlot != 0;
                    PrefetchNextState(work, stateSlot);
                }
                auto key = inputSlot == 0 ? k0_.Get<float>() : k1_.Get<float>();
                auto gate = inputSlot == 0 ? g0_.Get<float>() : g1_.Get<float>();
                auto correction = inputSlot == 0 ? c0_.Get<float>() : c1_.Get<float>();
                ReplayToken(live, key, gate, correction, start, count, item.boundary, item.boundaryStep, head, snapshot, nextStart == tokens);
                if constexpr (!SingleBatch) {
                    {
                        const auto eventId = pipe_.AllocEventID<HardEvent::V_MTE2>();
                        SetFlag<HardEvent::V_MTE2>(eventId);
                        WaitFlag<HardEvent::V_MTE2>(eventId);
                        pipe_.ReleaseEventID<HardEvent::V_MTE2>(eventId);
                    }
                }
                inputSlot = nextSlot;
                start = nextStart;
            }
            // 等待状态预取和卷积窗口读取完成后，再开始写 GM。
            {
                const auto eventId = pipe_.AllocEventID<HardEvent::MTE2_MTE3>();
                SetFlag<HardEvent::MTE2_MTE3>(eventId);
                WaitFlag<HardEvent::MTE2_MTE3>(eventId);
                pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(eventId);
            }
            if (stagedConv && head == 0) {
                if (item.boundary >= 0) {
                    StageConvWindow<false>(layer, item.boundary, 0, true);
                }
                StageConvWindow<false>(layer, item.destination, 0, false);
            }
            if (item.boundary >= 0) {
                WriteState<false>(item.boundary, head, rowStart, snapshot, item.bypassStateL2);
            }
            if constexpr (std::is_same_v<State, bfloat16_t>) {
                const uint32_t elements = data_.rowsPerAiv * KeyDim;
                auto final = snapshot[elements];
                WriteState<false>(item.destination, head, rowStart, final, item.bypassStateL2);
            } else {
                WriteState<false>(item.destination, head, rowStart, live, item.bypassStateL2);
            }
        }
        {
            const auto eventId = pipe_.AllocEventID<HardEvent::MTE3_S>();
            SetFlag<HardEvent::MTE3_S>(eventId);
            WaitFlag<HardEvent::MTE3_S>(eventId);
            pipe_.ReleaseEventID<HardEvent::MTE3_S>(eventId);
        }
    }

    // 在一个 VF 内重放一块 token，相邻 token 之间的工作状态以 FP32 保存在 UB。
    __aicore__ inline void ReplayToken(LocalTensor<float> live, LocalTensor<float> key, LocalTensor<float> gate,
                                       LocalTensor<float> correction, uint32_t start, uint32_t count,
                                       int32_t boundary, uint32_t boundaryStep, uint64_t head, LocalTensor<State> snapshot, bool lastBatch)
    {
        const bool capture = boundary >= 0 && boundaryStep > start && boundaryStep - start <= count;
        if constexpr (std::is_same_v<State, float>) {
            if (capture && head != 0) {
                {
                    const auto eventId = pipe_.AllocEventID<HardEvent::MTE3_V>();
                    SetFlag<HardEvent::MTE3_V>(eventId);
                    WaitFlag<HardEvent::MTE3_V>(eventId);
                    pipe_.ReleaseEventID<HardEvent::MTE3_V>(eventId);
                }
            }
        }
        const uint16_t boundaryToken = capture ? static_cast<uint16_t>(boundaryStep - start) : 0;
        auto state = reinterpret_cast<__ubuf__ float *>(live.GetPhyAddr());
        auto k = reinterpret_cast<__ubuf__ bfloat16_t *>(key.GetPhyAddr());
        auto decay = reinterpret_cast<__ubuf__ bfloat16_t *>(gate.GetPhyAddr());
        auto corr = reinterpret_cast<__ubuf__ float *>(correction.GetPhyAddr());
        auto saved = reinterpret_cast<__ubuf__ State *>(snapshot.GetPhyAddr());
        const uint16_t size = static_cast<uint16_t>(count);
        if constexpr (std::is_same_v<State, float>) {
            ReplayVector::DispatchBatch<false, false>(state, k, decay, corr, saved, size, boundaryToken);
        } else if (start == 0 && lastBatch) {
            if (size == 1) {
                if (capture) {
                    ReplayVector::UpdateSingle<true>(state, k, decay, corr, saved);
                } else {
                    ReplayVector::UpdateSingle<false>(state, k, decay, corr, saved);
                }
            } else {
                ReplayVector::DispatchBatch<true, true>(state, k, decay, corr, saved, size, boundaryToken);
            }
        } else if (start == 0) {
            ReplayVector::DispatchBatch<true, false>(state, k, decay, corr, saved, size, boundaryToken);
        } else if (lastBatch) {
            ReplayVector::DispatchBatch<false, true>(state, k, decay, corr, saved, size, boundaryToken);
        } else {
            ReplayVector::DispatchBatch<false, false>(state, k, decay, corr, saved, size, boundaryToken);
        }
        PipeBarrier<PIPE_V>();
    }

    // 由处理当前请求的 AIV 负责全部卷积通道。
    __aicore__ inline uint32_t ChannelsPerAiv() const
    {
        return data_.channels;
    }

    // 检查 PCW 窗口能否容纳于 UB，以及其步长能否用一次 DMA 表达。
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

    // 在专用 UB 与对应页之间搬运最终或边界 PCW 窗口。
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

    // 搬运最终及可选的边界卷积窗口，按顺序处理以避免原地写回覆盖后续读入。
    __aicore__ inline void Compact(uint64_t layer, int32_t source, int32_t destination, int32_t boundary,
                                   uint32_t tokens, uint32_t boundaryStep)
    {
        const uint32_t prefix = data_.history - data_.cacheTokens + 1;
        // 较小的连续 PWC 窗口由一个 AIV 搬运，包含最终窗口和可选边界窗口。
        const uint32_t maxBytes = ConvUbBytes / (boundary >= 0 ? 2 : 1);
        if (static_cast<uint64_t>(prefix) * data_.channels <= maxBytes / sizeof(Conv) &&
            data_.stride.conv[ChannelAxis] == 1 &&
            data_.stride.conv[TokenAxis] == data_.channels) {
            CopyDenseHistory(layer, source, destination, boundary, tokens, boundaryStep, prefix);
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
        for (uint32_t channel = 0; channel < data_.channels; channel += channelTile) {
            const uint32_t channelRemaining = data_.channels - channel;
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

    // 在写回任一目标之前，先将连续 PWC 源窗口暂存到 UB。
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
            {
                const auto eventId = pipe_.AllocEventID<HardEvent::MTE2_MTE3>();
                SetFlag<HardEvent::MTE2_MTE3>(eventId);
                WaitFlag<HardEvent::MTE2_MTE3>(eventId);
                pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(eventId);
            }
            DataCopyPad(boundaryDst, boundaryWindow, params);
        } else {
            {
                const auto eventId = pipe_.AllocEventID<HardEvent::MTE2_MTE3>();
                SetFlag<HardEvent::MTE2_MTE3>(eventId);
                WaitFlag<HardEvent::MTE2_MTE3>(eventId);
                pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(eventId);
            }
        }
        DataCopyPad(finalDst, finalWindow, params);
        {
            const auto eventId = pipe_.AllocEventID<HardEvent::MTE3_MTE2>();
            SetFlag<HardEvent::MTE3_MTE2>(eventId);
            WaitFlag<HardEvent::MTE3_MTE2>(eventId);
            pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(eventId);
        }
    }

    // 将一块按步长寻址的卷积历史读入 UB，并写到目标窗口的对应位置。
    __aicore__ inline void CopyWindow(__gm__ Conv *source, __gm__ Conv *destination, uint64_t channelStride,
                                      uint64_t tokenStride, uint32_t sourceBegin, uint32_t begin, uint32_t count,
                                      uint32_t channelBegin, uint32_t channels)
    {
        auto temp = conv_.Get<Conv>();
        const uint32_t elemBytes = sizeof(Conv);
        const uint32_t pitch = ConvTileBytes / elemBytes;
        GlobalTensor<Conv> src, dst;
        // PWC 布局下，相同历史位置的各通道连续存放。
        // 先读入整块再写回，原地窗口也遵循此顺序。
        if (channelStride == 1 && tokenStride != 1) {
            const uint32_t bytes = channels * elemBytes;
            const uint32_t rowPitch = (bytes + CopyBlockBytes - 1) / CopyBlockBytes * CopyBlockBytes / elemBytes;
            const DataCopyParams params{1, static_cast<uint16_t>(bytes), 0, 0};
            src.SetGlobalBuffer(source + channelBegin + (sourceBegin + begin) * tokenStride);
            dst.SetGlobalBuffer(destination + channelBegin + begin * tokenStride);
            for (uint32_t t = 0; t < count; ++t) {
                DataCopyPad(temp[t * rowPitch], src[t * tokenStride], params, {false, 0, 0, 0});
            }
            {
                const auto eventId = pipe_.AllocEventID<HardEvent::MTE2_MTE3>();
                SetFlag<HardEvent::MTE2_MTE3>(eventId);
                WaitFlag<HardEvent::MTE2_MTE3>(eventId);
                pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(eventId);
            }
            for (uint32_t t = 0; t < count; ++t) {
                DataCopyPad(dst[t * tokenStride], temp[t * rowPitch], params);
            }
            {
                const auto eventId = pipe_.AllocEventID<HardEvent::MTE3_MTE2>();
                SetFlag<HardEvent::MTE3_MTE2>(eventId);
                WaitFlag<HardEvent::MTE3_MTE2>(eventId);
                pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(eventId);
            }
            return;
        }
        for (uint32_t channel = 0; channel < channels; ++channel) {
            const uint64_t offset = (channelBegin + channel) * channelStride + begin * tokenStride;
            src.SetGlobalBuffer(source + offset + sourceBegin * tokenStride);
            dst.SetGlobalBuffer(destination + offset);
            // 连续时间窗口可放入单个对齐的通道槽。
            const uint32_t width = tokenStride == 1 ? count : 1;
            const DataCopyParams params{1, static_cast<uint16_t>(width * elemBytes), 0, 0};
            auto alignedSlot = temp[channel * pitch];
            for (uint32_t item = 0; item < count; item += width) {
                const uint64_t tokenOffset = item * tokenStride;
                DataCopyPad(alignedSlot, src[tokenOffset], params, {false, 0, 0, 0});
                {
                    const auto eventId = pipe_.AllocEventID<HardEvent::MTE2_MTE3>();
                    SetFlag<HardEvent::MTE2_MTE3>(eventId);
                    WaitFlag<HardEvent::MTE2_MTE3>(eventId);
                    pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(eventId);
                }
                DataCopyPad(dst[tokenOffset], alignedSlot, params);
                {
                    const auto eventId = pipe_.AllocEventID<HardEvent::MTE3_MTE2>();
                    SetFlag<HardEvent::MTE3_MTE2>(eventId);
                    WaitFlag<HardEvent::MTE3_MTE2>(eventId);
                    pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(eventId);
                }
            }
        }
    }

    Request nextRequest_;
    uint64_t nextWork_;
    StateLayout nextLayout_{}, stateLayout_{};
    CommitTiling data_{};
    uint64_t layer_{};
    uint64_t correctionBlockBase_{};
    TPipe pipe_;
    TBuf<TPosition::VECCALC> state0_, state1_, boundary_, k0_, g0_, c0_, k1_, g1_, c1_;
    TBuf<TPosition::VECCALC> conv_;
    ListTensorDesc statePages_;
    ListTensorDesc correctionPages_;
    ListTensorDesc convPages_;
    ListTensorDesc keyPages_;
    ListTensorDesc decayPages_;
    uint64_t correctionHeadStride_, correctionTokenStride_;
    uint64_t keyHeadStride_, keyTokenStride_;
    uint64_t decayHeadStride_, decayTokenStride_;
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
} // 命名空间 KdaRecoverssm
