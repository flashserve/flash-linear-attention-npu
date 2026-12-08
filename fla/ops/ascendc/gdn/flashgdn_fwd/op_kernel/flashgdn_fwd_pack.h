// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// BSD-3-Clause. 有限槽收集和写回；不改变输入或原生中间量的数据类型。
#ifndef FLA_FLASHGDN_FWD_PACK_H
#define FLA_FLASHGDN_FWD_PACK_H

#include "kernel_operator.h"
#include "flashgdn_fwd_tiling_data.h"

namespace FlashGdn {
using namespace AscendC;

__aicore__ inline uint64_t Smaller(uint64_t a, uint64_t b) { return a < b ? a : b; }

template <class T>
__aicore__ inline GlobalTensor<T> Global(GM_ADDR pointer)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(pointer));
    return tensor;
}

struct Chain {
    uint64_t index{};
    uint64_t batch{};
    uint64_t head{};
    uint64_t keyHead{};
    uint64_t begin{};
    uint64_t length{};
    bool active{};
};

__aicore__ inline Chain DecodeChain(const __gm__ FlashGdnFwdTilingData &t,
                                   GM_ADDR cuSeqlens, uint64_t index)
{
    Chain chain{};
    chain.index = index;
    if (index >= t.sequenceCount * t.valueHeads) return chain;
    const uint64_t sequence = index / t.valueHeads;
    chain.head = index % t.valueHeads;
    chain.keyHead = chain.head / (t.valueHeads / t.keyHeads);
    chain.length = t.tokens;
    chain.active = true;
    if (t.isVarlen != 0) {
        auto cu = Global<int64_t>(cuSeqlens);
        const int64_t begin = cu.GetValue(sequence * t.cuSeqlensStride);
        const int64_t end = cu.GetValue((sequence + 1) * t.cuSeqlensStride);
        // 错误元数据不进入 DMA；公开错误语义由 host 入口统一处理。
        if (begin < 0 || end < begin || static_cast<uint64_t>(end) > t.tokens) {
            chain.active = false;
            chain.length = 0;
            return chain;
        }
        chain.begin = static_cast<uint64_t>(begin);
        chain.length = static_cast<uint64_t>(end - begin);
    } else {
        chain.batch = sequence;
    }
    return chain;
}

__aicore__ inline uint64_t WaveLength(const __gm__ FlashGdnFwdTilingData &t,
                                    GM_ADDR cuSeqlens, uint64_t wave)
{
    uint64_t length = 0;
    for (uint64_t slot = 0; slot < t.slots; ++slot) {
        const Chain chain = DecodeChain(t, cuSeqlens, wave + slot);
        if (chain.active && chain.length > length) length = chain.length;
    }
    return length;
}

// 收集阶段的 UB 与 Prepare/H/O 的资源对象生命周期分离。
// [0,32KiB) 流式数据；[32KiB,34KiB) FP32 标量填充行；其后为密集行与独立索引。
// 索引从不与尚未完成 DMA 的输入/输出复用。
class Transfer {
    static constexpr uint32_t kRows = 64;
    static constexpr uint32_t kScalarBase = 32 * 1024;
    static constexpr uint32_t kDenseBase = kScalarBase + kRows * 8 * sizeof(float);
    static constexpr uint32_t kIndexBase = kDenseBase + kRows * sizeof(float);
    TPipe pipe_;
    TBuf<TPosition::VECCALC> buffer_;
    TEventID m2v_, v2m2_, v2m3_, m3v_, m3m2_, s2v_;

    template <class T>
    __aicore__ inline LocalTensor<T> Local(uint32_t bytes = 0)
    {
        return buffer_.Get<uint8_t>()[bytes].template ReinterpretCast<T>();
    }

public:
    __aicore__ inline Transfer()
    {
        pipe_.InitBuffer(buffer_, 40 * 1024);
        m2v_ = pipe_.AllocEventID<HardEvent::MTE2_V>();
        v2m2_ = pipe_.AllocEventID<HardEvent::V_MTE2>();
        v2m3_ = pipe_.AllocEventID<HardEvent::V_MTE3>();
        m3v_ = pipe_.AllocEventID<HardEvent::MTE3_V>();
        m3m2_ = pipe_.AllocEventID<HardEvent::MTE3_MTE2>();
        s2v_ = pipe_.AllocEventID<HardEvent::S_V>();
        auto indices = Local<int32_t>(kIndexBase);
        CreateVecIndex(indices, int32_t{0}, kRows);
        Fence<HardEvent::S_V>();
        PipeBarrier<PIPE_V>();
        Muls(indices, indices, int32_t{32}, kRows);
        PipeBarrier<PIPE_V>();
    }

    template <HardEvent E>
    __aicore__ inline void Fence()
    {
        TEventID id{};
        if constexpr (E == HardEvent::MTE2_V) id = m2v_;
        if constexpr (E == HardEvent::V_MTE2) id = v2m2_;
        if constexpr (E == HardEvent::V_MTE3) id = v2m3_;
        if constexpr (E == HardEvent::MTE3_V) id = m3v_;
        if constexpr (E == HardEvent::MTE3_MTE2) id = m3m2_;
        if constexpr (E == HardEvent::S_V) id = s2v_;
        SetFlag<E>(id);
        WaitFlag<E>(id);
    }

    __aicore__ inline ~Transfer()
    {
        PipeBarrier<PIPE_ALL>();
        pipe_.ReleaseEventID<HardEvent::MTE2_V>(m2v_);
        pipe_.ReleaseEventID<HardEvent::V_MTE2>(v2m2_);
        pipe_.ReleaseEventID<HardEvent::V_MTE3>(v2m3_);
        pipe_.ReleaseEventID<HardEvent::MTE3_V>(m3v_);
        pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(m3m2_);
        pipe_.ReleaseEventID<HardEvent::S_V>(s2v_);
    }

    // 完整写入 64x128 的槽切片；尾部在读入前置零。
    __aicore__ inline void CollectMatrix(GM_ADDR source, uint64_t sourceOffset,
                                         uint64_t tokenStride, GM_ADDR destination,
                                         uint64_t destinationOffset, uint32_t validRows)
    {
        auto data = Local<bfloat16_t>();
        Duplicate(data.template ReinterpretCast<uint32_t>(), uint32_t{0}, kRows * kHeadDim / 2);
        Fence<HardEvent::V_MTE2>();
        if (validRows != 0) {
            auto src = Global<bfloat16_t>(source);
            const DataCopyPadExtParams<bfloat16_t> padding{false, 0, 0, 0};
            if (tokenStride >= kHeadDim && (tokenStride - kHeadDim) <= UINT32_MAX / 2) {
                const DataCopyExtParams copy{
                    static_cast<uint16_t>(validRows), static_cast<uint32_t>(kHeadDim * 2),
                    static_cast<uint32_t>((tokenStride - kHeadDim) * 2), 0, 0};
                DataCopyPad(data, src[sourceOffset], copy, padding);
            } else {
                const DataCopyExtParams copy{1, static_cast<uint32_t>(kHeadDim * 2), 0, 0, 0};
                for (uint32_t row = 0; row < validRows; ++row) {
                    DataCopyPad(data[row * kHeadDim], src[sourceOffset + row * tokenStride], copy, padding);
                }
            }
        }
        Fence<HardEvent::MTE2_V>();
        Fence<HardEvent::V_MTE3>();
        auto dst = Global<bfloat16_t>(destination);
        DataCopy(dst[destinationOffset], data, static_cast<uint32_t>(kRows * kHeadDim));
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void CollectScalar(GM_ADDR source, uint64_t sourceOffset,
                                         uint64_t tokenStride, GM_ADDR destination,
                                         uint64_t destinationOffset, uint32_t validRows)
    {
        auto padded = Local<float>(kScalarBase);
        auto dense = Local<float>(kDenseBase);
        Duplicate(padded, 0.0f, kRows * 8);
        Fence<HardEvent::V_MTE2>();
        if (validRows != 0) {
            auto src = Global<float>(source);
            const DataCopyPadExtParams<float> padding{true, 0, 7, 0.0f};
            if (tokenStride >= 1 && tokenStride - 1 <= UINT32_MAX / sizeof(float)) {
                const DataCopyExtParams copy{
                    static_cast<uint16_t>(validRows), sizeof(float),
                    static_cast<uint32_t>((tokenStride - 1) * sizeof(float)), 0, 0};
                DataCopyPad(padded, src[sourceOffset], copy, padding);
            } else {
                const DataCopyExtParams copy{1, sizeof(float), 0, 0, 0};
                for (uint32_t row = 0; row < validRows; ++row) {
                    DataCopyPad(padded[row * 8], src[sourceOffset + row * tokenStride], copy, padding);
                }
            }
        }
        Fence<HardEvent::MTE2_V>();
        Gather(dense, padded, Local<uint32_t>(kIndexBase), 0, kRows);
        PipeBarrier<PIPE_V>();
        Fence<HardEvent::V_MTE3>();
        auto dst = Global<float>(destination);
        DataCopy(dst[destinationOffset], dense, kRows);
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::MTE3_MTE2>();
    }

    // FP32 KV 状态每个 AIV 搬 64 行；不经过 Vector 算术或 BF16 cast。
    __aicore__ inline void CopyState(GM_ADDR source, uint64_t sourceOffset,
                                     GM_ADDR destination, uint64_t destinationOffset, bool load)
    {
        auto data = Local<float>();
        constexpr uint32_t elements = kHeadDim * kHeadDim / 2;
        if (load) {
            auto src = Global<float>(source);
            DataCopy(data, src[sourceOffset], elements);
        } else {
            Duplicate(data, 0.0f, elements);
        }
        Fence<HardEvent::MTE2_V>();
        Fence<HardEvent::V_MTE3>();
        auto dst = Global<float>(destination);
        DataCopy(dst[destinationOffset], data, elements);
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void StoreOutput(GM_ADDR source, uint64_t sourceOffset,
                                       GM_ADDR destination, uint64_t destinationOffset,
                                       uint64_t destinationTokenStride, uint32_t rows)
    {
        auto data = Local<bfloat16_t>();
        auto src = Global<bfloat16_t>(source);
        DataCopy(data, src[sourceOffset], static_cast<uint32_t>(rows * kHeadDim));
        Fence<HardEvent::MTE2_V>();
        Fence<HardEvent::V_MTE3>();
        auto dst = Global<bfloat16_t>(destination);
        if (destinationTokenStride >= kHeadDim &&
            destinationTokenStride - kHeadDim <= UINT32_MAX / 2) {
            const DataCopyExtParams copy{
                static_cast<uint16_t>(rows), static_cast<uint32_t>(kHeadDim * 2), 0,
                static_cast<uint32_t>((destinationTokenStride - kHeadDim) * 2), 0};
            DataCopyPad(dst[destinationOffset], data, copy);
        } else {
            const DataCopyExtParams copy{1, static_cast<uint32_t>(kHeadDim * 2), 0, 0, 0};
            for (uint32_t row = 0; row < rows; ++row) {
                DataCopyPad(dst[destinationOffset + row * destinationTokenStride], data[row * kHeadDim], copy);
            }
        }
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::MTE3_MTE2>();
    }
};

__aicore__ inline uint64_t GroupIndex()
{
    uint64_t group = GetBlockIdx();
    if ASCEND_IS_AIV { group /= GetSubBlockNum(); }
    return group;
}

__aicore__ inline void InitializeStates(const __gm__ FlashGdnFwdTilingData &t,
                                       GM_ADDR cuSeqlens, GM_ADDR initialState,
                                       GM_ADDR state0, uint64_t wave)
{
    if ASCEND_IS_AIV {
        Transfer transfer;
        const uint64_t half = GetSubBlockIdx() * (kHeadDim * kHeadDim / 2);
        for (uint64_t slot = GroupIndex(); slot < t.slots; slot += GetBlockNum()) {
            const Chain chain = DecodeChain(t, cuSeqlens, wave + slot);
            transfer.CopyState(initialState, chain.index * kHeadDim * kHeadDim + half,
                               state0, slot * kHeadDim * kHeadDim + half,
                               chain.active && t.hasInitialState != 0);
        }
    }
}

__aicore__ inline uint64_t SourceOffset(const Chain &chain, const InputStrides &strides,
                                       uint64_t token, uint64_t head)
{
    return chain.batch * strides.batch + (chain.begin + token) * strides.token + head * strides.head;
}

__aicore__ inline void CollectWindow(const __gm__ FlashGdnFwdTilingData &t,
                                    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
                                    GM_ADDR cuSeqlens, GM_ADDR user, uint64_t wave, uint64_t window)
{
    if ASCEND_IS_AIV {
        Transfer transfer;
        const InputStrides qs{t.qStrides.batch, t.qStrides.token, t.qStrides.head};
        const InputStrides ks{t.kStrides.batch, t.kStrides.token, t.kStrides.head};
        const InputStrides vs{t.vStrides.batch, t.vStrides.token, t.vStrides.head};
        const InputStrides gs{t.gStrides.batch, t.gStrides.token, t.gStrides.head};
        const InputStrides bs{t.betaStrides.batch, t.betaStrides.token, t.betaStrides.head};
        const uint64_t headGroup=t.slots/t.keySlots;
        // 同一局部组完整属于一个 sequence/key head，代表 slot 只收集一次 Q/K。
        // 同组各核沿 token 分担这个 key head，保持每个 Q/K tile 恰好搬一次。
        const uint64_t groupId = GroupIndex();
        const uint64_t groupCount = GetBlockNum();
        const uint64_t firstKey = groupId % t.keySlots;
        const uint64_t teams = 1 + (groupCount - 1 - firstKey) / t.keySlots;
        const uint64_t lane = (groupId / t.keySlots) * GetSubBlockNum() + GetSubBlockIdx();
        for (uint64_t keySlot = firstKey; keySlot < t.keySlots; keySlot += groupCount) {
            const Chain chain = DecodeChain(t, cuSeqlens, wave + keySlot * headGroup);
            for (uint64_t row = lane * kChunkSize; row < t.windowTokens;
                 row += teams * GetSubBlockNum() * kChunkSize) {
                const uint64_t position = window + row;
                const uint32_t valid = chain.active && position < chain.length
                    ? static_cast<uint32_t>(Smaller(kChunkSize, chain.length - position)) : 0;
                const uint64_t matrixOffset = (keySlot * t.windowTokens + row) * kHeadDim;
                transfer.CollectMatrix(q, SourceOffset(chain, qs, position, chain.keyHead), qs.token,
                                       user + t.qOffset, matrixOffset, valid);
                transfer.CollectMatrix(k, SourceOffset(chain, ks, position, chain.keyHead), ks.token,
                                       user + t.kOffset, matrixOffset, valid);
            }
        }
        for (uint64_t slot = GroupIndex(); slot < t.slots; slot += GetBlockNum()) {
            const Chain chain = DecodeChain(t, cuSeqlens, wave + slot);
            for (uint64_t row = GetSubBlockIdx() * kChunkSize; row < t.windowTokens;
                 row += GetSubBlockNum() * kChunkSize) {
                const uint64_t position = window + row;
                const uint32_t valid = chain.active && position < chain.length
                    ? static_cast<uint32_t>(Smaller(kChunkSize, chain.length - position)) : 0;
                const uint64_t matrixOffset = (slot * t.windowTokens + row) * kHeadDim;
                const uint64_t scalarOffset = slot * t.windowTokens + row;
                transfer.CollectMatrix(v, SourceOffset(chain, vs, position, chain.head), vs.token,
                                       user + t.vOffset, matrixOffset, valid);
                transfer.CollectScalar(g, SourceOffset(chain, gs, position, chain.head), gs.token,
                                       user + t.rawGOffset, scalarOffset, valid);
                transfer.CollectScalar(beta, SourceOffset(chain, bs, position, chain.head), bs.token,
                                       user + t.betaOffset, scalarOffset, valid);
            }
        }
    }
}

__aicore__ inline void ScatterOutput(const __gm__ FlashGdnFwdTilingData &t,
                                    GM_ADDR cuSeqlens, GM_ADDR source, GM_ADDR output,
                                    uint64_t wave, uint64_t window)
{
    if ASCEND_IS_AIV {
        Transfer transfer;
        for (uint64_t slot = GroupIndex(); slot < t.slots; slot += GetBlockNum()) {
            const Chain chain = DecodeChain(t, cuSeqlens, wave + slot);
            for (uint64_t row = GetSubBlockIdx() * kChunkSize; row < t.windowTokens;
                 row += GetSubBlockNum() * kChunkSize) {
                const uint64_t position = window + row;
                if (!chain.active || position >= chain.length) continue;
                const uint32_t valid = static_cast<uint32_t>(Smaller(kChunkSize, chain.length - position));
                const uint64_t token = chain.batch * t.tokens + chain.begin + position;
                transfer.StoreOutput(source, (slot * t.windowTokens + row) * kHeadDim,
                                     output, (token * t.valueHeads + chain.head) * kHeadDim,
                                     t.valueHeads * kHeadDim, valid);
            }
        }
    }
}

__aicore__ inline void ScatterStates(const __gm__ FlashGdnFwdTilingData &t,
                                    GM_ADDR cuSeqlens, GM_ADDR source, GM_ADDR finalState, uint64_t wave)
{
    if ASCEND_IS_AIV {
        Transfer transfer;
        const uint64_t half = GetSubBlockIdx() * (kHeadDim * kHeadDim / 2);
        for (uint64_t slot = GroupIndex(); slot < t.slots; slot += GetBlockNum()) {
            const Chain chain = DecodeChain(t, cuSeqlens, wave + slot);
            if (!chain.active) continue;
            transfer.CopyState(source, slot * kHeadDim * kHeadDim + half,
                               finalState, chain.index * kHeadDim * kHeadDim + half, true);
        }
    }
}

} // namespace FlashGdn
#endif
