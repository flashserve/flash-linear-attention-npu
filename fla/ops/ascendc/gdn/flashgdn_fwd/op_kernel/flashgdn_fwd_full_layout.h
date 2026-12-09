// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
// 全域 BSND/BTH -> BNSD/BHT 搬运；数据只经过 DMA/Gather，不参与数值算术。
#ifndef FLA_FLASHGDN_FWD_FULL_LAYOUT_H
#define FLA_FLASHGDN_FWD_FULL_LAYOUT_H

#include "kernel_operator.h"
#include "flashgdn_fwd_tiling_data.h"

namespace FlashGdn {

__aicore__ inline bool FullLayoutRegionValid(const __gm__ FlashGdnFwdTilingData &t,
                                           uint64_t bit, uint64_t offset, uint64_t heads,
                                           uint64_t elementBytes)
{
    if ((t.tokenMajorMask & bit) == 0) return true;
    uint64_t bytes = t.batch;
    if (heads == 0 || bytes > UINT64_MAX / heads) return false;
    bytes *= heads;
    if (t.tokens == 0 || bytes > UINT64_MAX / t.tokens) return false;
    bytes *= t.tokens;
    if (bytes > UINT64_MAX / elementBytes) return false;
    bytes *= elementBytes;
    return offset % 512 == 0 && offset <= t.userWorkspaceBytes && bytes <= t.userWorkspaceBytes - offset;
}

__aicore__ inline bool FullLayoutContractValid(const __gm__ FlashGdnFwdTilingData &t)
{
    return (t.tokenMajorMask & ~uint64_t{31}) == 0 &&
        FullLayoutRegionValid(t, 1, t.qOffset, t.keyHeads, kHeadDim * sizeof(uint16_t)) &&
        FullLayoutRegionValid(t, 2, t.kOffset, t.keyHeads, kHeadDim * sizeof(uint16_t)) &&
        FullLayoutRegionValid(t, 4, t.vOffset, t.valueHeads, kHeadDim * sizeof(uint16_t)) &&
        FullLayoutRegionValid(t, 8, t.rawGOffset, t.valueHeads, sizeof(float)) &&
        FullLayoutRegionValid(t, 16, t.betaOffset, t.valueHeads, sizeof(float));
}

class FullLayoutTransfer {
    static constexpr uint32_t ROWS = 64;
    static constexpr uint32_t PADDED_BASE = ROWS * kHeadDim * sizeof(uint16_t);
    static constexpr uint32_t DENSE_BASE = PADDED_BASE + ROWS * 8 * sizeof(float);
    static constexpr uint32_t INDEX_BASE = DENSE_BASE + ROWS * sizeof(float);
    static constexpr uint32_t BUFFER_BYTES = INDEX_BASE + ROWS * sizeof(uint32_t);

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer_;
    AscendC::TEventID m2v_, v2m3_, m3v_, m3m2_, m2m3_, s2v_;

    template <class T>
    __aicore__ inline AscendC::LocalTensor<T> Local(uint32_t offset = 0)
    {
        return buffer_.Get<uint8_t>()[offset].template ReinterpretCast<T>();
    }

    template <class T>
    __aicore__ inline AscendC::GlobalTensor<T> Global(GM_ADDR pointer)
    {
        AscendC::GlobalTensor<T> tensor;
        tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(pointer));
        return tensor;
    }

    template <AscendC::HardEvent E>
    __aicore__ inline void Fence()
    {
        AscendC::TEventID id{};
        if constexpr (E == AscendC::HardEvent::MTE2_V) id = m2v_;
        if constexpr (E == AscendC::HardEvent::V_MTE3) id = v2m3_;
        if constexpr (E == AscendC::HardEvent::MTE3_V) id = m3v_;
        if constexpr (E == AscendC::HardEvent::MTE3_MTE2) id = m3m2_;
        if constexpr (E == AscendC::HardEvent::MTE2_MTE3) id = m2m3_;
        if constexpr (E == AscendC::HardEvent::S_V) id = s2v_;
        AscendC::SetFlag<E>(id);
        AscendC::WaitFlag<E>(id);
    }

    __aicore__ inline uint32_t Count(uint64_t left, uint64_t right)
    {
        return static_cast<uint32_t>(left < right ? left : right);
    }

public:
    __aicore__ inline FullLayoutTransfer()
    {
        pipe_.InitBuffer(buffer_, BUFFER_BYTES);
        m2v_ = pipe_.AllocEventID<AscendC::HardEvent::MTE2_V>();
        v2m3_ = pipe_.AllocEventID<AscendC::HardEvent::V_MTE3>();
        m3v_ = pipe_.AllocEventID<AscendC::HardEvent::MTE3_V>();
        m3m2_ = pipe_.AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
        m2m3_ = pipe_.AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
        s2v_ = pipe_.AllocEventID<AscendC::HardEvent::S_V>();
        auto indices = Local<int32_t>(INDEX_BASE);
        AscendC::CreateVecIndex(indices, int32_t{0}, ROWS);
        Fence<AscendC::HardEvent::S_V>();
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(indices, indices, int32_t{32}, ROWS);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline ~FullLayoutTransfer()
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        pipe_.ReleaseEventID<AscendC::HardEvent::MTE2_V>(m2v_);
        pipe_.ReleaseEventID<AscendC::HardEvent::V_MTE3>(v2m3_);
        pipe_.ReleaseEventID<AscendC::HardEvent::MTE3_V>(m3v_);
        pipe_.ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(m3m2_);
        pipe_.ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(m2m3_);
        pipe_.ReleaseEventID<AscendC::HardEvent::S_V>(s2v_);
    }

    // 每个 task 独占一个 head 内的真实 token 行；尾 task 仅搬有效行。
    __aicore__ inline void Matrix(GM_ADDR source, GM_ADDR destination,
                                  uint64_t batch, uint64_t heads, uint64_t tokens,
                                  uint64_t worker, uint64_t workers)
    {
        auto input = Global<bfloat16_t>(source);
        auto output = Global<bfloat16_t>(destination);
        auto data = Local<bfloat16_t>();
        const uint64_t tiles = tokens / ROWS + (tokens % ROWS != 0);
        const uint64_t tasks = batch * heads * tiles;
        for (uint64_t task = worker; task < tasks; task += workers) {
            const uint64_t headTask = task / tiles;
            const uint64_t token = (task % tiles) * ROWS;
            const uint64_t b = headTask / heads;
            const uint64_t h = headTask % heads;
            const uint32_t rows = Count(ROWS, tokens - token);
            const uint64_t src = ((b * tokens + token) * heads + h) * kHeadDim;
            const uint64_t dst = (headTask * tokens + token) * kHeadDim;
            const AscendC::DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
            if (heads - 1 <= UINT32_MAX / (kHeadDim * sizeof(uint16_t))) {
                const AscendC::DataCopyExtParams copy{
                    static_cast<uint16_t>(rows), static_cast<uint32_t>(kHeadDim * sizeof(uint16_t)),
                    static_cast<uint32_t>((heads - 1) * kHeadDim * sizeof(uint16_t)), 0, 0};
                AscendC::DataCopyPad(data, input[src], copy, pad);
            } else {
                const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(kHeadDim * sizeof(uint16_t)), 0, 0, 0};
                for (uint32_t row = 0; row < rows; ++row) {
                    AscendC::DataCopyPad(data[row * kHeadDim], input[src + row * heads * kHeadDim], copy, pad);
                }
            }
            Fence<AscendC::HardEvent::MTE2_MTE3>();
            const AscendC::DataCopyExtParams store{
                1, static_cast<uint32_t>(rows * kHeadDim * sizeof(uint16_t)), 0, 0, 0};
            AscendC::DataCopyPad(output[dst], data, store);
            Fence<AscendC::HardEvent::MTE3_MTE2>();
        }
    }

    // 按整个 BHT 的连续输出块分核。T 非 8 倍数时，同一块可包含相邻 head 的
    // 有效元素；源 DMA 在真实 T 边界拆开，最终只写 count 个元素，不按 head 补齐。
    __aicore__ inline void Scalar(GM_ADDR source, GM_ADDR destination,
                                  uint64_t batch, uint64_t heads, uint64_t tokens,
                                  uint64_t worker, uint64_t workers)
    {
        auto input = Global<float>(source);
        auto output = Global<float>(destination);
        auto padded = Local<float>(PADDED_BASE);
        auto dense = Local<float>(DENSE_BASE);
        const uint64_t elements = batch * heads * tokens;
        const uint64_t tiles = elements / ROWS + (elements % ROWS != 0);
        for (uint64_t tile = worker; tile < tiles; tile += workers) {
            const uint64_t begin = tile * ROWS;
            const uint32_t count = Count(ROWS, elements - begin);
            uint32_t loaded = 0;
            while (loaded < count) {
                const uint64_t linear = begin + loaded;
                const uint64_t headTask = linear / tokens;
                const uint64_t token = linear % tokens;
                const uint64_t b = headTask / heads;
                const uint64_t h = headTask % heads;
                const uint32_t rows = Count(count - loaded, tokens - token);
                const uint64_t src = (b * tokens + token) * heads + h;
                const AscendC::DataCopyPadExtParams<float> pad{true, 0, 7, 0.0f};
                if (heads - 1 <= UINT32_MAX / sizeof(float)) {
                    const AscendC::DataCopyExtParams copy{
                        static_cast<uint16_t>(rows), sizeof(float),
                        static_cast<uint32_t>((heads - 1) * sizeof(float)), 0, 0};
                    AscendC::DataCopyPad(padded[loaded * 8], input[src], copy, pad);
                } else {
                    const AscendC::DataCopyExtParams copy{1, sizeof(float), 0, 0, 0};
                    for (uint32_t row = 0; row < rows; ++row) {
                        AscendC::DataCopyPad(padded[(loaded + row) * 8], input[src + row * heads], copy, pad);
                    }
                }
                loaded += rows;
            }
            Fence<AscendC::HardEvent::MTE2_V>();
            // Gather 是原样搬移 FP32 位；唯一的向量乘法只构造固定索引。
            AscendC::Gather(dense, padded, Local<uint32_t>(INDEX_BASE), 0, count);
            Fence<AscendC::HardEvent::V_MTE3>();
            const AscendC::DataCopyExtParams store{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPad(output[begin], dense, store);
            Fence<AscendC::HardEvent::MTE3_V>();
            Fence<AscendC::HardEvent::MTE3_MTE2>();
        }
    }
};

// 仅 AIV 搬运，所有转换完成后由调用方统一执行一次跨核同步，再进入 Prepare。
__aicore__ inline void MaterializeFullInputs(const __gm__ FlashGdnFwdTilingData &t, GM_ADDR user,
                                           GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta)
{
    if ASCEND_IS_AIV {
        const uint64_t worker = AscendC::GetBlockIdx();
        const uint64_t workers = static_cast<uint64_t>(AscendC::GetBlockNum()) * AscendC::GetSubBlockNum();
        FullLayoutTransfer transfer;
        if (t.tokenMajorMask & 1) transfer.Matrix(q, user + t.qOffset, t.batch, t.keyHeads, t.tokens, worker, workers);
        if (t.tokenMajorMask & 2) transfer.Matrix(k, user + t.kOffset, t.batch, t.keyHeads, t.tokens, worker, workers);
        if (t.tokenMajorMask & 4) transfer.Matrix(v, user + t.vOffset, t.batch, t.valueHeads, t.tokens, worker, workers);
        if (t.tokenMajorMask & 8) transfer.Scalar(g, user + t.rawGOffset, t.batch, t.valueHeads, t.tokens, worker, workers);
        if (t.tokenMajorMask & 16) transfer.Scalar(beta, user + t.betaOffset, t.batch, t.valueHeads, t.tokens, worker, workers);
    }
}

} // namespace FlashGdn
#endif
