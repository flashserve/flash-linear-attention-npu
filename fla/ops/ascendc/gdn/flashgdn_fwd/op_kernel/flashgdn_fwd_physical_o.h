// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
// 在原生 O 的 GM 视图 trait 中支持 Q/K 各自独立的 BSND/TND 物理存储。
#ifndef FLA_FLASHGDN_FWD_PHYSICAL_O_H
#define FLA_FLASHGDN_FWD_PHYSICAL_O_H

// 由调用方先包含原生 gdn_fwd_o_kernel.hpp；本头不重复定义其资源或计算类型。
namespace FlashGdn {

template <bool QTokenMajor, bool KTokenMajor>
struct PhysicalOQkInputLayout : Catlass::Gemm::Kernel::GDNFwdOHeadMajorQkLayout {
    using Dense = Catlass::Gemm::Kernel::GDNFwdOHeadMajorQkLayout;
    static constexpr bool PRECOMPUTED_QK = true;
    static constexpr uint32_t ATTN_ROW_STRIDE = 32;

    // 以下偏移保留旧raw-QK兼容语义；本私有入口启用预掩码A，AV改按gOffset定位。
    // qkOffset 仍是 scheduler 的逻辑 head-major Q/K 元素地址，已含 packed CU 起点。
    // 先解成 (batch,key head,absolute token) 行，再进入 Prepare 的 FP32 32 列只读表。
    __aicore__ static inline int64_t AttnOffset(int64_t qkOffset, int64_t, uint32_t width)
    {
        return qkOffset / width * ATTN_ROW_STRIDE;
    }

    // 原 scheduler 的 offset 已包含 packed 序列的真实 CU 起点。
    // 解出物理 batch/key head/global token，再改为 BSND/TND 的同一元素位置。
    __aicore__ static inline int64_t TokenMajorOffset(int64_t offset, uint32_t heads,
                                                     uint32_t tokens, uint32_t width)
    {
        const uint64_t row = static_cast<uint64_t>(offset) / width;
        const uint64_t chain = row / tokens;
        const uint64_t token = row - chain * tokens;
        const uint64_t batch = chain / heads;
        const uint64_t head = chain - batch * heads;
        return static_cast<int64_t>(((batch * tokens + token) * heads + head) * width);
    }

    template <typename Element, typename Layout>
    __aicore__ static inline auto MakeQLayout(uint32_t batch, uint32_t heads, uint32_t tokens, uint32_t width)
    {
        if constexpr (QTokenMajor) {
            return tla::MakeLayoutFromTag(Layout(batch * heads * tokens, width, heads * width));
        } else {
            return Dense::template MakeQLayout<Element, Layout>(batch, heads, tokens, width);
        }
    }

    template <typename Element, typename Layout>
    __aicore__ static inline auto MakeKLayout(uint32_t batch, uint32_t heads, uint32_t tokens, uint32_t width)
    {
        if constexpr (KTokenMajor) {
            return tla::MakeLayoutFromTag(Layout(width, batch * heads * tokens, heads * width));
        } else {
            return Dense::template MakeKLayout<Element, Layout>(batch, heads, tokens, width);
        }
    }

    __aicore__ static inline int64_t QOffset(int64_t offset, uint32_t heads, uint32_t tokens, uint32_t width)
    {
        if constexpr (QTokenMajor) return TokenMajorOffset(offset, heads, tokens, width);
        else return offset;
    }

    __aicore__ static inline int64_t KOffset(int64_t offset, uint32_t heads, uint32_t tokens, uint32_t width)
    {
        if constexpr (KTokenMajor) return TokenMajorOffset(offset, heads, tokens, width);
        else return offset;
    }
};

template <bool QTokenMajor, bool KTokenMajor>
__aicore__ inline void RunPhysicalO(const __gm__ FlashGdnFwdTilingData &t, GM_ADDR user,
                                   GM_ADDR q, GM_ADDR k, GM_ADDR cu, GM_ADDR indices,
                                   GM_ADDR output, const GDN::ChunkFwdOTilingData &local,
                                   uint32_t firstChunk = 0, uint32_t chunkCount = 0,
                                   uint32_t firstCore = 0, GM_ADDR scratchOverride = nullptr)
{
    using InputLayout = PhysicalOQkInputLayout<QTokenMajor, KTokenMajor>;
    static_assert(kChunkSize == 32, "FlashGDN O uses the same BT32 chunk indices as H");
    // qkRawOffset此处约定为BF16 [B,Hv,T,32]，仅valid×valid有定义，尾块行距仍为32。
    Catlass::Gemm::Kernel::GDNFwdOKernel<bfloat16_t, float, float, true, InputLayout, true, 32, true, true> kernel;
    kernel.Init(q, k, user + t.vNewOffset, user + t.hOffset,
                user + t.gCumsumOffset, t.isVarlen ? cu : nullptr, t.isVarlen ? indices : nullptr, output,
                &local, scratchOverride != nullptr ? scratchOverride : user + t.scratchOffset,
                user + t.qkRawOffset, firstChunk, chunkCount, firstCore);
    kernel.BindPrecomputedQH(user + t.hOffset);
    kernel.Process();
}

} // namespace FlashGdn
#endif
