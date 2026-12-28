// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_FLASHGDN_FEATURES_SOLVE_H
#define FLA_FLASHGDN_FEATURES_SOLVE_H

#include "flashgdn_features.h"

#if defined(__DAV_C220_VEC__)
namespace FlashGdn::Features::Solve {
using namespace AscendC;

// 导出阶段：每个 AIV 独占一个公开 chunk 的一个 value head，不依赖 Stream32 的内部解。
// 预处理 -> MTE2 -> V (严格下三角点积、门控、前代) -> MTE3 -> 公开 A。
// UB 单槽（字节半开区间），每个箭头表示旧值最后一次读取后的复用：
// [0,65536) K FP32 -> A BF16；[65536,131072) -L -> A FP32；
// [131072,163840) K BF16 -> 点积的 64 列 FP32 部分和；
// [163840,172032) G、beta 补齐列 -> 逐行广播 -> 主元列广播；
// [172032,173056) G、beta 紧凑列 -> 主元列；[173056,174592) 只读行索引、门控差、主元偏移。
// 同步：V_MTE2 / MTE2_V 保护输入，V_MTE3 / MTE3_V 保护输出；方向各用 ID0，
// 每次立即成对收发，无跨任务信用。跨阶段的全核同步由外层统一执行。
constexpr uint32_t kRows = 128;
constexpr uint32_t kDim = 128;
constexpr uint32_t kLanes = 64;
constexpr uint32_t kBlock = 8; // 每个 32B block 的 FP32 元素数
constexpr uint32_t kK = 0;
constexpr uint32_t kMatrix = kK + kRows * kDim * sizeof(float);
constexpr uint32_t kProduct = kMatrix + kRows * kRows * sizeof(float);
constexpr uint32_t kGPad = kProduct + kRows * kLanes * sizeof(float);
constexpr uint32_t kBetaPad = kGPad + kRows * kBlock * sizeof(float);
constexpr uint32_t kG = kBetaPad + kRows * kBlock * sizeof(float);
constexpr uint32_t kBeta = kG + kRows * sizeof(float);
constexpr uint32_t kIndex = kBeta + kRows * sizeof(float);
constexpr uint32_t kDecay = kIndex + kRows * sizeof(int32_t);
constexpr uint32_t kPivot = kDecay + kRows * sizeof(float);
static_assert(kDim == kHeadDim && kDim == 2 * kLanes && kRows == 2 * kLanes);
static_assert(kProduct + kRows * kDim * sizeof(bfloat16_t) <= kGPad);
static_assert(kK + kRows * kRows * sizeof(bfloat16_t) <= kMatrix);
static_assert(kPivot + kRows * sizeof(int32_t) <= 192 * 1024);

template <typename T>
__aicore__ inline LocalTensor<T> Ub(uint32_t offset, uint32_t count)
{
    return LocalTensor<T>(TPosition::VECCALC, offset, count);
}

// DAV220 的 CreateVecIndex 用标量 SetValue 初始化首个 32B。不能在每个 tile
// 重写仍可能被上一轮向量指令访问的偏移。一次生成，只读复用，主元另占一槽。
__aicore__ inline void InitRowIndex()
{
    auto index = Ub<int32_t>(kIndex, kRows);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    CreateVecIndex(index, int32_t{0}, kRows);
    PipeBarrier<PIPE_V>();
    Muls(index, index, int32_t{32}, kRows);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void BuildLowerVf(LocalTensor<float> matrix, uint32_t bt, uint32_t valid)
{
    auto key = Ub<float>(kK, kRows * kDim);
    auto index = Ub<int32_t>(kIndex, kRows);
    auto gPad = Ub<float>(kGPad, kRows * kBlock);
    auto betaPad = Ub<float>(kBetaPad, kRows * kBlock);
    auto g = Ub<float>(kG, kRows);
    auto beta = Ub<float>(kBeta, kRows);
    auto decay = Ub<float>(kDecay, kRows);
    auto product = Ub<float>(kProduct, kRows * kLanes);
    Cast(key, Ub<bfloat16_t>(kProduct, kRows * kDim), RoundMode::CAST_NONE, valid * kDim);
    Duplicate(matrix, 0.0f, valid * bt);
    Duplicate(g, 0.0f, kRows);
    Duplicate(beta, 0.0f, kRows);
    PipeBarrier<PIPE_V>();
    Gather(g, gPad, index.ReinterpretCast<uint32_t>(), 0, valid);
    Gather(beta, betaPad, index.ReinterpretCast<uint32_t>(), 0, valid);
    PipeBarrier<PIPE_V>();
    Muls(beta, beta, -1.0f, valid);
    // 后续 Gather 按矩阵行距读取主元列，而非补齐后的门控列。
    Muls(Ub<int32_t>(kPivot, kRows), index, static_cast<int32_t>(bt / kBlock), kRows);
    PipeBarrier<PIPE_V>();
    Brcb(gPad, g, kRows / kBlock, {1, 8});
    Brcb(betaPad, beta, kRows / kBlock, {1, 8});
    PipeBarrier<PIPE_V>();

    // 第 i 行只归约 i 个点积。先把 K 的两个 64 列半片逐元素累加，避免另存整行乘积。
    // Exp 和最终写入只覆盖 j<i；不对无效的上三角指数求值，尾列保持初始化的零。
    for (uint32_t i = 1; i < valid; ++i) {
        auto row = matrix[i * bt];
        auto ki = key[i * kDim];
        const uint8_t repeats = static_cast<uint8_t>(i);
        Mul(product, key, ki, kLanes, repeats, {1, 1, 1, 8, 16, 0});
        Sub(decay, gPad[i * kBlock], g, kLanes, 2, {1, 0, 1, 8, 0, 8});
        PipeBarrier<PIPE_V>();
        MulAddDst(product, key[kLanes], ki[kLanes], kLanes, repeats, {1, 1, 1, 8, 16, 0});
        Exp(decay, decay, i);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(row, product, kLanes, repeats, 1, 1, 8);
        Mul(decay, decay, betaPad[i * kBlock], kLanes, 2, {1, 1, 0, 8, 8, 0});
        PipeBarrier<PIPE_V>();
        Mul(row, row, decay, i);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void ForwardSolveVf(LocalTensor<float> matrix, uint32_t bt, uint32_t valid)
{
    auto column = Ub<float>(kG, kRows);
    auto coeff = Ub<float>(kGPad, kRows * kBlock);
    auto offsets = Ub<int32_t>(kPivot, kRows);
    const uint8_t stride = static_cast<uint8_t>(bt / kBlock);
    // X 初值为 -L。到达主元 p 时 X[p,:p] 已求解，X[p+1:,p] 仍是 -L 的原值；
    // 每次只更新 p 左侧的列，故无需另存 L，也无需在递推中读写单位对角。
    for (uint32_t p = 1; p + 1 < valid; ++p) {
        const uint8_t rows = static_cast<uint8_t>(valid - p - 1);
        auto lower = matrix[(p + 1) * bt];
        // 活跃行数单调递减；字节偏移每轮前进一列，Gather 基址始终按行对齐。
        Adds(offsets, offsets, int32_t{4}, rows);
        PipeBarrier<PIPE_V>();
        Gather(column, lower, offsets.ReinterpretCast<uint32_t>(), 0, rows);
        PipeBarrier<PIPE_V>();
        Brcb(coeff, column, (rows + kBlock - 1) / kBlock, {1, 8});
        PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < p; j += kLanes) {
            const uint64_t width = p - j < kLanes ? p - j : kLanes;
            MulAddDst(lower[j], matrix[p * bt + j], coeff, width, rows, {1, 1, 0, stride, 0, 1});
        }
        PipeBarrier<PIPE_V>();
    }
    for (uint32_t i = 0; i < valid; ++i) {
        uint64_t diag[2] = {uint64_t{1} << (i % kLanes), 0};
        Duplicate(matrix[i * bt + (i / kLanes) * kLanes], 1.0f, diag, 1, 1, stride);
    }
    PipeBarrier<PIPE_V>();
    ResetMask();
}

struct Tile {
    uint64_t batch, token, head;
    uint32_t valid;
};

template <typename T>
__aicore__ inline GlobalTensor<T> Gm(GM_ADDR ptr)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ptr));
    return tensor;
}

template <HardEvent Event>
__aicore__ inline void Fence()
{
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

template <typename T, uint32_t Width>
__aicore__ inline void LoadRows(uint32_t ubOffset, GlobalTensor<T> src, uint64_t stride, uint32_t valid)
{
    constexpr uint32_t rowBytes = Width * sizeof(T);
    constexpr uint32_t pitch = rowBytes < 32 ? 32 / sizeof(T) : Width;
    auto dst = Ub<T>(ubOffset, kRows * pitch);
    const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    if (stride - Width <= UINT32_MAX / sizeof(T)) {
        const DataCopyExtParams copy{static_cast<uint16_t>(valid), rowBytes,
                                     static_cast<uint32_t>((stride - Width) * sizeof(T)), 0, 0};
        DataCopyPad(dst, src, copy, pad);
    } else {
        const DataCopyExtParams copy{1, rowBytes, 0, 0, 0};
        for (uint32_t i = 0; i < valid; ++i) {
            DataCopyPad(dst[i * pitch], src[i * stride], copy, pad);
        }
    }
}

// 输入：K 和 beta 独立按原始物理布局读取；预处理结果一律为 token-major。
// 输出：A[B,Hv,T,BT]，只写有效行，每行完整写 BT 列。
// 复用：K 的 BF16 输入区转为点积暂存；求解后 K 的 FP32 区转为 BF16 输出。
// 同步：所有 MTE 操作都在本任务闭环，下一任务不依赖其他 AIV 的进度。
__aicore__ inline void ProcessTile(const __gm__ FlashGdnFwdTilingData &t, const Buffers &x, const Tile &tile)
{
    const uint32_t bt = static_cast<uint32_t>(t.chunkSize);
    const uint64_t hk = t.keyHeads;
    const uint64_t hv = t.valueHeads;
    const uint64_t keyHead = tile.head / (hv / hk);
    const uint64_t token = tile.batch * t.tokens + tile.token;
    const uint64_t bth = token * hv + tile.head;
    const uint64_t bht = (tile.batch * hv + tile.head) * t.tokens + tile.token;
    const bool norm = (t.features & kNorm) != 0;
    const bool sigmoid = (t.features & kSigmoid) != 0;
    const bool kTokenMajor = norm || (t.tokenMajorMask & 2) != 0;
    const bool betaTokenMajor = sigmoid || (t.tokenMajorMask & 16) != 0;
    const uint64_t kRow = kTokenMajor ? token * hk + keyHead : (tile.batch * hk + keyHead) * t.tokens + tile.token;
    auto key = Gm<bfloat16_t>(norm ? x.kHat : x.k);
    auto beta = Gm<float>(sigmoid ? x.betaEff : x.beta);
    Fence<HardEvent::V_MTE2>();
    LoadRows<bfloat16_t, kDim>(kProduct, key[kRow * kDim], (kTokenMajor ? hk : 1) * kDim, tile.valid);
    LoadRows<float, 1>(kGPad, Gm<float>(x.gCumsum)[bth], hv, tile.valid);
    LoadRows<float, 1>(kBetaPad, beta[betaTokenMajor ? bth : bht], betaTokenMajor ? hv : 1, tile.valid);
    Fence<HardEvent::MTE2_V>();
    auto matrix = Ub<float>(kMatrix, kRows * kRows);
    BuildLowerVf(matrix, bt, tile.valid);
    ForwardSolveVf(matrix, bt, tile.valid);
    auto out = Ub<bfloat16_t>(kK, kRows * kRows);
    Cast(out, matrix, RoundMode::CAST_RINT, tile.valid * bt);
    Fence<HardEvent::V_MTE3>();
    DataCopy(Gm<bfloat16_t>(x.a)[bht * bt], out, tile.valid * bt);
    Fence<HardEvent::MTE3_V>();
}
} // namespace FlashGdn::Features::Solve

namespace FlashGdn::Features {
__aicore__ inline void ExportA(const __gm__ FlashGdnFwdTilingData &t, const Buffers &x)
{
    const uint64_t group = t.chunkSize / kChunkSize;
    const uint64_t nt = t.prepareTiling.nt;
    const uint64_t chunks = t.isVarlen ? nt : (nt + group - 1) / group;
    const uint64_t tasks = (t.features & kKeep) ? t.batch * chunks * t.valueHeads : 0;
    if (AscendC::GetBlockIdx() < tasks) Solve::InitRowIndex();
    for (uint64_t job = AscendC::GetBlockIdx(); job < tasks; job += 2 * t.cubeCores) {
        const uint64_t chunk = job / t.valueHeads;
        Solve::Tile tile{chunk / chunks, (chunk % chunks) * t.chunkSize, job % t.valueHeads, 0};
        uint64_t end = t.tokens;
        if (t.isVarlen) {
            // 内部索引按 32 行分块，公开块的首行必须相对各自序列对齐；空序列没有索引项。
            auto indices = Solve::Gm<int64_t>(x.indices);
            const uint64_t local = indices.GetValue(2 * chunk + 1);
            if (local % group != 0) {
                continue;
            }
            const uint64_t seq = indices.GetValue(2 * chunk);
            auto cu = Solve::Gm<int64_t>(x.cu);
            tile.token = cu.GetValue(seq) + local * kChunkSize;
            end = cu.GetValue(seq + 1);
        }
        const uint64_t left = end - tile.token;
        tile.valid = static_cast<uint32_t>(left < t.chunkSize ? left : t.chunkSize);
        Solve::ProcessTile(t, x, tile);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
} // namespace FlashGdn::Features
#endif
#endif
