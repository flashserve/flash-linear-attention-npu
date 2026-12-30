#pragma once
#include "kernel_operator.h"

namespace KdaBackward {
// One FP32 dA (padded to 16) and 128 FP32 dBias values per AIV.
constexpr uint32_t GateWidth = 144;
// One task owns one sequence/head. Only its last partial chunk uses scratch.
enum Tile : uint32_t {
    Q = 0,
    K = 8192,
    V = 16384,
    QG = 24576,
    KG = 32768,
    VN = 40960,
    DO = 49152,
    G = 57344,
    RAW = 73728,
    AQK = 90112,
    AKK = 92160,
    BETA = 94208,
    QR = 94336,
    KR = 94464,
    TileBytes = 94720
};

struct Sequence {
    uint64_t head, token, gate, state, length;
    GM_ADDR tail = nullptr;

    __aicore__ inline void Init(uint64_t task, uint64_t heads, uint64_t stride, GM_ADDR ranges, GM_ADDR workspace)
    {
        const uint64_t seq = task / heads;
        head = task % heads;
        uint64_t start = 0;
        length = stride;
        uint64_t first = seq * ((stride + 31) / 32);
        uint64_t batch = seq;
        if (ranges != nullptr) {
            const auto *entry = reinterpret_cast<__gm__ int64_t *>(ranges) + seq * 3;
            start = entry[0];
            length = entry[1];
            first = entry[2];
            batch = 0;
        }
        token = (batch * heads + head) * stride + start;
        gate = (batch * stride + start) * heads + head;
        state = first * heads + head;
        if (length % 32 != 0) {
            tail = workspace + task * TileBytes;
        }
    }

    __aicore__ inline bool Partial(int64_t c) const
    {
        return tail != nullptr && c == length / 32;
    }

    template <class T>
    __aicore__ inline __gm__ T *Read(uint64_t base, int64_t c, uint64_t offset, Tile tile) const
    {
        return Partial(c) ? reinterpret_cast<__gm__ T *>(tail + tile) : reinterpret_cast<__gm__ T *>(base) + offset;
    }

    template <class T>
    __aicore__ inline void Pad(uint64_t base, Tile field, uint32_t width, uint32_t stride = 1)
    {
        const uint32_t n = length % 32;
        const uint64_t row = (field == DO || field == RAW) ? gate : token;
        AscendC::GlobalTensor<T> src, dst;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(base) + (row + (length - n) * stride) * width);
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(tail + field));
        AscendC::LocalTensor<float> scratch(AscendC::TPosition::VECCALC, 0, 4096);
        auto buf = scratch.ReinterpretCast<T>();
        AscendC::Duplicate(scratch, 0.0f, 4096);
        AscendC::PipeBarrier<PIPE_ALL>();
        // The scan uses the last valid prefix even when the chunk ends before row 31.
        if (width == 1) {
            AscendC::DataCopyPad(buf, src, AscendC::DataCopyExtParams{1, n * uint32_t(sizeof(T)), 0, 0, 0},
                                 AscendC::DataCopyPadExtParams<T>{true, 0, 0, 0});
        } else {
            const uint32_t rowBytes = width * sizeof(T);
            AscendC::DataCopyPad(buf, src, AscendC::DataCopyExtParams{
                static_cast<uint16_t>(n), rowBytes, (stride - 1) * rowBytes, 0, 0},
                AscendC::DataCopyPadExtParams<T>{false, 0, 0, 0});
            if (field == G) {
                for (uint32_t i = n; i < 32; ++i) {
                    AscendC::DataCopy(buf[i * width], src[(n - 1) * width], width);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(dst, buf, 32 * width);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
};
} // namespace KdaBackward
