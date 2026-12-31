#pragma once
#include "kernel_operator.h"
#include "../glm_kda_pd_verify_tiling_data.h"
#include "window_layout.h"

namespace glm_pd {
using namespace AscendC;

// A task owns one (request, head). Q, K and V have disjoint history channels.
class PdConvolution {
public:
    __aicore__ inline void Init(TPipe &pipe, GM_ADDR taps, GM_ADDR history, GM_ADDR counts,
                                const GlmKdaPdVerifyTiling &config)
    {
        d = config;
        weights.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(taps));
        cache.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(history));
        accepted.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(counts));
        pipe.InitBuffer(memory, (9 + 4 + 6 + 6) * Width * sizeof(float) + (9 + 4) * Width * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process(LocalTensor<bfloat16_t> output, GlobalTensor<bfloat16_t> input, uint32_t request,
                                   uint32_t page, uint32_t head, uint32_t field, uint32_t first, uint16_t length)
    {
        constexpr uint32_t channels = 3 * 64 * Width;
        const uint32_t channel = (field * 64 + head) * Width;
        const int32_t count = accepted.GetValue(request);
        const uint32_t start = count <= 1 ? 0 : (count >= 6 ? 5 : count - 1);
        const uint64_t hp = uint64_t(page) * d.historyPageStride + channel;
        auto rows = memory.Get<float>(), taps = rows[9 * Width], sum = taps[4 * Width], activated = sum[6 * Width];
        auto packed = activated[6 * Width].template ReinterpretCast<bfloat16_t>();
        auto packedTaps = packed[9 * Width];
        const BinaryRepeatParams byTap(1, 1, 1, 16, 16, 0);
        const DataCopyParams fromInput{length, Width / 16, (channels - Width) / 16, 0};
        const DataCopyParams fromTaps{4, Width / 16, (channels - Width) / 16, 0};
        { // CopyIn: snapshot the old three history rows before rotating the page.
            for (uint32_t i = 0; i < 3; ++i) {
                DataCopy(packed[i * Width], cache[hp + uint64_t(start + i) * d.historyRowStride], Width);
            }
            DataCopy(packed[3 * Width], input[uint64_t(first) * channels + channel], fromInput);
            DataCopy(packedTaps, weights[channel], fromTaps);
            PipeBarrier<PIPE_ALL>();
        }
        { // Compute: four BF16 taps accumulate in FP32; SiLU rounds back to BF16.
            Cast(rows, packed, RoundMode::CAST_NONE, (3 + length) * Width);
            Cast(taps, packedTaps, RoundMode::CAST_NONE, 4 * Width);
            for (uint32_t half = 0; half < Width; half += 64) {
                Mul(sum[half], rows[half], taps[half], 64, length, byTap);
                for (uint32_t i = 1; i < 4; ++i) {
                    MulAddDst(sum[half], rows[i * Width + half], taps[i * Width + half], 64, length, byTap);
                }
            }
            Silu(activated, sum, length * Width);
            Cast(output, activated, RoundMode::CAST_RINT, length * Width);
            PipeBarrier<PIPE_ALL>();
        }
        { // CopyOut: two retained history rows, then all raw inputs in this window.
            for (uint32_t i = 0; i < 2u + length; ++i) {
                DataCopy(cache[hp + uint64_t(i) * d.historyRowStride], packed[(i + 1) * Width], Width);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    GlmKdaPdVerifyTiling d;
    TBuf<TPosition::VECCALC> memory;
    GlobalTensor<bfloat16_t> weights, cache;
    GlobalTensor<int32_t> accepted;
};
} // namespace glm_pd
