// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_NPU_VDN_FORWARD_CUBE_CONV_H
#define FLA_NPU_VDN_FORWARD_CUBE_CONV_H

#include "kernel_operator.h"

#if defined(__DAV_CUBE__)
namespace VdnCubeConv {
constexpr int Channels = 16;
constexpr int Taps = 25;
constexpr int Rows = 512;
constexpr int StepK = 32;
constexpr int PlaneBank = 256 * 1024 / sizeof(bfloat16_t);
constexpr int FilterBank = 16 * 1024 / sizeof(bfloat16_t);
constexpr int PatchBank = Rows * StepK;
constexpr int ResultBank = Rows * Channels;
static_assert(2 * PatchBank * sizeof(bfloat16_t) <= 64 * 1024);
static_assert(Taps * Channels * Channels <= FilterBank);

// A plane holds all spatial positions of a single 16-channel group.
// Load3D emits a pair of 5x5 taps per K step in the diagonal filter's
// order. Always issue a whole 16-row fractal, even for the last pixel.
__aicore__ inline void ConvolvePlane(__cbuf__ bfloat16_t *plane, __cb__ bfloat16_t *filter, __gm__ bfloat16_t *out,
                                     int tokens, int &nextPatch, int &nextResult)
{
    auto *patches = (__ca__ bfloat16_t *)get_imm(0);
    auto *results = (__cc__ float *)get_imm(0);
    for (int start = 0; start < tokens; start += Rows) {
        const int valid = tokens - start < Rows ? tokens - start : Rows;
        const int m = (valid + 15) & ~15;
        const int bank = nextResult;
        auto *acc = results + bank * ResultBank;
        wait_flag(PIPE_FIX, PIPE_M, bank);
        for (int k = 0; k < Taps * Channels; k += StepK) {
            const int n = Taps * Channels - k < StepK ? Taps * Channels - k : StepK;
            auto *patch = patches + nextPatch * PatchBank;
            wait_flag(PIPE_M, PIPE_MTE1, nextPatch);
            img2colv2_cbuf_to_ca((__ca__ half *)patch, (__cbuf__ half *)plane, n, m, k, start, 1, 1, 5, 5, 1, 1, 0, 0,
                                 0, 0, Channels);
            set_flag(PIPE_MTE1, PIPE_M, nextPatch);
            wait_flag(PIPE_MTE1, PIPE_M, nextPatch);
            mad(acc, patch, filter + k * Channels, m, n, Channels, 0, 0, 0, k == 0);
            if (m < 160)
                pipe_barrier(PIPE_M);
            set_flag(PIPE_M, PIPE_MTE1, nextPatch);
            nextPatch ^= 1;
        }
        set_flag(PIPE_M, PIPE_FIX, bank);
        wait_flag(PIPE_M, PIPE_FIX, bank);
        copy_matrix_cc_to_gm(out + start * Channels, acc, 0, Channels, valid, tokens, m, 0, F322BF16, 0, 0, 0);
        set_flag(PIPE_FIX, PIPE_M, bank);
        nextResult ^= 1;
    }
}

// Each channel partition strides through frames with the workers assigned to it.
// The last, partial group contributes only to the partitions it actually owns.
__aicore__ inline void Spatial(__gm__ bfloat16_t *input, __gm__ bfloat16_t *filter, __gm__ bfloat16_t *output,
                               int count, int heads, int height, int width)
{
    const int tokens = height * width;
    const int groups = heads * 8;
    const int id = AscendC::GetBlockIdx();
    const int cores = AscendC::GetBlockNum();
    const int partitions = cores < 4 ? cores : 4;
    const int lane = id % partitions;
    const int frameGroups = (cores + partitions - 1 - lane) / partitions;
    const int frameStart = id / partitions;
    if (frameStart >= count)
        return;
    auto *planes = (__cbuf__ bfloat16_t *)get_imm(0);
    auto *filters = (__cb__ bfloat16_t *)get_imm(0);
    // Two pixels on each side. Extra bottom padding covers unused rows
    // of the last M fractal, including a one-column feature map.
    set_padding(0);
    set_l1_3d_size(0);
    set_fmatrix(uint64_t(width) | (uint64_t(height) << 16) | (uint64_t(2) << 32) | (uint64_t(2) << 40) |
                (uint64_t(2) << 48) | (uint64_t(17) << 56));
    for (int i = 0; i < 2; ++i) {
        set_flag(PIPE_M, PIPE_MTE2, i);
        set_flag(PIPE_MTE1, PIPE_MTE2, i);
        set_flag(PIPE_M, PIPE_MTE1, i);
        set_flag(PIPE_FIX, PIPE_M, i);
    }
    int nextFilter = 0, nextPlane = 0, nextPatch = 0, nextResult = 0;
    for (int group = lane; group < groups; group += partitions) {
        auto *weights = filters + nextFilter * FilterBank;
        wait_flag(PIPE_M, PIPE_MTE2, nextFilter);
        load_gm_to_cb(weights, filter + group * Taps * Channels * Channels, 0, Taps, 1, 0, 0, inc);
        set_flag(PIPE_MTE2, PIPE_M, nextFilter);
        wait_flag(PIPE_MTE2, PIPE_M, nextFilter);
        for (int frame = frameStart; frame < count; frame += frameGroups) {
            const int64_t offset = (int64_t(frame) * groups + group) * tokens * Channels;
            auto *plane = planes + nextPlane * PlaneBank;
            wait_flag(PIPE_MTE1, PIPE_MTE2, nextPlane);
            copy_gm_to_cbuf(plane, input + offset, 0, 1, tokens, 0, 0, PAD_NONE);
            set_flag(PIPE_MTE2, PIPE_MTE1, nextPlane);
            wait_flag(PIPE_MTE2, PIPE_MTE1, nextPlane);
            ConvolvePlane(plane, weights, output + offset, tokens, nextPatch, nextResult);
            set_flag(PIPE_MTE1, PIPE_MTE2, nextPlane);
            nextPlane ^= 1;
        }
        set_flag(PIPE_M, PIPE_MTE2, nextFilter);
        nextFilter ^= 1;
    }
    for (int i = 0; i < 2; ++i) {
        wait_flag(PIPE_M, PIPE_MTE2, i);
        wait_flag(PIPE_MTE1, PIPE_MTE2, i);
        wait_flag(PIPE_M, PIPE_MTE1, i);
        wait_flag(PIPE_FIX, PIPE_M, i);
    }
    pipe_barrier(PIPE_ALL);
}
} // namespace VdnCubeConv
#endif

#endif // FLA_NPU_VDN_FORWARD_CUBE_CONV_H
