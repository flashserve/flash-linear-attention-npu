// SPDX-License-Identifier: BSD-3-Clause
#ifndef FLA_NPU_VDN_FORWARD_INIT_H
#define FLA_NPU_VDN_FORWARD_INIT_H

#include "kernel_operator.h"

#if defined(__DAV_VEC__)
namespace VdnVector {
using namespace AscendC;

// TransDataTo5HD reads 16 source rows and writes two 32-byte blocks per
// output row for FP32. Eight repeats cover all columns of a 64x64 quadrant.
__aicore__ inline void TransposeQuadrant(const LocalTensor<float> &dst, const LocalTensor<float> &src)
{
    constexpr uint32_t side = 64, rows = 16, block = 32 / sizeof(float);
    uint64_t srcList[rows], dstList[rows];
    const uint64_t srcBase = reinterpret_cast<uint64_t>(src.GetPhyAddr());
    const uint64_t dstBase = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
    TransDataTo5HDParams params{false, false, side / block, side, 1};
    for (uint32_t row = 0; row < side; row += rows) {
        for (uint32_t i = 0; i < rows; ++i) {
            srcList[i] = srcBase + (row + i) * side * sizeof(float);
            dstList[i] = dstBase + (row + (i / 2) * side + (i % 2) * block) * sizeof(float);
        }
        TransDataTo5HD<float>(dstList, srcList, params);
    }
}

// Each group of four AIVs owns a 128x128 matrix. Both supported launch
// configurations have a whole number of groups, so a worker always processes
// the same quadrant. Text uses a separate scaled identity as its initial iterate.
__aicore__ inline void Init(GM_ADDR gram, GM_ADDR system, GM_ADDR first, GM_ADDR eye, int matrices, float twiceScale,
                            float negativeScaleSquared)
{
    constexpr int dim = 128, side = dim / 2, elements = side * side;
    const int worker = GetBlockIdx();
    const int groups = GetBlockNum() * GetSubBlockNum() / 4;
    if (worker / 4 >= matrices)
        return;
    const int row = (worker / 2 % 2) * side;
    const int col = (worker % 2) * side;
    const int tile = row * dim + col, mirror = col * dim + row;
    const DataCopyParams load{side, side / 8, (dim - side) / 8, 0};
    const DataCopyParams store{side, side / 8, 0, (dim - side) / 8};
    GlobalTensor<float> input, output, initial, identity;
    input.SetGlobalBuffer((__gm__ float *)gram);
    output.SetGlobalBuffer((__gm__ float *)system);
    identity.SetGlobalBuffer((__gm__ float *)eye);
    if (first != nullptr)
        initial.SetGlobalBuffer((__gm__ float *)first);

    // UB: identity, scaled identity, shared transpose scratch and two pairs
    // of input/output tiles. A bank is reusable once both stores complete.
    LocalTensor<float> ub(TPosition::VECCALC, 0, 7 * elements);
    auto unit = ub, scaledUnit = ub[elements], transposed = ub[2 * elements];
    if (row == col) {
        DataCopy(unit, identity[tile], load);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    } else {
        Duplicate(unit, 0.f, elements);
        PipeBarrier<PIPE_V>();
    }
    if (first != nullptr)
        Muls(scaledUnit, unit, twiceScale, elements);

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    int bank = 0;
    for (int j = worker / 4; j < matrices; j += groups) {
        const int64_t base = int64_t(j) * dim * dim;
        auto m = ub[(3 + 2 * bank) * elements];
        auto x = ub[(4 + 2 * bank) * elements];
        WaitFlag<HardEvent::MTE3_MTE2>(bank);
        DataCopy(m, input[base + tile], load);
        if (row != col)
            DataCopy(x, input[base + mirror], load);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // M = (G + G^T) / 2 + I. Keep the two products for X1 separate
        // so each receives its own FP32 rounding before the addition.
        TransposeQuadrant(transposed, row == col ? m : x);
        PipeBarrier<PIPE_V>();
        Add(m, m, transposed, elements);
        PipeBarrier<PIPE_V>();
        Muls(m, m, 0.5f, elements);
        PipeBarrier<PIPE_V>();
        Add(m, m, unit, elements);
        PipeBarrier<PIPE_V>();
        if (first != nullptr) {
            Muls(x, m, negativeScaleSquared, elements);
            PipeBarrier<PIPE_V>();
            Add(x, scaledUnit, x, elements);
        }
        // Preserve the system matrix's signed-zero convention.
        Muls(m, m, -1.f, elements);
        PipeBarrier<PIPE_V>();
        Adds(m, m, 0.f, elements);
        PipeBarrier<PIPE_V>();
        Muls(m, m, -1.f, elements);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(output[base + tile], m, store);
        if (first != nullptr)
            DataCopy(initial[base + tile], x, store);
        SetFlag<HardEvent::MTE3_MTE2>(bank);
        bank ^= 1;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}
} // namespace VdnVector
#endif

#endif // FLA_NPU_VDN_FORWARD_INIT_H
