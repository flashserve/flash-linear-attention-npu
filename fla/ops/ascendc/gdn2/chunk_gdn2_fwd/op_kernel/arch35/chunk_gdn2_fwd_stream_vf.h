// SPDX-License-Identifier: BSD-3-Clause
#pragma once

namespace Gdn2Forward::recurrent {
// One register spans all V columns in a stripe. Fuse decay and erase, then
// consume the residual directly while updating state and projecting q.
__simd_vf__ inline void RecurrentPanel(FP state, FP base, FP output, uint32_t rows, uint32_t tile, float scale,
                                       uint32_t count)
{
    using namespace AscendC::MicroAPI;
    uint32_t lanes = tile;
    MaskReg m = UpdateMask<float>(lanes);
    for (uint16_t t = 0; t < count; ++t) {
        FP inputs = base + t * rows;
        RegTensor<float> a0, a1, a2, a3, residual;
        Duplicate(a0, 0.f, m);
        Duplicate(a1, 0.f, m);
        Duplicate(a2, 0.f, m);
        Duplicate(a3, 0.f, m);
        for (uint16_t i = 0; i < rows / 4; ++i) {
#pragma unroll
            for (uint16_t j = 0; j < 4; ++j) {
                uint32_t r = 4 * i + j;
                RegTensor<float> row, decay, erase;
                LoadAlign(row, state + r * tile);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(decay, inputs + 3 * 4096 + r);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(erase, inputs + 2 * 4096 + r);
                Mul(row, row, decay, m);
                StoreAlign(state + r * tile, row, m);
                if (j == 0)
                    MulAddDst(a0, row, erase, m);
                else if (j == 1)
                    MulAddDst(a1, row, erase, m);
                else if (j == 2)
                    MulAddDst(a2, row, erase, m);
                else
                    MulAddDst(a3, row, erase, m);
            }
        }
        LoadAlign(residual, base + 5 * 4096 + t * tile);
        Add(a0, a0, a2, m);
        Add(a1, a1, a3, m);
        Add(a0, a0, a1, m);
        Sub(residual, residual, a0, m);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        Duplicate(a0, 0.f, m);
        Duplicate(a1, 0.f, m);
        Duplicate(a2, 0.f, m);
        Duplicate(a3, 0.f, m);
        for (uint16_t i = 0; i < rows / 4; ++i) {
#pragma unroll
            for (uint16_t j = 0; j < 4; ++j) {
                uint32_t r = 4 * i + j;
                RegTensor<float> row, key, query;
                LoadAlign(row, state + r * tile);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(key, inputs + 4096 + r);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(query, inputs + r);
                MulAddDst(row, key, residual, m);
                StoreAlign(state + r * tile, row, m);
                if (j == 0)
                    MulAddDst(a0, row, query, m);
                else if (j == 1)
                    MulAddDst(a1, row, query, m);
                else if (j == 2)
                    MulAddDst(a2, row, query, m);
                else
                    MulAddDst(a3, row, query, m);
            }
        }
        Add(a0, a0, a2, m);
        Add(a1, a1, a3, m);
        Add(a0, a0, a1, m);
        Muls(a0, a0, scale, m);
        StoreAlign(output + t * tile, a0, m);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
}

// FP32 activation runs once per panel. Each plane has room for 16 rows
// of 256 elements, independent of the input storage type.
__simd_vf__ inline void ActivatePanel(FP base, FP bias, FP scratch, uint32_t rows, uint32_t tile, uint32_t count,
                                      uint32_t flags, float alpha, float lower)
{
    using namespace AscendC::MicroAPI;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> one, zero, epsilon;
    Duplicate(one, 1.f, all);
    Duplicate(zero, 0.f, all);
    Duplicate(epsilon, 1.e-6f, all);
    for (uint16_t t = 0; t < count; ++t) {
        FP row = base + t * rows;
        RegTensor<float> qnorm, knorm;
        if (flags & Normalize) {
            RegTensor<float> qsum, ksum;
            Duplicate(qsum, 0.f, all);
            Duplicate(ksum, 0.f, all);
            for (uint16_t j = 0; j < (rows + 63) / 64; ++j) {
                uint32_t n = rows - j * 64;
                MaskReg active = UpdateMask<float>(n);
                RegTensor<float> q, k, q2, k2;
                LoadAlign(q, row + j * 64);
                LoadAlign(k, row + 4096 + j * 64);
                Mul(q, q, q, active);
                Mul(k, k, k, active);
                ReduceSum(q2, q, active);
                ReduceSum(k2, k, active);
                Add(qsum, qsum, q2, all);
                Add(ksum, ksum, k2, all);
            }
            Add(qsum, qsum, epsilon, all);
            Add(ksum, ksum, epsilon, all);
            Sqrt(qsum, qsum, all);
            Sqrt(ksum, ksum, all);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scratch, qsum, all);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scratch + 8, ksum, all);
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            LoadAlign<float, LoadDist::DIST_BRC_B32>(qnorm, scratch);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(knorm, scratch + 8);
        }
        for (uint16_t j = 0; j < (rows + 63) / 64; ++j) {
            uint32_t n = rows - j * 64;
            MaskReg m = UpdateMask<float>(n);
            FP x = row + j * 64;
            RegTensor<float> q, k, b, g, shift;
            LoadAlign(k, x + 4096);
            LoadAlign(b, x + 8192);
            LoadAlign(g, x + 12288);
            if (flags & Normalize) {
                LoadAlign(q, x);
                Div(q, q, qnorm, m);
                Div(k, k, knorm, m);
                StoreAlign(x, q, m);
                StoreAlign(x + 4096, k, m);
            }
            if (flags & BWSigmoid) {
                Sub(b, zero, b, m);
                Exp(b, b, m);
                Add(b, b, one, m);
                Div(b, one, b, m);
                if (flags & NegativeEigenvalue)
                    Add(b, b, b, m);
            }
            if (flags & RawGate) {
                if (flags & HasDtBias) {
                    LoadAlign(shift, bias + j * 64);
                    Add(g, g, shift, m);
                }
                if (flags & BoundedGate) {
                    Muls(g, g, -alpha, m);
                    Exp(g, g, m);
                    Add(g, g, one, m);
                    Div(g, one, g, m);
                    Muls(g, g, lower, m);
                } else {
                    // Compute log(softplus(x)) + A_log before exponentiating
                    // so a large A_log can cancel a strongly negative x.
                    RegTensor<float> floor, shiftLog, y, tail, sum, delta;
                    Duplicate(floor, -16.f, m);
                    Duplicate(shiftLog, alpha, m);
                    Max(y, g, floor, m);
                    Sub(tail, g, y, m);
                    Add(tail, tail, shiftLog, m);
                    Max(g, y, zero, m);
                    Abs(y, y, m);
                    Sub(y, zero, y, m);
                    Exp(y, y, m);
                    Add(sum, one, y, m);
                    Sub(delta, sum, one, m);
                    Sub(delta, y, delta, m);
                    Div(delta, delta, sum, m);
                    Ln(sum, sum, m);
                    Add(g, g, sum, m);
                    Add(g, g, delta, m);
                    Ln(g, g, m);
                    Add(g, g, tail, m);
                    Exp(g, g, m);
                    Sub(g, zero, g, m);
                }
            }
            Exp(g, g, m);
            Mul(b, b, k, m);
            StoreAlign(x + 8192, b, m);
            StoreAlign(x + 12288, g, m);
        }
        uint32_t lanes = tile;
        MaskReg mv = UpdateMask<float>(lanes);
        RegTensor<float> v, w;
        LoadAlign(v, base + 16384 + t * tile);
        LoadAlign(w, base + 20480 + t * tile);
        if (flags & BWSigmoid) {
            Sub(w, zero, w, mv);
            Exp(w, w, mv);
            Add(w, w, one, mv);
            Div(w, one, w, mv);
        }
        Mul(w, w, v, mv);
        StoreAlign(base + 20480 + t * tile, w, mv);
    }
}
} // namespace Gdn2Forward::recurrent
