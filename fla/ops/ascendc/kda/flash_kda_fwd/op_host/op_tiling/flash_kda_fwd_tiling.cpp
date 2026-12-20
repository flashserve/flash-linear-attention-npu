/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include <cmath>
#include "platform/platform_ascendc.h"
#include "../flash_kda_fwd_validation.h"
#include "flash_kda_fwd_scheduler.h"
#include "../../op_kernel/flash_kda_fwd_tiling_key.h"

namespace optiling {
namespace {
using namespace FlashKdaFwdArch22;

const gert::Shape *InputShape(gert::TilingContext *ctx, Input index)
{
    const auto *shape = ctx->GetOptionalInputShape(index);
    return shape && shape->GetOriginShape().GetDimNum() ? &shape->GetOriginShape() : nullptr;
}

bool ReadStrides(gert::TilingContext *ctx, Input index, const Dimensions &d, uint64_t &batch, uint64_t &token,
                 uint64_t &head)
{
    const auto &shape = *InputShape(ctx, index);
    const auto *stride = ctx->GetInputStride(index);
    const size_t rank = shape.GetDimNum();
    const bool custom = stride && stride->GetDimNum() != 0;
    if (custom && (stride->GetDimNum() != rank || stride->GetStride(rank - 1) != 1)) {
        return false;
    }
    uint64_t steps[4] = {};
    uint64_t contiguous = 1;
    std::vector<std::pair<uint64_t, uint64_t>> axes;
    for (size_t i = rank; i-- > 0;) {
        if (custom && stride->GetStride(i) <= 0) {
            return false;
        }
        steps[i] = custom ? stride->GetStride(i) : contiguous;
        contiguous *= shape.GetDim(i);
        if (shape.GetDim(i) > 1) {
            axes.emplace_back(steps[i], shape.GetDim(i));
        }
    }
    std::sort(axes.begin(), axes.end());
    uint64_t span = 1;
    for (const auto &[step, count] : axes) {
        if (step < span || step > (INT64_MAX - span) / (count - 1)) {
            return false;
        }
        span += step * (count - 1);
    }
    batch = d.Packed() ? 0 : steps[0];
    token = steps[d.TokenAxis()];
    head = steps[d.HeadAxis()];
    return true;
}

ge::graphStatus ReadAttributes(const gert::RuntimeAttrs &attrs, FlashKdaFwdTiling &t, bool &bounded)
{
    auto scale = attrs.GetAttrPointer<float>(SCALE);
    auto epsilon = attrs.GetAttrPointer<float>(EPSILON);
    auto lower = attrs.GetAttrPointer<float>(LOWER_BOUND);
    auto norm = attrs.GetAttrPointer<bool>(NORMALIZE);
    auto gate = attrs.GetAttrPointer<bool>(USE_GATE);
    auto sigmoid = attrs.GetAttrPointer<bool>(SIGMOID);
    auto negative = attrs.GetAttrPointer<bool>(NEGATIVE);
    auto hasBound = attrs.GetAttrPointer<bool>(BOUNDED);
    auto first = attrs.GetAttrPointer<bool>(V_FIRST);
    if (!scale || !epsilon || !lower || !norm || !gate || !sigmoid || !negative || !hasBound || !first) {
        return Invalid("attrs", "Missing required FlashKdaFwd attributes");
    }
    if (!std::isfinite(*scale) || !std::isfinite(*epsilon) || *epsilon <= 0) {
        return Invalid("scale/epsilon", "Expected finite scale and positive finite epsilon");
    }
    if (*hasBound && (!*gate || !std::isfinite(*lower) || *lower < -5 || *lower >= 0)) {
        return Invalid("lower_bound", "Bounded gate requires use_gate_in_kernel and a bound in [-5, 0)");
    }
    t.scale = *scale;
    t.epsilon = *epsilon;
    t.lowerBound = *lower;
    t.useQkL2norm = *norm;
    t.useGate = *gate;
    t.useBetaSigmoid = *sigmoid;
    t.allowNegEigval = *negative;
    t.stateVFirst = *first;
    bounded = *hasBound;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckInputs(gert::TilingContext *ctx, const Dimensions &d, FlashKdaFwdTiling &t)
{
    auto type = [ctx](Input i) {
        const auto *desc = ctx->GetOptionalInputDesc(i);
        return desc ? desc->GetDataType() : ge::DT_UNDEFINED;
    };
    const auto *q = InputShape(ctx, Q);
    const auto *k = InputShape(ctx, K);
    if (!k || !(*k == *q) || type(Q) != ge::DT_BF16 || type(K) != ge::DT_BF16 || type(V) != ge::DT_BF16) {
        return Invalid("q/k/v", "Expected BF16 tensors with identical Q and K shapes");
    }
    if (!ReadStrides(ctx, Q, d, t.qStrideB, t.qStrideT, t.qStrideH) ||
        !ReadStrides(ctx, K, d, t.kStrideB, t.kStrideT, t.kStrideH) ||
        !ReadStrides(ctx, V, d, t.vStrideB, t.vStrideT, t.vStrideH)) {
        return Invalid("q/k/v", "Expected positive non-overlapping strides and a contiguous last dimension");
    }
    const auto *g = InputShape(ctx, GATE);
    const auto *beta = InputShape(ctx, BETA);
    auto expected = d.Tokens(d.hv, d.layout == kLayoutNTD);
    if (!beta || !(*beta == expected) || !Real(type(BETA))) {
        return Invalid("beta", "Expected BF16 or FP32 values per token and value head");
    }
    expected.AppendDim(kHeadDim);
    if (!g || !(*g == expected) || !Real(type(GATE))) {
        return Invalid("g", "Expected BF16 or FP32 gates with 128 values per token and value head");
    }
    t.gIsFp32 = type(GATE) == ge::DT_FLOAT;
    t.betaIsFp32 = type(BETA) == ge::DT_FLOAT;
    if (!t.useBetaSigmoid && t.allowNegEigval) {
        return Invalid("allow_neg_eigval", "Negative eigenvalues require use_beta_sigmoid_in_kernel");
    }
    const auto *initial = InputShape(ctx, INITIAL);
    const auto *a = InputShape(ctx, A_LOG);
    const auto *bias = InputShape(ctx, DT_BIAS);
    if (initial && (!(*initial == d.ShapeFor(FINAL, *q)) || !Real(type(INITIAL)))) {
        return Invalid("initial_state", "Expected BF16 or FP32 state [sequences, HV, 128, 128]");
    }
    if ((t.useGate && (!a || !(*a == gert::Shape{d.hv}) || type(A_LOG) != ge::DT_FLOAT)) ||
        (!t.useGate && (a || bias))) {
        return Invalid("a_log",
                       "Gate activation requires FP32 A_log[HV]. Omit A_log and dt_bias for precomputed gates");
    }
    if (bias && (type(DT_BIAS) != ge::DT_FLOAT ||
                 !(*bias == gert::Shape{d.hv, kHeadDim} || *bias == gert::Shape{d.hv * kHeadDim}))) {
        return Invalid("dt_bias", "Expected FP32 [HV, 128] or [HV * 128]");
    }
    t.hasInitialState = initial != nullptr;
    t.initStateIsFp32 = initial && type(INITIAL) == ge::DT_FLOAT;
    t.hasDtBias = bias != nullptr;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckOutputs(gert::TilingContext *ctx, const Dimensions &d, FlashKdaFwdTiling &t)
{
    const auto &q = *InputShape(ctx, Q);
    for (size_t i = 0; i < OUTPUT_COUNT; ++i) {
        const auto *shape = ctx->GetOutputShape(i);
        if (!shape || !Present(&shape->GetOriginShape())) {
            continue;
        }
        const auto *desc = ctx->GetOutputDesc(i);
        if (!desc || !(shape->GetOriginShape() == d.ShapeFor(i, q))) {
            return Invalid("outputs", "Output shape does not match the layout and head counts");
        }
        const auto type = desc->GetDataType();
        if (i == FINAL) {
            if (!Real(type)) {
                return Invalid("final_state", "Expected BF16 or FP32");
            }
            t.finalStateIsFp32 = type == ge::DT_FLOAT;
        } else if (type != OutputType(i, ge::DT_FLOAT)) {
            return Invalid("outputs", "Unexpected output data type");
        }
        t.outputMask |= 1U << i;
    }
    if (!(t.outputMask & kOutBitAttn)) {
        return Invalid("attn", "Attention output is required");
    }
    if (!t.useQkL2norm && (t.outputMask & (kOutBitQNorm | kOutBitKNorm | kOutBitQRstd | kOutBitKRstd))) {
        return Invalid("q_norm/k_norm/q_rstd/k_rstd", "Normalization outputs require use_qk_l2norm_in_kernel");
    }
    if (!t.useBetaSigmoid && (t.outputMask & kOutBitBetaAct)) {
        return Invalid("beta_activated", "Activated beta requires use_beta_sigmoid_in_kernel");
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MakeSequences(gert::TilingContext *ctx, const Dimensions &d, std::vector<Sequence> &spans)
{
    auto *used = InputShape(ctx, SEQUSED);
    if (used && (d.Packed() || !(*used == gert::Shape{d.batch}))) {
        return Invalid("seqused", "Only BSND/BNSD accept seqused[B]");
    }
    const auto *tensor = ctx->GetOptionalInputTensor(d.Packed() ? CU_SEQLENS : SEQUSED);
    const auto *values = tensor && tensor->GetDataType() == ge::DT_INT64 ? tensor->GetData<int64_t>() : nullptr;
    if ((used || d.Packed()) && !values) {
        return Invalid("cu_seqlens/seqused", "Expected host-readable INT64 sequence metadata");
    }
    if (d.Packed() && (values[0] != 0 || values[d.sequences] != d.length)) {
        return Invalid("cu_seqlens", "Offsets must start at zero and end at T");
    }
    const auto chunks = (d.length + kChunk - 1) / kChunk;
    for (int64_t i = 0; i < d.sequences; ++i) {
        const int64_t start = d.Packed() ? values[i] : 0;
        const int64_t end = d.Packed() ? values[i + 1] : (used ? values[i] : d.length);
        if (end < start || end > d.length) {
            return Invalid("cu_seqlens/seqused", "Expected non-decreasing offsets or lengths in [0, S]");
        }
        const auto base = d.Packed() ? start / kChunk + i : i * chunks;
        spans.push_back({uint32_t(start), uint32_t(end - start), uint32_t(base)});
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFlashKdaFwd(gert::TilingContext *ctx)
{
    auto *plan = ctx->GetTilingData<FlashKdaFwdTilingData>();
    auto *attrs = ctx->GetAttrs();
    auto *workspace = ctx->GetWorkspaceSizes(1);
    if (!attrs || !plan || !workspace || !ctx->GetPlatformInfo()) {
        return Invalid("context", "Missing tiling buffer, attributes, workspace or platform info");
    }
    Dimensions d{};
    if (!d.Parse(attrs->GetStr(LAYOUT), InputShape(ctx, Q), InputShape(ctx, V), InputShape(ctx, CU_SEQLENS))) {
        return Invalid("layout/q/v/cu_seqlens", "Expected BSND/BNSD or packed TND/NTD, D=128 and HV divisible by HK");
    }
    auto &t = plan->header;
    t = {};
    std::fill_n(plan->coreRanges, kMaxCores + 1, 0U);
    t.layout = d.layout;
    t.HK = d.hk;
    t.HV = d.hv;
    t.G = t.HV / t.HK;
    t.S = d.length;
    t.T = d.batch * d.length;
    bool bounded = false;
    std::vector<Sequence> spans;
    if (ReadAttributes(*attrs, t, bounded) != ge::GRAPH_SUCCESS || CheckInputs(ctx, d, t) != ge::GRAPH_SUCCESS ||
        CheckOutputs(ctx, d, t) != ge::GRAPH_SUCCESS || MakeSequences(ctx, d, spans) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    if (!BuildSchedule(*plan, spans, platform.GetCoreNumAic())) {
        return Invalid("schedule", "Expected 1 to 24 AICs and at most 1000 head tasks after pairing");
    }
    const auto count = plan->coreRanges[t.blockDim];
    ctx->GetRawTilingData()->SetDataSize(offsetof(FlashKdaFwdTilingData, tasks) + count * sizeof(FlashKdaFwdTask));
    const bool save = (t.outputMask & kBackwardCacheMask) != 0;
    ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(save), static_cast<uint64_t>(!bounded)));
    ctx->SetBlockDim(t.blockDim);
    ctx->SetScheduleMode(1);
    workspace[0] = platform.GetLibApiWorkSpaceSize() + uint64_t(t.blockDim) * kWsCoreBytes;
    if (workspace[0] > 200ULL * kKiB * kKiB) {
        return Invalid("workspace", "System and per-core workspace exceed 200 MiB");
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_OPTILING(FlashKdaFwd).Tiling(TilingFlashKdaFwd);
} // namespace optiling
