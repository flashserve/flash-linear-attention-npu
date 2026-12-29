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
    const uint32_t hwAic = platform.GetCoreNumAic();
    const uint32_t hwAiv = platform.GetCoreNumAiv();
    const uint32_t activeAic = std::min(std::min(hwAic, hwAiv / 2U), kMaxCores);
    if (activeAic == 0U) {
        return Invalid("platform", "Expected at least 1 AIC and 2 AIV cores from platform info");
    }
    const bool save = (t.outputMask & kBackwardCacheMask) != 0;
    const bool hasChunkStates = (t.outputMask & kOutBitChunkStates) != 0;

    // Generalized Small-B*H multi-core producer-consumer + 2D dynamic (P_time, vBands) routing (Path B, FP32 state):
    //   Dynamically derived from hardware activeAic (zero hardcoded 20/24 core counts!):
    //   Enters Path B when total (seq, hv) streams < activeAic / 2 and sequence length >= 16 chunks (512 tokens).
    //   Jointly optimizes (P_time >= 1 arbitrary integer, vBands in {1, 2, 4, 8}) via analytical throughput cost model!
    uint32_t maxSeqChunks = 0;
    uint32_t minSeqChunks = UINT32_MAX;
    uint64_t totalBaseChunks = 0;
    for (const auto &sp : spans) {
        const uint32_t c = (sp.length + kChunk - 1U) / kChunk;
        if (c > maxSeqChunks) {
            maxSeqChunks = c;
        }
        if (c < minSeqChunks) {
            minSeqChunks = c;
        }
        totalBaseChunks += uint64_t(c) * t.HV;
    }
    const uint64_t totalStreams64 = uint64_t(spans.size()) * t.HV;
    const uint64_t sysWs = platform.GetLibApiWorkSpaceSize();
    const uint32_t wsMaxCores =
        (sysWs < 200ULL * kKiB * kKiB) ? static_cast<uint32_t>((200ULL * kKiB * kKiB - sysWs) / kWsCoreBytes) : 0U;
    const uint32_t pathACores = std::min(activeAic, wsMaxCores);

    auto pickWarmup = [](uint32_t seqChunks, uint32_t p) -> uint32_t {
        const uint32_t segLen = (seqChunks + p - 1U) / p;
        // Adaptive warmup protected by Phase-2 exact FP32 verify & carry-over repair (0.00e+00 exactness):
        //   4 chunks (128 tok) for short segs, 6 chunks (192 tok) for medium, 8 chunks (256 tok) for ultra-long.
        const uint32_t target = (segLen >= 512U) ? 8U : ((segLen >= 96U) ? 6U : 4U);
        const uint32_t maxSafe = (seqChunks > 6U * p) ? ((seqChunks - 6U * p) & ~1U) : 0U;
        return std::min(target, maxSafe);
    };
    auto makeBalancedSplit = [](uint32_t seqChunks, uint32_t pCount, uint32_t w, uint32_t p, uint32_t &cBegin,
                                uint32_t &cEnd, uint32_t &warmOut) {
        const uint32_t maxSafe = (seqChunks > 6U * pCount) ? ((seqChunks - 6U * pCount) & ~1U) : 0U;
        const uint32_t effW = std::min(w, maxSafe);
        const uint32_t totalWork = seqChunks + (pCount - 1U) * effW;
        auto boundary = [&](uint32_t k) -> uint32_t {
            if (k == 0U) {
                return 0U;
            }
            if (k == pCount) {
                return seqChunks;
            }
            const uint32_t workK = static_cast<uint32_t>((uint64_t(totalWork) * k) / pCount);
            return (workK > (k - 1U) * effW) ? (workK - (k - 1U) * effW) : k;
        };
        cBegin = boundary(p);
        cEnd = boundary(p + 1U);
        warmOut = (p > 0U) ? (std::min(effW, cBegin) & ~1U) : 0U;
    };

    // Regime 1: Path A Unified Time-Split for Small-B*H (totalStreams < pathACores, SaveKey=0, GateKey=0):
    //   Reuses the 82.8%-aiv_vec UB-resident-H_fp32 Path A 5-slot/10-slot zero-wait kernel across ALL cores
    //   with Phase-2 exact FP32 boundary verify & sequential carry-over repair (zero DDR polling, 100% exact!).
    const bool canPathATimeSplit =
        !save && !hasChunkStates && bounded && (t.lowerBound <= -3.0F) && pathACores >= 4U && minSeqChunks >= 32U;
    if (canPathATimeSplit && totalStreams64 >= 1ULL && totalStreams64 < uint64_t(pathACores)) {
        const uint32_t totalStreams = static_cast<uint32_t>(totalStreams64);
        const bool canDualPair = (t.HV % 2U == 0U);

        uint32_t bestP = 0U;
        bool bestDual = false;
        uint32_t bestWarm = 0U;
        uint64_t bestEst01Us = UINT64_MAX;
        uint64_t bestWs = 0ULL;

        // Candidate A: 10-slot 2-AIV single-stream Path A (2.95 us/chunk, up to pathACores segments)
        {
            const uint32_t maxP =
                std::min(pathACores / totalStreams, std::min(kMaxPathASplitSegs / totalStreams, minSeqChunks / 12U));
            for (uint32_t p = 2U; p <= maxP; ++p) {
                const uint32_t numSegs = totalStreams * p;
                const uint64_t totalWs = sysWs + uint64_t(numSegs) * kWsCoreBytes + PathASplitExtraWsBytes(numSegs);
                if (totalWs > 200ULL * kKiB * kKiB) {
                    continue;
                }
                const uint32_t warm = pickWarmup(maxSeqChunks, p);
                const uint32_t runChunks = (maxSeqChunks + (p - 1U) * warm + p - 1U) / p;
                const uint64_t est = 2000ULL + uint64_t(runChunks) * 295ULL;
                if (est < bestEst01Us) {
                    bestEst01Us = est;
                    bestP = p;
                    bestDual = false;
                    bestWarm = warm;
                    bestWs = totalWs;
                }
            }
        }
        // Candidate B: 5-slot Dual-Stream Path A (4.20 us/chunk per pair = 2.10 us/stream-chunk, up to 2*pathACores
        // segs)
        if (canDualPair) {
            const uint32_t maxP = std::min((2U * pathACores) / totalStreams,
                                           std::min(kMaxPathASplitSegs / totalStreams, minSeqChunks / 12U));
            for (uint32_t p = 2U; p <= maxP; ++p) {
                const uint32_t numSegs = totalStreams * p;
                const uint32_t numPairs = numSegs / 2U;
                const uint64_t totalWs = sysWs + uint64_t(numPairs) * kWsCoreBytes + PathASplitExtraWsBytes(numSegs);
                if (totalWs > 200ULL * kKiB * kKiB) {
                    continue;
                }
                const uint32_t warm = pickWarmup(maxSeqChunks, p);
                const uint32_t runChunks = (maxSeqChunks + (p - 1U) * warm + p - 1U) / p;
                const uint64_t est = 2500ULL + uint64_t(runChunks) * 420ULL;
                if (est < bestEst01Us) {
                    bestEst01Us = est;
                    bestP = p;
                    bestDual = true;
                    bestWarm = warm;
                    bestWs = totalWs;
                }
            }
        }

        if (bestP >= 2U) {
            const uint32_t numSegs = totalStreams * bestP;
            std::vector<FlashKdaFwdTask> splitTasks;
            splitTasks.reserve(bestDual ? (numSegs / 2U) : numSegs);
            uint32_t segCursor = 0U;
            if (bestDual) {
                for (uint32_t seq = 0U; seq < spans.size(); ++seq) {
                    const uint32_t seqChunks = (spans[seq].length + kChunk - 1U) / kChunk;
                    for (uint32_t hv = 0U; hv < t.HV; hv += 2U) {
                        const uint32_t hk0 = hv / t.G;
                        const uint32_t shareFlag = ((hv / t.G) == ((hv + 1U) / t.G)) ? kTaskFlagShareQk : 0U;
                        uint32_t prevSeg0 = kInvalidSeg;
                        uint32_t prevSeg1 = kInvalidSeg;
                        for (uint32_t p = 0U; p < bestP; ++p) {
                            uint32_t cBegin = 0U, cEnd = 0U, warm = 0U;
                            makeBalancedSplit(seqChunks, bestP, bestWarm, p, cBegin, cEnd, warm);
                            const uint32_t runBegin = cBegin - warm;
                            const uint32_t runTokStart = spans[seq].start + runBegin * kChunk;
                            const uint32_t segEndTok = std::min(spans[seq].length, cEnd * kChunk);
                            const uint32_t runTokLen = segEndTok - runBegin * kChunk;
                            const uint32_t s0 = segCursor++;
                            const uint32_t s1 = segCursor++;
                            const uint32_t baseFlags = kTaskFlagDual | shareFlag | kTaskFlagTimeSplit |
                                                       ((p == 0U) ? kTaskFlagSegFirst : 0U) |
                                                       ((p + 1U == bestP) ? kTaskFlagSegLast : 0U);
                            splitTasks.push_back({seq, runTokStart, runTokLen,
                                                  PackSplitChunkBase(s0, s1, prevSeg0, prevSeg1), hk0, hv, hv + 1U,
                                                  PackSplitFlags(baseFlags, warm, p)});
                            prevSeg0 = s0;
                            prevSeg1 = s1;
                        }
                    }
                }
            } else {
                for (uint32_t seq = 0U; seq < spans.size(); ++seq) {
                    const uint32_t seqChunks = (spans[seq].length + kChunk - 1U) / kChunk;
                    for (uint32_t hv = 0U; hv < t.HV; ++hv) {
                        const uint32_t hk = hv / t.G;
                        uint32_t prevSeg0 = kInvalidSeg;
                        for (uint32_t p = 0U; p < bestP; ++p) {
                            uint32_t cBegin = 0U, cEnd = 0U, warm = 0U;
                            makeBalancedSplit(seqChunks, bestP, bestWarm, p, cBegin, cEnd, warm);
                            const uint32_t runBegin = cBegin - warm;
                            const uint32_t runTokStart = spans[seq].start + runBegin * kChunk;
                            const uint32_t segEndTok = std::min(spans[seq].length, cEnd * kChunk);
                            const uint32_t runTokLen = segEndTok - runBegin * kChunk;
                            const uint32_t s0 = segCursor++;
                            const uint32_t baseFlags = kTaskFlagTimeSplit | ((p == 0U) ? kTaskFlagSegFirst : 0U) |
                                                       ((p + 1U == bestP) ? kTaskFlagSegLast : 0U);
                            splitTasks.push_back({seq, runTokStart, runTokLen,
                                                  PackSplitChunkBase(s0, kInvalidSeg, prevSeg0, kInvalidSeg), hk, hv,
                                                  kInvalidHead, PackSplitFlags(baseFlags, warm, p)});
                            prevSeg0 = s0;
                        }
                    }
                }
            }

            t.blockDim = static_cast<uint32_t>(splitTasks.size());
            t.splitNumSegs = segCursor;
            t.splitMaxP = bestP;
            for (uint32_t c = 0U; c < t.blockDim; ++c) {
                plan->tasks[c] = splitTasks[c];
                plan->coreRanges[c + 1U] = c + 1U;
            }
            ctx->GetRawTilingData()->SetDataSize(offsetof(FlashKdaFwdTilingData, tasks) +
                                                 t.blockDim * sizeof(FlashKdaFwdTask));
            ctx->SetTilingKey(GET_TPL_TILING_KEY(0ULL, 0ULL, 0ULL));
            ctx->SetBlockDim(t.blockDim);
            ctx->SetScheduleMode(1);
            workspace[0] = bestWs;
            return ge::GRAPH_SUCCESS;
        }
    }

    // Regime 2: Generalized WAVE_AND_TAIL Path A Time-Split (eliminates tail-wave idle cores on ANY partial tail wave
    // with seqChunks >= 48, e.g. C1/C2/kimi_8K 96=80+16 AND GLM_next 64=40+24, using general LPT cost optimization!):
    if (canPathATimeSplit && totalStreams64 > uint64_t(2U * pathACores) && (minSeqChunks == maxSeqChunks) &&
        minSeqChunks >= 48U && (t.HV % 2U == 0U)) {
        const uint32_t totalStreams = static_cast<uint32_t>(totalStreams64);
        const uint32_t waveCap = 2U * pathACores;
        const uint32_t fullStreams = (totalStreams / waveCap) * waveCap;
        const uint32_t tailStreams = totalStreams - fullStreams;
        if (tailStreams > 0U && tailStreams < waveCap && (tailStreams % 2U == 0U)) {
            const uint32_t tailPairs = tailStreams / 2U;
            const uint64_t unsplitTail01Us =
                (tailStreams <= pathACores) ? (uint64_t(minSeqChunks) * 295ULL) : (uint64_t(minSeqChunks) * 420ULL);
            uint32_t bestPTail = 0U;
            uint32_t bestWarmTail = 0U;
            uint64_t bestSplitTail01Us = UINT64_MAX;
            uint64_t bestTotalWs = 0ULL;
            for (uint32_t p = 2U; p <= 8U; ++p) {
                const uint32_t numSplitSegs = tailStreams * p;
                if (numSplitSegs > kMaxPathASplitSegs || (minSeqChunks / p) < 20U) {
                    continue;
                }
                const uint64_t totalWs =
                    sysWs + uint64_t(pathACores) * kWsCoreBytes + PathASplitExtraWsBytes(numSplitSegs);
                if (totalWs > 200ULL * kKiB * kKiB) {
                    continue;
                }
                const uint32_t warmTail = pickWarmup(minSeqChunks, p);
                // Exact LPT simulation over all tailPairs * p balanced segments across pathACores
                std::vector<uint32_t> segRuns;
                segRuns.reserve(tailPairs * p);
                for (uint32_t k = 0U; k < p; ++k) {
                    uint32_t cb = 0U, ce = 0U, wk = 0U;
                    makeBalancedSplit(minSeqChunks, p, warmTail, k, cb, ce, wk);
                    const uint32_t rc = ce - cb + wk;
                    for (uint32_t tp = 0U; tp < tailPairs; ++tp) {
                        segRuns.push_back(rc);
                    }
                }
                std::stable_sort(segRuns.begin(), segRuns.end(), [](uint32_t a, uint32_t b) { return a > b; });
                std::vector<uint64_t> coreTail(pathACores, 0ULL);
                for (uint32_t rc : segRuns) {
                    auto it = std::min_element(coreTail.begin(), coreTail.end());
                    *it += rc;
                }
                const uint64_t maxTailChunks = *std::max_element(coreTail.begin(), coreTail.end());
                const uint64_t splitTail01Us = 2500ULL + maxTailChunks * 420ULL;
                if (splitTail01Us + 2000ULL < unsplitTail01Us && splitTail01Us < bestSplitTail01Us) {
                    bestSplitTail01Us = splitTail01Us;
                    bestPTail = p;
                    bestWarmTail = warmTail;
                    bestTotalWs = totalWs;
                }
            }
            if (bestPTail >= 2U) {
                const uint32_t warmTail = bestWarmTail;
                const uint64_t totalWs = bestTotalWs;
                {
                    std::vector<FlashKdaFwdTask> fullPairTasks;
                    std::vector<FlashKdaFwdTask> tailSplitTasks;
                    fullPairTasks.reserve(fullStreams / 2U);
                    tailSplitTasks.reserve(tailPairs * bestPTail);
                    uint32_t pairIdx = 0U;
                    const uint32_t fullPairsTarget = fullStreams / 2U;
                    uint32_t segCursor = 0U;
                    for (uint32_t seq = 0U; seq < spans.size(); ++seq) {
                        const uint32_t seqChunks = (spans[seq].length + kChunk - 1U) / kChunk;
                        for (uint32_t hv = 0U; hv < t.HV; hv += 2U) {
                            const uint32_t hk0 = hv / t.G;
                            const uint32_t shareFlag = ((hv / t.G) == ((hv + 1U) / t.G)) ? kTaskFlagShareQk : 0U;
                            if (pairIdx < fullPairsTarget) {
                                fullPairTasks.push_back({seq, spans[seq].start, spans[seq].length, spans[seq].chunkBase,
                                                         hk0, hv, hv + 1U, kTaskFlagDual | shareFlag});
                            } else {
                                uint32_t prevSeg0 = kInvalidSeg;
                                uint32_t prevSeg1 = kInvalidSeg;
                                for (uint32_t p = 0U; p < bestPTail; ++p) {
                                    uint32_t cBegin = 0U, cEnd = 0U, warm = 0U;
                                    makeBalancedSplit(seqChunks, bestPTail, warmTail, p, cBegin, cEnd, warm);
                                    const uint32_t runBegin = cBegin - warm;
                                    const uint32_t runTokStart = spans[seq].start + runBegin * kChunk;
                                    const uint32_t segEndTok = std::min(spans[seq].length, cEnd * kChunk);
                                    const uint32_t runTokLen = segEndTok - runBegin * kChunk;
                                    const uint32_t s0 = segCursor++;
                                    const uint32_t s1 = segCursor++;
                                    const uint32_t baseFlags = kTaskFlagDual | shareFlag | kTaskFlagTimeSplit |
                                                               ((p == 0U) ? kTaskFlagSegFirst : 0U) |
                                                               ((p + 1U == bestPTail) ? kTaskFlagSegLast : 0U);
                                    tailSplitTasks.push_back({seq, runTokStart, runTokLen,
                                                              PackSplitChunkBase(s0, s1, prevSeg0, prevSeg1), hk0, hv,
                                                              hv + 1U, PackSplitFlags(baseFlags, warm, p)});
                                    prevSeg0 = s0;
                                    prevSeg1 = s1;
                                }
                            }
                            ++pairIdx;
                        }
                    }
                    const uint32_t totalTasksCount =
                        static_cast<uint32_t>(fullPairTasks.size() + tailSplitTasks.size());
                    if (totalTasksCount <= kMaxTasks) {
                        // Assign full pairs evenly (keeping Inter-Task Pipeline Linking consecutive!),
                        // then LPT-balance tailSplitTasks across all pathACores (p=0 has 0 warmup, p>0 has warmup)!
                        std::vector<std::vector<FlashKdaFwdTask>> perCore(pathACores);
                        for (uint32_t i = 0U; i < fullPairTasks.size(); ++i) {
                            perCore[i % pathACores].push_back(fullPairTasks[i]);
                        }
                        std::stable_sort(tailSplitTasks.begin(), tailSplitTasks.end(),
                                         [](const auto &a, const auto &b) { return a.seqLen > b.seqLen; });
                        std::vector<uint64_t> tailLoads(pathACores, 0ULL);
                        for (const auto &tk : tailSplitTasks) {
                            auto it = std::min_element(tailLoads.begin(), tailLoads.end());
                            const size_t c = static_cast<size_t>(it - tailLoads.begin());
                            perCore[c].push_back(tk);
                            *it += tk.seqLen;
                        }
                        auto *cursor = plan->tasks;
                        for (uint32_t c = 0U; c < pathACores; ++c) {
                            cursor = std::copy(perCore[c].begin(), perCore[c].end(), cursor);
                            plan->coreRanges[c + 1U] = static_cast<uint32_t>(cursor - plan->tasks);
                        }
                        t.blockDim = pathACores;
                        t.splitNumSegs = segCursor;
                        t.splitMaxP = bestPTail;
                        ctx->GetRawTilingData()->SetDataSize(offsetof(FlashKdaFwdTilingData, tasks) +
                                                             totalTasksCount * sizeof(FlashKdaFwdTask));
                        ctx->SetTilingKey(GET_TPL_TILING_KEY(0ULL, 0ULL, 0ULL));
                        ctx->SetBlockDim(t.blockDim);
                        ctx->SetScheduleMode(1);
                        workspace[0] = totalWs;
                        return ge::GRAPH_SUCCESS;
                    }
                }
            }
        }
    }

    const bool canSmallBh = !save && !hasChunkStates && bounded && activeAic >= 4U && totalStreams64 >= 1ULL &&
                            totalStreams64 < uint64_t(activeAic / 2U) && maxSeqChunks >= 16U;
    if (canSmallBh) {
        const uint32_t totalStreams = static_cast<uint32_t>(totalStreams64);
        const bool allowTimeSplit = (t.lowerBound <= -3.0F) && (minSeqChunks >= 96U);
        const uint32_t warmupChunks = (minSeqChunks >= 256U) ?
                                          kSmallWarmupChunks :
                                          std::min(kSmallWarmupChunks, std::max(12U, minSeqChunks / 10U));
        constexpr uint32_t kCandVBands[4] = {1U, 2U, 4U, 8U};
        // Silicon-calibrated DAV_2201 per-chunk costs + fixed L2/ring startup overhead (in 0.01 us units)
        // for vCols={128,64,32,16}:
        //   vB=1 (vCols=128): ~600 us fixed + 3.15 us/chunk (1-AIV) -> wins on long-seq H=4/8 (P=2/4)
        //   vB=2 (vCols=64):  ~150 us fixed + 2.14 us/chunk (1-AIV) or 1.35 us/chunk (2-AIV FFTS+) -> wins on H=2 &
        //   S1-S3 vB=4 (vCols=32):  ~120 us fixed + 1.58 us/chunk (1-AIV) -> wins on short-seq GLM_flash (P=1)
        constexpr uint64_t kConsFixed01Us[4] = {60000ULL, 15000ULL, 12000ULL, 11000ULL};
        constexpr uint64_t kConsCost1Aiv[4] = {315ULL, 214ULL, 158ULL, 142ULL};
        constexpr uint64_t kConsCost2Aiv[4] = {270ULL, 185ULL, 155ULL, 140ULL};
        constexpr uint64_t kProdCost01Us = 480ULL;
        constexpr uint64_t kScoreCost01Us = 55ULL;

        uint32_t bestP = 0U;
        uint32_t bestVBands = 0U;
        uint32_t bestTwoAiv = 0U;
        uint64_t bestEst = UINT64_MAX;
        uint64_t bestTotalWs = 0ULL;

        for (uint32_t twoAiv = 0U; twoAiv < 2U; ++twoAiv) {
            for (uint32_t vi = 0; vi < 4U; ++vi) {
                const uint32_t vb = kCandVBands[vi];
                if (totalStreams * vb >= activeAic) {
                    continue;
                }
                const uint32_t maxPByCores = (activeAic - 1U) / (totalStreams * vb);
                const uint32_t maxPBySegs = kSmallMaxSegs / totalStreams;
                const uint32_t maxPByLen = allowTimeSplit ? std::max(1U, minSeqChunks / 64U) : 1U;
                const uint32_t maxP = std::min(maxPByCores, std::min(maxPBySegs, maxPByLen));
                for (uint32_t p = 1U; p <= maxP; ++p) {
                    const uint32_t numSegs = totalStreams * p;
                    const uint32_t consAic = numSegs * vb;
                    const uint32_t scoreAic = activeAic - consAic;
                    const uint32_t prodAiv = (twoAiv != 0U) ? (2U * scoreAic) : (2U * activeAic - consAic);
                    if (scoreAic == 0U || prodAiv == 0U) {
                        continue;
                    }
                    const uint32_t flagsBytes = SmallFlagsBytes(numSegs, consAic);
                    const uint64_t userWs = uint64_t(flagsBytes) + uint64_t(numSegs) * kSmallSlots * kSmallSlotBytes +
                                            uint64_t(consAic) * kSmallConsBytes;
                    const uint64_t totalWs = sysWs + userWs;
                    if (totalWs > 200ULL * kKiB * kKiB) {
                        continue;
                    }
                    const uint32_t extraWarm = (p > 1U) ? warmupChunks : 0U;
                    const uint32_t segChunks = (maxSeqChunks + p - 1U) / p + extraWarm;
                    const uint64_t runChunksAll = totalBaseChunks + uint64_t(totalStreams) * (p - 1U) * extraWarm;
                    const uint64_t consUnit = (twoAiv != 0U) ? kConsCost2Aiv[vi] : kConsCost1Aiv[vi];
                    const uint64_t tCons = kConsFixed01Us[vi] + uint64_t(segChunks) * consUnit;
                    const uint64_t tProd = ((runChunksAll + prodAiv - 1U) / prodAiv) * kProdCost01Us;
                    const uint64_t tScore = ((runChunksAll + scoreAic - 1U) / scoreAic) * kScoreCost01Us;
                    const uint64_t est = std::max(tCons, std::max(tProd, tScore));
                    if (est < bestEst) {
                        bestEst = est;
                        bestP = p;
                        bestVBands = vb;
                        bestTwoAiv = twoAiv;
                        bestTotalWs = totalWs;
                    }
                }
            }
        }

        if (bestP >= 1U && bestVBands >= 1U) {
            const uint32_t numSegs = totalStreams * bestP;
            const uint32_t consumerAic = numSegs * bestVBands;
            const uint32_t scoreAic = activeAic - consumerAic;
            t.blockDim = activeAic;
            t.smallBhStreams = numSegs;
            t.smallBhVBands = bestVBands;
            t.smallBhConsumerAic = consumerAic;
            t.smallBhScoreAic = scoreAic;
            t.smallBhTimeSplit = (bestP > 1U) ? 1U : 0U;
            t.smallBhTwoAivCons = bestTwoAiv;
            uint32_t idx = 0;
            uint32_t maxRunChunks = 0;
            for (uint32_t seq = 0; seq < spans.size(); ++seq) {
                const uint32_t seqChunks = (spans[seq].length + kChunk - 1U) / kChunk;
                for (uint32_t hv = 0; hv < t.HV; ++hv) {
                    const uint32_t hk = hv / t.G;
                    for (uint32_t p = 0; p < bestP; ++p) {
                        const uint32_t cBegin = static_cast<uint32_t>((uint64_t(seqChunks) * p) / bestP);
                        const uint32_t cEnd = static_cast<uint32_t>((uint64_t(seqChunks) * (p + 1U)) / bestP);
                        const uint32_t warm = (p > 0U) ? std::min(warmupChunks, cBegin) : 0U;
                        const uint32_t runBegin = cBegin - warm;
                        const uint32_t runTokStart = spans[seq].start + runBegin * kChunk;
                        const uint32_t segEndTok = std::min(spans[seq].length, cEnd * kChunk);
                        const uint32_t runTokLen = segEndTok - runBegin * kChunk;
                        const uint32_t runChunks = (runTokLen + kChunk - 1U) / kChunk;
                        if (runChunks > maxRunChunks) {
                            maxRunChunks = runChunks;
                        }
                        const uint32_t parentSeg = (p == 0U) ? kInvalidHead : (idx - 1U);
                        const uint32_t segFlags =
                            ((p == 0U) ? kSmallSegFlagFirst : 0U) | ((p + 1U == bestP) ? kSmallSegFlagLast : 0U);
                        plan->tasks[idx++] = {seq, runTokStart, runTokLen, warm, hk, hv, parentSeg, segFlags};
                    }
                }
            }
            t.smallBhMaxChunks = maxRunChunks;
            ctx->GetRawTilingData()->SetDataSize(offsetof(FlashKdaFwdTilingData, tasks) +
                                                 idx * sizeof(FlashKdaFwdTask));
            ctx->SetTilingKey(GET_TPL_TILING_KEY(0ULL, 0ULL, 1ULL));
            ctx->SetBlockDim(t.blockDim);
            ctx->SetScheduleMode(0);
            workspace[0] = bestTotalWs;
            return ge::GRAPH_SUCCESS;
        }
    }

    if (!BuildSchedule(*plan, spans, pathACores)) {
        return Invalid("schedule", "Unsupported AIC core count, workspace budget, or task count (>1000 after pairing)");
    }
    const auto count = plan->coreRanges[t.blockDim];
    ctx->GetRawTilingData()->SetDataSize(offsetof(FlashKdaFwdTilingData, tasks) + count * sizeof(FlashKdaFwdTask));
    ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(save), static_cast<uint64_t>(!bounded), 0ULL));
    ctx->SetBlockDim(t.blockDim);
    ctx->SetScheduleMode(1);
    workspace[0] = sysWs + uint64_t(t.blockDim) * kWsCoreBytes;
    if (workspace[0] > 200ULL * kKiB * kKiB) {
        return Invalid("workspace", "System and per-core workspace exceed 200 MiB");
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_OPTILING(FlashKdaFwd).Tiling(TilingFlashKdaFwd);
} // namespace optiling
