/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <torch/library.h>
#include "platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#include "chunk_kda_fwd_fused.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/chunk_fwd_h_tiling_processor.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_tiling_processor.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_host/chunk_kda_fwd_finalize_tiling_processor.h"

namespace ascend_ops::ChunkKdaFwdDirect {
namespace {

constexpr int64_t DIM = 128;
constexpr int64_t CHUNK = 64;
constexpr int64_t MAX_GROUP = 16;
// Keep in sync with kChunkKdaFwdV2MinWorkItems in stable_chunk_kda_fwd.cpp.
constexpr int64_t THREE_STAGE_MIN_WORK = 4096;
constexpr double DEFAULT_EPSILON = 1.0e-6;
using OptionalTensor = c10::optional<at::Tensor>;
using Result = std::tuple<at::Tensor, OptionalTensor, OptionalTensor, at::Tensor, at::Tensor,
                          OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor,
                          OptionalTensor, OptionalTensor, OptionalTensor>;

struct Shape {
    int64_t batch;
    int64_t tokens;
    int64_t hk;
    int64_t hv;
    int64_t sequences;
    int64_t chunks;
    bool packed;
    bool sequenceMajor;
    std::vector<int64_t> counts;
    std::vector<int64_t> metadata;
};

void CheckTensor(const at::Tensor &x, const char *name, const at::Tensor &q, at::IntArrayRef shape,
                 at::ScalarType dtype, bool allowFloat = false)
{
    TORCH_CHECK(x.device() == q.device(), "chunk_kda_fwd: ", name, " must be on ", q.device(),
                ", got ", x.device());
    TORCH_CHECK(x.scalar_type() == dtype || (allowFloat && x.scalar_type() == at::kFloat),
                "chunk_kda_fwd: ", name, " must be ", dtype, allowFloat ? " or Float" : "",
                ", got ", x.scalar_type());
    TORCH_CHECK(x.sizes() == shape, "chunk_kda_fwd: ", name, " must have shape ", shape, ", got ", x.sizes());
}

Shape CheckShape(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &g,
                 const at::Tensor &beta, c10::string_view layout, at::IntArrayRef cu, at::IntArrayRef indices)
{
    const bool packed = layout == "TND" || layout == "NTD";
    const bool sequenceMajor = layout == "BSND" || layout == "TND";
    TORCH_CHECK(packed || layout == "BNSD" || layout == "BSND",
                "chunk_kda_fwd: layout must be BSND, BNSD, TND or NTD, got ", layout);
    TORCH_CHECK(q.dim() == (packed ? 3 : 4) && v.dim() == q.dim(),
                "chunk_kda_fwd: q and v ranks must match ", layout, ", got ", q.dim(), " and ", v.dim());
    const int64_t headAxis = q.dim() - (sequenceMajor ? 2 : 3);
    const int64_t batch = packed ? 1 : q.size(0);
    const int64_t tokens = q.size(sequenceMajor ? -3 : -2);
    const int64_t hk = q.size(headAxis);
    const int64_t hv = v.size(headAxis);
    TORCH_CHECK(q.size(-1) == DIM && v.size(-1) == DIM, "chunk_kda_fwd: K and V must be 128, got ",
                q.size(-1), " and ", v.size(-1));
    TORCH_CHECK(hk > 0 && hv > 0 && hv % hk == 0 && hv / hk <= MAX_GROUP,
                "chunk_kda_fwd: HV must be 1..16 times HK, got HV=", hv, ", HK=", hk);
    TORCH_CHECK(batch > 0 && tokens > 0 && tokens <= UINT32_MAX && hv <= UINT32_MAX / batch,
                "chunk_kda_fwd: invalid batch, token or head count for tiling, got ", v.sizes());
    auto valueShape = q.sizes().vec();
    valueShape[headAxis] = hv;
    CheckTensor(q, "q", q, q.sizes(), at::kBFloat16);
    CheckTensor(k, "k", q, q.sizes(), at::kBFloat16);
    CheckTensor(v, "v", q, valueShape, at::kBFloat16);
    CheckTensor(g, "g", q, valueShape, at::kBFloat16, true);
    valueShape.pop_back();
    CheckTensor(beta, "beta", q, valueShape, at::kBFloat16, true);

    Shape shape{batch, tokens, hk, hv, batch, (tokens + CHUNK - 1) / CHUNK, packed, sequenceMajor};
    if (cu.empty()) {
        TORCH_CHECK(indices.empty(), "chunk_kda_fwd: chunk_indices requires cu_seqlens");
    } else {
        TORCH_CHECK(batch == 1 && cu.size() >= 2 && cu.front() == 0 && cu.back() == tokens,
                    "chunk_kda_fwd: cu_seqlens requires B=1 and boundaries from 0 to T=", tokens);
        shape.sequences = cu.size() - 1;
        shape.chunks = 0;
        shape.metadata.assign(cu.begin(), cu.end());
        for (int64_t i = 0; i < shape.sequences; ++i) {
            TORCH_CHECK(cu[i + 1] >= cu[i] && cu[i + 1] <= tokens,
                        "chunk_kda_fwd: invalid cu_seqlens at sequence ", i);
            const int64_t count = (cu[i + 1] - cu[i] + CHUNK - 1) / CHUNK;
            shape.counts.push_back(count);
            shape.chunks += count;
            for (int64_t j = 0; j < count; ++j) {
                shape.metadata.insert(shape.metadata.end(), {i, j});
            }
        }
        TORCH_CHECK(indices.empty() || indices == at::IntArrayRef(shape.metadata).slice(cu.size()),
                    "chunk_kda_fwd: chunk_indices must be the complete sequence-major (sequence, chunk) list");
    }
    TORCH_CHECK(shape.sequences <= UINT32_MAX / hv && shape.chunks <= UINT32_MAX / (batch * hv),
                "chunk_kda_fwd: sequence or chunk count exceeds 32-bit kernel indexing");
    return shape;
}

size_t BuildSchedule(Shape &shape, LaunchPlan &plan, FusedTiling *fused)
{
    using namespace optiling;
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, "chunk_kda_fwd: cannot query NPU platform");
    const auto cores = platform->GetCoreNumAic();
    const auto sys = platform->GetLibApiWorkSpaceSize();
    const bool arch22 = platform->GetCurNpuArch() == NpuArch::DAV_2201;
    const bool varlen = !shape.counts.empty();
    auto &p = plan.prepare.tiling;
    p.batch = shape.batch;
    p.seqNum = shape.sequences;
    p.seqLen = shape.tokens;
    p.qkHeadNum = shape.hk;
    p.valueHeadNum = shape.hv;
    p.totalChunks = shape.chunks;
    p.isVarLen = varlen;
    p.inputSequenceMajor = shape.sequenceMajor && !(fused && shape.packed);
    plan.arch22 = arch22;
    if (fused) {
        return BuildFusedTiling(plan, *fused, cores, sys, !arch22);
    }
    ChunkKdaFwdPrepareScheduleContext pc{};
    pc.batch = shape.batch;
    pc.qkHeadNum = shape.hk;
    pc.valueHeadNum = shape.hv;
    pc.chunksPerSequence = shape.chunks;
    pc.totalVarLenChunks = shape.chunks;
    pc.aicCoreNum = cores;
    pc.libApiWorkspaceBytes = sys;
    pc.isVarLen = varlen;
    pc.isArch22 = arch22;
    ChunkKdaFwdPrepareSchedule ps{};
    TORCH_CHECK(ChunkKdaFwdPrepareTilingProcessor(pc).Process(ps), "chunk_kda_fwd: invalid Prepare schedule");
    p.usedCoreNum = ps.usedCoreNum;
    p.headsPerPartition = ps.headsPerPartition;

    // Prepare expands the K heads to HV. FwdH consumes all intermediates in BNSD.
    ChunkFwdHTilingContext hc{};
    hc.seqlen = shape.tokens;
    hc.kNumHead = hc.vNumHead = shape.hv;
    hc.kHeadDim = hc.vHeadDim = DIM;
    hc.shapeBatchDim = shape.batch;
    hc.hasCuSeqlens = varlen;
    hc.cuSeqlensDim0 = shape.sequences + 1;
    hc.useInitialState = plan.recurrent.tiling.useInitialState;
    hc.storeFinalState = plan.recurrent.tiling.storeFinalState;
    hc.chunkSize = CHUNK;
    hc.aicCoreNum = cores;
    hc.libApiWorkSpaceSize = sys;
    hc.spreadChainsAllowed = arch22;
    // Both kernels consume the same per-core head ranges. Weight the ranges
    // by actual chunks to avoid assigning a long tail to a single core.
    if (varlen) {
        hc.seqChunkCounts = shape.counts.data();
        hc.seqCount = shape.sequences;
    }
    ChunkFwdHPlainTilingData ht{};
    size_t hBytes = 0;
    ChunkFwdHTilingProcessor(hc).Process(ht, plan.recurrentBlocks, hBytes);
    auto &r = plan.recurrent.tiling;
    r.batch = ht.batch;
    r.seqlen = ht.seqlen;
    r.kNumHead = ht.kNumHead;
    r.vNumHead = ht.vNumHead;
    r.kHeadDim = ht.kHeadDim;
    r.vHeadDim = ht.vHeadDim;
    r.chunkSize = ht.chunkSize;
    r.shapeBatch = ht.shapeBatch;
    r.tokenBatch = ht.tokenBatch;
    r.vWorkspaceOffset = ht.vWorkspaceOffset;
    r.vUpdateWorkspaceOffset = ht.vUpdateWorkspaceOffset;
    r.kDecayWorkspaceOffset = ht.kDecayWorkspaceOffset;
    r.hWorkspaceOffset = ht.hWorkspaceOffset;
    r.isVariedLen = varlen;
    r.coreBoundCount = ht.coreBoundCount;
    shape.metadata.insert(shape.metadata.end(), ht.coreTaskBounds, ht.coreTaskBounds + ht.coreBoundCount);
    plan.denseT16 = arch22 && !varlen && shape.batch * shape.hv <= 2 * plan.recurrentBlocks;

    ChunkKdaFwdFinalizeScheduleContext fc{};
    fc.batch = shape.batch;
    fc.valueHeadNum = shape.hv;
    fc.chunksPerSequence = shape.chunks;
    fc.totalVarLenChunks = shape.chunks;
    fc.aicCoreNum = cores;
    fc.libApiWorkspaceBytes = sys;
    fc.headGroupSize = arch22 ? 1 : 0;
    fc.isVarLen = varlen;
    ChunkKdaFwdFinalizeSchedule fs{};
    TORCH_CHECK(ChunkKdaFwdFinalizeTilingProcessor(fc).Process(fs), "chunk_kda_fwd: invalid Finalize schedule");
    auto &f = plan.finalize.tiling;
    f.batch = p.batch;
    f.seqNum = p.seqNum;
    f.seqLen = p.seqLen;
    f.valueHeadNum = p.valueHeadNum;
    f.totalChunks = p.totalChunks;
    f.usedCoreNum = fs.usedCoreNum;
    f.headsPerPartition = fs.headsPerPartition;
    f.isVarLen = varlen;
    f.outputSequenceMajor = true;
    // Match the Finalize tiler's minimum work per core for the A5 input mover.
    plan.useInputMover = !arch22 && fs.headsPerPartition == f.valueHeadNum &&
                         fs.chunkWorkItems / fs.usedCoreNum >= (varlen ? 8 : 4);
    return std::max<size_t>({ps.workspaceBytes, hBytes, fs.workspaceBytes});
}

uint8_t *Ptr(const at::Tensor &t)
{
    return t.defined() ? static_cast<uint8_t *>(t.data_ptr()) : nullptr;
}

at::Tensor CopyMetadata(const Shape &shape, LaunchPlan &plan, const at::Device &device)
{
    if (shape.metadata.empty()) {
        return {};
    }
    // One transfer for cu_seqlens, canonical chunk indices and optional per-core bounds.
    auto host = at::empty({static_cast<int64_t>(shape.metadata.size())},
                          at::TensorOptions().dtype(at::kLong).pinned_memory(true));
    std::copy(shape.metadata.begin(), shape.metadata.end(), host.data_ptr<int64_t>());
    auto data = host.to(device, true);
    auto *cu = data.data_ptr<int64_t>();
    auto *ci = cu + shape.sequences + 1;
    auto &p = plan.prepare;
    auto &r = plan.recurrent;
    auto &f = plan.finalize;
    p.cuSeqlens = r.cuSeqlens = f.cuSeqlens = reinterpret_cast<uint8_t *>(cu);
    p.chunkIndices = r.chunkIndices = f.chunkIndices = reinterpret_cast<uint8_t *>(ci);
    if (r.tiling.coreBoundCount) {
        r.tiling.coreBoundsGm = ci + 2 * shape.chunks;
    }
    return data;
}

Result ChunkKdaFwd(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &g,
                   const at::Tensor &beta, double scale, int64_t chunkSize, c10::string_view layout,
                   const OptionalTensor &initial, bool storeFinal, at::OptionalIntArrayRef cu,
                   at::OptionalIntArrayRef indices, bool safeGate, c10::optional<double> lowerBound,
                   bool useGate, const OptionalTensor &aLog, const OptionalTensor &dtBias, bool save,
                   bool returnStates, bool stateVFirst, c10::optional<double> epsilonArg, bool normalize,
                   bool sigmoid, bool allowNeg, c10::optional<bool> exp2Arg, const OptionalTensor &qHatOut,
                   const OptionalTensor &kHatOut, const OptionalTensor &qRstdOut, const OptionalTensor &kRstdOut,
                   const OptionalTensor &betaEffOut)
{
    TORCH_CHECK(chunkSize == CHUNK, "chunk_kda_fwd: chunk_size must be 64, got ", chunkSize);
    TORCH_CHECK(std::isfinite(static_cast<float>(scale)), "chunk_kda_fwd: scale must be finite, got ", scale);
    Shape shape = CheckShape(q, k, v, g, beta, layout, cu.value_or(at::IntArrayRef{}),
                             indices.value_or(at::IntArrayRef{}));
    const double epsilon = epsilonArg.value_or(DEFAULT_EPSILON);
    const bool useExp2 = exp2Arg.value_or(true);
    TORCH_CHECK(std::isfinite(static_cast<float>(epsilon)) && static_cast<float>(epsilon) > 0,
                "chunk_kda_fwd: epsilon must be positive and finite, got ", epsilon);
    TORCH_CHECK(!allowNeg || sigmoid,
                "chunk_kda_fwd: allow_neg_eigval requires use_beta_sigmoid_in_kernel");
    const bool switches = normalize || sigmoid || !useExp2 || epsilon != DEFAULT_EPSILON;
    const bool hasEmpty = std::find(shape.counts.begin(), shape.counts.end(), 0) != shape.counts.end();
    const bool single = hasEmpty || (!switches && shape.hv * shape.chunks < THREE_STAGE_MIN_WORK);
    const bool exportAux = qHatOut || kHatOut || qRstdOut || kRstdOut || betaEffOut;
    TORCH_CHECK(!single || !exportAux, "chunk_kda_fwd: optional saved outputs require the three-stage path");
    TORCH_CHECK(!hasEmpty || !switches, "chunk_kda_fwd: three-stage switches require nonempty sequences");
    const float lower = lowerBound.value_or(-5.0);
    TORCH_CHECK(useGate == aLog.has_value() && (useGate || !dtBias),
                "chunk_kda_fwd: use_gate_in_kernel requires A_log, and must be enabled with A_log or dt_bias");
    TORCH_CHECK(single || useGate || !safeGate,
                "chunk_kda_fwd: the three-stage path requires use_gate_in_kernel with safe_gate");
    TORCH_CHECK(!useGate || !safeGate || (lower >= -5.0F && lower < 0.0F),
                "chunk_kda_fwd: safe_gate requires lower_bound in [-5, 0), got ", lower);
    if (aLog) {
        CheckTensor(*aLog, "A_log", q, {shape.hv}, at::kFloat);
    }
    if (dtBias) {
        CheckTensor(*dtBias, "dt_bias", q, {shape.hv * DIM}, at::kFloat);
    }
    const std::vector<int64_t> stateShape{shape.sequences, shape.hv, DIM, DIM};
    if (initial) {
        CheckTensor(*initial, "initial_state", q, stateShape, at::kFloat);
    }
    const c10::OptionalDeviceGuard guard(q.device());
    const auto sizesFor = [&](std::initializer_list<int64_t> dims) {
        std::vector<int64_t> sizes;
        if (!shape.packed) {
            sizes.push_back(shape.batch);
        }
        sizes.insert(sizes.end(), dims);
        return sizes;
    };
    const auto matrix = [&](std::initializer_list<int64_t> dims, at::ScalarType dtype = at::kBFloat16) {
        return at::empty(sizesFor(dims), q.options().dtype(dtype));
    };
    if (exportAux) {
        // All five slots are head-major even for sequence-major inputs.
        std::vector<at::Tensor> live{q, k, v, g, beta};
        for (const auto *input : {&initial, &aLog, &dtBias}) {
            if (*input) {
                live.push_back(**input);
            }
        }
        const auto checkOut = [&](const OptionalTensor &x, const char *name, at::IntArrayRef sizes,
                                  at::ScalarType dtype) {
            if (x) {
                CheckTensor(*x, name, q, sizes, dtype);
                TORCH_CHECK(x->is_contiguous(), "chunk_kda_fwd: ", name, " must be contiguous");
                for (const auto &t : live) {
                    at::assert_no_overlap(*x, t);
                }
                live.push_back(*x);
            }
        };
        const auto qkShape = sizesFor({shape.hk, shape.tokens, DIM});
        const auto rstdShape = sizesFor({shape.hk, shape.tokens});
        checkOut(qHatOut, "q_hat_out", qkShape, at::kBFloat16);
        checkOut(kHatOut, "k_hat_out", qkShape, at::kBFloat16);
        checkOut(qRstdOut, "q_rstd_out", rstdShape, at::kFloat);
        checkOut(kRstdOut, "k_rstd_out", rstdShape, at::kFloat);
        checkOut(betaEffOut, "beta_eff_out", sizesFor({shape.hv, shape.tokens}), at::kFloat);
    }
    auto out = matrix({shape.tokens, shape.hv, DIM});
    auto final = storeFinal ? at::empty(stateShape, q.options().dtype(at::kFloat)) : at::Tensor{};
    auto gk = matrix({shape.hv, shape.tokens, DIM}, at::kFloat);
    auto aqk = matrix({shape.hv, shape.tokens, CHUNK});
    auto akk = at::empty_like(aqk);
    auto w = matrix({shape.hv, shape.tokens, DIM});
    auto u = at::empty_like(w);
    auto qg = save || exportAux ? at::empty_like(w) : at::Tensor{};
    auto kg = at::empty_like(w);
    auto vNew = at::empty_like(w);
    auto h = matrix({shape.chunks, shape.hv, DIM, DIM});

    if (!q.is_meta()) {
        LaunchPlan plan{};
        FusedTiling fused{};
        fused.safeGate = safeGate;
        auto &p = plan.prepare;
        auto &r = plan.recurrent;
        p.tiling.scale = scale;
        p.tiling.epsilon = epsilon;
        p.tiling.useExp2 = useExp2;
        p.tiling.normMode = normalize ? CHUNK_KDA_FWD_PREPARE_NORM_L2 : CHUNK_KDA_FWD_PREPARE_NORM_IDENTITY;
        p.tiling.betaMode = !sigmoid ? CHUNK_KDA_FWD_PREPARE_BETA_RAW :
                            allowNeg ? CHUNK_KDA_FWD_PREPARE_BETA_TWO_SIGMOID : CHUNK_KDA_FWD_PREPARE_BETA_SIGMOID;
        p.tiling.lowerBound = lower;
        p.tiling.hasDtBias = dtBias.has_value();
        p.tiling.gateMode = !useGate ? CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP :
                            safeGate ? CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID : CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS;
        p.tiling.outputMode = save || exportAux ? CHUNK_KDA_FWD_PREPARE_OUTPUT_SAVE :
                                                CHUNK_KDA_FWD_PREPARE_OUTPUT_FORWARD;
        plan.gateFp32 = g.scalar_type() == at::kFloat;
        plan.betaFp32 = beta.scalar_type() == at::kFloat;
        r.tiling.useInitialState = initial.has_value();
        r.tiling.storeFinalState = storeFinal;
        const auto bytes = BuildSchedule(shape, plan, single ? &fused : nullptr);
        // On A2 the no-state FwdH specialization can lose a chunk when neither
        // end of a chain has a state tensor. Complete the last update into scratch.
        // Finalize runs afterwards on the same stream and overwrites all of out.
        if (!single && plan.arch22 && !initial && !storeFinal) {
            r.tiling.storeFinalState = true;
            const size_t stateBytes = shape.sequences * shape.hv * DIM * DIM * sizeof(float);
            final = out.nbytes() >= stateBytes ? out : at::empty(stateShape, q.options().dtype(at::kFloat));
        }
        auto workspace = at::empty({static_cast<int64_t>(bytes)}, q.options().dtype(at::kByte));
        auto metadata = CopyMetadata(shape, plan, q.device());
        const bool aux = exportAux || (!single && save && plan.arch22);
        auto qgScaled = single ? at::Tensor{} : at::empty_like(w);
        const auto saved = [&](const OptionalTensor &slot, std::initializer_list<int64_t> dims,
                               at::ScalarType dtype) {
            return slot ? *slot : aux ? matrix(dims, dtype) : at::Tensor{};
        };
        auto qHat = saved(qHatOut, {shape.hk, shape.tokens, DIM}, at::kBFloat16);
        auto kHat = saved(kHatOut, {shape.hk, shape.tokens, DIM}, at::kBFloat16);
        auto qRstd = saved(qRstdOut, {shape.hk, shape.tokens}, at::kFloat);
        auto kRstd = saved(kRstdOut, {shape.hk, shape.tokens}, at::kFloat);
        auto betaEff = saved(betaEffOut, {shape.hv, shape.tokens}, at::kFloat);
        auto state = initial ? initial->contiguous() : at::Tensor{};
        if (single && stateVFirst && initial) {
            state = state.transpose(-1, -2).contiguous();
        }

        // The fused kernel always consumes head-major beta. It reads BSND
        // matrices directly, but packed TND is lowered to NTD as in ACLNN.
        const auto fusedInput = [single, &shape](const at::Tensor &x) {
            return (single && shape.packed && shape.sequenceMajor ? x.transpose(0, 1) : x).contiguous();
        };
        const auto qIn = fusedInput(q);
        const auto kIn = fusedInput(k);
        const auto vIn = fusedInput(v);
        const auto gIn = fusedInput(g);
        const auto betaIn = (single && shape.sequenceMajor ? beta.transpose(-1, -2) : beta).contiguous();
        const auto logIn = aLog ? aLog->contiguous() : at::Tensor{};
        const auto biasIn = dtBias ? dtBias->contiguous() : at::Tensor{};
        p.q = Ptr(qIn);
        p.k = Ptr(kIn);
        p.v = Ptr(vIn);
        p.rawGate = Ptr(gIn);
        p.beta = Ptr(betaIn);
        p.aLog = Ptr(logIn);
        p.dtBias = Ptr(biasIn);
        p.gk = Ptr(gk);
        p.aqk = Ptr(aqk);
        p.akk = Ptr(akk);
        p.w = Ptr(w);
        p.u = Ptr(u);
        p.qg = Ptr(qg);
        p.kg = Ptr(kg);
        p.qgScaled = Ptr(qgScaled);
        p.qHat = Ptr(qHat);
        p.kHat = Ptr(kHat);
        p.qRstd = Ptr(qRstd);
        p.kRstd = Ptr(kRstd);
        p.betaEff = Ptr(betaEff);
        p.workspace = Ptr(workspace);
        r.k = p.kg;
        r.w = p.w;
        r.u = p.u;
        r.gk = p.gk;
        r.initialState = Ptr(state);
        r.h = Ptr(h);
        r.vNew = Ptr(vNew);
        r.finalState = Ptr(final);
        r.workspace = p.workspace;
        auto &f = plan.finalize;
        f.tiling.stateVFirst = stateVFirst;
        f.qgScaled = p.qgScaled;
        f.aqk = p.aqk;
        f.vNew = r.vNew;
        f.h = r.h;
        f.attnOut = Ptr(out);

        // Keep storage alive while torch_npu queues the launches on the caller's stream.
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        std::vector<at::Tensor> buffers{qIn, kIn, vIn, gIn, betaIn, state, logIn, biasIn,
                                        workspace, metadata, qgScaled, qHat, kHat, qRstd,
                                        kRstd, betaEff, gk, aqk, akk, w, u, qg, kg, vNew, h, final, out};
        auto launch = [plan, stream, single, fused, buffers = std::move(buffers)]() -> int {
            (void)buffers;
            if (single) {
                LaunchFused(plan, fused, stream);
                return 0;
            }
            LaunchPrepare(plan, stream);
            LaunchRecurrent(plan, stream);
            LaunchFinalize(plan, stream);
            return 0;
        };
        at_npu::native::OpCommand::RunOpApi("ChunkKdaFwd", launch);
        if (single && stateVFirst) {
            if (storeFinal) {
                final = final.transpose(-1, -2).contiguous();
            }
            if (save || returnStates) {
                h = h.transpose(-1, -2).contiguous();
            }
        }
    }
    return {out, storeFinal ? OptionalTensor(final) : c10::nullopt, !useGate || save ? OptionalTensor(gk) : c10::nullopt,
            aqk, akk, save ? OptionalTensor(w) : c10::nullopt, save ? OptionalTensor(u) : c10::nullopt,
            save ? OptionalTensor(qg) : c10::nullopt, save ? OptionalTensor(kg) : c10::nullopt,
            save ? OptionalTensor(vNew) : c10::nullopt, save || returnStates ? OptionalTensor(h) : c10::nullopt, initial};
}

} // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("chunk_kda_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, float scale, int chunk_size=64, "
          "*, str layout='BSND', Tensor(a)? initial_state=None, bool output_final_state=False, "
          "int[]? cu_seqlens=None, int[]? chunk_indices=None, bool safe_gate=False, float? lower_bound=None, "
          "bool use_gate_in_kernel=False, Tensor? A_log=None, Tensor? dt_bias=None, bool disable_recompute=False, "
          "bool return_intermediate_states=False, bool state_v_first=False, float? epsilon=1e-6, "
          "bool use_qk_l2norm_in_kernel=False, bool use_beta_sigmoid_in_kernel=False, "
          "bool allow_neg_eigval=False, bool? use_exp2=True, Tensor(b!)? q_hat_out=None, "
          "Tensor(c!)? k_hat_out=None, Tensor(d!)? q_rstd_out=None, Tensor(e!)? k_rstd_out=None, "
          "Tensor(f!)? beta_eff_out=None) "
          "-> (Tensor, Tensor?, Tensor?, Tensor, Tensor, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor(a)?)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("chunk_kda_fwd", ChunkKdaFwd);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_kda_fwd", ChunkKdaFwd);
}

} // namespace ascend_ops::ChunkKdaFwdDirect
