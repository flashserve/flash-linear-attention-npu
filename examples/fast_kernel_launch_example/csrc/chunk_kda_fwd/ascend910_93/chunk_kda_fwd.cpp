/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 *
 * Ascend910B (A2) / Ascend910_93 (A3) direct <<<>>> launcher for three-stage
 * KDA forward: ChunkKdaFwdPrepare + ChunkFwdH + ChunkKdaFwdFinalize.
 * Supports chunk_size=64, K=V=128, BF16 Q/K/V, BF16/FP32 g/beta, GVA,
 * dense and varlen across BNSD/BSND/TND/NTD.
 */

#include "../../chunk_gated_delta_rule_bwd/chunk_gated_delta_rule_bwd_direct.h"

#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_output_mask.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_tiling_processor.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_policy.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_vector.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_cube.h"

#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_host/chunk_kda_fwd_finalize_tiling_processor.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace ascend_ops::ChunkKdaFwdDirect {
namespace {

using at::Tensor;
using gdn::Buffers;
using gdn::Dispatch;
using gdn::Ints;
using gdn::OptionalTensor;
using gdn::Platform;
using gdn::Ptr;
using gdn::Shape;
using gdn::Stage;

constexpr int64_t KDA_CHUNK_SIZE = 64;
constexpr int64_t KDA_HEAD_DIM = 128;
constexpr uint64_t FINALIZE_A2A3_HEAD_GROUP_SIZE = 1;

using DirectReturn = std::tuple<
    Tensor, OptionalTensor, OptionalTensor, OptionalTensor,
    OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor,
    OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor>;

template <uint32_t Norm, uint32_t Gate, class GateT, class BetaT>
__global__ __aicore__ void PrepareKernel(KdaPrepare::PrepareKernelArgs input)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    KdaPrepare::PrepareKernelArgs args = input;
    AscendC::SetSysWorkspaceForce(input.workspace);
    args.workspace = AscendC::GetUserWorkspace(input.workspace);
    if (args.workspace == nullptr) {
        return;
    }
    KdaPrepare::Arch22::Run<Norm, Gate, GateT, BetaT>(args);
}

__global__ __aicore__ void FinalizeKernel(KdaFinalize::FinalizeArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    KdaFinalize::DispatchFinalize<false>(args);
}

template <uint32_t Norm, uint32_t Gate>
void LaunchPrepareByDtype(bool fp32GateBeta, uint32_t blocks, aclrtStream stream,
                          const KdaPrepare::PrepareKernelArgs &args)
{
    if (fp32GateBeta) {
        PrepareKernel<Norm, Gate, float, float><<<blocks, nullptr, stream>>>(args);
    } else {
        PrepareKernel<Norm, Gate, bfloat16_t, bfloat16_t><<<blocks, nullptr, stream>>>(args);
    }
}

void LaunchPrepare(uint32_t normMode, uint32_t gateMode, bool fp32GateBeta,
                   uint32_t blocks, aclrtStream stream,
                   const KdaPrepare::PrepareKernelArgs &args)
{
    if (normMode == CHUNK_KDA_FWD_PREPARE_NORM_IDENTITY) {
        if (gateMode == CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP) {
            LaunchPrepareByDtype<CHUNK_KDA_FWD_PREPARE_NORM_IDENTITY,
                                 CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP>(fp32GateBeta, blocks, stream, args);
        } else if (gateMode == CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS) {
            LaunchPrepareByDtype<CHUNK_KDA_FWD_PREPARE_NORM_IDENTITY,
                                 CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS>(fp32GateBeta, blocks, stream, args);
        } else {
            LaunchPrepareByDtype<CHUNK_KDA_FWD_PREPARE_NORM_IDENTITY,
                                 CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID>(fp32GateBeta, blocks, stream, args);
        }
    } else {
        if (gateMode == CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP) {
            LaunchPrepareByDtype<CHUNK_KDA_FWD_PREPARE_NORM_L2,
                                 CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP>(fp32GateBeta, blocks, stream, args);
        } else if (gateMode == CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS) {
            LaunchPrepareByDtype<CHUNK_KDA_FWD_PREPARE_NORM_L2,
                                 CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS>(fp32GateBeta, blocks, stream, args);
        } else {
            LaunchPrepareByDtype<CHUNK_KDA_FWD_PREPARE_NORM_L2,
                                 CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID>(fp32GateBeta, blocks, stream, args);
        }
    }
}

struct KdaFwdInfo {
    bool packed = false;
    bool seqMajor = false;
    bool isVarlen = false;
    int64_t batch = 1;
    int64_t seqlen = 0;
    int64_t hk = 0;
    int64_t hv = 0;
    int64_t seqNum = 1;
    int64_t totalChunks = 0;
};

KdaFwdInfo ValidateInputs(
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g, const Tensor &beta,
    double scale, int64_t chunkSize, const OptionalTensor &initialState, bool outputFinalState,
    bool safeGate, const OptionalTensor &aLog, const OptionalTensor &dtBias, double lowerBound,
    const std::string &layout, Ints cuSeqlens, Ints chunkIndices, bool useGateInKernel,
    bool stateVFirst, double epsilon, bool checkDevice)
{
    TORCH_CHECK(chunkSize == KDA_CHUNK_SIZE,
                "chunk_kda_fwd_direct (A2/A3): three-stage path requires chunk_size=64, got ", chunkSize);
    TORCH_CHECK(std::isfinite(scale) && std::isfinite(static_cast<float>(scale)),
                "chunk_kda_fwd_direct (A2/A3): scale must be finite");
    TORCH_CHECK(std::isfinite(epsilon) && epsilon > 0.0,
                "chunk_kda_fwd_direct (A2/A3): epsilon must be positive and finite");
    TORCH_CHECK(std::isfinite(lowerBound),
                "chunk_kda_fwd_direct (A2/A3): lower_bound must be finite");
    if (safeGate) {
        TORCH_CHECK(lowerBound >= -5.0 && static_cast<float>(lowerBound) < 0.0F,
                    "chunk_kda_fwd_direct (A2/A3): safe_gate=True requires lower_bound in [-5, 0)");
    }
    if (!useGateInKernel) {
        TORCH_CHECK(!aLog.has_value() && !dtBias.has_value() && !safeGate,
                    "chunk_kda_fwd_direct (A2/A3): use_gate_in_kernel=False requires "
                    "A_log=None, dt_bias=None and safe_gate=False");
    } else {
        TORCH_CHECK(aLog.has_value(),
                    "chunk_kda_fwd_direct (A2/A3): use_gate_in_kernel=True requires A_log");
    }
    TORCH_CHECK(layout == "BNSD" || layout == "BSND" || layout == "NTD" || layout == "TND",
                "chunk_kda_fwd_direct (A2/A3): layout must be BNSD, BSND, NTD or TND, got ", layout);

    if (checkDevice) {
        TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1,
                    "chunk_kda_fwd_direct (A2/A3): inputs must be NPU tensors");
        for (const auto *t : {&k, &v, &g, &beta}) {
            TORCH_CHECK(t->device() == q.device(),
                        "chunk_kda_fwd_direct (A2/A3): all inputs must be on the same NPU");
        }
        if (aLog) TORCH_CHECK(aLog->device() == q.device(), "A_log device mismatch");
        if (dtBias) TORCH_CHECK(dtBias->device() == q.device(), "dt_bias device mismatch");
        if (initialState) TORCH_CHECK(initialState->device() == q.device(), "initial_state device mismatch");
    }

    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
                v.scalar_type() == at::kBFloat16,
                "chunk_kda_fwd_direct (A2/A3): q/k/v must be bfloat16");
    TORCH_CHECK((g.scalar_type() == at::kBFloat16 || g.scalar_type() == at::kFloat) &&
                (beta.scalar_type() == at::kBFloat16 || beta.scalar_type() == at::kFloat),
                "chunk_kda_fwd_direct (A2/A3): g and beta must be bfloat16 or float32");

    KdaFwdInfo info{};
    info.packed = (layout == "NTD" || layout == "TND");
    info.seqMajor = (layout == "BSND" || layout == "TND");
    info.isVarlen = cuSeqlens.has_value() && !cuSeqlens->empty();
    const int64_t expectedRank = info.packed ? 3 : 4;
    const int64_t expectedBetaRank = info.packed ? 2 : 3;
    TORCH_CHECK(q.dim() == expectedRank && k.dim() == expectedRank &&
                v.dim() == expectedRank && g.dim() == expectedRank &&
                beta.dim() == expectedBetaRank,
                "chunk_kda_fwd_direct (A2/A3): input ranks do not match layout ", layout);
    TORCH_CHECK(k.sizes() == q.sizes(), "chunk_kda_fwd_direct (A2/A3): q and k shapes must match");

    if (layout == "TND") {
        info.batch = 1;
        info.seqlen = q.size(0);
        info.hk = q.size(1);
        info.hv = v.size(1);
        TORCH_CHECK(q.size(2) == KDA_HEAD_DIM && v.size(2) == KDA_HEAD_DIM, "K and V must be 128");
        TORCH_CHECK(v.sizes() == at::IntArrayRef({info.seqlen, info.hv, KDA_HEAD_DIM}) &&
                    g.sizes() == at::IntArrayRef({info.seqlen, info.hv, KDA_HEAD_DIM}) &&
                    beta.sizes() == at::IntArrayRef({info.seqlen, info.hv}),
                    "TND v/g/beta shape mismatch");
    } else if (layout == "NTD") {
        info.batch = 1;
        info.hk = q.size(0);
        info.seqlen = q.size(1);
        info.hv = v.size(0);
        TORCH_CHECK(q.size(2) == KDA_HEAD_DIM && v.size(2) == KDA_HEAD_DIM, "K and V must be 128");
        TORCH_CHECK(v.sizes() == at::IntArrayRef({info.hv, info.seqlen, KDA_HEAD_DIM}) &&
                    g.sizes() == at::IntArrayRef({info.hv, info.seqlen, KDA_HEAD_DIM}) &&
                    beta.sizes() == at::IntArrayRef({info.hv, info.seqlen}),
                    "NTD v/g/beta shape mismatch");
    } else if (layout == "BSND") {
        info.batch = q.size(0);
        info.seqlen = q.size(1);
        info.hk = q.size(2);
        info.hv = v.size(2);
        TORCH_CHECK(q.size(3) == KDA_HEAD_DIM && v.size(3) == KDA_HEAD_DIM, "K and V must be 128");
        TORCH_CHECK(v.sizes() == at::IntArrayRef({info.batch, info.seqlen, info.hv, KDA_HEAD_DIM}) &&
                    g.sizes() == at::IntArrayRef({info.batch, info.seqlen, info.hv, KDA_HEAD_DIM}) &&
                    beta.sizes() == at::IntArrayRef({info.batch, info.seqlen, info.hv}),
                    "BSND v/g/beta shape mismatch");
    } else {
        info.batch = q.size(0);
        info.hk = q.size(1);
        info.seqlen = q.size(2);
        info.hv = v.size(1);
        TORCH_CHECK(q.size(3) == KDA_HEAD_DIM && v.size(3) == KDA_HEAD_DIM, "K and V must be 128");
        TORCH_CHECK(v.sizes() == at::IntArrayRef({info.batch, info.hv, info.seqlen, KDA_HEAD_DIM}) &&
                    g.sizes() == at::IntArrayRef({info.batch, info.hv, info.seqlen, KDA_HEAD_DIM}) &&
                    beta.sizes() == at::IntArrayRef({info.batch, info.hv, info.seqlen}),
                    "BNSD v/g/beta shape mismatch");
    }

    TORCH_CHECK(info.batch > 0 && info.seqlen > 0 && info.hk > 0 && info.hv >= info.hk &&
                info.hv % info.hk == 0,
                "chunk_kda_fwd_direct (A2/A3): invalid B/T/HK/HV dimensions");
    if (aLog) {
        TORCH_CHECK(aLog->scalar_type() == at::kFloat && aLog->dim() == 1 && aLog->size(0) == info.hv,
                    "chunk_kda_fwd_direct (A2/A3): A_log must be FP32 [HV]");
    }
    if (dtBias) {
        TORCH_CHECK(dtBias->scalar_type() == at::kFloat &&
                    ((dtBias->dim() == 1 && dtBias->size(0) == info.hv * KDA_HEAD_DIM) ||
                     (dtBias->dim() == 2 && dtBias->size(0) == info.hv && dtBias->size(1) == KDA_HEAD_DIM)),
                    "chunk_kda_fwd_direct (A2/A3): dt_bias must be FP32 [HV*128] or [HV, 128]");
    }

    if (info.isVarlen) {
        TORCH_CHECK(info.packed || info.batch == 1, "rank-4 varlen requires B=1");
        const auto &cu = *cuSeqlens;
        TORCH_CHECK(cu.size() >= 2 && cu.front() == 0 && cu.back() == info.seqlen,
                    "invalid cu_seqlens");
        info.seqNum = static_cast<int64_t>(cu.size()) - 1;
        int64_t totalChunks = 0;
        for (int64_t i = 0; i < info.seqNum; ++i) {
            TORCH_CHECK(cu[i] < cu[i + 1],
                        "chunk_kda_fwd_direct (A2/A3): varlen cu_seqlens must be strictly increasing");
            totalChunks += (cu[i + 1] - cu[i] + KDA_CHUNK_SIZE - 1) / KDA_CHUNK_SIZE;
        }
        info.totalChunks = totalChunks;
    } else {
        TORCH_CHECK(!chunkIndices.has_value() || chunkIndices->empty(),
                    "chunk_indices requires cu_seqlens");
        info.seqNum = info.batch;
        info.totalChunks = (info.seqlen + KDA_CHUNK_SIZE - 1) / KDA_CHUNK_SIZE;
    }

    if (initialState) {
        TORCH_CHECK(initialState->scalar_type() == at::kFloat || initialState->scalar_type() == at::kBFloat16,
                    "initial_state must be float32 or bfloat16");
        TORCH_CHECK(initialState->sizes() == at::IntArrayRef({info.seqNum, info.hv, KDA_HEAD_DIM, KDA_HEAD_DIM}),
                    "initial_state shape mismatch");
    }
    (void)outputFinalState;
    (void)stateVFirst;
    return info;
}

DirectReturn ChunkKdaFwdDirect(
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g,
    const Tensor &beta, double scale, int64_t chunkSize,
    const OptionalTensor &initialState, bool outputFinalState, bool safeGate,
    const OptionalTensor &aLog, const OptionalTensor &dtBias, double lowerBound,
    const std::string &layout, Ints cuSeqlens, Ints chunkIndices,
    bool useGateInKernel, bool disableRecompute, bool returnIntermediateStates,
    bool stateVFirst, double epsilon, bool useQkL2normInKernel,
    bool useBetaSigmoidInKernel)
{
    const c10::OptionalDeviceGuard guard(q.device());
    const bool isMeta = q.is_meta();
    const auto info = ValidateInputs(
        q, k, v, g, beta, scale, chunkSize, initialState, outputFinalState, safeGate,
        aLog, dtBias, lowerBound, layout, cuSeqlens, chunkIndices, useGateInKernel,
        stateVFirst, epsilon, /*checkDevice=*/!isMeta);

    auto empty = [&](at::IntArrayRef dims, at::ScalarType dtype) {
        return at::empty(dims, q.options().dtype(dtype));
    };

    const std::vector<int64_t> attnDims = info.packed
        ? std::vector<int64_t>{info.seqlen, info.hv, KDA_HEAD_DIM}
        : std::vector<int64_t>{info.batch, info.seqlen, info.hv, KDA_HEAD_DIM};
    const std::vector<int64_t> headMatDims = info.packed
        ? std::vector<int64_t>{info.hv, info.seqlen, KDA_HEAD_DIM}
        : std::vector<int64_t>{info.batch, info.hv, info.seqlen, KDA_HEAD_DIM};
    const std::vector<int64_t> headAqkDims = info.packed
        ? std::vector<int64_t>{info.hv, info.seqlen, KDA_CHUNK_SIZE}
        : std::vector<int64_t>{info.batch, info.hv, info.seqlen, KDA_CHUNK_SIZE};
    const std::vector<int64_t> stateDims = info.packed
        ? std::vector<int64_t>{info.totalChunks, info.hv, KDA_HEAD_DIM, KDA_HEAD_DIM}
        : std::vector<int64_t>{info.batch, info.totalChunks, info.hv, KDA_HEAD_DIM, KDA_HEAD_DIM};
    const std::vector<int64_t> finalDims{info.seqNum, info.hv, KDA_HEAD_DIM, KDA_HEAD_DIM};

    const bool exportGk = !useGateInKernel || disableRecompute;
    const bool exportH = disableRecompute || returnIntermediateStates;

    if (isMeta) {
        return {
            empty(attnDims, at::kBFloat16),
            outputFinalState ? OptionalTensor(empty(finalDims, at::kFloat)) : c10::nullopt,
            exportGk ? OptionalTensor(empty(headMatDims, at::kFloat)) : c10::nullopt,
            OptionalTensor(empty(headAqkDims, at::kBFloat16)),
            OptionalTensor(empty(headAqkDims, at::kBFloat16)),
            disableRecompute ? OptionalTensor(empty(headMatDims, at::kBFloat16)) : c10::nullopt,
            disableRecompute ? OptionalTensor(empty(headMatDims, at::kBFloat16)) : c10::nullopt,
            disableRecompute ? OptionalTensor(empty(headMatDims, at::kBFloat16)) : c10::nullopt,
            disableRecompute ? OptionalTensor(empty(headMatDims, at::kBFloat16)) : c10::nullopt,
            disableRecompute ? OptionalTensor(empty(headMatDims, at::kBFloat16)) : c10::nullopt,
            exportH ? OptionalTensor(empty(stateDims, at::kBFloat16)) : c10::nullopt,
            initialState,
        };
    }

    const Platform p;
    TORCH_CHECK(p.arch22, "chunk_kda_fwd_direct (A2/A3): requires DAV_2201 (Ascend910B / Ascend910_93)");

    const Tensor qCont = q.contiguous();
    const Tensor kCont = k.contiguous();
    const Tensor vCont = v.contiguous();
    const bool fp32GateBeta = (g.scalar_type() == at::kFloat) || (beta.scalar_type() == at::kFloat);
    const Tensor gCont = (fp32GateBeta && g.scalar_type() != at::kFloat)
        ? g.to(at::kFloat).contiguous() : g.contiguous();
    const Tensor betaCont = (fp32GateBeta && beta.scalar_type() != at::kFloat)
        ? beta.to(at::kFloat).contiguous() : beta.contiguous();
    const Tensor aLogCont = aLog ? aLog->contiguous() : Tensor{};
    const Tensor dtBiasCont = dtBias ? dtBias->contiguous().reshape({info.hv * KDA_HEAD_DIM}) : Tensor{};
    const Tensor initCont = initialState ? initialState->contiguous() : Tensor{};

    // Stage 1 outputs.
    Tensor gk = empty(headMatDims, at::kFloat);
    Tensor aqk = empty(headAqkDims, at::kBFloat16);
    Tensor akk = empty(headAqkDims, at::kBFloat16);
    Tensor w = empty(headMatDims, at::kBFloat16);
    Tensor u = empty(headMatDims, at::kBFloat16);
    Tensor kg = empty(headMatDims, at::kBFloat16);
    Tensor qgScaled = empty(headMatDims, at::kBFloat16);
    Tensor qg, qHat, kHat, qRstd, kRstd, betaEff;
    const uint32_t outputMode = disableRecompute
        ? CHUNK_KDA_FWD_PREPARE_OUTPUT_SAVE : CHUNK_KDA_FWD_PREPARE_OUTPUT_FORWARD;
    if (disableRecompute) {
        const std::vector<int64_t> qkMatDims = info.packed
            ? std::vector<int64_t>{info.hk, info.seqlen, KDA_HEAD_DIM}
            : std::vector<int64_t>{info.batch, info.hk, info.seqlen, KDA_HEAD_DIM};
        const std::vector<int64_t> qkScalarDims = info.packed
            ? std::vector<int64_t>{info.hk, info.seqlen}
            : std::vector<int64_t>{info.batch, info.hk, info.seqlen};
        const std::vector<int64_t> vScalarDims = info.packed
            ? std::vector<int64_t>{info.hv, info.seqlen}
            : std::vector<int64_t>{info.batch, info.hv, info.seqlen};
        qg = empty(headMatDims, at::kBFloat16);
        qHat = empty(qkMatDims, at::kBFloat16);
        kHat = empty(qkMatDims, at::kBFloat16);
        qRstd = empty(qkScalarDims, at::kFloat);
        kRstd = empty(qkScalarDims, at::kFloat);
        betaEff = empty(vScalarDims, at::kFloat);
    }

    // Stage 2 outputs.
    Tensor h = empty(stateDims, at::kBFloat16);
    Tensor vNew = empty(headMatDims, at::kBFloat16);
    Tensor finalState = outputFinalState ? empty(finalDims, at::kFloat) : Tensor{};

    // Stage 3 output: when !disableRecompute, w is dead after FwdH and never read
    // by Finalize, so attnOut reuses w's buffer directly on the same FIFO stream.
    Tensor attnOut = disableRecompute ? empty(attnDims, at::kBFloat16) : w.view(attnDims);

    // Zero-copy 4D head-major views for Stage 2 (ChunkFwdH expects 4D BNSD with HK=HV).
    auto head4 = [packed = info.packed](const Tensor &x) { return packed ? x.unsqueeze(0) : x; };
    const Tensor kg4 = head4(kg);
    const Tensor w4 = head4(w);
    const Tensor u4 = head4(u);
    const Tensor gk4 = head4(gk);
    const Tensor h5 = info.packed ? h.unsqueeze(0) : h;
    const Tensor vNew4 = head4(vNew);

    Shape s(kg4, kg4, KDA_CHUNK_SIZE, cuSeqlens, chunkIndices, /*tm=*/false);

    // ---- Stage 1: ChunkKdaFwdPrepare (Arch22) ----
    optiling::ChunkKdaFwdPrepareScheduleContext prepCtx{};
    prepCtx.batch = static_cast<uint64_t>(info.batch);
    prepCtx.qkHeadNum = static_cast<uint64_t>(info.hk);
    prepCtx.valueHeadNum = static_cast<uint64_t>(info.hv);
    prepCtx.chunksPerSequence = static_cast<uint64_t>(info.totalChunks);
    prepCtx.totalVarLenChunks = static_cast<uint64_t>(info.totalChunks);
    prepCtx.aicCoreNum = p.cores;
    prepCtx.libApiWorkspaceBytes = p.systemBytes;
    prepCtx.isVarLen = info.isVarlen;
    prepCtx.isArch22 = true;
    prepCtx.isArch92 = false;
    optiling::ChunkKdaFwdPrepareSchedule prepSchedule{};
    TORCH_CHECK(optiling::ChunkKdaFwdPrepareTilingProcessor(prepCtx).Process(prepSchedule),
                "chunk_kda_fwd_direct (A2/A3): ChunkKdaFwdPrepare tiling failed");

    const uint32_t normMode = useQkL2normInKernel
        ? CHUNK_KDA_FWD_PREPARE_NORM_L2 : CHUNK_KDA_FWD_PREPARE_NORM_IDENTITY;
    const uint32_t betaMode = useBetaSigmoidInKernel
        ? CHUNK_KDA_FWD_PREPARE_BETA_SIGMOID : CHUNK_KDA_FWD_PREPARE_BETA_RAW;
    const uint32_t gateMode = !useGateInKernel
        ? CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP
        : (safeGate ? CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID
                    : CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS);

    KdaPrepare::PrepareKernelArgs prepArgs{};
    prepArgs.q = (GM_ADDR)Ptr(qCont);
    prepArgs.k = (GM_ADDR)Ptr(kCont);
    prepArgs.v = (GM_ADDR)Ptr(vCont);
    prepArgs.rawGate = (GM_ADDR)Ptr(gCont);
    prepArgs.beta = (GM_ADDR)Ptr(betaCont);
    prepArgs.aLog = (GM_ADDR)Ptr(aLogCont);
    prepArgs.dtBias = (GM_ADDR)Ptr(dtBiasCont);
    prepArgs.gk = (GM_ADDR)Ptr(gk);
    prepArgs.aqk = (GM_ADDR)Ptr(aqk);
    prepArgs.akk = (GM_ADDR)Ptr(akk);
    prepArgs.w = (GM_ADDR)Ptr(w);
    prepArgs.u = (GM_ADDR)Ptr(u);
    prepArgs.qg = (GM_ADDR)Ptr(qg);
    prepArgs.kg = (GM_ADDR)Ptr(kg);
    prepArgs.qgScaled = (GM_ADDR)Ptr(qgScaled);
    prepArgs.qHat = (GM_ADDR)Ptr(qHat);
    prepArgs.kHat = (GM_ADDR)Ptr(kHat);
    prepArgs.qRstd = (GM_ADDR)Ptr(qRstd);
    prepArgs.kRstd = (GM_ADDR)Ptr(kRstd);
    prepArgs.betaEff = (GM_ADDR)Ptr(betaEff);
    prepArgs.tiling.batch = static_cast<uint32_t>(info.batch);
    prepArgs.tiling.seqNum = static_cast<uint32_t>(info.seqNum);
    prepArgs.tiling.seqLen = static_cast<uint32_t>(info.seqlen);
    prepArgs.tiling.qkHeadNum = static_cast<uint32_t>(info.hk);
    prepArgs.tiling.valueHeadNum = static_cast<uint32_t>(info.hv);
    prepArgs.tiling.totalChunks = static_cast<uint32_t>(info.totalChunks);
    prepArgs.tiling.usedCoreNum = prepSchedule.usedCoreNum;
    prepArgs.tiling.headsPerPartition = prepSchedule.headsPerPartition;
    prepArgs.tiling.epsilon = static_cast<float>(epsilon);
    prepArgs.tiling.lowerBound = static_cast<float>(lowerBound);
    prepArgs.tiling.scale = static_cast<float>(scale);
    prepArgs.tiling.isVarLen = info.isVarlen;
    prepArgs.tiling.inputSequenceMajor = info.seqMajor;
    prepArgs.tiling.hasDtBias = dtBias.has_value();
    prepArgs.tiling.normMode = normMode;
    prepArgs.tiling.betaMode = betaMode;
    prepArgs.tiling.gateMode = gateMode;
    prepArgs.tiling.outputMode = outputMode;
    prepArgs.tiling.pipelineVariant = 0U;
    prepArgs.tiling.useExp2 = true;

    Stage stagePrepare{
        static_cast<size_t>(prepSchedule.workspaceBytes),
        [prepArgs, normMode, gateMode, fp32GateBeta,
         blocks = prepSchedule.usedCoreNum](const Buffers &buf) mutable {
            prepArgs.cuSeqlens = (GM_ADDR)buf.cu;
            prepArgs.chunkIndices = (GM_ADDR)buf.indices;
            prepArgs.workspace = (GM_ADDR)buf.workspace;
            LaunchPrepare(normMode, gateMode, fp32GateBeta, blocks, buf.stream, prepArgs);
        }};

    // ---- Stage 2: ChunkFwdH ----
    Stage stageFwdH = gdn::FwdH(
        s, p, kg4, w4, u4, gk4, initCont, h5, vNew4, finalState,
        /*useExp2=*/true, stateVFirst);

    // ---- Stage 3: ChunkKdaFwdFinalize (Arch22) ----
    optiling::ChunkKdaFwdFinalizeScheduleContext finCtx{};
    finCtx.batch = static_cast<uint64_t>(info.batch);
    finCtx.valueHeadNum = static_cast<uint64_t>(info.hv);
    finCtx.chunksPerSequence = static_cast<uint64_t>(info.totalChunks);
    finCtx.totalVarLenChunks = static_cast<uint64_t>(info.totalChunks);
    finCtx.aicCoreNum = p.cores;
    finCtx.libApiWorkspaceBytes = p.systemBytes;
    finCtx.headGroupSize = FINALIZE_A2A3_HEAD_GROUP_SIZE;
    finCtx.isVarLen = info.isVarlen;
    optiling::ChunkKdaFwdFinalizeSchedule finSchedule{};
    TORCH_CHECK(optiling::ChunkKdaFwdFinalizeTilingProcessor(finCtx).Process(finSchedule),
                "chunk_kda_fwd_direct (A2/A3): ChunkKdaFwdFinalize tiling failed");

    KdaFinalize::FinalizeArgs finArgs{};
    finArgs.qgScaled = (GM_ADDR)Ptr(qgScaled);
    finArgs.aqk = (GM_ADDR)Ptr(aqk);
    finArgs.vNew = (GM_ADDR)Ptr(vNew);
    finArgs.h = (GM_ADDR)Ptr(h);
    finArgs.attnOut = (GM_ADDR)Ptr(attnOut);
    finArgs.tiling.batch = static_cast<uint32_t>(info.batch);
    finArgs.tiling.seqNum = static_cast<uint32_t>(info.seqNum);
    finArgs.tiling.seqLen = static_cast<uint32_t>(info.seqlen);
    finArgs.tiling.valueHeadNum = static_cast<uint32_t>(info.hv);
    finArgs.tiling.totalChunks = static_cast<uint32_t>(info.totalChunks);
    finArgs.tiling.usedCoreNum = finSchedule.usedCoreNum;
    finArgs.tiling.headsPerPartition = finSchedule.headsPerPartition;
    finArgs.tiling.isVarLen = info.isVarlen;
    finArgs.tiling.outputSequenceMajor = true;
    finArgs.tiling.stateVFirst = stateVFirst;

    Stage stageFinalize{
        static_cast<size_t>(finSchedule.workspaceBytes),
        [finArgs, blocks = finSchedule.usedCoreNum](const Buffers &buf) mutable {
            finArgs.cuSeqlens = (GM_ADDR)buf.cu;
            finArgs.chunkIndices = (GM_ADDR)buf.indices;
            FinalizeKernel<<<blocks, nullptr, buf.stream>>>(finArgs);
        }};

    std::vector<Stage> stages;
    stages.reserve(3);
    stages.push_back(std::move(stagePrepare));
    stages.push_back(std::move(stageFwdH));
    stages.push_back(std::move(stageFinalize));
    gdn::Run("ChunkKdaFwdDirect", qCont, s, std::move(stages));

    return {
        attnOut,
        outputFinalState ? OptionalTensor(finalState) : c10::nullopt,
        exportGk ? OptionalTensor(gk) : c10::nullopt,
        OptionalTensor(aqk),
        OptionalTensor(akk),
        disableRecompute ? OptionalTensor(w) : c10::nullopt,
        disableRecompute ? OptionalTensor(u) : c10::nullopt,
        disableRecompute ? OptionalTensor(qg) : c10::nullopt,
        disableRecompute ? OptionalTensor(kg) : c10::nullopt,
        disableRecompute ? OptionalTensor(vNew) : c10::nullopt,
        exportH ? OptionalTensor(h) : c10::nullopt,
        initialState,
    };
}

} // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("chunk_kda_fwd_direct(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
          "float scale, int chunk_size=64, *, Tensor? initial_state=None, "
          "bool output_final_state=True, bool safe_gate=False, "
          "Tensor? A_log=None, Tensor? dt_bias=None, float lower_bound=-5.0, "
          "str layout=\"BNSD\", int[]? cu_seqlens=None, int[]? chunk_indices=None, "
          "bool use_gate_in_kernel=False, bool disable_recompute=False, "
          "bool return_intermediate_states=False, bool state_v_first=False, "
          "float epsilon=1e-6, bool use_qk_l2norm_in_kernel=False, "
          "bool use_beta_sigmoid_in_kernel=False) "
          "-> (Tensor, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("chunk_kda_fwd_direct", ChunkKdaFwdDirect);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_kda_fwd_direct", ChunkKdaFwdDirect);
}

} // namespace ascend_ops::ChunkKdaFwdDirect
