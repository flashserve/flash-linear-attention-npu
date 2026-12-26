/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 *
 * Ascend950 (A5) direct <<<>>> launcher for KDA forward.
 * Only supports the fused chunk32 path (fla/ops/ascendc/kda/chunk_kda_fwd_fused).
 * All other scenarios (e.g. chunk_size != 32, three-stage, intermediate export)
 * are explicitly rejected.
 */

#include <ATen/ATen.h>
#include <acl/acl.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch35/chunk_kda_fwd_fused/chunk_kda_fwd_32_common.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch35/chunk_kda_fwd_fused/chunk_kda_fwd_32.h"
#endif

namespace ascend_ops::ChunkKdaFwdDirect {
namespace {

constexpr int64_t KDA_FUSED_CHUNK_SIZE = 32;
constexpr int64_t KDA_FUSED_HEAD_DIM = 128;
constexpr int64_t KDA_FUSED_MAX_HEADS = 128;
constexpr uint64_t KDA_FD32_CHUNK_TOKENS = 128;
constexpr float KDA_FD32_FIXED_EPSILON = 1.0e-6F;

uint64_t Fp32BitsToBf16Pattern(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint64_t>(bits >> 16);
}

uint64_t Fp32Bits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint64_t>(bits);
}

__global__ __aicore__ void ChunkKdaFwdFusedDirectKernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR aLogExp, GM_ADDR dtBias, GM_ADDR initialState,
    GM_ADDR cuSeqlens, GM_ADDR attnOut, GM_ADDR finalState,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    KdaForward::Chunk32::Run(
        q, k, v, g, beta, aLogExp, dtBias, initialState, cuSeqlens,
        nullptr, attnOut, finalState, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        workspace, tiling);
#else
    (void)q; (void)k; (void)v; (void)g; (void)beta; (void)aLogExp; (void)dtBias;
    (void)initialState; (void)cuSeqlens; (void)attnOut; (void)finalState;
    (void)workspace; (void)tiling;
#endif
}

struct Kda32ShapeInfo {
    bool isRank3 = false;
    bool isVarlen = false;
    int64_t batch = 1;
    int64_t seqlen = 0;
    int64_t hNum = 0;
    int64_t hvNum = 0;
    int64_t kDim = 0;
    int64_t vDim = 0;
    int64_t seqNum = 1;
};

using DirectReturn = std::tuple<
    at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>, c10::optional<at::Tensor>,
    c10::optional<at::Tensor>, c10::optional<at::Tensor>, c10::optional<at::Tensor>,
    c10::optional<at::Tensor>, c10::optional<at::Tensor>, c10::optional<at::Tensor>,
    c10::optional<at::Tensor>, c10::optional<at::Tensor>>;

Kda32ShapeInfo ValidateInputs(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &g,
    const at::Tensor &beta, double scale, int64_t chunkSize,
    const c10::optional<at::Tensor> &initialState, bool outputFinalState, bool safeGate,
    const c10::optional<at::Tensor> &aLog, const c10::optional<at::Tensor> &dtBias,
    double lowerBound, const std::string &layout, c10::OptionalIntArrayRef cuSeqlens,
    c10::OptionalIntArrayRef chunkIndices, bool useGateInKernel, bool disableRecompute,
    bool returnIntermediateStates, bool stateVFirst, double epsilon,
    bool useQkL2normInKernel, bool useBetaSigmoidInKernel, bool checkDevice)
{
    TORCH_CHECK(chunkSize == KDA_FUSED_CHUNK_SIZE,
                "chunk_kda_fwd_direct (Ascend950): only chunk_kda_fwd_fused (chunk_size=32) is supported, got chunk_size=",
                chunkSize);
    TORCH_CHECK(safeGate,
                "chunk_kda_fwd_direct (Ascend950): chunk_kda_fwd_fused requires safe_gate=True");
    TORCH_CHECK(useGateInKernel,
                "chunk_kda_fwd_direct (Ascend950): chunk_kda_fwd_fused requires use_gate_in_kernel=True");
    TORCH_CHECK(useQkL2normInKernel && useBetaSigmoidInKernel,
                "chunk_kda_fwd_direct (Ascend950): chunk_kda_fwd_fused requires "
                "use_qk_l2norm_in_kernel=True and use_beta_sigmoid_in_kernel=True");
    TORCH_CHECK(!returnIntermediateStates && !disableRecompute,
                "chunk_kda_fwd_direct (Ascend950): chunk_kda_fwd_fused does not export intermediate states "
                "(requires return_intermediate_states=False and disable_recompute=False)");
    TORCH_CHECK(!(stateVFirst && (initialState.has_value() || outputFinalState)),
                "chunk_kda_fwd_direct (Ascend950): chunk_kda_fwd_fused requires state_v_first=False");
    const float epsFp32 = static_cast<float>(epsilon);
    TORCH_CHECK(std::isfinite(epsFp32) && epsFp32 == KDA_FD32_FIXED_EPSILON,
                "chunk_kda_fwd_direct (Ascend950): chunk_kda_fwd_fused requires epsilon=1e-6");
    TORCH_CHECK(std::isfinite(scale),
                "chunk_kda_fwd_direct (Ascend950): scale must be finite");
    TORCH_CHECK(std::isfinite(lowerBound) && lowerBound >= -5.0 && lowerBound < 0.0,
                "chunk_kda_fwd_direct (Ascend950): lower_bound must be finite and in [-5.0, 0.0)");
    TORCH_CHECK(layout == "BSND" || layout == "BNSD" || layout == "TND" || layout == "NTD",
                "chunk_kda_fwd_direct (Ascend950): layout must be BSND, BNSD, TND or NTD, got ", layout);
    TORCH_CHECK(aLog.has_value() && dtBias.has_value(),
                "chunk_kda_fwd_direct (Ascend950): chunk_kda_fwd_fused requires A_log and dt_bias");

    if (checkDevice) {
        TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1,
                    "chunk_kda_fwd_direct (Ascend950): inputs must be NPU tensors");
        for (const auto *t : {&k, &v, &g, &beta, &aLog.value(), &dtBias.value()}) {
            TORCH_CHECK(t->device() == q.device(),
                        "chunk_kda_fwd_direct (Ascend950): all inputs must be on the same NPU");
        }
        if (initialState.has_value()) {
            TORCH_CHECK(initialState->device() == q.device(),
                        "chunk_kda_fwd_direct (Ascend950): initial_state must be on the same NPU");
        }
    }

    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
                    v.scalar_type() == at::kBFloat16,
                "chunk_kda_fwd_direct (Ascend950): q/k/v must be bfloat16");
    TORCH_CHECK((g.scalar_type() == at::kBFloat16 || g.scalar_type() == at::kFloat) &&
                    (beta.scalar_type() == at::kBFloat16 || beta.scalar_type() == at::kFloat),
                "chunk_kda_fwd_direct (Ascend950): g/beta must be bfloat16 or float32");
    TORCH_CHECK(aLog->scalar_type() == at::kFloat && dtBias->scalar_type() == at::kFloat,
                "chunk_kda_fwd_direct (Ascend950): A_log and dt_bias must be float32");

    Kda32ShapeInfo info{};
    info.isRank3 = (layout == "TND" || layout == "NTD");
    info.isVarlen = cuSeqlens.has_value();
    const int64_t expectedRank = info.isRank3 ? 3 : 4;
    const int64_t expectedBetaRank = info.isRank3 ? 2 : 3;
    TORCH_CHECK(q.dim() == expectedRank && k.dim() == expectedRank &&
                    v.dim() == expectedRank && g.dim() == expectedRank &&
                    beta.dim() == expectedBetaRank,
                "chunk_kda_fwd_direct (Ascend950): input ranks do not match layout ", layout);
    TORCH_CHECK(q.sizes() == k.sizes(),
                "chunk_kda_fwd_direct (Ascend950): q and k shapes must match");

    if (layout == "TND") {
        info.batch = 1;
        info.seqlen = q.size(0);
        info.hNum = q.size(1);
        info.kDim = q.size(2);
        info.hvNum = v.size(1);
        info.vDim = v.size(2);
        TORCH_CHECK(v.sizes() == at::IntArrayRef({info.seqlen, info.hvNum, info.vDim}) &&
                        g.sizes() == at::IntArrayRef({info.seqlen, info.hvNum, info.kDim}) &&
                        beta.sizes() == at::IntArrayRef({info.seqlen, info.hvNum}),
                    "chunk_kda_fwd_direct (Ascend950): v/g/beta shape mismatch for TND");
    } else if (layout == "NTD") {
        info.batch = 1;
        info.seqlen = q.size(1);
        info.hNum = q.size(0);
        info.kDim = q.size(2);
        info.hvNum = v.size(0);
        info.vDim = v.size(2);
        TORCH_CHECK(v.sizes() == at::IntArrayRef({info.hvNum, info.seqlen, info.vDim}) &&
                        g.sizes() == at::IntArrayRef({info.hvNum, info.seqlen, info.kDim}) &&
                        beta.sizes() == at::IntArrayRef({info.hvNum, info.seqlen}),
                    "chunk_kda_fwd_direct (Ascend950): v/g/beta shape mismatch for NTD");
    } else if (layout == "BSND") {
        info.batch = q.size(0);
        info.seqlen = q.size(1);
        info.hNum = q.size(2);
        info.kDim = q.size(3);
        info.hvNum = v.size(2);
        info.vDim = v.size(3);
        TORCH_CHECK(v.sizes() == at::IntArrayRef({info.batch, info.seqlen, info.hvNum, info.vDim}) &&
                        g.sizes() == at::IntArrayRef({info.batch, info.seqlen, info.hvNum, info.kDim}) &&
                        beta.sizes() == at::IntArrayRef({info.batch, info.seqlen, info.hvNum}),
                    "chunk_kda_fwd_direct (Ascend950): v/g/beta shape mismatch for BSND");
    } else {
        info.batch = q.size(0);
        info.seqlen = q.size(2);
        info.hNum = q.size(1);
        info.kDim = q.size(3);
        info.hvNum = v.size(1);
        info.vDim = v.size(3);
        TORCH_CHECK(v.sizes() == at::IntArrayRef({info.batch, info.hvNum, info.seqlen, info.vDim}) &&
                        g.sizes() == at::IntArrayRef({info.batch, info.hvNum, info.seqlen, info.kDim}) &&
                        beta.sizes() == at::IntArrayRef({info.batch, info.hvNum, info.seqlen}),
                    "chunk_kda_fwd_direct (Ascend950): v/g/beta shape mismatch for BNSD");
    }

    TORCH_CHECK(info.batch >= 1 && info.seqlen > 0,
                "chunk_kda_fwd_direct (Ascend950): batch and seqlen must be positive");
    TORCH_CHECK(info.kDim == KDA_FUSED_HEAD_DIM && info.vDim == KDA_FUSED_HEAD_DIM,
                "chunk_kda_fwd_direct (Ascend950): K and V must be 128");
    TORCH_CHECK(info.hNum > 0 && info.hvNum >= info.hNum && info.hvNum % info.hNum == 0 &&
                    info.hNum <= KDA_FUSED_MAX_HEADS && info.hvNum <= KDA_FUSED_MAX_HEADS,
                "chunk_kda_fwd_direct (Ascend950): H/HV must be in [1,128] with HV % H == 0");
    TORCH_CHECK(aLog->dim() == 1 && aLog->size(0) == info.hvNum,
                "chunk_kda_fwd_direct (Ascend950): A_log must have shape [HV]");
    TORCH_CHECK((dtBias->dim() == 1 && dtBias->size(0) == info.hvNum * info.kDim) ||
                    (dtBias->dim() == 2 && dtBias->size(0) == info.hvNum && dtBias->size(1) == info.kDim),
                "chunk_kda_fwd_direct (Ascend950): dt_bias must have shape [HV*K] or [HV, K]");

    if (cuSeqlens.has_value()) {
        TORCH_CHECK(info.isRank3 || info.batch == 1,
                    "chunk_kda_fwd_direct (Ascend950): rank-4 varlen requires B=1");
        const auto &cu = cuSeqlens.value();
        TORCH_CHECK(cu.size() >= 2 && cu[0] == 0 && cu[cu.size() - 1] == info.seqlen,
                    "chunk_kda_fwd_direct (Ascend950): invalid cu_seqlens");
        int64_t totalChunks = 0;
        for (size_t i = 0; i + 1 < cu.size(); ++i) {
            TORCH_CHECK(cu[i] <= cu[i + 1],
                        "chunk_kda_fwd_direct (Ascend950): cu_seqlens must be nondecreasing");
            totalChunks += (cu[i + 1] - cu[i] + chunkSize - 1) / chunkSize;
        }
        info.seqNum = static_cast<int64_t>(cu.size()) - 1;
        if (chunkIndices.has_value()) {
            const auto &ci = chunkIndices.value();
            TORCH_CHECK(static_cast<int64_t>(ci.size()) == totalChunks * 2,
                        "chunk_kda_fwd_direct (Ascend950): chunk_indices length mismatch");
            size_t off = 0;
            for (size_t s = 0; s + 1 < cu.size(); ++s) {
                const int64_t chunks = (cu[s + 1] - cu[s] + chunkSize - 1) / chunkSize;
                for (int64_t c = 0; c < chunks; ++c) {
                    TORCH_CHECK(ci[off] == static_cast<int64_t>(s) && ci[off + 1] == c,
                                "chunk_kda_fwd_direct (Ascend950): chunk_indices must be canonical");
                    off += 2;
                }
            }
        }
    } else {
        TORCH_CHECK(!chunkIndices.has_value(),
                    "chunk_kda_fwd_direct (Ascend950): chunk_indices requires cu_seqlens");
        info.seqNum = info.batch;
    }

    if (initialState.has_value()) {
        TORCH_CHECK(initialState->scalar_type() == at::kFloat,
                    "chunk_kda_fwd_direct (Ascend950): initial_state must be float32");
        TORCH_CHECK(initialState->sizes() ==
                        at::IntArrayRef({info.seqNum, info.hvNum, info.kDim, info.vDim}),
                    "chunk_kda_fwd_direct (Ascend950): initial_state shape must be [N, HV, 128, 128]");
    }
    return info;
}

DirectReturn ChunkKdaFwdDirectMeta(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &g,
    const at::Tensor &beta, double scale, int64_t chunkSize,
    const c10::optional<at::Tensor> &initialState, bool outputFinalState, bool safeGate,
    const c10::optional<at::Tensor> &aLog, const c10::optional<at::Tensor> &dtBias,
    double lowerBound, const std::string &layout, c10::OptionalIntArrayRef cuSeqlens,
    c10::OptionalIntArrayRef chunkIndices, bool useGateInKernel, bool disableRecompute,
    bool returnIntermediateStates, bool stateVFirst, double epsilon,
    bool useQkL2normInKernel, bool useBetaSigmoidInKernel)
{
    auto info = ValidateInputs(
        q, k, v, g, beta, scale, chunkSize, initialState, outputFinalState, safeGate,
        aLog, dtBias, lowerBound, layout, cuSeqlens, chunkIndices, useGateInKernel,
        disableRecompute, returnIntermediateStates, stateVFirst, epsilon,
        useQkL2normInKernel, useBetaSigmoidInKernel, /*checkDevice=*/false);
    at::Tensor attnOut = info.isRank3
        ? at::empty({info.seqlen, info.hvNum, info.vDim}, q.options())
        : at::empty({info.batch, info.seqlen, info.hvNum, info.vDim}, q.options());
    c10::optional<at::Tensor> finalState = outputFinalState
        ? c10::optional<at::Tensor>(
              at::empty({info.seqNum, info.hvNum, info.kDim, info.vDim}, q.options().dtype(at::kFloat)))
        : c10::nullopt;
    return {attnOut, finalState, c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt,
            c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt, initialState};
}

DirectReturn ChunkKdaFwdDirectNpu(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &g,
    const at::Tensor &beta, double scale, int64_t chunkSize,
    const c10::optional<at::Tensor> &initialState, bool outputFinalState, bool safeGate,
    const c10::optional<at::Tensor> &aLog, const c10::optional<at::Tensor> &dtBias,
    double lowerBound, const std::string &layout, c10::OptionalIntArrayRef cuSeqlens,
    c10::OptionalIntArrayRef chunkIndices, bool useGateInKernel, bool disableRecompute,
    bool returnIntermediateStates, bool stateVFirst, double epsilon,
    bool useQkL2normInKernel, bool useBetaSigmoidInKernel)
{
    const c10::OptionalDeviceGuard guard(q.device());
    auto info = ValidateInputs(
        q, k, v, g, beta, scale, chunkSize, initialState, outputFinalState, safeGate,
        aLog, dtBias, lowerBound, layout, cuSeqlens, chunkIndices, useGateInKernel,
        disableRecompute, returnIntermediateStates, stateVFirst, epsilon,
        useQkL2normInKernel, useBetaSigmoidInKernel, /*checkDevice=*/true);

    at::Tensor qCont = q.contiguous();
    at::Tensor kCont = k.contiguous();
    at::Tensor vCont = v.contiguous();
    at::Tensor gCont = g.contiguous();
    at::Tensor betaCont = beta.contiguous();
    at::Tensor aLogExp = aLog->exp();
    at::Tensor dtBiasCont = dtBias->contiguous().reshape({info.hvNum * info.kDim});

    // If either g or beta is fp32, promote both to fp32 (matches aclnn route contract).
    const bool gateFp32 = (gCont.scalar_type() == at::kFloat) || (betaCont.scalar_type() == at::kFloat);
    if (gateFp32) {
        if (gCont.scalar_type() != at::kFloat) gCont = gCont.to(at::kFloat);
        if (betaCont.scalar_type() != at::kFloat) betaCont = betaCont.to(at::kFloat);
    }

    at::Tensor attnOut = info.isRank3
        ? at::empty({info.seqlen, info.hvNum, info.vDim}, qCont.options())
        : at::empty({info.batch, info.seqlen, info.hvNum, info.vDim}, qCont.options());

    const int64_t stateHeads = info.seqNum * info.hvNum;
    at::Tensor initialHead;
    if (initialState.has_value()) {
        initialHead = initialState->contiguous().reshape({stateHeads, info.kDim, info.vDim});
    }

    at::Tensor finalOut;
    at::Tensor finalBuf;
    if (outputFinalState) {
        finalOut = at::empty({info.seqNum, info.hvNum, info.kDim, info.vDim}, qCont.options().dtype(at::kFloat));
        if (initialState.has_value()) {
            // Pre-fill final_state with initial_state for empty-sequence pass-through safety.
            finalOut.copy_(initialState.value());
        }
        finalBuf = finalOut.reshape({stateHeads, info.kDim, info.vDim});
    } else {
        finalBuf = at::empty({1, 1, 1}, qCont.options().dtype(at::kFloat));
    }

    // Prepare kernel inputs & tiling according to dense BNSD vs varlen (TND/NTD/BSND).
    at::Tensor qK, kK, vK, gK, bK, oK;
    uint64_t headNum = 0;
    uint64_t hvNum = 0;
    uint64_t seqLenK = 0;
    uint64_t varlenMode = 0;
    uint64_t outTokenMajor = 0;
    uint64_t taskCount = static_cast<uint64_t>(stateHeads);

    const bool useVarlenPath = info.isVarlen || info.isRank3 || layout == "BSND";
    std::vector<int64_t> cuVec;
    if (useVarlenPath) {
        if (info.isVarlen) {
            cuVec.assign(cuSeqlens->begin(), cuSeqlens->end());
        } else if (info.isRank3) {
            cuVec = {0, info.seqlen};
        } else {
            // Dense BSND: flatten B*T into packed TND with cu = [0, T, 2T, ..., B*T].
            cuVec.resize(info.batch + 1);
            for (int64_t b = 0; b <= info.batch; ++b) {
                cuVec[b] = b * info.seqlen;
            }
        }

        const bool isHeadMajorVarlen = (layout == "NTD" || layout == "BNSD");
        if (isHeadMajorVarlen) {
            varlenMode = 2;
            qK = info.isRank3 ? qCont : qCont.squeeze(0);
            kK = info.isRank3 ? kCont : kCont.squeeze(0);
            vK = info.isRank3 ? vCont : vCont.squeeze(0);
            gK = info.isRank3 ? gCont : gCont.squeeze(0);
            bK = info.isRank3 ? betaCont : betaCont.squeeze(0);
            oK = info.isRank3 ? attnOut : attnOut.squeeze(0);
            headNum = static_cast<uint64_t>(info.hNum);
            hvNum = static_cast<uint64_t>(info.hvNum);
            seqLenK = static_cast<uint64_t>(info.seqlen);
        } else {
            varlenMode = 1;
            const int64_t totalTok = info.batch * info.seqlen;
            qK = qCont.reshape({totalTok, info.hNum, info.kDim});
            kK = kCont.reshape({totalTok, info.hNum, info.kDim});
            vK = vCont.reshape({totalTok, info.hvNum, info.vDim});
            gK = gCont.reshape({totalTok, info.hvNum, info.kDim});
            bK = betaCont.reshape({totalTok, info.hvNum}).transpose(0, 1).contiguous();
            oK = attnOut.reshape({totalTok, info.hvNum, info.vDim});
            headNum = static_cast<uint64_t>(info.hNum);
            hvNum = static_cast<uint64_t>(info.hvNum);
            seqLenK = static_cast<uint64_t>(totalTok);
        }
        outTokenMajor = 0;
    } else {
        // Dense BNSD: [B, H, T, D] -> flatten batch into head axis [B*H, T, D],
        // kernel writes BSND attnOut directly (outTokenMajor = 1).
        varlenMode = 0;
        outTokenMajor = 1;
        qK = qCont.reshape({info.batch * info.hNum, info.seqlen, info.kDim});
        kK = kCont.reshape({info.batch * info.hNum, info.seqlen, info.kDim});
        vK = vCont.reshape({info.batch * info.hvNum, info.seqlen, info.vDim});
        gK = gCont.reshape({info.batch * info.hvNum, info.seqlen, info.kDim});
        bK = betaCont.reshape({info.batch * info.hvNum, info.seqlen});
        oK = attnOut;
        headNum = static_cast<uint64_t>(info.batch * info.hNum);
        hvNum = static_cast<uint64_t>(info.batch * info.hvNum);
        seqLenK = static_cast<uint64_t>(info.seqlen);
    }

    KdaFd32TilingData td{};
    td.nChunks = useVarlenPath ? 0 : ((seqLenK + KDA_FD32_CHUNK_TOKENS - 1) / KDA_FD32_CHUNK_TOKENS);
    td.scaleBf16 = Fp32BitsToBf16Pattern(static_cast<float>(scale));
    td.gateScaleBits = Fp32Bits(static_cast<float>(lowerBound));
    td.headNum = headNum;
    td.seqLen = seqLenK;
    td.hasInitialState = initialState.has_value() ? 1 : 0;
    td.outputFinalState = outputFinalState ? 1 : 0;
    td.qkGroup = hvNum / headNum;
    td.taskCount = taskCount;
    td.hvNumReal = static_cast<uint64_t>(info.hvNum);
    td.blockNum = taskCount;
    td.varlenMode = varlenMode;
    td.outTokenMajor = outTokenMajor;
    td.epsilonBits = Fp32Bits(KDA_FD32_FIXED_EPSILON);
    td.gateFlags = (gK.scalar_type() == at::kFloat ? 1ULL : 0ULL) |
                   (bK.scalar_type() == at::kFloat ? 2ULL : 0ULL);

    // Pack tiling struct (+ optional cu_seqlens) into a single pinned async H2D transfer.
    const size_t tilingBytes = (sizeof(td) + 63) & ~size_t(63);
    const size_t cuBytes = cuVec.size() * sizeof(int64_t);
    const int64_t metaBytes = static_cast<int64_t>(tilingBytes + cuBytes + 64);
    at::Tensor metaCpu = at::empty(
        {metaBytes}, at::TensorOptions().dtype(at::kByte).device(at::kCPU).pinned_memory(true));
    uint8_t *metaHostPtr = metaCpu.data_ptr<uint8_t>();
    std::memcpy(metaHostPtr, &td, sizeof(td));
    if (cuBytes > 0) {
        std::memcpy(metaHostPtr + tilingBytes, cuVec.data(), cuBytes);
    }
    at::Tensor metaDev = metaCpu.to(qCont.device(), /*non_blocking=*/true);

    auto ptr = [](const at::Tensor &t) -> GM_ADDR {
        return t.defined() ? (GM_ADDR)t.data_ptr() : nullptr;
    };
    GM_ADDR metaDevPtr = (GM_ADDR)metaDev.data_ptr();
    GM_ADDR cuDevPtr = cuBytes > 0 ? (metaDevPtr + tilingBytes) : nullptr;
    GM_ADDR dummyWsPtr = metaDevPtr + tilingBytes + cuBytes;

    const uint32_t blockDim = static_cast<uint32_t>(td.blockNum);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto launch = [blockDim, stream, qK, kK, vK, gK, bK, aLogExp, dtBiasCont,
                   initialHead, oK, finalBuf, metaDev, metaDevPtr, cuDevPtr,
                   dummyWsPtr, ptr]() -> int {
        ChunkKdaFwdFusedDirectKernel<<<blockDim, nullptr, stream>>>(
            ptr(qK), ptr(kK), ptr(vK), ptr(gK), ptr(bK),
            ptr(aLogExp), ptr(dtBiasCont), ptr(initialHead),
            cuDevPtr, ptr(oK), ptr(finalBuf),
            dummyWsPtr, metaDevPtr);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("ChunkKdaFwdFusedDirect", launch);

    c10::optional<at::Tensor> finalState = outputFinalState
        ? c10::optional<at::Tensor>(finalOut) : c10::nullopt;
    return {attnOut, finalState, c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt,
            c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt, initialState};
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
    m.impl("chunk_kda_fwd_direct", ChunkKdaFwdDirectMeta);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_kda_fwd_direct", ChunkKdaFwdDirectNpu);
}

} // namespace ascend_ops::ChunkKdaFwdDirect
