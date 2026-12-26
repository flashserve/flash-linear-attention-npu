/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 *
 * Ascend950 (A5) direct <<<>>> launcher for GDN forward.
 * Only supports the fused chunk32 kernel
 * (fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/arch35/chunk_gated_delta_rule_fwd_chunk32).
 * All other scenarios (e.g. chunk_size != 32, three-stage, use_exp2=True)
 * are explicitly rejected.
 */

#include <ATen/ATen.h>
#include <acl/acl.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <tiling/platform/platform_ascendc.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include "kernel_operator.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_host/op_tiling/arch35/chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32_tiling_data.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/arch35/chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32.h"
#endif

namespace ascend_ops::gdn {
namespace {

constexpr int64_t GDN32_CHUNK_SIZE = 32;
constexpr int64_t GDN32_HEAD_DIM = 128;
constexpr int64_t GDN32_SEQ_COUNT_MAX = 0x0FFFFFFFLL;
constexpr uint32_t SEQ_FLAG_EXPORT_L2 = 0x80000000U;
constexpr uint32_t SEQ_FLAG_EXPORT_GA = 0x40000000U;
constexpr uint32_t SEQ_FLAG_EXPORT_H = 0x20000000U;
constexpr uint32_t SEQ_FLAG_EXPORT_BETA = 0x10000000U;
constexpr uint32_t SEQ_EXPORT_FLAGS_MASK = 0xF0000000U;

template <bool FAST_INFER>
__global__ __aicore__ void ChunkGdnFwd32DirectKernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR initialState, GM_ADDR cuSeqlens,
    GM_ADDR o, GM_ADDR finalState, GM_ADDR gCumsum, GM_ADDR aOut,
    GM_ADDR qHat, GM_ADDR kHat, GM_ADDR qRstd, GM_ADDR kRstd,
    GM_ADDR hOut, GM_ADDR betaEff, ChunkGatedDeltaRuleFwd32TilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    GdnFwd32::Kernel<FAST_INFER> op;
    op.Init(q, k, v, g, beta, initialState, cuSeqlens,
            o, finalState, gCumsum, aOut, qHat, kHat, qRstd, kRstd,
            hOut, betaEff, tiling);
    op.Process();
#else
    (void)q; (void)k; (void)v; (void)g; (void)beta; (void)initialState; (void)cuSeqlens;
    (void)o; (void)finalState; (void)gCumsum; (void)aOut; (void)qHat; (void)kHat;
    (void)qRstd; (void)kRstd; (void)hOut; (void)betaEff; (void)tiling;
#endif
}

using Tensor = at::Tensor;
using OptionalTensor = c10::optional<Tensor>;
using OptionalInts = c10::OptionalIntArrayRef;
using Result = std::tuple<Tensor, OptionalTensor, OptionalTensor, OptionalTensor,
                          OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor,
                          OptionalTensor, OptionalTensor>;

struct Gdn32ShapeInfo {
    bool isRank3 = false;
    bool seqMajor = false;
    int64_t batch = 1;
    int64_t tokens = 0;
    int64_t hk = 0;
    int64_t hv = 0;
    int64_t seqNum = 1;
    int64_t totalChunks = 0;
};

Gdn32ShapeInfo ValidateInputs(
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g, const Tensor &beta,
    const OptionalTensor &initial, int64_t chunk, OptionalInts cu, OptionalInts indices,
    double scale, bool useExp2, bool useNorm, bool useBetaSigmoid, bool stateVFirst,
    const std::string &layout, bool checkDevice)
{
    (void)stateVFirst;
    TORCH_CHECK(chunk == GDN32_CHUNK_SIZE,
                "chunk_gated_delta_rule_fwd_direct (Ascend950): only chunk32 (chunk_size=32) is supported, got chunk_size=",
                chunk);
    TORCH_CHECK(!useExp2 && useNorm,
                "chunk_gated_delta_rule_fwd_direct (Ascend950): chunk32 requires use_exp2=False and use_qk_l2norm_in_kernel=True");
    TORCH_CHECK(useBetaSigmoid,
                "chunk_gated_delta_rule_fwd_direct (Ascend950): chunk32 requires use_beta_sigmoid_in_kernel=True");
    TORCH_CHECK(std::isfinite(scale) && std::isfinite(static_cast<float>(scale)),
                "chunk_gated_delta_rule_fwd_direct (Ascend950): scale must be finite");
    TORCH_CHECK(layout == "BNSD" || layout == "BSND" || layout == "NTD" || layout == "TND",
                "chunk_gated_delta_rule_fwd_direct (Ascend950): layout must be BNSD, BSND, NTD or TND, got ", layout);

    if (checkDevice) {
        TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1,
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): inputs must be NPU tensors");
        for (const auto *t : {&k, &v, &g, &beta}) {
            TORCH_CHECK(t->device() == q.device(),
                        "chunk_gated_delta_rule_fwd_direct (Ascend950): all inputs must be on the same NPU");
        }
        if (initial.has_value()) {
            TORCH_CHECK(initial->device() == q.device(),
                        "chunk_gated_delta_rule_fwd_direct (Ascend950): initial_state must be on the same NPU");
        }
    }

    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
                    v.scalar_type() == at::kBFloat16 && beta.scalar_type() == at::kBFloat16 &&
                    g.scalar_type() == at::kFloat,
                "chunk_gated_delta_rule_fwd_direct (Ascend950): chunk32 requires BF16 q/k/v/beta and FP32 g");

    Gdn32ShapeInfo info{};
    info.seqMajor = (layout == "BSND" || layout == "TND");
    if (q.dim() == 3) {
        TORCH_CHECK(layout == "TND" || layout == "NTD",
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): rank-3 q/k/v requires layout TND or NTD");
        info.isRank3 = true;
        TORCH_CHECK(k.dim() == 3 && v.dim() == 3 && g.dim() == 2 && beta.dim() == 2,
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): packed layout requires rank-3 q/k/v and rank-2 g/beta");
        info.batch = 1;
        info.tokens = info.seqMajor ? q.size(0) : q.size(1);
        info.hk = info.seqMajor ? q.size(1) : q.size(0);
        info.hv = info.seqMajor ? v.size(1) : v.size(0);
        TORCH_CHECK(q.size(2) == GDN32_HEAD_DIM && v.size(2) == GDN32_HEAD_DIM,
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): K and V must be 128");
        TORCH_CHECK(k.sizes() == q.sizes(),
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): q/k shape mismatch");
        TORCH_CHECK(info.seqMajor
                        ? (v.sizes() == at::IntArrayRef({info.tokens, info.hv, GDN32_HEAD_DIM}))
                        : (v.sizes() == at::IntArrayRef({info.hv, info.tokens, GDN32_HEAD_DIM})),
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): v shape mismatch");
        TORCH_CHECK(g.sizes() == at::IntArrayRef({info.tokens, info.hv}) &&
                        beta.sizes() == at::IntArrayRef({info.tokens, info.hv}),
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): packed g/beta must be [T, HV]");
    } else {
        TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && g.dim() == 3 && beta.dim() == 3,
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): expected rank-4 q/k/v and rank-3 g/beta");
        info.isRank3 = false;
        info.batch = q.size(0);
        info.tokens = info.seqMajor ? q.size(1) : q.size(2);
        info.hk = info.seqMajor ? q.size(2) : q.size(1);
        info.hv = info.seqMajor ? v.size(2) : v.size(1);
        TORCH_CHECK(q.size(3) == GDN32_HEAD_DIM && v.size(3) == GDN32_HEAD_DIM,
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): K and V must be 128");
        TORCH_CHECK(k.sizes() == q.sizes(),
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): q/k shape mismatch");
        TORCH_CHECK(info.seqMajor
                        ? (v.sizes() == at::IntArrayRef({info.batch, info.tokens, info.hv, GDN32_HEAD_DIM}))
                        : (v.sizes() == at::IntArrayRef({info.batch, info.hv, info.tokens, GDN32_HEAD_DIM})),
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): v shape mismatch");
        TORCH_CHECK(g.sizes() == at::IntArrayRef({info.batch, info.tokens, info.hv}) &&
                        beta.sizes() == at::IntArrayRef({info.batch, info.tokens, info.hv}),
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): g/beta must be [B, T, HV]");
    }

    TORCH_CHECK(info.batch > 0 && info.tokens > 0 && info.hk > 0 && info.hv > 0 &&
                    info.hv % info.hk == 0,
                "chunk_gated_delta_rule_fwd_direct (Ascend950): positive B/T/HK/HV and HV % HK == 0 required");

    if (cu.has_value()) {
        TORCH_CHECK(info.batch == 1,
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): varlen requires B=1");
        const auto &cuArr = cu.value();
        TORCH_CHECK(cuArr.size() >= 2 && cuArr[0] == 0 && cuArr[cuArr.size() - 1] == info.tokens,
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): invalid cu_seqlens");
        info.seqNum = static_cast<int64_t>(cuArr.size()) - 1;
        TORCH_CHECK(info.seqNum <= GDN32_SEQ_COUNT_MAX,
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): too many sequences");
        int64_t chunks = 0;
        for (size_t i = 0; i + 1 < cuArr.size(); ++i) {
            TORCH_CHECK(cuArr[i] <= cuArr[i + 1],
                        "chunk_gated_delta_rule_fwd_direct (Ascend950): cu_seqlens must be nondecreasing");
            chunks += (cuArr[i + 1] - cuArr[i] + GDN32_CHUNK_SIZE - 1) / GDN32_CHUNK_SIZE;
        }
        info.totalChunks = chunks;
        if (indices.has_value()) {
            const auto &ci = indices.value();
            TORCH_CHECK(static_cast<int64_t>(ci.size()) == chunks * 2,
                        "chunk_gated_delta_rule_fwd_direct (Ascend950): chunk_indices size mismatch");
            size_t off = 0;
            for (size_t s = 0; s + 1 < cuArr.size(); ++s) {
                const int64_t sc = (cuArr[s + 1] - cuArr[s] + GDN32_CHUNK_SIZE - 1) / GDN32_CHUNK_SIZE;
                for (int64_t c = 0; c < sc; ++c) {
                    TORCH_CHECK(ci[off] == static_cast<int64_t>(s) && ci[off + 1] == c,
                                "chunk_gated_delta_rule_fwd_direct (Ascend950): chunk_indices must be canonical");
                    off += 2;
                }
            }
        }
    } else {
        TORCH_CHECK(!indices.has_value(),
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): chunk_indices requires cu_seqlens");
        info.seqNum = info.batch;
        info.totalChunks = (info.tokens + GDN32_CHUNK_SIZE - 1) / GDN32_CHUNK_SIZE;
    }

    if (initial.has_value()) {
        TORCH_CHECK(initial->scalar_type() == at::kBFloat16 || initial->scalar_type() == at::kFloat,
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): initial_state must be BF16 or FP32");
        TORCH_CHECK(initial->sizes() == at::IntArrayRef({info.seqNum, info.hv, GDN32_HEAD_DIM, GDN32_HEAD_DIM}),
                    "chunk_gated_delta_rule_fwd_direct (Ascend950): initial_state shape mismatch");
    }
    return info;
}

Result DirectMeta(
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g, const Tensor &beta,
    const OptionalTensor &initial, bool outputFinal, int64_t chunk, OptionalInts cu,
    OptionalInts indices, double scale, bool useExp2, bool useNorm, bool useBetaSigmoid,
    bool allowNeg, bool disableRecompute, bool returnStates, bool stateVFirst,
    const std::string &layout)
{
    (void)allowNeg;
    auto info = ValidateInputs(
        q, k, v, g, beta, initial, chunk, cu, indices, scale, useExp2, useNorm,
        useBetaSigmoid, stateVFirst, layout, /*checkDevice=*/false);
    Tensor o = info.isRank3
        ? at::empty({info.tokens, info.hv, GDN32_HEAD_DIM}, v.options())
        : at::empty({info.batch, info.tokens, info.hv, GDN32_HEAD_DIM}, v.options());
    const auto stateDtype = initial.has_value() ? initial->scalar_type() : at::kFloat;
    OptionalTensor finalState = outputFinal
        ? OptionalTensor(at::empty({info.seqNum, info.hv, GDN32_HEAD_DIM, GDN32_HEAD_DIM},
                                   q.options().dtype(stateDtype)))
        : c10::nullopt;
    OptionalTensor gCumsum = disableRecompute
        ? OptionalTensor(at::empty(g.sizes(), g.options().dtype(at::kFloat))) : c10::nullopt;
    OptionalTensor aOut = disableRecompute
        ? OptionalTensor(info.isRank3
              ? at::empty({info.hv, info.tokens, GDN32_CHUNK_SIZE}, q.options())
              : at::empty({info.batch, info.hv, info.tokens, GDN32_CHUNK_SIZE}, q.options()))
        : c10::nullopt;
    OptionalTensor betaEff = useBetaSigmoid
        ? OptionalTensor(at::empty(beta.sizes(), q.options().dtype(at::kFloat))) : c10::nullopt;
    OptionalTensor hOut = returnStates
        ? OptionalTensor(at::empty({info.batch, info.totalChunks, info.hv, GDN32_HEAD_DIM, GDN32_HEAD_DIM},
                                   q.options()))
        : c10::nullopt;
    OptionalTensor qHat = disableRecompute ? OptionalTensor(at::empty(q.sizes(), q.options())) : c10::nullopt;
    OptionalTensor kHat = disableRecompute ? OptionalTensor(at::empty(k.sizes(), k.options())) : c10::nullopt;
    OptionalTensor qRstd = disableRecompute
        ? OptionalTensor(at::empty({info.batch, info.hk, info.tokens}, q.options().dtype(at::kFloat)))
        : c10::nullopt;
    OptionalTensor kRstd = disableRecompute
        ? OptionalTensor(at::empty({info.batch, info.hk, info.tokens}, q.options().dtype(at::kFloat)))
        : c10::nullopt;
    return {o, finalState, gCumsum, aOut, betaEff, hOut, qHat, kHat, qRstd, kRstd};
}

Result DirectNpu(
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g, const Tensor &beta,
    const OptionalTensor &initial, bool outputFinal, int64_t chunk, OptionalInts cu,
    OptionalInts indices, double scale, bool useExp2, bool useNorm, bool useBetaSigmoid,
    bool allowNeg, bool disableRecompute, bool returnStates, bool stateVFirst,
    const std::string &layout)
{
    const c10::OptionalDeviceGuard guard(q.device());
    auto info = ValidateInputs(
        q, k, v, g, beta, initial, chunk, cu, indices, scale, useExp2, useNorm,
        useBetaSigmoid, stateVFirst, layout, /*checkDevice=*/true);

    // Kernel expects head-major [B, H, T, 128] q/k/v and [B, HV, T] g/beta.
    auto toHead4 = [&](const Tensor &t) -> Tensor {
        Tensor x = info.isRank3 ? t.unsqueeze(0) : t;
        if (info.seqMajor) {
            return x.transpose(1, 2).contiguous();
        }
        return x.contiguous();
    };
    Tensor qHead = toHead4(q);
    Tensor kHead = toHead4(k);
    Tensor vHead = toHead4(v);
    Tensor gBht = (info.isRank3 ? g.unsqueeze(0) : g).transpose(1, 2).contiguous();
    Tensor betaBht = (info.isRank3 ? beta.unsqueeze(0) : beta).transpose(1, 2).contiguous();

    Tensor initialCont = initial.has_value() ? initial->contiguous() : Tensor{};
    Tensor cuDev;
    if (cu.has_value()) {
        std::vector<int64_t> cuVec(cu->begin(), cu->end());
        cuDev = at::tensor(cuVec, at::TensorOptions().dtype(at::kLong).device(at::kCPU))
                    .to(q.device(), /*non_blocking=*/false);
    }

    Tensor oBsnd = at::empty({info.batch, info.tokens, info.hv, GDN32_HEAD_DIM}, vHead.options());
    const auto stateDtype = initial.has_value() ? initial->scalar_type() : at::kFloat;
    Tensor finalStateBuf = at::empty({info.seqNum, info.hv, GDN32_HEAD_DIM, GDN32_HEAD_DIM},
                                     qHead.options().dtype(stateDtype));

    const bool exportL2 = disableRecompute;
    const bool exportGA = disableRecompute;
    const bool exportH = returnStates;
    const bool exportBeta = useBetaSigmoid;

    Tensor gCumsumBht = exportGA
        ? at::empty({info.batch, info.hv, info.tokens}, qHead.options().dtype(at::kFloat))
        : at::empty({1}, qHead.options().dtype(at::kFloat));
    Tensor aBuf = exportGA
        ? at::empty({info.batch, info.hv, info.tokens, GDN32_CHUNK_SIZE}, qHead.options())
        : at::empty({1}, qHead.options());
    Tensor qHatHead = exportL2
        ? at::empty({info.batch, info.hk, info.tokens, GDN32_HEAD_DIM}, qHead.options())
        : at::empty({1}, qHead.options());
    Tensor kHatHead = exportL2
        ? at::empty({info.batch, info.hk, info.tokens, GDN32_HEAD_DIM}, qHead.options())
        : at::empty({1}, qHead.options());
    Tensor qRstdBuf = exportL2
        ? at::empty({info.batch, info.hk, info.tokens}, qHead.options().dtype(at::kFloat))
        : at::empty({1}, qHead.options().dtype(at::kFloat));
    Tensor kRstdBuf = exportL2
        ? at::empty({info.batch, info.hk, info.tokens}, qHead.options().dtype(at::kFloat))
        : at::empty({1}, qHead.options().dtype(at::kFloat));
    Tensor hBuf = exportH
        ? at::empty({info.batch, info.totalChunks, info.hv, GDN32_HEAD_DIM, GDN32_HEAD_DIM},
                    qHead.options())
        : at::empty({1}, qHead.options());
    Tensor betaEffBht = exportBeta
        ? at::empty({info.batch, info.hv, info.tokens}, qHead.options().dtype(at::kFloat))
        : at::empty({1}, qHead.options().dtype(at::kFloat));

    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr,
                "chunk_gated_delta_rule_fwd_direct (Ascend950): PlatformAscendCManager is null");
    const uint32_t aicNum = static_cast<uint32_t>(platform->GetCoreNumAic());
    TORCH_CHECK(aicNum != 0U,
                "chunk_gated_delta_rule_fwd_direct (Ascend950): GetCoreNumAic() must be > 0");
    const uint64_t taskCount = static_cast<uint64_t>(info.seqNum) * static_cast<uint64_t>(info.hv);
    const uint32_t blockDim = static_cast<uint32_t>(std::min<uint64_t>(taskCount, aicNum));

    ChunkGatedDeltaRuleFwd32TilingData td{};
    td.B = static_cast<uint32_t>(info.batch);
    td.HV = static_cast<uint32_t>(info.hv);
    td.HK = static_cast<uint32_t>(info.hk);
    td.T = static_cast<uint32_t>(info.tokens);
    td.hasInitial = initial.has_value() ? 1U : 0U;
    td.scale = static_cast<float>(scale);
    td.coreNum = blockDim;
    uint32_t seqNumWord = cu.has_value() ? static_cast<uint32_t>(info.seqNum) : 0U;
    if (exportL2) {
        seqNumWord |= SEQ_FLAG_EXPORT_L2;
    }
    if (exportGA) {
        seqNumWord |= SEQ_FLAG_EXPORT_GA;
    }
    if (exportH) {
        seqNumWord |= SEQ_FLAG_EXPORT_H;
    }
    if (exportBeta) {
        seqNumWord |= SEQ_FLAG_EXPORT_BETA;
    }
    td.seqNum = seqNumWord;
    td.initialFp32 = (initial.has_value() && initial->scalar_type() == at::kFloat) ? 1U : 0U;
    td.finalFp32 = (stateDtype == at::kFloat) ? 1U : 0U;
    td.stateVFirst = stateVFirst ? 1U : 0U;
    td.allowNegEigval = allowNeg ? 1U : 0U;
    td.isOutL2norm = exportL2 ? 1U : 0U;

    const bool fastInfer = (td.stateVFirst == 0 && td.allowNegEigval == 0 &&
                            (td.seqNum & SEQ_EXPORT_FLAGS_MASK) == 0);

    auto ptr = [](const Tensor &t) -> uint8_t * {
        return t.defined() ? static_cast<uint8_t *>(t.data_ptr()) : nullptr;
    };

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto launch = [fastInfer, blockDim, stream, td, qHead, kHead, vHead, gBht, betaBht,
                   initialCont, cuDev, oBsnd, finalStateBuf, gCumsumBht, aBuf,
                   qHatHead, kHatHead, qRstdBuf, kRstdBuf, hBuf, betaEffBht, ptr]() -> int {
        if (fastInfer) {
            ChunkGdnFwd32DirectKernel<true><<<blockDim, nullptr, stream>>>(
                ptr(qHead), ptr(kHead), ptr(vHead), ptr(gBht), ptr(betaBht),
                ptr(initialCont), ptr(cuDev), ptr(oBsnd), ptr(finalStateBuf),
                ptr(gCumsumBht), ptr(aBuf), ptr(qHatHead), ptr(kHatHead),
                ptr(qRstdBuf), ptr(kRstdBuf), ptr(hBuf), ptr(betaEffBht), td);
        } else {
            ChunkGdnFwd32DirectKernel<false><<<blockDim, nullptr, stream>>>(
                ptr(qHead), ptr(kHead), ptr(vHead), ptr(gBht), ptr(betaBht),
                ptr(initialCont), ptr(cuDev), ptr(oBsnd), ptr(finalStateBuf),
                ptr(gCumsumBht), ptr(aBuf), ptr(qHatHead), ptr(kHatHead),
                ptr(qRstdBuf), ptr(kRstdBuf), ptr(hBuf), ptr(betaEffBht), td);
        }
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("ChunkGdnFwd32Direct", launch);

    Tensor oOut = info.isRank3 ? oBsnd.squeeze(0) : oBsnd;
    OptionalTensor finalState = outputFinal ? OptionalTensor(finalStateBuf) : c10::nullopt;
    OptionalTensor gCumsumOut = c10::nullopt;
    OptionalTensor aOut = c10::nullopt;
    if (exportGA) {
        Tensor gcPublic = gCumsumBht.transpose(1, 2).contiguous();
        gCumsumOut = info.isRank3 ? gcPublic.squeeze(0) : gcPublic;
        aOut = info.isRank3 ? aBuf.squeeze(0) : aBuf;
    }
    OptionalTensor betaEffOut = c10::nullopt;
    if (exportBeta) {
        Tensor bPublic = betaEffBht.transpose(1, 2).contiguous();
        betaEffOut = info.isRank3 ? bPublic.squeeze(0) : bPublic;
    }
    OptionalTensor hOut = exportH ? OptionalTensor(hBuf) : c10::nullopt;
    OptionalTensor qHatOut = c10::nullopt;
    OptionalTensor kHatOut = c10::nullopt;
    OptionalTensor qRstdOut = c10::nullopt;
    OptionalTensor kRstdOut = c10::nullopt;
    if (exportL2) {
        Tensor qh = info.seqMajor ? qHatHead.transpose(1, 2).contiguous() : qHatHead;
        Tensor kh = info.seqMajor ? kHatHead.transpose(1, 2).contiguous() : kHatHead;
        qHatOut = info.isRank3 ? qh.squeeze(0) : qh;
        kHatOut = info.isRank3 ? kh.squeeze(0) : kh;
        qRstdOut = qRstdBuf;
        kRstdOut = kRstdBuf;
    }
    return {oOut, finalState, gCumsumOut, aOut, betaEffOut, hOut,
            qHatOut, kHatOut, qRstdOut, kRstdOut};
}

void ClearCache() {}

} // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("_chunk_gdn_direct_clear_cache() -> ()");
    m.def("chunk_gated_delta_rule_fwd_direct(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, *, Tensor? initial_state=None, bool output_final_state=False, int chunk_size=64, int[]? cu_seqlens=None, int[]? chunk_indices=None, float scale=1.0, bool use_exp2=False, bool use_qk_l2norm_in_kernel=False, bool use_beta_sigmoid_in_kernel=False, bool allow_neg_eigval=False, bool disable_recompute=True, bool return_intermediate_states=False, bool state_v_first=False, str layout=\"BNSD\") -> (Tensor, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("chunk_gated_delta_rule_fwd_direct", ascend_ops::gdn::DirectMeta);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("_chunk_gdn_direct_clear_cache", ascend_ops::gdn::ClearCache);
    m.impl("chunk_gated_delta_rule_fwd_direct", ascend_ops::gdn::DirectNpu);
}

} // namespace ascend_ops::gdn
