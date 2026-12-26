/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "chunk_kda_bwd_direct.h"

namespace ascend_ops {
namespace kda {
namespace {
using Result = std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, OptionalTensor, Tensor, OptionalTensor>;

Result ChunkKdaBwdDirect(
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &beta, const OptionalTensor &gk,
    const Tensor &aqk, const Tensor &akk, const OptionalTensor &w, const OptionalTensor &qg,
    const OptionalTensor &kg, const OptionalTensor &vNew, const OptionalTensor &h, const Tensor &dO, double scale,
    const OptionalTensor &rawG, const OptionalTensor &aLog, const OptionalTensor &dtBias,
    const OptionalTensor &initial, const OptionalTensor &dht, Ints cu, Ints indices, int64_t chunk,
    bool safeGate, double lowerBound, bool useGate, bool saved, bool useExp2, bool stateVFirst,
    const std::string &implementation, const OptionalTensor &qRstd, const OptionalTensor &kRstd,
    const std::string &layout, bool sigmoid, bool allowNeg, const OptionalTensor &betaEff)
{
    const c10::OptionalDeviceGuard guard(q.device());
    CheckOptions(scale, lowerBound, chunk, safeGate, useGate, useExp2, stateVFirst, sigmoid, allowNeg, qRstd, kRstd);
    TORCH_CHECK(!initial && !dht, "initial_state and dht are unsupported");
    TORCH_CHECK(implementation == "auto" || implementation == "optimized" || implementation == "legacy",
                "implementation must be auto, optimized or legacy");
    TORCH_CHECK(layout == "BNSD" || layout == "BSND" || layout == "NTD" || layout == "TND",
                "layout must be BNSD, BSND, NTD or TND");
    const bool packed = (layout == "NTD" || layout == "TND");
    const bool tm = (layout == "BSND" || layout == "TND");
    TORCH_CHECK(!packed || cu, "NTD and TND require cu_seqlens");
    TORCH_CHECK(!cu || !cu->empty(), "cu_seqlens must contain at least two entries");
    TORCH_CHECK(!indices || !indices->empty(), "chunk_indices must contain the canonical chunk pairs");
    auto batch = [packed](const Tensor &x) { return packed ? x.unsqueeze(0) : x; };
    const auto qInput = batch(q);
    const auto kInput = batch(k);
    const auto vInput = batch(v);
    // Zero-copy shape views for Shape validation (handles mixed head-major q with token-major v when q_rstd is set).
    const bool shapeTm = tm && !qRstd;
    const auto vForShape = (tm && qRstd) ? vInput.transpose(1, 2) : vInput;
    Shape s(qInput, vForShape, chunk, cu, indices, shapeTm);
    // Validate metadata first, then drop empty sequences and renumber the
    // remaining chunks as in the Python entry point.
    if (std::find(s.counts.begin(), s.counts.end(), 0) != s.counts.end()) {
        std::vector<int64_t> compact(cu->begin(), cu->end());
        compact.erase(std::unique(compact.begin(), compact.end()), compact.end());
        s = Shape(qInput, vForShape, chunk, at::IntArrayRef(compact), c10::nullopt, shapeTm);
    }

    // Validate full input shapes, dtypes and contiguity before any GVA head slicing.
    const int64_t qkHeads[] = {s.b, s.hk, s.t, 128};
    const int64_t qkTokens[] = {s.b, s.t, s.hk, 128};
    const int64_t heads[] = {s.b, s.hv, s.t, 128};
    const int64_t tokens[] = {s.b, s.t, s.hv, 128};
    const int64_t matrix[] = {s.b, s.hv, s.t, 64};
    const int64_t state[] = {s.b, s.chunks, s.hv, 128, 128};
    const auto qkHead = at::IntArrayRef(qkHeads).slice(packed);
    const auto qkToken = at::IntArrayRef(qkTokens).slice(packed);
    const auto qkScalar = qkHead.slice(0, qkHead.size() - 1);
    const auto head = at::IntArrayRef(heads).slice(packed);
    const auto token = at::IntArrayRef(tokens).slice(packed);
    const auto scalar = head.slice(0, head.size() - 1);
    const auto qExpected = qRstd ? qkHead : (tm ? qkToken : qkHead);
    const auto vExpected = tm ? token : head;
    Require(q, q, qExpected, at::kBFloat16, "q");
    Require(k, q, qExpected, at::kBFloat16, "k");
    Require(v, q, vExpected, at::kBFloat16, "v");
    Require(dO, q, token, at::kBFloat16, "d_o");
    Require(aqk, q, at::IntArrayRef(matrix).slice(packed), at::kBFloat16, "Aqk");
    Require(akk, q, aqk.sizes(), at::kBFloat16, "Akk");
    TORCH_CHECK(rawG && aLog, "raw_g and A_log are required");
    TORCH_CHECK(GateType(*rawG, q) && GateType(beta, q), "raw_g and beta must be BF16 or FP32");
    Require(*rawG, q, token, rawG->scalar_type(), "raw_g");
    Require(beta, q, token.slice(0, token.size() - 1), beta.scalar_type(), "beta");
    Require(*aLog, q, {s.hv}, at::kFloat, "A_log");
    if (dtBias) {
        Require(*dtBias, q, dtBias->sizes(), at::kFloat, "dt_bias");
        TORCH_CHECK(dtBias->numel() == s.hv * 128, "dt_bias must contain H*128 values");
    }
    TORCH_CHECK(sigmoid == betaEff.has_value(), "provide beta_eff exactly when use_beta_sigmoid_in_kernel=True");
    if (sigmoid) {
        Require(*betaEff, q, scalar, at::kFloat, "beta_eff");
    }
    if (qRstd) {
        Require(*qRstd, q, qkScalar, at::kFloat, "q_rstd");
        Require(*kRstd, q, qkScalar, at::kFloat, "k_rstd");
    }
    if (saved) {
        TORCH_CHECK(gk && w && qg && kg && vNew && h, "saved mode requires gk, w, qg, kg, v_new and h");
        Require(*gk, q, head, at::kFloat, "gk");
        Require(*w, q, head, at::kBFloat16, "w");
        Require(*qg, q, head, at::kBFloat16, "qg");
        Require(*kg, q, head, at::kBFloat16, "kg");
        Require(*vNew, q, head, at::kBFloat16, "v_new");
        Require(*h, q, at::IntArrayRef(state).slice(packed), at::kBFloat16, "h");
    } else {
        TORCH_CHECK(!gk && !w && !qg && !kg && !vNew && !h,
                    "recompute mode requires gk, w, qg, kg, v_new and h to be None");
    }

    // The production Finalize stage consumes one q/k head per value head. For
    // GVA inputs, run one equal-head slice per value-head group and reduce the
    // shared q/k gradients in FP32.
    if (s.hv > s.hk) {
        TORCH_CHECK(s.hv % s.hk == 0 && s.hv / s.hk <= 16,
                    "HV must be an integer multiple of HK in [1,16]");
        const int64_t groups = s.hv / s.hk;
        const int64_t publicAxis = packed ? (tm ? 1 : 0) : (tm ? 2 : 1);
        const int64_t tokenAxis = packed ? 1 : 2;
        const int64_t matrixAxis = packed ? 0 : 1;
        auto slicePublic = [&](const Tensor &x, int64_t group) {
            return x.narrow(publicAxis, group * s.hk, s.hk).contiguous();
        };
        auto sliceToken = [&](const Tensor &x, int64_t group) {
            return x.narrow(tokenAxis, group * s.hk, s.hk).contiguous();
        };
        auto sliceCache = [&](const OptionalTensor &x, int64_t group) -> OptionalTensor {
            if (!x) {
                return c10::nullopt;
            }
            const int64_t axis = (x->dim() == 4) ? 1 : 0;
            return OptionalTensor(x->narrow(axis, group * s.hk, s.hk).contiguous());
        };
        auto sliceState = [&](const OptionalTensor &x, int64_t group) -> OptionalTensor {
            if (!x) {
                return c10::nullopt;
            }
            const int64_t axis = (x->dim() == 5) ? 2 : 1;
            return OptionalTensor(x->narrow(axis, group * s.hk, s.hk).contiguous());
        };
        auto sliceMatrix = [&](const Tensor &x, int64_t group) {
            return x.narrow(matrixAxis, group * s.hk, s.hk).contiguous();
        };
        auto sliceParam = [&](const OptionalTensor &x, int64_t group) -> OptionalTensor {
            if (!x) {
                return c10::nullopt;
            }
            if (x->numel() == s.hv * 128) {
                return OptionalTensor(x->view({s.hv, 128}).narrow(0, group * s.hk, s.hk).contiguous());
            }
            return OptionalTensor(x->narrow(0, group * s.hk, s.hk).contiguous());
        };
        std::vector<Tensor> dvGroups;
        std::vector<Tensor> dbGroups;
        std::vector<Tensor> dgGroups;
        std::vector<Tensor> dAGroups;
        std::vector<Tensor> dBiasGroups;
        Tensor dqAccum;
        Tensor dkAccum;
        // Two-group BF16 addition is exact (single rounding); use in-place FP32 accumulation for >= 3 groups.
        const bool useFp32Accum = (groups > 2);
        for (int64_t group = 0; group < groups; ++group) {
            const auto groupResult = ChunkKdaBwdDirect(
                q, k, slicePublic(v, group), sliceToken(beta, group),
                sliceCache(gk, group), sliceMatrix(aqk, group), sliceMatrix(akk, group),
                sliceCache(w, group), sliceCache(qg, group), sliceCache(kg, group),
                sliceCache(vNew, group), sliceState(h, group), sliceToken(dO, group), scale,
                sliceToken(rawG.value(), group), sliceParam(aLog, group), sliceParam(dtBias, group),
                initial, dht, cu, indices, chunk, safeGate, lowerBound, useGate, saved,
                useExp2, stateVFirst, implementation, qRstd, kRstd, layout, sigmoid, allowNeg,
                sliceCache(betaEff, group));
            const auto &dqGroup = std::get<0>(groupResult);
            const auto &dkGroup = std::get<1>(groupResult);
            if (!dqAccum.defined()) {
                dqAccum = useFp32Accum ? dqGroup.to(at::kFloat) : dqGroup;
                dkAccum = useFp32Accum ? dkGroup.to(at::kFloat) : dkGroup;
            } else {
                dqAccum.add_(dqGroup);
                dkAccum.add_(dkGroup);
            }
            dvGroups.push_back(std::get<2>(groupResult));
            dbGroups.push_back(std::get<3>(groupResult));
            dgGroups.push_back(std::get<4>(groupResult));
            dAGroups.push_back(std::get<6>(groupResult));
            if (dtBias) {
                dBiasGroups.push_back(*std::get<7>(groupResult));
            }
        }
        auto cat = [](const std::vector<Tensor> &values, int64_t axis) {
            return at::cat(values, axis);
        };
        OptionalTensor dBias = dtBias
            ? OptionalTensor(cat(dBiasGroups, 0).view(dtBias->sizes()))
            : c10::nullopt;
        Tensor dqOut = useFp32Accum ? dqAccum.to(at::kBFloat16) : dqAccum;
        Tensor dkOut = useFp32Accum ? dkAccum.to(at::kBFloat16) : dkAccum;
        return {dqOut, dkOut,
                cat(dvGroups, publicAxis), cat(dbGroups, tokenAxis),
                cat(dgGroups, tokenAxis), c10::nullopt, cat(dAGroups, 0), dBias};
    }

    s.tokenMajor = false; // FwdH and DHU always consume head-major saved tensors.
    auto empty = [&](at::IntArrayRef dims, at::ScalarType dtype) {
        return at::empty(dims, q.options().dtype(dtype));
    };
    const bool outputTokenMajor = tm;
    const auto dqDims = outputTokenMajor ? std::vector<int64_t>{s.b, s.t, s.hk, 128}
                                         : std::vector<int64_t>{s.b, s.hk, s.t, 128};
    const auto dkDims = dqDims;
    const auto dvDims = outputTokenMajor ? std::vector<int64_t>{s.b, s.t, s.hv, 128}
                                         : std::vector<int64_t>{s.b, s.hv, s.t, 128};
    // Finalize writes dBeta and dG directly in public token-major layout when mixed=true.
    const std::vector<int64_t> dbDims{s.b, s.t, s.hv};
    const std::vector<int64_t> dgDims{s.b, s.t, s.hv, 128};

    if (q.is_meta()) {
        Gradients out{empty(dqDims, at::kBFloat16), empty(dkDims, at::kBFloat16),
                      empty(dvDims, at::kBFloat16), empty(dbDims, beta.scalar_type()),
                      empty(dgDims, rawG->scalar_type()), empty({s.hv}, at::kFloat),
                      empty(dtBias ? dtBias->sizes() : at::IntArrayRef({s.hv, 128}), at::kFloat)};
        if (packed) {
            return {out.dq.squeeze(0), out.dk.squeeze(0), out.dv.squeeze(0),
                    out.dBeta.squeeze(0), out.dG.squeeze(0), c10::nullopt, out.dA,
                    dtBias ? OptionalTensor(out.dBias) : c10::nullopt};
        }
        return {out.dq, out.dk, out.dv, out.dBeta, out.dG, c10::nullopt, out.dA,
                dtBias ? OptionalTensor(out.dBias) : c10::nullopt};
    }

    const Platform p;
    if (p.arch22) {
        TORCH_CHECK(s.counts.size() <= 1024, "A2/A3 supports up to 1024 sequences");
    } else {
        TORCH_CHECK(implementation != "legacy" && !sigmoid,
                    "A5 requires auto/optimized and no beta sigmoid");
        TORCH_CHECK(saved || (s.hv <= 256 && s.hv % 8 == 0),
                    "A5 recompute requires H<=256 divisible by 8");
        TORCH_CHECK(v.numel() / 128 <= UINT32_MAX, "A5 token indexing exceeds uint32");
    }

    // Native mixed-layout flags: Recompute and Finalize read q/k/v in their public
    // layout and raw_g in token-major layout on-chip, and Finalize writes dBeta/dG
    // directly in token-major layout without host-side transposes.
    const Layout modelLayout{/*mixed=*/true, /*tokenMajor=*/tm,
                             /*qkHead=*/qRstd.has_value(), /*rawTokenMajor=*/true};
    const auto bias = dtBias ? dtBias->view({s.hv, 128}) : at::zeros({s.hv, 128}, aLog->options());
    const auto betaHead = sigmoid ? batch(*betaEff) : batch(beta).transpose(1, 2).contiguous();

    const auto tokenHead = at::IntArrayRef(heads).slice(packed);
    const std::vector<int64_t> internalHeadDims{s.b, s.hv, s.t, 128};
    const std::vector<int64_t> internalStateDims{s.b, s.chunks, s.hv, 128, 128};
    const at::IntArrayRef internalHead(internalHeadDims);
    const at::IntArrayRef internalState(internalStateDims);

    Tensor values;
    Tensor states;
    Recomputed cache;
    std::vector<Stage> stages;
    stages.reserve(5);
    if (saved) {
        cache = {batch(*gk), batch(*w), Tensor{}, batch(*qg), batch(*kg)};
        values = batch(*vNew);
        states = batch(*h);
    } else {
        cache.gk = empty(internalHead, at::kFloat);
        cache.w = empty(internalHead, at::kBFloat16);
        cache.u = empty(internalHead, at::kBFloat16);
        cache.qg = empty(internalHead, at::kBFloat16);
        cache.kg = empty(internalHead, at::kBFloat16);
        values = empty(internalHead, at::kBFloat16);
        states = empty(internalState, at::kBFloat16);
        stages.push_back(Recompute(s, p, qInput, kInput, vInput, batch(*rawG), betaHead, batch(akk),
                                   *aLog, bias, cache, lowerBound, useGate, useExp2, modelLayout));
        stages.push_back(gdn::FwdH(s, p, cache.kg, cache.w, cache.u, cache.gk, {}, states,
                                   values, {}, useExp2, stateVFirst));
    }

    // Reuse cache.u as prep.dv in recompute mode: FwdH finishes reading cache.u
    // on the same FIFO stream before Prepare writes prep.dv.
    Tensor prepDv = saved ? empty(tokenHead, at::kBFloat16)
                          : (packed ? cache.u.squeeze(0) : cache.u);
    Prepared prep{empty(at::IntArrayRef(matrix).slice(packed), at::kFloat),
                  prepDv, empty(tokenHead, at::kFloat)};

    // A2 Prepare/Dhu share one head-major dO copy with layout NTD (packed) or BNSD (4D).
    // A5 Prepare/Dhu read token-major dO natively except for square shapes (T == H).
    const bool needDoTranspose = p.arch22 || (s.t == s.hv);
    const Tensor dOInput = needDoTranspose ? batch(dO).transpose(1, 2).contiguous() : batch(dO);
    const bool prepareRank3 = packed || (!p.arch22 && !s.counts.empty());
    auto prepareView = [prepareRank3](const Tensor &x) { return prepareRank3 ? x.squeeze(0) : x; };
    const char *prepareLayout = prepareRank3 ? "NTD" : "BNSD";
    stages.push_back(Prepare(s, p, prepareView(batch(aqk)), prepareView(values),
                             prepareView(dOInput), prepareView(states), prep,
                             scale, prepareLayout, stateVFirst));

    Tensor dh = empty(internalState, at::kBFloat16);
    Tensor scan = empty(internalHead, at::kBFloat16);
    const auto dhuDv = packed ? prep.dv.unsqueeze(0) : prep.dv;
    stages.push_back(gdn::Dhu(s, p, cache.qg, cache.kg, cache.w, dOInput, dhuDv, cache.gk, {},
                              dh, {}, scan, scale, useExp2, stateVFirst));

    // After Dhu finishes on the FIFO stream, cache.qg/kg/w (and A2's dOInput) are dead
    // and never read by Finalize. Reuse their storage directly for the output gradients
    // in recompute mode to avoid allocating duplicate multi-GB buffers.
    Tensor outDq = saved ? empty(dqDims, at::kBFloat16) : cache.qg.view(dqDims);
    Tensor outDk = saved ? empty(dkDims, at::kBFloat16) : cache.kg.view(dkDims);
    Tensor outDv = saved ? empty(dvDims, at::kBFloat16) : cache.w.view(dvDims);
    Tensor outDg = (needDoTranspose && dOInput.data_ptr() != dO.data_ptr() &&
                    rawG->scalar_type() == at::kBFloat16)
        ? dOInput.view(dgDims)
        : empty(dgDims, rawG->scalar_type());
    Gradients out{outDq, outDk, outDv, empty(dbDims, beta.scalar_type()),
                  outDg, empty({s.hv}, at::kFloat),
                  empty(dtBias ? dtBias->sizes() : at::IntArrayRef({s.hv, 128}), at::kFloat)};

    // Finalize's tiling processor validates head-major StorageShapes against gk while
    // the kernel uses modelLayout flags (qkTokenMajor/vTokenMajor/rawTokenMajor) to
    // index the physical memory layout directly. Zero-copy views satisfy both.
    const Tensor qFin = qInput.view(internalHead);
    const Tensor kFin = kInput.view(internalHead);
    const Tensor vFin = vInput.view(internalHead);
    const Tensor rawFin = batch(*rawG).view(internalHead);
    FinalizeInputs in{qFin, kFin, vFin, cache.gk, rawFin, betaHead, *aLog, bias,
                      batch(akk), values, states, dh, scan, prep.dAqk, prep.dqRaw,
                      qRstd ? batch(*qRstd) : Tensor{}, kRstd ? batch(*kRstd) : Tensor{}};
    stages.push_back(Finalize(s, p, in, out, scale, lowerBound, sigmoid, allowNeg,
                              modelLayout, outputTokenMajor));
    Run("ChunkKdaBwdDirect", q, s, std::move(stages));

    if (packed) {
        return {out.dq.squeeze(0), out.dk.squeeze(0), out.dv.squeeze(0),
                out.dBeta.squeeze(0), out.dG.squeeze(0), c10::nullopt, out.dA,
                dtBias ? OptionalTensor(out.dBias) : c10::nullopt};
    }
    return {out.dq, out.dk, out.dv, out.dBeta, out.dG, c10::nullopt, out.dA,
            dtBias ? OptionalTensor(out.dBias) : c10::nullopt};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("chunk_kda_bwd_direct(Tensor q, Tensor k, Tensor v, Tensor beta, Tensor? gk, Tensor Aqk, Tensor Akk, Tensor? w, Tensor? qg, Tensor? kg, Tensor? v_new, Tensor? h, Tensor d_o, float scale, Tensor? raw_g=None, Tensor? A_log=None, Tensor? dt_bias=None, Tensor? initial_state=None, Tensor? dht=None, int[]? cu_seqlens=None, int[]? chunk_indices=None, int chunk_size=64, bool safe_gate=True, float lower_bound=-5.0, bool use_gate_in_kernel=True, bool disable_recompute=True, bool use_exp2=True, bool state_v_first=False, str implementation=\"auto\", Tensor? q_rstd=None, Tensor? k_rstd=None, str layout=\"BNSD\", bool use_beta_sigmoid_in_kernel=False, bool allow_neg_eigval=False, Tensor? beta_eff=None) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?, Tensor, Tensor?)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("chunk_kda_bwd_direct", ChunkKdaBwdDirect);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_kda_bwd_direct", ChunkKdaBwdDirect);
}

} // namespace kda
} // namespace ascend_ops
