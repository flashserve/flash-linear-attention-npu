/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "chunk_gated_delta_rule_bwd_direct.h"

namespace ascend_ops::gdn {
namespace {
using BackwardResult = std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, OptionalTensor, OptionalTensor, OptionalTensor>;

Tensor HeadMajor(const Tensor &x, at::ScalarType dtype)
{
    return x.to(dtype).transpose(1, 2).contiguous();
}

Tensor SequenceMajor(const Tensor &x, at::ScalarType dtype)
{
    return x.transpose(1, 2).contiguous().to(dtype);
}

BackwardResult ChunkGatedDeltaRuleBwdDirect(
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g, const Tensor &beta, const Tensor &a,
    const Tensor &dO, double scale, int64_t chunk, Ints cu, Ints indices, const OptionalTensor &initial,
    const OptionalTensor &dht, const OptionalTensor &qRstd, const OptionalTensor &kRstd,
    const OptionalTensor &betaRaw, bool useExp2, bool norm, bool useGate, bool sigmoid,
    bool /*allowNegEigval*/, bool /*returnIntermediateStates*/, bool stateVFirst,
    const OptionalTensor & /*aLog*/, const OptionalTensor & /*dtBias*/, const std::string &layout)
{
    const c10::OptionalDeviceGuard guard(q.device());
    const bool tokenMajor = layout == "BSND" || layout == "TND";
    TORCH_CHECK(tokenMajor || layout == "BNSD" || layout == "NTD", "layout must be BNSD, BSND, NTD or TND");
    TORCH_CHECK(!useGate, "use_gate_in_kernel=True is unsupported");
    TORCH_CHECK(q.dim() == 4 && v.dim() == 4, "expected rank-4 q and v");
    Shape s(q, v, chunk, cu, indices, tokenMajor);
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && s.v == 128 && chunk == 64 && s.hv / s.hk <= 16,
                "GDN backward requires BF16, K=V=128, chunk_size=64 and HV/HK in [1, 16]");
    TORCH_CHECK(!tokenMajor || (s.hv <= (1 << 24) && v.numel() <= INT64_MAX / 2),
                "BSND/TND address out of range");
    TORCH_CHECK(std::isfinite(scale), "scale must be finite");
    Check(k, q, q.sizes(), at::kBFloat16, "k");
    Check(v, q, v.sizes(), at::kBFloat16, "v");
    Check(dO, q, {s.b, s.t, s.hv, 128}, at::kBFloat16, "d_o");
    Check(a, q, {s.b, s.hv, s.t, 64}, at::kBFloat16, "A");
    TORCH_CHECK(GateType(g, q) && GateType(beta, q), "g and beta must be BF16 or FP32");
    Check(g, q, {s.b, s.t, s.hv}, g.scalar_type(), "g");
    Check(beta, q, g.sizes(), beta.scalar_type(), "beta");
    TORCH_CHECK(norm == qRstd.has_value() && norm == kRstd.has_value(),
                "provide q_rstd and k_rstd exactly when use_qk_l2norm_in_kernel=True");
    TORCH_CHECK(sigmoid == betaRaw.has_value(), "provide beta_raw exactly when use_beta_sigmoid_in_kernel=True");
    if (norm) {
        Check(*qRstd, q, {s.b, s.hk, s.t}, at::kFloat, "q_rstd");
        Check(*kRstd, q, qRstd->sizes(), at::kFloat, "k_rstd");
    }
    if (sigmoid) {
        Check(*betaRaw, q, beta.sizes(), beta.scalar_type(), "beta_raw");
    }
    if (initial) {
        Check(*initial, q, {s.sequences, s.hv, 128, 128}, at::kBFloat16, "initial_state");
    }
    if (dht) {
        Check(*dht, q, {s.sequences, s.hv, 128, 128}, at::kBFloat16, "dht");
    }

    // Validate every input shape before handling empty tensors. This prevents a
    // mismatched d_o with zero tokens from bypassing validation and returning
    // uninitialized gradients.
    if (!q.numel() || !k.numel() || !v.numel() || !g.numel() || !beta.numel() || !a.numel() || !dO.numel()) {
        const int64_t dims[] = {q.size(0), q.size(tokenMajor ? 1 : 2), v.size(tokenMajor ? 2 : 1)};
        return {at::empty(q.sizes(), q.options()), at::empty(k.sizes(), k.options()), at::empty(v.sizes(), v.options()),
                at::empty(dims, beta.options()), at::empty(dims, g.options()),
                initial ? OptionalTensor(at::empty(initial->sizes(), initial->options())) : c10::nullopt,
                c10::nullopt, c10::nullopt};
    }

    // Q/K/V keep their public layout. All stages share the BNSD dO and BNS gates.
    const auto gateType = g.scalar_type() == at::kFloat || beta.scalar_type() == at::kFloat
                          ? at::kFloat : at::kBFloat16;
    const auto opt = q.options();
    // Queue the dO transpose while the host prepares the outputs and stage buffers.
    auto dOHead = q.is_meta() ? Tensor{} : dO.transpose(1, 2).contiguous();
    auto dh0 = initial ? at::empty(initial->sizes(), opt) : Tensor{};
    Gradients out{at::empty(q.sizes(), opt), at::empty(k.sizes(), opt), at::empty(v.sizes(), opt),
                  at::empty({s.b, s.hv, s.t}, opt.dtype(gateType)),
                  at::empty({s.b, s.hv, s.t}, opt.dtype(gateType))};
    if (!q.is_meta()) {
        Platform p;
        auto w = at::empty({s.b, s.hv, s.t, 128}, opt);
        auto u = at::empty_like(w);
        auto dvLocal = at::empty_like(w);
        auto h = at::empty({s.b, s.chunks, s.hv, 128, 128}, opt);
        auto initialKv = initial ? (stateVFirst ? initial->transpose(2, 3) : *initial).contiguous() : Tensor{};
        // FwdH finishes consuming u before DHU writes dv2 to the same buffer.
        FinalizeInputs in{q.contiguous(), k.contiguous(), v.contiguous(), at::empty_like(w),
                          dOHead, u, HeadMajor(g, gateType), HeadMajor(beta, gateType),
                          h, at::empty_like(h), a.contiguous(), norm ? qRstd->contiguous() : Tensor{},
                          norm ? kRstd->contiguous() : Tensor{}, sigmoid ? HeadMajor(*betaRaw, gateType) : Tensor{}};
        Run("ChunkGatedDeltaRuleBwdDirect", q, s, {
            Intra(s, p, in.q, in.k, in.v, in.g, in.beta, in.a, in.dO, w, u, dvLocal, scale, useExp2),
            FwdH(s, p, in.k, w, u, in.g, initialKv, h, in.vNew, Tensor{}, useExp2, false),
            Dhu(s, p, in.q, in.k, w, in.dO, dvLocal, in.g, dht ? dht->contiguous() : Tensor{},
                in.dh, dh0, in.du, scale, useExp2, stateVFirst),
            Finalize(s, p, in, out, scale, norm, sigmoid, false, useExp2)});
    }
    return {out.dq, out.dk, out.dv, SequenceMajor(out.dBeta, beta.scalar_type()), SequenceMajor(out.dG, g.scalar_type()),
            initial ? OptionalTensor(dh0) : c10::nullopt, c10::nullopt, c10::nullopt};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("chunk_gated_delta_rule_bwd_direct(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor A, Tensor d_o, "
          "float scale, *, int chunk_size=64, int[]? cu_seqlens=None, int[]? chunk_indices=None, "
          "Tensor? initial_state=None, Tensor? dht=None, Tensor? q_rstd=None, Tensor? k_rstd=None, "
          "Tensor? beta_raw=None, bool use_exp2=False, bool use_qk_l2norm_in_kernel=False, "
          "bool use_gate_in_kernel=False, bool use_beta_sigmoid_in_kernel=False, bool allow_neg_eigval=False, "
          "bool return_intermediate_states=False, bool state_v_first=False, Tensor? a_log=None, "
          "Tensor? dt_bias=None, str layout='BNSD') -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?, Tensor?, Tensor?)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("chunk_gated_delta_rule_bwd_direct", ChunkGatedDeltaRuleBwdDirect);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_gated_delta_rule_bwd_direct", ChunkGatedDeltaRuleBwdDirect);
}
} // namespace ascend_ops::gdn
