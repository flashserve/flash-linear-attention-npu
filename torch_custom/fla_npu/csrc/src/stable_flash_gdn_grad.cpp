// Stable-ABI adapter for npu_flash_gdn_grad.
// aclnn: aclnnFlashGdnGrad
//
// Zero validation or range interception here: every check and structured
// errmsg is owned by aclnnFlashGdnGradGetWorkspaceSize / host tiling.

#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"

#include <cstdint>
#include <optional>
#include <tuple>

namespace {

using torch::stable::Tensor;
using fla_npu_stable::stable::TensorMeta;
using fla_npu_stable::stable::at_shim::kFloat;
using fla_npu_stable::stable::allocate_sizes;
using fla_npu_stable::stable::cstr;
using fla_npu_stable::stable::int_array;
using fla_npu_stable::stable::logical_optional_tensor;
using fla_npu_stable::stable::logical_out_tensor;
using fla_npu_stable::stable::logical_tensor;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::scalar;

constexpr const char* kFlashGdnGradLayoutNames[] = {
    "TND", "BSND", "BNSD", "INVALID"};

constexpr const char* kSchema_flash_gdn_grad =
    "npu_flash_gdn_grad(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
    "Tensor d_o, Tensor? dht, Tensor? Aqk, Tensor? Akk, Tensor? metadata, "
    "Tensor? initial_state, Tensor? chunk_states, Tensor? w, Tensor? u, "
    "Tensor? v_new, Tensor? qg, Tensor? kg, Tensor? g_cumsum, Tensor? q_rstd, "
    "Tensor? k_rstd, Tensor? beta_sigmoid, Tensor? A_log, Tensor? dt_bias, "
    "Tensor? cu_seqlens, Tensor? cu_seqlens_cpu, Tensor? seqused, "
    "float scale, bool use_scale_default, bool use_qk_l2norm_in_kernel, "
    "bool use_gate_in_kernel, bool use_beta_sigmoid_in_kernel, "
    "bool allow_neg_eigval, bool disable_recompute, int layout, int stream) "
    "-> (Tensor, Tensor, Tensor, Tensor?, Tensor, Tensor, Tensor?, Tensor?)";

std::tuple<Tensor, Tensor, Tensor, std::optional<Tensor>, Tensor, Tensor,
           std::optional<Tensor>, std::optional<Tensor>>
run_npu_flash_gdn_grad(
    Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor d_o,
    std::optional<Tensor> dht, std::optional<Tensor> Aqk,
    std::optional<Tensor> Akk, std::optional<Tensor> metadata,
    std::optional<Tensor> initial_state, std::optional<Tensor> chunk_states,
    std::optional<Tensor> w, std::optional<Tensor> u,
    std::optional<Tensor> v_new, std::optional<Tensor> qg,
    std::optional<Tensor> kg, std::optional<Tensor> g_cumsum,
    std::optional<Tensor> q_rstd, std::optional<Tensor> k_rstd,
    std::optional<Tensor> beta_sigmoid, std::optional<Tensor> A_log,
    std::optional<Tensor> dt_bias, std::optional<Tensor> cu_seqlens,
    std::optional<Tensor> cu_seqlens_cpu, std::optional<Tensor> seqused,
    double scale, bool use_scale_default, bool use_qk_l2norm_in_kernel,
    bool use_gate_in_kernel, bool use_beta_sigmoid_in_kernel,
    bool allow_neg_eigval, bool disable_recompute, int64_t layout,
    int64_t stream) {
  const TensorMeta q_meta = meta_of(q);
  const TensorMeta k_meta = meta_of(k);
  const TensorMeta v_meta = meta_of(v);
  const TensorMeta g_meta = meta_of(g);
  const TensorMeta beta_meta = meta_of(beta);

  Tensor out_dq = allocate_sizes(q_meta.sizes, q_meta.scalar_type, q_meta);
  Tensor out_dk = allocate_sizes(k_meta.sizes, k_meta.scalar_type, k_meta);
  Tensor out_dv = allocate_sizes(v_meta.sizes, v_meta.scalar_type, v_meta);
  Tensor out_dg = allocate_sizes(g_meta.sizes, g_meta.scalar_type, g_meta);
  Tensor out_dbeta =
      allocate_sizes(beta_meta.sizes, beta_meta.scalar_type, beta_meta);

  std::optional<Tensor> out_dh0;
  if (initial_state.has_value()) {
    const TensorMeta h0_meta = meta_of(*initial_state);
    out_dh0 = allocate_sizes(h0_meta.sizes, kFloat, h0_meta);
  }
  std::optional<Tensor> out_d_a_log;
  if (use_gate_in_kernel && A_log.has_value()) {
    const TensorMeta a_meta = meta_of(*A_log);
    out_d_a_log = allocate_sizes(a_meta.sizes, kFloat, a_meta);
  }
  std::optional<Tensor> out_d_bias;
  if (use_gate_in_kernel && dt_bias.has_value()) {
    const TensorMeta b_meta = meta_of(*dt_bias);
    out_d_bias = allocate_sizes(b_meta.sizes, kFloat, b_meta);
  }

  const int64_t clamped_layout =
      (layout >= 0 && layout < 4) ? layout : 3;

  FLA_STABLE_EXEC(
      "aclnnFlashGdnGrad", q_meta, stream,
      logical_tensor(q_meta),
      logical_tensor(k_meta),
      logical_tensor(v_meta),
      logical_tensor(g_meta),
      logical_tensor(beta_meta),
      logical_tensor(meta_of(d_o)),
      logical_optional_tensor(dht),
      logical_optional_tensor(Aqk),
      logical_optional_tensor(Akk),
      logical_optional_tensor(metadata),
      logical_optional_tensor(initial_state),
      logical_optional_tensor(chunk_states),
      logical_optional_tensor(w),
      logical_optional_tensor(u),
      logical_optional_tensor(v_new),
      logical_optional_tensor(qg),
      logical_optional_tensor(kg),
      logical_optional_tensor(g_cumsum),
      logical_optional_tensor(q_rstd),
      logical_optional_tensor(k_rstd),
      logical_optional_tensor(beta_sigmoid),
      logical_optional_tensor(A_log),
      logical_optional_tensor(dt_bias),
      logical_optional_tensor(cu_seqlens),
      int_array(cu_seqlens_cpu),
      logical_optional_tensor(seqused),
      scalar(scale),
      scalar(use_scale_default),
      scalar(use_qk_l2norm_in_kernel),
      scalar(use_gate_in_kernel),
      scalar(use_beta_sigmoid_in_kernel),
      scalar(allow_neg_eigval),
      scalar(disable_recompute),
      cstr(kFlashGdnGradLayoutNames, clamped_layout),
      logical_out_tensor(meta_of(out_dq)),
      logical_out_tensor(meta_of(out_dk)),
      logical_out_tensor(meta_of(out_dv)),
      logical_out_tensor(out_dh0.has_value() ? meta_of(*out_dh0)
                                             : TensorMeta()),
      logical_out_tensor(meta_of(out_dg)),
      logical_out_tensor(meta_of(out_dbeta)),
      logical_out_tensor(out_d_a_log.has_value() ? meta_of(*out_d_a_log)
                                                 : TensorMeta()),
      logical_out_tensor(out_d_bias.has_value() ? meta_of(*out_d_bias)
                                                : TensorMeta()));

  return std::make_tuple(out_dq, out_dk, out_dv, out_dh0, out_dg, out_dbeta,
                         out_d_a_log, out_d_bias);
}

}  // namespace
