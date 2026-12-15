// Stable-ABI adapter for npu_chunk_kda_bwd.
// aclnn: aclnnChunkKdaBwd
//
// One operator per file: csrc/src/stable_ops.cpp #includes this file into
// the single translation unit and registers it there.  The per-operator
// contract (schema == run_ == FLA_STABLE_EXEC == aclnn order) is in
// docs/architecture/适配层接入指南.md.

#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"
#include "stable/layout_math.h"

#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace {

using torch::stable::Tensor;
using fla_npu_stable::stable::TensorMeta;
using fla_npu_stable::stable::at_shim::kBFloat16;
using fla_npu_stable::stable::at_shim::kFloat;
using fla_npu_stable::stable::allocate_like;
using fla_npu_stable::stable::allocate_sizes;
using fla_npu_stable::stable::cstr;
using fla_npu_stable::stable::int_array;
using fla_npu_stable::stable::int_values;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::nd_optional_tensor;
using fla_npu_stable::stable::nd_logical_out_tensor;
using fla_npu_stable::stable::nd_tensor;
using fla_npu_stable::stable::optional_tensor;
using fla_npu_stable::stable::out_tensor;
using fla_npu_stable::stable::scalar;
using fla_npu_stable::stable::size_of;
using fla_npu_stable::stable::tensor;

// ---------------------------------------------------------------------------
// npu_chunk_kda_bwd
// ---------------------------------------------------------------------------

// The single-layout contract is shared by A2/A3 and A5 V2. Platform
// eligibility is checked here as well as in Python and the selected ACLNN.
constexpr const char* kChunkKdaBwdLayoutNames[] = {"BSND", "BNSD", "TND", "NTD"};

constexpr const char* kSchema_chunk_kda_bwd =
    "npu_chunk_kda_bwd(Tensor q, Tensor k, Tensor v, Tensor beta, Tensor? gk, "
    "Tensor Aqk, Tensor Akk, Tensor? w, Tensor? qg, Tensor? kg, "
    "Tensor? v_new, Tensor? h, Tensor d_o, Tensor? raw_g, Tensor? A_log, "
    "Tensor? dt_bias, Tensor? cu_seqlens, Tensor? chunk_indices, float scale, "
    "int chunk_size, bool safe_gate, bool use_gate_in_kernel, "
    "float lower_bound, bool disable_recompute, bool use_exp2, "
    "bool state_v_first, bool optimized, Tensor? q_rstd, Tensor? k_rstd, Tensor? beta_eff, "
    "int layout, bool use_beta_sigmoid_in_kernel, "
    "bool allow_neg_eigval, int stream, Tensor? initial_state=None, Tensor? dht=None) "
    "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?, Tensor?, Tensor?)";

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, std::optional<Tensor>,
           std::optional<Tensor>, std::optional<Tensor>>
run_npu_chunk_kda_bwd(
    Tensor q, Tensor k, Tensor v, Tensor beta, std::optional<Tensor> gk, Tensor Aqk, Tensor Akk,
    std::optional<Tensor> w, std::optional<Tensor> qg,
    std::optional<Tensor> kg, std::optional<Tensor> v_new,
    std::optional<Tensor> h, Tensor d_o, std::optional<Tensor> raw_g,
    std::optional<Tensor> A_log, std::optional<Tensor> dt_bias,
    std::optional<Tensor> cu_seqlens, std::optional<Tensor> chunk_indices,
    double scale, int64_t chunk_size, bool safe_gate, bool use_gate_in_kernel,
    double lower_bound, bool disable_recompute, bool use_exp2,
    bool state_v_first, bool optimized, std::optional<Tensor> q_rstd,
    std::optional<Tensor> k_rstd, std::optional<Tensor> beta_eff, int64_t layout,
    bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, int64_t stream,
    std::optional<Tensor> initial_state, std::optional<Tensor> dht) {
  // Direct dispatcher callers must also keep A2/A3 on the original total L2.
  using SocNameFn = const char* (*)();
  const auto soc_name = reinterpret_cast<SocNameFn>(
      fla_npu_stable::Runtime::instance().symbol("aclrtGetSocName"));
  const char* soc = soc_name();
  const bool arch22 = soc && (std::strstr(soc, "Ascend910B") ||
      std::strstr(soc, "Ascend910C") || std::strstr(soc, "Ascend910_93"));
  if (!arch22) {
  if ((A_log.has_value() && meta_of(*A_log).scalar_type != kFloat) ||
      (dt_bias.has_value() && meta_of(*dt_bias).scalar_type != kFloat)) {
    throw std::runtime_error("npu_chunk_kda_bwd: A_log and dt_bias must be FP32.");
  }
  if (!use_gate_in_kernel || !raw_g.has_value() || !A_log.has_value()) {
    throw std::runtime_error("npu_chunk_kda_bwd: use_gate_in_kernel=True requires raw_g and A_log.");
  }
  if (initial_state.has_value() || dht.has_value()) {
    throw std::runtime_error("npu_chunk_kda_bwd: initial_state/dht are not supported on this platform.");
  }
  }
  if (!use_beta_sigmoid_in_kernel && beta_eff.has_value()) {
    throw std::runtime_error("npu_chunk_kda_bwd: beta_eff requires use_beta_sigmoid_in_kernel=True.");
  }
  const bool arch35 = soc && std::strstr(soc, "Ascend950");
  if (!arch22 && (!arch35 || !optimized)) {
    throw std::runtime_error("Single-layout backward requires A2/A3 or A5 V2 (optimized=true)");
  }
  if (arch35 && (beta_eff.has_value() || use_beta_sigmoid_in_kernel || allow_neg_eigval)) {
    throw std::runtime_error("A5 beta sigmoid backward is reserved: beta_eff=None and both flags False required");
  }
  if (!arch22 && disable_recompute && !gk.has_value()) {
    throw std::runtime_error("saved KDA backward requires gk");
  }
  const TensorMeta q_meta = meta_of(q);
  const TensorMeta k_meta = meta_of(k);
  const TensorMeta v_meta = meta_of(v);
  const bool packed = layout == 2 || layout == 3;
  const bool input_tm = layout == 0 || layout == 2;
  if (layout < 0 || layout > 3 || v_meta.ndim != (packed ? 3 : 4) ||
      (packed && !cu_seqlens.has_value())) {
    throw std::runtime_error("KDA backward layout does not match Token rank");
  }
  const size_t first = packed ? 0 : 1;
  const int64_t key_heads = SIZE_OF(v_meta, first + (input_tm ? 1 : 0));
  auto output_shape = v_meta.sizes;
  auto key_shape = output_shape;
  key_shape.back() = SIZE_OF(q_meta, q_meta.ndim - 1);
  auto gate_shape = key_shape;
  if (!input_tm) std::swap(gate_shape.at(first), gate_shape.at(first + 1));
  auto beta_shape = gate_shape;
  beta_shape.pop_back();
  // q/k/v gradients follow layout; gate gradients are always token-major.
  // With rstd, q/k are FP32 normalized caches. Their gradients belong to the
  // original input dtype, which matches v. Without rstd, q/k are raw inputs.
  const bool normalized_qk = q_rstd.has_value();
  auto qk_grad_shape = key_shape;
  if (arch22 && chunk_size == 32 && q_meta.ndim == v_meta.ndim) {
    const int64_t qk_heads =
        SIZE_OF(q_meta, first + (normalized_qk ? 0 : (input_tm ? 1 : 0)));
    qk_grad_shape.at(first + (input_tm ? 1 : 0)) = qk_heads;
  }
  Tensor out_dq = allocate_sizes(qk_grad_shape,
                                 normalized_qk ? v_meta.scalar_type : q_meta.scalar_type, q_meta);
  Tensor out_dk = allocate_sizes(qk_grad_shape,
                                 normalized_qk ? v_meta.scalar_type : k_meta.scalar_type, k_meta);
  Tensor out_dv = allocate_sizes(output_shape, v_meta.scalar_type, v_meta);
  Tensor out_db = allocate_sizes(beta_shape, meta_of(beta).scalar_type, q_meta);
  Tensor out_dg = allocate_sizes(gate_shape, raw_g.has_value() ? meta_of(*raw_g).scalar_type : kFloat, q_meta);
  std::optional<Tensor> out_d_a_log;
  std::optional<Tensor> out_d_dt_bias;
  std::optional<Tensor> out_dh0;
  if (arch22 && initial_state.has_value()) {
    out_dh0 = allocate_sizes(meta_of(*initial_state).sizes, kFloat, q_meta);
  }
  // Parameter gradients are independent of the model token layout.
  if (use_gate_in_kernel) {
    if (A_log.has_value()) out_d_a_log = allocate_sizes({key_heads}, kFloat, q_meta);
    if (dt_bias.has_value()) {
      out_d_dt_bias = allocate_sizes(
          {key_heads, SIZE_OF(q_meta, q_meta.ndim - 1)}, kFloat, q_meta);
    }
  }

  // Keep literal ACLNN names so the offline header/argument checker covers both ABIs.
  const bool device_varlen =
      arch22 && chunk_size == 32 && cu_seqlens.has_value() && !cu_seqlens->is_cpu();
  if (device_varlen) {
    FLA_STABLE_EXEC(
        "aclnnChunkKdaBwdDeviceVarlen", q_meta, stream, nd_tensor(q_meta),
        nd_tensor(k_meta), nd_tensor(v_meta), nd_tensor(meta_of(beta)),
        nd_optional_tensor(gk), nd_tensor(meta_of(Aqk)), nd_tensor(meta_of(Akk)),
        nd_optional_tensor(w), nd_optional_tensor(qg), nd_optional_tensor(kg),
        nd_optional_tensor(v_new), nd_optional_tensor(h),
        nd_tensor(meta_of(d_o)), nd_optional_tensor(raw_g),
        nd_optional_tensor(A_log), nd_optional_tensor(dt_bias),
        nd_optional_tensor(initial_state),
        nd_optional_tensor(dht), nd_optional_tensor(cu_seqlens),
        nd_optional_tensor(chunk_indices), scalar(scale), scalar(chunk_size),
        scalar(safe_gate), scalar(use_gate_in_kernel), scalar(lower_bound),
        scalar(disable_recompute), scalar(use_exp2), scalar(state_v_first),
        nd_optional_tensor(q_rstd), nd_optional_tensor(k_rstd),
        nd_optional_tensor(beta_eff), cstr(kChunkKdaBwdLayoutNames, layout),
        scalar(use_beta_sigmoid_in_kernel), scalar(allow_neg_eigval),
        nd_logical_out_tensor(meta_of(out_dq)),
        nd_logical_out_tensor(meta_of(out_dk)),
        nd_logical_out_tensor(meta_of(out_dv)),
        nd_logical_out_tensor(meta_of(out_db)),
        nd_logical_out_tensor(meta_of(out_dg)),
        /*dh0=*/nd_logical_out_tensor(out_dh0.has_value() ? meta_of(*out_dh0) : TensorMeta()),
        nd_logical_out_tensor(out_d_a_log.has_value() ? meta_of(*out_d_a_log)
                                                      : TensorMeta()),
        nd_logical_out_tensor(out_d_dt_bias.has_value() ? meta_of(*out_d_dt_bias)
                                                        : TensorMeta()));
  } else if (arch22) {
    FLA_STABLE_EXEC(
        "aclnnChunkKdaBwd", q_meta, stream, nd_tensor(q_meta),
        nd_tensor(k_meta), nd_tensor(v_meta), nd_tensor(meta_of(beta)),
        nd_optional_tensor(gk), nd_tensor(meta_of(Aqk)), nd_tensor(meta_of(Akk)),
        nd_optional_tensor(w), nd_optional_tensor(qg), nd_optional_tensor(kg),
        nd_optional_tensor(v_new), nd_optional_tensor(h),
        nd_tensor(meta_of(d_o)), nd_optional_tensor(raw_g),
        nd_optional_tensor(A_log), nd_optional_tensor(dt_bias),
        nd_optional_tensor(initial_state),
        nd_optional_tensor(dht), int_array(cu_seqlens),
        int_array(chunk_indices), scalar(scale), scalar(chunk_size),
        scalar(safe_gate), scalar(use_gate_in_kernel), scalar(lower_bound),
        scalar(disable_recompute), scalar(use_exp2), scalar(state_v_first),
        nd_optional_tensor(q_rstd), nd_optional_tensor(k_rstd),
        nd_optional_tensor(beta_eff), cstr(kChunkKdaBwdLayoutNames, layout),
        scalar(use_beta_sigmoid_in_kernel), scalar(allow_neg_eigval),
        nd_logical_out_tensor(meta_of(out_dq)),
        nd_logical_out_tensor(meta_of(out_dk)),
        nd_logical_out_tensor(meta_of(out_dv)),
        nd_logical_out_tensor(meta_of(out_db)),
        nd_logical_out_tensor(meta_of(out_dg)),
        /*dh0=*/nd_logical_out_tensor(out_dh0.has_value() ? meta_of(*out_dh0) : TensorMeta()),
        nd_logical_out_tensor(out_d_a_log.has_value() ? meta_of(*out_d_a_log)
                                                      : TensorMeta()),
        nd_logical_out_tensor(out_d_dt_bias.has_value() ? meta_of(*out_d_dt_bias)
                                                        : TensorMeta()));
  } else {
    FLA_STABLE_EXEC(
        "aclnnChunkKdaBwdV2", q_meta, stream, nd_tensor(q_meta),
        nd_tensor(k_meta), nd_tensor(v_meta), nd_tensor(meta_of(beta)),
        nd_optional_tensor(gk), nd_tensor(meta_of(Aqk)), nd_tensor(meta_of(Akk)),
        nd_optional_tensor(w), nd_optional_tensor(qg), nd_optional_tensor(kg),
        nd_optional_tensor(v_new), nd_optional_tensor(h),
        nd_tensor(meta_of(d_o)), nd_optional_tensor(raw_g),
        nd_optional_tensor(A_log), nd_optional_tensor(dt_bias),
        /*initial_state=*/nd_optional_tensor(std::nullopt),
        /*dht=*/nd_optional_tensor(std::nullopt), int_array(cu_seqlens),
        int_array(chunk_indices), scalar(scale), scalar(chunk_size),
        scalar(safe_gate), scalar(use_gate_in_kernel), scalar(lower_bound),
        scalar(disable_recompute), scalar(use_exp2), scalar(state_v_first),
        nd_optional_tensor(q_rstd), nd_optional_tensor(k_rstd),
        nd_optional_tensor(beta_eff), cstr(kChunkKdaBwdLayoutNames, layout),
        scalar(use_beta_sigmoid_in_kernel), scalar(allow_neg_eigval),
        nd_logical_out_tensor(meta_of(out_dq)),
        nd_logical_out_tensor(meta_of(out_dk)),
        nd_logical_out_tensor(meta_of(out_dv)),
        nd_logical_out_tensor(meta_of(out_db)),
        nd_logical_out_tensor(meta_of(out_dg)),
        /*dh0=*/nd_logical_out_tensor(TensorMeta()),
        nd_logical_out_tensor(out_d_a_log.has_value() ? meta_of(*out_d_a_log)
                                                      : TensorMeta()),
        nd_logical_out_tensor(out_d_dt_bias.has_value() ? meta_of(*out_d_dt_bias)
                                                        : TensorMeta()));
  }
  return std::make_tuple(out_dq, out_dk, out_dv, out_db, out_dg,
                         out_dh0, out_d_a_log, out_d_dt_bias);
}

}  // namespace
