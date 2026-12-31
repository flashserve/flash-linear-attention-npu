// Internal out variant. Each optional destination enables its own cache.
#include "stable/boxed.h"
#include "stable/exec.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>

namespace {
using torch::stable::Tensor;
using fla_npu_stable::stable::TensorMeta;
using fla_npu_stable::stable::cstr;
using fla_npu_stable::stable::int_array;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::nd_optional_tensor;
using fla_npu_stable::stable::nd_out_tensor;
using fla_npu_stable::stable::nd_tensor;
using fla_npu_stable::stable::scalar;

constexpr const char* kFlashKdaFwdLayouts[] = {"BSND", "BNSD", "TND", "NTD"};

// int_array reads the complete backing storage on the host.
void check_flash_kda_lengths(const std::optional<Tensor>& values, const char* name) {
  if (!values) {
    return;
  }
  const auto meta = meta_of(*values);
  if (meta.device_type != aoti_torch_device_type_cpu() || meta.ndim != 1 ||
      !meta.contiguous || meta.storage_offset != 0 ||
      meta.sizes[0] != meta.storage_numel || meta.sizes[0] == 0) {
    throw std::runtime_error(std::string("_flash_kda_fwd: ") + name +
                             " must be a nonempty CPU vector with its own storage");
  }
}

std::tuple<> run_flash_kda_fwd(
    Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta,
    std::optional<Tensor> initial_state, std::optional<Tensor> a_log,
    std::optional<Tensor> dt_bias, std::optional<Tensor> cu_seqlens,
    std::optional<Tensor> seqused, double scale, double epsilon,
    bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel,
    bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval,
    bool has_lower_bound, double lower_bound, bool state_v_first, int64_t layout,
    Tensor attn, std::optional<Tensor> final_state,
    std::optional<Tensor> chunk_states, std::optional<Tensor> aqk,
    std::optional<Tensor> akk, std::optional<Tensor> w, std::optional<Tensor> u,
    std::optional<Tensor> qg, std::optional<Tensor> kg,
    std::optional<Tensor> v_new, std::optional<Tensor> g_cumsum,
    std::optional<Tensor> q_norm, std::optional<Tensor> q_rstd,
    std::optional<Tensor> k_norm, std::optional<Tensor> k_rstd,
    std::optional<Tensor> beta_activated, int64_t stream) {
  check_flash_kda_lengths(cu_seqlens, "cu_seqlens");
  check_flash_kda_lengths(seqused, "seqused");
  const auto q_meta = meta_of(q);
  const auto npu = aoti_torch_device_type_privateuse1();
  const auto checked = [&](TensorMeta meta, const char* name, bool strided = false) {
    if (meta.device_type != npu || meta.device_index != q_meta.device_index) {
      throw std::runtime_error(std::string("_flash_kda_fwd: ") + name +
                               " must be on the same NPU as q");
    }
    if (!strided && !meta.contiguous) {
      throw std::runtime_error(std::string("_flash_kda_fwd: ") + name +
                               " must be contiguous");
    }
    return meta;
  };
  const auto optional = [&](const std::optional<Tensor>& value, const char* name)
      -> std::optional<TensorMeta> {
    if (!value) {
      return std::nullopt;
    }
    return checked(meta_of(*value), name);
  };
  FLA_STABLE_EXEC(
      "aclnnInnerFlashKdaFwd", q_meta, stream,
      nd_tensor(checked(q_meta, "q", true)),
      nd_tensor(checked(meta_of(k), "k", true)),
      nd_tensor(checked(meta_of(v), "v", true)),
      nd_tensor(checked(meta_of(g), "g")),
      nd_tensor(checked(meta_of(beta), "beta")),
      nd_optional_tensor(optional(initial_state, "initial_state")),
      nd_optional_tensor(optional(a_log, "a_log")),
      nd_optional_tensor(optional(dt_bias, "dt_bias")),
      int_array(cu_seqlens), int_array(seqused), scalar(scale), scalar(epsilon),
      scalar(use_qk_l2norm_in_kernel), scalar(use_gate_in_kernel),
      scalar(use_beta_sigmoid_in_kernel), scalar(allow_neg_eigval),
      scalar(has_lower_bound), scalar(lower_bound), scalar(state_v_first),
      cstr(kFlashKdaFwdLayouts, layout),
      nd_out_tensor(checked(meta_of(attn), "attn")),
      nd_optional_tensor(optional(final_state, "final_state")),
      nd_optional_tensor(optional(chunk_states, "chunk_states")),
      nd_optional_tensor(optional(aqk, "aqk")),
      nd_optional_tensor(optional(akk, "akk")),
      nd_optional_tensor(optional(w, "w")),
      nd_optional_tensor(optional(u, "u")),
      nd_optional_tensor(optional(qg, "qg")),
      nd_optional_tensor(optional(kg, "kg")),
      nd_optional_tensor(optional(v_new, "v_new")),
      nd_optional_tensor(optional(g_cumsum, "g_cumsum")),
      nd_optional_tensor(optional(q_norm, "q_norm")),
      nd_optional_tensor(optional(q_rstd, "q_rstd")),
      nd_optional_tensor(optional(k_norm, "k_norm")),
      nd_optional_tensor(optional(k_rstd, "k_rstd")),
      nd_optional_tensor(optional(beta_activated, "beta_activated")));
  return {};
}
}  // namespace
