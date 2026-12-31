// SPDX-License-Identifier: BSD-3-Clause
#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"
#include "stable/flashgdn_output_shapes.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using torch::stable::Tensor;
using fla_npu_stable::stable::TensorMeta;

// int_values() copies an entire allocation. FlashGdn accepts a logical
// slice of that allocation; even a contiguous slice can have both a prefix
// and a suffix outside the view. Never dereference a device pointer here.
std::vector<int64_t> flashgdn_boundaries(const std::optional<Tensor>& cu) {
  if (!cu) return {};
  const auto m = fla_npu_stable::stable::meta_of(*cu);
  constexpr int32_t kCpu = 0;
  if (m.device_type != kCpu || m.scalar_type != fla_npu_stable::stable::at_shim::kLong || m.ndim != 1) {
    throw std::runtime_error("cu_seqlens: the Stable int-array transport requires a 1D CPU int64 tensor");
  }
  const auto size = m.sizes[0];
  if (!size) return {};
  const auto* first = static_cast<const int64_t*>(m.data) + m.storage_offset;
  if (m.strides[0] == 1) return std::vector<int64_t>(first, first + size);
  std::vector<int64_t> values(static_cast<size_t>(size));
  for (int64_t i = 0; i < size; ++i) values[i] = first[i * m.strides[0]];
  return values;
}

// ACLNN describes logical [B,]T,H,D. Reorder descriptor axes only: no
// tensor operation, new storage or change to the caller's pointer/offset.
TensorMeta token_descriptor(TensorMeta meta, bool head_first) {
  if (head_first && meta.ndim >= 3) {
    const auto t = meta.ndim - 3;
    std::swap(meta.sizes[t], meta.sizes[t + 1]);
    std::swap(meta.strides[t], meta.strides[t + 1]);
    // Only the normalized output views need logical storage. Derive it
    // from actual strides, never from the layout label of an input.
    meta.contiguous = meta.strides[t + 2] == 1 && meta.strides[t + 1] == meta.sizes[t + 2] &&
                      meta.strides[t] == meta.sizes[t + 1] * meta.sizes[t + 2] &&
                      (t == 0 || meta.strides[0] == meta.sizes[t] * meta.strides[t]);
  }
  return meta;
}

constexpr const char* kSchema_flashgdn_fwd =
    "npu_flashgdn_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
    "Tensor? cu_seqlens, Tensor? initial_state, Tensor? a_log, Tensor? dt_bias, "
    "float scale, int layout, int chunk_size, bool use_exp2, "
    "bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel, "
    "bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, "
    "bool disable_recompute, bool return_intermediate_states, bool state_v_first, "
    "bool output_final_state, int stream) -> (Tensor, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, "
    "Tensor?, Tensor?, Tensor?, Tensor?)";

std::tuple<Tensor, std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>,
           std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>,
           std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>>
run_npu_flashgdn_fwd(
    Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta,
    std::optional<Tensor> cu_seqlens, std::optional<Tensor> initial_state,
    std::optional<Tensor> a_log, std::optional<Tensor> dt_bias,
    double scale, int64_t layout, int64_t chunk_size, bool use_exp2,
    bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel,
    bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval,
    bool disable_recompute, bool return_intermediate_states, bool state_v_first,
    bool output_final_state, int64_t stream) {
  using namespace fla_npu_stable::stable;
  const bool head_first = layout == 1 || layout == 3;
  const auto q_meta = token_descriptor(meta_of(q), head_first);
  const auto k_meta = token_descriptor(meta_of(k), head_first);
  const auto v_meta = token_descriptor(meta_of(v), head_first);
  const auto state_meta = meta_or_undefined(initial_state);
  const auto boundaries = flashgdn_boundaries(cu_seqlens);
  const auto shapes = flashgdn_output_shapes(q_meta.sizes, v_meta.sizes,
      boundaries, cu_seqlens.has_value(), chunk_size);
  const auto optional_output = [&](bool enabled, const std::vector<int64_t>& shape,
                                   int32_t dtype) -> std::optional<Tensor> {
    if (!enabled) {
      return std::nullopt;
    }
    return allocate_sizes(shape, dtype, q_meta);
  };
  const auto state_dtype = state_meta.defined ? state_meta.scalar_type : at_shim::kFloat;
  auto o = allocate_sizes(shapes.o, v_meta.scalar_type, q_meta);
  auto ht = optional_output(output_final_state, shapes.ht, state_dtype);
  auto g_cumsum = optional_output(disable_recompute, shapes.gate, at_shim::kFloat);
  auto a = optional_output(disable_recompute, shapes.a, at_shim::kBFloat16);
  auto beta_eff = optional_output(use_beta_sigmoid_in_kernel, shapes.gate, at_shim::kFloat);
  auto h = optional_output(return_intermediate_states, shapes.h, at_shim::kBFloat16);
  const bool save_norm = disable_recompute && use_qk_l2norm_in_kernel;
  // The kernel writes hats in BTHD storage. Expose BHTD to head-first
  // callers with those same strides, also for packed inputs (B=1).
  const auto allocate_hat = [&]() -> std::optional<Tensor> {
    if (!head_first || !save_norm || shapes.hat.size() != 4) {
      return optional_output(save_norm, shapes.hat, at_shim::kBFloat16);
    }
    const auto& shape = shapes.hat;
    const int64_t sizes[] = {shape[0], shape[2], shape[1], shape[3]};
    const int64_t strides[] = {shape[1] * shape[2] * shape[3], shape[3], shape[2] * shape[3], 1};
    AtenTensorHandle handle = nullptr;
    TORCH_ERROR_CODE_CHECK(aoti_torch_empty_strided(4, sizes, strides, at_shim::kBFloat16,
                                                    q_meta.device_type, q_meta.device_index, &handle));
    return Tensor(handle);
  };
  auto q_hat = allocate_hat();
  auto k_hat = allocate_hat();
  auto q_rstd = optional_output(save_norm, shapes.rstd, at_shim::kFloat);
  auto k_rstd = optional_output(save_norm, shapes.rstd, at_shim::kFloat);

  // Even a contiguous input can be an offset slice of a larger storage. Use
  // its actual storage span, not the view numel, for ACLNN's bounds checks.
  FLA_STABLE_EXEC(
      "aclnnFlashGdnFwd", q_meta, stream, TensorArg(q_meta, kAclFormatNd),
      TensorArg(k_meta, kAclFormatNd), TensorArg(v_meta, kAclFormatNd),
      TensorArg(meta_of(g), kAclFormatNd), TensorArg(meta_of(beta), kAclFormatNd),
      int_array(boundaries), TensorArg(state_meta, kAclFormatNd),
      TensorArg(meta_or_undefined(a_log), kAclFormatNd),
      TensorArg(meta_or_undefined(dt_bias), kAclFormatNd),
      scalar(scale), scalar(layout), scalar(chunk_size), scalar(use_exp2),
      scalar(use_qk_l2norm_in_kernel), scalar(use_gate_in_kernel),
      scalar(use_beta_sigmoid_in_kernel), scalar(allow_neg_eigval),
      scalar(disable_recompute), scalar(return_intermediate_states), scalar(state_v_first),
      nd_logical_out_tensor(meta_of(o)), nd_logical_out_tensor(meta_or_undefined(ht)),
      nd_logical_out_tensor(meta_or_undefined(g_cumsum)),
      nd_logical_out_tensor(meta_or_undefined(a)),
      nd_logical_out_tensor(meta_or_undefined(beta_eff)),
      nd_logical_out_tensor(meta_or_undefined(h)),
      nd_logical_out_tensor(token_descriptor(meta_or_undefined(q_hat), head_first)),
      nd_logical_out_tensor(token_descriptor(meta_or_undefined(k_hat), head_first)),
      nd_logical_out_tensor(meta_or_undefined(q_rstd)),
      nd_logical_out_tensor(meta_or_undefined(k_rstd)));
  return {o, ht, g_cumsum, a, beta_eff, h, q_hat, k_hat, q_rstd, k_rstd};
}

}  // namespace
