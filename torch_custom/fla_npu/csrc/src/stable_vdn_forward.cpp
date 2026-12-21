// SPDX-License-Identifier: BSD-3-Clause
// Stable-ABI adapter for npu_vdn_forward.
#include "stable/boxed.h"
#include "stable/exec.h"

#include <cstdint>
#include <optional>
#include <stdexcept>

namespace {
using torch::stable::Tensor;
using fla_npu_stable::stable::TensorArg;
using fla_npu_stable::stable::TensorMeta;
using fla_npu_stable::stable::allocate_like;
using fla_npu_stable::stable::kAclFormatNd;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::nd_out_tensor;
using fla_npu_stable::stable::scalar;

constexpr const char* kSchema_vdn_forward =
    "npu_vdn_forward(Tensor q, Tensor k, Tensor v, Tensor beta, Tensor bounds, "
    "Tensor frame_mean, Tensor down_weight, Tensor up_weight, Tensor dt_bias, "
    "Tensor a_log, Tensor? text_k, Tensor? text_v, Tensor? text_beta, "
    "Tensor? k_spatial, Tensor? k_temporal, Tensor? v_spatial, Tensor? v_temporal, "
    "int grid_h, int grid_w, int frame_tile, int stream) -> Tensor";

Tensor run_npu_vdn_forward(
    Tensor q, Tensor k, Tensor v, Tensor beta, Tensor bounds, Tensor frame_mean,
    Tensor down_weight, Tensor up_weight, Tensor dt_bias, Tensor a_log,
    std::optional<Tensor> text_k, std::optional<Tensor> text_v,
    std::optional<Tensor> text_beta, std::optional<Tensor> k_spatial,
    std::optional<Tensor> k_temporal, std::optional<Tensor> v_spatial,
    std::optional<Tensor> v_temporal, int64_t grid_h, int64_t grid_w,
    int64_t frame_tile, int64_t stream) {
  const TensorMeta query = meta_of(q);
  if (query.device_type != aoti_torch_device_type_privateuse1() ||
      query.ndim != 4 || query.scalar_type != aoti_torch_dtype_bfloat16()) {
    throw std::invalid_argument("npu_vdn_forward: expected a 4-D BF16 NPU query");
  }
  // ACL descriptors carry storage and strides but no device identity.
  const auto checked = [&](const Tensor& input) {
    auto meta = meta_of(input);
    if (meta.device_type != query.device_type || meta.device_index != query.device_index) {
      throw std::invalid_argument("npu_vdn_forward: all inputs must be on the same NPU");
    }
    return meta;
  };
  const auto optional = [&](const std::optional<Tensor>& input) {
    return input ? checked(*input) : TensorMeta();
  };

  // Q/K/V and text may be views. Describe the original storage with its
  // offset and strides, and allocate the result in contiguous [F,H,S,D].
  Tensor out = allocate_like(query);
  FLA_STABLE_EXEC(
      "aclnnVdnForward", query, stream,
      TensorArg(query, kAclFormatNd), TensorArg(checked(k), kAclFormatNd),
      TensorArg(checked(v), kAclFormatNd), TensorArg(checked(beta), kAclFormatNd),
      TensorArg(checked(bounds), kAclFormatNd), TensorArg(checked(frame_mean), kAclFormatNd),
      TensorArg(checked(down_weight), kAclFormatNd), TensorArg(checked(up_weight), kAclFormatNd),
      TensorArg(checked(dt_bias), kAclFormatNd), TensorArg(checked(a_log), kAclFormatNd),
      TensorArg(optional(text_k), kAclFormatNd), TensorArg(optional(text_v), kAclFormatNd),
      TensorArg(optional(text_beta), kAclFormatNd), TensorArg(optional(k_spatial), kAclFormatNd),
      TensorArg(optional(k_temporal), kAclFormatNd), TensorArg(optional(v_spatial), kAclFormatNd),
      TensorArg(optional(v_temporal), kAclFormatNd),
      scalar(grid_h), scalar(grid_w), scalar(frame_tile), nd_out_tensor(meta_of(out)));
  return out;
}
}  // namespace
