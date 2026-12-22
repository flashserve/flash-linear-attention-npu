// SPDX-License-Identifier: BSD-3-Clause
// Stable-ABI adapter for npu_vdn_forward.
// aclnn: aclnnInnerVdnForward
//
// One operator per file: csrc/src/stable_ops.cpp #includes this file into
// the single translation unit and registers it there.  The per-operator
// contract (schema == run_ == FLA_STABLE_EXEC == aclnn order) is in
// docs/architecture/适配层接入指南.md.

#include "stable/boxed.h"
#include "stable/exec.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

using torch::stable::Tensor;
using fla_npu_stable::stable::TensorMeta;
using fla_npu_stable::stable::allocate_sizes;
using fla_npu_stable::stable::element_size;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::nd_logical_out_tensor;
using fla_npu_stable::stable::nd_tensor;
using fla_npu_stable::stable::scalar;

// ---------------------------------------------------------------------------
// npu_vdn_forward
// ---------------------------------------------------------------------------

constexpr const char* kSchema_vdn_forward =
    "npu_vdn_forward(Tensor q, Tensor k, Tensor v, Tensor beta, Tensor bounds, "
    "Tensor frame_mean, Tensor down_weight, Tensor up_weight, Tensor dt_bias, "
    "Tensor a_log, Tensor? text_k, Tensor? text_v, Tensor? text_beta, "
    "Tensor? k_spatial, Tensor? k_temporal, Tensor? v_spatial, "
    "Tensor? v_temporal, "
    "int grid_h, int grid_w, int frame_tile, int stream) -> Tensor";

enum class VdnInput { Dense, Strided, Bounds, Projection, ALog, TextBeta };

// Check the physical range before handing a view to the generated Inner API.
// Tiling checks the cross-input shape constraints and the kernel's stride
// limits.
TensorMeta vdn_input(const Tensor& input, const char* name, int32_t device,
                     int64_t rank, VdnInput kind = VdnInput::Dense) {
  const auto invalid = [name](const char* message) {
    throw std::invalid_argument(std::string("npu_vdn_forward: ") + name +
                                message);
  };
  auto meta = meta_of(input);
  if (!meta.defined ||
      meta.device_type != aoti_torch_device_type_privateuse1() ||
      meta.device_index < 0 || (device >= 0 && meta.device_index != device)) {
    invalid(" must be on the query NPU");
  }
  const bool projection =
      kind == VdnInput::Projection || kind == VdnInput::ALog;
  const auto dtype = kind == VdnInput::Bounds ? aoti_torch_dtype_int64()
                                              : aoti_torch_dtype_bfloat16();
  if (meta.scalar_type != dtype &&
      !(projection && meta.scalar_type == aoti_torch_dtype_float32())) {
    invalid(" has an unsupported dtype");
  }
  if (meta.ndim != rank || !meta.data || meta.storage_offset < 0 ||
      meta.storage_offset >= meta.storage_numel) {
    invalid(" has invalid rank or storage");
  }
  if (kind != VdnInput::Strided && kind != VdnInput::TextBeta &&
      !meta.contiguous) {
    invalid(" must be contiguous");
  }
  int64_t available = meta.storage_numel - 1 - meta.storage_offset;
  for (int64_t axis = 0; axis < rank; ++axis) {
    const auto size = meta.sizes[axis];
    if (size == 1) {
      continue;
    }
    const auto stride = meta.strides[axis];
    if (size < 1 || stride < 1 || stride > available / (size - 1)) {
      invalid(" must have positive active strides and fit within storage");
    }
    available -= (size - 1) * stride;
  }
  const auto address = reinterpret_cast<uintptr_t>(meta.data) +
                       meta.storage_offset * element_size(meta.scalar_type);
  if (kind != VdnInput::ALog && kind != VdnInput::TextBeta &&
      address % 32 != 0) {
    invalid(" must be 32-byte aligned");
  }
  // Describe an aligned slice from its first element. Gapped text views
  // still need the parent storage extent and their actual strides.
  if (meta.contiguous && meta.storage_offset != 0) {
    meta.data = reinterpret_cast<void*>(address);
    meta.storage_numel -= meta.storage_offset;
    meta.storage_offset = 0;
  }
  return meta;
}

TensorMeta vdn_packed_video(const Tensor& input, const char* name,
                            int32_t device) {
  auto meta = vdn_input(input, name, device, 4, VdnInput::Strided);
  const auto frames = meta.sizes[0], heads = meta.sizes[1],
             tokens = meta.sizes[2];
  if (frames > 1024 || heads > 64 || tokens > INT32_MAX / (heads * 128) ||
      meta.sizes[3] != 128 ||
      (frames > 1 && meta.strides[0] != heads * tokens * 128) ||
      (heads > 1 && meta.strides[1] != 128) ||
      (tokens > 1 && meta.strides[2] != heads * 128) || meta.strides[3] != 1) {
    throw std::invalid_argument(
        std::string("npu_vdn_forward: ") + name +
        " requires [F,H,S,128] with packed FSHD storage");
  }
  // Undo the model's H/S transpose in the descriptor only. The Inner API
  // sees identical view and storage shapes, even for a frame slice.
  meta.data = static_cast<char*>(meta.data) +
              meta.storage_offset * element_size(meta.scalar_type);
  meta.storage_offset = 0;
  meta.storage_numel = frames * tokens * heads * 128;
  meta.sizes = {frames, tokens, heads, 128};
  meta.strides = {tokens * heads * 128, heads * 128, 128, 1};
  meta.contiguous = true;
  return meta;
}

Tensor run_npu_vdn_forward(
    Tensor q, Tensor k, Tensor v, Tensor beta, Tensor bounds, Tensor frame_mean,
    Tensor down_weight, Tensor up_weight, Tensor dt_bias, Tensor a_log,
    std::optional<Tensor> text_k, std::optional<Tensor> text_v,
    std::optional<Tensor> text_beta, std::optional<Tensor> k_spatial,
    std::optional<Tensor> k_temporal, std::optional<Tensor> v_spatial,
    std::optional<Tensor> v_temporal, int64_t grid_h, int64_t grid_w,
    int64_t frame_tile, int64_t stream) {
  if (text_k.has_value() != text_v.has_value() ||
      text_k.has_value() != text_beta.has_value()) {
    throw std::invalid_argument(
        "npu_vdn_forward: supply text K, V and beta together");
  }
  if (k_spatial.has_value() != k_temporal.has_value() ||
      k_spatial.has_value() != v_spatial.has_value() ||
      k_spatial.has_value() != v_temporal.has_value()) {
    throw std::invalid_argument(
        "npu_vdn_forward: supply all four convolution weights together");
  }
  const TensorMeta q_meta = vdn_packed_video(q, "q", -1);
  const auto device = q_meta.device_index;
  const TensorMeta k_meta = vdn_packed_video(k, "k", device);
  const TensorMeta v_meta = vdn_packed_video(v, "v", device);
  if (k_meta.sizes != q_meta.sizes || v_meta.sizes != q_meta.sizes) {
    throw std::invalid_argument("npu_vdn_forward: Q/K/V shapes must match");
  }
  const TensorMeta beta_meta = vdn_input(beta, "beta", device, 3);
  const TensorMeta bounds_meta =
      vdn_input(bounds, "bounds", device, 2, VdnInput::Bounds);
  const TensorMeta frame_mean_meta =
      vdn_input(frame_mean, "frame_mean", device, 2, VdnInput::Projection);
  const TensorMeta down_weight_meta =
      vdn_input(down_weight, "down_weight", device, 2, VdnInput::Projection);
  const TensorMeta up_weight_meta =
      vdn_input(up_weight, "up_weight", device, 2, VdnInput::Projection);
  const TensorMeta dt_bias_meta =
      vdn_input(dt_bias, "dt_bias", device, 1, VdnInput::Projection);
  const TensorMeta a_log_meta =
      vdn_input(a_log, "a_log", device, 1, VdnInput::ALog);

  const auto optional = [device](const std::optional<Tensor>& input,
                                 const char* name, int64_t rank,
                                 VdnInput kind = VdnInput::Dense) {
    return input ? vdn_input(*input, name, device, rank, kind) : TensorMeta();
  };
  const TensorMeta text_k_meta =
      optional(text_k, "text_k", 3, VdnInput::Strided);
  const TensorMeta text_v_meta =
      optional(text_v, "text_v", 3, VdnInput::Strided);
  const TensorMeta text_beta_meta =
      optional(text_beta, "text_beta", 2, VdnInput::TextBeta);
  const TensorMeta k_spatial_meta = optional(k_spatial, "k_spatial", 4);
  const TensorMeta k_temporal_meta = optional(k_temporal, "k_temporal", 2);
  const TensorMeta v_spatial_meta = optional(v_spatial, "v_spatial", 4);
  const TensorMeta v_temporal_meta = optional(v_temporal, "v_temporal", 2);

  // q_meta describes the packed FSHD input. The output is contiguous FHSD.
  Tensor out = allocate_sizes(
      {q_meta.sizes[0], q_meta.sizes[2], q_meta.sizes[1], 128},
      q_meta.scalar_type, q_meta);

  FLA_STABLE_EXEC(
      "aclnnInnerVdnForward", q_meta, stream,
      nd_tensor(q_meta), nd_tensor(k_meta), nd_tensor(v_meta),
      nd_tensor(beta_meta), nd_tensor(bounds_meta), nd_tensor(frame_mean_meta),
      nd_tensor(down_weight_meta), nd_tensor(up_weight_meta),
      nd_tensor(dt_bias_meta), nd_tensor(a_log_meta),
      nd_tensor(text_k_meta), nd_tensor(text_v_meta), nd_tensor(text_beta_meta),
      nd_tensor(k_spatial_meta), nd_tensor(k_temporal_meta),
      nd_tensor(v_spatial_meta), nd_tensor(v_temporal_meta),
      scalar(grid_h), scalar(grid_w), scalar(frame_tile),
      nd_logical_out_tensor(meta_of(out)));
  return out;
}

}  // namespace
