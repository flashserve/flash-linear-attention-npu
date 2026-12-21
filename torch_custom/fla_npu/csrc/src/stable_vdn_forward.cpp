// SPDX-License-Identifier: BSD-3-Clause
// Stable-ABI adapter for npu_vdn_forward.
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
using fla_npu_stable::stable::nd_tensor;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::nd_logical_out_tensor;
using fla_npu_stable::stable::scalar;

constexpr const char* kSchema_vdn_forward =
    "npu_vdn_forward(Tensor q, Tensor k, Tensor v, Tensor beta, Tensor bounds, "
    "Tensor frame_mean, Tensor down_weight, Tensor up_weight, Tensor dt_bias, "
    "Tensor a_log, Tensor? text_k, Tensor? text_v, Tensor? text_beta, "
    "Tensor? k_spatial, Tensor? k_temporal, Tensor? v_spatial, Tensor? v_temporal, "
    "int grid_h, int grid_w, int frame_tile, int stream) -> Tensor";

enum class VdnInput { Dense, Strided, Bounds, Projection, ALog, TextBeta };

// Check the physical range before handing a view to the generated Inner API.
// Tiling checks the cross-input shape constraints and the kernel's stride limits.
TensorMeta vdn_input(const Tensor& input, const char* name, int32_t device,
                     int64_t rank, VdnInput kind = VdnInput::Dense) {
  const auto invalid = [name](const char* message) {
    throw std::invalid_argument(std::string("npu_vdn_forward: ") + name + message);
  };
  auto meta = meta_of(input);
  if (!meta.defined || meta.device_type != aoti_torch_device_type_privateuse1() ||
      meta.device_index < 0 || (device >= 0 && meta.device_index != device)) {
    invalid(" must be on the query NPU");
  }
  const bool projection = kind == VdnInput::Projection || kind == VdnInput::ALog;
  const auto dtype = kind == VdnInput::Bounds ? aoti_torch_dtype_int64() : aoti_torch_dtype_bfloat16();
  if (meta.scalar_type != dtype && !(projection && meta.scalar_type == aoti_torch_dtype_float32())) {
    invalid(" has an unsupported dtype");
  }
  if (meta.ndim != rank || !meta.data || meta.storage_offset < 0 ||
      meta.storage_offset >= meta.storage_numel) {
    invalid(" has invalid rank or storage");
  }
  if (kind != VdnInput::Strided && kind != VdnInput::TextBeta && !meta.contiguous) {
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
  if (kind != VdnInput::ALog && kind != VdnInput::TextBeta && address % 32 != 0) {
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

TensorMeta packed_video(const Tensor& input, const char* name, int32_t device) {
  auto meta = vdn_input(input, name, device, 4, VdnInput::Strided);
  const auto frames = meta.sizes[0], heads = meta.sizes[1], tokens = meta.sizes[2];
  if (frames > 1024 || heads > 64 || tokens > INT32_MAX / (heads * 128) || meta.sizes[3] != 128 ||
      (frames > 1 && meta.strides[0] != heads * tokens * 128) ||
      (heads > 1 && meta.strides[1] != 128) || (tokens > 1 && meta.strides[2] != heads * 128) ||
      meta.strides[3] != 1) {
    throw std::invalid_argument(std::string("npu_vdn_forward: ") + name +
                                " requires [F,H,S,128] with packed FSHD storage");
  }
  // Undo the model's H/S transpose in the descriptor only. The Inner API
  // sees identical view and storage shapes, even for a frame slice.
  meta.data = static_cast<char*>(meta.data) + meta.storage_offset * element_size(meta.scalar_type);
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
  if (text_k.has_value() != text_v.has_value() || text_k.has_value() != text_beta.has_value()) {
    throw std::invalid_argument("npu_vdn_forward: supply text K, V and beta together");
  }
  if (k_spatial.has_value() != k_temporal.has_value() || k_spatial.has_value() != v_spatial.has_value() ||
      k_spatial.has_value() != v_temporal.has_value()) {
    throw std::invalid_argument("npu_vdn_forward: supply all four convolution weights together");
  }
  const auto query = packed_video(q, "q", -1);
  const auto device = query.device_index;
  const auto key = packed_video(k, "k", device);
  const auto value = packed_video(v, "v", device);
  if (key.sizes != query.sizes || value.sizes != query.sizes) {
    throw std::invalid_argument("npu_vdn_forward: Q/K/V shapes must match");
  }
  const auto gate = vdn_input(beta, "beta", device, 3);
  const auto windows = vdn_input(bounds, "bounds", device, 2, VdnInput::Bounds);
  const auto mean = vdn_input(frame_mean, "frame_mean", device, 2, VdnInput::Projection);
  const auto down = vdn_input(down_weight, "down_weight", device, 2, VdnInput::Projection);
  const auto up = vdn_input(up_weight, "up_weight", device, 2, VdnInput::Projection);
  const auto bias = vdn_input(dt_bias, "dt_bias", device, 1, VdnInput::Projection);
  const auto rate = vdn_input(a_log, "a_log", device, 1, VdnInput::ALog);
  const auto optional = [device](const std::optional<Tensor>& input, const char* name,
                                 int64_t rank, VdnInput kind = VdnInput::Dense) {
    return input ? vdn_input(*input, name, device, rank, kind) : TensorMeta();
  };
  const auto tk = optional(text_k, "text_k", 3, VdnInput::Strided);
  const auto tv = optional(text_v, "text_v", 3, VdnInput::Strided);
  const auto tb = optional(text_beta, "text_beta", 2, VdnInput::TextBeta);
  const auto ks = optional(k_spatial, "k_spatial", 4);
  const auto kt = optional(k_temporal, "k_temporal", 2);
  const auto vs = optional(v_spatial, "v_spatial", 4);
  const auto vt = optional(v_temporal, "v_temporal", 2);

  Tensor out = allocate_sizes({query.sizes[0], query.sizes[2], query.sizes[1], 128}, query.scalar_type, query);
  FLA_STABLE_EXEC(
      "aclnnInnerVdnForward", query, stream,
      nd_tensor(query), nd_tensor(key), nd_tensor(value), nd_tensor(gate), nd_tensor(windows),
      nd_tensor(mean), nd_tensor(down), nd_tensor(up), nd_tensor(bias), nd_tensor(rate),
      nd_tensor(tk), nd_tensor(tv), nd_tensor(tb), nd_tensor(ks), nd_tensor(kt), nd_tensor(vs), nd_tensor(vt),
      scalar(grid_h), scalar(grid_w), scalar(frame_tile), nd_logical_out_tensor(meta_of(out)));
  return out;
}
}  // namespace
