// SPDX-License-Identifier: BSD-3-Clause
#include "stable/boxed.h"
#include "stable/acl_meta.h"
#include "stable/runtime.h"
#include "stable/vdn_buffers.h"
#include <array>
#include <dlfcn.h>
#include <future>

namespace vdn_forward {
namespace {
inline void check_same_npu(const fla_npu_stable::stable::TensorMeta& first,
                           const fla_npu_stable::stable::TensorMeta& other) {
  if (first.device_type != aoti_torch_device_type_privateuse1() || other.device_type != first.device_type ||
      other.device_index != first.device_index) {
    throw std::invalid_argument("VDN requires tensors on the same NPU");
  }
}
}  // namespace

constexpr const char* feature_schema =
    "npu_vdn_pipeline_from_features_dynamic(Tensor q, Tensor k, Tensor v, Tensor beta, Tensor(a!) alpha, "
    "Tensor bounds, Tensor(a!) text, Tensor k_sp, Tensor k_tm, Tensor v_sp, Tensor v_tm, "
    "Tensor conv_t, Tensor gram_a_t, Tensor gram_b_t, Tensor(a!) packed, Tensor(a!) filter_buf, "
    "Tensor(a!) conv_out, Tensor(a!) panel, Tensor(a!) k_time, Tensor(a!) v_time, Tensor(a!) key, "
    "Tensor(a!) value, Tensor(a!) query, Tensor(a!) k32, Tensor(a!) wk32, Tensor(a!) gram_a, "
    "Tensor(a!) b16, Tensor(a!) b32, Tensor(a!) system_matrix, Tensor(a!) first, Tensor(a!) inv, "
    "Tensor(a!) eye, Tensor(a!) two_eye, Tensor(a!) work, Tensor(a!) trans, "
    "Tensor(a!) prefix, Tensor(a!) suffix, Tensor(a!) logs_tmp, Tensor(a!) logs, Tensor(a!) state, "
    "Tensor(a!) out, int grid_h, int grid_w, int frame_tile, int steps, bool conv, bool seed, "
    "int stream, int cores, Tensor frame_mean, Tensor down_w, Tensor up_w, Tensor dt_bias, "
    "Tensor a_log, Tensor text_k, Tensor text_v, Tensor text_beta, Tensor down_tile, Tensor up_tile, "
    "Tensor text_tile, int width, int length, int text_steps) -> ()";
void* load_kernel(const char* symbol) {
  Dl_info info{};
  if (!dladdr(reinterpret_cast<void*>(&load_kernel), &info) || !info.dli_fname)
    throw std::runtime_error("cannot locate the VDN stable launcher");
  std::string path(info.dli_fname);
  path.resize(path.rfind('/') + 1);
  path += "ops/vdn/libvdn_dynamic_device.so";
  void* library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!library) throw std::runtime_error(dlerror());
  auto kernel = dlsym(library, symbol);
  if (!kernel) throw std::runtime_error(dlerror());
  return kernel;
}

void launch(StableIValue* stack, uint64_t inputs, uint64_t outputs) {
  using namespace fla_npu_stable::stable;
  using torch::stable::Tensor;
  if (inputs != BufferCount + 8 + 14 || outputs != 0)
    throw std::invalid_argument("invalid VDN pipeline schema");
  const auto axis0 = unbox<int64_t>(stack[BufferCount]), axis1 = unbox<int64_t>(stack[BufferCount + 1]);
  Tensor query = unbox<Tensor>(stack[Q]);
  const auto queryMeta = meta_of(query);
  if (queryMeta.sizes.size() != 4) throw std::invalid_argument("expected four-dimensional Q");
  const int64_t f = queryMeta.sizes[0], h = queryMeta.sizes[1];
  const auto panel = unbox<int64_t>(stack[BufferCount + 2]), steps = unbox<int64_t>(stack[BufferCount + 3]);
  const bool conv = unbox<bool>(stack[BufferCount + 4]), seed = unbox<bool>(stack[BufferCount + 5]);
  const auto stream = unbox<int64_t>(stack[BufferCount + 6]);
  const auto cores = unbox<int64_t>(stack[BufferCount + 7]);
  if ((cores != 20 && cores != 24) || f < 1 || f > 1024 || h < 1 || h > 64 || panel < 1 || panel > f ||
      steps < 1 || steps > 32)
    throw std::invalid_argument("invalid VDN pipeline geometry");
  constexpr int64_t dim = 128, square = dim * dim;
  const int64_t gh = axis0, gw = axis1;
  if (gh < 1 || gw < 1 || gh > INT32_MAX / gw ||
      (gh * gw > (INT32_MAX / (h * 128 * std::min(f, panel + (conv ? 4 : 0))))))
    throw std::invalid_argument("invalid VDN tile span");
  const auto tokens = gh * gw;
  const auto fh = f * h, rows = fh * tokens, features = rows * dim, matrices = fh * square;
  const auto bank = (f + 1) * h * square;
  constexpr int first = BufferCount + 8;
  const int64_t width = unbox<int64_t>(stack[first + 11]);
  const int64_t length = unbox<int64_t>(stack[first + 12]);
  const int64_t iterations = unbox<int64_t>(stack[first + 13]);
  if (width < 1 || width > 65536 || length < 0 || length > 65536 || seed != (length > 0) || iterations < 0 ||
      iterations > 32)
    throw std::invalid_argument("invalid VDN frontend geometry");
  const double scale = 2.0 / (2.0 + (length > 4096 ? length * (33.0 / 32.0) : length));
  // The convolution input has a two-frame halo on each side. The result
  // and both state banks remain full length, scratch is panel local.
  const int64_t planes = conv ? std::min(f, panel + 4) * h * tokens * dim : 0;
  const int64_t block = panel * h * square;
  const int64_t volume = std::max(panel * h * tokens * dim, length * dim);
  const int64_t key = std::max(volume, (f + dim) * width + h * square + h * dim + h + 40);
  const int64_t filter = conv ? h * 8 * 25 * 256 : 0;
  const std::array<int64_t, BufferCount> counts = {features,
                                                   features,
                                                   features,
                                                   rows,
                                                   fh * dim,
                                                   f * 2,
                                                   seed ? h * square : 0,
                                                   conv ? h * dim * 25 : 0,
                                                   conv ? h * dim * 5 : 0,
                                                   conv ? h * dim * 25 : 0,
                                                   conv ? h * dim * 5 : 0,
                                                   256 + 4 * (6480 + 8192),
                                                   512,
                                                   512,
                                                   std::max(planes, length * h),
                                                   filter,
                                                   planes,
                                                   planes,
                                                   conv ? h * dim * 5 : 0,
                                                   conv ? h * dim * 5 : 0,
                                                   volume,
                                                   volume,
                                                   std::max(volume, planes),
                                                   key,
                                                   volume,
                                                   block,
                                                   block,
                                                   std::max(block, filter / 2),
                                                   block,
                                                   block,
                                                   block,
                                                   square,
                                                   square,
                                                   cores * 6 * square,
                                                   matrices,
                                                   bank,
                                                   bank,
                                                   3 * fh * dim,
                                                   (f + 1) * h * dim,
                                                   block,
                                                   features};
  const int bf = aoti_torch_dtype_bfloat16(), fp = aoti_torch_dtype_float32();
  const int u8 = aoti_torch_dtype_uint8(), i64 = aoti_torch_dtype_int64();
  const std::array<int, BufferCount> types = {bf, bf, bf, bf, fp, i64, fp, bf, bf, bf, bf, u8, u8, u8,
                                              bf, bf, bf, bf, bf, bf,  bf, bf, bf, fp, fp, fp, bf, fp,
                                              fp, fp, fp, fp, fp, fp,  fp, fp, fp, fp, fp, bf, bf};
  std::vector<Tensor> owners;
  owners.reserve(BufferCount + 11);
  std::array<void*, BufferCount> ptrs{}, bases{};
  TensorMeta anchor;
  for (int i = 0; i < BufferCount; ++i) {
    if (i == Q)
      owners.push_back(std::move(query));
    else
      owners.push_back(unbox<Tensor>(stack[i]));
    if (!counts[i]) continue;
    const auto meta = meta_of(owners.back());
    if (i == Q) anchor = meta;
    check_same_npu(anchor, meta);
    bool dense = meta.contiguous;
    if (i <= V) {
      const std::array<int64_t, 4> expected{tokens * h * dim, dim, h * dim, 1};
      dense = meta.sizes == std::vector<int64_t>{f, h, tokens, dim};
      if (dense)
        for (int j = 0; j < 4; ++j)
          if (meta.sizes[j] > 1 && meta.strides[j] != expected[j]) dense = false;
    }
    int64_t numel = 1;
    for (auto n : meta.sizes) numel *= n;
    if (!dense || meta.scalar_type != types[i] || numel != counts[i] || meta.storage_offset < 0 ||
        meta.storage_numel - meta.storage_offset < counts[i])
      throw std::invalid_argument("invalid VDN buffer " + std::to_string(i));
    bases[i] = meta.data;
    ptrs[i] = static_cast<uint8_t*>(meta.data) + meta.storage_offset * element_size(meta.scalar_type);
    if (reinterpret_cast<uintptr_t>(ptrs[i]) % 32) throw std::invalid_argument("unaligned VDN buffer");
    if (i >= Packed && std::find(bases.begin(), bases.begin() + i, bases[i]) != bases.begin() + i)
      throw std::invalid_argument("overlapping VDN workspace");
  }
  std::array<void*, 11> extra{};
  std::array<int, 6> strides{};
  int alphaBf16 = 0;
  {
    std::array<int64_t, 11> sizes{f * width,        128 * width,      h * 128 * 128, h * 128, h,
                                  length * h * 128, length * h * 128, length * h,    256,     256,
                                  length ? 512 : 0};

    for (int j = 0; j < 11; ++j) {
      owners.push_back(unbox<Tensor>(stack[first + j]));
      const auto m = meta_of(owners.back());
      check_same_npu(anchor, m);
      int64_t nelem = 1;
      for (auto n : m.sizes) nelem *= n;
      const bool castWeight = j < 5 && m.scalar_type == bf;
      if (castWeight) alphaBf16 |= 1 << j;
      const int wanted = j < 5 ? (castWeight ? bf : fp) : (j < 8 ? bf : u8);
      bool validLayout = m.contiguous;
      int64_t span = nelem;
      if (nelem && j >= 5 && j <= 7) {
        const auto shape = j == 7 ? std::vector<int64_t>{h, length} : std::vector<int64_t>{length, h, dim};
        if (m.sizes != shape) throw std::invalid_argument("invalid text layout");
        validLayout = true;
        span = 1;
        for (size_t axis = 0; axis < shape.size(); ++axis) {
          if (shape[axis] == 1) continue;  // This stride never contributes to an element address.
          const auto stride = m.strides[axis];
          if (stride < 1 || stride > (INT32_MAX - span) / (shape[axis] - 1))
            throw std::invalid_argument("unsupported text span");
          span += (shape[axis] - 1) * stride;
        }
        // Canonicalize singleton strides before narrowing them to the device ABI.
        if (j == 7) {
          strides[4] = h == 1 ? length : m.strides[0];
          strides[5] = length == 1 ? 1 : m.strides[1];
        } else {
          const int64_t headStride = h == 1 ? dim : m.strides[1];
          const int64_t rowSpan = (h - 1) * headStride + dim;
          const int64_t rowStride = length == 1 ? rowSpan : m.strides[0];
          if (m.strides[2] != 1 || headStride < dim || rowStride < rowSpan)
            throw std::invalid_argument("unsupported text K/V layout");
          strides[(j - 5) * 2] = rowStride;
          strides[(j - 5) * 2 + 1] = headStride;
        }
      }
      if (j == 8 && nelem == 0) sizes[8] = sizes[9] = sizes[10] = 0;
      if (j == 8 && nelem && (length > 4096 || length > panel * tokens))
        throw std::invalid_argument("text exceeds batched frontend scratch");
      if (!validLayout || m.scalar_type != wanted || nelem != sizes[j] || m.storage_offset < 0 ||
          m.storage_numel - m.storage_offset < span)
        throw std::invalid_argument("invalid VDN frontend buffer " + std::to_string(j));
      if (!nelem) continue;
      if (m.data == bases[Alpha] || m.data == bases[Seed] ||
          std::find(bases.begin() + Packed, bases.end(), m.data) != bases.end())
        throw std::invalid_argument("VDN frontend input aliases a writable buffer");
      extra[j] = static_cast<uint8_t*>(m.data) + m.storage_offset * element_size(m.scalar_type);
      if (reinterpret_cast<uintptr_t>(extra[j]) % 32 && j != 4 && j != 7)
        throw std::invalid_argument("unaligned VDN frontend input");
    }
    for (int j : {Alpha, Seed}) {
      if (!bases[j]) continue;
      for (int k = 0; k < BufferCount; ++k)
        if (k != j && bases[j] == bases[k]) throw std::invalid_argument("overlapping VDN frontend output");
    }
  }

  auto call = [=]() mutable -> int {
    {
      using Fn = void (*)(void**, void**, int, int, int, int, int, int, int, int, float, float, int, int, int,
                          float, void*, int, const int*, int);
      static const auto kernel = reinterpret_cast<Fn>(load_kernel("vdn_dynamic_forward"));
      const double c = 2.0 / (2.0 + tokens * (33.0 / 32.0));
      kernel(ptrs.data(), extra.data(), f, h, panel, steps, conv, seed, gh, gw, 2 * c, -c * c, width, length,
             iterations, scale, reinterpret_cast<void*>(stream), cores, strides.data(), alphaBf16);
    }
    return 0;
  };
  auto& runtime = fla_npu_stable::Runtime::instance();
  if (!runtime.enqueue_enabled()) {
    call();
    return;
  }

  // Reclaim Python-backed tensors on the submitting thread. Releasing their
  // final reference on the queue thread can deadlock a caller that drains
  // the queue while holding the GIL. Wait only for host launch submission.
  auto task = std::make_shared<std::packaged_task<int()>>(std::move(call));
  auto submitted = task->get_future();
  runtime.enqueue("VdnForwardPipeline", [task = std::move(task)]() {
    (*task)();
    return 0;
  });
  submitted.get();
}
}  // namespace vdn_forward
