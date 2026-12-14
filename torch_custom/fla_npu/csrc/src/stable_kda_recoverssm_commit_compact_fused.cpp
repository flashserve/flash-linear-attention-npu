// Torch 2.9's boxed Stable ABI accepts individual Tensor arguments but has
// no list handle. The public Tensor[] dispatcher forwards one row per layer
// here. Native code owns the real tensor handles until it builds five lists.
#include "stable/acl_meta.h"
#include "stable/boxed.h"
#include "stable/exec.h"

#include <array>
#include <dlfcn.h>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

namespace fla_npu_stable::stable {
// Resolve the torch 2.10 list ABI on demand so older runtimes can still load
// this DSO. Those runtimes submit the same pages via kda_collect_layer.
struct KdaListShims {
  using Boxed = void (*)(StableIValue*, uint64_t, uint64_t);
  using Register = AOTITorchError (*)(TorchLibraryHandle, const char*, Boxed, uint64_t);
  Register reg = reinterpret_cast<Register>(dlsym(RTLD_DEFAULT, "torch_library_impl"));
  AOTITorchError (*size)(void*, size_t*) = reinterpret_cast<decltype(size)>(dlsym(RTLD_DEFAULT, "torch_list_size"));
  AOTITorchError (*item)(void*, size_t, StableIValue*) =
      reinterpret_cast<decltype(item)>(dlsym(RTLD_DEFAULT, "torch_list_get_item"));
  AOTITorchError (*destroy)(void*) = reinterpret_cast<decltype(destroy)>(dlsym(RTLD_DEFAULT, "torch_delete_list"));

  static const KdaListShims& get() {
    static const KdaListShims shims;
    return shims;
  }
};

template <>
inline std::vector<Tensor> unbox<std::vector<Tensor>>(StableIValue value) {
  const auto& api = KdaListShims::get();
  std::unique_ptr<void, decltype(api.destroy)> list(to<void*>(value), api.destroy);
  size_t size = 0;
  TORCH_ERROR_CODE_CHECK(api.size(list.get(), &size));
  std::vector<Tensor> result;
  result.reserve(size);
  for (size_t i = 0; i < size; ++i) {
    StableIValue element;
    TORCH_ERROR_CODE_CHECK(api.item(list.get(), i, &element));
    result.push_back(to<Tensor>(element));
  }
  return result;
}
}  // namespace fla_npu_stable::stable

namespace {
using torch::stable::Tensor;
using KdaOptional = std::optional<Tensor>;
using KdaPages = std::array<std::vector<Tensor>, 5>;
thread_local std::unordered_map<int64_t, KdaPages> kdaBatches;

constexpr const char* kSchema_kda_recoverssm_commit_compact_fused =
    "npu_kda_recoverssm_commit_compact_fused(Tensor(a!)[] conv, Tensor(b!)[] state, Tensor[] correction, "
    "Tensor[] normalized_key, Tensor[] decay, Tensor state_indices, Tensor commit_lens, Tensor final_state_indices, "
    "Tensor? state_commit_lens, Tensor? boundary_commit_lens, Tensor? boundary_state_indices, "
    "Tensor? boundary_recovery_lens, bool align_mode, int null_block_id, int stream) -> ()";

// Declare the ABI version used to box the list, independently of the old
// headers used by all the scalar/tensor registrations in this library.
class KdaListRegistration {
 public:
  explicit KdaListRegistration(const char* ns) {
    TORCH_ERROR_CODE_CHECK(aoti_torch_library_init_impl(ns, "PrivateUse1", __FILE__, __LINE__, &handle_));
  }
  ~KdaListRegistration() { aoti_torch_delete_library_object(handle_); }
  void impl(const char* name, fla_npu_stable::stable::KdaListShims::Boxed fn) {
    constexpr uint64_t torch210 = (2ULL << 56) | (10ULL << 48);
    TORCH_ERROR_CODE_CHECK(fla_npu_stable::stable::KdaListShims::get().reg(handle_, name, fn, torch210));
  }
 private:
  TorchLibraryHandle handle_{};
};

std::tuple<> kda_collect_layer(Tensor anchor, int64_t call, KdaOptional conv, KdaOptional state,
                              KdaOptional correction, KdaOptional key, KdaOptional decay) {
  auto& lists = kdaBatches[call];
  const KdaOptional* row[] = {&conv, &state, &correction, &key, &decay};
  for (size_t group = 0; group < lists.size(); ++group) {
    if (row[group]->has_value()) {
      lists[group].push_back(**row[group]);
    }
  }
  return {};
}

std::tuple<> kda_discard_layers(Tensor anchor, int64_t call) {
  kdaBatches.erase(call);
  return {};
}

// Read the real torch_npu storage format; tagging blocked storage as ND would
// make otherwise valid logical strides refer to unrelated physical elements.
int32_t kda_storage_format(const Tensor& page, const fla_npu_stable::stable::TensorMeta& meta) {
  if (meta.device_type == 0) {
    return fla_npu_stable::stable::kAclFormatNd;
  }
  StableIValue stack[] = {from(page)};
  TORCH_ERROR_CODE_CHECK(aoti_torch_call_dispatcher("npu::get_npu_format", "", stack));
  return static_cast<int32_t>(to<int64_t>(stack[0]));
}

fla_npu_stable::stable::TensorArg kda_tensor(const KdaOptional& page) {
  using namespace fla_npu_stable::stable;
  if (!page) {
    return TensorArg(TensorMeta());
  }
  auto meta = meta_of(*page);
  return TensorArg(meta, kda_storage_format(*page, meta));
}

struct KdaAclTensorList;
class KdaListArg {
 public:
  explicit KdaListArg(std::vector<Tensor> tensors) {
    using namespace fla_npu_stable::stable;
    using Create = KdaAclTensorList* (*)(const aclTensor* const*, uint64_t);
    using Destroy = int (*)(const KdaAclTensorList*);
    auto& runtime = fla_npu_stable::Runtime::instance();
    static const auto create = reinterpret_cast<Create>(runtime.symbol("aclCreateTensorList"));
    static const auto destroy = reinterpret_cast<Destroy>(runtime.symbol("aclDestroyTensorList"));
    std::vector<AclTensorView> views;
    std::vector<const aclTensor*> pointers;
    for (const auto& page : tensors) {
      const auto meta = meta_of(page);
      views.emplace_back(meta, kda_storage_format(page, meta));
      if (!views.back().get()) {
        throw std::runtime_error("RecoverSSM could not create the page descriptor");
      }
      pointers.push_back(views.back().get());
    }
    if (pointers.empty()) {
      return;
    }
    auto* list = create(pointers.data(), pointers.size());
    if (!list) {
      throw std::runtime_error("aclCreateTensorList failed for RecoverSSM pages");
    }
    // aclDestroyTensorList also destroys the member descriptors.
    for (auto& view : views) {
      view.release();
    }
    // Input and output arguments share one descriptor and keep the pages alive until launch.
    list_.reset(list, [pages = std::move(tensors)](KdaAclTensorList* value) { destroy(value); });
  }

  KdaAclTensorList* get() const { return list_.get(); }

 private:
  std::shared_ptr<KdaAclTensorList> list_;
};

std::tuple<> run_kda_recoverssm_commit_compact_fused(
    std::vector<Tensor> conv, std::vector<Tensor> state, std::vector<Tensor> correction,
    std::vector<Tensor> normalized_key, std::vector<Tensor> decay, Tensor state_indices, Tensor commit_lens,
    Tensor final_state_indices, std::optional<Tensor> state_commit_lens, std::optional<Tensor> boundary_commit_lens,
    std::optional<Tensor> boundary_state_indices, std::optional<Tensor> boundary_recovery_lens,
    bool align_mode, int64_t null_block_id, int64_t stream) {
  using namespace fla_npu_stable::stable;
  const auto device = meta_of(state_indices);
  const KdaListArg state_list(std::move(state));
  const KdaListArg conv_list(std::move(conv));
  // GE requires all seven request vectors. Ordinary commits ignore the four plan vectors.
  const KdaOptional placeholder = align_mode ? KdaOptional{} : KdaOptional{state_indices};
  auto plan = [&](const KdaOptional& value) -> const KdaOptional& {
    return value ? value : placeholder;
  };
  FLA_STABLE_EXEC("aclnnKdaRecoverssmCommitCompactFused", device, stream,
                  KdaListArg(state_list), KdaListArg(std::move(correction)), KdaListArg(conv_list),
                  KdaListArg(std::move(normalized_key)), KdaListArg(std::move(decay)),
                  kda_tensor(state_indices), kda_tensor(commit_lens), kda_tensor(final_state_indices),
                  kda_tensor(plan(state_commit_lens)), kda_tensor(plan(boundary_commit_lens)),
                  kda_tensor(plan(boundary_state_indices)), kda_tensor(plan(boundary_recovery_lens)),
                  scalar(align_mode), scalar(null_block_id),
                  KdaListArg(state_list), KdaListArg(conv_list));
  return {};
}
std::tuple<> kda_launch_layers(
    int64_t call, Tensor state_indices, Tensor commit_lens, Tensor final_state_indices,
    KdaOptional state_commit_lens, KdaOptional boundary_commit_lens, KdaOptional boundary_state_indices,
    KdaOptional boundary_recovery_lens, bool align_mode, int64_t null_block_id, int64_t stream) {
  auto node = kdaBatches.extract(call);
  KdaPages pages;
  if (!node.empty()) {
    pages = std::move(node.mapped());
  }
  return run_kda_recoverssm_commit_compact_fused(std::move(pages[0]), std::move(pages[1]), std::move(pages[2]),
      std::move(pages[3]), std::move(pages[4]), state_indices, commit_lens, final_state_indices, state_commit_lens,
      boundary_commit_lens, boundary_state_indices, boundary_recovery_lens, align_mode, null_block_id, stream);
}
}  // namespace
