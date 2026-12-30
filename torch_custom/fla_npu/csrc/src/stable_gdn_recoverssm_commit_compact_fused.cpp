// SPDX-License-Identifier: BSD-3-Clause
#include "stable/boxed.h"
#include "stable/exec.h"
#include <array>
#include <memory>
#include <unordered_map>

namespace {
using torch::stable::Tensor;
using GdnPages = std::array<std::vector<Tensor>, 5>;

// Older stable runtimes cannot box Tensor[]. Collect handles per invocation,
// then issue exactly one ACLNN launch for all layers. No device work here.
thread_local std::unordered_map<int64_t, GdnPages> gdnPages;

std::tuple<> collect_gdn_layer(int64_t call, Tensor conv, Tensor state, Tensor corr,
                               Tensor key, Tensor decay) {
  auto& pages = gdnPages[call];
  pages[0].push_back(std::move(conv));
  pages[1].push_back(std::move(state));
  pages[2].push_back(std::move(corr));
  pages[3].push_back(std::move(key));
  pages[4].push_back(std::move(decay));
  return {};
}

std::tuple<> discard_gdn_layers(Tensor anchor, int64_t call) {
  (void)anchor;
  gdnPages.erase(call);
  return {};
}

// Tiling receives logical shapes, not torch device IDs or storage strides.
// Reject unsafe addresses before stripping this information from the handles.
using GdnMeta = fla_npu_stable::stable::TensorMeta;

void check_gdn_storage(const GdnMeta& meta, int32_t device_index, const char* name) {
  if (!meta.defined || meta.device_type != aoti_torch_device_type_privateuse1() ||
      meta.device_index != device_index) {
    throw std::runtime_error(std::string("GDN: ") + name + " must be on the same NPU as state_indices");
  }
  if (!meta.contiguous) {
    throw std::runtime_error(std::string("GDN: ") + name + " must be contiguous");
  }
}

struct GdnAclList;
class GdnListArg {
 public:
  GdnListArg(std::vector<Tensor> pages, int32_t device_index, const char* name) {
    using namespace fla_npu_stable::stable;
    using Create = GdnAclList* (*)(const aclTensor* const*, uint64_t);
    using Destroy = int (*)(const GdnAclList*);
    auto& runtime = fla_npu_stable::Runtime::instance();
    static const auto create = reinterpret_cast<Create>(runtime.symbol("aclCreateTensorList"));
    static const auto destroy = reinterpret_cast<Destroy>(runtime.symbol("aclDestroyTensorList"));
    std::vector<AclTensorView> views;
    std::vector<const aclTensor*> members;
    for (const auto& page : pages) {
      auto meta = meta_of(page);
      check_gdn_storage(meta, device_index, name);
      views.emplace_back(meta, kAclFormatNd, true);
      members.push_back(views.back().get());
    }
    auto* list = create(members.data(), members.size());
    if (!list) throw std::runtime_error("GDN: aclCreateTensorList failed");
    for (auto& view : views) view.release();
    list_.reset(list, [keep = std::move(pages)](GdnAclList* p) { destroy(p); });
  }
  GdnAclList* get() const { return list_.get(); }

 private:
  std::shared_ptr<GdnAclList> list_;
};

constexpr const char* kSchema_gdn_commit =
    "npu_gdn_recoverssm_commit_compact_fused(int call, Tensor state_indices, Tensor final_state_indices, "
    "Tensor state_commit_lens, Tensor? boundary_state_indices, Tensor? boundary_recovery_lens, "
    "Tensor? boundary_commit_lens, int null_block_id, bool align_mode, int stream) -> ()";

std::tuple<> run_gdn_recoverssm_commit_compact_fused(
    int64_t call, Tensor state_indices, Tensor final_state_indices, Tensor state_commit_lens,
    std::optional<Tensor> boundary_state_indices, std::optional<Tensor> boundary_recovery_lens,
    std::optional<Tensor> boundary_commit_lens, int64_t null_block_id, bool align_mode, int64_t stream) {
  using namespace fla_npu_stable::stable;
  auto batch = gdnPages.extract(call);
  if (batch.empty()) throw std::runtime_error("GDN: missing layer lists");
  auto& p = batch.mapped();
  const auto device = meta_of(state_indices);
  const auto index = device.device_index;
  check_gdn_storage(device, index, "state_indices");
  const auto checked = [&](const Tensor& t, const char* name) {
    auto meta = meta_of(t);
    check_gdn_storage(meta, index, name);
    return meta;
  };
  const auto optional = [&](const std::optional<Tensor>& t, const char* name) -> std::optional<GdnMeta> {
    if (!t) return std::nullopt;
    return checked(*t, name);
  };
  FLA_STABLE_EXEC("aclnnInplaceGdnRecoverssmCommitCompactFused", device, stream,
                  GdnListArg(std::move(p[0]), index, "convstates"),
                  GdnListArg(std::move(p[1]), index, "state"),
                  GdnListArg(std::move(p[2]), index, "correction"),
                  GdnListArg(std::move(p[3]), index, "normalized_key"),
                  GdnListArg(std::move(p[4]), index, "decay"),
                  nd_tensor(device), nd_tensor(checked(final_state_indices, "final_state_indices")),
                  nd_tensor(checked(state_commit_lens, "state_commit_lens")),
                  nd_optional_tensor(optional(boundary_state_indices, "boundary_state_indices")),
                  nd_optional_tensor(optional(boundary_recovery_lens, "boundary_recovery_lens")),
                  nd_optional_tensor(optional(boundary_commit_lens, "boundary_commit_lens")),
                  scalar(null_block_id), scalar(align_mode));
  return {};
}
}  // namespace
