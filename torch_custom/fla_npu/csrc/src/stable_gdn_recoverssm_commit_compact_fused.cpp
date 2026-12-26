// SPDX-License-Identifier: BSD-3-Clause
#include "stable/boxed.h"
#include "stable/exec.h"
#include <array>
#include <memory>
#include <unordered_map>

namespace {
using GdnTensor = torch::stable::Tensor;
using GdnPages = std::array<std::vector<GdnTensor>, 5>;

// Older stable runtimes cannot box Tensor[]. Collect handles per invocation,
// then issue exactly one ACLNN launch for all layers. No device work here.
thread_local std::unordered_map<int64_t, GdnPages> gdnPages;

std::tuple<> collect_gdn_layer(int64_t call, GdnTensor conv, GdnTensor state, GdnTensor corr,
                               GdnTensor key, GdnTensor decay) {
  auto& pages = gdnPages[call];
  pages[0].push_back(std::move(conv));
  pages[1].push_back(std::move(state));
  pages[2].push_back(std::move(corr));
  pages[3].push_back(std::move(key));
  pages[4].push_back(std::move(decay));
  return {};
}

std::tuple<> discard_gdn_layers(GdnTensor anchor, int64_t call) {
  (void)anchor;
  gdnPages.erase(call);
  return {};
}

struct GdnAclList;
class GdnListArg {
 public:
  explicit GdnListArg(std::vector<GdnTensor> pages) {
    using namespace fla_npu_stable::stable;
    using Create = GdnAclList* (*)(const aclTensor* const*, uint64_t);
    using Destroy = int (*)(const GdnAclList*);
    auto& runtime = fla_npu_stable::Runtime::instance();
    static const auto create = reinterpret_cast<Create>(runtime.symbol("aclCreateTensorList"));
    static const auto destroy = reinterpret_cast<Destroy>(runtime.symbol("aclDestroyTensorList"));
    std::vector<AclTensorView> views;
    std::vector<const aclTensor*> members;
    for (const auto& page : pages) {
      views.emplace_back(meta_of(page), kAclFormatNd, true);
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

std::tuple<> run_gdn_commit(int64_t call, GdnTensor src, GdnTensor dst, GdnTensor lengths,
                            std::optional<GdnTensor> boundary, std::optional<GdnTensor> recovery,
                            std::optional<GdnTensor> boundary_length, int64_t sentinel,
                            bool align, int64_t stream) {
  using namespace fla_npu_stable::stable;
  auto batch = gdnPages.extract(call);
  if (batch.empty()) throw std::runtime_error("GDN: missing layer lists");
  auto& p = batch.mapped();
  const auto device = meta_of(src);
  FLA_STABLE_EXEC("aclnnInplaceGdnRecoverssmCommitCompactFused", device, stream,
                  GdnListArg(std::move(p[0])), GdnListArg(std::move(p[1])), GdnListArg(std::move(p[2])),
                  GdnListArg(std::move(p[3])), GdnListArg(std::move(p[4])),
                  nd_tensor(src), nd_tensor(dst), nd_tensor(lengths), nd_optional_tensor(boundary),
                  nd_optional_tensor(recovery), nd_optional_tensor(boundary_length),
                  scalar(sentinel), scalar(align));
  return {};
}
}  // namespace
