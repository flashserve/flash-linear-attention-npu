// SPDX-License-Identifier: BSD-3-Clause
#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"

namespace {
constexpr const char* kSchema_flashgdn_fwd =
    "npu_flashgdn_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
    "Tensor? cu_seqlens, Tensor? initial_state, float scale, int stream) -> (Tensor, Tensor)";

std::tuple<torch::stable::Tensor, torch::stable::Tensor> run_npu_flashgdn_fwd(
    torch::stable::Tensor q, torch::stable::Tensor k, torch::stable::Tensor v, torch::stable::Tensor g,
    torch::stable::Tensor beta, std::optional<torch::stable::Tensor> cu,
    std::optional<torch::stable::Tensor> initial, double scale, int64_t stream) {
  using namespace fla_npu_stable::stable;
  const auto vm = meta_of(v);
  const auto boundaries = int_values(cu);
  const auto n = cu ? std::max<int64_t>(0, static_cast<int64_t>(boundaries.size()) - 1)
                    : (vm.sizes.empty() ? 0 : vm.sizes.front());
  const auto hv = vm.sizes.size() >= 2 ? vm.sizes[vm.sizes.size()-2] : 0;
  auto o = allocate_sizes(vm.sizes, vm.scalar_type, vm);
  auto ht = allocate_sizes({n, hv, 128, 128}, at_shim::kFloat, vm);
  FLA_STABLE_EXEC("aclnnFlashGdnFwd", vm, stream, tensor(meta_of(q)), tensor(meta_of(k)),
                  tensor(vm), tensor(meta_of(g)), tensor(meta_of(beta)), int_array(boundaries),
                  optional_tensor(initial), scalar(scale), out_tensor(meta_of(o)), out_tensor(meta_of(ht)));
  return {o,ht};
}
}
