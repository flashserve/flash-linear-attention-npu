// SPDX-License-Identifier: BSD-3-Clause
#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"
#include "stable/flashgdn_output_shapes.h"

namespace {
using torch::stable::Tensor;

constexpr const char* kSchema_flashgdn_fwd =
    "npu_flashgdn_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
    "Tensor? cu_seqlens, Tensor? initial_state, float scale, int layout, int stream) -> (Tensor, Tensor)";

std::tuple<Tensor, Tensor> run_npu_flashgdn_fwd(
    Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta,
    std::optional<Tensor> cu_seqlens, std::optional<Tensor> initial_state,
    double scale, int64_t layout, int64_t stream) {
  using namespace fla_npu_stable::stable;
  const auto vm = meta_of(v);
  const auto boundaries = int_values(cu_seqlens);
  const auto shapes = flashgdn_output_shapes(vm.sizes, boundaries, cu_seqlens.has_value());
  auto o = allocate_sizes(shapes.o, vm.scalar_type, vm);
  auto ht = allocate_sizes(shapes.ht, at_shim::kFloat, vm);
  FLA_STABLE_EXEC("aclnnFlashGdnFwd", vm, stream, nd_tensor(meta_of(q)), nd_tensor(meta_of(k)),
                  nd_tensor(vm), nd_tensor(meta_of(g)), nd_tensor(meta_of(beta)), int_array(boundaries),
                  nd_optional_tensor(initial_state), scalar(scale), scalar(layout),
                  nd_logical_out_tensor(meta_of(o)), nd_logical_out_tensor(meta_of(ht)));
  return {o,ht};
}
}
