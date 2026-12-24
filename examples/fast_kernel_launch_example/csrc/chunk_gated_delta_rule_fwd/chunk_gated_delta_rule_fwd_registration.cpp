/** Direct GDN forward dispatcher for the ABI-compatible operator boundary. */
#include "chunk_gated_delta_rule_fwd_direct.h"

#include <ATen/ATen.h>
#include <torch/library.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>

using Tensor = at::Tensor;
using OptionalTensor = c10::optional<Tensor>;
using OptionalInts = c10::OptionalIntArrayRef;

extern "C" {
void gdn_direct_clear_cache_bridge();
void gdn_forward_direct_bridge(
    const Tensor *q, const Tensor *k, const Tensor *v, const Tensor *g,
    const Tensor *beta, const Tensor *initial, bool outputFinal, int64_t chunk,
    const int64_t *cuData, size_t cuSize, const int64_t *indexData, size_t indexSize,
    double scale, bool useExp2, bool useNorm, bool useBetaSigmoid, bool allowNeg,
    bool disableRecompute, bool returnStates, bool stateVFirst, const char *layout,
    Tensor *outputs, bool *defined);
}

namespace ascend_ops::gdn {
using Result = std::tuple<Tensor, OptionalTensor, OptionalTensor, OptionalTensor,
                          OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor,
                          OptionalTensor, OptionalTensor>;

Result Direct(
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g, const Tensor &beta,
    const OptionalTensor &initial, bool outputFinal, int64_t chunk, OptionalInts cu,
    OptionalInts indices, double scale, bool useExp2, bool useNorm, bool useBetaSigmoid,
    bool allowNeg, bool disableRecompute, bool returnStates, bool stateVFirst,
    const std::string &layout)
{
    Tensor outputs[10];
    bool defined[10] = {};
    gdn_forward_direct_bridge(
        &q, &k, &v, &g, &beta, initial ? &*initial : nullptr, outputFinal, chunk,
        cu ? cu->data() : nullptr, cu ? cu->size() : 0,
        indices ? indices->data() : nullptr, indices ? indices->size() : 0,
        scale, useExp2, useNorm, useBetaSigmoid, allowNeg, disableRecompute,
        returnStates, stateVFirst, layout.c_str(), outputs, defined);
    auto optional = [&](size_t slot) -> OptionalTensor {
        return defined[slot] ? OptionalTensor(outputs[slot]) : c10::nullopt;
    };
    return {outputs[0], optional(1), optional(2), optional(3), optional(4),
            optional(5), optional(6), optional(7), optional(8), optional(9)};
}

void ClearCache()
{
    gdn_direct_clear_cache_bridge();
}
} // namespace ascend_ops::gdn

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("_chunk_gdn_direct_clear_cache() -> ()");
    m.def("chunk_gated_delta_rule_fwd_direct(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, *, Tensor? initial_state=None, bool output_final_state=False, int chunk_size=64, int[]? cu_seqlens=None, int[]? chunk_indices=None, float scale=1.0, bool use_exp2=False, bool use_qk_l2norm_in_kernel=False, bool use_beta_sigmoid_in_kernel=False, bool allow_neg_eigval=False, bool disable_recompute=True, bool return_intermediate_states=False, bool state_v_first=False, str layout=\"BNSD\") -> (Tensor, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("_chunk_gdn_direct_clear_cache", ascend_ops::gdn::ClearCache);
    m.impl("chunk_gated_delta_rule_fwd_direct", ascend_ops::gdn::Direct);
}
