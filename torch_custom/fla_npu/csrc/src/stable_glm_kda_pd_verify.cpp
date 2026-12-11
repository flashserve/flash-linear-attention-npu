#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"

namespace {
using torch::stable::Tensor;
using namespace fla_npu_stable::stable;
constexpr const char *kSchemaGlmKdaPdVerify =
    "npu_glm_kda_pd_verify(Tensor qkv, Tensor raw_g, Tensor raw_beta, Tensor output_gate, Tensor taps, "
    "Tensor(a!) history, Tensor a_log, Tensor dt_bias, Tensor gamma, Tensor checkpoint, "
    "Tensor starts, Tensor pages, Tensor accepted, Tensor(b!) correction, Tensor(c!) key_gate, "
    "Tensor(d!) decay, Tensor(e!) normalized_key, int slots, int history_page_stride, int history_row_stride, "
    "int state_page_stride, int state_head_stride, float lower_bound, float norm_eps, int stream) -> Tensor";

Tensor run_glm_kda_pd_verify(Tensor qkv, Tensor g, Tensor beta, Tensor gate, Tensor taps, Tensor history, Tensor a,
                             Tensor bias, Tensor gamma, Tensor state, Tensor starts, Tensor pages, Tensor accepted,
                             Tensor correction, Tensor key_gate, Tensor decay, Tensor key, int64_t slots, int64_t hp,
                             int64_t hr, int64_t sp, int64_t sh, double lower, double eps, int64_t stream)
{
    const auto input = meta_of(qkv);
    auto out = allocate_like(meta_of(gate));
    FLA_STABLE_EXEC("aclnnGlmKdaPdVerify", input, stream, nd_tensor(input), nd_tensor(g), nd_tensor(beta),
                    nd_tensor(gate), nd_tensor(taps), nd_out_tensor(meta_of(history)), nd_tensor(a), nd_tensor(bias),
                    nd_tensor(gamma), TensorArg(meta_of(state), kAclFormatNd, /*logical_storage=*/false),
                    nd_tensor(starts), nd_tensor(pages), nd_tensor(accepted),
                    nd_out_tensor(meta_of(correction)), nd_out_tensor(meta_of(key_gate)), nd_out_tensor(meta_of(decay)),
                    nd_out_tensor(meta_of(key)), scalar(slots), scalar(hp), scalar(hr), scalar(sp), scalar(sh),
                    scalar(lower), scalar(eps), nd_out_tensor(meta_of(out)));
    return out;
}
} // namespace
