#include "stable/boxed.h"
#include "stable/exec.h"

namespace {
using torch::stable::Tensor;

constexpr const char* kSchemaGlmKdaRecoverSsmPrepared =
    "npu_glm_kda_recover_ssm_prepared(Tensor hidden, Tensor in_weight, Tensor decay_b, Tensor gate_b, Tensor conv_weight, "
    "Tensor a_log, Tensor dt_bias, Tensor norm_weight, Tensor out_weight, Tensor(a!) conv_state, "
    "Tensor(b!) checkpoint, Tensor(c!) correction, Tensor(d!) key_gate, Tensor query_start_loc, Tensor state_indices, "
    "Tensor? conv_num_accepted, Tensor? record_rows, Tensor? pending, float lower_bound, float norm_eps, "
    "Tensor(f!)? decay_cache, Tensor(g!)? normalized_key_cache, bool store_raw_gate, "
    "Tensor(e!) out, int stream) -> Tensor(e!)";

Tensor run_glm_kda_recover_ssm_prepared(
    Tensor hidden, Tensor in_weight, Tensor decay_b, Tensor gate_b, Tensor conv_weight, Tensor a_log,
    Tensor dt_bias, Tensor norm_weight, Tensor out_weight, Tensor conv_state, Tensor checkpoint,
    Tensor correction, Tensor key_gate, Tensor query_start_loc, Tensor state_indices,
    std::optional<Tensor> conv_num_accepted, std::optional<Tensor> record_rows, std::optional<Tensor> pending,
    double lower_bound, double norm_eps, std::optional<Tensor> decay_cache,
    std::optional<Tensor> normalized_key_cache, bool store_raw_gate, Tensor out, int64_t stream)
{
    using namespace fla_npu_stable::stable;
    const auto input = meta_of(hidden);
    FLA_STABLE_EXEC("aclnnGlmKdaRecoverSsmPreparedV2", input, stream, tensor(input), nd_tensor(in_weight), tensor(decay_b),
                    tensor(gate_b), tensor(conv_weight), tensor(a_log), tensor(dt_bias), tensor(norm_weight),
                    nd_tensor(out_weight), tensor(conv_state), tensor(checkpoint), tensor(correction), tensor(key_gate),
                    tensor(query_start_loc), tensor(state_indices), optional_tensor(conv_num_accepted),
                    optional_tensor(record_rows), optional_tensor(pending), scalar(lower_bound), scalar(norm_eps), optional_tensor(decay_cache),
                    optional_tensor(normalized_key_cache), scalar(store_raw_gate), out_tensor(out));
    return out;
}
} // namespace
