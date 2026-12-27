// Stable-ABI adapter for `npu_recurrent_gdn2` (GDN-2 recurrent forward).
//
// The operator is declared with the CANN-generated Inner two-stage ACLNN
// interface (`aclnnInnerRecurrentGdn2GetWorkspaceSize` / `aclnnInnerRecurrentGdn2`).
// `initial_state`, `initial_state_out`, and `final_state` are all OPTIONAL:
// - When `initial_state` is None, nullptr is passed and the kernel zero-initializes
//   the state in UB with 0 B extra HBM allocation.
// - When `inplace_final_state` is false, `initial_state_out` receives nullptr
//   (never aliases read-only `initial_state` and allocates 0 B extra HBM).
// - When `output_final_state` is false (or `inplace_final_state` is true),
//   `final_state` receives nullptr (0 B extra HBM).

#include "stable/boxed.h"
#include "stable/exec.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
using torch::stable::Tensor;
using fla_npu_stable::stable::TensorArg;
using fla_npu_stable::stable::TensorMeta;
using fla_npu_stable::stable::allocate_like;
using fla_npu_stable::stable::kAclFormatNd;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::nd_out_tensor;
using fla_npu_stable::stable::optional_tensor;
using fla_npu_stable::stable::scalar;

constexpr const char* kSchemaRecurrentGdn2 =
    "npu_recurrent_gdn2(Tensor q, Tensor k, Tensor v, Tensor g, Tensor b, Tensor w, "
    "Tensor(a!)? initial_state, Tensor? cu_seqlens, Tensor? ssm_state_indices, Tensor? A_log, "
    "Tensor? dt_bias, Tensor? num_accepted_tokens, float scale, bool output_final_state, "
    "bool inplace_final_state, bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel, "
    "bool use_bw_sigmoid_in_kernel, bool allow_neg_eigval, float lower_bound, bool state_v_first, "
    "Tensor? out, Tensor? final_state_out, int stream) -> (Tensor, Tensor?)";

std::tuple<Tensor, std::optional<Tensor>> run_recurrent_gdn2(
    Tensor q, Tensor k, Tensor v, Tensor g, Tensor b, Tensor w,
    std::optional<Tensor> initial_state, std::optional<Tensor> cu_seqlens,
    std::optional<Tensor> ssm_state_indices, std::optional<Tensor> A_log,
    std::optional<Tensor> dt_bias, std::optional<Tensor> num_accepted_tokens,
    double scale, bool output_final_state, bool inplace_final_state,
    bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel,
    bool use_bw_sigmoid_in_kernel, bool allow_neg_eigval, double lower_bound,
    bool state_v_first, std::optional<Tensor> out_opt,
    std::optional<Tensor> final_state_prealloc, int64_t stream)
{
    const TensorMeta value_meta = meta_of(v);
    Tensor out = out_opt.has_value() ? *out_opt : allocate_like(value_meta);

    if (inplace_final_state && !initial_state.has_value()) {
        throw std::invalid_argument(
            "npu_recurrent_gdn2: initial_state cannot be None when inplace_final_state=True");
    }

    TensorMeta state_out_meta;  // undefined -> nullptr when !inplace_final_state
    if (inplace_final_state) {
        state_out_meta = meta_of(*initial_state);
    }

    std::optional<Tensor> final_state_out;
    TensorMeta final_meta;  // undefined -> nullptr when !output_final_state || inplace_final_state
    if (!inplace_final_state && output_final_state) {
        if (final_state_prealloc.has_value()) {
            final_state_out = final_state_prealloc;
        } else if (initial_state.has_value()) {
            final_state_out.emplace(allocate_like(meta_of(*initial_state)));
        } else {
            throw std::invalid_argument(
                "npu_recurrent_gdn2: final_state_out must be provided when initial_state=None "
                "and output_final_state=True");
        }
        final_meta = meta_of(*final_state_out);
    }

    FLA_STABLE_EXEC("aclnnInnerRecurrentGdn2", value_meta, stream,
                    TensorArg(meta_of(q), kAclFormatNd),
                    TensorArg(meta_of(k), kAclFormatNd),
                    TensorArg(value_meta, kAclFormatNd),
                    TensorArg(meta_of(g), kAclFormatNd),
                    TensorArg(meta_of(b), kAclFormatNd),
                    TensorArg(meta_of(w), kAclFormatNd),
                    optional_tensor(initial_state),
                    optional_tensor(cu_seqlens),
                    optional_tensor(ssm_state_indices),
                    optional_tensor(A_log),
                    optional_tensor(dt_bias),
                    optional_tensor(num_accepted_tokens),
                    scalar(scale),
                    scalar(output_final_state),
                    scalar(inplace_final_state),
                    scalar(use_qk_l2norm_in_kernel),
                    scalar(use_gate_in_kernel),
                    scalar(use_bw_sigmoid_in_kernel),
                    scalar(allow_neg_eigval),
                    scalar(lower_bound),
                    scalar(state_v_first),
                    nd_out_tensor(meta_of(out)),
                    nd_out_tensor(state_out_meta),
                    nd_out_tensor(final_meta));

    std::optional<Tensor> result_state;
    if (inplace_final_state) {
        result_state = initial_state;
    } else if (output_final_state) {
        result_state = final_state_out;
    }
    return {out, result_state};
}
}  // namespace

// The schema / implementation registration lives in stable_ops.cpp:
//   m.def(kSchemaRecurrentGdn2);
//   m.impl("npu_recurrent_gdn2",
//          &fla_npu_stable::stable::boxed_adapter<run_recurrent_gdn2>);
