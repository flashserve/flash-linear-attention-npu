// Stable ABI: one public experimental OpType and one full C32 launch.
#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"
#include <optional>
#include <string>
#include <tuple>
#include <array>
namespace {
using torch::stable::Tensor;
using namespace fla_npu_stable::stable;
// Query physical format through the Stable dispatcher; no format cast or
// acceptance decision belongs in this adapter. CPU inputs still reach ACLNN.
TensorArg flash_kda_c32_descriptor(const std::optional<Tensor>& value) {
    if (!value.has_value()) return TensorArg(TensorMeta());
    const auto meta = meta_of(*value);
    int32_t format = kAclFormatNd;
    if (meta.device_type != 0) {
        std::array<StableIValue,1> stack{from(*value)};
        TORCH_ERROR_CODE_CHECK(aoti_torch_call_dispatcher("npu::get_npu_format", "", stack.data()));
        format = static_cast<int32_t>(to<int64_t>(stack[0]));
    }
    return TensorArg(meta, format, false);
}
constexpr const char* kSchema_flash_kda_fwd_c32 =
    "npu_flash_kda_fwd_c32(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
    "Tensor? A_log, Tensor? dt_bias, Tensor? initial_state, "
    "Tensor? cu_seqlens, Tensor? chunk_indices, int layout, float scale, "
    "bool safe_gate, float lower_bound, "
    "bool use_gate_in_kernel, bool state_v_first, float epsilon, "
    "bool use_qk_l2norm_in_kernel, bool use_beta_sigmoid_in_kernel, "
    "bool allow_neg_eigval, bool use_exp2, bool output_final_state, "
    "bool disable_recompute, bool return_intermediate_states, "
    "Tensor? q_hat_out, Tensor? k_hat_out, Tensor? q_rstd_out, "
    "Tensor? k_rstd_out, Tensor? beta_eff_out, int stream) "
    "-> (Tensor, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, "
    "Tensor?, Tensor?, Tensor?)";

std::tuple<Tensor, std::optional<Tensor>, std::optional<Tensor>,
           std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>,
           std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>,
           std::optional<Tensor>, std::optional<Tensor>>
run_npu_flash_kda_fwd_c32(
    Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta,
    std::optional<Tensor> A_log, std::optional<Tensor> dt_bias,
    std::optional<Tensor> initial_state,
    std::optional<Tensor> cu_seqlens, std::optional<Tensor> chunk_indices,
    int64_t layout, double scale, bool safe_gate,
    double lower_bound, bool use_gate_in_kernel, bool state_v_first,
    double epsilon, bool use_qk_l2norm_in_kernel,
    bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, bool use_exp2,
    bool output_final_state, bool disable_recompute,
    bool return_intermediate_states,
    std::optional<Tensor> q_hat_out, std::optional<Tensor> k_hat_out,
    std::optional<Tensor> q_rstd_out, std::optional<Tensor> k_rstd_out,
    std::optional<Tensor> beta_eff_out, int64_t stream) {

    const auto qm=meta_of(q);
    Tensor output=allocate_sizes(qm.sizes,at_shim::kBFloat16,qm);
    std::optional<Tensor> final;
    TensorMeta finalMeta;
    if(output_final_state) {
        // Bounded allocation candidates only. Invalid descriptors are still
        // forwarded unchanged and rejected by ACLNN, never normalized here.
        const int64_t heads=qm.sizes.size()>2 && (qm.sizes[2]==4 || qm.sizes[2]==8) ? qm.sizes[2]:1;
        int64_t sequences=1;
        if(cu_seqlens.has_value()) {
            const auto cm=meta_of(*cu_seqlens);
            if(cm.sizes.size()==1 && cm.sizes[0]>=2 && qm.sizes.size()>1 && qm.sizes[1]>=1 && qm.sizes[1]<=131072 && cm.sizes[0]<=qm.sizes[1]+1)sequences=cm.sizes[0]-1;
        }
        final=allocate_sizes({sequences,heads,128,128},at_shim::kFloat,qm);
        finalMeta=meta_of(*final);
    }
    FLA_STABLE_EXEC("aclnnFlashKdaFwdC32",qm,stream,
        TensorArg(flash_kda_c32_descriptor(q)),TensorArg(flash_kda_c32_descriptor(k)),TensorArg(flash_kda_c32_descriptor(v)),
        TensorArg(flash_kda_c32_descriptor(g)),TensorArg(flash_kda_c32_descriptor(beta)),
        TensorArg(flash_kda_c32_descriptor(A_log)),TensorArg(flash_kda_c32_descriptor(dt_bias)),TensorArg(flash_kda_c32_descriptor(initial_state)),
        TensorArg(flash_kda_c32_descriptor(cu_seqlens)),TensorArg(flash_kda_c32_descriptor(chunk_indices)),
        CStrArg(layout==0 ? "BSND":"unsupported"),scalar(scale),scalar(safe_gate),scalar(lower_bound),scalar(use_gate_in_kernel),
        scalar(state_v_first),scalar(epsilon),scalar(use_qk_l2norm_in_kernel),scalar(use_beta_sigmoid_in_kernel),
        scalar(allow_neg_eigval),scalar(use_exp2),scalar(output_final_state),
        scalar(disable_recompute),scalar(return_intermediate_states),nd_out_tensor(meta_of(output)),
        nd_out_tensor(finalMeta),out_tensor(TensorMeta()),out_tensor(TensorMeta()),out_tensor(TensorMeta()),
        out_tensor(TensorMeta()),out_tensor(TensorMeta()),out_tensor(TensorMeta()),out_tensor(TensorMeta()),
        out_tensor(TensorMeta()),out_tensor(TensorMeta()),TensorArg(flash_kda_c32_descriptor(q_hat_out)),
        TensorArg(flash_kda_c32_descriptor(k_hat_out)),TensorArg(flash_kda_c32_descriptor(q_rstd_out)),
        TensorArg(flash_kda_c32_descriptor(k_rstd_out)),TensorArg(flash_kda_c32_descriptor(beta_eff_out)));
    const std::optional<Tensor> none;
    return std::make_tuple(output,final,none,none,none,none,none,none,none,none,none);
}
} // namespace
