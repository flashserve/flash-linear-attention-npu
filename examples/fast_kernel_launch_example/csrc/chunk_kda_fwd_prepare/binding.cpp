/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "native_binding.h"
#include "launch.h"
#include "plan.h"
#include "../chunk_kda_fwd/validation.h"
namespace ascend_ops::NativeLaunch {
void KdaFwdPrepare(const OptionalTensors &inputs, at::TensorList outputs, const std::string & layout, double scale, int64_t chunk_size, double epsilon, bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel, bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, bool safe_gate, double lower_bound, bool use_exp2, int64_t output_mode)
{
    ValidateKdaForward(inputs, layout, chunk_size);
    Run("ChunkKdaFwdPrepare", TileKdaFwdPrepare, inputs, outputs,
        {{"layout", layout.c_str()}, {"scale", static_cast<float>(scale)}, {"chunk_size", chunk_size}, {"epsilon", static_cast<float>(epsilon)}, {"use_qk_l2norm_in_kernel", use_qk_l2norm_in_kernel}, {"use_gate_in_kernel", use_gate_in_kernel}, {"use_beta_sigmoid_in_kernel", use_beta_sigmoid_in_kernel}, {"allow_neg_eigval", allow_neg_eigval}, {"safe_gate", safe_gate}, {"lower_bound", static_cast<float>(lower_bound)}, {"use_exp2", use_exp2}, {"output_mode", output_mode}},
        LaunchKdaFwdPrepare);
}

}
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("_chunk_kda_fwd_prepare_direct(Tensor?[] inputs, Tensor(a!)[] outputs, str layout, float scale, int chunk_size, float epsilon, bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel, bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, bool safe_gate, float lower_bound, bool use_exp2, int output_mode) -> ()");
}
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("_chunk_kda_fwd_prepare_direct", ascend_ops::NativeLaunch::KdaFwdPrepare);
}
