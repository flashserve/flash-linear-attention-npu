/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "native_binding.h"
#include "launch.h"
#include "plan.h"
namespace ascend_ops::NativeLaunch {
void FwdH(const OptionalTensors &inputs, at::TensorList outputs, bool output_final_state, int64_t chunk_size, bool save_new_value, bool use_exp2, bool state_v_first, int64_t logical_batch, int64_t logical_seqlen, int64_t logical_k_heads, int64_t logical_v_heads, int64_t logical_k_dim, int64_t logical_v_dim, at::IntArrayRef seq_chunk_counts, const std::string & layout)
{
    Run("ChunkFwdH", TileFwdH, inputs, outputs,
        {{"output_final_state", output_final_state}, {"chunk_size", chunk_size}, {"save_new_value", save_new_value}, {"use_exp2", use_exp2}, {"state_v_first", state_v_first}, {"logical_batch", logical_batch}, {"logical_seqlen", logical_seqlen}, {"logical_k_heads", logical_k_heads}, {"logical_v_heads", logical_v_heads}, {"logical_k_dim", logical_k_dim}, {"logical_v_dim", logical_v_dim}, {"seq_chunk_counts", std::vector<int64_t>(seq_chunk_counts.begin(), seq_chunk_counts.end())}, {"layout", layout.c_str()}},
        LaunchFwdH);
}

}
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("_chunk_fwd_h_direct(Tensor?[] inputs, Tensor(a!)[] outputs, bool output_final_state, int chunk_size, bool save_new_value, bool use_exp2, bool state_v_first, int logical_batch, int logical_seqlen, int logical_k_heads, int logical_v_heads, int logical_k_dim, int logical_v_dim, int[] seq_chunk_counts, str layout) -> ()");
}
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("_chunk_fwd_h_direct", ascend_ops::NativeLaunch::FwdH);
}
