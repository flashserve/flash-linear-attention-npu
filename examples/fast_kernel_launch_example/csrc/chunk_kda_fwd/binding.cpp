/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "native_binding.h"
#include "launch.h"
#include "plan.h"
#include "validation.h"
namespace ascend_ops::NativeLaunch {
void KdaFwd(const OptionalTensors &inputs, at::TensorList outputs, const std::string & layout, double scale, int64_t chunk_size, bool safe_gate, double lower_bound, bool use_gate_in_kernel, bool state_v_first, int64_t stage)
{
    ValidateKdaForward(inputs, layout, chunk_size);
    Run("ChunkKdaFwd", TileKdaFwd, inputs, outputs,
        {{"layout", layout.c_str()}, {"scale", scale}, {"chunk_size", chunk_size}, {"safe_gate", safe_gate}, {"lower_bound", static_cast<float>(lower_bound)}, {"use_gate_in_kernel", use_gate_in_kernel}, {"state_v_first", state_v_first}, {"stage", stage}},
        LaunchKdaFwd);
}

}
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("_chunk_kda_fwd_direct(Tensor?[] inputs, Tensor(a!)[] outputs, str layout, float scale, int chunk_size, bool safe_gate, float lower_bound, bool use_gate_in_kernel, bool state_v_first, int stage) -> ()");
}
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("_chunk_kda_fwd_direct", ascend_ops::NativeLaunch::KdaFwd);
}
