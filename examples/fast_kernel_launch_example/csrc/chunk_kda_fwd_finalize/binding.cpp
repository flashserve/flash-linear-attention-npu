/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "native_binding.h"
#include "launch.h"
#include "plan.h"
namespace ascend_ops::NativeLaunch {
void KdaFwdFinalize(const OptionalTensors &inputs, at::TensorList outputs, const std::string & output_layout, bool state_v_first)
{
    Run("ChunkKdaFwdFinalize", TileKdaFwdFinalize, inputs, outputs,
        {{"output_layout", output_layout.c_str()}, {"state_v_first", state_v_first}},
        LaunchKdaFwdFinalize);
}

}
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("_chunk_kda_fwd_finalize_direct(Tensor?[] inputs, Tensor(a!)[] outputs, str output_layout, bool state_v_first) -> ()");
}
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("_chunk_kda_fwd_finalize_direct", ascend_ops::NativeLaunch::KdaFwdFinalize);
}
