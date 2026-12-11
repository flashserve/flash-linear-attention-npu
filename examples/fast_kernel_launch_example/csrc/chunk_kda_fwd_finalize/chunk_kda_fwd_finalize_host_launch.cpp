/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "chunk_kda_fwd_host_launch.h"
#undef TORCH_MODE
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_tiling_key.h"
#include "chunk_kda_fwd_kernel_entry.h"
#if defined(__NPU_ARCH__)
#define chunk_kda_fwd_finalize __mix__(1, USE_AIV_INPUT_MOVER ? 2 : 0) __schedmode__(1) chunk_kda_fwd_finalize_LaunchKdaFwdFinalize_direct
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize.cpp"
#undef chunk_kda_fwd_finalize
#else
template <bool USE_AIV_INPUT_MOVER>
__global__ __mix__(1, USE_AIV_INPUT_MOVER ? 2 : 0) __schedmode__(1) __aicore__ void chunk_kda_fwd_finalize_LaunchKdaFwdFinalize_direct(
    GM_ADDR qg_scaled, GM_ADDR aqk, GM_ADDR v_new, GM_ADDR h,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR attn_out,
    GM_ADDR workspace, GM_ADDR tiling) {}
#endif
#undef GetUserWorkspace

namespace ascend_ops::NativeLaunch {
void LaunchKdaFwdFinalize(const LaunchArguments &a)
{
    using namespace KdaFinalize;
    bool launched = Select<0, 1>([&](auto MOVER) {
        if (a.key != GET_TPL_TILING_KEY(decltype(MOVER)::value)) return false;
        chunk_kda_fwd_finalize_LaunchKdaFwdFinalize_direct<decltype(MOVER)::value><<<a.blocks, nullptr, a.stream>>>(
        a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
        a.pointers[5], a.pointers[6], a.pointers[7], a.pointers[8]);
        return true;
    });
    if (launched) return;
    throw std::runtime_error("KdaFwdFinalize: unsupported production TilingKey");
}
}

namespace ascend_ops::NativeLaunch {
void KdaFwdFinalize(const OptionalTensors &inputs, at::TensorList outputs, const std::string & output_layout, bool state_v_first)
{
    Run("ChunkKdaFwdFinalize", inputs, outputs,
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
