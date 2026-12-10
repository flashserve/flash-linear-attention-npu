/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "direct_launch.h"

namespace ascend_ops::NativeLaunch::detail {
template <int Gate>
void LaunchKdaFwdInstance(const LaunchArguments &);
}

// The same source is compiled for registration and private dtype instances.
#if defined(DIRECT_KERNEL_INSTANCE)
#undef TORCH_MODE
#include "native_kernel_entry.h"
#include <cstdint>
struct alignas(8) ChunkKdaFwdTilingData {
#define TILING_DATA_FIELD_DEF(Type, name) Type name
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_host/chunk_kda_fwd_tiling_fields.def"
#undef TILING_DATA_FIELD_DEF
};
#define DTYPE_Q bfloat16_t
#define DTYPE_BETA DIRECT_GATE_TYPE
#define DTYPE_G DIRECT_GATE_TYPE
#define DTYPE_A_LOG DIRECT_GATE_TYPE
#undef TILING_KEY_VAR
#define TILING_KEY_VAR 2UL
#undef TILING_KEY_IS
#define TILING_KEY_IS(key) ((key) == 2)
#if defined(__NPU_ARCH__)
#define chunk_kda_fwd __mix__(1, 2) __schedmode__(1) DIRECT_KERNEL_NAME
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd.cpp"
#undef chunk_kda_fwd
#else
extern "C" __global__ __mix__(1, 2) __schedmode__(1) __aicore__ void DIRECT_KERNEL_NAME(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR initial_state,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR attn_out,
    GM_ADDR final_state, GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk,
    GM_ADDR w, GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR v_new, GM_ADDR h,
    GM_ADDR qg_scaled, GM_ADDR u_seed, GM_ADDR workspace, GM_ADDR tiling) {}
#endif
#undef GetUserWorkspace

namespace ascend_ops::NativeLaunch::detail {
template <>
void LaunchKdaFwdInstance<DIRECT_GATE_CODE>(const LaunchArguments &a)
{
    if (a.key == 2) {
        DIRECT_KERNEL_NAME<<<a.blocks, nullptr, a.stream>>>(
        a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
        a.pointers[5], a.pointers[6], a.pointers[7], a.pointers[8], a.pointers[9],
        a.pointers[10], a.pointers[11], a.pointers[12], a.pointers[13], a.pointers[14],
        a.pointers[15], a.pointers[16], a.pointers[17], a.pointers[18], a.pointers[19],
        a.pointers[20], a.pointers[21], a.pointers[22], a.pointers[23], a.pointers[24]);
        return;
    }
    throw std::runtime_error("KdaFwd: unsupported production TilingKey");
}
}
#else
namespace ascend_ops::NativeLaunch {
void LaunchKdaFwd(const LaunchArguments &a)
{
    DispatchType(a.inputTypes[4], [&](auto B) {
        detail::LaunchKdaFwdInstance<decltype(B)::value>(a);
    });
}

}

namespace ascend_ops::NativeLaunch {
void KdaFwd(const OptionalTensors &inputs, at::TensorList outputs, const std::string & layout, double scale, int64_t chunk_size, bool safe_gate, double lower_bound, bool use_gate_in_kernel, bool state_v_first, int64_t stage)
{
    ValidateKdaForward(inputs, layout, chunk_size);
    Run("ChunkKdaFwd", inputs, outputs,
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
#endif
