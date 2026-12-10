/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "launch.h"
#undef TORCH_MODE
#include "kernel_entry.h"
#define DTYPE_Q bfloat16_t
#define DTYPE_BETA bfloat16_t
#define DTYPE_D_BETA bfloat16_t
#define DTYPE_RAW_G bfloat16_t
#define DTYPE_D_G bfloat16_t
#undef TILING_KEY_VAR
#define TILING_KEY_VAR 1UL
#undef TILING_KEY_IS
#define TILING_KEY_IS(key) ((key) == 1)
#if defined(__NPU_ARCH__)
#define chunk_kda_bwd_finalize __mix__(1, 2) __schedmode__(1) chunk_kda_bwd_finalize_LaunchKdaBwdFinalizeBf16Bf16_direct
#include "fla/ops/ascendc/kda/chunk_kda_bwd_finalize/op_kernel/chunk_kda_bwd_finalize.cpp"
#undef chunk_kda_bwd_finalize
#else
extern "C" __global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_kda_bwd_finalize_LaunchKdaBwdFinalizeBf16Bf16_direct(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk,
    GM_ADDR rawG, GM_ADDR beta, GM_ADDR aLog, GM_ADDR dtBias,
    GM_ADDR akk, GM_ADDR vNew, GM_ADDR h, GM_ADDR dh,
    GM_ADDR dvScan, GM_ADDR dAqk, GM_ADDR dqRaw,
    GM_ADDR qRstd, GM_ADDR kRstd,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dBeta,
    GM_ADDR dG, GM_ADDR dALog, GM_ADDR dDtBias,
    GM_ADDR workspace, GM_ADDR tiling) {}
#endif
#undef GetUserWorkspace

namespace ascend_ops::KdaGdn {
void LaunchKdaBwdFinalizeBf16Bf16(const LaunchArguments &a)
{
    if (a.key == 1 || a.key == 2 || a.key == 3 || a.key == 4) {
        chunk_kda_bwd_finalize_LaunchKdaBwdFinalizeBf16Bf16_direct<<<a.blocks, nullptr, a.stream>>>(
        a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
        a.pointers[5], a.pointers[6], a.pointers[7], a.pointers[8], a.pointers[9],
        a.pointers[10], a.pointers[11], a.pointers[12], a.pointers[13], a.pointers[14],
        a.pointers[15], a.pointers[16], a.pointers[17], a.pointers[18], a.pointers[19],
        a.pointers[20], a.pointers[21], a.pointers[22], a.pointers[23], a.pointers[24],
        a.pointers[25], a.pointers[26], a.pointers[27]);
        return;
    }
    throw std::runtime_error("KdaBwdFinalizeBf16Bf16: unsupported production TilingKey");
}
}
