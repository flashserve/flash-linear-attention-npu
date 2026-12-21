// SPDX-License-Identifier: BSD-3-Clause
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "chunk_gdn2_fwd_tiling_data.h"
#if defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__)
#include "arch35/chunk_gdn2_fwd_fused.h"
#elif defined(__DAV_C220_VEC__) || defined(__DAV_C220_CUBE__)
#include "arch22/chunk_gdn2_fwd_fused.h"
#endif
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
#include "chunk_gdn2_fwd_stream.h"
#endif
extern "C" __global__ __aicore__ void chunk_gdn2_fwd(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR b, GM_ADDR w,
                                                     GM_ADDR initial, GM_ADDR alpha, GM_ADDR bias, GM_ADDR cu,
                                                     GM_ADDR out, GM_ADDR ht, GM_ADDR hs, GM_ADDR trainingCache,
                                                     GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(1, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(3, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(4, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(5, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(6, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(7, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(8, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(9, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(10, KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(ChunkGdn2FwdTilingData, td, tiling);
    using namespace Gdn2Forward;
    if (!(td.flags & FinalState))
        ht = nullptr;
    if (!(td.flags & ChunkStates))
        hs = nullptr;
    if (td.flags & TrainingCache)
        hs = trainingCache;
    if (!(td.flags & Packed))
        cu = nullptr;
#if defined(__DAV_C220_VEC__) || defined(__DAV_C220_CUBE__)
        // Select the static K, per-lane columns and physical V width.
        // The host only selects these keys on A3.
#define GDN2_PANEL(KEY, K, L, WIDTH)                                                                                   \
    if (TILING_KEY_IS(KEY)) {                                                                                          \
        PanelKernel<K, L, WIDTH>::Run(q, k, v, g, b, w, alpha, bias, cu, out, ht, hs, initial,                         \
                                      AscendC::GetUserWorkspace(workspace), td.sequences, td.length, td.heads,         \
                                      td.groups, td.scale, td.lower, td.flags, td.chunk);                              \
        return;                                                                                                        \
    }
    GDN2_PANEL(2, 128, 64, 128)
    GDN2_PANEL(3, 64, 32, 64)
    GDN2_PANEL(4, 64, 64, 128)
    GDN2_PANEL(5, 128, 32, 64)
    GDN2_PANEL(6, 32, 16, 32)
    GDN2_PANEL(7, 48, 16, 32)
    GDN2_PANEL(8, 64, 16, 32)
    GDN2_PANEL(9, 32, 16, 48)
    GDN2_PANEL(10, 128, 64, 256)
#undef GDN2_PANEL
#elif defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__)
    if (TILING_KEY_IS(2)) {
        Gdn2Panel(q, k, v, g, b, w, alpha, bias, cu, out, ht, hs, td.sequences, td.length, td.heads, td.groups,
                  td.scale, td.lower);
        return;
    }
#endif
#if defined(__DAV_C220_VEC__) || defined(__DAV_C310_VEC__)
    if (TILING_KEY_IS(1)) {
        AscendC::TPipe pipe;
        Gdn2Forward::Stream<DTYPE_Q, DTYPE_G>(td, q, k, v, g, b, w, initial, alpha, bias, cu, out, ht, hs);
    }
#endif
}
