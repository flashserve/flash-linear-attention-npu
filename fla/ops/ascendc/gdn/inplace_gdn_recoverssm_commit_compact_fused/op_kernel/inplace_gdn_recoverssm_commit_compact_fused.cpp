// SPDX-License-Identifier: BSD-3-Clause
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "inplace_gdn_recoverssm_commit_compact_fused_tiling.h"
#include "arch22/gdn_commit.h"

extern "C" __global__ __aicore__ void inplace_gdn_recoverssm_commit_compact_fused(
    GM_ADDR conv, GM_ADDR state, GM_ADDR correction, GM_ADDR key, GM_ADDR decay,
    GM_ADDR src, GM_ADDR dst, GM_ADDR length, GM_ADDR boundary, GM_ADDR recovery, GM_ADDR boundaryLength,
    GM_ADDR convOut, GM_ADDR stateOut, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef GDN_DIRECT_LAUNCH
    GdnCommitTiling p{};
    auto source = reinterpret_cast<__gm__ uint32_t *>(tiling);
    for (uint32_t i = 0; i < sizeof(p) / sizeof(uint32_t); ++i)
        reinterpret_cast<uint32_t *>(&p)[i] = source[i];
#else
    REGISTER_TILING_DEFAULT(GdnCommitTiling);
    GET_TILING_DATA(p, tiling);
#endif
    GdnCommit::Run(p, conv, state, correction, key, decay, src, dst, length, boundary, recovery, boundaryLength);
}
