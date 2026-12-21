// SPDX-License-Identifier: BSD-3-Clause
#include "acl/acl.h"
#include "op_kernel/chunk_gdn2_fwd_fast.h"
using namespace Gdn2Forward;
extern "C" __global__ __aicore__ void gdn2_c64_bounded(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR b, GM_ADDR w, GM_ADDR al, GM_ADDR bias,
    GM_ADDR cu, GM_ADDR out, GM_ADDR ht, GM_ADDR hs, GM_ADDR trace, uint32_t seq, uint32_t len, uint32_t heads,
    uint32_t groups, float scale, float bound)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__)
    V::GlobalTensor<int64_t> ranges;
    if (cu) ranges.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(cu));
#if defined(__DAV_C310_VEC__)
    TilingData td{};
    td.heads = heads;
    td.scale = scale;
    td.lowerBound = bound;
    FastVector op(td);
    op.Bind(q, k, v, g, b, w, al, bias);
    op.out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));
    if (ht) op.ht.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ht));
    if (hs) op.hs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hs));
    uint32_t id = V::GetBlockIdx() / V::GetSubBlockNum();
#else
    FastCube op(128);
    uint32_t id = V::GetBlockIdx();
#endif
#if defined(GDN2_TRACE)
    op.trace = trace;
#endif
    const bool pairPacked = cu && heads % 2 == 0 && seq * heads >= groups * 2;
    const uint32_t tasks = pairPacked ? seq * heads / 2 : seq * heads;
    for (uint32_t task = id; task < tasks; task += groups) {
        const bool paired = pairPacked || (!cu && task + groups < tasks);
        const uint32_t sh = pairPacked ? 2 * task : task;
        uint32_t i = sh / heads;
        uint64_t start = cu ? ranges.GetValue(i) : uint64_t{i} * len;
        uint64_t end = cu ? ranges.GetValue(i + 1) : start + len;
        if (start == end) continue;
#if defined(__DAV_C310_VEC__)
        uint64_t base = uint64_t{i} * ((len + 63) / 64);
        if (cu && hs) {
            base = 0;
            for (uint32_t j = 0; j < i; ++j) base += (ranges.GetValue(j+1)-ranges.GetValue(j)+63)/64;
        }
        if (paired) {
            op.Pair(sh, cu ? 1 : groups, end-start, start, base, cu != nullptr, ht != nullptr, hs != nullptr);
            if (!cu) task += groups;
            continue;
        }
        op.Run(sh, start, end, base, ht != nullptr, hs != nullptr);
#else
        for (uint64_t t = start; t < end; t += 16) {
            op.Submit(0);
            op.Submit(1);
            if (paired) { op.Submit(0); op.Submit(1); }
        }
        if (paired && !cu) task += groups;
#endif
    }
#if defined(__DAV_C310_CUBE__)
    op.Drain();
#endif
#endif
}
extern "C" void launch(void* stream, uint8_t** a, uint32_t n, uint32_t s, uint32_t h, float scale, float lower)
{
    uint32_t groups = n*h < 28 ? n*h : 28;
    gdn2_c64_bounded<<<groups, nullptr, stream>>>(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],
                                                 a[10],a[11],a[12],n,s,h,groups,scale,lower);
}
