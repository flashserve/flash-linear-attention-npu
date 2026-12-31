/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */

#include <cstdio>
#include <cstdlib>

#include "acl/acl.h"
#include "chunk_fwd_o_direct.h"

#define ACL_CHECK(expr)                                                               \
    do {                                                                              \
        aclError _err = (expr);                                                       \
        if (_err != ACL_SUCCESS) {                                                    \
            std::fprintf(stderr, "ACL error %d at %s:%d\n", _err, __FILE__, __LINE__); \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

static void RunDenseCase(aclrtStream stream)
{
    constexpr int64_t B = 1, HK = 2, HV = 4, T = 128, K = 128, V = 128, BT = 64;
    constexpr int64_t NT = (T + BT - 1) / BT;

    fla::direct::ChunkFwdOPlan plan{};
    // A5/A6 optimized path uses BSND + useExp2=true; A2 uses BNSD + useExp2=false.
    bool useExp2 = true;
    const char *layout = "BSND";
    if (!fla::direct::MakeChunkFwdOPlan(
            B, HK, HV, T, K, V, NT,
            optiling::CHUNK_FWD_O_DTYPE_BF16, optiling::CHUNK_FWD_O_DTYPE_FP32,
            0.0883883476, BT, useExp2, /*stateVFirst=*/false, layout,
            /*isVariable=*/false, 0, 0, plan)) {
        useExp2 = false;
        layout = "BNSD";
        if (!fla::direct::MakeChunkFwdOPlan(
                B, HK, HV, T, K, V, NT,
                optiling::CHUNK_FWD_O_DTYPE_BF16, optiling::CHUNK_FWD_O_DTYPE_FP32,
                0.0883883476, BT, useExp2, /*stateVFirst=*/false, layout,
                /*isVariable=*/false, 0, 0, plan)) {
            std::fprintf(stderr, "MakeChunkFwdOPlan failed\n");
            std::exit(1);
        }
    }

    auto alloc = [](size_t bytes) {
        void *p = nullptr;
        ACL_CHECK(aclrtMalloc(&p, bytes > 0 ? bytes : 64, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemset(p, bytes > 0 ? bytes : 64, 0, bytes > 0 ? bytes : 64));
        return static_cast<uint8_t *>(p);
    };

    uint8_t *q = alloc(B * HK * T * K * 2);
    uint8_t *k = alloc(B * HK * T * K * 2);
    uint8_t *v = alloc(B * HV * T * V * 2);
    uint8_t *h = alloc(B * NT * HV * K * V * 2);
    uint8_t *g = alloc(B * HV * T * 4);
    uint8_t *o = alloc(B * HV * T * V * 2);
    uint8_t *ws = alloc(plan.workspaceSize);
    uint8_t *tilingDev = alloc(sizeof(plan.tiling));
    ACL_CHECK(aclrtMemcpyAsync(tilingDev, sizeof(plan.tiling), &plan.tiling, sizeof(plan.tiling),
                               ACL_MEMCPY_HOST_TO_DEVICE, stream));

    if (plan.outputTokenFirst) {
        chunk_fwd_o_direct<true, true><<<plan.blockDim, nullptr, stream>>>(
            q, k, v, h, g, nullptr, nullptr, o, ws, tilingDev);
    } else {
        chunk_fwd_o_direct<false, false><<<plan.blockDim, nullptr, stream>>>(
            q, k, v, h, g, nullptr, nullptr, o, ws, tilingDev);
    }
    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::printf("[PASS] chunk_fwd_o dense layout=%s (blocks=%u, ws=%zu)\n",
                layout, plan.blockDim, plan.workspaceSize);

    aclrtFree(q); aclrtFree(k); aclrtFree(v); aclrtFree(h);
    aclrtFree(g); aclrtFree(o); aclrtFree(ws); aclrtFree(tilingDev);
}

int main()
{
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));
    RunDenseCase(stream);
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
