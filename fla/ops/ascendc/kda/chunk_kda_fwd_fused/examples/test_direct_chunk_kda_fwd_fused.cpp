/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */

#include <cstdio>
#include <cstdlib>

#include "acl/acl.h"
#include "chunk_kda_fwd_fused_direct.h"

#define ACL_CHECK(expr)                                                               \
    do {                                                                              \
        aclError _err = (expr);                                                       \
        if (_err != ACL_SUCCESS) {                                                    \
            std::fprintf(stderr, "ACL error %d at %s:%d\n", _err, __FILE__, __LINE__); \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

int main()
{
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    constexpr uint64_t B = 1, H = 4, T = 128, D = 128;
    fla::direct::ChunkKdaFwdFusedPlan plan{};
    if (!fla::direct::MakeChunkKdaFwdFusedPlan(
            B * H, B * H, H, T, 0.0883883476f, -5.0f,
            /*hasInitialState=*/false, /*outputFinalState=*/true,
            /*isVarlen=*/false, 0, /*headMajorVarlen=*/false, /*outTokenMajor=*/false,
            /*gIsFp32=*/false, /*betaIsFp32=*/true, plan)) {
        std::fprintf(stderr, "MakeChunkKdaFwdFusedPlan failed (requires Ascend950/arch35)\n");
        return 1;
    }

    auto alloc = [](size_t bytes) {
        void *p = nullptr;
        ACL_CHECK(aclrtMalloc(&p, bytes > 0 ? bytes : 64, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemset(p, bytes > 0 ? bytes : 64, 0, bytes > 0 ? bytes : 64));
        return static_cast<uint8_t *>(p);
    };

    uint8_t *q = alloc(B * H * T * D * 2);
    uint8_t *k = alloc(B * H * T * D * 2);
    uint8_t *v = alloc(B * H * T * D * 2);
    uint8_t *g = alloc(B * H * T * D * 2);
    uint8_t *beta = alloc(B * H * T * 4);
    uint8_t *aLog = alloc(H * 4);
    uint8_t *dtBias = alloc(H * D * 4);
    uint8_t *attnOut = alloc(B * H * T * D * 2);
    uint8_t *finalState = alloc(B * H * D * D * 4);
    uint8_t *ws = alloc(16 * 1024 * 1024);
    uint8_t *tilingDev = alloc(sizeof(plan.tiling));
    ACL_CHECK(aclrtMemcpyAsync(tilingDev, sizeof(plan.tiling), &plan.tiling, sizeof(plan.tiling),
                               ACL_MEMCPY_HOST_TO_DEVICE, stream));

    chunk_kda_fwd_fused_direct<<<plan.blockDim, nullptr, stream>>>(
        q, k, v, g, beta, aLog, dtBias, nullptr, nullptr, attnOut, finalState, ws, tilingDev);
    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::printf("[PASS] chunk_kda_fwd_fused A5 chunk32 (blocks=%u)\n", plan.blockDim);

    aclrtFree(q); aclrtFree(k); aclrtFree(v); aclrtFree(g); aclrtFree(beta);
    aclrtFree(aLog); aclrtFree(dtBias); aclrtFree(attnOut); aclrtFree(finalState);
    aclrtFree(ws); aclrtFree(tilingDev);
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
