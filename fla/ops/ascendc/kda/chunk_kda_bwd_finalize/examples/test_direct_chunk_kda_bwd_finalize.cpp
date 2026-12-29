/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */

#include <cstdio>
#include <cstdlib>

#include "acl/acl.h"
#include "chunk_kda_bwd_finalize_direct.h"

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

    constexpr int64_t B = 1, H = 4, T = 128, BT = 64, NT = (T + BT - 1) / BT;
    fla::direct::ChunkKdaBwdFinalizePlan plan{};
    if (!fla::direct::MakeChunkKdaBwdFinalizePlan(
            B, H, T, NT, 0.0883883476, -5.0, BT,
            /*hasQkL2Norm=*/false, /*outputTokenMajor=*/false,
            /*isVariable=*/false, 0, 0, plan)) {
        std::fprintf(stderr, "MakeChunkKdaBwdFinalizePlan failed\n");
        return 1;
    }

    auto alloc = [](size_t bytes) {
        void *p = nullptr;
        ACL_CHECK(aclrtMalloc(&p, bytes > 0 ? bytes : 64, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemset(p, bytes > 0 ? bytes : 64, 0, bytes > 0 ? bytes : 64));
        return static_cast<uint8_t *>(p);
    };

    uint8_t *q = alloc(B * H * T * 128 * 2);
    uint8_t *k = alloc(B * H * T * 128 * 2);
    uint8_t *v = alloc(B * H * T * 128 * 2);
    uint8_t *gk = alloc(B * H * T * 128 * 4);
    uint8_t *rawG = alloc(B * H * T * 128 * 2);
    uint8_t *beta = alloc(B * H * T * 4);
    uint8_t *aLog = alloc(H * 4);
    uint8_t *dtBias = alloc(H * 128 * 4);
    uint8_t *akk = alloc(B * H * T * BT * 2);
    uint8_t *vNew = alloc(B * H * T * 128 * 2);
    uint8_t *h = alloc(B * NT * H * 128 * 128 * 2);
    uint8_t *dh = alloc(B * NT * H * 128 * 128 * 2);
    uint8_t *dvScan = alloc(B * H * T * 128 * 2);
    uint8_t *dAqk = alloc(B * H * T * BT * 4);
    uint8_t *dqRaw = alloc(B * H * T * 128 * 4);
    uint8_t *dq = alloc(B * H * T * 128 * 2);
    uint8_t *dk = alloc(B * H * T * 128 * 2);
    uint8_t *dv = alloc(B * H * T * 128 * 2);
    uint8_t *dBeta = alloc(B * H * T * 4);
    uint8_t *dG = alloc(B * H * T * 128 * 2);
    uint8_t *dALog = alloc(H * 4);
    uint8_t *dDtBias = alloc(H * 128 * 4);
    uint8_t *ws = alloc(plan.workspaceSize);

    const void *tilingHost = plan.isArch22
        ? static_cast<const void *>(&plan.arch22Tiling)
        : static_cast<const void *>(&plan.tiling);
    const size_t tilingSize = plan.isArch22
        ? sizeof(plan.arch22Tiling) : sizeof(plan.tiling);
    uint8_t *tilingDev = alloc(tilingSize);
    ACL_CHECK(aclrtMemcpyAsync(tilingDev, tilingSize, tilingHost, tilingSize,
                               ACL_MEMCPY_HOST_TO_DEVICE, stream));

    chunk_kda_bwd_finalize_direct<false, float><<<plan.blockDim, nullptr, stream>>>(
        q, k, v, gk, rawG, beta, aLog, dtBias, akk, vNew, h, dh,
        dvScan, dAqk, dqRaw, nullptr, nullptr, nullptr, nullptr,
        dq, dk, dv, dBeta, dG, dALog, dDtBias, ws, tilingDev);
    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::printf("[PASS] chunk_kda_bwd_finalize dense (blocks=%u, ws=%zu)\n",
                plan.blockDim, plan.workspaceSize);

    aclrtFree(q); aclrtFree(k); aclrtFree(v); aclrtFree(gk); aclrtFree(rawG);
    aclrtFree(beta); aclrtFree(aLog); aclrtFree(dtBias); aclrtFree(akk); aclrtFree(vNew);
    aclrtFree(h); aclrtFree(dh); aclrtFree(dvScan); aclrtFree(dAqk); aclrtFree(dqRaw);
    aclrtFree(dq); aclrtFree(dk); aclrtFree(dv); aclrtFree(dBeta); aclrtFree(dG);
    aclrtFree(dALog); aclrtFree(dDtBias); aclrtFree(ws); aclrtFree(tilingDev);
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
