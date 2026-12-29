/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */

#include <cstdio>
#include <cstdlib>

#include "acl/acl.h"
#include "chunk_kda_bwd_prepare_direct.h"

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
    fla::direct::ChunkKdaBwdPreparePlan plan{};
    if (!fla::direct::MakeChunkKdaBwdPreparePlan(
            B, H, T, NT, 0.0883883476, BT, /*stateVFirst=*/false, "BNSD",
            /*isVariable=*/false, 0, 0, plan)) {
        std::fprintf(stderr, "MakeChunkKdaBwdPreparePlan failed\n");
        return 1;
    }

    auto alloc = [](size_t bytes) {
        void *p = nullptr;
        ACL_CHECK(aclrtMalloc(&p, bytes > 0 ? bytes : 64, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemset(p, bytes > 0 ? bytes : 64, 0, bytes > 0 ? bytes : 64));
        return static_cast<uint8_t *>(p);
    };

    uint8_t *aqk = alloc(B * H * T * BT * 2);
    uint8_t *vNew = alloc(B * H * T * 128 * 2);
    uint8_t *dO = alloc(B * H * T * 128 * 2);
    uint8_t *h = alloc(B * NT * H * 128 * 128 * 2);
    uint8_t *dAqk = alloc(B * H * T * BT * 4);
    uint8_t *dv = alloc(B * H * T * 128 * 2);
    uint8_t *dqRaw = alloc(B * H * T * 128 * 4);
    uint8_t *ws = alloc(plan.workspaceSize);
    uint8_t *tilingDev = alloc(sizeof(plan.tiling));
    ACL_CHECK(aclrtMemcpyAsync(tilingDev, sizeof(plan.tiling), &plan.tiling, sizeof(plan.tiling),
                               ACL_MEMCPY_HOST_TO_DEVICE, stream));

    chunk_kda_bwd_prepare_direct<KDA::BNSD, false, false><<<plan.blockDim, nullptr, stream>>>(
        aqk, vNew, dO, h, nullptr, nullptr, dAqk, dv, dqRaw, ws, tilingDev);
    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::printf("[PASS] chunk_kda_bwd_prepare dense BNSD (blocks=%u, ws=%zu)\n",
                plan.blockDim, plan.workspaceSize);

    aclrtFree(aqk); aclrtFree(vNew); aclrtFree(dO); aclrtFree(h);
    aclrtFree(dAqk); aclrtFree(dv); aclrtFree(dqRaw); aclrtFree(ws); aclrtFree(tilingDev);
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
