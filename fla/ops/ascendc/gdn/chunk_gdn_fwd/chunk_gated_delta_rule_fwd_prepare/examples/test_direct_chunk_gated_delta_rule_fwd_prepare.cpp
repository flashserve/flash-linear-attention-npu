/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */

#include <cstdio>
#include <cstdlib>

#include "acl/acl.h"
#include "chunk_gated_delta_rule_fwd_prepare_direct.h"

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

    constexpr int64_t B = 1, HK = 2, HV = 4, T = 128, K = 128, V = 128, BT = 64;
    fla::direct::ChunkGatedDeltaRuleFwdPreparePlan plan{};
    if (!fla::direct::MakeChunkGatedDeltaRuleFwdPreparePlan(
            B, HK, HV, T, K, V, BT, /*isVariable=*/false, B, 0,
            /*useQkL2Norm=*/false, /*useGate=*/false, /*hasDtBias=*/false,
            /*useBetaSigmoid=*/false, /*allowNegEigval=*/false, /*useExp2=*/false,
            /*outputA=*/true,
            optiling::kPrepareStorageDtypeBf16,
            optiling::kPrepareStorageDtypeFp32,
            optiling::kPrepareStorageDtypeFp32,
            plan)) {
        std::fprintf(stderr, "MakeChunkGatedDeltaRuleFwdPreparePlan failed\n");
        return 1;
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
    uint8_t *g = alloc(B * HV * T * 4);
    uint8_t *beta = alloc(B * HV * T * 4);
    uint8_t *gOut = alloc(B * HV * T * 4);
    uint8_t *wOut = alloc(B * HV * T * K * 2);
    uint8_t *uOut = alloc(B * HV * T * V * 2);
    uint8_t *aOut = alloc(B * HV * T * BT * 2);
    uint8_t *ws = alloc(plan.workspaceSize);

    const void *tilingHost = plan.isArch22
        ? static_cast<const void *>(&plan.arch22Tiling)
        : static_cast<const void *>(&plan.tiling);
    const size_t tilingSize = plan.isArch22
        ? sizeof(plan.arch22Tiling) : sizeof(plan.tiling);
    uint8_t *tilingDev = alloc(tilingSize);
    ACL_CHECK(aclrtMemcpyAsync(tilingDev, tilingSize, tilingHost, tilingSize,
                               ACL_MEMCPY_HOST_TO_DEVICE, stream));

    chunk_gated_delta_rule_fwd_prepare_direct<float, float><<<plan.blockDim, nullptr, stream>>>(
        q, k, v, g, beta, nullptr, nullptr, nullptr, nullptr,
        gOut, wOut, uOut, aOut, nullptr, nullptr, nullptr, nullptr, nullptr, ws, tilingDev);
    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::printf("[PASS] chunk_gated_delta_rule_fwd_prepare dense (blocks=%u, ws=%zu)\n",
                plan.blockDim, plan.workspaceSize);

    aclrtFree(q); aclrtFree(k); aclrtFree(v); aclrtFree(g); aclrtFree(beta);
    aclrtFree(gOut); aclrtFree(wOut); aclrtFree(uOut); aclrtFree(aOut);
    aclrtFree(ws); aclrtFree(tilingDev);
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
