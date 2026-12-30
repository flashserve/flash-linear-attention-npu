/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */

#include <cstdio>
#include <cstdlib>

#include "acl/acl.h"
#include "chunk_gated_delta_rule_fwd_chunk32_direct.h"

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

    constexpr int64_t B = 1, HK = 2, HV = 4, T = 128, K = 128, V = 128;
    fla::direct::ChunkGatedDeltaRuleFwdChunk32Plan plan{};
    if (!fla::direct::MakeChunkGatedDeltaRuleFwdChunk32Plan(
            B, HK, HV, T, 0.0883883476f,
            /*hasInitial=*/false, /*initialFp32=*/false, /*finalFp32=*/true,
            /*stateVFirst=*/false, /*allowNegEigval=*/false,
            /*exportL2=*/false, /*exportGCumsum=*/false, /*exportH=*/false, /*exportBetaEff=*/false,
            /*isVarlen=*/false, 0, plan)) {
        std::fprintf(stderr, "MakeChunkGatedDeltaRuleFwdChunk32Plan failed (requires Ascend950/arch35)\n");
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
    uint8_t *beta = alloc(B * HV * T * 2);
    uint8_t *o = alloc(B * HV * T * V * 2);
    uint8_t *finalState = alloc(B * HV * K * V * 4);
    uint8_t *ws = alloc(plan.workspaceSize);
    uint8_t *tilingDev = alloc(sizeof(plan.tiling));
    ACL_CHECK(aclrtMemcpyAsync(tilingDev, sizeof(plan.tiling), &plan.tiling, sizeof(plan.tiling),
                               ACL_MEMCPY_HOST_TO_DEVICE, stream));

    chunk_gated_delta_rule_fwd_chunk32_direct<true><<<plan.blockDim, nullptr, stream>>>(
        q, k, v, g, beta, nullptr, nullptr, o, finalState,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ws, tilingDev);
    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::printf("[PASS] chunk_gated_delta_rule_fwd_chunk32 A5 (blocks=%u, ws=%zu)\n",
                plan.blockDim, plan.workspaceSize);

    aclrtFree(q); aclrtFree(k); aclrtFree(v); aclrtFree(g); aclrtFree(beta);
    aclrtFree(o); aclrtFree(finalState); aclrtFree(ws); aclrtFree(tilingDev);
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
