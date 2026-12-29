/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */

#include <cstdio>
#include <cstdlib>

#include "acl/acl.h"
#include "chunk_gated_delta_rule_bwd_dhu_direct.h"

#define ACL_CHECK(expr)                                                               \
    do {                                                                              \
        aclError _err = (expr);                                                       \
        if (_err != ACL_SUCCESS) {                                                    \
            std::fprintf(stderr, "ACL error %d at %s:%d\n", _err, __FILE__, __LINE__); \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

template <int USE_GK>
static void RunCase(aclrtStream stream, const char *label)
{
    constexpr int64_t B = 1, HK = 2, HV = 4, T = 128, K = 128, V = 128, BT = 64;
    constexpr int64_t NT = (T + BT - 1) / BT;

    fla::direct::ChunkGatedDeltaRuleBwdDhuPlan plan{};
    if (!fla::direct::MakeChunkGatedDeltaRuleBwdDhuPlan(
            B, HK, HV, T, K, V,
            fla::direct::DhuDataType::BF16, fla::direct::DhuDataType::FP32,
            USE_GK != 0, /*useExp2=*/USE_GK != 0, /*stateVFirst=*/false,
            GDN::DhuLayout::BNSD, /*hasDh0=*/false, /*scale=*/0.0883883476, BT,
            /*isVariable=*/false, 0, 0, plan)) {
        std::fprintf(stderr, "MakeChunkGatedDeltaRuleBwdDhuPlan failed for %s\n", label);
        std::exit(1);
    }

    auto alloc = [](size_t bytes) {
        void *p = nullptr;
        ACL_CHECK(aclrtMalloc(&p, bytes > 0 ? bytes : 64, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemset(p, bytes > 0 ? bytes : 64, 0, bytes > 0 ? bytes : 64));
        return static_cast<uint8_t *>(p);
    };

    uint8_t *q = alloc(B * HK * T * K * 2);
    uint8_t *k = alloc(B * HK * T * K * 2);
    uint8_t *w = alloc(B * HV * T * K * 2);
    uint8_t *dO = alloc(B * HV * T * V * 2);
    uint8_t *dv = alloc(B * HV * T * V * 2);
    uint8_t *g = USE_GK == 0 ? alloc(B * HV * T * 4) : nullptr;
    uint8_t *gk = USE_GK != 0 ? alloc(B * HV * T * K * 4) : nullptr;
    uint8_t *dh = alloc(B * NT * HV * K * V * 2);
    uint8_t *dv2 = alloc(B * HV * T * V * 2);
    uint8_t *ws = alloc(plan.workspaceSize);
    uint8_t *tilingDev = alloc(sizeof(plan.tiling));
    ACL_CHECK(aclrtMemcpyAsync(tilingDev, sizeof(plan.tiling), &plan.tiling, sizeof(plan.tiling),
                               ACL_MEMCPY_HOST_TO_DEVICE, stream));

    chunk_gated_delta_rule_bwd_dhu_direct<TPL_BF16, TPL_FP32, 128, USE_GK, false><<<plan.blockDim, nullptr, stream>>>(
        q, k, w, dO, dv, g, gk, nullptr, nullptr, nullptr, nullptr, dh, nullptr, dv2, ws, tilingDev);
    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::printf("[PASS] chunk_gated_delta_rule_bwd_dhu %s (blocks=%u, ws=%zu)\n",
                label, plan.blockDim, plan.workspaceSize);

    aclrtFree(q); aclrtFree(k); aclrtFree(w); aclrtFree(dO); aclrtFree(dv);
    if (g) aclrtFree(g);
    if (gk) aclrtFree(gk);
    aclrtFree(dh); aclrtFree(dv2); aclrtFree(ws); aclrtFree(tilingDev);
}

int main()
{
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));
    RunCase<0>(stream, "GDN g-scalar");
    RunCase<1>(stream, "KDA gk-vector");
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
