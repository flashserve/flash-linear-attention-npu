/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 *
 * Pure C++ / ACL <<<>>> direct-launch example for fused GDN forward:
 * - Ascend950 (arch35, default): single fused chunk32 kernel (`chunk_gated_delta_rule_fwd_chunk32_direct.h`)
 * - Ascend910B/910_93 (arch22, -DFLA_TARGET_ARCH22): 3-stage pipeline via -DFLA_STAGE=1,2,3 + driver:
 *     chunk_gated_delta_rule_fwd_prepare_direct -> chunk_fwd_h_direct -> chunk_fwd_o_direct
 */

#include <cstddef>
#include <cstdint>
#include "acl/acl.h"

#if defined(FLA_TARGET_ARCH22)

struct GdnFwdStagePlan {
    uint32_t blockDim;
    size_t workspaceSize;
    size_t tilingSize;
    uint8_t tilingBuf[512];
};

bool PlanGdnFwdPrep(int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t BT, GdnFwdStagePlan &out);
void LaunchGdnFwdPrep(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *g, uint8_t *beta,
    uint8_t *gOut, uint8_t *w, uint8_t *u, uint8_t *aOut, uint8_t *ws, uint8_t *tiling);

bool PlanGdnFwdH(int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t BT, GdnFwdStagePlan &out);
void LaunchGdnFwdH(uint32_t blocks, aclrtStream stream,
    uint8_t *k, uint8_t *w, uint8_t *u, uint8_t *g, uint8_t *h, uint8_t *vNew, uint8_t *ht, uint8_t *ws, uint8_t *tiling);

bool PlanGdnFwdO(int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t BT, double scale, GdnFwdStagePlan &out);
void LaunchGdnFwdO(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *vNew, uint8_t *h, uint8_t *g, uint8_t *o, uint8_t *ws, uint8_t *tiling);

#if defined(FLA_STAGE) && (FLA_STAGE == 1)
#include <cstring>
#include "gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/chunk_gated_delta_rule_fwd_prepare_direct.h"

bool PlanGdnFwdPrep(int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t BT, GdnFwdStagePlan &out)
{
    fla::direct::ChunkGatedDeltaRuleFwdPreparePlan p{};
    if (!fla::direct::MakeChunkGatedDeltaRuleFwdPreparePlan(
            B, HK, HV, T, K, V, BT, false, B, 0,
            false, false, false, false, false, false, true,
            optiling::kPrepareStorageDtypeBf16, optiling::kPrepareStorageDtypeFp32,
            optiling::kPrepareStorageDtypeFp32, p)) return false;
    out.blockDim = p.blockDim; out.workspaceSize = p.workspaceSize;
    out.tilingSize = sizeof(p.arch22Tiling);
    std::memcpy(out.tilingBuf, &p.arch22Tiling, sizeof(p.arch22Tiling));
    return true;
}

void LaunchGdnFwdPrep(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *g, uint8_t *beta,
    uint8_t *gOut, uint8_t *w, uint8_t *u, uint8_t *aOut, uint8_t *ws, uint8_t *tiling)
{
    chunk_gated_delta_rule_fwd_prepare_direct<float, float><<<blocks, nullptr, stream>>>(
        q, k, v, g, beta, nullptr, nullptr, nullptr, nullptr,
        gOut, w, u, aOut, nullptr, nullptr, nullptr, nullptr, nullptr, ws, tiling);
}

#elif defined(FLA_STAGE) && (FLA_STAGE == 2)
#include <cstring>
#include "gdn/chunk_gdn_fwd/chunk_fwd_h/chunk_fwd_h_direct.h"

bool PlanGdnFwdH(int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t BT, GdnFwdStagePlan &out)
{
    optiling::ChunkFwdHTilingContext ctx{};
    ctx.shapeBatchDim = B; ctx.seqlen = T; ctx.kNumHead = HK; ctx.vNumHead = HV;
    ctx.kHeadDim = K; ctx.vHeadDim = V; ctx.chunkSize = BT;
    ctx.layout = GDN::FwdHLayout::BNSD; ctx.storeFinalState = true;
    optiling::ChunkFwdHPlan p{};
    if (!fla_direct::MakeChunkFwdHPlan(ctx, /*useG=*/true, /*stateFp32=*/true, p)) return false;
    out.blockDim = p.blockDim; out.workspaceSize = p.workspaceSize; out.tilingSize = sizeof(p.tiling);
    std::memcpy(out.tilingBuf, &p.tiling, sizeof(p.tiling));
    return true;
}

void LaunchGdnFwdH(uint32_t blocks, aclrtStream stream,
    uint8_t *k, uint8_t *w, uint8_t *u, uint8_t *g, uint8_t *h, uint8_t *vNew, uint8_t *ht, uint8_t *ws, uint8_t *tiling)
{
    chunk_fwd_h_direct<fla_direct::kChunkFwdHTplFp32, 128, false, false, true, false, true>
        <<<blocks, nullptr, stream>>>(
            k, w, u, g, nullptr, nullptr, nullptr, nullptr, h, vNew, ht, ws, tiling);
}

#elif defined(FLA_STAGE) && (FLA_STAGE == 3)
#include <cstring>
#include "gdn/chunk_gdn_fwd/chunk_fwd_o/chunk_fwd_o_direct.h"

bool PlanGdnFwdO(int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t BT, double scale, GdnFwdStagePlan &out)
{
    fla::direct::ChunkFwdOPlan p{};
    const int64_t NT = (T + BT - 1) / BT;
    if (!fla::direct::MakeChunkFwdOPlan(
            B, HK, HV, T, K, V, NT, optiling::CHUNK_FWD_O_DTYPE_BF16, optiling::CHUNK_FWD_O_DTYPE_FP32,
            scale, BT, false, false, "BNSD", false, 0, 0, p)) return false;
    out.blockDim = p.blockDim; out.workspaceSize = p.workspaceSize; out.tilingSize = sizeof(p.tiling);
    std::memcpy(out.tilingBuf, &p.tiling, sizeof(p.tiling));
    return true;
}

void LaunchGdnFwdO(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *vNew, uint8_t *h, uint8_t *g, uint8_t *o, uint8_t *ws, uint8_t *tiling)
{
    chunk_fwd_o_direct<false, false><<<blocks, nullptr, stream>>>(
        q, k, vNew, h, g, nullptr, nullptr, o, ws, tiling);
}

#else
#include <algorithm>
#include <cstdio>
#include <cstdlib>

#define ACL_CHECK(expr)                                                               \
    do {                                                                              \
        aclError _err = (expr);                                                       \
        if (_err != ACL_SUCCESS) {                                                    \
            std::fprintf(stderr, "ACL error %d at %s:%d\n", _err, __FILE__, __LINE__); \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

static uint8_t *AllocZero(size_t bytes)
{
    void *p = nullptr;
    size_t sz = bytes > 0 ? bytes : 64;
    ACL_CHECK(aclrtMalloc(&p, sz, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemset(p, sz, 0, sz));
    return static_cast<uint8_t *>(p);
}

int main()
{
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    constexpr int64_t B = 1, HK = 2, HV = 4, T = 128, K = 128, V = 128, BT = 64, NT = T / BT;
    GdnFwdStagePlan p1{}, p2{}, p3{};
    if (!PlanGdnFwdPrep(B, HK, HV, T, K, V, BT, p1) ||
        !PlanGdnFwdH(B, HK, HV, T, K, V, BT, p2) ||
        !PlanGdnFwdO(B, HK, HV, T, K, V, BT, 0.0883883476, p3)) {
        std::fprintf(stderr, "GDN fwd arch22 3-stage plan build failed\n");
        return 1;
    }

    uint8_t *q = AllocZero(B * HK * T * K * 2), *k = AllocZero(B * HK * T * K * 2);
    uint8_t *v = AllocZero(B * HV * T * V * 2), *g = AllocZero(B * HV * T * 4);
    uint8_t *beta = AllocZero(B * HV * T * 4), *gOut = AllocZero(B * HV * T * 4);
    uint8_t *w = AllocZero(B * HV * T * K * 2), *u = AllocZero(B * HV * T * V * 2);
    uint8_t *aOut = AllocZero(B * HV * T * BT * 2), *h = AllocZero(B * NT * HV * K * V * 2);
    uint8_t *vNew = AllocZero(B * HV * T * V * 2), *ht = AllocZero(B * HV * K * V * 4);
    uint8_t *o = AllocZero(B * HV * T * V * 2);
    size_t maxWs = std::max({p1.workspaceSize, p2.workspaceSize, p3.workspaceSize});
    uint8_t *ws = AllocZero(maxWs);
    uint8_t *t1 = AllocZero(p1.tilingSize), *t2 = AllocZero(p2.tilingSize), *t3 = AllocZero(p3.tilingSize);
    ACL_CHECK(aclrtMemcpyAsync(t1, p1.tilingSize, p1.tilingBuf, p1.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    ACL_CHECK(aclrtMemcpyAsync(t2, p2.tilingSize, p2.tilingBuf, p2.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    ACL_CHECK(aclrtMemcpyAsync(t3, p3.tilingSize, p3.tilingBuf, p3.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));

    LaunchGdnFwdPrep(p1.blockDim, stream, q, k, v, g, beta, gOut, w, u, aOut, ws, t1);
    LaunchGdnFwdH(p2.blockDim, stream, k, w, u, gOut, h, vNew, ht, ws, t2);
    LaunchGdnFwdO(p3.blockDim, stream, q, k, vNew, h, gOut, o, ws, t3);
    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::printf("[PASS] fused chunk_gated_delta_rule_fwd arch22 3-stage (blocks=%u/%u/%u)\n", p1.blockDim, p2.blockDim, p3.blockDim);

    for (uint8_t *p : {q, k, v, g, beta, gOut, w, u, aOut, h, vNew, ht, o, ws, t1, t2, t3}) aclrtFree(p);
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
#endif

#else // arch35 single fused chunk32 kernel
#include <cstdio>
#include <cstdlib>
#include "gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/chunk_gated_delta_rule_fwd_chunk32_direct.h"

#define ACL_CHECK(expr)                                                               \
    do {                                                                              \
        aclError _err = (expr);                                                       \
        if (_err != ACL_SUCCESS) {                                                    \
            std::fprintf(stderr, "ACL error %d at %s:%d\n", _err, __FILE__, __LINE__); \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

static uint8_t *AllocZero(size_t bytes)
{
    void *p = nullptr;
    size_t sz = bytes > 0 ? bytes : 64;
    ACL_CHECK(aclrtMalloc(&p, sz, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemset(p, sz, 0, sz));
    return static_cast<uint8_t *>(p);
}

int main()
{
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    constexpr int64_t B = 1, HK = 2, HV = 4, T = 128, K = 128, V = 128;
    fla::direct::ChunkGatedDeltaRuleFwdChunk32Plan plan{};
    if (!fla::direct::MakeChunkGatedDeltaRuleFwdChunk32Plan(
            B, HK, HV, T, 0.0883883476f, false, false, true, false, false,
            false, false, false, false, false, 0, plan)) {
        std::fprintf(stderr, "MakeChunkGatedDeltaRuleFwdChunk32Plan failed (requires Ascend950/arch35)\n");
        return 1;
    }

    uint8_t *q = AllocZero(B * HK * T * K * 2), *k = AllocZero(B * HK * T * K * 2);
    uint8_t *v = AllocZero(B * HV * T * V * 2), *g = AllocZero(B * HV * T * 4);
    uint8_t *beta = AllocZero(B * HV * T * 2), *o = AllocZero(B * HV * T * V * 2);
    uint8_t *ht = AllocZero(B * HV * K * V * 4), *ws = AllocZero(plan.workspaceSize);
    uint8_t *tDev = AllocZero(sizeof(plan.tiling));
    ACL_CHECK(aclrtMemcpyAsync(tDev, sizeof(plan.tiling), &plan.tiling, sizeof(plan.tiling), ACL_MEMCPY_HOST_TO_DEVICE, stream));

    chunk_gated_delta_rule_fwd_chunk32_direct<true><<<plan.blockDim, nullptr, stream>>>(
        q, k, v, g, beta, nullptr, nullptr, o, ht,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ws, tDev);
    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::printf("[PASS] fused chunk_gated_delta_rule_fwd arch35 chunk32 (blocks=%u)\n", plan.blockDim);

    for (uint8_t *p : {q, k, v, g, beta, o, ht, ws, tDev}) aclrtFree(p);
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
#endif
