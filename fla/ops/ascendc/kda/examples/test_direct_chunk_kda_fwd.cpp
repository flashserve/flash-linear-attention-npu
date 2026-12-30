/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 *
 * Pure C++ / ACL <<<>>> direct-launch example for fused KDA forward:
 * - Ascend950 (arch35, default): single fused chunk32 kernel (`chunk_kda_fwd_fused_direct.h`)
 * - Ascend910B/910_93 (arch22, -DFLA_TARGET_ARCH22): 3-stage pipeline via -DFLA_STAGE=1,2,3 + driver:
 *     chunk_kda_fwd_prepare_direct -> chunk_fwd_h_direct -> chunk_kda_fwd_finalize_direct
 */

#include <cstddef>
#include <cstdint>
#include "acl/acl.h"

#if defined(FLA_TARGET_ARCH22)

struct KdaFwdStagePlan {
    uint32_t blockDim;
    size_t workspaceSize;
    size_t tilingSize;
    uint8_t tilingBuf[512];
};

bool PlanKdaFwdPrep(uint32_t B, uint32_t H, uint32_t T, uint32_t BT, float scale, KdaFwdStagePlan &out);
void LaunchKdaFwdPrep(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *g, uint8_t *beta,
    uint8_t *gk, uint8_t *aqk, uint8_t *akk, uint8_t *w, uint8_t *u, uint8_t *qg, uint8_t *kg, uint8_t *qgS,
    uint8_t *ws, uint8_t *tiling);

bool PlanKdaFwdH(int64_t B, int64_t H, int64_t T, int64_t K, int64_t V, int64_t BT, KdaFwdStagePlan &out);
void LaunchKdaFwdH(uint32_t blocks, aclrtStream stream,
    uint8_t *k, uint8_t *w, uint8_t *u, uint8_t *gk, uint8_t *h, uint8_t *vNew, uint8_t *ht, uint8_t *ws, uint8_t *tiling);

bool PlanKdaFwdFin(uint32_t B, uint32_t H, uint32_t T, uint32_t BT, KdaFwdStagePlan &out);
void LaunchKdaFwdFin(uint32_t blocks, aclrtStream stream,
    uint8_t *qgS, uint8_t *aqk, uint8_t *vNew, uint8_t *h, uint8_t *out, uint8_t *ws, uint8_t *tiling);

#if defined(FLA_STAGE) && (FLA_STAGE == 1)
#include <cstring>
#include "kda/chunk_kda_fwd_prepare/chunk_kda_fwd_prepare_direct.h"

bool PlanKdaFwdPrep(uint32_t B, uint32_t H, uint32_t T, uint32_t BT, float scale, KdaFwdStagePlan &out)
{
    optiling::ChunkKdaFwdPreparePlanInput in{};
    in.batch = B; in.seqNum = B; in.seqLen = T; in.qkHeadNum = H; in.valueHeadNum = H;
    in.totalChunks = (T + BT - 1) / BT; in.scale = scale;
    in.normMode = 0U; in.betaMode = 0U; in.gateMode = 0U; in.outputMode = 3U; in.useExp2 = true;
    optiling::ChunkKdaFwdPreparePlan p{};
    if (!fla_direct::MakeChunkKdaFwdPreparePlan(in, p)) return false;
    out.blockDim = p.blockDim; out.workspaceSize = p.workspaceBytes; out.tilingSize = sizeof(p.tiling);
    std::memcpy(out.tilingBuf, &p.tiling, sizeof(p.tiling));
    return true;
}

void LaunchKdaFwdPrep(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *g, uint8_t *beta,
    uint8_t *gk, uint8_t *aqk, uint8_t *akk, uint8_t *w, uint8_t *u, uint8_t *qg, uint8_t *kg, uint8_t *qgS,
    uint8_t *ws, uint8_t *tiling)
{
    chunk_kda_fwd_prepare_direct<fla_direct::kKdaPrepTplFp32, fla_direct::kKdaPrepTplFp32, 0U, 0U, 0U, true, false, 3U>
        <<<blocks, nullptr, stream>>>(
            q, k, v, g, beta, nullptr, nullptr, nullptr, nullptr,
            gk, aqk, akk, w, u, qg, kg, qgS, nullptr, nullptr, nullptr, nullptr, nullptr, ws, tiling);
}

#elif defined(FLA_STAGE) && (FLA_STAGE == 2)
#include <cstring>
#include "gdn/chunk_gdn_fwd/chunk_fwd_h/chunk_fwd_h_direct.h"

bool PlanKdaFwdH(int64_t B, int64_t H, int64_t T, int64_t K, int64_t V, int64_t BT, KdaFwdStagePlan &out)
{
    optiling::ChunkFwdHTilingContext ctx{};
    ctx.shapeBatchDim = B; ctx.seqlen = T; ctx.kNumHead = H; ctx.vNumHead = H;
    ctx.kHeadDim = K; ctx.vHeadDim = V; ctx.chunkSize = BT;
    ctx.layout = GDN::FwdHLayout::BNSD; ctx.storeFinalState = true;
    optiling::ChunkFwdHPlan p{};
    if (!fla_direct::MakeChunkFwdHPlan(ctx, /*useG=*/false, /*stateFp32=*/true, p)) return false;
    out.blockDim = p.blockDim; out.workspaceSize = p.workspaceSize; out.tilingSize = sizeof(p.tiling);
    std::memcpy(out.tilingBuf, &p.tiling, sizeof(p.tiling));
    return true;
}

void LaunchKdaFwdH(uint32_t blocks, aclrtStream stream,
    uint8_t *k, uint8_t *w, uint8_t *u, uint8_t *gk, uint8_t *h, uint8_t *vNew, uint8_t *ht, uint8_t *ws, uint8_t *tiling)
{
    chunk_fwd_h_direct<fla_direct::kChunkFwdHTplFp32, 128, true, true, true, false, true>
        <<<blocks, nullptr, stream>>>(
            k, w, u, nullptr, gk, nullptr, nullptr, nullptr, h, vNew, ht, ws, tiling);
}

#elif defined(FLA_STAGE) && (FLA_STAGE == 3)
#include <cstring>
#include "kda/chunk_kda_fwd_finalize/chunk_kda_fwd_finalize_direct.h"

bool PlanKdaFwdFin(uint32_t B, uint32_t H, uint32_t T, uint32_t BT, KdaFwdStagePlan &out)
{
    optiling::ChunkKdaFwdFinalizePlanInput in{};
    in.batch = B; in.seqNum = B; in.seqLen = T; in.valueHeadNum = H; in.totalChunks = (T + BT - 1) / BT;
    optiling::ChunkKdaFwdFinalizePlan p{};
    if (!fla_direct::MakeChunkKdaFwdFinalizePlan(in, p)) return false;
    out.blockDim = p.blockDim; out.workspaceSize = p.workspaceBytes; out.tilingSize = sizeof(p.tiling);
    std::memcpy(out.tilingBuf, &p.tiling, sizeof(p.tiling));
    return true;
}

void LaunchKdaFwdFin(uint32_t blocks, aclrtStream stream,
    uint8_t *qgS, uint8_t *aqk, uint8_t *vNew, uint8_t *h, uint8_t *out, uint8_t *ws, uint8_t *tiling)
{
    chunk_kda_fwd_finalize_direct<false><<<blocks, nullptr, stream>>>(
        qgS, aqk, vNew, h, nullptr, nullptr, out, ws, tiling);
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

    constexpr uint32_t B = 1, H = 4, T = 128, D = 128, BT = 64, NT = T / BT;
    KdaFwdStagePlan p1{}, p2{}, p3{};
    if (!PlanKdaFwdPrep(B, H, T, BT, 0.0883883476f, p1) ||
        !PlanKdaFwdH(B, H, T, D, D, BT, p2) ||
        !PlanKdaFwdFin(B, H, T, BT, p3)) {
        std::fprintf(stderr, "KDA fwd arch22 3-stage plan build failed\n");
        return 1;
    }

    uint8_t *q = AllocZero(B * H * T * D * 2), *k = AllocZero(B * H * T * D * 2);
    uint8_t *v = AllocZero(B * H * T * D * 2), *g = AllocZero(B * H * T * D * 4);
    uint8_t *beta = AllocZero(B * H * T * 4), *gk = AllocZero(B * H * T * D * 4);
    uint8_t *aqk = AllocZero(B * H * T * BT * 2), *akk = AllocZero(B * H * T * BT * 2);
    uint8_t *w = AllocZero(B * H * T * D * 2), *u = AllocZero(B * H * T * D * 2);
    uint8_t *qg = AllocZero(B * H * T * D * 2), *kg = AllocZero(B * H * T * D * 2);
    uint8_t *qgS = AllocZero(B * H * T * D * 2), *h = AllocZero(B * NT * H * D * D * 2);
    uint8_t *vNew = AllocZero(B * H * T * D * 2), *ht = AllocZero(B * H * D * D * 4);
    uint8_t *o = AllocZero(B * T * H * D * 2);
    size_t maxWs = std::max({p1.workspaceSize, p2.workspaceSize, p3.workspaceSize});
    uint8_t *ws = AllocZero(maxWs);
    uint8_t *t1 = AllocZero(p1.tilingSize), *t2 = AllocZero(p2.tilingSize), *t3 = AllocZero(p3.tilingSize);
    ACL_CHECK(aclrtMemcpyAsync(t1, p1.tilingSize, p1.tilingBuf, p1.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    ACL_CHECK(aclrtMemcpyAsync(t2, p2.tilingSize, p2.tilingBuf, p2.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    ACL_CHECK(aclrtMemcpyAsync(t3, p3.tilingSize, p3.tilingBuf, p3.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));

    LaunchKdaFwdPrep(p1.blockDim, stream, q, k, v, g, beta, gk, aqk, akk, w, u, qg, kg, qgS, ws, t1);
    LaunchKdaFwdH(p2.blockDim, stream, k, w, u, gk, h, vNew, ht, ws, t2);
    LaunchKdaFwdFin(p3.blockDim, stream, qgS, aqk, vNew, h, o, ws, t3);
    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::printf("[PASS] fused chunk_kda_fwd arch22 3-stage (blocks=%u/%u/%u)\n", p1.blockDim, p2.blockDim, p3.blockDim);

    for (uint8_t *p : {q, k, v, g, beta, gk, aqk, akk, w, u, qg, kg, qgS, h, vNew, ht, o, ws, t1, t2, t3}) aclrtFree(p);
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
#endif

#else // arch35 single fused chunk32 kernel
#include <cstdio>
#include <cstdlib>
#include "kda/chunk_kda_fwd_fused/chunk_kda_fwd_fused_direct.h"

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

    constexpr uint64_t B = 1, H = 4, T = 128, D = 128;
    fla::direct::ChunkKdaFwdFusedPlan plan{};
    if (!fla::direct::MakeChunkKdaFwdFusedPlan(
            B * H, B * H, H, T, 0.0883883476f, -5.0f,
            false, true, false, 0, false, false, false, true, plan)) {
        std::fprintf(stderr, "MakeChunkKdaFwdFusedPlan failed (requires Ascend950/arch35)\n");
        return 1;
    }

    uint8_t *q = AllocZero(B * H * T * D * 2), *k = AllocZero(B * H * T * D * 2);
    uint8_t *v = AllocZero(B * H * T * D * 2), *g = AllocZero(B * H * T * D * 2);
    uint8_t *beta = AllocZero(B * H * T * 4), *aLog = AllocZero(H * 4), *dtBias = AllocZero(H * D * 4);
    uint8_t *o = AllocZero(B * H * T * D * 2), *ht = AllocZero(B * H * D * D * 4);
    uint8_t *ws = AllocZero(16 * 1024 * 1024), *tDev = AllocZero(sizeof(plan.tiling));
    ACL_CHECK(aclrtMemcpyAsync(tDev, sizeof(plan.tiling), &plan.tiling, sizeof(plan.tiling), ACL_MEMCPY_HOST_TO_DEVICE, stream));

    chunk_kda_fwd_fused_direct<<<plan.blockDim, nullptr, stream>>>(
        q, k, v, g, beta, aLog, dtBias, nullptr, nullptr, o, ht, ws, tDev);
    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::printf("[PASS] fused chunk_kda_fwd arch35 chunk32 (blocks=%u)\n", plan.blockDim);

    for (uint8_t *p : {q, k, v, g, beta, aLog, dtBias, o, ht, ws, tDev}) aclrtFree(p);
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
#endif
