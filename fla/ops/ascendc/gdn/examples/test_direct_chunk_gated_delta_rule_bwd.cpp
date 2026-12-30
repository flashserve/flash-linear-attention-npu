/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 *
 * Pure C++ / ACL <<<>>> direct-launch example for fused 4-stage GDN backward:
 *   Stage 1 (-DFLA_STAGE=1): chunk_gdn_bwd_intra_direct
 *   Stage 2 (-DFLA_STAGE=2): chunk_fwd_h_direct
 *   Stage 3 (-DFLA_STAGE=3): chunk_gated_delta_rule_bwd_dhu_direct
 *   Stage 4 (-DFLA_STAGE=4): chunk_gated_delta_rule_bwd_finalize_direct
 *   Driver  (no -DFLA_STAGE): allocates buffers, builds plans, chains all 4 stages on one aclrtStream.
 *
 * Build (replace dav-3510 with dav-2201 and x86_64-linux with aarch64-linux on A2):
 *   for s in 1 2 3 4; do bisheng -xasc --npu-arch=dav-3510 ... -DFLA_STAGE=$s -c this.cpp -o s$s.o; done
 *   bisheng -xasc --npu-arch=dav-3510 ... -c this.cpp -o main.o
 *   bisheng --npu-arch=dav-3510 s1.o s2.o s3.o s4.o main.o -lascendcl -ltiling_api -lplatform -lruntime -o test_gdn_bwd
 */

#include <cstddef>
#include <cstdint>
#include "acl/acl.h"

struct StagePlanInfo {
    uint32_t blockDim;
    size_t workspaceSize;
    size_t tilingSize;
    uint8_t tilingBuf[512];
};

bool PlanGdnBwdIntra(int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t BT, float scale, StagePlanInfo &out);
void LaunchGdnBwdIntra(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *g, uint8_t *beta, uint8_t *A, uint8_t *dO,
    uint8_t *w, uint8_t *u, uint8_t *dvIntra, uint8_t *ws, uint8_t *tiling);

bool PlanGdnBwdFwdH(int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t BT, StagePlanInfo &out);
void LaunchGdnBwdFwdH(uint32_t blocks, aclrtStream stream,
    uint8_t *k, uint8_t *w, uint8_t *u, uint8_t *g, uint8_t *h, uint8_t *vNew, uint8_t *ws, uint8_t *tiling);

bool PlanGdnBwdDhu(int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t BT, float scale, StagePlanInfo &out);
void LaunchGdnBwdDhu(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *w, uint8_t *dO, uint8_t *dv, uint8_t *g,
    uint8_t *dh, uint8_t *dv2, uint8_t *ws, uint8_t *tiling);

bool PlanGdnBwdFinalize(int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t BT, float scale, StagePlanInfo &out);
void LaunchGdnBwdFinalize(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *vNew, uint8_t *dO, uint8_t *du,
    uint8_t *g, uint8_t *beta, uint8_t *h, uint8_t *dh, uint8_t *A,
    uint8_t *dq, uint8_t *dk, uint8_t *dv, uint8_t *dbeta, uint8_t *dg, uint8_t *ws, uint8_t *tiling);

#if defined(FLA_STAGE) && (FLA_STAGE == 1)
#include <cstring>
#include "gdn/chunk_gdn_bwd/chunk_gdn_bwd_intra/chunk_gdn_bwd_intra_direct.h"

bool PlanGdnBwdIntra(int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t BT, float scale, StagePlanInfo &out)
{
    optiling::ChunkGdnBwdIntraPlanInput in{};
    in.batch = B; in.qkHeads = HK; in.valueHeads = HV; in.seqlen = T;
    in.keyDim = K; in.valueDim = V; in.chunkSize = BT;
    in.layout = GDN::IntraLayout::BNSD; in.scale = scale;
    optiling::ChunkGdnBwdIntraPlan p{};
    if (!fla_direct::MakeChunkGdnBwdIntraPlan(in, p)) {
        return false;
    }
    out.blockDim = p.blockDim; out.workspaceSize = p.workspaceBytes; out.tilingSize = sizeof(p.tiling);
    std::memcpy(out.tilingBuf, &p.tiling, sizeof(p.tiling));
    return true;
}

void LaunchGdnBwdIntra(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *g, uint8_t *beta, uint8_t *A, uint8_t *dO,
    uint8_t *w, uint8_t *u, uint8_t *dvIntra, uint8_t *ws, uint8_t *tiling)
{
    chunk_gdn_bwd_intra_direct<0U, 2U, fla_direct::kIntraDtypeBf16,
                               fla_direct::kIntraDtypeFp32, fla_direct::kIntraDtypeFp32><<<blocks, nullptr, stream>>>(
        q, k, v, g, beta, A, dO, nullptr, nullptr, w, u, dvIntra, ws, tiling);
}

#elif defined(FLA_STAGE) && (FLA_STAGE == 2)
#include <cstring>
#include "gdn/chunk_gdn_fwd/chunk_fwd_h/chunk_fwd_h_direct.h"

bool PlanGdnBwdFwdH(int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t BT, StagePlanInfo &out)
{
    optiling::ChunkFwdHTilingContext ctx{};
    ctx.shapeBatchDim = B; ctx.seqlen = T; ctx.kNumHead = HK; ctx.vNumHead = HV;
    ctx.kHeadDim = K; ctx.vHeadDim = V; ctx.chunkSize = BT;
    ctx.layout = GDN::FwdHLayout::BNSD; ctx.storeFinalState = false;
    optiling::ChunkFwdHPlan p{};
    if (!fla_direct::MakeChunkFwdHPlan(ctx, /*useG=*/true, /*stateFp32=*/true, p)) {
        return false;
    }
    out.blockDim = p.blockDim; out.workspaceSize = p.workspaceSize; out.tilingSize = sizeof(p.tiling);
    std::memcpy(out.tilingBuf, &p.tiling, sizeof(p.tiling));
    return true;
}

void LaunchGdnBwdFwdH(uint32_t blocks, aclrtStream stream,
    uint8_t *k, uint8_t *w, uint8_t *u, uint8_t *g, uint8_t *h, uint8_t *vNew, uint8_t *ws, uint8_t *tiling)
{
    chunk_fwd_h_direct<fla_direct::kChunkFwdHTplFp32, 128, false, true, true, false, false><<<blocks, nullptr, stream>>>(
        k, w, u, g, nullptr, nullptr, nullptr, nullptr, h, vNew, nullptr, ws, tiling);
}

#elif defined(FLA_STAGE) && (FLA_STAGE == 3)
#include <cstring>
#include "gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/chunk_gated_delta_rule_bwd_dhu_direct.h"

bool PlanGdnBwdDhu(int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t BT, float scale, StagePlanInfo &out)
{
    fla::direct::ChunkGatedDeltaRuleBwdDhuPlan p{};
    if (!fla::direct::MakeChunkGatedDeltaRuleBwdDhuPlan(
            B, HK, HV, T, K, V, fla::direct::DhuDataType::BF16, fla::direct::DhuDataType::FP32,
            false, true, false, GDN::DhuLayout::BNSD, false, scale, static_cast<int32_t>(BT),
            false, 0, 0, p)) {
        return false;
    }
    out.blockDim = p.blockDim; out.workspaceSize = p.workspaceSize; out.tilingSize = sizeof(p.tiling);
    std::memcpy(out.tilingBuf, &p.tiling, sizeof(p.tiling));
    return true;
}

void LaunchGdnBwdDhu(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *w, uint8_t *dO, uint8_t *dv, uint8_t *g,
    uint8_t *dh, uint8_t *dv2, uint8_t *ws, uint8_t *tiling)
{
    chunk_gated_delta_rule_bwd_dhu_direct<10, 30, 128, 0, false><<<blocks, nullptr, stream>>>(
        q, k, w, dO, dv, g, nullptr, nullptr, nullptr, nullptr, nullptr, dh, nullptr, dv2, ws, tiling);
}

#elif defined(FLA_STAGE) && (FLA_STAGE == 4)
#include <cstring>
#include "gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/chunk_gated_delta_rule_bwd_finalize_direct.h"

bool PlanGdnBwdFinalize(int64_t B, int64_t HK, int64_t HV, int64_t T, int64_t K, int64_t V, int64_t BT, float scale, StagePlanInfo &out)
{
    fla::direct::ChunkGatedDeltaRuleBwdFinalizePlan p{};
    const int64_t NT = (T + BT - 1) / BT;
    if (!fla::direct::MakeChunkGatedDeltaRuleBwdFinalizePlan(
            B, HK, HV, T, K, V, BT, false, B, NT, false, GDN::FinalizeLayout::BNSD, scale, true, p)) {
        return false;
    }
    out.blockDim = p.blockDim; out.workspaceSize = p.workspaceSize; out.tilingSize = sizeof(p.tiling);
    std::memcpy(out.tilingBuf, &p.tiling, sizeof(p.tiling));
    return true;
}

void LaunchGdnBwdFinalize(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *vNew, uint8_t *dO, uint8_t *du,
    uint8_t *g, uint8_t *beta, uint8_t *h, uint8_t *dh, uint8_t *A,
    uint8_t *dq, uint8_t *dk, uint8_t *dv, uint8_t *dbeta, uint8_t *dg, uint8_t *ws, uint8_t *tiling)
{
    chunk_gated_delta_rule_bwd_finalize_direct<10, 30, false, false, true, false><<<blocks, nullptr, stream>>>(
        q, k, v, vNew, dO, du, g, beta, h, dh, A, nullptr, nullptr, nullptr, nullptr, nullptr,
        dq, dk, dv, dbeta, dg, ws, tiling);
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

    constexpr int64_t B = 1, HK = 2, HV = 4, T = 128, K = 128, V = 128, BT = 64;
    constexpr int64_t NT = (T + BT - 1) / BT;
    constexpr float kScale = 0.0883883476f;

    StagePlanInfo p1{}, p2{}, p3{}, p4{};
    if (!PlanGdnBwdIntra(B, HK, HV, T, K, V, BT, kScale, p1) ||
        !PlanGdnBwdFwdH(B, HK, HV, T, K, V, BT, p2) ||
        !PlanGdnBwdDhu(B, HK, HV, T, K, V, BT, kScale, p3) ||
        !PlanGdnBwdFinalize(B, HK, HV, T, K, V, BT, kScale, p4)) {
        std::fprintf(stderr, "GDN bwd 4-stage plan build failed\n");
        return 1;
    }

    uint8_t *q = AllocZero(B * HK * T * K * 2);
    uint8_t *k = AllocZero(B * HK * T * K * 2);
    uint8_t *v = AllocZero(B * HV * T * V * 2);
    uint8_t *g = AllocZero(B * HV * T * 4);
    uint8_t *beta = AllocZero(B * HV * T * 4);
    uint8_t *A = AllocZero(B * HV * T * BT * 2);
    uint8_t *dO = AllocZero(B * HV * T * V * 2);
    uint8_t *w = AllocZero(B * HV * T * K * 2);
    uint8_t *u = AllocZero(B * HV * T * V * 2);
    uint8_t *dvIntra = AllocZero(B * HV * T * V * 2);
    uint8_t *h = AllocZero(B * NT * HV * K * V * 2);
    uint8_t *vNew = AllocZero(B * HV * T * V * 2);
    uint8_t *dh = AllocZero(B * NT * HV * K * V * 2);
    uint8_t *dv2 = AllocZero(B * HV * T * V * 2);
    uint8_t *dq = AllocZero(B * HK * T * K * 2);
    uint8_t *dk = AllocZero(B * HK * T * K * 2);
    uint8_t *dv = AllocZero(B * HV * T * V * 2);
    uint8_t *dbeta = AllocZero(B * HV * T * 4);
    uint8_t *dg = AllocZero(B * HV * T * 4);

    size_t maxWs = std::max({p1.workspaceSize, p2.workspaceSize, p3.workspaceSize, p4.workspaceSize});
    uint8_t *ws = AllocZero(maxWs);
    uint8_t *t1 = AllocZero(p1.tilingSize);
    uint8_t *t2 = AllocZero(p2.tilingSize);
    uint8_t *t3 = AllocZero(p3.tilingSize);
    uint8_t *t4 = AllocZero(p4.tilingSize);
    ACL_CHECK(aclrtMemcpyAsync(t1, p1.tilingSize, p1.tilingBuf, p1.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    ACL_CHECK(aclrtMemcpyAsync(t2, p2.tilingSize, p2.tilingBuf, p2.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    ACL_CHECK(aclrtMemcpyAsync(t3, p3.tilingSize, p3.tilingBuf, p3.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    ACL_CHECK(aclrtMemcpyAsync(t4, p4.tilingSize, p4.tilingBuf, p4.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));

    LaunchGdnBwdIntra(p1.blockDim, stream, q, k, v, g, beta, A, dO, w, u, dvIntra, ws, t1);
    LaunchGdnBwdFwdH(p2.blockDim, stream, k, w, u, g, h, vNew, ws, t2);
    LaunchGdnBwdDhu(p3.blockDim, stream, q, k, w, dO, dvIntra, g, dh, dv2, ws, t3);
    LaunchGdnBwdFinalize(p4.blockDim, stream, q, k, v, vNew, dO, dv2, g, beta, h, dh, A, dq, dk, dv, dbeta, dg, ws, t4);

    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::printf("[PASS] fused chunk_gated_delta_rule_bwd 4-stage (blocks=%u/%u/%u/%u, maxWs=%zu)\n",
                p1.blockDim, p2.blockDim, p3.blockDim, p4.blockDim, maxWs);

    aclrtFree(q); aclrtFree(k); aclrtFree(v); aclrtFree(g); aclrtFree(beta); aclrtFree(A); aclrtFree(dO);
    aclrtFree(w); aclrtFree(u); aclrtFree(dvIntra); aclrtFree(h); aclrtFree(vNew); aclrtFree(dh); aclrtFree(dv2);
    aclrtFree(dq); aclrtFree(dk); aclrtFree(dv); aclrtFree(dbeta); aclrtFree(dg);
    aclrtFree(ws); aclrtFree(t1); aclrtFree(t2); aclrtFree(t3); aclrtFree(t4);
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
#endif
