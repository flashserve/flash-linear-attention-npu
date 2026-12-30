/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 *
 * Pure C++ / ACL <<<>>> direct-launch example for fused 5-stage KDA backward:
 *   Stage 1 (-DFLA_STAGE=1): chunk_kda_bwd_recompute_direct
 *   Stage 2 (-DFLA_STAGE=2): chunk_fwd_h_direct
 *   Stage 3 (-DFLA_STAGE=3): chunk_kda_bwd_prepare_direct
 *   Stage 4 (-DFLA_STAGE=4): chunk_gated_delta_rule_bwd_dhu_direct
 *   Stage 5 (-DFLA_STAGE=5): chunk_kda_bwd_finalize_direct
 *   Driver  (no -DFLA_STAGE): chains all 5 stages asynchronously on one aclrtStream.
 */

#include <cstddef>
#include <cstdint>
#include "acl/acl.h"

struct KdaStagePlanInfo {
    uint32_t blockDim;
    size_t workspaceSize;
    size_t tilingSize;
    uint8_t tilingBuf[512];
};

bool PlanKdaBwdRecompute(int64_t B, int64_t H, int64_t T, int64_t BT, KdaStagePlanInfo &out);
void LaunchKdaBwdRecompute(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *rawG, uint8_t *beta, uint8_t *akk, uint8_t *aLog, uint8_t *dtBias,
    uint8_t *w, uint8_t *u, uint8_t *qg, uint8_t *kg, uint8_t *gk, uint8_t *ws, uint8_t *tiling);

bool PlanKdaBwdFwdH(int64_t B, int64_t H, int64_t T, int64_t K, int64_t V, int64_t BT, KdaStagePlanInfo &out);
void LaunchKdaBwdFwdH(uint32_t blocks, aclrtStream stream,
    uint8_t *k, uint8_t *w, uint8_t *u, uint8_t *gk, uint8_t *h, uint8_t *vNew, uint8_t *ws, uint8_t *tiling);

bool PlanKdaBwdPrepare(int64_t B, int64_t H, int64_t T, int64_t BT, float scale, KdaStagePlanInfo &out);
void LaunchKdaBwdPrepare(uint32_t blocks, aclrtStream stream,
    uint8_t *aqk, uint8_t *vNew, uint8_t *dO, uint8_t *h,
    uint8_t *dAqk, uint8_t *dvPrep, uint8_t *dqRaw, uint8_t *ws, uint8_t *tiling);

bool PlanKdaBwdDhu(int64_t B, int64_t H, int64_t T, int64_t K, int64_t V, int64_t BT, float scale, KdaStagePlanInfo &out);
void LaunchKdaBwdDhu(uint32_t blocks, aclrtStream stream,
    uint8_t *qg, uint8_t *kg, uint8_t *w, uint8_t *dO, uint8_t *dvPrep, uint8_t *gk,
    uint8_t *dh, uint8_t *dvScan, uint8_t *ws, uint8_t *tiling);

bool PlanKdaBwdFinalize(int64_t B, int64_t H, int64_t T, int64_t BT, float scale, KdaStagePlanInfo &out);
void LaunchKdaBwdFinalize(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *gk, uint8_t *rawG, uint8_t *beta,
    uint8_t *aLog, uint8_t *dtBias, uint8_t *akk, uint8_t *vNew, uint8_t *h, uint8_t *dh,
    uint8_t *dvScan, uint8_t *dAqk, uint8_t *dqRaw,
    uint8_t *dq, uint8_t *dk, uint8_t *dv, uint8_t *dBeta, uint8_t *dG, uint8_t *dALog, uint8_t *dDtBias,
    uint8_t *ws, uint8_t *tiling);

#if defined(FLA_STAGE) && (FLA_STAGE == 1)
#include <cstring>
#include "kda/chunk_kda_bwd_recompute/chunk_kda_bwd_recompute_direct.h"

bool PlanKdaBwdRecompute(int64_t B, int64_t H, int64_t T, int64_t BT, KdaStagePlanInfo &out)
{
    fla::direct::ChunkKdaBwdRecomputePlan p{};
    if (!fla::direct::MakeChunkKdaBwdRecomputePlan(
            B, H, H, T, fla::direct::KdaRecomputeDataType::BF16, fla::direct::KdaRecomputeDataType::FP32,
            BT, true, true, -5.0f, true, true, false, 0, 0, p)) {
        return false;
    }
    out.blockDim = p.blockDim; out.workspaceSize = p.workspaceSize; out.tilingSize = sizeof(p.tiling);
    std::memcpy(out.tilingBuf, &p.tiling, sizeof(p.tiling));
    return true;
}

void LaunchKdaBwdRecompute(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *rawG, uint8_t *beta, uint8_t *akk, uint8_t *aLog, uint8_t *dtBias,
    uint8_t *w, uint8_t *u, uint8_t *qg, uint8_t *kg, uint8_t *gk, uint8_t *ws, uint8_t *tiling)
{
    chunk_kda_bwd_recompute_direct<10, 30, 128><<<blocks, nullptr, stream>>>(
        q, k, v, rawG, beta, akk, aLog, dtBias, nullptr, nullptr, w, u, qg, kg, gk, ws, tiling);
}

#elif defined(FLA_STAGE) && (FLA_STAGE == 2)
#include <cstring>
#include "gdn/chunk_gdn_fwd/chunk_fwd_h/chunk_fwd_h_direct.h"

bool PlanKdaBwdFwdH(int64_t B, int64_t H, int64_t T, int64_t K, int64_t V, int64_t BT, KdaStagePlanInfo &out)
{
    optiling::ChunkFwdHTilingContext ctx{};
    ctx.shapeBatchDim = B; ctx.seqlen = T; ctx.kNumHead = H; ctx.vNumHead = H;
    ctx.kHeadDim = K; ctx.vHeadDim = V; ctx.chunkSize = BT;
    ctx.layout = GDN::FwdHLayout::BNSD; ctx.storeFinalState = false;
    optiling::ChunkFwdHPlan p{};
    if (!fla_direct::MakeChunkFwdHPlan(ctx, /*useG=*/false, /*stateFp32=*/true, p)) {
        return false;
    }
    out.blockDim = p.blockDim; out.workspaceSize = p.workspaceSize; out.tilingSize = sizeof(p.tiling);
    std::memcpy(out.tilingBuf, &p.tiling, sizeof(p.tiling));
    return true;
}

void LaunchKdaBwdFwdH(uint32_t blocks, aclrtStream stream,
    uint8_t *k, uint8_t *w, uint8_t *u, uint8_t *gk, uint8_t *h, uint8_t *vNew, uint8_t *ws, uint8_t *tiling)
{
    chunk_fwd_h_direct<fla_direct::kChunkFwdHTplFp32, 128, true, true, true, false, false><<<blocks, nullptr, stream>>>(
        k, w, u, nullptr, gk, nullptr, nullptr, nullptr, h, vNew, nullptr, ws, tiling);
}

#elif defined(FLA_STAGE) && (FLA_STAGE == 3)
#include <cstring>
#include "kda/chunk_kda_bwd_prepare/chunk_kda_bwd_prepare_direct.h"

bool PlanKdaBwdPrepare(int64_t B, int64_t H, int64_t T, int64_t BT, float scale, KdaStagePlanInfo &out)
{
    fla::direct::ChunkKdaBwdPreparePlan p{};
    const int64_t NT = (T + BT - 1) / BT;
    if (!fla::direct::MakeChunkKdaBwdPreparePlan(B, H, T, NT, scale, BT, false, "BNSD", false, 0, 0, p)) {
        return false;
    }
    out.blockDim = p.blockDim; out.workspaceSize = p.workspaceSize; out.tilingSize = sizeof(p.tiling);
    std::memcpy(out.tilingBuf, &p.tiling, sizeof(p.tiling));
    return true;
}

void LaunchKdaBwdPrepare(uint32_t blocks, aclrtStream stream,
    uint8_t *aqk, uint8_t *vNew, uint8_t *dO, uint8_t *h,
    uint8_t *dAqk, uint8_t *dvPrep, uint8_t *dqRaw, uint8_t *ws, uint8_t *tiling)
{
    chunk_kda_bwd_prepare_direct<KDA::BNSD, false, false><<<blocks, nullptr, stream>>>(
        aqk, vNew, dO, h, nullptr, nullptr, dAqk, dvPrep, dqRaw, ws, tiling);
}

#elif defined(FLA_STAGE) && (FLA_STAGE == 4)
#include <cstring>
#include "gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/chunk_gated_delta_rule_bwd_dhu_direct.h"

bool PlanKdaBwdDhu(int64_t B, int64_t H, int64_t T, int64_t K, int64_t V, int64_t BT, float scale, KdaStagePlanInfo &out)
{
    fla::direct::ChunkGatedDeltaRuleBwdDhuPlan p{};
    if (!fla::direct::MakeChunkGatedDeltaRuleBwdDhuPlan(
            B, H, H, T, K, V, fla::direct::DhuDataType::BF16, fla::direct::DhuDataType::FP32,
            true, true, false, GDN::DhuLayout::BNSD, false, scale, static_cast<int32_t>(BT),
            false, 0, 0, p)) {
        return false;
    }
    out.blockDim = p.blockDim; out.workspaceSize = p.workspaceSize; out.tilingSize = sizeof(p.tiling);
    std::memcpy(out.tilingBuf, &p.tiling, sizeof(p.tiling));
    return true;
}

void LaunchKdaBwdDhu(uint32_t blocks, aclrtStream stream,
    uint8_t *qg, uint8_t *kg, uint8_t *w, uint8_t *dO, uint8_t *dvPrep, uint8_t *gk,
    uint8_t *dh, uint8_t *dvScan, uint8_t *ws, uint8_t *tiling)
{
    chunk_gated_delta_rule_bwd_dhu_direct<10, 30, 128, 1, false><<<blocks, nullptr, stream>>>(
        qg, kg, w, dO, dvPrep, nullptr, gk, nullptr, nullptr, nullptr, nullptr, dh, nullptr, dvScan, ws, tiling);
}

#elif defined(FLA_STAGE) && (FLA_STAGE == 5)
#include <cstring>
#include "kda/chunk_kda_bwd_finalize/chunk_kda_bwd_finalize_direct.h"

bool PlanKdaBwdFinalize(int64_t B, int64_t H, int64_t T, int64_t BT, float scale, KdaStagePlanInfo &out)
{
    fla::direct::ChunkKdaBwdFinalizePlan p{};
    const int64_t NT = (T + BT - 1) / BT;
    if (!fla::direct::MakeChunkKdaBwdFinalizePlan(B, H, T, NT, scale, -5.0, BT, false, false, false, 0, 0, p)) {
        return false;
    }
    out.blockDim = p.blockDim; out.workspaceSize = p.workspaceSize;
    if (p.isArch22) {
        out.tilingSize = sizeof(p.arch22Tiling);
        std::memcpy(out.tilingBuf, &p.arch22Tiling, sizeof(p.arch22Tiling));
    } else {
        out.tilingSize = sizeof(p.tiling);
        std::memcpy(out.tilingBuf, &p.tiling, sizeof(p.tiling));
    }
    return true;
}

void LaunchKdaBwdFinalize(uint32_t blocks, aclrtStream stream,
    uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *gk, uint8_t *rawG, uint8_t *beta,
    uint8_t *aLog, uint8_t *dtBias, uint8_t *akk, uint8_t *vNew, uint8_t *h, uint8_t *dh,
    uint8_t *dvScan, uint8_t *dAqk, uint8_t *dqRaw,
    uint8_t *dq, uint8_t *dk, uint8_t *dv, uint8_t *dBeta, uint8_t *dG, uint8_t *dALog, uint8_t *dDtBias,
    uint8_t *ws, uint8_t *tiling)
{
    chunk_kda_bwd_finalize_direct<false, float><<<blocks, nullptr, stream>>>(
        q, k, v, gk, rawG, beta, aLog, dtBias, akk, vNew, h, dh,
        dvScan, dAqk, dqRaw, nullptr, nullptr, nullptr, nullptr,
        dq, dk, dv, dBeta, dG, dALog, dDtBias, ws, tiling);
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

    constexpr int64_t B = 1, H = 4, T = 128, K = 128, V = 128, BT = 64;
    constexpr int64_t NT = (T + BT - 1) / BT;
    constexpr float kScale = 0.0883883476f;

    KdaStagePlanInfo p1{}, p2{}, p3{}, p4{}, p5{};
    if (!PlanKdaBwdRecompute(B, H, T, BT, p1) ||
        !PlanKdaBwdFwdH(B, H, T, K, V, BT, p2) ||
        !PlanKdaBwdPrepare(B, H, T, BT, kScale, p3) ||
        !PlanKdaBwdDhu(B, H, T, K, V, BT, kScale, p4) ||
        !PlanKdaBwdFinalize(B, H, T, BT, kScale, p5)) {
        std::fprintf(stderr, "KDA bwd 5-stage plan build failed\n");
        return 1;
    }

    uint8_t *q = AllocZero(B * H * T * K * 2);
    uint8_t *k = AllocZero(B * H * T * K * 2);
    uint8_t *v = AllocZero(B * H * T * V * 2);
    uint8_t *rawG = AllocZero(B * H * T * K * 2);
    uint8_t *beta = AllocZero(B * H * T * 4);
    uint8_t *aLog = AllocZero(H * 4);
    uint8_t *dtBias = AllocZero(H * K * 4);
    uint8_t *akk = AllocZero(B * H * T * BT * 2);
    uint8_t *aqk = AllocZero(B * H * T * BT * 2);
    uint8_t *dO = AllocZero(B * H * T * V * 2);
    uint8_t *w = AllocZero(B * H * T * K * 2);
    uint8_t *u = AllocZero(B * H * T * V * 2);
    uint8_t *qg = AllocZero(B * H * T * K * 2);
    uint8_t *kg = AllocZero(B * H * T * K * 2);
    uint8_t *gk = AllocZero(B * H * T * K * 4);
    uint8_t *h = AllocZero(B * NT * H * K * V * 2);
    uint8_t *vNew = AllocZero(B * H * T * V * 2);
    uint8_t *dAqk = AllocZero(B * H * T * BT * 4);
    uint8_t *dvPrep = AllocZero(B * H * T * V * 2);
    uint8_t *dqRaw = AllocZero(B * H * T * K * 4);
    uint8_t *dh = AllocZero(B * NT * H * K * V * 2);
    uint8_t *dvScan = AllocZero(B * H * T * V * 2);
    uint8_t *dq = AllocZero(B * H * T * K * 2);
    uint8_t *dk = AllocZero(B * H * T * K * 2);
    uint8_t *dv = AllocZero(B * H * T * V * 2);
    uint8_t *dBeta = AllocZero(B * H * T * 4);
    uint8_t *dG = AllocZero(B * H * T * K * 2);
    uint8_t *dALog = AllocZero(H * 4);
    uint8_t *dDtBias = AllocZero(H * K * 4);

    size_t maxWs = std::max({p1.workspaceSize, p2.workspaceSize, p3.workspaceSize, p4.workspaceSize, p5.workspaceSize});
    uint8_t *ws = AllocZero(maxWs);
    uint8_t *t1 = AllocZero(p1.tilingSize);
    uint8_t *t2 = AllocZero(p2.tilingSize);
    uint8_t *t3 = AllocZero(p3.tilingSize);
    uint8_t *t4 = AllocZero(p4.tilingSize);
    uint8_t *t5 = AllocZero(p5.tilingSize);
    ACL_CHECK(aclrtMemcpyAsync(t1, p1.tilingSize, p1.tilingBuf, p1.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    ACL_CHECK(aclrtMemcpyAsync(t2, p2.tilingSize, p2.tilingBuf, p2.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    ACL_CHECK(aclrtMemcpyAsync(t3, p3.tilingSize, p3.tilingBuf, p3.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    ACL_CHECK(aclrtMemcpyAsync(t4, p4.tilingSize, p4.tilingBuf, p4.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    ACL_CHECK(aclrtMemcpyAsync(t5, p5.tilingSize, p5.tilingBuf, p5.tilingSize, ACL_MEMCPY_HOST_TO_DEVICE, stream));

    LaunchKdaBwdRecompute(p1.blockDim, stream, q, k, v, rawG, beta, akk, aLog, dtBias, w, u, qg, kg, gk, ws, t1);
    LaunchKdaBwdFwdH(p2.blockDim, stream, k, w, u, gk, h, vNew, ws, t2);
    LaunchKdaBwdPrepare(p3.blockDim, stream, aqk, vNew, dO, h, dAqk, dvPrep, dqRaw, ws, t3);
    LaunchKdaBwdDhu(p4.blockDim, stream, qg, kg, w, dO, dvPrep, gk, dh, dvScan, ws, t4);
    LaunchKdaBwdFinalize(p5.blockDim, stream, q, k, v, gk, rawG, beta, aLog, dtBias, akk, vNew, h, dh,
                         dvScan, dAqk, dqRaw, dq, dk, dv, dBeta, dG, dALog, dDtBias, ws, t5);

    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::printf("[PASS] fused chunk_kda_bwd 5-stage (blocks=%u/%u/%u/%u/%u, maxWs=%zu)\n",
                p1.blockDim, p2.blockDim, p3.blockDim, p4.blockDim, p5.blockDim, maxWs);

    aclrtFree(q); aclrtFree(k); aclrtFree(v); aclrtFree(rawG); aclrtFree(beta); aclrtFree(aLog); aclrtFree(dtBias);
    aclrtFree(akk); aclrtFree(aqk); aclrtFree(dO); aclrtFree(w); aclrtFree(u); aclrtFree(qg); aclrtFree(kg); aclrtFree(gk);
    aclrtFree(h); aclrtFree(vNew); aclrtFree(dAqk); aclrtFree(dvPrep); aclrtFree(dqRaw); aclrtFree(dh); aclrtFree(dvScan);
    aclrtFree(dq); aclrtFree(dk); aclrtFree(dv); aclrtFree(dBeta); aclrtFree(dG); aclrtFree(dALog); aclrtFree(dDtBias);
    aclrtFree(ws); aclrtFree(t1); aclrtFree(t2); aclrtFree(t3); aclrtFree(t4); aclrtFree(t5);
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
#endif
