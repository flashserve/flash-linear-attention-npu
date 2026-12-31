/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */

#include <cmath>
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
    plan.tiling.exportSavedValues = 1;
    ACL_CHECK(aclrtMemcpy(tilingDev, sizeof(plan.tiling), &plan.tiling, sizeof(plan.tiling),
                          ACL_MEMCPY_HOST_TO_DEVICE));
    chunk_kda_fwd_fused_direct<<<plan.blockDim, nullptr, stream>>>(
        q, k, v, g, beta, aLog, dtBias, nullptr, nullptr, attnOut, finalState, ws, tilingDev);
    ACL_CHECK(aclrtSynchronizeStream(stream));

    // Zero inputs give Aqk = 0, Akk = I, sigmoid(beta) = 0.5 and rstd = 1000.
    constexpr size_t rows = B * H * T;
    uint8_t *aqk = alloc(rows * 32 * 2), *akk = alloc(rows * 32 * 2);
    auto checkScores = [&]() {
        ACL_CHECK(aclrtSynchronizeStream(stream));
        uint16_t qk, kk;
        ACL_CHECK(aclrtMemcpy(&qk, sizeof(qk), aqk, sizeof(qk), ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_CHECK(aclrtMemcpy(&kk, sizeof(kk), akk, sizeof(kk), ACL_MEMCPY_DEVICE_TO_HOST));
        if ((qk & 0x7fff) != 0 || kk != 0x3f80) {
            std::fprintf(stderr, "Unexpected Aqk/Akk: %x/%x\n", qk, kk);
            std::exit(1);
        }
    };
    ACL_CHECK(aclrtMemset(aqk, rows * 32 * 2, 0xff, rows * 32 * 2));
    chunk_kda_fwd_fused_scores_direct<<<plan.blockDim, nullptr, stream>>>(
        q, k, v, g, beta, aLog, dtBias, nullptr, nullptr, attnOut, finalState, aqk, akk, ws, tilingDev);
    checkScores();

    uint8_t *gk = alloc(rows * D * 4), *qg = alloc(rows * D * 2), *kg = alloc(rows * D * 2);
    uint8_t *vNew = alloc(rows * D * 2), *h = alloc(B * H * ((T + 31) / 32) * D * D * 2);
    uint8_t *qHat = alloc(rows * D * 2), *kHat = alloc(rows * D * 2);
    uint8_t *qRstd = alloc(rows * 4), *kRstd = alloc(rows * 4), *betaEff = alloc(rows * 4);
    ACL_CHECK(aclrtMemset(aqk, rows * 32 * 2, 0xff, rows * 32 * 2));
    ACL_CHECK(aclrtMemset(akk, rows * 32 * 2, 0, rows * 32 * 2));
    chunk_kda_fwd_fused_export_direct<<<plan.blockDim, nullptr, stream>>>(
        q, k, v, g, beta, aLog, dtBias, nullptr, nullptr, attnOut, finalState,
        aqk, akk, gk, qg, kg, vNew, h, qHat, kHat, qRstd, kRstd, betaEff, ws, tilingDev);
    checkScores();
    float activated, rstd;
    ACL_CHECK(aclrtMemcpy(&activated, sizeof(float), betaEff, sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_CHECK(aclrtMemcpy(&rstd, sizeof(float), qRstd, sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
    if (activated != 0.5f || !(std::abs(rstd - 1000.0f) < 1.0f)) {
        std::fprintf(stderr, "Unexpected beta_eff/q_rstd: %f/%f\n", activated, rstd);
        return 1;
    }
    aclrtFree(aqk); aclrtFree(akk); aclrtFree(gk); aclrtFree(qg); aclrtFree(kg); aclrtFree(vNew);
    aclrtFree(h); aclrtFree(qHat); aclrtFree(kHat); aclrtFree(qRstd); aclrtFree(kRstd); aclrtFree(betaEff);
    std::printf("[PASS] chunk_kda_fwd_fused A5 chunk32 (blocks=%u)\n", plan.blockDim);

    aclrtFree(q); aclrtFree(k); aclrtFree(v); aclrtFree(g); aclrtFree(beta);
    aclrtFree(aLog); aclrtFree(dtBias); aclrtFree(attnOut); aclrtFree(finalState);
    aclrtFree(ws); aclrtFree(tilingDev);
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
