// Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License.
// Pure C++/ACL direct launch example for chunk_fwd_h (zero GE, zero Python).
//
// Build (Ascend950 / arch35):
//   bisheng -xasc --npu-arch=dav-3510 --cce-auto-sync=off -std=gnu++17 -O2 -w //     -I${ASCEND_HOME_PATH}/include -I${ASCEND_HOME_PATH}/x86_64-linux/asc/include/tiling //     -I${ASCEND_HOME_PATH}/x86_64-linux/tikcpp/tikcfw //     -Ifla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h -Ifla/ops/ascendc/common -Ithird_party/catlass/include //     -L${ASCEND_HOME_PATH}/lib64 -lascendcl -ltiling_api -lplatform -lruntime //     fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/examples/test_direct_chunk_fwd_h.cpp -o test_direct_chunk_fwd_h

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "acl/acl.h"
#include "chunk_fwd_h_direct.h"

#define CHECK_ACL(expr) do {     aclError _e = (expr);     if (_e != ACL_SUCCESS) { std::fprintf(stderr, "ACL error %d at %s:%d\n", _e, __FILE__, __LINE__); std::exit(1); } } while (0)

static uint8_t *AllocZeroDev(size_t bytes)
{
    void *p = nullptr;
    CHECK_ACL(aclrtMalloc(&p, bytes > 0 ? bytes : 64, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemset(p, bytes > 0 ? bytes : 64, 0, bytes > 0 ? bytes : 64));
    return static_cast<uint8_t *>(p);
}

// Scenario 1: GDN dense BNSD (g=fp32, use_gk=false, use_exp2=false, state_fp32=true, store_final=true)
static bool RunGdnDenseFp32(aclrtStream stream)
{
    constexpr int64_t B = 1, HK = 4, HV = 8, T = 256, K = 128, V = 128, BT = 64, NT = T / BT;
    optiling::ChunkFwdHTilingContext ctx{};
    ctx.shapeBatchDim = B; ctx.seqlen = T; ctx.kNumHead = HK; ctx.vNumHead = HV;
    ctx.kHeadDim = K; ctx.vHeadDim = V; ctx.chunkSize = BT;
    ctx.layout = GDN::FwdHLayout::BNSD; ctx.storeFinalState = true;
    optiling::ChunkFwdHPlan plan{};
    if (!fla_direct::MakeChunkFwdHPlan(ctx, /*useG=*/true, /*stateFp32=*/true, plan)) return false;

    uint8_t *k = AllocZeroDev(B * HK * T * K * 2), *w = AllocZeroDev(B * HV * T * K * 2);
    uint8_t *u = AllocZeroDev(B * HV * T * V * 2), *g = AllocZeroDev(B * HV * T * 4);
    uint8_t *h = AllocZeroDev(B * NT * HV * K * V * 2), *vNew = AllocZeroDev(B * HV * T * V * 2);
    uint8_t *fin = AllocZeroDev(B * HV * K * V * 4), *ws = AllocZeroDev(plan.workspaceSize);
    uint8_t *tilingDev = AllocZeroDev(sizeof(plan.tiling));
    CHECK_ACL(aclrtMemcpyAsync(tilingDev, sizeof(plan.tiling), &plan.tiling, sizeof(plan.tiling),
                               ACL_MEMCPY_HOST_TO_DEVICE, stream));
    chunk_fwd_h_direct<fla_direct::kChunkFwdHTplFp32, 128, false, false, true, false, true>
        <<<plan.blockDim, nullptr, stream>>>(
            k, w, u, g, nullptr, nullptr, nullptr, nullptr, h, vNew, fin, ws, tilingDev);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    for (uint8_t *p : {k, w, u, g, h, vNew, fin, ws, tilingDev}) aclrtFree(p);
    std::printf("[PASS] chunk_fwd_h GDN dense (blocks=%u, ws=%zu)\n", plan.blockDim, plan.workspaceSize);
    return true;
}

// Scenario 2: KDA dense BNSD (gk=fp32, use_gk=true, use_exp2=true, state_fp32=true, store_final=false)
static bool RunKdaDenseGk(aclrtStream stream)
{
    constexpr int64_t B = 1, H = 8, T = 256, K = 128, V = 128, BT = 64, NT = T / BT;
    optiling::ChunkFwdHTilingContext ctx{};
    ctx.shapeBatchDim = B; ctx.seqlen = T; ctx.kNumHead = H; ctx.vNumHead = H;
    ctx.kHeadDim = K; ctx.vHeadDim = V; ctx.chunkSize = BT;
    ctx.layout = GDN::FwdHLayout::BNSD; ctx.storeFinalState = false;
    optiling::ChunkFwdHPlan plan{};
    if (!fla_direct::MakeChunkFwdHPlan(ctx, /*useG=*/false, /*stateFp32=*/true, plan)) return false;

    uint8_t *k = AllocZeroDev(B * H * T * K * 2), *w = AllocZeroDev(B * H * T * K * 2);
    uint8_t *u = AllocZeroDev(B * H * T * V * 2), *gk = AllocZeroDev(B * H * T * K * 4);
    uint8_t *h = AllocZeroDev(B * NT * H * K * V * 2), *vNew = AllocZeroDev(B * H * T * V * 2);
    uint8_t *ws = AllocZeroDev(plan.workspaceSize), *tilingDev = AllocZeroDev(sizeof(plan.tiling));
    CHECK_ACL(aclrtMemcpyAsync(tilingDev, sizeof(plan.tiling), &plan.tiling, sizeof(plan.tiling),
                               ACL_MEMCPY_HOST_TO_DEVICE, stream));
    chunk_fwd_h_direct<fla_direct::kChunkFwdHTplFp32, 128, true, true, true, false, false>
        <<<plan.blockDim, nullptr, stream>>>(
            k, w, u, nullptr, gk, nullptr, nullptr, nullptr, h, vNew, nullptr, ws, tilingDev);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    for (uint8_t *p : {k, w, u, gk, h, vNew, ws, tilingDev}) aclrtFree(p);
    std::printf("[PASS] chunk_fwd_h KDA gk dense (blocks=%u, ws=%zu)\n", plan.blockDim, plan.workspaceSize);
    return true;
}

int main()
{
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));
    const bool ok = RunGdnDenseFp32(stream) && RunKdaDenseGk(stream);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
