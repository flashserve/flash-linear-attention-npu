/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "chunk_gdn_bwd_intra_struct.h"
#include "chunk_gdn_bwd_intra_tiling_key.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
#include "arch92/chunk_gdn_bwd_intra_cube.h"
#include "arch92/chunk_gdn_bwd_intra_vector.h"
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "chunk_gdn_bwd_intra_cube.h"
#include "chunk_gdn_bwd_intra_vector.h"
#else
#include "arch22/chunk_gdn_bwd_intra_cube.h"
#include "arch22/chunk_gdn_bwd_intra_vector.h"
#endif

namespace GDN {

template <uint32_t KEY>
struct IntraMainType;
template <>
struct IntraMainType<CHUNK_GDN_BWD_INTRA_MAIN_BF16> {
    using type = bfloat16_t;
};
template <>
struct IntraMainType<CHUNK_GDN_BWD_INTRA_MAIN_FP16> {
    using type = half;
};

template <uint32_t KEY>
struct IntraAuxType;
template <>
struct IntraAuxType<CHUNK_GDN_BWD_INTRA_GATE_BF16> {
    using type = bfloat16_t;
};
template <>
struct IntraAuxType<CHUNK_GDN_BWD_INTRA_GATE_FP32> {
    using type = float;
};

template <uint32_t STRATEGY_KEY, uint32_t G_KEY,
          uint32_t MAIN_KEY, uint32_t GATE_KEY, uint32_t BETA_KEY>
__aicore__ inline void DispatchKernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR a, GM_ADDR dO,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR w, GM_ADDR u,
    GM_ADDR dvLocal, GM_ADDR workspace,
    const ChunkGdnBwdIntraTilingData *__restrict tiling)
{
    using MainT = typename IntraMainType<MAIN_KEY>::type;
    using GateT = typename IntraAuxType<GATE_KEY>::type;
    using BetaT = typename IntraAuxType<BETA_KEY>::type;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    (void)STRATEGY_KEY;
    (void)workspace;
    // G_KEY=0 读取 tiling->groupSize；arch92 运行时 G 仅启用 BF16 主输入。
    if constexpr (G_KEY != CHUNK_GDN_BWD_INTRA_G_RUNTIME ||
                  MAIN_KEY == CHUNK_GDN_BWD_INTRA_MAIN_BF16) {
        if ASCEND_IS_AIC {
            Arch92::ChunkGdnBwdIntraCube<MainT, G_KEY> kernel;
            kernel.Init(q, k, w, u, dvLocal, cuSeqlens, chunkIndices, tiling);
            kernel.Process();
        }
        if ASCEND_IS_AIV {
            Arch92::ChunkGdnBwdIntraVector<MainT, GateT, BetaT, G_KEY> kernel;
            kernel.Init(v, dO, a, g, beta, cuSeqlens, chunkIndices, tiling);
            kernel.Process();
        }
    }
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    // 一个 MixBlock 包含 1 个 AIC 和 2 个 AIV：AIC 顺序执行 Stage 0/2，
    // 两个 AIV 并行执行 Stage 1 的前、后半行，二者通过 CrossCore flag 交接数据。
    // G_KEY=0 统一作为运行时 G 桶读取 tiling->groupSize；arch35 高 GVA 仅启用 BF16
    // 且定长/变长共用 STRATEGY_KEY=0（运行期按 tiling->isVarlen 区分），保持 4 个编译期实例。
    if constexpr (G_KEY != CHUNK_GDN_BWD_INTRA_G_RUNTIME ||
                  (MAIN_KEY == CHUNK_GDN_BWD_INTRA_MAIN_BF16 &&
                   STRATEGY_KEY == CHUNK_GDN_BWD_INTRA_FIXED)) {
        if ASCEND_IS_AIC {
            ChunkGdnBwdIntraCube<MainT, G_KEY> kernel;
            kernel.Init(q, k, v, dO, w, u, dvLocal, workspace,
                        cuSeqlens, chunkIndices, tiling);
            kernel.Process();
        }
        if ASCEND_IS_AIV {
            ChunkGdnBwdIntraVector<MainT, GateT, BetaT, G_KEY> kernel;
            kernel.Init(v, dO, a, g, beta, dvLocal, workspace,
                        cuSeqlens, chunkIndices, tiling);
            kernel.Process();
        }
    }
#else
    (void)STRATEGY_KEY;
    // G_KEY=0 是 arch22 的运行时 G 桶：GVA 比例从 tiling->groupSize 读取，
    // 复用 arch22 cube/vector 的同一套 head 级循环与同步逻辑。
    if ASCEND_IS_AIC {
        Arch22::ChunkGdnBwdIntraCube<MainT, G_KEY> kernel;
        kernel.Init(q, k, a, dO, w, u, dvLocal, workspace, cuSeqlens, chunkIndices, tiling);
        kernel.Process();
    }
    if ASCEND_IS_AIV {
        Arch22::ChunkGdnBwdIntraVector<MainT, GateT, BetaT, G_KEY> kernel;
        kernel.Init(k, v, g, beta, workspace, cuSeqlens, chunkIndices, tiling);
        kernel.Process();
    }
#endif
}

__aicore__ inline void LoadChunkGdnBwdIntraTiling(GM_ADDR tiling, ChunkGdnBwdIntraTilingData &out)
{
    AscendC::GlobalTensor<uint32_t> in;
    in.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(tiling));
    auto *dst = reinterpret_cast<uint8_t *>(&out);
    constexpr uint32_t words = sizeof(ChunkGdnBwdIntraTilingData) / 4;
    for (uint32_t i = 0; i < words; ++i) {
        const uint32_t w = in.GetValue(i);
        __builtin_memcpy(dst + i * 4, &w, 4);
    }
    if constexpr (sizeof(ChunkGdnBwdIntraTilingData) % 4 != 0) {
        AscendC::GlobalTensor<uint8_t> tail;
        tail.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(tiling) + words * 4);
        for (uint32_t i = 0; i < sizeof(ChunkGdnBwdIntraTilingData) % 4; ++i) {
            dst[words * 4 + i] = tail.GetValue(i);
        }
    }
}

} // namespace GDN

#if !defined(TORCH_MODE) && !defined(FLA_DIRECT_LAUNCH)
template <uint32_t STRATEGY_KEY, uint32_t G_KEY,
          uint32_t MAIN_KEY, uint32_t GATE_KEY, uint32_t BETA_KEY>
__global__ __aicore__ void chunk_gdn_bwd_intra(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR a,
    GM_ADDR dO, GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR w, GM_ADDR u,
    GM_ADDR dvLocal, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(GDN::ChunkGdnBwdIntraTilingData);
    GET_TILING_DATA_WITH_STRUCT(GDN::ChunkGdnBwdIntraTilingData, tilingData, tiling);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    GDN::DispatchKernel<STRATEGY_KEY, G_KEY, MAIN_KEY, GATE_KEY, BETA_KEY>(
        q, k, v, g, beta, a, dO, cuSeqlens, chunkIndices, w, u, dvLocal,
        userWorkspace, &tilingData);
}
#endif
