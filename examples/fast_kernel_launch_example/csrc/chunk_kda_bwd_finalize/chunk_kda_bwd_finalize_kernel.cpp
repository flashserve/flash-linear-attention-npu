/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "chunk_kda_bwd_finalize_kernel.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include "fla/ops/ascendc/kda/chunk_kda_bwd_finalize/op_kernel/arch35/chunk_kda_bwd_finalize_cube.h"
#include "fla/ops/ascendc/kda/chunk_kda_bwd_finalize/op_kernel/arch35/chunk_kda_bwd_finalize_vector.h"
#else
#include "fla/ops/ascendc/kda/chunk_kda_bwd_finalize/op_kernel/arch22/chunk_kda_bwd_finalize.h"
#endif

namespace ascend_ops::kda {
namespace {
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
template <bool Norm, class Beta>
__aicore__ inline void RunA2(const FinalizeArgs &a, const KDA::Arch22::FinalizeTilingData &t,
                             const KDA::Arch22::FinalizeTailArgs &tail, GM_ADDR user)
{
    KDA::Arch22::RunFinalize<Norm, Beta>(
        a.k, a.v, a.gk, a.akk, a.vNew, a.h, a.dh, a.dvScan, a.beta, a.dv, a.q, a.dqRaw,
        t.scale, a.dAqk, a.dq, a.qRstd, a.cu, a.indices, user, nullptr, nullptr, t, tail);
}
#endif

// A5 executes AscendC::SyncAll<true>() before Stage 12 reduction and requires
// BATCH_MODE_SCHEDULE (__schedmode__(1)) to avoid multi-stream barrier deadlocks.
template <class Gate, class DBeta>
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
__global__ __schedmode__(1) __aicore__ void FinalizeKernel(FinalizeArgs a, FinalizeTiling tiling)
#else
__global__ __aicore__ void FinalizeKernel(FinalizeArgs a, FinalizeTiling tiling)
#endif
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(a.workspace);
    auto *user = AscendC::GetUserWorkspace(a.workspace);
    if (user == nullptr) {
        return;
    }
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    const auto &t = tiling.a5;
    if ASCEND_IS_AIC {
        KDA::ChunkKdaBwdFinalizeCubeStage10 cube;
        cube.Init(a.v, a.akk, a.vNew, a.h, a.dh, a.dvScan, a.cu, a.indices, user, &t);
        cube.Process();
    }
    if ASCEND_IS_AIV {
        AscendC::TPipe pipe;
        KDA::ChunkKdaBwdFinalizeVectorStage12 vector;
        vector.Init(a.q, a.k, a.v, a.gk, a.beta, a.h, a.dh, a.dAqk, a.dqRaw, a.qRstd, a.dq, a.dv,
                    a.kRstd, a.dk, a.dBeta, a.rawG, a.aLog, a.dtBias, a.dG, a.cu, a.indices, user, &t, &pipe);
        vector.Process();
    }
    // Only the vector cores write the partial gradients reduced in Stage 12.
    AscendC::SyncAll<true>();
    if ASCEND_IS_AIV {
        KDA::FinalizeStage12(user, a.dA, a.dBias, t);
    }
#else
    const auto &t = tiling.a2;
    KDA::Arch22::FinalizeTailArgs tail{
        reinterpret_cast<uint64_t>(a.rawG), reinterpret_cast<uint64_t>(a.aLog),
        reinterpret_cast<uint64_t>(a.dtBias), reinterpret_cast<uint64_t>(a.kRstd),
        reinterpret_cast<uint64_t>(a.dk), reinterpret_cast<uint64_t>(a.dG),
        reinterpret_cast<uint64_t>(a.dBeta), reinterpret_cast<uint64_t>(user + t.partialOffset),
        reinterpret_cast<uint64_t>(a.dA), reinterpret_cast<uint64_t>(a.dBias), t.lowerBound, t.betaMode};
    // Only sigmoid backward can read FP32 beta_eff and write BF16 d_beta.
    if (t.hasQkL2Norm) {
        if (t.betaMode) {
            RunA2<true, float>(a, t, tail, user);
        } else {
            RunA2<true, DBeta>(a, t, tail, user);
        }
    } else if (t.betaMode) {
        RunA2<false, float>(a, t, tail, user);
    } else {
        RunA2<false, DBeta>(a, t, tail, user);
    }
#endif
}
} // namespace

template <>
void LaunchFinalize<DTYPE_RAW_G, DTYPE_D_BETA>(FinalizeArgs args, const FinalizeTiling &tiling,
                                               uint32_t blocks, aclrtStream stream)
{
    FinalizeKernel<DTYPE_RAW_G, DTYPE_D_BETA><<<blocks, nullptr, stream>>>(args, tiling);
}
} // namespace ascend_ops::kda
