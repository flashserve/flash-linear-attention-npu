#include "kernel_tiling/kernel_tiling.h"
#include "kda_recoverssm_commit_compact_fused_tiling.h"
#include "kda_recoverssm_commit_compact_fused_tiling_key.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/kda_recoverssm_commit_compact_fused.h"
#else
#include "arch22/kda_recoverssm_commit_compact_fused.h"
#endif

using namespace AscendC;
using namespace KdaRecoverssm;

template <uint32_t KERNEL_MODE>
__global__ __aicore__ void kda_recoverssm_commit_compact_fused(
    GM_ADDR stateRef, GM_ADDR correctionRef, GM_ADDR convRef, GM_ADDR keyRef, GM_ADDR decayRef,
    GM_ADDR stateIndices, GM_ADDR commitLens, GM_ADDR finalIndices, GM_ADDR stateLens, GM_ADDR boundaryCommit,
    GM_ADDR boundaryIndices, GM_ADDR boundaryLens, GM_ADDR stateOut, GM_ADDR convOut, GM_ADDR usrWorkspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(KdaRecoverssm::CommitTiling);
    GET_TILING_DATA(data, tiling);
    if (data.workCount == 0) {
        return;
    }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    InitSocState();
#endif
    CommitKernel<KERNEL_MODE> op;
    op.Init(data, stateRef, correctionRef, convRef, keyRef, decayRef, stateIndices, commitLens, finalIndices, stateLens, boundaryCommit,
            boundaryIndices, boundaryLens, AscendC::GetUserWorkspace(usrWorkspace));
    op.Process();
}
