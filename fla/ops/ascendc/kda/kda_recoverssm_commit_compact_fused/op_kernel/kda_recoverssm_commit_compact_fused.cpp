#include "kernel_tiling/kernel_tiling.h"
#include "kda_recoverssm_commit_compact_fused_tiling.h"
#include "kda_recoverssm_commit_compact_fused_tiling_key.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/kda_recoverssm_commit_compact_fused.h"
#else
#include "kda_recoverssm_commit_compact_fused.h"
#endif

using namespace AscendC;
using namespace KdaRecoverssm;

template <uint32_t KERNEL_MODE>
__global__ __aicore__ void kda_recoverssm_commit_compact_fused(
    GM_ADDR initialStateBases, GM_ADDR correctionBases, GM_ADDR correctionBlockStrides, GM_ADDR convBases,
    GM_ADDR convBlockStrides, GM_ADDR convChannelStrides, GM_ADDR convTokenStrides, GM_ADDR initialStateRef,
    GM_ADDR correctionRef, GM_ADDR convStateRef, GM_ADDR k, GM_ADDR g, GM_ADDR stateIndices, GM_ADDR commitLens,
    GM_ADDR finalIndices, GM_ADDR boundaryIndices, GM_ADDR boundaryLens, GM_ADDR initial_state_out_out_,
    GM_ADDR conv_state_out_out_, GM_ADDR usrWorkspace, GM_ADDR tiling)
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
    op.Init(data, initialStateBases, correctionBases, correctionBlockStrides, convBases, convBlockStrides,
            convChannelStrides, convTokenStrides, k, g, stateIndices, commitLens, finalIndices, boundaryIndices,
            boundaryLens);
    op.Process();
}
