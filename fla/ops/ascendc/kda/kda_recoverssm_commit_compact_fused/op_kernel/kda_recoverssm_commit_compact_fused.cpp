// 编译时为 AIV 入口选择 A2/A3 或 A5 实现。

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

// 解析 tiling 数据并绑定张量列表描述符，然后启动对应架构的实现。
template <uint32_t KERNEL_MODE>
__global__ __aicore__ void kda_recoverssm_commit_compact_fused(
    GM_ADDR stateRef, GM_ADDR correctionRef, GM_ADDR convRef, GM_ADDR keyRef, GM_ADDR decayRef,
    GM_ADDR stateIndices, GM_ADDR commitLens, GM_ADDR finalIndices, GM_ADDR stateLens, GM_ADDR boundaryCommit,
    GM_ADDR boundaryIndices, GM_ADDR boundaryLens, GM_ADDR stateOut, GM_ADDR convOut, GM_ADDR usrWorkspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)usrWorkspace;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && !defined(ASCENDC_CPU_DEBUG)
    // Wave 0（5 路页表头 + 整核 ICache 预热）：与 GET_TILING_DATA 的 0.70 us 往返并行；ACLNN/Tiling 已保证输入非空。
    dc_preload(reinterpret_cast<__gm__ uint64_t *>(stateRef), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t *>(correctionRef), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t *>(convRef), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t *>(keyRef), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t *>(decayRef), 0);
    ICachePreLoad(7);
#endif
    REGISTER_TILING_DEFAULT(KdaRecoverssm::CommitTiling);
    GET_TILING_DATA(data, tiling);
    // 空缓存没有可提交的 token，避免在绑定页表后继续读取请求向量。
    if (data.cacheTokens == 0) {
        return;
    }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#if !defined(ASCENDC_CPU_DEBUG)
    // Wave 1（<= 7 MSHR）：与 InitSocState + CommitKernel 构造并行预取请求元数据向量。
    dc_preload(reinterpret_cast<__gm__ uint64_t *>(commitLens), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t *>(stateIndices), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t *>(finalIndices), 0);
    if (data.alignMode != 0) {
        dc_preload(reinterpret_cast<__gm__ uint64_t *>(stateLens), 0);
        dc_preload(reinterpret_cast<__gm__ uint64_t *>(boundaryCommit), 0);
        dc_preload(reinterpret_cast<__gm__ uint64_t *>(boundaryIndices), 0);
        dc_preload(reinterpret_cast<__gm__ uint64_t *>(boundaryLens), 0);
    }
#endif
    InitSocState();
#endif
    CommitKernel<KERNEL_MODE> op;
    op.Init(data, stateRef, correctionRef, convRef, keyRef, decayRef, stateIndices, commitLens, finalIndices, stateLens, boundaryCommit,
            boundaryIndices, boundaryLens);
    op.Process();
}
