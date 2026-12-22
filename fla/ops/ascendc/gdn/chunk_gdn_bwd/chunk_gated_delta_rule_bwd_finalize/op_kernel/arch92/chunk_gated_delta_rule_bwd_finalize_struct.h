#ifndef CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_ARCH92_STRUCT_H
#define CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_ARCH92_STRUCT_H

#include <cstdint>

#ifndef TORCH_MODE
#include "ascendc/host_api/tiling/template_argument.h"
#endif

namespace GDN::FinalizeArch92 {

// Two [64,128] FP32 gradients per core and HV parity.
constexpr int64_t GVA_ACC_CORE_BYTES = 2 * 64 * 128 * sizeof(float);

#define TPL_BF16 10
#define TPL_FP32 30

#ifndef TORCH_MODE
// Stage 0 主张量只支持 BF16，g/beta 使用相同的 BF16 或 FP32 dtype。
// 两个独立 backward 开关进入 TilingKey，使无效输入搬运和 VF 指令在编译期裁掉。
ASCENDC_TPL_ARGS_DECL(ChunkGatedDeltaRuleBwdFinalize,
    ASCENDC_TPL_DTYPE_DECL(D_T_Q, TPL_BF16),
    ASCENDC_TPL_DTYPE_DECL(D_T_G, TPL_BF16, TPL_FP32),
    ASCENDC_TPL_BOOL_DECL(USE_QK_L2NORM, 0, 1),
    ASCENDC_TPL_BOOL_DECL(USE_BETA_SIGMOID, 0, 1),
    ASCENDC_TPL_BOOL_DECL(USE_EXP2, 0, 1),
);

#define FINALIZE_ARCH92_TPL_SEL_ONE(Q, G, USE_QK_L2NORM_VALUE, USE_BETA_SIGMOID_VALUE, USE_EXP2_VALUE) \
    ASCENDC_TPL_ARGS_SEL( \
        ASCENDC_TPL_DTYPE_SEL(D_T_Q, Q), \
        ASCENDC_TPL_DTYPE_SEL(D_T_G, G), \
        ASCENDC_TPL_BOOL_SEL(USE_QK_L2NORM, USE_QK_L2NORM_VALUE), \
        ASCENDC_TPL_BOOL_SEL(USE_BETA_SIGMOID, USE_BETA_SIGMOID_VALUE), \
        ASCENDC_TPL_BOOL_SEL(USE_EXP2, USE_EXP2_VALUE), \
    )

#define FINALIZE_ARCH92_TPL_SEL_FOR_DTYPE(Q, G) \
    FINALIZE_ARCH92_TPL_SEL_ONE(Q, G, 0, 0, 0), \
    FINALIZE_ARCH92_TPL_SEL_ONE(Q, G, 0, 0, 1), \
    FINALIZE_ARCH92_TPL_SEL_ONE(Q, G, 0, 1, 0), \
    FINALIZE_ARCH92_TPL_SEL_ONE(Q, G, 0, 1, 1), \
    FINALIZE_ARCH92_TPL_SEL_ONE(Q, G, 1, 0, 0), \
    FINALIZE_ARCH92_TPL_SEL_ONE(Q, G, 1, 0, 1), \
    FINALIZE_ARCH92_TPL_SEL_ONE(Q, G, 1, 1, 0), \
    FINALIZE_ARCH92_TPL_SEL_ONE(Q, G, 1, 1, 1)

ASCENDC_TPL_SEL(
    // g/beta 共用 dtype 模板参数，三个开关独立组合，共 16 个实例。
    FINALIZE_ARCH92_TPL_SEL_FOR_DTYPE(TPL_BF16, TPL_BF16),
    FINALIZE_ARCH92_TPL_SEL_FOR_DTYPE(TPL_BF16, TPL_FP32),
);

#undef FINALIZE_ARCH92_TPL_SEL_FOR_DTYPE
#undef FINALIZE_ARCH92_TPL_SEL_ONE
#endif

// Runtime layout codes shared by this operator's host and kernels.
namespace FinalizeLayout {
enum Layout : int64_t {
    BNSD = 0,
    BSND = 1,
};
} // namespace FinalizeLayout

struct ChunkGatedDeltaRuleBwdFinalizeTilingData {
    // 输入逻辑 shape。K、V、chunkSize 分别从 q、v、A 的 shape 推导；
    // 即使当前实现只支持 K=128、V=128、chunkSize=64，也必须作为运行时 tiling 数据传入。
    int64_t B;
    int64_t HK;
    int64_t HV;
    int64_t T;
    int64_t K;
    int64_t V;
    int64_t chunkSize;

    // chunk 调度信息。逻辑任务是 (chunk, headGroup)，不按行拆分 head。
    // isVariable 在运行时选择定长或变长 offset 计算，不进入 TilingKey。
    // Dense: chunks per sequence. Varlen: 0=generic, >0=canonical
    // equal-length sequences, -1=canonical aligned packed chunks.
    // <=-2 packs up to three 20-bit prefix lengths for <=4 canonical sequences;
    // the final sequence length is T minus the decoded prefix lengths.
    int64_t chunkNumForT;
    int64_t totalChunkNum;
    int64_t taskNum;
    int64_t seqNum;
    int64_t isVariable;
    int64_t stateVFirst;

    // Split G=2..4 may use taskGroupSize=1 and headGroupNum=HV.
    // G<=3: taskGroupSize 是不超过 3 的 GVA 整数倍，组内 HK 完整。
    // G>=4: 每个任务承包一个 HK，taskGroupSize=3 是物理窗口宽度。
    // headGroupNum 是每个 chunk 的 HV 方向逻辑任务数。
    int64_t headRatio;
    int64_t taskGroupSize;
    int64_t headGroupNum;

    float scale;
    // Runtime public Q/K/V layout shared by the host and arch92 kernel.
    int64_t layout;
};

} // namespace GDN::FinalizeArch92

#endif
