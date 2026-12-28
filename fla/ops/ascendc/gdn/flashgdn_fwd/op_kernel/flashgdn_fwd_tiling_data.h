// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// BSD-3-Clause. 整域原生 Prepare -> actual ChunkFwdH -> ChunkFwdO 的 host/device 合同。
#ifndef FLA_FLASHGDN_FWD_TILING_DATA_H
#define FLA_FLASHGDN_FWD_TILING_DATA_H

#include <cstddef>
#include <cstdint>
#include "flashgdn_fwd_chunk_size.h"
#include "flashgdn_feature_flags.h"
#include "flashgdn_fwd_dependency.h"
#include FLA_FLASHGDN_DEPENDENCY(chunk_gated_delta_rule_fwd_prepare/op_kernel/arch22/chunk_gated_delta_rule_fwd_prepare_standalone_tiling.h)
#include FLA_FLASHGDN_DEPENDENCY(chunk_fwd_h/op_kernel/chunk_fwd_h_struct.h)
#include FLA_FLASHGDN_DEPENDENCY(chunk_fwd_o/op_kernel/chunk_fwd_o_struct.h)

namespace FlashGdn {

constexpr uint64_t kAbiVersion = 12;

constexpr uint64_t kHeadDim = 128;

// 内部输入为连续 BNSD/BHT；packed 的物理 B=1，逻辑序列数为 sequenceCount。
// cu 为真实原生 CU；indices 为连续 int64 [prepareTiling.nt,2]，每项为 sequence/local chunk。
struct FlashGdnFwdTilingData {
    uint64_t abiVersion;
    uint64_t batch;
    uint64_t tokens;
    uint64_t sequenceCount;
    uint64_t keyHeads;
    uint64_t valueHeads;
    uint64_t isVarlen;
    uint64_t hasInitialState;
    uint64_t cubeCores;
    uint64_t stageLimit;         // 0=完整；1=Prepare 后；2=H 后，仅供组件诊断。

    // 相对于 GetUserWorkspace(workspace)，按 512 字节对齐；不设置 200M 容量上限。
    uint64_t gCumsumOffset;
    uint64_t aOffset;            // 内部 A 的实际地址；outputA=false 时位于共享 scratch。
    uint64_t wOffset;
    uint64_t uOffset;            // FP32 [B,Hv,T,128]；H V1 补回 beta*V 的对角舍入差。
    uint64_t hOffset;            // BF16 [B,nt,Hv,128,128]；packed nt 为真实 sum(ceil(length/32))。
    uint64_t vNewOffset;
    uint64_t scratchOffset;      // 三阶段串行复用，容量取各自 scratch 的最大值。
    uint64_t scratchBytes;
    uint64_t userWorkspaceBytes;
    uint64_t hasEmptySequences;  // host 对 packed counts 单次求得；普通路径无需额外扫描 CU。

    uint64_t tokenMajorMask;
    // 原 Q 保持物理直读，复用旧打包路径的 Q 偏移字段，保持 ABI11 布局。
    union {
        uint64_t qOffset;
        uint64_t qkRawOffset;     // BF16 [B,Hv,T,BT]，Prepare 产生的掩码后矩阵。
    };
    uint64_t kOffset, vOffset, rawGOffset, betaOffset;

    // 各阶段保留真实 B/N/T/H，均按 cubeCores 个实际 AIC 配套资源。
    // 原生阶段内部的 workspace offset 相对于 scratchOffset。
    GdnUnifiedPrepare::StandaloneTiling prepareTiling;
    ChunkFwdHPlainTilingData hTiling;
    GDN::ChunkFwdOTilingData oTiling;

    // ABI12：原有流水独占 [0,streamBytes)，特性缓冲从其后分配。
    uint64_t features, chunkSize, publicChunks, streamBytes;
    uint64_t normQOffset, normKOffset, gateOffset, seedKvOffset, finalKvOffset;
};

static_assert(offsetof(FlashGdnFwdTilingData, prepareTiling) == 26 * sizeof(uint64_t),
              "ABI11 metadata consists of twenty-six uint64 fields before native tilings");

static_assert(offsetof(FlashGdnFwdTilingData, hTiling) % 8 == 0,
              "H tiling must retain its native alignment");
static_assert(offsetof(FlashGdnFwdTilingData, oTiling) % 8 == 0,
              "O tiling must retain its native alignment");

} // namespace FlashGdn
#endif
