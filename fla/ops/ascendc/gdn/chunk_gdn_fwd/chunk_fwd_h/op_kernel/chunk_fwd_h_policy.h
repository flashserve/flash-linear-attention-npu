/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#ifndef CHUNK_FWD_H_POLICY_H
#define CHUNK_FWD_H_POLICY_H

#include "chunk_fwd_h_struct.h"

#include <cstdint>
#include "chunk_fwd_h_cp_plan.h"

#include "kernel_operator.h"

namespace GDN {

enum class FwdHGateMode : uint8_t {
    SCALAR_G = 0,
    KEY_GK = 1,
};

template <FwdHGateMode GATE_MODE_, bool USE_EXP2_, bool STATE_FP32_, bool STORE_FINAL_,
          bool DENSE_T16_ = false>
struct FwdHCompilePolicy {
    static constexpr FwdHGateMode GATE_MODE = GATE_MODE_;
    static constexpr bool USE_EXP2 = USE_EXP2_;
    static constexpr bool STATE_FP32 = STATE_FP32_;
    // O4：storeFinalState 提为编译期维（host tiling key 与运行时 attr 同源，值恒等）。
    // =true 时 S1 的 WRITE_RIGHT 恒真——WRITE_RIGHT=false 实例族整体消失、
    // storeFinalState 运行时读全部常量折叠（A2 模板收敛同路线，热段 span 缩小）。
    static constexpr bool STORE_FINAL = STORE_FINAL_;
    // T16：dense 专用 TILE_ROWS=16 布局（host tiling key 依 isVariedLen==0 且
    // 每 unit ≤2 head 才选 1；AIV 单 slot 大缓冲，per-tile 开销减半）。仅 arch22；
    // 变长/多 head-per-unit 路径恒 0，行为与既有二进制一致。
    static constexpr bool DENSE_T16 = DENSE_T16_;
};

constexpr uint32_t FWD_H_CHUNK = 64;
constexpr uint32_t FWD_H_K = 128;
constexpr uint32_t FWD_H_V = 128;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
constexpr uint32_t FWD_H_AIC_HEAD_SLOTS = 2;
constexpr uint32_t FWD_H_AIV_COUNT = 1;
constexpr uint32_t FWD_H_WORKSPACE_HEAD_SLOTS = 2 * FWD_H_AIC_HEAD_SLOTS;
#else
constexpr uint32_t FWD_H_AIC_HEAD_SLOTS = 4;
constexpr uint32_t FWD_H_AIV_COUNT = 2;
constexpr uint32_t FWD_H_WORKSPACE_HEAD_SLOTS = FWD_H_AIC_HEAD_SLOTS;
#endif
constexpr uint32_t FWD_H_AIV_HEAD_SLOTS = 2;
constexpr uint32_t FWD_H_FLAG_SUBBLOCK_STRIDE = 16;
// P1 varlen 均衡分区：per-core 任务边界表容量（与 host 侧 tiling 数组字段同宽；
// 超容量回退均分，见 chunk_fwd_h_struct.h）
constexpr uint32_t FWD_H_MAX_CORE_BOUNDS = 32;

constexpr uint32_t FWD_H_TOKEN_MATRIX_BF16_BYTES = FWD_H_CHUNK * FWD_H_V * sizeof(bfloat16_t);
constexpr uint32_t FWD_H_TOKEN_MATRIX_FP32_BYTES = FWD_H_CHUNK * FWD_H_V * sizeof(float);
constexpr uint32_t FWD_H_STATE_BF16_BYTES = FWD_H_K * FWD_H_V * sizeof(bfloat16_t);
constexpr uint32_t FWD_H_STATE_FP32_BYTES = FWD_H_K * FWD_H_V * sizeof(float);

// AIC L1 固定布局。四个 W、四个 H/right、四个 kg 槽都按 roundHead 绑定，round 内不复用。
constexpr uint32_t FWD_H_L1_W_BASE = 0;
constexpr uint32_t FWD_H_L1_W_SLOT_BYTES = 16 * 1024;
constexpr uint32_t FWD_H_L1_H_RIGHT_BASE = 128 * 1024;
constexpr uint32_t FWD_H_L1_H_RIGHT_SLOT_BYTES = 32 * 1024;
constexpr uint32_t FWD_H_L1_KG_BASE = 256 * 1024;
constexpr uint32_t FWD_H_L1_KG_SLOT_BYTES = 16 * 1024;
constexpr uint32_t FWD_H_L1_USED_BYTES = 320 * 1024;

// 每个 AIV 的两个 local slot 固定为 64 KiB。P 使用低 32 KiB，Stage1 可在高 32 KiB
// 生成 BF16 右操作数；D 使用完整 64 KiB。
constexpr uint32_t FWD_H_UB_LOCAL_SLOT_BYTES = 64 * 1024;
constexpr uint32_t FWD_H_UB_LOCAL0_BASE = 0;
constexpr uint32_t FWD_H_UB_LOCAL1_BASE = 64 * 1024;
constexpr uint32_t FWD_H_UB_BF16_STATE_BASE = 128 * 1024;
constexpr uint32_t FWD_H_UB_FP32_STATE_BASE = 128 * 1024;
constexpr uint32_t FWD_H_UB_BF16_WORK_BASE = 192 * 1024;
constexpr uint32_t FWD_H_UB_GATE_BASE = 224 * 1024;
constexpr uint32_t FWD_H_UB_SHARE_BASE = 226 * 1024;

// ready/free 使用同一 ID 的双向计数器，且复用前必须由上一代 wait 消费。
// 目标 CANN 9.1 的 A5 mode=0x4 仅支持 AIV 本地 ID 0..10；AIC 侧通过 16-ID
// 步长选择 AIV0/AIV1。各协议使用互不重叠的本地 ID，最大 ID 为 8。
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
constexpr uint32_t FWD_H_AIV_FLAG_STRIDE = 16;
#else
constexpr uint32_t FWD_H_AIV_FLAG_STRIDE = 0;
#endif
constexpr uint32_t FWD_H_P_FREE_FLAG = 0;
constexpr uint32_t FWD_H_P_READY_FLAG = 0;
constexpr uint32_t FWD_H_D_FREE_FLAG = 2;
constexpr uint32_t FWD_H_D_READY_FLAG = 2;
constexpr uint32_t FWD_H_RIGHT_FREE_FLAG = 4;
constexpr uint32_t FWD_H_RIGHT_READY_FLAG = 4;
constexpr uint32_t FWD_H_H_READY_FLAG = 6;
constexpr uint32_t FWD_H_ROUND_DONE_FLAG = 8;
constexpr uint32_t FWD_H_ROUND_ACK_FLAG = 8;

struct FwdHSequenceSpan {
    uint32_t sequence = 0;
    uint32_t physicalBatch = 0;
    uint32_t tokenBegin = 0;
    uint32_t length = 0;
    uint32_t chunkPrefix = 0;
    uint32_t chunkCount = 0;
    uint32_t totalChunks = 0;
};

struct FwdHChunkSpan {
    uint32_t chunk = 0;
    uint32_t globalChunk = 0;
    uint32_t tokenBegin = 0;
    uint32_t validTokens = 0;
    bool first = false;
    bool last = false;
};

struct FwdHHeadBinding {
    uint32_t hv = 0;
    uint32_t kh = 0;
    uint8_t roundHead = 0;
    uint8_t kgSlot = 0;
    uint8_t aiv = 0;
    uint8_t localSlot = 0;
};

struct FwdHKgBinding {
    uint32_t kh = 0;
    uint8_t slot = 0;
    uint8_t firstConsumer = 0;
    uint8_t lastConsumer = 0;
    uint8_t reserved = 0;
};

struct FwdHHeadRoundPlan {
    uint8_t activeHeadCount = 0;
    uint8_t requiredKhCount = 0;
    FwdHHeadBinding heads[FWD_H_AIC_HEAD_SLOTS]{};
};

struct FwdHWorkUnit {
    FwdHSequenceSpan sequence{};
    FwdHHeadRoundPlan headRound{};
};

struct FwdHCoreHeadRange {
    uint32_t begin = 0;
    uint32_t end = 0;
};

struct FwdHWorkspace {
    __gm__ uint8_t *base = nullptr;
    int64_t pOffset = 0;
    int64_t rightOffset = 0;
    int64_t stateOffset = 0;
    int64_t dOffset = 0;
};

// Kernel 入口一次性从 GM tiling 读取这些标量，后续调度和各 stage 只访问寄存器/栈上的副本。
struct FwdHRuntimeTiling {
    uint32_t batch = 0;
    uint32_t seqlen = 0;
    uint32_t kNumHead = 0;
    uint32_t vNumHead = 0;
    uint32_t kHeadDim = 0;
    uint32_t vHeadDim = 0;
    uint32_t chunkSize = 0;
    uint32_t shapeBatch = 0;
    uint32_t tokenBatch = 0;
    uint64_t vWorkspaceOffset = 0;
    uint64_t vUpdateWorkspaceOffset = 0;
    uint64_t kDecayWorkspaceOffset = 0;
    uint64_t hWorkspaceOffset = 0;
    bool useInitialState = false;
    bool storeFinalState = false;
    bool isVariedLen = false;
    int64_t layout = GDN::FwdHLayout::BNSD;
    // P1：host 注入的均衡分区表（varlen）。coreBoundCount=0 表示无表，走均分。
    // 表本体留在 GM tiling data 内（不拷入 kernel 栈——260B 结构体膨胀曾致
    // AIV 指令缓冲等待 +48us 的代码足迹税），此处仅持 GM 指针，每核读 2 个字。
    uint32_t coreBoundCount = 0;
    const __gm__ int64_t *coreBoundsGm = nullptr;
    // gated 引擎启用位（host gatedEligible 落盘，kernel 入口拷贝）：
    // RunFwdHGatedDispatch 的充分条件——0 时本实例即便编译期具备 gated 能力
    // 也降级通用路径，保证 kernel 分派与 host 资源形状（blockDim/workspace）
    // 恒一致。
    uint32_t gatedEngine = 0;
    bool cpReplay=false, cpBoundaryUpdate=false;
    uint32_t cpSummaryPass=0;
    uint32_t cpSegment=0;
    FwdHCpPlan cpPlan{};
    GM_ADDR cpInitial=nullptr;

};

struct FwdHKernelArgs {
    GM_ADDR k = nullptr;
    GM_ADDR w = nullptr;
    GM_ADDR u = nullptr;
    GM_ADDR g = nullptr;
    GM_ADDR gk = nullptr;
    GM_ADDR initialState = nullptr;
    GM_ADDR cuSeqlens = nullptr;
    GM_ADDR chunkIndices = nullptr;
    GM_ADDR h = nullptr;
    GM_ADDR vNew = nullptr;
    GM_ADDR finalState = nullptr;
    GM_ADDR workspace = nullptr;
    FwdHRuntimeTiling tiling{};
};

// A5 mode=0x4 按 subblock stride 选择配对 AIV；A2/A3 mode=0x2 是 AIC:2*AIV
// 集合同步，同一 localSlot 的两个 AIV 必须使用同一 ID。
__aicore__ inline uint32_t FwdHAicPeerFlag(uint32_t base, uint32_t localSlot, uint32_t aiv)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
    return base + localSlot + aiv * FWD_H_AIV_FLAG_STRIDE;
#else
    (void)aiv;
    return base + localSlot;
#endif
}

// AIV 侧已经处于具体 subblock；两种架构都按 localSlot 选择本地 ID。A2/A3 的
// 两个 subblock 必须各自执行同一 ID 的 wait/set，缺失 head 的 subblock 也做 dummy 同步。
__aicore__ inline uint32_t FwdHAivLocalFlag(uint32_t base, uint32_t localSlot)
{
    return base + localSlot;
}

__aicore__ inline uint32_t FwdHLocalSlotBase(uint32_t localSlot)
{
    return localSlot == 0 ? FWD_H_UB_LOCAL0_BASE : FWD_H_UB_LOCAL1_BASE;
}

__aicore__ inline uint32_t FwdHAivHeadCount(uint32_t activeHeadCount, uint32_t aiv)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
    (void)aiv;
    return activeHeadCount;
#else
    return activeHeadCount > aiv ? (activeHeadCount - aiv + 1) / 2 : 0;
#endif
}

__aicore__ inline uint32_t FwdHMode2PairCount(uint32_t activeHeadCount)
{
    return (activeHeadCount + 1U) / 2U;
}

__aicore__ inline bool FwdHMode2PairHasHead(uint32_t activeHeadCount, uint32_t pairSlot,
                                           uint32_t aiv)
{
    return pairSlot * 2U + aiv < activeHeadCount;
}

__aicore__ inline uint64_t FwdHCoreSlotOffset(uint32_t core, uint32_t slot, uint32_t slotElements)
{
    return (static_cast<uint64_t>(core) * FWD_H_WORKSPACE_HEAD_SLOTS + slot) * slotElements;
}

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
namespace FwdHArch92 {
constexpr uint32_t HEADS = 2;
constexpr uint32_t BANKS = 2;
constexpr uint32_t PD_BASE = 0;
constexpr uint32_t STATE_BASE = 128 * 1024;
constexpr uint32_t INPUT_BASE = 256 * 1024;
constexpr uint32_t RIGHT_BASE = 288 * 1024;
constexpr uint32_t GATE_BASE = 320 * 1024;
constexpr uint32_t ALPHA_BASE = 321 * 1024;
constexpr uint32_t UB_USED = ALPHA_BASE + BANKS * HEADS * 32;
constexpr uint32_t L1_BANK_BYTES = 160 * 1024;
constexpr uint32_t L1_W_BASE = 0;
constexpr uint32_t L1_H_BASE = 32 * 1024;
constexpr uint32_t L1_RIGHT_BASE = 96 * 1024;
constexpr uint32_t L1_K_BASE = 128 * 1024;

constexpr uint32_t P_FLAG = 0;
constexpr uint32_t D_FLAG = 2;
constexpr uint32_t RIGHT_FLAG = 4;
constexpr uint32_t H_FLAG = 8;
constexpr uint32_t ROUND_FLAG = 10;

__aicore__ inline uint32_t BankSlot(uint32_t chunk, uint32_t head)
{
    return (chunk & 1U) * HEADS + head;
}

__aicore__ inline uint64_t RightOffset(uint32_t core, uint32_t chunk, uint32_t head)
{
    return FwdHCoreSlotOffset(core, BankSlot(chunk, head), FWD_H_CHUNK * FWD_H_V);
}

__aicore__ inline AscendC::LocalTensor<uint8_t> UbBuffer()
{
    return AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECCALC, 0, UB_USED);
}
} // namespace FwdHArch92
#endif

} // namespace GDN

#endif // CHUNK_FWD_H_POLICY_H
