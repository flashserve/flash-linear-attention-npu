#pragma once
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cmath>
#include <limits>
#include "securec.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/flashgdn_fwd_tiling_data.h"
#include "../../chunk_gdn_fwd/chunk_fwd_o/op_host/chunk_fwd_o_tiling_processor.h"
#include "../../chunk_gdn_fwd/chunk_fwd_h/op_host/chunk_fwd_h_tiling_processor.h"
#include "../../chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/op_kernel/arch22/chunk_gated_delta_rule_fwd_prepare_standalone_tiling.h"

namespace optiling {
namespace flashgdn_detail {
using FlashGdn::FlashGdnFwdTilingData;
using GdnUnifiedPrepare::StandaloneAdd;
using GdnUnifiedPrepare::StandaloneMul;

inline bool AppendRegion(uint64_t &end, uint64_t &offset, uint64_t bytes)
{
    uint64_t aligned = 0;
    if (!StandaloneAdd(bytes, 511, aligned)) return false;
    aligned = aligned / 512 * 512;
    offset = end;
    return StandaloneAdd(end, aligned, end);
}

// seqChunkCounts 由 ACLNN 从真实 host cu_seqlens 产生；totalChunks 是 slot7 的 pair 数。
// 三段均在同一次 MIX launch 的全部核上运行，workspace 按该核数计算。
inline bool BuildPlan(FlashGdnFwdTilingData &t, int64_t b, int64_t tokens, int64_t n,
                      int64_t hk, int64_t hv, bool packed, bool hasInitial, float scale,
                      uint32_t cubes, uint32_t vectors, uint64_t sys, const char *name,
                      const int64_t *seqChunkCounts = nullptr, int64_t seqCount = 0,
                      uint64_t totalChunks = 0, uint64_t tokenMajorMask = 0,
                      uint64_t chunkSize = FlashGdn::kChunkSize, uint64_t features = 0)
{
    using namespace FlashGdn::Features;
    t = {};
    if (b <= 0 || tokens <= 0 || n <= 0 || hk <= 0 || hv <= 0 || hv % hk ||
        (packed ? b != 1 : n != b) || !std::isfinite(scale) ||
        sys > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
    if (tokenMajorMask > 31 || (chunkSize != 32 && chunkSize != 64 && chunkSize != 128) ||
        (features & ~kAll) || ((features & kAllowNeg) && !(features & kSigmoid)) ||
        ((features & kBf16State) && !hasInitial) || ((features & kBias) && !(features & kGate))) return false;
    t.features = features;
    t.chunkSize = chunkSize;
    t.tokenMajorMask = tokenMajorMask;
    const uint32_t launchCores = std::min(cubes, vectors / 2);
    if (!launchCores || (launchCores < 2 && features != 0)) return false;

    const uint64_t bt = FlashGdn::kChunkSize;
    const uint64_t dim = FlashGdn::kHeadDim;
    const uint64_t chunksPerBatch = GdnUnifiedPrepare::CeilDiv(static_cast<uint64_t>(tokens), bt);
    uint64_t nt = chunksPerBatch;
    if (packed) {
        if (!seqChunkCounts || seqCount != n || !totalChunks) return false;
        uint64_t sum = 0;
        for (int64_t seq = 0; seq < seqCount; ++seq) {
            if (seqChunkCounts[seq] < 0 ||
                static_cast<uint64_t>(seqChunkCounts[seq]) > chunksPerBatch ||
                !StandaloneAdd(sum, static_cast<uint64_t>(seqChunkCounts[seq]), sum)) return false;
            if (seqChunkCounts[seq] == 0) t.hasEmptySequences = 1;
            // 逻辑块按序列重新起算；空段只占 HT，不占 h。
            if (!StandaloneAdd(t.publicChunks,
                               GdnUnifiedPrepare::CeilDiv(static_cast<uint64_t>(seqChunkCounts[seq]), chunkSize / bt),
                               t.publicChunks)) return false;
        }
        if (sum != totalChunks || sum < chunksPerBatch) return false;
        nt = totalChunks;
    } else if (seqCount != 0 || totalChunks != 0) {
        return false;
    } else {
        t.publicChunks = GdnUnifiedPrepare::CeilDiv(static_cast<uint64_t>(tokens), chunkSize);
    }

    uint64_t globalChunks = 0, headTasks = 0, chunkHeadTasks = 0;
    if (!StandaloneMul(b, nt, globalChunks) || !StandaloneMul(n, hv, headTasks) ||
        !StandaloneMul(globalChunks, hv, chunkHeadTasks)) return false;
    // 原生 H/O 的 token、head 和 task 游标为 uint32；预留其 ceil/轮转加法所需空间。
    const uint64_t counterMax = std::numeric_limits<uint32_t>::max();
    if (static_cast<uint64_t>(tokens) > counterMax - (bt - 1) ||
        headTasks > counterMax - launchCores ||
        chunkHeadTasks > counterMax - 2ULL * launchCores) return false;
    // A2 BSND 写回用 DataCopyExtParams 的 uint32 字节 dstStride 表示相邻 token 的 gap。
    if (static_cast<uint64_t>(hv - 1) > counterMax / (dim * sizeof(uint16_t))) return false;

    uint64_t rows = 0, vectorBytes = 0, uBytes = 0, gateBytes = 0, hBytes = 0, count = 0;
    if (!StandaloneMul(b, hv, rows) || !StandaloneMul(rows, tokens, rows) ||
        !StandaloneMul(rows, dim * sizeof(uint16_t), vectorBytes) ||
        !StandaloneMul(rows, dim * sizeof(float), uBytes) ||
        !StandaloneMul(rows, sizeof(float), gateBytes) ||
        !StandaloneMul(headTasks, dim * dim * sizeof(uint16_t), hBytes) ||
        !StandaloneAdd(hBytes, uBytes, hBytes) ||
        !StandaloneMul(b, hk, count) || !StandaloneMul(count, tokens, count) ||
        !StandaloneMul(count, dim * sizeof(uint16_t), count) ||
        !StandaloneMul(headTasks, dim * dim * sizeof(float), count)) return false;

    t.abiVersion = FlashGdn::kAbiVersion;
    t.batch = static_cast<uint64_t>(b);
    t.tokens = static_cast<uint64_t>(tokens);
    t.sequenceCount = static_cast<uint64_t>(n);
    t.keyHeads = static_cast<uint64_t>(hk);
    t.valueHeads = static_cast<uint64_t>(hv);
    t.isVarlen = packed;
    t.hasInitialState = hasInitial;
    t.cubeCores = launchCores;

    auto &prep = t.prepareTiling;
    if (!GdnUnifiedPrepare::MakeStandalonePlan(b, hk, hv, tokens, bt, dim, nt, packed,
                                              launchCores, 2ULL * launchCores, false, prep, true)) return false;
    // 独立 Prepare 会按 task 数缩核；融合 launch 的 GetBlockNum() 恒为 launchCores。
    const auto prepLayout = GdnUnifiedPrepare::MakeWorkspaceLayout(bt, dim, hv / hk, true);
    prep.cores = launchCores;
    if (!StandaloneMul(prepLayout.coreBytes, launchCores, prep.scratchBytes)) return false;
    // FlashGDN VectorSolve32的A使用core scratch内既有x双槽，无全域A区。
    prep.internalAOffset = 0;
    prep.internalABytes = 0;
    prep.userWorkspaceBytes = prep.scratchBytes;

    ChunkFwdHTilingContext hc{};
    hc.seqlen = tokens;
    hc.kNumHead = hk;
    hc.vNumHead = hv;
    hc.kHeadDim = hc.vHeadDim = dim;
    hc.shapeBatchDim = b;
    hc.hasCuSeqlens = packed;
    hc.cuSeqlensDim0 = packed ? n + 1 : 0;
    hc.useInitialState = hasInitial;
    hc.storeFinalState = true;
    hc.chunkSize = bt;
    hc.aicCoreNum = launchCores;
    // H 的 W/U/g 仍为原生 head-major 中间量；layout 仅描述它读取的原始 K。
    // actual ChunkFwdH 的 gated preload 和普通 arch22 Cube 都已有 BSND K 读路径。
    hc.layout = (tokenMajorMask & 2) ? GDN::FwdHLayout::BSND : GDN::FwdHLayout::BNSD;
    hc.gatedEligible = true;
    hc.spreadChainsAllowed = true;
    hc.seqChunkCounts = packed ? seqChunkCounts : nullptr;
    hc.seqCount = packed ? seqCount : 0;
    uint32_t hBlocks = 0;
    size_t hScratch = 0;
    ChunkFwdHTilingProcessor(hc).Process(t.hTiling, hBlocks, hScratch);
    // Keep the standalone H workspace reservation. The fused gated scheduler
    // consumes BT32 rows per slot and needs the real block length in its tiling.
    t.hTiling.chunkSize = bt;
    if (hBlocks != launchCores || t.hTiling.gatedEngine != 1) return false;
    // ABI11：hi/lo 各用 gated 的两槽 BT32 平面，复用独立 H 的四槽 BT64 预留。
    uint64_t vDecayPlaneBytes = 0, vDecayPairBytes = 0;
    if (!StandaloneMul(launchCores, 2 * bt * dim * sizeof(uint16_t), vDecayPlaneBytes) ||
        !StandaloneMul(vDecayPlaneBytes, 2, vDecayPairBytes) ||
        t.hTiling.vUpdateWorkspaceOffset < 0 ||
        t.hTiling.kDecayWorkspaceOffset < t.hTiling.vUpdateWorkspaceOffset ||
        static_cast<uint64_t>(t.hTiling.kDecayWorkspaceOffset - t.hTiling.vUpdateWorkspaceOffset) <
            vDecayPairBytes) return false;

    const gert::StorageShape q({b, hk, tokens, static_cast<int64_t>(dim)},
                               {b, hk, tokens, static_cast<int64_t>(dim)});
    const gert::StorageShape v({b, hv, tokens, static_cast<int64_t>(dim)},
                               {b, hv, tokens, static_cast<int64_t>(dim)});
    const gert::StorageShape h({b, static_cast<int64_t>(nt), hv, static_cast<int64_t>(dim), static_cast<int64_t>(dim)},
                               {b, static_cast<int64_t>(nt), hv, static_cast<int64_t>(dim), static_cast<int64_t>(dim)});
    const gert::StorageShape g({b, hv, tokens}, {b, hv, tokens});
    const gert::StorageShape cu({packed ? n + 1 : 0}, {packed ? n + 1 : 0});
    const gert::StorageShape indices({packed ? static_cast<int64_t>(2 * nt) : 0},
                                     {packed ? static_cast<int64_t>(2 * nt) : 0});
    ChunkFwdOTilingContext oc{};
    oc.nodeName = name;
    oc.qShape = oc.kShape = &q;
    oc.vShape = &v;
    oc.hShape = &h;
    oc.gShape = &g;
    oc.cuSeqlensShape = packed ? &cu : nullptr;
    oc.chunkOffsetsShape = packed ? &indices : nullptr;
    oc.scale = scale;
    oc.chunkSize = bt;
    oc.dataType = CHUNK_FWD_O_DTYPE_BF16;
    oc.gDataType = CHUNK_FWD_O_DTYPE_FP32;
    oc.outputLayout = GDN::kFusedA2BsndOutput;
    oc.aicCoreNum = launchCores;
    oc.isA2 = true;
    ChunkFwdOTilingProcessor op(oc, t.oTiling);
    if (op.Process() != ge::GRAPH_SUCCESS) return false;
    t.scratchBytes = std::max<uint64_t>({prep.userWorkspaceBytes, hScratch, op.GetWorkspaceSize()});

    uint64_t end = 0;
    uint64_t keyBytes = 0;
    if (!StandaloneMul(b, tokens, keyBytes) || !StandaloneMul(keyBytes, hk, keyBytes) ||
        !StandaloneMul(keyBytes, dim * sizeof(uint16_t), keyBytes)) return false;
    // QH 连续平面占 uBytes，后接每序列每头一个 BF16 初态/递推槽。
    // KK 和 QK 位于每核 scratch，两者都不需要借用 H。
    uint64_t qkBytes = 0;
    if (!StandaloneMul(rows, bt * sizeof(uint16_t), qkBytes)) return false;
    // Prepare 只有单一 QkvLayout 模板参数：K/V 同为 token-major 时原位走 layout1；
    // 混合布局走 layout0，仅把其中的 token-major K 或 V 补为 head-major。
    // H/O 继续使用原始 K，不能用 Prepare 的可选转换地址替代。
    const bool prepareTokenMajor = (tokenMajorMask & 6) == 6;
    if (!prepareTokenMajor && (tokenMajorMask & 2) &&
        !AppendRegion(end, t.kOffset, keyBytes)) return false;
    if (!prepareTokenMajor && (tokenMajorMask & 4) &&
        !AppendRegion(end, t.vOffset, vectorBytes)) return false;
    const bool loadGatesInPrepare = (tokenMajorMask & 30) == 30 || tokenMajorMask == 24;
    if (!loadGatesInPrepare && (tokenMajorMask & 8) && !AppendRegion(end, t.rawGOffset, gateBytes)) return false;
    // 原始 token-major beta 在 Prepare 直接转换或随入参预处理转换，
    // 两种情况都为 H 保留同一份 FP32 head-major 数据。
    if ((tokenMajorMask & 16) && !AppendRegion(end, t.betaOffset, gateBytes)) return false;
    if (!AppendRegion(end, t.qkRawOffset, qkBytes) ||
        !AppendRegion(end, t.gCumsumOffset, gateBytes) ||
        !AppendRegion(end, t.wOffset, vectorBytes) || !AppendRegion(end, t.uOffset, uBytes) ||
        !AppendRegion(end, t.hOffset, hBytes) ||
        !AppendRegion(end, t.scratchOffset, t.scratchBytes)) return false;
    // W 和 Vnew 都是连续 BF16 [B,Hv,T,128]。WH 读完本块 W 才发布 cube1Done；
    // 同一块 V1 等该事件后写入 Vnew，此后 O 只读 Vnew。
    t.vNewOffset = t.wOffset;
    t.aOffset = 0; // 未分配全域A，device仅使用真实私有x槽。
    // 正式流水独占整片 workspace。分数按序列起点与共享的 K 头排布。
    uint64_t scoresBytes = 0, streamBytes = 0;
    // 与 Stream32::Setup 的任务预算一致，每条递推流保留八个独立槽。
    const uint32_t scores = (launchCores + 4) / 5;
    uint32_t states = launchCores - scores;
    if (scores >= 4 && states * 5 == launchCores * 4 && states % 2 == 0 && headTasks >= states + 2 &&
        2ULL * (t.valueHeads / t.keyHeads) * (scores - 2) > states + 2) states += 2;
    const uint64_t rings = states * 8ULL;
    if (!StandaloneMul(t.batch * t.tokens / 32 + t.sequenceCount, t.keyHeads, scoresBytes) ||
        !StandaloneMul(scoresBytes, 8192 + 128, scoresBytes) ||
        !StandaloneAdd(scoresBytes, rings * (49152 + 3 * 128) + 32768 + 2048, streamBytes) ||
        !StandaloneAdd(streamBytes, hasInitial ? headTasks * 32768 : 0, streamBytes)) return false;
    // 与 Run 选择同一路径。多核完整流水不访问串行三阶段的全域缓冲。
    if (t.stageLimit == 0 && t.cubeCores > 1) end = streamBytes;
    t.streamBytes = end;
    if ((features & kNorm) && !(features & kKeep) &&
        (!AppendRegion(end, t.normQOffset, keyBytes) || !AppendRegion(end, t.normKOffset, keyBytes))) return false;
    if ((features & kGate) && !AppendRegion(end, t.gateOffset, gateBytes)) return false;
    if (features & (kVFirst | kBf16State)) {
        uint64_t bytes = 0;
        if (!StandaloneMul(headTasks, dim * dim * sizeof(float), bytes) ||
            (hasInitial && !AppendRegion(end, t.seedKvOffset, bytes)) ||
            (!(features & kNoFinal) && !AppendRegion(end, t.finalKvOffset, bytes))) return false;
    }
    // 审核公开 h 的字节地址范围，避免将可乘的元素个数误认为可乘的字节数。
    if ((features & kHistory) &&
        (!StandaloneMul(b, t.publicChunks, count) || !StandaloneMul(count, hv, count) ||
         !StandaloneMul(count, dim * dim * sizeof(uint16_t), count) || count > INT64_MAX)) return false;
    t.userWorkspaceBytes = end;
    uint64_t totalWorkspace = 0;
    return StandaloneAdd(sys, end, totalWorkspace) && totalWorkspace <= std::numeric_limits<size_t>::max();
}
} // namespace flashgdn_detail
} // namespace optiling
