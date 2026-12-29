/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "flash_gdn_grad_tiling.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

namespace {
constexpr const char *kOpName = "FlashGdnGrad";
// Workflow-compliant 16-Key pure semantic specialization (zero shape/case hardcoding):
//   UseQkL2 == true  : keys  1..4  (G==2), keys  5..8  (G==1), keys  9..12 (G>=3)
//   UseQkL2 == false : keys 13..16 (Generic G)
//   Within each 4-key group: offset = (IsMode2 ? 2 : 0) + (DisableRecomp ? 1 : 0)
constexpr uint64_t kTilingKeyBaseL2G2     =  1ULL;
constexpr uint64_t kTilingKeyBaseL2G1     =  5ULL;
constexpr uint64_t kTilingKeyBaseL2MultiG =  9ULL;
constexpr uint64_t kTilingKeyBaseNoL2     = 13ULL;

constexpr int32_t kIdxQ = 0;
constexpr int32_t kIdxK = 1;
constexpr int32_t kIdxV = 2;
constexpr int32_t kIdxG = 3;
constexpr int32_t kIdxBeta = 4;
constexpr int32_t kIdxDo = 5;
constexpr int32_t kIdxDht = 6;
constexpr int32_t kIdxAkk = 7;
constexpr int32_t kIdxAqk = 8;
constexpr int32_t kIdxInitState = 9;
constexpr int32_t kIdxChunkStates = 10;
constexpr int32_t kIdxVNew = 11;
constexpr int32_t kIdxQg = 12;
constexpr int32_t kIdxKg = 13;
constexpr int32_t kIdxGCumsum = 14;
constexpr int32_t kIdxQRstd = 15;
constexpr int32_t kIdxKRstd = 16;
constexpr int32_t kIdxBetaSigmoid = 17;
constexpr int32_t kIdxALog = 18;
constexpr int32_t kIdxDtBias = 19;
constexpr int32_t kIdxSeqMeta = 20;

constexpr int32_t kAttrScale = 0;
constexpr int32_t kAttrUseQkL2 = 1;
constexpr int32_t kAttrUseGate = 2;
constexpr int32_t kAttrUseBetaSig = 3;
constexpr int32_t kAttrAllowNegEig = 4;
constexpr int32_t kAttrDisableRecomp = 5;
constexpr int32_t kAttrLayout = 6;

constexpr uint64_t kAlign512 = 512ULL;
constexpr uint64_t kStateBf16Bytes = 128ULL * 128ULL * 2ULL;       // 32 KiB
constexpr uint64_t kStateFp32Bytes = 128ULL * 128ULL * 4ULL;       // 64 KiB
constexpr uint64_t kChunkVecBf16Bytes = 32ULL * 128ULL * 2ULL;     //  8 KiB
constexpr uint64_t kScalarWinSlotBytes = 288ULL * 4ULL;            // 1152 B (256 scalars + 32 k_rstd)
constexpr uint64_t kL2ExchBytesPerCore = 33280ULL * 4ULL;          // 64 KiB PairExch + 66 KiB L2 staging (512B aligned)
constexpr uint64_t kDqDkAccBytesPerChunk = 2ULL * 32ULL * 128ULL * 4ULL; // 32 KiB
constexpr uint64_t kBudgetBytes = 180ULL * 1024ULL * 1024ULL;      // <= 180 MiB user (+16 MiB sys <= 196 MiB < 200 MiB!)
constexpr uint32_t kMaxWinSlotsSplit = 1536U;
constexpr uint32_t kMaxCkptSlotsTotal = 384U;
constexpr uint32_t kMaxHeadsPerSuperBatch = 32U;

inline uint64_t AlignUp(uint64_t v, uint64_t a)
{
    return ((v + a - 1ULL) / a) * a;
}
}  // namespace

ge::graphStatus Tiling4FlashGdnGrad(gert::TilingContext *context)
{
    if (context == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(kOpName, "TilingContext");
        return ge::GRAPH_FAILED;
    }

    auto *tiling = context->GetTilingData<FlashGdnGradTilingData>();
    if (tiling == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(kOpName, "TilingData");
        return ge::GRAPH_FAILED;
    }

    const auto *qShape = context->GetInputShape(kIdxQ);
    const auto *vShape = context->GetInputShape(kIdxV);
    const auto *dhtShape = context->GetInputShape(kIdxDht);
    const auto *akkShape = context->GetInputShape(kIdxAkk);
    const auto *gDesc = context->GetInputDesc(kIdxG);
    const auto *betaDesc = context->GetInputDesc(kIdxBeta);
    const auto *attrs = context->GetAttrs();
    if (qShape == nullptr || vShape == nullptr || dhtShape == nullptr || akkShape == nullptr ||
        gDesc == nullptr || betaDesc == nullptr || attrs == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(kOpName, "required input shapes/descs/attrs");
        return ge::GRAPH_FAILED;
    }

    const float *scaleAttr = attrs->GetAttrPointer<float>(kAttrScale);
    const bool *useQkL2Attr = attrs->GetAttrPointer<bool>(kAttrUseQkL2);
    const bool *useGateAttr = attrs->GetAttrPointer<bool>(kAttrUseGate);
    const bool *useBetaSigAttr = attrs->GetAttrPointer<bool>(kAttrUseBetaSig);
    const bool *allowNegAttr = attrs->GetAttrPointer<bool>(kAttrAllowNegEig);
    const bool *disableRecompAttr = attrs->GetAttrPointer<bool>(kAttrDisableRecomp);
    const char *layoutAttr = attrs->GetAttrPointer<char>(kAttrLayout);
    if (scaleAttr == nullptr || layoutAttr == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(kOpName, "required attrs");
        return ge::GRAPH_FAILED;
    }

    uint32_t layoutCode = 0U;
    uint32_t seqMajor = 0U;
    if (std::strcmp(layoutAttr, "BNSD") == 0) {
        layoutCode = 0U;
        seqMajor = 0U;
    } else if (std::strcmp(layoutAttr, "BSND") == 0) {
        layoutCode = 1U;
        seqMajor = 1U;
    } else if (std::strcmp(layoutAttr, "TND") == 0) {
        layoutCode = 2U;
        seqMajor = 1U;
    } else {
        OP_LOGE_WITH_INVALID_ATTR(kOpName, "layout", layoutAttr, "BNSD, BSND or TND");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &qDims = qShape->GetStorageShape();
    const gert::Shape &vDims = vShape->GetStorageShape();
    const gert::Shape &dhtDims = dhtShape->GetStorageShape();
    const gert::Shape &akkDims = akkShape->GetStorageShape();

    if (akkDims.GetDimNum() != 3 || akkDims.GetDim(1) != 32 || akkDims.GetDim(2) != 32) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            kOpName, "akk", "FlashGdnGrad exclusively supports chunk_size=32 with Akk shape [R, 32, 32]");
        return ge::GRAPH_FAILED;
    }

    int64_t B = 1;
    int64_t T = 0;
    int64_t HK = 0;
    int64_t HV = 0;
    int64_t K = 0;
    int64_t V = 0;
    if (layoutCode == 2U) {
        if (qDims.GetDimNum() != 3 || vDims.GetDimNum() != 3) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "q/v", "TND requires 3D [T, H, D]");
            return ge::GRAPH_FAILED;
        }
        B = 1;
        T = qDims.GetDim(0);
        HK = qDims.GetDim(1);
        K = qDims.GetDim(2);
        HV = vDims.GetDim(1);
        V = vDims.GetDim(2);
    } else if (layoutCode == 1U) {
        if (qDims.GetDimNum() != 4 || vDims.GetDimNum() != 4) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "q/v", "BSND requires 4D [B, S, H, D]");
            return ge::GRAPH_FAILED;
        }
        B = qDims.GetDim(0);
        T = qDims.GetDim(1);
        HK = qDims.GetDim(2);
        K = qDims.GetDim(3);
        HV = vDims.GetDim(2);
        V = vDims.GetDim(3);
    } else {
        if (qDims.GetDimNum() != 4 || vDims.GetDimNum() != 4) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "q/v", "BNSD requires 4D [B, H, S, D]");
            return ge::GRAPH_FAILED;
        }
        B = qDims.GetDim(0);
        HK = qDims.GetDim(1);
        T = qDims.GetDim(2);
        K = qDims.GetDim(3);
        HV = vDims.GetDim(1);
        V = vDims.GetDim(3);
    }

    if (K != 128 || V != 128 || B <= 0 || HK <= 0 || HV <= 0 || (HV % HK) != 0) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            kOpName, "shape", "FlashGdnGrad requires Dk=Dv=128, B>0, HK>0, HV%HK==0");
        return ge::GRAPH_FAILED;
    }
    const int64_t G = HV / HK;
    if (G < 1 || G > 16) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "G", "G=HV/HK must be in [1, 16]");
        return ge::GRAPH_FAILED;
    }
    if (dhtDims.GetDimNum() != 4 || dhtDims.GetDim(1) != HV || dhtDims.GetDim(2) != 128 || dhtDims.GetDim(3) != 128) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "dht", "dht must be [Nseq, HV, 128, 128]");
        return ge::GRAPH_FAILED;
    }

    const int64_t numSeqs = dhtDims.GetDim(0);
    if (numSeqs <= 0) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(kOpName, "numSeqs", "numSeqs must be positive");
        return ge::GRAPH_FAILED;
    }

    const auto *seqMetaShape = context->GetOptionalInputShape(kIdxSeqMeta);
    const bool hasSeqMeta = (seqMetaShape != nullptr);
    int64_t maxSeqLen = T;
    bool hasPaddingTail = false;
    if (hasSeqMeta) {
        const auto *seqMetaTensor = context->GetOptionalInputTensor(kIdxSeqMeta);
        if (seqMetaTensor != nullptr && seqMetaTensor->GetData<int64_t>() != nullptr) {
            const int64_t *meta = seqMetaTensor->GetData<int64_t>();
            int64_t maxL = 0;
            for (int64_t s = 0; s < numSeqs; ++s) {
                const int64_t slen = meta[s * 6 + 2];
                if (slen > maxL) {
                    maxL = slen;
                }
                if (layoutCode != 2U && slen < T) {
                    hasPaddingTail = true;
                }
            }
            maxSeqLen = maxL;
        } else if (layoutCode != 2U) {
            hasPaddingTail = true;
        }
    }

    const bool disableRecompute = (disableRecompAttr != nullptr && *disableRecompAttr);
    const bool useGate = (useGateAttr == nullptr || *useGateAttr);
    const bool hasALog = useGate && (context->GetOptionalInputShape(kIdxALog) != nullptr);
    const bool hasDtBias = useGate && (context->GetOptionalInputShape(kIdxDtBias) != nullptr);
    const bool hasInitialState = (context->GetOptionalInputShape(kIdxInitState) != nullptr);
    const bool hasAqk = (context->GetOptionalInputShape(kIdxAqk) != nullptr);

    const platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t availAic = std::max<uint32_t>(static_cast<uint32_t>(platform.GetCoreNumAic()), 1U);

    const uint32_t gU32 = static_cast<uint32_t>(G);
    const uint64_t maxChunksU64 = static_cast<uint64_t>(std::max<int64_t>(1, (maxSeqLen + 31) / 32));
    const uint64_t totalHkTasks = static_cast<uint64_t>(numSeqs) * static_cast<uint64_t>(HK);
    const uint64_t perCoreUnits = (gU32 == 1U) ? ((totalHkTasks + 1ULL) / 2ULL) : totalHkTasks;
    const uint64_t sizeParamReduce =
        (hasALog || hasDtBias)
            ? AlignUp(static_cast<uint64_t>(availAic) * 2ULL * static_cast<uint64_t>(HV) * 2ULL * sizeof(float), kAlign512)
            : 0ULL;

    // Generalized Analytical Cost-Model Auto-Dispatch (Recompute & No-Recompute unified, strictly <= 180 MiB):
    //   Mode 1 (fusedMode=1): Per-Core Autonomous Fused(B+C) (zero SyncAll, zero B-Lite, zero A-Lite).
    //   Mode 2 (fusedMode=2): Full-Chip Concurrent-Checkpoint + Segment-Parallel Fused(B+C).
    //   Evaluate Mode 1 vs all memory-legal Mode 2 candidate wSeg values using analytical wave-cost model!
    uint32_t fusedMode = 1U;
    uint32_t segParallelW = 16U;
    uint32_t segParallelMaxSegs = 1U;
    uint32_t segParallelCores = availAic;
    uint32_t segParallelVSplit = 1U;

    if (T > 0 && maxSeqLen > 0 && maxChunksU64 >= 32ULL) {
        constexpr uint64_t kL2SweetSpotBytes = 52ULL * 1024ULL * 1024ULL;
        const uint64_t gPairs = (gU32 >= 2U) ? ((static_cast<uint64_t>(gU32) + 1ULL) / 2ULL) : 1ULL;
        const uint64_t pairsPerSeq = (gU32 >= 2U)
            ? (static_cast<uint64_t>(HK) * gPairs)
            : ((static_cast<uint64_t>(HK) + 1ULL) / 2ULL);
        const uint64_t totalPairs = static_cast<uint64_t>(numSeqs) * pairsPerSeq;

        // Smooth physical L2 spillover penalty: 0% <= 52 MiB, linear up to +25% at ~177 MiB
        auto applyL2Penalty = [&](uint64_t baseCost, uint64_t winBytes) -> uint64_t {
            if (winBytes <= kL2SweetSpotBytes) {
                return baseCost;
            }
            const uint64_t overMiB = (winBytes - kL2SweetSpotBytes) / (1024ULL * 1024ULL);
            const uint64_t pct = 100ULL + std::min<uint64_t>(25ULL, (overMiB * 20ULL + 50ULL) / 100ULL);
            return baseCost * pct / 100ULL;
        };

        // Calibrated physical cost ratio:
        //   NoRecomp: FusedBC=100, Phase B-Lite=22
        //   Recomp  : Phase A + FusedBC=130, Phase A=24, Phase B-Lite=32
        const uint64_t bcCost = disableRecompute ? 100ULL : 130ULL;
        const uint64_t costABase = 24ULL;
        const uint64_t costBBase = disableRecompute ? 22ULL : 32ULL;

        // Symmetric physical cost model for Mode 1 (single-segment zero-ckptReserve priority + L2 spillover):
        const uint32_t m1Cores = static_cast<uint32_t>(
            std::max<uint64_t>(1ULL, std::min<uint64_t>(static_cast<uint64_t>(availAic), perCoreUnits)));
        const uint64_t mode1Waves =
            (perCoreUnits + static_cast<uint64_t>(m1Cores) - 1ULL) / static_cast<uint64_t>(m1Cores);
        uint64_t m1ActiveWinBytes = 0ULL;
        uint64_t m1ExtraPhaseAChunks = 0ULL;
        if (!disableRecompute) {
            const uint32_t m1CarryHeads = m1Cores * std::max<uint32_t>(2U, gU32);
            const uint64_t m1BytesPerChunkPerCore =
                2ULL * (kStateBf16Bytes + kChunkVecBf16Bytes + kScalarWinSlotBytes) +
                ((gU32 > 2U) ? kDqDkAccBytesPerChunk : 0ULL);
            const uint64_t m1FixedNoSeg =
                AlignUp(static_cast<uint64_t>(m1Cores) * kL2ExchBytesPerCore, kAlign512) + sizeParamReduce;
            const uint64_t m1FullWinBytes =
                AlignUp(static_cast<uint64_t>(m1Cores) * 2ULL * maxChunksU64 * kStateBf16Bytes, kAlign512) +
                ((gU32 > 2U) ? AlignUp(static_cast<uint64_t>(m1Cores) * maxChunksU64 * kDqDkAccBytesPerChunk, kAlign512) : 0ULL) +
                AlignUp(static_cast<uint64_t>(m1Cores) * 2ULL * maxChunksU64 * kChunkVecBf16Bytes, kAlign512) +
                AlignUp(static_cast<uint64_t>(m1Cores) * 2ULL * maxChunksU64 * kScalarWinSlotBytes, kAlign512);
            uint64_t m1WSeg = maxChunksU64;
            if (m1FixedNoSeg + m1FullWinBytes > kBudgetBytes) {
                const uint64_t m1Fixed =
                    m1FixedNoSeg +
                    AlignUp(static_cast<uint64_t>(m1CarryHeads) * kStateFp32Bytes, kAlign512) +
                    AlignUp(static_cast<uint64_t>(kMaxCkptSlotsTotal) * kStateBf16Bytes, kAlign512);
                const uint64_t m1WinBudget =
                    (kBudgetBytes > m1Fixed) ? (kBudgetBytes - m1Fixed) : (32ULL * 1024ULL * 1024ULL);
                m1WSeg = std::min<uint64_t>(
                    maxChunksU64,
                    std::max<uint64_t>(1ULL, m1WinBudget / (static_cast<uint64_t>(m1Cores) * m1BytesPerChunkPerCore)));
            }
            m1ActiveWinBytes =
                AlignUp(static_cast<uint64_t>(m1Cores) * 2ULL * m1WSeg * (kStateBf16Bytes + kChunkVecBf16Bytes), kAlign512) +
                ((gU32 > 2U) ? AlignUp(static_cast<uint64_t>(m1Cores) * m1WSeg * kDqDkAccBytesPerChunk, kAlign512) : 0ULL);
            if (maxChunksU64 > m1WSeg) {
                m1ExtraPhaseAChunks = (gU32 <= 2U) ? (maxChunksU64 - m1WSeg) : maxChunksU64;
            }
        } else if (gU32 > 2U) {
            m1ActiveWinBytes = AlignUp(static_cast<uint64_t>(m1Cores) * maxChunksU64 * kDqDkAccBytesPerChunk, kAlign512);
        }
        const uint64_t perSegOverhead = disableRecompute ? 100ULL : 200ULL;
        const uint64_t m1EffBcCost = applyL2Penalty(bcCost, m1ActiveWinBytes);
        const uint64_t costMode1 =
            mode1Waves * gPairs * (maxChunksU64 * m1EffBcCost + m1ExtraPhaseAChunks * costABase + perSegOverhead);

        // General-purpose Pass 1/2 independent (vSplitA, vSplitB) in {1, 2, 4, 8} exact wave-makespan optimization:
        uint32_t candVSplitEncoded = 1U;
        uint64_t p12Tasks = totalPairs;
        uint64_t p12MakespanPerChunk = UINT64_MAX;
        if (disableRecompute) {
            uint32_t vsB = 1U;
            if (totalPairs * 8ULL <= static_cast<uint64_t>(availAic)) {
                vsB = 8U;
            } else if (totalPairs * 4ULL <= static_cast<uint64_t>(availAic)) {
                vsB = 4U;
            } else if (totalPairs * 2ULL <= static_cast<uint64_t>(availAic)) {
                vsB = 2U;
            }
            candVSplitEncoded = vsB;
            p12Tasks = totalPairs * static_cast<uint64_t>(vsB);
            const uint64_t effB = costBBase / 2ULL + (costBBase - costBBase / 2ULL) / vsB;
            const uint64_t waves = (p12Tasks + static_cast<uint64_t>(availAic) - 1ULL) / static_cast<uint64_t>(availAic);
            p12MakespanPerChunk = waves * effB;
        } else {
            // Single-wave V-split rule: only split V when all Pass 1/2 tasks fit in 1 wave (<= availAic);
            // when already multi-wave (2 * totalPairs > availAic), keep (1, 1) to avoid redundant Q/K/Akk HBM traffic!
            if (totalPairs * 2ULL > static_cast<uint64_t>(availAic)) {
                const uint64_t totalB = totalPairs;
                const uint64_t tot = totalPairs * 2ULL;
                const uint64_t waves = (tot + static_cast<uint64_t>(availAic) - 1ULL) / static_cast<uint64_t>(availAic);
                uint64_t ms = 0ULL;
                for (uint64_t w = 0ULL; w < waves; ++w) {
                    const uint64_t lo = w * static_cast<uint64_t>(availAic);
                    const uint64_t hi = std::min<uint64_t>(lo + static_cast<uint64_t>(availAic), tot);
                    const bool hasB = (lo < totalB);
                    const bool hasA = (hi > totalB);
                    ms += std::max<uint64_t>(hasB ? costBBase : 0ULL, hasA ? costABase : 0ULL);
                }
                p12MakespanPerChunk = ms;
                p12Tasks = tot;
                candVSplitEncoded = (1U << 16U) | 1U;
            } else {
                constexpr uint32_t kSplits[4] = {1U, 2U, 4U, 8U};
                for (uint32_t ia = 0U; ia < 4U; ++ia) {
                    const uint32_t vsA = kSplits[ia];
                    const uint64_t effA = costABase / 2ULL + (costABase - costABase / 2ULL) / vsA;
                    for (uint32_t ib = 0U; ib < 4U; ++ib) {
                        const uint32_t vsB = kSplits[ib];
                        const uint64_t tot = totalPairs * (static_cast<uint64_t>(vsA) + static_cast<uint64_t>(vsB));
                        if (tot > static_cast<uint64_t>(availAic)) {
                            continue;
                        }
                        const uint64_t effB = costBBase / 2ULL + (costBBase - costBBase / 2ULL) / vsB;
                        const uint64_t ms = std::max<uint64_t>(effA, effB);
                        if (ms < p12MakespanPerChunk || (ms == p12MakespanPerChunk && tot < p12Tasks)) {
                            p12MakespanPerChunk = ms;
                            p12Tasks = tot;
                            candVSplitEncoded = (vsA << 16U) | vsB;
                        }
                    }
                }
            }
        }

        uint64_t bestMode2Cost = UINT64_MAX;
        auto evalCandW = [&](uint32_t candW) {
            if (candW < 8U || maxChunksU64 < static_cast<uint64_t>(candW) + 1ULL) {
                return;
            }
            const uint32_t maxSegs = static_cast<uint32_t>(
                (maxChunksU64 + static_cast<uint64_t>(candW) - 1ULL) / static_cast<uint64_t>(candW));
            if (maxSegs < 2U) {
                return;
            }
            const uint64_t segTasks = totalHkTasks * static_cast<uint64_t>(maxSegs);
            const uint64_t segUnits = (gU32 == 1U) ? ((segTasks + 1ULL) / 2ULL) : segTasks;
            if (segUnits <= perCoreUnits) {
                return;
            }
            const uint32_t candCores = static_cast<uint32_t>(
                std::max<uint64_t>(1ULL, std::min<uint64_t>(static_cast<uint64_t>(availAic),
                                                            std::max<uint64_t>(p12Tasks, segUnits))));
            const uint64_t winSlots = static_cast<uint64_t>(candCores) * 2ULL * static_cast<uint64_t>(candW);
            const uint64_t ckptSlots = static_cast<uint64_t>(numSeqs) * static_cast<uint64_t>(HV) *
                                       static_cast<uint64_t>(maxSegs);
            const uint64_t needBytes =
                (disableRecompute ? 0ULL : AlignUp(winSlots * kStateBf16Bytes, kAlign512)) +
                ((gU32 > 2U) ? AlignUp(static_cast<uint64_t>(candCores) * static_cast<uint64_t>(candW) *
                                       kDqDkAccBytesPerChunk, kAlign512) : 0ULL) +
                (disableRecompute ? 0ULL : AlignUp(winSlots * kChunkVecBf16Bytes, kAlign512)) +
                AlignUp(static_cast<uint64_t>(candCores) * kL2ExchBytesPerCore, kAlign512) +
                (disableRecompute ? 0ULL : AlignUp(ckptSlots * kStateBf16Bytes, kAlign512)) +
                AlignUp(ckptSlots * kStateFp32Bytes, kAlign512) +
                (disableRecompute ? 0ULL : AlignUp(winSlots * kScalarWinSlotBytes, kAlign512)) +
                sizeParamReduce;
            if (needBytes > kBudgetBytes) {
                return;
            }
            const uint64_t activeWinBytes =
                (disableRecompute ? 0ULL : AlignUp(winSlots * (kStateBf16Bytes + kChunkVecBf16Bytes), kAlign512)) +
                ((gU32 > 2U) ? AlignUp(static_cast<uint64_t>(candCores) * static_cast<uint64_t>(candW) *
                                       kDqDkAccBytesPerChunk, kAlign512) : 0ULL);
            const uint64_t s3Waves =
                (segUnits + static_cast<uint64_t>(candCores) - 1ULL) / static_cast<uint64_t>(candCores);
            const uint64_t p12Chunks = (maxChunksU64 > candW) ? (maxChunksU64 - candW) : 0ULL;
            const uint64_t s3EffCost = applyL2Penalty(bcCost, activeWinBytes);
            // Symmetric per-wave segment Prologue/Epilogue + dhCarry overhead
            const uint64_t segWaveOverhead = s3Waves * gPairs * perSegOverhead;
            const uint64_t candCost =
                p12Chunks * p12MakespanPerChunk +
                s3Waves * gPairs * static_cast<uint64_t>(candW) * s3EffCost +
                segWaveOverhead +
                800ULL;
            if (candCost < bestMode2Cost) {
                bestMode2Cost = candCost;
                segParallelW = candW;
                segParallelMaxSegs = maxSegs;
                segParallelCores = candCores;
                segParallelVSplit = candVSplitEncoded;
            }
        };

        // General wave-aligned search: evaluate every balanced segment count maxSegs in [2..64]
        // (eliminates tail-wave idle cores across arbitrary core counts and sequence lengths)
        const uint64_t maxSearchSegs = std::min<uint64_t>(maxChunksU64 / 8ULL, 64ULL);
        uint32_t prevW = 0U;
        for (uint64_t segs = 2ULL; segs <= maxSearchSegs; ++segs) {
            const uint32_t candW = static_cast<uint32_t>((maxChunksU64 + segs - 1ULL) / segs);
            if (candW != prevW) {
                evalCandW(candW);
                prevW = candW;
            }
        }
        // Also evaluate compact window sizes for ultra-long sequences (e.g., T=128K/256K under Recomp <= 180 MiB)
        constexpr uint32_t kCompactWs[8] = {16U, 24U, 32U, 48U, 64U, 96U, 128U, 256U};
        for (uint32_t ci = 0U; ci < 8U; ++ci) {
            evalCandW(kCompactWs[ci]);
        }
        if (bestMode2Cost < costMode1) {
            fusedMode = 2U;
        }
    }

    uint32_t hkGrp = 1U;
    uint32_t hGrp = gU32;
    uint32_t seqBatch = 1U;
    uint32_t wSeg = 1U;
    uint32_t maxCkptPerHead = 0U;
    uint32_t coreNum = 1U;
    uint64_t offHWin = 0ULL;
    uint64_t offDhWin = 0ULL;
    uint64_t offVnewWin = 0ULL;
    uint64_t offDuWin = 0ULL;
    uint64_t offWWin = 0ULL;
    uint64_t offHCkpt = 0ULL;
    uint64_t offDhCarry = 0ULL;
    uint64_t offScalarWin = 0ULL;
    uint64_t offParamReduce = 0ULL;
    uint64_t userWorkspaceBytes = 0ULL;

    if (fusedMode == 1U) {
        coreNum = static_cast<uint32_t>(
            std::max<uint64_t>(1ULL, std::min<uint64_t>(static_cast<uint64_t>(availAic), perCoreUnits)));
        const uint32_t activeHeadSlots = coreNum * 2U;
        const uint32_t carryHeadSlots = coreNum * std::max<uint32_t>(2U, gU32);
        const uint64_t bytesPerChunkPerCore =
            (disableRecompute ? 0ULL : (2ULL * (kStateBf16Bytes + kChunkVecBf16Bytes + kScalarWinSlotBytes))) +
            ((gU32 > 2U) ? kDqDkAccBytesPerChunk : 0ULL);
        const uint64_t fixedNoSeg =
            AlignUp(static_cast<uint64_t>(coreNum) * kL2ExchBytesPerCore, kAlign512) + sizeParamReduce;
        const uint64_t fullWinBytes =
            (disableRecompute ? 0ULL : AlignUp(static_cast<uint64_t>(activeHeadSlots) * maxChunksU64 * kStateBf16Bytes, kAlign512)) +
            ((gU32 > 2U) ? AlignUp(static_cast<uint64_t>(coreNum) * maxChunksU64 * kDqDkAccBytesPerChunk, kAlign512) : 0ULL) +
            (disableRecompute ? 0ULL : AlignUp(static_cast<uint64_t>(activeHeadSlots) * maxChunksU64 * kChunkVecBf16Bytes, kAlign512)) +
            (disableRecompute ? 0ULL : AlignUp(static_cast<uint64_t>(activeHeadSlots) * maxChunksU64 * kScalarWinSlotBytes, kAlign512));
        if (fixedNoSeg + fullWinBytes <= kBudgetBytes) {
            wSeg = static_cast<uint32_t>(maxChunksU64);
        } else {
            const uint64_t ckptReserve = disableRecompute
                ? 0ULL
                : AlignUp(static_cast<uint64_t>(kMaxCkptSlotsTotal) * kStateBf16Bytes, kAlign512);
            const uint64_t fixedOverhead =
                fixedNoSeg +
                AlignUp(static_cast<uint64_t>(carryHeadSlots) * kStateFp32Bytes, kAlign512) +
                ckptReserve;
            const uint64_t winBudget = (kBudgetBytes > fixedOverhead) ? (kBudgetBytes - fixedOverhead) : (32ULL * 1024ULL * 1024ULL);
            const uint32_t byBudget = (bytesPerChunkPerCore == 0ULL)
                ? static_cast<uint32_t>(maxChunksU64)
                : static_cast<uint32_t>(std::max<uint64_t>(1ULL, winBudget / (static_cast<uint64_t>(coreNum) * bytesPerChunkPerCore)));
            wSeg = static_cast<uint32_t>(std::min<uint64_t>(maxChunksU64, static_cast<uint64_t>(byBudget)));
        }

        const uint32_t maxSegs =
            static_cast<uint32_t>((maxChunksU64 + static_cast<uint64_t>(wSeg) - 1ULL) / static_cast<uint64_t>(wSeg));
        const uint32_t maxCkptPerHeadBudget = std::max<uint32_t>(1U, kMaxCkptSlotsTotal / carryHeadSlots);
        maxCkptPerHead = (!disableRecompute && maxSegs > 1U) ? std::min<uint32_t>(maxSegs, maxCkptPerHeadBudget) : 0U;

        const uint64_t winSlots = static_cast<uint64_t>(activeHeadSlots) * static_cast<uint64_t>(wSeg);
        const uint64_t ckptSlots = static_cast<uint64_t>(carryHeadSlots) * static_cast<uint64_t>(maxCkptPerHead);

        offHWin = 0ULL;
        const uint64_t sizeHWin = disableRecompute ? 0ULL : AlignUp(winSlots * kStateBf16Bytes, kAlign512);
        offDhWin = offHWin + sizeHWin;
        const uint64_t sizeDqDkAcc = (gU32 > 2U)
            ? AlignUp(static_cast<uint64_t>(coreNum) * static_cast<uint64_t>(wSeg) * kDqDkAccBytesPerChunk, kAlign512)
            : 0ULL;
        offVnewWin = offDhWin + sizeDqDkAcc;
        const uint64_t sizeVnewWin = disableRecompute ? 0ULL : AlignUp(winSlots * kChunkVecBf16Bytes, kAlign512);
        offDuWin = offVnewWin + sizeVnewWin;
        offWWin = offDuWin;
        const uint64_t sizeL2Exch = AlignUp(static_cast<uint64_t>(coreNum) * kL2ExchBytesPerCore, kAlign512);
        offHCkpt = offWWin + sizeL2Exch;
        const uint64_t sizeHCkpt = AlignUp(ckptSlots * kStateBf16Bytes, kAlign512);
        offDhCarry = offHCkpt + sizeHCkpt;
        const uint64_t sizeDhCarry =
            (maxSegs > 1U) ? AlignUp(static_cast<uint64_t>(carryHeadSlots) * kStateFp32Bytes, kAlign512) : 0ULL;
        offScalarWin = offDhCarry + sizeDhCarry;
        const uint64_t sizeScalarWin = disableRecompute ? 0ULL : AlignUp(winSlots * kScalarWinSlotBytes, kAlign512);
        offParamReduce = offScalarWin + sizeScalarWin;
        userWorkspaceBytes = offParamReduce + sizeParamReduce;
    } else {
        // Mode 2: Concurrent-Checkpoint + Segment-Parallel Fused(B+C)!
        coreNum = segParallelCores;
        wSeg = segParallelW;
        maxCkptPerHead = segParallelMaxSegs;
        const uint64_t winSlots = static_cast<uint64_t>(coreNum) * 2ULL * static_cast<uint64_t>(wSeg);
        const uint64_t ckptSlots =
            static_cast<uint64_t>(numSeqs) * static_cast<uint64_t>(HV) * static_cast<uint64_t>(maxCkptPerHead);

        offHWin = 0ULL;
        const uint64_t sizeHWin = disableRecompute ? 0ULL : AlignUp(winSlots * kStateBf16Bytes, kAlign512);
        offDhWin = offHWin + sizeHWin;
        const uint64_t sizeDqDkAcc = (gU32 > 2U)
            ? AlignUp(static_cast<uint64_t>(coreNum) * static_cast<uint64_t>(wSeg) * kDqDkAccBytesPerChunk, kAlign512)
            : 0ULL;
        offVnewWin = offDhWin + sizeDqDkAcc;
        const uint64_t sizeVnewWin = disableRecompute ? 0ULL : AlignUp(winSlots * kChunkVecBf16Bytes, kAlign512);
        offDuWin = offVnewWin + sizeVnewWin;
        offWWin = offDuWin;
        const uint64_t sizeL2Exch = AlignUp(static_cast<uint64_t>(coreNum) * kL2ExchBytesPerCore, kAlign512);
        offHCkpt = offWWin + sizeL2Exch;
        const uint64_t sizeHCkpt = disableRecompute ? 0ULL : AlignUp(ckptSlots * kStateBf16Bytes, kAlign512);
        offDhCarry = offHCkpt + sizeHCkpt;
        const uint64_t sizeDhCarry = AlignUp(ckptSlots * kStateFp32Bytes, kAlign512);
        offScalarWin = offDhCarry + sizeDhCarry;
        const uint64_t sizeScalarWin = disableRecompute ? 0ULL : AlignUp(winSlots * kScalarWinSlotBytes, kAlign512);
        offParamReduce = offScalarWin + sizeScalarWin;
        userWorkspaceBytes = offParamReduce + sizeParamReduce;
    }

    const uint64_t sysWorkspaceBytes = static_cast<uint64_t>(platform.GetLibApiWorkSpaceSize());
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(kOpName, "workspace");
        return ge::GRAPH_FAILED;
    }
    workspace[0] = static_cast<size_t>(userWorkspaceBytes + sysWorkspaceBytes);

    tiling->B = static_cast<uint32_t>(B);
    tiling->HK = static_cast<uint32_t>(HK);
    tiling->HV = static_cast<uint32_t>(HV);
    tiling->T = static_cast<uint32_t>(T);
    tiling->G = gU32;
    tiling->numSeqs = static_cast<uint32_t>(numSeqs);
    tiling->layoutCode = layoutCode;
    tiling->seqMajor = seqMajor;
    tiling->hasSeqMeta = hasSeqMeta ? 1U : 0U;
    tiling->hasPaddingTail = hasPaddingTail ? 1U : 0U;

    tiling->gIsFp32 = (gDesc->GetDataType() == ge::DT_FLOAT) ? 1U : 0U;
    tiling->betaIsFp32 = (betaDesc->GetDataType() == ge::DT_FLOAT) ? 1U : 0U;
    tiling->useQkL2norm = (useQkL2Attr == nullptr || *useQkL2Attr) ? 1U : 0U;
    tiling->useGateInKernel = useGate ? 1U : 0U;
    tiling->useBetaSigmoid = (useBetaSigAttr == nullptr || *useBetaSigAttr) ? 1U : 0U;
    tiling->allowNegEigval = (allowNegAttr != nullptr && *allowNegAttr) ? 1U : 0U;
    tiling->disableRecompute = disableRecompute ? 1U : 0U;
    tiling->hasInitialState = hasInitialState ? 1U : 0U;
    tiling->hasAqk = hasAqk ? 1U : 0U;
    tiling->hasALog = hasALog ? 1U : 0U;
    tiling->hasDtBias = hasDtBias ? 1U : 0U;
    tiling->scale = *scaleAttr;

    tiling->coreNum = coreNum;
    tiling->hkGrp = hkGrp;
    tiling->hGrp = hGrp;
    tiling->fusedMode = fusedMode;
    tiling->wSeg = wSeg;
    tiling->maxCkptPerHead = maxCkptPerHead;
    tiling->seqBatch = seqBatch;
    tiling->p12VSplit = (fusedMode == 2U) ? segParallelVSplit : 1U;

    tiling->offHWin = offHWin;
    tiling->offDhWin = offDhWin;
    tiling->offVnewWin = offVnewWin;
    tiling->offDuWin = offDuWin;
    tiling->offWWin = offWWin;
    tiling->offHCkpt = offHCkpt;
    tiling->offDhCarry = offDhCarry;
    tiling->offScalarWin = offScalarWin;
    tiling->offParamReduce = offParamReduce;
    tiling->userWorkspaceBytes = userWorkspaceBytes;

    const uint64_t keyOff = (fusedMode == 2U ? 2ULL : 0ULL) + (disableRecompute ? 1ULL : 0ULL);
    uint64_t keyBase = kTilingKeyBaseNoL2;
    if (tiling->useQkL2norm != 0U) {
        if (gU32 == 2U) {
            keyBase = kTilingKeyBaseL2G2;
        } else if (gU32 == 1U) {
            keyBase = kTilingKeyBaseL2G1;
        } else {
            keyBase = kTilingKeyBaseL2MultiG;
        }
    }
    const uint64_t tilingKey = keyBase + keyOff;
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(coreNum);
    context->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4FlashGdnGrad(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FlashGdnGrad)
    .Tiling(Tiling4FlashGdnGrad)
    .TilingParse<FlashGdnGradCompileInfo>(TilingPrepare4FlashGdnGrad);

}  // namespace optiling
