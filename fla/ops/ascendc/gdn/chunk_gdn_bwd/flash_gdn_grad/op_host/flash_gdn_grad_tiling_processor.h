/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#pragma once

#include <algorithm>
#include <cstdint>

namespace optiling::flash_gdn_grad {

constexpr uint64_t kChunkSize = 32;
constexpr uint64_t kMaxDim = 128;
constexpr uint64_t kDimAlign = 16;
constexpr uint64_t kMaxWorkspaceBytes = 192ULL * 1024ULL * 1024ULL;
constexpr uint64_t kScratchBytesPerCore = 320ULL * 1024ULL;

// Bitflags shared between op_host and op_kernel
constexpr uint64_t kFlagUseQkL2norm      = 1ULL << 0;
constexpr uint64_t kFlagUseGate          = 1ULL << 1;
constexpr uint64_t kFlagUseBetaSigmoid   = 1ULL << 2;
constexpr uint64_t kFlagAllowNegEigval   = 1ULL << 3;
constexpr uint64_t kFlagDisableRecompute = 1ULL << 4;
constexpr uint64_t kFlagHasDht           = 1ULL << 5;
constexpr uint64_t kFlagHasAqk           = 1ULL << 6;
constexpr uint64_t kFlagHasAkk           = 1ULL << 7;
constexpr uint64_t kFlagHasInitState     = 1ULL << 8;
constexpr uint64_t kFlagHasALog          = 1ULL << 9;
constexpr uint64_t kFlagHasDtBias        = 1ULL << 10;
constexpr uint64_t kFlagIsVarlen         = 1ULL << 11;
constexpr uint64_t kFlagOutDh0           = 1ULL << 12;
constexpr uint64_t kFlagOutDALog         = 1ULL << 13;
constexpr uint64_t kFlagOutDBias         = 1ULL << 14;
constexpr uint64_t kFlagUseBt64          = 1ULL << 15;
constexpr uint64_t kFlagCacheWinA4K      = 1ULL << 16;

constexpr uint64_t kLayoutTND  = 0;
constexpr uint64_t kLayoutBSND = 1;
constexpr uint64_t kLayoutBNSD = 2;

inline uint64_t AlignUp(uint64_t value, uint64_t align)
{
    return (value + align - 1ULL) / align * align;
}

struct WorkspacePlan {
    uint64_t blockDim = 1;
    uint64_t segChunks = 1;
    uint64_t maxCkpt = 1;
    uint64_t ckptBytes = 0;       // P_H * maxCkpt * stateFp32Stride
    uint64_t winSBytes = 0;       // sharedWinBytes
    uint64_t winRBytes = 0;       // perHeadSlotBytes
    uint64_t winABytes = 0;       // P_H * perHeadSlotBytes
    uint64_t winMetaBytes = 0;    // reserved (0)
    uint64_t coreStrideBytes = 0;
    uint64_t globalRedOffset = 0;
    uint64_t userWorkspaceBytes = 0;
    uint64_t totalWorkspaceBytes = 0;
    bool cacheWinA4K = false;
    bool valid = false;
};

inline WorkspacePlan ComputeWorkspacePlan(
    uint64_t numAic,
    uint64_t workCount,
    uint64_t hv,
    uint64_t groupSize,
    uint64_t dimK,
    uint64_t dimV,
    uint64_t maxSeqChunks,
    bool disableRecompute,
    uint64_t sysWorkspaceBytes)
{
    WorkspacePlan plan{};
    if (numAic == 0 || workCount == 0 || dimK == 0 || dimV == 0 || groupSize == 0) {
        return plan;
    }
    plan.blockDim = std::min(numAic, workCount);
    const uint64_t effChunks = std::max<uint64_t>(1ULL, maxSeqChunks);
    const uint64_t activeHeads = (groupSize >= 2ULL) ? 2ULL : 1ULL;

    const uint64_t stateFp32Stride = AlignUp(dimK * dimV * sizeof(float), 512ULL);
    const uint64_t stateBf16Stride = AlignUp(dimK * dimV * 2ULL, 512ULL);
    const uint64_t chunkKStride    = AlignUp(kChunkSize * dimK * 2ULL, 512ULL);
    const uint64_t chunkVStride    = AlignUp(kChunkSize * dimV * 2ULL, 512ULL);
    const uint64_t chunkPSDOSStride =
        AlignUp(std::max<uint64_t>(2ULL * chunkKStride, chunkVStride + chunkKStride), 512ULL);
    const uint64_t chunkPRDORStride = AlignUp(2ULL * kChunkSize * kChunkSize * 2ULL, 512ULL);
    const uint64_t chunkKF32Stride = AlignUp(kChunkSize * dimK * sizeof(float), 512ULL);
    const uint64_t chunkMatF32     = AlignUp(kChunkSize * kChunkSize * sizeof(float), 512ULL);
    const uint64_t chunkMatBf16    = AlignUp(kChunkSize * kChunkSize * 2ULL, 512ULL);
    const uint64_t chunkMetaStride = AlignUp(8ULL * kChunkSize * sizeof(float), 512ULL);
    const uint64_t chunkVecStride  = 512ULL;

    const uint64_t redRowFloats = AlignUp(hv, 128ULL);
    const uint64_t redBytes = AlignUp(2ULL * plan.blockDim * redRowFloats * sizeof(float), 512ULL);
    const uint64_t budgetForUser =
        (kMaxWorkspaceBytes > sysWorkspaceBytes) ? (kMaxWorkspaceBytes - sysWorkspaceBytes) : 0ULL;

    const uint64_t candidates[] = {32ULL, 16ULL, 8ULL, 4ULL, 2ULL, 1ULL};
    for (uint64_t cand : candidates) {
        const uint64_t seg = std::min(effChunks, cand);
        const uint64_t ckpt = disableRecompute ? 1ULL : ((effChunks + seg - 1ULL) / seg);
        const uint64_t ckptB = AlignUp(activeHeads * ckpt * stateFp32Stride, 512ULL);

        uint64_t sharedB =
            AlignUp(seg * chunkKStride, 512ULL) +       // WinQ
            AlignUp(seg * chunkKStride, 512ULL) +       // WinK
            AlignUp(seg * chunkMatF32, 512ULL) +        // WinKK
            AlignUp(seg * chunkMatF32, 512ULL) +        // WinQK
            AlignUp(seg * chunkVecStride, 512ULL) +     // WinQRstd
            AlignUp(seg * chunkVecStride, 512ULL);      // WinKRstd
        if (groupSize > 1ULL) {
            sharedB += AlignUp(seg * chunkKF32Stride, 512ULL) + // WinDQ
                       AlignUp(seg * chunkKF32Stride, 512ULL);  // WinDK
        }
        sharedB = AlignUp(sharedB, 512ULL);

        // Per active head slot:
        // WinS, WinR, WinPSDOS (aliases WinUP + WinM!), WinWM (W in Fwd / RDH in Bwd),
        // WinPRDOR, WinA, WinD, WinMeta, WinSD
        const uint64_t headSlotB = AlignUp(
            AlignUp((seg + 1ULL) * stateBf16Stride, 512ULL) +
            AlignUp(seg * chunkVStride, 512ULL) +
            AlignUp(seg * chunkPSDOSStride, 512ULL) +
            AlignUp(seg * chunkKStride, 512ULL) +
            AlignUp(seg * chunkPRDORStride, 512ULL) +
            AlignUp(seg * chunkMatBf16, 512ULL) +
            AlignUp(seg * chunkMatBf16, 512ULL) +
            AlignUp(seg * chunkMetaStride, 512ULL) +
            AlignUp(seg * chunkVecStride, 512ULL),
            512ULL);
        const uint64_t allHeadsB = AlignUp(activeHeads * headSlotB, 512ULL);
        const uint64_t perCore = AlignUp(ckptB + sharedB + allHeadsB + kScratchBytesPerCore, 512ULL);
        const uint64_t userBytes = AlignUp(plan.blockDim * perCore + redBytes, 512ULL);

        if (userBytes <= budgetForUser) {
            plan.segChunks = seg;
            plan.maxCkpt = ckpt;
            plan.ckptBytes = ckptB;
            plan.winSBytes = sharedB;
            plan.winRBytes = headSlotB;
            plan.winABytes = allHeadsB;
            plan.winMetaBytes = 0;
            plan.coreStrideBytes = perCore;
            plan.globalRedOffset = plan.blockDim * perCore;
            plan.userWorkspaceBytes = userBytes;
            plan.totalWorkspaceBytes = userBytes + sysWorkspaceBytes;
            plan.valid = true;
            return plan;
        }
    }
    return plan;
}

inline WorkspacePlan ComputeWorkspacePlanBt64(
    uint64_t numAic,
    uint64_t workCount,
    uint64_t hv,
    uint64_t groupSize,
    uint64_t maxSeqChunks64,
    bool isVarlen,
    uint64_t sysWorkspaceBytes,
    bool canCacheWinA4K = false)
{
    WorkspacePlan plan{};
    if (numAic == 0 || workCount == 0 || groupSize == 0) {
        return plan;
    }
    constexpr uint64_t BT = 64;
    constexpr uint64_t K = 128;
    constexpr uint64_t V = 128;
    constexpr uint64_t kMiniSegMax = 8ULL;
    (void)isVarlen;
    plan.blockDim = std::min(numAic, workCount);
    const uint64_t effChunks = std::max<uint64_t>(1ULL, maxSeqChunks64);
    constexpr uint64_t kScratchBytesBt64 = 568ULL * 1024ULL;

    const uint64_t stateFp32Stride  = AlignUp(K * V * sizeof(float), 512ULL);       // 64 KiB
    const uint64_t stateBf16Stride  = AlignUp(K * V * 2ULL, 512ULL);                // 32 KiB
    const uint64_t chunkKStride     = AlignUp(BT * K * 2ULL, 512ULL);               // 16 KiB
    const uint64_t chunkVStride     = AlignUp(BT * V * 2ULL, 512ULL);               // 16 KiB
    const uint64_t chunkPSDOSStride = AlignUp(2ULL * chunkKStride, 512ULL);         // 32 KiB (MiniUP+MiniM)
    const uint64_t chunkMatBf16     = AlignUp(BT * BT * 2ULL, 512ULL);              // 8 KiB
    const uint64_t chunkMetaStride  = AlignUp(8ULL * BT * sizeof(float), 512ULL);   // 2 KiB
    const uint64_t chunkSdStride    = 512ULL;                                       // 128 floats = 512 B
    const uint64_t chunkCacheStride = 5120ULL;                                      // 4 KiB CacheA + 1 KiB CacheMeta4

    const uint64_t redRowFloats = AlignUp(hv, 128ULL);
    const uint64_t redBytes = AlignUp(2ULL * plan.blockDim * redRowFloats * sizeof(float), 512ULL);
    const uint64_t budgetForUser =
        (kMaxWorkspaceBytes > sysWorkspaceBytes) ? (kMaxWorkspaceBytes - sysWorkspaceBytes) : 0ULL;

    // SPRINT V121/V122A/V123: CacheA-Everywhere (ZERO WinA, ZERO LastMeta4, ZERO MiniD in G==2!)
    // + 20-core Cooperative Pass0+1FA + Analytical Cost-Model 20-Core Asynchronous Helper Save1FB Ring!
    if (canCacheWinA4K && groupSize == 2ULL && effChunks > 80ULL) {
        constexpr uint64_t activeHeads = 2ULL;
        constexpr uint64_t miniSeg = kMiniSegMax;
        constexpr uint64_t kHelperScratchBytes = 400ULL * 1024ULL;
        constexpr uint64_t kSyncFlagsBytes = 8192ULL;
        const uint64_t activeCores = std::min(numAic, workCount);
        const uint64_t sharedB =
            AlignUp(AlignUp(2ULL * miniSeg * chunkMatBf16, 512ULL) + AlignUp(miniSeg * chunkMatBf16, 512ULL), 512ULL);
        const uint64_t cacheCands[] = {88ULL, 84ULL, 80ULL, 76ULL, 72ULL, 68ULL, 64ULL, 56ULL, 48ULL, 44ULL, 40ULL, 36ULL, 34ULL, 32ULL, 24ULL, 16ULL};
        const uint64_t tryBlockDims[2] = {
            (workCount < numAic) ? numAic : activeCores,
            activeCores
        };
        const uint32_t numBdTries = (workCount < numAic) ? 2U : 1U;
        for (uint32_t bdIdx = 0; bdIdx < numBdTries; ++bdIdx) {
            const uint64_t tryBd = tryBlockDims[bdIdx];
            const uint64_t extraCores = (tryBd > activeCores) ? (tryBd - activeCores) : 0ULL;
            const uint64_t tryRedBytes = AlignUp(2ULL * tryBd * redRowFloats * sizeof(float), 512ULL);
            const uint64_t maxK = (extraCores > 0ULL) ? ((activeCores + extraCores - 1ULL) / extraCores) : 0ULL;
            const uint64_t maxB = (extraCores > 0ULL) ? std::min<uint64_t>(maxK, 4ULL) : 0ULL;

            WorkspacePlan bestPlan{};
            double bestScore = 1e30;

            for (uint64_t segCand : cacheCands) {
                const uint64_t seg = std::min(effChunks, segCand);
                const uint64_t ckpt = (effChunks + seg - 1ULL) / seg;
                const uint64_t ckptB = AlignUp(activeHeads * ckpt * stateBf16Stride, 512ULL);
                const uint64_t winSRHeadB = AlignUp((seg + 1ULL) * stateBf16Stride, 512ULL) +
                                            AlignUp(seg * chunkVStride, 512ULL);
                const uint64_t winSRBufB = AlignUp(activeHeads * winSRHeadB, 512ULL);
                const uint64_t headSlotB = AlignUp(
                    winSRHeadB +
                    AlignUp(miniSeg * chunkMetaStride, 512ULL) +
                    AlignUp(miniSeg * chunkPSDOSStride, 512ULL) +
                    AlignUp(miniSeg * chunkKStride, 512ULL) +
                    AlignUp(miniSeg * chunkSdStride, 512ULL) +
                    AlignUp(effChunks * chunkCacheStride, 512ULL),
                    512ULL);
                const uint64_t allHeadsB = AlignUp(activeHeads * headSlotB, 512ULL);
                const uint64_t perCoreRaw = AlignUp(ckptB + sharedB + allHeadsB + kScratchBytesBt64, 512ULL);
                const uint64_t perCore = ((perCoreRaw & 16383ULL) == 0ULL || (perCoreRaw & 4095ULL) == 0ULL)
                    ? (perCoreRaw + 6656ULL)
                    : perCoreRaw;

                const uint64_t bMaxThis = (extraCores > 0ULL && ckpt >= 2ULL && seg >= 16ULL) ? maxB : 0ULL;
                for (uint64_t B = 0ULL; B <= bMaxThis; ++B) {
                    const uint64_t helperStride = kHelperScratchBytes + B * winSRBufB;
                    const uint64_t flagsB = (B > 0ULL) ? kSyncFlagsBytes : 0ULL;
                    const uint64_t coresTotalBytes = activeCores * perCore + extraCores * helperStride;
                    const uint64_t userBytes = AlignUp(coresTotalBytes + flagsB + tryRedBytes, 512ULL);
                    if (userBytes > budgetForUser) {
                        continue;
                    }
                    // SPRINT V127: Exact deterministic event-driven timeline simulation for staggered-stride ring!
                    // Calibrated on Atlas A2: Fwd1FB ~= 2.6/ch, Save1FB ~= 3.0/ch, Mini1B+P3+P4 ~= 9.2/ch
                    const uint64_t fwdChunks = (ckpt > 1ULL) ? (effChunks - seg) : 0ULL;
                    double score = 0.0;
                    if (B == 0ULL || ckpt <= 1ULL) {
                        score = static_cast<double>(fwdChunks) * 5.6 + static_cast<double>(effChunks) * 9.2;
                    } else {
                        const uint64_t firstSegCh = ((effChunks - 1ULL) % seg) + 1ULL;
                        const uint64_t stride = (maxK > 1ULL) ? (maxK + 1ULL) : 0ULL;
                        auto isLoc = [&](uint64_t r, int64_t s) -> bool {
                            if (stride == 0ULL || s <= 0 || s >= static_cast<int64_t>(ckpt) - 2) return false;
                            const uint64_t idx = (ckpt - 2ULL) - static_cast<uint64_t>(s);
                            return (idx % stride) == ((r + 1ULL) % stride);
                        };
                        uint64_t ownerT[20];
                        int64_t curS[20];
                        for (uint64_t r = 0ULL; r < maxK; ++r) {
                            ownerT[r] = seg * 122ULL;
                            curS[r] = static_cast<int64_t>(ckpt) - 2;
                            while (curS[r] >= 0 && isLoc(r, curS[r])) {
                                const uint64_t ch = (curS[r] == 0) ? firstSegCh : seg;
                                ownerT[r] += ch * 122ULL;
                                --curS[r];
                            }
                        }
                        uint64_t helperT = 0ULL;
                        uint64_t freeT[4] = {0ULL, 0ULL, 0ULL, 0ULL};
                        while (true) {
                            uint64_t bestR = maxK;
                            uint64_t bestOT = ~0ULL;
                            for (uint64_t r = 0ULL; r < maxK; ++r) {
                                if (curS[r] >= 0 && ownerT[r] < bestOT) {
                                    bestOT = ownerT[r];
                                    bestR = r;
                                }
                            }
                            if (bestR == maxK) break;
                            uint64_t bestF = 0ULL;
                            for (uint64_t f = 1ULL; f < B; ++f) {
                                if (freeT[f] < freeT[bestF]) bestF = f;
                            }
                            const int64_t s = curS[bestR];
                            const uint64_t ch = (s == 0) ? firstSegCh : seg;
                            const uint64_t startH = (helperT > freeT[bestF]) ? helperT : freeT[bestF];
                            helperT = startH + ch * 30ULL;
                            freeT[bestF] = ownerT[bestR];
                            const uint64_t startO = (ownerT[bestR] > helperT) ? ownerT[bestR] : helperT;
                            ownerT[bestR] = startO + ch * 92ULL;
                            --curS[bestR];
                            while (curS[bestR] >= 0 && isLoc(bestR, curS[bestR])) {
                                const uint64_t ch2 = (curS[bestR] == 0) ? firstSegCh : seg;
                                ownerT[bestR] += ch2 * 122ULL;
                                --curS[bestR];
                            }
                        }
                        uint64_t maxOT = 0ULL;
                        for (uint64_t r = 0ULL; r < maxK; ++r) {
                            if (ownerT[r] > maxOT) maxOT = ownerT[r];
                        }
                        score = static_cast<double>(fwdChunks) * 2.6 +
                                static_cast<double>(maxOT) * 0.1 +
                                static_cast<double>(ckpt) * 2.5;
                    }
                    if (!bestPlan.valid || score < bestScore) {
                        bestScore = score;
                        bestPlan.blockDim = tryBd;
                        bestPlan.segChunks = seg;
                        bestPlan.maxCkpt = ckpt;
                        bestPlan.ckptBytes = ckptB;
                        bestPlan.winSBytes = sharedB;
                        bestPlan.winRBytes = headSlotB;
                        bestPlan.winABytes = allHeadsB;
                        bestPlan.winMetaBytes = activeHeads | (B << 8);
                        bestPlan.coreStrideBytes = perCore;
                        bestPlan.globalRedOffset = coresTotalBytes + flagsB;
                        bestPlan.userWorkspaceBytes = userBytes;
                        bestPlan.totalWorkspaceBytes = userBytes + sysWorkspaceBytes;
                        bestPlan.cacheWinA4K = true;
                        bestPlan.valid = true;
                    }
                }
            }
            if (bestPlan.valid) {
                return bestPlan;
            }
        }
    }

    // Prefer activeHeads = 3 for G == 3 or G >= 6 (3+3+2 = 3 passes instead of 4 for G == 8!)
    uint64_t headCands[2] = {1ULL, 0ULL};
    uint32_t numHeadCands = 1U;
    if (groupSize == 3ULL || groupSize >= 6ULL) {
        headCands[0] = 3ULL;
        headCands[1] = 2ULL;
        numHeadCands = 2U;
    } else if (groupSize >= 2ULL) {
        headCands[0] = 2ULL;
    }

    // Two-Level BIG_SEG (up to 80 chunks = 5120 tokens!) + MINI_SEG = 8 (100% L2-hot P1B/P3/P4!)
    const uint64_t candidates[] = {80ULL, 76ULL, 72ULL, 64ULL, 56ULL, 48ULL, 44ULL, 40ULL, 36ULL, 32ULL, 24ULL, 16ULL, 8ULL, 4ULL, 2ULL, 1ULL};
    constexpr uint64_t kNumCands = sizeof(candidates) / sizeof(candidates[0]);
    for (uint32_t hcIdx = 0; hcIdx < numHeadCands; ++hcIdx) {
        const uint64_t activeHeads = headCands[hcIdx];
        const uint64_t maxCandIdx = (hcIdx == 0 && numHeadCands > 1U && groupSize >= 6ULL) ? 11ULL : kNumCands;
        for (uint64_t ci = 0; ci < maxCandIdx; ++ci) {
            const uint64_t seg = std::min(effChunks, candidates[ci]);
            const uint64_t miniSeg = std::min(seg, kMiniSegMax);
            const uint64_t ckpt = (effChunks + seg - 1ULL) / seg;
            const uint64_t ckptB = (ckpt > 1ULL) ? AlignUp(activeHeads * ckpt * stateFp32Stride, 512ULL) : 0ULL;

            const uint64_t sharedB =
                AlignUp(AlignUp(2ULL * miniSeg * chunkMatBf16, 512ULL) + AlignUp(miniSeg * chunkMatBf16, 512ULL), 512ULL);

            // Per active head slot:
            //   BIG_SEG (58 KiB/hc): WinS, WinR (aliases WinPRDOR in-place), WinA, WinMeta
            //   MINI_SEG (<= 8 chunks, 452 KiB fixed): MiniPSDOS (MiniUP+MiniM), MiniWM, MiniD, MiniSD
            const uint64_t headSlotB = AlignUp(
                AlignUp((seg + 1ULL) * stateBf16Stride, 512ULL) +
                AlignUp(seg * chunkVStride, 512ULL) +
                AlignUp(seg * chunkMatBf16, 512ULL) +
                AlignUp(seg * chunkMetaStride, 512ULL) +
                AlignUp(miniSeg * chunkPSDOSStride, 512ULL) +
                AlignUp(miniSeg * chunkKStride, 512ULL) +
                AlignUp(miniSeg * chunkMatBf16, 512ULL) +
                AlignUp(miniSeg * chunkSdStride, 512ULL),
                512ULL);
            const uint64_t allHeadsB = AlignUp(activeHeads * headSlotB, 512ULL);
            const uint64_t perCoreRaw = AlignUp(ckptB + sharedB + allHeadsB + kScratchBytesBt64, 512ULL);
            const uint64_t perCore = ((perCoreRaw & 16383ULL) == 0ULL || (perCoreRaw & 4095ULL) == 0ULL)
                ? (perCoreRaw + 6656ULL)
                : perCoreRaw;
            const uint64_t coresTotalBytes = plan.blockDim * perCore;
            const uint64_t userBytes = AlignUp(coresTotalBytes + redBytes, 512ULL);

            if (userBytes <= budgetForUser) {
                plan.segChunks = seg;
                plan.maxCkpt = ckpt;
                plan.ckptBytes = ckptB;
                plan.winSBytes = sharedB;
                plan.winRBytes = headSlotB;
                plan.winABytes = allHeadsB;
                plan.winMetaBytes = activeHeads;
                plan.coreStrideBytes = perCore;
                plan.globalRedOffset = coresTotalBytes;
                plan.userWorkspaceBytes = userBytes;
                plan.totalWorkspaceBytes = userBytes + sysWorkspaceBytes;
                plan.valid = true;
                return plan;
            }
        }
    }
    return plan;
}

} // namespace optiling::flash_gdn_grad
