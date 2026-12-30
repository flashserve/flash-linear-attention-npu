/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Native Ascend960DT (arch92, MIX_AIC_1_1) single-chunk cadence fused pipeline:
 * Producer (1 AIC + 1 AIV) and Consumer (1 AIC + 1 AIV) per active chain.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_ARCH92_PIPELINE_H
#define CHUNK_GATED_DELTA_RULE_FWD_ARCH92_PIPELINE_H

#include <type_traits>
#include "chunk_gated_delta_rule_fwd_arch92_common.h"
#include "chunk_gated_delta_rule_fwd_arch92_cube.h"
#include "chunk_gated_delta_rule_fwd_arch92_vector.h"

namespace ChunkGatedDeltaRuleFwdArch92 {

__aicore__ inline bool UseTwoProducers(const FusedTilingData &td)
{
    return td.chainCount > 0U &&
           (td.launchGroups == 3U * td.chainCount || td.launchGroups == 4U * td.chainCount);
}

__aicore__ inline uint32_t ActiveSlots(const FusedTilingData &td)
{
    if (UseTwoProducers(td)) {
        return td.chainCount;
    }
    return td.launchGroups > 1U ? (td.launchGroups >> 1) : 1U;
}

__aicore__ inline ChainLoc ResolveChain(const FusedTilingData &td, GM_ADDR cuSeqlens,
                                        uint32_t chainIdx)
{
    ChainLoc loc{};
    loc.hv = static_cast<int64_t>(chainIdx) % td.valueHeads;
    const int64_t sequence = static_cast<int64_t>(chainIdx) / td.valueHeads;
    loc.kh = loc.hv / (td.valueHeads / td.keyHeads);
    // The first active value head of a GVA group publishes Q/K in this wave.
    const uint32_t slot = chainIdx % ActiveSlots(td);
    const uint32_t withinHead = static_cast<uint32_t>(loc.hv - loc.kh * (td.valueHeads / td.keyHeads));
    loc.matrixBase = slot * kRingChunks;
    loc.normBase = (slot > withinHead ? slot - withinHead : 0U) * kRingChunks;
    loc.batch = sequence;
    loc.seq = sequence;
    if (td.varlen != 0) {
        GlobalTensor<int64_t> cu;
        cu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(cuSeqlens));
        loc.batch = 0;
        int64_t prefix = 0;
        for (int64_t s = 0; s < sequence; ++s) {
            const int64_t len = cu.GetValue(s + 1) - cu.GetValue(s);
            prefix += len > 0 ? (len + kChunk - 1) / kChunk : 0;
        }
        loc.tokenBegin = cu.GetValue(sequence);
        loc.tokenEnd = cu.GetValue(sequence + 1);
        loc.chunkBase = prefix;
        loc.chunks = loc.tokenEnd > loc.tokenBegin
                         ? (loc.tokenEnd - loc.tokenBegin + kChunk - 1) / kChunk
                         : 0;
    } else {
        loc.chunkBase = sequence * td.chunksPerBatch;
        loc.chunks = td.chunksPerBatch;
        loc.tokenBegin = 0;
        loc.tokenEnd = td.tokens;
    }
    const int64_t length = loc.tokenEnd > loc.tokenBegin ? loc.tokenEnd - loc.tokenBegin : 0;
    loc.tailRows = length == 0 ? 0 : (length - 1) % kChunk + 1;
    return loc;
}

using GateType = DTYPE_BETA;

__aicore__ inline void ReadRows(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src,
                                int64_t offset, uint32_t rows, uint32_t heads)
{
    if (rows == 0) {
        return;
    }
    DataCopyExtParams cp{};
    cp.blockCount = rows;
    cp.blockLen = kDim * sizeof(bfloat16_t);
    cp.srcStride = (heads - 1) * cp.blockLen;
    DataCopyPadExtParams<bfloat16_t> pad{};
    DataCopyPad(dst, src[offset], cp, pad);
}

// ======================= Consumer Role (1 AIC : 1 AIV) =======================
template <bool WriteH>
class ConsumerRole {
public:
    __aicore__ inline void Init(GM_ADDR v, GM_ADDR a, GM_ADDR rawG, GM_ADDR beta,
                                GM_ADDR o, GM_ADDR h, GM_ADDR aLog, GM_ADDR dtBias,
                                GM_ADDR initialState, GM_ADDR finalState, GM_ADDR workspace,
                                const FusedTilingData &td)
    {
        (void)a;
        td_ = td;
        GM_ADDR userWs = GetUserWorkspace(workspace);
        gmV_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v));
        gmT_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            userWs + td.normalizedQKOffset / 2));
        gmAPrime_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            userWs + td.workspaceOffset));
        gmNormQ_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            userWs + td.normalizedQKOffset));
        gmNormK_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            userWs + td.normalizedQKOffset +
            static_cast<uint64_t>(ActiveSlots(td)) * kRingChunks * kChunkElems * sizeof(bfloat16_t)));
        gmG_.SetGlobalBuffer(reinterpret_cast<__gm__ GateType *>(rawG));
        gmBeta_.SetGlobalBuffer(reinterpret_cast<__gm__ GateType *>(beta));
        gmO_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(o));
        if constexpr (WriteH) {
            gmH_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(h));
        }
        if (td.hasALog != 0) {
            gmALog_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLog));
        }
        if (td.hasDtBias != 0) {
            gmDtBias_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dtBias));
        }
        if (initialState != nullptr) {
            hasInitial_ = true;
            if (td.stateFp32 != 0) {
                gmInitF_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(initialState));
            } else {
                gmInitB_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(initialState));
            }
        }
        if (finalState != nullptr) {
            if (td.stateFp32 != 0) {
                gmFinalF_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(finalState));
            } else {
                gmFinalB_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(finalState));
            }
        }
    }

    __aicore__ inline void RunAiv(GM_ADDR cuSeqlens, uint32_t chain, bool idle)
    {
        InitBuffersCommon();
        InitBuffersAiv();
        GenerateScanIndices(ubShift_);
        PipeBarrier<PIPE_V>();

        pairSync_ = UseTwoProducers(td_);
        totalGens_ = pairSync_ ? (static_cast<int64_t>(td_.maxChunks) + 1) / 2
                               : static_cast<int64_t>(td_.maxChunks);
        loc_ = idle ? ChainLoc{} : ResolveChain(td_, cuSeqlens, chain);
        // Prime both K UB slot releases before the chunk loop.
        SetFlag<HardEvent::MTE3_MTE2>(1);
        SetFlag<HardEvent::MTE3_MTE2>(2);
        // Prime normalized K/Q generations 0 and 1.
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64NormalizedKFlagIds[0]);
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64NormalizedQFlagIds[0]);
        if (totalGens_ >= 2) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64NormalizedKFlagIds[1]);
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64NormalizedQFlagIds[1]);
        }
        if (loc_.chunks == 0 && !idle) {
            LoadInitialState(kConsInitStateEvent);
            ConvertInitialState(kConsInitStateEvent);
        }
        if (loc_.chunks != 0) {
            RunAivPrologue();
        }
        const int64_t maxChunks = static_cast<int64_t>(td_.maxChunks);
        for (int64_t iteration = 0; iteration < maxChunks; ++iteration) {
            if (iteration < loc_.chunks) {
                const int64_t next = iteration + 1;
                if (next < loc_.chunks) {
                    PrepareTailT(next);
                    PrepareLoadedGate(next);
                    IssueNormalizedQKLoad(next);
                    if (next + 1 < loc_.chunks) {
                        IssueGateInputs(next + 1);
                        IssueV(next + 1);
                    }
                    ComputeNextVb(next);
                    ComputeNormalizedK(next);
                }
                RunAivAfterWu(iteration);
            } else {
                // Short/empty/idle chain still joins every global K/Q generation.
                WaitNormalizedK(iteration);
                ReleaseNormalizedK(iteration);
                WaitNormalizedQ(iteration);
                ReleaseNormalizedQ(iteration);
            }
        }

        for (uint32_t slot = 0; slot < 2; ++slot) {
            WaitFlag<HardEvent::MTE3_MTE2>(1 + slot);
        }
        const int64_t releaseDrainBegin = loc_.chunks >= 2 ? loc_.chunks - 2 : 0;
        for (int64_t chunk = releaseDrainBegin; chunk < loc_.chunks; ++chunk) {
            const uint32_t parity = static_cast<uint32_t>(chunk & 1);
            WaitFlag<HardEvent::V_MTE2>(kConsVReleaseEventIds[parity]);
            WaitFlag<HardEvent::V_MTE2>(kConsQReleaseEventIds[parity]);
        }
        if (ubOSBArmed_) {
            WaitFlag<HardEvent::MTE3_V>(1);
            ubOSBArmed_ = false;
        }
        if (ubWArmed_) {
            WaitFlag<HardEvent::MTE3_V>(2);
            ubWArmed_ = false;
        }
        if (ubUArmed_) {
            WaitFlag<HardEvent::MTE3_V>(3);
            ubUArmed_ = false;
        }
        if (ubRightArmed_) {
            WaitFlag<HardEvent::MTE3_V>(4);
            ubRightArmed_ = false;
        }
        if (ubStateBArmed_) {
            WaitFlag<HardEvent::MTE3_V>(5);
            ubStateBArmed_ = false;
        }
        if constexpr (WriteH) {
            if (hExportReleaseArmed_) {
                WaitFlag<HardEvent::MTE3_V>(kConsHExportMte3VEvent);
                hExportReleaseArmed_ = false;
            }
        }
        if (!idle && td_.storeFinalState != 0) {
            const int64_t offset = (loc_.seq * td_.valueHeads + loc_.hv) * kStateElems;
            if (td_.stateFp32 != 0) {
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(gmFinalF_[offset], ubStateF_, kStateElems);
            } else {
                Bf16PanelsToNd128x128(ubInitB_, ubStateB_);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(gmFinalB_[offset], ubInitB_, kStateElems);
            }
        }
    }

    __aicore__ inline void RunAic(GM_ADDR cuSeqlens, uint32_t chain, bool idle)
    {
        InitBuffersCommon();
        InitBuffersAic();
        pairSync_ = UseTwoProducers(td_);
        totalGens_ = pairSync_ ? (static_cast<int64_t>(td_.maxChunks) + 1) / 2
                               : static_cast<int64_t>(td_.maxChunks);
        loc_ = idle ? ChainLoc{} : ResolveChain(td_, cuSeqlens, chain);
        // Prime T and APrime generations 0 and 1.
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[0]);
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64APrimeBarrierFlagIds[0]);
        if (totalGens_ >= 2) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[1]);
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64APrimeBarrierFlagIds[1]);
        }
        const int64_t maxChunks = static_cast<int64_t>(td_.maxChunks);
        for (int64_t chunk = 0; chunk < maxChunks; ++chunk) {
            const int64_t gen = pairSync_ ? (chunk >> 1) : chunk;
            const uint32_t genSlot = static_cast<uint32_t>(gen & 1);
            const bool doWait = !pairSync_ || ((chunk & 1) == 0);
            const bool doRelease = (!pairSync_ || ((chunk & 1) == 1)) && (gen + 2 < totalGens_);
            if (doWait) {
                CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[genSlot]);
            }
            if (chunk < loc_.chunks) {
                RunCubePrepare(chunk, genSlot, doWait, doRelease);
                RunCubeQs(chunk);
                RunCubeAfterWu(chunk);
            } else {
                if (doRelease) {
                    CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[genSlot]);
                }
                if (doWait) {
                    CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64APrimeBarrierFlagIds[genSlot]);
                }
                if (doRelease) {
                    CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64APrimeBarrierFlagIds[genSlot]);
                }
            }
        }
        // Drain final T and APrime MTE1->MTE2 releases symmetrically.
        if (loc_.chunks >= 2) {
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(1);
            WaitFlag<HardEvent::MTE1_MTE2>(kConsAPrimeReleaseEventIds[0]);
            WaitFlag<HardEvent::MTE1_MTE2>(kConsAPrimeReleaseEventIds[1]);
        } else if (loc_.chunks == 1) {
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(kConsAPrimeReleaseEventIds[0]);
        }
    }

private:
    __aicore__ inline void InitBuffersCommon()
    {
        OnChipBuffer buf;
        ubD_ = buf.GetBuffer<BufferType::ASCEND_UB, float>(kCUbD);
        ubVNew_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbVNew);
        ubO_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbO);
        l1H_[0] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kCL1H0);
        l1H_[1] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kCL1H1);
        l1VNew_ = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kCL1VNew);
        l1Right_ = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kCL1Right);
        for (uint32_t slot = 0; slot < 2; ++slot) {
            l1T_[slot] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                kCL1T + slot * kCL1TSlotBytes);
            l1W_[slot] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                kCL1W + slot * kCL1Slot16);
            l1U_[slot] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                kCL1U + slot * kCL1Slot16);
            l1QExp_[slot] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                kCL1QExp + slot * kCL1Slot16);
            l1K_[slot] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                kCL1K + slot * kCL1Slot16);
            l1APrime_[slot] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                kCL1APrime + slot * kCL1APrimeSlotBytes);
        }
    }

    __aicore__ inline void InitBuffersAiv()
    {
        OnChipBuffer buf;
        ubStateF_ = buf.GetBuffer<BufferType::ASCEND_UB, float>(kCUbStateF);
        ubStateB_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbStateB);
        ubInitB_ = ubD_.ReinterpretCast<bfloat16_t>();
        ubP_ = buf.GetBuffer<BufferType::ASCEND_UB, float>(kCUbP);
        ubDecay_[0] = ubP_;
        ubDecay_[1] = ubP_[64];
        ubScratch_ = ubP_[128];
        ubOSB_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbOS);
        ubU_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbU);
        ubRight_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbRight);
        ubW_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbW);
        ubQ_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbQ);
        ubK_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbK);
        for (uint32_t slot = 0; slot < 2; ++slot) {
            ubV_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(
                kCUbV + slot * kCUbVSlotBytes);
        }
        ubQHat_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbQHat);
        ubKHat_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbKHat);
        ubZeroBf_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbZero);
        if constexpr (WriteH) {
            ubHExport_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbHExport);
        }
        for (uint32_t gateSlot = 0; gateSlot < 3; ++gateSlot) {
            ubG_[gateSlot] = buf.GetBuffer<BufferType::ASCEND_UB, float>(
                kCUbGates + gateSlot * kCUbGateSlotBytes);
            ubEnergy_[gateSlot] = ubG_[gateSlot][64];
            ubBeta_[gateSlot] = ubG_[gateSlot][128];
            ubEnergyRecip_[gateSlot] = ubG_[gateSlot][320];
        }
        ubShift_ = buf.GetBuffer<BufferType::ASCEND_UB, uint32_t>(kCUbShift);
    }

    __aicore__ inline void InitBuffersAic()
    {
        OnChipBuffer buf;
        l0A0_ = buf.GetBuffer<BufferType::ASCEND_L0A, bfloat16_t>(kL0Bank0);
        l0A1_ = buf.GetBuffer<BufferType::ASCEND_L0A, bfloat16_t>(kL0Bank1);
        l0APrime_ = l0A1_[kL0APrimeOffset];
        l0B0_ = buf.GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(kL0B0);
        l0B1_ = buf.GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(kL0B1);
        l0B2_ = buf.GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(kL0B2);
        l0B3_ = buf.GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(kL0B3);
        l0C0_ = buf.GetBuffer<BufferType::ASCEND_L0C, float>(kL0C0);
        l0C1_ = buf.GetBuffer<BufferType::ASCEND_L0C, float>(kL0C1);
        l0C2_ = buf.GetBuffer<BufferType::ASCEND_L0C, float>(kL0C2);
        l0CQS_[0] = buf.GetBuffer<BufferType::ASCEND_L0C, float>(kL0CQS0);
        l0CQS_[1] = buf.GetBuffer<BufferType::ASCEND_L0C, float>(kL0CQS1);
    }

    __aicore__ inline void LoadInitialState(int32_t eventId = kConsInitStateEvent)
    {
        const int64_t offset = (loc_.seq * td_.valueHeads + loc_.hv) * kStateElems;
        if (hasInitial_) {
            if (td_.stateFp32 != 0) {
                DataCopy(ubStateF_, gmInitF_[offset], kStateElems);
            } else {
                DataCopy(ubInitB_, gmInitB_[offset], kStateElems);
            }
            SetFlag<HardEvent::MTE2_V>(eventId);
        } else {
            Duplicate(ubStateF_, 0.0f, kStateElems);
            Duplicate(ubStateB_, static_cast<bfloat16_t>(0), kStateElems);
        }
    }

    __aicore__ inline void ConvertInitialState(int32_t eventId = kConsInitStateEvent)
    {
        if (hasInitial_) {
            WaitFlag<HardEvent::MTE2_V>(eventId);
            if (td_.stateFp32 != 0) {
                StateMirrorVF(ubStateF_, ubStateB_);
            } else {
                StateWidenVF(ubInitB_, ubStateF_, ubStateB_);
            }
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
    }

    __aicore__ inline void RunAivPrologue()
    {
        IssueGateInputs(0);
        IssueV(0);
        PrepareLoadedGate(0, true);
        if (loc_.chunks > 1) {
            IssueGateInputs(1);
            IssueV(1);
        }
        ComputeNextVb(0);
        UploadNextVb(0);
        IssueNormalizedQKLoad(0);
        ComputeNormalizedK(0);
        UploadNormalizedK(0);
        ConsumeNormalizedQ(0);
        ConvertInitialState();
        PrepareTailT(0);
        WaitFlag<HardEvent::V_S>(1);
        const int64_t rows0 = loc_.chunks == 1 ? loc_.tailRows : kChunk;
        chunkDecay_[0] = ubEnergy_[0].GetValue(rows0 - 1);
        PrepareCurrentStateHalf(0, 0);
        PrepareCurrentStateHalf(0, 1);
        StateDecayVF(ubStateF_, chunkDecay_[0]);
        PipeBarrier<PIPE_V>();
        PrepareRightDecay(0);
    }

    __aicore__ inline void PrepareCurrentStateHalf(int64_t chunk, uint32_t half)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        LocalTensor<bfloat16_t> hPanel = l1H_[slot][half * (kStateElems / 2)];
        LocalTensor<bfloat16_t> statePanel = ubStateB_[half * (kStateElems / 2)];
        CopyNzToL1(hPanel, statePanel, kDim, kHalfDim, kDim, 0);
        if constexpr (WriteH) {
            ExportHState(chunk, half, statePanel);
        }
        if (half != 0) {
            SetFlag<HardEvent::MTE3_V>(5);
            ubStateBArmed_ = true;
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsS1);
        } else {
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsS);
        }
    }

    __attribute__((noinline)) __aicore__ void ExportHState(
        int64_t chunk, uint32_t half, LocalTensor<bfloat16_t> statePanel)
    {
        const int64_t tile = loc_.chunkBase + chunk;
        const int64_t tileBase = (tile * td_.valueHeads + loc_.hv) * kStateElems + half * kHalfDim;
        DataCopyExtParams params{};
        params.blockCount = static_cast<uint16_t>(kChunk);
        params.blockLen = static_cast<uint32_t>(kHalfDim * sizeof(bfloat16_t));
        params.srcStride = 0;
        params.dstStride = static_cast<uint32_t>((kDim - kHalfDim) * sizeof(bfloat16_t));
        params.rsv = 0;
        for (uint32_t rowBlock = 0; rowBlock < 2; ++rowBlock) {
            if (hExportReleaseArmed_) {
                WaitFlag<HardEvent::MTE3_V>(kConsHExportMte3VEvent);
                hExportReleaseArmed_ = false;
            }
            const uint32_t rowBegin = rowBlock * static_cast<uint32_t>(kChunk);
            Bf16PanelsToNd64x64(ubHExport_, statePanel, rowBegin);
            SetFlag<HardEvent::V_MTE3>(4);
            WaitFlag<HardEvent::V_MTE3>(4);
            DataCopyPad(gmH_[tileBase + static_cast<int64_t>(rowBegin) * kDim], ubHExport_, params);
            SetFlag<HardEvent::MTE3_V>(kConsHExportMte3VEvent);
            hExportReleaseArmed_ = true;
        }
    }

    __aicore__ inline void PrepareTailT(int64_t chunk)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk,
                                 chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        if (window.rows == kChunk) {
            return;
        }
        Duplicate(ubZeroBf_, static_cast<bfloat16_t>(0), kHalfRows * kChunk);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyNzToL1(l1T_[chunk & 1], ubZeroBf_, kHalfRows, kChunk, kChunk, 0);
        CopyNzToL1(l1T_[chunk & 1], ubZeroBf_, kHalfRows, kChunk, kChunk, kHalfRows);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsTailT);
    }

    __aicore__ inline void RunAivAfterWu(int64_t chunk)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk,
                                 chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t rows = static_cast<uint32_t>(window.rows);

        CrossCoreWaitFlag<0x4, PIPE_V>(kConsP);
        WaitFlag<HardEvent::V_S>(2);
        if (ubRightArmed_) {
            WaitFlag<HardEvent::MTE3_V>(4);
            ubRightArmed_ = false;
        }
        Right64NzVF(ubVNew_, ubRight_, ubDecay_[slot]);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyNzToL1(l1Right_, ubRight_, kChunk, kHalfDim, kChunk, 0);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsRight);

        CrossCoreWaitFlag<0x4, PIPE_V>(kConsP1);
        LocalTensor<bfloat16_t> vNewC2 = ubVNew_[kChunk * kHalfDim];
        LocalTensor<bfloat16_t> rightC2 = ubRight_[kChunk * kHalfDim];
        Right64NzVF(vNewC2, rightC2, ubDecay_[slot]);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        LocalTensor<bfloat16_t> l1RightC2 = l1Right_[kChunk * kHalfDim];
        CopyNzToL1(l1RightC2, rightC2, kChunk, kHalfDim, kChunk, 0);
        SetFlag<HardEvent::MTE3_V>(4);
        ubRightArmed_ = true;
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsRight1);
        const bool hasNext = chunk + 1 < loc_.chunks;
        float nextDecay = 1.0f;
        if (hasNext) {
            UploadNextVb(chunk + 1);
            UploadNormalizedK(chunk + 1);
            WaitFlag<HardEvent::V_S>(1);
            const uint32_t nextSlot = static_cast<uint32_t>((chunk + 1) & 1);
            const uint32_t nextGateSlot = static_cast<uint32_t>((chunk + 1) % 3);
            const int64_t nextRows = chunk + 2 == loc_.chunks ? loc_.tailRows : kChunk;
            nextDecay = ubEnergy_[nextGateSlot].GetValue(nextRows - 1);
            chunkDecay_[nextSlot] = nextDecay;
        }

        CrossCoreWaitFlag<0x4, PIPE_V>(kConsD);
        if (ubStateBArmed_) {
            WaitFlag<HardEvent::MTE3_V>(5);
            ubStateBArmed_ = false;
        }
        if (hasNext) {
            StateAddDecayD64VF<true>(ubStateF_, ubStateB_, ubD_, 0, nextDecay);
        } else {
            StateAddDecayD64VF<false>(ubStateF_, ubStateB_, ubD_, 0, 1.0f);
        }
        PipeBarrier<PIPE_V>();
        if (hasNext) {
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            PrepareCurrentStateHalf(chunk + 1, 0);
            PrepareRightDecay(chunk + 1);
        }
        CrossCoreWaitFlag<0x4, PIPE_V>(kConsD1);
        LocalTensor<float> dC2 = ubD_[kDim * kHalfDim];
        if (hasNext) {
            StateAddDecayD64VF<true>(ubStateF_, ubStateB_, dC2, kHalfDim, nextDecay);
        } else {
            StateAddDecayD64VF<false>(ubStateF_, ubStateB_, dC2, kHalfDim, 1.0f);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        if (hasNext) {
            PrepareCurrentStateHalf(chunk + 1, 1);
            ConsumeNormalizedQ(chunk + 1);
        }
        CrossCoreWaitFlag<0x4, PIPE_MTE3>(kConsOL);
        if (rows != 0) {
            DataCopyExtParams params{};
            params.blockCount = static_cast<uint16_t>(rows);
            params.blockLen = kDim * sizeof(bfloat16_t);
            params.dstStride = static_cast<uint32_t>((td_.valueHeads - 1) * kDim * sizeof(bfloat16_t));
            const int64_t token = loc_.batch * td_.tokens + window.tokenStart;
            DataCopyPad(gmO_[(token * td_.valueHeads + loc_.hv) * kDim], ubO_, params);
        }
    }

    __aicore__ inline void WaitNormalizedK(int64_t chunk)
    {
        if (!pairSync_ || ((chunk & 1) == 0)) {
            const int64_t gen = pairSync_ ? (chunk >> 1) : chunk;
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64NormalizedKFlagIds[gen & 1]);
        }
    }

    __aicore__ inline void ReleaseNormalizedK(int64_t chunk)
    {
        const int64_t gen = pairSync_ ? (chunk >> 1) : chunk;
        if ((!pairSync_ || ((chunk & 1) == 1)) && gen + 2 < totalGens_) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64NormalizedKFlagIds[gen & 1]);
        }
    }

    __aicore__ inline void WaitNormalizedQ(int64_t chunk)
    {
        if (!pairSync_ || ((chunk & 1) == 0)) {
            const int64_t gen = pairSync_ ? (chunk >> 1) : chunk;
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64NormalizedQFlagIds[gen & 1]);
        }
    }

    __aicore__ inline void ReleaseNormalizedQ(int64_t chunk)
    {
        const int64_t gen = pairSync_ ? (chunk >> 1) : chunk;
        if ((!pairSync_ || ((chunk & 1) == 1)) && gen + 2 < totalGens_) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64NormalizedQFlagIds[gen & 1]);
        }
    }

    __aicore__ inline void IssueNormalizedQKLoad(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        LocalTensor<bfloat16_t> kBuffer = slot == 0 ? ubKHat_ : ubK_;
        LocalTensor<bfloat16_t> qBuffer = slot == 0 ? ubQHat_ : ubQ_;
        WaitFlag<HardEvent::MTE3_MTE2>(1 + slot);
        const int64_t offset = (loc_.normBase + (chunk & (kRingChunks - 1))) * kChunkElems;
        WaitNormalizedK(chunk);
        DataCopy(kBuffer, gmNormK_[offset], kChunkElems);
        ReleaseNormalizedK(chunk);
        SetFlag<HardEvent::MTE2_MTE3>(slot);
        SetFlag<HardEvent::MTE2_V>(kConsKEvent);

        if (chunk >= 2) {
            WaitFlag<HardEvent::V_MTE2>(kConsQReleaseEventIds[slot]);
        }
        WaitNormalizedQ(chunk);
        DataCopy(qBuffer, gmNormQ_[offset], kChunkElems);
        ReleaseNormalizedQ(chunk);
        SetFlag<HardEvent::MTE2_V>(kConsQEvent);
    }

    __aicore__ inline void ComputeNormalizedK(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(chunk % 3);
        LocalTensor<bfloat16_t> kBuffer = slot == 0 ? ubKHat_ : ubK_;
        WaitFlag<HardEvent::MTE2_V>(kConsKEvent);
        if (ubWArmed_) {
            WaitFlag<HardEvent::MTE3_V>(2);
            ubWArmed_ = false;
        }
        KHatKbgNzVF(kBuffer, ubW_, ubBeta_[gateSlot], ubEnergy_[gateSlot]);
    }

    __aicore__ inline void UploadNormalizedK(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        LocalTensor<bfloat16_t> kBuffer = slot == 0 ? ubKHat_ : ubK_;
        WaitFlag<HardEvent::MTE2_MTE3>(slot);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyNzToL1(l1K_[slot], kBuffer, kChunk, kDim, kChunk, 0);
        SetFlag<HardEvent::MTE3_MTE2>(1 + slot);
        CopyNzToL1(l1W_[slot], ubW_, kChunk, kDim, kChunk, 0);
        SetFlag<HardEvent::MTE3_V>(2);
        ubWArmed_ = true;
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsW);
    }

    __aicore__ inline void ConsumeNormalizedQ(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(chunk % 3);
        LocalTensor<bfloat16_t> qBuffer = slot == 0 ? ubQHat_ : ubQ_;
        WaitFlag<HardEvent::MTE2_V>(kConsQEvent);
        if (ubOSBArmed_) {
            WaitFlag<HardEvent::MTE3_V>(1);
            ubOSBArmed_ = false;
        }
        QHatExpNzVF(qBuffer, ubOSB_, ubEnergy_[gateSlot]);
        SetFlag<HardEvent::V_MTE2>(kConsQReleaseEventIds[slot]);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        CopyNzToL1(l1QExp_[slot], ubOSB_, kChunk, kDim, kChunk, 0);
        SetFlag<HardEvent::MTE3_V>(1);
        ubOSBArmed_ = true;
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsQExp);
    }

    __aicore__ inline void IssueGateInputs(int64_t chunk)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk,
                                 chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t gateSlot = static_cast<uint32_t>(chunk % 3);
        if (window.rows < kChunk) {
            Duplicate(ubG_[gateSlot], 0.0f, kChunk);
            Duplicate(ubBeta_[gateSlot], 0.0f, kChunk);
        }
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
        const int64_t offset = (loc_.batch * td_.valueHeads + loc_.hv) * td_.tokens + window.tokenStart;
        CopyGmToUb(ubG_[gateSlot].template ReinterpretCast<GateType>(), gmG_, offset,
                   static_cast<uint32_t>(window.rows));
        CopyGmToUb(ubBeta_[gateSlot].template ReinterpretCast<GateType>(), gmBeta_, offset,
                   static_cast<uint32_t>(window.rows));
        SetFlag<HardEvent::MTE2_V>(kConsGateEvent);
    }

    __aicore__ inline void IssueV(int64_t chunk)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk,
                                 chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t rows = static_cast<uint32_t>(window.rows);
        if (chunk >= 2) {
            WaitFlag<HardEvent::V_MTE2>(kConsVReleaseEventIds[slot]);
        }
        if (rows < kChunk) {
            Duplicate(ubV_[slot], static_cast<bfloat16_t>(0), kChunkElems);
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
        }
        if (td_.sequenceMajor) {
            ReadRows(ubV_[slot], gmV_,
                     ((loc_.batch * td_.tokens + window.tokenStart) * td_.valueHeads + loc_.hv) * kDim,
                     rows, static_cast<uint32_t>(td_.valueHeads));
        } else {
            CopyGmToUb(ubV_[slot], gmV_,
                       ((loc_.batch * td_.valueHeads + loc_.hv) * td_.tokens + window.tokenStart) * kDim,
                       rows * static_cast<uint32_t>(kDim));
        }
        SetFlag<HardEvent::MTE2_V>(kConsVEventIds[slot]);
    }

    __aicore__ inline void PrepareLoadedGate(int64_t chunk, bool includeInitial = false)
    {
        const uint32_t gateSlot = static_cast<uint32_t>(chunk % 3);
        WaitFlag<HardEvent::MTE2_V>(kConsGateEvent);
        if constexpr (std::is_same_v<GateType, bfloat16_t>) {
            ExpandGateBf16(ubG_[gateSlot], ubBeta_[gateSlot]);
            PipeBarrier<PIPE_V>();
        }
        float aLog = 0.0f;
        float dtBias = 0.0f;
        if (td_.hasALog != 0) {
            aLog = gmALog_.GetValue(loc_.hv);
        }
        if (td_.hasDtBias != 0) {
            dtBias = gmDtBias_.GetValue(loc_.hv);
        }
        PrepareGateBetaVF(ubG_[gateSlot], ubBeta_[gateSlot], aLog, dtBias,
                          td_.gateSoftplus != 0, td_.writeBetaEff != 0,
                          td_.allowNegEigval != 0 ? 2.0f : 1.0f);
        PipeBarrier<PIPE_V>();
        CumsumEnergyVF(ubG_[gateSlot], ubEnergy_[gateSlot], ubEnergyRecip_[gateSlot], ubShift_);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(1);
        if (includeInitial) {
            LoadInitialState(kConsInitStateEvent);
        }
    }

    __aicore__ inline void PrepareRightDecay(int64_t chunk)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk,
                                 chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(chunk % 3);
        const bool gateRatioSafe = GateRatioSafe(ubG_[gateSlot], ubScratch_, static_cast<uint32_t>(window.rows));
        const float gLast = ubG_[gateSlot].GetValue(window.rows - 1);
        const float lastEnergy = chunkDecay_[slot];
        DecayVF(ubDecay_[slot], ubG_[gateSlot], ubEnergyRecip_[gateSlot], gLast, lastEnergy,
                gateRatioSafe);
        SetFlag<HardEvent::V_S>(2);
    }

    __aicore__ inline void ComputeNextVb(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(chunk % 3);
        WaitFlag<HardEvent::MTE2_V>(kConsVEventIds[slot]);
        if (ubUArmed_) {
            WaitFlag<HardEvent::MTE3_V>(3);
            ubUArmed_ = false;
        }
        ScaleVbNzVF(ubV_[slot], ubU_, ubBeta_[gateSlot]);
        SetFlag<HardEvent::V_MTE2>(kConsVReleaseEventIds[slot]);
    }

    __aicore__ inline void UploadNextVb(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyNzToL1(l1U_[slot], ubU_, kChunk, kDim, kChunk, 0);
        SetFlag<HardEvent::MTE3_V>(3);
        ubUArmed_ = true;
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsU);
    }

    __aicore__ inline void LoadT(int64_t chunk)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk,
                                 chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        Nd2NzParams params{};
        params.ndNum = 1;
        params.nValue = static_cast<uint32_t>(window.rows);
        params.dValue = 64;
        params.srcDValue = 64;
        params.srcNdMatrixStride = 0;
        params.dstNzC0Stride = 64;
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = 0;
        const int64_t offset = (loc_.matrixBase + (chunk & (kRingChunks - 1))) * kMatrixElems;
        DataCopy(l1T_[chunk & 1], gmT_[offset], params);
    }

    __aicore__ inline void RunCubePrepare(int64_t chunk, uint32_t genSlot,
                                          bool doWait, bool doRelease)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        if (chunk >= 2) {
            WaitFlag<HardEvent::MTE1_MTE2>(slot);
        }
        if (chunk + 1 == loc_.chunks && loc_.tailRows < kChunk) {
            CrossCoreWaitFlag<0x4, PIPE_MTE2>(kConsTailT);
        }
        LoadT(chunk);
        if (doRelease) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[genSlot]);
        }
        SetFlag<HardEvent::MTE2_MTE1>(slot);

        if (doWait) {
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64APrimeBarrierFlagIds[genSlot]);
        }
        if (chunk >= 2) {
            WaitFlag<HardEvent::MTE1_MTE2>(kConsAPrimeReleaseEventIds[slot]);
        }
        const int64_t offset = (loc_.matrixBase + (chunk & (kRingChunks - 1))) * kMatrixElems;
        DataCopy(l1APrime_[slot], gmAPrime_[offset], kMatrixElems);
        if (doRelease) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64APrimeBarrierFlagIds[genSlot]);
        }
        SetFlag<HardEvent::MTE2_MTE1>(2 + slot);

        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsW);
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        LoadA(l0A0_, l1T_[slot], 64, 64, false);
        SetFlag<HardEvent::MTE1_MTE2>(slot);
        LoadB(l0B0_, l1W_[slot], 128, 64, true);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[1]);
        IssueMm(l0A0_, l0B0_, l0C2_, 64, 128, 64, true);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsU);
        LoadB(l0B1_, l1U_[slot], 128, 64, true);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixB16L1Matrix(l1W_[slot], l0C2_, 64, 128, 64);
        SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[1]);
        SetFlag<HardEvent::FIX_MTE1>(0);

        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[0]);
        IssueMm(l0A0_, l0B1_, l0C0_, 64, 128, 64, true);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
    }

    __aicore__ inline void RunCubeQs(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const bool stateVFirst = td_.stateVFirst != 0;
        LocalTensor<float> qs = l0CQS_[slot];
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsQExp);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsS);
        if (stateVFirst) {
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsS1);
        }
        LoadA(l0A1_, l1QExp_[slot], 64, 128, false);
        if (stateVFirst) {
            LoadBStateVFirst(l0B2_, l1H_[slot], 0);
        } else {
            LoadB(l0B2_, l1H_[slot], 64, 128, true);
        }
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[2 + 3 * static_cast<int32_t>(slot)]);
        IssueMm(l0A1_, l0B2_, qs, 64, 64, 128, true);

        if (!stateVFirst) {
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsS1);
        }
        if (stateVFirst) {
            LoadBStateVFirst(l0B3_, l1H_[slot], kHalfDim);
        } else {
            LocalTensor<bfloat16_t> hC2 = l1H_[slot][kStateElems / 2];
            LoadB(l0B3_, hC2, 64, 128, true);
        }
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        IssueMm(l0A1_, l0B3_, qs[kChunk * kHalfDim], 64, 64, 128, true);
    }

    __aicore__ inline void RunCubeAfterWu(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        LocalTensor<float> qs = l0CQS_[slot];
        WaitFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::FIX_MTE1>(0);
        LoadA(l0A0_, l1W_[slot], 64, 128, false);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        IssueMm(l0A0_, l0B2_, l0C0_, 64, 64, 128, false);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixB16Full(ubVNew_, l0C0_, 64, 64);
        CrossCoreSetFlag<0x4, PIPE_FIX>(kConsP);
        FixB16L1Matrix(l1VNew_, l0C0_, 64, 64, 64);
        SetFlag<HardEvent::FIX_MTE1>(0);

        WaitFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        IssueMm(l0A0_, l0B3_, l0C0_[kChunk * kHalfDim], 64, 64, 128, false);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        LocalTensor<bfloat16_t> l1VNewC2 = l1VNew_[kChunk * kHalfDim];
        FixB16Full(ubVNew_[kChunk * kHalfDim], l0C0_[kChunk * kHalfDim], 64, 64);
        CrossCoreSetFlag<0x4, PIPE_FIX>(kConsP1);
        FixB16L1Matrix(l1VNewC2, l0C0_[kChunk * kHalfDim], 64, 64, 64);
        SetFlag<HardEvent::FIX_MTE1>(1);
        SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[0]);

        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsRight);
        if (td_.stateVFirst != 0) {
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsRight1);
        }
        LocalTensor<bfloat16_t> dA = td_.stateVFirst != 0 ? l1Right_ : l1K_[slot];
        LocalTensor<bfloat16_t> dB = td_.stateVFirst != 0 ? l1K_[slot] : l1Right_;
        WaitFlag<HardEvent::M_MTE1>(0);
        LoadA(l0A0_, dA, 128, 64, true);
        LoadB(l0B0_, dB, 64, 64, true);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[3]);
        IssueMm(l0A0_, l0B0_, l0C1_, 128, 64, 64, true);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixF32Full(ubD_, l0C1_, 128, 64);
        SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[3]);
        CrossCoreSetFlag<0x4, PIPE_FIX>(kConsD);

        WaitFlag<HardEvent::MTE2_MTE1>(2 + slot);
        LoadA(l0APrime_, l1APrime_[slot], 64, 64, false);
        SetFlag<HardEvent::MTE1_MTE2>(kConsAPrimeReleaseEventIds[slot]);
        if (td_.stateVFirst == 0) {
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsRight1);
        }
        LoadB(l0B1_, dB[kHalfDim * kHalfDim], 64, 64, true);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[4]);
        IssueMm(l0A0_, l0B1_, l0C1_[kStateElems / 2], 128, 64, 64, true);
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::FIX_MTE1>(0);
        WaitFlag<HardEvent::FIX_MTE1>(1);
        LoadB(l0B3_, l1VNew_, 128, 64, true);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixF32Full(ubD_[kDim * kHalfDim], l0C1_[kStateElems / 2], 128, 64);
        SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[4]);
        CrossCoreSetFlag<0x4, PIPE_FIX>(kConsD1);

        WaitFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        IssueMm(l0APrime_, l0B3_, qs, 64, 128, 64, false);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixB16ScaledFull(ubO_, qs, 64, 128, td_.scale);
        SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[2 + 3 * static_cast<int32_t>(slot)]);
        CrossCoreSetFlag<0x4, PIPE_FIX>(kConsOL);
    }

    FusedTilingData td_{};
    ChainLoc loc_{};
    bool pairSync_{false};
    int64_t totalGens_{0};
    bool hasInitial_{false};
    bool ubOSBArmed_{false};
    bool ubWArmed_{false};
    bool ubUArmed_{false};
    bool ubRightArmed_{false};
    bool ubStateBArmed_{false};
    bool hExportReleaseArmed_{false};
    float chunkDecay_[2]{};

    GlobalTensor<bfloat16_t> gmV_, gmT_, gmO_, gmAPrime_, gmNormQ_, gmNormK_;
    GlobalTensor<bfloat16_t> gmInitB_, gmFinalB_, gmH_;
    GlobalTensor<GateType> gmG_, gmBeta_;
    GlobalTensor<float> gmInitF_, gmFinalF_, gmALog_, gmDtBias_;

    LocalTensor<float> ubStateF_, ubD_, ubP_, ubScratch_;
    LocalTensor<float> ubDecay_[2];
    LocalTensor<bfloat16_t> ubStateB_, ubU_, ubVNew_, ubRight_, ubW_, ubQ_, ubK_;
    LocalTensor<bfloat16_t> ubV_[2];
    LocalTensor<bfloat16_t> ubQHat_, ubKHat_, ubZeroBf_, ubO_, ubInitB_, ubOSB_;
    LocalTensor<bfloat16_t> ubHExport_;
    LocalTensor<float> ubG_[3], ubEnergy_[3], ubBeta_[3], ubEnergyRecip_[3];
    LocalTensor<uint32_t> ubShift_;
    LocalTensor<bfloat16_t> l1W_[2], l1U_[2], l1QExp_[2], l1K_[2], l1H_[2];
    LocalTensor<bfloat16_t> l1VNew_, l1Right_, l1APrime_[2], l1T_[2];
    LocalTensor<bfloat16_t> l0A0_, l0A1_, l0APrime_;
    LocalTensor<bfloat16_t> l0B0_, l0B1_, l0B2_, l0B3_;
    LocalTensor<float> l0C0_, l0C1_, l0C2_, l0CQS_[2];
};

// ======================= Producer Role (1 AIC : 1 AIV) =======================
class ProducerRole {
public:
    __aicore__ inline void Init(GM_ADDR k, GM_ADDR q, GM_ADDR rawG, GM_ADDR beta,
                                GM_ADDR a, GM_ADDR workspace, GM_ADDR aLog, GM_ADDR dtBias,
                                GM_ADDR qHat, GM_ADDR kHat, GM_ADDR qRstd, GM_ADDR kRstd,
                                GM_ADDR gCumsum, GM_ADDR betaEff, const FusedTilingData &td)
    {
        td_ = td;
        GM_ADDR userWs = GetUserWorkspace(workspace);
        gmA_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(a));
        gmK_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k));
        gmQ_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q));
        gmG_.SetGlobalBuffer(reinterpret_cast<__gm__ GateType *>(rawG));
        gmBeta_.SetGlobalBuffer(reinterpret_cast<__gm__ GateType *>(beta));
        gmT_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            userWs + td.normalizedQKOffset / 2));
        gmAPrime_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            userWs + td.workspaceOffset));
        gmNormQ_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            userWs + td.normalizedQKOffset));
        gmNormK_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            userWs + td.normalizedQKOffset +
            static_cast<uint64_t>(ActiveSlots(td)) * kRingChunks * kChunkElems * sizeof(bfloat16_t)));
        if (td.hasALog != 0) {
            gmALog_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLog));
        }
        if (td.hasDtBias != 0) {
            gmDtBias_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dtBias));
        }
        if (td.writeQHat != 0) {
            gmQHat_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qHat));
            gmKHat_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kHat));
            gmQRstd_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(qRstd));
            gmKRstd_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(kRstd));
        }
        if (td.writeGCumsum != 0) {
            gmGCumsum_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gCumsum));
        }
        if (td.writeBetaEff != 0) {
            gmBetaEff_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(betaEff));
        }
    }

    __aicore__ inline void RunAiv(GM_ADDR cuSeqlens, uint32_t chain, bool idle,
                                  int64_t first = 0, int64_t step = 1)
    {
        InitBuffersCommon();
        InitBuffersAiv();
        GenerateScanIndices(ubShift_);
        InitInverseEye(ubEye_);
        PipeBarrier<PIPE_V>();

        loc_ = idle ? ChainLoc{} : ResolveChain(td_, cuSeqlens, chain);
        const int64_t totalGens = step == 2
                                      ? (static_cast<int64_t>(td_.maxChunks) + 1) / 2
                                      : static_cast<int64_t>(td_.maxChunks);
        int64_t nextGen = 0;

        if (first < loc_.chunks) {
            LoadInputs(first, 0);
            PrepareLoadedInputs(first, 0);
            if (first + step < loc_.chunks) {
                LoadInputs(first + step, 1);
            }
            for (int64_t chunk = first; chunk < loc_.chunks; chunk += step, ++nextGen) {
                if (chunk + step < loc_.chunks) {
                    PrepareLoadedInputs(chunk + step, nextGen + 1);
                }
                if (chunk + 2 * step < loc_.chunks) {
                    LoadInputs(chunk + 2 * step, nextGen + 2);
                }
                CrossCoreWaitFlag<0x4, PIPE_V>(kProdKkt);
                const ChunkWindow window{loc_.tokenBegin + chunk * kChunk,
                                         chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
                const uint32_t slot = static_cast<uint32_t>(nextGen & 1);
                const uint32_t gateSlot = static_cast<uint32_t>(nextGen % 3);
                WaitFlag<HardEvent::MTE3_V>(kProdInputMte3EventBase + slot);
                Inverse64VF(ubKkt_, ubL_[slot], ubX_[slot], ubRatio_[slot], ubBeta_[gateSlot], ubEye_);
                if (nextGen >= 2) {
                    WaitFlag<HardEvent::MTE3_V>(kProdOutputMte3EventBase + slot);
                }
                Cast(ubABf_[slot], ubX_[slot], RoundMode::CAST_RINT, kMatrixElems);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);

                DataCopyExtParams params{};
                params.blockCount = static_cast<uint16_t>(window.rows);
                params.blockLen = kChunk * sizeof(bfloat16_t);
                const int64_t token = (loc_.batch * td_.valueHeads + loc_.hv) * td_.tokens + window.tokenStart;
                const int64_t tileOffset = (loc_.matrixBase + (chunk & (kRingChunks - 1))) * kMatrixElems;
                DataCopyPad(gmT_[tileOffset], ubABf_[slot], params);
                if (td_.outputA != 0) {
                    DataCopyPad(gmA_[token * kChunk], ubABf_[slot], params);
                }
                CrossCoreSetFlag<0x4, PIPE_MTE3>(kProdTDoneFlag);

                CrossCoreWaitFlag<0x4, PIPE_V>(kProdQK);
                APrimeNzVF(ubQk_, ubAPrime_[slot], ubRatio_[slot]);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(gmAPrime_[tileOffset], ubAPrime_[slot], kMatrixElems);
                SetFlag<HardEvent::MTE3_V>(kProdOutputMte3EventBase + slot);
                CrossCoreSetFlag<0x4, PIPE_MTE3>(kProdADoneFlag);
            }
            if (nextGen >= 2) {
                WaitFlag<HardEvent::MTE3_V>(kProdOutputMte3EventBase +
                                            static_cast<uint32_t>((nextGen - 2) & 1));
            }
            WaitFlag<HardEvent::MTE3_V>(kProdOutputMte3EventBase +
                                        static_cast<uint32_t>((nextGen - 1) & 1));
        }
        CompleteNormalizedQK(nextGen, totalGens);
        for (uint32_t slot = 0; slot < 2; ++slot) {
            if (exportReleaseArmed_[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(kProdExportReleaseEventIds[slot]);
                exportReleaseArmed_[slot] = false;
            }
        }
        for (uint32_t slot = 0; slot < 3; ++slot) {
            if (gateExportReleaseArmed_[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(kProdGateExportReleaseEventIds[slot]);
                gateExportReleaseArmed_[slot] = false;
            }
        }
    }

    __aicore__ inline void RunAic(GM_ADDR cuSeqlens, uint32_t chain, bool idle,
                                  int64_t first = 0, int64_t step = 1)
    {
        InitBuffersCommon();
        InitBuffersAic();
        loc_ = idle ? ChainLoc{} : ResolveChain(td_, cuSeqlens, chain);

        const int64_t totalGens = step == 2
                                      ? (static_cast<int64_t>(td_.maxChunks) + 1) / 2
                                      : static_cast<int64_t>(td_.maxChunks);
        for (int64_t gen = 0; gen < totalGens; ++gen) {
            const int64_t chunk = first + gen * step;
            const uint32_t genSlot = static_cast<uint32_t>(gen & 1);
            if (gen >= 2) {
                CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[genSlot]);
                CrossCoreWaitFlag<0x0, PIPE_FIX>(kChunk64APrimeBarrierFlagIds[genSlot]);
            }
            if (chunk < loc_.chunks) {
                const uint32_t l1Slot = static_cast<uint32_t>(gen % kPL1SlotCount);
                RunProduct(l1K_[l1Slot], l1K_[l1Slot], l0B0_, l0C0_, ubKkt_, kProdK, kProdKkt);
                RunProduct(l1QHat_[l1Slot], l1K_[l1Slot], l0B1_, l0C1_, ubQk_, kProdQ, kProdQK);
                CrossCoreWaitFlag<0x4, PIPE_MTE2>(kProdTDoneFlag);
            }
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[genSlot]);
            if (chunk < loc_.chunks) {
                // Keep APrime wait on PIPE_FIX so next chunk's FixF32Full into ubKkt_/ubQk_
                // waits until Producer AIV retires both Inverse64VF and APrimeNzVF.
                CrossCoreWaitFlag<0x4, PIPE_FIX>(kProdADoneFlag);
            }
            CrossCoreSetFlag<0x0, PIPE_FIX>(kChunk64APrimeBarrierFlagIds[genSlot]);
        }
        if (totalGens >= 2) {
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[(totalGens - 2) & 1]);
            CrossCoreWaitFlag<0x0, PIPE_FIX>(kChunk64APrimeBarrierFlagIds[(totalGens - 2) & 1]);
        }
        if (totalGens >= 1) {
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[(totalGens - 1) & 1]);
            CrossCoreWaitFlag<0x0, PIPE_FIX>(kChunk64APrimeBarrierFlagIds[(totalGens - 1) & 1]);
        }
    }

private:
    __aicore__ inline void InitBuffersCommon()
    {
        OnChipBuffer buf;
        ubKkt_ = buf.GetBuffer<BufferType::ASCEND_UB, float>(kPUbKkt);
        ubQk_ = buf.GetBuffer<BufferType::ASCEND_UB, float>(kPUbQk);
        for (uint32_t slot = 0; slot < kPL1SlotCount; ++slot) {
            l1K_[slot] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                kPL1K + slot * kPL1SlotBytes);
            l1QHat_[slot] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                kPL1QHat + slot * kPL1SlotBytes);
        }
    }

    __aicore__ inline void InitBuffersAiv()
    {
        OnChipBuffer buf;
        for (uint32_t slot = 0; slot < 2; ++slot) {
            const uint32_t inputOffset = slot * kPUbInputSlotBytes;
            ubK_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbK + inputOffset);
            ubQ_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbQ + inputOffset);
            ubKHat_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbKHat + inputOffset);
            ubQHat_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kPUbQHat + inputOffset);
            ubRatio_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, float>(
                kPUbRatio + slot * kPUbRatioSlotBytes);
            ubL_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, float>(kPUbKHat + inputOffset);
            ubX_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, float>(kPUbQHat + inputOffset);
            ubABf_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(
                kPUbOut + slot * kPUbOutSlotBytes);
            ubAPrime_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(
                kPUbOut + slot * kPUbOutSlotBytes + 8 * kKiB);
        }
        for (uint32_t gateSlot = 0; gateSlot < 3; ++gateSlot) {
            ubG_[gateSlot] = buf.GetBuffer<BufferType::ASCEND_UB, float>(
                kPUbGates + gateSlot * kPUbGateSlotBytes);
            ubEnergy_[gateSlot] = ubG_[gateSlot][64];
            ubBeta_[gateSlot] = ubG_[gateSlot][192];
            ubKRstd_[gateSlot] = ubG_[gateSlot][256];
            ubEnergyRecip_[gateSlot] = ubG_[gateSlot][320];
        }
        ubShift_ = buf.GetBuffer<BufferType::ASCEND_UB, uint32_t>(kPUbShift);
        ubScratch_ = buf.GetBuffer<BufferType::ASCEND_UB, float>(kPUbScratch);
        ubEye_ = buf.GetBuffer<BufferType::ASCEND_UB, float>(kPUbEye);
    }

    __aicore__ inline void InitBuffersAic()
    {
        OnChipBuffer buf;
        l0A0_ = buf.GetBuffer<BufferType::ASCEND_L0A, bfloat16_t>(kL0Bank0);
        l0B0_ = buf.GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(kL0Bank0);
        l0B1_ = buf.GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(kL0Bank1);
        l0C0_ = buf.GetBuffer<BufferType::ASCEND_L0C, float>(kL0C0);
        l0C1_ = buf.GetBuffer<BufferType::ASCEND_L0C, float>(kL0C1);
    }

    __aicore__ inline void CompleteNormalizedQK(int64_t nextGen, int64_t totalGens)
    {
        for (int64_t gen = nextGen; gen < totalGens; ++gen) {
            if (gen >= 2) {
                CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedKFlagIds[gen & 1]);
            }
            CrossCoreSetFlag<0x0, PIPE_MTE3>(kChunk64NormalizedKFlagIds[gen & 1]);
            if (gen >= 2) {
                CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedQFlagIds[gen & 1]);
            }
            CrossCoreSetFlag<0x0, PIPE_MTE3>(kChunk64NormalizedQFlagIds[gen & 1]);
        }
        if (totalGens >= 2) {
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedKFlagIds[(totalGens - 2) & 1]);
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedQFlagIds[(totalGens - 2) & 1]);
        }
        if (totalGens >= 1) {
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedKFlagIds[(totalGens - 1) & 1]);
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedQFlagIds[(totalGens - 1) & 1]);
        }
    }

    __aicore__ inline void PrepareLoadedInputs(int64_t chunk, int64_t gen)
    {
        const uint32_t slot = static_cast<uint32_t>(gen & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(gen % 3);
        const uint32_t l1Slot = static_cast<uint32_t>(gen % kPL1SlotCount);
        const int32_t eventBase = static_cast<int32_t>(slot * 3);
        const int64_t offset = (loc_.normBase + (chunk & (kRingChunks - 1))) * kChunkElems;
        const bool writeNorm = loc_.matrixBase == loc_.normBase;

        WaitFlag<HardEvent::MTE2_V>(eventBase);
        NormalizeRowsNzVF(ubK_[slot], ubKHat_[slot], ubKRstd_[gateSlot], td_.useQkL2norm != 0);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyNzToL1(l1K_[l1Slot], ubKHat_[slot], kChunk, kDim, kChunk, 0);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kProdK);
        if (writeNorm) {
            DataCopy(gmNormK_[offset], ubKHat_[slot], kChunkElems);
        }
        if (gen >= 2) {
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedKFlagIds[slot]);
        }
        CrossCoreSetFlag<0x0, PIPE_MTE3>(kChunk64NormalizedKFlagIds[slot]);
        if (td_.writeQHat != 0 && writeNorm) {
            ExportKHat(chunk, slot, gateSlot);
        }

        const int64_t rows = chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk;
        WaitFlag<HardEvent::MTE2_V>(eventBase + 1);
        if constexpr (std::is_same_v<GateType, bfloat16_t>) {
            ExpandGateBf16(ubG_[gateSlot], ubBeta_[gateSlot]);
            PipeBarrier<PIPE_V>();
        }
        float aLog = 0.0f;
        float dtBias = 0.0f;
        if (td_.hasALog != 0) {
            aLog = gmALog_.GetValue(loc_.hv);
        }
        if (td_.hasDtBias != 0) {
            dtBias = gmDtBias_.GetValue(loc_.hv);
        }
        PrepareGateBetaVF<true>(ubG_[gateSlot], ubBeta_[gateSlot], aLog, dtBias,
                                td_.gateSoftplus != 0, td_.writeBetaEff != 0,
                                td_.allowNegEigval != 0 ? 2.0f : 1.0f);
        PipeBarrier<PIPE_V>();
        CumsumEnergyVF(ubG_[gateSlot], ubEnergy_[gateSlot],
                       ubEnergyRecip_[gateSlot], ubShift_);
        PipeBarrier<PIPE_V>();
        IssueGateRange(ubG_[gateSlot], ubScratch_, static_cast<uint32_t>(rows));

        WaitFlag<HardEvent::MTE2_V>(eventBase + 2);
        NormalizeRowsNzVF(ubQ_[slot], ubQHat_[slot], ubKRstd_[gateSlot], td_.useQkL2norm != 0);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        CopyNzToL1(l1QHat_[l1Slot], ubQHat_[slot], kChunk, kDim, kChunk, 0);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kProdQ);
        if (writeNorm) {
            DataCopy(gmNormQ_[offset], ubQHat_[slot], kChunkElems);
        }
        if (gen >= 2) {
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedQFlagIds[slot]);
        }
        CrossCoreSetFlag<0x0, PIPE_MTE3>(kChunk64NormalizedQFlagIds[slot]);
        const bool useEnergyRatio = FinishGateRange(ubScratch_);
        GateRatioVF(ubRatio_[slot], ubG_[gateSlot], ubEnergy_[gateSlot],
                    ubEnergyRecip_[gateSlot], useEnergyRatio);
        PipeBarrier<PIPE_V>();
        if (td_.writeQHat != 0 && writeNorm) {
            ExportQHat(chunk, slot, gateSlot);
        }
        if (td_.writeGCumsum != 0 || td_.writeBetaEff != 0) {
            ExportGateOutputs(chunk, gateSlot);
        }
        SetFlag<HardEvent::MTE3_V>(kProdInputMte3EventBase + slot);
    }

    __attribute__((noinline)) __aicore__ void ExportGateOutputs(int64_t chunk, uint32_t gateSlot)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk,
                                 chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t rows = static_cast<uint32_t>(window.rows);
        const int64_t offset = (loc_.batch * td_.valueHeads + loc_.hv) * td_.tokens + window.tokenStart;
        SetFlag<HardEvent::V_MTE3>(3);
        WaitFlag<HardEvent::V_MTE3>(3);
        if (td_.writeGCumsum != 0) {
            CopyUbToGm(gmGCumsum_, offset, ubG_[gateSlot], rows);
        }
        if (td_.writeBetaEff != 0) {
            CopyUbToGm(gmBetaEff_, offset, ubBeta_[gateSlot], rows);
        }
        if (gateExportReleaseArmed_[gateSlot]) {
            WaitFlag<HardEvent::MTE3_MTE2>(kProdGateExportReleaseEventIds[gateSlot]);
        }
        SetFlag<HardEvent::MTE3_MTE2>(kProdGateExportReleaseEventIds[gateSlot]);
        gateExportReleaseArmed_[gateSlot] = true;
    }

    __aicore__ inline void LoadInputs(int64_t chunk, int64_t gen)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk,
                                 chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t slot = static_cast<uint32_t>(gen & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(gen % 3);
        const bool hadExportRelease = exportReleaseArmed_[slot];
        const bool hadGateExportRelease = gateExportReleaseArmed_[gateSlot];
        if (hadExportRelease) {
            WaitFlag<HardEvent::MTE3_MTE2>(kProdExportReleaseEventIds[slot]);
            exportReleaseArmed_[slot] = false;
        }
        if (hadGateExportRelease) {
            WaitFlag<HardEvent::MTE3_MTE2>(kProdGateExportReleaseEventIds[gateSlot]);
            gateExportReleaseArmed_[gateSlot] = false;
        }
        const uint32_t rows = static_cast<uint32_t>(window.rows);
        if (rows < kChunk) {
            if (hadExportRelease || hadGateExportRelease) {
                SetFlag<HardEvent::MTE3_V>(kProdExportKHatMte3VEvent);
                WaitFlag<HardEvent::MTE3_V>(kProdExportKHatMte3VEvent);
            }
            Duplicate(ubK_[slot], static_cast<bfloat16_t>(0), kChunkElems);
            Duplicate(ubQ_[slot], static_cast<bfloat16_t>(0), kChunkElems);
            Duplicate(ubG_[gateSlot], 0.0f, kChunk);
            Duplicate(ubBeta_[gateSlot], 0.0f, kChunk);
        }
        // Drain prior PIPE_V reads of ubK_/ubQ_/ubG_/ubBeta_ before MTE2 overwrites them.
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);

        const int32_t eventBase = static_cast<int32_t>(slot * 3);
        const uint32_t elems = rows * static_cast<uint32_t>(kDim);
        const int64_t gateOffset = (loc_.batch * td_.valueHeads + loc_.hv) * td_.tokens + window.tokenStart;
        const int64_t qkOffset = ((loc_.batch * td_.keyHeads + loc_.kh) * td_.tokens + window.tokenStart) * kDim;
        if (td_.sequenceMajor) {
            ReadRows(ubK_[slot], gmK_,
                     ((loc_.batch * td_.tokens + window.tokenStart) * td_.keyHeads + loc_.kh) * kDim,
                     rows, static_cast<uint32_t>(td_.keyHeads));
        } else {
            CopyGmToUb(ubK_[slot], gmK_, qkOffset, elems);
        }
        SetFlag<HardEvent::MTE2_V>(eventBase);
        CopyGmToUb(ubG_[gateSlot].template ReinterpretCast<GateType>(), gmG_, gateOffset, rows);
        CopyGmToUb(ubBeta_[gateSlot].template ReinterpretCast<GateType>(), gmBeta_, gateOffset, rows);
        SetFlag<HardEvent::MTE2_V>(eventBase + 1);
        if (td_.sequenceMajor) {
            ReadRows(ubQ_[slot], gmQ_,
                     ((loc_.batch * td_.tokens + window.tokenStart) * td_.keyHeads + loc_.kh) * kDim,
                     rows, static_cast<uint32_t>(td_.keyHeads));
        } else {
            CopyGmToUb(ubQ_[slot], gmQ_, qkOffset, elems);
        }
        SetFlag<HardEvent::MTE2_V>(eventBase + 2);
    }

    __attribute__((noinline)) __aicore__ void ExportQHat(
        int64_t chunk, uint32_t slot, uint32_t gateSlot)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk,
                                 chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t rows = static_cast<uint32_t>(window.rows);
        Bf16PanelsToNd64x128(ubQ_[slot], ubQHat_[slot]);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        const int64_t offset = (loc_.batch * td_.keyHeads + loc_.kh) * td_.tokens + window.tokenStart;
        if (td_.sequenceMajor) {
            DataCopyExtParams cp{};
            cp.blockCount = rows;
            cp.blockLen = kDim * sizeof(bfloat16_t);
            cp.dstStride = static_cast<uint32_t>((td_.keyHeads - 1) * cp.blockLen);
            const int64_t pos = (loc_.batch * td_.tokens + window.tokenStart) * td_.keyHeads + loc_.kh;
            DataCopyPad(gmQHat_[pos * kDim], ubQ_[slot], cp);
        } else {
            CopyUbToGm(gmQHat_, offset * kDim, ubQ_[slot], rows * static_cast<uint32_t>(kDim));
        }
        CopyUbToGm(gmQRstd_, offset, ubKRstd_[gateSlot], rows);
        if (exportReleaseArmed_[slot]) {
            WaitFlag<HardEvent::MTE3_MTE2>(kProdExportReleaseEventIds[slot]);
        }
        SetFlag<HardEvent::MTE3_MTE2>(kProdExportReleaseEventIds[slot]);
        exportReleaseArmed_[slot] = true;
    }

    __attribute__((noinline)) __aicore__ void ExportKHat(
        int64_t chunk, uint32_t slot, uint32_t gateSlot)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk,
                                 chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t rows = static_cast<uint32_t>(window.rows);
        PipeBarrier<PIPE_V>();
        Bf16PanelsToNd64x128(ubK_[slot], ubKHat_[slot]);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        const int64_t offset = (loc_.batch * td_.keyHeads + loc_.kh) * td_.tokens + window.tokenStart;
        if (td_.sequenceMajor) {
            DataCopyExtParams cp{};
            cp.blockCount = rows;
            cp.blockLen = kDim * sizeof(bfloat16_t);
            cp.dstStride = static_cast<uint32_t>((td_.keyHeads - 1) * cp.blockLen);
            const int64_t pos = (loc_.batch * td_.tokens + window.tokenStart) * td_.keyHeads + loc_.kh;
            DataCopyPad(gmKHat_[pos * kDim], ubK_[slot], cp);
        } else {
            CopyUbToGm(gmKHat_, offset * kDim, ubK_[slot], rows * static_cast<uint32_t>(kDim));
        }
        CopyUbToGm(gmKRstd_, offset, ubKRstd_[gateSlot], rows);
        SetFlag<HardEvent::MTE3_V>(kProdExportKHatMte3VEvent);
        WaitFlag<HardEvent::MTE3_V>(kProdExportKHatMte3VEvent);
    }

    __aicore__ inline void RunProduct(LocalTensor<bfloat16_t> l1A,
                                      LocalTensor<bfloat16_t> l1B,
                                      LocalTensor<bfloat16_t> l0B,
                                      LocalTensor<float> l0C,
                                      LocalTensor<float> ubOut,
                                      uint16_t readyFlag,
                                      uint16_t doneFlag)
    {
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(readyFlag);
        WaitFlag<HardEvent::M_MTE1>(0);
        LoadA(l0A0_, l1A, 64, 128, false);
        LoadB(l0B, l1B, 64, 128, false);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        IssueMm(l0A0_, l0B, l0C, 64, 64, 128, true);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixF32Full(ubOut, l0C, 64, 64);
        SetFlag<HardEvent::FIX_M>(0);
        CrossCoreSetFlag<0x4, PIPE_FIX>(doneFlag);
    }

    FusedTilingData td_{};
    ChainLoc loc_{};
    bool exportReleaseArmed_[2]{false, false};
    bool gateExportReleaseArmed_[3]{false, false, false};

    GlobalTensor<bfloat16_t> gmK_, gmQ_, gmA_, gmT_, gmAPrime_, gmNormQ_, gmNormK_;
    GlobalTensor<bfloat16_t> gmQHat_, gmKHat_;
    GlobalTensor<GateType> gmG_, gmBeta_;
    GlobalTensor<float> gmALog_, gmDtBias_, gmQRstd_, gmKRstd_;
    GlobalTensor<float> gmGCumsum_, gmBetaEff_;

    LocalTensor<bfloat16_t> ubK_[2], ubKHat_[2];
    LocalTensor<bfloat16_t> ubQ_[2], ubQHat_[2];
    LocalTensor<bfloat16_t> ubABf_[2], ubAPrime_[2];
    LocalTensor<float> ubKkt_, ubQk_, ubL_[2], ubX_[2], ubRatio_[2];
    LocalTensor<float> ubG_[3], ubEnergy_[3], ubBeta_[3], ubKRstd_[3], ubEnergyRecip_[3];
    LocalTensor<float> ubScratch_, ubEye_;
    LocalTensor<uint32_t> ubShift_;
    LocalTensor<bfloat16_t> l1K_[kPL1SlotCount], l1QHat_[kPL1SlotCount];
    LocalTensor<bfloat16_t> l0A0_, l0B0_, l0B1_;
    LocalTensor<float> l0C0_, l0C1_;
};

// ======================= Wave Drivers (MIX_AIC_1_1) =======================
__aicore__ inline void RunChunk64PipelineAiv(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR rawG, GM_ADDR beta,
                                             GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cuSeqlens,
                                             GM_ADDR gCumsum, GM_ADDR a, GM_ADDR qHat, GM_ADDR kHat,
                                             GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaEff,
                                             GM_ADDR h, GM_ADDR o, GM_ADDR initialState,
                                             GM_ADDR finalState, GM_ADDR workspace,
                                             const FusedTilingData &td)
{
    const uint32_t group = static_cast<uint32_t>(GetBlockIdx());
    if (UseTwoProducers(td)) {
        const uint32_t chain = group / 3U;
        const uint32_t role = group % 3U;
        const bool idle = chain >= td.chainCount;
        if (role < 2U) {
            ProducerRole prod;
            prod.Init(k, q, rawG, beta, a, workspace, aLog, dtBias,
                      qHat, kHat, qRstd, kRstd, gCumsum, betaEff, td);
            prod.RunAiv(cuSeqlens, chain, idle, static_cast<int64_t>(role), 2);
        } else if (td.writeH != 0) {
            ConsumerRole<true> cons;
            cons.Init(v, a, rawG, beta, o, h, aLog, dtBias,
                      initialState, finalState, workspace, td);
            cons.RunAiv(cuSeqlens, chain, idle);
        } else {
            ConsumerRole<false> cons;
            cons.Init(v, a, rawG, beta, o, h, aLog, dtBias,
                      initialState, finalState, workspace, td);
            cons.RunAiv(cuSeqlens, chain, idle);
        }
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
        return;
    }

    const uint32_t slot = group >> 1;
    const uint32_t pairs = td.launchGroups > 1U ? (td.launchGroups >> 1) : 1U;
    for (uint32_t base = 0; base < td.chainCount; base += pairs) {
        const uint32_t chain = base + slot;
        const bool idle = chain >= td.chainCount;
        if ((group & 1U) == 0U) {
            ProducerRole role;
            role.Init(k, q, rawG, beta, a, workspace, aLog, dtBias,
                      qHat, kHat, qRstd, kRstd, gCumsum, betaEff, td);
            role.RunAiv(cuSeqlens, chain, idle, 0, 1);
        } else if (td.writeH != 0) {
            ConsumerRole<true> role;
            role.Init(v, a, rawG, beta, o, h, aLog, dtBias,
                      initialState, finalState, workspace, td);
            role.RunAiv(cuSeqlens, chain, idle);
        } else {
            ConsumerRole<false> role;
            role.Init(v, a, rawG, beta, o, h, aLog, dtBias,
                      initialState, finalState, workspace, td);
            role.RunAiv(cuSeqlens, chain, idle);
        }
        if (base + pairs < td.chainCount) {
            constexpr int32_t kWaveRelease = 5;
            SetFlag<HardEvent::MTE3_MTE2>(kWaveRelease);
            WaitFlag<HardEvent::MTE3_MTE2>(kWaveRelease);
            if ((group & 1U) != 0U) {
                CrossCoreWaitFlag<0x4, PIPE_MTE2>(kConsWaveReadDone);
            }
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64WaveBarrier);
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64WaveBarrier);
        }
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
    }
}

__aicore__ inline void RunChunk64PipelineAic(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR rawG, GM_ADDR beta,
                                             GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cuSeqlens,
                                             GM_ADDR gCumsum, GM_ADDR a, GM_ADDR qHat, GM_ADDR kHat,
                                             GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaEff,
                                             GM_ADDR h, GM_ADDR o, GM_ADDR initialState,
                                             GM_ADDR finalState, GM_ADDR workspace,
                                             const FusedTilingData &td)
{
    const uint32_t group = static_cast<uint32_t>(GetBlockIdx());
    if (UseTwoProducers(td)) {
        const uint32_t chain = group / 3U;
        const uint32_t role = group % 3U;
        const bool idle = chain >= td.chainCount;
        SetHF32Mode(false);
        SetFlag<HardEvent::M_MTE1>(0);
        for (int32_t region = 0; region < kL0CReleaseEventCount; ++region) {
            SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[region]);
        }
        if (role < 2U) {
            ProducerRole prod;
            prod.Init(k, q, rawG, beta, a, workspace, aLog, dtBias,
                      qHat, kHat, qRstd, kRstd, gCumsum, betaEff, td);
            prod.RunAic(cuSeqlens, chain, idle, static_cast<int64_t>(role), 2);
        } else if (td.writeH != 0) {
            ConsumerRole<true> cons;
            cons.Init(v, a, rawG, beta, o, h, aLog, dtBias,
                      initialState, finalState, workspace, td);
            cons.RunAic(cuSeqlens, chain, idle);
        } else {
            ConsumerRole<false> cons;
            cons.Init(v, a, rawG, beta, o, h, aLog, dtBias,
                      initialState, finalState, workspace, td);
            cons.RunAic(cuSeqlens, chain, idle);
        }
        WaitFlag<HardEvent::M_MTE1>(0);
        for (int32_t region = 0; region < kL0CReleaseEventCount; ++region) {
            WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[region]);
        }
        return;
    }

    const uint32_t slot = group >> 1;
    const uint32_t pairs = td.launchGroups > 1U ? (td.launchGroups >> 1) : 1U;
    for (uint32_t base = 0; base < td.chainCount; base += pairs) {
        const uint32_t chain = base + slot;
        const bool idle = chain >= td.chainCount;
        SetHF32Mode(false);
        SetFlag<HardEvent::M_MTE1>(0);
        for (int32_t region = 0; region < kL0CReleaseEventCount; ++region) {
            SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[region]);
        }
        if ((group & 1U) == 0U) {
            ProducerRole role;
            role.Init(k, q, rawG, beta, a, workspace, aLog, dtBias,
                      qHat, kHat, qRstd, kRstd, gCumsum, betaEff, td);
            role.RunAic(cuSeqlens, chain, idle, 0, 1);
        } else if (td.writeH != 0) {
            ConsumerRole<true> role;
            role.Init(v, a, rawG, beta, o, h, aLog, dtBias,
                      initialState, finalState, workspace, td);
            role.RunAic(cuSeqlens, chain, idle);
        } else {
            ConsumerRole<false> role;
            role.Init(v, a, rawG, beta, o, h, aLog, dtBias,
                      initialState, finalState, workspace, td);
            role.RunAic(cuSeqlens, chain, idle);
        }
        if ((group & 1U) != 0U && base + pairs < td.chainCount) {
            CrossCoreSetFlag<0x4, PIPE_MTE2>(kConsWaveReadDone);
        }
        WaitFlag<HardEvent::M_MTE1>(0);
        for (int32_t region = 0; region < kL0CReleaseEventCount; ++region) {
            WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[region]);
        }
    }
}

} // namespace ChunkGatedDeltaRuleFwdArch92

#endif // CHUNK_GATED_DELTA_RULE_FWD_ARCH92_PIPELINE_H
