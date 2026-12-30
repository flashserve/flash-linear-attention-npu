/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Dedicated Ascend960DT (arch92, MIX_AIC_1_1) TilingKey 65 (2P+2C Split-V64)
 * consumer and wave drivers. Each chain is assigned 4 groups:
 *   role 0: Producer-Even (chunks 0, 2, 4, ...)
 *   role 1: Producer-Odd  (chunks 1, 3, 5, ...)
 *   role 2: Consumer-Left  (V = 0..63)
 *   role 3: Consumer-Right (V = 64..127)
 * Halves the serial Consumer state-recurrence critical path (Cube + Vector + MTE3 + sync)
 * and overlaps Cube O_h completely behind AIV Right64NzVF using double-buffered ubO_[2].
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_ARCH92_SPLITV_H
#define CHUNK_GATED_DELTA_RULE_FWD_ARCH92_SPLITV_H

#include "chunk_gated_delta_rule_fwd_arch92_pipeline.h"

namespace ChunkGatedDeltaRuleFwdArch92 {

template <bool WriteH>
class ConsumerSplitVRole {
public:
    __aicore__ inline void Init(GM_ADDR v, GM_ADDR a, GM_ADDR rawG, GM_ADDR beta,
                                GM_ADDR o, GM_ADDR h, GM_ADDR aLog, GM_ADDR dtBias,
                                GM_ADDR initialState, GM_ADDR finalState, GM_ADDR workspace,
                                const FusedTilingData &td, uint32_t vHalf)
    {
        (void)a;
        td_ = td;
        vHalf_ = vHalf;
        vColOffset_ = static_cast<int64_t>(vHalf) * kHalfDim;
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

        totalGens_ = (static_cast<int64_t>(td_.maxChunks) + 1) / 2;
        loc_ = idle ? ChainLoc{} : ResolveChain(td_, cuSeqlens, chain);
        // Prime both K UB slot releases before the chunk loop.
        SetFlag<HardEvent::MTE3_MTE2>(1);
        SetFlag<HardEvent::MTE3_MTE2>(2);
        // Prime pair-cadence normalized K/Q generations 0 and 1.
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
            StoreFinalState();
        }
    }

    __aicore__ inline void RunAic(GM_ADDR cuSeqlens, uint32_t chain, bool idle)
    {
        InitBuffersCommon();
        InitBuffersAic();
        totalGens_ = (static_cast<int64_t>(td_.maxChunks) + 1) / 2;
        loc_ = idle ? ChainLoc{} : ResolveChain(td_, cuSeqlens, chain);
        // Prime pair-cadence T and APrime generations 0 and 1.
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[0]);
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64APrimeBarrierFlagIds[0]);
        if (totalGens_ >= 2) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[1]);
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64APrimeBarrierFlagIds[1]);
        }
        const int64_t maxChunks = static_cast<int64_t>(td_.maxChunks);
        for (int64_t chunk = 0; chunk < maxChunks; ++chunk) {
            const int64_t gen = chunk >> 1;
            const uint32_t genSlot = static_cast<uint32_t>(gen & 1);
            const bool doWait = (chunk & 1) == 0;
            const bool doRelease = ((chunk & 1) == 1) && (gen + 2 < totalGens_);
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
        ubD_ = buf.GetBuffer<BufferType::ASCEND_UB, float>(kCSvUbD);
        ubVNew_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCSvUbVNew);
        ubO_[0] = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCSvUbO);
        ubO_[1] = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCSvUbO + kCSvUbOSlotBytes);
        l1H_[0] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kCSvL1H0);
        l1H_[1] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kCSvL1H1);
        l1VNew_ = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kCSvL1VNew);
        l1Right_ = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(kCSvL1Right);
        for (uint32_t slot = 0; slot < 2; ++slot) {
            l1T_[slot] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                kCSvL1T + slot * kCL1TSlotBytes);
            l1W_[slot] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                kCSvL1W + slot * kCL1Slot16);
            l1U_[slot] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                kCSvL1U + slot * kCSvL1Slot8);
            l1QExp_[slot] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                kCSvL1QExp + slot * kCL1Slot16);
            l1K_[slot] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                kCSvL1K + slot * kCL1Slot16);
            l1APrime_[slot] = buf.GetBuffer<BufferType::ASCEND_CB, bfloat16_t>(
                kCSvL1APrime + slot * kCL1APrimeSlotBytes);
        }
    }

    __aicore__ inline void InitBuffersAiv()
    {
        OnChipBuffer buf;
        ubStateF_ = buf.GetBuffer<BufferType::ASCEND_UB, float>(kCSvUbStateF);
        ubStateB_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCSvUbStateB);
        ubInitB_ = ubD_.ReinterpretCast<bfloat16_t>();
        ubP_ = buf.GetBuffer<BufferType::ASCEND_UB, float>(kCSvUbP);
        ubDecay_[0] = ubP_;
        ubDecay_[1] = ubP_[64];
        ubScratch_ = ubP_[128];
        ubOSB_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCSvUbOS);
        ubU_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCSvUbU);
        ubRight_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCSvUbRight);
        ubW_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCSvUbW);
        ubQ_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCSvUbQ);
        ubK_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCSvUbK);
        for (uint32_t slot = 0; slot < 2; ++slot) {
            ubV_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(
                kCSvUbV + slot * kCSvUbVSlotBytes);
        }
        ubQHat_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCSvUbQHat);
        ubKHat_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCSvUbKHat);
        ubZeroBf_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCSvUbZero);
        if constexpr (WriteH) {
            ubHExport_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCSvUbHExport);
        }
        for (uint32_t gateSlot = 0; gateSlot < 3; ++gateSlot) {
            ubG_[gateSlot] = buf.GetBuffer<BufferType::ASCEND_UB, float>(
                kCSvUbGates + gateSlot * kCUbGateSlotBytes);
            ubEnergy_[gateSlot] = ubG_[gateSlot][64];
            ubBeta_[gateSlot] = ubG_[gateSlot][128];
            ubEnergyRecip_[gateSlot] = ubG_[gateSlot][320];
        }
        ubShift_ = buf.GetBuffer<BufferType::ASCEND_UB, uint32_t>(kCSvUbShift);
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
            if (td_.stateVFirst != 0) {
                const int64_t halfOffset = offset + static_cast<int64_t>(vHalf_) * (kStateElems / 2);
                if (td_.stateFp32 != 0) {
                    DataCopy(ubStateF_, gmInitF_[halfOffset], kStateElems / 2);
                } else {
                    DataCopy(ubInitB_, gmInitB_[halfOffset], kStateElems / 2);
                }
            } else {
                if (td_.stateFp32 != 0) {
                    DataCopyExtParams cp{};
                    cp.blockCount = static_cast<uint16_t>(kDim);
                    cp.blockLen = static_cast<uint32_t>(kHalfDim * sizeof(float));
                    cp.srcStride = static_cast<uint32_t>(kHalfDim * sizeof(float));
                    DataCopyPadExtParams<float> pad{};
                    DataCopyPad(ubStateF_, gmInitF_[offset + vColOffset_], cp, pad);
                } else {
                    DataCopyExtParams cp{};
                    cp.blockCount = static_cast<uint16_t>(kDim);
                    cp.blockLen = static_cast<uint32_t>(kHalfDim * sizeof(bfloat16_t));
                    cp.srcStride = static_cast<uint32_t>(kHalfDim * sizeof(bfloat16_t));
                    DataCopyPadExtParams<bfloat16_t> pad{};
                    DataCopyPad(ubInitB_, gmInitB_[offset + vColOffset_], cp, pad);
                }
            }
            SetFlag<HardEvent::MTE2_V>(eventId);
        } else {
            Duplicate(ubStateF_, 0.0f, kStateElems / 2);
            Duplicate(ubStateB_, static_cast<bfloat16_t>(0), kStateElems / 2);
        }
    }

    __aicore__ inline void ConvertInitialState(int32_t eventId = kConsInitStateEvent)
    {
        if (hasInitial_) {
            WaitFlag<HardEvent::MTE2_V>(eventId);
            if (td_.stateVFirst != 0) {
                if (td_.stateFp32 != 0) {
                    StateVFirstHalfMirrorVF(ubStateF_, ubStateB_);
                } else {
                    StateVFirstHalfWidenVF(ubInitB_, ubStateF_, ubStateB_);
                }
            } else {
                if (td_.stateFp32 != 0) {
                    StateHalfMirrorVF(ubStateF_, ubStateB_);
                } else {
                    StateHalfWidenVF(ubInitB_, ubStateF_, ubStateB_);
                }
            }
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
    }

    __aicore__ inline void StoreFinalState()
    {
        const int64_t offset = (loc_.seq * td_.valueHeads + loc_.hv) * kStateElems;
        if (td_.stateVFirst != 0) {
            const int64_t halfOffset = offset + static_cast<int64_t>(vHalf_) * (kStateElems / 2);
            if (td_.stateFp32 != 0) {
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(gmFinalF_[halfOffset], ubStateF_, kStateElems / 2);
            } else {
                Bf16PanelsToNd64x128(ubInitB_, ubStateB_);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(gmFinalB_[halfOffset], ubInitB_, kStateElems / 2);
            }
        } else {
            if (td_.stateFp32 != 0) {
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopyExtParams cp{};
                cp.blockCount = static_cast<uint16_t>(kDim);
                cp.blockLen = static_cast<uint32_t>(kHalfDim * sizeof(float));
                cp.dstStride = static_cast<uint32_t>(kHalfDim * sizeof(float));
                DataCopyPad(gmFinalF_[offset + vColOffset_], ubStateF_, cp);
            } else {
                Bf16PanelsToNd128x64(ubInitB_, ubStateB_);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopyExtParams cp{};
                cp.blockCount = static_cast<uint16_t>(kDim);
                cp.blockLen = static_cast<uint32_t>(kHalfDim * sizeof(bfloat16_t));
                cp.dstStride = static_cast<uint32_t>(kHalfDim * sizeof(bfloat16_t));
                DataCopyPad(gmFinalB_[offset + vColOffset_], ubInitB_, cp);
            }
        }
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
        PublishStateHalf(0);
        StateHalfDecayVF(ubStateF_, chunkDecay_[0]);
        PipeBarrier<PIPE_V>();
        PrepareRightDecay(0);
    }

    __aicore__ inline void PublishStateHalf(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        DataCopy(l1H_[slot], ubStateB_, kStateElems / 2);
        if constexpr (WriteH) {
            ExportHState(chunk);
        }
        SetFlag<HardEvent::MTE3_V>(5);
        ubStateBArmed_ = true;
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsS);
    }

    __attribute__((noinline)) __aicore__ void ExportHState(int64_t chunk)
    {
        const int64_t tile = loc_.chunkBase + chunk;
        const int64_t tileBase = (tile * td_.valueHeads + loc_.hv) * kStateElems;
        if (td_.stateVFirst != 0) {
            if (hExportReleaseArmed_) {
                WaitFlag<HardEvent::MTE3_V>(kConsHExportMte3VEvent);
                hExportReleaseArmed_ = false;
            }
            Bf16PanelsToNd64x128(ubHExport_, ubStateB_);
            SetFlag<HardEvent::V_MTE3>(4);
            WaitFlag<HardEvent::V_MTE3>(4);
            DataCopy(gmH_[tileBase + static_cast<int64_t>(vHalf_) * (kStateElems / 2)],
                     ubHExport_, kStateElems / 2);
            SetFlag<HardEvent::MTE3_V>(kConsHExportMte3VEvent);
            hExportReleaseArmed_ = true;
            return;
        }
        DataCopyExtParams params{};
        params.blockCount = static_cast<uint16_t>(kChunk);
        params.blockLen = static_cast<uint32_t>(kHalfDim * sizeof(bfloat16_t));
        params.srcStride = 0;
        params.dstStride = static_cast<uint32_t>(kHalfDim * sizeof(bfloat16_t));
        params.rsv = 0;
        for (uint32_t rowBlock = 0; rowBlock < 2; ++rowBlock) {
            if (hExportReleaseArmed_) {
                WaitFlag<HardEvent::MTE3_V>(kConsHExportMte3VEvent);
                hExportReleaseArmed_ = false;
            }
            const uint32_t rowBegin = rowBlock * static_cast<uint32_t>(kChunk);
            Bf16PanelsToNd64x64(ubHExport_, ubStateB_, rowBegin);
            SetFlag<HardEvent::V_MTE3>(4);
            WaitFlag<HardEvent::V_MTE3>(4);
            DataCopyPad(gmH_[tileBase + vColOffset_ + static_cast<int64_t>(rowBegin) * kDim],
                        ubHExport_, params);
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
        SetFlag<HardEvent::MTE3_V>(4);
        ubRightArmed_ = true;
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsRight);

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
        if (td_.stateVFirst != 0) {
            if (hasNext) {
                StateAddDecayVFirstHalfVF<true>(ubStateF_, ubStateB_, ubD_, nextDecay);
            } else {
                StateAddDecayVFirstHalfVF<false>(ubStateF_, ubStateB_, ubD_, 1.0f);
            }
        } else {
            if (hasNext) {
                StateAddDecayHalfK128VF<true>(ubStateF_, ubStateB_, ubD_, nextDecay);
            } else {
                StateAddDecayHalfK128VF<false>(ubStateF_, ubStateB_, ubD_, 1.0f);
            }
        }
        PipeBarrier<PIPE_V>();
        if (hasNext) {
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            PublishStateHalf(chunk + 1);
            PrepareRightDecay(chunk + 1);
            ConsumeNormalizedQ(chunk + 1);
        }

        CrossCoreWaitFlag<0x4, PIPE_MTE3>(kConsOL);
        if (rows != 0) {
            DataCopyExtParams params{};
            params.blockCount = static_cast<uint16_t>(rows);
            params.blockLen = static_cast<uint32_t>(kHalfDim * sizeof(bfloat16_t));
            params.srcStride = 0;
            params.dstStride = static_cast<uint32_t>((td_.valueHeads * kDim - kHalfDim) * sizeof(bfloat16_t));
            const int64_t token = loc_.batch * td_.tokens + window.tokenStart;
            DataCopyPad(gmO_[(token * td_.valueHeads + loc_.hv) * kDim + vColOffset_], ubO_[slot], params);
        }
    }

    __aicore__ inline void WaitNormalizedK(int64_t chunk)
    {
        if ((chunk & 1) == 0) {
            const int64_t gen = chunk >> 1;
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64NormalizedKFlagIds[gen & 1]);
        }
    }

    __aicore__ inline void ReleaseNormalizedK(int64_t chunk)
    {
        const int64_t gen = chunk >> 1;
        if (((chunk & 1) == 1) && gen + 2 < totalGens_) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64NormalizedKFlagIds[gen & 1]);
        }
    }

    __aicore__ inline void WaitNormalizedQ(int64_t chunk)
    {
        if ((chunk & 1) == 0) {
            const int64_t gen = chunk >> 1;
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64NormalizedQFlagIds[gen & 1]);
        }
    }

    __aicore__ inline void ReleaseNormalizedQ(int64_t chunk)
    {
        const int64_t gen = chunk >> 1;
        if (((chunk & 1) == 1) && gen + 2 < totalGens_) {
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
            Duplicate(ubV_[slot], static_cast<bfloat16_t>(0), kChunk * kHalfDim);
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
        }
        if (rows != 0) {
            DataCopyExtParams cp{};
            cp.blockCount = static_cast<uint16_t>(rows);
            cp.blockLen = static_cast<uint32_t>(kHalfDim * sizeof(bfloat16_t));
            DataCopyPadExtParams<bfloat16_t> pad{};
            int64_t offset = 0;
            if (td_.sequenceMajor) {
                cp.srcStride = static_cast<uint32_t>((td_.valueHeads * kDim - kHalfDim) * sizeof(bfloat16_t));
                offset = ((loc_.batch * td_.tokens + window.tokenStart) * td_.valueHeads + loc_.hv) * kDim +
                         vColOffset_;
            } else {
                cp.srcStride = static_cast<uint32_t>(kHalfDim * sizeof(bfloat16_t));
                offset = ((loc_.batch * td_.valueHeads + loc_.hv) * td_.tokens + window.tokenStart) * kDim +
                         vColOffset_;
            }
            DataCopyPad(ubV_[slot], gmV_[offset], cp, pad);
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
        ScaleVb64NzVF(ubV_[slot], ubU_, ubBeta_[gateSlot]);
        SetFlag<HardEvent::V_MTE2>(kConsVReleaseEventIds[slot]);
    }

    __aicore__ inline void UploadNextVb(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyNzToL1(l1U_[slot], ubU_, kChunk, kHalfDim, kChunk, 0);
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
        LoadB(l0B1_, l1U_[slot], 64, 64, true);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixB16L1Matrix(l1W_[slot], l0C2_, 64, 128, 64);
        SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[1]);
        SetFlag<HardEvent::FIX_MTE1>(0);

        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[0]);
        IssueMm(l0A0_, l0B1_, l0C0_, 64, 64, 64, true);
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
        LoadA(l0A1_, l1QExp_[slot], 64, 128, false);
        LoadB(l0B2_, l1H_[slot], 64, 128, !stateVFirst);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[2 + 3 * static_cast<int32_t>(slot)]);
        IssueMm(l0A1_, l0B2_, qs, 64, 64, 128, true);
    }

    __aicore__ inline void RunCubeAfterWu(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        LocalTensor<float> qs = l0CQS_[slot];

        // 1) VNew_h = U_h + W @ S_h ([64, 64]) -> publish kConsP immediately to AIV.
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
        SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[0]);

        // 2) Overlap O_h = QS_h + APrime @ VNew_h ([64, 64]) completely behind AIV Right64NzVF.
        //    Double-buffered ubO_[slot] guarantees no write-before-read hazard across chunks.
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(2 + slot);
        LoadA(l0APrime_, l1APrime_[slot], 64, 64, false);
        SetFlag<HardEvent::MTE1_MTE2>(kConsAPrimeReleaseEventIds[slot]);
        WaitFlag<HardEvent::FIX_MTE1>(0);
        LoadB(l0B3_, l1VNew_, 64, 64, true);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        IssueMm(l0APrime_, l0B3_, qs, 64, 64, 64, false);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixB16ScaledFull(ubO_[slot], qs, 64, 64, td_.scale);
        SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[2 + 3 * static_cast<int32_t>(slot)]);
        CrossCoreSetFlag<0x4, PIPE_FIX>(kConsOL);

        // 3) D_h = K^T @ Right_h ([128, 64]) or Right_h^T @ K ([64, 128]) -> publish kConsD.
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsRight);
        WaitFlag<HardEvent::M_MTE1>(0);
        if (td_.stateVFirst != 0) {
            LoadA(l0A0_, l1Right_, 64, 64, true);
            LoadB(l0B0_, l1K_[slot], 128, 64, true);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[3]);
            IssueMm(l0A0_, l0B0_, l0C1_, 64, 128, 64, true);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            FixF32Full(ubD_, l0C1_, 64, 128);
        } else {
            LoadA(l0A0_, l1K_[slot], 128, 64, true);
            LoadB(l0B0_, l1Right_, 64, 64, true);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[3]);
            IssueMm(l0A0_, l0B0_, l0C1_, 128, 64, 64, true);
            SetFlag<HardEvent::M_MTE1>(0);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            FixF32Full(ubD_, l0C1_, 128, 64);
        }
        SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[3]);
        CrossCoreSetFlag<0x4, PIPE_FIX>(kConsD);
    }

    FusedTilingData td_{};
    ChainLoc loc_{};
    uint32_t vHalf_{0};
    int64_t vColOffset_{0};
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
    LocalTensor<bfloat16_t> ubV_[2], ubO_[2];
    LocalTensor<bfloat16_t> ubQHat_, ubKHat_, ubZeroBf_, ubInitB_, ubOSB_;
    LocalTensor<bfloat16_t> ubHExport_;
    LocalTensor<float> ubG_[3], ubEnergy_[3], ubBeta_[3], ubEnergyRecip_[3];
    LocalTensor<uint32_t> ubShift_;
    LocalTensor<bfloat16_t> l1W_[2], l1U_[2], l1QExp_[2], l1K_[2], l1H_[2];
    LocalTensor<bfloat16_t> l1VNew_, l1Right_, l1APrime_[2], l1T_[2];
    LocalTensor<bfloat16_t> l0A0_, l0A1_, l0APrime_;
    LocalTensor<bfloat16_t> l0B0_, l0B1_, l0B2_, l0B3_;
    LocalTensor<float> l0C0_, l0C1_, l0C2_, l0CQS_[2];
};

// ======================= ROUTE 65 (2P+2C Split-V64) Drivers =======================
__aicore__ inline void RunChunk64SplitVPipelineAiv(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR rawG, GM_ADDR beta,
                                                   GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cuSeqlens,
                                                   GM_ADDR gCumsum, GM_ADDR a, GM_ADDR qHat, GM_ADDR kHat,
                                                   GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaEff,
                                                   GM_ADDR h, GM_ADDR o, GM_ADDR initialState,
                                                   GM_ADDR finalState, GM_ADDR workspace,
                                                   const FusedTilingData &td)
{
    const uint32_t group = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t chain = group >> 2;
    const uint32_t role = group & 3U;
    const bool idle = chain >= td.chainCount;
    if (role < 2U) {
        ProducerRole prod;
        prod.Init(k, q, rawG, beta, a, workspace, aLog, dtBias,
                  qHat, kHat, qRstd, kRstd, gCumsum, betaEff, td);
        prod.RunAiv(cuSeqlens, chain, idle, static_cast<int64_t>(role), 2);
    } else if (td.writeH != 0) {
        ConsumerSplitVRole<true> cons;
        cons.Init(v, a, rawG, beta, o, h, aLog, dtBias,
                  initialState, finalState, workspace, td, role - 2U);
        cons.RunAiv(cuSeqlens, chain, idle);
    } else {
        ConsumerSplitVRole<false> cons;
        cons.Init(v, a, rawG, beta, o, h, aLog, dtBias,
                  initialState, finalState, workspace, td, role - 2U);
        cons.RunAiv(cuSeqlens, chain, idle);
    }
    SetFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(0);
}

__aicore__ inline void RunChunk64SplitVPipelineAic(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR rawG, GM_ADDR beta,
                                                   GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cuSeqlens,
                                                   GM_ADDR gCumsum, GM_ADDR a, GM_ADDR qHat, GM_ADDR kHat,
                                                   GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaEff,
                                                   GM_ADDR h, GM_ADDR o, GM_ADDR initialState,
                                                   GM_ADDR finalState, GM_ADDR workspace,
                                                   const FusedTilingData &td)
{
    const uint32_t group = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t chain = group >> 2;
    const uint32_t role = group & 3U;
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
        ConsumerSplitVRole<true> cons;
        cons.Init(v, a, rawG, beta, o, h, aLog, dtBias,
                  initialState, finalState, workspace, td, role - 2U);
        cons.RunAic(cuSeqlens, chain, idle);
    } else {
        ConsumerSplitVRole<false> cons;
        cons.Init(v, a, rawG, beta, o, h, aLog, dtBias,
                  initialState, finalState, workspace, td, role - 2U);
        cons.RunAic(cuSeqlens, chain, idle);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    for (int32_t region = 0; region < kL0CReleaseEventCount; ++region) {
        WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[region]);
    }
}

} // namespace ChunkGatedDeltaRuleFwdArch92

#endif // CHUNK_GATED_DELTA_RULE_FWD_ARCH92_SPLITV_H
