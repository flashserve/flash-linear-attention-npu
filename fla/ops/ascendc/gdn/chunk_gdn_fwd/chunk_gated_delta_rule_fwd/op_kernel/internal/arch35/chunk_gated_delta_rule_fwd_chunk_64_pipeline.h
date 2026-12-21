/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 *
 * Sparse pipeline: Consumer/Producer implementations and role scheduling.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_CHUNK_64_PIPELINE_H
#define CHUNK_GATED_DELTA_RULE_FWD_CHUNK_64_PIPELINE_H

#include "../gdn_common.h"
#include "chunk_gated_delta_rule_fwd_chunk_64_cube.h"
#include "chunk_gated_delta_rule_fwd_chunk_64_vector.h"

namespace ChunkGatedDeltaRuleFwdChunk64 {

__aicore__ inline ChainLoc ResolveChain(const FusedTilingData &td, GM_ADDR cuSeqlens,
                                        uint32_t chainIdx)
{
    ChainLoc loc{};
    loc.hv = static_cast<int64_t>(chainIdx) % td.valueHeads;
    const int64_t sequence = static_cast<int64_t>(chainIdx) / td.valueHeads;
    loc.kh = loc.hv / (td.valueHeads / td.keyHeads);
    // The first active value head of a GVA group publishes Q/K in this wave.
    const uint32_t slot = chainIdx % (td.launchGroups / 2U);
    const uint32_t withinHead = loc.hv - loc.kh * (td.valueHeads / td.keyHeads);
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

// The MTE2 destination of each strided scalar occupies one UB block.
template <typename T>
__aicore__ inline void ReadColumn(LocalTensor<float> tmp, GlobalTensor<T> src, int64_t pos,
                                  uint32_t rows, uint32_t heads)
{
    DataCopyExtParams cp{};
    cp.blockCount = rows;
    cp.blockLen = sizeof(T);
    cp.srcStride = (heads - 1) * sizeof(T);
    DataCopyPadExtParams<T> pad{};
    DataCopyPad(tmp.template ReinterpretCast<T>(), src[pos], cp, pad);
}

__aicore__ inline void PackColumn(LocalTensor<float> dst, LocalTensor<float> tmp, uint32_t rows, bool bf16)
{
    __ubuf__ float *in = (__ubuf__ float *)tmp.GetPhyAddr();
    __ubuf__ float *out = (__ubuf__ float *)dst.GetPhyAddr();
    __VEC_SCOPE__
    {
        RegTensor<int32_t> lane;
        RegTensor<float> data;
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg valid = UpdateMask<float>(rows);
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(lane, 0);
        Muls(lane, lane, 8, all);
        Gather(data, in, (RegTensor<uint32_t> &)lane, valid);
        if (bf16) {
            RegTensor<float> casted;
            Cast<float, bfloat16_t, kChunk64CastB16F32>(casted, (RegTensor<bfloat16_t> &)data, valid);
            StoreAlign(out, casted, valid);
        } else {
            StoreAlign(out, data, valid);
        }
    }
}

__aicore__ inline void UnpackColumn(LocalTensor<float> tmp, LocalTensor<float> src)
{
    __ubuf__ float *out = (__ubuf__ float *)tmp.GetPhyAddr();
    __ubuf__ float *in = (__ubuf__ float *)src.GetPhyAddr();
    __VEC_SCOPE__
    {
        RegTensor<int32_t> lane;
        RegTensor<float> data;
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        Arange<int32_t, IndexOrder::INCREASE_ORDER>(lane, 0);
        Muls(lane, lane, 8, all);
        LoadAlign(data, in);
        Scatter(out, data, (RegTensor<uint32_t> &)lane, all);
    }
}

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

// Consumer implementation and AIC/AIV scheduling.
template <bool WriteH, bool Direct = false>
class ConsumerRole {
public:
    __aicore__ inline void Init(GM_ADDR v, GM_ADDR a, GM_ADDR rawG, GM_ADDR beta,
                                GM_ADDR o, GM_ADDR h, GM_ADDR aLog, GM_ADDR dtBias,
                                GM_ADDR initialState, GM_ADDR finalState, GM_ADDR workspace,
                                const FusedTilingData &td)
    {
        td_ = td;
        sub_ = GetSubBlockIdx();
        gmV_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v));
        gmT_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            GetUserWorkspace(workspace) + td.normalizedQKOffset / 2));
        gmAPrime_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            GetUserWorkspace(workspace) + td.workspaceOffset));
        gmNormQ_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            GetUserWorkspace(workspace) + td.normalizedQKOffset));
        gmNormK_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            GetUserWorkspace(workspace) + td.normalizedQKOffset +
            (td.launchGroups / 2U) * kRingChunks * kChunkElems * sizeof(bfloat16_t)));
        gmG16_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rawG));
        gmBeta16_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(beta));
        gmG_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rawG));
        gmBeta_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(beta));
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

        loc_ = idle ? ChainLoc{} : ResolveChain(td_, cuSeqlens, chain);
        // Prime both K UB slots before the chunk loop.
        SetFlag<HardEvent::MTE3_MTE2>(1);
        SetFlag<HardEvent::MTE3_MTE2>(2);
        // Prime normalized K/Q credits for pairs 0/1.
        const int64_t globalPairs = (td_.maxChunks + 1) / 2;
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64NormalizedKFlagIds[0]);
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64NormalizedQFlagIds[0]);
        if (globalPairs >= 2) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64NormalizedKFlagIds[1]);
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64NormalizedQFlagIds[1]);
        }
        if (loc_.chunks == 0 && !idle) {
            LoadInitialState(0);
            ConvertInitialState(0);
        }
        if (loc_.chunks != 0) {
            RunAivPrologue();
        }
        for (int64_t iteration = 0; iteration < td_.maxChunks; ++iteration) {
            if (iteration < loc_.chunks) {
                const int64_t next = iteration + 1;
                if (next < loc_.chunks) {
                    // Signal tail padding before the AIC waits on the paired T loads.
                    PrepareTailT(next);
                    // Consume the gate event before prefetch reuses its ID.
                    PrepareLoadedGate(next);
                    // Queue K before the gate/V prefetch on the in-order MTE2 pipe.
                    PrepareNormalizedQKLoad(next);
                    if (next + 1 < loc_.chunks) {
                        IssueGateInputs(next + 1);
                        IssueV(next + 1);
                    }
                    ComputeNextVb(next);
                    ComputeNormalizedK(next);
                }
                RunAivAfterWu(iteration);
            } else if ((iteration & 1) == 0) {
                WaitNormalizedK(iteration);
                WaitNormalizedQ(iteration);
            }
        }

        // Drain local UB/L1 releases and the final-state source before exit.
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
                WaitFlag<HardEvent::MTE3_V>(7);
                hExportReleaseArmed_ = false;
            }
        }
        if (!idle && td_.storeFinalState != 0) {
            const int64_t offset = (loc_.seq * td_.valueHeads + loc_.hv) * kStateElems +
                                   sub_ * (kStateElems / 2);
            if (td_.stateFp32 != 0) {
                DataCopy(gmFinalF_[offset], ubStateF_, kStateElems / 2);
            } else {
                Bf16PanelsToNd(ubInitB_, ubStateB_);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(gmFinalB_[offset], ubInitB_, kStateElems / 2);
            }
        }
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
    }

    __aicore__ inline void RunAic(GM_ADDR cuSeqlens, uint32_t chain, bool idle)
    {
        InitBuffersCommon();
        InitBuffersAic();
        loc_ = idle ? ChainLoc{} : ResolveChain(td_, cuSeqlens, chain);
        const int64_t globalPairs = (td_.maxChunks + 1) / 2;
        // Prime T/APrime generations 0/1. Later joins return pair+2 credits.
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[0]);
        CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64APrimeBarrierFlagIds[0]);
        if (globalPairs >= 2) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[1]);
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64APrimeBarrierFlagIds[1]);
        }
        for (int64_t iteration = 0; iteration < td_.maxChunks; ++iteration) {
            // Join T once per pair before the even chunk's GM->L1 T copy.
            if ((iteration & 1) == 0) {
                const int64_t pair = iteration >> 1;
                CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[pair & 1]);
                if (pair + 2 < globalPairs) {
                    CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[pair & 1]);
                }
            }
            if (iteration < loc_.chunks) {
                RunCubePrepare(iteration);
                RunCubeQs(iteration);
                RunCubeAfterWu(iteration);
            } else if ((iteration & 1) == 0) {
                // Empty/short chains still join APrime on the AIC FIX queue.
                const int64_t pair = iteration >> 1;
                CrossCoreWaitFlag<0x0, PIPE_FIX>(kChunk64APrimeBarrierFlagIds[pair & 1]);
                if (pair + 2 < globalPairs) {
                    CrossCoreSetFlag<0x0, PIPE_FIX>(kChunk64APrimeBarrierFlagIds[pair & 1]);
                }
            }
        }
        // Drain the final T/APrime L1 reads before this physical pair is reused.
        if (loc_.chunks >= 2) {
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(kConsAPrimeReleaseEventIds[0]);
            if ((loc_.chunks & 1) == 0) {
                WaitFlag<HardEvent::MTE1_MTE2>(1);
            }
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
        // These UB/L1 values cross the AIC/AIV boundary.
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

        columns_ = buf.GetBuffer<BufferType::ASCEND_UB, float>(kCUbEndFinal);
        static_assert(kCUbEndFinal + 4 * kKiB <= kUbBudget);
        ubStateF_ = buf.GetBuffer<BufferType::ASCEND_UB, float>(kCUbStateF);
        ubStateB_ = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(kCUbStateB);
        ubInitB_ = ubD_.ReinterpretCast<bfloat16_t>();
        ubP_ = buf.GetBuffer<BufferType::ASCEND_UB, float>(kCUbP);
        ubDecay_[0] = ubP_;
        ubDecay_[1] = ubP_[64];
        ubScratch_ = ubP_[256];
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
        // bank1 holds QExp first, APrime behind it; they never overlap.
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

    // QS/O accumulator and its release event are selected by chunk parity: the Fixpipe of chunk i's O therefore never gates chunk i+1's QS.

    __aicore__ inline void LoadInitialState(int32_t eventId = 2)
    {
        if (hasInitial_) {
            if (td_.stateFp32 != 0) {
                DataCopy(ubStateF_, gmInitF_[((loc_.seq * td_.valueHeads + loc_.hv) * kStateElems + sub_ * (kStateElems / 2))], kStateElems / 2);
            } else {
                DataCopy(ubInitB_, gmInitB_[((loc_.seq * td_.valueHeads + loc_.hv) * kStateElems + sub_ * (kStateElems / 2))], kStateElems / 2);
            }
            // Initial-state MTE2 uses event 2; Q/K/V and gate use 0/1, 4/5, 3 and 0 respectively.
            SetFlag<HardEvent::MTE2_V>(eventId);
        } else {
            Duplicate(ubStateF_, 0.0f, kStateElems / 2);
            Duplicate(ubStateB_, static_cast<bfloat16_t>(0), kStateElems / 2);
        }
    }

    __aicore__ inline void ConvertInitialState(int32_t eventId = 2)
    {
        if (hasInitial_) {
            WaitFlag<HardEvent::MTE2_V>(eventId);
            if (td_.stateFp32 != 0) {
                StateMirrorVF(ubStateF_, ubStateB_);
            } else {
                StateWidenVF(ubInitB_, ubStateF_, ubStateB_);
            }
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
    }

    __aicore__ inline void RunAivPrologue()
    {
        // H preparation starts after the previous chain's EndChain drain.
        IssueGateInputs(0);
        // V runs one iteration ahead of its Vb computation, like the gates.
        IssueV(0);
        // The gate readiness event is a single ID: consume gate 0's publication before gate 1's IssueGateInputs sets it again, so the ID never sees back-to-back sets.
        PrepareLoadedGate(0, true);
        if (loc_.chunks > 1) {
            IssueGateInputs(1);
            IssueV(1);
        }
        ComputeNextVb(0);
        UploadNextVb(0);
        PrepareNormalizedQKLoad(0);
        ComputeNormalizedK(0);
        UploadNormalizedK(0);
        ConsumeNormalizedQ(0);
        ConvertInitialState();
        PrepareTailT(0);
        PrepareCurrentStateHalf(0, 0, false);
        PrepareCurrentStateHalf(0, 1, false);
        // H was already published, so this decay cannot change the S used by QS/W@S.
        StateDecayVF(ubStateF_, chunkDecay_[0]);
        PrepareRightDecay(0);
    }

    __aicore__ inline void PrepareCurrentStateHalf(int64_t chunk, uint32_t half, bool applyDecay)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk, chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(chunk % 3);
        LocalTensor<bfloat16_t> hPanel = l1H_[slot][half * (kStateElems / 2)];
        LocalTensor<bfloat16_t> statePanel = ubStateB_[half * kHalfDim * kHalfDim];
        CopyNzToL1(hPanel, statePanel, kHalfDim, kHalfDim, kDim,
                   sub_ * static_cast<uint32_t>(kHalfDim));
        if constexpr (WriteH) {
            // This call is absent from the default specialization.
            ExportHState(chunk, half, statePanel);
        }
        if (half != 0) {
            // MTE3 is ordered, so the second-half release covers both H panels.
            SetFlag<HardEvent::MTE3_V>(5);
        ubStateBArmed_ = true;
        }
        if (half == 0) {
            // PrepareLoadedGate publishes gate/energy on V_S event 1.
            WaitFlag<HardEvent::V_S>(1);
            chunkDecay_[slot] = ubEnergy_[gateSlot].GetValue(window.rows - 1);
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsS);
        } else {
            CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsS1);
        }
        if (applyDecay) {
            StateDecay64VF(ubStateF_, chunkDecay_[slot], half * kHalfDim);
        }
    }

    __attribute__((noinline)) __aicore__ void ExportHState(
        int64_t chunk, uint32_t half, LocalTensor<bfloat16_t> statePanel)
    {
        // Export the chunk-entry state before decay.
        if (hExportReleaseArmed_) {
            WaitFlag<HardEvent::MTE3_V>(7);
            hExportReleaseArmed_ = false;
        }
        Bf16PanelsToNd64(ubHExport_, statePanel);
        SetFlag<HardEvent::V_MTE3>(4);
        WaitFlag<HardEvent::V_MTE3>(4);
        const int64_t tile = loc_.chunkBase + chunk;
        const int64_t base = (tile * td_.valueHeads + loc_.hv) * kStateElems +
            sub_ * (kStateElems / 2) + half * kHalfDim;
        DataCopyExtParams params{};
        params.blockCount = static_cast<uint16_t>(kHalfDim);
        params.blockLen = static_cast<uint32_t>(kHalfDim * sizeof(bfloat16_t));
        params.srcStride = 0;
        params.dstStride = static_cast<uint32_t>((kDim - kHalfDim) * sizeof(bfloat16_t));
        params.rsv = 0;
        DataCopyPad(gmH_[base], ubHExport_, params);
        // Arm only; the next conversion or the pass tail consumes it.
        if (hExportReleaseArmed_) {
            WaitFlag<HardEvent::MTE3_V>(7);
        }
        SetFlag<HardEvent::MTE3_V>(7);
        hExportReleaseArmed_ = true;
    }

    __aicore__ inline void PrepareTailT(int64_t chunk)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk, chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        if (window.rows == kChunk) {
            return;
        }
        const uint32_t firstRow = sub_ * kHalfRows;
        // LoadT reads only valid rows.
        Duplicate(ubZeroBf_, static_cast<bfloat16_t>(0), kHalfRows * kChunk);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyNzToL1(l1T_[chunk & 1], ubZeroBf_, kHalfRows, kChunk, kChunk, firstRow);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsTailT);
    }

    __aicore__ inline void RunAivAfterWu(int64_t chunk)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk, chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t firstRow = sub_ * kHalfRows;
        const int64_t remaining = window.rows - static_cast<int64_t>(firstRow);
        const uint32_t rows = remaining <= 0 ? 0U
            : static_cast<uint32_t>(remaining < kHalfRows ? remaining : kHalfRows);
        CrossCoreWaitFlag<0x4, PIPE_V>(kConsP);
        // PrepareRightDecay published ubDecay immediately after writing it.
        WaitFlag<HardEvent::V_S>(2);
        if (ubRightArmed_) {
            WaitFlag<HardEvent::MTE3_V>(4);
            ubRightArmed_ = false;
        }
        Right64NzVF(ubVNew_, ubRight_, ubDecay_[slot], firstRow);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyNzToL1(l1Right_, ubRight_, kHalfRows, kHalfDim, kChunk, firstRow);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsRight);

        CrossCoreWaitFlag<0x4, PIPE_V>(kConsP1);
        LocalTensor<bfloat16_t> vNewC2 = ubVNew_[kHalfRows * kHalfDim];
        LocalTensor<bfloat16_t> rightC2 = ubRight_[kHalfRows * kHalfDim];
        Right64NzVF(vNewC2, rightC2, ubDecay_[slot], firstRow);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        LocalTensor<bfloat16_t> l1RightC2 = l1Right_[kChunk * kHalfDim];
        CopyNzToL1(l1RightC2, rightC2, kHalfRows, kHalfDim, kChunk, firstRow);
        SetFlag<HardEvent::MTE3_V>(4);
        ubRightArmed_ = true;
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsRight1);
        if (chunk + 1 < loc_.chunks) {
            // Current Right is published before next-chunk L1 uploads.
            UploadNextVb(chunk + 1);
            UploadNormalizedK(chunk + 1);
            ConsumeNormalizedQ(chunk + 1);
        }

        CrossCoreWaitFlag<0x4, PIPE_V>(kConsD);
        if (ubStateBArmed_) {
            WaitFlag<HardEvent::MTE3_V>(5);
            ubStateBArmed_ = false;
        }
        StateAddD64VF(ubStateF_, ubStateB_, ubD_, 0);
        if (chunk + 1 < loc_.chunks) {
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            PrepareCurrentStateHalf(chunk + 1, 0, true);
            PrepareRightDecay(chunk + 1);
        }
        CrossCoreWaitFlag<0x4, PIPE_V>(kConsD1);
        LocalTensor<float> dC2 = ubD_[kHalfDim * kHalfDim];
        StateAddD64VF(ubStateF_, ubStateB_, dC2, kHalfDim);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        if (chunk + 1 < loc_.chunks) {
            PrepareCurrentStateHalf(chunk + 1, 1, true);
        }
        CrossCoreWaitFlag<0x4, PIPE_MTE3>(kConsOL);
        // Skip the empty lane only after it has joined the output wait.
        if (rows != 0) {
            DataCopyExtParams params{};
            params.blockCount = static_cast<uint16_t>(rows);
            params.blockLen = kDim * sizeof(bfloat16_t);
            params.dstStride = (td_.valueHeads - 1) * kDim * sizeof(bfloat16_t);
            const int64_t token = loc_.batch * td_.tokens + window.tokenStart + firstRow;
            DataCopyPad(gmO_[(token * td_.valueHeads + loc_.hv) * kDim], ubO_, params);
        }
    }

    __aicore__ inline void WaitNormalizedK(int64_t chunk)
    {
        const int64_t pair = chunk >> 1;
        // Credit protocol on a single pipe: receive generation pair, then return the pair+2 credit on the same flag ID (IDs alternate with period 2, so pair+2 aliases pair's ID).
        CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64NormalizedKFlagIds[pair & 1]);
        if (pair + 2 < (td_.maxChunks + 1) / 2) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64NormalizedKFlagIds[pair & 1]);
        }
    }

    __aicore__ inline void WaitNormalizedQ(int64_t chunk)
    {
        const int64_t pair = chunk >> 1;
        CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64NormalizedQFlagIds[pair & 1]);
        if (pair + 2 < (td_.maxChunks + 1) / 2) {
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64NormalizedQFlagIds[pair & 1]);
        }
    }

    __aicore__ inline void IssueNormalizedQKLoad(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t firstRow = sub_ * kHalfRows;
        LocalTensor<bfloat16_t> kBuffer = slot == 0 ? ubKHat_ : ubK_;
        LocalTensor<bfloat16_t> qBuffer = slot == 0 ? ubQHat_ : ubQ_;
        // Wait for this slot's primed flag or previous K L1 upload before the new GM load overwrites its UB.
        WaitFlag<HardEvent::MTE3_MTE2>(1 + slot);
        const int64_t offset = (loc_.normBase + (chunk & (kRingChunks - 1))) * kChunkElems;
        if ((chunk & 1) == 0) {
            // Join K and Q independently so the K GM read can overlap Q compute.
            WaitNormalizedK(chunk);
        }
        {
            DataCopyParams params{8, kHalfRows * 16 * sizeof(bfloat16_t) / 32,
                                  (kChunk - kHalfRows) * 16 * sizeof(bfloat16_t) / 32, 0};
            DataCopy(kBuffer, gmNormK_[offset + firstRow * 16], params);
        }
        SetFlag<HardEvent::MTE2_MTE3>(slot);
        SetFlag<HardEvent::MTE2_V>(slot);
        if ((chunk & 1) == 0) {
            WaitNormalizedQ(chunk);
        }
        if (chunk >= 2) {
            // The slot's previous reader is QHatExpNzVF(chunk-2) on V.
            WaitFlag<HardEvent::V_MTE2>(kConsQReleaseEventIds[slot]);
        }
        {
            DataCopyParams params{8, kHalfRows * 16 * sizeof(bfloat16_t) / 32,
                                  (kChunk - kHalfRows) * 16 * sizeof(bfloat16_t) / 32, 0};
            DataCopy(qBuffer, gmNormQ_[offset + firstRow * 16], params);
        }
        // K and Q have independent Vector readiness events.
        SetFlag<HardEvent::MTE2_V>(4 + slot);
    }

    __aicore__ inline void ComputeNormalizedK(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(chunk % 3);
        const uint32_t firstRow = sub_ * kHalfRows;
        LocalTensor<bfloat16_t> kBuffer = slot == 0 ? ubKHat_ : ubK_;
        WaitFlag<HardEvent::MTE2_V>(slot);
        if (ubWArmed_) {
            WaitFlag<HardEvent::MTE3_V>(2);
            ubWArmed_ = false;
        }
        KHatKbgNzVF(kBuffer, ubW_, ubBeta_[gateSlot], ubEnergy_[gateSlot], firstRow);
    }

    __aicore__ inline void UploadNormalizedK(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t firstRow = sub_ * kHalfRows;
        LocalTensor<bfloat16_t> kBuffer = slot == 0 ? ubKHat_ : ubK_;
        WaitFlag<HardEvent::MTE2_MTE3>(slot);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyNzToL1(l1K_[slot], kBuffer, kHalfRows, kDim, kChunk, firstRow);
        SetFlag<HardEvent::MTE3_MTE2>(1 + slot);
        CopyNzToL1(l1W_[slot], ubW_, kHalfRows, kDim, kChunk, firstRow);
        SetFlag<HardEvent::MTE3_V>(2);
        ubWArmed_ = true;
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsW);
    }

    __aicore__ inline void ConsumeNormalizedQ(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(chunk % 3);
        const uint32_t firstRow = sub_ * kHalfRows;
        LocalTensor<bfloat16_t> qBuffer = slot == 0 ? ubQHat_ : ubQ_;
        WaitFlag<HardEvent::MTE2_V>(4 + slot);
        if (ubOSBArmed_) {
            WaitFlag<HardEvent::MTE3_V>(1);
            ubOSBArmed_ = false;
        }
        QHatExpNzVF(qBuffer, ubOSB_, ubEnergy_[gateSlot], firstRow);
        // Release the Q UB slot to the chunk+2 load; the load no longer trails IssueGateInputs' V drain, so this release is the only guard.
        SetFlag<HardEvent::V_MTE2>(kConsQReleaseEventIds[slot]);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        CopyNzToL1(l1QExp_[slot], ubOSB_, kHalfRows, kDim, kChunk, firstRow);
        SetFlag<HardEvent::MTE3_V>(1);
        ubOSBArmed_ = true;
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsQExp);
    }

    __aicore__ inline void PrepareNormalizedQKLoad(int64_t chunk)
    {
        if ((chunk & 1) == 0) {
            // At each even chunk, issue both chunks' GM transfers back-to-back.
            IssueNormalizedQKLoad(chunk);
            if (chunk + 1 < loc_.chunks) {
                IssueNormalizedQKLoad(chunk + 1);
            }
        }
    }

    __aicore__ inline void IssueGateInputs(int64_t chunk)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk, chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t gateSlot = static_cast<uint32_t>(chunk % 3);
        if (window.rows < kChunk) {
            Duplicate(ubG_[gateSlot], 0.0f, kChunk);
            Duplicate(ubBeta_[gateSlot], 0.0f, kChunk);
        }
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
        const int64_t offset = (loc_.batch * td_.valueHeads + loc_.hv) * td_.tokens + window.tokenStart;
        if (Direct) {
            const int64_t pos = (loc_.batch * td_.tokens + window.tokenStart) * td_.valueHeads + loc_.hv;
            if (td_.gateBf16) {
                ReadColumn(columns_, gmG16_, pos, window.rows, td_.valueHeads);
            } else {
                ReadColumn(columns_, gmG_, pos, window.rows, td_.valueHeads);
            }
            if (td_.betaBf16) {
                ReadColumn(columns_[512], gmBeta16_, pos, window.rows, td_.valueHeads);
            } else {
                ReadColumn(columns_[512], gmBeta_, pos, window.rows, td_.valueHeads);
            }
        } else {
            CopyGmToUb(ubG_[gateSlot], gmG_, offset, static_cast<uint32_t>(window.rows));
            CopyGmToUb(ubBeta_[gateSlot], gmBeta_, offset, static_cast<uint32_t>(window.rows));
        }
        // Publish exactly this chunk's gate/beta loads, nothing newer.
        SetFlag<HardEvent::MTE2_V>(kConsGateEvent);
    }

    // V loads run one iteration ahead of their ComputeNextVb consumption: iteration i issues chunk i+2 into the parity slot that chunk i's Vb computation has just released.
    __aicore__ inline void IssueV(int64_t chunk)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk, chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t firstRow = sub_ * kHalfRows;
        const int64_t remaining = window.rows - static_cast<int64_t>(firstRow);
        const uint32_t rows = remaining <= 0 ? 0U
            : static_cast<uint32_t>(remaining < kHalfRows ? remaining : kHalfRows);
        if (chunk >= 2) {
            // The slot's previous reader is ComputeNextVb(chunk-2) on V.
            WaitFlag<HardEvent::V_MTE2>(kConsVReleaseEventIds[slot]);
        }
        if (rows < kHalfRows) {
            Duplicate(ubV_[slot], static_cast<bfloat16_t>(0), kHalfRows * kDim);
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
        }
        const int64_t token = window.tokenStart + firstRow;
        if (Direct && td_.sequenceMajor) {
            ReadRows(ubV_[slot], gmV_, ((loc_.batch * td_.tokens + token) * td_.valueHeads + loc_.hv) * kDim,
                     rows, td_.valueHeads);
        } else {
            CopyGmToUb(ubV_[slot], gmV_,
                       ((loc_.batch * td_.valueHeads + loc_.hv) * td_.tokens + token) * kDim, rows * kDim);
        }
        SetFlag<HardEvent::MTE2_V>(kConsVEventIds[slot]);
    }

    __aicore__ inline void PrepareLoadedGate(int64_t chunk, bool includeInitial = false)
    {
        const uint32_t gateSlot = static_cast<uint32_t>(chunk % 3);
        // V is issued separately one iteration early; only this chunk's gate/beta loads are consumed here.
        WaitFlag<HardEvent::MTE2_V>(kConsGateEvent);
        if (Direct) {
            const uint32_t valid = chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk;
            PackColumn(ubG_[gateSlot], columns_, valid, td_.gateBf16);
            PackColumn(ubBeta_[gateSlot], columns_[512], valid, td_.betaBf16);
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
        CumsumEnergyVF(ubG_[gateSlot], ubEnergy_[gateSlot], ubEnergyRecip_[gateSlot], ubShift_);
        SetFlag<HardEvent::V_S>(1);
        if (includeInitial) {
            LoadInitialState();
        }
    }

    __aicore__ inline void PrepareRightDecay(int64_t chunk)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk, chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(chunk % 3);
        const uint32_t firstRow = sub_ * kHalfRows;
        // Gate/energy V_S event 1 was consumed by PrepareCurrentStateHalf.
        const bool gateRatioSafe = GateRatioSafe(ubG_[gateSlot], ubScratch_, static_cast<uint32_t>(window.rows));
        const float gLast = ubG_[gateSlot].GetValue(window.rows - 1);
        const float lastEnergy = chunkDecay_[slot];
        DecayVF(ubDecay_[slot], ubG_[gateSlot], ubEnergyRecip_[gateSlot], gLast, lastEnergy,
                gateRatioSafe, firstRow);
        // Publish decay now rather than draining all Vector work at its use.
        SetFlag<HardEvent::V_S>(2);
    }

    __aicore__ inline void ComputeNextVb(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(chunk % 3);
        const uint32_t firstRow = sub_ * kHalfRows;
        WaitFlag<HardEvent::MTE2_V>(kConsVEventIds[slot]);
        if (ubUArmed_) {
            WaitFlag<HardEvent::MTE3_V>(3);
            ubUArmed_ = false;
        }
        ScaleVbNzVF(ubV_[slot], ubU_, ubBeta_[gateSlot], firstRow);
        // Release the slot to the chunk+2 load issued next iteration.
        SetFlag<HardEvent::V_MTE2>(kConsVReleaseEventIds[slot]);
    }

    __aicore__ inline void UploadNextVb(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const uint32_t firstRow = sub_ * kHalfRows;
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyNzToL1(l1U_[slot], ubU_, kHalfRows, kDim, kChunk, firstRow);
        SetFlag<HardEvent::MTE3_V>(3);
        ubUArmed_ = true;
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kConsU);
    }

    __aicore__ inline void LoadT(int64_t chunk)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk, chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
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

    __aicore__ inline void RunCubeQs(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        const bool stateVFirst = td_.stateVFirst != 0;
        LocalTensor<float> qs = l0CQS_[static_cast<uint32_t>((chunk) & 1)];
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsQExp);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kConsQExp + kAiv1FlagOffset));
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsS);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kConsS + kAiv1FlagOffset));
        if (stateVFirst) {
            // Every V-row half depends on both K-column panels.
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsS1);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kConsS1 + kAiv1FlagOffset));
        }
        // QExp goes to bank1 and H to its own B slots, so neither load waits for the T@Vb mmad still in flight.
        LoadA(l0A1_, l1QExp_[slot], 64, 128, false);
        if (stateVFirst) {
            LoadBStateVFirst(l0B2_, l1H_[slot], 0);
        } else {
            LoadB(l0B2_, l1H_[slot], 64, 128, true);
        }
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        // Consume the same-parity O Fixpipe release (two chunks back) before reinitializing this parity's accumulator.
        WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[2 + 3 * static_cast<int32_t>((chunk) & 1)]);
        IssueMm(l0A1_, l0B2_, qs, 64, 64, 128, true);

        if (!stateVFirst) {
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsS1);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kConsS1 + kAiv1FlagOffset));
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
        // M orders C2 after C1 and the W@S mmads behind both, so QS needs no completion wait of its own; the O accumulation consumes the result.
    }

    __aicore__ inline void RunCubePrepare(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        if ((chunk & 1) == 0) {
            // Load both lanes' T tiles back-to-back on independent MTE2_MTE1 flags so this lane's T@Kbg never waits for the other lane's load.
            if (chunk >= 2) {
                WaitFlag<HardEvent::MTE1_MTE2>(0);
                WaitFlag<HardEvent::MTE1_MTE2>(1);
            }
            if (chunk + 1 == loc_.chunks && loc_.tailRows < kChunk) {
                // The AIVs' zero fill must retire before this MTE2 load.
                CrossCoreWaitFlag<0x4, PIPE_MTE2>(kConsTailT);
                CrossCoreWaitFlag<0x4, PIPE_MTE2>(static_cast<uint16_t>(kConsTailT + kAiv1FlagOffset));
            }
            LoadT(chunk);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            if (chunk + 1 < loc_.chunks) {
                if (chunk + 2 == loc_.chunks && loc_.tailRows < kChunk) {
                    CrossCoreWaitFlag<0x4, PIPE_MTE2>(kConsTailT);
                    CrossCoreWaitFlag<0x4, PIPE_MTE2>(static_cast<uint16_t>(kConsTailT + kAiv1FlagOffset));
                }
                LoadT(chunk + 1);
                SetFlag<HardEvent::MTE2_MTE1>(1);
            }
            // The APrime join and loads follow T: T never waits for APrime.
            const int64_t pair = chunk >> 1;
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64APrimeBarrierFlagIds[pair & 1]);
            if (pair + 2 < (td_.maxChunks + 1) / 2) {
                CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64APrimeBarrierFlagIds[pair & 1]);
            }
            if (chunk >= 2) {
                WaitFlag<HardEvent::MTE1_MTE2>(kConsAPrimeReleaseEventIds[chunk & 1]);
            }
            // Even chunks load both APrime lanes. Consecutive chunks are Hv tiles apart.
            const int64_t offset = (loc_.matrixBase + (chunk & (kRingChunks - 1))) * kMatrixElems;
            DataCopy(l1APrime_[0], gmAPrime_[offset], kMatrixElems);
            SetFlag<HardEvent::MTE2_MTE1>(2);
            if (chunk + 1 < loc_.chunks) {
                if (chunk >= 2) {
                    WaitFlag<HardEvent::MTE1_MTE2>(kConsAPrimeReleaseEventIds[1]);
                }
                DataCopy(l1APrime_[1], gmAPrime_[offset + kMatrixElems], kMatrixElems);
                SetFlag<HardEvent::MTE2_MTE1>(3);
            }
        }
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsW);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kConsW + kAiv1FlagOffset));
        // T@Kbg and T@Vb do not depend on H.
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        LoadA(l0A0_, l1T_[slot], 64, 64, false);
        SetFlag<HardEvent::MTE1_MTE2>(slot);
        LoadB(l0B0_, l1W_[slot], 128, 64, true);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[1]);
        IssueMm(l0A0_, l0B0_, l0C2_, 64, 128, 64, true);
        LoadB(l0B1_, l1U_[slot], 128, 64, true);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixB16L1Matrix(l1W_[slot], l0C2_, 64, 128, 64);
        SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[1]);
        // Publish W as soon as its Fixpipe is ordered; U and QS are independent.
        SetFlag<HardEvent::FIX_MTE1>(0);

        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsU);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kConsU + kAiv1FlagOffset));
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[0]);
        IssueMm(l0A0_, l0B1_, l0C0_, 64, 128, 64, true);
        // T@Vb keeps bank0's T and the l0C0 accumulator live until W@S accumulates onto them.
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
    }

    __aicore__ inline void RunCubeAfterWu(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>(chunk & 1);
        LocalTensor<float> qs = l0CQS_[static_cast<uint32_t>((chunk) & 1)];
        // T@Vb held bank0's T and the l0C0 accumulator; its completion is only needed now, so QS was issued underneath it.
        WaitFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_MTE1>(0);
        // This wait pairs with the W Fixpipe in RunCubePrepare, not with QS.
        WaitFlag<HardEvent::FIX_MTE1>(0);
        LoadA(l0A0_, l1W_[slot], 64, 128, false);
        // H's first half is still in its own B slot from RunCubeQs; W@S reuses it instead of reloading.
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        IssueMm(l0A0_, l0B2_, l0C0_, 64, 64, 128, false);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixB16Halves(ubVNew_, l0C0_, 64, 64);
        CrossCoreSetFlag<0x4, PIPE_FIX>(kConsP);
        CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kConsP + kAiv1FlagOffset));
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
        FixB16Halves(ubVNew_[kHalfRows * kHalfDim], l0C0_[kChunk * kHalfDim], 64, 64);
        CrossCoreSetFlag<0x4, PIPE_FIX>(kConsP1);
        CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kConsP1 + kAiv1FlagOffset));
        FixB16L1Matrix(l1VNewC2, l0C0_[kChunk * kHalfDim], 64, 64, 64);
        SetFlag<HardEvent::FIX_MTE1>(1);
        SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[0]);

        // Start D-C1 from Right-C1 for [K,V]; [V,K] also needs Right-C2 for its full-row left operand before LoadA.
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsRight);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kConsRight + kAiv1FlagOffset));
        if (td_.stateVFirst != 0) {
            // The [V,K] D left operand is the full 128-row Right; its V rows 64..127 are uploaded by Right-C2, so consume that publication before LoadA.
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsRight1);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kConsRight1 + kAiv1FlagOffset));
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
        FixF32Halves(ubD_, l0C1_, 128, 64);
        SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[3]);
        CrossCoreSetFlag<0x4, PIPE_FIX>(kConsD);
        CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kConsD + kAiv1FlagOffset));

        // APrime sits behind QExp in bank1, so this load never invalidates the QS left operand.
        WaitFlag<HardEvent::MTE2_MTE1>(2 + slot);
        LoadA(l0APrime_, l1APrime_[slot], 64, 64, false);
        SetFlag<HardEvent::MTE1_MTE2>(kConsAPrimeReleaseEventIds[slot]);
        if (td_.stateVFirst == 0) {
            // Ordinary [K,V] D-C2 reads Right-C2 as its B operand.
            CrossCoreWaitFlag<0x4, PIPE_MTE1>(kConsRight1);
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(kConsRight1 + kAiv1FlagOffset));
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
        FixF32Halves(ubD_[kHalfDim * kHalfDim], l0C1_[kStateElems / 2], 128, 64);
        SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[4]);
        CrossCoreSetFlag<0x4, PIPE_FIX>(kConsD1);
        CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kConsD1 + kAiv1FlagOffset));

        WaitFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        IssueMm(l0APrime_, l0B3_, qs, 64, 128, 64, false);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixB16ScaledHalves(ubO_, qs, 64, 128, td_.scale);
        SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[2 + 3 * static_cast<int32_t>((chunk) & 1)]);
        CrossCoreSetFlag<0x4, PIPE_FIX>(kConsOL);
        CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(kConsOL + kAiv1FlagOffset));
    }

    FusedTilingData td_{};
    ChainLoc loc_{};
    uint32_t sub_{0};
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
    GlobalTensor<bfloat16_t> gmG16_, gmBeta16_;
    LocalTensor<float> columns_;
    GlobalTensor<float> gmG_, gmBeta_, gmInitF_, gmFinalF_, gmALog_, gmDtBias_;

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

// Producer implementation and AIC/AIV scheduling.
template <bool Direct = false>
class ProducerRole {
public:
    __aicore__ inline void Init(GM_ADDR k, GM_ADDR q, GM_ADDR rawG, GM_ADDR beta,
                                GM_ADDR a, GM_ADDR workspace, GM_ADDR aLog, GM_ADDR dtBias,
                                GM_ADDR qHat, GM_ADDR kHat, GM_ADDR qRstd, GM_ADDR kRstd,
                                GM_ADDR gCumsum, GM_ADDR betaEff, const FusedTilingData &td)
    {
        td_ = td;
        sub_ = GetSubBlockIdx();
        gmA_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(a));
        gmK_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k));
        gmQ_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q));
        gmG16_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rawG));
        gmBeta16_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(beta));
        gmG_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rawG));
        gmBeta_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(beta));
        gmT_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            GetUserWorkspace(workspace) + td.normalizedQKOffset / 2));
        gmAPrime_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            GetUserWorkspace(workspace) + td.workspaceOffset));
        gmNormQ_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            GetUserWorkspace(workspace) + td.normalizedQKOffset));
        gmNormK_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            GetUserWorkspace(workspace) + td.normalizedQKOffset +
            (td.launchGroups / 2U) * kRingChunks * kChunkElems * sizeof(bfloat16_t)));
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

    __aicore__ inline void RunAiv(GM_ADDR cuSeqlens, uint32_t chain, bool idle)
    {
        InitBuffersCommon();
        InitBuffersAiv();
        GenerateScanIndices(ubShift_);
        InitInverseEye<Direct>(ubEye_);

        // A trailing pass can leave this pair without a chain.
        loc_ = idle ? ChainLoc{} : ResolveChain(td_, cuSeqlens, chain);

        const int64_t first = static_cast<int64_t>(sub_);
        if (first < loc_.chunks) {
            // The first pair is prepared before the loop.
            LoadInputs(first);
            PrepareLoadedInputs(first);
            if (first + 2 < loc_.chunks) {
                LoadInputs(first + 2);
            }
            for (int64_t chunk = first; chunk < loc_.chunks; chunk += 2) {
                if (chunk + 2 < loc_.chunks) {
                    PrepareLoadedInputs(chunk + 2);
                }
                if (chunk + 4 < loc_.chunks) {
                    // Independent MTE2 work for the next round's preprocess.
                    LoadInputs(chunk + 4);
                }
                CrossCoreWaitFlag<0x4, PIPE_V>(kProdKkt);
                const ChunkWindow window{loc_.tokenBegin + chunk * kChunk, chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
                const int64_t pair = chunk >> 1;
                const uint32_t slot = static_cast<uint32_t>(pair & 1);
                const uint32_t gateSlot = static_cast<uint32_t>(pair % 3);
                // Wait only for this chunk's preprocess L1 uploads before reusing its normalized K/Q UB as L/X.
                WaitFlag<HardEvent::MTE3_V>(kProdInputMte3EventBase + slot);
                Inverse64VF<Direct>(ubKkt_, ubL_[slot], ubX_[slot], ubRatio_[slot], ubBeta_[gateSlot], ubEye_);
                if (pair >= 2) {
                    // T/APrime have owned this slot since pair-2, whose stores were issued a full round pair ago.
                    WaitFlag<HardEvent::MTE3_V>(kProdOutputMte3EventBase + slot);
                }
                Cast(ubABf_[slot], ubX_[slot], RoundMode::CAST_RINT, kMatrixElems);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);

                // Publish only valid T rows on a partial chunk.
                DataCopyExtParams params{};
                params.blockCount = static_cast<uint16_t>(window.rows);
                params.blockLen = kChunk * sizeof(bfloat16_t);
                const int64_t token = (loc_.batch * td_.valueHeads + loc_.hv) * td_.tokens + window.tokenStart;
                const int64_t tileOffset = (loc_.matrixBase + (chunk & (kRingChunks - 1))) * kMatrixElems;
                DataCopyPad(gmT_[tileOffset], ubABf_[slot], params);
                if (td_.outputA != 0) {
                    DataCopyPad(gmA_[token * kChunk], ubABf_[slot], params);
                }
                // Mode-2 pairs both lanes' T stores into one flag for the AIC.
                CrossCoreSetFlag<0x2, PIPE_MTE3>(kProdTPairDoneFlag);

                // APrime can reuse the output slot once both stores from pair-2 retire.
                CrossCoreWaitFlag<0x4, PIPE_V>(kProdQK);
                APrimeNzVF(ubQk_, ubAPrime_[slot], ubRatio_[slot]);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                const int64_t offset = (loc_.matrixBase + (chunk & (kRingChunks - 1))) * kMatrixElems;
                DataCopy(gmAPrime_[offset], ubAPrime_[slot], kMatrixElems);
                // This MTE3 event covers both T and APrime in the slot.
                SetFlag<HardEvent::MTE3_V>(kProdOutputMte3EventBase + slot);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(kProdAPairDoneFlag);
            }
            const int64_t last = first + ((loc_.chunks - 1 - first) >> 1) * 2;
            if (last - 2 >= first) {
                const uint32_t previousSlot = static_cast<uint32_t>(((last - 2) >> 1) & 1);
                WaitFlag<HardEvent::MTE3_V>(kProdOutputMte3EventBase + previousSlot);
            }
            const uint32_t lastSlot = static_cast<uint32_t>((last >> 1) & 1);
            if (Direct && (td_.writeGCumsum || td_.writeBetaEff)) {
                if (last - 2 >= first) {
                    WaitFlag<HardEvent::MTE3_V>(4 + (1 - lastSlot));
                }
                WaitFlag<HardEvent::MTE3_V>(4 + lastSlot);
            }
            // At most the last two output events remain unconsumed.
            WaitFlag<HardEvent::MTE3_V>(kProdOutputMte3EventBase + lastSlot);
        }
        // An odd chunk count leaves the last pair without an odd lane; the idle sub still joins that pair's mode-2 rounds so the AIC wait completes.
        if (sub_ == 1 && (loc_.chunks & 1) != 0) {
            CrossCoreSetFlag<0x2, PIPE_MTE3>(kProdTPairDoneFlag);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(kProdAPairDoneFlag);
        }
        CompleteNormalizedQK(first);
        // Do not leak a pending public-export release into the next pass.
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

    __aicore__ inline void RunAic(GM_ADDR cuSeqlens, uint32_t chain, bool idle)
    {
        InitBuffersCommon();
        InitBuffersAic();

        // A trailing pass can leave this pair without a chain.
        loc_ = idle ? ChainLoc{} : ResolveChain(td_, cuSeqlens, chain);

        const int64_t iterations = td_.maxChunks;
        const int64_t pairs = (iterations + 1) / 2;
        const int64_t localPairs = (loc_.chunks + 1) / 2;
        for (int64_t pair = 0; pair < pairs; ++pair) {
            // Pairs 0 and 1 set freely; from pair 2 on, drain the generation published two pairs earlier before its flag is set again.
            if (pair >= 2) {
                CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[pair & 1]);
                CrossCoreWaitFlag<0x0, PIPE_FIX>(kChunk64APrimeBarrierFlagIds[pair & 1]);
            }
            for (uint32_t lane = 0; lane < 2; ++lane) {
                const int64_t chunk = 2 * pair + lane;
                if (chunk < loc_.chunks) {
                    const uint32_t l1Slot =
                        static_cast<uint32_t>((chunk >> 1) % 3) * 2 +
                        static_cast<uint32_t>(chunk & 1);
                    RunProduct(chunk, l1K_[l1Slot], l1K_[l1Slot], l0B0_, l0C0_,
                               ubKkt_, kProdK, kProdKkt);
                }
            }
            for (uint32_t lane = 0; lane < 2; ++lane) {
                const int64_t chunk = 2 * pair + lane;
                if (chunk < loc_.chunks) {
                    const uint32_t l1Slot =
                        static_cast<uint32_t>((chunk >> 1) % 3) * 2 +
                        static_cast<uint32_t>(chunk & 1);
                    RunProduct(chunk, l1QHat_[l1Slot], l1K_[l1Slot], l0B1_, l0C1_,
                               ubQk_, kProdQ, kProdQK);
                }
            }
            if (pair < localPairs) {
                // One mode-2 wait covers both lanes' T stores of this pair and rides the AIC's otherwise idle MTE2 queue.
                CrossCoreWaitFlag<0x2, PIPE_MTE2>(kProdTPairDoneFlag);
            }
            // Short and empty chains still join every global generation.
            CrossCoreSetFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[pair & 1]);
            if (pair < localPairs) {
                // The FIX wait keeps the next pair's FixF32 behind both AIVs' KKT/QK consumption; it must not move off FIX.
                CrossCoreWaitFlag<0x2, PIPE_FIX>(kProdAPairDoneFlag);
            }
            CrossCoreSetFlag<0x0, PIPE_FIX>(kChunk64APrimeBarrierFlagIds[pair & 1]);
        }
        if (pairs >= 2) {
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[(pairs - 2) & 1]);
            CrossCoreWaitFlag<0x0, PIPE_FIX>(kChunk64APrimeBarrierFlagIds[(pairs - 2) & 1]);
        }
        if (pairs >= 1) {
            CrossCoreWaitFlag<0x0, PIPE_MTE2>(kChunk64BarrierFlagIds[(pairs - 1) & 1]);
            CrossCoreWaitFlag<0x0, PIPE_FIX>(kChunk64APrimeBarrierFlagIds[(pairs - 1) & 1]);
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
                kPL1QHat + slot * kPL1QSlotBytes);
        }
    }

    __aicore__ inline void InitBuffersAiv()
    {
        OnChipBuffer buf;

        for (uint32_t slot = 0; slot < 2; ++slot) {
            const uint32_t inputOffset = slot * kPUbInputSlotBytes;
            ubK_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(
                kPUbK + inputOffset);
            ubQ_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(
                kPUbQ + inputOffset);
            ubKHat_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(
                kPUbKHat + inputOffset);
            ubQHat_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, bfloat16_t>(
                kPUbQHat + inputOffset);
            ubRatio_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, float>(
                kPUbRatio + slot * kPUbRatioSlotBytes);

            // Inverse and QKMask use the opposite slot from preprocess.
            ubL_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, float>(
                kPUbKHat + inputOffset);
            ubX_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, float>(
                kPUbQHat + inputOffset);
            // T and APrime have a private pair-parity region; both stores retire before the slot is reused.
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
        columns_ = buf.GetBuffer<BufferType::ASCEND_UB, float>(kPUbEye + 4 * kKiB);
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

    __aicore__ inline void CompleteNormalizedQK(int64_t first)
    {
        const int64_t globalPairs = (td_.maxChunks + 1) / 2;
        int64_t nextPair = 0;
        if (first < loc_.chunks) {
            const int64_t last = first + ((loc_.chunks - 1 - first) >> 1) * 2;
            nextPair = (last >> 1) + 1;
        }
        for (int64_t pair = nextPair; pair < globalPairs; ++pair) {
            if (pair >= 2) {
                CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedKFlagIds[pair & 1]);
            }
            CrossCoreSetFlag<0x0, PIPE_MTE3>(kChunk64NormalizedKFlagIds[pair & 1]);
            if (pair >= 2) {
                CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedQFlagIds[pair & 1]);
            }
            CrossCoreSetFlag<0x0, PIPE_MTE3>(kChunk64NormalizedQFlagIds[pair & 1]);
        }
        // Only the final two local K/Q generations can remain unconsumed here.
        if (globalPairs >= 2) {
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedKFlagIds[(globalPairs - 2) & 1]);
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedQFlagIds[(globalPairs - 2) & 1]);
        }
        if (globalPairs >= 1) {
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedKFlagIds[(globalPairs - 1) & 1]);
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedQFlagIds[(globalPairs - 1) & 1]);
        }
    }

    __aicore__ inline void PrepareLoadedInputs(int64_t chunk)
    {
        const int64_t pair = chunk >> 1;
        const uint32_t slot = static_cast<uint32_t>(pair & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(pair % 3);
        const uint32_t l1Slot = gateSlot * 2 + (chunk & 1);
        const int32_t eventBase = static_cast<int32_t>(slot * 3);
        const int64_t offset = (loc_.normBase + (chunk & (kRingChunks - 1))) * kChunkElems;
        // GVA shares one NZ record per key head. Only its first value head writes GM.
        // Every producer still uploads its own L1 tiles and joins the global flags.
        const bool writeNorm = loc_.matrixBase == loc_.normBase;

        // Publish K before computing the gate ratio so the AIC can start KKT.
        WaitFlag<HardEvent::MTE2_V>(eventBase);
        NormalizeRowsNzVF(ubK_[slot], ubKHat_[slot], ubKRstd_[gateSlot], td_.useQkL2norm != 0);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyNzToL1(l1K_[l1Slot], ubKHat_[slot], kChunk, kDim, kChunk, 0);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kProdK);
        if (writeNorm) {
            DataCopy(gmNormK_[offset], ubKHat_[slot], kChunkElems);
        }
        if (pair >= 2) {
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedKFlagIds[pair & 1]);
        }
        CrossCoreSetFlag<0x0, PIPE_MTE3>(kChunk64NormalizedKFlagIds[pair & 1]);
        if (td_.writeQHat != 0) {
            ExportKHat(chunk, slot, gateSlot);
        }

        // Gate and beta use three slots, while the ratio follows pair parity.
        const int64_t rows = chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk;
        WaitFlag<HardEvent::MTE2_V>(eventBase + 1);
        if (Direct) {
            const uint32_t valid = chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk;
            PackColumn(ubG_[gateSlot], columns_, valid, td_.gateBf16);
            PackColumn(ubBeta_[gateSlot], columns_[512], valid, td_.betaBf16);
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
        CumsumEnergyVF(ubG_[gateSlot], ubEnergy_[gateSlot],
                       ubEnergyRecip_[gateSlot], ubShift_);
        // Queue Q normalization while the vector reduction publishes the gate range.
        IssueGateRange(ubG_[gateSlot], ubScratch_, static_cast<uint32_t>(rows));

        // Publish Q after K's optional export releases the shared rstd scratch.
        WaitFlag<HardEvent::MTE2_V>(eventBase + 2);
        NormalizeRowsNzVF(ubQ_[slot], ubQHat_[slot], ubKRstd_[gateSlot], td_.useQkL2norm != 0);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        CopyNzToL1(l1QHat_[l1Slot], ubQHat_[slot], kChunk, kDim, kChunk, 0);
        CrossCoreSetFlag<0x4, PIPE_MTE3>(kProdQ);
        if (writeNorm) {
            DataCopy(gmNormQ_[offset], ubQHat_[slot], kChunkElems);
        }
        // Consumer readiness only depends on the internal NZ record; do not delay it behind the optional public ND export.
        if (pair >= 2) {
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(kChunk64NormalizedQFlagIds[pair & 1]);
        }
        CrossCoreSetFlag<0x0, PIPE_MTE3>(kChunk64NormalizedQFlagIds[pair & 1]);
        const bool useEnergyRatio = FinishGateRange(ubScratch_);
        GateRatioVF(ubRatio_[slot], ubG_[gateSlot], ubEnergy_[gateSlot],
                    ubEnergyRecip_[gateSlot], useEnergyRatio);
        if (td_.writeQHat != 0) {
            ExportQHat(chunk, slot, gateSlot);
        }
        // Producer AIV0/AIV1 own different chunks, so each exports its own gate rows after the normalized-Q/K publication.
        if (td_.writeGCumsum != 0 || td_.writeBetaEff != 0) {
            ExportGateOutputs(chunk, gateSlot);
        }
        // Publish this slot's K/Q L1 reads without draining them here.
        SetFlag<HardEvent::MTE3_V>(kProdInputMte3EventBase + slot);
    }

    __attribute__((noinline)) __aicore__ void ExportGateOutputs(int64_t chunk, uint32_t gateSlot)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk, chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t rows = static_cast<uint32_t>(window.rows);
        const int64_t offset = (loc_.batch * td_.valueHeads + loc_.hv) * td_.tokens + window.tokenStart;
        if (Direct) {
            auto buf = columns_[1024 + ((chunk >> 1) & 1) * 1024];
            if (chunk >= 4) {
                WaitFlag<HardEvent::MTE3_V>(4 + ((chunk >> 1) & 1));
            }
            if (td_.writeGCumsum) {
                UnpackColumn(buf, ubG_[gateSlot]);
            }
            if (td_.writeBetaEff) {
                UnpackColumn(buf[512], ubBeta_[gateSlot]);
            }
            SetFlag<HardEvent::V_MTE3>(3);
            WaitFlag<HardEvent::V_MTE3>(3);
            const int64_t pos = (loc_.batch * td_.tokens + window.tokenStart) * td_.valueHeads + loc_.hv;
            DataCopyExtParams cp{};
            cp.blockCount = rows;
            cp.blockLen = sizeof(float);
            cp.dstStride = (td_.valueHeads - 1) * sizeof(float);
            if (td_.writeGCumsum) {
                DataCopyPad(gmGCumsum_[pos], buf, cp);
            }
            if (td_.writeBetaEff) {
                DataCopyPad(gmBetaEff_[pos], buf[512], cp);
            }
            SetFlag<HardEvent::MTE3_V>(4 + ((chunk >> 1) & 1));
            return;
        }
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

    __aicore__ inline void LoadInputs(int64_t chunk)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk, chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const int64_t pair = chunk >> 1;
        const uint32_t slot = static_cast<uint32_t>(pair & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(pair % 3);
        // Wait only when this parity slot is actually reused.
        if (exportReleaseArmed_[slot]) {
            WaitFlag<HardEvent::MTE3_MTE2>(kProdExportReleaseEventIds[slot]);
            exportReleaseArmed_[slot] = false;
        }
        if (gateExportReleaseArmed_[gateSlot]) {
            WaitFlag<HardEvent::MTE3_MTE2>(kProdGateExportReleaseEventIds[gateSlot]);
            gateExportReleaseArmed_[gateSlot] = false;
        }
        const uint32_t rows = static_cast<uint32_t>(window.rows);
        if (rows < kChunk) {
            Duplicate(ubK_[slot], static_cast<bfloat16_t>(0), kChunkElems);
            Duplicate(ubQ_[slot], static_cast<bfloat16_t>(0), kChunkElems);
            Duplicate(ubG_[gateSlot], 0.0f, kChunk);
            Duplicate(ubBeta_[gateSlot], 0.0f, kChunk);
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
        }

        // Publish K, gate/beta and Q in the order consumed by PrepareLoadedInputs.
        const int32_t eventBase = static_cast<int32_t>(slot * 3);
        const uint32_t elems = rows * kDim;
        const int64_t gateOffset = (loc_.batch * td_.valueHeads + loc_.hv) * td_.tokens + window.tokenStart;
        const int64_t qkOffset = ((loc_.batch * td_.keyHeads + loc_.kh) * td_.tokens + window.tokenStart) * kDim;
        if (Direct && td_.sequenceMajor) {
            ReadRows(ubK_[slot], gmK_, ((loc_.batch * td_.tokens + window.tokenStart) *
                     td_.keyHeads + loc_.kh) * kDim, rows, td_.keyHeads);
        } else {
            CopyGmToUb(ubK_[slot], gmK_, qkOffset, elems);
        }
        SetFlag<HardEvent::MTE2_V>(eventBase);
        if (Direct) {
            const int64_t pos = (loc_.batch * td_.tokens + window.tokenStart) * td_.valueHeads + loc_.hv;
            SetFlag<HardEvent::V_MTE2>(7);
            WaitFlag<HardEvent::V_MTE2>(7);
            if (td_.gateBf16) {
                ReadColumn(columns_, gmG16_, pos, window.rows, td_.valueHeads);
            } else {
                ReadColumn(columns_, gmG_, pos, window.rows, td_.valueHeads);
            }
            if (td_.betaBf16) {
                ReadColumn(columns_[512], gmBeta16_, pos, window.rows, td_.valueHeads);
            } else {
                ReadColumn(columns_[512], gmBeta_, pos, window.rows, td_.valueHeads);
            }
        } else {
            CopyGmToUb(ubG_[gateSlot], gmG_, gateOffset, rows);
            CopyGmToUb(ubBeta_[gateSlot], gmBeta_, gateOffset, rows);
        }
        SetFlag<HardEvent::MTE2_V>(eventBase + 1);
        if (Direct && td_.sequenceMajor) {
            ReadRows(ubQ_[slot], gmQ_, ((loc_.batch * td_.tokens + window.tokenStart) *
                     td_.keyHeads + loc_.kh) * kDim, rows, td_.keyHeads);
        } else {
            CopyGmToUb(ubQ_[slot], gmQ_, qkOffset, elems);
        }
        SetFlag<HardEvent::MTE2_V>(eventBase + 2);
    }

    __attribute__((noinline)) __aicore__ void ExportQHat(
        int64_t chunk, uint32_t slot, uint32_t gateSlot)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk, chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t rows = static_cast<uint32_t>(window.rows);
        Bf16PanelsToNd(ubQ_[slot], ubQHat_[slot]);
        // The earlier V_MTE3 publishes NZ to L1, not this subsequent ND conversion.
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        const int64_t offset = (loc_.batch * td_.keyHeads + loc_.kh) * td_.tokens + window.tokenStart;
        if (Direct && td_.sequenceMajor) {
            DataCopyExtParams cp{};
            cp.blockCount = rows;
            cp.blockLen = kDim * sizeof(bfloat16_t);
            cp.dstStride = (td_.keyHeads - 1) * cp.blockLen;
            const int64_t pos = (loc_.batch * td_.tokens + window.tokenStart) * td_.keyHeads + loc_.kh;
            DataCopyPad(gmQHat_[pos * kDim], ubQ_[slot], cp);
        } else {
            CopyUbToGm(gmQHat_, offset * kDim, ubQ_[slot], rows * static_cast<uint32_t>(kDim));
        }
        CopyUbToGm(gmQRstd_, offset, ubKRstd_[gateSlot], rows);
        // Arm only; LoadInputs waits when it reuses this raw-Q parity slot.
        if (exportReleaseArmed_[slot]) {
            WaitFlag<HardEvent::MTE3_MTE2>(kProdExportReleaseEventIds[slot]);
        }
        SetFlag<HardEvent::MTE3_MTE2>(kProdExportReleaseEventIds[slot]);
        exportReleaseArmed_[slot] = true;
    }

    __attribute__((noinline)) __aicore__ void ExportKHat(
        int64_t chunk, uint32_t slot, uint32_t gateSlot)
    {
        const ChunkWindow window{loc_.tokenBegin + chunk * kChunk, chunk + 1 == loc_.chunks ? loc_.tailRows : kChunk};
        const uint32_t rows = static_cast<uint32_t>(window.rows);
        Bf16PanelsToNd(ubK_[slot], ubKHat_[slot]);
        // The ND conversion reuses the raw-K UB; MTE3 must not read it early.
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        const int64_t offset = (loc_.batch * td_.keyHeads + loc_.kh) * td_.tokens + window.tokenStart;
        if (Direct && td_.sequenceMajor) {
            DataCopyExtParams cp{};
            cp.blockCount = rows;
            cp.blockLen = kDim * sizeof(bfloat16_t);
            cp.dstStride = (td_.keyHeads - 1) * cp.blockLen;
            const int64_t pos = (loc_.batch * td_.tokens + window.tokenStart) * td_.keyHeads + loc_.kh;
            DataCopyPad(gmKHat_[pos * kDim], ubK_[slot], cp);
        } else {
            CopyUbToGm(gmKHat_, offset * kDim, ubK_[slot], rows * static_cast<uint32_t>(kDim));
        }
        CopyUbToGm(gmKRstd_, offset, ubKRstd_[gateSlot], rows);
        // Q must not overwrite the rstd scratch before K's MTE3 read retires.
        SetFlag<HardEvent::MTE3_V>(6);
        WaitFlag<HardEvent::MTE3_V>(6);
    }

    __aicore__ inline void RunProduct(int64_t chunk,
                                      LocalTensor<bfloat16_t> l1A,
                                      LocalTensor<bfloat16_t> l1B,
                                      LocalTensor<bfloat16_t> l0B,
                                      LocalTensor<float> l0C,
                                      LocalTensor<float> ubOut,
                                      uint16_t readyFlag,
                                      uint16_t doneFlag)
    {
        CrossCoreWaitFlag<0x4, PIPE_MTE1>(static_cast<uint16_t>(readyFlag + (((chunk & 1) != 0) ? kAiv1FlagOffset : 0)));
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
        FixF32(ubOut, l0C, 64, 64, (chunk & 1) != 0);
        SetFlag<HardEvent::FIX_M>(0);
        CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(doneFlag + (((chunk & 1) != 0) ? kAiv1FlagOffset : 0)));
    }

    FusedTilingData td_{};
    ChainLoc loc_{};
    uint32_t sub_{0};
    bool exportReleaseArmed_[2]{false, false};
    bool gateExportReleaseArmed_[3]{false, false, false};

    GlobalTensor<bfloat16_t> gmK_, gmQ_, gmA_, gmT_, gmAPrime_, gmNormQ_, gmNormK_;
    GlobalTensor<bfloat16_t> gmQHat_, gmKHat_;
    GlobalTensor<bfloat16_t> gmG16_, gmBeta16_;
    LocalTensor<float> columns_;
    GlobalTensor<float> gmG_, gmBeta_;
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

template <bool Direct>
__aicore__ inline void RunChunk64PipelineAivImpl(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR rawG, GM_ADDR beta,
                                          GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cuSeqlens,
                                          GM_ADDR gCumsum, GM_ADDR a, GM_ADDR qHat, GM_ADDR kHat,
                                          GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaEff,
                                          GM_ADDR h, GM_ADDR o, GM_ADDR initialState,
                                          GM_ADDR finalState, GM_ADDR workspace,
                                          const FusedTilingData &td)
{
    uint32_t group = GetBlockIdx();
    const uint32_t subNum = GetSubBlockNum();
    if (subNum != 0) {
        group /= subNum;
    }
    const uint32_t slot = group >> 1;
    const uint32_t pairs = td.launchGroups > 1U ? (td.launchGroups >> 1) : 1U;
    for (uint32_t base = 0; base < td.chainCount; base += pairs) {
        const uint32_t chain = base + slot;
        const bool idle = chain >= td.chainCount;
        if ((group & 1U) == 0U) {
            ProducerRole<Direct> role;
            role.Init(k, q, rawG, beta, a, workspace, aLog, dtBias,
                      qHat, kHat, qRstd, kRstd, gCumsum, betaEff, td);
            role.RunAiv(cuSeqlens, chain, idle);
        } else if (td.writeH != 0) {
            ConsumerRole<true, Direct> role;
            role.Init(v, a, rawG, beta, o, h, aLog, dtBias,
                      initialState, finalState, workspace, td);
            role.RunAiv(cuSeqlens, chain, idle);
        } else {
            ConsumerRole<false, Direct> role;
            role.Init(v, a, rawG, beta, o, h, aLog, dtBias,
                      initialState, finalState, workspace, td);
            role.RunAiv(cuSeqlens, chain, idle);
        }
        // Drain consumer loads and the D acknowledgements before reassigning slots.
        if (base + pairs < td.chainCount) {
            PipeBarrier<PIPE_ALL>();
            CrossCoreSetFlag<0x0, PIPE_MTE2>(13);
            CrossCoreWaitFlag<0x0, PIPE_MTE3>(13);
        }
        // Balance the local Vector generation before reusing this pair.
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
    }
}

static __attribute__((noinline)) __aicore__ void RunDirectGateAiv(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR rawG, GM_ADDR beta,
                                          GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cuSeqlens,
                                          GM_ADDR gCumsum, GM_ADDR a, GM_ADDR qHat, GM_ADDR kHat,
                                          GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaEff,
                                          GM_ADDR h, GM_ADDR o, GM_ADDR initialState,
                                          GM_ADDR finalState, GM_ADDR workspace,
                                          const FusedTilingData &td)
{
    RunChunk64PipelineAivImpl<true>(q, k, v, rawG, beta, aLog, dtBias, cuSeqlens, gCumsum, a, qHat, kHat,
            qRstd, kRstd, betaEff, h, o, initialState, finalState, workspace, td);
}

__aicore__ inline void RunChunk64PipelineAiv(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR rawG, GM_ADDR beta,
                                          GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cuSeqlens,
                                          GM_ADDR gCumsum, GM_ADDR a, GM_ADDR qHat, GM_ADDR kHat,
                                          GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaEff,
                                          GM_ADDR h, GM_ADDR o, GM_ADDR initialState,
                                          GM_ADDR finalState, GM_ADDR workspace,
                                          const FusedTilingData &td)
{
    // Select the gate layout once, before entering the chain and chunk loops.
    if (td.gateBth != 0) {
        RunDirectGateAiv(q, k, v, rawG, beta, aLog, dtBias, cuSeqlens, gCumsum, a, qHat, kHat,
            qRstd, kRstd, betaEff, h, o, initialState, finalState, workspace, td);
    } else {
        RunChunk64PipelineAivImpl<false>(q, k, v, rawG, beta, aLog, dtBias, cuSeqlens, gCumsum, a, qHat, kHat,
            qRstd, kRstd, betaEff, h, o, initialState, finalState, workspace, td);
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
    const uint32_t group = GetBlockIdx();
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
            ProducerRole<> role;
            role.Init(k, q, rawG, beta, a, workspace, aLog, dtBias,
                      qHat, kHat, qRstd, kRstd, gCumsum, betaEff, td);
            role.RunAic(cuSeqlens, chain, idle);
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
        WaitFlag<HardEvent::M_MTE1>(0);
        for (int32_t region = 0; region < kL0CReleaseEventCount; ++region) {
            WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[region]);
        }
    }
}

} // namespace ChunkGatedDeltaRuleFwdChunk64

#endif // CHUNK_GATED_DELTA_RULE_FWD_CHUNK_64_PIPELINE_H
