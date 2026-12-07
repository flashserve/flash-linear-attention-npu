/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#ifndef GDN_CHUNK64_SPARSE_PRODUCER_H
#define GDN_CHUNK64_SPARSE_PRODUCER_H

#include "sparse_common.h"
#include "sparse_cube.h"
#include "sparse_memory.h"
#include "sparse_sync.h"
#include "sparse_vector.h"

namespace GdnChunk64Sparse {

constexpr uint16_t kProdKkt = 1;
constexpr uint16_t kProdK = 8;
constexpr uint16_t kProdQ = 9;
constexpr uint16_t kProdQK = 10;
constexpr int32_t kProdInputMte3EventBase = 0;
constexpr int32_t kProdOutputMte3EventBase = 2;
// One MTE3->MTE2 release per raw-input parity slot. The Q export is last in
// each pair's K/Q sequence, so its release covers both public ND exports.
constexpr int32_t kProdExportReleaseEventIds[2] = {0, 1};
// Gate exports use independent modulo-3 releases on MTE3->MTE2.
constexpr int32_t kProdGateExportReleaseEventIds[3] = {2, 3, 4};
// The exp2 public-cumsum conversion reuses one Vector-written staging buffer.
// Its MTE3 read must retire before the next conversion on the same AIV.
constexpr int32_t kProdCumsumExportMte3Event = 4;

// Each pair lane owns a private L1 K/Q slot: the odd AIV's upload must never
// overwrite the even chunk still feeding KKT/QK. A slot is reused three pairs
// later; the AivWait(kProdKkt/kProdQK) of that generation already blocked this
// AIV until the Cube retired its L1 reads, so the upload needs no extra gate.
__aicore__ inline uint32_t ProducerL1Slot(int64_t chunk)
{
    return static_cast<uint32_t>((chunk >> 1) % 3) * 2 + static_cast<uint32_t>(chunk & 1);
}

class ProducerRole {
public:
    __aicore__ inline void Init(const PhaseArgs &args, const FusedTilingData &td)
    {
        td_ = td;
        sub_ = GetSubBlockIdx();
        gmK_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(args.k));
        gmQ_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(args.q));
        gmG_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args.rawG));
        gmBeta_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args.beta));
        gmT_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(args.a));
        gmAPrime_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            GetUserWorkspace(args.workspace) + td.workspaceOffset));
        gmNormQ_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            GetUserWorkspace(args.workspace) + td.normalizedQKOffset));
        gmNormK_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            GetUserWorkspace(args.workspace) + td.normalizedQKOffset +
            td.totalChunks * td.keyHeads * kChunkElems * sizeof(bfloat16_t)));
        if (td.hasALog != 0) {
            gmALog_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args.aLog));
        }
        if (td.hasDtBias != 0) {
            gmDtBias_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args.dtBias));
        }
        if (td.writeQHat != 0) {
            gmQHat_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(args.qHat));
            gmKHat_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(args.kHat));
            gmQRstd_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args.qRstd));
            gmKRstd_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args.kRstd));
        }
        if (td.writeGCumsum != 0) {
            gmGCumsum_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args.gCumsum));
        }
        if (td.writeBetaEff != 0) {
            gmBetaEff_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(args.betaEff));
        }
        InitBuffers();
        if ASCEND_IS_AIV {
            GenerateScanIndices(ubShift_);
            InitIdentity64();
        }
    }

    __aicore__ inline void BeginChain(const PhaseArgs &args, uint32_t chain, bool idle = false)
    {
        // A trailing pass can leave this pair without a chain. Keep a zero-chunk
        // location so the role still publishes and joins every global generation.
        loc_ = idle ? ChainLoc{} : ResolveChain(td_, args.cuSeqlens, chain);
    }

    __aicore__ inline int64_t ChunkCount() const
    {
        return loc_.chunks;
    }

    __aicore__ inline void Run()
    {
        if ASCEND_IS_AIV {
            const int64_t first = static_cast<int64_t>(sub_);
            if (first < loc_.chunks) {
                // The first pair is prepared before the loop. Its successor is
                // already loaded so round i can preprocess i+1 immediately.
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
                    AivWait(kProdKkt);
                    BuildInverse(chunk);
                    BuildAPrime(chunk);
                }
                const int64_t last = first + ((loc_.chunks - 1 - first) >> 1) * 2;
                if (last - 2 >= first) {
                    const uint32_t previousSlot = static_cast<uint32_t>(((last - 2) >> 1) & 1);
                    WaitFlag<HardEvent::MTE3_V>(kProdOutputMte3EventBase + previousSlot);
                }
                const uint32_t lastSlot = static_cast<uint32_t>((last >> 1) & 1);
                // At most the last two output events remain unconsumed. Earlier
                // events were consumed by their same-slot inverse.
                WaitFlag<HardEvent::MTE3_V>(kProdOutputMte3EventBase + lastSlot);
            }
            // An odd chunk count leaves the last pair without an odd lane; the
            // idle sub still joins that pair's mode-2 rounds so the AIC wait
            // completes.
            if (sub_ == 1 && (loc_.chunks & 1) != 0) {
                CrossCoreSetFlag<0x2, PIPE_MTE3>(kProdTPairDoneFlag);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(kProdAPairDoneFlag);
            }
            CompleteNormalizedQK(first);
            // Do not leak a pending public-export release into the next pass.
            DrainExportReleases();
        }
        if ASCEND_IS_AIC {
            const int64_t iterations = td_.maxChunks;
            const int64_t pairs = (iterations + 1) / 2;
            const int64_t localPairs = (loc_.chunks + 1) / 2;
            for (int64_t pair = 0; pair < pairs; ++pair) {
                // Pairs 0 and 1 set freely; from pair 2 on, drain the
                // generation published two pairs earlier before its flag is
                // set again.
                if (pair >= 2) {
                    WaitIterationAic<PIPE_MTE2>(pair);
                    WaitAPrimeAic<PIPE_FIX>(pair);
                }
                for (uint32_t lane = 0; lane < 2; ++lane) {
                    const int64_t chunk = 2 * pair + lane;
                    if (chunk < loc_.chunks) {
                        RunKkt(chunk);
                    }
                }
                for (uint32_t lane = 0; lane < 2; ++lane) {
                    const int64_t chunk = 2 * pair + lane;
                    if (chunk < loc_.chunks) {
                        RunQK(chunk);
                    }
                }
                if (pair < localPairs) {
                    // One mode-2 wait covers both lanes' T stores of this pair
                    // and rides the AIC's otherwise idle MTE2 queue.
                    CrossCoreWaitFlag<0x2, PIPE_MTE2>(kProdTPairDoneFlag);
                }
                // Short and empty chains still join every global generation.
                SetIterationAic<PIPE_MTE2>(pair);
                if (pair < localPairs) {
                    // Backpressure also releases the single KKT/QK UB slots.
                    // The FIX wait keeps the next pair's FixF32 behind both
                    // AIVs' KKT/QK consumption; it must not move off FIX.
                    CrossCoreWaitFlag<0x2, PIPE_FIX>(kProdAPairDoneFlag);
                }
                SetAPrimeAic(pair);
            }
            if (pairs >= 2) {
                WaitIterationAic<PIPE_MTE2>(pairs - 2);
                WaitAPrimeAic<PIPE_FIX>(pairs - 2);
            }
            if (pairs >= 1) {
                WaitIterationAic<PIPE_MTE2>(pairs - 1);
                WaitAPrimeAic<PIPE_FIX>(pairs - 1);
            }
        }
    }

private:
    __aicore__ inline void InitBuffers()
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

        if ASCEND_IS_AIV {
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
                // Normalized K/Q die once their L1 and GM copies are issued,
                // so L and X reuse those slots inside the same generation.
                ubL_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, float>(
                    kPUbKHat + inputOffset);
                ubX_[slot] = buf.GetBuffer<BufferType::ASCEND_UB, float>(
                    kPUbQHat + inputOffset);
                // T and APrime have a private pair-parity region; its
                // out-generation drain is waited in BuildInverse.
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

        if ASCEND_IS_AIC {
            l0A0_ = buf.GetBuffer<BufferType::ASCEND_L0A, bfloat16_t>(kL0Bank0);
            l0B0_ = buf.GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(kL0Bank0);
            l0B1_ = buf.GetBuffer<BufferType::ASCEND_L0B, bfloat16_t>(kL0Bank1);
            l0C0_ = buf.GetBuffer<BufferType::ASCEND_L0C, float>(kL0C0);
            l0C1_ = buf.GetBuffer<BufferType::ASCEND_L0C, float>(kL0C1);
        }
    }

    __aicore__ inline void InitIdentity64()
    {
        Duplicate(ubEye_, 0.0f, kMatrixElems);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        for (uint32_t row = 0; row < kChunk; ++row) {
            ubEye_.SetValue(row * (kChunk + 1), 1.0f);
        }
    }

    __aicore__ inline int64_t NormalizedQKChunkOffset(int64_t chunk) const
    {
        const int64_t tile = TileIndex(loc_, chunk, td_.chunksPerBatch, td_.varlen != 0);
        return (tile * td_.keyHeads + loc_.kh) * kChunkElems;
    }

    __aicore__ inline void PublishNormalizedKPair(int64_t pair)
    {
        if (pair >= 2) {
            WaitMode0Flag<PIPE_MTE3>(IterationNormalizedKFlag(pair - 2));
        }
        SetMode0Flag<PIPE_MTE3>(IterationNormalizedKFlag(pair));
    }

    __aicore__ inline void PublishNormalizedQPair(int64_t pair)
    {
        if (pair >= 2) {
            WaitMode0Flag<PIPE_MTE3>(IterationNormalizedQFlag(pair - 2));
        }
        SetMode0Flag<PIPE_MTE3>(IterationNormalizedQFlag(pair));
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
            PublishNormalizedKPair(pair);
            PublishNormalizedQPair(pair);
        }
        // Only the final two local K/Q generations can remain unconsumed here.
        if (globalPairs >= 2) {
            WaitMode0Flag<PIPE_MTE3>(IterationNormalizedKFlag(globalPairs - 2));
            WaitMode0Flag<PIPE_MTE3>(IterationNormalizedQFlag(globalPairs - 2));
        }
        if (globalPairs >= 1) {
            WaitMode0Flag<PIPE_MTE3>(IterationNormalizedKFlag(globalPairs - 1));
            WaitMode0Flag<PIPE_MTE3>(IterationNormalizedQFlag(globalPairs - 1));
        }
    }

    __aicore__ inline void PrepareLoadedInputs(int64_t chunk)
    {
        const uint32_t slot = static_cast<uint32_t>((chunk >> 1) & 1);
        // T/APrime own a separate pair-parity region, so nothing here can
        // collide with the previous generation's stores. The out-generation
        // drain lives in BuildInverse, right before the Cast.
        PrepareK(chunk);
        PrepareGateBeta(chunk);
        PrepareQInputs(chunk);
        // Producer AIV0/AIV1 own different chunks, so each exports its own
        // gate rows after the normalized-Q/K publication.
        if (td_.writeGCumsum != 0 || td_.writeBetaEff != 0) {
            ExportGateOutputs(chunk, static_cast<uint32_t>((chunk >> 1) % 3));
        }
        // Publish this slot's K/Q L1 reads without draining them here. The
        // matching inverse waits this event before reusing the UB as L/X.
        SetFlag<HardEvent::MTE3_V>(kProdInputMte3EventBase + slot);
    }

    __attribute__((noinline)) __aicore__ void ExportGateOutputs(int64_t chunk, uint32_t gateSlot)
    {
        const ChunkWindow window = WindowOf(loc_, chunk);
        const uint32_t rows = static_cast<uint32_t>(window.rows);
        const int64_t offset = OffsetBht(loc_.batch, loc_.hv, window.tokenStart,
                                         td_.valueHeads, td_.tokens);
        const bool convertCumsum = td_.writeGCumsum != 0 && td_.useExp2 != 0;
        LocalTensor<float> cumsumExport = ubScratch_[kChunk];
        if (convertCumsum) {
            // MTE3_MTE2 only protects the next raw-gate load. This staging
            // buffer is overwritten by Vector, so it needs its own MTE3_V release.
            WaitCumsumExportRelease();
            CumsumToNaturalVF(cumsumExport, ubG_[gateSlot]);
        }
        SetFlag<HardEvent::V_MTE3>(3);
        WaitFlag<HardEvent::V_MTE3>(3);
        if (td_.writeGCumsum != 0) {
            LocalTensor<float> cumsum = ubG_[gateSlot];
            if (td_.useExp2 != 0) {
                cumsum = cumsumExport;
            }
            CopyUbToGm(gmGCumsum_, offset, cumsum, rows);
        }
        if (td_.writeBetaEff != 0) {
            CopyUbToGm(gmBetaEff_, offset, ubBeta_[gateSlot], rows);
        }
        ArmGateExportRelease(gateSlot);
        if (convertCumsum) {
            ArmCumsumExportRelease();
        }
    }

    __aicore__ inline void WaitExportRelease(uint32_t slot)
    {
        if (exportReleaseArmed_[slot]) {
            WaitFlag<HardEvent::MTE3_MTE2>(kProdExportReleaseEventIds[slot]);
            exportReleaseArmed_[slot] = false;
        }
    }

    __aicore__ inline void ArmExportRelease(uint32_t slot)
    {
        // Never issue consecutive sets on one event ID without consuming the
        // preceding generation.
        WaitExportRelease(slot);
        SetFlag<HardEvent::MTE3_MTE2>(kProdExportReleaseEventIds[slot]);
        exportReleaseArmed_[slot] = true;
    }

    __aicore__ inline void WaitGateExportRelease(uint32_t gateSlot)
    {
        if (gateExportReleaseArmed_[gateSlot]) {
            WaitFlag<HardEvent::MTE3_MTE2>(kProdGateExportReleaseEventIds[gateSlot]);
            gateExportReleaseArmed_[gateSlot] = false;
        }
    }

    __aicore__ inline void ArmGateExportRelease(uint32_t gateSlot)
    {
        WaitGateExportRelease(gateSlot);
        SetFlag<HardEvent::MTE3_MTE2>(kProdGateExportReleaseEventIds[gateSlot]);
        gateExportReleaseArmed_[gateSlot] = true;
    }

    __aicore__ inline void WaitCumsumExportRelease()
    {
        if (cumsumExportReleaseArmed_) {
            WaitFlag<HardEvent::MTE3_V>(kProdCumsumExportMte3Event);
            cumsumExportReleaseArmed_ = false;
        }
    }

    __aicore__ inline void ArmCumsumExportRelease()
    {
        WaitCumsumExportRelease();
        SetFlag<HardEvent::MTE3_V>(kProdCumsumExportMte3Event);
        cumsumExportReleaseArmed_ = true;
    }

    __aicore__ inline void DrainExportReleases()
    {
        for (uint32_t slot = 0; slot < 2; ++slot) {
            WaitExportRelease(slot);
        }
        for (uint32_t gateSlot = 0; gateSlot < 3; ++gateSlot) {
            WaitGateExportRelease(gateSlot);
        }
        WaitCumsumExportRelease();
    }

    __aicore__ inline void IssueInputs(int64_t chunk, uint32_t rows)
    {
        const ChunkWindow window = WindowOf(loc_, chunk);
        const int64_t pair = chunk >> 1;
        const uint32_t slot = static_cast<uint32_t>(pair & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(pair % 3);
        const int32_t eventBase = static_cast<int32_t>(slot * 3);
        const uint32_t elems = rows * static_cast<uint32_t>(kDim);
        const int64_t gateOffset = OffsetBht(loc_.batch, loc_.hv, window.tokenStart,
                                             td_.valueHeads, td_.tokens);
        CopyGmToUb(ubK_[slot], gmK_,
                   OffsetBhtd(loc_.batch, loc_.kh, window.tokenStart,
                              td_.keyHeads, td_.tokens), elems);
        SetFlag<HardEvent::MTE2_V>(eventBase);
        CopyGmToUb(ubG_[gateSlot], gmG_, gateOffset, rows);
        CopyGmToUb(ubBeta_[gateSlot], gmBeta_, gateOffset, rows);
        SetFlag<HardEvent::MTE2_V>(eventBase + 1);
        CopyGmToUb(ubQ_[slot], gmQ_,
                   OffsetBhtd(loc_.batch, loc_.kh, window.tokenStart,
                              td_.keyHeads, td_.tokens), elems);
        SetFlag<HardEvent::MTE2_V>(eventBase + 2);
    }

    __aicore__ inline void LoadInputs(int64_t chunk)
    {
        const ChunkWindow window = WindowOf(loc_, chunk);
        const int64_t pair = chunk >> 1;
        const uint32_t slot = static_cast<uint32_t>(pair & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(pair % 3);
        // Wait only when this parity slot is actually reused. The wait precedes
        // both the tail's Vector clear and the full chunk's MTE2 reload.
        WaitExportRelease(slot);
        WaitGateExportRelease(gateSlot);
        const uint32_t rows = static_cast<uint32_t>(window.rows);
        if (rows < kChunk) {
            Duplicate(ubK_[slot], static_cast<bfloat16_t>(0), kChunkElems);
            Duplicate(ubQ_[slot], static_cast<bfloat16_t>(0), kChunkElems);
            Duplicate(ubG_[gateSlot], 0.0f, kChunk);
            Duplicate(ubBeta_[gateSlot], 0.0f, kChunk);
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
        }
        IssueInputs(chunk, rows);
    }

    __aicore__ inline void PrepareGateBeta(int64_t chunk)
    {
        const ChunkWindow window = WindowOf(loc_, chunk);
        const int64_t pair = chunk >> 1;
        const uint32_t gateSlot = static_cast<uint32_t>(pair % 3);
        const uint32_t ratioSlot = static_cast<uint32_t>(pair & 1);
        const int32_t eventBase = static_cast<int32_t>(ratioSlot * 3);
        WaitFlag<HardEvent::MTE2_V>(eventBase + 1);
        float aLog = 0.0f;
        float dtBias = 0.0f;
        if (td_.hasALog != 0) {
            aLog = gmALog_.GetValue(loc_.hv);
        }
        if (td_.hasDtBias != 0) {
            dtBias = gmDtBias_.GetValue(loc_.hv);
        }
        if (td_.gateSoftplus != 0 || td_.betaSigmoid != 0) {
            PrepareGateBetaVF(ubG_[gateSlot], ubBeta_[gateSlot], aLog, dtBias,
                              td_.gateSoftplus != 0, td_.betaSigmoid != 0,
                              td_.allowNegEigval != 0 ? 2.0f : 1.0f);
        }
        const bool useEnergyRatio = td_.useExp2 != 0
            ? PrepareCumsumAndCheckRatio<true>(gateSlot, window.rows)
            : PrepareCumsumAndCheckRatio<false>(gateSlot, window.rows);
        if (td_.useExp2 != 0) {
            GateRatioVF<true>(ubRatio_[ratioSlot], ubG_[gateSlot], ubEnergy_[gateSlot],
                              ubEnergyRecip_[gateSlot], useEnergyRatio);
        } else {
            GateRatioVF<false>(ubRatio_[ratioSlot], ubG_[gateSlot], ubEnergy_[gateSlot],
                               ubEnergyRecip_[gateSlot], useEnergyRatio);
        }
    }

    template <bool UseExp2>
    __aicore__ inline bool PrepareCumsumAndCheckRatio(uint32_t gateSlot, int64_t rows)
    {
        CumsumEnergyVF<UseExp2>(ubG_[gateSlot], ubEnergy_[gateSlot],
                                ubEnergyRecip_[gateSlot], ubShift_);
        return GateRatioSafe(ubG_[gateSlot], ubScratch_, static_cast<uint32_t>(rows));
    }

    __aicore__ inline void PrepareQInputs(int64_t chunk)
    {
        const int64_t pair = chunk >> 1;
        const uint32_t slot = static_cast<uint32_t>(pair & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(pair % 3);
        const uint32_t l1Slot = ProducerL1Slot(chunk);
        const int32_t eventBase = static_cast<int32_t>(slot * 3);
        WaitFlag<HardEvent::MTE2_V>(eventBase + 2);
        if (td_.useQkL2norm != 0) {
            NormalizeRowsNzVF(ubQ_[slot], ubQHat_[slot], ubKRstd_[gateSlot]);
            if (td_.writeQHat != 0) {
                // Public ND export is optional; the default path only builds NZ.
                Bf16PanelsToNd(ubQ_[slot], ubQHat_[slot]);
            }
        } else {
            Bf16NdToPanels(ubQHat_[slot], ubQ_[slot]);
        }
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        CopyNzToL1(l1QHat_[l1Slot], ubQHat_[slot], kChunk, kDim, kChunk, 0);
        AivPublish(kProdQ);
        DataCopy(gmNormQ_[NormalizedQKChunkOffset(chunk)], ubQHat_[slot], kChunkElems);
        // Consumer readiness only depends on the internal NZ record; do not
        // delay it behind the optional public ND export.
        PublishNormalizedQPair(pair);
        if (td_.writeQHat != 0) {
            ExportQHat(chunk, slot, gateSlot);
        }
    }

    __aicore__ inline void PrepareK(int64_t chunk)
    {
        const int64_t pair = chunk >> 1;
        const uint32_t slot = static_cast<uint32_t>(pair & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(pair % 3);
        const uint32_t l1Slot = ProducerL1Slot(chunk);
        const int32_t eventBase = static_cast<int32_t>(slot * 3);
        WaitFlag<HardEvent::MTE2_V>(eventBase);
        if (td_.useQkL2norm != 0) {
            NormalizeRowsNzVF(ubK_[slot], ubKHat_[slot], ubKRstd_[gateSlot]);
            if (td_.writeQHat != 0) {
                Bf16PanelsToNd(ubK_[slot], ubKHat_[slot]);
            }
        } else {
            Bf16NdToPanels(ubKHat_[slot], ubK_[slot]);
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyNzToL1(l1K_[l1Slot], ubKHat_[slot], kChunk, kDim, kChunk, 0);
        AivPublish(kProdK);
        DataCopy(gmNormK_[NormalizedQKChunkOffset(chunk)], ubKHat_[slot], kChunkElems);
        PublishNormalizedKPair(pair);
        if (td_.writeQHat != 0) {
            ExportKHat(chunk, slot, gateSlot);
        }
    }

    __attribute__((noinline)) __aicore__ void ExportQHat(
        int64_t chunk, uint32_t slot, uint32_t gateSlot)
    {
        const ChunkWindow window = WindowOf(loc_, chunk);
        const uint32_t rows = static_cast<uint32_t>(window.rows);
        Bf16PanelsToNd(ubQ_[slot], ubQHat_[slot]);
        CopyUbToGm(gmQHat_, OffsetBhtd(loc_.batch, loc_.kh, window.tokenStart,
                                       td_.keyHeads, td_.tokens),
                   ubQ_[slot], rows * static_cast<uint32_t>(kDim));
        CopyUbToGm(gmQRstd_, OffsetBht(loc_.batch, loc_.kh, window.tokenStart,
                                       td_.keyHeads, td_.tokens),
                   ubKRstd_[gateSlot], rows);
        // Arm only; LoadInputs waits when it reuses this raw-Q parity slot.
        ArmExportRelease(slot);
    }

    __attribute__((noinline)) __aicore__ void ExportKHat(
        int64_t chunk, uint32_t slot, uint32_t gateSlot)
    {
        const ChunkWindow window = WindowOf(loc_, chunk);
        const uint32_t rows = static_cast<uint32_t>(window.rows);
        Bf16PanelsToNd(ubK_[slot], ubKHat_[slot]);
        CopyUbToGm(gmKHat_, OffsetBhtd(loc_.batch, loc_.kh, window.tokenStart,
                                       td_.keyHeads, td_.tokens),
                   ubK_[slot], rows * static_cast<uint32_t>(kDim));
        CopyUbToGm(gmKRstd_, OffsetBht(loc_.batch, loc_.kh, window.tokenStart,
                                       td_.keyHeads, td_.tokens),
                   ubKRstd_[gateSlot], rows);
        // Q must not overwrite the rstd scratch before K's MTE3 read retires.
        SetFlag<HardEvent::MTE3_V>(6);
        WaitFlag<HardEvent::MTE3_V>(6);
    }

    __aicore__ inline void WriteT(int64_t chunk, uint32_t rows, LocalTensor<bfloat16_t> src)
    {
        if (rows == 0) {
            return;
        }
        const ChunkWindow window = WindowOf(loc_, chunk);
        DataCopyExtParams params{};
        params.blockCount = static_cast<uint16_t>(rows);
        params.blockLen = kChunk * sizeof(bfloat16_t);
        params.srcStride = 0;
        params.dstStride = 0;
        params.rsv = 0;
        const int64_t offset = OffsetBhtd(loc_.batch, loc_.hv, window.tokenStart,
                                          td_.valueHeads, td_.tokens, kChunk);
        DataCopyPad(gmT_[offset], src, params);
    }

    __aicore__ inline void BuildInverse(int64_t chunk)
    {
        const ChunkWindow window = WindowOf(loc_, chunk);
        const int64_t pair = chunk >> 1;
        const uint32_t slot = static_cast<uint32_t>(pair & 1);
        const uint32_t gateSlot = static_cast<uint32_t>(pair % 3);
        // Wait only for this chunk's preprocess L1 uploads before reusing its
        // normalized K/Q UB as L/X. Do not drain the next pair's uploads.
        WaitFlag<HardEvent::MTE3_V>(kProdInputMte3EventBase + slot);
        Inverse64VF(ubKkt_, ubL_[slot], ubX_[slot], ubRatio_[slot], ubBeta_[gateSlot], ubEye_);
        if (pair >= 2) {
            // T/APrime have owned this slot since pair-2, whose stores were
            // issued a full round pair ago. Waiting here instead of at the
            // next preprocess keeps the drain off the round head.
            WaitFlag<HardEvent::MTE3_V>(kProdOutputMte3EventBase + slot);
        }
        Cast(ubABf_[slot], ubX_[slot], RoundMode::CAST_RINT, kMatrixElems);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        WriteT(chunk, static_cast<uint32_t>(window.rows), ubABf_[slot]);
        // Mode-2 pairs both lanes' T stores into one flag for the AIC.
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kProdTPairDoneFlag);
    }

    __aicore__ inline void BuildAPrime(int64_t chunk)
    {
        const int64_t pair = chunk >> 1;
        const uint32_t slot = static_cast<uint32_t>(pair & 1);
        AivWait(kProdQK);
        APrimeNzVF(ubQk_, ubAPrime_[slot], ubRatio_[slot]);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        const int64_t tile = TileIndex(loc_, chunk, td_.chunksPerBatch, td_.varlen != 0);
        const int64_t offset = OffsetMatrixTile(tile, loc_.hv, td_.valueHeads);
        DataCopy(gmAPrime_[offset], ubAPrime_[slot], kMatrixElems);
        // This MTE3 event covers both T and APrime in the slot. It is consumed
        // by the inverse two pairs later, or by the chain-tail drain.
        SetFlag<HardEvent::MTE3_V>(kProdOutputMte3EventBase + slot);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kProdAPairDoneFlag);
    }

    __aicore__ inline void RunQK(int64_t chunk)
    {
        const uint32_t l1Slot = ProducerL1Slot(chunk);
        AicWaitOwner(chunk, kProdQ);
        WaitFlag<HardEvent::M_MTE1>(0);
        LoadA(l0A0_, l1QHat_[l1Slot], 64, 128, false);
        LoadB(l0B1_, l1K_[l1Slot], 64, 128, false);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        IssueMm(l0A0_, l0B1_, l0C1_, 64, 64, 128, true);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixF32(ubQk_, l0C1_, 64, 64, (chunk & 1) != 0);
        SetFlag<HardEvent::FIX_M>(0);
        AicPublishToOwner(chunk, kProdQK);
    }

    __aicore__ inline void RunKkt(int64_t chunk)
    {
        const uint32_t l1Slot = ProducerL1Slot(chunk);
        AicWaitOwner(chunk, kProdK);
        WaitFlag<HardEvent::M_MTE1>(0);
        LoadA(l0A0_, l1K_[l1Slot], 64, 128, false);
        LoadB(l0B0_, l1K_[l1Slot], 64, 128, false);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        IssueMm(l0A0_, l0B0_, l0C0_, 64, 64, 128, true);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixF32(ubKkt_, l0C0_, 64, 64, (chunk & 1) != 0);
        SetFlag<HardEvent::FIX_M>(0);
        AicPublishToOwner(chunk, kProdKkt);
    }

    FusedTilingData td_{};
    ChainLoc loc_{};
    uint32_t sub_{0};
    bool exportReleaseArmed_[2]{false, false};
    bool gateExportReleaseArmed_[3]{false, false, false};
    bool cumsumExportReleaseArmed_{false};

    GlobalTensor<bfloat16_t> gmK_, gmQ_, gmT_, gmAPrime_, gmNormQ_, gmNormK_;
    GlobalTensor<bfloat16_t> gmQHat_, gmKHat_;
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

} // namespace GdnChunk64Sparse

#endif // GDN_CHUNK64_SPARSE_PRODUCER_H
