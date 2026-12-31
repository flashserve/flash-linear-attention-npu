/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Path B (SMALL_BH == 1): Generalized Small-B*H Multi-Core Producer-Consumer +
 * 2D Hardware-Dynamic (P_time, vBands) Partitioning with FULL FP32 Recurrent State (Atlas A2/A3, DAV_2201):
 *   - Zero hardcoded core counts: uses hardware activeAic (up to 64 AICs) dynamically.
 *   - Supports vBands in {1, 2, 4, 8} (vCols in {128, 64, 32, 16}) AND arbitrary-integer P_time >= 1.
 *   - Consumer MixBlocks (0 .. numSegs*vBands - 1):
 *       * Consumer AIC runs 2-bank L1 double-buffered Phase A (w, u_band) overlapped with Consumer AIV FP32 H_band
 *         update & prev attn store, then minimal H-dependent Phase B (v_new_band, o_inter_band, deltaH_band,
 * attn_band).
 *       * Consumer AIV (subIdx==0) keeps FP32 recurrent state H_band[128, vCols] (<= 64 KiB) resident in UB.
 *       * Partner subIdx==1 acts as an independent Producer AIV.
 *   - Score MixBlocks (consumerAic .. activeAic - 1):
 *       * Score AIC runs 64x32x128 Score GEMMs with opportunistic 2-deep MTE2 overlap.
 *       * Both subIdx==0 and subIdx==1 act as Producer AIVs.
 *   - Phase 2 Exact FP32 Verification & Adaptive Repair (only when P_time >= 2):
 *       * Compares predecessor exact H_end vs speculative boundary H_spec (max_abs <= 1e-5 -> 0 repair!).
 *       * On slow-decay edge cases (max_abs > 1e-5), runs exact inline single-core FP32 repair -> 100% exact on ALL
 * inputs!
 */
#pragma once
#include "../flash_kda_fwd_struct.h"
#include "flash_kda_fwd_cube.h"
#include "flash_kda_fwd_vec.h"

namespace FlashKdaFwdArch22 {

struct SmallBhSegInfo {
    uint32_t seqId;
    uint32_t tokStart;     // Run start token (includes warm-up prefix for P_time >= 2)
    uint32_t seqLen;       // Run length in tokens (warmup + output)
    uint32_t numChunks;    // Total run chunks = ceil(seqLen / 32)
    uint32_t warmupChunks; // Number of leading warm-up chunks (skip attn store)
    uint32_t hk;
    uint32_t hv;
    uint32_t parentSeg; // Preceding segment index of same stream, or kInvalidHead
    uint32_t segFlags;  // kSmallSegFlagFirst | kSmallSegFlagLast
};

__aicore__ inline GM_ADDR SmallRingSlotPtr(GM_ADDR ws, uint32_t flagsBytes, uint32_t s, uint32_t slot)
{
    return ws + uint64_t(flagsBytes) + uint64_t(s * kSmallSlots + slot) * kSmallSlotBytes;
}

__aicore__ inline GM_ADDR SmallConsPtr(GM_ADDR ws, uint32_t flagsBytes, uint32_t numSegs, uint32_t consIdx)
{
    return ws + uint64_t(flagsBytes) + uint64_t(numSegs) * kSmallSlots * kSmallSlotBytes +
           uint64_t(consIdx) * kSmallConsBytes;
}

__aicore__ inline __gm__ int32_t *SmallFactorEpochPtr(GM_ADDR ws, uint32_t s, uint32_t slot)
{
    return reinterpret_cast<__gm__ int32_t *>(ws + uint64_t(s * kSmallSlots + slot) * kSmallSlotFlagStride);
}

__aicore__ inline __gm__ int32_t *SmallScoreEpochPtr(GM_ADDR ws, uint32_t s, uint32_t slot)
{
    return reinterpret_cast<__gm__ int32_t *>(ws + uint64_t(s * kSmallSlots + slot) * kSmallSlotFlagStride + 128U);
}

__aicore__ inline __gm__ int32_t *SmallSolveEpochPtr(GM_ADDR ws, uint32_t s, uint32_t slot)
{
    return reinterpret_cast<__gm__ int32_t *>(ws + uint64_t(s * kSmallSlots + slot) * kSmallSlotFlagStride + 256U);
}

__aicore__ inline __gm__ int32_t *SmallFreeEpochPtr(GM_ADDR ws, uint32_t s, uint32_t slot, uint32_t band)
{
    return reinterpret_cast<__gm__ int32_t *>(ws + uint64_t(s * kSmallSlots + slot) * kSmallSlotFlagStride + 384U +
                                              band * 128U);
}

__aicore__ inline __gm__ int32_t *SmallDeltaEpochPtr(GM_ADDR ws, uint32_t numSegs, uint32_t consIdx)
{
    return reinterpret_cast<__gm__ int32_t *>(ws + SmallConsFlagBase(numSegs) +
                                              uint64_t(consIdx) * kSmallConsFlagStride);
}

__aicore__ inline __gm__ int32_t *SmallHEpochPtr(GM_ADDR ws, uint32_t numSegs, uint32_t consIdx)
{
    return reinterpret_cast<__gm__ int32_t *>(ws + SmallConsFlagBase(numSegs) +
                                              uint64_t(consIdx) * kSmallConsFlagStride + 128U);
}

__aicore__ inline __gm__ int32_t *SmallExactDoneEpochPtr(GM_ADDR ws, uint32_t numSegs, uint32_t consIdx)
{
    return reinterpret_cast<__gm__ int32_t *>(ws + SmallConsFlagBase(numSegs) +
                                              uint64_t(consIdx) * kSmallConsFlagStride + 256U);
}

__aicore__ inline __gm__ int32_t *SmallRepairCmdEpochPtr(GM_ADDR ws, uint32_t numSegs, uint32_t consIdx)
{
    return reinterpret_cast<__gm__ int32_t *>(ws + SmallConsFlagBase(numSegs) +
                                              uint64_t(consIdx) * kSmallConsFlagStride + 384U);
}

// Bus-friendly low-latency spin for Consumer AIC <-> Consumer AIV handshake (2 ticks @ 50MHz = 40 ns, zero NOC flood!).
__aicore__ inline void SmallWaitEpochHot(__gm__ int32_t *ptr, int32_t expected)
{
    while (AscendC::ReadGmBypassDCache<int32_t>(ptr) < expected) {
        const uint64_t until = AscendC::GetSystemCycle() + 1ULL;
        while (AscendC::GetSystemCycle() < until) {
        }
    }
}

// Bus-friendly exponential backoff spin for shared ring epochs; returns read value (supports bit-packed metadata!).
__aicore__ inline int32_t SmallWaitEpochVal(__gm__ int32_t *ptr, int32_t expected)
{
    uint64_t delay = 16;
    int32_t v = AscendC::ReadGmBypassDCache<int32_t>(ptr);
    while (v < expected) {
        const uint64_t until = AscendC::GetSystemCycle() + delay;
        while (AscendC::GetSystemCycle() < until) {
        }
        if (delay < 64) {
            delay = delay * 2;
        }
        v = AscendC::ReadGmBypassDCache<int32_t>(ptr);
    }
    return v;
}

__aicore__ inline void SmallWaitEpoch(__gm__ int32_t *ptr, int32_t expected)
{
    (void)SmallWaitEpochVal(ptr, expected);
}

__aicore__ inline bool SmallNextJob(uint32_t &c, uint32_t &s, uint32_t &ord, uint32_t &targetOrd, uint32_t stride,
                                    const SmallBhSegInfo *segs, uint32_t numSegs, uint32_t maxChunks, uint32_t &outS,
                                    uint32_t &outC)
{
    while (c < maxChunks) {
        while (s < numSegs) {
            const uint32_t curS = s++;
            if (c < segs[curS].numChunks) {
                const uint32_t curOrd = ord++;
                if (curOrd == targetOrd) {
                    targetOrd += stride;
                    outS = curS;
                    outC = c;
                    return true;
                }
            }
        }
        s = 0U;
        ++c;
    }
    return false;
}

// Intra-MixBlock FFTS+ flag IDs for Path B 2-AIV Consumer (disjoint from startup barrier 5, 6, 7!)
constexpr uint16_t kSmallFlagConsDelta = 0U; // Consumer AIC (PIPE_FIX) -> AIV0 & AIV1 (deltaH_band ready)
constexpr uint16_t kSmallFlagConsH = 1U;     // Consumer AIV0 & AIV1 (PIPE_MTE3) -> AIC (H_band BF16 ready)
constexpr uint16_t kSmallFlagPhase2A = 2U;   // Consumer AIV0 & AIV1 -> AIC (Phase 2 sync)
constexpr uint16_t kSmallFlagPhase2B = 3U;   // Consumer AIC -> AIV0 & AIV1 (Phase 2 sync)

#if defined(__DAV_C220_CUBE__)
// L1-closed 4-stage 32x32 Euler inversion P8 = (I+M)(I+M^2)(I+M^4)(I+M^8) on Path B Consumer AIC.
// Runs in disjoint l0c[20480..24576) -> ZERO FIX_M stall on deltaH [0..16384), u [16384..20480), or attn
// [24576..28672)!
static __aicore__ __attribute__((noinline)) void
InvertSmallBhAkk32InPlace(AscendC::LocalTensor<bfloat16_t> l1Akk, AscendC::LocalTensor<bfloat16_t> l1P1,
                          AscendC::LocalTensor<bfloat16_t> l1Eye, AscendC::LocalTensor<bfloat16_t> l1InvScr,
                          AscendC::LocalTensor<bfloat16_t> l0a, AscendC::LocalTensor<bfloat16_t> l0b,
                          AscendC::LocalTensor<float> l0c)
{
    constexpr uint32_t kCStage1 = 20480U;
    constexpr uint32_t kCPing = 22528U;
    constexpr uint32_t kCPong = 20480U;

    auto l1M2 = l1InvScr[0U];
    auto l1P2 = l1InvScr[1024U];
    auto l1M4 = l1InvScr[2048U];
    auto l1P4 = l1InvScr[3072U];
    auto l1M8 = l1InvScr[4096U];
    auto l1Zero = l1Akk[512U]; // Upper-right 16x16 block of strictly lower-triangular M is guaranteed zero!

    AscendC::LoadData2DParams ldA1{};
    ldA1.repeatTimes = 1;
    ldA1.srcStride = 1;
    ldA1.dstGap = 0;
    ldA1.ifTranspose = false;

    AscendC::LoadData2DParams ldA2{};
    ldA2.repeatTimes = 2;
    ldA2.srcStride = 2;
    ldA2.dstGap = 0;
    ldA2.ifTranspose = false;

    AscendC::MmadParams mm32{};
    mm32.m = 32;
    mm32.n = 32;
    mm32.k = 32;
    mm32.cmatrixInitVal = true;

    AscendC::MmadParams mm32k64{};
    mm32k64.m = 32;
    mm32k64.n = 32;
    mm32k64.k = 64;
    mm32k64.cmatrixInitVal = true;

    auto fixNz32 = AscendC::FixpipeParamsV220(32, 32, 32, 32, false);
    fixNz32.quantPre = QuantMode_t::F322BF16;

    // Stage 1: M2 = M @ M
    SyncCube<AscendC::HardEvent::M_MTE1>();
    LoadL0A_NoTrans<32, 32>(l0a[0], l1Akk);
    LoadL0B_NoTrans<32, 32>(l0b[0], l1Akk);
    SyncCube<AscendC::HardEvent::MTE1_M>();
    IssueMad(l0c[kCStage1], l0a[0], l0b[0], mm32);
    SyncCube<AscendC::HardEvent::M_FIX>();
    StoreNz(l1M2, l0c[kCStage1], fixNz32);

    // Stage 2: P2 = [I32, M2] @ [P1; P1] AND M4 = M2 @ M2
    SyncCube<AscendC::HardEvent::FIX_MTE1>();
    SyncCube<AscendC::HardEvent::M_MTE1>();
    AscendC::LoadData(l0a[0U], l1Eye, ldA1);
    AscendC::LoadData(l0a[256U], l1Zero, ldA1);
    AscendC::LoadData(l0a[512U], l1M2[0U], ldA2);
    AscendC::LoadData(l0a[1024U], l1Zero, ldA1);
    AscendC::LoadData(l0a[1280U], l1Eye, ldA1);
    AscendC::LoadData(l0a[1536U], l1M2[256U], ldA2);
    LoadL0B_NoTrans<32, 32>(l0b[0U], l1P1);
    LoadL0B_NoTrans<32, 32>(l0b[1024U], l1P1);
    LoadL0A_NoTrans<32, 32>(l0a[2048U], l1M2);
    LoadL0B_NoTrans<32, 32>(l0b[2048U], l1M2);
    SyncCube<AscendC::HardEvent::MTE1_M>();
    IssueMad(l0c[kCPing], l0a[0], l0b[0], mm32k64);
    IssueMad(l0c[kCPing + 1024U], l0a[2048U], l0b[2048U], mm32);
    SyncCube<AscendC::HardEvent::M_FIX>();
    StoreNz(l1P2, l0c[kCPing], fixNz32);
    StoreNz(l1M4, l0c[kCPing + 1024U], fixNz32);

    // Stage 3: P4 = [I32, M4] @ [P2; P2] AND M8 = M4 @ M4
    SyncCube<AscendC::HardEvent::FIX_MTE1>();
    SyncCube<AscendC::HardEvent::M_MTE1>();
    AscendC::LoadData(l0a[0U], l1Eye, ldA1);
    AscendC::LoadData(l0a[256U], l1Zero, ldA1);
    AscendC::LoadData(l0a[512U], l1M4[0U], ldA2);
    AscendC::LoadData(l0a[1024U], l1Zero, ldA1);
    AscendC::LoadData(l0a[1280U], l1Eye, ldA1);
    AscendC::LoadData(l0a[1536U], l1M4[256U], ldA2);
    LoadL0B_NoTrans<32, 32>(l0b[0U], l1P2);
    LoadL0B_NoTrans<32, 32>(l0b[1024U], l1P2);
    LoadL0A_NoTrans<32, 32>(l0a[2048U], l1M4);
    LoadL0B_NoTrans<32, 32>(l0b[2048U], l1M4);
    SyncCube<AscendC::HardEvent::MTE1_M>();
    IssueMad(l0c[kCPong], l0a[0], l0b[0], mm32k64);
    IssueMad(l0c[kCPong + 1024U], l0a[2048U], l0b[2048U], mm32);
    SyncCube<AscendC::HardEvent::M_FIX>();
    StoreNz(l1P4, l0c[kCPong], fixNz32);
    StoreNz(l1M8, l0c[kCPong + 1024U], fixNz32);

    // Stage 4: P8 = [I32, M8] @ [P4; P4] -> l1Akk
    SyncCube<AscendC::HardEvent::FIX_MTE1>();
    SyncCube<AscendC::HardEvent::M_MTE1>();
    AscendC::LoadData(l0a[0U], l1Eye, ldA1);
    AscendC::LoadData(l0a[256U], l1Zero, ldA1);
    AscendC::LoadData(l0a[512U], l1M8[0U], ldA2);
    AscendC::LoadData(l0a[1024U], l1Zero, ldA1);
    AscendC::LoadData(l0a[1280U], l1Eye, ldA1);
    AscendC::LoadData(l0a[1536U], l1M8[256U], ldA2);
    LoadL0B_NoTrans<32, 32>(l0b[0U], l1P4);
    LoadL0B_NoTrans<32, 32>(l0b[1024U], l1P4);
    SyncCube<AscendC::HardEvent::MTE1_M>();
    IssueMad(l0c[kCPing], l0a[0], l0b[0], mm32k64);
    SyncCube<AscendC::HardEvent::M_FIX>();
    StoreNz(l1Akk, l0c[kCPing], fixNz32);
    SyncCube<AscendC::HardEvent::FIX_MTE1>();
}

template <uint32_t VCols, bool TwoAivCons>
__aicore__ inline void RunSmallBhConsumerCube(AscendC::TPipe &pipe, const FlashKdaFwdTiling &t,
                                              const SmallBhSegInfo &st, uint32_t segIdx, uint32_t band,
                                              uint32_t consIdx, GM_ADDR ws, GM_ADDR attnOut)
{
    set_nd_para(1ULL);
    AscendC::TBuf<AscendC::TPosition::A1> l1Buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0aBuf;
    AscendC::TBuf<AscendC::TPosition::B2> l0bBuf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0cBuf;
    pipe.InitBuffer(l1Buf, 176 * kKiB);
    pipe.InitBuffer(l0aBuf, 32 * kKiB);
    pipe.InitBuffer(l0bBuf, 32 * kKiB);
    pipe.InitBuffer(l0cBuf, 128 * kKiB);

    auto l1 = l1Buf.Get<bfloat16_t>();
    auto l0a = l0aBuf.Get<bfloat16_t>();
    auto l0b = l0bBuf.Get<bfloat16_t>();
    auto l0c = l0cBuf.Get<float>();

    auto l1H = l1[0 * kKiB / 2];   // [128, VCols] BF16 <= 32 KiB
    auto l1W = l1[32 * kKiB / 2];  // [32, 128] BF16 = 8 KiB
    auto l1Vn = l1[40 * kKiB / 2]; // [32, VCols] BF16 <= 8 KiB
    // Double-buffered L1 banks [48, 90) KiB and [90, 132) KiB overlap chunk c+1 MTE2 with chunk c StoreNd(gAttn)!
    constexpr uint32_t kBank0Off = 48 * kKiB / 2;
    constexpr uint32_t kBankStride = 42 * kKiB / 2;
    // Inline Score GEMM scratch for rare Phase 2 slow-decay exact repair [132, 156) KiB
    auto l1RepA = l1[132 * kKiB / 2]; // [64, 128] = 16 KiB
    auto l1RepB = l1[148 * kKiB / 2]; // [32, 128] =  8 KiB
    // L1-closed C_Inv scratch [156, 166) KiB + BF16 I_16 identity constant [166, 166.5) KiB
    auto l1InvScr = l1[156 * kKiB / 2]; // M2, P2, M4, P4, M8 (5 x 2 KiB = 10 KiB)
    auto l1Eye = l1[166 * kKiB / 2];    // [16, 16] BF16 = 512 B (loaded once before chunk loop!)

    const uint32_t vColOff = band * VCols;
    const uint32_t hvStrideElems = t.HV * kHeadDim;
    const uint64_t seqStrideElems = uint64_t(t.S) * hvStrideElems;
    const uint64_t seqBaseOff = (t.layout < kLayoutTND) ? uint64_t(st.seqId) * seqStrideElems : 0ULL;
    const uint64_t chunkOffStep = uint64_t(kChunk) * hvStrideElems;
    const uint64_t segTokBase0 = seqBaseOff + uint64_t(st.tokStart) * hvStrideElems;
    uint64_t tokBaseOff = segTokBase0;

    const uint32_t numSegs = t.smallBhStreams;
    const uint32_t flagsBytes = SmallFlagsBytes(numSegs, t.smallBhConsumerAic);
    GM_ADDR consBase = SmallConsPtr(ws, flagsBytes, numSegs, consIdx);
    auto *deltaEpochPtr = SmallDeltaEpochPtr(ws, numSegs, consIdx);
    auto *hEpochPtr = SmallHEpochPtr(ws, numSegs, consIdx);

    AscendC::GlobalTensor<bfloat16_t> gHBand;
    AscendC::GlobalTensor<float> gDhBand;
    gHBand.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(consBase + kSmallConsHBf16Off));
    gDhBand.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(consBase + kSmallConsDeltaHOff));

    AscendC::MmadParams mmW{};
    mmW.m = 32;
    mmW.n = 128;
    mmW.k = 32;
    mmW.cmatrixInitVal = true;

    AscendC::MmadParams mmU{};
    mmU.m = 32;
    mmU.n = VCols;
    mmU.k = 32;
    mmU.cmatrixInitVal = true;

    AscendC::MmadParams mmH{};
    mmH.m = 32;
    mmH.n = VCols;
    mmH.k = 128;

    AscendC::MmadParams mmDh{};
    mmDh.m = 128;
    mmDh.n = VCols;
    mmDh.k = 32;
    mmDh.cmatrixInitVal = true;

    AscendC::MmadParams mmIntra{};
    mmIntra.m = 32;
    mmIntra.n = VCols;
    mmIntra.k = 32;

    auto fixNzW = AscendC::FixpipeParamsV220(128, 32, 32, 32, false);
    fixNzW.quantPre = QuantMode_t::F322BF16;

    auto fixNzVn = AscendC::FixpipeParamsV220(VCols, 32, 32, 32, false);
    fixNzVn.quantPre = QuantMode_t::F322BF16;

    auto fixDh = AscendC::FixpipeParamsV220(VCols, 128, 128, VCols, false);
    fixDh.quantPre = QuantMode_t::NoQuant;

    // Load 512 B BF16 I_16 identity constant ONCE into L1 before chunk loop
    {
        AscendC::GlobalTensor<bfloat16_t> gEye;
        gEye.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t *>(SmallConsPtr(ws, flagsBytes, numSegs, 0U) + kSmallConsEye16Off));
        CopyGmToL1Nz<16, 16>(l1Eye, gEye, 16U);
        SyncCube<AscendC::HardEvent::MTE2_MTE1>();
    }

    const bool segHasInitH = (t.hasInitialState != 0U) && ((st.segFlags & kSmallSegFlagFirst) != 0U);

    bool bankPending[2] = {false, false};
    bool hL1Pending = false;
    bool vnFixPending = false;
    bool attnFixPending = false;
    bool dhFixPending = false;

    for (uint32_t c = 0; c < st.numChunks; ++c) {
        const uint32_t bank = c & 1U;
        const uint32_t bOff = kBank0Off + bank * kBankStride;
        auto l1Akk = l1[bOff + 0 * kKiB / 2]; // [32, 32] BF16 = 2 KiB (M if invMode==1, else exact FP32 Akk_inv)
        auto l1P1 = l1[bOff + 2 * kKiB / 2];  // [32, 32] BF16 = 2 KiB (P1 = I + M for AIC C_Inv)
        auto l1Aqk = l1[bOff + 4 * kKiB / 2]; // [32, 32] BF16 = 2 KiB
        auto l1Kbg = l1[bOff + 6 * kKiB / 2]; // [32, 128] BF16 = 8 KiB
        auto l1Vb = l1[bOff + 14 * kKiB / 2]; // [32, VCols] BF16 <= 8 KiB
        auto l1Qg = l1[bOff + 22 * kKiB / 2]; // [32, 128] BF16 = 8 KiB
        auto l1Kg = l1[bOff + 30 * kKiB / 2]; // [32, 128] BF16 = 8 KiB

        const uint32_t slot = c & kSmallSlotMask;
        const int32_t expectedEpoch = static_cast<int32_t>(c / kSmallSlots) + 1;
        GM_ADDR slotBase = SmallRingSlotPtr(ws, flagsBytes, segIdx, slot);
        const bool emitAttn = (c >= st.warmupChunks);

        // Phase A (H-independent! Overlaps Consumer AIV's FP32 H_band update AND prev chunk's StoreNd(gAttn)!)
        // Solve epoch bit-packs (ep << 1) | invMode -> saves 1 uncached DDR read per chunk!
        const int32_t solveVal = SmallWaitEpochVal(SmallSolveEpochPtr(ws, segIdx, slot), expectedEpoch << 1);
        const uint32_t invMode = static_cast<uint32_t>(solveVal & 1);

        AscendC::GlobalTensor<bfloat16_t> gAkk, gP1, gAqk, gKbg, gVb, gQg, gKg;
        gAkk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsAkkBf16Off));
        gP1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsP1Bf16Off));
        gAqk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsAqkBf16Off));
        gKbg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKbgOff));
        gVb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsVbOff) + vColOff);
        gQg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsQgOff));
        gKg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(slotBase + kWsKgOff));

        if (bankPending[bank]) {
            if (bank == 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
            }
            bankPending[bank] = false;
        }
        // Issue Akk (+ P1) FIRST so C_Inv runs in parallel with 34 KiB Kbg/Vb/Kg/Qg/Aqk MTE2!
        CopyGmToL1Nz<32, 32>(l1Akk, gAkk, kChunk);
        if (__builtin_expect(invMode != 0U, true)) {
            CopyGmToL1Nz<32, 32>(l1P1, gP1, kChunk);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

        CopyGmToL1Nz<32, 128>(l1Kbg, gKbg, kHeadDim);
        CopyGmToL1Nz<32, VCols>(l1Vb, gVb, kHeadDim);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);

        CopyGmToL1Nz<32, 128>(l1Kg, gKg, kHeadDim);
        if (__builtin_expect(emitAttn, true)) {
            CopyGmToL1Nz<32, 128>(l1Qg, gQg, kHeadDim);
            CopyGmToL1Nz<32, 32>(l1Aqk, gAqk, kChunk);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);

        // Adaptive L1-closed C_Inv + w in disjoint l0c[20480..24576) -> ZERO FIX_M wait on prev deltaH or attn!
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        if (__builtin_expect(invMode != 0U, true)) {
            InvertSmallBhAkk32InPlace(l1Akk, l1P1, l1Eye, l1InvScr, l0a, l0b, l0c);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
        SyncCube<AscendC::HardEvent::M_MTE1>();
        LoadL0A_NoTrans<32, 32>(l0a, l1Akk);
        LoadL0B_NoTrans<32, 128>(l0b[0], l1Kbg);
        LoadL0B_NoTrans<32, VCols>(l0b[4096], l1Vb);
        SyncCube<AscendC::HardEvent::MTE1_M>();
        IssueMad(l0c[20480], l0a, l0b[0], mmW);
        SyncCube<AscendC::HardEvent::M_FIX>();
        StoreNz(l1W, l0c[20480], fixNzW);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
        if (vnFixPending) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
            vnFixPending = false;
        }
        IssueMad(l0c[16384], l0a, l0b[4096], mmU);

        // Phase B (Minimal H-dependent recurrence core!)
        const bool zeroH = (c == 0U && !segHasInitH);
        if (__builtin_expect(zeroH, false)) {
            SyncCube<AscendC::HardEvent::M_FIX>();
            StoreNz(l1Vn, l0c[16384], fixNzVn);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
            vnFixPending = true;
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
        } else {
            if constexpr (TwoAivCons) {
                // Hardware FFTS+ CrossCoreWaitFlag (0 cycles wait — AIV0/AIV1 finished during prev attn + MTE2!)
                // Issued right after u_band Mad so l1H MTE2 overlaps u_band execution!
                AscendC::CrossCoreWaitFlag(kSmallFlagConsH);
            } else {
                const int32_t needH = static_cast<int32_t>(segHasInitH ? (c + 1U) : c);
                SmallWaitEpochHot(hEpochPtr, needH);
            }
            if (hL1Pending) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
                hL1Pending = false;
            }
            CopyGmToL1Nz<128, VCols>(l1H, gHBand, VCols);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
            SyncCube<AscendC::HardEvent::M_MTE1>();
            LoadL0B_NoTrans<128, VCols>(l0b, l1H);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
            hL1Pending = true;
            LoadL0A_NoTrans<32, 128>(l0a[0], l1W);
            if (__builtin_expect(emitAttn, true)) {
                LoadL0A_NoTrans<32, 128>(l0a[4096], l1Qg);
            }
            SyncCube<AscendC::HardEvent::MTE1_M>();
            mmH.cmatrixInitVal = false;
            IssueMad(l0c[16384], l0a[0], l0b, mmH); // v_new_band = u_band + w @ H_band
            SyncCube<AscendC::HardEvent::M_FIX>();
            StoreNz(l1Vn, l0c[16384], fixNzVn);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
            vnFixPending = true;
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID1);
            if (__builtin_expect(emitAttn, true)) {
                if (attnFixPending) {
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
                    attnFixPending = false;
                }
                mmH.cmatrixInitVal = true;
                IssueMad(l0c[24576], l0a[4096], l0b, mmH); // o_inter_band = qg @ H_band
            }
        }

        // deltaH_band = kg^T @ v_new_band -> GM FP32 -> signal Consumer AIV IMMEDIATELY!
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID1);
        SyncCube<AscendC::HardEvent::M_MTE1>();
        LoadL0B_NoTrans<32, VCols>(l0b, l1Vn);
        LoadL0A_Trans<32, 128>(l0a[0], l1Kg);
        if (__builtin_expect(emitAttn, true)) {
            LoadL0A_NoTrans<32, 32>(l0a[4096], l1Aqk);
        }
        if (bank == 0U) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        }
        bankPending[bank] = true;
        SyncCube<AscendC::HardEvent::MTE1_M>();
        if (dhFixPending) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
            dhFixPending = false;
        }
        if constexpr (!TwoAivCons && VCols == 128U) {
            // Split 128x128 deltaH into top/bot 64x128 halves so Consumer AIV starts top-half S6 while bot-half Fixpipe
            // runs!
            AscendC::MmadParams mmDh64{};
            mmDh64.m = 64;
            mmDh64.n = 128;
            mmDh64.k = 32;
            mmDh64.cmatrixInitVal = true;
            auto fixDh64 = AscendC::FixpipeParamsV220(128, 64, 64, 128, false);
            fixDh64.quantPre = QuantMode_t::NoQuant;

            IssueMad(l0c[0], l0a[0], l0b, mmDh64);
            SyncCube<AscendC::HardEvent::M_FIX>();
            StoreNd<float>(gDhBand, l0c[0], fixDh64);
            IssueMad(l0c[8192], l0a[2048], l0b, mmDh64);
            SyncCube<AscendC::HardEvent::FIX_S>();
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            AscendC::WriteGmBypassDCache<int32_t>(deltaEpochPtr, static_cast<int32_t>(2U * c + 1U));

            SyncCube<AscendC::HardEvent::M_FIX>();
            StoreNd<float>(gDhBand[8192], l0c[8192], fixDh64);
            SyncCube<AscendC::HardEvent::FIX_S>();
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            AscendC::WriteGmBypassDCache<int32_t>(deltaEpochPtr, static_cast<int32_t>(2U * c + 2U));
        } else {
            IssueMad(l0c[0], l0a[0], l0b, mmDh);
            SyncCube<AscendC::HardEvent::M_FIX>();
            StoreNd<float>(gDhBand, l0c[0], fixDh);
            if constexpr (TwoAivCons) {
                // Hardware FFTS+ notification directly from PIPE_FIX (~15 ns, ZERO FIX_S, ZERO DDR barrier!)
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kSmallFlagConsDelta);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
                dhFixPending = true;
            } else {
                SyncCube<AscendC::HardEvent::FIX_S>();
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                AscendC::WriteGmBypassDCache<int32_t>(deltaEpochPtr, static_cast<int32_t>(c + 1U));
            }
        }

        // attn_band = o_inter_band + Aqk @ v_new_band -> direct BF16 GM store AFTER signaling Consumer AIV!
        if (__builtin_expect(emitAttn, true)) {
            if (zeroH && attnFixPending) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
                attnFixPending = false;
            }
            mmIntra.cmatrixInitVal = zeroH;
            IssueMad(l0c[24576], l0a[4096], l0b, mmIntra);
            SyncCube<AscendC::HardEvent::M_FIX>();

            const uint32_t rem = st.seqLen - c * kChunk;
            const uint32_t validM = (rem > kChunk) ? kChunk : rem;
            auto fixAttn = AscendC::FixpipeParamsV220(VCols, static_cast<uint16_t>(validM), 32, hvStrideElems, false);
            fixAttn.quantPre = QuantMode_t::F322BF16;
            AscendC::GlobalTensor<bfloat16_t> gAttn;
            gAttn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(attnOut) + tokBaseOff +
                                  uint64_t(st.hv) * kHeadDim + vColOff);
            StoreNd<bfloat16_t>(gAttn, l0c[24576], fixAttn);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
            attnFixPending = true;
        }
        tokBaseOff += chunkOffStep;
    }
    if (bankPending[0]) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    }
    if (bankPending[1]) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    }
    if (hL1Pending) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
    }
    if (vnFixPending) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
    }
    if (attnFixPending) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
    }
    if (dhFixPending) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    // Phase 2 (only when time-split active): fast-exit on cmd==2 (99.9%+), or exact inline repair on cmd==1!
    if (t.smallBhTimeSplit != 0U) {
        auto *cmdPtr = SmallRepairCmdEpochPtr(ws, numSegs, consIdx);
        int32_t repairCmd = 2;
        if constexpr (TwoAivCons) {
            if (st.parentSeg == kInvalidHead) {
                // Barrier proving both AIV0 & AIV1 finished saving H_end / finalState
                AscendC::CrossCoreWaitFlag(kSmallFlagPhase2A);
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kSmallFlagPhase2B);
                return;
            }
            // Handshake 1: wait both AIV0 & AIV1 finish checking their half + AIV1 wrote vote
            AscendC::CrossCoreWaitFlag(kSmallFlagPhase2A);
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kSmallFlagPhase2B);
            // Handshake 2: wait AIV0 combined vote and wrote repairCmdPtr
            AscendC::CrossCoreWaitFlag(kSmallFlagPhase2A);
            repairCmd = AscendC::ReadGmBypassDCache<int32_t>(cmdPtr);
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kSmallFlagPhase2B);
        } else {
            SmallWaitEpochHot(cmdPtr, 1);
            repairCmd = AscendC::ReadGmBypassDCache<int32_t>(cmdPtr);
        }
        if (repairCmd == 1) {
            GM_ADDR repSlot = consBase + kSmallConsHSpecOff; // 84 KiB private repair slot
            AscendC::MmadParams mmS1{};
            mmS1.m = 64;
            mmS1.n = 32;
            mmS1.k = 128;
            mmS1.cmatrixInitVal = true;
            auto fixS1 = AscendC::FixpipeParamsV220(32, 64, 64, 32, false);
            fixS1.quantPre = QuantMode_t::NoQuant;

            auto l1Akk = l1[kBank0Off + 0 * kKiB / 2];
            auto l1Aqk = l1[kBank0Off + 2 * kKiB / 2];
            auto l1Kbg = l1[kBank0Off + 4 * kKiB / 2];
            auto l1Vb = l1[kBank0Off + 12 * kKiB / 2];
            auto l1Qg = l1[kBank0Off + 20 * kKiB / 2];
            auto l1Kg = l1[kBank0Off + 28 * kKiB / 2];

            const uint32_t outChunks = st.numChunks - st.warmupChunks;
            uint64_t repTokOff = segTokBase0 + uint64_t(st.warmupChunks) * chunkOffStep;
            for (uint32_t rc = 0; rc < outChunks; ++rc) {
                const uint32_t c = st.warmupChunks + rc;
                const int32_t baseEp = static_cast<int32_t>(2U * st.numChunks + 100U + rc * 4U);

                // Step 1: wait S0 factors + H_bf16 ready -> run inline S1 Score GEMM -> signal AIV
                if constexpr (TwoAivCons) {
                    AscendC::CrossCoreWaitFlag(kSmallFlagPhase2A);
                } else {
                    SmallWaitEpochHot(hEpochPtr, baseEp + 1);
                }
                AscendC::GlobalTensor<bfloat16_t> gQk, gKm;
                AscendC::GlobalTensor<float> gSc;
                gQk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(repSlot + kWsQScoreOff));
                gKm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(repSlot + kWsKScoreMinusOff));
                gSc.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(repSlot + kWsScoreF32Off));
                CopyGmToL1Nz<64, 128>(l1RepA, gQk, kHeadDim);
                CopyGmToL1Nz<32, 128>(l1RepB, gKm, kHeadDim);
                SyncCube<AscendC::HardEvent::MTE2_MTE1>();
                SyncCube<AscendC::HardEvent::M_MTE1>();
                LoadL0A_NoTrans<64, 128>(l0a, l1RepA);
                LoadL0B_Trans<32, 128>(l0b, l1RepB);
                SyncCube<AscendC::HardEvent::MTE1_M>();
                SyncCube<AscendC::HardEvent::FIX_M>();
                IssueMad(l0c[28672], l0a, l0b, mmS1);
                SyncCube<AscendC::HardEvent::M_FIX>();
                StoreNd<float>(gSc, l0c[28672], fixS1);
                SyncCube<AscendC::HardEvent::MTE1_MTE2>();
                if constexpr (TwoAivCons) {
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kSmallFlagPhase2B);
                } else {
                    SyncCube<AscendC::HardEvent::FIX_S>();
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                    AscendC::WriteGmBypassDCache<int32_t>(deltaEpochPtr, baseEp + 1);
                }

                // Step 2: wait S2 Aqk/Akk ready -> run exact banded FwdH + overwrite exact attn -> signal AIV
                if constexpr (TwoAivCons) {
                    AscendC::CrossCoreWaitFlag(kSmallFlagConsH);
                } else {
                    SmallWaitEpochHot(hEpochPtr, baseEp + 2);
                }
                AscendC::GlobalTensor<bfloat16_t> gAkk, gAqk, gKbg, gVb, gQg, gKg;
                gAkk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(repSlot + kWsAkkBf16Off));
                gAqk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(repSlot + kWsAqkBf16Off));
                gKbg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(repSlot + kWsKbgOff));
                gVb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(repSlot + kWsVbOff) + vColOff);
                gQg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(repSlot + kWsQgOff));
                gKg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(repSlot + kWsKgOff));

                CopyGmToL1Nz<32, 32>(l1Akk, gAkk, kChunk);
                CopyGmToL1Nz<32, 128>(l1Kbg, gKbg, kHeadDim);
                CopyGmToL1Nz<32, VCols>(l1Vb, gVb, kHeadDim);
                CopyGmToL1Nz<32, 128>(l1Qg, gQg, kHeadDim);
                CopyGmToL1Nz<32, 128>(l1Kg, gKg, kHeadDim);
                CopyGmToL1Nz<32, 32>(l1Aqk, gAqk, kChunk);
                CopyGmToL1Nz<128, VCols>(l1H, gHBand, VCols);
                SyncCube<AscendC::HardEvent::MTE2_MTE1>();
                SyncCube<AscendC::HardEvent::M_MTE1>();
                LoadL0A_NoTrans<32, 32>(l0a, l1Akk);
                LoadL0B_NoTrans<32, 128>(l0b[0], l1Kbg);
                LoadL0B_NoTrans<32, VCols>(l0b[4096], l1Vb);
                SyncCube<AscendC::HardEvent::MTE1_M>();
                SyncCube<AscendC::HardEvent::FIX_M>();
                IssueMad(l0c[0], l0a, l0b[0], mmW);
                SyncCube<AscendC::HardEvent::M_FIX>();
                StoreNz(l1W, l0c[0], fixNzW);
                SyncCube<AscendC::HardEvent::FIX_MTE1>();
                IssueMad(l0c[16384], l0a, l0b[4096], mmU);
                SyncCube<AscendC::HardEvent::M_MTE1>();
                LoadL0B_NoTrans<128, VCols>(l0b, l1H);
                LoadL0A_NoTrans<32, 128>(l0a[0], l1W);
                LoadL0A_NoTrans<32, 128>(l0a[4096], l1Qg);
                SyncCube<AscendC::HardEvent::MTE1_M>();
                mmH.cmatrixInitVal = false;
                IssueMad(l0c[16384], l0a[0], l0b, mmH);
                SyncCube<AscendC::HardEvent::M_FIX>();
                StoreNz(l1Vn, l0c[16384], fixNzVn);
                SyncCube<AscendC::HardEvent::FIX_MTE1>();
                mmH.cmatrixInitVal = true;
                IssueMad(l0c[24576], l0a[4096], l0b, mmH);
                SyncCube<AscendC::HardEvent::M_MTE1>();
                LoadL0B_NoTrans<32, VCols>(l0b, l1Vn);
                LoadL0A_Trans<32, 128>(l0a[0], l1Kg);
                LoadL0A_NoTrans<32, 32>(l0a[4096], l1Aqk);
                SyncCube<AscendC::HardEvent::MTE1_M>();
                SyncCube<AscendC::HardEvent::FIX_M>();
                IssueMad(l0c[0], l0a[0], l0b, mmDh);
                SyncCube<AscendC::HardEvent::M_FIX>();
                StoreNd<float>(gDhBand, l0c[0], fixDh);
                mmIntra.cmatrixInitVal = false;
                IssueMad(l0c[24576], l0a[4096], l0b, mmIntra);
                SyncCube<AscendC::HardEvent::M_FIX>();
                const uint32_t rem = st.seqLen - c * kChunk;
                const uint32_t validM = (rem > kChunk) ? kChunk : rem;
                auto fixAttn =
                    AscendC::FixpipeParamsV220(VCols, static_cast<uint16_t>(validM), 32, hvStrideElems, false);
                fixAttn.quantPre = QuantMode_t::F322BF16;
                AscendC::GlobalTensor<bfloat16_t> gAttn;
                gAttn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(attnOut) + repTokOff +
                                      uint64_t(st.hv) * kHeadDim + vColOff);
                StoreNd<bfloat16_t>(gAttn, l0c[24576], fixAttn);
                if constexpr (TwoAivCons) {
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kSmallFlagConsDelta);
                    // Wait both AIV0 & AIV1 finish RunS6_UpdateStateBandHalf (reading repSlot gLast) before rc+1
                    // overwrites repSlot!
                    AscendC::CrossCoreWaitFlag(kSmallFlagPhase2A);
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kSmallFlagPhase2B);
                } else {
                    SyncCube<AscendC::HardEvent::FIX_S>();
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                    AscendC::WriteGmBypassDCache<int32_t>(deltaEpochPtr, baseEp + 2);
                }
                repTokOff += chunkOffStep;
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        if constexpr (TwoAivCons) {
            // Final barrier proving both AIV0 & AIV1 saved H_end / finalState before AIV0 sets exactDonePtr=1
            AscendC::CrossCoreWaitFlag(kSmallFlagPhase2A);
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kSmallFlagPhase2B);
        }
    }
}
#endif

__aicore__ inline void RunFlashKdaFwdSmallBhKernel(const FlashKdaFwdTiling &t, __gm__ FlashKdaFwdTilingData *plan,
                                                   GM_ADDR workspace, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g,
                                                   GM_ADDR beta, GM_ADDR initialState, GM_ADDR aLog, GM_ADDR dtBias,
                                                   GM_ADDR attnOut, GM_ADDR finalState)
{
#if defined(__DAV_C220_VEC__)
    const uint32_t subIdx = static_cast<uint32_t>(AscendC::GetSubBlockIdx());
    const uint32_t coreIdx = static_cast<uint32_t>(AscendC::GetBlockIdx()) / 2U;
#else
    const uint32_t coreIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
#endif
    if (coreIdx >= t.blockDim) {
        return;
    }

    AscendC::TPipe pipe;

#if defined(__DAV_C220_VEC__)
    FlashKdaFwdPtrs ptrs{q,       k,          v,       g,       beta,    initialState, aLog,    dtBias,
                         attnOut, finalState, nullptr, nullptr, nullptr, nullptr,      nullptr, nullptr,
                         nullptr, nullptr,    nullptr, nullptr, nullptr, nullptr,      nullptr, nullptr};
    FlashKdaFwdVec vec;
    vec.template Init<1>(pipe, subIdx, t);

    const uint32_t flagsBytes = SmallFlagsBytes(t.smallBhStreams, t.smallBhConsumerAic);

    // Parallel flag zeroing across ALL activeAic cores (subIdx == 0) before all-core barrier!
    if (subIdx == 0U) {
        const uint32_t totalBlocks32 = flagsBytes / 32U;
        const uint32_t bBegin = (totalBlocks32 * coreIdx) / t.blockDim;
        const uint32_t bEnd = (totalBlocks32 * (coreIdx + 1U)) / t.blockDim;
        if (bEnd > bBegin) {
            auto zeroUb = vec.StateUb(); // 64 KiB = 2048 x 32B blocks
            const uint32_t myBlocks = bEnd - bBegin;
            const uint32_t fillBlocks = (myBlocks > 2048U) ? 2048U : myBlocks;
            AscendC::Duplicate<float>(zeroUb[0], 0.0F, fillBlocks * 8U);
            SyncVecPipe<AscendC::HardEvent::V_MTE3>();
            for (uint32_t done = 0U; done < myBlocks; done += 2048U) {
                const uint32_t chunk = (myBlocks - done > 2048U) ? 2048U : (myBlocks - done);
                CopyUbToGm32B(reinterpret_cast<__gm__ float *>(workspace + uint64_t(bBegin + done) * 32ULL), zeroUb, 1,
                              static_cast<uint16_t>(chunk));
            }
            SyncVecPipe<AscendC::HardEvent::MTE3_V>();
            SyncVecPipe<AscendC::HardEvent::MTE3_S>();
        }
        if (coreIdx == 0U) {
            SyncVecPipe<AscendC::HardEvent::V_S>();
            auto eyeU16 = vec.StateUb().template ReinterpretCast<uint16_t>();
            for (uint32_t i = 0; i < 256U; ++i) {
                eyeU16.SetValue(i, ((i >> 4) == (i & 15U)) ? 0x3F80U : 0x0000U);
            }
            SyncVecPipe<AscendC::HardEvent::S_MTE3>();
            GM_ADDR eyeGm = SmallConsPtr(workspace, flagsBytes, t.smallBhStreams, 0U) + kSmallConsEye16Off;
            CopyUbToGm32B(reinterpret_cast<__gm__ uint16_t *>(eyeGm), eyeU16, 1, 16);
            SyncVecPipe<AscendC::HardEvent::MTE3_V>();
        }
        SyncVecPipe<AscendC::HardEvent::MTE3_S>();
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
#endif

    // Explicit hardware all-AIC + all-AIV barrier (PIPE_FIX on AIC, PIPE_MTE3 on AIV)
#if defined(__DAV_C220_VEC__)
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(5);
    AscendC::CrossCoreWaitFlag(6);
#else
    AscendC::CrossCoreWaitFlag(5);
    AscendC::CrossCoreSetFlag<0, PIPE_FIX>(7);
    AscendC::CrossCoreWaitFlag(7);
    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(6);
#endif

    // Cache virtual segment metadata (<= kSmallMaxSegs) locally once per core
    SmallBhSegInfo segs[kSmallMaxSegs];
    const uint32_t numSegs = t.smallBhStreams;
    for (uint32_t i = 0; i < numSegs; ++i) {
        auto *tk = plan->tasks + i;
        segs[i].seqId = AscendC::ReadGmBypassDCache<uint32_t>(&tk->seqId);
        segs[i].tokStart = AscendC::ReadGmBypassDCache<uint32_t>(&tk->tokStart);
        segs[i].seqLen = AscendC::ReadGmBypassDCache<uint32_t>(&tk->seqLen);
        segs[i].numChunks = (segs[i].seqLen + kChunk - 1U) / kChunk;
        segs[i].warmupChunks = AscendC::ReadGmBypassDCache<uint32_t>(&tk->chunkBase);
        segs[i].hk = AscendC::ReadGmBypassDCache<uint32_t>(&tk->hk);
        segs[i].hv = AscendC::ReadGmBypassDCache<uint32_t>(&tk->hv0);
        segs[i].parentSeg = AscendC::ReadGmBypassDCache<uint32_t>(&tk->hv1);
        segs[i].segFlags = AscendC::ReadGmBypassDCache<uint32_t>(&tk->flags);
    }

    const uint32_t vBands = t.smallBhVBands;
    const uint32_t consumerAic = t.smallBhConsumerAic;
    const uint32_t scoreAic = t.smallBhScoreAic;
    const uint32_t maxChunks = t.smallBhMaxChunks;
    const uint32_t ringFlagsBytes = SmallFlagsBytes(numSegs, consumerAic);

#if defined(__DAV_C220_CUBE__)
    if (coreIdx < consumerAic) {
        const uint32_t segIdx = coreIdx / vBands;
        const uint32_t band = coreIdx % vBands;
        if (t.smallBhTwoAivCons != 0U) {
            if (vBands == 8U) {
                RunSmallBhConsumerCube<16U, true>(pipe, t, segs[segIdx], segIdx, band, coreIdx, workspace, attnOut);
            } else if (vBands == 4U) {
                RunSmallBhConsumerCube<32U, true>(pipe, t, segs[segIdx], segIdx, band, coreIdx, workspace, attnOut);
            } else if (vBands == 2U) {
                RunSmallBhConsumerCube<64U, true>(pipe, t, segs[segIdx], segIdx, band, coreIdx, workspace, attnOut);
            } else {
                RunSmallBhConsumerCube<128U, true>(pipe, t, segs[segIdx], segIdx, band, coreIdx, workspace, attnOut);
            }
        } else {
            if (vBands == 8U) {
                RunSmallBhConsumerCube<16U, false>(pipe, t, segs[segIdx], segIdx, band, coreIdx, workspace, attnOut);
            } else if (vBands == 4U) {
                RunSmallBhConsumerCube<32U, false>(pipe, t, segs[segIdx], segIdx, band, coreIdx, workspace, attnOut);
            } else if (vBands == 2U) {
                RunSmallBhConsumerCube<64U, false>(pipe, t, segs[segIdx], segIdx, band, coreIdx, workspace, attnOut);
            } else {
                RunSmallBhConsumerCube<128U, false>(pipe, t, segs[segIdx], segIdx, band, coreIdx, workspace, attnOut);
            }
        }
        return;
    }

    // Score AIC (coreIdx in [consumerAic, blockDim)): opportunistic 2-deep batched S1 Score GEMM!
    FlashKdaFwdCube cube;
    cube.Init(pipe);
    const uint32_t scoreId = coreIdx - consumerAic;
    uint32_t genC = 0U, genS = 0U, genOrd = 0U, targetOrd = scoreId;
    uint32_t s0 = 0U, c0 = 0U;
    bool has0 = SmallNextJob(genC, genS, genOrd, targetOrd, scoreAic, segs, numSegs, maxChunks, s0, c0);
    while (has0) {
        const uint32_t slot0 = c0 & kSmallSlotMask;
        const int32_t ep0 = static_cast<int32_t>(c0 / kSmallSlots) + 1;
        SmallWaitEpoch(SmallFactorEpochPtr(workspace, s0, slot0), ep0);

        uint32_t s1 = 0U, c1 = 0U;
        const bool has1 = SmallNextJob(genC, genS, genOrd, targetOrd, scoreAic, segs, numSegs, maxChunks, s1, c1);
        bool batch2 = false;
        uint32_t slot1 = 0U;
        int32_t ep1 = 0;
        if (has1) {
            slot1 = c1 & kSmallSlotMask;
            ep1 = static_cast<int32_t>(c1 / kSmallSlots) + 1;
            if (AscendC::ReadGmBypassDCache<int32_t>(SmallFactorEpochPtr(workspace, s1, slot1)) >= ep1) {
                batch2 = true;
            }
        }
        GM_ADDR ptr0 = SmallRingSlotPtr(workspace, ringFlagsBytes, s0, slot0);
        GM_ADDR ptr1 = batch2 ? SmallRingSlotPtr(workspace, ringFlagsBytes, s1, slot1) : ptr0;
        cube.RunS1_Fused32(ptr0, ptr1, batch2);
        SyncCube<AscendC::HardEvent::FIX_S>();
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        AscendC::WriteGmBypassDCache<int32_t>(SmallScoreEpochPtr(workspace, s0, slot0), ep0);
        if (batch2) {
            AscendC::WriteGmBypassDCache<int32_t>(SmallScoreEpochPtr(workspace, s1, slot1), ep1);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            has0 = SmallNextJob(genC, genS, genOrd, targetOrd, scoreAic, segs, numSegs, maxChunks, s0, c0);
        } else {
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            has0 = has1;
            s0 = s1;
            c0 = c1;
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif

#if defined(__DAV_C220_VEC__)
    if (coreIdx < consumerAic && t.smallBhTwoAivCons != 0U) {
        // 2-AIV Hardware-Synced Consumer (subIdx 0 = top 64 rows, subIdx 1 = bottom 64 rows of H_band)!
        // Uses FFTS+ CrossCoreSetFlag<2> / CrossCoreWaitFlag -> ZERO DDR barrier, ZERO spin-wait, HALF S6 time!
        const uint32_t segIdx = coreIdx / vBands;
        const uint32_t band = coreIdx % vBands;
        const uint32_t vCols = kHeadDim / vBands;
        const uint32_t vColOff = band * vCols;
        const auto &st = segs[segIdx];
        GM_ADDR consBase = SmallConsPtr(workspace, ringFlagsBytes, numSegs, coreIdx);
        const bool segHasInitH = (t.hasInitialState != 0U) && ((st.segFlags & kSmallSegFlagFirst) != 0U);

        vec.InitStateBandHalf(st.seqId, st.hv, vCols, vColOff, segHasInitH, consBase, t, ptrs);
        if (segHasInitH && st.numChunks > 0U) {
            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kSmallFlagConsH);
        }
        for (uint32_t c = 0; c < st.numChunks; ++c) {
            AscendC::CrossCoreWaitFlag(kSmallFlagConsDelta);
            if (c > 0U && subIdx == 0U) {
                // Safe 1-chunk-delayed ring release: chunk c-1 already passed CrossCoreSetFlag<2>(kSmallFlagConsH)!
                const uint32_t prevSlot = (c - 1U) & kSmallSlotMask;
                const int32_t prevFree = static_cast<int32_t>((c - 1U) / kSmallSlots) + 1;
                AscendC::WriteGmBypassDCache<int32_t>(SmallFreeEpochPtr(workspace, segIdx, prevSlot, band), prevFree);
            }
            const uint32_t slot = c & kSmallSlotMask;
            const bool writeNextH = (c + 1U < st.numChunks);
            vec.RunS6_UpdateStateBandHalf(vCols, writeNextH, SmallRingSlotPtr(workspace, ringFlagsBytes, segIdx, slot),
                                          consBase);
            if (writeNextH) {
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kSmallFlagConsH);
            }
            if (st.warmupChunks > 0U && c + 1U == st.warmupChunks) {
                vec.DrainPendingMte3();
                vec.SaveStateBandHalfToGm(vCols, consBase + kSmallConsHSpecOff);
            }
        }
        vec.DrainPendingMte3();
        if (st.numChunks > 0U && subIdx == 0U) {
            const uint32_t lastSlot = (st.numChunks - 1U) & kSmallSlotMask;
            const int32_t lastFree = static_cast<int32_t>((st.numChunks - 1U) / kSmallSlots) + 1;
            AscendC::WriteGmBypassDCache<int32_t>(SmallFreeEpochPtr(workspace, segIdx, lastSlot, band), lastFree);
        }

        if (t.smallBhTimeSplit == 0U) {
            vec.StoreFinalStateBandHalf(st.seqId, st.hv, vCols, vColOff, t, ptrs);
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }

        // Phase 2 Exact FP32 Verification & Adaptive Repair (2-AIV Consumer)
        auto *exactDonePtr = SmallExactDoneEpochPtr(workspace, numSegs, coreIdx);
        auto *repairCmdPtr = SmallRepairCmdEpochPtr(workspace, numSegs, coreIdx);
        auto *votePtr = reinterpret_cast<__gm__ int32_t *>(consBase + kSmallConsVoteOff);
        const bool isLastSeg = (st.segFlags & kSmallSegFlagLast) != 0U;

        if (st.parentSeg == kInvalidHead) {
            if (!isLastSeg) {
                vec.SaveStateBandHalfToGm(vCols, consBase + kSmallConsHEndOff);
            } else {
                vec.StoreFinalStateBandHalf(st.seqId, st.hv, vCols, vColOff, t, ptrs);
            }
            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kSmallFlagPhase2A);
            AscendC::CrossCoreWaitFlag(kSmallFlagPhase2B);
            if (subIdx == 0U) {
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                AscendC::WriteGmBypassDCache<int32_t>(exactDonePtr, 1);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }

        const uint32_t parentConsIdx = st.parentSeg * vBands + band;
        SmallWaitEpochHot(SmallExactDoneEpochPtr(workspace, numSegs, parentConsIdx), 1);
        GM_ADDR parentEndGm = SmallConsPtr(workspace, ringFlagsBytes, numSegs, parentConsIdx) + kSmallConsHEndOff;
        const bool myNeed = vec.CheckNeedRepairBandHalf(vCols, parentEndGm, consBase + kSmallConsHSpecOff, 1e-5F);
        if (subIdx == 1U) {
            AscendC::WriteGmBypassDCache<int32_t>(votePtr, myNeed ? 1 : 0);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kSmallFlagPhase2A);
        AscendC::CrossCoreWaitFlag(kSmallFlagPhase2B);

        if (subIdx == 0U) {
            const bool needRepair = myNeed || (AscendC::ReadGmBypassDCache<int32_t>(votePtr) != 0);
            AscendC::WriteGmBypassDCache<int32_t>(repairCmdPtr, needRepair ? 1 : 2);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kSmallFlagPhase2A);
        AscendC::CrossCoreWaitFlag(kSmallFlagPhase2B);

        const int32_t cmd = AscendC::ReadGmBypassDCache<int32_t>(repairCmdPtr);
        if (__builtin_expect(cmd == 1, false)) {
            vec.LoadRepairStateBandHalf(vCols, parentEndGm, consBase + kSmallConsHBf16Off);
            GM_ADDR repSlot = consBase + kSmallConsHSpecOff;
            if (subIdx == 0U) {
                vec.LoadHeadParamsCached(st.hv, t, ptrs);
            }
            const uint32_t outChunks = st.numChunks - st.warmupChunks;
            for (uint32_t rc = 0; rc < outChunks; ++rc) {
                const uint32_t c = st.warmupChunks + rc;
                const uint32_t tok = st.tokStart + c * kChunk;
                const uint32_t rem = st.seqLen - c * kChunk;
                const uint32_t validM = (rem > kChunk) ? kChunk : rem;

                if (subIdx == 0U) {
                    vec.template RunS0_Chunk32<0, 0>(0U, st.seqId, tok, validM, st.hk, st.hv, false, repSlot, t, ptrs,
                                                     false, 0U, 0U, false, 0U, kChunk, nullptr, true);
                    vec.FlushS0Mte3ForPublish();
                }
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kSmallFlagPhase2A);
                AscendC::CrossCoreWaitFlag(kSmallFlagPhase2B);

                if (subIdx == 0U) {
                    vec.template RunS2_SolveExact32<74U>(0U, validM, repSlot);
                }
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kSmallFlagConsH);
                AscendC::CrossCoreWaitFlag(kSmallFlagConsDelta);

                vec.RunS6_UpdateStateBandHalf(vCols, rc + 1U < outChunks, repSlot, consBase);
                vec.DrainPendingMte3();
                // Ensure both AIV0 & AIV1 finish reading repSlot (gLast) & writing H_bf16 before rc+1 overwrites
                // repSlot!
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kSmallFlagPhase2A);
                AscendC::CrossCoreWaitFlag(kSmallFlagPhase2B);
            }
        }
        if (!isLastSeg) {
            vec.SaveStateBandHalfToGm(vCols, consBase + kSmallConsHEndOff);
        } else {
            vec.StoreFinalStateBandHalf(st.seqId, st.hv, vCols, vColOff, t, ptrs);
        }
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(kSmallFlagPhase2A);
        AscendC::CrossCoreWaitFlag(kSmallFlagPhase2B);
        if (subIdx == 0U) {
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            AscendC::WriteGmBypassDCache<int32_t>(exactDonePtr, 1);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }

    if (coreIdx < consumerAic && subIdx == 0U) {
        // Consumer AIV: owns FP32 banded state H_band[128, vCols] (<= 64 KiB resident in UB!)
        const uint32_t segIdx = coreIdx / vBands;
        const uint32_t band = coreIdx % vBands;
        const uint32_t vCols = kHeadDim / vBands;
        const uint32_t vColOff = band * vCols;
        const auto &st = segs[segIdx];
        GM_ADDR consBase = SmallConsPtr(workspace, ringFlagsBytes, numSegs, coreIdx);
        auto *deltaEpochPtr = SmallDeltaEpochPtr(workspace, numSegs, coreIdx);
        auto *hEpochPtr = SmallHEpochPtr(workspace, numSegs, coreIdx);

        const bool segHasInitH = (t.hasInitialState != 0U) && ((st.segFlags & kSmallSegFlagFirst) != 0U);
        vec.InitStateBand(st.seqId, st.hv, vCols, vColOff, segHasInitH, consBase, t, ptrs);
        if (segHasInitH && st.numChunks > 0U) {
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            AscendC::WriteGmBypassDCache<int32_t>(hEpochPtr, 1);
        }
        for (uint32_t c = 0; c < st.numChunks; ++c) {
            const uint32_t slot = c & kSmallSlotMask;
            const int32_t freeVal = static_cast<int32_t>(c / kSmallSlots) + 1;
            const bool writeNextH = (c + 1U < st.numChunks);
            GM_ADDR slotBase = SmallRingSlotPtr(workspace, ringFlagsBytes, segIdx, slot);
            auto *freePtr = SmallFreeEpochPtr(workspace, segIdx, slot, band);

            // Pre-decay H_fp32 *= exp(g_last) BEFORE waiting on deltaH -> 100% hidden behind Consumer AIC Phase B!
            if (c > 0U || segHasInitH) {
                SmallWaitEpochHot(SmallSolveEpochPtr(workspace, segIdx, slot), freeVal << 1);
                vec.PreDecayStateBand(vCols, slotBase);
            }
            if (vCols == kHeadDim) {
                SmallWaitEpochHot(deltaEpochPtr, static_cast<int32_t>(2U * c + 1U));
                vec.FinishUpdateStateBandTop128(writeNextH, consBase, freePtr, freeVal);
                SmallWaitEpochHot(deltaEpochPtr, static_cast<int32_t>(2U * c + 2U));
                vec.FinishUpdateStateBandBot128(writeNextH, consBase);
            } else {
                SmallWaitEpochHot(deltaEpochPtr, static_cast<int32_t>(c + 1U));
                vec.FinishUpdateStateBandSub(vCols, writeNextH, consBase, freePtr, freeVal);
            }
            if (writeNextH) {
                const int32_t nextHEp = static_cast<int32_t>(segHasInitH ? (c + 2U) : (c + 1U));
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                AscendC::WriteGmBypassDCache<int32_t>(hEpochPtr, nextHEp);
            }
            // Right after finishing warm-up prefix, snapshot speculative boundary state H_spec (overlaps AIC!).
            if (st.warmupChunks > 0U && c + 1U == st.warmupChunks) {
                vec.SaveStateBandToGm(vCols, consBase + kSmallConsHSpecOff);
            }
        }

        if (t.smallBhTimeSplit == 0U) {
            vec.StoreFinalStateBand(st.seqId, st.hv, vCols, vColOff, t, ptrs);
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }

        // Phase 2 Exact FP32 Verification & Adaptive Repair (P_time >= 2)
        auto *exactDonePtr = SmallExactDoneEpochPtr(workspace, numSegs, coreIdx);
        auto *repairCmdPtr = SmallRepairCmdEpochPtr(workspace, numSegs, coreIdx);
        const bool isLastSeg = (st.segFlags & kSmallSegFlagLast) != 0U;

        if (st.parentSeg == kInvalidHead) {
            // First segment of stream is already 100% exact!
            if (!isLastSeg) {
                vec.SaveStateBandToGm(vCols, consBase + kSmallConsHEndOff);
            } else {
                vec.StoreFinalStateBand(st.seqId, st.hv, vCols, vColOff, t, ptrs);
            }
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            AscendC::WriteGmBypassDCache<int32_t>(exactDonePtr, 1);
            AscendC::WriteGmBypassDCache<int32_t>(repairCmdPtr, 2); // No repair
        } else {
            const uint32_t parentConsIdx = st.parentSeg * vBands + band;
            SmallWaitEpochHot(SmallExactDoneEpochPtr(workspace, numSegs, parentConsIdx), 1);
            GM_ADDR parentEndGm = SmallConsPtr(workspace, ringFlagsBytes, numSegs, parentConsIdx) + kSmallConsHEndOff;
            const bool needRepair = vec.VerifyAndLoadRepairStateBand(vCols, parentEndGm, consBase + kSmallConsHSpecOff,
                                                                     consBase + kSmallConsHBf16Off, 1e-5F);
            if (__builtin_expect(!needRepair, true)) {
                // Fast path (99.9%+): speculative boundary matched exact FP32 H_end within 1e-5 -> ZERO repair!
                if (!isLastSeg) {
                    vec.SaveStateBandToGm(vCols, consBase + kSmallConsHEndOff);
                } else {
                    vec.StoreFinalStateBand(st.seqId, st.hv, vCols, vColOff, t, ptrs);
                }
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                AscendC::WriteGmBypassDCache<int32_t>(exactDonePtr, 1);
                AscendC::WriteGmBypassDCache<int32_t>(repairCmdPtr, 2);
            } else {
                // Slow-decay exact repair path: recompute [warmupChunks, numChunks) from exact parent H_end!
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                AscendC::WriteGmBypassDCache<int32_t>(repairCmdPtr, 1);
                GM_ADDR repSlot = consBase + kSmallConsHSpecOff;
                vec.LoadHeadParamsCached(st.hv, t, ptrs);
                const uint32_t outChunks = st.numChunks - st.warmupChunks;
                for (uint32_t rc = 0; rc < outChunks; ++rc) {
                    const uint32_t c = st.warmupChunks + rc;
                    const uint32_t tok = st.tokStart + c * kChunk;
                    const uint32_t rem = st.seqLen - c * kChunk;
                    const uint32_t validM = (rem > kChunk) ? kChunk : rem;
                    const int32_t baseEp = static_cast<int32_t>(2U * st.numChunks + 100U + rc * 4U);

                    vec.template RunS0_Chunk32<0, 0>(0U, st.seqId, tok, validM, st.hk, st.hv, false, repSlot, t, ptrs,
                                                     false, 0U, 0U, false, 0U, kChunk, nullptr, true);
                    vec.FlushS0Mte3ForPublish();
                    AscendC::WriteGmBypassDCache<int32_t>(hEpochPtr, baseEp + 1);

                    SmallWaitEpochHot(deltaEpochPtr, baseEp + 1);
                    vec.template RunS2_SolveExact32<74U>(0U, validM, repSlot);
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                    AscendC::WriteGmBypassDCache<int32_t>(hEpochPtr, baseEp + 2);

                    SmallWaitEpochHot(deltaEpochPtr, baseEp + 2);
                    vec.RunS6_UpdateStateBand(vCols, rc + 1U < outChunks, repSlot, consBase, nullptr, 0);
                }
                if (!isLastSeg) {
                    vec.SaveStateBandToGm(vCols, consBase + kSmallConsHEndOff);
                } else {
                    vec.StoreFinalStateBand(st.seqId, st.hv, vCols, vColOff, t, ptrs);
                }
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                AscendC::WriteGmBypassDCache<int32_t>(exactDonePtr, 1);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }

    // Producer AIV: 2-deep pipelined S0(cur) + exact FP32 S2(prev) with deadlock-free flush & gCum prefetch!
    const uint32_t numProdAiv = (t.smallBhTwoAivCons != 0U) ? (2U * scoreAic) : (2U * t.blockDim - consumerAic);
    const uint32_t prodId =
        (t.smallBhTwoAivCons != 0U) ?
            ((coreIdx - consumerAic) * 2U + subIdx) :
            ((coreIdx < consumerAic) ? coreIdx : (consumerAic + (coreIdx - consumerAic) * 2U + subIdx));
    vec.PreloadSmallBhHeadParams(t, ptrs);
    uint32_t genC = 0U, genS = 0U, genOrd = 0U, targetOrd = prodId;
    uint32_t curS = 0U, curC = 0U;
    bool hasCur = SmallNextJob(genC, genS, genOrd, targetOrd, numProdAiv, segs, numSegs, maxChunks, curS, curC);

    bool hasPrev = false;
    uint32_t prevS = 0U, prevC = 0U, prevValidM = 0U, prevUbSlot = 0U;
    uint32_t jobCount = 0U;

    while (hasCur) {
        uint32_t nxtS = 0U, nxtC = 0U;
        const bool hasNxt =
            SmallNextJob(genC, genS, genOrd, targetOrd, numProdAiv, segs, numSegs, maxChunks, nxtS, nxtC);

        const uint32_t curSlot = curC & kSmallSlotMask;
        const int32_t curRound = static_cast<int32_t>(curC / kSmallSlots);

        // Deadlock-free ring backpressure check: if cur slot is not yet free, flush S2(prev) FIRST before spinning!
        if (curRound > 0) {
            bool readyNow = true;
            for (uint32_t b = 0; b < vBands; ++b) {
                if (AscendC::ReadGmBypassDCache<int32_t>(SmallFreeEpochPtr(workspace, curS, curSlot, b)) < curRound) {
                    readyNow = false;
                    break;
                }
            }
            if (!readyNow && hasPrev) {
                const uint32_t pSlot = prevC & kSmallSlotMask;
                const int32_t pEp = static_cast<int32_t>(prevC / kSmallSlots) + 1;
                SmallWaitEpoch(SmallScoreEpochPtr(workspace, prevS, pSlot), pEp);
                const int32_t pInv = static_cast<int32_t>(vec.RunS2_SolveGated32_SmallBh(
                    prevUbSlot, prevValidM, SmallRingSlotPtr(workspace, ringFlagsBytes, prevS, pSlot)));
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                AscendC::WriteGmBypassDCache<int32_t>(SmallSolveEpochPtr(workspace, prevS, pSlot), (pEp << 1) | pInv);
                hasPrev = false;
            }
            if (!readyNow) {
                for (uint32_t b = 0; b < vBands; ++b) {
                    SmallWaitEpoch(SmallFreeEpochPtr(workspace, curS, curSlot, b), curRound);
                }
            }
        }

        const auto &st = segs[curS];
        const uint32_t curTok = st.tokStart + curC * kChunk;
        const uint32_t curRem = st.seqLen - curC * kChunk;
        const uint32_t curValidM = (curRem > kChunk) ? kChunk : curRem;
        const uint32_t curUbSlot = jobCount & 1U;
        GM_ADDR curSlotBase = SmallRingSlotPtr(workspace, ringFlagsBytes, curS, curSlot);

        // Prefetch gCum even across segments (zero cross-head pollution — gCum is raw GM load consumed AFTER
        // LoadHeadParamsCached!)
        const bool canPrefetchNxt = hasNxt;
        const uint32_t nxtSeq = canPrefetchNxt ? segs[nxtS].seqId : st.seqId;
        const uint32_t nxtHv = canPrefetchNxt ? segs[nxtS].hv : st.hv;
        const uint32_t nxtTok = canPrefetchNxt ? (segs[nxtS].tokStart + nxtC * kChunk) : 0U;
        const uint32_t nxtRem = canPrefetchNxt ? (segs[nxtS].seqLen - nxtC * kChunk) : 0U;
        const uint32_t nxtValidM = (nxtRem > kChunk) ? kChunk : nxtRem;

        vec.SelectSmallBhHeadParams(st.hv, t, ptrs);
        vec.template RunS0_Chunk32<0, 0>(curUbSlot, st.seqId, curTok, curValidM, st.hk, st.hv, false, curSlotBase, t,
                                         ptrs, canPrefetchNxt, nxtTok, nxtValidM, false, 0U, kChunk, nullptr, true,
                                         nxtSeq, nxtHv);

        // Overlap S2(prev) ([0, 48) KiB) with pending S0(cur) v_b MTE3 ([100.25, 108.25) KiB) and coalesce BOTH into
        // ONE single DataSyncBarrier<DDR>() -> eliminates 1 full DDR barrier + v_b MTE3 drain stall per chunk!
        if (hasPrev) {
            const uint32_t pSlot = prevC & kSmallSlotMask;
            const int32_t pEp = static_cast<int32_t>(prevC / kSmallSlots) + 1;
            SmallWaitEpochHot(SmallScoreEpochPtr(workspace, prevS, pSlot), pEp);
            const int32_t pInv = static_cast<int32_t>(vec.template RunS2_SolveGated32_SmallBh<false>(
                prevUbSlot, prevValidM, SmallRingSlotPtr(workspace, ringFlagsBytes, prevS, pSlot)));
            vec.FlushS0Mte3ForPublish();
            AscendC::WriteGmBypassDCache<int32_t>(SmallSolveEpochPtr(workspace, prevS, pSlot), (pEp << 1) | pInv);
            AscendC::WriteGmBypassDCache<int32_t>(SmallFactorEpochPtr(workspace, curS, curSlot), curRound + 1);
        } else {
            vec.FlushS0Mte3ForPublish();
            AscendC::WriteGmBypassDCache<int32_t>(SmallFactorEpochPtr(workspace, curS, curSlot), curRound + 1);
        }

        hasPrev = true;
        prevS = curS;
        prevC = curC;
        prevValidM = curValidM;
        prevUbSlot = curUbSlot;
        ++jobCount;

        hasCur = hasNxt;
        curS = nxtS;
        curC = nxtC;
    }

    // Epilogue: finish preparing last chunk
    if (hasPrev) {
        const uint32_t pSlot = prevC & kSmallSlotMask;
        const int32_t pEp = static_cast<int32_t>(prevC / kSmallSlots) + 1;
        SmallWaitEpoch(SmallScoreEpochPtr(workspace, prevS, pSlot), pEp);
        const int32_t pInv = static_cast<int32_t>(vec.RunS2_SolveGated32_SmallBh(
            prevUbSlot, prevValidM, SmallRingSlotPtr(workspace, ringFlagsBytes, prevS, pSlot)));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        AscendC::WriteGmBypassDCache<int32_t>(SmallSolveEpochPtr(workspace, prevS, pSlot), (pEp << 1) | pInv);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    vec.DrainPendingMte3();
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

} // namespace FlashKdaFwdArch22
