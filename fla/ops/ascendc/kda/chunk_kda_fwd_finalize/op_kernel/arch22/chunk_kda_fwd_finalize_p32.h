/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 *
 * KDA C64 Finalize P32 (A2/A3, arch22) engine.
 *
 * Frozen math (STAGE_CONTRACT.md):
 *   O32 = qg_scaled @ h_entry + Aqk @ Vnew      (all FP32 operands, HF32 off)
 *   attn_out = cast_RNE_to_input_dtype(O32)
 * qg_scaled/Aqk already carry scale; h_entry is the pre-update chunk snapshot.
 *
 * Main path per V64 work (FINALIZE_DESIGN.md v2):
 *   C = 0
 *   for each K64 packet: C += Qscaled[M,64] @ H[64,64]   (first packet InitC=true)
 *   C += Aqk[M,64] @ Vnew[64,64]                          (InitC=false, same L0C)
 *   Wait RESULT_FREE[slot] (cross-core, first overwrite included)
 *   Fixpipe FP32 -> GM result slot, Set RESULT_READY[slot]
 * Two AIVs read owned 32-column halves, cast once (CAST_RINT) and store with the
 * real output strides, then jointly release RESULT_FREE[slot].
 *
 * Workspace (unique RAW coordinate system, STAGE_CONTRACT.md section 6):
 *   RAW = kernel workspace argument; U0 = align256(systemBytes) carried in tiling;
 *   base = RAW + U0; per-core result region = base + core*32768; two 16KiB slots
 *   selected by generation%2 (NOT work%2).
 */
#pragma once

#include "kernel_operator.h"
#include "../chunk_kda_fwd_finalize_struct.h"

namespace KdaFinalize::SmallP32 {

using namespace AscendC;

constexpr uint32_t kRows = 64;
constexpr uint32_t kTile = 64;
constexpr uint32_t kPacketFloats = kTile * kTile;                    // 4096 floats
constexpr uint32_t kPacketBytes = kPacketFloats * sizeof(float);     // 16 KiB
constexpr uint32_t kPacketSlotBytes = 2 * kPacketBytes;              // 32 KiB (A+B)
constexpr uint32_t kResultBytes = kPacketBytes;                      // 16 KiB per GM slot
constexpr uint32_t kPerCoreBytes = 2 * kResultBytes;                 // 32 KiB per core
constexpr uint32_t kPairPerCoreBytes = 4 * kResultBytes;             // 64 KiB per core
constexpr uint32_t kAivInBytes = kRows * 32 * sizeof(float);         // 8 KiB (64x32 FP32)

// L1 arena layout constants. Every load site derives its byte offset from
// these so the allocation, the offsets and the access ranges stay consistent.
constexpr uint32_t kQResidentSlices = 4;                             // K <= 256 -> <= 4
constexpr uint32_t kQResidentBytes = kQResidentSlices * kPacketBytes;  // 64 KiB
constexpr uint32_t kAqkBytes = kPacketBytes;                           // 16 KiB
constexpr uint32_t kVnewBytes = kPacketBytes;                          // 16 KiB

// V-split arena: two streaming packet banks [0,64K), then Aqk, then Vnew.
constexpr uint32_t kPktBankBase = 0;
constexpr uint32_t kAqkOff = kPktBankBase + 2 * kPacketSlotBytes;     // 65536
constexpr uint32_t kVSplitVnewOff = kAqkOff + kAqkBytes;              // 81920
constexpr uint32_t kVSplitArenaBytes = kVSplitVnewOff + kVnewBytes;   // 98304

// Head-only arena: resident Q slices [0,64K), Aqk, two H packet banks, Vnew.
constexpr uint32_t kHOPktBankBase = kQResidentBytes + kAqkBytes;      // 81920
constexpr uint32_t kHOVnewOff = kHOPktBankBase + 2 * kPacketSlotBytes;  // 147456
constexpr uint32_t kHOArenaBytes = kHOVnewOff + kVnewBytes;           // 163840

static_assert(kVSplitArenaBytes == 98304u,
              "V-split L1 arena must cover both packet banks, Aqk and Vnew");
static_assert(kHOArenaBytes == 163840u,
              "head-only L1 arena must cover Q resident, Aqk, H banks and Vnew");
static_assert(kAqkOff + kAqkBytes == kVSplitVnewOff,
              "Aqk region ends where V-split Vnew begins");
static_assert(kQResidentBytes + kAqkBytes == kHOPktBankBase,
              "head-only packet banks start after Q resident and Aqk");
constexpr uint16_t kReadyFlag[2] = {0, 1};
constexpr uint16_t kFreeFlag[2] = {2, 3};

struct P32Tiling {
    uint32_t batch = 0;
    uint32_t seqNum = 0;
    uint32_t heads = 0;
    uint32_t seqLen = 0;
    uint32_t totalChunks = 0;
    uint32_t usedCoreNum = 0;
    uint32_t keyDim = 0;
    uint32_t valueDim = 0;
    uint32_t valueTiles = 0;
    bool outputSequenceMajor = false;
    bool stateVFirst = false;
    bool pairMode = false;
    bool headOnly = false;
    bool isVarLen = false;
    GM_ADDR cuSeqlens = nullptr;
    GM_ADDR chunkIndices = nullptr;
    uint64_t workspaceOffset = 0;
    // Probe-only delay knobs (zero in production tiling): aiv1Delay busy-waits
    // lane 1 after the ready wait; staggerFix busy-waits between the two pair
    // Fixpipes. Used to prove both-AIV release and single-pair publication.
    uint32_t aiv1Delay = 0;
    uint32_t staggerFix = 0;
};

// One V64 work: unique (chunk, head, vtile). V-split mapping (design section 2).
struct Work {
    uint32_t vt = 0;
    uint32_t head = 0;
    uint32_t flat = 0;
    uint32_t batch = 0;
    uint32_t chunk = 0;
    uint32_t tokenBegin = 0;
    uint32_t rows = 0;
    uint32_t mp = 0;   // ceil(rows/16)*16
    uint32_t n = 0;    // valid columns of this V tile, <= 64
    uint64_t qOff = 0;
    uint64_t aqkOff = 0;
    uint64_t vOff = 0;
    uint64_t hOff = 0;
    uint64_t outOff = 0;
    uint32_t outRowStride = 0;

    __aicore__ Work(const P32Tiling &t, uint32_t id)
    {
        vt = id % t.valueTiles;
        head = (id / t.valueTiles) % t.heads;
        flat = id / (t.valueTiles * t.heads);
        batch = t.isVarLen ? 0 : flat / t.totalChunks;
        chunk = t.isVarLen ? flat : flat % t.totalChunks;
        if (t.isVarLen) {
            const __gm__ int64_t *cu = reinterpret_cast<const __gm__ int64_t *>(t.cuSeqlens);
            const __gm__ int64_t *indices = reinterpret_cast<const __gm__ int64_t *>(t.chunkIndices);
            uint32_t seq = 0;
            uint32_t localChunk = 0;
            if (indices != nullptr) {
                const uint64_t index = static_cast<uint64_t>(flat) * 2;
                seq = static_cast<uint32_t>(indices[index]);
                localChunk = static_cast<uint32_t>(indices[index + 1]);
            } else {
                uint32_t prefix = 0;
                for (uint32_t i = 0; i < t.seqNum; ++i) {
                    const uint32_t length = static_cast<uint32_t>(cu[i + 1] - cu[i]);
                    const uint32_t count = (length + kRows - 1) / kRows;
                    if (flat < prefix + count) {
                        seq = i;
                        localChunk = flat - prefix;
                        break;
                    }
                    prefix += count;
                }
            }
            tokenBegin = static_cast<uint32_t>(cu[seq]) + localChunk * kRows;
            rows = static_cast<uint32_t>(cu[seq + 1]) - tokenBegin;
        } else {
            tokenBegin = chunk * kRows;
            rows = t.seqLen - tokenBegin;
        }
        if (rows > kRows) {
            rows = kRows;
        }
        mp = (rows + 15) / 16 * 16;
        n = t.valueDim - vt * kTile;
        if (n > kTile) {
            n = kTile;
        }
        const uint64_t token =
            (static_cast<uint64_t>(batch) * t.heads + head) * t.seqLen + tokenBegin;
        qOff = token * t.keyDim;
        aqkOff = token * kRows;
        vOff = token * t.valueDim + static_cast<uint64_t>(vt) * kTile;
        hOff = ((static_cast<uint64_t>(batch) * t.totalChunks + chunk) * t.heads + head) *
               t.keyDim * t.valueDim;
        hOff += t.stateVFirst ? static_cast<uint64_t>(vt) * kTile * t.keyDim
                              : static_cast<uint64_t>(vt) * kTile;
        outOff = t.outputSequenceMajor
                     ? ((static_cast<uint64_t>(batch) * t.seqLen + tokenBegin) * t.heads + head) *
                           t.valueDim
                     : token * t.valueDim;
        outOff += static_cast<uint64_t>(vt) * kTile;
        outRowStride = t.outputSequenceMajor ? t.heads * t.valueDim : t.valueDim;
    }

    // Re-resolve the V tile (head-only inner loop).
    __aicore__ void SetVt(uint32_t tile, const P32Tiling &t)
    {
        vt = tile;
        n = t.valueDim - vt * kTile;
        if (n > kTile) {
            n = kTile;
        }
        vOff = ((static_cast<uint64_t>(batch) * t.heads + head) * t.seqLen +
                tokenBegin) *
                   t.valueDim +
               static_cast<uint64_t>(vt) * kTile;
        hOff = ((static_cast<uint64_t>(batch) * t.totalChunks + chunk) * t.heads + head) *
               t.keyDim * t.valueDim;
        hOff += t.stateVFirst ? static_cast<uint64_t>(vt) * kTile * t.keyDim
                              : static_cast<uint64_t>(vt) * kTile;
        outOff = ((t.outputSequenceMajor
                       ? (static_cast<uint64_t>(batch) * t.seqLen + tokenBegin) * t.heads + head
                       : (static_cast<uint64_t>(batch) * t.heads + head) * t.seqLen +
                             tokenBegin) *
                  t.valueDim) +
                 static_cast<uint64_t>(vt) * kTile;
    }
};

// FP32 packet Cube: 64x64 packets, full K reduction retained in one L0C bank.
// Structure adapted from the validated FwdH P32 packet engine (fwdh256/cube.h):
// double-buffered L1 packets, dynamic local events, MMAD retirement only waited
// on bank reuse, HF32 disabled. Every event is allocated dynamically; no
// hard-coded 0/1 IDs are reused across directions.
class FinalizeCube {
    TPipe &pipe_;
    // Single L1 arena covering every region the selected mapping touches:
    //   V-split (96 KiB):  packet banks [0,64K), Aqk [64K,80K), Vnew [80K,96K)
    //   head-only (160 KiB): Q resident [0,64K), Aqk [64K,80K),
    //              H packet banks [80K,112K)/[112K,144K), Vnew [144K,160K)
    // The allocation uses the per-mode arena constants above, not a fixed
    // size; the static_asserts pin the region arithmetic.
    TBuf<TPosition::A1> l1_;
    TBuf<TPosition::A2> a_;
    TBuf<TPosition::B2> b_;
    TBuf<TPosition::CO1> c_;
    event_t l1Free_[2], l1Ready_[2], avFree_, avReady_, vnFree_, vnReady_;
    event_t abFree_[2], abReady_[2], cFree_[2], cReady_[2];
    bool headOnly_ = false;
    // V-first B-load candidate selector (probe only; 0 = production current):
    // 1 = channelSize/kExtension follow n; 2 = enTranspose off.
    uint32_t bLoadMode_ = 0;

    __aicore__ inline void ZeroL1(LocalTensor<float> dst, uint32_t blockCount)
    {
        // repeatTimes counts 32 B blocks per iteration: (1, N, 0) fills one
        // block per iteration over N consecutive blocks = the whole region.
        InitConstValueParams<float> zero(1, blockCount, 0, 0.f);
        InitConstValue(dst, zero);
        PipeBarrier<PIPE_MTE2>();
    }

    __aicore__ inline LocalTensor<float> L1At(uint32_t byteOff)
    {
        return l1_.Get<float>()[byteOff / sizeof(float)];
    }
    __aicore__ inline uint32_t PktOff(uint32_t slot) const
    {
        return (headOnly_ ? kHOPktBankBase : kPktBankBase) + slot * kPacketSlotBytes;
    }
    __aicore__ inline uint32_t AqkOff() const
    {
        return kAqkOff;
    }
    __aicore__ inline uint32_t VnewOff() const
    {
        return headOnly_ ? kHOVnewOff : kVSplitVnewOff;
    }
    __aicore__ inline uint32_t QResOff(uint32_t slice) const
    {
        // slice = K64 packet index; each resident Q slice occupies 16 KiB.
        // The host qualification caps K at 256, so slice < kQResidentSlices.
        return slice * kPacketBytes;
    }

public:
    // QH packet (V-split): A = Qscaled[M,64] slice at k0, B = H[64,n] tile.
    // bTrans: K-first state reads physical rows k (stride V); V-first state reads
    // physical rows v (stride K) so the same transpose load yields L0B for B[k,v].
    __aicore__ inline void LoadPacket(GM_ADDR ap, GM_ADDR bp, uint32_t as, uint32_t bs,
                                      uint32_t mp, uint32_t validM, uint32_t validK,
                                      uint32_t nB, uint64_t offA, uint64_t offB,
                                      bool bTrans, uint32_t slot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[slot]);
        auto al = L1At(PktOff(slot));
        auto bl = al[kPacketFloats];
        if (validM != mp || validK != kTile || nB != kTile) {
            ZeroL1(al, kPacketSlotBytes / 32);
        }
        GlobalTensor<float> ag, bg;
        ag.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ap));
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bp));
        Nd2NzParams cp{};
        cp.ndNum = 1;
        cp.dstNzNStride = 1;
        cp.nValue = validM;
        // Real reads only: fetch exactly validK columns. The zero-fill above
        // covers the padded columns (validK..63) when this is a K tail packet,
        // keeping the L0A LoadData2D's full 64-wide NZ C0 stride (mp) intact.
        // The MMAD always runs k=64, so the zero padding columns multiply the
        // B tile's zero-filled K-tail rows; no out-of-range read is needed and
        // none is performed. "Padding times zero" is never used to justify a
        // read: the padding is written on chip, not read from GM.
        cp.dValue = validK;
        cp.srcDValue = as;
        cp.dstNzC0Stride = mp;
        DataCopy(al, ag[offA], cp);
        // B: K-first copies k rows (64) with only the valid n columns into a
        // 64-wide NZ C0 (in-bounds; the zero-fill covers columns n..63).
        // V-first copies physical rows v (full K contiguous, n rows for the
        // V tile) so the same transpose load yields L0B for B[k,v]. The MMAD
        // always runs n=64 and the AIV stores only the valid columns.
        cp.nValue = bTrans ? nB : validK;
        cp.dValue = bTrans ? (validK < kTile ? validK : kTile) : nB;
        cp.srcDValue = bs;
        cp.dstNzC0Stride = kTile;
        DataCopy(bl, bg[offB], cp);
        SetFlag<HardEvent::MTE2_MTE1>(l1Ready_[slot]);
    }

public:
    // Probe accessors: isolate development only; production path above.
    __aicore__ inline LocalTensor<float> PacketA(uint32_t slot)
    {
        return L1At(PktOff(slot));
    }
    __aicore__ inline LocalTensor<float> PacketB(uint32_t slot)
    {
        return PacketA(slot)[kPacketFloats];
    }
    __aicore__ inline LocalTensor<float> AvA()
    {
        return L1At(AqkOff());
    }
    __aicore__ inline LocalTensor<float> AvB()
    {
        return L1At(VnewOff());
    }
    __aicore__ inline void WaitPacketReady(uint32_t slot)
    {
        WaitFlag<HardEvent::MTE2_MTE1>(l1Ready_[slot]);
    }
    __aicore__ inline void WaitAvReady()
    {
        WaitFlag<HardEvent::MTE2_MTE1>(avReady_);
    }

    __aicore__ explicit FinalizeCube(TPipe &pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(bool headOnly)
    {
        headOnly_ = headOnly;
        pipe_.InitBuffer(l1_, headOnly ? kHOArenaBytes : kVSplitArenaBytes);
        pipe_.InitBuffer(a_, 2 * kPacketBytes);
        pipe_.InitBuffer(b_, 2 * kPacketBytes);
        pipe_.InitBuffer(c_, 2 * kPacketBytes);
        SetHF32Mode(false);
        for (uint32_t i = 0; i < 2; ++i) {
            l1Free_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
            l1Ready_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
            abFree_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_MTE1>());
            abReady_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_M>());
            cFree_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::FIX_M>());
            cReady_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_FIX>());
            SetFlag<HardEvent::MTE1_MTE2>(l1Free_[i]);
            SetFlag<HardEvent::M_MTE1>(abFree_[i]);
            SetFlag<HardEvent::FIX_M>(cFree_[i]);
        }
        avFree_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
        avReady_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
        SetFlag<HardEvent::MTE1_MTE2>(avFree_);
        vnFree_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
        vnReady_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
        SetFlag<HardEvent::MTE1_MTE2>(vnFree_);
    }

    // Aqk/Vnew prefetch into their own L1 regions; issued before the QH packet
    // loop so the AV operands ride along with the critical K packets. Padding
    // rows beyond validM are zero-filled (must not read the next chunk).
    __aicore__ inline void LoadAv(GM_ADDR ap, GM_ADDR bp, uint32_t as, uint32_t bs,
                                  uint32_t mp, uint32_t validM, uint32_t n,
                                  uint64_t offA, uint64_t offB)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(avFree_);
        auto al = L1At(AqkOff());
        auto bl = L1At(VnewOff());
        if (validM != mp) {
            ZeroL1(al, kPacketBytes / 32);
        }
        if (validM < kRows || n != kTile) {
            ZeroL1(bl, kPacketBytes / 32);
        }
        GlobalTensor<float> ag, bg;
        ag.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ap));
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bp));
        Nd2NzParams cp{};
        cp.ndNum = 1;
        cp.dstNzNStride = 1;
        cp.nValue = validM;
        cp.dValue = kTile;
        cp.srcDValue = as;
        cp.dstNzC0Stride = mp;
        DataCopy(al, ag[offA], cp);
        cp.nValue = validM;
        cp.dValue = n;
        cp.srcDValue = bs;
        cp.dstNzC0Stride = kTile;
        DataCopy(bl, bg[offB], cp);
        SetFlag<HardEvent::MTE2_MTE1>(avReady_);
    }

    // L1 -> L0A/L0B for one operand pair, MMAD, release. `packet` selects which
    // L1 bank lifecycle (packet banks vs the AV regions) is released on MTE1
    // completion; both use the same event directions.
    __aicore__ inline void MmadStep(LocalTensor<float> l1A, LocalTensor<float> l1B,
                                    uint32_t slot, uint32_t cBank, uint32_t mp, uint32_t n,
                                    uint32_t k, bool initC, bool packet)
    {
        WaitFlag<HardEvent::M_MTE1>(abFree_[slot]);
        auto a2 = a_.Get<float>()[slot * kPacketFloats];
        auto b2 = b_.Get<float>()[slot * kPacketFloats];
        LoadData2DParams ld{};
        ld.repeatTimes = 8;
        ld.srcStride = mp / 16;
        for (uint32_t r = 0; r < mp / 16; ++r) {
            LoadData(a2[r * 1024], l1A[r * 128], ld);
            PipeBarrier<PIPE_MTE1>();
        }
        LoadData3DParamsV2<float> tr{};
        tr.l1H = 1;
        tr.l1W = kTile;
        tr.strideW = tr.strideH = tr.filterW = tr.filterH = 1;
        tr.dilationFilterW = tr.dilationFilterH = 1;
        tr.enTranspose = bLoadMode_ == 2;
        tr.mExtension = kTile;
        tr.channelSize = bLoadMode_ == 1 ? n : kTile;
        tr.kExtension = bLoadMode_ == 1 ? n : kTile;
        LoadData(b2, l1B, tr);
        SetFlag<HardEvent::MTE1_MTE2>(packet ? l1Free_[slot]
                                             : (headOnly_ ? vnFree_ : avFree_));
        SetFlag<HardEvent::MTE1_M>(abReady_[slot]);
        WaitFlag<HardEvent::MTE1_M>(abReady_[slot]);
        MmadParams mm{};
        mm.m = mp;
        // Full 64-wide MMAD: n<64 tiles are zero-padded in L1 and the AIV
        // stores only the valid columns (an n<64 MMAD was measured wrong on
        // device; recorded in the Phase 2 evidence).
        mm.n = kTile;
        mm.k = k;
        mm.cmatrixInitVal = initC;
        mm.kDirectionAlign = false;
        Mmad(c_.Get<float>()[cBank * kPacketFloats], a2, b2, mm);
        SetFlag<HardEvent::M_MTE1>(abFree_[slot]);
    }

    __aicore__ inline void SetBLoadMode(uint32_t mode)
    {
        bLoadMode_ = mode;
    }
    __aicore__ inline void BeginAccum(uint32_t cBank)
    {
        WaitFlag<HardEvent::FIX_M>(cFree_[cBank]);
    }

    // Single FP32 Fixpipe of the accumulated C into GM (result slot or probe
    // dump); C bank is released for the next MMAD after the Fixpipe issue.
    __aicore__ inline void FixTo(GM_ADDR dst, uint32_t mp, uint32_t dstStride, uint32_t cBank)
    {
        SetFlag<HardEvent::M_FIX>(cReady_[cBank]);
        WaitFlag<HardEvent::M_FIX>(cReady_[cBank]);
        GlobalTensor<float> out;
        out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        auto fp = FixpipeParamsV220(kTile, mp, mp, dstStride, false);
        Fixpipe<float, float, CFG_ROW_MAJOR>(out, c_.Get<float>()[cBank * kPacketFloats], fp);
        SetFlag<HardEvent::FIX_M>(cFree_[cBank]);
    }

    __aicore__ inline void End()
    {
        WaitFlag<HardEvent::MTE1_MTE2>(avFree_);
        WaitFlag<HardEvent::MTE1_MTE2>(vnFree_);
        pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(avFree_);
        pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(avReady_);
        pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(vnFree_);
        pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(vnReady_);
        for (uint32_t i = 0; i < 2; ++i) {
            WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[i]);
            WaitFlag<HardEvent::M_MTE1>(abFree_[i]);
            WaitFlag<HardEvent::FIX_M>(cFree_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(l1Free_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(l1Ready_[i]);
            pipe_.ReleaseEventID<HardEvent::M_MTE1>(abFree_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE1_M>(abReady_[i]);
            pipe_.ReleaseEventID<HardEvent::FIX_M>(cFree_[i]);
            pipe_.ReleaseEventID<HardEvent::M_FIX>(cReady_[i]);
        }
    }

    // One V64 work on the AIC: full-K QH reduction + AV accumulation in the same
    // L0C bank, one FP32 Fixpipe into result[slot]. Next K packet MTE2 is issued
    // before waiting on the current packet; Aqk/Vnew MTE2 rides ahead of the K
    // packets (in-order MTE2 makes the AV ready event a safe proof).
    __aicore__ inline void ProcessWork(const P32Tiling &t, const Work &w, uint32_t slot,
                                       GM_ADDR q, GM_ADDR aqk, GM_ADDR vNew, GM_ADDR h,
                                       GM_ADDR result)
    {
        const uint32_t cBank = slot;
        BeginAccum(cBank);
        LoadAv(aqk, vNew, kRows, t.valueDim, w.mp, w.rows, w.n, w.aqkOff, w.vOff);
        const uint32_t packets = (t.keyDim + kTile - 1) / kTile;
        const uint32_t bStride = t.stateVFirst ? t.keyDim : t.valueDim;
        const uint64_t q0 = w.qOff;
        const uint64_t h0 = w.hOff;
        const uint32_t validK0 = t.keyDim < kTile ? t.keyDim : kTile;
        LoadPacket(q, h, t.keyDim, bStride, w.mp, w.rows, validK0, w.n, q0, h0,
                   t.stateVFirst, 0);
        for (uint32_t p = 0; p < packets; ++p) {
            const uint32_t slotP = p % 2;
            const uint64_t k0 = p * kTile;
            if (p + 1 < packets) {
                const uint64_t kNext = k0 + kTile;
                const uint32_t validKNext =
                    t.keyDim - kNext < kTile ? t.keyDim - kNext : kTile;
                LoadPacket(q, h, t.keyDim, bStride, w.mp, w.rows, validKNext, w.n,
                           q0 + kNext,
                           h0 + (t.stateVFirst ? kNext : kNext * t.valueDim),
                           t.stateVFirst, (p + 1) % 2);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(l1Ready_[slotP]);
            auto l1A = L1At(PktOff(slotP));
            MmadStep(l1A, l1A[kPacketFloats], slotP, cBank, w.mp, w.n, kTile, p == 0, true);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(avReady_);
        const uint32_t avSlot = packets % 2;
        MmadStep(L1At(AqkOff()), L1At(VnewOff()), avSlot, cBank, w.mp, w.n,
                 kRows, false, false);
        CrossCoreWaitFlag<0x2, PIPE_FIX>(kFreeFlag[slot]);
        FixTo(result, w.mp, kTile, cBank);
        CrossCoreSetFlag<0x2, PIPE_FIX>(kReadyFlag[slot]);
    }

    // Head-only resident mapping (design section 4.2): Q (64 KiB) and Aqk are
    // loaded once per chunk/head work and kept until all V tiles consumed; the
    // two streaming packet banks carry H slices; Vnew streams per tile. The
    // resident lifecycle uses the avFree_/avReady_ pair, Vnew the vnFree_/
    // vnReady_ pair, so both can overlap without extra event directions.
    __aicore__ inline void LoadResident(GM_ADDR q, GM_ADDR aqk, uint32_t as,
                                        uint32_t mp, uint32_t validM, uint32_t k,
                                        uint64_t qOff, uint64_t aqkOff)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(avFree_);
        const uint32_t packets = (k + kTile - 1) / kTile;
        for (uint32_t p = 0; p < packets; ++p) {
            const uint32_t validK = k - p * kTile < kTile ? k - p * kTile : kTile;
            auto al = L1At(QResOff(p));
            if (validM != mp || validK != kTile) {
                ZeroL1(al, kPacketBytes / 32);
            }
            GlobalTensor<float> ag;
            ag.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(q));
            Nd2NzParams cp{};
            cp.ndNum = 1;
            cp.dstNzNStride = 1;
            cp.nValue = validM;
            // Real reads only: validK columns; the zero-fill leaves the padded
            // columns at zero on chip (same L0A layout argument as LoadPacket).
            cp.dValue = validK;
            cp.srcDValue = as;
            cp.dstNzC0Stride = mp;
            DataCopy(al, ag[qOff + p * kTile], cp);
        }
        auto aqkL1 = L1At(AqkOff());
        if (validM != mp) {
            ZeroL1(aqkL1, kPacketBytes / 32);
        }
        GlobalTensor<float> bg;
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aqk));
        Nd2NzParams cp{};
        cp.ndNum = 1;
        cp.dstNzNStride = 1;
        cp.nValue = validM;
        cp.dValue = kTile;
        cp.srcDValue = kRows;
        cp.dstNzC0Stride = mp;
        DataCopy(aqkL1, bg[aqkOff], cp);
        SetFlag<HardEvent::MTE2_MTE1>(avReady_);
    }

    __aicore__ inline void LoadHPacket(GM_ADDR h, uint32_t bs, uint32_t mp,
                                       uint32_t validM, uint32_t validK, uint32_t nB,
                                       uint64_t offB, bool bTrans, uint32_t slot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[slot]);
        auto bl = L1At(PktOff(slot))[kPacketFloats];
        if (validM != mp || validK != kTile || nB != kTile) {
            ZeroL1(bl, kPacketBytes / 32);
        }
        GlobalTensor<float> bg;
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(h));
        Nd2NzParams cp{};
        cp.ndNum = 1;
        cp.dstNzNStride = 1;
        cp.nValue = bTrans ? nB : validK;
        cp.dValue = bTrans ? (validK < kTile ? validK : kTile) : nB;
        cp.srcDValue = bs;
        cp.dstNzC0Stride = kTile;
        DataCopy(bl, bg[offB], cp);
        SetFlag<HardEvent::MTE2_MTE1>(l1Ready_[slot]);
    }

    __aicore__ inline void LoadVnewTile(GM_ADDR vNew, uint32_t bs, uint32_t mp,
                                        uint32_t validM, uint32_t n, uint64_t offB)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(vnFree_);
        auto bl = L1At(VnewOff());
        if (validM < kRows || n != kTile) {
            ZeroL1(bl, kPacketBytes / 32);
        }
        GlobalTensor<float> bg;
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(vNew));
        Nd2NzParams cp{};
        cp.ndNum = 1;
        cp.dstNzNStride = 1;
        cp.nValue = validM;
        cp.dValue = n;
        cp.srcDValue = bs;
        cp.dstNzC0Stride = kTile;
        DataCopy(bl, bg[offB], cp);
        SetFlag<HardEvent::MTE2_MTE1>(vnReady_);
    }

    __aicore__ inline void ProcessWorkHeadOnly(const P32Tiling &t, Work &w,
                                               uint32_t firstGen, GM_ADDR q,
                                               GM_ADDR aqk, GM_ADDR vNew, GM_ADDR h,
                                               GM_ADDR result)
    {
        LoadResident(q, aqk, t.keyDim, w.mp, w.rows, t.keyDim, w.qOff, w.aqkOff);
        WaitFlag<HardEvent::MTE2_MTE1>(avReady_);
        const uint32_t packets = (t.keyDim + kTile - 1) / kTile;
        const uint32_t bStride = t.stateVFirst ? t.keyDim : t.valueDim;
        const uint64_t hBase = ((static_cast<uint64_t>(w.batch) * t.totalChunks +
                                 w.chunk) * t.heads + w.head) *
                               t.keyDim * t.valueDim;
        for (uint32_t vt = 0; vt < t.valueTiles; ++vt) {
            w.SetVt(vt, t);
            const uint32_t gen = firstGen + vt;
            const uint32_t slot = gen % 2;
            BeginAccum(slot);
            LoadVnewTile(vNew, t.valueDim, w.mp, w.rows, w.n, w.vOff);
            const uint64_t h0 = hBase + (t.stateVFirst ? uint64_t(vt) * kTile * t.keyDim
                                                       : uint64_t(vt) * kTile);
            const uint32_t validK0 = t.keyDim < kTile ? t.keyDim : kTile;
            LoadHPacket(h, bStride, w.mp, w.rows, validK0, w.n, h0, t.stateVFirst, 0);
            for (uint32_t p = 0; p < packets; ++p) {
                const uint32_t slotP = p % 2;
                const uint64_t k0 = p * kTile;
                if (p + 1 < packets) {
                    const uint64_t kNext = k0 + kTile;
                    const uint32_t validKNext =
                        t.keyDim - kNext < kTile ? t.keyDim - kNext : kTile;
                    LoadHPacket(h, bStride, w.mp, w.rows, validKNext, w.n,
                                h0 + (t.stateVFirst ? kNext : kNext * t.valueDim),
                                t.stateVFirst, (p + 1) % 2);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(l1Ready_[slotP]);
                auto l1A = L1At(QResOff(p));
                auto l1B = L1At(PktOff(slotP))[kPacketFloats];
                MmadStep(l1A, l1B, slotP, slot, w.mp, w.n, kTile, p == 0, true);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(vnReady_);
            const uint32_t avSlot = packets % 2;
            MmadStep(L1At(AqkOff()), L1At(VnewOff()), avSlot, slot, w.mp, w.n,
                     kRows, false, false);
            CrossCoreWaitFlag<0x2, PIPE_FIX>(kFreeFlag[slot]);
            FixTo(result + slot * kResultBytes, w.mp, kTile, slot);
            CrossCoreSetFlag<0x2, PIPE_FIX>(kReadyFlag[slot]);
        }
        SetFlag<HardEvent::MTE1_MTE2>(avFree_);
    }

    // Pair fallback: C0 holds the complete QH reduction, C1 the independent AV
    // product. The GM slot is a pair of two 16 KiB products; RESULT_FREE is
    // taken once for the whole pair, and a single RESULT_READY is published
    // only after BOTH Fixpipes were issued (FIX pipe order). C0/C1 release
    // after their own Fixpipe reads complete.
    __aicore__ inline void ProcessWorkPair(const P32Tiling &t, const Work &w, uint32_t slot,
                                           GM_ADDR q, GM_ADDR aqk, GM_ADDR vNew, GM_ADDR h,
                                           GM_ADDR pairQh, GM_ADDR pairAv)
    {
        BeginAccum(0);
        LoadAv(aqk, vNew, kRows, t.valueDim, w.mp, w.rows, w.n, w.aqkOff, w.vOff);
        const uint32_t packets = (t.keyDim + kTile - 1) / kTile;
        const uint32_t bStride = t.stateVFirst ? t.keyDim : t.valueDim;
        const uint64_t q0 = w.qOff;
        const uint64_t h0 = w.hOff;
        const uint32_t validK0 = t.keyDim < kTile ? t.keyDim : kTile;
        LoadPacket(q, h, t.keyDim, bStride, w.mp, w.rows, validK0, w.n, q0, h0,
                   t.stateVFirst, 0);
        for (uint32_t p = 0; p < packets; ++p) {
            const uint32_t slotP = p % 2;
            const uint64_t k0 = p * kTile;
            if (p + 1 < packets) {
                const uint64_t kNext = k0 + kTile;
                const uint32_t validKNext =
                    t.keyDim - kNext < kTile ? t.keyDim - kNext : kTile;
                LoadPacket(q, h, t.keyDim, bStride, w.mp, w.rows, validKNext, w.n,
                           q0 + kNext,
                           h0 + (t.stateVFirst ? kNext : kNext * t.valueDim),
                           t.stateVFirst, (p + 1) % 2);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(l1Ready_[slotP]);
            auto l1A = L1At(PktOff(slotP));
            MmadStep(l1A, l1A[kPacketFloats], slotP, 0, w.mp, w.n, kTile, p == 0, true);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(avReady_);
        const uint32_t avSlot = packets % 2;
        BeginAccum(1);
        MmadStep(L1At(AqkOff()), L1At(VnewOff()), avSlot, 1, w.mp, w.n,
                 kRows, true, false);
        CrossCoreWaitFlag<0x2, PIPE_FIX>(kFreeFlag[slot]);
        FixTo(pairQh, w.mp, kTile, 0);
        if (t.staggerFix != 0) {
            for (volatile uint32_t d = 0; d < t.staggerFix; ++d) {
            }
        }
        FixTo(pairAv, w.mp, kTile, 1);
        CrossCoreSetFlag<0x2, PIPE_FIX>(kReadyFlag[slot]);
    }
};

// Probe-only delay injection (production tiling passes 0).
__aicore__ inline void BusyWait(uint32_t n)
{
    for (volatile uint32_t i = 0; i < n; ++i) {
    }
}

// AIV epilogue: each lane owns 32 output columns. Reads its result half, casts
// once (CAST_RINT) to the input dtype and stores with the real output strides.
// Lanes with zero valid columns (V<64 tail) still join the result-free release.
// Two VECIN banks give the design's result0/result1 ping-pong; the pair mode
// reads both products into the two banks, adds them (FP32), then casts once.
template <class OutputT>
class FinalizeVector {
    TPipe &pipe_;
    TQue<QuePosition::VECIN, 2> in_;
    TQue<QuePosition::VECOUT, 1> out_;
    TBuf<TPosition::VECCALC> sumBuf_;

public:
    __aicore__ explicit FinalizeVector(TPipe &pipe) : pipe_(pipe) {}

    __aicore__ inline void Init()
    {
        pipe_.InitBuffer(in_, 2, kAivInBytes);
        pipe_.InitBuffer(out_, 1, kRows * 32 * sizeof(OutputT));
        pipe_.InitBuffer(sumBuf_, kAivInBytes);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kFreeFlag[0]);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kFreeFlag[1]);
    }

    __aicore__ inline void Store(const Work &w, uint32_t lane, uint32_t valid,
                                 LocalTensor<OutputT> out, GM_ADDR outGm)
    {
        out_.EnQue(out);
        out = out_.DeQue<OutputT>();
        GlobalTensor<OutputT> og;
        og.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT *>(outGm));
        if (valid == 32) {
            DataCopyExtParams oc{static_cast<uint16_t>(w.rows),
                                 static_cast<uint32_t>(32 * sizeof(OutputT)),
                                 0,
                                 static_cast<uint32_t>((w.outRowStride - 32) *
                                                       sizeof(OutputT)),
                                 0};
            DataCopyPad(og[w.outOff + lane * 32], out, oc);
        } else {
            // Non-32B-aligned column tails: per-row stores (the proven
            // blockCount=1 pattern); the padded columns stay in UB only.
            for (uint32_t r = 0; r < w.rows; ++r) {
                DataCopyExtParams oc{1,
                                     static_cast<uint32_t>(valid * sizeof(OutputT)),
                                     0, 0, 0};
                DataCopyPad(og[w.outOff + r * w.outRowStride + lane * 32],
                            out[r * 32], oc);
            }
        }
        out_.FreeTensor(out);
    }

    __aicore__ inline void Run(const Work &w, uint32_t slot, uint32_t lane,
                               GM_ADDR result, GM_ADDR outGm, uint32_t delay)
    {
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(kReadyFlag[slot]);
        if (lane == 1 && delay != 0) {
            BusyWait(delay);
        }
        const uint32_t col0 = lane * 32;
        const uint32_t valid = w.n > col0 ? (w.n - col0 < 32 ? w.n - col0 : 32) : 0;
        if (valid > 0) {
            auto in = in_.AllocTensor<float>();
            GlobalTensor<float> rg;
            rg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(result));
            // Always read the full 32-column half (32B-aligned); the slot's
            // padding columns beyond n are zero and are never stored.
            DataCopyExtParams cp{static_cast<uint16_t>(w.rows),
                                 static_cast<uint32_t>(32 * sizeof(float)),
                                 static_cast<uint32_t>((kTile - 32) * sizeof(float)),
                                 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            DataCopyPad(in, rg[col0], cp, pad);
            in_.EnQue(in);
            in = in_.DeQue<float>();
            auto out = out_.AllocTensor<OutputT>();
            if constexpr(sizeof(OutputT)==sizeof(float))
                Adds(out,in,0.0F,w.rows*32);
            else Cast(out, in, RoundMode::CAST_RINT, w.rows * 32);
            in_.FreeTensor(in);
            Store(w, lane, valid, out, outGm);
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kFreeFlag[slot]);
    }

    // Pair fallback epilogue: both products of the pair are read before the
    // FP32 add; the single result-free release follows the store of the sum.
    __aicore__ inline void RunPair(const Work &w, uint32_t slot, uint32_t lane,
                                   GM_ADDR pairQh, GM_ADDR pairAv, GM_ADDR outGm,
                                   uint32_t delay)
    {
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(kReadyFlag[slot]);
        if (lane == 1 && delay != 0) {
            BusyWait(delay);
        }
        const uint32_t col0 = lane * 32;
        const uint32_t valid = w.n > col0 ? (w.n - col0 < 32 ? w.n - col0 : 32) : 0;
        if (valid > 0) {
            DataCopyExtParams cp{static_cast<uint16_t>(w.rows),
                                 static_cast<uint32_t>(32 * sizeof(float)),
                                 static_cast<uint32_t>((kTile - 32) * sizeof(float)),
                                 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            auto inQh = in_.AllocTensor<float>();
            GlobalTensor<float> gQh;
            gQh.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(pairQh));
            DataCopyPad(inQh, gQh[col0], cp, pad);
            in_.EnQue(inQh);
            auto inAv = in_.AllocTensor<float>();
            GlobalTensor<float> gAv;
            gAv.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(pairAv));
            DataCopyPad(inAv, gAv[col0], cp, pad);
            in_.EnQue(inAv);
            inQh = in_.DeQue<float>();
            inAv = in_.DeQue<float>();
            auto sum = sumBuf_.Get<float>();
            Add(sum, inQh, inAv, w.rows * 32);
            PipeBarrier<PIPE_V>();
            in_.FreeTensor(inQh);
            in_.FreeTensor(inAv);
            auto out = out_.AllocTensor<OutputT>();
            if constexpr(sizeof(OutputT)==sizeof(float))
                Adds(out,sum,0.0F,w.rows*32);
            else Cast(out, sum, RoundMode::CAST_RINT, w.rows * 32);
            Store(w, lane, valid, out, outGm);
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kFreeFlag[slot]);
    }
};

__aicore__ inline void RunAic(const P32Tiling &t, GM_ADDR q, GM_ADDR aqk, GM_ADDR vNew,
                              GM_ADDR h, GM_ADDR workspace)
{
    TPipe pipe;
    FinalizeCube cube(pipe);
    cube.Init(t.headOnly);
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    if (core >= t.usedCoreNum) {
        cube.End();
        return;
    }
    GM_ADDR base = workspace + t.workspaceOffset;
    const uint64_t worksPerChunkHead = t.headOnly ? 1 : t.valueTiles;
    const uint64_t total =
        static_cast<uint64_t>(t.batch) * t.totalChunks * t.heads * worksPerChunkHead;
    const uint32_t perCore = t.pairMode ? kPairPerCoreBytes : kPerCoreBytes;
    uint32_t gen = 0;
    for (uint64_t work = core; work < total; work += t.usedCoreNum) {
        P32Tiling tw = t;
        tw.valueTiles = t.headOnly ? 1 : t.valueTiles;
        Work w(tw, static_cast<uint32_t>(work));
        GM_ADDR result = base + static_cast<uint64_t>(core) * perCore;
        if (t.headOnly) {
            cube.ProcessWorkHeadOnly(t, w, gen, q, aqk, vNew, h, result);
            gen += t.valueTiles;
        } else {
            const uint32_t slot = gen % 2;
            result += slot * (perCore / 2);
            if (t.pairMode) {
                cube.ProcessWorkPair(t, w, slot, q, aqk, vNew, h, result,
                                     result + kResultBytes);
            } else {
                cube.ProcessWork(t, w, slot, q, aqk, vNew, h, result);
            }
            ++gen;
        }
    }
    // Drain cross-core result credits, including slots that were seeded but never
    // used by this core. Both AIV lanes release every generation.
    CrossCoreWaitFlag<0x2, PIPE_FIX>(kFreeFlag[0]);
    CrossCoreWaitFlag<0x2, PIPE_FIX>(kFreeFlag[1]);
    cube.End();
}

template <class OutputT>
__aicore__ inline void RunAiv(const P32Tiling &t, GM_ADDR out, GM_ADDR workspace)
{
    TPipe pipe;
    FinalizeVector<OutputT> vec(pipe);
    vec.Init();
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx()) / 2;
    const uint32_t lane = static_cast<uint32_t>(GetSubBlockIdx());
    if (core >= t.usedCoreNum) {
        return;
    }
    GM_ADDR base = workspace + t.workspaceOffset;
    const uint64_t worksPerChunkHead = t.headOnly ? 1 : t.valueTiles;
    const uint64_t total =
        static_cast<uint64_t>(t.batch) * t.totalChunks * t.heads * worksPerChunkHead;
    const uint32_t perCore = t.pairMode ? kPairPerCoreBytes : kPerCoreBytes;
    uint32_t gen = 0;
    for (uint64_t work = core; work < total; work += t.usedCoreNum) {
        P32Tiling tw = t;
        tw.valueTiles = t.headOnly ? 1 : t.valueTiles;
        Work w(tw, static_cast<uint32_t>(work));
        GM_ADDR result = base + static_cast<uint64_t>(core) * perCore;
        if (t.headOnly) {
            for (uint32_t vt = 0; vt < t.valueTiles; ++vt, ++gen) {
                w.SetVt(vt, t);
                const uint32_t slot = gen % 2;
                vec.Run(w, slot, lane, result + slot * kResultBytes, out, t.aiv1Delay);
            }
        } else {
            const uint32_t slot = gen % 2;
            result += slot * (perCore / 2);
            if (t.pairMode) {
                vec.RunPair(w, slot, lane, result, result + kResultBytes, out,
                            t.aiv1Delay);
            } else {
                vec.Run(w, slot, lane, result, out, t.aiv1Delay);
            }
            ++gen;
        }
    }
}

template <class OutputT>
__aicore__ inline void RunP32(GM_ADDR q, GM_ADDR aqk, GM_ADDR vNew, GM_ADDR h, GM_ADDR out,
                              GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR workspace,
                              const KdaFinalize::ChunkKdaFwdFinalizeTilingData &td)
{
    P32Tiling t;
    t.batch = td.batch;
    t.seqNum = td.seqNum;
    t.heads = td.valueHeadNum;
    t.seqLen = td.seqLen;
    t.totalChunks = td.totalChunks;
    t.usedCoreNum = td.usedCoreNum;
    t.keyDim = td.keyDim;
    t.valueDim = td.valueDim;
    t.valueTiles = (td.valueDim + kTile - 1) / kTile;
    t.outputSequenceMajor = td.outputSequenceMajor;
    t.stateVFirst = td.stateVFirst;
    t.pairMode = td.p32PairFallback;
    t.headOnly = td.p32HeadOnly;
    t.isVarLen = td.isVarLen;
    t.cuSeqlens = cuSeqlens;
    t.chunkIndices = chunkIndices;
    t.workspaceOffset = td.p32WorkspaceOffset;
    if ASCEND_IS_AIC {
        RunAic(t, q, aqk, vNew, h, workspace);
    } else {
        RunAiv<OutputT>(t, out, workspace);
    }
}

} // namespace KdaFinalize::SmallP32
