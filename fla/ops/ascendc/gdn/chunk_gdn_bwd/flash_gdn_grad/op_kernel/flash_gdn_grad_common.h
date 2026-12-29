/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#ifndef FLASH_GDN_GRAD_COMMON_H
#define FLASH_GDN_GRAD_COMMON_H

#include "kernel_operator.h"
#include "flash_gdn_grad_struct.h"

namespace GdnBwd32 {

using namespace AscendC;

constexpr uint32_t kBt = 32;
constexpr uint32_t kHalfBt = 16;
constexpr uint32_t kDim = 128;
constexpr uint32_t kHalfDim = 64;
constexpr uint32_t kVl = 64;
constexpr float kL2NormEps = 1e-6f;

constexpr uint32_t kL1Size = 512 * 1024;
constexpr uint32_t kL0ASize = 64 * 1024;
constexpr uint32_t kL0BSize = 64 * 1024;
constexpr uint32_t kL0CSize = 256 * 1024;
constexpr uint32_t kUbSize = 248 * 1024;

// Mode-0x4 intra-group sync flags (AIV uses flag; AIC uses flag for AIV0, flag+16 for AIV1)
constexpr uint16_t kAiv1Shift = 16;
constexpr uint16_t kFlagV2C_0 = 0;
constexpr uint16_t kFlagV2C_1 = 1;
constexpr uint16_t kFlagV2C_2 = 2;
constexpr uint16_t kFlagV2C_3 = 3;
constexpr uint16_t kFlagC2V_0 = 4;
constexpr uint16_t kFlagC2V_1 = 5;
constexpr uint16_t kFlagC2V_2 = 6;
constexpr uint16_t kFlagC2V_3 = 7;
constexpr uint16_t kFlagPairExch = 8U;

enum class GvaMode : uint32_t {
    kGeneric = 0U,  // Used by UseQkL2 == false compatibility path
    kG1      = 1U,  // G == 1: independent heads, direct write, zero PairExch/Acc
    kG2      = 2U,  // G == 2: exact 2-head pair, single PairExch direct write, zero dqDkAcc
    kMultiG  = 3U,  // G >= 3: multi-group gp loop with dqDkAcc accumulation
};

enum class BufferType : uint32_t {
    ASCEND_UB,
    ASCEND_CB,
    ASCEND_L0A,
    ASCEND_L0B,
    ASCEND_L0C,
    ASCEND_MAX
};

struct OnChipBuffer {
    template <typename T>
    using Tensor = AscendC::LocalTensor<T>;

    __aicore__ inline OnChipBuffer()
    {
        buffer_[static_cast<uint32_t>(BufferType::ASCEND_UB)] =
            Tensor<uint8_t>(AscendC::TPosition::VECIN, 0, kUbSize);
        buffer_[static_cast<uint32_t>(BufferType::ASCEND_CB)] =
            Tensor<uint8_t>(AscendC::TPosition::A1, 0, kL1Size);
        buffer_[static_cast<uint32_t>(BufferType::ASCEND_L0A)] =
            Tensor<uint8_t>(AscendC::TPosition::A2, 0, kL0ASize);
        buffer_[static_cast<uint32_t>(BufferType::ASCEND_L0B)] =
            Tensor<uint8_t>(AscendC::TPosition::B2, 0, kL0BSize);
        buffer_[static_cast<uint32_t>(BufferType::ASCEND_L0C)] =
            Tensor<uint8_t>(AscendC::TPosition::CO1, 0, kL0CSize);
    }

    template <BufferType bufferType, typename Dtype = float>
    __aicore__ inline Tensor<Dtype> GetBuffer(const uint32_t offset) const
    {
        return buffer_[static_cast<uint32_t>(bufferType)][offset].template ReinterpretCast<Dtype>();
    }

private:
    AscendC::LocalTensor<uint8_t> buffer_[static_cast<uint32_t>(BufferType::ASCEND_MAX)];
};

// =========================================================================
// Phase A L1 & UB Layouts (144 KiB/sub x 2 = 288 KiB <= 512 KiB)
//   Prep[2] holds Mat0 (-A*bg), Mat1 (A*beta), AND PrepK (L2-normalized K_hat!)
// =========================================================================
constexpr uint32_t kL1AB_Stride     = 144 * 1024;
constexpr uint32_t kL1AB_State      =   0 * 1024;  // 32 KiB: H_nz [128, 128] tight NZ
constexpr uint32_t kL1AB_K          =  32 * 1024;  //  8 KiB: K [32, 128] NZ (when !useQkL2norm)
constexpr uint32_t kL1AB_V          =  40 * 1024;  //  8 KiB: V [32, 128] NZ (par=0)
constexpr uint32_t kL1AB_Q          =  48 * 1024;  //  8 KiB: unused in Phase A -> reused as V par=1!
constexpr uint32_t kL1AB_V1         =  kL1AB_Q;    //  8 KiB: V [32, 128] NZ (par=1 ping-pong, 0 extra L1!)
constexpr uint32_t kL1AB_W          =  56 * 1024;  //  8 KiB: W_neg [32, 128] NZ (L0C->L1)
constexpr uint32_t kL1AB_Du         =  64 * 1024;  //  8 KiB: v_scaled [32, 128] NZ (UB->L1)
constexpr uint32_t kL1AB_Plocal     =  72 * 1024;  //  2 KiB
constexpr uint32_t kL1AB_PrepBase   =  76 * 1024;
constexpr uint32_t kL1AB_PrepStride =  20 * 1024;
constexpr uint32_t kL1AB_PrepMat0   =   0 * 1024;  //  2 KiB: -A * bg
constexpr uint32_t kL1AB_PrepMat1   =   2 * 1024;  //  2 KiB:  A * beta
constexpr uint32_t kL1AB_PrepK      =   4 * 1024;  //  8 KiB: L2-normalized K_hat [32, 128] NZ!
constexpr uint32_t kL1AB_TailQ      = 116 * 1024;  //  8 KiB
constexpr uint32_t kL1AB_TailK      = 124 * 1024;  //  8 KiB
constexpr uint32_t kL1AB_TailV      = 132 * 1024;  //  8 KiB
static_assert(kL1AB_TailV + 8 * 1024 <= kL1AB_Stride, "Phase A L1 slot overflow");
static_assert(kL1AB_Stride * 2 <= kL1Size, "Phase A L1 double-slot overflow");

constexpr uint32_t kNz32Pitch       = 8448U;       // 8 * (32 * 32B + 32B pad)
constexpr uint32_t kNz32BlkStride   = 33U;         // kBt + 1 blocks per 16-col panel
constexpr uint32_t kUbAB_StateF     =      0U;     // 64 KiB: H_nz even/odd FP32
constexpr uint32_t kUbAB_StateB     =  65536U;     // 32 KiB: H_nz tight NZ BF16
constexpr uint32_t kUbAB_Fix0       =  98304U;     // 32 KiB: BF16 NZ dH_fwd (also 64K FP32 init tmp with Free32!)
constexpr uint32_t kUbAB_Free32     = 131072U;     // 32 KiB: second half of 64K FP32 init tmp
constexpr uint32_t kUbAB_Fix1       = 163840U;     // 64 KiB: 2 x 24 KiB ping-pong prep slots (at +0, +24576)
constexpr uint32_t kUbAB_Buf0       = 229376U;     // 8,448 B: v_new
constexpr uint32_t kUbAB_Buf1       = 237824U;     // 8,448 B: v_scaled (padded NZ!) / L2Norm K_hat padded NZ
constexpr uint32_t kUbAB_Mat0       = 246272U;     // 2,048 B
constexpr uint32_t kUbAB_Mat1       = 248320U;     // 2,048 B
constexpr uint32_t kUbAB_Scalars    = 250368U;     // 3,584 B: rstd tmp + scratch
static_assert(kUbAB_Scalars + 3584U == kUbSize, "Phase A UB exact fit");

// =========================================================================
// Fused Phase (B + C) & Phase B-Lite L1 & UB Layouts (ZERO dH_win / du_win GM!)
//   L1: 228 KiB/sub x 2 = 456 KiB <= 512 KiB
//   Prep[2] (stride 36 KiB): PrepAbg (2K), PrepA (2K), PrepKdec (8K), PrepDog (8K), PrepQ (8K), PrepK (8K)
// =========================================================================
constexpr uint32_t kL2ExchCoreFloats    = 33280U;   // 64 KiB PairExch + 16.5 KiB shared Q + 16.5 KiB shared K + 2 x 16.5 KiB sub staging (512B aligned)
constexpr uint32_t kL2SharedQBaseFloats = 16384U;   // 2 x 8 KiB ping-pong shared Q_hat BF16 (4096 floats)
constexpr uint32_t kL2SharedQRstdFloats = 20480U;   // 2 x 128 B ping-pong shared q_rstd FP32 (128 floats reserved)
constexpr uint32_t kL2SharedKBaseFloats = 20608U;   // 2 x 8 KiB ping-pong shared K_hat BF16 (4096 floats)
constexpr uint32_t kL2SharedKRstdFloats = 24704U;   // 2 x 128 B ping-pong shared k_rstd FP32 (128 floats reserved)
constexpr uint32_t kL2StageBaseFloats   = 24832U;   // per-sub private staging base (512B aligned)
constexpr uint32_t kL2StageSubFloats    =  4224U;   // 16,896 B/sub: K_fallback(8K) + Vnew(8K) + k_rstd(128B) + q_rstd(128B)

template <typename T, typename U>
struct IsSameType {
    static constexpr bool value = false;
};
template <typename T>
struct IsSameType<T, T> {
    static constexpr bool value = true;
};

constexpr uint32_t kL1BC_Stride     = 244 * 1024;  // 2 x 244 KiB = 488 KiB <= 512 KiB
constexpr uint32_t kL1BC_H          =   0 * 1024;  // 32 KiB: H_nz [128,128] tight NZ (AIV UB->L1!)
constexpr uint32_t kL1BC_Dh         =  32 * 1024;  // 32 KiB: dH_nz [128,128] tight NZ (AIV UB->L1!)
constexpr uint32_t kL1BC_Q          =  64 * 1024;  //  8 KiB: Q [32,128] NZ (GM direct when !UseQkL2; Do par=1 when UseQkL2!)
constexpr uint32_t kL1BC_Do1        =  kL1BC_Q;    //  8 KiB: dO [32,128] NZ (par=1 ping-pong when UseQkL2, 0 extra L1!)
constexpr uint32_t kL1BC_K          =  72 * 1024;  //  8 KiB: K [32,128] NZ (GM direct when !UseQkL2)
constexpr uint32_t kL1BC_Do         =  80 * 1024;  //  8 KiB: dO [32,128] NZ (par=0)
constexpr uint32_t kL1BC_Vnew       =  88 * 1024;  //  8 KiB: v_new [32,128] NZ (par=0 in DisableRecomp)
constexpr uint32_t kL1BC_W          =  96 * 1024;  //  8 KiB: R1 W_neg -> R2-B dw0 (L0C->L1)
constexpr uint32_t kL1BC_Du         = 104 * 1024;  //  8 KiB: R2-A du (L0C->L1)
constexpr uint32_t kL1BC_Vb         = 112 * 1024;  //  8 KiB: vb [32,128] NZ (AIV UB->L1!)
constexpr uint32_t kL1BC_Kbg        = 120 * 1024;  //  8 KiB: kbg [32,128] NZ (AIV UB->L1!)
constexpr uint32_t kL1BC_Kb         = 128 * 1024;  //  8 KiB: kb [32,128] NZ (AIV UB->L1!)
constexpr uint32_t kL1BC_Vdec       = 136 * 1024;  //  8 KiB: v_dec [32,128] NZ (par=0 in DisableRecomp)
constexpr uint32_t kL1BC_A          = 144 * 1024;  //  2 KiB: unused when PrepA is used
constexpr uint32_t kL1BC_Plocal     = 146 * 1024;  //  2 KiB: P_local [32,32] NZ (AIV UB->L1!)
constexpr uint32_t kL1BC_Da0        = 148 * 1024;  //  2 KiB: d_a0 (R3) -> d_a (R4) [32,32] NZ
constexpr uint32_t kL1BC_Ds         = 150 * 1024;  //  2 KiB: ds [32,32] NZ
constexpr uint32_t kL1BC_Da1        = 152 * 1024;  //  2 KiB: d_a1 [32,32] NZ (L0C->L1)
// 2 Ping-Pong Early-Prep1 slots (par in {0, 1}, stride 36 KiB at 156K..228K)
constexpr uint32_t kL1BC_PrepBase   = 156 * 1024;
constexpr uint32_t kL1BC_PrepStride =  36 * 1024;
constexpr uint32_t kL1BC_PrepAbg    =   0 * 1024;  //  2 KiB: Abg [32,32] NZ
constexpr uint32_t kL1BC_PrepA      =   2 * 1024;  //  2 KiB: Akk BF16 [32,32] NZ (AIV FP32->BF16!)
constexpr uint32_t kL1BC_PrepKdec   =   4 * 1024;  //  8 KiB: K_dec [32,128] NZ
constexpr uint32_t kL1BC_PrepDog    =  12 * 1024;  //  8 KiB: do_g [32,128] NZ
constexpr uint32_t kL1BC_PrepQ      =  20 * 1024;  //  8 KiB: Q_hat [32,128] NZ (L2Norm or cached qg!)
constexpr uint32_t kL1BC_PrepK      =  28 * 1024;  //  8 KiB: K_hat [32,128] NZ (L2Norm or cached kg!)
// Ping-pong par=1 slots for DisableRecomp Vnew & Vdec (zero L2 staging round-trip!)
constexpr uint32_t kL1BC_Vnew1      = 228 * 1024;  //  8 KiB: v_new [32,128] NZ (par=1 in DisableRecomp)
constexpr uint32_t kL1BC_Vdec1      = 236 * 1024;  //  8 KiB: v_dec [32,128] NZ (par=1 in DisableRecomp)
static_assert(kL1BC_PrepBase + 2 * kL1BC_PrepStride <= kL1BC_Vnew1, "Fused B+C L1 prep overflow");
static_assert(kL1BC_Vdec1 + 8 * 1024 <= kL1BC_Stride, "Fused B+C L1 slot overflow");
static_assert(kL1BC_Stride * 2 <= kL1Size, "Fused B+C L1 double-slot overflow");

__aicore__ inline uint32_t VnewL1Off(uint32_t sb, uint32_t par, bool pingPong)
{
    return sb + ((pingPong && par != 0U) ? kL1BC_Vnew1 : kL1BC_Vnew);
}

__aicore__ inline uint32_t VdecL1Off(uint32_t sb, uint32_t par, bool pingPong)
{
    return sb + ((pingPong && par != 0U) ? kL1BC_Vdec1 : kL1BC_Vdec);
}

__aicore__ inline uint32_t PhaseAVL1Off(uint32_t sb, uint32_t par, bool pingPong)
{
    return sb + ((pingPong && par != 0U) ? kL1AB_V1 : kL1AB_V);
}

__aicore__ inline uint32_t DoL1Off(uint32_t sb, uint32_t par, bool pingPong)
{
    return sb + ((pingPong && par != 0U) ? kL1BC_Do1 : kL1BC_Do);
}

// UB: 251,904 B <= 253,952 B (248 KiB), all 256B aligned!
constexpr uint32_t kUbBC_StateF     =      0U;     // 64 KiB: dH_nz even/odd FP32 (persistent)
constexpr uint32_t kUbBC_StateB     =  65536U;     // 32 KiB: dH_nz tight NZ BF16 (persistent)
constexpr uint32_t kUbBC_Shared32   =  98304U;     // 32 KiB: H_nz -> dH_delta -> dq_hv_f32(+0) + dk_hv_f32(+16384)
constexpr uint32_t kUbBC_Q          = 131072U;     //  8 KiB: Q_hat [32,128] BF16 ND (cur)
constexpr uint32_t kUbBC_K          = 139264U;     //  8 KiB: K_hat [32,128] BF16 ND (cur)
constexpr uint32_t kUbBC_V          = 147456U;     //  8 KiB: V [32,128] BF16 ND
constexpr uint32_t kUbBC_Dvb        = 155648U;     //  8 KiB: R2 dvb -> R4 dkb (+ Prologue TmpNz0 + End L2Exch 16K!)
constexpr uint32_t kUbBC_Dkbg0      = 163840U;     //  8 KiB: R2 dkbg0
constexpr uint32_t kUbBC_DkBase     = 172032U;     //  8 KiB: R3-pre dk_base
constexpr uint32_t kUbBC_DqHv       = 180224U;     //  8 KiB: R3 dq_hv (+ R2-B NextPrep NxtNz0!)
constexpr uint32_t kUbBC_DkIntra    = 188416U;     //  8 KiB: R3 dk_intra
constexpr uint32_t kUbBC_Dkbt       = 196608U;     //  8 KiB: R4 dkbt
constexpr uint32_t kUbBC_Kq         = 204800U;     //  4 KiB: R1 KQ FP32 (idle in NextPrep -> FP32 Akk 4K tmp!)
constexpr uint32_t kUbBC_A2         = 208896U;     //  4 KiB: R1 A2 FP32
constexpr uint32_t kUbBC_Ds0        = 212992U;     //  4 KiB: R1 ds0 FP32
constexpr uint32_t kUbBC_Mat0       = 217088U;     //  4 KiB: R2 d_a_u -> R3 d_a2 FP32
constexpr uint32_t kUbBC_Mat1       = 221184U;     //  4 KiB: R2 d_a_w0 FP32
constexpr uint32_t kUbBC_Work0      = 225280U;     // 8,448 B: dO / vb_nz / nextK / dv_out / dq_out
constexpr uint32_t kUbBC_Work1      = 233728U;     // 8,448 B: v_new / kbg_nz / nextDo / dk_out
constexpr uint32_t kUbBC_MatB0      = 242176U;     // 2,048 B: A / Abg / P_local / d_a0 / d_a
constexpr uint32_t kUbBC_MatB1      = 244224U;     // 2,048 B: nextA / nextAbg / ds
constexpr uint32_t kUbBC_Scalars    = 246272U;     // 2,560 B: ping0 scalars[0..1024] + work[1024..2560]
constexpr uint32_t kUbBC_Pad0       = 248832U;     // 1,024 B: g / dG pad
constexpr uint32_t kUbBC_Pad1       = 249856U;     // 1,024 B: beta / dBeta pad
constexpr uint32_t kUbBC_NextSc     = 250880U;     // 1,024 B: ping1 scalars[0..1024] (256B aligned!)
constexpr uint32_t kUbBC_TmpNz0     = kUbBC_Dvb +     0U;  // 8,448 B
constexpr uint32_t kUbBC_TmpNz1     = kUbBC_Dvb +  8704U;  // 8,448 B
constexpr uint32_t kUbBC_TmpNz2     = kUbBC_DkBase +  0U;  // 8,448 B
constexpr uint32_t kUbBC_TmpNz3     = kUbBC_DkBase + 8704U;// 8,448 B
constexpr uint32_t kUbBC_NxtNz0     = kUbBC_DqHv +    0U;  // 8,448 B (180224..188672)
constexpr uint32_t kUbBC_NxtNz1     = kUbBC_DqHv +  8704U; // 8,448 B (188928..197376)
constexpr uint32_t kUbBC_NxtQ       = 197376U;             // 8,192 B (197376..205568, 256B aligned, overlaps Kq after Akk cast!)
constexpr uint32_t kUbBC_NxtNz2     = kUbBC_NxtQ;          // 8,448 B (197376..205824, 3rd NZ slot when NxtQ is idle!)
// 64 KiB contiguous FP32 state temp at init/finalize (Shared32[32K] + Q/K/V/Dvb[32K] = 64 KiB!)
constexpr uint32_t kUbBC_Fp32Tmp64K = kUbBC_Shared32;
static_assert(kUbBC_Fp32Tmp64K + 65536U <= kUbBC_Dkbg0, "Fused B+C 64K FP32 tmp overflow");
static_assert(kUbBC_TmpNz1 + kNz32Pitch <= kUbBC_NxtNz0, "Fused B+C TmpNz1/NxtNz0 overlap");
static_assert(kUbBC_NxtNz0 + kNz32Pitch <= kUbBC_NxtNz1, "Fused B+C NxtNz0/NxtNz1 overlap");
static_assert(kUbBC_NxtNz1 + kNz32Pitch <= kUbBC_NxtQ, "Fused B+C NxtNz1/NxtQ overlap");
static_assert(kUbBC_NxtNz2 + kNz32Pitch <= kUbBC_A2, "Fused B+C NxtNz2 overflow into A2");
static_assert(kUbBC_DkBase + 128U * 144U * 2U <= kUbBC_A2, "Fused B+C CastFp32TwoHalves 36K tmp overflow into A2");
static_assert(kUbBC_NextSc + 1024U <= kUbSize, "Fused B+C UB overflow");

// =========================================================================
// Fixpipe, Cube & Direct GM->L1 Hardware Helpers (Ascend 950 DAV_3510)
// =========================================================================
constexpr AscendC::FixpipeConfig kFixUbNz2Nd = {AscendC::CO2Layout::ROW_MAJOR, true};
constexpr AscendC::FixpipeConfig kFixUbNz    = {AscendC::CO2Layout::NZ, true};
constexpr AscendC::FixpipeConfig kFixNzL1    = {AscendC::CO2Layout::NZ, false};

__aicore__ inline void LoadGmToL1Nz(LocalTensor<bfloat16_t> l1Dst, GlobalTensor<bfloat16_t> gmSrc,
                                    uint16_t nRows, uint16_t dCols, uint32_t srcRowStride, uint16_t l1Rows)
{
    Nd2NzParams p;
    p.ndNum = 1;
    p.nValue = nRows;
    p.dValue = dCols;
    p.srcDValue = srcRowStride;
    p.srcNdMatrixStride = 0;
    p.dstNzC0Stride = l1Rows;
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;
    AscendC::DataCopy(l1Dst, gmSrc, p);
}

__aicore__ inline void LoadL1ToL0A(LocalTensor<bfloat16_t> l1A, LocalTensor<bfloat16_t> l0A,
                                   int32_t m, int32_t k, bool transposeA)
{
    constexpr uint32_t c0 = 16;
    const uint16_t mFracs = static_cast<uint16_t>(m / 16);
    const uint16_t aKFracs = static_cast<uint16_t>(k / c0);
    AscendC::LoadData2DParamsV2 loadA;
    loadA.mStartPosition = 0;
    loadA.kStartPosition = 0;
    loadA.sid = 0;
    if (transposeA) {
        loadA.mStep = aKFracs;
        loadA.kStep = mFracs;
        loadA.srcStride = aKFracs;
        loadA.dstStride = mFracs;
        loadA.ifTranspose = true;
    } else {
        loadA.mStep = mFracs;
        loadA.kStep = aKFracs;
        loadA.srcStride = mFracs;
        loadA.dstStride = mFracs;
        loadA.ifTranspose = false;
    }
    AscendC::LoadData(l0A, l1A, loadA);
}

// transposeB=true:  l1B stores [k, n] -> computes A @ B
// transposeB=false: l1B stores [n, k] -> computes A @ B^T
__aicore__ inline void LoadL1ToL0B(LocalTensor<bfloat16_t> l1B, LocalTensor<bfloat16_t> l0B,
                                   int32_t n, int32_t k, bool transposeB)
{
    constexpr uint32_t c0 = 16;
    const uint16_t bMFracs = transposeB ? static_cast<uint16_t>(k / 16) : static_cast<uint16_t>(n / 16);
    const uint16_t bKFracs = transposeB ? static_cast<uint16_t>(n / c0) : static_cast<uint16_t>(k / c0);
    const uint16_t bDst = transposeB ? static_cast<uint16_t>(n / 16) : bMFracs;
    AscendC::LoadData2DParamsV2 loadB;
    loadB.mStartPosition = 0;
    loadB.kStartPosition = 0;
    loadB.mStep = bMFracs;
    loadB.kStep = bKFracs;
    loadB.srcStride = bMFracs;
    loadB.dstStride = bDst;
    loadB.ifTranspose = transposeB;
    loadB.sid = 0;
    AscendC::LoadData(l0B, l1B, loadB);
}

__aicore__ inline void MmadL0ToL0C(LocalTensor<bfloat16_t> l0A, LocalTensor<bfloat16_t> l0B,
                                   LocalTensor<float> l0C, int32_t m, int32_t n, int32_t k, bool initC)
{
    AscendC::MmadParams mmad;
    mmad.m = m;
    mmad.n = n;
    mmad.k = k;
    mmad.cmatrixInitVal = initC;
    mmad.cmatrixSource = false;
    mmad.unitFlag = 0;
    AscendC::Mmad(l0C, l0A, l0B, mmad);
}

__aicore__ inline void FixpipeFp32Ub(LocalTensor<float> ubDst, LocalTensor<float> l0C,
                                     int32_t m, int32_t n, uint8_t subBlk)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> p;
    p.nSize = static_cast<uint16_t>(n);
    p.mSize = static_cast<uint16_t>(m);
    p.srcStride = static_cast<uint16_t>(m);
    p.dstStride = static_cast<uint32_t>(n);
    p.quantPre = QuantMode_t::NoQuant;
    p.dualDstCtl = 0;
    p.subBlockId = (subBlk != 0);
    p.isChannelSplit = false;
    p.params.ndNum = 1;
    p.params.srcNdStride = 0;
    p.params.dstNdStride = 0;
    AscendC::Fixpipe<float, float, kFixUbNz2Nd>(ubDst, l0C, p);
}

__aicore__ inline void FixpipeBf16Ub(LocalTensor<bfloat16_t> ubDst, LocalTensor<float> l0C,
                                     int32_t m, int32_t n, uint8_t subBlk)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> p;
    p.nSize = static_cast<uint16_t>(n);
    p.mSize = static_cast<uint16_t>(m);
    p.srcStride = static_cast<uint16_t>(m);
    p.dstStride = static_cast<uint32_t>(n);
    p.quantPre = QuantMode_t::F322BF16;
    p.dualDstCtl = 0;
    p.subBlockId = (subBlk != 0);
    p.isChannelSplit = false;
    p.params.ndNum = 1;
    p.params.srcNdStride = 0;
    p.params.dstNdStride = 0;
    AscendC::Fixpipe<bfloat16_t, float, kFixUbNz2Nd>(ubDst, l0C, p);
}

__aicore__ inline void FixpipeBf16UbNz(LocalTensor<bfloat16_t> ubDst, LocalTensor<float> l0C,
                                       int32_t m, int32_t n, uint8_t subBlk)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::NZ> p;
    p.nSize = static_cast<uint16_t>(n);
    p.mSize = static_cast<uint16_t>(m);
    p.srcStride = static_cast<uint16_t>(m);
    p.dstStride = static_cast<uint32_t>(m) * 16U;
    p.quantPre = QuantMode_t::F322BF16;
    p.dualDstCtl = 0;
    p.subBlockId = (subBlk != 0);
    p.isChannelSplit = false;
    AscendC::Fixpipe<bfloat16_t, float, kFixUbNz>(ubDst, l0C, p);
}

__aicore__ inline void FixpipeBf16L1(LocalTensor<bfloat16_t> l1Dst, LocalTensor<float> l0C,
                                     int32_t m, int32_t n)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::NZ> p;
    p.nSize = static_cast<uint16_t>(n);
    p.mSize = static_cast<uint16_t>(m);
    p.srcStride = static_cast<uint16_t>(m);
    p.dstStride = static_cast<uint32_t>(m) * 16U;
    p.quantPre = QuantMode_t::F322BF16;
    p.isChannelSplit = false;
    p.unitFlag = 0;
    AscendC::Fixpipe<bfloat16_t, float, kFixNzL1>(l1Dst, l0C, p);
}

__aicore__ inline void CopyNzToL1(LocalTensor<bfloat16_t> l1, LocalTensor<bfloat16_t> nz,
                                  uint32_t rows, uint32_t cols)
{
    const uint32_t bytes = rows * cols * sizeof(bfloat16_t);
    DataCopy(l1, nz, DataCopyParams(1, static_cast<uint16_t>(bytes / 32U), 0, 0));
}

__aicore__ inline void CopyPaddedNz32ToL1(LocalTensor<bfloat16_t> l1, LocalTensor<bfloat16_t> paddedNz)
{
    constexpr uint16_t nFrac = static_cast<uint16_t>(kDim / 16U);
    DataCopy(l1, paddedNz, DataCopyParams(nFrac, static_cast<uint16_t>(kBt), 1, 0));
}

__aicore__ inline void CopyPaddedNz32ColsToL1(LocalTensor<bfloat16_t> l1, LocalTensor<bfloat16_t> paddedNz,
                                              uint32_t cols)
{
    const uint16_t nFrac = static_cast<uint16_t>(cols / 16U);
    DataCopy(l1, paddedNz, DataCopyParams(nFrac, static_cast<uint16_t>(kBt), 1, 0));
}

__aicore__ inline void CopyNdToL1(LocalTensor<bfloat16_t> l1, LocalTensor<bfloat16_t> nd,
                                  uint32_t rows, uint32_t cols)
{
    const uint32_t nFrac = cols / 16U;
    const uint16_t srcGap = static_cast<uint16_t>(nFrac - 1U);
    for (uint32_t fc = 0; fc < nFrac; ++fc) {
        DataCopy(l1[fc * 16 * rows], nd[fc * 16],
                 DataCopyParams(static_cast<uint16_t>(rows), 1, srcGap, 0));
    }
}

// =========================================================================
// Independent Per-Subblock AIC <-> AIV Sync Helpers (Mode 0x4 & Mode 0x1)
// =========================================================================
template <pipe_t Pipe>
__aicore__ inline void AivSignalAic(uint16_t flag)
{
    CrossCoreSetFlag<0x4, Pipe>(flag);
}

template <pipe_t Pipe>
__aicore__ inline void AivWaitAic(uint16_t flag)
{
    CrossCoreWaitFlag<0x4, Pipe>(flag);
}

template <pipe_t Pipe>
__aicore__ inline void AicWaitAiv(uint32_t sub, uint16_t flag)
{
    CrossCoreWaitFlag<0x4, Pipe>(static_cast<uint16_t>(flag + sub * kAiv1Shift));
}

template <pipe_t Pipe>
__aicore__ inline void AicSignalAiv(uint32_t sub, uint16_t flag)
{
    CrossCoreSetFlag<0x4, Pipe>(static_cast<uint16_t>(flag + sub * kAiv1Shift));
}

__aicore__ inline void AivSyncPairAfterMte3(uint16_t flag)
{
    CrossCoreSetFlag<0x1, PIPE_MTE3>(flag);
    CrossCoreWaitFlag(flag);
}

// =========================================================================
// Unified Sequence Metadata & O(1) Packed Cache Addressing
// =========================================================================
struct SeqInfo {
    uint32_t batchIdx;
    uint32_t bos;
    uint32_t eos;
    uint32_t len;
    uint32_t numChunks;
    uint64_t groupBaseRow;
    uint64_t groupRows;
    uint64_t groupSeqPos;
};

__aicore__ inline void GetSeqInfo(uint32_t seqId, const FlashGdnGradTilingData &t,
                                  GlobalTensor<int64_t> &seqMetaGm, SeqInfo &info)
{
    if (t.hasSeqMeta != 0U) {
        const uint64_t off = static_cast<uint64_t>(seqId) * 6ULL;
        info.batchIdx = static_cast<uint32_t>(seqMetaGm.GetValue(off + 0ULL));
        info.bos = static_cast<uint32_t>(seqMetaGm.GetValue(off + 1ULL));
        info.len = static_cast<uint32_t>(seqMetaGm.GetValue(off + 2ULL));
        info.eos = info.bos + info.len;
        info.groupBaseRow = static_cast<uint64_t>(seqMetaGm.GetValue(off + 3ULL));
        info.groupRows = static_cast<uint64_t>(seqMetaGm.GetValue(off + 4ULL));
        info.groupSeqPos = static_cast<uint64_t>(seqMetaGm.GetValue(off + 5ULL));
    } else {
        info.batchIdx = seqId;
        info.bos = 0U;
        info.len = t.T;
        info.eos = t.T;
        info.groupBaseRow = 0ULL;
        info.groupRows = static_cast<uint64_t>(t.B) * static_cast<uint64_t>(t.HV);
        info.groupSeqPos = static_cast<uint64_t>(seqId);
    }
    info.numChunks = (info.len + kBt - 1U) / kBt;
}

__aicore__ inline uint64_t CalcCacheRow(const SeqInfo &si, uint32_t hv, uint32_t c, uint32_t HV)
{
    return si.groupBaseRow + static_cast<uint64_t>(c) * si.groupRows +
           si.groupSeqPos * static_cast<uint64_t>(HV) + static_cast<uint64_t>(hv);
}

__aicore__ inline void ComputeFusedSegSpan(uint32_t numChunks, uint32_t wSeg, uint32_t segIdx,
                                           uint32_t &segStart, uint32_t &segChunks)
{
    const uint32_t numSegs = (numChunks + wSeg - 1U) / wSeg;
    if (numSegs <= 1U) {
        segStart = 0U;
        segChunks = numChunks;
        return;
    }
    const uint32_t firstLen = numChunks - (numSegs - 1U) * wSeg;
    if (segIdx == 0U) {
        segStart = 0U;
        segChunks = firstLen;
    } else {
        segStart = firstLen + (segIdx - 1U) * wSeg;
        segChunks = wSeg;
    }
}

constexpr uint32_t kMaxLptSeqs = 64U;

__aicore__ inline void BuildLptSeqOrder(const FlashGdnGradTilingData &t,
                                        GlobalTensor<int64_t> &seqMetaGm,
                                        uint32_t seqOrder[kMaxLptSeqs], bool &useLpt)
{
    useLpt = (t.hasSeqMeta != 0U && t.numSeqs > 1U && t.numSeqs <= kMaxLptSeqs);
    if (!useLpt) {
        return;
    }
    uint32_t seqLen[kMaxLptSeqs];
    for (uint32_t s = 0; s < t.numSeqs; ++s) {
        seqOrder[s] = s;
        seqLen[s] = static_cast<uint32_t>(seqMetaGm.GetValue(static_cast<uint64_t>(s) * 6ULL + 2ULL));
    }
    for (uint32_t i = 1U; i < t.numSeqs; ++i) {
        const uint32_t keyId = seqOrder[i];
        const uint32_t keyLen = seqLen[i];
        uint32_t j = i;
        while (j > 0U && seqLen[j - 1U] < keyLen) {
            seqOrder[j] = seqOrder[j - 1U];
            seqLen[j] = seqLen[j - 1U];
            --j;
        }
        seqOrder[j] = keyId;
        seqLen[j] = keyLen;
    }
}

__aicore__ inline uint32_t GetSerpentineTaskIdx(uint32_t roundIdx, uint32_t coreId, uint32_t coreNum)
{
    const uint32_t lane = ((roundIdx & 1U) == 0U) ? coreId : (coreNum - 1U - coreId);
    return roundIdx * coreNum + lane;
}

__aicore__ inline uint32_t CountTotalSegSlots(const FlashGdnGradTilingData &t,
                                              GlobalTensor<int64_t> &seqMetaGm)
{
    if (t.hasSeqMeta == 0U) {
        const uint32_t numChunks = (t.T + kBt - 1U) / kBt;
        const uint32_t numSegs = (numChunks + t.wSeg - 1U) / t.wSeg;
        return t.numSeqs * numSegs;
    }
    uint32_t total = 0U;
    for (uint32_t s = 0U; s < t.numSeqs; ++s) {
        const uint32_t slen = static_cast<uint32_t>(seqMetaGm.GetValue(static_cast<uint64_t>(s) * 6ULL + 2ULL));
        if (slen > 0U) {
            const uint32_t nc = (slen + kBt - 1U) / kBt;
            total += (nc + t.wSeg - 1U) / t.wSeg;
        }
    }
    return total;
}

__aicore__ inline void LocateSegSlot(uint32_t slot, const FlashGdnGradTilingData &t,
                                     GlobalTensor<int64_t> &seqMetaGm,
                                     uint32_t &seqId, uint32_t &segIdx, SeqInfo &si, uint32_t &numSegs)
{
    if (t.hasSeqMeta == 0U) {
        const uint32_t numChunks = (t.T + kBt - 1U) / kBt;
        numSegs = (numChunks + t.wSeg - 1U) / t.wSeg;
        seqId = slot / numSegs;
        segIdx = slot % numSegs;
        GetSeqInfo(seqId, t, seqMetaGm, si);
        return;
    }
    uint32_t acc = 0U;
    for (uint32_t s = 0U; s < t.numSeqs; ++s) {
        const uint32_t slen = static_cast<uint32_t>(seqMetaGm.GetValue(static_cast<uint64_t>(s) * 6ULL + 2ULL));
        if (slen > 0U) {
            const uint32_t nc = (slen + kBt - 1U) / kBt;
            const uint32_t ns = (nc + t.wSeg - 1U) / t.wSeg;
            if (slot < acc + ns) {
                seqId = s;
                segIdx = slot - acc;
                numSegs = ns;
                GetSeqInfo(s, t, seqMetaGm, si);
                return;
            }
            acc += ns;
        }
    }
    seqId = 0U; segIdx = 0U; numSegs = 0U;
    GetSeqInfo(0U, t, seqMetaGm, si);
}

}  // namespace GdnBwd32

#endif  // FLASH_GDN_GRAD_COMMON_H
