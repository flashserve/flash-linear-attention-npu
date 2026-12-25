/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef FLASH_GDN_GRAD_ARCH22_STRUCT_H
#define FLASH_GDN_GRAD_ARCH22_STRUCT_H

#include <cstdint>

namespace GDN::FlashBwd {

constexpr uint32_t CHUNK_SIZE = 32;
constexpr uint32_t HALF_CHUNK = 16;
constexpr uint32_t MAX_DIM = 128;
constexpr uint32_t MAX_SEG_CHUNKS = 64;
constexpr uint32_t DMA_BLOCK_BYTES = 32;
constexpr uint32_t UB_TOTAL_BYTES = 184 * 1024;
constexpr uint32_t SCRATCH_TOTAL_BYTES = 320 * 1024;

// Two 160 KiB ping-pong slots (Pass 0, 1F-B, 1B, 2, 3, 4)
constexpr uint64_t SCRATCH_SLOT2_BYTES = 160 * 1024;
static_assert(2 * SCRATCH_SLOT2_BYTES <= SCRATCH_TOTAL_BYTES, "2-slot scratch overflow");

constexpr uint64_t FLAG_USE_QK_L2NORM      = 1ULL << 0;
constexpr uint64_t FLAG_USE_GATE           = 1ULL << 1;
constexpr uint64_t FLAG_USE_BETA_SIGMOID   = 1ULL << 2;
constexpr uint64_t FLAG_ALLOW_NEG_EIGVAL   = 1ULL << 3;
constexpr uint64_t FLAG_DISABLE_RECOMPUTE  = 1ULL << 4;
constexpr uint64_t FLAG_HAS_DHT            = 1ULL << 5;
constexpr uint64_t FLAG_HAS_AQK            = 1ULL << 6;
constexpr uint64_t FLAG_HAS_AKK            = 1ULL << 7;
constexpr uint64_t FLAG_HAS_INIT_STATE     = 1ULL << 8;
constexpr uint64_t FLAG_HAS_A_LOG          = 1ULL << 9;
constexpr uint64_t FLAG_HAS_DT_BIAS        = 1ULL << 10;
constexpr uint64_t FLAG_IS_VARLEN          = 1ULL << 11;
constexpr uint64_t FLAG_OUT_DH0            = 1ULL << 12;
constexpr uint64_t FLAG_OUT_DA_LOG         = 1ULL << 13;
constexpr uint64_t FLAG_OUT_DBIAS          = 1ULL << 14;
constexpr uint64_t FLAG_USE_BT64           = 1ULL << 15;
constexpr uint64_t FLAG_CACHE_WINA4K       = 1ULL << 16;

constexpr uint64_t LAYOUT_TND  = 0;
constexpr uint64_t LAYOUT_BSND = 1;
constexpr uint64_t LAYOUT_BNSD = 2;

// Must match op_host/flash_gdn_grad_tiling.h field-for-field.
struct FlashGdnGradTilingData {
    uint64_t batchSize;
    uint64_t seqLen;
    uint64_t numSeqs;
    uint64_t hk;
    uint64_t hv;
    uint64_t groupSize;
    uint64_t dimK;
    uint64_t dimV;
    uint64_t layoutCode;
    uint64_t flags;
    uint64_t scaleBits;
    uint64_t blockDim;
    uint64_t workCount;
    uint64_t segChunks;
    uint64_t maxCkpt;
    uint64_t coreStrideBytes;
    uint64_t globalRedOffset;
    uint64_t ckptBytes;
    uint64_t winSBytes;    // shared window bytes
    uint64_t winRBytes;    // single active head-slot window bytes
    uint64_t winABytes;    // activeHeads * winRBytes
    uint64_t winMetaBytes; // reserved
    uint64_t qOffset;
    uint64_t qBatchStride;
    uint64_t qTokenStride;
    uint64_t qHeadStride;
    uint64_t qDimStride;
    uint64_t kOffset;
    uint64_t kBatchStride;
    uint64_t kTokenStride;
    uint64_t kHeadStride;
    uint64_t kDimStride;
    uint64_t vOffset;
    uint64_t vBatchStride;
    uint64_t vTokenStride;
    uint64_t vHeadStride;
    uint64_t vDimStride;
};

// Offsets inside ONE 160 KiB ping-pong slot (Pass 1F-B, 1B, 2, 3, 4)
namespace Slot2Off {
constexpr uint64_t DH_BF16      = 0;                   // 32 KiB  [K, V] bf16 (Pass 3 dH)
constexpr uint64_t DH_DELTA     = DH_BF16 + 32768;     // 32 KiB  [K, V] bf16 (Pass 2 dS, Pass 3 dH_delta)

// Pass 4 2-chunk x 2-head batched buffers safely alias 0..128 KiB (4 x 32 KiB slots!)
constexpr uint64_t P4_HEAD_STRIDE = 32768;             // 32 KiB per (cSub, h): idx = cSub*2 + h in [0..3]
constexpr uint64_t P4_AQ_AK       = 0;                 // 16 KiB  [64, K] bf16
constexpr uint64_t P4_BQK         = 16384;             // 8 KiB   [32, K] bf16
constexpr uint64_t P4_GAMMA_QK    = 24576;             // 4 KiB   [64, 32] bf16
constexpr uint64_t P4_GAMMA_Q     = 24576;             // 2 KiB   [32, 32] bf16
constexpr uint64_t P4_GAMMA_K     = 26624;             // 2 KiB   [32, 32] bf16
constexpr uint64_t P4_GAMMA_KB    = 28672;             // 2 KiB   [32, 32] bf16 (diag(beta) @ Gamma_k)
constexpr uint64_t P4_HEAD_END    = 30720;             // <= 32768
static_assert(P4_HEAD_END <= P4_HEAD_STRIDE, "P4 per-head scratch overflow");
static_assert(4 * P4_HEAD_STRIDE <= 131072, "P4 2-chunk x 2-head exceeds 128 KiB");

constexpr uint64_t TMP_32V      = DH_DELTA + 32768;    // 8 KiB   [32, V] bf16 (betaV, WS, R_scaled, MdH, P_bg)
constexpr uint64_t TMP_32V_B    = TMP_32V + 8192;      // 8 KiB   [32, V] bf16 (dO_sg in Pass 3)
constexpr uint64_t TMP_64V      = TMP_32V_B + 8192;    // 16 KiB  [64, V] bf16 ([P; dO] in Pass 3)
constexpr uint64_t A_BG_BF16    = TMP_64V + 16384;     // 2 KiB   [32, 32] bf16
constexpr uint64_t A_R_BF16     = A_BG_BF16 + 2048;    // 2 KiB   [32, 32] bf16
constexpr uint64_t CQ_BF16      = A_R_BF16 + 2048;     // 2 KiB   [32, 32] bf16
constexpr uint64_t CQA_BF16     = CQ_BF16 + 2048;      // 2 KiB   [32, 32] bf16
constexpr uint64_t AIV_RED_TMP  = 131072;              // 512 B at 128 KiB (disjoint from P4 0..128 KiB!)
constexpr uint64_t END          = AIV_RED_TMP + 512;

static_assert(CQA_BF16 + 2048 <= AIV_RED_TMP, "Slot2 scratch overlaps AIV_RED_TMP");
static_assert(END <= SCRATCH_SLOT2_BYTES, "Slot2 scratch exceeds 160 KiB");
} // namespace Slot2Off

// Sub-offsets (in floats) inside WinSD(h, c) (512 B = 128 floats, all AIV0/AIV1 halves 64B disjoint!)
namespace WinSdOff {
constexpr uint32_t STATE_DOT_0 = 0;   // AIV0 [0..7]   (bytes 0..32)
constexpr uint32_t STATE_DOT_1 = 16;  // AIV1 [16..23] (bytes 64..96)
constexpr uint32_t KEY_END_0   = 32;  // AIV0 [32..39] (bytes 128..160)
constexpr uint32_t KEY_END_1   = 48;  // AIV1 [48..55] (bytes 192..224)
constexpr uint32_t GLOCAL_0    = 64;  // AIV0 [64..79] (BT32) or [64..95] (BT64)
constexpr uint32_t GLOCAL_1    = 80;  // AIV1 [80..95] (BT32)
constexpr uint32_t GLOCAL64_1  = 96;  // AIV1 [96..127] (BT64: bytes 384..512, exact 512 B!)
} // namespace WinSdOff

// BT=64 (K=128, V=128) Offsets inside 576 KiB scratch:
//   0 .. 336 KiB : Aliased across Fused P1FB+P2 (3x112 KiB) / P3 (3x80 KiB) / P4 (2x168 KiB)
// 336 .. 528 KiB : MiniDH (3x64 KiB FP32 dH state carried across 8-chunk mini-windows)
// 528 .. 556 KiB : Hoisted per-core constant tables (28 KiB, initialized ONCE per kernel!)
namespace Slot2Off64 {
constexpr uint64_t SCRATCH_BT64_BYTES = 568 * 1024;

// Fused P1FB + P2: 3 heads x 112 KiB = 336 KiB <= 344,064 B!
constexpr uint64_t P12_HEAD_STRIDE = 114688;            // 112 KiB per active head (h in 0..2)
constexpr uint64_t P12_ABG_0       = 0;                 //   8 KiB [64, 64] bf16 (-A_bg slot 0)
constexpr uint64_t P12_ABG_1       = P12_ABG_0 + 8192;  //   8 KiB [64, 64] bf16 (-A_bg slot 1)
constexpr uint64_t P12_BV_0        = P12_ABG_1 + 8192;  //  16 KiB [64, 128] bf16 (betaV slot 0)
constexpr uint64_t P12_BV_1        = P12_BV_0 + 16384;  //  16 KiB [64, 128] bf16 (betaV slot 1)
constexpr uint64_t P12_RK_0        = P12_BV_1 + 16384;  //  16 KiB [64, 128] bf16 (rK slot 0)
constexpr uint64_t P12_RK_1        = P12_RK_0 + 16384;  //  16 KiB [64, 128] bf16 (rK slot 1)
constexpr uint64_t P12_DS          = P12_RK_1 + 16384;  //  32 KiB [128, 128] bf16 (dS for General)
constexpr uint64_t P12_LAM16_0     = P12_DS + 0;        // 512 B   [16, 16] bf16 (lam * I_16 slot 0)
constexpr uint64_t P12_LAM16_1     = P12_DS + 512;      // 512 B   [16, 16] bf16 (lam * I_16 slot 1)
constexpr uint64_t P12_END         = P12_DS + 32768;    // 112 KiB exact!
static_assert(P12_END <= P12_HEAD_STRIDE, "BT64 P12 per-head overflow");
static_assert(3 * P12_HEAD_STRIDE <= 344064, "BT64 P12 3-head exceeds 336 KiB");

// Pass 1F-A LbotBf16: placed at +224 KiB (after 2-head P12) so earlyPrps0 overlap on pairCount==2
// NEVER aliases P12(h=0..1) [0..224 KiB) and NEVER touches MINI_DH_BASE [336 KiB..528 KiB).
constexpr uint64_t P1FA_LBOT_BASE  = 2 * P12_HEAD_STRIDE;               // 229,376 B (224 KiB)
constexpr uint64_t P1FA_LBOT_END   = P1FA_LBOT_BASE + 3 * 2 * 8 * 2048; // 327,680 B (320 KiB)
static_assert(P1FA_LBOT_END <= 344064, "BT64 LbotBf16 overlaps MINI_DH_BASE");

// Pass 3: up to 3 heads x 80 KiB = 240 KiB <= 336 KiB!
constexpr uint64_t P23_HEAD_STRIDE = 81920;             //  80 KiB per active head (h in 0..2)
constexpr uint64_t DH_BF16         = 0;                 //  32 KiB [128, 128] bf16
constexpr uint64_t DH_DELTA        = DH_BF16 + 32768;   //  32 KiB [128, 128] bf16 (dH_delta in P3)
constexpr uint64_t TMP_64V         = DH_DELTA + 32768;  //  16 KiB [64, 128] bf16 (P_bg in P3)
constexpr uint64_t P23_END         = TMP_64V + 16384;   //  80 KiB
static_assert(P23_END <= P23_HEAD_STRIDE, "BT64 P23 per-head overflow");
static_assert(3 * P23_HEAD_STRIDE <= 344064, "BT64 P23 3-head exceeds 336 KiB");

// Pass 4 2-slot ping-pong (168 KiB/slot -> 336 KiB total):
// - pairCount <= 3: Direct 50/50 head-split layout (3 x 52 KiB = 156 KiB <= 160 KiB!)
// - pairCount >= 4: GVA Sum Theorem layout (48 KiB shared + 4 x 4 KiB = 64 KiB <= 160 KiB)
constexpr uint64_t P4_SLOT_STRIDE   = 172032;           // 168 KiB per ping-pong slot (s = c & 1)
// (A) Direct per-head layout (pairCount <= 3)
constexpr uint64_t P4_D_HEAD_STRIDE = 53248;            //  52 KiB per head
constexpr uint64_t P4_D_AQ          = 0;                //  16 KiB [64, 128] bf16 (dO_sg@S^T + Gamma_q@K)
constexpr uint64_t P4_D_BQK         = 16384;            //  16 KiB [64, 128] bf16 (B_all)
constexpr uint64_t P4_D_GAMMA_Q     = 32768;            //   8 KiB [64, 64] bf16
constexpr uint64_t P4_D_GAMMA_KB    = 40960;            //   8 KiB [64, 64] bf16
constexpr uint64_t P4_D_DOTB        = 49152;            // 512 B   [64] fp32
static_assert(3 * P4_D_HEAD_STRIDE <= 163840, "BT64 P4 direct 3-head overlaps AIV_RED_TMP");
// (B) GVA Sum Theorem layout (pairCount >= 4)
constexpr uint64_t P4_GAMMA_Q_SUM   = 0;                //   8 KiB [64, 64] bf16 (sum_h Gamma_q)
constexpr uint64_t P4_GAMMA_KB_SUM  = 8192;             //   8 KiB [64, 64] bf16 (sum_h Gamma_kb)
constexpr uint64_t P4_BQK_SUM       = 16384;            //  16 KiB [64, 128] bf16 (shared B_all_sum)
constexpr uint64_t P4_AQ_SUM        = 32768;            //  16 KiB [64, 128] bf16 (shared Gamma_q_sum @ K)
constexpr uint64_t P4_HEADS_BASE    = 49152;            //  48 KiB
constexpr uint64_t P4_HEAD_STRIDE   = 4096;             //   4 KiB per head (only 4 dot vecs = 1 KiB!)
constexpr uint64_t P4_DOTB          = 0;                // 256 B  [64] fp32 (rowsum(Gamma_k * KK))
constexpr uint64_t P4_DOTDK         = 256;              // 256 B  [64] fp32 (beta*dotB + colsum(Gamma_kb * KK))
constexpr uint64_t P4_DOTC          = 512;              // 256 B  [64] fp32 (rowsum(Gamma_q * QK))
constexpr uint64_t P4_DOTDQ         = 768;              // 256 B  [64] fp32 (colsum(Gamma_q * QK))
constexpr uint64_t P4_HEAD_END      = 1024;
constexpr uint64_t AIV_RED_TMP      = 163840;           // 512 B at 160 KiB inside slot 0
static_assert(P4_HEAD_END <= P4_HEAD_STRIDE, "BT64 P4 per-head overflow");
static_assert(P4_HEADS_BASE + 4 * P4_HEAD_STRIDE <= AIV_RED_TMP, "BT64 P4 4-head overlaps AIV_RED_TMP");
static_assert(AIV_RED_TMP + 512 <= P4_SLOT_STRIDE, "BT64 P4 slot exceeds 168 KiB");
static_assert(2 * P4_SLOT_STRIDE <= 344064, "BT64 P4 2-slot exceeds 336 KiB");

// Mini-window dH handoff buffer (3 heads x 64 KiB FP32 = 192 KiB at +336 KiB .. +528 KiB!)
// For pairCount >= 2 (Cube-L1 resident dH):
//   +0 .. +96 KiB   : MiniDhBf16(0..2) (3 x 32 KiB)
//   +96 .. +120 KiB : P3StateDotMat(0..2, 0..7) (3 x 8 x 1 KiB FP32 16x16 trace mats)
//   +120 .. +132 KiB: P3Lam16(0..2, 0..7) (3 x 8 x 512 B BF16 lam*I_16)
//   +132 .. +180 KiB: P3PBf16(s=1, 0..2) (3 x 16 KiB)
constexpr uint64_t MINI_DH_BASE        = 344064;                    // 336 KiB (512B aligned)
constexpr uint64_t MINI_DH_STRIDE      = 65536;                     //  64 KiB per head (FP32, pairCount==1)
constexpr uint64_t MINI_DH_BF16_STRIDE = 32768;                     //  32 KiB per head (BF16, pairCount>=2)
constexpr uint64_t P3_SDOT_BASE        = MINI_DH_BASE + 98304;      // 432 KiB (3 x 8 x 1024 B = 24 KiB)
constexpr uint64_t P3_LAM16_BASE       = P3_SDOT_BASE + 24576;      // 456 KiB (3 x 8 x 512 B = 12 KiB)
constexpr uint64_t P3_P_SLOT1_BASE     = P3_LAM16_BASE + 12288;     // 468 KiB (3 x 16 KiB = 48 KiB -> ends 516 KiB <= 528 KiB!)
constexpr uint64_t MINI_DH_END         = MINI_DH_BASE + 3 * MINI_DH_STRIDE; // 540,672 B (528 KiB)
static_assert(P3_P_SLOT1_BASE + 3 * 16384 <= MINI_DH_END, "BT64 P3_P_SLOT1 overflows MINI_DH_END");

// Hoisted per-core constant tables (initialized ONCE per kernel launch at +528 KiB .. +556 KiB!)
constexpr uint64_t CONST_BASE          = MINI_DH_END;               // 540,672 B (528 KiB)
constexpr uint64_t CONST_PREFIX_OFFS   = CONST_BASE + 0;            // 2048 B (6 x 64 uint32)
constexpr uint64_t CONST_SUFFIX_OFFS   = CONST_BASE + 2048;         // 2048 B (6 x 64 uint32)
constexpr uint64_t CONST_EYE64_BF16    = CONST_BASE + 4096;         // 8192 B (32x32 eye32 + 32x32 strictU32 bf16)
constexpr uint64_t CONST_MLE64_BF16    = CONST_BASE + 12288;        // 8192 B (64 x 64 bf16 i >= j)
constexpr uint64_t CONST_NEG_MSL64_BF16= CONST_BASE + 20480;        // 8192 B (64 x 64 bf16 -(i > j))
constexpr uint64_t CONST_FLIP32_OFFS   = CONST_BASE + 28672;        // 4096 B (1024 uint32 180-deg flip byte offs)
constexpr uint64_t CONST_MASKSL32_U16  = CONST_BASE + 32768;        // 2048 B (32x32 uint16 r > c ? 0xFFFF : 0)
constexpr uint64_t CONST_MASKSU32_U16  = CONST_BASE + 34816;        // 2048 B (32x32 uint16 r < c ? 0xFFFF : 0)
constexpr uint64_t CONST_EYE32_U16     = CONST_BASE + 36864;        // 2048 B (32x32 uint16 r == c ? 0x3F80 : 0)
constexpr uint64_t CONST_END           = CONST_BASE + 38912;        // 579,584 B <= 581,632 B (568 KiB)
static_assert(CONST_END <= SCRATCH_BT64_BYTES, "BT64 const tables exceed 568 KiB");
} // namespace Slot2Off64

// Window chunk meta: 8 rows of 32 fp32 per chunk = 1024 bytes.
namespace MetaRow {
constexpr uint32_t G_CUMSUM  = 0;
constexpr uint32_t GAMMA     = 1;
constexpr uint32_t R_DECAY   = 2;
constexpr uint32_t BETA_EFF  = 3;
constexpr uint32_t G_STEP    = 4;
constexpr uint32_t DG_GATE   = 5;
constexpr uint32_t DB_ACT    = 6;
constexpr uint32_t DB_WRITE  = 7;
constexpr uint32_t ROW_ELEMS = 32;
constexpr uint32_t CHUNK_ELEMS = 8 * ROW_ELEMS;
} // namespace MetaRow

} // namespace GDN::FlashBwd

#endif // FLASH_GDN_GRAD_ARCH22_STRUCT_H
