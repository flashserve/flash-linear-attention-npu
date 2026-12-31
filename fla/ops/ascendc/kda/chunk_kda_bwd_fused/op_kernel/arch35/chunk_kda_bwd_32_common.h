#pragma once

#include "../common_headers.h"

namespace KdaBackward {
// One FP32 dA (padded to 16) and 128 FP32 dBias values per AIV.
constexpr uint32_t GateWidth = 144;
// One task owns one sequence/head. Only its last partial chunk uses scratch.
enum Tile : uint32_t {
    Q = 0,
    K = 8192,
    V = 16384,
    QG = 24576,
    KG = 32768,
    VN = 40960,
    DO = 49152,
    G = 57344,
    RAW = 73728,
    AQK = 90112,
    AKK = 92160,
    BETA = 94208,
    QR = 94336,
    KR = 94464,
    TileBytes = 94720
};

struct Sequence {
    uint64_t head, token, gate, state, length;
    GM_ADDR tail = nullptr;

    __aicore__ inline void Init(uint64_t task, uint64_t heads, uint64_t stride, GM_ADDR ranges, GM_ADDR workspace)
    {
        const uint64_t seq = task / heads;
        head = task % heads;
        uint64_t start = 0;
        length = stride;
        uint64_t first = seq * ((stride + 31) / 32);
        uint64_t batch = seq;
        if (ranges != nullptr) {
            const auto *entry = reinterpret_cast<__gm__ int64_t *>(ranges) + seq * 3;
            start = entry[0];
            length = entry[1];
            first = entry[2];
            batch = 0;
        }
        token = (batch * heads + head) * stride + start;
        gate = (batch * stride + start) * heads + head;
        state = first * heads + head;
        if (length % 32 != 0) {
            tail = workspace + task * TileBytes;
        }
    }

    __aicore__ inline bool Partial(int64_t c) const
    {
        return tail != nullptr && c == length / 32;
    }

    template <class T>
    __aicore__ inline __gm__ T *Read(uint64_t base, int64_t c, uint64_t offset, Tile tile) const
    {
        return Partial(c) ? reinterpret_cast<__gm__ T *>(tail + tile) : reinterpret_cast<__gm__ T *>(base) + offset;
    }

    template <class T>
    __aicore__ inline void Pad(uint64_t base, Tile field, uint32_t width, uint32_t stride = 1)
    {
        const uint32_t n = length % 32;
        const uint64_t row = (field == DO || field == RAW) ? gate : token;
        AscendC::GlobalTensor<T> src, dst;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(base) + (row + (length - n) * stride) * width);
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(tail + field));
        AscendC::LocalTensor<float> scratch(AscendC::TPosition::VECCALC, 0, 4096);
        auto buf = scratch.ReinterpretCast<T>();
        AscendC::Duplicate(scratch, 0.0f, 4096);
        AscendC::PipeBarrier<PIPE_ALL>();
        // The scan uses the last valid prefix even when the chunk ends before row 31.
        if (width == 1) {
            AscendC::DataCopyPad(buf, src, AscendC::DataCopyExtParams{1, n * uint32_t(sizeof(T)), 0, 0, 0},
                                 AscendC::DataCopyPadExtParams<T>{true, 0, 0, 0});
        } else {
            const uint32_t rowBytes = width * sizeof(T);
            AscendC::DataCopyPad(buf, src, AscendC::DataCopyExtParams{
                static_cast<uint16_t>(n), rowBytes, (stride - 1) * rowBytes, 0, 0},
                AscendC::DataCopyPadExtParams<T>{false, 0, 0, 0});
            if (field == G) {
                for (uint32_t i = n; i < 32; ++i) {
                    AscendC::DataCopy(buf[i * width], src[(n - 1) * width], width);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(dst, buf, 32 * width);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
};
} // namespace KdaBackward

namespace KdaBackward {
enum class Phase { Fill, Steady, Drain };

enum Event : uint32_t {
    FIXtoMTE3_L1Release = 0,
    FIXtoMTE3_UBReady = 2,
    FIXtoV_UBReady = 3,
    MTE1toV_UBReady = 5,
    VtoFIX_UBRelease = 6,
    VtoMTE1_UBRelease = 8,
    MTE3toMTE1_L1Ready = 9,
    MTE3toMTE1_UBRelease = 11,
    MTE1toMTE3_L1Release = 12,
    MTE3toFIX_UBRelease = 14,
};

// Cube and Vector share physical slots. UB addresses use 512-byte units,
// L1 addresses use KiB. Slot 30 reserves 32 KiB for the FP32 recurrence.
// The u1 suffix denotes the second chunk of the unrolled pair.
struct Layout {
    const uint32_t addrUB[31] = {0,   54,  70,  78,  86,  102, 118, 134, 134, 198, 200, 216, 216, 232, 233, 235,
                                 235, 251, 267, 269, 323, 339, 339, 355, 371, 403, 411, 427, 429, 430, 432};
    const uint32_t prep_da_raw = 17;
    const uint32_t prep_da_post = 25;
    const uint32_t prep_da_vec = 2;
    const uint32_t prep_dq_ub = 23;
    const uint32_t prep_dv0_ub = 17;
    const uint32_t dhu_gk = 27;
    const uint32_t dhu_h_ub = 8;
    const uint32_t dhu_rh = 18;
    const uint32_t dhu_rh_full = 14;
    const uint32_t dhu_state = 24;
    const uint32_t dhu_partial = 13;
    const uint32_t dhu_dh = 24;
    const uint32_t dhu_ds_acc = 16;
    const uint32_t dhu_dvs = 2;
    const uint32_t dhu_tq = 8;
    const uint32_t dhu_tw = 8;
    const uint32_t fin_vec_in = 19;
    const uint32_t fin_dvb = 26;
    const uint32_t fin_dks = 22;
    const uint32_t fin_dkgb = 4;
    const uint32_t fin_dv = 3;
    const uint32_t fin_bke_nz = 22;
    const uint32_t fin_dk_base = 5;
    const uint32_t fin_db_base = 9;
    const uint32_t fin_dg_base = 16;
    const uint32_t fin_gate_state = 18;
    const uint32_t fin_gate_state_remote = 10;
    const uint32_t fin_dw_bf = 6;
    const uint32_t fin_dak_raw = 20;
    const uint32_t fin_dak = 22;
    const uint32_t fin_x_ub = 22;
    const uint32_t fin_y_ub = 12;
    const uint32_t fin_z_ub = 4;
    const uint32_t fin_dg_x = 1;
    const uint32_t fin_dg_y = 20;
    const uint32_t fin_kneg = 24;
    const uint32_t fin_qpos = 12;
    const uint32_t fin_bkpos = 23;
    const uint32_t fin_kneg_b1 = 10;
    const uint32_t fin_qpos_b1 = 1;
    const uint32_t fin_bkpos_b1 = 8;
    const uint32_t fin_dq = 26;
    const uint32_t fin_dk = 25;
    const uint32_t fin_dk_y = 22;
    const uint32_t fin_db = 29;
    const uint32_t fin_dg_intra = 10;
    const uint32_t fin_dg = 12;
    const uint32_t gate_suffix = 18;
    const uint32_t gate_suffix_vec = 4;
    const uint32_t gate_suffix_remote = 8;
    const uint32_t gate_out = 27;
    const uint32_t prep_da_raw_u1 = 12;
    const uint32_t prep_da_post_u1 = 25;
    const uint32_t prep_da_vec_u1 = 3;
    const uint32_t prep_dq_ub_u1 = 12;
    const uint32_t prep_dv0_ub_u1 = 16;
    const uint32_t dhu_gk_u1 = 29;
    const uint32_t dhu_h_ub_u1 = 8;
    const uint32_t dhu_rh_u1 = 18;
    const uint32_t dhu_rh_full_u1 = 14;
    const uint32_t dhu_state_u1 = 24;
    const uint32_t dhu_partial_u1 = 28;
    const uint32_t dhu_dh_u1 = 24;
    const uint32_t dhu_ds_acc_u1 = 1;
    const uint32_t dhu_dvs_u1 = 20;
    const uint32_t dhu_tq_u1 = 8;
    const uint32_t dhu_tw_u1 = 8;
    const uint32_t fin_vec_in_u1 = 0;
    const uint32_t fin_dvb_u1 = 6;
    const uint32_t fin_dks_u1 = 24;
    const uint32_t fin_dkgb_u1 = 22;
    const uint32_t fin_dv_u1 = 17;
    const uint32_t fin_bke_nz_u1 = 22;
    const uint32_t fin_dk_base_u1 = 16;
    const uint32_t fin_db_base_u1 = 9;
    const uint32_t fin_dg_base_u1 = 20;
    const uint32_t fin_gate_state_u1 = 18;
    const uint32_t fin_gate_state_remote_u1 = 1;
    const uint32_t fin_dw_bf_u1 = 26;
    const uint32_t fin_dak_raw_u1 = 2;
    const uint32_t fin_dak_u1 = 22;
    const uint32_t fin_x_ub_u1 = 23;
    const uint32_t fin_y_ub_u1 = 6;
    const uint32_t fin_z_ub_u1 = 22;
    const uint32_t fin_dg_x_u1 = 4;
    const uint32_t fin_dg_y_u1 = 20;
    const uint32_t fin_kneg_u1 = 10;
    const uint32_t fin_qpos_u1 = 8;
    const uint32_t fin_bkpos_u1 = 4;
    const uint32_t fin_kneg_b1_u1 = 1;
    const uint32_t fin_qpos_b1_u1 = 5;
    const uint32_t fin_bkpos_b1_u1 = 23;
    const uint32_t fin_dq_u1 = 25;
    const uint32_t fin_dk_u1 = 2;
    const uint32_t fin_dk_y_u1 = 12;
    const uint32_t fin_db_u1 = 27;
    const uint32_t fin_dg_intra_u1 = 23;
    const uint32_t fin_dg_u1 = 6;
    const uint32_t gate_suffix_u1 = 22;
    const uint32_t gate_suffix_vec_u1 = 8;
    const uint32_t gate_suffix_remote_u1 = 12;
    const uint32_t gate_out_u1 = 29;

    const uint32_t addrL1[31] = {0,   10,  20,  30,  40,  50,  100, 110, 120, 130, 140, 150, 160, 170, 180,
                                 190, 200, 210, 226, 236, 246, 262, 272, 282, 298, 330, 362, 394, 426, 458};
    const uint32_t prep_l1 = 29;
    const uint32_t prep_da = 1;
    const uint32_t dhu_l1 = 29;
    const uint32_t dhu_kg_l1 = 2;
    const uint32_t dhu_rh_l1 = 0;
    const uint32_t dhu_dh_l1 = 25;
    const uint32_t dhu_dvs_l1 = 28;
    const uint32_t fin_l1 = 10;
    const uint32_t fin_bke_l1 = 4;
    const uint32_t fin_gate_state_l1 = 6;
    const uint32_t fin_dw_l1 = 20;
    const uint32_t fin_kneg_l1 = 26;
    const uint32_t fin_qpos_l1 = 20;
    const uint32_t fin_bkpos_l1 = 23;
    const uint32_t fin_kneg_b1_l1 = 27;
    const uint32_t fin_qpos_b1_l1 = 24;
    const uint32_t fin_bkpos_b1_l1 = 17;
    const uint32_t fin_dak_l1 = 0;
    const uint32_t gate_suffix_l1 = 4;
    const uint32_t prep_l1_u1 = 5;
    const uint32_t prep_da_u1 = 0;
    const uint32_t dhu_l1_u1 = 5;
    const uint32_t dhu_kg_l1_u1 = 1;
    const uint32_t dhu_rh_l1_u1 = 25;
    const uint32_t dhu_dh_l1_u1 = 28;
    const uint32_t dhu_dvs_l1_u1 = 4;
    const uint32_t fin_l1_u1 = 16;
    const uint32_t fin_bke_l1_u1 = 4;
    const uint32_t fin_gate_state_l1_u1 = 15;
    const uint32_t fin_dw_l1_u1 = 25;
    const uint32_t fin_kneg_l1_u1 = 26;
    const uint32_t fin_qpos_l1_u1 = 28;
    const uint32_t fin_bkpos_l1_u1 = 27;
    const uint32_t fin_kneg_b1_l1_u1 = 24;
    const uint32_t fin_qpos_b1_l1_u1 = 17;
    const uint32_t fin_bkpos_b1_l1_u1 = 23;
    const uint32_t fin_dak_l1_u1 = 7;
    const uint32_t gate_suffix_l1_u1 = 27;

    const uint32_t addrL0A[9] = {0, 16, 32, 40, 40, 40, 40, 48};
    const uint32_t prep_aa = 6;
    const uint32_t prep_qa = 7;
    const uint32_t prep_va = 6;
    const uint32_t dhu_dsa = 7;
    const uint32_t dhu_tqa = 1;
    const uint32_t dhu_twa = 2;
    const uint32_t fin_dvba = 2;
    const uint32_t fin_dksa = 7;
    const uint32_t fin_dkgba = 7;
    const uint32_t fin_dkgba1 = 7;
    const uint32_t fin_daka = 7;
    const uint32_t fin_ix0a0 = 2;
    const uint32_t fin_ix0a1 = 1;
    const uint32_t fin_ix0a2 = 2;
    const uint32_t fin_ix1a0 = 2;
    const uint32_t fin_ix1a1 = 2;
    const uint32_t fin_ix1a2 = 2;
    const uint32_t fin_iy0a0 = 1;
    const uint32_t fin_iy0a1 = 7;
    const uint32_t fin_iy0a2 = 1;
    const uint32_t fin_iy1a0 = 7;
    const uint32_t fin_iy1a1 = 7;
    const uint32_t fin_iy1a2 = 1;
    const uint32_t prep_aa_u1 = 6;
    const uint32_t prep_qa_u1 = 7;
    const uint32_t prep_va_u1 = 2;
    const uint32_t dhu_dsa_u1 = 7;
    const uint32_t dhu_tqa_u1 = 1;
    const uint32_t dhu_twa_u1 = 6;
    const uint32_t fin_dvba_u1 = 2;
    const uint32_t fin_dksa_u1 = 7;
    const uint32_t fin_dkgba_u1 = 7;
    const uint32_t fin_dkgba1_u1 = 7;
    const uint32_t fin_daka_u1 = 7;
    const uint32_t fin_ix0a0_u1 = 2;
    const uint32_t fin_ix0a1_u1 = 6;
    const uint32_t fin_ix0a2_u1 = 1;
    const uint32_t fin_ix1a0_u1 = 2;
    const uint32_t fin_ix1a1_u1 = 6;
    const uint32_t fin_ix1a2_u1 = 2;
    const uint32_t fin_iy0a0_u1 = 7;
    const uint32_t fin_iy0a1_u1 = 1;
    const uint32_t fin_iy0a2_u1 = 7;
    const uint32_t fin_iy1a0_u1 = 1;
    const uint32_t fin_iy1a1_u1 = 7;
    const uint32_t fin_iy1a2_u1 = 1;

    const uint32_t addrL0B[9] = {0, 0, 16, 24, 24, 24, 24, 32};
    const uint32_t prep_ab = 6;
    const uint32_t prep_qb = 7;
    const uint32_t prep_vb = 6;
    const uint32_t dhu_dsb = 7;
    const uint32_t dhu_tqb = 1;
    const uint32_t dhu_twb = 2;
    const uint32_t fin_dvbb = 2;
    const uint32_t fin_dksb = 7;
    const uint32_t fin_dkgbb = 7;
    const uint32_t fin_dkgbb1 = 7;
    const uint32_t fin_dakb = 7;
    const uint32_t fin_ix0b0 = 2;
    const uint32_t fin_ix0b1 = 1;
    const uint32_t fin_ix0b2 = 2;
    const uint32_t fin_ix1b0 = 2;
    const uint32_t fin_ix1b1 = 2;
    const uint32_t fin_ix1b2 = 2;
    const uint32_t fin_iy0b0 = 1;
    const uint32_t fin_iy0b1 = 7;
    const uint32_t fin_iy0b2 = 1;
    const uint32_t fin_iy1b0 = 7;
    const uint32_t fin_iy1b1 = 7;
    const uint32_t fin_iy1b2 = 1;
    const uint32_t prep_ab_u1 = 6;
    const uint32_t prep_qb_u1 = 7;
    const uint32_t prep_vb_u1 = 2;
    const uint32_t dhu_dsb_u1 = 7;
    const uint32_t dhu_tqb_u1 = 1;
    const uint32_t dhu_twb_u1 = 6;
    const uint32_t fin_dvbb_u1 = 2;
    const uint32_t fin_dksb_u1 = 7;
    const uint32_t fin_dkgbb_u1 = 7;
    const uint32_t fin_dkgbb1_u1 = 7;
    const uint32_t fin_dakb_u1 = 7;
    const uint32_t fin_ix0b0_u1 = 2;
    const uint32_t fin_ix0b1_u1 = 6;
    const uint32_t fin_ix0b2_u1 = 1;
    const uint32_t fin_ix1b0_u1 = 2;
    const uint32_t fin_ix1b1_u1 = 6;
    const uint32_t fin_ix1b2_u1 = 2;
    const uint32_t fin_iy0b0_u1 = 7;
    const uint32_t fin_iy0b1_u1 = 1;
    const uint32_t fin_iy0b2_u1 = 7;
    const uint32_t fin_iy1b0_u1 = 1;
    const uint32_t fin_iy1b1_u1 = 7;
    const uint32_t fin_iy1b2_u1 = 1;

    const uint32_t addrL0C[9] = {0, 16, 24, 32, 48, 64, 128, 192};
    const uint32_t prep_ac = 2;
    const uint32_t prep_qc = 4;
    const uint32_t prep_vc = 4;
    const uint32_t dhu_dsc = 6;
    const uint32_t dhu_tqc = 7;
    const uint32_t dhu_twc = 5;
    const uint32_t fin_dvbc = 7;
    const uint32_t fin_dksc = 7;
    const uint32_t fin_dkgbc = 3;
    const uint32_t fin_dkgbc0 = 3;
    const uint32_t fin_dakc = 5;
    const uint32_t fin_ix0c1 = 3;
    const uint32_t fin_ix0c2 = 3;
    const uint32_t fin_ix0c0 = 3;
    const uint32_t fin_ix1c1 = 0;
    const uint32_t fin_ix1c2 = 0;
    const uint32_t fin_ix1c0 = 0;
    const uint32_t fin_iy0c1 = 5;
    const uint32_t fin_iy0c2 = 5;
    const uint32_t fin_iy0c0 = 5;
    const uint32_t fin_iy1c1 = 1;
    const uint32_t fin_iy1c2 = 1;
    const uint32_t fin_iy1c0 = 1;
    const uint32_t prep_ac_u1 = 2;
    const uint32_t prep_qc_u1 = 5;
    const uint32_t prep_vc_u1 = 7;
    const uint32_t dhu_dsc_u1 = 6;
    const uint32_t dhu_tqc_u1 = 6;
    const uint32_t dhu_twc_u1 = 6;
    const uint32_t fin_dvbc_u1 = 7;
    const uint32_t fin_dksc_u1 = 4;
    const uint32_t fin_dkgbc_u1 = 6;
    const uint32_t fin_dkgbc0_u1 = 6;
    const uint32_t fin_dakc_u1 = 7;
    const uint32_t fin_ix0c1_u1 = 0;
    const uint32_t fin_ix0c2_u1 = 0;
    const uint32_t fin_ix0c0_u1 = 0;
    const uint32_t fin_ix1c1_u1 = 4;
    const uint32_t fin_ix1c2_u1 = 4;
    const uint32_t fin_ix1c0_u1 = 4;
    const uint32_t fin_iy0c1_u1 = 2;
    const uint32_t fin_iy0c2_u1 = 2;
    const uint32_t fin_iy0c0_u1 = 2;
    const uint32_t fin_iy1c1_u1 = 7;
    const uint32_t fin_iy1c2_u1 = 7;
    const uint32_t fin_iy1c0_u1 = 7;
};
} // namespace KdaBackward

namespace KdaBackward {
class CubeSync {
public:
    uint32_t cnt[16] = {};

    __aicore__ inline void Init()
    {
        for (int i = 0; i < 8; i++) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(i);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(i);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(i);
        }
    }

    template <uint32_t type>
    __aicore__ inline void Signal()
    {
        if constexpr (type == FIXtoMTE3_L1Release || type == FIXtoV_UBReady) {
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(type + ((cnt[type] / 15) & 1));
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(type + ((cnt[type] / 15) & 1) + 16);
            cnt[type]++;
        } else if constexpr (type == FIXtoMTE3_UBReady) {
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(type);
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(type + 16);
        } else if constexpr (type == MTE1toMTE3_L1Release) {
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(type + ((cnt[type] / 15) & 1));
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(type + ((cnt[type] / 15) & 1) + 16);
            cnt[type]++;
        } else if constexpr (type == MTE1toV_UBReady) {
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(type);
            AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(type + 16);
        }
    }

    // The schedule already expanded the producer FIFO for Fill/Steady/Drain.
    // A single pair has no steady phase and uses its own boundary counts.
    template <uint32_t type, uint32_t count>
    __aicore__ inline void Wait()
    {
#pragma unroll
        for (uint32_t i = 0; i < count; ++i) {
            if constexpr (type == VtoFIX_UBRelease || type == MTE3toFIX_UBRelease) {
                AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(type + ((cnt[type] / 15) & 1));
                AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(type + ((cnt[type] / 15) & 1) + 16);
                cnt[type]++;
            }
            if constexpr (type == MTE3toMTE1_L1Ready) {
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(type + ((cnt[type] / 15) & 1));
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(type + ((cnt[type] / 15) & 1) + 16);
                cnt[type]++;
            }
            if constexpr (type == VtoMTE1_UBRelease || type == MTE3toMTE1_UBRelease) {
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(type);
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(type + 16);
            }
        }
    }

    __aicore__ inline void Finalize()
    {
        for (int i = 0; i < 8; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(i);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(i);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(i);
        }
    }
};


} // namespace KdaBackward

namespace KdaBackward {
class VectorSync {
public:
    uint32_t cnt[16] = {};

    __aicore__ inline void Init()
    {
        for (int i = 0; i < 8; i++) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(i);
        }
    }

    template <uint32_t type>
    __aicore__ inline void Signal()
    {
        if constexpr (type == VtoFIX_UBRelease) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(type + ((cnt[type] / 15) & 1));
            cnt[type]++;
        } else if constexpr (type == VtoMTE1_UBRelease) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(type);
        } else if constexpr (type == MTE3toFIX_UBRelease || type == MTE3toMTE1_L1Ready) {
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(type + ((cnt[type] / 15) & 1));
            cnt[type]++;
        } else if constexpr (type == MTE3toMTE1_UBRelease) {
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(type);
        }
    }

    // The schedule already expanded the producer FIFO for Fill/Steady/Drain.
    // A single pair has no steady phase and uses its own boundary counts.
    template <uint32_t type, uint32_t count>
    __aicore__ inline void Wait()
    {
#pragma unroll
        for (uint32_t i = 0; i < count; ++i) {
            if constexpr (type == FIXtoV_UBReady)
                AscendC::CrossCoreWaitFlag<4, PIPE_V>(type + ((cnt[type] / 15) & 1));
            if constexpr (type == MTE1toV_UBReady)
                AscendC::CrossCoreWaitFlag<4, PIPE_V>(type);
            if constexpr (type == FIXtoMTE3_L1Release || type == MTE1toMTE3_L1Release)
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(type + ((cnt[type] / 15) & 1));
            if constexpr (type == FIXtoMTE3_UBReady)
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(type);
            cnt[type]++;
        }
    }

    __aicore__ inline void Finalize()
    {
        for (int i = 0; i < 8; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(i);
        }
    }
};


} // namespace KdaBackward
