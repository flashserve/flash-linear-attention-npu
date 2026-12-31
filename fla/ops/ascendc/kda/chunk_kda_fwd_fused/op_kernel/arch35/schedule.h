#pragma once

#include "chunk_kda_fwd_32_common.h"
#if defined(__DAV_C310_CUBE__)
#include "chunk_kda_fwd_32_matmul.h"
#elif defined(__DAV_C310_VEC__)
#include "chunk_kda_fwd_32_vec.h"
#endif

namespace KdaForward::Chunk32::H1U2
{
// Shared solver layout. UB offsets are per AIV in 512 B units; L1 and L0 use KiB.
struct Slots {
    // Resident state, input staging and scratch use the same 512-byte unit as addrUB.
    static constexpr uint32_t Unroll = 2;
    // Slot 0 holds KI-A after m1_h1 is consumed and before the next v_kds2_h0.
    static constexpr uint32_t KiAUb = 0;
    static constexpr uint32_t Scratch = 0;
    static constexpr uint32_t InputBase = 354;
    static constexpr uint32_t InputSlots = 2;
    static constexpr uint32_t DtSlots = 2;
    static constexpr uint32_t TempStride = 5;
    __aicore__ static inline uint32_t StateSlot(uint32_t)
    {
        return 166;
    }

    static constexpr uint32_t addrUB[31] = {0,   9,   10,  42,  43,  43,  43,  45,  53,  53,
                                            53,  55,  56,  65,  82,  99,  115, 132, 133, 133,
                                            134, 150, 166, 230, 247, 263, 280, 296, 305, 337, 26};
    static constexpr uint32_t fp_s1_h0 = 22;
    static constexpr uint32_t fp_s2_partial_h0 = 22;
    static constexpr uint32_t fp_s2_h0 = 22;
    static constexpr uint32_t fp_s1_partial_h0 = 22;
    static constexpr uint32_t qn1_ub_h0 = 2;
    static constexpr uint32_t qn_ub_h0 = 2;
    static constexpr uint32_t kn1_ub_h0 = 24;
    static constexpr uint32_t kn_ub_h0 = 24;
    static constexpr uint32_t beta1_ub_h0 = 6;
    static constexpr uint32_t beta_ub_h0 = 6;
    static constexpr uint32_t beta2_ub_h0 = 13;
    static constexpr uint32_t gamma1_pre_ub_h0 = 1;
    static constexpr uint32_t gamma2_pre_ub_h0 = 1;
    static constexpr uint32_t gamma_pre_ub_h0 = 1;
    static constexpr uint32_t qd_ub_h0 = 28;
    static constexpr uint32_t qd2_ub_h0 = 14;
    static constexpr uint32_t kd_ub_h0 = 16;
    static constexpr uint32_t kd2_ub_h0 = 15;
    static constexpr uint32_t ki_ub_h0 = 13;
    static constexpr uint32_t kr_ub_h0 = 23;
    static constexpr uint32_t gamma_ub_h0 = 6;
    static constexpr uint32_t kdki_ub_h0 = 23;
    static constexpr uint32_t qdki_ub_h0 = 24;
    static constexpr uint32_t l_ub_h0 = 29;
    static constexpr uint32_t mqk_ub_h0 = 15;
    static constexpr uint32_t m_ub_h0 = 25;
    static constexpr uint32_t m1_ub_h0 = 7;
    static constexpr uint32_t s1_partial_ub_h0 = 28;
    static constexpr uint32_t s1_ub_h0 = 28;
    static constexpr uint32_t ss1_ub_h0 = 3;
    static constexpr uint32_t kds1_ub_h0 = 25;
    static constexpr uint32_t v_kds1_ub_h0 = 27;
    static constexpr uint32_t out1_ub_h0 = 2;
    static constexpr uint32_t s1_delta_ub1_h0 = 15;
    static constexpr uint32_t s1_delta_ub2_h0 = 21;
    static constexpr uint32_t s1_delta_ub3_h0 = 20;
    static constexpr uint32_t s1_delta_ub4_h0 = 29;
    static constexpr uint32_t s2_partial_ub_h0 = 2;
    static constexpr uint32_t s2_ub_h0 = 2;
    static constexpr uint32_t ss2_ub_h0 = 24;
    static constexpr uint32_t kds2_ub_h0 = 25;
    static constexpr uint32_t v_kds2_ub_h0 = 0;
    static constexpr uint32_t out2_ub_h0 = 14;
    static constexpr uint32_t s2_delta_ub1_h0 = 25;
    static constexpr uint32_t s2_delta_ub2_h0 = 23;
    static constexpr uint32_t s2_delta_ub3_h0 = 16;
    static constexpr uint32_t s2_delta_ub4_h0 = 13;
    static constexpr uint32_t fp_s1_h1 = 22;
    static constexpr uint32_t fp_s2_partial_h1 = 22;
    static constexpr uint32_t fp_s2_h1 = 22;
    static constexpr uint32_t fp_s1_partial_h1 = 22;
    static constexpr uint32_t qn1_ub_h1 = 20;
    static constexpr uint32_t qn_ub_h1 = 20;
    static constexpr uint32_t kn1_ub_h1 = 24;
    static constexpr uint32_t kn_ub_h1 = 24;
    static constexpr uint32_t beta1_ub_h1 = 1;
    static constexpr uint32_t beta_ub_h1 = 1;
    static constexpr uint32_t beta2_ub_h1 = 11;
    static constexpr uint32_t gamma1_pre_ub_h1 = 19;
    static constexpr uint32_t gamma2_pre_ub_h1 = 19;
    static constexpr uint32_t gamma_pre_ub_h1 = 19;
    static constexpr uint32_t qd_ub_h1 = 25;
    static constexpr uint32_t qd2_ub_h1 = 28;
    static constexpr uint32_t kd_ub_h1 = 16;
    static constexpr uint32_t kd2_ub_h1 = 26;
    static constexpr uint32_t ki_ub_h1 = 23;
    static constexpr uint32_t kr_ub_h1 = 14;
    static constexpr uint32_t gamma_ub_h1 = 10;
    static constexpr uint32_t kdki_ub_h1 = 26;
    static constexpr uint32_t qdki_ub_h1 = 16;
    static constexpr uint32_t l_ub_h1 = 21;
    static constexpr uint32_t mqk_ub_h1 = 29;
    static constexpr uint32_t m_ub_h1 = 12;
    static constexpr uint32_t m1_ub_h1 = 0;
    static constexpr uint32_t s1_partial_ub_h1 = 28;
    static constexpr uint32_t s1_ub_h1 = 28;
    static constexpr uint32_t ss1_ub_h1 = 17;
    static constexpr uint32_t kds1_ub_h1 = 28;
    static constexpr uint32_t v_kds1_ub_h1 = 12;
    static constexpr uint32_t out1_ub_h1 = 2;
    static constexpr uint32_t s1_delta_ub1_h1 = 29;
    static constexpr uint32_t s1_delta_ub2_h1 = 20;
    static constexpr uint32_t s1_delta_ub3_h1 = 26;
    static constexpr uint32_t s1_delta_ub4_h1 = 21;
    static constexpr uint32_t s2_partial_ub_h1 = 2;
    static constexpr uint32_t s2_ub_h1 = 2;
    static constexpr uint32_t ss2_ub_h1 = 12;
    // The upper 8 KiB of s2_ub_h1 is free after MTE3 publishes the state for this KDS.
    // The next state write follows stage_v_corr on PIPE_V. Output writes use the lower half.
    static constexpr uint32_t kds2_ub_h1 = 30;
    static constexpr uint32_t v_kds2_ub_h1 = 27;
    static constexpr uint32_t out2_ub_h1 = 2;
    static constexpr uint32_t s2_delta_ub1_h1 = 24;
    static constexpr uint32_t s2_delta_ub2_h1 = 14;
    static constexpr uint32_t s2_delta_ub3_h1 = 15;
    static constexpr uint32_t s2_delta_ub4_h1 = 29;
    static constexpr uint32_t addrL1[31] = {0,   32,  64,  96,  112, 144, 160, 176, 192, 208,
                                            240, 244, 245, 245, 245, 245, 277, 277, 277, 277,
                                            277, 277, 277, 277, 277, 277, 277, 293, 325, 325};
    static constexpr uint32_t beta_h0 = 11;
    static constexpr uint32_t qd_h0 = 2;
    static constexpr uint32_t qd2_h0 = 7;
    static constexpr uint32_t kd_h0 = 27;
    static constexpr uint32_t kd2_h0 = 9;
    static constexpr uint32_t ki_h0 = 3;
    static constexpr uint32_t kr_h0 = 5;
    static constexpr uint32_t gamma_h0 = 29;
    static constexpr uint32_t mqk_h0 = 6;
    static constexpr uint32_t mm_h0 = 3;
    static constexpr uint32_t s1_h0 = 4;
    static constexpr uint32_t v_kds1_h0 = 7;
    static constexpr uint32_t y1_h0 = 15;
    static constexpr uint32_t s2_h0 = 9;
    static constexpr uint32_t v_kds2_h0 = 27;
    static constexpr uint32_t y2_h0 = 27;
    static constexpr uint32_t beta_h1 = 10;
    static constexpr uint32_t qd_h1 = 15;
    static constexpr uint32_t qd2_h1 = 4;
    static constexpr uint32_t kd_h1 = 0;
    static constexpr uint32_t kd2_h1 = 26;
    static constexpr uint32_t ki_h1 = 7;
    static constexpr uint32_t kr_h1 = 1;
    static constexpr uint32_t gamma_h1 = 29;
    static constexpr uint32_t mqk_h1 = 8;
    static constexpr uint32_t mm_h1 = 26;
    static constexpr uint32_t s1_h1 = 2;
    static constexpr uint32_t v_kds1_h1 = 2;
    static constexpr uint32_t y1_h1 = 5;
    static constexpr uint32_t s2_h1 = 4;
    static constexpr uint32_t v_kds2_h1 = 9;
    static constexpr uint32_t y2_h1 = 6;
    __aicore__ static inline uint32_t KiAOffset(uint32_t ki)
    {
        return ki == ki_h0 ? 480 : 488;
    }

    static constexpr uint32_t addrL0A[9] = {0, 0, 24, 24, 24, 24, 40, 64};
    static constexpr uint32_t kdki_a_h0 = 1;
    static constexpr uint32_t qdki_a_h0 = 6;
    static constexpr uint32_t kds_qds1_a_h0 = 5;
    static constexpr uint32_t y1_a_h0 = 1;
    static constexpr uint32_t iter_out1_a_h0 = 5;
    static constexpr uint32_t kds_qds2_a_h0 = 5;
    static constexpr uint32_t y2_a_h0 = 5;
    static constexpr uint32_t iter_out2_a_h0 = 5;
    static constexpr uint32_t kdki_a_h1 = 6;
    static constexpr uint32_t qdki_a_h1 = 1;
    static constexpr uint32_t kds_qds1_a_h1 = 5;
    static constexpr uint32_t y1_a_h1 = 6;
    static constexpr uint32_t iter_out1_a_h1 = 6;
    static constexpr uint32_t kds_qds2_a_h1 = 5;
    static constexpr uint32_t y2_a_h1 = 5;
    static constexpr uint32_t iter_out2_a_h1 = 1;
    // Keep KI in L0B from QDKI through KDKI. The intervening state load uses the opposite end:
    // KI h0 [40, 64) with state h1 [0, 32), KI h1 [0, 24) with state h0 [32, 64) (KiB).
    static constexpr uint32_t addrL0B[9] = {0, 0, 16, 16, 32, 16, 48, 40};
    static constexpr uint32_t qdki_b_h0 = 7;
    static constexpr uint32_t kdki_b_h0 = qdki_b_h0;
    static constexpr uint32_t kds_qds1_b_h0 = 5;
    static constexpr uint32_t y1_b_h0 = 1;
    static constexpr uint32_t iter_out1_b_h0 = 5;
    static constexpr uint32_t kds_qds2_b_h0 = 4;
    static constexpr uint32_t y2_b_h0 = 4;
    static constexpr uint32_t iter_out2_b_h0 = 5;
    static constexpr uint32_t qdki_b_h1 = 1;
    static constexpr uint32_t kdki_b_h1 = qdki_b_h1;
    static constexpr uint32_t kds_qds1_b_h1 = 5;
    static constexpr uint32_t y1_b_h1 = 6;
    static constexpr uint32_t iter_out1_b_h1 = 6;
    static constexpr uint32_t kds_qds2_b_h1 = 1;
    static constexpr uint32_t y2_b_h1 = 5;
    static constexpr uint32_t iter_out2_b_h1 = 1;
    static constexpr uint32_t addrL0C[9] = {0, 16, 32, 48, 64, 80, 96, 112};
    static constexpr uint32_t kdki_c_h0 = 4;
    static constexpr uint32_t qdki_c_h0 = 5;
    static constexpr uint32_t kds1_c_h0 = 4;
    static constexpr uint32_t qds1_c_h0 = 2;
    static constexpr uint32_t y1_c_h0 = 0;
    static constexpr uint32_t out1_c_h0 = 2;
    static constexpr uint32_t s1_delta_c1_h0 = 6;
    static constexpr uint32_t s1_delta_c2_h0 = 3;
    static constexpr uint32_t s1_delta_c3_h0 = 5;
    static constexpr uint32_t s1_delta_c4_h0 = 7;
    static constexpr uint32_t kds2_c_h0 = 3;
    static constexpr uint32_t qds2_c_h0 = 4;
    static constexpr uint32_t y2_c_h0 = 1;
    static constexpr uint32_t out2_c_h0 = 4;
    static constexpr uint32_t s2_delta_c1_h0 = 2;
    static constexpr uint32_t s2_delta_c2_h0 = 6;
    static constexpr uint32_t s2_delta_c3_h0 = 3;
    static constexpr uint32_t s2_delta_c4_h0 = 7;
    static constexpr uint32_t kdki_c_h1 = 5;
    static constexpr uint32_t qdki_c_h1 = 7;
    static constexpr uint32_t kds1_c_h1 = 3;
    static constexpr uint32_t qds1_c_h1 = 7;
    static constexpr uint32_t y1_c_h1 = 5;
    static constexpr uint32_t out1_c_h1 = 7;
    static constexpr uint32_t s1_delta_c1_h1 = 3;
    static constexpr uint32_t s1_delta_c2_h1 = 0;
    static constexpr uint32_t s1_delta_c3_h1 = 2;
    static constexpr uint32_t s1_delta_c4_h1 = 1;
    static constexpr uint32_t kds2_c_h1 = 0;
    static constexpr uint32_t qds2_c_h1 = 2;
    static constexpr uint32_t y2_c_h1 = 3;
    static constexpr uint32_t out2_c_h1 = 2;
    static constexpr uint32_t s2_delta_c1_h1 = 4;
    static constexpr uint32_t s2_delta_c2_h1 = 6;
    static constexpr uint32_t s2_delta_c3_h1 = 5;
    static constexpr uint32_t s2_delta_c4_h1 = 1;
};

#if defined(__DAV_C310_CUBE__)
template <bool Full> class CubeSchedule : public CubeOps<Slots>, private Slots
{
public:
    // Fill starts step 0. Steady overlaps step i with i-1. Drain retires the last step.
    enum Phase { Fill, Steady, Drain };
    template <Phase phase> __aicore__ inline void Step(int iter)
    {
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(ki_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds2_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kdki_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kd2_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h1);
        if constexpr (phase != Fill) {
            stage_ub_kds(kds2_ub_h0, kds2_c_h0);
            stage_l0ab_kplus_kminus<false, true>(kdki_a_h1, kdki_b_h1, kd_h1, kd2_h1, ki_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds2_c_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd2_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2_h0);
        }
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds2_ub_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kdki_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kdki_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kdki_c_h1);
            stage_kplus_kminus(kdki_c_h1, kdki_a_h1, kdki_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kdki_a_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kdki_c_h1);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(v_kds2_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y2_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mm_h0);
        if constexpr (phase != Fill) {
            stage_l0ab_y2(y2_a_h0, y2_b_h0, mm_h0, v_kds2_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y2_a_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds2_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kdki_c_h1);
            stage_ub_kplus_kminus(kdki_ub_h1, kdki_c_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kdki_ub_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kdki_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y2_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y2_c_h0);
            stage_state_acc(y2_c_h0, y2_a_h0, y2_b_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y2_a_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y2_c_h0);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out1_c_h0);
            stage_ub_out(out1_ub_h0, out1_c_h0);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out1_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y2_c_h0);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(y2_h0);
        if constexpr (phase != Fill) {
            stage_l1_y<Full>(y2_h0, y2_c_h0, iter - 1, 0, 1);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(y2_h0);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y2_c_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(y2_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(kr_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h0);
            stage_l0ab_iter_out_b(iter_out2_a_h0, iter_out2_b_h0, kr_h0, mqk_h0, y2_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(y2_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h0);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h0);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd_h0);
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h0);
            stage_iter_out(out2_c_h0, s2_delta_c1_h0, s2_delta_c2_h0, s2_delta_c3_h0, s2_delta_c4_h0,
                            iter_out2_a_h0, iter_out2_b_h0, qds2_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out2_c_h0);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c1_h0);
            stage_ub_1_iter(s2_delta_ub1_h0, s2_delta_c1_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c2_h0);
            stage_ub_1_iter(s2_delta_ub2_h0, s2_delta_c2_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h0);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c4_h0);
        }
        if constexpr (phase != Fill) {
            stage_ub_1_iter(s2_delta_ub4_h0, s2_delta_c4_h0);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4_h0);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c3_h0);
            stage_ub_1_iter(s2_delta_ub3_h0, s2_delta_c3_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out2_c_h0);
            stage_ub_out(out2_ub_h0, out2_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out2_c_h0);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a_h1);
            stage_l0ab_kplus_qplus_score_a(kds_qds1_a_h1, kd_h1, qd_h1);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(s1_h1);
        if constexpr (phase != Fill) {
            stage_l0b_state(kds_qds1_b_h1, s1_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(s1_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h1);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds1_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h1);
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds1_c_h1);
            stage_kplus_qplus_score<true>(kds1_c_h1, qds1_c_h1, kds_qds1_a_h1, kds_qds1_b_h1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta_h0);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a_h1);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds1_c_h1);
            stage_ub_kds(kds1_ub_h1, kds1_c_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds1_ub_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds1_c_h1);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y1_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mm_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(v_kds1_h1);
        if constexpr (phase != Fill) {
            stage_l0ab_y1(y1_a_h1, y1_b_h1, mm_h1, v_kds1_h1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds1_h1);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y1_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y1_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y1_c_h1);
            stage_state_acc(y1_c_h1, y1_a_h1, y1_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y1_a_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y1_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y1_c_h1);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(y1_h1);
        if constexpr (phase != Fill) {
            stage_l1_y<Full>(y1_h1, y1_c_h1, iter - 1, 1, 0);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(y1_h1);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y1_c_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kr_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(y1_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a_h1);
            stage_l0ab_iter_out_a(iter_out1_a_h1, iter_out1_b_h1, kr_h1, mqk_h1, y1_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(y1_h1);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr_h0);
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h1);
            stage_iter_out(out1_c_h1, s1_delta_c1_h1, s1_delta_c2_h1, s1_delta_c3_h1, s1_delta_c4_h1,
                            iter_out1_a_h1, iter_out1_b_h1, qds1_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out1_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c2_h1);
            stage_ub_1_iter(s1_delta_ub2_h1, s1_delta_c2_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c1_h1);
            stage_ub_1_iter(s1_delta_ub1_h1, s1_delta_c1_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h1);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c4_h1);
            stage_ub_1_iter(s1_delta_ub4_h1, s1_delta_c4_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c3_h1);
            stage_ub_1_iter(s1_delta_ub3_h1, s1_delta_c3_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub3_h1);
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        // Prefetch KD and QD for the previous chunk before waiting for the second new QD tile.
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h1);
            stage_l0ab_kplus_qplus_score_b(kds_qds2_a_h1, kd_h1, qd_h1);
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h0);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(qdki_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd2_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(ki_h0);
        if constexpr (phase != Drain) {
            // The three waits inside the helper cover KD, KD2 and KI before loading KI.
            stage_l0ab_kplus_kminus<true>(qdki_a_h0, qdki_b_h0, qd_h0, qd2_h0, ki_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd2_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qdki_c_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(s2_h1);
        if constexpr (phase != Drain) {
            stage_kplus_kminus(qdki_c_h0, qdki_a_h0, qdki_b_h0);
        }
        // Steady consumes KR, gamma, beta and state here. Drain only consumes state.
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        if constexpr (phase != Fill) {
            stage_l0b_state(kds_qds2_b_h1, s2_h1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(qdki_c_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd_h1);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(s2_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h1);
        if constexpr (phase != Drain) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(qdki_a_h0);
            Wait<PIPE_FIX, Full ? MTE3toFIX_UBRelease : VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(qdki_c_h0);
            stage_ub_kplus_kminus(qdki_ub_h0, qdki_c_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(qdki_ub_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(qdki_c_h0);
            Wait<PIPE_MTE1, MTE3toMTE1_UBRelease>();
            Wait<PIPE_MTE1, MTE3toMTE1_UBRelease>();
        }
        if constexpr (phase == Fill) {
            // Fill has no previous state transfer, but must consume the other three events.
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(gamma_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(beta_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds2_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds2_c_h1);
        }
        if constexpr (phase != Drain) {
            stage_ub_gamma(gamma_ub_h0, beta2_ub_h0, gamma_h0, beta_h0);
        }
        if constexpr (phase != Fill) {
            stage_kplus_qplus_score<true>(kds2_c_h1, qds2_c_h1, kds_qds2_a_h1, kds_qds2_b_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(gamma_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(beta_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toV_UBReady>(beta2_ub_h0);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma_h1);
            syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(kd2_h0);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kdki_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(ki_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds2_c_h1);
        }
        if constexpr (phase != Drain) {
            stage_l0ab_kplus_kminus<false, true>(kdki_a_h0, kdki_b_h0, kd_h0, kd2_h0, ki_h0);
        }
        if constexpr (phase != Fill) {
            stage_ub_kds(kds2_ub_h1, kds2_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds2_c_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds2_ub_h1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm_h0);
        }
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd2_h0);
        if constexpr (phase != Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kdki_a_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h0);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kdki_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kdki_c_h0);
            stage_kplus_kminus(kdki_c_h0, kdki_a_h0, kdki_b_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kdki_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kdki_a_h0);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mm_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(v_kds2_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y2_a_h1);
            stage_l0ab_y2(y2_a_h1, y2_b_h1, mm_h1, v_kds2_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y2_a_h1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds2_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm_h1);
        if constexpr (phase != Drain) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
        }
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kdki_c_h0);
            stage_ub_kplus_kminus(kdki_ub_h0, kdki_c_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kdki_ub_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kdki_c_h0);
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y2_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y2_c_h1);
            stage_state_acc(y2_c_h1, y2_a_h1, y2_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y2_a_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y2_c_h1);
        }
        if constexpr (phase == Drain) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out1_c_h1);
            stage_ub_out(out1_ub_h1, out1_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out1_c_h1);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub_h1);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(y2_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y2_c_h1);
            stage_l1_y<Full>(y2_h1, y2_c_h1, iter - 1, 1, 1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y2_c_h1);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(y2_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(y2_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kr_h1);
        if constexpr (phase != Fill) {
            stage_l0ab_iter_out_b(iter_out2_a_h1, iter_out2_b_h1, kr_h1, mqk_h1, y2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(y2_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mqk_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h1);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mqk_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr_h1);
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h1);
            stage_iter_out(out2_c_h1, s2_delta_c1_h1, s2_delta_c2_h1, s2_delta_c3_h1, s2_delta_c4_h1,
                            iter_out2_a_h1, iter_out2_b_h1, qds2_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out2_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h1);
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c1_h1);
            stage_ub_1_iter(s2_delta_ub1_h1, s2_delta_c1_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c2_h1);
            stage_ub_1_iter(s2_delta_ub2_h1, s2_delta_c2_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h1);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c4_h1);
        }
        if constexpr (phase != Fill) {
            stage_ub_1_iter(s2_delta_ub4_h1, s2_delta_c4_h1);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h1);
        }
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4_h1);
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c3_h1);
            stage_ub_1_iter(s2_delta_ub3_h1, s2_delta_c3_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out2_c_h1);
            stage_ub_out(out2_ub_h1, out2_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out2_c_h1);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h0);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a_h0);
            stage_l0ab_kplus_qplus_score_a(kds_qds1_a_h0, kd_h0, qd_h0);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(s1_h0);
        if constexpr (phase != Drain) {
            stage_l0b_state(kds_qds1_b_h0, s1_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(s1_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h0);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds1_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds1_c_h0);
        }
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h0);
            stage_kplus_qplus_score<true>(kds1_c_h0, qds1_c_h0, kds_qds1_a_h0, kds_qds1_b_h0);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a_h0);
        }
        if constexpr (phase == Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
        }
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds1_c_h0);
            stage_ub_kds(kds1_ub_h0, kds1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds1_c_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds1_ub_h0);
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y1_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mm_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(v_kds1_h0);
        if constexpr (phase != Drain) {
            stage_l0ab_y1(y1_a_h0, y1_b_h0, mm_h0, v_kds1_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y1_a_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds1_h0);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y1_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y1_a_h0);
            stage_state_acc(y1_c_h0, y1_a_h0, y1_b_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y1_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y1_c_h0);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(y1_h0);
        if constexpr (phase != Drain) {
            stage_l1_y<Full>(y1_h0, y1_c_h0, iter, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y1_c_h0);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(y1_h0);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(y1_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(kr_h0);
        if constexpr (phase != Drain) {
            stage_l0ab_iter_out_a(iter_out1_a_h0, iter_out1_b_h0, kr_h0, mqk_h0, y1_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h0);
        if constexpr (phase != Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(y1_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h0);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h0);
            stage_iter_out(out1_c_h0, s1_delta_c1_h0, s1_delta_c2_h0, s1_delta_c3_h0, s1_delta_c4_h0,
                            iter_out1_a_h0, iter_out1_b_h0, qds1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out1_c_h0);
        }
        if constexpr (phase == Fill) {
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
        }
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c2_h0);
            stage_ub_1_iter(s1_delta_ub2_h0, s1_delta_c2_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2_h0);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c1_h0);
            stage_ub_1_iter(s1_delta_ub1_h0, s1_delta_c1_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c4_h0);
            stage_ub_1_iter(s1_delta_ub4_h0, s1_delta_c4_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h0);
            Wait<PIPE_FIX, Full ? MTE3toFIX_UBRelease : VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c3_h0);
            stage_ub_1_iter(s1_delta_ub3_h0, s1_delta_c3_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub3_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h0);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h0);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h0);
            stage_l0ab_kplus_qplus_score_b(kds_qds2_a_h0, kd_h0, qd_h0);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(qd2_h1);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(qdki_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(ki_h1);
        if constexpr (phase != Drain) {
            stage_l0ab_kplus_kminus<true>(qdki_a_h1, qdki_b_h1, qd_h1, qd2_h1, ki_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd2_h1);
        if constexpr (phase != Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h1);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qdki_c_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(s2_h0);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h1);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            stage_kplus_kminus(qdki_c_h1, qdki_a_h1, qdki_b_h1);
            stage_l0b_state(kds_qds2_b_h0, s2_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds2_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(qdki_a_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h0);
        if constexpr (phase != Drain) {
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(qdki_c_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(s2_h0);
        if constexpr (phase != Drain) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(qdki_c_h1);
            stage_ub_kplus_kminus(qdki_ub_h1, qdki_c_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(qdki_ub_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(qdki_c_h1);
            Wait<PIPE_MTE1, VtoMTE1_UBRelease>();
            Wait<PIPE_MTE1, VtoMTE1_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds2_c_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(gamma_h1);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds2_c_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(beta_h1);
        if constexpr (phase != Drain) {
            stage_kplus_qplus_score<true>(kds2_c_h0, qds2_c_h0, kds_qds2_a_h0, kds_qds2_b_h0);
            stage_ub_gamma(gamma_ub_h1, beta2_ub_h1, gamma_h1, beta_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(gamma_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub_h1);
            syncCV.SetIntraBlock<MTE1toV_UBReady>(beta2_ub_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(beta_h1);
    }
    __aicore__ inline void RunPairs(int count)
    {
        syncCV.Init();

        Step<Fill>(0);
        for (int i = 1; i < count; ++i) {
            Step<Steady>(i);
        }
        Step<Drain>(count);
        syncCV.Finalize();
    }
};
#elif defined(__DAV_C310_VEC__)
template <bool Full, bool Scores> class VectorSchedule : public VectorOps<Slots>, private Slots
{
public:
    int steps;
    // Two consecutive steps of the same head share state and V slots.
    VectorCompute<Slots> kdaImp0, kdaImp1;

    // Fill starts step 0. Steady overlaps step i with i-1. Drain retires the last step.
    enum Phase { Fill, Steady, Drain };
    template <Phase phase> __aicore__ inline void Step(int iter)
    {
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(kds2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(v_kds2_ub_h0);
        if constexpr (phase != Fill) {
            stage_v_corr<0, 1>(kdaImp0, v_kds2_ub_h0, kds2_ub_h0, beta2_ub_h0);
            kdaImp0.stage_v_corr_load<1>(4 * (iter - 1) + 3);
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub4_h0);
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub1_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(v_kds2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kds2_ub_h0);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(v_kds2_ub_h0);
        if constexpr (phase != Fill) {
            stage_v_corr_l1(kdaImp0, v_kds2_h0, v_kds2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds2_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2_h0);
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, MTE1toV_UBReady>();
            Wait<PIPE_V, MTE1toV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(kdki_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(mqk_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(qdki_ub_h1);
        if constexpr (phase != Fill) {
            stage_tril<Scores>(kdaImp1, mqk_ub_h1, l_ub_h1, kdki_ub_h1, qdki_ub_h1, beta2_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(mqk_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(qdki_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub3_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(kdki_ub_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub3_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, FIXtoMTE3_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(m1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h1);
        if constexpr (phase != Fill) {
            kdaImp1.stage_tril_inv_top((__ubuf__ float *)Ptr(m1_ub_h1),
                              (__ubuf__ float *)Ptr(l_ub_h1), (__ubuf__ float *)kdaImp1.identity);
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(out1_ub_h0);
        if constexpr (phase != Fill) {
            stage_out1(kdaImp0, 2 * (iter - 1) + 0, out1_ub_h0, 0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(out1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(m1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(m_ub_h1);
        if constexpr (phase != Fill) {
            kdaImp1.stage_tril_inv_bottom((__ubuf__ uint32_t *)Ptr(m_ub_h1), (__ubuf__ float *)Ptr(m1_ub_h1),
                                 (__ubuf__ float *)Ptr(l_ub_h1), (__ubuf__ float *)kdaImp1.identity);
            if constexpr (Scores) {
                PackScore(Ptr(m_ub_h1));
            }
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub4_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(m_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        if constexpr (phase == Drain) {
            if (steps > 1) {
                Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
                Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            }
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(m_ub_h1);
        if constexpr (phase != Fill) {
            stage_tril_inv_l1<Scores>(kdaImp1, mm_h1, m_ub_h1, 2 * (iter - 1) + 1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(m_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(mqk_ub_h1);
        if constexpr (phase != Fill) {
            stage_masked_qk<Scores>(kdaImp1, mqk_h1, mqk_ub_h1, 2 * (iter - 1) + 1);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub1_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(mqk_ub_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mqk_h1);
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(fp_s2_h0);
        AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub2_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub1_h0);
        AscendC::Mutex::Lock<PIPE_V>(ss2_ub_h0);
        if constexpr (phase != Fill) {
            stage_iter_partial<Full, 1>(kdaImp0, s1_partial_ub_h0, s2_delta_ub1_h0, s2_delta_ub2_h0, gamma_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(ss2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_partial_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s1_partial_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub1_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub2_h0);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h0);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(fp_s1_partial_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub3_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub4_h0);
        if constexpr (phase != Fill) {
            stage_iter_final<Full, 1>(kdaImp0, s1_partial_ub_h0, s2_delta_ub3_h0, s2_delta_ub4_h0, gamma_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub4_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub3_h0);
        AscendC::Mutex::Lock<PIPE_V>(qn1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kn1_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(ss1_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(s1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(beta1_ub_h0);
        if constexpr (phase != Drain) {
            stage_prepare_g<Full, 0>(kdaImp0, iter, gamma1_pre_ub_h0, beta1_ub_h0, qn1_ub_h0, kn1_ub_h0);
        }
        if constexpr (phase != Fill) {
            stage_s1<Full, 1, false>(kdaImp1, iter - 1, s1_h1, s1_ub_h1, 0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(beta1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kn1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(s1_ub_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kds1_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(ss1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(qn1_ub_h0);
        if constexpr (phase != Fill) {
            if constexpr (!Full) {
                syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1_h1);
            }
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma1_pre_ub_h0);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, FIXtoMTE3_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(out2_ub_h0);
        if constexpr (phase != Fill) {
            stage_out1(kdaImp0, 2 * (iter - 1) + 0, out2_ub_h0, 1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(out2_ub_h0);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(v_kds1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kds1_ub_h1);
        if constexpr (phase != Fill) {
            stage_v_corr<1, 0>(kdaImp0, v_kds1_ub_h1, kds1_ub_h1, beta2_ub_h1);
            if (iter < steps) {
                kdaImp0.stage_v_corr_load<0>(4 * (iter - 1) + 4);
            }
        }
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kds1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(v_kds1_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_V>(qn1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(beta1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kn1_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(v_kds1_ub_h1);

        if constexpr (phase != Fill) {
            stage_v_corr_l1(kdaImp1, v_kds1_h1, v_kds1_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma2_pre_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(qn_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(beta_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kn_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds1_h1);
        }
        AscendC::Mutex::Lock<PIPE_V>(kr_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kn_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(ki_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(KiAUb);
        AscendC::Mutex::Lock<PIPE_V>(qn_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(qd_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kd2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma2_pre_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(qd2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kd_ub_h0);
        if constexpr (phase != Drain) {
            // Prepare the next block while Cube computes the state update for the previous block.
            stage_prepare_qplus_kplus_kminus_kres<Full, 0>(kdaImp0, qd_ub_h0, kd_ub_h0, kd2_ub_h0, qd2_ub_h0, ki_ub_h0, kr_ub_h0,
                                     gamma_pre_ub_h0, qn_ub_h0, kn_ub_h0);
            if constexpr (!Full) {
                if (iter + 1 < steps) {
                    kdaImp0.stage_prepare_g_prefetch<0>(iter + 1);
                }
            }
        }
        AscendC::Mutex::Unlock<PIPE_V>(qd2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kd_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(qn_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kn_ub_h0);
        if constexpr (Full && phase != Drain) {
            // FIX reuses the K snapshot slot after MTE3 finishes exporting it.
            AscendC::Mutex::Lock<PIPE_MTE3>(qn_ub_h0);
            AscendC::Mutex::Lock<PIPE_MTE3>(kn_ub_h0);
            kdaImp0.ExportNormalized<0>(Ptr(qn_ub_h0), Ptr(kn_ub_h0));
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(qdki_ub_h0);
            AscendC::Mutex::Unlock<PIPE_MTE3>(kn_ub_h0);
            AscendC::Mutex::Unlock<PIPE_MTE3>(qn_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_pre_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(qd_ub_h0);
        if constexpr (!Full && phase != Drain) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(qdki_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(kr_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(ki_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(KiAUb);
        AscendC::Mutex::Unlock<PIPE_V>(kd2_ub_h0);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase == Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(fp_s1_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub2_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(kd2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub1_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(kd_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(ss1_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(qd_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(qd2_ub_h0);
        if constexpr (phase != Fill) {
            stage_iter_partial<Full, 0>(kdaImp1, s2_partial_ub_h1, s1_delta_ub1_h1, s1_delta_ub2_h1, gamma_ub_h1);
        }
        if constexpr (phase != Drain) {
            // Signal QD and KI inside the copy helpers as soon as their transfers finish.
            stage_qplus_kplus<true>(kdaImp0, qd_h0, kd_h0, kd2_h0, qd2_h0, qd_ub_h0, kd_ub_h0, kd2_ub_h0, qd2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(ss1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(kd2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(kd_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(qd2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(qd_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_partial_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub1_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub2_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fp_s2_partial_h1);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd2_h0);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd_h0);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(kr_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub3_h1);
        AscendC::Mutex::Lock<PIPE_V>(fp_s2_partial_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(gamma_pre_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub4_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(beta_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(ki_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(KiAUb);
        if constexpr (phase != Fill) {
            stage_iter_final<Full, 0>(kdaImp1, s2_ub_h1, s1_delta_ub3_h1, s1_delta_ub4_h1, gamma_ub_h1);
        }
        if constexpr (phase != Drain) {
            stage_kminus_kres<true>(kdaImp0, ki_h0, kr_h0, gamma_h0, beta_h0, ki_ub_h0, kr_ub_h0, gamma_pre_ub_h0,
                          beta_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s2_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(beta_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(ki_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(KiAUb);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma_h0);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kr_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(kr_ub_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub3_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(gamma_pre_ub_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub2_h0);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kdki_ub_h0);
            syncCV.SetIntraBlock<MTE3toMTE1_UBRelease>(gamma_ub_h0);
            syncCV.SetIntraBlock<MTE3toMTE1_UBRelease>(beta2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub4_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(ss2_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(s2_ub_h1);
        if constexpr (phase != Fill) {
            stage_s1<Full, 1, false>(kdaImp1, iter - 1, s2_h1, s2_ub_h1, 1);
            if constexpr (!Full) {
                syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2_h1);
            }
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out1_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(ss2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(s2_ub_h1);
        if constexpr (Full && phase != Drain) {
            kdaImp0.ExportGated<0>();
            if (iter + 1 < steps) {
                kdaImp0.stage_prepare_g_prefetch<0>(iter + 1);
            }
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kds2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(v_kds2_ub_h1);
        if constexpr (phase != Fill) {
            stage_v_corr<1, 1>(kdaImp0, v_kds2_ub_h1, kds2_ub_h1, beta2_ub_h1);
            if (iter < steps) {
                kdaImp0.stage_v_corr_load<1>(4 * (iter - 1) + 5);
            }
        }
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta2_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(kds2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(v_kds2_ub_h1);
        if constexpr (phase == Steady) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(v_kds2_ub_h1);
        if constexpr (phase != Fill) {
            stage_v_corr_l1(kdaImp1, v_kds2_h1, v_kds2_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds2_ub_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2_h1);
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_V, MTE1toV_UBReady>();
        }
        if constexpr (phase == Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(kdki_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(qdki_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(mqk_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h0);
        if constexpr (phase != Drain) {
            stage_tril<Scores>(kdaImp0, mqk_ub_h0, l_ub_h0, kdki_ub_h0, qdki_ub_h0, beta2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(mqk_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(qdki_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kdki_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub1_h1);
            Wait<PIPE_MTE3, FIXtoMTE3_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(m1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h0);
        if constexpr (phase != Drain) {
            kdaImp0.stage_tril_inv_top((__ubuf__ float *)Ptr(m1_ub_h0),
                              (__ubuf__ float *)Ptr(l_ub_h0), (__ubuf__ float *)kdaImp0.identity);
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(out1_ub_h1);

        if constexpr (phase != Fill) {
            stage_out1(kdaImp1, 2 * (iter - 1) + 1, out1_ub_h1, 0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(out1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out2_ub_h1);
        }
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(m_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(m1_ub_h0);
        if constexpr (phase != Drain) {
            kdaImp0.stage_tril_inv_bottom((__ubuf__ uint32_t *)Ptr(m_ub_h0), (__ubuf__ float *)Ptr(m1_ub_h0),
                                 (__ubuf__ float *)Ptr(l_ub_h0), (__ubuf__ float *)kdaImp0.identity);
            if constexpr (Scores) {
                PackScore(Ptr(m_ub_h0));
            }
        }
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(m_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub4_h1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(kds2_ub_h1);
        }
        if constexpr (phase == Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(m_ub_h0);
        if constexpr (phase != Drain) {
            stage_tril_inv_l1<Scores>(kdaImp0, mm_h0, m_ub_h0, 2 * (iter) + 0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(m_ub_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm_h0);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kds1_ub_h0);
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(mqk_ub_h0);
        if constexpr (phase != Drain) {
            stage_masked_qk<Scores>(kdaImp0, mqk_h0, mqk_ub_h0, 2 * (iter) + 0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(mqk_ub_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mqk_h0);
        }
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub3_h1);
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub1_h1);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub2_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(fp_s2_h1);
        AscendC::Mutex::Lock<PIPE_V>(ss2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h1);
        if constexpr (phase != Fill) {
            stage_iter_partial<Full, 1>(kdaImp1, s1_partial_ub_h1, s2_delta_ub1_h1, s2_delta_ub2_h1, gamma_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_partial_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(ss2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub2_h1);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_partial_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub1_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(fp_s1_partial_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub4_h1);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub3_h1);
        if constexpr (phase != Fill) {
            stage_iter_final<Full, 1>(kdaImp1, s1_partial_ub_h1, s2_delta_ub3_h1, s2_delta_ub4_h1, gamma_ub_h1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub_h1);
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub4_h0);
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub1_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub4_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub3_h1);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_h0);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h1);
        if constexpr (phase == Fill) {
            kdaImp0.PackInitial<Full>(Slots::addrUB[s1_ub_h0] * 512);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kn1_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(ss1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(beta1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(s1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(qn1_ub_h1);
        if constexpr (phase != Drain) {
            stage_prepare_g<Full, 1>(kdaImp1, iter, gamma1_pre_ub_h1, beta1_ub_h1, qn1_ub_h1, kn1_ub_h1);
            stage_s1<Full, 0, true>(kdaImp0, iter, s1_h0, s1_ub_h0, 0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(s1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kn1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(ss1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(beta1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(gamma1_pre_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(qn1_ub_h1);
        if constexpr (phase != Drain) {
            if constexpr (!Full) {
                syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1_h0);
            }
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, FIXtoMTE3_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(out2_ub_h1);
        if constexpr (phase != Fill) {
            stage_out1(kdaImp1, 2 * (iter - 1) + 1, out2_ub_h1, 1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(out2_ub_h1);
        if constexpr (phase != Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kds1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(v_kds1_ub_h0);
        if constexpr (phase != Drain) {
            stage_v_corr<0, 0>(kdaImp0, v_kds1_ub_h0, kds1_ub_h0, beta2_ub_h0);
            kdaImp0.stage_v_corr_load<0>(4 * iter + 2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(kds1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(v_kds1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kn1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(qn1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(v_kds1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(beta1_ub_h1);
        if constexpr (phase != Drain) {
            stage_v_corr_l1(kdaImp0, v_kds1_h0, v_kds1_ub_h0);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds1_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(beta_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(qn_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(gamma2_pre_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kn_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(qd_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(ki_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(KiAUb);
        AscendC::Mutex::Lock<PIPE_V>(qd2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kd2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma2_pre_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kd_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(qn_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kr_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kn_ub_h1);
        if constexpr (phase != Drain) {
            stage_prepare_qplus_kplus_kminus_kres<Full, 1>(kdaImp1, qd_ub_h1, kd_ub_h1, kd2_ub_h1, qd2_ub_h1, ki_ub_h1, kr_ub_h1,
                                     gamma_pre_ub_h1, qn_ub_h1, kn_ub_h1);
            if constexpr (!Full) {
                if (iter + 1 < steps) {
                    kdaImp1.stage_prepare_g_prefetch<1>(iter + 1);
                }
            }
        }
        AscendC::Mutex::Unlock<PIPE_V>(ki_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(KiAUb);
        AscendC::Mutex::Unlock<PIPE_V>(qn_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(qd_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kr_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(qd2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kd2_ub_h1);
        if constexpr (!Full && phase != Drain) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub3_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_pre_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kd_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kn_ub_h1);
        if constexpr (Full && phase != Drain) {
            // FIX reuses the Q snapshot slot after MTE3 finishes exporting it.
            AscendC::Mutex::Lock<PIPE_MTE3>(qn_ub_h1);
            AscendC::Mutex::Lock<PIPE_MTE3>(kn_ub_h1);
            kdaImp1.ExportNormalized<1>(Ptr(qn_ub_h1), Ptr(kn_ub_h1));
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub3_h0);
            AscendC::Mutex::Unlock<PIPE_MTE3>(kn_ub_h1);
            AscendC::Mutex::Unlock<PIPE_MTE3>(qn_ub_h1);
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_V, MTE1toV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(kd_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(fp_s1_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(qd_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub1_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(kd2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub2_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(qd2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(ss1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_h0);
        if constexpr (phase != Drain) {
            stage_iter_partial<Full, 0>(kdaImp0, s2_partial_ub_h0, s1_delta_ub1_h0, s1_delta_ub2_h0, gamma_ub_h0);
            stage_qplus_kplus<true>(kdaImp1, qd_h1, kd_h1, kd2_h1, qd2_h1, qd_ub_h1, kd_ub_h1, kd2_ub_h1, qd2_ub_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd2_h1);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kdki_ub_h1);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(qdki_ub_h1);
        }
        if constexpr (Full && phase != Drain) {
            kdaImp1.ExportGated<1>();
            if (iter + 1 < steps) {
                kdaImp1.stage_prepare_g_prefetch<1>(iter + 1);
            }
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(kd2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(kd_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(qd2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s2_partial_h0);
        AscendC::Mutex::Unlock<PIPE_V>(ss1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub2_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_partial_ub_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kds2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub1_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(qd_ub_h1);
        if constexpr (phase != Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(beta_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub3_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(gamma_pre_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(fp_s2_partial_h0);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub4_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(ki_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(KiAUb);
        AscendC::Mutex::Lock<PIPE_MTE3>(kr_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_h0);
        if constexpr (phase != Drain) {
            stage_kminus_kres<true>(kdaImp1, ki_h1, kr_h1, gamma_h1, beta_h1, ki_ub_h1, kr_ub_h1, gamma_pre_ub_h1,
                          beta_ub_h1);
            stage_iter_final<Full, 0>(kdaImp0, s2_ub_h0, s1_delta_ub3_h0, s1_delta_ub4_h0, gamma_ub_h0);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(ki_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(KiAUb);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s2_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(gamma_pre_ub_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kr_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma_h1);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub2_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(beta_ub_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_ub_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub3_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub4_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(kr_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(s2_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(ss2_ub_h0);
        if constexpr (phase != Drain) {
            stage_s1<Full, 0, false>(kdaImp0, iter, s2_h0, s2_ub_h0, 1);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out1_ub_h0);
            if constexpr (!Full) {
                syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2_h0);
            }
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(s2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(ss2_ub_h0);
        // With no steady step, retire the final two releases after all L1 writes.
        if constexpr (phase == Drain) {
            if (steps == 1) {
                Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
                Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            }
        }
    }
    __aicore__ inline void RunPairs(int count)
    {
        steps = count;
        kdaImp0.InitState();
        if (count) {
            syncCV.Init();
            kdaImp0.stage_prepare_g_prefetch<0>(0);
            kdaImp1.stage_prepare_g_prefetch<1>(0);

            kdaImp0.stage_v_corr_load<0>(0);
            kdaImp0.stage_v_corr_load<1>(1);

            Step<Fill>(0);
            for (int i = 1; i < count; ++i) {
                Step<Steady>(i);
            }
            Step<Drain>(count);
            syncCV.Finalize();
        }
        kdaImp0.StoreState();
    }
};
#endif
} // namespace KdaForward::Chunk32::H1U2

namespace KdaForward::Chunk32::H2U1
{
// Shared solver layout. UB offsets are per AIV in 512 B units; L1 and L0 use KiB.
struct Slots {
    // Resident state, input staging and scratch use the same 512-byte unit as addrUB.
    static constexpr uint32_t Unroll = 1;
    // KI for A shares the upper half of the state snapshot slot between transfers.
    static constexpr uint32_t KiAUb = 16;
    static constexpr uint32_t Scratch = 160;
    static constexpr uint32_t InputBase = 354;
    static constexpr uint32_t InputSlots = 2;
    static constexpr uint32_t DtSlots = 2;
    static constexpr uint32_t TempStride = 5;
    __aicore__ static inline uint32_t StateSlot(uint32_t slot)
    {
        return slot ? 96 : 32;
    }


    static constexpr uint32_t addrUB[31] = {0,   32,  96,  160, 192, 193, 209, 226, 228, 244,
                                            246, 262, 263, 263, 264, 265, 267, 267, 276, 276,
                                            277, 294, 294, 311, 311, 311, 312, 328, 328, 345};
    static constexpr uint32_t fp_s1_h0 = 1;
    static constexpr uint32_t fp_s2_partial_h0 = 1;
    static constexpr uint32_t fp_s2_h0 = 1;
    static constexpr uint32_t fp_s1_partial_h0 = 1;
    static constexpr uint32_t fp_s1_h1 = 2;
    static constexpr uint32_t fp_s2_partial_h1 = 2;
    static constexpr uint32_t fp_s2_h1 = 2;
    static constexpr uint32_t fp_s1_partial_h1 = 2;
    static constexpr uint32_t qn1_ub_h0 = 10;
    static constexpr uint32_t qn_ub_h0 = 10;
    static constexpr uint32_t kn1_ub_h0 = 5;
    static constexpr uint32_t kn_ub_h0 = 5;
    static constexpr uint32_t beta1_ub_h0 = 7;
    static constexpr uint32_t beta_ub_h0 = 7;
    static constexpr uint32_t beta2_ub_h0 = 13;
    static constexpr uint32_t gamma1_pre_ub_h0 = 17;
    static constexpr uint32_t gamma2_pre_ub_h0 = 17;
    static constexpr uint32_t gamma_pre_ub_h0 = 17;
    static constexpr uint32_t qd_ub_h0 = 28;
    static constexpr uint32_t qd2_ub_h0 = 26;
    static constexpr uint32_t kd_ub_h0 = 6;
    static constexpr uint32_t kd2_ub_h0 = 29;
    static constexpr uint32_t ki_ub_h0 = 22;
    static constexpr uint32_t kr_ub_h0 = 20;
    static constexpr uint32_t gamma_ub_h0 = 9;
    static constexpr uint32_t kdki_ub_h0 = 22;
    static constexpr uint32_t qdki_ub_h0 = 28;
    static constexpr uint32_t l_ub_h0 = 26;
    static constexpr uint32_t mqk_ub_h0 = 20;
    static constexpr uint32_t m_ub_h0 = 29;
    static constexpr uint32_t m1_ub_h0 = 22;
    static constexpr uint32_t s1_partial_ub_h0 = 3;
    static constexpr uint32_t s1_ub_h0 = 3;
    static constexpr uint32_t ss1_ub_h0 = 11;
    static constexpr uint32_t kds1_ub_h0 = 10;
    static constexpr uint32_t v_kds1_ub_h0 = 0;
    static constexpr uint32_t out1_ub_h0 = 5;
    static constexpr uint32_t s1_delta_ub1_h0 = 20;
    static constexpr uint32_t s1_delta_ub2_h0 = 26;
    static constexpr uint32_t s1_delta_ub3_h0 = 22;
    static constexpr uint32_t s1_delta_ub4_h0 = 28;
    static constexpr uint32_t s2_partial_ub_h0 = 0;
    static constexpr uint32_t s2_ub_h0 = 0;
    static constexpr uint32_t ss2_ub_h0 = 14;
    static constexpr uint32_t kds2_ub_h0 = 20;
    static constexpr uint32_t v_kds2_ub_h0 = 28;
    static constexpr uint32_t out2_ub_h0 = 8;
    static constexpr uint32_t s2_delta_ub1_h0 = 22;
    static constexpr uint32_t s2_delta_ub2_h0 = 28;
    static constexpr uint32_t s2_delta_ub3_h0 = 20;
    static constexpr uint32_t s2_delta_ub4_h0 = 6;
    static constexpr uint32_t qn1_ub_h1 = 5;
    static constexpr uint32_t qn_ub_h1 = 5;
    static constexpr uint32_t kn1_ub_h1 = 3;
    static constexpr uint32_t kn_ub_h1 = 3;
    static constexpr uint32_t beta1_ub_h1 = 14;
    static constexpr uint32_t beta_ub_h1 = 14;
    static constexpr uint32_t beta2_ub_h1 = 4;
    static constexpr uint32_t gamma1_pre_ub_h1 = 19;
    static constexpr uint32_t gamma2_pre_ub_h1 = 19;
    static constexpr uint32_t gamma_pre_ub_h1 = 19;
    static constexpr uint32_t qd_ub_h1 = 28;
    static constexpr uint32_t qd2_ub_h1 = 17;
    static constexpr uint32_t kd_ub_h1 = 6;
    static constexpr uint32_t kd2_ub_h1 = 29;
    static constexpr uint32_t ki_ub_h1 = 22;
    static constexpr uint32_t kr_ub_h1 = 20;
    static constexpr uint32_t gamma_ub_h1 = 15;
    static constexpr uint32_t kdki_ub_h1 = 29;
    static constexpr uint32_t qdki_ub_h1 = 6;
    static constexpr uint32_t l_ub_h1 = 20;
    static constexpr uint32_t mqk_ub_h1 = 28;
    static constexpr uint32_t m_ub_h1 = 3;
    static constexpr uint32_t m1_ub_h1 = 29;
    static constexpr uint32_t s1_partial_ub_h1 = 3;
    static constexpr uint32_t s1_ub_h1 = 3;
    static constexpr uint32_t ss1_ub_h1 = 19;
    static constexpr uint32_t kds1_ub_h1 = 6;
    static constexpr uint32_t v_kds1_ub_h1 = 29;
    static constexpr uint32_t out1_ub_h1 = 0;
    static constexpr uint32_t s1_delta_ub1_h1 = 3;
    static constexpr uint32_t s1_delta_ub2_h1 = 26;
    static constexpr uint32_t s1_delta_ub3_h1 = 20;
    static constexpr uint32_t s1_delta_ub4_h1 = 6;
    static constexpr uint32_t s2_partial_ub_h1 = 0;
    static constexpr uint32_t s2_ub_h1 = 0;
    static constexpr uint32_t ss2_ub_h1 = 25;
    static constexpr uint32_t kds2_ub_h1 = 8;
    static constexpr uint32_t v_kds2_ub_h1 = 10;
    static constexpr uint32_t out2_ub_h1 = 8;
    static constexpr uint32_t s2_delta_ub1_h1 = 26;
    static constexpr uint32_t s2_delta_ub2_h1 = 0;
    static constexpr uint32_t s2_delta_ub3_h1 = 10;
    static constexpr uint32_t s2_delta_ub4_h1 = 5;
    static constexpr uint32_t addrL1[31] = {0,   32,  64,  80,  96,  112, 128, 144, 160, 176,
                                            192, 208, 224, 240, 256, 272, 288, 304, 320, 336,
                                            352, 368, 384, 400, 416, 432, 448, 464, 480, 496};
    static constexpr uint32_t beta_h0 = 20;
    static constexpr uint32_t qd_h0 = 15;
    static constexpr uint32_t qd2_h0 = 25;
    static constexpr uint32_t kd_h0 = 24;
    static constexpr uint32_t kd2_h0 = 26;
    static constexpr uint32_t ki_h0 = 27;
    static constexpr uint32_t kr_h0 = 19;
    static constexpr uint32_t gamma_h0 = 18;
    static constexpr uint32_t mqk_h0 = 18;
    static constexpr uint32_t mm_h0 = 3;
    static constexpr uint32_t s1_h0 = 1;
    static constexpr uint32_t v_kds1_h0 = 16;
    static constexpr uint32_t y1_h0 = 17;
    static constexpr uint32_t s2_h0 = 1;
    static constexpr uint32_t v_kds2_h0 = 4;
    static constexpr uint32_t y2_h0 = 21;
    static constexpr uint32_t beta_h1 = 22;
    static constexpr uint32_t qd_h1 = 23;
    static constexpr uint32_t qd2_h1 = 28;
    static constexpr uint32_t kd_h1 = 14;
    static constexpr uint32_t kd2_h1 = 13;
    static constexpr uint32_t ki_h1 = 12;
    static constexpr uint32_t kr_h1 = 11;
    static constexpr uint32_t gamma_h1 = 10;
    static constexpr uint32_t mqk_h1 = 9;
    static constexpr uint32_t mm_h1 = 8;
    static constexpr uint32_t s1_h1 = 0;
    static constexpr uint32_t v_kds1_h1 = 6;
    static constexpr uint32_t y1_h1 = 5;
    static constexpr uint32_t s2_h1 = 0;
    static constexpr uint32_t v_kds2_h1 = 4;
    static constexpr uint32_t y2_h1 = 2;
    __aicore__ static inline uint32_t KiAOffset(uint32_t ki)
    {
        return ki == ki_h0 ? 488 : 504;
    }

    static constexpr uint32_t addrL0A[9] = {0, 24, 24, 40, 64, 64, 64, 64};
    static constexpr uint32_t kdki_a_h0 = 0;
    static constexpr uint32_t qdki_a_h0 = 3;
    static constexpr uint32_t kds_qds1_a_h0 = 0;
    static constexpr uint32_t y1_a_h0 = 0;
    static constexpr uint32_t iter_out1_a_h0 = 0;
    static constexpr uint32_t kds_qds2_a_h0 = 3;
    static constexpr uint32_t y2_a_h0 = 0;
    static constexpr uint32_t iter_out2_a_h0 = 0;
    static constexpr uint32_t kdki_a_h1 = 0;
    static constexpr uint32_t qdki_a_h1 = 3;
    static constexpr uint32_t kds_qds1_a_h1 = 0;
    static constexpr uint32_t y1_a_h1 = 0;
    static constexpr uint32_t iter_out1_a_h1 = 3;
    static constexpr uint32_t kds_qds2_a_h1 = 0;
    static constexpr uint32_t y2_a_h1 = 3;
    static constexpr uint32_t iter_out2_a_h1 = 3;
    static constexpr uint32_t addrL0B[9] = {0, 32, 32, 32, 64, 64, 64, 64};
    static constexpr uint32_t kdki_b_h0 = 0;
    static constexpr uint32_t qdki_b_h0 = 3;
    static constexpr uint32_t kds_qds1_b_h0 = 0;
    static constexpr uint32_t y1_b_h0 = 0;
    static constexpr uint32_t iter_out1_b_h0 = 0;
    static constexpr uint32_t kds_qds2_b_h0 = 3;
    static constexpr uint32_t y2_b_h0 = 0;
    static constexpr uint32_t iter_out2_b_h0 = 0;
    static constexpr uint32_t kdki_b_h1 = 0;
    static constexpr uint32_t qdki_b_h1 = 3;
    static constexpr uint32_t kds_qds1_b_h1 = 0;
    static constexpr uint32_t y1_b_h1 = 0;
    static constexpr uint32_t iter_out1_b_h1 = 3;
    static constexpr uint32_t kds_qds2_b_h1 = 0;
    static constexpr uint32_t y2_b_h1 = 3;
    static constexpr uint32_t iter_out2_b_h1 = 3;
    static constexpr uint32_t addrL0C[9] = {0, 16, 32, 48, 64, 80, 96, 112};
    static constexpr uint32_t kdki_c_h0 = 0;
    static constexpr uint32_t qdki_c_h0 = 6;
    static constexpr uint32_t kds1_c_h0 = 6;
    static constexpr uint32_t qds1_c_h0 = 4;
    static constexpr uint32_t y1_c_h0 = 6;
    static constexpr uint32_t out1_c_h0 = 4;
    static constexpr uint32_t s1_delta_c1_h0 = 7;
    static constexpr uint32_t s1_delta_c2_h0 = 6;
    static constexpr uint32_t s1_delta_c3_h0 = 3;
    static constexpr uint32_t s1_delta_c4_h0 = 1;
    static constexpr uint32_t kds2_c_h0 = 2;
    static constexpr uint32_t qds2_c_h0 = 5;
    static constexpr uint32_t y2_c_h0 = 7;
    static constexpr uint32_t out2_c_h0 = 5;
    static constexpr uint32_t s2_delta_c1_h0 = 0;
    static constexpr uint32_t s2_delta_c2_h0 = 3;
    static constexpr uint32_t s2_delta_c3_h0 = 4;
    static constexpr uint32_t s2_delta_c4_h0 = 7;
    static constexpr uint32_t kdki_c_h1 = 0;
    static constexpr uint32_t qdki_c_h1 = 3;
    static constexpr uint32_t kds1_c_h1 = 1;
    static constexpr uint32_t qds1_c_h1 = 6;
    static constexpr uint32_t y1_c_h1 = 3;
    static constexpr uint32_t out1_c_h1 = 6;
    static constexpr uint32_t s1_delta_c1_h1 = 4;
    static constexpr uint32_t s1_delta_c2_h1 = 3;
    static constexpr uint32_t s1_delta_c3_h1 = 1;
    static constexpr uint32_t s1_delta_c4_h1 = 2;
    static constexpr uint32_t kds2_c_h1 = 4;
    static constexpr uint32_t qds2_c_h1 = 5;
    static constexpr uint32_t y2_c_h1 = 2;
    static constexpr uint32_t out2_c_h1 = 5;
    static constexpr uint32_t s2_delta_c1_h1 = 7;
    static constexpr uint32_t s2_delta_c2_h1 = 3;
    static constexpr uint32_t s2_delta_c3_h1 = 2;
    static constexpr uint32_t s2_delta_c4_h1 = 0;
};

#if defined(__DAV_C310_CUBE__)
template <bool Full> class CubeSchedule : public CubeOps<Slots>, private Slots
{
public:
    // Fill starts step 0. Steady overlaps step i with i-1. Drain retires the last step.
    enum Phase { Fill, Steady, Drain };
    template <Phase phase> __aicore__ inline void Step(int iter)
    {
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds2_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds2_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a_h1);
            stage_kplus_qplus_score(kds2_c_h1, qds2_c_h1, kds_qds2_a_h1, kds_qds2_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds2_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h1);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds2_c_h1);
            stage_ub_kds(kds2_ub_h1, kds2_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds2_c_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds2_ub_h1);
        }
        if constexpr (phase == Fill) {
            AscendC::Mutex::Lock<PIPE_MTE1>(qd_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(ki_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(qd2_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(qd2_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(kd_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(kd2_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(ki_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(kd2_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(v_kds2_h1);
            AscendC::Mutex::Lock<PIPE_MTE1>(mm_h1);
            AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds2_h1);
            AscendC::Mutex::Unlock<PIPE_MTE1>(mm_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm_h1);
            AscendC::Mutex::Lock<PIPE_MTE1>(beta_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(gamma_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(gamma_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(beta_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(kd_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(qd_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(s1_h0);
            AscendC::Mutex::Lock<PIPE_FIX>(y2_h1);
            AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h0);
            AscendC::Mutex::Unlock<PIPE_FIX>(y2_h1);
            AscendC::Mutex::Unlock<PIPE_MTE1>(s1_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(kr_h1);
            AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h1);
            AscendC::Mutex::Lock<PIPE_MTE1>(y2_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr_h1);
            AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h1);
            AscendC::Mutex::Unlock<PIPE_MTE1>(y2_h1);
            AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mqk_h1);
            AscendC::Mutex::Lock<PIPE_MTE1>(v_kds1_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(mm_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds1_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(mm_h0);
            AscendC::Mutex::Lock<PIPE_FIX>(y1_h0);
            AscendC::Mutex::Unlock<PIPE_FIX>(y1_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(kr_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(y1_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(y1_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h0);
        }
        if constexpr (phase == Drain) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        if constexpr (phase != Steady) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        if constexpr (phase != Fill) {
            AscendC::Mutex::Lock<PIPE_MTE1>(qd_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(ki_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(qdki_a_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(qd2_h0);
            // In steady state, start QD after three ready events and wait for the other three before KI.
            stage_l0ab_kplus_kminus<phase == Steady>(qdki_a_h0, qdki_b_h0, qd_h0, qd2_h0, ki_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(qd2_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h0);
        }
        if constexpr (phase == Steady) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2_h0);
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kdki_a_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(kd_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qdki_c_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(kd2_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(ki_h0);
            stage_l0ab_kplus_kminus<false, true>(kdki_a_h0, kdki_b_h0, kd_h0, kd2_h0, ki_h0);
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        if constexpr (phase != Fill) {
            stage_kplus_kminus(qdki_c_h0, qdki_a_h0, qdki_b_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kdki_a_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(kd2_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(qdki_c_h0);
        }
        if constexpr (phase == Steady) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki_h0);
        }
        if constexpr (phase != Fill) {
            AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h0);
        }
        if constexpr (phase == Steady) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2_h0);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(qdki_c_h0);
            stage_ub_kplus_kminus(qdki_ub_h0, qdki_c_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(qdki_ub_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(qdki_c_h0);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::Mutex::Lock<PIPE_MTE1>(v_kds2_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kdki_a_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(mm_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kdki_c_h0);
            stage_kplus_kminus(kdki_c_h0, kdki_a_h0, qdki_b_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(qdki_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y2_a_h1);
            stage_l0ab_y2(y2_a_h1, y2_b_h1, mm_h1, v_kds2_h1);
            AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds2_h1);
            AscendC::Mutex::Unlock<PIPE_MTE1>(mm_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kdki_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y2_a_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds2_h0);
        }
        if constexpr (phase == Steady) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm_h1);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kdki_a_h0);
            Wait<PIPE_MTE1, VtoMTE1_UBRelease>();
            Wait<PIPE_MTE1, VtoMTE1_UBRelease>();
            AscendC::Mutex::Lock<PIPE_MTE1>(beta_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(gamma_h0);
            stage_ub_gamma(gamma_ub_h0, beta2_ub_h0, gamma_h0, beta_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(gamma_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(beta_h0);
        }
        if constexpr (phase == Steady) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta_h0);
        }
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE1toV_UBReady>(beta2_ub_h0);
            syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mqk_h0);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y2_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kdki_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y2_c_h1);
            stage_ub_kplus_kminus(kdki_ub_h0, kdki_c_h0);
            stage_state_acc(y2_c_h1, y2_a_h1, y2_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y2_a_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y2_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kdki_c_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kdki_ub_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(kd_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(qd_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(s1_h0);
            AscendC::Mutex::Lock<PIPE_FIX>(y2_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y2_c_h1);
            stage_l0ab_kplus_qplus_score_a(kds_qds1_a_h0, kd_h0, qd_h0);
            stage_l0b_state(kds_qds1_b_h0, s1_h0);
            stage_l1_y<Full>(y2_h1, y2_c_h1, iter - 1, 1, 1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h0);
            AscendC::Mutex::Unlock<PIPE_FIX>(y2_h1);
            AscendC::Mutex::Unlock<PIPE_MTE1>(s1_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y2_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h1);
            AscendC::Mutex::Lock<PIPE_MTE1>(kr_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds1_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds1_c_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h1);
            AscendC::Mutex::Lock<PIPE_MTE1>(y2_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h0);
            stage_kplus_qplus_score(kds1_c_h0, qds1_c_h0, kds_qds1_a_h0, kds_qds1_b_h0);
            stage_l0ab_iter_out_b(iter_out2_a_h1, iter_out2_b_h1, kr_h1, mqk_h1, y2_h1);
        }
        if constexpr (phase == Steady) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr_h1);
        }
        if constexpr (phase != Fill) {
            AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h1);
            AscendC::Mutex::Unlock<PIPE_MTE1>(y2_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h1);
            AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds1_c_h0);
        }
        if constexpr (phase == Steady) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mqk_h1);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds1_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h1);
            stage_ub_kds(kds1_ub_h0, kds1_c_h0);
            stage_iter_out(out2_c_h1, s2_delta_c1_h1, s2_delta_c2_h1, s2_delta_c3_h1, s2_delta_c4_h1,
                            iter_out2_a_h1, iter_out2_b_h1, qds2_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds1_ub_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out2_c_h1);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c2_h1);
            stage_ub_1_iter(s2_delta_ub2_h1, s2_delta_c2_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_h1);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y1_a_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(v_kds1_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(mm_h0);
            stage_l0ab_y1(y1_a_h0, y1_b_h0, mm_h0, v_kds1_h0);
        }
        if constexpr (phase == Steady) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1_h0);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y1_a_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds1_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(mm_h0);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y1_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c1_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y1_c_h0);
            stage_state_acc(y1_c_h0, y1_a_h0, y1_b_h0);
            stage_ub_1_iter(s2_delta_ub1_h1, s2_delta_c1_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y1_a_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h1);
            AscendC::Mutex::Lock<PIPE_FIX>(y1_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y1_c_h0);
            stage_l1_y<Full>(y1_h0, y1_c_h0, iter - 1, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y1_c_h0);
            AscendC::Mutex::Unlock<PIPE_FIX>(y1_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(kr_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h0);
            AscendC::Mutex::Lock<PIPE_MTE1>(y1_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a_h0);
            stage_l0ab_iter_out_a(iter_out1_a_h0, iter_out1_b_h0, kr_h0, mqk_h0, y1_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(y1_h0);
            AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h0);
            stage_iter_out(out1_c_h0, s1_delta_c1_h0, s1_delta_c2_h0, s1_delta_c3_h0, s1_delta_c4_h0,
                            iter_out1_a_h0, iter_out1_b_h0, qds1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a_h0);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c3_h1);
            stage_ub_1_iter(s2_delta_ub3_h1, s2_delta_c3_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h1);
            Wait<PIPE_FIX, (!Full || phase == Drain) ? VtoFIX_UBRelease : MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c4_h1);
            stage_ub_1_iter(s2_delta_ub4_h1, s2_delta_c4_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h1);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c1_h0);
            stage_ub_1_iter(s1_delta_ub1_h0, s1_delta_c1_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h0);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c2_h0);
            stage_ub_1_iter(s1_delta_ub2_h0, s1_delta_c2_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h0);
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c3_h0);
        }
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(qdki_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(ki_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(qd2_h1);
        if constexpr (phase != Drain) {
            stage_l0ab_kplus_kminus(qdki_a_h1, qdki_b_h1, qd_h1, qd2_h1, ki_h1);
        }
        if constexpr (phase != Fill) {
            stage_ub_1_iter(s1_delta_ub3_h0, s1_delta_c3_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub3_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd2_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h1);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h0);
        }
        if constexpr (phase != Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h1);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c4_h0);
            stage_ub_1_iter(s1_delta_ub4_h0, s1_delta_c4_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out2_c_h1);
            stage_ub_out(out2_ub_h1, out2_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out2_c_h1);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub_h1);
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kdki_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(ki_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(kd2_h1);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qdki_c_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h1);
        if constexpr (phase != Drain) {
            stage_kplus_kminus(qdki_c_h1, qdki_a_h1, qdki_b_h1);
            stage_l0ab_kplus_kminus<false, true>(kdki_a_h1, kdki_b_h1, kd_h1, kd2_h1, ki_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(qdki_c_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kdki_a_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd2_h1);
        if constexpr (phase != Drain) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(qdki_c_h1);
            stage_ub_kplus_kminus(qdki_ub_h1, qdki_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(qdki_c_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(qdki_ub_h1);
            Wait<PIPE_MTE1, VtoMTE1_UBRelease>();
            Wait<PIPE_MTE1, VtoMTE1_UBRelease>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(beta_h1);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kdki_c_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(gamma_h1);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kdki_a_h1);
            stage_kplus_kminus(kdki_c_h1, kdki_a_h1, qdki_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(qdki_a_h1);
            stage_ub_gamma(gamma_ub_h1, beta2_ub_h1, gamma_h1, beta_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kdki_c_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(beta_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(gamma_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kdki_a_h1);
            syncCV.SetIntraBlock<MTE1toV_UBReady>(beta2_ub_h1);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h1);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kdki_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(s1_h1);
        if constexpr (phase != Drain) {
            stage_ub_kplus_kminus(kdki_ub_h1, kdki_c_h1);
            stage_l0ab_kplus_qplus_score_a(kds_qds1_a_h1, kd_h1, qd_h1);
            stage_l0b_state(kds_qds1_b_h1, s1_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kdki_c_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(s1_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h1);
        if constexpr (phase != Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kdki_ub_h1);
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out1_c_h0);
            stage_ub_out(out1_ub_h0, out1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out1_c_h0);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub_h0);
        }
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds1_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds1_c_h1);
            stage_kplus_qplus_score(kds1_c_h1, qds1_c_h1, kds_qds1_a_h1, kds_qds1_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds1_c_h1);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(s2_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h0);
        if constexpr (phase != Fill) {
            stage_l0ab_kplus_qplus_score_b(kds_qds2_a_h0, kd_h0, qd_h0);
            stage_l0b_state(kds_qds2_b_h0, s2_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(s2_h0);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd_h0);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds2_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds2_c_h0);
        }
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds1_c_h1);
            stage_ub_kds(kds1_ub_h1, kds1_c_h1);
        }
        if constexpr (phase != Fill) {
            stage_kplus_qplus_score(kds2_c_h0, qds2_c_h0, kds_qds2_a_h0, kds_qds2_b_h0);
        }
        if constexpr (phase != Drain) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds1_c_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds1_ub_h1);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds2_c_h0);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        if constexpr (phase == Drain) {
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds2_c_h0);
            stage_ub_kds(kds2_ub_h0, kds2_c_h0);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds2_c_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds2_ub_h0);
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y1_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(v_kds1_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(mm_h1);
        if constexpr (phase != Drain) {
            stage_l0ab_y1(y1_a_h1, y1_b_h1, mm_h1, v_kds1_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y1_a_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds1_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y1_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y1_c_h1);
            stage_state_acc(y1_c_h1, y1_a_h1, y1_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y1_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y1_a_h1);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(v_kds2_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(mm_h0);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y1_c_h1);
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y2_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(y1_h1);
        if constexpr (phase != Drain) {
            stage_l1_y<Full>(y1_h1, y1_c_h1, iter, 1, 0);
        }
        if constexpr (phase != Fill) {
            stage_l0ab_y2(y2_a_h0, y2_b_h0, mm_h0, v_kds2_h0);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds2_h1);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y2_a_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds2_h0);
        AscendC::Mutex::Unlock<PIPE_FIX>(y1_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm_h0);
        if constexpr (phase != Drain) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y1_c_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm_h0);
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y2_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y2_c_h0);
            stage_state_acc(y2_c_h0, y2_a_h0, y2_b_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y2_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y2_a_h0);
        }
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(y1_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(kr_h1);
        if constexpr (phase != Drain) {
            stage_l0ab_iter_out_a(iter_out1_a_h1, iter_out1_b_h1, kr_h1, mqk_h1, y1_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(y1_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h1);
        if constexpr (phase != Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h1);
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y2_c_h0);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(y2_h0);
        if constexpr (phase != Fill) {
            stage_l1_y<Full>(y2_h0, y2_c_h0, iter - 1, 0, 1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y2_c_h0);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(y2_h0);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h1);
            stage_iter_out(out1_c_h1, s1_delta_c1_h1, s1_delta_c2_h1, s1_delta_c3_h1, s1_delta_c4_h1,
                            iter_out1_a_h1, iter_out1_b_h1, qds1_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out1_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(y2_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(kr_h0);
        if constexpr (phase != Fill) {
            stage_l0ab_iter_out_b(iter_out2_a_h0, iter_out2_b_h0, kr_h0, mqk_h0, y2_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h0);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(y2_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr_h0);
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c1_h1);
            stage_ub_1_iter(s1_delta_ub1_h1, s1_delta_c1_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c2_h1);
            stage_ub_1_iter(s1_delta_ub2_h1, s1_delta_c2_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2_h1);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c3_h1);
            stage_ub_1_iter(s1_delta_ub3_h1, s1_delta_c3_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub3_h1);
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h0);
            stage_iter_out(out2_c_h0, s2_delta_c1_h0, s2_delta_c2_h0, s2_delta_c3_h0, s2_delta_c4_h0,
                            iter_out2_a_h0, iter_out2_b_h0, qds2_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out2_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h0);
        }
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c4_h1);
            stage_ub_1_iter(s1_delta_ub4_h1, s1_delta_c4_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4_h1);
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c1_h0);
            stage_ub_1_iter(s2_delta_ub1_h0, s2_delta_c1_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_h0);
        }
        if constexpr (phase == Drain) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c2_h0);
            stage_ub_1_iter(s2_delta_ub2_h0, s2_delta_c2_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h0);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c4_h0);
            stage_ub_1_iter(s2_delta_ub4_h0, s2_delta_c4_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c3_h0);
            stage_ub_1_iter(s2_delta_ub3_h0, s2_delta_c3_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out2_c_h0);
            stage_ub_out(out2_ub_h0, out2_c_h0);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out2_c_h0);
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h1);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(s2_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h1);
        if constexpr (phase != Drain) {
            stage_l0ab_kplus_qplus_score_b(kds_qds2_a_h1, kd_h1, qd_h1);
            stage_l0b_state(kds_qds2_b_h1, s2_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(s2_h1);
        if constexpr (phase != Drain) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out1_c_h1);
            stage_ub_out(out1_ub_h1, out1_c_h1);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out1_c_h1);
        }
    }
    __aicore__ inline void RunPairs(int count)
    {
        syncCV.Init();

        Step<Fill>(0);
        for (int i = 1; i < count; ++i) {
            Step<Steady>(i);
        }
        Step<Drain>(count);
        syncCV.Finalize();
    }
};
#elif defined(__DAV_C310_VEC__)
template <bool Full, bool Scores> class VectorSchedule : public VectorOps<Slots>, private Slots
{
public:
    int steps;
    VectorCompute<Slots> kdaImp0, kdaImp1;

    // Fill starts step 0. Steady overlaps step i with i-1. Drain retires the last step.
    enum Phase { Fill, Steady, Drain };
    template <Phase phase> __aicore__ inline void Step(int iter)
    {
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, FIXtoMTE3_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(out1_ub_h1);
        if constexpr (phase != Fill) {
            stage_out1(kdaImp1, iter - 1, out1_ub_h1, 0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(out1_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(kd_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kds2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(v_kds2_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(qd2_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(qd_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(kd2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h1);
        if constexpr (phase != Fill) {
            stage_v_corr<1, 1>(kdaImp1, v_kds2_ub_h1, kds2_ub_h1, beta2_ub_h1);
            kdaImp0.stage_v_corr_load<1>((iter - 1) * 2 + 1);
            stage_qplus_kplus<phase == Steady>(kdaImp0, qd_h0, kd_h0, kd2_h0, qd2_h0, qd_ub_h0, kd_ub_h0, kd2_ub_h0, qd2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(qd_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(kd2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(qd2_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd2_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(kd_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(out2_ub_h1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta2_ub_h1);
        }
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(qdki_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(v_kds2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kds2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h1);
        if constexpr (phase != Fill) {
            if constexpr (phase == Drain) {
                syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd2_h0);
                syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd_h0);
            }
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(gamma_pre_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(ki_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(beta_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(kr_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(beta1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kn1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(qn1_ub_h1);
        if constexpr (phase == Steady) {
            stage_kminus_kres<true>(kdaImp0, ki_h0, kr_h0, gamma_h0, beta_h0, ki_ub_h0, kr_ub_h0, gamma_pre_ub_h0,
                                beta_ub_h0);
        }
        if constexpr (phase != Drain) {
            stage_prepare_g<Full, 1>(kdaImp1, iter, gamma1_pre_ub_h1, beta1_ub_h1, qn1_ub_h1, kn1_ub_h1);
        }
        if constexpr (phase == Drain) {
            stage_kminus_kres(kdaImp0, ki_h0, kr_h0, gamma_h0, beta_h0, ki_ub_h0, kr_ub_h0, gamma_pre_ub_h0, beta_ub_h0);
        }
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(kr_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kdki_ub_h0);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kr_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(ki_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(gamma_pre_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta_h0);
        }
        if constexpr (phase == Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(ki_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma1_pre_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(beta_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(beta1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kn1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(qn1_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(v_kds2_ub_h1);
        if constexpr (phase != Fill) {
            stage_v_corr_l1(kdaImp1, v_kds2_h1, v_kds2_ub_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds2_ub_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kds1_ub_h0);
        }
        if constexpr (Full && phase != Fill) {
            // Retire the previous head-0 gate after its L1 transfers, including the drain step.
            kdaImp0.ExportGated<0>();
            if (iter < steps) {
                kdaImp0.stage_prepare_g_prefetch<0>(iter);
            }
        }
        AscendC::Mutex::Lock<PIPE_V>(kn1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(qn1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(beta1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kn_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(qn_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(beta_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(gamma2_pre_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, MTE1toV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kdki_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(qdki_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(mqk_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h0);
        if constexpr (phase != Fill) {
            stage_tril<Scores>(kdaImp0, mqk_ub_h0, l_ub_h0, kdki_ub_h0, qdki_ub_h0, beta2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(qdki_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(mqk_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kdki_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(m1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h0);
        if constexpr (phase != Fill) {
            kdaImp0.stage_tril_inv_top((__ubuf__ float *)Ptr(m1_ub_h0),
                              (__ubuf__ float *)Ptr(l_ub_h0), (__ubuf__ float *)kdaImp0.identity);
        }
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h0);
        if constexpr (phase == Steady) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(mqk_ub_h0);
        if constexpr (phase != Fill) {
            stage_masked_qk<Scores>(kdaImp0, mqk_h0, mqk_ub_h0, iter - 1);
            if constexpr (!Scores) {
                syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mqk_h0);
            }
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(mqk_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(m1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(m_ub_h0);
        if constexpr (phase != Fill) {
            kdaImp0.stage_tril_inv_bottom((__ubuf__ uint32_t *)Ptr(m_ub_h0), (__ubuf__ float *)Ptr(m1_ub_h0),
                                 (__ubuf__ float *)Ptr(l_ub_h0), (__ubuf__ float *)kdaImp0.identity);
            if constexpr (Scores) {
                PackScore(Ptr(m_ub_h0));
            }
        }
        AscendC::Mutex::Unlock<PIPE_V>(m_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub1_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(m_ub_h0);
        if constexpr (phase != Fill) {
            stage_tril_inv_l1<Scores>(kdaImp0, mm_h0, m_ub_h0, iter - 1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(m_ub_h0);
        if constexpr (phase != Fill) {
            if constexpr (!Scores) {
                syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm_h0);
            }
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(v_kds1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kds1_ub_h0);
        if constexpr (phase != Fill) {
            stage_v_corr<0, 0>(kdaImp0, v_kds1_ub_h0, kds1_ub_h0, beta2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub3_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(v_kds1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kds1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kn_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(ki_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(qn_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kr_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kd2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kd_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(qd2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(qd_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma2_pre_ub_h1);
        if constexpr (phase != Drain) {
            stage_prepare_qplus_kplus_kminus_kres<Full, 1>(kdaImp1, qd_ub_h1, kd_ub_h1, kd2_ub_h1, qd2_ub_h1, ki_ub_h1, kr_ub_h1,
                                     gamma_pre_ub_h1, qn_ub_h1, kn_ub_h1);
            if constexpr (!Full) {
                if (iter + 1 < steps) {
                    kdaImp1.stage_prepare_g_prefetch<1>(iter + 1);
                }
            }
            kdaImp1.stage_v_corr_load<0>(iter * 2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(qd2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(qd_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kd_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_pre_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(qn_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kn_ub_h1);
        if constexpr (Full && phase != Drain) {
            // FIX reuses the Q snapshot slot after MTE3 finishes exporting it.
            AscendC::Mutex::Lock<PIPE_MTE3>(qn_ub_h1);
            AscendC::Mutex::Lock<PIPE_MTE3>(kn_ub_h1);
            kdaImp1.ExportNormalized<1>(Ptr(qn_ub_h1), Ptr(kn_ub_h1));
            AscendC::Mutex::Unlock<PIPE_MTE3>(kn_ub_h1);
            AscendC::Mutex::Unlock<PIPE_MTE3>(qn_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(kd2_ub_h1);
        if constexpr (!Full && phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub4_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(ki_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kr_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(v_kds1_ub_h0);
        if constexpr (phase != Fill) {
            stage_v_corr_l1(kdaImp0, v_kds1_h0, v_kds1_ub_h0);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub2_h1);
            if constexpr (Full) {
                // Match FIX consumption order on the shared release queue.
                syncCV.SetIntraBlock<phase == Drain ? VtoFIX_UBRelease : MTE3toFIX_UBRelease>(s2_delta_ub4_h1);
            }
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds1_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds1_h0);
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase == Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub1_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub2_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(gamma_pre_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(kr_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(ki_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(fp_s2_h1);
        AscendC::Mutex::Lock<PIPE_V>(ss2_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(beta_ub_h1);
        if constexpr (phase != Drain) {
            stage_kminus_kres(kdaImp1, ki_h1, kr_h1, gamma_h1, beta_h1, ki_ub_h1, kr_ub_h1, gamma_pre_ub_h1, beta_ub_h1);
        }
        if constexpr (phase != Fill) {
            stage_iter_partial<Full, 1>(kdaImp1, s1_partial_ub_h1, s2_delta_ub1_h1, s2_delta_ub2_h1, gamma_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_partial_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(ki_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(ss2_ub_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(ki_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub1_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(kr_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(gamma_pre_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub2_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub1_h0);
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub2_h0);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub3_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(beta_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_partial_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kr_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(kd2_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(qd_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(kd_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(qd2_ub_h1);
        if constexpr (phase == Steady) {
            stage_qplus_kplus<true>(kdaImp1, qd_h1, kd_h1, kd2_h1, qd2_h1, qd_ub_h1, kd_ub_h1, kd2_ub_h1, qd2_ub_h1);
        }
        if constexpr (phase == Fill) {
            stage_qplus_kplus(kdaImp1, qd_h1, kd_h1, kd2_h1, qd2_h1, qd_ub_h1, kd_ub_h1, kd2_ub_h1, qd2_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(qd2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(qd_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(kd_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(kd2_ub_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub4_h0);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kdki_ub_h1);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(qdki_ub_h1);
        }
        if constexpr (phase == Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd2_h1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd2_h1);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub4_h1);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub3_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(fp_s1_partial_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h1);
        if constexpr (phase != Fill) {
            stage_iter_final<Full, 1>(kdaImp1, s1_partial_ub_h1, s2_delta_ub3_h1, s2_delta_ub4_h1, gamma_ub_h1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub4_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub3_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(out1_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_h1);
        if constexpr (phase == Fill) {
            kdaImp1.PackInitial<Full>(Slots::addrUB[s1_ub_h1] * 512);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, MTE1toV_UBReady>();
        }
        if constexpr (phase == Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(fp_s1_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(ss1_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(ss1_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(s1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub2_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub1_h0);
        if constexpr (phase != Drain) {
            stage_s1<Full, 1, true>(kdaImp1, iter, s1_h1, s1_ub_h1, 0);
        }
        if constexpr (phase == Steady) {
            stage_iter_partial<Full, 0, 0>(kdaImp0, s2_partial_ub_h0, s1_delta_ub1_h0, s1_delta_ub2_h0, gamma_ub_h0);
            Wait<PIPE_V, FIXtoV_UBReady>();
            stage_iter_partial<Full, 0, 1>(kdaImp0, s2_partial_ub_h0, s1_delta_ub1_h0, s1_delta_ub2_h0, gamma_ub_h0);
        }
        if constexpr (phase == Drain) {
            stage_iter_partial<Full, 0>(kdaImp0, s2_partial_ub_h0, s1_delta_ub1_h0, s1_delta_ub2_h0, gamma_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(s1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(ss1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(ss1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub1_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub2_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_partial_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s2_partial_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h0);
        if constexpr (!Full && phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1_h1);
        }
        if constexpr (Full && phase != Drain) {
            // Give the state snapshot priority over gate writes.
            kdaImp1.ExportGated<1>();
            if (iter + 1 < steps) {
                kdaImp1.stage_prepare_g_prefetch<1>(iter + 1);
            }
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, FIXtoMTE3_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(out2_ub_h1);
        if constexpr (phase != Fill) {
            stage_out1(kdaImp1, iter - 1, out2_ub_h1, 1);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(out2_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase == Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub3_h0);
        AscendC::Mutex::Lock<PIPE_V>(fp_s2_partial_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub4_h0);
        if constexpr (phase == Steady) {
            stage_iter_final<Full, 0, 0>(kdaImp0, s2_ub_h0, s1_delta_ub3_h0, s1_delta_ub4_h0, gamma_ub_h0);
            Wait<PIPE_V, FIXtoV_UBReady>();
            stage_iter_final<Full, 0, 1>(kdaImp0, s2_ub_h0, s1_delta_ub3_h0, s1_delta_ub4_h0, gamma_ub_h0);
        }
        if constexpr (phase == Drain) {
            stage_iter_final<Full, 0>(kdaImp0, s2_ub_h0, s1_delta_ub3_h0, s1_delta_ub4_h0, gamma_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub4_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub3_h0);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s2_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub1_h0);
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_V, MTE1toV_UBReady>();
            Wait<PIPE_V, MTE1toV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(qdki_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(mqk_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kdki_ub_h1);
        if constexpr (phase != Drain) {
            stage_tril<Scores>(kdaImp1, mqk_ub_h1, l_ub_h1, kdki_ub_h1, qdki_ub_h1, beta2_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(mqk_ub_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(kds1_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(kdki_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(qdki_ub_h1);
        if constexpr (phase == Drain) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(ss2_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(s2_ub_h0);
        if constexpr (phase != Fill) {
            stage_s1<Full, 0, false>(kdaImp0, iter - 1, s2_h0, s2_ub_h0, 1);
            if constexpr (!Full) {
                syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2_h0);
            }
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(ss2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(s2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(m1_ub_h1);
        if constexpr (phase != Drain) {
            kdaImp1.stage_tril_inv_top((__ubuf__ float *)Ptr(m1_ub_h1),
                              (__ubuf__ float *)Ptr(l_ub_h1), (__ubuf__ float *)kdaImp1.identity);
        }
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, FIXtoMTE3_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(out1_ub_h0);
        if constexpr (phase != Fill) {
            stage_out1(kdaImp0, iter - 1, out1_ub_h0, 0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(out1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(m_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(m1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h1);
        if constexpr (phase != Drain) {
            kdaImp1.stage_tril_inv_bottom((__ubuf__ uint32_t *)Ptr(m_ub_h1), (__ubuf__ float *)Ptr(m1_ub_h1),
                                 (__ubuf__ float *)Ptr(l_ub_h1), (__ubuf__ float *)kdaImp1.identity);
            if constexpr (Scores) {
                PackScore(Ptr(m_ub_h1));
            }
        }
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(kds2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(m_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(m_ub_h1);
        if constexpr (phase != Drain) {
            stage_tril_inv_l1<Scores>(kdaImp1, mm_h1, m_ub_h1, iter);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(m_ub_h1);
        if constexpr (phase != Drain) {
            if constexpr (!Scores) {
                syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm_h1);
            }
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub1_h1);
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(kds1_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(mqk_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(v_kds1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h1);
        if constexpr (phase != Drain) {
            stage_v_corr<1, 0>(kdaImp1, v_kds1_ub_h1, kds1_ub_h1, beta2_ub_h1);
            if constexpr (!Full) {
                kdaImp0.stage_v_corr_load<0>(iter * 2);
            }
            stage_masked_qk<Scores>(kdaImp1, mqk_h1, mqk_ub_h1, iter);
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub4_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(v_kds1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kds1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h1);
        if constexpr (!Scores && phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mqk_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(mqk_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(v_kds2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kds2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h0);
        if constexpr (phase != Fill) {
            stage_v_corr<0, 1>(kdaImp0, v_kds2_ub_h0, kds2_ub_h0, beta2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(kds2_ub_h0);
        if constexpr (phase != Drain) {
            if constexpr (Full) {
                kdaImp0.stage_v_corr_load<0>(iter * 2);
            }
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub3_h1);
            syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(v_kds2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(v_kds1_ub_h1);
        if constexpr (phase != Drain) {
            stage_v_corr_l1(kdaImp1, v_kds1_h1, v_kds1_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds1_ub_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds1_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(v_kds2_ub_h0);
        if constexpr (phase != Fill) {
            stage_v_corr_l1(kdaImp0, v_kds2_h0, v_kds2_ub_h0);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2_h0);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub2_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(beta1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kn1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(qn1_ub_h0);
        if constexpr (phase != Drain) {
            stage_prepare_g<Full, 0>(kdaImp0, iter, gamma1_pre_ub_h0, beta1_ub_h0, qn1_ub_h0, kn1_ub_h0);
            kdaImp1.stage_v_corr_load<1>(iter * 2 + 1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(qn1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(gamma1_pre_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kn1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(beta1_ub_h0);
        if constexpr (phase != Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub1_h1);
        AscendC::Mutex::Lock<PIPE_V>(fp_s1_h1);
        AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(ss1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub2_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h1);
        if constexpr (phase != Drain) {
            stage_iter_partial<Full, 0>(kdaImp1, s2_partial_ub_h1, s1_delta_ub1_h1, s1_delta_ub2_h1, gamma_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s2_partial_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub1_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub2_h1);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s2_partial_h1);
        AscendC::Mutex::Unlock<PIPE_V>(ss1_ub_h1);
        if constexpr (phase != Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub4_h1);
        AscendC::Mutex::Lock<PIPE_V>(fp_s2_partial_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub3_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_h1);
        if constexpr (phase != Drain) {
            stage_iter_final<Full, 0>(kdaImp1, s2_ub_h1, s1_delta_ub3_h1, s1_delta_ub4_h1, gamma_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub3_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub3_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub4_h1);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s2_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub4_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        if constexpr (phase == Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(s2_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(ss2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(fp_s2_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub2_h0);
        AscendC::Mutex::Lock<PIPE_V>(ss2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub1_h0);
        if constexpr (phase != Drain) {
            stage_s1<Full, 1, false>(kdaImp1, iter, s2_h1, s2_ub_h1, 1);
        }
        if constexpr (phase == Steady) {
            stage_iter_partial<Full, 1, 0>(kdaImp0, s1_partial_ub_h0, s2_delta_ub1_h0, s2_delta_ub2_h0, gamma_ub_h0);
            Wait<PIPE_V, FIXtoV_UBReady>();
            stage_iter_partial<Full, 1, 1>(kdaImp0, s1_partial_ub_h0, s2_delta_ub1_h0, s2_delta_ub2_h0, gamma_ub_h0);
        }
        if constexpr (phase == Drain) {
            stage_iter_partial<Full, 1>(kdaImp0, s1_partial_ub_h0, s2_delta_ub1_h0, s2_delta_ub2_h0, gamma_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_partial_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out1_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(ss2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(s2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(ss2_ub_h0);
        if constexpr (!Full && phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s1_partial_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub1_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub2_h0);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, FIXtoMTE3_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(out2_ub_h0);
        if constexpr (phase != Fill) {
            stage_out1(kdaImp0, iter - 1, out2_ub_h0, 1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kds2_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(out2_ub_h0);
        if constexpr (phase == Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub3_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(fp_s1_partial_h0);
        AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub4_h0);
        if constexpr (phase == Steady) {
            stage_iter_final<Full, 1, 1>(kdaImp0, s1_partial_ub_h0, s2_delta_ub3_h0, s2_delta_ub4_h0, gamma_ub_h0);
            Wait<PIPE_V, FIXtoV_UBReady>();
            stage_iter_final<Full, 1, 0>(kdaImp0, s1_partial_ub_h0, s2_delta_ub3_h0, s2_delta_ub4_h0, gamma_ub_h0);
        }
        if constexpr (phase == Drain) {
            stage_iter_final<Full, 1>(kdaImp0, s1_partial_ub_h0, s2_delta_ub3_h0, s2_delta_ub4_h0, gamma_ub_h0);
        }
        if constexpr (phase == Fill) {
            kdaImp0.PackInitial<Full>(Slots::addrUB[s1_ub_h0] * 512);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_ub_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_h0);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub3_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub4_h0);
        // Overlap the state transfer with QD/KD preparation for head 0.
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(s1_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(ss1_ub_h0);
        if constexpr (phase != Drain) {
            stage_s1<Full, 0, true>(kdaImp0, iter, s1_h0, s1_ub_h0, 0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(ss1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(s1_ub_h0);
        if constexpr (!Full && phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1_h0);
        }
        AscendC::Mutex::Lock<PIPE_V>(qn1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kn1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(beta1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(qn_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(beta_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(gamma2_pre_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kn_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kr_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kd2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kd_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(ki_ub_h0);
        // KI-A reuses the upper half of the snapshot after MTE3 reads it.
        AscendC::Mutex::Lock<PIPE_V>(s2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(qd2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(qd_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma2_pre_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(qn_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kn_ub_h0);
        if constexpr (phase != Drain) {
            stage_prepare_qplus_kplus_kminus_kres<Full, 0>(kdaImp0, qd_ub_h0, kd_ub_h0, kd2_ub_h0, qd2_ub_h0, ki_ub_h0, kr_ub_h0,
                                     gamma_pre_ub_h0, qn_ub_h0, kn_ub_h0);
            if constexpr (!Full) {
                if (iter + 1 < steps) {
                    kdaImp0.stage_prepare_g_prefetch<0>(iter + 1);
                }
            }
        }
        AscendC::Mutex::Unlock<PIPE_V>(qd_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kr_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_pre_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(ki_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(qd2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kd_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(qn_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kd2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kn_ub_h0);
        if constexpr (Full && phase != Drain) {
            // Transfer the two snapshot slots to MTE3. Only input reuse waits for GM completion.
            AscendC::Mutex::Lock<PIPE_MTE3>(qn_ub_h0);
            AscendC::Mutex::Lock<PIPE_MTE3>(kn_ub_h0);
            kdaImp0.ExportNormalized<0>(Ptr(qn_ub_h0), Ptr(kn_ub_h0));
            AscendC::Mutex::Unlock<PIPE_MTE3>(kn_ub_h0);
            AscendC::Mutex::Unlock<PIPE_MTE3>(qn_ub_h0);
        }
    }
    __aicore__ inline void RunPairs(int count)
    {
        kdaImp0.InitState();
        kdaImp1.InitState();
        if (count) {
            steps = count;
            syncCV.Init();
            kdaImp0.stage_prepare_g_prefetch<0>(0);
            kdaImp1.stage_prepare_g_prefetch<1>(0);
            Step<Fill>(0);
            for (int i = 1; i < count; ++i) {
                Step<Steady>(i);
            }
            Step<Drain>(count);
            syncCV.Finalize();
        }
        kdaImp0.StoreState();
        kdaImp1.StoreState();
    }
};
#endif
} // namespace KdaForward::Chunk32::H2U1
