#pragma once

namespace KdaForward::Chunk32::H1U2
{
// Shared solver layout. UB offsets are per AIV in 512 B units; L1 and L0 use KiB.
struct Slots {
    // Resident state, input staging and scratch use the same 512-byte unit as addrUB.
    static constexpr uint32_t Unroll = 2;
    static constexpr uint32_t KiAUb = 0; // H1 uses qn_ub instead.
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
    // The next state write follows vec_v_kds on PIPE_V. Output writes use the lower half.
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
    static constexpr uint32_t addrL0B[9] = {0, 0, 16, 16, 16, 16, 48, 40};
    static constexpr uint32_t kdki_b_h0 = 1;
    static constexpr uint32_t qdki_b_h0 = 7;
    static constexpr uint32_t kds_qds1_b_h0 = 5;
    static constexpr uint32_t y1_b_h0 = 1;
    static constexpr uint32_t iter_out1_b_h0 = 5;
    static constexpr uint32_t kds_qds2_b_h0 = 5;
    static constexpr uint32_t y2_b_h0 = 5;
    static constexpr uint32_t iter_out2_b_h0 = 5;
    static constexpr uint32_t kdki_b_h1 = 7;
    static constexpr uint32_t qdki_b_h1 = 1;
    static constexpr uint32_t kds_qds1_b_h1 = 5;
    static constexpr uint32_t y1_b_h1 = 6;
    static constexpr uint32_t iter_out1_b_h1 = 6;
    static constexpr uint32_t kds_qds2_b_h1 = 5;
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
} // namespace KdaForward::Chunk32::H1U2
