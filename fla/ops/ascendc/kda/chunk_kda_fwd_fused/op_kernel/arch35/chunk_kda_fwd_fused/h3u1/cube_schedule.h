#pragma once

namespace KdaForward::Chunk32::H3U1
{
class CubeSchedule : public ::Kernel<bfloat16_t>, private Slots
{
public:
    using Slots::addrL0A;
    using Slots::addrL0B;
    using Slots::addrL0C;
    using Slots::addrL1;
    using Slots::addrUB;
    using Slots::beta2_ub_h0;
    using Slots::beta2_ub_h1;
    using Slots::beta2_ub_h2;
    using Slots::beta_h0;
    using Slots::beta_h1;
    using Slots::beta_h2;
    using Slots::gamma_h0;
    using Slots::gamma_h1;
    using Slots::gamma_h2;
    using Slots::gamma_ub_h0;
    using Slots::gamma_ub_h1;
    using Slots::gamma_ub_h2;
    using Slots::iter_out1_a_h0;
    using Slots::iter_out1_a_h1;
    using Slots::iter_out1_a_h2;
    using Slots::iter_out1_b_h0;
    using Slots::iter_out1_b_h1;
    using Slots::iter_out1_b_h2;
    using Slots::iter_out2_a_h0;
    using Slots::iter_out2_a_h1;
    using Slots::iter_out2_a_h2;
    using Slots::iter_out2_b_h0;
    using Slots::iter_out2_b_h1;
    using Slots::iter_out2_b_h2;
    using Slots::kd2_h0;
    using Slots::kd2_h1;
    using Slots::kd2_h2;
    using Slots::kd_h0;
    using Slots::kd_h1;
    using Slots::kd_h2;
    using Slots::kdki_a_h0;
    using Slots::kdki_a_h1;
    using Slots::kdki_a_h2;
    using Slots::kdki_b_h0;
    using Slots::kdki_b_h1;
    using Slots::kdki_b_h2;
    using Slots::kdki_c_h0;
    using Slots::kdki_c_h1;
    using Slots::kdki_c_h2;
    using Slots::kdki_ub_h0;
    using Slots::kdki_ub_h1;
    using Slots::kdki_ub_h2;
    using Slots::kds1_c_h0;
    using Slots::kds1_c_h1;
    using Slots::kds1_c_h2;
    using Slots::kds1_ub_h0;
    using Slots::kds1_ub_h1;
    using Slots::kds1_ub_h2;
    using Slots::kds2_c_h0;
    using Slots::kds2_c_h1;
    using Slots::kds2_c_h2;
    using Slots::kds2_ub_h0;
    using Slots::kds2_ub_h1;
    using Slots::kds2_ub_h2;
    using Slots::kds_qds1_a_h0;
    using Slots::kds_qds1_a_h1;
    using Slots::kds_qds1_a_h2;
    using Slots::kds_qds1_b_h0;
    using Slots::kds_qds1_b_h1;
    using Slots::kds_qds1_b_h2;
    using Slots::kds_qds2_a_h0;
    using Slots::kds_qds2_a_h1;
    using Slots::kds_qds2_a_h2;
    using Slots::kds_qds2_b_h0;
    using Slots::kds_qds2_b_h1;
    using Slots::kds_qds2_b_h2;
    using Slots::ki_h0;
    using Slots::ki_h1;
    using Slots::ki_h2;
    using Slots::kr_h0;
    using Slots::kr_h1;
    using Slots::kr_h2;
    using Slots::m_h0;
    using Slots::m_h1;
    using Slots::m_h2;
    using Slots::mm1_a_h0;
    using Slots::mm1_a_h1;
    using Slots::mm1_a_h2;
    using Slots::mm1_b_h0;
    using Slots::mm1_b_h1;
    using Slots::mm1_b_h2;
    using Slots::mm1_c_h0;
    using Slots::mm1_c_h1;
    using Slots::mm1_c_h2;
    using Slots::mm1_h0;
    using Slots::mm1_h1;
    using Slots::mm1_h2;
    using Slots::mm2_a_h0;
    using Slots::mm2_a_h1;
    using Slots::mm2_a_h2;
    using Slots::mm2_b_h0;
    using Slots::mm2_b_h1;
    using Slots::mm2_b_h2;
    using Slots::mm2_c_h0;
    using Slots::mm2_c_h1;
    using Slots::mm2_c_h2;
    using Slots::mm_h0;
    using Slots::mm_h1;
    using Slots::mm_h2;
    using Slots::mmt_h0;
    using Slots::mmt_h1;
    using Slots::mmt_h2;
    using Slots::mqk_h0;
    using Slots::mqk_h1;
    using Slots::mqk_h2;
    using Slots::out1_c_h0;
    using Slots::out1_c_h1;
    using Slots::out1_c_h2;
    using Slots::out1_ub_h0;
    using Slots::out1_ub_h1;
    using Slots::out1_ub_h2;
    using Slots::out2_c_h0;
    using Slots::out2_c_h1;
    using Slots::out2_c_h2;
    using Slots::out2_ub_h0;
    using Slots::out2_ub_h1;
    using Slots::out2_ub_h2;
    using Slots::qd2_h0;
    using Slots::qd2_h1;
    using Slots::qd2_h2;
    using Slots::qd_h0;
    using Slots::qd_h1;
    using Slots::qd_h2;
    using Slots::qdki_a_h0;
    using Slots::qdki_a_h1;
    using Slots::qdki_a_h2;
    using Slots::qdki_b_h0;
    using Slots::qdki_b_h1;
    using Slots::qdki_b_h2;
    using Slots::qdki_c_h0;
    using Slots::qdki_c_h1;
    using Slots::qdki_c_h2;
    using Slots::qdki_ub_h0;
    using Slots::qdki_ub_h1;
    using Slots::qdki_ub_h2;
    using Slots::qds1_c_h0;
    using Slots::qds1_c_h1;
    using Slots::qds1_c_h2;
    using Slots::qds2_c_h0;
    using Slots::qds2_c_h1;
    using Slots::qds2_c_h2;
    using Slots::s1_delta_c1_h0;
    using Slots::s1_delta_c1_h1;
    using Slots::s1_delta_c1_h2;
    using Slots::s1_delta_c2_h0;
    using Slots::s1_delta_c2_h1;
    using Slots::s1_delta_c2_h2;
    using Slots::s1_delta_c3_h0;
    using Slots::s1_delta_c3_h1;
    using Slots::s1_delta_c3_h2;
    using Slots::s1_delta_c4_h0;
    using Slots::s1_delta_c4_h1;
    using Slots::s1_delta_c4_h2;
    using Slots::s1_delta_ub1_h0;
    using Slots::s1_delta_ub1_h1;
    using Slots::s1_delta_ub1_h2;
    using Slots::s1_delta_ub2_h0;
    using Slots::s1_delta_ub2_h1;
    using Slots::s1_delta_ub2_h2;
    using Slots::s1_delta_ub3_h0;
    using Slots::s1_delta_ub3_h1;
    using Slots::s1_delta_ub3_h2;
    using Slots::s1_delta_ub4_h0;
    using Slots::s1_delta_ub4_h1;
    using Slots::s1_delta_ub4_h2;
    using Slots::s1_h0;
    using Slots::s1_h1;
    using Slots::s1_h2;
    using Slots::s2_delta_c1_h0;
    using Slots::s2_delta_c1_h1;
    using Slots::s2_delta_c1_h2;
    using Slots::s2_delta_c2_h0;
    using Slots::s2_delta_c2_h1;
    using Slots::s2_delta_c2_h2;
    using Slots::s2_delta_c3_h0;
    using Slots::s2_delta_c3_h1;
    using Slots::s2_delta_c3_h2;
    using Slots::s2_delta_c4_h0;
    using Slots::s2_delta_c4_h1;
    using Slots::s2_delta_c4_h2;
    using Slots::s2_delta_ub1_h0;
    using Slots::s2_delta_ub1_h1;
    using Slots::s2_delta_ub1_h2;
    using Slots::s2_delta_ub2_h0;
    using Slots::s2_delta_ub2_h1;
    using Slots::s2_delta_ub2_h2;
    using Slots::s2_delta_ub3_h0;
    using Slots::s2_delta_ub3_h1;
    using Slots::s2_delta_ub3_h2;
    using Slots::s2_delta_ub4_h0;
    using Slots::s2_delta_ub4_h1;
    using Slots::s2_delta_ub4_h2;
    using Slots::s2_h0;
    using Slots::s2_h1;
    using Slots::s2_h2;
    using Slots::v_kds1_h0;
    using Slots::v_kds1_h1;
    using Slots::v_kds1_h2;
    using Slots::v_kds2_h0;
    using Slots::v_kds2_h1;
    using Slots::v_kds2_h2;
    using Slots::y1_a_h0;
    using Slots::y1_a_h1;
    using Slots::y1_a_h2;
    using Slots::y1_b_h0;
    using Slots::y1_b_h1;
    using Slots::y1_b_h2;
    using Slots::y1_c_h0;
    using Slots::y1_c_h1;
    using Slots::y1_c_h2;
    using Slots::y1_h0;
    using Slots::y1_h1;
    using Slots::y1_h2;
    using Slots::y2_a_h0;
    using Slots::y2_a_h1;
    using Slots::y2_a_h2;
    using Slots::y2_b_h0;
    using Slots::y2_b_h1;
    using Slots::y2_b_h2;
    using Slots::y2_c_h0;
    using Slots::y2_c_h1;
    using Slots::y2_c_h2;
    using Slots::y2_h0;
    using Slots::y2_h1;
    using Slots::y2_h2;

    template <pipe_t pipe, uint32_t event> __aicore__ inline void Wait()
    {
        uint32_t flag = event;
        if constexpr (event == MTE3toMTE1_L1Ready || event == VtoFIX_UBRelease || event == MTE3toFIX_UBRelease ||
                      event == FIXtoV_UBReady || event == MTE1toMTE3_L1Release) {
            flag += (syncCV.flagCount[event]++ / sync_phase_period) & 1U;
        }
        AscendC::CrossCoreWaitFlag<cv_sync_mode, pipe>(flag);
        AscendC::CrossCoreWaitFlag<cv_sync_mode, pipe>(flag + peer_vector_flag_offset);
    }
    __aicore__ inline void matmul_mm2_h0(int loop_id, uint32_t mm2_c_h0, uint32_t mm2_a_h0, uint32_t mm2_b_h0)
    {
        matmul_mm1_h0(loop_id, mm2_c_h0, mm2_a_h0, mm2_b_h0);
    }
    __aicore__ inline void matmul_y1_h0(int loop_id, uint32_t y1_c_h0, uint32_t y1_a_h0, uint32_t y1_b_h0)
    {
        auto m_l0a_addr = L0a<bfloat16_t>(addrL0A[y1_a_h0] * 1024);
        auto v_kds_l0b_addr = L0b<bfloat16_t>(addrL0B[y1_b_h0] * 1024);
        auto y_l0c_addr = L0c<float>(addrL0C[y1_c_h0] * 1024);
        mmad<32, 32, 128>(y_l0c_addr, m_l0a_addr, v_kds_l0b_addr);
    }
    __aicore__ inline void matmul_iter_out1_h0(int loop_id, uint32_t out1_c_h0, uint32_t s1_delta_c1_h0,
                                               uint32_t s1_delta_c2_h0, uint32_t s1_delta_c3_h0,
                                               uint32_t s1_delta_c4_h0, uint32_t iter_out1_a_h0,
                                               uint32_t iter_out1_b_h0, uint32_t qds1_c_h0)
    {
        auto kr_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out1_a_h0] * 1024);
        auto mqk_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out1_a_h0] * 1024 + 32 * 128 * 2);
        auto y_l0b_addr1 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h0] * 1024);
        auto y_l0b_addr2 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h0] * 1024 + 32 * 32 * 2);
        auto y_l0b_addr3 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h0] * 1024 + 32 * 32 * 2 * 2);
        auto y_l0b_addr4 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h0] * 1024 + 32 * 32 * 2 * 3);
        auto s_delta_l0c_addr1 = L0c<float>(addrL0C[s1_delta_c1_h0] * 1024);
        auto s_delta_l0c_addr2 = L0c<float>(addrL0C[s1_delta_c2_h0] * 1024);
        auto s_delta_l0c_addr3 = L0c<float>(addrL0C[s1_delta_c3_h0] * 1024);
        auto s_delta_l0c_addr4 = L0c<float>(addrL0C[s1_delta_c4_h0] * 1024);
        auto out_l0c_addr1 = L0c<float>(addrL0C[out1_c_h0] * 1024);
        auto out_l0c_addr2 = L0c<float>(addrL0C[out1_c_h0] * 1024 + 32 * 32 * 4);
        auto out_l0c_addr3 = L0c<float>(addrL0C[out1_c_h0] * 1024 + 32 * 32 * 4 * 2);
        auto out_l0c_addr4 = L0c<float>(addrL0C[out1_c_h0] * 1024 + 32 * 32 * 4 * 3);
        mmad<128, 32, 32>(s_delta_l0c_addr1, kr_l0a_addr, y_l0b_addr1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c1_h0);
        mmad<128, 32, 32>(s_delta_l0c_addr2, kr_l0a_addr, y_l0b_addr2);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c2_h0);
        mmad<128, 32, 32>(s_delta_l0c_addr3, kr_l0a_addr, y_l0b_addr3);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c3_h0);
        mmad<128, 32, 32>(s_delta_l0c_addr4, kr_l0a_addr, y_l0b_addr4);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c4_h0);
        mmad_acc<32, 32, 32>(out_l0c_addr1, mqk_l0a_addr, y_l0b_addr1);
        mmad_acc<32, 32, 32>(out_l0c_addr2, mqk_l0a_addr, y_l0b_addr2);
        mmad_acc<32, 32, 32>(out_l0c_addr3, mqk_l0a_addr, y_l0b_addr3);
        mmad_acc<32, 32, 32>(out_l0c_addr4, mqk_l0a_addr, y_l0b_addr4);
    }
    __aicore__ inline void matmul_kdki_h0(int loop_id, uint32_t kdki_c_h0, uint32_t kdki_a_h0, uint32_t kdki_b_h0)
    {
        auto kd_l0a_addr1 = L0a<bfloat16_t>(addrL0A[kdki_a_h0] * 1024);
        auto kd_l0a_addr2 = L0a<bfloat16_t>(addrL0A[kdki_a_h0] * 1024 + 32 * 128 * 2);
        auto kd2_l0a_addr1 = L0a<bfloat16_t>(addrL0A[kdki_a_h0] * 1024 + 2 * 32 * 128 * 2);
        auto kd2_l0a_addr2 = L0a<bfloat16_t>(addrL0A[kdki_a_h0] * 1024 + 2 * 32 * 128 * 2 + 16 * 128 * 2);
        auto ki1_l0b_addr1 = L0b<bfloat16_t>(addrL0B[kdki_b_h0] * 1024);
        auto ki2_l0b_addr1 = L0b<bfloat16_t>(addrL0B[kdki_b_h0] * 1024 + 16 * 128 * 2);
        auto ki1_l0b_addr2 = L0b<bfloat16_t>(addrL0B[kdki_b_h0] * 1024 + 32 * 128 * 2);
        auto ki2_l0b_addr2 = L0b<bfloat16_t>(addrL0B[kdki_b_h0] * 1024 + 16 * 128 * 2 + 32 * 128 * 2);
        auto kdki1_l0c_addr1 = L0c<float>(addrL0C[kdki_c_h0] * 1024);
        auto kdki1_l0c_addr2 = L0c<float>(addrL0C[kdki_c_h0] * 1024 + 32 * 16 * 4);
        auto kdki2_l0c_addr1 = L0c<float>(addrL0C[kdki_c_h0] * 1024 + 64 * 16 * 4 + 16 * 16 * 4 * 1);
        auto kdki2_l0c_addr2 = L0c<float>(addrL0C[kdki_c_h0] * 1024 + 64 * 16 * 4 + 16 * 16 * 4 * 3);
        mmad<32, 128, 16>(kdki1_l0c_addr1, kd_l0a_addr1, ki1_l0b_addr1);
        mmad<32, 128, 16>(kdki1_l0c_addr2, kd_l0a_addr2, ki1_l0b_addr2);
        mmad<16, 128, 16>(kdki2_l0c_addr1, kd2_l0a_addr1, ki2_l0b_addr1);
        mmad<16, 128, 16>(kdki2_l0c_addr2, kd2_l0a_addr2, ki2_l0b_addr2);
    }
    __aicore__ inline void matmul_qdki_h0(int loop_id, uint32_t qdki_c_h0, uint32_t qdki_a_h0, uint32_t qdki_b_h0)
    {
        matmul_kdki_h0(loop_id, qdki_c_h0, qdki_a_h0, qdki_b_h0);
    }
    __aicore__ inline void matmul_kds_qds2_h0(int loop_id, uint32_t kds2_c_h0, uint32_t qds2_c_h0,
                                              uint32_t kds_qds2_a_h0, uint32_t kds_qds2_b_h0)
    {
        matmul_kds_qds1_h0(loop_id, kds2_c_h0, qds2_c_h0, kds_qds2_a_h0, kds_qds2_b_h0);
    }
    __aicore__ inline void matmul_y2_h0(int loop_id, uint32_t y2_c_h0, uint32_t y2_a_h0, uint32_t y2_b_h0)
    {
        matmul_y1_h0(loop_id, y2_c_h0, y2_a_h0, y2_b_h0);
    }
    __aicore__ inline void matmul_iter_out2_h0(int loop_id, uint32_t out2_c_h0, uint32_t s2_delta_c1_h0,
                                               uint32_t s2_delta_c2_h0, uint32_t s2_delta_c3_h0,
                                               uint32_t s2_delta_c4_h0, uint32_t iter_out2_a_h0,
                                               uint32_t iter_out2_b_h0, uint32_t qds2_c_h0)
    {
        matmul_iter_out1_h0(loop_id, out2_c_h0, s2_delta_c1_h0, s2_delta_c2_h0, s2_delta_c3_h0, s2_delta_c4_h0,
                            iter_out2_a_h0, iter_out2_b_h0, qds2_c_h0);
    }
    __aicore__ inline void matmul_kds_qds1_h0(int loop_id, uint32_t kds1_c_h0, uint32_t qds1_c_h0,
                                              uint32_t kds_qds1_a_h0, uint32_t kds_qds1_b_h0)
    {
        auto kd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds1_a_h0] * 1024);
        auto qd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds1_a_h0] * 1024 + 32 * 128 * 2);
        auto s_l0b_addr = L0b<bfloat16_t>(addrL0B[kds_qds1_b_h0] * 1024);
        auto kds_l0c_addr = L0c<float>(addrL0C[kds1_c_h0] * 1024);
        auto qds_l0c_addr = L0c<float>(addrL0C[qds1_c_h0] * 1024);
        mmad<32, 128, 128>(kds_l0c_addr, kd_l0a_addr, s_l0b_addr);
        mmad<32, 128, 128>(qds_l0c_addr, qd_l0a_addr, s_l0b_addr);
    }
    __aicore__ inline void matmul_mm1_h0(int loop_id, uint32_t mm1_c_h0, uint32_t mm1_a_h0, uint32_t mm1_b_h0)
    {
        auto inv_b_l0a_addr1 = L0a<bfloat16_t>(addrL0A[mm1_a_h0] * 1024);
        auto inv_b_l0a_addr2 = L0a<bfloat16_t>(addrL0A[mm1_a_h0] * 1024 + 16 * 16 * 2);
        auto inv_a_l0b_addr1 = L0b<bfloat16_t>(addrL0B[mm1_b_h0] * 1024);
        auto inv_a_l0b_addr2 = L0b<bfloat16_t>(addrL0B[mm1_b_h0] * 1024 + 16 * 16 * 2);
        auto mm_l0c_addr1 = L0c<float>(addrL0C[mm1_c_h0] * 1024);
        auto mm_l0c_addr2 = L0c<float>(addrL0C[mm1_c_h0] * 1024 + 16 * 16 * 4);
        mmad<16, 16, 16>(mm_l0c_addr1, inv_b_l0a_addr1, inv_a_l0b_addr1);
        mmad<16, 16, 16>(mm_l0c_addr2, inv_b_l0a_addr2, inv_a_l0b_addr2);
    }
    __aicore__ inline void matmul_mm2_h1(int loop_id, uint32_t mm2_c_h1, uint32_t mm2_a_h1, uint32_t mm2_b_h1)
    {
        matmul_mm1_h1(loop_id, mm2_c_h1, mm2_a_h1, mm2_b_h1);
    }
    __aicore__ inline void matmul_y1_h1(int loop_id, uint32_t y1_c_h1, uint32_t y1_a_h1, uint32_t y1_b_h1)
    {
        auto m_l0a_addr = L0a<bfloat16_t>(addrL0A[y1_a_h1] * 1024);
        auto v_kds_l0b_addr = L0b<bfloat16_t>(addrL0B[y1_b_h1] * 1024);
        auto y_l0c_addr = L0c<float>(addrL0C[y1_c_h1] * 1024);
        mmad<32, 32, 128>(y_l0c_addr, m_l0a_addr, v_kds_l0b_addr);
    }
    __aicore__ inline void matmul_iter_out1_h1(int loop_id, uint32_t out1_c_h1, uint32_t s1_delta_c1_h1,
                                               uint32_t s1_delta_c2_h1, uint32_t s1_delta_c3_h1,
                                               uint32_t s1_delta_c4_h1, uint32_t iter_out1_a_h1,
                                               uint32_t iter_out1_b_h1, uint32_t qds1_c_h1)
    {
        auto kr_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out1_a_h1] * 1024);
        auto mqk_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out1_a_h1] * 1024 + 32 * 128 * 2);
        auto y_l0b_addr1 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h1] * 1024);
        auto y_l0b_addr2 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h1] * 1024 + 32 * 32 * 2);
        auto y_l0b_addr3 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h1] * 1024 + 32 * 32 * 2 * 2);
        auto y_l0b_addr4 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h1] * 1024 + 32 * 32 * 2 * 3);
        auto s_delta_l0c_addr1 = L0c<float>(addrL0C[s1_delta_c1_h1] * 1024);
        auto s_delta_l0c_addr2 = L0c<float>(addrL0C[s1_delta_c2_h1] * 1024);
        auto s_delta_l0c_addr3 = L0c<float>(addrL0C[s1_delta_c3_h1] * 1024);
        auto s_delta_l0c_addr4 = L0c<float>(addrL0C[s1_delta_c4_h1] * 1024);
        auto out_l0c_addr1 = L0c<float>(addrL0C[out1_c_h1] * 1024);
        auto out_l0c_addr2 = L0c<float>(addrL0C[out1_c_h1] * 1024 + 32 * 32 * 4);
        auto out_l0c_addr3 = L0c<float>(addrL0C[out1_c_h1] * 1024 + 32 * 32 * 4 * 2);
        auto out_l0c_addr4 = L0c<float>(addrL0C[out1_c_h1] * 1024 + 32 * 32 * 4 * 3);
        mmad<128, 32, 32>(s_delta_l0c_addr1, kr_l0a_addr, y_l0b_addr1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c1_h1);
        mmad<128, 32, 32>(s_delta_l0c_addr2, kr_l0a_addr, y_l0b_addr2);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c2_h1);
        mmad<128, 32, 32>(s_delta_l0c_addr3, kr_l0a_addr, y_l0b_addr3);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c3_h1);
        mmad<128, 32, 32>(s_delta_l0c_addr4, kr_l0a_addr, y_l0b_addr4);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c4_h1);
        mmad_acc<32, 32, 32>(out_l0c_addr1, mqk_l0a_addr, y_l0b_addr1);
        mmad_acc<32, 32, 32>(out_l0c_addr2, mqk_l0a_addr, y_l0b_addr2);
        mmad_acc<32, 32, 32>(out_l0c_addr3, mqk_l0a_addr, y_l0b_addr3);
        mmad_acc<32, 32, 32>(out_l0c_addr4, mqk_l0a_addr, y_l0b_addr4);
    }
    __aicore__ inline void matmul_kdki_h1(int loop_id, uint32_t kdki_c_h1, uint32_t kdki_a_h1, uint32_t kdki_b_h1)
    {
        auto kd_l0a_addr1 = L0a<bfloat16_t>(addrL0A[kdki_a_h1] * 1024);
        auto kd_l0a_addr2 = L0a<bfloat16_t>(addrL0A[kdki_a_h1] * 1024 + 32 * 128 * 2);
        auto kd2_l0a_addr1 = L0a<bfloat16_t>(addrL0A[kdki_a_h1] * 1024 + 2 * 32 * 128 * 2);
        auto kd2_l0a_addr2 = L0a<bfloat16_t>(addrL0A[kdki_a_h1] * 1024 + 2 * 32 * 128 * 2 + 16 * 128 * 2);
        auto ki1_l0b_addr1 = L0b<bfloat16_t>(addrL0B[kdki_b_h1] * 1024);
        auto ki2_l0b_addr1 = L0b<bfloat16_t>(addrL0B[kdki_b_h1] * 1024 + 16 * 128 * 2);
        auto ki1_l0b_addr2 = L0b<bfloat16_t>(addrL0B[kdki_b_h1] * 1024 + 32 * 128 * 2);
        auto ki2_l0b_addr2 = L0b<bfloat16_t>(addrL0B[kdki_b_h1] * 1024 + 16 * 128 * 2 + 32 * 128 * 2);
        auto kdki1_l0c_addr1 = L0c<float>(addrL0C[kdki_c_h1] * 1024);
        auto kdki1_l0c_addr2 = L0c<float>(addrL0C[kdki_c_h1] * 1024 + 32 * 16 * 4);
        auto kdki2_l0c_addr1 = L0c<float>(addrL0C[kdki_c_h1] * 1024 + 64 * 16 * 4 + 16 * 16 * 4 * 1);
        auto kdki2_l0c_addr2 = L0c<float>(addrL0C[kdki_c_h1] * 1024 + 64 * 16 * 4 + 16 * 16 * 4 * 3);
        mmad<32, 128, 16>(kdki1_l0c_addr1, kd_l0a_addr1, ki1_l0b_addr1);
        mmad<32, 128, 16>(kdki1_l0c_addr2, kd_l0a_addr2, ki1_l0b_addr2);
        mmad<16, 128, 16>(kdki2_l0c_addr1, kd2_l0a_addr1, ki2_l0b_addr1);
        mmad<16, 128, 16>(kdki2_l0c_addr2, kd2_l0a_addr2, ki2_l0b_addr2);
    }
    __aicore__ inline void matmul_qdki_h1(int loop_id, uint32_t qdki_c_h1, uint32_t qdki_a_h1, uint32_t qdki_b_h1)
    {
        matmul_kdki_h1(loop_id, qdki_c_h1, qdki_a_h1, qdki_b_h1);
    }
    __aicore__ inline void matmul_kds_qds2_h1(int loop_id, uint32_t kds2_c_h1, uint32_t qds2_c_h1,
                                              uint32_t kds_qds2_a_h1, uint32_t kds_qds2_b_h1)
    {
        matmul_kds_qds1_h1(loop_id, kds2_c_h1, qds2_c_h1, kds_qds2_a_h1, kds_qds2_b_h1);
    }
    __aicore__ inline void matmul_y2_h1(int loop_id, uint32_t y2_c_h1, uint32_t y2_a_h1, uint32_t y2_b_h1)
    {
        matmul_y1_h1(loop_id, y2_c_h1, y2_a_h1, y2_b_h1);
    }
    __aicore__ inline void matmul_iter_out2_h1(int loop_id, uint32_t out2_c_h1, uint32_t s2_delta_c1_h1,
                                               uint32_t s2_delta_c2_h1, uint32_t s2_delta_c3_h1,
                                               uint32_t s2_delta_c4_h1, uint32_t iter_out2_a_h1,
                                               uint32_t iter_out2_b_h1, uint32_t qds2_c_h1)
    {
        matmul_iter_out1_h1(loop_id, out2_c_h1, s2_delta_c1_h1, s2_delta_c2_h1, s2_delta_c3_h1, s2_delta_c4_h1,
                            iter_out2_a_h1, iter_out2_b_h1, qds2_c_h1);
    }
    __aicore__ inline void matmul_kds_qds1_h1(int loop_id, uint32_t kds1_c_h1, uint32_t qds1_c_h1,
                                              uint32_t kds_qds1_a_h1, uint32_t kds_qds1_b_h1)
    {
        auto kd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds1_a_h1] * 1024);
        auto qd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds1_a_h1] * 1024 + 32 * 128 * 2);
        auto s_l0b_addr = L0b<bfloat16_t>(addrL0B[kds_qds1_b_h1] * 1024);
        auto kds_l0c_addr = L0c<float>(addrL0C[kds1_c_h1] * 1024);
        auto qds_l0c_addr = L0c<float>(addrL0C[qds1_c_h1] * 1024);
        mmad<32, 128, 128>(kds_l0c_addr, kd_l0a_addr, s_l0b_addr);
        mmad<32, 128, 128>(qds_l0c_addr, qd_l0a_addr, s_l0b_addr);
    }
    __aicore__ inline void matmul_mm1_h1(int loop_id, uint32_t mm1_c_h1, uint32_t mm1_a_h1, uint32_t mm1_b_h1)
    {
        auto inv_b_l0a_addr1 = L0a<bfloat16_t>(addrL0A[mm1_a_h1] * 1024);
        auto inv_b_l0a_addr2 = L0a<bfloat16_t>(addrL0A[mm1_a_h1] * 1024 + 16 * 16 * 2);
        auto inv_a_l0b_addr1 = L0b<bfloat16_t>(addrL0B[mm1_b_h1] * 1024);
        auto inv_a_l0b_addr2 = L0b<bfloat16_t>(addrL0B[mm1_b_h1] * 1024 + 16 * 16 * 2);
        auto mm_l0c_addr1 = L0c<float>(addrL0C[mm1_c_h1] * 1024);
        auto mm_l0c_addr2 = L0c<float>(addrL0C[mm1_c_h1] * 1024 + 16 * 16 * 4);
        mmad<16, 16, 16>(mm_l0c_addr1, inv_b_l0a_addr1, inv_a_l0b_addr1);
        mmad<16, 16, 16>(mm_l0c_addr2, inv_b_l0a_addr2, inv_a_l0b_addr2);
    }
    __aicore__ inline void l1_to_l0ab_y1_h0(int loop_id, uint32_t y1_a_h0, uint32_t y1_b_h0, uint32_t m_h0,
                                            uint32_t v_kds1_h0)
    {
        auto m1_addr = L1b<bfloat16_t>(addrL1[m_h0] * 1024);
        auto v_kds1_addr = L1b<bfloat16_t>(addrL1[v_kds1_h0] * 1024);
        auto m_l0a_addr = L0a<bfloat16_t>(addrL0A[y1_a_h0] * 1024);
        auto v_kds_l0b_addr = L0b<bfloat16_t>(addrL0B[y1_b_h0] * 1024);
        copy_l1_to_l0a<32, 32, 0>(m1_addr, m_l0a_addr);
        copy_l1_to_l0b_transpose<32, 128, 0>(v_kds1_addr, v_kds_l0b_addr);
    }
    __aicore__ inline void l1_to_l0ab_iter_out1_h0(int loop_id, uint32_t iter_out1_a_h0, uint32_t iter_out1_b_h0,
                                                   uint32_t kr_h0, uint32_t mqk_h0, uint32_t y1_h0)
    {
        auto kr1_addr = L1b<bfloat16_t>(addrL1[kr_h0] * 1024);
        auto mqk1_addr = L1b<bfloat16_t>(addrL1[mqk_h0] * 1024);
        auto y1_addr1 = L1b<bfloat16_t>(addrL1[y1_h0] * 1024);
        auto y1_addr2 = L1b<bfloat16_t>(addrL1[y1_h0] * 1024 + 32 * 32 * 2);
        auto y1_addr3 = L1b<bfloat16_t>(addrL1[y1_h0] * 1024 + 32 * 32 * 2 * 2);
        auto y1_addr4 = L1b<bfloat16_t>(addrL1[y1_h0] * 1024 + 32 * 32 * 2 * 3);
        auto kr_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out1_a_h0] * 1024);
        auto mqk_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out1_a_h0] * 1024 + 32 * 128 * 2);
        auto y_l0b_addr1 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h0] * 1024);
        auto y_l0b_addr2 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h0] * 1024 + 32 * 32 * 2);
        auto y_l0b_addr3 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h0] * 1024 + 32 * 32 * 2 * 2);
        auto y_l0b_addr4 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h0] * 1024 + 32 * 32 * 2 * 3);
        copy_l1_to_l0a_transpose<32, 128, 0>(kr1_addr, kr_l0a_addr);
        copy_l1_to_l0a<32, 32, 0>(mqk1_addr, mqk_l0a_addr);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr1, y_l0b_addr1);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr2, y_l0b_addr2);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr3, y_l0b_addr3);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr4, y_l0b_addr4);
    }
    __aicore__ inline void l1_to_l0ab_kdki_h0(int loop_id, uint32_t kdki_a_h0, uint32_t kdki_b_h0, uint32_t kd_h0,
                                              uint32_t kd2_h0, uint32_t ki_h0)
    {
        auto kd_addr1 = L1b<bfloat16_t>(addrL1[kd_h0] * 1024);
        auto kd_addr2 = L1b<bfloat16_t>(addrL1[kd_h0] * 1024 + 32 * 128 * 2);
        auto kd2_addr1 = L1b<bfloat16_t>(addrL1[kd2_h0] * 1024);
        auto kd2_addr2 = L1b<bfloat16_t>(addrL1[kd2_h0] * 1024 + 16 * 128 * 2);
        auto ki1_addr1 = L1b<bfloat16_t>(addrL1[ki_h0] * 1024);
        auto ki2_addr1 = L1b<bfloat16_t>(addrL1[ki_h0] * 1024 + 16 * 16 * 2);
        auto ki1_addr2 = L1b<bfloat16_t>(addrL1[ki_h0] * 1024 + 32 * 128 * 2);
        auto ki2_addr2 = L1b<bfloat16_t>(addrL1[ki_h0] * 1024 + 16 * 16 * 2 + 32 * 128 * 2);
        auto kd_l0a_addr1 = L0a<bfloat16_t>(addrL0A[kdki_a_h0] * 1024);
        auto kd_l0a_addr2 = L0a<bfloat16_t>(addrL0A[kdki_a_h0] * 1024 + 32 * 128 * 2);
        auto kd2_l0a_addr1 = L0a<bfloat16_t>(addrL0A[kdki_a_h0] * 1024 + 2 * 32 * 128 * 2);
        auto kd2_l0a_addr2 = L0a<bfloat16_t>(addrL0A[kdki_a_h0] * 1024 + 2 * 32 * 128 * 2 + 16 * 128 * 2);
        auto ki1_l0b_addr1 = L0b<bfloat16_t>(addrL0B[kdki_b_h0] * 1024);
        auto ki2_l0b_addr1 = L0b<bfloat16_t>(addrL0B[kdki_b_h0] * 1024 + 16 * 128 * 2);
        auto ki1_l0b_addr2 = L0b<bfloat16_t>(addrL0B[kdki_b_h0] * 1024 + 32 * 128 * 2);
        auto ki2_l0b_addr2 = L0b<bfloat16_t>(addrL0B[kdki_b_h0] * 1024 + 16 * 128 * 2 + 32 * 128 * 2);
        copy_l1_to_l0a<32, 128, 0>(kd_addr1, kd_l0a_addr1);
        copy_l1_to_l0a<32, 128, 0>(kd_addr2, kd_l0a_addr2);
        copy_l1_to_l0a<16, 128, 0>(kd2_addr1, kd2_l0a_addr1);
        copy_l1_to_l0a<16, 128, 0>(kd2_addr2, kd2_l0a_addr2);
        copy_l1_to_l0b<16, 128, 16>(ki1_addr1, ki1_l0b_addr1);
        copy_l1_to_l0b<16, 128, 16>(ki2_addr1, ki2_l0b_addr1);
        copy_l1_to_l0b<16, 128, 16>(ki1_addr2, ki1_l0b_addr2);
        copy_l1_to_l0b<16, 128, 16>(ki2_addr2, ki2_l0b_addr2);
    }
    __aicore__ inline void l1_to_l0ab_qdki_h0(int loop_id, uint32_t qdki_a_h0, uint32_t qdki_b_h0, uint32_t qd_h0,
                                              uint32_t qd2_h0, uint32_t ki_h0)
    {
        l1_to_l0ab_kdki_h0(loop_id, qdki_a_h0, qdki_b_h0, qd_h0, qd2_h0, ki_h0);
    }
    __aicore__ inline void l1_to_l0ab_kds_qds2_h0(int loop_id, uint32_t kds_qds2_a_h0, uint32_t kds_qds2_b_h0,
                                                  uint32_t kd_h0, uint32_t qd_h0, uint32_t s2_h0)
    {
        auto kd_addr2 = L1b<bfloat16_t>(addrL1[kd_h0] * 1024 + 32 * 128 * 2);
        auto qd_addr2 = L1b<bfloat16_t>(addrL1[qd_h0] * 1024 + 32 * 128 * 2);
        auto s_addr2 = L1b<bfloat16_t>(addrL1[s2_h0] * 1024);
        auto kd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds2_a_h0] * 1024);
        auto qd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds2_a_h0] * 1024 + 32 * 128 * 2);
        auto s_l0b_addr = L0b<bfloat16_t>(addrL0B[kds_qds2_b_h0] * 1024);
        copy_l1_to_l0a<32, 128, 0>(kd_addr2, kd_l0a_addr);
        copy_l1_to_l0a<32, 128, 0>(qd_addr2, qd_l0a_addr);
        copy_l1_to_l0b_transpose<128, 128, 0>(s_addr2, s_l0b_addr);
    }
    __aicore__ inline void l1_to_ub_gamma_h0(int loop_id, uint32_t gamma_ub_h0, uint32_t beta2_ub_h0,
                                             uint32_t gamma_h0, uint32_t beta_h0)
    {
        auto gamma_ub_addr = Ub<float>(addrUB[gamma_ub_h0] * 512);
        auto beta_ub_addr = Ub<float>(addrUB[beta2_ub_h0] * 512);
        auto gamma_addr = L1b<float>(addrL1[gamma_h0] * 1024);
        auto beta_addr = L1b<float>(addrL1[beta_h0] * 1024);
        copy_l1_to_ub<0, 256, 4>(gamma_ub_addr, gamma_addr);
        copy_l1_to_ub<0, 64, 4>(beta_ub_addr, beta_addr);
        copy_l1_to_ub<1, 256, 4>(gamma_ub_addr, gamma_addr);
        copy_l1_to_ub<1, 64, 4>(beta_ub_addr, beta_addr);
    }
    __aicore__ inline void l1_to_l0ab_y2_h0(int loop_id, uint32_t y2_a_h0, uint32_t y2_b_h0, uint32_t m_h0,
                                            uint32_t v_kds2_h0)
    {
        auto m2_addr = L1b<bfloat16_t>(addrL1[m_h0] * 1024 + 32 * 32 * 2);
        auto v_kds2_addr = L1b<bfloat16_t>(addrL1[v_kds2_h0] * 1024);
        auto m_l0a_addr = L0a<bfloat16_t>(addrL0A[y2_a_h0] * 1024);
        auto v_kds_l0b_addr = L0b<bfloat16_t>(addrL0B[y2_b_h0] * 1024);
        copy_l1_to_l0a<32, 32, 0>(m2_addr, m_l0a_addr);
        copy_l1_to_l0b_transpose<32, 128, 0>(v_kds2_addr, v_kds_l0b_addr);
    }
    __aicore__ inline void l1_to_l0ab_iter_out2_h0(int loop_id, uint32_t iter_out2_a_h0, uint32_t iter_out2_b_h0,
                                                   uint32_t kr_h0, uint32_t mqk_h0, uint32_t y2_h0)
    {
        auto kr2_addr = L1b<bfloat16_t>(addrL1[kr_h0] * 1024 + 32 * 128 * 2);
        auto mqk2_addr = L1b<bfloat16_t>(addrL1[mqk_h0] * 1024 + 32 * 32 * 2);
        auto y2_addr1 = L1b<bfloat16_t>(addrL1[y2_h0] * 1024);
        auto y2_addr2 = L1b<bfloat16_t>(addrL1[y2_h0] * 1024 + 32 * 32 * 2);
        auto y2_addr3 = L1b<bfloat16_t>(addrL1[y2_h0] * 1024 + 32 * 32 * 2 * 2);
        auto y2_addr4 = L1b<bfloat16_t>(addrL1[y2_h0] * 1024 + 32 * 32 * 2 * 3);
        auto kr_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out2_a_h0] * 1024);
        auto mqk_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out2_a_h0] * 1024 + 32 * 128 * 2);
        auto y_l0b_addr1 = L0b<bfloat16_t>(addrL0B[iter_out2_b_h0] * 1024);
        auto y_l0b_addr2 = L0b<bfloat16_t>(addrL0B[iter_out2_b_h0] * 1024 + 32 * 32 * 2);
        auto y_l0b_addr3 = L0b<bfloat16_t>(addrL0B[iter_out2_b_h0] * 1024 + 32 * 32 * 2 * 2);
        auto y_l0b_addr4 = L0b<bfloat16_t>(addrL0B[iter_out2_b_h0] * 1024 + 32 * 32 * 2 * 3);
        copy_l1_to_l0a_transpose<32, 128, 0>(kr2_addr, kr_l0a_addr);
        copy_l1_to_l0a<32, 32, 0>(mqk2_addr, mqk_l0a_addr);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr1, y_l0b_addr1);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr2, y_l0b_addr2);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr3, y_l0b_addr3);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr4, y_l0b_addr4);
    }
    __aicore__ inline void l1_to_l0ab_kds_qds1_h0(int loop_id, uint32_t kds_qds1_a_h0, uint32_t kds_qds1_b_h0,
                                                  uint32_t kd_h0, uint32_t qd_h0, uint32_t s1_h0)
    {
        auto kd_addr1 = L1b<bfloat16_t>(addrL1[kd_h0] * 1024);
        auto qd_addr1 = L1b<bfloat16_t>(addrL1[qd_h0] * 1024);
        auto s_addr1 = L1b<bfloat16_t>(addrL1[s1_h0] * 1024);
        auto kd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds1_a_h0] * 1024);
        auto qd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds1_a_h0] * 1024 + 32 * 128 * 2);
        auto s_l0b_addr = L0b<bfloat16_t>(addrL0B[kds_qds1_b_h0] * 1024);
        copy_l1_to_l0a<32, 128, 0>(kd_addr1, kd_l0a_addr);
        copy_l1_to_l0a<32, 128, 0>(qd_addr1, qd_l0a_addr);
        copy_l1_to_l0b_transpose<128, 128, 0>(s_addr1, s_l0b_addr);
    }
    __aicore__ inline void l1_to_l0ab_mm1_h0(int loop_id, uint32_t mm1_a_h0, uint32_t mm1_b_h0, uint32_t mm_h0)
    {
        auto inv_a_addr1 = L1b<bfloat16_t>(addrL1[mm_h0] * 1024);
        auto inv_a_addr2 = L1b<bfloat16_t>(addrL1[mm_h0] * 1024 + 32 * 32 * 2);
        auto inv_b_addr1 = L1b<bfloat16_t>(addrL1[mm_h0] * 1024 + 16 * 16 * 2);
        auto inv_b_addr2 = L1b<bfloat16_t>(addrL1[mm_h0] * 1024 + 16 * 16 * 2 + 32 * 32 * 2);
        auto inv_b_l0a_addr1 = L0a<bfloat16_t>(addrL0A[mm1_a_h0] * 1024);
        auto inv_b_l0a_addr2 = L0a<bfloat16_t>(addrL0A[mm1_a_h0] * 1024 + 16 * 16 * 2);
        auto inv_a_l0b_addr1 = L0b<bfloat16_t>(addrL0B[mm1_b_h0] * 1024);
        auto inv_a_l0b_addr2 = L0b<bfloat16_t>(addrL0B[mm1_b_h0] * 1024 + 16 * 16 * 2);
        copy_l1_to_l0a<16, 16, 0>(inv_b_addr1, inv_b_l0a_addr1);
        copy_l1_to_l0a<16, 16, 0>(inv_b_addr2, inv_b_l0a_addr2);
        copy_l1_to_l0b_transpose<16, 16, 0>(inv_a_addr1, inv_a_l0b_addr1);
        copy_l1_to_l0b_transpose<16, 16, 0>(inv_a_addr2, inv_a_l0b_addr2);
    }
    __aicore__ inline void l1_to_l0ab_mm2_h0(int loop_id, uint32_t mm2_a_h0, uint32_t mm2_b_h0, uint32_t mmt_h0,
                                             uint32_t mm_h0, uint32_t mm1_h0)
    {
        auto inv_c_addr1 = L1b<bfloat16_t>(addrL1[mm_h0] * 1024 + 16 * 16 * 2 * 3);
        auto inv_c_addr2 = L1b<bfloat16_t>(addrL1[mm_h0] * 1024 + 16 * 16 * 2 * 3 + 32 * 32 * 2);
        auto mm1_addr1 = L1b<bfloat16_t>(addrL1[mm1_h0] * 1024);
        auto mm1_addr2 = L1b<bfloat16_t>(addrL1[mm1_h0] * 1024 + 16 * 16 * 2);
        auto inv_c_l0a_addr1 = L0a<bfloat16_t>(addrL0A[mm2_a_h0] * 1024);
        auto inv_c_l0a_addr2 = L0a<bfloat16_t>(addrL0A[mm2_a_h0] * 1024 + 16 * 16 * 2);
        auto mm1_l0b_addr1 = L0b<bfloat16_t>(addrL0B[mm2_b_h0] * 1024);
        auto mm1_l0b_addr2 = L0b<bfloat16_t>(addrL0B[mm2_b_h0] * 1024 + 16 * 16 * 2);
        copy_l1_to_l0a<16, 16, 0>(inv_c_addr1, inv_c_l0a_addr1);
        copy_l1_to_l0a<16, 16, 0>(inv_c_addr2, inv_c_l0a_addr2);
        copy_l1_to_l0b_transpose<16, 16, 0>(mm1_addr1, mm1_l0b_addr1);
        copy_l1_to_l0b_transpose<16, 16, 0>(mm1_addr2, mm1_l0b_addr2);
    }
    __aicore__ inline void l1_to_l0ab_y1_h1(int loop_id, uint32_t y1_a_h1, uint32_t y1_b_h1, uint32_t m_h1,
                                            uint32_t v_kds1_h1)
    {
        auto m1_addr = L1b<bfloat16_t>(addrL1[m_h1] * 1024);
        auto v_kds1_addr = L1b<bfloat16_t>(addrL1[v_kds1_h1] * 1024);
        auto m_l0a_addr = L0a<bfloat16_t>(addrL0A[y1_a_h1] * 1024);
        auto v_kds_l0b_addr = L0b<bfloat16_t>(addrL0B[y1_b_h1] * 1024);
        copy_l1_to_l0a<32, 32, 0>(m1_addr, m_l0a_addr);
        copy_l1_to_l0b_transpose<32, 128, 0>(v_kds1_addr, v_kds_l0b_addr);
    }
    __aicore__ inline void l1_to_l0ab_iter_out1_h1(int loop_id, uint32_t iter_out1_a_h1, uint32_t iter_out1_b_h1,
                                                   uint32_t kr_h1, uint32_t mqk_h1, uint32_t y1_h1)
    {
        auto kr1_addr = L1b<bfloat16_t>(addrL1[kr_h1] * 1024);
        auto mqk1_addr = L1b<bfloat16_t>(addrL1[mqk_h1] * 1024);
        auto y1_addr1 = L1b<bfloat16_t>(addrL1[y1_h1] * 1024);
        auto y1_addr2 = L1b<bfloat16_t>(addrL1[y1_h1] * 1024 + 32 * 32 * 2);
        auto y1_addr3 = L1b<bfloat16_t>(addrL1[y1_h1] * 1024 + 32 * 32 * 2 * 2);
        auto y1_addr4 = L1b<bfloat16_t>(addrL1[y1_h1] * 1024 + 32 * 32 * 2 * 3);
        auto kr_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out1_a_h1] * 1024);
        auto mqk_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out1_a_h1] * 1024 + 32 * 128 * 2);
        auto y_l0b_addr1 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h1] * 1024);
        auto y_l0b_addr2 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h1] * 1024 + 32 * 32 * 2);
        auto y_l0b_addr3 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h1] * 1024 + 32 * 32 * 2 * 2);
        auto y_l0b_addr4 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h1] * 1024 + 32 * 32 * 2 * 3);
        copy_l1_to_l0a_transpose<32, 128, 0>(kr1_addr, kr_l0a_addr);
        copy_l1_to_l0a<32, 32, 0>(mqk1_addr, mqk_l0a_addr);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr1, y_l0b_addr1);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr2, y_l0b_addr2);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr3, y_l0b_addr3);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr4, y_l0b_addr4);
    }
    __aicore__ inline void l1_to_l0ab_kdki_h1(int loop_id, uint32_t kdki_a_h1, uint32_t kdki_b_h1, uint32_t kd_h1,
                                              uint32_t kd2_h1, uint32_t ki_h1)
    {
        auto kd_addr1 = L1b<bfloat16_t>(addrL1[kd_h1] * 1024);
        auto kd_addr2 = L1b<bfloat16_t>(addrL1[kd_h1] * 1024 + 32 * 128 * 2);
        auto kd2_addr1 = L1b<bfloat16_t>(addrL1[kd2_h1] * 1024);
        auto kd2_addr2 = L1b<bfloat16_t>(addrL1[kd2_h1] * 1024 + 16 * 128 * 2);
        auto ki1_addr1 = L1b<bfloat16_t>(addrL1[ki_h1] * 1024);
        auto ki2_addr1 = L1b<bfloat16_t>(addrL1[ki_h1] * 1024 + 16 * 16 * 2);
        auto ki1_addr2 = L1b<bfloat16_t>(addrL1[ki_h1] * 1024 + 32 * 128 * 2);
        auto ki2_addr2 = L1b<bfloat16_t>(addrL1[ki_h1] * 1024 + 16 * 16 * 2 + 32 * 128 * 2);
        auto kd_l0a_addr1 = L0a<bfloat16_t>(addrL0A[kdki_a_h1] * 1024);
        auto kd_l0a_addr2 = L0a<bfloat16_t>(addrL0A[kdki_a_h1] * 1024 + 32 * 128 * 2);
        auto kd2_l0a_addr1 = L0a<bfloat16_t>(addrL0A[kdki_a_h1] * 1024 + 2 * 32 * 128 * 2);
        auto kd2_l0a_addr2 = L0a<bfloat16_t>(addrL0A[kdki_a_h1] * 1024 + 2 * 32 * 128 * 2 + 16 * 128 * 2);
        auto ki1_l0b_addr1 = L0b<bfloat16_t>(addrL0B[kdki_b_h1] * 1024);
        auto ki2_l0b_addr1 = L0b<bfloat16_t>(addrL0B[kdki_b_h1] * 1024 + 16 * 128 * 2);
        auto ki1_l0b_addr2 = L0b<bfloat16_t>(addrL0B[kdki_b_h1] * 1024 + 32 * 128 * 2);
        auto ki2_l0b_addr2 = L0b<bfloat16_t>(addrL0B[kdki_b_h1] * 1024 + 16 * 128 * 2 + 32 * 128 * 2);
        copy_l1_to_l0a<32, 128, 0>(kd_addr1, kd_l0a_addr1);
        copy_l1_to_l0a<32, 128, 0>(kd_addr2, kd_l0a_addr2);
        copy_l1_to_l0a<16, 128, 0>(kd2_addr1, kd2_l0a_addr1);
        copy_l1_to_l0a<16, 128, 0>(kd2_addr2, kd2_l0a_addr2);
        copy_l1_to_l0b<16, 128, 16>(ki1_addr1, ki1_l0b_addr1);
        copy_l1_to_l0b<16, 128, 16>(ki2_addr1, ki2_l0b_addr1);
        copy_l1_to_l0b<16, 128, 16>(ki1_addr2, ki1_l0b_addr2);
        copy_l1_to_l0b<16, 128, 16>(ki2_addr2, ki2_l0b_addr2);
    }
    __aicore__ inline void l1_to_l0ab_qdki_h1(int loop_id, uint32_t qdki_a_h1, uint32_t qdki_b_h1, uint32_t qd_h1,
                                              uint32_t qd2_h1, uint32_t ki_h1)
    {
        l1_to_l0ab_kdki_h1(loop_id, qdki_a_h1, qdki_b_h1, qd_h1, qd2_h1, ki_h1);
    }
    __aicore__ inline void l1_to_l0ab_kds_qds2_h1(int loop_id, uint32_t kds_qds2_a_h1, uint32_t kds_qds2_b_h1,
                                                  uint32_t kd_h1, uint32_t qd_h1, uint32_t s2_h1)
    {
        auto kd_addr2 = L1b<bfloat16_t>(addrL1[kd_h1] * 1024 + 32 * 128 * 2);
        auto qd_addr2 = L1b<bfloat16_t>(addrL1[qd_h1] * 1024 + 32 * 128 * 2);
        auto s_addr2 = L1b<bfloat16_t>(addrL1[s2_h1] * 1024);
        auto kd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds2_a_h1] * 1024);
        auto qd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds2_a_h1] * 1024 + 32 * 128 * 2);
        auto s_l0b_addr = L0b<bfloat16_t>(addrL0B[kds_qds2_b_h1] * 1024);
        copy_l1_to_l0a<32, 128, 0>(kd_addr2, kd_l0a_addr);
        copy_l1_to_l0a<32, 128, 0>(qd_addr2, qd_l0a_addr);
        copy_l1_to_l0b_transpose<128, 128, 0>(s_addr2, s_l0b_addr);
    }
    __aicore__ inline void l1_to_ub_gamma_h1(int loop_id, uint32_t gamma_ub_h1, uint32_t beta2_ub_h1,
                                             uint32_t gamma_h1, uint32_t beta_h1)
    {
        auto gamma_ub_addr = Ub<float>(addrUB[gamma_ub_h1] * 512);
        auto beta_ub_addr = Ub<float>(addrUB[beta2_ub_h1] * 512);
        auto gamma_addr = L1b<float>(addrL1[gamma_h1] * 1024);
        auto beta_addr = L1b<float>(addrL1[beta_h1] * 1024);
        copy_l1_to_ub<0, 256, 4>(gamma_ub_addr, gamma_addr);
        copy_l1_to_ub<0, 64, 4>(beta_ub_addr, beta_addr);
        copy_l1_to_ub<1, 256, 4>(gamma_ub_addr, gamma_addr);
        copy_l1_to_ub<1, 64, 4>(beta_ub_addr, beta_addr);
    }
    __aicore__ inline void l1_to_l0ab_y2_h1(int loop_id, uint32_t y2_a_h1, uint32_t y2_b_h1, uint32_t m_h1,
                                            uint32_t v_kds2_h1)
    {
        auto m2_addr = L1b<bfloat16_t>(addrL1[m_h1] * 1024 + 32 * 32 * 2);
        auto v_kds2_addr = L1b<bfloat16_t>(addrL1[v_kds2_h1] * 1024);
        auto m_l0a_addr = L0a<bfloat16_t>(addrL0A[y2_a_h1] * 1024);
        auto v_kds_l0b_addr = L0b<bfloat16_t>(addrL0B[y2_b_h1] * 1024);
        copy_l1_to_l0a<32, 32, 0>(m2_addr, m_l0a_addr);
        copy_l1_to_l0b_transpose<32, 128, 0>(v_kds2_addr, v_kds_l0b_addr);
    }
    __aicore__ inline void l1_to_l0ab_iter_out2_h1(int loop_id, uint32_t iter_out2_a_h1, uint32_t iter_out2_b_h1,
                                                   uint32_t kr_h1, uint32_t mqk_h1, uint32_t y2_h1)
    {
        auto kr2_addr = L1b<bfloat16_t>(addrL1[kr_h1] * 1024 + 32 * 128 * 2);
        auto mqk2_addr = L1b<bfloat16_t>(addrL1[mqk_h1] * 1024 + 32 * 32 * 2);
        auto y2_addr1 = L1b<bfloat16_t>(addrL1[y2_h1] * 1024);
        auto y2_addr2 = L1b<bfloat16_t>(addrL1[y2_h1] * 1024 + 32 * 32 * 2);
        auto y2_addr3 = L1b<bfloat16_t>(addrL1[y2_h1] * 1024 + 32 * 32 * 2 * 2);
        auto y2_addr4 = L1b<bfloat16_t>(addrL1[y2_h1] * 1024 + 32 * 32 * 2 * 3);
        auto kr_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out2_a_h1] * 1024);
        auto mqk_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out2_a_h1] * 1024 + 32 * 128 * 2);
        auto y_l0b_addr1 = L0b<bfloat16_t>(addrL0B[iter_out2_b_h1] * 1024);
        auto y_l0b_addr2 = L0b<bfloat16_t>(addrL0B[iter_out2_b_h1] * 1024 + 32 * 32 * 2);
        auto y_l0b_addr3 = L0b<bfloat16_t>(addrL0B[iter_out2_b_h1] * 1024 + 32 * 32 * 2 * 2);
        auto y_l0b_addr4 = L0b<bfloat16_t>(addrL0B[iter_out2_b_h1] * 1024 + 32 * 32 * 2 * 3);
        copy_l1_to_l0a_transpose<32, 128, 0>(kr2_addr, kr_l0a_addr);
        copy_l1_to_l0a<32, 32, 0>(mqk2_addr, mqk_l0a_addr);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr1, y_l0b_addr1);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr2, y_l0b_addr2);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr3, y_l0b_addr3);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr4, y_l0b_addr4);
    }
    __aicore__ inline void l1_to_l0ab_kds_qds1_h1(int loop_id, uint32_t kds_qds1_a_h1, uint32_t kds_qds1_b_h1,
                                                  uint32_t kd_h1, uint32_t qd_h1, uint32_t s1_h1)
    {
        auto kd_addr1 = L1b<bfloat16_t>(addrL1[kd_h1] * 1024);
        auto qd_addr1 = L1b<bfloat16_t>(addrL1[qd_h1] * 1024);
        auto s_addr1 = L1b<bfloat16_t>(addrL1[s1_h1] * 1024);
        auto kd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds1_a_h1] * 1024);
        auto qd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds1_a_h1] * 1024 + 32 * 128 * 2);
        auto s_l0b_addr = L0b<bfloat16_t>(addrL0B[kds_qds1_b_h1] * 1024);
        copy_l1_to_l0a<32, 128, 0>(kd_addr1, kd_l0a_addr);
        copy_l1_to_l0a<32, 128, 0>(qd_addr1, qd_l0a_addr);
        copy_l1_to_l0b_transpose<128, 128, 0>(s_addr1, s_l0b_addr);
    }
    __aicore__ inline void l1_to_l0ab_mm1_h1(int loop_id, uint32_t mm1_a_h1, uint32_t mm1_b_h1, uint32_t mm_h1)
    {
        auto inv_a_addr1 = L1b<bfloat16_t>(addrL1[mm_h1] * 1024);
        auto inv_a_addr2 = L1b<bfloat16_t>(addrL1[mm_h1] * 1024 + 32 * 32 * 2);
        auto inv_b_addr1 = L1b<bfloat16_t>(addrL1[mm_h1] * 1024 + 16 * 16 * 2);
        auto inv_b_addr2 = L1b<bfloat16_t>(addrL1[mm_h1] * 1024 + 16 * 16 * 2 + 32 * 32 * 2);
        auto inv_b_l0a_addr1 = L0a<bfloat16_t>(addrL0A[mm1_a_h1] * 1024);
        auto inv_b_l0a_addr2 = L0a<bfloat16_t>(addrL0A[mm1_a_h1] * 1024 + 16 * 16 * 2);
        auto inv_a_l0b_addr1 = L0b<bfloat16_t>(addrL0B[mm1_b_h1] * 1024);
        auto inv_a_l0b_addr2 = L0b<bfloat16_t>(addrL0B[mm1_b_h1] * 1024 + 16 * 16 * 2);
        copy_l1_to_l0a<16, 16, 0>(inv_b_addr1, inv_b_l0a_addr1);
        copy_l1_to_l0a<16, 16, 0>(inv_b_addr2, inv_b_l0a_addr2);
        copy_l1_to_l0b_transpose<16, 16, 0>(inv_a_addr1, inv_a_l0b_addr1);
        copy_l1_to_l0b_transpose<16, 16, 0>(inv_a_addr2, inv_a_l0b_addr2);
    }
    __aicore__ inline void l1_to_l0ab_mm2_h1(int loop_id, uint32_t mm2_a_h1, uint32_t mm2_b_h1, uint32_t mmt_h1,
                                             uint32_t mm_h1, uint32_t mm1_h1)
    {
        auto inv_c_addr1 = L1b<bfloat16_t>(addrL1[mm_h1] * 1024 + 16 * 16 * 2 * 3);
        auto inv_c_addr2 = L1b<bfloat16_t>(addrL1[mm_h1] * 1024 + 16 * 16 * 2 * 3 + 32 * 32 * 2);
        auto mm1_addr1 = L1b<bfloat16_t>(addrL1[mm1_h1] * 1024);
        auto mm1_addr2 = L1b<bfloat16_t>(addrL1[mm1_h1] * 1024 + 16 * 16 * 2);
        auto inv_c_l0a_addr1 = L0a<bfloat16_t>(addrL0A[mm2_a_h1] * 1024);
        auto inv_c_l0a_addr2 = L0a<bfloat16_t>(addrL0A[mm2_a_h1] * 1024 + 16 * 16 * 2);
        auto mm1_l0b_addr1 = L0b<bfloat16_t>(addrL0B[mm2_b_h1] * 1024);
        auto mm1_l0b_addr2 = L0b<bfloat16_t>(addrL0B[mm2_b_h1] * 1024 + 16 * 16 * 2);
        copy_l1_to_l0a<16, 16, 0>(inv_c_addr1, inv_c_l0a_addr1);
        copy_l1_to_l0a<16, 16, 0>(inv_c_addr2, inv_c_l0a_addr2);
        copy_l1_to_l0b_transpose<16, 16, 0>(mm1_addr1, mm1_l0b_addr1);
        copy_l1_to_l0b_transpose<16, 16, 0>(mm1_addr2, mm1_l0b_addr2);
    }
    __aicore__ inline void l0c_to_l1_mm2_h0(int loop_id, uint32_t m_h0, uint32_t mm2_c_h0, uint32_t mmt_h0)
    {
        auto mm2_l0c_addr1 = L0c<float>(addrL0C[mm2_c_h0] * 1024);
        auto mm2_l0c_addr2 = L0c<float>(addrL0C[mm2_c_h0] * 1024 + 16 * 16 * 4);
        auto m_addr1 = L1b<bfloat16_t>(addrL1[m_h0] * 1024 + 16 * 16 * 2);
        auto m_addr2 = L1b<bfloat16_t>(addrL1[m_h0] * 1024 + 16 * 16 * 2 + 32 * 32 * 2);
        copy_l0c_to_l1_bf16<16, 16>(m_addr1, mm2_l0c_addr1);
        copy_l0c_to_l1_bf16<16, 16>(m_addr2, mm2_l0c_addr2);
    }
    __aicore__ inline void l0c_to_l1_y1_h0(int loop_id, uint32_t y1_h0, uint32_t y1_c_h0)
    {
        auto y1_l0c_addr = L0c<float>(addrL0C[y1_c_h0] * 1024);
        auto y1_l1_addr = L1b<bfloat16_t>(addrL1[y1_h0] * 1024);
        copy_l0c_to_l1_bf16<32, 128>(y1_l1_addr, y1_l0c_addr);
    }
    __aicore__ inline void l0c_to_ub_1_iter1_h0(int loop_id, uint32_t s1_delta_ub1_h0, uint32_t s1_delta_c1_h0)
    {
        auto s_delta_l0c_addr1 = L0c<float>(addrL0C[s1_delta_c1_h0] * 1024);
        auto s_delta_ub_addr1 = Ub<float>(addrUB[s1_delta_ub1_h0] * 512);
        copy_l0c_to_ub_f32<false, 128, 32>(s_delta_ub_addr1, s_delta_l0c_addr1);
    }
    __aicore__ inline void l0c_to_ub_2_iter1_h0(int loop_id, uint32_t s1_delta_ub2_h0, uint32_t s1_delta_c2_h0)
    {
        l0c_to_ub_1_iter1_h0(loop_id, s1_delta_ub2_h0, s1_delta_c2_h0);
    }
    __aicore__ inline void l0c_to_ub_4_iter1_h0(int loop_id, uint32_t s1_delta_ub4_h0, uint32_t s1_delta_c4_h0)
    {
        l0c_to_ub_1_iter1_h0(loop_id, s1_delta_ub4_h0, s1_delta_c4_h0);
    }
    __aicore__ inline void l0c_to_ub_3_iter1_h0(int loop_id, uint32_t s1_delta_ub3_h0, uint32_t s1_delta_c3_h0)
    {
        l0c_to_ub_1_iter1_h0(loop_id, s1_delta_ub3_h0, s1_delta_c3_h0);
    }
    __aicore__ inline void l0c_to_ub_out1_h0(int loop_id, uint32_t out1_ub_h0, uint32_t out1_c_h0)
    {
        l0c_to_ub_kds1_h0(loop_id, out1_ub_h0, out1_c_h0);
    }
    __aicore__ inline void l0c_to_ub_qdki_h0(int loop_id, uint32_t qdki_ub_h0, uint32_t qdki_c_h0)
    {
        l0c_to_ub_kdki_h0(loop_id, qdki_ub_h0, qdki_c_h0);
    }
    __aicore__ inline void l0c_to_ub_kdki_h0(int loop_id, uint32_t kdki_ub_h0, uint32_t kdki_c_h0)
    {
        auto kdki_l0c_addr = L0c<float>(addrL0C[kdki_c_h0] * 1024);
        auto kdki_ub_addr = Ub<float>(addrUB[kdki_ub_h0] * 512);
        copy_l0c_to_ub_f32<false, 64, 32>(kdki_ub_addr, kdki_l0c_addr);
    }
    __aicore__ inline void l0c_to_ub_kds_qds2_h0(int loop_id, uint32_t kds2_ub_h0, uint32_t kds2_c_h0)
    {
        l0c_to_ub_kds1_h0(loop_id, kds2_ub_h0, kds2_c_h0);
    }
    __aicore__ inline void l0c_to_l1_y2_h0(int loop_id, uint32_t y2_h0, uint32_t y2_c_h0)
    {
        l0c_to_l1_y1_h0(loop_id, y2_h0, y2_c_h0);
    }
    __aicore__ inline void l0c_to_ub_2_iter2_h0(int loop_id, uint32_t s2_delta_ub2_h0, uint32_t s2_delta_c2_h0)
    {
        l0c_to_ub_2_iter1_h0(loop_id, s2_delta_ub2_h0, s2_delta_c2_h0);
    }
    __aicore__ inline void l0c_to_ub_1_iter2_h0(int loop_id, uint32_t s2_delta_ub1_h0, uint32_t s2_delta_c1_h0)
    {
        l0c_to_ub_1_iter1_h0(loop_id, s2_delta_ub1_h0, s2_delta_c1_h0);
    }
    __aicore__ inline void l0c_to_ub_4_iter2_h0(int loop_id, uint32_t s2_delta_ub4_h0, uint32_t s2_delta_c4_h0)
    {
        l0c_to_ub_4_iter1_h0(loop_id, s2_delta_ub4_h0, s2_delta_c4_h0);
    }
    __aicore__ inline void l0c_to_ub_3_iter2_h0(int loop_id, uint32_t s2_delta_ub3_h0, uint32_t s2_delta_c3_h0)
    {
        l0c_to_ub_3_iter1_h0(loop_id, s2_delta_ub3_h0, s2_delta_c3_h0);
    }
    __aicore__ inline void l0c_to_ub_out2_h0(int loop_id, uint32_t out2_ub_h0, uint32_t out2_c_h0)
    {
        l0c_to_ub_out1_h0(loop_id, out2_ub_h0, out2_c_h0);
    }
    __aicore__ inline void l0c_to_ub_kds1_h0(int loop_id, uint32_t kds1_ub_h0, uint32_t kds1_c_h0)
    {
        auto kds_l0c_addr1 = L0c<float>(addrL0C[kds1_c_h0] * 1024);
        auto kds_l0c_addr2 = L0c<float>(addrL0C[kds1_c_h0] * 1024 + 16 * 16 * 4);
        auto kds_ub_addr = Ub<bfloat16_t>(addrUB[kds1_ub_h0] * 512);
        copy_l0c_to_ub_bf16<true, 0, 32, 128>(kds_ub_addr, kds_l0c_addr1);
        copy_l0c_to_ub_bf16<true, 1, 32, 128>(kds_ub_addr, kds_l0c_addr2);
    }
    __aicore__ inline void l0c_to_l1_mm1_h0(int loop_id, uint32_t mm1_h0, uint32_t mm1_c_h0)
    {
        auto mm1_l0c_addr1 = L0c<float>(addrL0C[mm1_c_h0] * 1024);
        auto mm1_l0c_addr2 = L0c<float>(addrL0C[mm1_c_h0] * 1024 + 16 * 16 * 4);
        auto mm1_addr1 = L1b<bfloat16_t>(addrL1[mm1_h0] * 1024);
        auto mm1_addr2 = L1b<bfloat16_t>(addrL1[mm1_h0] * 1024 + 16 * 16 * 2);
        copy_l0c_to_l1_bf16<16, 16>(mm1_addr1, mm1_l0c_addr1);
        copy_l0c_to_l1_bf16<16, 16>(mm1_addr2, mm1_l0c_addr2);
    }
    __aicore__ inline void l0c_to_l1_mm2_h1(int loop_id, uint32_t m_h1, uint32_t mm2_c_h1, uint32_t mmt_h1)
    {
        auto mm2_l0c_addr1 = L0c<float>(addrL0C[mm2_c_h1] * 1024);
        auto mm2_l0c_addr2 = L0c<float>(addrL0C[mm2_c_h1] * 1024 + 16 * 16 * 4);
        auto m_addr1 = L1b<bfloat16_t>(addrL1[m_h1] * 1024 + 16 * 16 * 2);
        auto m_addr2 = L1b<bfloat16_t>(addrL1[m_h1] * 1024 + 16 * 16 * 2 + 32 * 32 * 2);
        copy_l0c_to_l1_bf16<16, 16>(m_addr1, mm2_l0c_addr1);
        copy_l0c_to_l1_bf16<16, 16>(m_addr2, mm2_l0c_addr2);
    }
    __aicore__ inline void l0c_to_l1_y1_h1(int loop_id, uint32_t y1_h1, uint32_t y1_c_h1)
    {
        auto y1_l0c_addr = L0c<float>(addrL0C[y1_c_h1] * 1024);
        auto y1_l1_addr = L1b<bfloat16_t>(addrL1[y1_h1] * 1024);
        copy_l0c_to_l1_bf16<32, 128>(y1_l1_addr, y1_l0c_addr);
    }
    __aicore__ inline void l0c_to_ub_1_iter1_h1(int loop_id, uint32_t s1_delta_ub1_h1, uint32_t s1_delta_c1_h1)
    {
        auto s_delta_l0c_addr1 = L0c<float>(addrL0C[s1_delta_c1_h1] * 1024);
        auto s_delta_ub_addr1 = Ub<float>(addrUB[s1_delta_ub1_h1] * 512);
        copy_l0c_to_ub_f32<false, 128, 32>(s_delta_ub_addr1, s_delta_l0c_addr1);
    }
    __aicore__ inline void l0c_to_ub_2_iter1_h1(int loop_id, uint32_t s1_delta_ub2_h1, uint32_t s1_delta_c2_h1)
    {
        l0c_to_ub_1_iter1_h1(loop_id, s1_delta_ub2_h1, s1_delta_c2_h1);
    }
    __aicore__ inline void l0c_to_ub_4_iter1_h1(int loop_id, uint32_t s1_delta_ub4_h1, uint32_t s1_delta_c4_h1)
    {
        l0c_to_ub_1_iter1_h1(loop_id, s1_delta_ub4_h1, s1_delta_c4_h1);
    }
    __aicore__ inline void l0c_to_ub_3_iter1_h1(int loop_id, uint32_t s1_delta_ub3_h1, uint32_t s1_delta_c3_h1)
    {
        l0c_to_ub_1_iter1_h1(loop_id, s1_delta_ub3_h1, s1_delta_c3_h1);
    }
    __aicore__ inline void l0c_to_ub_out1_h1(int loop_id, uint32_t out1_ub_h1, uint32_t out1_c_h1)
    {
        l0c_to_ub_kds1_h1(loop_id, out1_ub_h1, out1_c_h1);
    }
    __aicore__ inline void l0c_to_ub_qdki_h1(int loop_id, uint32_t qdki_ub_h1, uint32_t qdki_c_h1)
    {
        l0c_to_ub_kdki_h1(loop_id, qdki_ub_h1, qdki_c_h1);
    }
    __aicore__ inline void l0c_to_ub_kdki_h1(int loop_id, uint32_t kdki_ub_h1, uint32_t kdki_c_h1)
    {
        auto kdki_l0c_addr = L0c<float>(addrL0C[kdki_c_h1] * 1024);
        auto kdki_ub_addr = Ub<float>(addrUB[kdki_ub_h1] * 512);
        copy_l0c_to_ub_f32<false, 64, 32>(kdki_ub_addr, kdki_l0c_addr);
    }
    __aicore__ inline void l0c_to_ub_kds_qds2_h1(int loop_id, uint32_t kds2_ub_h1, uint32_t kds2_c_h1)
    {
        l0c_to_ub_kds1_h1(loop_id, kds2_ub_h1, kds2_c_h1);
    }
    __aicore__ inline void l0c_to_l1_y2_h1(int loop_id, uint32_t y2_h1, uint32_t y2_c_h1)
    {
        l0c_to_l1_y1_h1(loop_id, y2_h1, y2_c_h1);
    }
    __aicore__ inline void l0c_to_ub_2_iter2_h1(int loop_id, uint32_t s2_delta_ub2_h1, uint32_t s2_delta_c2_h1)
    {
        l0c_to_ub_2_iter1_h1(loop_id, s2_delta_ub2_h1, s2_delta_c2_h1);
    }
    __aicore__ inline void l0c_to_ub_1_iter2_h1(int loop_id, uint32_t s2_delta_ub1_h1, uint32_t s2_delta_c1_h1)
    {
        l0c_to_ub_1_iter1_h1(loop_id, s2_delta_ub1_h1, s2_delta_c1_h1);
    }
    __aicore__ inline void l0c_to_ub_4_iter2_h1(int loop_id, uint32_t s2_delta_ub4_h1, uint32_t s2_delta_c4_h1)
    {
        l0c_to_ub_4_iter1_h1(loop_id, s2_delta_ub4_h1, s2_delta_c4_h1);
    }
    __aicore__ inline void l0c_to_ub_3_iter2_h1(int loop_id, uint32_t s2_delta_ub3_h1, uint32_t s2_delta_c3_h1)
    {
        l0c_to_ub_3_iter1_h1(loop_id, s2_delta_ub3_h1, s2_delta_c3_h1);
    }
    __aicore__ inline void l0c_to_ub_out2_h1(int loop_id, uint32_t out2_ub_h1, uint32_t out2_c_h1)
    {
        l0c_to_ub_out1_h1(loop_id, out2_ub_h1, out2_c_h1);
    }
    __aicore__ inline void l0c_to_ub_kds1_h1(int loop_id, uint32_t kds1_ub_h1, uint32_t kds1_c_h1)
    {
        auto kds_l0c_addr1 = L0c<float>(addrL0C[kds1_c_h1] * 1024);
        auto kds_l0c_addr2 = L0c<float>(addrL0C[kds1_c_h1] * 1024 + 16 * 16 * 4);
        auto kds_ub_addr = Ub<bfloat16_t>(addrUB[kds1_ub_h1] * 512);
        copy_l0c_to_ub_bf16<true, 0, 32, 128>(kds_ub_addr, kds_l0c_addr1);
        copy_l0c_to_ub_bf16<true, 1, 32, 128>(kds_ub_addr, kds_l0c_addr2);
    }
    __aicore__ inline void l0c_to_l1_mm1_h1(int loop_id, uint32_t mm1_h1, uint32_t mm1_c_h1)
    {
        auto mm1_l0c_addr1 = L0c<float>(addrL0C[mm1_c_h1] * 1024);
        auto mm1_l0c_addr2 = L0c<float>(addrL0C[mm1_c_h1] * 1024 + 16 * 16 * 4);
        auto mm1_addr1 = L1b<bfloat16_t>(addrL1[mm1_h1] * 1024);
        auto mm1_addr2 = L1b<bfloat16_t>(addrL1[mm1_h1] * 1024 + 16 * 16 * 2);
        copy_l0c_to_l1_bf16<16, 16>(mm1_addr1, mm1_l0c_addr1);
        copy_l0c_to_l1_bf16<16, 16>(mm1_addr2, mm1_l0c_addr2);
    }
    __aicore__ inline void matmul_mm2_h2(int loop_id, uint32_t mm2_c_h2, uint32_t mm2_a_h2, uint32_t mm2_b_h2)
    {
        matmul_mm1_h2(loop_id, mm2_c_h2, mm2_a_h2, mm2_b_h2);
    }
    __aicore__ inline void matmul_y1_h2(int loop_id, uint32_t y1_c_h2, uint32_t y1_a_h2, uint32_t y1_b_h2)
    {
        auto m_l0a_addr = L0a<bfloat16_t>(addrL0A[y1_a_h2] * 1024);
        auto v_kds_l0b_addr = L0b<bfloat16_t>(addrL0B[y1_b_h2] * 1024);
        auto y_l0c_addr = L0c<float>(addrL0C[y1_c_h2] * 1024);
        mmad<32, 32, 128>(y_l0c_addr, m_l0a_addr, v_kds_l0b_addr);
    }
    __aicore__ inline void matmul_iter_out1_h2(int loop_id, uint32_t out1_c_h2, uint32_t s1_delta_c1_h2,
                                               uint32_t s1_delta_c2_h2, uint32_t s1_delta_c3_h2,
                                               uint32_t s1_delta_c4_h2, uint32_t iter_out1_a_h2,
                                               uint32_t iter_out1_b_h2, uint32_t qds1_c_h2)
    {
        auto kr_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out1_a_h2] * 1024);
        auto mqk_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out1_a_h2] * 1024 + 32 * 128 * 2);
        auto y_l0b_addr1 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h2] * 1024);
        auto y_l0b_addr2 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h2] * 1024 + 32 * 32 * 2);
        auto y_l0b_addr3 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h2] * 1024 + 32 * 32 * 2 * 2);
        auto y_l0b_addr4 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h2] * 1024 + 32 * 32 * 2 * 3);
        auto s_delta_l0c_addr1 = L0c<float>(addrL0C[s1_delta_c1_h2] * 1024);
        auto s_delta_l0c_addr2 = L0c<float>(addrL0C[s1_delta_c2_h2] * 1024);
        auto s_delta_l0c_addr3 = L0c<float>(addrL0C[s1_delta_c3_h2] * 1024);
        auto s_delta_l0c_addr4 = L0c<float>(addrL0C[s1_delta_c4_h2] * 1024);
        auto out_l0c_addr1 = L0c<float>(addrL0C[out1_c_h2] * 1024);
        auto out_l0c_addr2 = L0c<float>(addrL0C[out1_c_h2] * 1024 + 32 * 32 * 4);
        auto out_l0c_addr3 = L0c<float>(addrL0C[out1_c_h2] * 1024 + 32 * 32 * 4 * 2);
        auto out_l0c_addr4 = L0c<float>(addrL0C[out1_c_h2] * 1024 + 32 * 32 * 4 * 3);
        mmad<128, 32, 32>(s_delta_l0c_addr1, kr_l0a_addr, y_l0b_addr1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c1_h2);
        mmad<128, 32, 32>(s_delta_l0c_addr2, kr_l0a_addr, y_l0b_addr2);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c2_h2);
        mmad<128, 32, 32>(s_delta_l0c_addr3, kr_l0a_addr, y_l0b_addr3);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c3_h2);
        mmad<128, 32, 32>(s_delta_l0c_addr4, kr_l0a_addr, y_l0b_addr4);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c4_h2);
        mmad_acc<32, 32, 32>(out_l0c_addr1, mqk_l0a_addr, y_l0b_addr1);
        mmad_acc<32, 32, 32>(out_l0c_addr2, mqk_l0a_addr, y_l0b_addr2);
        mmad_acc<32, 32, 32>(out_l0c_addr3, mqk_l0a_addr, y_l0b_addr3);
        mmad_acc<32, 32, 32>(out_l0c_addr4, mqk_l0a_addr, y_l0b_addr4);
    }
    __aicore__ inline void matmul_kdki_h2(int loop_id, uint32_t kdki_c_h2, uint32_t kdki_a_h2, uint32_t kdki_b_h2)
    {
        auto kd_l0a_addr1 = L0a<bfloat16_t>(addrL0A[kdki_a_h2] * 1024);
        auto kd_l0a_addr2 = L0a<bfloat16_t>(addrL0A[kdki_a_h2] * 1024 + 32 * 128 * 2);
        auto kd2_l0a_addr1 = L0a<bfloat16_t>(addrL0A[kdki_a_h2] * 1024 + 2 * 32 * 128 * 2);
        auto kd2_l0a_addr2 = L0a<bfloat16_t>(addrL0A[kdki_a_h2] * 1024 + 2 * 32 * 128 * 2 + 16 * 128 * 2);
        auto ki1_l0b_addr1 = L0b<bfloat16_t>(addrL0B[kdki_b_h2] * 1024);
        auto ki2_l0b_addr1 = L0b<bfloat16_t>(addrL0B[kdki_b_h2] * 1024 + 16 * 128 * 2);
        auto ki1_l0b_addr2 = L0b<bfloat16_t>(addrL0B[kdki_b_h2] * 1024 + 32 * 128 * 2);
        auto ki2_l0b_addr2 = L0b<bfloat16_t>(addrL0B[kdki_b_h2] * 1024 + 16 * 128 * 2 + 32 * 128 * 2);
        auto kdki1_l0c_addr1 = L0c<float>(addrL0C[kdki_c_h2] * 1024);
        auto kdki1_l0c_addr2 = L0c<float>(addrL0C[kdki_c_h2] * 1024 + 32 * 16 * 4);
        auto kdki2_l0c_addr1 = L0c<float>(addrL0C[kdki_c_h2] * 1024 + 64 * 16 * 4 + 16 * 16 * 4 * 1);
        auto kdki2_l0c_addr2 = L0c<float>(addrL0C[kdki_c_h2] * 1024 + 64 * 16 * 4 + 16 * 16 * 4 * 3);
        mmad<32, 128, 16>(kdki1_l0c_addr1, kd_l0a_addr1, ki1_l0b_addr1);
        mmad<32, 128, 16>(kdki1_l0c_addr2, kd_l0a_addr2, ki1_l0b_addr2);
        mmad<16, 128, 16>(kdki2_l0c_addr1, kd2_l0a_addr1, ki2_l0b_addr1);
        mmad<16, 128, 16>(kdki2_l0c_addr2, kd2_l0a_addr2, ki2_l0b_addr2);
    }
    __aicore__ inline void matmul_qdki_h2(int loop_id, uint32_t qdki_c_h2, uint32_t qdki_a_h2, uint32_t qdki_b_h2)
    {
        matmul_kdki_h2(loop_id, qdki_c_h2, qdki_a_h2, qdki_b_h2);
    }
    __aicore__ inline void matmul_kds_qds2_h2(int loop_id, uint32_t kds2_c_h2, uint32_t qds2_c_h2,
                                              uint32_t kds_qds2_a_h2, uint32_t kds_qds2_b_h2)
    {
        matmul_kds_qds1_h2(loop_id, kds2_c_h2, qds2_c_h2, kds_qds2_a_h2, kds_qds2_b_h2);
    }
    __aicore__ inline void matmul_y2_h2(int loop_id, uint32_t y2_c_h2, uint32_t y2_a_h2, uint32_t y2_b_h2)
    {
        matmul_y1_h2(loop_id, y2_c_h2, y2_a_h2, y2_b_h2);
    }
    __aicore__ inline void matmul_iter_out2_h2(int loop_id, uint32_t out2_c_h2, uint32_t s2_delta_c1_h2,
                                               uint32_t s2_delta_c2_h2, uint32_t s2_delta_c3_h2,
                                               uint32_t s2_delta_c4_h2, uint32_t iter_out2_a_h2,
                                               uint32_t iter_out2_b_h2, uint32_t qds2_c_h2)
    {
        matmul_iter_out1_h2(loop_id, out2_c_h2, s2_delta_c1_h2, s2_delta_c2_h2, s2_delta_c3_h2, s2_delta_c4_h2,
                            iter_out2_a_h2, iter_out2_b_h2, qds2_c_h2);
    }
    __aicore__ inline void matmul_kds_qds1_h2(int loop_id, uint32_t kds1_c_h2, uint32_t qds1_c_h2,
                                              uint32_t kds_qds1_a_h2, uint32_t kds_qds1_b_h2)
    {
        auto kd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds1_a_h2] * 1024);
        auto qd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds1_a_h2] * 1024 + 32 * 128 * 2);
        auto s_l0b_addr = L0b<bfloat16_t>(addrL0B[kds_qds1_b_h2] * 1024);
        auto kds_l0c_addr = L0c<float>(addrL0C[kds1_c_h2] * 1024);
        auto qds_l0c_addr = L0c<float>(addrL0C[qds1_c_h2] * 1024);
        mmad<32, 128, 128>(kds_l0c_addr, kd_l0a_addr, s_l0b_addr);
        mmad<32, 128, 128>(qds_l0c_addr, qd_l0a_addr, s_l0b_addr);
    }
    __aicore__ inline void matmul_mm1_h2(int loop_id, uint32_t mm1_c_h2, uint32_t mm1_a_h2, uint32_t mm1_b_h2)
    {
        auto inv_b_l0a_addr1 = L0a<bfloat16_t>(addrL0A[mm1_a_h2] * 1024);
        auto inv_b_l0a_addr2 = L0a<bfloat16_t>(addrL0A[mm1_a_h2] * 1024 + 16 * 16 * 2);
        auto inv_a_l0b_addr1 = L0b<bfloat16_t>(addrL0B[mm1_b_h2] * 1024);
        auto inv_a_l0b_addr2 = L0b<bfloat16_t>(addrL0B[mm1_b_h2] * 1024 + 16 * 16 * 2);
        auto mm_l0c_addr1 = L0c<float>(addrL0C[mm1_c_h2] * 1024);
        auto mm_l0c_addr2 = L0c<float>(addrL0C[mm1_c_h2] * 1024 + 16 * 16 * 4);
        mmad<16, 16, 16>(mm_l0c_addr1, inv_b_l0a_addr1, inv_a_l0b_addr1);
        mmad<16, 16, 16>(mm_l0c_addr2, inv_b_l0a_addr2, inv_a_l0b_addr2);
    }
    __aicore__ inline void l1_to_l0ab_y1_h2(int loop_id, uint32_t y1_a_h2, uint32_t y1_b_h2, uint32_t m_h2,
                                            uint32_t v_kds1_h2)
    {
        auto m1_addr = L1b<bfloat16_t>(addrL1[m_h2] * 1024);
        auto v_kds1_addr = L1b<bfloat16_t>(addrL1[v_kds1_h2] * 1024);
        auto m_l0a_addr = L0a<bfloat16_t>(addrL0A[y1_a_h2] * 1024);
        auto v_kds_l0b_addr = L0b<bfloat16_t>(addrL0B[y1_b_h2] * 1024);
        copy_l1_to_l0a<32, 32, 0>(m1_addr, m_l0a_addr);
        copy_l1_to_l0b_transpose<32, 128, 0>(v_kds1_addr, v_kds_l0b_addr);
    }
    __aicore__ inline void l1_to_l0ab_iter_out1_h2(int loop_id, uint32_t iter_out1_a_h2, uint32_t iter_out1_b_h2,
                                                   uint32_t kr_h2, uint32_t mqk_h2, uint32_t y1_h2)
    {
        auto kr1_addr = L1b<bfloat16_t>(addrL1[kr_h2] * 1024);
        auto mqk1_addr = L1b<bfloat16_t>(addrL1[mqk_h2] * 1024);
        auto y1_addr1 = L1b<bfloat16_t>(addrL1[y1_h2] * 1024);
        auto y1_addr2 = L1b<bfloat16_t>(addrL1[y1_h2] * 1024 + 32 * 32 * 2);
        auto y1_addr3 = L1b<bfloat16_t>(addrL1[y1_h2] * 1024 + 32 * 32 * 2 * 2);
        auto y1_addr4 = L1b<bfloat16_t>(addrL1[y1_h2] * 1024 + 32 * 32 * 2 * 3);
        auto kr_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out1_a_h2] * 1024);
        auto mqk_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out1_a_h2] * 1024 + 32 * 128 * 2);
        auto y_l0b_addr1 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h2] * 1024);
        auto y_l0b_addr2 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h2] * 1024 + 32 * 32 * 2);
        auto y_l0b_addr3 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h2] * 1024 + 32 * 32 * 2 * 2);
        auto y_l0b_addr4 = L0b<bfloat16_t>(addrL0B[iter_out1_b_h2] * 1024 + 32 * 32 * 2 * 3);
        copy_l1_to_l0a_transpose<32, 128, 0>(kr1_addr, kr_l0a_addr);
        copy_l1_to_l0a<32, 32, 0>(mqk1_addr, mqk_l0a_addr);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr1, y_l0b_addr1);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr2, y_l0b_addr2);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr3, y_l0b_addr3);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr4, y_l0b_addr4);
    }
    __aicore__ inline void l1_to_l0ab_kdki_h2(int loop_id, uint32_t kdki_a_h2, uint32_t kdki_b_h2, uint32_t kd_h2,
                                              uint32_t kd2_h2, uint32_t ki_h2)
    {
        auto kd_addr1 = L1b<bfloat16_t>(addrL1[kd_h2] * 1024);
        auto kd_addr2 = L1b<bfloat16_t>(addrL1[kd_h2] * 1024 + 32 * 128 * 2);
        auto kd2_addr1 = L1b<bfloat16_t>(addrL1[kd2_h2] * 1024);
        auto kd2_addr2 = L1b<bfloat16_t>(addrL1[kd2_h2] * 1024 + 16 * 128 * 2);
        auto ki1_addr1 = L1b<bfloat16_t>(addrL1[ki_h2] * 1024);
        auto ki2_addr1 = L1b<bfloat16_t>(addrL1[ki_h2] * 1024 + 16 * 16 * 2);
        auto ki1_addr2 = L1b<bfloat16_t>(addrL1[ki_h2] * 1024 + 32 * 128 * 2);
        auto ki2_addr2 = L1b<bfloat16_t>(addrL1[ki_h2] * 1024 + 16 * 16 * 2 + 32 * 128 * 2);
        auto kd_l0a_addr1 = L0a<bfloat16_t>(addrL0A[kdki_a_h2] * 1024);
        auto kd_l0a_addr2 = L0a<bfloat16_t>(addrL0A[kdki_a_h2] * 1024 + 32 * 128 * 2);
        auto kd2_l0a_addr1 = L0a<bfloat16_t>(addrL0A[kdki_a_h2] * 1024 + 2 * 32 * 128 * 2);
        auto kd2_l0a_addr2 = L0a<bfloat16_t>(addrL0A[kdki_a_h2] * 1024 + 2 * 32 * 128 * 2 + 16 * 128 * 2);
        auto ki1_l0b_addr1 = L0b<bfloat16_t>(addrL0B[kdki_b_h2] * 1024);
        auto ki2_l0b_addr1 = L0b<bfloat16_t>(addrL0B[kdki_b_h2] * 1024 + 16 * 128 * 2);
        auto ki1_l0b_addr2 = L0b<bfloat16_t>(addrL0B[kdki_b_h2] * 1024 + 32 * 128 * 2);
        auto ki2_l0b_addr2 = L0b<bfloat16_t>(addrL0B[kdki_b_h2] * 1024 + 16 * 128 * 2 + 32 * 128 * 2);
        copy_l1_to_l0a<32, 128, 0>(kd_addr1, kd_l0a_addr1);
        copy_l1_to_l0a<32, 128, 0>(kd_addr2, kd_l0a_addr2);
        copy_l1_to_l0a<16, 128, 0>(kd2_addr1, kd2_l0a_addr1);
        copy_l1_to_l0a<16, 128, 0>(kd2_addr2, kd2_l0a_addr2);
        copy_l1_to_l0b<16, 128, 16>(ki1_addr1, ki1_l0b_addr1);
        copy_l1_to_l0b<16, 128, 16>(ki2_addr1, ki2_l0b_addr1);
        copy_l1_to_l0b<16, 128, 16>(ki1_addr2, ki1_l0b_addr2);
        copy_l1_to_l0b<16, 128, 16>(ki2_addr2, ki2_l0b_addr2);
    }
    __aicore__ inline void l1_to_l0ab_qdki_h2(int loop_id, uint32_t qdki_a_h2, uint32_t qdki_b_h2, uint32_t qd_h2,
                                              uint32_t qd2_h2, uint32_t ki_h2)
    {
        l1_to_l0ab_kdki_h2(loop_id, qdki_a_h2, qdki_b_h2, qd_h2, qd2_h2, ki_h2);
    }
    __aicore__ inline void l1_to_l0ab_kds_qds2_h2(int loop_id, uint32_t kds_qds2_a_h2, uint32_t kds_qds2_b_h2,
                                                  uint32_t kd_h2, uint32_t qd_h2, uint32_t s2_h2)
    {
        auto kd_addr2 = L1b<bfloat16_t>(addrL1[kd_h2] * 1024 + 32 * 128 * 2);
        auto qd_addr2 = L1b<bfloat16_t>(addrL1[qd_h2] * 1024 + 32 * 128 * 2);
        auto s_addr2 = L1b<bfloat16_t>(addrL1[s2_h2] * 1024);
        auto kd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds2_a_h2] * 1024);
        auto qd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds2_a_h2] * 1024 + 32 * 128 * 2);
        auto s_l0b_addr = L0b<bfloat16_t>(addrL0B[kds_qds2_b_h2] * 1024);
        copy_l1_to_l0a<32, 128, 0>(kd_addr2, kd_l0a_addr);
        copy_l1_to_l0a<32, 128, 0>(qd_addr2, qd_l0a_addr);
        copy_l1_to_l0b_transpose<128, 128, 0>(s_addr2, s_l0b_addr);
    }
    __aicore__ inline void l1_to_ub_gamma_h2(int loop_id, uint32_t gamma_ub_h2, uint32_t beta2_ub_h2,
                                             uint32_t gamma_h2, uint32_t beta_h2)
    {
        auto gamma_ub_addr = Ub<float>(addrUB[gamma_ub_h2] * 512);
        auto beta_ub_addr = Ub<float>(addrUB[beta2_ub_h2] * 512);
        auto gamma_addr = L1b<float>(addrL1[gamma_h2] * 1024);
        auto beta_addr = L1b<float>(addrL1[beta_h2] * 1024);
        copy_l1_to_ub<0, 256, 4>(gamma_ub_addr, gamma_addr);
        copy_l1_to_ub<0, 64, 4>(beta_ub_addr, beta_addr);
        copy_l1_to_ub<1, 256, 4>(gamma_ub_addr, gamma_addr);
        copy_l1_to_ub<1, 64, 4>(beta_ub_addr, beta_addr);
    }
    __aicore__ inline void l1_to_l0ab_y2_h2(int loop_id, uint32_t y2_a_h2, uint32_t y2_b_h2, uint32_t m_h2,
                                            uint32_t v_kds2_h2)
    {
        auto m2_addr = L1b<bfloat16_t>(addrL1[m_h2] * 1024 + 32 * 32 * 2);
        auto v_kds2_addr = L1b<bfloat16_t>(addrL1[v_kds2_h2] * 1024);
        auto m_l0a_addr = L0a<bfloat16_t>(addrL0A[y2_a_h2] * 1024);
        auto v_kds_l0b_addr = L0b<bfloat16_t>(addrL0B[y2_b_h2] * 1024);
        copy_l1_to_l0a<32, 32, 0>(m2_addr, m_l0a_addr);
        copy_l1_to_l0b_transpose<32, 128, 0>(v_kds2_addr, v_kds_l0b_addr);
    }
    __aicore__ inline void l1_to_l0ab_iter_out2_h2(int loop_id, uint32_t iter_out2_a_h2, uint32_t iter_out2_b_h2,
                                                   uint32_t kr_h2, uint32_t mqk_h2, uint32_t y2_h2)
    {
        auto kr2_addr = L1b<bfloat16_t>(addrL1[kr_h2] * 1024 + 32 * 128 * 2);
        auto mqk2_addr = L1b<bfloat16_t>(addrL1[mqk_h2] * 1024 + 32 * 32 * 2);
        auto y2_addr1 = L1b<bfloat16_t>(addrL1[y2_h2] * 1024);
        auto y2_addr2 = L1b<bfloat16_t>(addrL1[y2_h2] * 1024 + 32 * 32 * 2);
        auto y2_addr3 = L1b<bfloat16_t>(addrL1[y2_h2] * 1024 + 32 * 32 * 2 * 2);
        auto y2_addr4 = L1b<bfloat16_t>(addrL1[y2_h2] * 1024 + 32 * 32 * 2 * 3);
        auto kr_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out2_a_h2] * 1024);
        auto mqk_l0a_addr = L0a<bfloat16_t>(addrL0A[iter_out2_a_h2] * 1024 + 32 * 128 * 2);
        auto y_l0b_addr1 = L0b<bfloat16_t>(addrL0B[iter_out2_b_h2] * 1024);
        auto y_l0b_addr2 = L0b<bfloat16_t>(addrL0B[iter_out2_b_h2] * 1024 + 32 * 32 * 2);
        auto y_l0b_addr3 = L0b<bfloat16_t>(addrL0B[iter_out2_b_h2] * 1024 + 32 * 32 * 2 * 2);
        auto y_l0b_addr4 = L0b<bfloat16_t>(addrL0B[iter_out2_b_h2] * 1024 + 32 * 32 * 2 * 3);
        copy_l1_to_l0a_transpose<32, 128, 0>(kr2_addr, kr_l0a_addr);
        copy_l1_to_l0a<32, 32, 0>(mqk2_addr, mqk_l0a_addr);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr1, y_l0b_addr1);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr2, y_l0b_addr2);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr3, y_l0b_addr3);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr4, y_l0b_addr4);
    }
    __aicore__ inline void l1_to_l0ab_kds_qds1_h2(int loop_id, uint32_t kds_qds1_a_h2, uint32_t kds_qds1_b_h2,
                                                  uint32_t kd_h2, uint32_t qd_h2, uint32_t s1_h2)
    {
        auto kd_addr1 = L1b<bfloat16_t>(addrL1[kd_h2] * 1024);
        auto qd_addr1 = L1b<bfloat16_t>(addrL1[qd_h2] * 1024);
        auto s_addr1 = L1b<bfloat16_t>(addrL1[s1_h2] * 1024);
        auto kd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds1_a_h2] * 1024);
        auto qd_l0a_addr = L0a<bfloat16_t>(addrL0A[kds_qds1_a_h2] * 1024 + 32 * 128 * 2);
        auto s_l0b_addr = L0b<bfloat16_t>(addrL0B[kds_qds1_b_h2] * 1024);
        copy_l1_to_l0a<32, 128, 0>(kd_addr1, kd_l0a_addr);
        copy_l1_to_l0a<32, 128, 0>(qd_addr1, qd_l0a_addr);
        copy_l1_to_l0b_transpose<128, 128, 0>(s_addr1, s_l0b_addr);
    }
    __aicore__ inline void l1_to_l0ab_mm1_h2(int loop_id, uint32_t mm1_a_h2, uint32_t mm1_b_h2, uint32_t mm_h2)
    {
        auto inv_a_addr1 = L1b<bfloat16_t>(addrL1[mm_h2] * 1024);
        auto inv_a_addr2 = L1b<bfloat16_t>(addrL1[mm_h2] * 1024 + 32 * 32 * 2);
        auto inv_b_addr1 = L1b<bfloat16_t>(addrL1[mm_h2] * 1024 + 16 * 16 * 2);
        auto inv_b_addr2 = L1b<bfloat16_t>(addrL1[mm_h2] * 1024 + 16 * 16 * 2 + 32 * 32 * 2);
        auto inv_b_l0a_addr1 = L0a<bfloat16_t>(addrL0A[mm1_a_h2] * 1024);
        auto inv_b_l0a_addr2 = L0a<bfloat16_t>(addrL0A[mm1_a_h2] * 1024 + 16 * 16 * 2);
        auto inv_a_l0b_addr1 = L0b<bfloat16_t>(addrL0B[mm1_b_h2] * 1024);
        auto inv_a_l0b_addr2 = L0b<bfloat16_t>(addrL0B[mm1_b_h2] * 1024 + 16 * 16 * 2);
        copy_l1_to_l0a<16, 16, 0>(inv_b_addr1, inv_b_l0a_addr1);
        copy_l1_to_l0a<16, 16, 0>(inv_b_addr2, inv_b_l0a_addr2);
        copy_l1_to_l0b_transpose<16, 16, 0>(inv_a_addr1, inv_a_l0b_addr1);
        copy_l1_to_l0b_transpose<16, 16, 0>(inv_a_addr2, inv_a_l0b_addr2);
    }
    __aicore__ inline void l1_to_l0ab_mm2_h2(int loop_id, uint32_t mm2_a_h2, uint32_t mm2_b_h2, uint32_t mmt_h2,
                                             uint32_t mm_h2, uint32_t mm1_h2)
    {
        auto inv_c_addr1 = L1b<bfloat16_t>(addrL1[mm_h2] * 1024 + 16 * 16 * 2 * 3);
        auto inv_c_addr2 = L1b<bfloat16_t>(addrL1[mm_h2] * 1024 + 16 * 16 * 2 * 3 + 32 * 32 * 2);
        auto mm1_addr1 = L1b<bfloat16_t>(addrL1[mm1_h2] * 1024);
        auto mm1_addr2 = L1b<bfloat16_t>(addrL1[mm1_h2] * 1024 + 16 * 16 * 2);
        auto inv_c_l0a_addr1 = L0a<bfloat16_t>(addrL0A[mm2_a_h2] * 1024);
        auto inv_c_l0a_addr2 = L0a<bfloat16_t>(addrL0A[mm2_a_h2] * 1024 + 16 * 16 * 2);
        auto mm1_l0b_addr1 = L0b<bfloat16_t>(addrL0B[mm2_b_h2] * 1024);
        auto mm1_l0b_addr2 = L0b<bfloat16_t>(addrL0B[mm2_b_h2] * 1024 + 16 * 16 * 2);
        copy_l1_to_l0a<16, 16, 0>(inv_c_addr1, inv_c_l0a_addr1);
        copy_l1_to_l0a<16, 16, 0>(inv_c_addr2, inv_c_l0a_addr2);
        copy_l1_to_l0b_transpose<16, 16, 0>(mm1_addr1, mm1_l0b_addr1);
        copy_l1_to_l0b_transpose<16, 16, 0>(mm1_addr2, mm1_l0b_addr2);
    }
    __aicore__ inline void l0c_to_l1_mm2_h2(int loop_id, uint32_t m_h2, uint32_t mm2_c_h2, uint32_t mmt_h2)
    {
        auto mm2_l0c_addr1 = L0c<float>(addrL0C[mm2_c_h2] * 1024);
        auto mm2_l0c_addr2 = L0c<float>(addrL0C[mm2_c_h2] * 1024 + 16 * 16 * 4);
        auto m_addr1 = L1b<bfloat16_t>(addrL1[m_h2] * 1024 + 16 * 16 * 2);
        auto m_addr2 = L1b<bfloat16_t>(addrL1[m_h2] * 1024 + 16 * 16 * 2 + 32 * 32 * 2);
        copy_l0c_to_l1_bf16<16, 16>(m_addr1, mm2_l0c_addr1);
        copy_l0c_to_l1_bf16<16, 16>(m_addr2, mm2_l0c_addr2);
    }
    __aicore__ inline void l0c_to_l1_y1_h2(int loop_id, uint32_t y1_h2, uint32_t y1_c_h2)
    {
        auto y1_l0c_addr = L0c<float>(addrL0C[y1_c_h2] * 1024);
        auto y1_l1_addr = L1b<bfloat16_t>(addrL1[y1_h2] * 1024);
        copy_l0c_to_l1_bf16<32, 128>(y1_l1_addr, y1_l0c_addr);
    }
    __aicore__ inline void l0c_to_ub_1_iter1_h2(int loop_id, uint32_t s1_delta_ub1_h2, uint32_t s1_delta_c1_h2)
    {
        auto s_delta_l0c_addr1 = L0c<float>(addrL0C[s1_delta_c1_h2] * 1024);
        auto s_delta_ub_addr1 = Ub<float>(addrUB[s1_delta_ub1_h2] * 512);
        copy_l0c_to_ub_f32<false, 128, 32>(s_delta_ub_addr1, s_delta_l0c_addr1);
    }
    __aicore__ inline void l0c_to_ub_2_iter1_h2(int loop_id, uint32_t s1_delta_ub2_h2, uint32_t s1_delta_c2_h2)
    {
        l0c_to_ub_1_iter1_h2(loop_id, s1_delta_ub2_h2, s1_delta_c2_h2);
    }
    __aicore__ inline void l0c_to_ub_4_iter1_h2(int loop_id, uint32_t s1_delta_ub4_h2, uint32_t s1_delta_c4_h2)
    {
        l0c_to_ub_1_iter1_h2(loop_id, s1_delta_ub4_h2, s1_delta_c4_h2);
    }
    __aicore__ inline void l0c_to_ub_3_iter1_h2(int loop_id, uint32_t s1_delta_ub3_h2, uint32_t s1_delta_c3_h2)
    {
        l0c_to_ub_1_iter1_h2(loop_id, s1_delta_ub3_h2, s1_delta_c3_h2);
    }
    __aicore__ inline void l0c_to_ub_out1_h2(int loop_id, uint32_t out1_ub_h2, uint32_t out1_c_h2)
    {
        l0c_to_ub_kds1_h2(loop_id, out1_ub_h2, out1_c_h2);
    }
    __aicore__ inline void l0c_to_ub_qdki_h2(int loop_id, uint32_t qdki_ub_h2, uint32_t qdki_c_h2)
    {
        l0c_to_ub_kdki_h2(loop_id, qdki_ub_h2, qdki_c_h2);
    }
    __aicore__ inline void l0c_to_ub_kdki_h2(int loop_id, uint32_t kdki_ub_h2, uint32_t kdki_c_h2)
    {
        auto kdki_l0c_addr = L0c<float>(addrL0C[kdki_c_h2] * 1024);
        auto kdki_ub_addr = Ub<float>(addrUB[kdki_ub_h2] * 512);
        copy_l0c_to_ub_f32<false, 64, 32>(kdki_ub_addr, kdki_l0c_addr);
    }
    __aicore__ inline void l0c_to_ub_kds_qds2_h2(int loop_id, uint32_t kds2_ub_h2, uint32_t kds2_c_h2)
    {
        l0c_to_ub_kds1_h2(loop_id, kds2_ub_h2, kds2_c_h2);
    }
    __aicore__ inline void l0c_to_l1_y2_h2(int loop_id, uint32_t y2_h2, uint32_t y2_c_h2)
    {
        l0c_to_l1_y1_h2(loop_id, y2_h2, y2_c_h2);
    }
    __aicore__ inline void l0c_to_ub_2_iter2_h2(int loop_id, uint32_t s2_delta_ub2_h2, uint32_t s2_delta_c2_h2)
    {
        l0c_to_ub_2_iter1_h2(loop_id, s2_delta_ub2_h2, s2_delta_c2_h2);
    }
    __aicore__ inline void l0c_to_ub_1_iter2_h2(int loop_id, uint32_t s2_delta_ub1_h2, uint32_t s2_delta_c1_h2)
    {
        l0c_to_ub_1_iter1_h2(loop_id, s2_delta_ub1_h2, s2_delta_c1_h2);
    }
    __aicore__ inline void l0c_to_ub_4_iter2_h2(int loop_id, uint32_t s2_delta_ub4_h2, uint32_t s2_delta_c4_h2)
    {
        l0c_to_ub_4_iter1_h2(loop_id, s2_delta_ub4_h2, s2_delta_c4_h2);
    }
    __aicore__ inline void l0c_to_ub_3_iter2_h2(int loop_id, uint32_t s2_delta_ub3_h2, uint32_t s2_delta_c3_h2)
    {
        l0c_to_ub_3_iter1_h2(loop_id, s2_delta_ub3_h2, s2_delta_c3_h2);
    }
    __aicore__ inline void l0c_to_ub_out2_h2(int loop_id, uint32_t out2_ub_h2, uint32_t out2_c_h2)
    {
        l0c_to_ub_out1_h2(loop_id, out2_ub_h2, out2_c_h2);
    }
    __aicore__ inline void l0c_to_ub_kds1_h2(int loop_id, uint32_t kds1_ub_h2, uint32_t kds1_c_h2)
    {
        auto kds_l0c_addr1 = L0c<float>(addrL0C[kds1_c_h2] * 1024);
        auto kds_l0c_addr2 = L0c<float>(addrL0C[kds1_c_h2] * 1024 + 16 * 16 * 4);
        auto kds_ub_addr = Ub<bfloat16_t>(addrUB[kds1_ub_h2] * 512);
        copy_l0c_to_ub_bf16<true, 0, 32, 128>(kds_ub_addr, kds_l0c_addr1);
        copy_l0c_to_ub_bf16<true, 1, 32, 128>(kds_ub_addr, kds_l0c_addr2);
    }
    __aicore__ inline void l0c_to_l1_mm1_h2(int loop_id, uint32_t mm1_h2, uint32_t mm1_c_h2)
    {
        auto mm1_l0c_addr1 = L0c<float>(addrL0C[mm1_c_h2] * 1024);
        auto mm1_l0c_addr2 = L0c<float>(addrL0C[mm1_c_h2] * 1024 + 16 * 16 * 4);
        auto mm1_addr1 = L1b<bfloat16_t>(addrL1[mm1_h2] * 1024);
        auto mm1_addr2 = L1b<bfloat16_t>(addrL1[mm1_h2] * 1024 + 16 * 16 * 2);
        copy_l0c_to_l1_bf16<16, 16>(mm1_addr1, mm1_l0c_addr1);
        copy_l0c_to_l1_bf16<16, 16>(mm1_addr2, mm1_l0c_addr2);
    }

    // Fill starts step 0. Steady overlaps step i with i-1. Drain retires the last step.
    enum Phase { Fill, Steady, Drain };
    template <Phase phase> __aicore__ inline void Step(int iter)
    {
        AscendC::Mutex::Lock<PIPE_FIX>(mm1_h2);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mm1_c_h2);
            l0c_to_l1_mm1_h2(iter - 1, mm1_h2, mm1_c_h2);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(mm1_h2);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(mm1_c_h2);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mm2_a_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mm_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(mm1_h2);
        if constexpr (phase != Fill) {
            l1_to_l0ab_mm2_h2(iter - 1, mm2_a_h2, mm2_b_h2, mmt_h2, mm_h2, mm1_h2);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mm2_a_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mmt_h2);
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm1_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(mm2_c_h2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mm2_a_h2);
            matmul_mm2_h2(iter - 1, mm2_c_h2, mm2_a_h2, mm2_b_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mm2_a_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mm2_c_h2);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h1);
        AscendC::Mutex::Lock<PIPE_FIX>(mmt_h2);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mm2_c_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(s1_h1);
        if constexpr (phase != Fill) {
            l1_to_l0ab_kds_qds1_h1(iter - 1, kds_qds1_a_h1, kds_qds1_b_h1, kd_h1, qd_h1, s1_h1);
            l0c_to_l1_mm2_h2(iter - 1, m_h2, mm2_c_h2, mmt_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h1);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(mm2_c_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(s1_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h1);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(m_h2);
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds1_c_h2);
            l0c_to_ub_kds1_h2(iter - 1, kds1_ub_h2, kds1_c_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds1_c_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds1_ub_h2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds1_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds1_c_h1);
            matmul_kds_qds1_h1(iter - 1, kds1_c_h1, qds1_c_h1, kds_qds1_a_h1, kds_qds1_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds1_c_h1);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y1_a_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(v_kds1_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(m_h2);
        if constexpr (phase != Fill) {
            l1_to_l0ab_y1_h2(iter - 1, y1_a_h2, y1_b_h2, m_h2, v_kds1_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds1_h2);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y1_a_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(m_h2);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y1_c_h2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y1_a_h2);
            matmul_y1_h2(iter - 1, y1_c_h2, y1_a_h2, y1_b_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y1_c_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y1_a_h2);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(y1_h2);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y1_c_h2);
            l0c_to_l1_y1_h2(iter - 1, y1_h2, y1_c_h2);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(y1_h2);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y1_c_h2);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h2);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds1_c_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(y1_h2);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kr_h2);
        if constexpr (phase != Fill) {
            l1_to_l0ab_iter_out1_h2(iter - 1, iter_out1_a_h2, iter_out1_b_h2, kr_h2, mqk_h2, y1_h2);
            l0c_to_ub_kds1_h1(iter - 1, kds1_ub_h1, kds1_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h2);
        AscendC::Mutex::Unlock<PIPE_MTE1>(y1_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds1_ub_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds1_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mm1_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mm_h1);
        if constexpr (phase != Fill) {
            l1_to_l0ab_mm1_h1(iter - 1, mm1_a_h1, mm1_b_h1, mm_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mm1_a_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mm1_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(mm1_c_h1);
            matmul_mm1_h1(iter - 1, mm1_c_h1, mm1_a_h1, mm1_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mm1_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mm1_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(mm1_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mm1_c_h1);
            l0c_to_l1_mm1_h1(iter - 1, mm1_h1, mm1_c_h1);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(mm1_h1);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(mm1_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h2);
            matmul_iter_out1_h2(iter - 1, out1_c_h2, s1_delta_c1_h2, s1_delta_c2_h2, s1_delta_c3_h2,
                                s1_delta_c4_h2, iter_out1_a_h2, iter_out1_b_h2, qds1_c_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out1_c_h2);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mm_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c1_h2);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mm2_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mm1_h1);
        if constexpr (phase != Fill) {
            l0c_to_ub_1_iter1_h2(iter - 1, s1_delta_ub1_h2, s1_delta_c1_h2);
            l1_to_l0ab_mm2_h1(iter - 1, mm2_a_h1, mm2_b_h1, mmt_h1, mm_h1, mm1_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mm2_a_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm1_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(mmt_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mm2_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(mm2_c_h1);
            matmul_mm2_h1(iter - 1, mm2_c_h1, mm2_a_h1, mm2_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mm2_a_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mm2_c_h1);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(mmt_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mm2_c_h1);
            l0c_to_l1_mm2_h1(iter - 1, m_h1, mm2_c_h1, mmt_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(mm2_c_h1);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(m_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
        }
        if constexpr (phase == Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out1_c_h2);
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y1_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(v_kds1_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(m_h1);
        if constexpr (phase == Drain) {
            l0c_to_ub_out1_h2(iter - 1, out1_ub_h2, out1_c_h2);
        }
        if constexpr (phase != Fill) {
            l1_to_l0ab_y1_h1(iter - 1, y1_a_h1, y1_b_h1, m_h1, v_kds1_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(m_h1);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y1_a_h1);
        }
        if constexpr (phase == Drain) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out1_c_h2);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds1_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki_h0);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y1_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y1_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c2_h2);
            matmul_y1_h1(iter - 1, y1_c_h1, y1_a_h1, y1_b_h1);
            l0c_to_ub_2_iter1_h2(iter - 1, s1_delta_ub2_h2, s1_delta_c2_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2_h2);
        }
        if constexpr (phase == Steady) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out1_c_h2);
            l0c_to_ub_out1_h2(iter - 1, out1_ub_h2, out1_c_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out1_c_h2);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub_h2);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y1_a_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y1_c_h1);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(y1_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y1_c_h1);
            l0c_to_l1_y1_h1(iter - 1, y1_h1, y1_c_h1);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(y1_h1);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y1_c_h1);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c3_h2);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(y1_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(kr_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h1);
        if constexpr (phase != Fill) {
            l0c_to_ub_3_iter1_h2(iter - 1, s1_delta_ub3_h2, s1_delta_c3_h2);
            l1_to_l0ab_iter_out1_h1(iter - 1, iter_out1_a_h1, iter_out1_b_h1, kr_h1, mqk_h1, y1_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub3_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h1);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mqk_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(y1_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c4_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h1);
            matmul_iter_out1_h1(iter - 1, out1_c_h1, s1_delta_c1_h1, s1_delta_c2_h1, s1_delta_c3_h1,
                                s1_delta_c4_h1, iter_out1_a_h1, iter_out1_b_h1, qds1_c_h1);
            l0c_to_ub_4_iter1_h2(iter - 1, s1_delta_ub4_h2, s1_delta_c4_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out1_c_h1);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kd2_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kdki_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(ki_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c1_h1);
            l1_to_l0ab_kdki_h0(iter - 1, kdki_a_h0, kdki_b_h0, kd_h0, kd2_h0, ki_h0);
            l0c_to_ub_1_iter1_h1(iter - 1, s1_delta_ub1_h1, s1_delta_c1_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h0);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kdki_a_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd2_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta_h2);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c2_h1);
            l0c_to_ub_2_iter1_h1(iter - 1, s1_delta_ub2_h1, s1_delta_c2_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2_h1);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(qdki_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kdki_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c3_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(ki_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(qd2_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kdki_a_h0);
            l0c_to_ub_3_iter1_h1(iter - 1, s1_delta_ub3_h1, s1_delta_c3_h1);
            matmul_kdki_h0(iter - 1, kdki_c_h0, kdki_a_h0, kdki_b_h0);
            l1_to_l0ab_qdki_h0(iter - 1, qdki_a_h0, qdki_b_h0, qd_h0, qd2_h0, ki_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd2_h0);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub3_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h0);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kdki_a_h0);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma_h2);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2_h2);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kdki_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kdki_c_h0);
            l0c_to_ub_kdki_h0(iter - 1, kdki_ub_h0, kdki_c_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kdki_ub_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kdki_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c4_h1);
            l0c_to_ub_4_iter1_h1(iter - 1, s1_delta_ub4_h1, s1_delta_c4_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h1);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out1_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qdki_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h0);
            matmul_qdki_h0(iter - 1, qdki_c_h0, qdki_a_h0, qdki_b_h0);
            l0c_to_ub_out1_h1(iter - 1, out1_ub_h1, out1_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(qdki_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out1_c_h1);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(qdki_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(s1_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a_h0);
            l1_to_l0ab_kds_qds1_h0(iter - 1, kds_qds1_a_h0, kds_qds1_b_h0, kd_h0, qd_h0, s1_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h0);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(s1_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h0);
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(qdki_c_h0);
            l0c_to_ub_qdki_h0(iter - 1, qdki_ub_h0, qdki_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(qdki_c_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(qdki_ub_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds1_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds1_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h0);
            matmul_kds_qds1_h0(iter - 1, kds1_c_h0, qds1_c_h0, kds_qds1_a_h0, kds_qds1_b_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a_h0);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_UBRelease>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(beta_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(gamma_h0);
        if constexpr (phase != Fill) {
            l1_to_ub_gamma_h0(iter - 1, gamma_ub_h0, beta2_ub_h0, gamma_h0, beta_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(beta_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE1toV_UBReady>(beta2_ub_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2_h1);
            syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(gamma_h0);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(s2_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h1);
        if constexpr (phase != Fill) {
            l1_to_l0ab_kds_qds2_h1(iter - 1, kds_qds2_a_h1, kds_qds2_b_h1, kd_h1, qd_h1, s2_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(s2_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds2_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds2_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds2_c_h1);
            matmul_kds_qds2_h1(iter - 1, kds2_c_h1, qds2_c_h1, kds_qds2_a_h1, kds_qds2_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds2_c_h1);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds1_c_h0);
            l0c_to_ub_kds1_h0(iter - 1, kds1_ub_h0, kds1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds1_c_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds1_ub_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(s2_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h2);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h2);
            l1_to_l0ab_kds_qds2_h2(iter - 1, kds_qds2_a_h2, kds_qds2_b_h2, kd_h2, qd_h2, s2_h2);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds2_h2);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd_h2);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h2);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h2);
        AscendC::Mutex::Unlock<PIPE_MTE1>(s2_h2);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds2_c_h1);
            l0c_to_ub_kds_qds2_h1(iter - 1, kds2_ub_h1, kds2_c_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds2_ub_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds2_c_h1);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mm1_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mm_h0);
        if constexpr (phase != Fill) {
            l1_to_l0ab_mm1_h0(iter - 1, mm1_a_h0, mm1_b_h0, mm_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mm1_a_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mm1_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(mm1_c_h0);
            matmul_mm1_h0(iter - 1, mm1_c_h0, mm1_a_h0, mm1_b_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mm1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mm1_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(mm1_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mm1_c_h0);
            l0c_to_l1_mm1_h0(iter - 1, mm1_h0, mm1_c_h0);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(mm1_h0);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(mm1_c_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mm_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mm2_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mm1_h0);
        if constexpr (phase != Fill) {
            l1_to_l0ab_mm2_h0(iter - 1, mm2_a_h0, mm2_b_h0, mmt_h0, mm_h0, mm1_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mmt_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm1_h0);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mm2_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mm2_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(mm2_c_h0);
            matmul_mm2_h0(iter - 1, mm2_c_h0, mm2_a_h0, mm2_b_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mm2_a_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mm2_c_h0);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mm2_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y2_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(mmt_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(m_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(v_kds2_h1);
        if constexpr (phase != Fill) {
            l0c_to_l1_mm2_h0(iter - 1, m_h0, mm2_c_h0, mmt_h0);
            l1_to_l0ab_y2_h1(iter - 1, y2_a_h1, y2_b_h1, m_h1, v_kds2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(m_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1_h1);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y2_a_h1);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(m_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd_h1);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(mm2_c_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds2_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y2_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y2_a_h1);
            matmul_y2_h1(iter - 1, y2_c_h1, y2_a_h1, y2_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y2_a_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y2_c_h1);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y1_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(y2_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y2_c_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(v_kds1_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(m_h0);
        if constexpr (phase != Fill) {
            l1_to_l0ab_y1_h0(iter - 1, y1_a_h0, y1_b_h0, m_h0, v_kds1_h0);
            l0c_to_l1_y2_h1(iter - 1, y2_h1, y2_c_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(m_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds1_h0);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y2_c_h1);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(y2_h1);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y1_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y1_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y1_a_h0);
            matmul_y1_h0(iter - 1, y1_c_h0, y1_a_h0, y1_b_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y1_a_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y1_c_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(y2_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kr_h1);
        if constexpr (phase != Fill) {
            l1_to_l0ab_iter_out2_h1(iter - 1, iter_out2_a_h1, iter_out2_b_h1, kr_h1, mqk_h1, y2_h1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(y2_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h1);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(y1_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y1_c_h0);
            l0c_to_l1_y1_h0(iter - 1, y1_h0, y1_c_h0);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(y1_h0);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y1_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h1);
            matmul_iter_out2_h1(iter - 1, out2_c_h1, s2_delta_c1_h1, s2_delta_c2_h1, s2_delta_c3_h1,
                                s2_delta_c4_h1, iter_out2_a_h1, iter_out2_b_h1, qds2_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out2_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h1);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out2_c_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(y1_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(kr_h0);
        if constexpr (phase != Fill) {
            l0c_to_ub_out2_h1(iter - 1, out2_ub_h1, out2_c_h1);
            l1_to_l0ab_iter_out1_h0(iter - 1, iter_out1_a_h0, iter_out1_b_h0, kr_h0, mqk_h0, y1_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h0);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(y1_h0);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out2_c_h1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds2_c_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds2_c_h2);
            matmul_kds_qds2_h2(iter - 1, kds2_c_h2, qds2_c_h2, kds_qds2_a_h2, kds_qds2_b_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds2_c_h2);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds2_c_h2);
            l0c_to_ub_kds_qds2_h2(iter - 1, kds2_ub_h2, kds2_c_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds2_ub_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds2_c_h2);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c4_h1);
            l0c_to_ub_4_iter2_h1(iter - 1, s2_delta_ub4_h1, s2_delta_c4_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h1);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c2_h1);
            l0c_to_ub_2_iter2_h1(iter - 1, s2_delta_ub2_h1, s2_delta_c2_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h1);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y2_a_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(m_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(v_kds2_h2);
        if constexpr (phase != Fill) {
            l1_to_l0ab_y2_h2(iter - 1, y2_a_h2, y2_b_h2, m_h2, v_kds2_h2);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(m_h2);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y2_a_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds2_h2);
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c1_h1);
            l0c_to_ub_1_iter2_h1(iter - 1, s2_delta_ub1_h1, s2_delta_c1_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h0);
            matmul_iter_out1_h0(iter - 1, out1_c_h0, s1_delta_c1_h0, s1_delta_c2_h0, s1_delta_c3_h0,
                                s1_delta_c4_h0, iter_out1_a_h0, iter_out1_b_h0, qds1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y2_a_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y2_c_h2);
            matmul_y2_h2(iter - 1, y2_c_h2, y2_a_h2, y2_b_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y2_a_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y2_c_h2);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(y2_h2);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y2_c_h2);
            l0c_to_l1_y2_h2(iter - 1, y2_h2, y2_c_h2);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(y2_h2);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y2_c_h2);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kr_h2);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c2_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(y2_h2);
        if constexpr (phase != Fill) {
            l0c_to_ub_2_iter1_h0(iter - 1, s1_delta_ub2_h0, s1_delta_c2_h0);
            l1_to_l0ab_iter_out2_h2(iter - 1, iter_out2_a_h2, iter_out2_b_h2, kr_h2, mqk_h2, y2_h2);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mqk_h1);
        }
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2_h0);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(y2_h2);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h0);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h2);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h2);
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c1_h0);
            l0c_to_ub_1_iter1_h0(iter - 1, s1_delta_ub1_h0, s1_delta_c1_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h0);
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c4_h0);
            l0c_to_ub_4_iter1_h0(iter - 1, s1_delta_ub4_h0, s1_delta_c4_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c3_h1);
            l0c_to_ub_3_iter2_h1(iter - 1, s2_delta_ub3_h1, s2_delta_c3_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h2);
            matmul_iter_out2_h2(iter - 1, out2_c_h2, s2_delta_c1_h2, s2_delta_c2_h2, s2_delta_c3_h2,
                                s2_delta_c4_h2, iter_out2_a_h2, iter_out2_b_h2, qds2_c_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out2_c_h2);
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd2_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(ki_h2);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(qdki_a_h2);
            l1_to_l0ab_qdki_h2(iter, qdki_a_h2, qdki_b_h2, qd_h2, qd2_h2, ki_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd2_h2);
        AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h2);
        if constexpr (phase != Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h2);
        }
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h2);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kdki_a_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(ki_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(kd2_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h2);
        if constexpr (phase != Drain) {
            l1_to_l0ab_kdki_h2(iter, kdki_a_h2, kdki_b_h2, kd_h2, kd2_h2, ki_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd2_h2);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h2);
        AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h2);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kdki_a_h2);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr_h1);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c3_h0);
        }
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kdki_c_h2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kdki_a_h2);
            matmul_kdki_h2(iter, kdki_c_h2, kdki_a_h2, kdki_b_h2);
        }
        if constexpr (phase != Fill) {
            l0c_to_ub_3_iter1_h0(iter - 1, s1_delta_ub3_h0, s1_delta_c3_h0);
        }
        if constexpr (phase != Drain) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kdki_a_h2);
        }
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h0);
        }
        if constexpr (phase != Drain) {
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kdki_c_h2);
        }
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub3_h0);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c1_h2);
            l0c_to_ub_1_iter2_h2(iter - 1, s2_delta_ub1_h2, s2_delta_c1_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h2);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c2_h2);
            l0c_to_ub_2_iter2_h2(iter - 1, s2_delta_ub2_h2, s2_delta_c2_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h2);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c4_h2);
            l0c_to_ub_4_iter2_h2(iter - 1, s2_delta_ub4_h2, s2_delta_c4_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h2);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c3_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(s2_h0);
        if constexpr (phase != Fill) {
            l0c_to_ub_3_iter2_h2(iter - 1, s2_delta_ub3_h2, s2_delta_c3_h2);
            l1_to_l0ab_kds_qds2_h0(iter - 1, kds_qds2_a_h0, kds_qds2_b_h0, kd_h0, qd_h0, s2_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds2_h0);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mqk_h2);
        }
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3_h2);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h0);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(s2_h0);
        if constexpr (phase == Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
        }
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kdki_c_h2);
            l0c_to_ub_kdki_h2(iter, kdki_ub_h2, kdki_c_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kdki_c_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kdki_ub_h2);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out1_c_h0);
            l0c_to_ub_out1_h0(iter - 1, out1_ub_h0, out1_c_h0);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out1_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds2_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds2_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a_h0);
            matmul_kds_qds2_h0(iter - 1, kds2_c_h0, qds2_c_h0, kds_qds2_a_h0, kds_qds2_b_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds2_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h0);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds2_c_h0);
            l0c_to_ub_kds_qds2_h0(iter - 1, kds2_ub_h0, kds2_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds2_c_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds2_ub_h0);
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE1, VtoMTE1_UBRelease>();
            Wait<PIPE_MTE1, VtoMTE1_UBRelease>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(beta_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(gamma_h2);
        if constexpr (phase != Drain) {
            l1_to_ub_gamma_h2(iter, gamma_ub_h2, beta2_ub_h2, gamma_h2, beta_h2);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(gamma_h2);
        AscendC::Mutex::Unlock<PIPE_MTE1>(beta_h2);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toV_UBReady>(beta2_ub_h2);
            syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub_h2);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(m_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(v_kds2_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y2_a_h0);
            l1_to_l0ab_y2_h0(iter - 1, y2_a_h0, y2_b_h0, m_h0, v_kds2_h0);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(m_h0);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y2_a_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds2_h0);
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out2_c_h2);
            l0c_to_ub_out2_h2(iter - 1, out2_ub_h2, out2_c_h2);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out2_c_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y2_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y2_a_h0);
            matmul_y2_h0(iter - 1, y2_c_h0, y2_a_h0, y2_b_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y2_a_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y2_c_h0);
        }
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qdki_c_h2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h2);
            matmul_qdki_h2(iter, qdki_c_h2, qdki_a_h2, qdki_b_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(qdki_a_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(qdki_c_h2);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(y2_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y2_c_h0);
            l0c_to_l1_y2_h0(iter - 1, y2_h0, y2_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y2_c_h0);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(y2_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(kr_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(y2_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h0);
            l1_to_l0ab_iter_out2_h0(iter - 1, iter_out2_a_h0, iter_out2_b_h0, kr_h0, mqk_h0, y2_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h0);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kr_h0);
        AscendC::Mutex::Unlock<PIPE_MTE1>(mqk_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(y2_h0);
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(s1_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h2);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a_h2);
            l1_to_l0ab_kds_qds1_h2(iter, kds_qds1_a_h2, kds_qds1_b_h2, kd_h2, qd_h2, s1_h2);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h2);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h2);
        AscendC::Mutex::Unlock<PIPE_MTE1>(s1_h2);
        if constexpr (phase != Drain) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(qdki_c_h2);
            l0c_to_ub_qdki_h2(iter, qdki_ub_h2, qdki_c_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(qdki_ub_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(qdki_c_h2);
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h0);
            matmul_iter_out2_h0(iter - 1, out2_c_h0, s2_delta_c1_h0, s2_delta_c2_h0, s2_delta_c3_h0,
                                s2_delta_c4_h0, iter_out2_a_h0, iter_out2_b_h0, qds2_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out2_c_h0);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c1_h0);
            l0c_to_ub_1_iter2_h0(iter - 1, s2_delta_ub1_h0, s2_delta_c1_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_h0);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c2_h0);
            l0c_to_ub_2_iter2_h0(iter - 1, s2_delta_ub2_h0, s2_delta_c2_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_h0);
        }
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds1_c_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds1_c_h2);
            matmul_kds_qds1_h2(iter, kds1_c_h2, qds1_c_h2, kds_qds1_a_h2, kds_qds1_b_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds1_c_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a_h2);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c3_h0);
            l0c_to_ub_3_iter2_h0(iter - 1, s2_delta_ub3_h0, s2_delta_c3_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h0);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out2_c_h0);
            l0c_to_ub_out2_h0(iter - 1, out2_ub_h0, out2_c_h0);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out2_c_h0);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c4_h0);
            l0c_to_ub_4_iter2_h0(iter - 1, s2_delta_ub4_h0, s2_delta_c4_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4_h0);
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, VtoMTE1_UBRelease>();
            Wait<PIPE_MTE1, VtoMTE1_UBRelease>();
            Wait<PIPE_MTE1, MTE3toMTE1_UBRelease>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(beta_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(gamma_h1);
        if constexpr (phase != Drain) {
            l1_to_ub_gamma_h1(iter, gamma_ub_h1, beta2_ub_h1, gamma_h1, beta_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(beta_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(gamma_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE1toV_UBReady>(beta2_ub_h1);
            syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd2_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h1);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(qdki_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(ki_h1);
        if constexpr (phase != Drain) {
            l1_to_l0ab_qdki_h1(iter, qdki_a_h1, qdki_b_h1, qd_h1, qd2_h1, ki_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd2_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h1);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qdki_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h1);
            matmul_qdki_h1(iter, qdki_c_h1, qdki_a_h1, qdki_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(qdki_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(qdki_a_h1);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mm1_a_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mm_h2);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(qdki_c_h1);
            l0c_to_ub_qdki_h1(iter, qdki_ub_h1, qdki_c_h1);
            l1_to_l0ab_mm1_h2(iter, mm1_a_h2, mm1_b_h2, mm_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(qdki_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm_h2);
        if constexpr (phase != Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mm1_a_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(qdki_c_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kd2_h1);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kdki_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h1);
        AscendC::Mutex::Lock<PIPE_MTE1>(ki_h1);
        if constexpr (phase != Drain) {
            l1_to_l0ab_kdki_h1(iter, kdki_a_h1, kdki_b_h1, kd_h1, kd2_h1, ki_h1);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta_h0);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kdki_a_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd2_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h1);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mm1_a_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(mm1_c_h2);
            matmul_mm1_h2(iter, mm1_c_h2, mm1_a_h2, mm1_b_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mm1_c_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mm1_a_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kdki_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kdki_a_h1);
            matmul_kdki_h1(iter, kdki_c_h1, kdki_a_h1, kdki_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kdki_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kdki_a_h1);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kdki_c_h1);
            l0c_to_ub_kdki_h1(iter, kdki_ub_h1, kdki_c_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kdki_ub_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kdki_c_h1);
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
} // namespace KdaForward::Chunk32::H3U1
