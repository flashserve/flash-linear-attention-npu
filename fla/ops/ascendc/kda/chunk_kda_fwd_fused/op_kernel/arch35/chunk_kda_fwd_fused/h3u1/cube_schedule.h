#pragma once

namespace KdaForward::Chunk32::H3U1
{
class CubeSchedule : public CubeOps<Slots>, private Slots
{
public:
    // Fill starts step 0. Steady overlaps step i with i-1. Drain retires the last step.
    enum Phase { Fill, Steady, Drain };
    template <Phase phase> __aicore__ inline void Step(int iter)
    {
        AscendC::Mutex::Lock<PIPE_FIX>(mm1_h2);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mm1_c_h2);
            l0c_to_l1_mm1(mm1_h2, mm1_c_h2);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(mm1_h2);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(mm1_c_h2);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mm2_a_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mm_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(mm1_h2);
        if constexpr (phase != Fill) {
            l1_to_l0ab_mm2(mm2_a_h2, mm2_b_h2, mmt_h2, mm_h2, mm1_h2);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mm2_a_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mmt_h2);
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm1_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(mm2_c_h2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mm2_a_h2);
            matmul_mm(mm2_c_h2, mm2_a_h2, mm2_b_h2);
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
            prefetch_d1(kds_qds1_a_h1, kd_h1, qd_h1);
            load_state_l0b(kds_qds1_b_h1, s1_h1);
            l0c_to_l1_mm2(m_h2, mm2_c_h2, mmt_h2);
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
            l0c_to_ub_bf16_pair<true>(kds1_ub_h2, kds1_c_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds1_c_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds1_ub_h2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds1_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds1_c_h1);
            matmul_kds_qds(kds1_c_h1, qds1_c_h1, kds_qds1_a_h1, kds_qds1_b_h1);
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
            l1_to_l0ab_y1(y1_a_h2, y1_b_h2, m_h2, v_kds1_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds1_h2);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y1_a_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(m_h2);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y1_c_h2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y1_a_h2);
            matmul_y(y1_c_h2, y1_a_h2, y1_b_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y1_c_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y1_a_h2);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(y1_h2);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y1_c_h2);
            l0c_to_l1_y(y1_h2, y1_c_h2);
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
            l1_to_l0ab_iter_out1(iter_out1_a_h2, iter_out1_b_h2, kr_h2, mqk_h2, y1_h2);
            l0c_to_ub_bf16_pair<true>(kds1_ub_h1, kds1_c_h1);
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
            l1_to_l0ab_mm1(mm1_a_h1, mm1_b_h1, mm_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mm1_a_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mm1_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(mm1_c_h1);
            matmul_mm(mm1_c_h1, mm1_a_h1, mm1_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mm1_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mm1_a_h1);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(mm1_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mm1_c_h1);
            l0c_to_l1_mm1(mm1_h1, mm1_c_h1);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(mm1_h1);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(mm1_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h2);
            matmul_iter_out(out1_c_h2, s1_delta_c1_h2, s1_delta_c2_h2, s1_delta_c3_h2, s1_delta_c4_h2,
                            iter_out1_a_h2, iter_out1_b_h2, qds1_c_h2);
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
            l0c_to_ub_delta(s1_delta_ub1_h2, s1_delta_c1_h2);
            l1_to_l0ab_mm2(mm2_a_h1, mm2_b_h1, mmt_h1, mm_h1, mm1_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mm2_a_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm1_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(mmt_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mm2_a_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(mm2_c_h1);
            matmul_mm(mm2_c_h1, mm2_a_h1, mm2_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mm2_a_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mm2_c_h1);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(mmt_h1);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mm2_c_h1);
            l0c_to_l1_mm2(m_h1, mm2_c_h1, mmt_h1);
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
            l0c_to_ub_bf16_pair<true>(out1_ub_h2, out1_c_h2);
        }
        if constexpr (phase != Fill) {
            l1_to_l0ab_y1(y1_a_h1, y1_b_h1, m_h1, v_kds1_h1);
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
            matmul_y(y1_c_h1, y1_a_h1, y1_b_h1);
            l0c_to_ub_delta(s1_delta_ub2_h2, s1_delta_c2_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2_h2);
        }
        if constexpr (phase == Steady) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out1_c_h2);
            l0c_to_ub_bf16_pair<true>(out1_ub_h2, out1_c_h2);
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
            l0c_to_l1_y(y1_h1, y1_c_h1);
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
            l0c_to_ub_delta(s1_delta_ub3_h2, s1_delta_c3_h2);
            l1_to_l0ab_iter_out1(iter_out1_a_h1, iter_out1_b_h1, kr_h1, mqk_h1, y1_h1);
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
            matmul_iter_out(out1_c_h1, s1_delta_c1_h1, s1_delta_c2_h1, s1_delta_c3_h1, s1_delta_c4_h1,
                            iter_out1_a_h1, iter_out1_b_h1, qds1_c_h1);
            l0c_to_ub_delta(s1_delta_ub4_h2, s1_delta_c4_h2);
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
            l1_to_l0ab_dki(kdki_a_h0, kdki_b_h0, kd_h0, kd2_h0, ki_h0);
            l0c_to_ub_delta(s1_delta_ub1_h1, s1_delta_c1_h1);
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
            l0c_to_ub_delta(s1_delta_ub2_h1, s1_delta_c2_h1);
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
            l0c_to_ub_delta(s1_delta_ub3_h1, s1_delta_c3_h1);
            matmul_dki(kdki_c_h0, kdki_a_h0, kdki_b_h0);
            l1_to_l0ab_dki(qdki_a_h0, qdki_b_h0, qd_h0, qd2_h0, ki_h0);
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
            l0c_to_ub_dki(kdki_ub_h0, kdki_c_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kdki_ub_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kdki_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c4_h1);
            l0c_to_ub_delta(s1_delta_ub4_h1, s1_delta_c4_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h1);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out1_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qdki_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h0);
            matmul_dki(qdki_c_h0, qdki_a_h0, qdki_b_h0);
            l0c_to_ub_bf16_pair<true>(out1_ub_h1, out1_c_h1);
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
            prefetch_d1(kds_qds1_a_h0, kd_h0, qd_h0);
            load_state_l0b(kds_qds1_b_h0, s1_h0);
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
            l0c_to_ub_dki(qdki_ub_h0, qdki_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(qdki_c_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(qdki_ub_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds1_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds1_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h0);
            matmul_kds_qds(kds1_c_h0, qds1_c_h0, kds_qds1_a_h0, kds_qds1_b_h0);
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
            l1_to_ub_gamma(gamma_ub_h0, beta2_ub_h0, gamma_h0, beta_h0);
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
            prefetch_d2(kds_qds2_a_h1, kd_h1, qd_h1);
            load_state_l0b(kds_qds2_b_h1, s2_h1);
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
            matmul_kds_qds(kds2_c_h1, qds2_c_h1, kds_qds2_a_h1, kds_qds2_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds2_c_h1);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds1_c_h0);
            l0c_to_ub_bf16_pair<true>(kds1_ub_h0, kds1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds1_c_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds1_ub_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(qd_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(s2_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(kd_h2);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h2);
            prefetch_d2(kds_qds2_a_h2, kd_h2, qd_h2);
            load_state_l0b(kds_qds2_b_h2, s2_h2);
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
            l0c_to_ub_bf16_pair<true>(kds2_ub_h1, kds2_c_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds2_ub_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds2_c_h1);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mm1_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(mm_h0);
        if constexpr (phase != Fill) {
            l1_to_l0ab_mm1(mm1_a_h0, mm1_b_h0, mm_h0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mm1_a_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(mm_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mm1_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(mm1_c_h0);
            matmul_mm(mm1_c_h0, mm1_a_h0, mm1_b_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mm1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mm1_a_h0);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(mm1_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(mm1_c_h0);
            l0c_to_l1_mm1(mm1_h0, mm1_c_h0);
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
            l1_to_l0ab_mm2(mm2_a_h0, mm2_b_h0, mmt_h0, mm_h0, mm1_h0);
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
            matmul_mm(mm2_c_h0, mm2_a_h0, mm2_b_h0);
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
            l0c_to_l1_mm2(m_h0, mm2_c_h0, mmt_h0);
            l1_to_l0ab_y2(y2_a_h1, y2_b_h1, m_h1, v_kds2_h1);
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
            matmul_y(y2_c_h1, y2_a_h1, y2_b_h1);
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
            l1_to_l0ab_y1(y1_a_h0, y1_b_h0, m_h0, v_kds1_h0);
            l0c_to_l1_y(y2_h1, y2_c_h1);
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
            matmul_y(y1_c_h0, y1_a_h0, y1_b_h0);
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
            l1_to_l0ab_iter_out2(iter_out2_a_h1, iter_out2_b_h1, kr_h1, mqk_h1, y2_h1);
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
            l0c_to_l1_y(y1_h0, y1_c_h0);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(y1_h0);
        if constexpr (phase != Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y1_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h1);
            matmul_iter_out(out2_c_h1, s2_delta_c1_h1, s2_delta_c2_h1, s2_delta_c3_h1, s2_delta_c4_h1,
                            iter_out2_a_h1, iter_out2_b_h1, qds2_c_h1);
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
            l0c_to_ub_bf16_pair<true>(out2_ub_h1, out2_c_h1);
            l1_to_l0ab_iter_out1(iter_out1_a_h0, iter_out1_b_h0, kr_h0, mqk_h0, y1_h0);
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
            matmul_kds_qds(kds2_c_h2, qds2_c_h2, kds_qds2_a_h2, kds_qds2_b_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds2_c_h2);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds2_c_h2);
            l0c_to_ub_bf16_pair<true>(kds2_ub_h2, kds2_c_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kds2_ub_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds2_c_h2);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c4_h1);
            l0c_to_ub_delta(s2_delta_ub4_h1, s2_delta_c4_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h1);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c2_h1);
            l0c_to_ub_delta(s2_delta_ub2_h1, s2_delta_c2_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h1);
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y2_a_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(m_h2);
        AscendC::Mutex::Lock<PIPE_MTE1>(v_kds2_h2);
        if constexpr (phase != Fill) {
            l1_to_l0ab_y2(y2_a_h2, y2_b_h2, m_h2, v_kds2_h2);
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
            l0c_to_ub_delta(s2_delta_ub1_h1, s2_delta_c1_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2_h0);
            matmul_iter_out(out1_c_h0, s1_delta_c1_h0, s1_delta_c2_h0, s1_delta_c3_h0, s1_delta_c4_h0,
                            iter_out1_a_h0, iter_out1_b_h0, qds1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out1_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y2_a_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y2_c_h2);
            matmul_y(y2_c_h2, y2_a_h2, y2_b_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y2_a_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y2_c_h2);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(y2_h2);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y2_c_h2);
            l0c_to_l1_y(y2_h2, y2_c_h2);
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
            l0c_to_ub_delta(s1_delta_ub2_h0, s1_delta_c2_h0);
            l1_to_l0ab_iter_out2(iter_out2_a_h2, iter_out2_b_h2, kr_h2, mqk_h2, y2_h2);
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
            l0c_to_ub_delta(s1_delta_ub1_h0, s1_delta_c1_h0);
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
            l0c_to_ub_delta(s1_delta_ub4_h0, s1_delta_c4_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4_h0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c3_h1);
            l0c_to_ub_delta(s2_delta_ub3_h1, s2_delta_c3_h1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h1);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h2);
            matmul_iter_out(out2_c_h2, s2_delta_c1_h2, s2_delta_c2_h2, s2_delta_c3_h2, s2_delta_c4_h2,
                            iter_out2_a_h2, iter_out2_b_h2, qds2_c_h2);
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
            l1_to_l0ab_dki(qdki_a_h2, qdki_b_h2, qd_h2, qd2_h2, ki_h2);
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
            l1_to_l0ab_dki(kdki_a_h2, kdki_b_h2, kd_h2, kd2_h2, ki_h2);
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
            matmul_dki(kdki_c_h2, kdki_a_h2, kdki_b_h2);
        }
        if constexpr (phase != Fill) {
            l0c_to_ub_delta(s1_delta_ub3_h0, s1_delta_c3_h0);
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
            l0c_to_ub_delta(s2_delta_ub1_h2, s2_delta_c1_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h2);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c2_h2);
            l0c_to_ub_delta(s2_delta_ub2_h2, s2_delta_c2_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h2);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c4_h2);
            l0c_to_ub_delta(s2_delta_ub4_h2, s2_delta_c4_h2);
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
            l0c_to_ub_delta(s2_delta_ub3_h2, s2_delta_c3_h2);
            prefetch_d2(kds_qds2_a_h0, kd_h0, qd_h0);
            load_state_l0b(kds_qds2_b_h0, s2_h0);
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
            l0c_to_ub_dki(kdki_ub_h2, kdki_c_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kdki_c_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(kdki_ub_h2);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out1_c_h0);
            l0c_to_ub_bf16_pair<true>(out1_ub_h0, out1_c_h0);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out1_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds2_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds2_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a_h0);
            matmul_kds_qds(kds2_c_h0, qds2_c_h0, kds_qds2_a_h0, kds_qds2_b_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds2_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a_h0);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds2_c_h0);
            l0c_to_ub_bf16_pair<true>(kds2_ub_h0, kds2_c_h0);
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
            l1_to_ub_gamma(gamma_ub_h2, beta2_ub_h2, gamma_h2, beta_h2);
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
            l1_to_l0ab_y2(y2_a_h0, y2_b_h0, m_h0, v_kds2_h0);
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
            l0c_to_ub_bf16_pair<true>(out2_ub_h2, out2_c_h2);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out2_c_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y2_c_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y2_a_h0);
            matmul_y(y2_c_h0, y2_a_h0, y2_b_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y2_a_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y2_c_h0);
        }
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qdki_c_h2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h2);
            matmul_dki(qdki_c_h2, qdki_a_h2, qdki_b_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(qdki_a_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(qdki_c_h2);
        }
        AscendC::Mutex::Lock<PIPE_FIX>(y2_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y2_c_h0);
            l0c_to_l1_y(y2_h0, y2_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y2_c_h0);
        }
        AscendC::Mutex::Unlock<PIPE_FIX>(y2_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(kr_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(y2_h0);
        AscendC::Mutex::Lock<PIPE_MTE1>(mqk_h0);
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h0);
            l1_to_l0ab_iter_out2(iter_out2_a_h0, iter_out2_b_h0, kr_h0, mqk_h0, y2_h0);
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
            prefetch_d1(kds_qds1_a_h2, kd_h2, qd_h2);
            load_state_l0b(kds_qds1_b_h2, s1_h2);
            syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h2);
        AscendC::Mutex::Unlock<PIPE_MTE1>(kd_h2);
        AscendC::Mutex::Unlock<PIPE_MTE1>(s1_h2);
        if constexpr (phase != Drain) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(qdki_c_h2);
            l0c_to_ub_dki(qdki_ub_h2, qdki_c_h2);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(qdki_ub_h2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(qdki_c_h2);
        }
        if constexpr (phase != Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a_h0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4_h0);
            matmul_iter_out(out2_c_h0, s2_delta_c1_h0, s2_delta_c2_h0, s2_delta_c3_h0, s2_delta_c4_h0,
                            iter_out2_a_h0, iter_out2_b_h0, qds2_c_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a_h0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out2_c_h0);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c1_h0);
            l0c_to_ub_delta(s2_delta_ub1_h0, s2_delta_c1_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_h0);
            Wait<PIPE_FIX, VtoFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c2_h0);
            l0c_to_ub_delta(s2_delta_ub2_h0, s2_delta_c2_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_h0);
        }
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds1_c_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds1_c_h2);
            matmul_kds_qds(kds1_c_h2, qds1_c_h2, kds_qds1_a_h2, kds_qds1_b_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds1_c_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a_h2);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c3_h0);
            l0c_to_ub_delta(s2_delta_ub3_h0, s2_delta_c3_h0);
            syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3_h0);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out2_c_h0);
            l0c_to_ub_bf16_pair<true>(out2_ub_h0, out2_c_h0);
            syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub_h0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out2_c_h0);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c4_h0);
            l0c_to_ub_delta(s2_delta_ub4_h0, s2_delta_c4_h0);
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
            l1_to_ub_gamma(gamma_ub_h1, beta2_ub_h1, gamma_h1, beta_h1);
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
            l1_to_l0ab_dki(qdki_a_h1, qdki_b_h1, qd_h1, qd2_h1, ki_h1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(qd2_h1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(ki_h1);
        if constexpr (phase != Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qdki_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(qdki_a_h1);
            matmul_dki(qdki_c_h1, qdki_a_h1, qdki_b_h1);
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
            l0c_to_ub_dki(qdki_ub_h1, qdki_c_h1);
            l1_to_l0ab_mm1(mm1_a_h2, mm1_b_h2, mm_h2);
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
            l1_to_l0ab_dki(kdki_a_h1, kdki_b_h1, kd_h1, kd2_h1, ki_h1);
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
            matmul_mm(mm1_c_h2, mm1_a_h2, mm1_b_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(mm1_c_h2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mm1_a_h2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kdki_c_h1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kdki_a_h1);
            matmul_dki(kdki_c_h1, kdki_a_h1, kdki_b_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kdki_c_h1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kdki_a_h1);
            Wait<PIPE_FIX, MTE3toFIX_UBRelease>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kdki_c_h1);
            l0c_to_ub_dki(kdki_ub_h1, kdki_c_h1);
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
