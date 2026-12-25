#pragma once

namespace KdaForward::Chunk32::H3U1
{
class VectorSchedule : public VectorOps<Slots>, private Slots
{
public:
    int steps;
    // One Q/K/G/beta slot rotates from head 2 to head 1 to head 0.
    ResidentHead<Slots> kdaImp0, kdaImp1, kdaImp2;

    // Fill starts step 0. Steady overlaps step i with i-1. Drain retires the last step.
    enum Phase { Fill, Steady, Drain };
    template <Phase phase> __aicore__ inline void Step(int iter)
    {
        AscendC::Mutex::Lock<PIPE_MTE3>(s1_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(ss1_ub_h0);
        if constexpr (phase != Fill) {
            ub_to_l1_state<0, true>(kdaImp0, iter - 1, s1_h0, s1_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(s1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(ss1_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kds1_ub_h2);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1_h0);
        }
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(m1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(m1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(m_ub_h1);
        if constexpr (phase != Fill) {
            vec_tril_inv(kdaImp1, m_ub_h1, l_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(m_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(v_kds1_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(kds1_ub_h2);
        if constexpr (phase != Fill) {
            vec_v_kds<1, 0>(kdaImp2, v_kds1_ub_h2, kds1_ub_h2, beta2_ub_h2);
            kdaImp1.load_v<0>((iter - 1) * 2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(kds1_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(v_kds1_ub_h2);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(m_ub_h1);
        if constexpr (phase != Fill) {
            ub_to_l1_mm(kdaImp1, mm_h1, m_ub_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(m_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(v_kds1_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(kd2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(qn_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kd_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(ki_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(qd2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kr_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(qd_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma2_pre_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kn_ub_h0);
        if constexpr (phase != Fill) {
            vec_prepare_qdkd_kikr<0>(kdaImp0, qd_ub_h0, kd_ub_h0, kd2_ub_h0, qd2_ub_h0, ki_ub_h0, kr_ub_h0,
                                     gamma_pre_ub_h0, qn_ub_h0, kn_ub_h0);
            if (iter < steps) {
                kdaImp2.Prefetch<0>(iter);
            }
            ub_to_l1_v_kds(kdaImp2, v_kds1_h2, v_kds1_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_pre_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(ki_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(qd2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(qn_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kd2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds1_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(kr_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(qd_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds1_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(kd_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kn_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub1_h2);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kds1_ub_h1);
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(v_kds1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kds1_ub_h1);
        if constexpr (phase != Fill) {
            vec_v_kds<1, 0>(kdaImp1, v_kds1_ub_h1, kds1_ub_h1, beta2_ub_h1);
            kdaImp0.load_v<0>((iter - 1) * 2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kds1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(v_kds1_ub_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub2_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(mqk_ub_h1);
        if constexpr (phase != Fill) {
            ub_to_l1_mqk(kdaImp1, mqk_h1, mqk_ub_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mqk_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(mqk_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(v_kds1_ub_h1);
        if constexpr (phase != Fill) {
            ub_to_l1_v_kds(kdaImp1, v_kds1_h1, v_kds1_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds1_ub_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out1_ub_h2);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds1_h1);
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(kd_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(kd2_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(qd_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(qd2_ub_h0);
        if constexpr (phase != Fill) {
            ub_to_l1_qdkd(kdaImp0, qd_h0, kd_h0, kd2_h0, qd2_h0, qd_ub_h0, kd_ub_h0, kd2_ub_h0, qd2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(qd2_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kdki_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(qd_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(kd_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd2_h0);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(kd2_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd_h0);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub3_h2);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd2_h0);
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase == Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(kr_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub2_h2);
        AscendC::Mutex::Lock<PIPE_MTE3>(ki_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(fp_s1_h2);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h2);
        AscendC::Mutex::Lock<PIPE_MTE3>(gamma_pre_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(beta_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub1_h2);
        AscendC::Mutex::Lock<PIPE_V>(ss1_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_h2);
        if constexpr (phase == Steady) {
            vec_iter<0, 0, 0>(kdaImp2, s2_partial_ub_h2, s1_delta_ub1_h2, s1_delta_ub2_h2, gamma_ub_h2);
            Wait<PIPE_V, FIXtoV_UBReady>();
            vec_iter<0, 0, 1>(kdaImp2, s2_partial_ub_h2, s1_delta_ub1_h2, s1_delta_ub2_h2, gamma_ub_h2);
        }
        if constexpr (phase == Drain) {
            vec_iter<0, 0>(kdaImp2, s2_partial_ub_h2, s1_delta_ub1_h2, s1_delta_ub2_h2, gamma_ub_h2);
        }
        if constexpr (phase != Fill) {
            ub_to_l1_kikr(kdaImp0, ki_h0, kr_h0, gamma_h0, beta_h0, ki_ub_h0, kr_ub_h0, gamma_pre_ub_h0, beta_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(gamma_pre_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(ki_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(ss1_ub_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kr_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s2_partial_ub_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(kr_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_UBRelease>(gamma_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(ki_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub1_h1);
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub3_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub1_h2);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub2_h2);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s2_partial_h2);
        AscendC::Mutex::Unlock<PIPE_MTE3>(beta_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub4_h2);
            Wait<PIPE_MTE3, FIXtoMTE3_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(out1_ub_h2);
        if constexpr (phase != Fill) {
            ub_to_gm_out(kdaImp2, iter - 1, out1_ub_h2, 0);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out2_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(out1_ub_h2);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub4_h2);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub3_h2);
        AscendC::Mutex::Lock<PIPE_V>(fp_s2_partial_h2);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_h2);
        if constexpr (phase != Fill) {
            vec_iter<1, 0>(kdaImp2, s2_ub_h2, s1_delta_ub3_h2, s1_delta_ub4_h2, gamma_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s2_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub4_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub4_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fp_s2_h2);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub3_h2);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, MTE1toV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase == Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub1_h1);
        AscendC::Mutex::Lock<PIPE_V>(ss1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(fp_s1_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub2_h1);
        if constexpr (phase == Steady) {
            vec_iter<0, 0, 0>(kdaImp1, s2_partial_ub_h1, s1_delta_ub1_h1, s1_delta_ub2_h1, gamma_ub_h1);
            Wait<PIPE_V, FIXtoV_UBReady>();
            vec_iter<0, 0, 1>(kdaImp1, s2_partial_ub_h1, s1_delta_ub1_h1, s1_delta_ub2_h1, gamma_ub_h1);
        }
        if constexpr (phase == Drain) {
            vec_iter<0, 0>(kdaImp1, s2_partial_ub_h1, s1_delta_ub1_h1, s1_delta_ub2_h1, gamma_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub1_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub2_h1);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s2_partial_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(out1_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s2_partial_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(ss1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(qdki_ub_h0);
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(ss2_ub_h2);
        AscendC::Mutex::Lock<PIPE_MTE3>(s2_ub_h2);
        if constexpr (phase != Fill) {
            ub_to_l1_state<2, false>(kdaImp2, iter - 1, s2_h2, s2_ub_h2);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(ss2_ub_h2);
        AscendC::Mutex::Unlock<PIPE_MTE3>(s2_ub_h2);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub3_h1);
        AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub4_h1);
        AscendC::Mutex::Lock<PIPE_V>(fp_s2_partial_h1);
        if constexpr (phase != Fill) {
            vec_iter<1, 0>(kdaImp1, s2_ub_h1, s1_delta_ub3_h1, s1_delta_ub4_h1, gamma_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s2_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(kds2_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub4_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub3_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, FIXtoMTE3_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(out1_ub_h1);
        if constexpr (phase != Fill) {
            ub_to_gm_out(kdaImp1, iter - 1, out1_ub_h1, 0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(out1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(beta1_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(kn1_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(qn1_ub_h2);
        if constexpr (phase != Drain) {
            vec_prepare_g<0>(kdaImp2, iter, gamma1_pre_ub_h2, beta1_ub_h2, qn1_ub_h2, kn1_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(kn1_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(qn1_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(gamma1_pre_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(beta1_ub_h2);
        if constexpr (phase == Steady) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(ss2_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(s2_ub_h1);
        if constexpr (phase != Fill) {
            ub_to_l1_state<1, false>(kdaImp1, iter - 1, s2_h1, s2_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(ss2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(s2_ub_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2_h1);
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, MTE1toV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(kdki_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(mqk_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(qdki_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h0);
        if constexpr (phase != Fill) {
            vec_tril(kdaImp0, mqk_ub_h0, l_ub_h0, kdki_ub_h0, qdki_ub_h0, beta2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(qdki_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kdki_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(mqk_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(kds1_ub_h0);
        }
        AscendC::Mutex::Lock<PIPE_V>(m1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(m_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(m1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h0);
        if constexpr (phase != Fill) {
            vec_tril_inv(kdaImp0, m_ub_h0, l_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(kds2_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(m_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(m_ub_h0);
        if constexpr (phase != Fill) {
            ub_to_l1_mm(kdaImp0, mm_h0, m_ub_h0);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(m_ub_h0);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(v_kds2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kds2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h1);
        if constexpr (phase != Fill) {
            vec_v_kds<1, 1>(kdaImp1, v_kds2_ub_h1, kds2_ub_h1, beta2_ub_h1);
            kdaImp2.load_v<1>((iter - 1) * 2 + 1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kds2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(v_kds2_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(v_kds2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kds1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(v_kds1_ub_h0);
        if constexpr (phase != Fill) {
            vec_v_kds<0, 0>(kdaImp0, v_kds1_ub_h0, kds1_ub_h0, beta2_ub_h0);
            if (iter < steps) {
                kdaImp2.load_v<0>(iter * 2);
            }
            ub_to_l1_v_kds(kdaImp1, v_kds2_h1, v_kds2_ub_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(v_kds1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kds1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(qn1_ub_h2);
        AscendC::Mutex::Lock<PIPE_MTE3>(v_kds1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kn1_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(beta1_ub_h2);
        if constexpr (phase != Fill) {
            ub_to_l1_v_kds(kdaImp0, v_kds1_h0, v_kds1_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(kn_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(beta_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(qn_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(gamma2_pre_ub_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds1_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds1_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(mqk_ub_h0);
        if constexpr (phase != Fill) {
            ub_to_l1_mqk(kdaImp0, mqk_h0, mqk_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(mqk_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mqk_h0);
        }
        AscendC::Mutex::Lock<PIPE_V>(ki_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(qn_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(kr_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(kd2_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(kd_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(qd_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(qd2_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(kn_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(gamma2_pre_ub_h2);
        if constexpr (phase != Drain) {
            vec_prepare_qdkd_kikr<0>(kdaImp2, qd_ub_h2, kd_ub_h2, kd2_ub_h2, qd2_ub_h2, ki_ub_h2, kr_ub_h2,
                                     gamma_pre_ub_h2, qn_ub_h2, kn_ub_h2);
            kdaImp1.Prefetch<0>(iter);
        }
        AscendC::Mutex::Unlock<PIPE_V>(ki_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(qd_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(kd_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_pre_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(kn_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(qn_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(kd2_ub_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(qd2_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(kr_ub_h2);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, FIXtoMTE3_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(out2_ub_h1);
        if constexpr (phase != Fill) {
            ub_to_gm_out(kdaImp1, iter - 1, out2_ub_h1, 1);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub4_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(out2_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(kds2_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(v_kds2_ub_h2);
        if constexpr (phase != Fill) {
            vec_v_kds<1, 1>(kdaImp2, v_kds2_ub_h2, kds2_ub_h2, beta2_ub_h2);
            kdaImp0.load_v<1>((iter - 1) * 2 + 1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(v_kds2_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(kds2_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub1_h1);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta2_ub_h2);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(v_kds2_ub_h2);
        if constexpr (phase != Fill) {
            ub_to_l1_v_kds(kdaImp2, v_kds2_h2, v_kds2_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds2_ub_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2_h2);
        }
        if constexpr (phase == Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(fp_s2_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub1_h1);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub2_h1);
        AscendC::Mutex::Lock<PIPE_V>(ss2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h1);
        if constexpr (phase == Steady) {
            vec_iter<0, 1, 1>(kdaImp1, s1_partial_ub_h1, s2_delta_ub1_h1, s2_delta_ub2_h1, gamma_ub_h1);
            Wait<PIPE_V, FIXtoV_UBReady>();
            vec_iter<0, 1, 0>(kdaImp1, s1_partial_ub_h1, s2_delta_ub1_h1, s2_delta_ub2_h1, gamma_ub_h1);
        }
        if constexpr (phase == Drain) {
            vec_iter<0, 1>(kdaImp1, s1_partial_ub_h1, s2_delta_ub1_h1, s2_delta_ub2_h1, gamma_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub1_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub2_h1);
        AscendC::Mutex::Unlock<PIPE_V>(ss2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_partial_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub2_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub1_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_partial_ub_h1);
        if constexpr (phase == Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(ki_ub_h2);
        AscendC::Mutex::Lock<PIPE_MTE3>(beta_ub_h2);
        AscendC::Mutex::Lock<PIPE_MTE3>(gamma_pre_ub_h2);
        AscendC::Mutex::Lock<PIPE_MTE3>(kr_ub_h2);
        if constexpr (phase != Drain) {
            ub_to_l1_kikr(kdaImp2, ki_h2, kr_h2, gamma_h2, beta_h2, ki_ub_h2, kr_ub_h2, gamma_pre_ub_h2, beta_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(kr_ub_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub3_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(beta_ub_h2);
        AscendC::Mutex::Unlock<PIPE_MTE3>(ki_ub_h2);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kdki_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(gamma_pre_ub_h2);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(ki_h2);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta_h2);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma_h2);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kr_h2);
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        if constexpr (phase == Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, MTE1toV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(fp_s1_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(qd_ub_h2);
        AscendC::Mutex::Lock<PIPE_MTE3>(qd2_ub_h2);
        AscendC::Mutex::Lock<PIPE_MTE3>(kd_ub_h2);
        AscendC::Mutex::Lock<PIPE_MTE3>(kd2_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(ss1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub1_h0);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub2_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_h0);
        if constexpr (phase == Steady) {
            vec_iter<0, 0, 1>(kdaImp0, s2_partial_ub_h0, s1_delta_ub1_h0, s1_delta_ub2_h0, gamma_ub_h0);
            Wait<PIPE_V, FIXtoV_UBReady>();
            vec_iter<0, 0, 0>(kdaImp0, s2_partial_ub_h0, s1_delta_ub1_h0, s1_delta_ub2_h0, gamma_ub_h0);
        }
        if constexpr (phase != Drain) {
            ub_to_l1_qdkd(kdaImp2, qd_h2, kd_h2, kd2_h2, qd2_h2, qd_ub_h2, kd_ub_h2, kd2_ub_h2, qd2_ub_h2);
        }
        if constexpr (phase == Drain) {
            vec_iter<0, 0>(kdaImp0, s2_partial_ub_h0, s1_delta_ub1_h0, s1_delta_ub2_h0, gamma_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fp_s2_partial_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub4_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(qd_ub_h2);
        AscendC::Mutex::Unlock<PIPE_MTE3>(qd2_ub_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub3_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(kd_ub_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub2_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(kd2_ub_h2);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd2_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_partial_ub_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(ss1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub2_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub1_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd2_h2);
        }
        AscendC::Mutex::Lock<PIPE_V>(qn1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kn1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(beta1_ub_h1);
        if constexpr (phase != Drain) {
            vec_prepare_g<0>(kdaImp1, iter, gamma1_pre_ub_h1, beta1_ub_h1, qn1_ub_h1, kn1_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(qn1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(beta1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(gamma1_pre_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kn1_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(fp_s1_partial_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub4_h1);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub3_h1);
        AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_h1);
        if constexpr (phase != Fill) {
            vec_iter<1, 1>(kdaImp1, s1_partial_ub_h1, s2_delta_ub3_h1, s2_delta_ub4_h1, gamma_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub3_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub4_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub3_h2);
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub1_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_h1);
        if constexpr (phase == Fill) {
            kdaImp1.PackInitial(Slots::addrUB[s1_ub_h1] * 512);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub4_h0);
        AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub3_h0);
        AscendC::Mutex::Lock<PIPE_V>(fp_s2_partial_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h0);
        if constexpr (phase != Fill) {
            vec_iter<1, 0>(kdaImp0, s2_ub_h0, s1_delta_ub3_h0, s1_delta_ub4_h0, gamma_ub_h0);
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub4_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub3_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub4_h0);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s2_h0);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(out1_ub_h0);
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(s2_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(ss2_ub_h0);
        if constexpr (phase != Fill) {
            ub_to_l1_state<0, false>(kdaImp0, iter - 1, s2_h0, s2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(ss2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(s2_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2_h0);
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase == Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub2_h2);
        AscendC::Mutex::Lock<PIPE_V>(ss2_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(fp_s2_h2);
        AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub1_h2);
        if constexpr (phase == Steady) {
            vec_iter<0, 1, 0>(kdaImp2, s1_partial_ub_h2, s2_delta_ub1_h2, s2_delta_ub2_h2, gamma_ub_h2);
            Wait<PIPE_V, FIXtoV_UBReady>();
            vec_iter<0, 1, 1>(kdaImp2, s1_partial_ub_h2, s2_delta_ub1_h2, s2_delta_ub2_h2, gamma_ub_h2);
        }
        if constexpr (phase == Drain) {
            vec_iter<0, 1>(kdaImp2, s1_partial_ub_h2, s2_delta_ub1_h2, s2_delta_ub2_h2, gamma_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub1_h2);
        AscendC::Mutex::Unlock<PIPE_V>(ss2_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub2_h2);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_partial_h2);
        AscendC::Mutex::Unlock<PIPE_V>(s1_partial_ub_h2);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub3_h2);
        AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(fp_s1_partial_h2);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub4_h2);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h2);
        if constexpr (phase != Fill) {
            vec_iter<1, 1>(kdaImp2, s1_partial_ub_h2, s2_delta_ub3_h2, s2_delta_ub4_h2, gamma_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub4_h2);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub_h2);
        }
        if constexpr (phase == Fill) {
            kdaImp2.PackInitial(Slots::addrUB[s1_ub_h2] * 512);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_h2);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub3_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(kds2_ub_h0);
            Wait<PIPE_MTE3, FIXtoMTE3_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(out1_ub_h0);
        if constexpr (phase != Fill) {
            ub_to_gm_out(kdaImp0, iter - 1, out1_ub_h0, 0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(out1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(qn1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(beta1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kn1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(gamma2_pre_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(beta_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(qn_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kn_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kds2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(v_kds2_ub_h0);
        if constexpr (phase != Fill) {
            vec_v_kds<0, 1>(kdaImp0, v_kds2_ub_h0, kds2_ub_h0, beta2_ub_h0);
            if (iter < steps) {
                kdaImp1.load_v<1>(iter * 2 + 1);
            }
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(v_kds2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kds2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(kr_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(qd_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(qn_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(ki_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kn_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(gamma2_pre_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kd2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kd_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(qd2_ub_h1);
        if constexpr (phase != Drain) {
            vec_prepare_qdkd_kikr<0>(kdaImp1, qd_ub_h1, kd_ub_h1, kd2_ub_h1, qd2_ub_h1, ki_ub_h1, kr_ub_h1,
                                     gamma_pre_ub_h1, qn_ub_h1, kn_ub_h1);
            kdaImp0.Prefetch<0>(iter);
        }
        AscendC::Mutex::Unlock<PIPE_V>(qd2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kn_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kr_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_pre_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(ki_ub_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub2_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(qn_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(qd_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kd2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kd_ub_h1);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        if constexpr (phase == Steady) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(v_kds2_ub_h0);
        if constexpr (phase != Fill) {
            ub_to_l1_v_kds(kdaImp0, v_kds2_h0, v_kds2_ub_h0);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds2_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out2_ub_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(ss1_ub_h2);
        AscendC::Mutex::Lock<PIPE_MTE3>(s1_ub_h2);
        if constexpr (phase != Drain) {
            ub_to_l1_state<2, true>(kdaImp2, iter, s1_h2, s1_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(ss1_ub_h2);
        AscendC::Mutex::Unlock<PIPE_MTE3>(s1_ub_h2);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(qdki_ub_h2);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1_h2);
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, FIXtoMTE3_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(out2_ub_h2);
        if constexpr (phase != Fill) {
            ub_to_gm_out(kdaImp2, iter - 1, out2_ub_h2, 1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(out2_ub_h2);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub1_h0);
        }
        if constexpr (phase == Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase != Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, MTE1toV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(kdki_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(mqk_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(qdki_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h2);
        if constexpr (phase != Drain) {
            vec_tril(kdaImp2, mqk_ub_h2, l_ub_h2, kdki_ub_h2, qdki_ub_h2, beta2_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(mqk_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(qdki_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(kdki_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h2);
        if constexpr (phase != Drain) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        if constexpr (phase == Fill) {
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
            Wait<PIPE_MTE3, MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(qd2_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(kd_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(qd_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(kd2_ub_h1);
        if constexpr (phase != Drain) {
            ub_to_l1_qdkd(kdaImp1, qd_h1, kd_h1, kd2_h1, qd2_h1, qd_ub_h1, kd_ub_h1, kd2_ub_h1, qd2_ub_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(kd2_ub_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd_h1);
        }
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub3_h0);
        }
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd2_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(kd_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(qd2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(qd_ub_h1);
        if constexpr (phase == Drain) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(fp_s2_h0);
        AscendC::Mutex::Lock<PIPE_V>(ss2_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub2_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub1_h0);
        AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_h0);
        if constexpr (phase == Steady) {
            vec_iter<0, 1, 0>(kdaImp0, s1_partial_ub_h0, s2_delta_ub1_h0, s2_delta_ub2_h0, gamma_ub_h0);
            Wait<PIPE_V, FIXtoV_UBReady>();
            vec_iter<0, 1, 1>(kdaImp0, s1_partial_ub_h0, s2_delta_ub1_h0, s2_delta_ub2_h0, gamma_ub_h0);
        }
        if constexpr (phase == Drain) {
            vec_iter<0, 1>(kdaImp0, s1_partial_ub_h0, s2_delta_ub1_h0, s2_delta_ub2_h0, gamma_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_partial_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub2_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub1_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(qdki_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(ss2_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_partial_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(kr_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(ki_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(beta_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(gamma_pre_ub_h1);
        if constexpr (phase != Drain) {
            ub_to_l1_kikr(kdaImp1, ki_h1, kr_h1, gamma_h1, beta_h1, ki_ub_h1, kr_ub_h1, gamma_pre_ub_h1, beta_ub_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta_h1);
        }
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out2_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(kr_ub_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub4_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(beta_ub_h1);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(ki_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kr_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(gamma_pre_ub_h1);
        AscendC::Mutex::Unlock<PIPE_MTE3>(ki_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(m1_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(m_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(m1_ub_h2);
        if constexpr (phase != Drain) {
            vec_tril_inv(kdaImp2, m_ub_h2, l_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(m_ub_h2);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, FIXtoMTE3_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(out2_ub_h0);
        if constexpr (phase != Fill) {
            ub_to_gm_out(kdaImp0, iter - 1, out2_ub_h0, 1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(out2_ub_h0);
        if constexpr (phase != Fill) {
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(fp_s1_partial_h0);
        AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub4_h0);
        AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub3_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma_ub_h0);
        if constexpr (phase != Fill) {
            vec_iter<1, 1>(kdaImp0, s1_partial_ub_h0, s2_delta_ub3_h0, s2_delta_ub4_h0, gamma_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub3_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub4_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta2_ub_h1);
        }
        if constexpr (phase == Fill) {
            kdaImp0.PackInitial(Slots::addrUB[s1_ub_h0] * 512);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(m_ub_h2);
        if constexpr (phase != Drain) {
            ub_to_l1_mm(kdaImp2, mm_h2, m_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(m_ub_h2);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_UBRelease>(gamma_ub_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(ss1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kn1_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(s1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(beta1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(qn1_ub_h0);
        if constexpr (phase != Drain) {
            vec_prepare_g<0>(kdaImp0, iter, gamma1_pre_ub_h0, beta1_ub_h0, qn1_ub_h0, kn1_ub_h0);
            ub_to_l1_state<1, true>(kdaImp1, iter, s1_h1, s1_ub_h1);
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kdki_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(s1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(beta1_ub_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(kn1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(gamma1_pre_ub_h0);
        AscendC::Mutex::Unlock<PIPE_MTE3>(ss1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(qn1_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(mqk_ub_h2);
        if constexpr (phase != Drain) {
            ub_to_l1_mqk(kdaImp2, mqk_h2, mqk_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(mqk_ub_h2);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mqk_h2);
        }
        AscendC::Mutex::Lock<PIPE_V>(kn1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(beta1_ub_h0);
        AscendC::Mutex::Lock<PIPE_V>(qn1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(beta_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(gamma2_pre_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(kn_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(qn_ub_h0);
        if constexpr (phase != Drain) {
            Wait<PIPE_V, MTE1toV_UBReady>();
            Wait<PIPE_V, MTE1toV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
            Wait<PIPE_V, FIXtoV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_V>(qdki_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(l_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(kdki_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(beta2_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(mqk_ub_h1);
        if constexpr (phase != Drain) {
            vec_tril(kdaImp1, mqk_ub_h1, l_ub_h1, kdki_ub_h1, qdki_ub_h1, beta2_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(qdki_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kdki_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(mqk_ub_h1);
    }
    __aicore__ inline void RunPairs(int count)
    {
        steps = count;
        kdaImp0.InitState();
        kdaImp1.InitState();
        kdaImp2.InitState();
        if (count) {
            syncCV.Init();

            kdaImp2.Prefetch<0>(0);
            kdaImp2.load_v<0>(0);
            kdaImp1.load_v<1>(1);

            Step<Fill>(0);
            for (int i = 1; i < count; ++i) {
                Step<Steady>(i);
            }
            Step<Drain>(count);
            syncCV.Finalize();
        }
        kdaImp0.StoreState();
        kdaImp1.StoreState();
        kdaImp2.StoreState();
    }
};
} // namespace KdaForward::Chunk32::H3U1
