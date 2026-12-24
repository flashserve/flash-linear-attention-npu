#pragma once

namespace KdaForward::Chunk32::H3U1
{
class VectorSchedule : public ::Kernel<bfloat16_t>, private Slots
{
public:
    using Slots::addrL1;
    using Slots::addrUB;
    using Slots::beta1_ub_h0;
    using Slots::beta1_ub_h1;
    using Slots::beta1_ub_h2;
    using Slots::beta2_ub_h0;
    using Slots::beta2_ub_h1;
    using Slots::beta2_ub_h2;
    using Slots::beta_h0;
    using Slots::beta_h1;
    using Slots::beta_h2;
    using Slots::beta_ub_h0;
    using Slots::beta_ub_h1;
    using Slots::beta_ub_h2;
    using Slots::fp_s1_h0;
    using Slots::fp_s1_h1;
    using Slots::fp_s1_h2;
    using Slots::fp_s1_partial_h0;
    using Slots::fp_s1_partial_h1;
    using Slots::fp_s1_partial_h2;
    using Slots::fp_s2_h0;
    using Slots::fp_s2_h1;
    using Slots::fp_s2_h2;
    using Slots::fp_s2_partial_h0;
    using Slots::fp_s2_partial_h1;
    using Slots::fp_s2_partial_h2;
    using Slots::gamma1_pre_ub_h0;
    using Slots::gamma1_pre_ub_h1;
    using Slots::gamma1_pre_ub_h2;
    using Slots::gamma2_pre_ub_h0;
    using Slots::gamma2_pre_ub_h1;
    using Slots::gamma2_pre_ub_h2;
    using Slots::gamma_h0;
    using Slots::gamma_h1;
    using Slots::gamma_h2;
    using Slots::gamma_pre_ub_h0;
    using Slots::gamma_pre_ub_h1;
    using Slots::gamma_pre_ub_h2;
    using Slots::gamma_ub_h0;
    using Slots::gamma_ub_h1;
    using Slots::gamma_ub_h2;
    using Slots::kd2_h0;
    using Slots::kd2_h1;
    using Slots::kd2_h2;
    using Slots::kd2_ub_h0;
    using Slots::kd2_ub_h1;
    using Slots::kd2_ub_h2;
    using Slots::kd_h0;
    using Slots::kd_h1;
    using Slots::kd_h2;
    using Slots::kd_ub_h0;
    using Slots::kd_ub_h1;
    using Slots::kd_ub_h2;
    using Slots::kdki_ub_h0;
    using Slots::kdki_ub_h1;
    using Slots::kdki_ub_h2;
    using Slots::kds1_ub_h0;
    using Slots::kds1_ub_h1;
    using Slots::kds1_ub_h2;
    using Slots::kds2_ub_h0;
    using Slots::kds2_ub_h1;
    using Slots::kds2_ub_h2;
    using Slots::ki_h0;
    using Slots::ki_h1;
    using Slots::ki_h2;
    using Slots::ki_ub_h0;
    using Slots::ki_ub_h1;
    using Slots::ki_ub_h2;
    using Slots::kn1_ub_h0;
    using Slots::kn1_ub_h1;
    using Slots::kn1_ub_h2;
    using Slots::kn_ub_h0;
    using Slots::kn_ub_h1;
    using Slots::kn_ub_h2;
    using Slots::kr_h0;
    using Slots::kr_h1;
    using Slots::kr_h2;
    using Slots::kr_ub_h0;
    using Slots::kr_ub_h1;
    using Slots::kr_ub_h2;
    using Slots::l_ub_h0;
    using Slots::l_ub_h1;
    using Slots::l_ub_h2;
    using Slots::m1_ub_h0;
    using Slots::m1_ub_h1;
    using Slots::m1_ub_h2;
    using Slots::m_ub_h0;
    using Slots::m_ub_h1;
    using Slots::m_ub_h2;
    using Slots::mm_h0;
    using Slots::mm_h1;
    using Slots::mm_h2;
    using Slots::mqk_h0;
    using Slots::mqk_h1;
    using Slots::mqk_h2;
    using Slots::mqk_ub_h0;
    using Slots::mqk_ub_h1;
    using Slots::mqk_ub_h2;
    using Slots::out1_ub_h0;
    using Slots::out1_ub_h1;
    using Slots::out1_ub_h2;
    using Slots::out2_ub_h0;
    using Slots::out2_ub_h1;
    using Slots::out2_ub_h2;
    using Slots::qd2_h0;
    using Slots::qd2_h1;
    using Slots::qd2_h2;
    using Slots::qd2_ub_h0;
    using Slots::qd2_ub_h1;
    using Slots::qd2_ub_h2;
    using Slots::qd_h0;
    using Slots::qd_h1;
    using Slots::qd_h2;
    using Slots::qd_ub_h0;
    using Slots::qd_ub_h1;
    using Slots::qd_ub_h2;
    using Slots::qdki_ub_h0;
    using Slots::qdki_ub_h1;
    using Slots::qdki_ub_h2;
    using Slots::qn1_ub_h0;
    using Slots::qn1_ub_h1;
    using Slots::qn1_ub_h2;
    using Slots::qn_ub_h0;
    using Slots::qn_ub_h1;
    using Slots::qn_ub_h2;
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
    using Slots::s1_partial_ub_h0;
    using Slots::s1_partial_ub_h1;
    using Slots::s1_partial_ub_h2;
    using Slots::s1_ub_h0;
    using Slots::s1_ub_h1;
    using Slots::s1_ub_h2;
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
    using Slots::s2_partial_ub_h0;
    using Slots::s2_partial_ub_h1;
    using Slots::s2_partial_ub_h2;
    using Slots::s2_ub_h0;
    using Slots::s2_ub_h1;
    using Slots::s2_ub_h2;
    using Slots::ss1_ub_h0;
    using Slots::ss1_ub_h1;
    using Slots::ss1_ub_h2;
    using Slots::ss2_ub_h0;
    using Slots::ss2_ub_h1;
    using Slots::ss2_ub_h2;
    using Slots::v_kds1_h0;
    using Slots::v_kds1_h1;
    using Slots::v_kds1_h2;
    using Slots::v_kds1_ub_h0;
    using Slots::v_kds1_ub_h1;
    using Slots::v_kds1_ub_h2;
    using Slots::v_kds2_h0;
    using Slots::v_kds2_h1;
    using Slots::v_kds2_h2;
    using Slots::v_kds2_ub_h0;
    using Slots::v_kds2_ub_h1;
    using Slots::v_kds2_ub_h2;
    int steps;
    // One Q/K/G/beta slot rotates from head 2 to head 1 to head 0.
    ResidentHead<3> kdaImp0, kdaImp1, kdaImp2;
    template <pipe_t pipe, uint32_t event> __aicore__ inline void Wait()
    {
        uint32_t flag = event;
        if constexpr (event == MTE3toMTE1_L1Ready || event == VtoFIX_UBRelease || event == MTE3toFIX_UBRelease ||
                      event == FIXtoV_UBReady || event == MTE1toMTE3_L1Release) {
            flag += (syncCV.flagCount[event]++ / sync_phase_period) & 1U;
        }
        AscendC::CrossCoreWaitFlag<cv_sync_mode, pipe>(flag);
    }
    __aicore__ inline void vec_prepare_g1_h0(int loop_id, uint32_t gamma1_pre_ub_h0, uint32_t beta1_ub_h0,
                                             uint32_t qn1_ub_h0, uint32_t kn1_ub_h0)
    {
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma1_pre_ub_h0] * 512).GetPhyAddr();
        auto beta_ub_addr = (__ubuf__ void *)Ub(addrUB[beta1_ub_h0] * 512).GetPhyAddr();
        auto qq2_ub_addr = (__ubuf__ void *)Ub(addrUB[qn1_ub_h0] * 512).GetPhyAddr();
        auto kk2_ub_addr = (__ubuf__ void *)Ub(addrUB[kn1_ub_h0] * 512).GetPhyAddr();
        kdaImp0.vec_prepare_g3<0>(loop_id, gamma_ub_addr, beta_ub_addr, qq2_ub_addr, kk2_ub_addr);
    }
    template <int quarter = 2>
    __aicore__ inline void vec_iter_partial1_h0(int loop_id, uint32_t fp_s2_partial_h0, uint32_t s2_partial_ub_h0,
                                                uint32_t fp_s1_h0, uint32_t ss1_ub_h0, uint32_t s1_delta_ub1_h0,
                                                uint32_t s1_delta_ub2_h0, uint32_t gamma_ub_h0)
    {
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma_ub_h0] * 512).GetPhyAddr();
        auto s_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_partial_ub_h0] * 512).GetPhyAddr();
        auto s1_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_delta_ub1_h0] * 512).GetPhyAddr();
        auto s2_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_delta_ub2_h0] * 512).GetPhyAddr();
        kdaImp0.vec_iter_half<0, 0, quarter>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
    }
    template <int quarter = 2>
    __aicore__ inline void vec_iter_final1_h0(int loop_id, uint32_t fp_s2_h0, uint32_t s2_ub_h0,
                                              uint32_t fp_s2_partial_h0, uint32_t s2_partial_ub_h0,
                                              uint32_t s1_delta_ub3_h0, uint32_t s1_delta_ub4_h0,
                                              uint32_t gamma_ub_h0)
    {
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma_ub_h0] * 512).GetPhyAddr();
        auto s_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_ub_h0] * 512).GetPhyAddr();
        auto s1_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_delta_ub3_h0] * 512).GetPhyAddr();
        auto s2_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_delta_ub4_h0] * 512).GetPhyAddr();
        kdaImp0.vec_iter_half<1, 0, quarter>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
    }
    __aicore__ inline void vec_tril_h0(int loop_id, uint32_t mqk_ub_h0, uint32_t l_ub_h0, uint32_t kdki_ub_h0,
                                       uint32_t qdki_ub_h0, uint32_t beta2_ub_h0)
    {
        auto mqk_ub_addr = (__ubuf__ void *)Ub(addrUB[mqk_ub_h0] * 512).GetPhyAddr();
        auto l_ub_addr = (__ubuf__ void *)Ub(addrUB[l_ub_h0] * 512).GetPhyAddr();
        auto kdki_ub_addr = (__ubuf__ void *)Ub(addrUB[kdki_ub_h0] * 512).GetPhyAddr();
        auto qdki_ub_addr = (__ubuf__ void *)Ub(addrUB[qdki_ub_h0] * 512).GetPhyAddr();
        auto beta_ub_addr = (__ubuf__ void *)Ub(addrUB[beta2_ub_h0] * 512).GetPhyAddr();
        kdaImp0.vec_tril(mqk_ub_addr, l_ub_addr, kdki_ub_addr, qdki_ub_addr, beta_ub_addr);
    }
    __aicore__ inline void vec_v_kds2_h0(int loop_id, uint32_t v_kds2_ub_h0, uint32_t kds2_ub_h0,
                                         uint32_t beta2_ub_h0)
    {
        auto beta_ub_addr = (__ubuf__ void *)Ub(addrUB[beta2_ub_h0] * 512).GetPhyAddr();
        auto kds_ub_addr = (__ubuf__ void *)Ub(addrUB[kds2_ub_h0] * 512).GetPhyAddr();
        auto v_kds_ub_addr = (__ubuf__ void *)Ub(addrUB[v_kds2_ub_h0] * 512).GetPhyAddr();
        kdaImp0.vec_v_kds<0, 1>(v_kds_ub_addr, kds_ub_addr, beta_ub_addr);
        if (loop_id + 1 < steps)
            kdaImp1.load_v<1>((loop_id + 1) * 2 + 1);
    }
    __aicore__ inline void vec_tril_inv2_h0(int loop_id, uint32_t m_ub_h0, uint32_t l_ub_h0, uint32_t m1_ub_h0)
    {
        auto m_ub_addr = (__ubuf__ void *)Ub(addrUB[m_ub_h0] * 512).GetPhyAddr();
        auto l_ub_addr = (__ubuf__ void *)Ub(addrUB[l_ub_h0] * 512).GetPhyAddr();
        auto m2_ub_addr = (__ubuf__ void *)Ub(addrUB[m_ub_h0] * 512 + 16 * 16 * 2 * 3).GetPhyAddr();
        auto l2_ub_addr = (__ubuf__ void *)Ub(addrUB[l_ub_h0] * 512 + 16 * 16 * 4 * 3).GetPhyAddr();
        kdaImp0.vec_tril_inv(m_ub_addr, l_ub_addr);
        kdaImp0.vec_tril_cast(m_ub_addr, l_ub_addr);
        kdaImp0.vec_tril_inv(m2_ub_addr, l2_ub_addr);
    }
    template <int quarter = 2>
    __aicore__ inline void vec_iter_partial2_h0(int loop_id, uint32_t fp_s1_partial_h0, uint32_t s1_partial_ub_h0,
                                                uint32_t fp_s2_h0, uint32_t ss2_ub_h0, uint32_t s2_delta_ub1_h0,
                                                uint32_t s2_delta_ub2_h0, uint32_t gamma_ub_h0)
    {
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma_ub_h0] * 512).GetPhyAddr();
        auto s_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_partial_ub_h0] * 512).GetPhyAddr();
        auto s1_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_delta_ub1_h0] * 512).GetPhyAddr();
        auto s2_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_delta_ub2_h0] * 512).GetPhyAddr();
        kdaImp0.vec_iter_half<0, 1, quarter>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
    }
    template <int quarter = 2>
    __aicore__ inline void vec_iter_final2_h0(int loop_id, uint32_t fp_s1_h0, uint32_t s1_ub_h0,
                                              uint32_t fp_s1_partial_h0, uint32_t s1_partial_ub_h0,
                                              uint32_t s2_delta_ub3_h0, uint32_t s2_delta_ub4_h0,
                                              uint32_t gamma_ub_h0)
    {
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma_ub_h0] * 512).GetPhyAddr();
        auto s_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_partial_ub_h0] * 512).GetPhyAddr();
        auto s1_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_delta_ub3_h0] * 512).GetPhyAddr();
        auto s2_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_delta_ub4_h0] * 512).GetPhyAddr();
        kdaImp0.vec_iter_half<1, 1, quarter>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
    }
    __aicore__ inline void vec_prepare_qdkd_kikr_h0(int loop_id, uint32_t qd_ub_h0, uint32_t kd_ub_h0,
                                                    uint32_t kd2_ub_h0, uint32_t qd2_ub_h0, uint32_t ki_ub_h0,
                                                    uint32_t kr_ub_h0, uint32_t gamma_pre_ub_h0, uint32_t qn_ub_h0,
                                                    uint32_t kn_ub_h0, uint32_t gamma2_pre_ub_h0)
    {
        auto qd_ub_addr = (__ubuf__ void *)Ub(addrUB[qd_ub_h0] * 512).GetPhyAddr();
        auto qd2_ub_addr = (__ubuf__ void *)Ub(addrUB[qd2_ub_h0] * 512).GetPhyAddr();
        auto kd_ub_addr = (__ubuf__ void *)Ub(addrUB[kd_ub_h0] * 512).GetPhyAddr();
        auto kd2_ub_addr = (__ubuf__ void *)Ub(addrUB[kd2_ub_h0] * 512).GetPhyAddr();
        auto ki_ub_addr = (__ubuf__ void *)Ub(addrUB[ki_ub_h0] * 512).GetPhyAddr();
        auto kr_ub_addr = (__ubuf__ void *)Ub(addrUB[kr_ub_h0] * 512).GetPhyAddr();
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma_pre_ub_h0] * 512).GetPhyAddr();
        auto qOdd = (__ubuf__ void *)Ub(addrUB[qn_ub_h0] * 512).GetPhyAddr();
        auto kOdd = (__ubuf__ void *)Ub(addrUB[kn_ub_h0] * 512).GetPhyAddr();
        kdaImp0.vec_prepare_qdkd_kikr<0>(qd_ub_addr, qd2_ub_addr, kd_ub_addr, kd2_ub_addr, ki_ub_addr, kr_ub_addr,
                                         gamma_ub_addr, qOdd, kOdd);
        if (loop_id + 1 < steps)
            kdaImp2.Prefetch<0>(loop_id + 1);
    }
    __aicore__ inline void vec_v_kds1_h0(int loop_id, uint32_t v_kds1_ub_h0, uint32_t kds1_ub_h0,
                                         uint32_t beta2_ub_h0)
    {
        auto beta_ub_addr = (__ubuf__ void *)Ub(addrUB[beta2_ub_h0] * 512).GetPhyAddr();
        auto kds_ub_addr = (__ubuf__ void *)Ub(addrUB[kds1_ub_h0] * 512).GetPhyAddr();
        auto v_kds_ub_addr = (__ubuf__ void *)Ub(addrUB[v_kds1_ub_h0] * 512).GetPhyAddr();
        kdaImp0.vec_v_kds<0, 0>(v_kds_ub_addr, kds_ub_addr, beta_ub_addr);
        if (loop_id + 1 < steps)
            kdaImp2.load_v<0>((loop_id + 1) * 2 + 0);
    }
    __aicore__ inline void vec_prepare_g1_h1(int loop_id, uint32_t gamma1_pre_ub_h1, uint32_t beta1_ub_h1,
                                             uint32_t qn1_ub_h1, uint32_t kn1_ub_h1)
    {
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma1_pre_ub_h1] * 512).GetPhyAddr();
        auto beta_ub_addr = (__ubuf__ void *)Ub(addrUB[beta1_ub_h1] * 512).GetPhyAddr();
        auto qq2_ub_addr = (__ubuf__ void *)Ub(addrUB[qn1_ub_h1] * 512).GetPhyAddr();
        auto kk2_ub_addr = (__ubuf__ void *)Ub(addrUB[kn1_ub_h1] * 512).GetPhyAddr();
        kdaImp1.vec_prepare_g3<0>(loop_id, gamma_ub_addr, beta_ub_addr, qq2_ub_addr, kk2_ub_addr);
    }
    template <int quarter = 2>
    __aicore__ inline void vec_iter_partial1_h1(int loop_id, uint32_t fp_s2_partial_h1, uint32_t s2_partial_ub_h1,
                                                uint32_t fp_s1_h1, uint32_t ss1_ub_h1, uint32_t s1_delta_ub1_h1,
                                                uint32_t s1_delta_ub2_h1, uint32_t gamma_ub_h1)
    {
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma_ub_h1] * 512).GetPhyAddr();
        auto s_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_partial_ub_h1] * 512).GetPhyAddr();
        auto s1_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_delta_ub1_h1] * 512).GetPhyAddr();
        auto s2_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_delta_ub2_h1] * 512).GetPhyAddr();
        kdaImp1.vec_iter_half<0, 0, quarter>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
    }
    template <int quarter = 2>
    __aicore__ inline void vec_iter_final1_h1(int loop_id, uint32_t fp_s2_h1, uint32_t s2_ub_h1,
                                              uint32_t fp_s2_partial_h1, uint32_t s2_partial_ub_h1,
                                              uint32_t s1_delta_ub3_h1, uint32_t s1_delta_ub4_h1,
                                              uint32_t gamma_ub_h1)
    {
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma_ub_h1] * 512).GetPhyAddr();
        auto s_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_ub_h1] * 512).GetPhyAddr();
        auto s1_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_delta_ub3_h1] * 512).GetPhyAddr();
        auto s2_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_delta_ub4_h1] * 512).GetPhyAddr();
        kdaImp1.vec_iter_half<1, 0, quarter>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
    }
    __aicore__ inline void vec_tril_h1(int loop_id, uint32_t mqk_ub_h1, uint32_t l_ub_h1, uint32_t kdki_ub_h1,
                                       uint32_t qdki_ub_h1, uint32_t beta2_ub_h1)
    {
        auto mqk_ub_addr = (__ubuf__ void *)Ub(addrUB[mqk_ub_h1] * 512).GetPhyAddr();
        auto l_ub_addr = (__ubuf__ void *)Ub(addrUB[l_ub_h1] * 512).GetPhyAddr();
        auto kdki_ub_addr = (__ubuf__ void *)Ub(addrUB[kdki_ub_h1] * 512).GetPhyAddr();
        auto qdki_ub_addr = (__ubuf__ void *)Ub(addrUB[qdki_ub_h1] * 512).GetPhyAddr();
        auto beta_ub_addr = (__ubuf__ void *)Ub(addrUB[beta2_ub_h1] * 512).GetPhyAddr();
        kdaImp1.vec_tril(mqk_ub_addr, l_ub_addr, kdki_ub_addr, qdki_ub_addr, beta_ub_addr);
    }
    __aicore__ inline void vec_v_kds2_h1(int loop_id, uint32_t v_kds2_ub_h1, uint32_t kds2_ub_h1,
                                         uint32_t beta2_ub_h1)
    {
        auto beta_ub_addr = (__ubuf__ void *)Ub(addrUB[beta2_ub_h1] * 512).GetPhyAddr();
        auto kds_ub_addr = (__ubuf__ void *)Ub(addrUB[kds2_ub_h1] * 512).GetPhyAddr();
        auto v_kds_ub_addr = (__ubuf__ void *)Ub(addrUB[v_kds2_ub_h1] * 512).GetPhyAddr();
        kdaImp1.vec_v_kds<1, 1>(v_kds_ub_addr, kds_ub_addr, beta_ub_addr);
        kdaImp2.load_v<1>((loop_id + 0) * 2 + 1);
    }
    __aicore__ inline void vec_tril_inv2_h1(int loop_id, uint32_t m_ub_h1, uint32_t l_ub_h1, uint32_t m1_ub_h1)
    {
        auto m_ub_addr = (__ubuf__ void *)Ub(addrUB[m_ub_h1] * 512).GetPhyAddr();
        auto l_ub_addr = (__ubuf__ void *)Ub(addrUB[l_ub_h1] * 512).GetPhyAddr();
        auto m2_ub_addr = (__ubuf__ void *)Ub(addrUB[m_ub_h1] * 512 + 16 * 16 * 2 * 3).GetPhyAddr();
        auto l2_ub_addr = (__ubuf__ void *)Ub(addrUB[l_ub_h1] * 512 + 16 * 16 * 4 * 3).GetPhyAddr();
        kdaImp1.vec_tril_inv(m_ub_addr, l_ub_addr);
        kdaImp1.vec_tril_cast(m_ub_addr, l_ub_addr);
        kdaImp1.vec_tril_inv(m2_ub_addr, l2_ub_addr);
    }
    template <int quarter = 2>
    __aicore__ inline void vec_iter_partial2_h1(int loop_id, uint32_t fp_s1_partial_h1, uint32_t s1_partial_ub_h1,
                                                uint32_t fp_s2_h1, uint32_t ss2_ub_h1, uint32_t s2_delta_ub1_h1,
                                                uint32_t s2_delta_ub2_h1, uint32_t gamma_ub_h1)
    {
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma_ub_h1] * 512).GetPhyAddr();
        auto s_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_partial_ub_h1] * 512).GetPhyAddr();
        auto s1_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_delta_ub1_h1] * 512).GetPhyAddr();
        auto s2_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_delta_ub2_h1] * 512).GetPhyAddr();
        kdaImp1.vec_iter_half<0, 1, quarter>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
    }
    template <int quarter = 2>
    __aicore__ inline void vec_iter_final2_h1(int loop_id, uint32_t fp_s1_h1, uint32_t s1_ub_h1,
                                              uint32_t fp_s1_partial_h1, uint32_t s1_partial_ub_h1,
                                              uint32_t s2_delta_ub3_h1, uint32_t s2_delta_ub4_h1,
                                              uint32_t gamma_ub_h1)
    {
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma_ub_h1] * 512).GetPhyAddr();
        auto s_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_partial_ub_h1] * 512).GetPhyAddr();
        auto s1_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_delta_ub3_h1] * 512).GetPhyAddr();
        auto s2_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_delta_ub4_h1] * 512).GetPhyAddr();
        kdaImp1.vec_iter_half<1, 1, quarter>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
    }
    __aicore__ inline void vec_prepare_qdkd_kikr_h1(int loop_id, uint32_t qd_ub_h1, uint32_t kd_ub_h1,
                                                    uint32_t kd2_ub_h1, uint32_t qd2_ub_h1, uint32_t ki_ub_h1,
                                                    uint32_t kr_ub_h1, uint32_t gamma_pre_ub_h1, uint32_t qn_ub_h1,
                                                    uint32_t kn_ub_h1, uint32_t gamma2_pre_ub_h1)
    {
        auto qd_ub_addr = (__ubuf__ void *)Ub(addrUB[qd_ub_h1] * 512).GetPhyAddr();
        auto qd2_ub_addr = (__ubuf__ void *)Ub(addrUB[qd2_ub_h1] * 512).GetPhyAddr();
        auto kd_ub_addr = (__ubuf__ void *)Ub(addrUB[kd_ub_h1] * 512).GetPhyAddr();
        auto kd2_ub_addr = (__ubuf__ void *)Ub(addrUB[kd2_ub_h1] * 512).GetPhyAddr();
        auto ki_ub_addr = (__ubuf__ void *)Ub(addrUB[ki_ub_h1] * 512).GetPhyAddr();
        auto kr_ub_addr = (__ubuf__ void *)Ub(addrUB[kr_ub_h1] * 512).GetPhyAddr();
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma_pre_ub_h1] * 512).GetPhyAddr();
        auto qOdd = (__ubuf__ void *)Ub(addrUB[qn_ub_h1] * 512).GetPhyAddr();
        auto kOdd = (__ubuf__ void *)Ub(addrUB[kn_ub_h1] * 512).GetPhyAddr();
        kdaImp1.vec_prepare_qdkd_kikr<0>(qd_ub_addr, qd2_ub_addr, kd_ub_addr, kd2_ub_addr, ki_ub_addr, kr_ub_addr,
                                         gamma_ub_addr, qOdd, kOdd);
        kdaImp0.Prefetch<0>(loop_id);
    }
    __aicore__ inline void vec_v_kds1_h1(int loop_id, uint32_t v_kds1_ub_h1, uint32_t kds1_ub_h1,
                                         uint32_t beta2_ub_h1)
    {
        auto beta_ub_addr = (__ubuf__ void *)Ub(addrUB[beta2_ub_h1] * 512).GetPhyAddr();
        auto kds_ub_addr = (__ubuf__ void *)Ub(addrUB[kds1_ub_h1] * 512).GetPhyAddr();
        auto v_kds_ub_addr = (__ubuf__ void *)Ub(addrUB[v_kds1_ub_h1] * 512).GetPhyAddr();
        kdaImp1.vec_v_kds<1, 0>(v_kds_ub_addr, kds_ub_addr, beta_ub_addr);
        kdaImp0.load_v<0>((loop_id + 0) * 2 + 0);
    }
    __aicore__ inline void ub_to_l1_v_kds1_h0(int loop_id, uint32_t v_kds1_h0, uint32_t v_kds1_ub_h0)
    {
        auto v_kds1_ub_addr = Ub(addrUB[v_kds1_ub_h0] * 512);
        auto v_kds1_addr = L1b(addrL1[v_kds1_h0] * 1024 + 16 * 16 * 2 * kdaImp0.subid);
        ub_l1_src_strided_dst_strided_nz<16, 128, 2>(v_kds1_ub_addr, v_kds1_addr);
    }
    __aicore__ inline void ub_to_l1_qdkd_h0(int loop_id, uint32_t qd_h0, uint32_t kd_h0, uint32_t kd2_h0,
                                            uint32_t qd2_h0, uint32_t qd_ub_h0, uint32_t kd_ub_h0,
                                            uint32_t kd2_ub_h0, uint32_t qd2_ub_h0)
    {
        auto qd_ub_addr = Ub(addrUB[qd_ub_h0] * 512);
        auto qd2_ub_addr = Ub(addrUB[qd2_ub_h0] * 512);
        auto kd_ub_addr = Ub(addrUB[kd_ub_h0] * 512);
        auto kd2_ub_addr = Ub(addrUB[kd2_ub_h0] * 512);
        auto qd_addr = L1b(addrL1[qd_h0] * 1024 + 32 * 128 * 2 * kdaImp0.subid);
        auto qd2_addr = L1b(addrL1[qd2_h0] * 1024 + 16 * 128 * 2 * kdaImp0.subid);
        auto kd_addr = L1b(addrL1[kd_h0] * 1024 + 32 * 128 * 2 * kdaImp0.subid);
        auto kd2_addr = L1b(addrL1[kd2_h0] * 1024 + 16 * 128 * 2 * kdaImp0.subid);
        ub_l1_src_strided_nz<32, 128, 2>(qd_ub_addr, qd_addr);
        ub_l1_src_strided_nz<16, 128, 2>(qd2_ub_addr, qd2_addr);
        ub_l1_src_strided_nz<32, 128, 2>(kd_ub_addr, kd_addr);
        ub_l1_src_strided_nz<16, 128, 2>(kd2_ub_addr, kd2_addr);
    }
    __aicore__ inline void ub_to_l1_kikr_h0(int loop_id, uint32_t ki_h0, uint32_t kr_h0, uint32_t gamma_h0,
                                            uint32_t beta_h0, uint32_t ki_ub_h0, uint32_t kr_ub_h0,
                                            uint32_t gamma_pre_ub_h0, uint32_t beta_ub_h0)
    {
        auto ki_ub_addr = Ub(addrUB[ki_ub_h0] * 512);
        auto kr_ub_addr = Ub(addrUB[kr_ub_h0] * 512);
        auto gamma_ub_addr = Ub(addrUB[gamma_pre_ub_h0] * 512);
        auto beta_ub_addr = Ub(addrUB[beta_ub_h0] * 512);
        auto ki_addr = L1b(addrL1[ki_h0] * 1024 + 32 * 128 * 2 * kdaImp0.subid);
        auto kr_addr = L1b(addrL1[kr_h0] * 1024 + 32 * 128 * 2 * kdaImp0.subid);
        auto gamma_addr = L1b(addrL1[gamma_h0] * 1024 + 512 * kdaImp0.subid);
        auto beta_addr = L1b(addrL1[beta_h0] * 1024 + 128 * kdaImp0.subid);
        ub_l1_src_strided_nz<32, 128, 2>(ki_ub_addr, ki_addr);
        ub_l1_src_strided_nz<32, 128, 2>(kr_ub_addr, kr_addr);
        ub_l1_single<1, 128, 4>(gamma_ub_addr, gamma_addr);
        ub_l1_single<1, 32, 4>(beta_ub_addr, beta_addr);
    }
    __aicore__ inline void ub_to_l1_s2_h0(int loop_id, uint32_t s2_h0, uint32_t ss2_ub_h0, uint32_t s2_ub_h0)
    {
        ub_to_l1_s1_h0(loop_id, s2_h0, ss2_ub_h0, s2_ub_h0, false);
    }
    __aicore__ inline void ub_to_l1_mqk_h0(int loop_id, uint32_t mqk_h0, uint32_t mqk_ub_h0)
    {
        auto mqk_ub_addr = Ub(addrUB[mqk_ub_h0] * 512);
        auto mqk_addr = L1b(addrL1[mqk_h0] * 1024 + 32 * 32 * 2 * kdaImp0.subid);
        ub_l1_single<32, 32, 2>(mqk_ub_addr, mqk_addr);
    }
    __aicore__ inline void ub_to_l1_v_kds2_h0(int loop_id, uint32_t v_kds2_h0, uint32_t v_kds2_ub_h0)
    {
        ub_to_l1_v_kds1_h0(loop_id, v_kds2_h0, v_kds2_ub_h0);
    }
    __aicore__ inline void ub_to_gm_out1_h0(int loop_id, uint32_t out1_ub_h0, uint32_t out_index = 1,
                                            uint32_t output_lane = 0)
    {
        kdaImp0.StoreOutput(addrUB[out1_ub_h0] * 512, loop_id, out_index - 1);
    }
    __aicore__ inline void ub_to_l1_mm_h0(int loop_id, uint32_t mm_h0, uint32_t m_ub_h0)
    {
        auto m_ub_addr = Ub(addrUB[m_ub_h0] * 512);
        auto mm_addr = L1b(addrL1[mm_h0] * 1024 + 32 * 32 * 2 * kdaImp0.subid);
        ub_l1_single<32, 32, 2>(m_ub_addr, mm_addr);
    }
    __aicore__ inline void ub_to_l1_s1_h0(int loop_id, uint32_t s1_h0, uint32_t ss1_ub_h0, uint32_t s1_ub_h0,
                                          bool is_s1 = true)
    {
        auto s1_ub_addr = Ub(addrUB[s1_ub_h0] * 512);
        if (is_s1 && loop_id == 0 && !kdaImp0.initial) {
            s1_ub_addr = Ub((uint32_t)(uint64_t)kdaImp0.state32);
        }
        auto s1_addr = L1b(addrL1[s1_h0] * 1024 + 64 * 16 * 2 * kdaImp0.subid);

        ub_l1_dst_strided_nz<64, 128, 2>(s1_ub_addr, s1_addr);
    }
    __aicore__ inline void ub_to_gm_out2_h0(int loop_id, uint32_t out2_ub_h0)
    {
        ub_to_gm_out1_h0(loop_id, out2_ub_h0, 2, 0);
    }
    __aicore__ inline void ub_to_l1_v_kds1_h1(int loop_id, uint32_t v_kds1_h1, uint32_t v_kds1_ub_h1)
    {
        auto v_kds1_ub_addr = Ub(addrUB[v_kds1_ub_h1] * 512);
        auto v_kds1_addr = L1b(addrL1[v_kds1_h1] * 1024 + 16 * 16 * 2 * kdaImp1.subid);
        ub_l1_src_strided_dst_strided_nz<16, 128, 2>(v_kds1_ub_addr, v_kds1_addr);
    }
    __aicore__ inline void ub_to_l1_qdkd_h1(int loop_id, uint32_t qd_h1, uint32_t kd_h1, uint32_t kd2_h1,
                                            uint32_t qd2_h1, uint32_t qd_ub_h1, uint32_t kd_ub_h1,
                                            uint32_t kd2_ub_h1, uint32_t qd2_ub_h1)
    {
        auto qd_ub_addr = Ub(addrUB[qd_ub_h1] * 512);
        auto qd2_ub_addr = Ub(addrUB[qd2_ub_h1] * 512);
        auto kd_ub_addr = Ub(addrUB[kd_ub_h1] * 512);
        auto kd2_ub_addr = Ub(addrUB[kd2_ub_h1] * 512);
        auto qd_addr = L1b(addrL1[qd_h1] * 1024 + 32 * 128 * 2 * kdaImp1.subid);
        auto qd2_addr = L1b(addrL1[qd2_h1] * 1024 + 16 * 128 * 2 * kdaImp1.subid);
        auto kd_addr = L1b(addrL1[kd_h1] * 1024 + 32 * 128 * 2 * kdaImp1.subid);
        auto kd2_addr = L1b(addrL1[kd2_h1] * 1024 + 16 * 128 * 2 * kdaImp1.subid);
        ub_l1_src_strided_nz<32, 128, 2>(qd_ub_addr, qd_addr);
        ub_l1_src_strided_nz<16, 128, 2>(qd2_ub_addr, qd2_addr);
        ub_l1_src_strided_nz<32, 128, 2>(kd_ub_addr, kd_addr);
        ub_l1_src_strided_nz<16, 128, 2>(kd2_ub_addr, kd2_addr);
    }
    __aicore__ inline void ub_to_l1_kikr_h1(int loop_id, uint32_t ki_h1, uint32_t kr_h1, uint32_t gamma_h1,
                                            uint32_t beta_h1, uint32_t ki_ub_h1, uint32_t kr_ub_h1,
                                            uint32_t gamma_pre_ub_h1, uint32_t beta_ub_h1)
    {
        auto ki_ub_addr = Ub(addrUB[ki_ub_h1] * 512);
        auto kr_ub_addr = Ub(addrUB[kr_ub_h1] * 512);
        auto gamma_ub_addr = Ub(addrUB[gamma_pre_ub_h1] * 512);
        auto beta_ub_addr = Ub(addrUB[beta_ub_h1] * 512);
        auto ki_addr = L1b(addrL1[ki_h1] * 1024 + 32 * 128 * 2 * kdaImp1.subid);
        auto kr_addr = L1b(addrL1[kr_h1] * 1024 + 32 * 128 * 2 * kdaImp1.subid);
        auto gamma_addr = L1b(addrL1[gamma_h1] * 1024 + 512 * kdaImp1.subid);
        auto beta_addr = L1b(addrL1[beta_h1] * 1024 + 128 * kdaImp1.subid);
        ub_l1_src_strided_nz<32, 128, 2>(ki_ub_addr, ki_addr);
        ub_l1_src_strided_nz<32, 128, 2>(kr_ub_addr, kr_addr);
        ub_l1_single<1, 128, 4>(gamma_ub_addr, gamma_addr);
        ub_l1_single<1, 32, 4>(beta_ub_addr, beta_addr);
    }
    __aicore__ inline void ub_to_l1_s2_h1(int loop_id, uint32_t s2_h1, uint32_t ss2_ub_h1, uint32_t s2_ub_h1)
    {
        ub_to_l1_s1_h1(loop_id, s2_h1, ss2_ub_h1, s2_ub_h1, false);
    }
    __aicore__ inline void ub_to_l1_mqk_h1(int loop_id, uint32_t mqk_h1, uint32_t mqk_ub_h1)
    {
        auto mqk_ub_addr = Ub(addrUB[mqk_ub_h1] * 512);
        auto mqk_addr = L1b(addrL1[mqk_h1] * 1024 + 32 * 32 * 2 * kdaImp1.subid);
        ub_l1_single<32, 32, 2>(mqk_ub_addr, mqk_addr);
    }
    __aicore__ inline void ub_to_l1_v_kds2_h1(int loop_id, uint32_t v_kds2_h1, uint32_t v_kds2_ub_h1)
    {
        ub_to_l1_v_kds1_h1(loop_id, v_kds2_h1, v_kds2_ub_h1);
    }
    __aicore__ inline void ub_to_gm_out1_h1(int loop_id, uint32_t out1_ub_h1, uint32_t out_index = 1,
                                            uint32_t output_lane = 0)
    {
        kdaImp1.StoreOutput(addrUB[out1_ub_h1] * 512, loop_id, out_index - 1);
    }
    __aicore__ inline void ub_to_l1_mm_h1(int loop_id, uint32_t mm_h1, uint32_t m_ub_h1)
    {
        auto m_ub_addr = Ub(addrUB[m_ub_h1] * 512);
        auto mm_addr = L1b(addrL1[mm_h1] * 1024 + 32 * 32 * 2 * kdaImp1.subid);
        ub_l1_single<32, 32, 2>(m_ub_addr, mm_addr);
    }
    __aicore__ inline void ub_to_l1_s1_h1(int loop_id, uint32_t s1_h1, uint32_t ss1_ub_h1, uint32_t s1_ub_h1,
                                          bool is_s1 = true)
    {
        auto s1_ub_addr = Ub(addrUB[s1_ub_h1] * 512);
        if (is_s1 && loop_id == 0 && !kdaImp1.initial) {
            s1_ub_addr = Ub((uint32_t)(uint64_t)kdaImp1.state32);
        }
        auto s1_addr = L1b(addrL1[s1_h1] * 1024 + 64 * 16 * 2 * kdaImp1.subid);

        ub_l1_dst_strided_nz<64, 128, 2>(s1_ub_addr, s1_addr);
    }
    __aicore__ inline void ub_to_gm_out2_h1(int loop_id, uint32_t out2_ub_h1)
    {
        ub_to_gm_out1_h1(loop_id, out2_ub_h1, 2, 0);
    }
    __aicore__ inline void vec_prepare_g1_h2(int loop_id, uint32_t gamma1_pre_ub_h2, uint32_t beta1_ub_h2,
                                             uint32_t qn1_ub_h2, uint32_t kn1_ub_h2)
    {
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma1_pre_ub_h2] * 512).GetPhyAddr();
        auto beta_ub_addr = (__ubuf__ void *)Ub(addrUB[beta1_ub_h2] * 512).GetPhyAddr();
        auto qq2_ub_addr = (__ubuf__ void *)Ub(addrUB[qn1_ub_h2] * 512).GetPhyAddr();
        auto kk2_ub_addr = (__ubuf__ void *)Ub(addrUB[kn1_ub_h2] * 512).GetPhyAddr();
        kdaImp2.vec_prepare_g3<0>(loop_id, gamma_ub_addr, beta_ub_addr, qq2_ub_addr, kk2_ub_addr);
    }
    template <int quarter = 2>
    __aicore__ inline void vec_iter_partial1_h2(int loop_id, uint32_t fp_s2_partial_h2, uint32_t s2_partial_ub_h2,
                                                uint32_t fp_s1_h2, uint32_t ss1_ub_h2, uint32_t s1_delta_ub1_h2,
                                                uint32_t s1_delta_ub2_h2, uint32_t gamma_ub_h2)
    {
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma_ub_h2] * 512).GetPhyAddr();
        auto s_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_partial_ub_h2] * 512).GetPhyAddr();
        auto s1_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_delta_ub1_h2] * 512).GetPhyAddr();
        auto s2_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_delta_ub2_h2] * 512).GetPhyAddr();
        kdaImp2.vec_iter_half<0, 0, quarter>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
    }
    template <int quarter = 2>
    __aicore__ inline void vec_iter_final1_h2(int loop_id, uint32_t fp_s2_h2, uint32_t s2_ub_h2,
                                              uint32_t fp_s2_partial_h2, uint32_t s2_partial_ub_h2,
                                              uint32_t s1_delta_ub3_h2, uint32_t s1_delta_ub4_h2,
                                              uint32_t gamma_ub_h2)
    {
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma_ub_h2] * 512).GetPhyAddr();
        auto s_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_ub_h2] * 512).GetPhyAddr();
        auto s1_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_delta_ub3_h2] * 512).GetPhyAddr();
        auto s2_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_delta_ub4_h2] * 512).GetPhyAddr();
        kdaImp2.vec_iter_half<1, 0, quarter>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
    }
    __aicore__ inline void vec_tril_h2(int loop_id, uint32_t mqk_ub_h2, uint32_t l_ub_h2, uint32_t kdki_ub_h2,
                                       uint32_t qdki_ub_h2, uint32_t beta2_ub_h2)
    {
        auto mqk_ub_addr = (__ubuf__ void *)Ub(addrUB[mqk_ub_h2] * 512).GetPhyAddr();
        auto l_ub_addr = (__ubuf__ void *)Ub(addrUB[l_ub_h2] * 512).GetPhyAddr();
        auto kdki_ub_addr = (__ubuf__ void *)Ub(addrUB[kdki_ub_h2] * 512).GetPhyAddr();
        auto qdki_ub_addr = (__ubuf__ void *)Ub(addrUB[qdki_ub_h2] * 512).GetPhyAddr();
        auto beta_ub_addr = (__ubuf__ void *)Ub(addrUB[beta2_ub_h2] * 512).GetPhyAddr();
        kdaImp2.vec_tril(mqk_ub_addr, l_ub_addr, kdki_ub_addr, qdki_ub_addr, beta_ub_addr);
    }
    __aicore__ inline void vec_v_kds2_h2(int loop_id, uint32_t v_kds2_ub_h2, uint32_t kds2_ub_h2,
                                         uint32_t beta2_ub_h2)
    {
        auto beta_ub_addr = (__ubuf__ void *)Ub(addrUB[beta2_ub_h2] * 512).GetPhyAddr();
        auto kds_ub_addr = (__ubuf__ void *)Ub(addrUB[kds2_ub_h2] * 512).GetPhyAddr();
        auto v_kds_ub_addr = (__ubuf__ void *)Ub(addrUB[v_kds2_ub_h2] * 512).GetPhyAddr();
        kdaImp2.vec_v_kds<1, 1>(v_kds_ub_addr, kds_ub_addr, beta_ub_addr);
        kdaImp0.load_v<1>((loop_id + 0) * 2 + 1);
    }
    __aicore__ inline void vec_tril_inv2_h2(int loop_id, uint32_t m_ub_h2, uint32_t l_ub_h2, uint32_t m1_ub_h2)
    {
        auto m_ub_addr = (__ubuf__ void *)Ub(addrUB[m_ub_h2] * 512).GetPhyAddr();
        auto l_ub_addr = (__ubuf__ void *)Ub(addrUB[l_ub_h2] * 512).GetPhyAddr();
        auto m2_ub_addr = (__ubuf__ void *)Ub(addrUB[m_ub_h2] * 512 + 16 * 16 * 2 * 3).GetPhyAddr();
        auto l2_ub_addr = (__ubuf__ void *)Ub(addrUB[l_ub_h2] * 512 + 16 * 16 * 4 * 3).GetPhyAddr();
        kdaImp2.vec_tril_inv(m_ub_addr, l_ub_addr);
        kdaImp2.vec_tril_cast(m_ub_addr, l_ub_addr);
        kdaImp2.vec_tril_inv(m2_ub_addr, l2_ub_addr);
    }
    template <int quarter = 2>
    __aicore__ inline void vec_iter_partial2_h2(int loop_id, uint32_t fp_s1_partial_h2, uint32_t s1_partial_ub_h2,
                                                uint32_t fp_s2_h2, uint32_t ss2_ub_h2, uint32_t s2_delta_ub1_h2,
                                                uint32_t s2_delta_ub2_h2, uint32_t gamma_ub_h2)
    {
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma_ub_h2] * 512).GetPhyAddr();
        auto s_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_partial_ub_h2] * 512).GetPhyAddr();
        auto s1_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_delta_ub1_h2] * 512).GetPhyAddr();
        auto s2_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_delta_ub2_h2] * 512).GetPhyAddr();
        kdaImp2.vec_iter_half<0, 1, quarter>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
    }
    template <int quarter = 2>
    __aicore__ inline void vec_iter_final2_h2(int loop_id, uint32_t fp_s1_h2, uint32_t s1_ub_h2,
                                              uint32_t fp_s1_partial_h2, uint32_t s1_partial_ub_h2,
                                              uint32_t s2_delta_ub3_h2, uint32_t s2_delta_ub4_h2,
                                              uint32_t gamma_ub_h2)
    {
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma_ub_h2] * 512).GetPhyAddr();
        auto s_ub_addr = (__ubuf__ void *)Ub(addrUB[s1_partial_ub_h2] * 512).GetPhyAddr();
        auto s1_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_delta_ub3_h2] * 512).GetPhyAddr();
        auto s2_delta_ub_addr = (__ubuf__ void *)Ub(addrUB[s2_delta_ub4_h2] * 512).GetPhyAddr();
        kdaImp2.vec_iter_half<1, 1, quarter>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
    }
    __aicore__ inline void vec_prepare_qdkd_kikr_h2(int loop_id, uint32_t qd_ub_h2, uint32_t kd_ub_h2,
                                                    uint32_t kd2_ub_h2, uint32_t qd2_ub_h2, uint32_t ki_ub_h2,
                                                    uint32_t kr_ub_h2, uint32_t gamma_pre_ub_h2, uint32_t qn_ub_h2,
                                                    uint32_t kn_ub_h2, uint32_t gamma2_pre_ub_h2)
    {
        auto qd_ub_addr = (__ubuf__ void *)Ub(addrUB[qd_ub_h2] * 512).GetPhyAddr();
        auto qd2_ub_addr = (__ubuf__ void *)Ub(addrUB[qd2_ub_h2] * 512).GetPhyAddr();
        auto kd_ub_addr = (__ubuf__ void *)Ub(addrUB[kd_ub_h2] * 512).GetPhyAddr();
        auto kd2_ub_addr = (__ubuf__ void *)Ub(addrUB[kd2_ub_h2] * 512).GetPhyAddr();
        auto ki_ub_addr = (__ubuf__ void *)Ub(addrUB[ki_ub_h2] * 512).GetPhyAddr();
        auto kr_ub_addr = (__ubuf__ void *)Ub(addrUB[kr_ub_h2] * 512).GetPhyAddr();
        auto gamma_ub_addr = (__ubuf__ void *)Ub(addrUB[gamma_pre_ub_h2] * 512).GetPhyAddr();
        auto qOdd = (__ubuf__ void *)Ub(addrUB[qn_ub_h2] * 512).GetPhyAddr();
        auto kOdd = (__ubuf__ void *)Ub(addrUB[kn_ub_h2] * 512).GetPhyAddr();
        kdaImp2.vec_prepare_qdkd_kikr<0>(qd_ub_addr, qd2_ub_addr, kd_ub_addr, kd2_ub_addr, ki_ub_addr, kr_ub_addr,
                                         gamma_ub_addr, qOdd, kOdd);
        kdaImp1.Prefetch<0>(loop_id);
    }
    __aicore__ inline void vec_v_kds1_h2(int loop_id, uint32_t v_kds1_ub_h2, uint32_t kds1_ub_h2,
                                         uint32_t beta2_ub_h2)
    {
        auto beta_ub_addr = (__ubuf__ void *)Ub(addrUB[beta2_ub_h2] * 512).GetPhyAddr();
        auto kds_ub_addr = (__ubuf__ void *)Ub(addrUB[kds1_ub_h2] * 512).GetPhyAddr();
        auto v_kds_ub_addr = (__ubuf__ void *)Ub(addrUB[v_kds1_ub_h2] * 512).GetPhyAddr();
        kdaImp2.vec_v_kds<1, 0>(v_kds_ub_addr, kds_ub_addr, beta_ub_addr);
        kdaImp1.load_v<0>((loop_id + 0) * 2 + 0);
    }
    __aicore__ inline void ub_to_l1_v_kds1_h2(int loop_id, uint32_t v_kds1_h2, uint32_t v_kds1_ub_h2)
    {
        auto v_kds1_ub_addr = Ub(addrUB[v_kds1_ub_h2] * 512);
        auto v_kds1_addr = L1b(addrL1[v_kds1_h2] * 1024 + 16 * 16 * 2 * kdaImp2.subid);
        ub_l1_src_strided_dst_strided_nz<16, 128, 2>(v_kds1_ub_addr, v_kds1_addr);
    }
    __aicore__ inline void ub_to_l1_qdkd_h2(int loop_id, uint32_t qd_h2, uint32_t kd_h2, uint32_t kd2_h2,
                                            uint32_t qd2_h2, uint32_t qd_ub_h2, uint32_t kd_ub_h2,
                                            uint32_t kd2_ub_h2, uint32_t qd2_ub_h2)
    {
        auto qd_ub_addr = Ub(addrUB[qd_ub_h2] * 512);
        auto qd2_ub_addr = Ub(addrUB[qd2_ub_h2] * 512);
        auto kd_ub_addr = Ub(addrUB[kd_ub_h2] * 512);
        auto kd2_ub_addr = Ub(addrUB[kd2_ub_h2] * 512);
        auto qd_addr = L1b(addrL1[qd_h2] * 1024 + 32 * 128 * 2 * kdaImp2.subid);
        auto qd2_addr = L1b(addrL1[qd2_h2] * 1024 + 16 * 128 * 2 * kdaImp2.subid);
        auto kd_addr = L1b(addrL1[kd_h2] * 1024 + 32 * 128 * 2 * kdaImp2.subid);
        auto kd2_addr = L1b(addrL1[kd2_h2] * 1024 + 16 * 128 * 2 * kdaImp2.subid);
        ub_l1_src_strided_nz<32, 128, 2>(qd_ub_addr, qd_addr);
        ub_l1_src_strided_nz<16, 128, 2>(qd2_ub_addr, qd2_addr);
        ub_l1_src_strided_nz<32, 128, 2>(kd_ub_addr, kd_addr);
        ub_l1_src_strided_nz<16, 128, 2>(kd2_ub_addr, kd2_addr);
    }
    __aicore__ inline void ub_to_l1_kikr_h2(int loop_id, uint32_t ki_h2, uint32_t kr_h2, uint32_t gamma_h2,
                                            uint32_t beta_h2, uint32_t ki_ub_h2, uint32_t kr_ub_h2,
                                            uint32_t gamma_pre_ub_h2, uint32_t beta_ub_h2)
    {
        auto ki_ub_addr = Ub(addrUB[ki_ub_h2] * 512);
        auto kr_ub_addr = Ub(addrUB[kr_ub_h2] * 512);
        auto gamma_ub_addr = Ub(addrUB[gamma_pre_ub_h2] * 512);
        auto beta_ub_addr = Ub(addrUB[beta_ub_h2] * 512);
        auto ki_addr = L1b(addrL1[ki_h2] * 1024 + 32 * 128 * 2 * kdaImp2.subid);
        auto kr_addr = L1b(addrL1[kr_h2] * 1024 + 32 * 128 * 2 * kdaImp2.subid);
        auto gamma_addr = L1b(addrL1[gamma_h2] * 1024 + 512 * kdaImp2.subid);
        auto beta_addr = L1b(addrL1[beta_h2] * 1024 + 128 * kdaImp2.subid);
        ub_l1_src_strided_nz<32, 128, 2>(ki_ub_addr, ki_addr);
        ub_l1_src_strided_nz<32, 128, 2>(kr_ub_addr, kr_addr);
        ub_l1_single<1, 128, 4>(gamma_ub_addr, gamma_addr);
        ub_l1_single<1, 32, 4>(beta_ub_addr, beta_addr);
    }
    __aicore__ inline void ub_to_l1_s2_h2(int loop_id, uint32_t s2_h2, uint32_t ss2_ub_h2, uint32_t s2_ub_h2)
    {
        ub_to_l1_s1_h2(loop_id, s2_h2, ss2_ub_h2, s2_ub_h2, false);
    }
    __aicore__ inline void ub_to_l1_mqk_h2(int loop_id, uint32_t mqk_h2, uint32_t mqk_ub_h2)
    {
        auto mqk_ub_addr = Ub(addrUB[mqk_ub_h2] * 512);
        auto mqk_addr = L1b(addrL1[mqk_h2] * 1024 + 32 * 32 * 2 * kdaImp2.subid);
        ub_l1_single<32, 32, 2>(mqk_ub_addr, mqk_addr);
    }
    __aicore__ inline void ub_to_l1_v_kds2_h2(int loop_id, uint32_t v_kds2_h2, uint32_t v_kds2_ub_h2)
    {
        ub_to_l1_v_kds1_h2(loop_id, v_kds2_h2, v_kds2_ub_h2);
    }
    __aicore__ inline void ub_to_gm_out1_h2(int loop_id, uint32_t out1_ub_h2, uint32_t out_index = 1,
                                            uint32_t output_lane = 0)
    {
        kdaImp2.StoreOutput(addrUB[out1_ub_h2] * 512, loop_id, out_index - 1);
    }
    __aicore__ inline void ub_to_l1_mm_h2(int loop_id, uint32_t mm_h2, uint32_t m_ub_h2)
    {
        auto m_ub_addr = Ub(addrUB[m_ub_h2] * 512);
        auto mm_addr = L1b(addrL1[mm_h2] * 1024 + 32 * 32 * 2 * kdaImp2.subid);
        ub_l1_single<32, 32, 2>(m_ub_addr, mm_addr);
    }
    __aicore__ inline void ub_to_l1_s1_h2(int loop_id, uint32_t s1_h2, uint32_t ss1_ub_h2, uint32_t s1_ub_h2,
                                          bool is_s1 = true)
    {
        auto s1_ub_addr = Ub(addrUB[s1_ub_h2] * 512);
        if (is_s1 && loop_id == 0 && !kdaImp2.initial) {
            s1_ub_addr = Ub((uint32_t)(uint64_t)kdaImp2.state32);
        }
        auto s1_addr = L1b(addrL1[s1_h2] * 1024 + 64 * 16 * 2 * kdaImp2.subid);

        ub_l1_dst_strided_nz<64, 128, 2>(s1_ub_addr, s1_addr);
    }
    __aicore__ inline void ub_to_gm_out2_h2(int loop_id, uint32_t out2_ub_h2)
    {
        ub_to_gm_out1_h2(loop_id, out2_ub_h2, 2, 0);
    }

    // Fill starts step 0. Steady overlaps step i with i-1. Drain retires the last step.
    enum Phase { Fill, Steady, Drain };
    template <Phase phase> __aicore__ inline void Step(int iter)
    {
        AscendC::Mutex::Lock<PIPE_MTE3>(s1_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(ss1_ub_h0);
        if constexpr (phase != Fill) {
            ub_to_l1_s1_h0(iter - 1, s1_h0, ss1_ub_h0, s1_ub_h0);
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
            vec_tril_inv2_h1(iter - 1, m_ub_h1, l_ub_h1, m1_ub_h1);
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
            vec_v_kds1_h2(iter - 1, v_kds1_ub_h2, kds1_ub_h2, beta2_ub_h2);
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
            ub_to_l1_mm_h1(iter - 1, mm_h1, m_ub_h1);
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
            vec_prepare_qdkd_kikr_h0(iter - 1, qd_ub_h0, kd_ub_h0, kd2_ub_h0, qd2_ub_h0, ki_ub_h0, kr_ub_h0,
                                     gamma_pre_ub_h0, qn_ub_h0, kn_ub_h0, gamma2_pre_ub_h0);
            ub_to_l1_v_kds1_h2(iter - 1, v_kds1_h2, v_kds1_ub_h2);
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
            vec_v_kds1_h1(iter - 1, v_kds1_ub_h1, kds1_ub_h1, beta2_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(beta2_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(kds1_ub_h1);
        AscendC::Mutex::Unlock<PIPE_V>(v_kds1_ub_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub2_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(mqk_ub_h1);
        if constexpr (phase != Fill) {
            ub_to_l1_mqk_h1(iter - 1, mqk_h1, mqk_ub_h1);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mqk_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(mqk_ub_h1);
        AscendC::Mutex::Lock<PIPE_MTE3>(v_kds1_ub_h1);
        if constexpr (phase != Fill) {
            ub_to_l1_v_kds1_h1(iter - 1, v_kds1_h1, v_kds1_ub_h1);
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
            ub_to_l1_qdkd_h0(iter - 1, qd_h0, kd_h0, kd2_h0, qd2_h0, qd_ub_h0, kd_ub_h0, kd2_ub_h0, qd2_ub_h0);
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
            vec_iter_partial1_h2<0>(iter - 1, fp_s2_partial_h2, s2_partial_ub_h2, fp_s1_h2, ss1_ub_h2,
                                    s1_delta_ub1_h2, s1_delta_ub2_h2, gamma_ub_h2);
            Wait<PIPE_V, FIXtoV_UBReady>();
            vec_iter_partial1_h2<1>(iter - 1, fp_s2_partial_h2, s2_partial_ub_h2, fp_s1_h2, ss1_ub_h2,
                                    s1_delta_ub1_h2, s1_delta_ub2_h2, gamma_ub_h2);
        }
        if constexpr (phase == Drain) {
            vec_iter_partial1_h2(iter - 1, fp_s2_partial_h2, s2_partial_ub_h2, fp_s1_h2, ss1_ub_h2,
                                 s1_delta_ub1_h2, s1_delta_ub2_h2, gamma_ub_h2);
        }
        if constexpr (phase != Fill) {
            ub_to_l1_kikr_h0(iter - 1, ki_h0, kr_h0, gamma_h0, beta_h0, ki_ub_h0, kr_ub_h0, gamma_pre_ub_h0,
                             beta_ub_h0);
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
            ub_to_gm_out1_h2(iter - 1, out1_ub_h2);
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
            vec_iter_final1_h2(iter - 1, fp_s2_h2, s2_ub_h2, fp_s2_partial_h2, s2_partial_ub_h2, s1_delta_ub3_h2,
                               s1_delta_ub4_h2, gamma_ub_h2);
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
            vec_iter_partial1_h1<0>(iter - 1, fp_s2_partial_h1, s2_partial_ub_h1, fp_s1_h1, ss1_ub_h1,
                                    s1_delta_ub1_h1, s1_delta_ub2_h1, gamma_ub_h1);
            Wait<PIPE_V, FIXtoV_UBReady>();
            vec_iter_partial1_h1<1>(iter - 1, fp_s2_partial_h1, s2_partial_ub_h1, fp_s1_h1, ss1_ub_h1,
                                    s1_delta_ub1_h1, s1_delta_ub2_h1, gamma_ub_h1);
        }
        if constexpr (phase == Drain) {
            vec_iter_partial1_h1(iter - 1, fp_s2_partial_h1, s2_partial_ub_h1, fp_s1_h1, ss1_ub_h1,
                                 s1_delta_ub1_h1, s1_delta_ub2_h1, gamma_ub_h1);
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
            ub_to_l1_s2_h2(iter - 1, s2_h2, ss2_ub_h2, s2_ub_h2);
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
            vec_iter_final1_h1(iter - 1, fp_s2_h1, s2_ub_h1, fp_s2_partial_h1, s2_partial_ub_h1, s1_delta_ub3_h1,
                               s1_delta_ub4_h1, gamma_ub_h1);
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
            ub_to_gm_out1_h1(iter - 1, out1_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(out1_ub_h1);
        AscendC::Mutex::Lock<PIPE_V>(beta1_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(kn1_ub_h2);
        AscendC::Mutex::Lock<PIPE_V>(qn1_ub_h2);
        if constexpr (phase != Drain) {
            vec_prepare_g1_h2(iter, gamma1_pre_ub_h2, beta1_ub_h2, qn1_ub_h2, kn1_ub_h2);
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
            ub_to_l1_s2_h1(iter - 1, s2_h1, ss2_ub_h1, s2_ub_h1);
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
            vec_tril_h0(iter - 1, mqk_ub_h0, l_ub_h0, kdki_ub_h0, qdki_ub_h0, beta2_ub_h0);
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
            vec_tril_inv2_h0(iter - 1, m_ub_h0, l_ub_h0, m1_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(kds2_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(m_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(m_ub_h0);
        if constexpr (phase != Fill) {
            ub_to_l1_mm_h0(iter - 1, mm_h0, m_ub_h0);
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
            vec_v_kds2_h1(iter - 1, v_kds2_ub_h1, kds2_ub_h1, beta2_ub_h1);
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
            vec_v_kds1_h0(iter - 1, v_kds1_ub_h0, kds1_ub_h0, beta2_ub_h0);
            ub_to_l1_v_kds2_h1(iter - 1, v_kds2_h1, v_kds2_ub_h1);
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
            ub_to_l1_v_kds1_h0(iter - 1, v_kds1_h0, v_kds1_ub_h0);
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
            ub_to_l1_mqk_h0(iter - 1, mqk_h0, mqk_ub_h0);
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
            vec_prepare_qdkd_kikr_h2(iter, qd_ub_h2, kd_ub_h2, kd2_ub_h2, qd2_ub_h2, ki_ub_h2, kr_ub_h2,
                                     gamma_pre_ub_h2, qn_ub_h2, kn_ub_h2, gamma2_pre_ub_h2);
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
            ub_to_gm_out2_h1(iter - 1, out2_ub_h1);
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
            vec_v_kds2_h2(iter - 1, v_kds2_ub_h2, kds2_ub_h2, beta2_ub_h2);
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
            ub_to_l1_v_kds2_h2(iter - 1, v_kds2_h2, v_kds2_ub_h2);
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
            vec_iter_partial2_h1<1>(iter - 1, fp_s1_partial_h1, s1_partial_ub_h1, fp_s2_h1, ss2_ub_h1,
                                    s2_delta_ub1_h1, s2_delta_ub2_h1, gamma_ub_h1);
            Wait<PIPE_V, FIXtoV_UBReady>();
            vec_iter_partial2_h1<0>(iter - 1, fp_s1_partial_h1, s1_partial_ub_h1, fp_s2_h1, ss2_ub_h1,
                                    s2_delta_ub1_h1, s2_delta_ub2_h1, gamma_ub_h1);
        }
        if constexpr (phase == Drain) {
            vec_iter_partial2_h1(iter - 1, fp_s1_partial_h1, s1_partial_ub_h1, fp_s2_h1, ss2_ub_h1,
                                 s2_delta_ub1_h1, s2_delta_ub2_h1, gamma_ub_h1);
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
            ub_to_l1_kikr_h2(iter, ki_h2, kr_h2, gamma_h2, beta_h2, ki_ub_h2, kr_ub_h2, gamma_pre_ub_h2,
                             beta_ub_h2);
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
            vec_iter_partial1_h0<1>(iter - 1, fp_s2_partial_h0, s2_partial_ub_h0, fp_s1_h0, ss1_ub_h0,
                                    s1_delta_ub1_h0, s1_delta_ub2_h0, gamma_ub_h0);
            Wait<PIPE_V, FIXtoV_UBReady>();
            vec_iter_partial1_h0<0>(iter - 1, fp_s2_partial_h0, s2_partial_ub_h0, fp_s1_h0, ss1_ub_h0,
                                    s1_delta_ub1_h0, s1_delta_ub2_h0, gamma_ub_h0);
        }
        if constexpr (phase != Drain) {
            ub_to_l1_qdkd_h2(iter, qd_h2, kd_h2, kd2_h2, qd2_h2, qd_ub_h2, kd_ub_h2, kd2_ub_h2, qd2_ub_h2);
        }
        if constexpr (phase == Drain) {
            vec_iter_partial1_h0(iter - 1, fp_s2_partial_h0, s2_partial_ub_h0, fp_s1_h0, ss1_ub_h0,
                                 s1_delta_ub1_h0, s1_delta_ub2_h0, gamma_ub_h0);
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
            vec_prepare_g1_h1(iter, gamma1_pre_ub_h1, beta1_ub_h1, qn1_ub_h1, kn1_ub_h1);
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
            vec_iter_final2_h1(iter - 1, fp_s1_h1, s1_ub_h1, fp_s1_partial_h1, s1_partial_ub_h1, s2_delta_ub3_h1,
                               s2_delta_ub4_h1, gamma_ub_h1);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub3_h1);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub4_h1);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub3_h2);
            syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub1_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_h1);
        if constexpr (phase == Fill) {
            kdaImp1.PackInitial(addrUB[s1_ub_h1] * 512);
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
            vec_iter_final1_h0(iter - 1, fp_s2_h0, s2_ub_h0, fp_s2_partial_h0, s2_partial_ub_h0, s1_delta_ub3_h0,
                               s1_delta_ub4_h0, gamma_ub_h0);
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
            ub_to_l1_s2_h0(iter - 1, s2_h0, ss2_ub_h0, s2_ub_h0);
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
            vec_iter_partial2_h2<0>(iter - 1, fp_s1_partial_h2, s1_partial_ub_h2, fp_s2_h2, ss2_ub_h2,
                                    s2_delta_ub1_h2, s2_delta_ub2_h2, gamma_ub_h2);
            Wait<PIPE_V, FIXtoV_UBReady>();
            vec_iter_partial2_h2<1>(iter - 1, fp_s1_partial_h2, s1_partial_ub_h2, fp_s2_h2, ss2_ub_h2,
                                    s2_delta_ub1_h2, s2_delta_ub2_h2, gamma_ub_h2);
        }
        if constexpr (phase == Drain) {
            vec_iter_partial2_h2(iter - 1, fp_s1_partial_h2, s1_partial_ub_h2, fp_s2_h2, ss2_ub_h2,
                                 s2_delta_ub1_h2, s2_delta_ub2_h2, gamma_ub_h2);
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
            vec_iter_final2_h2(iter - 1, fp_s1_h2, s1_ub_h2, fp_s1_partial_h2, s1_partial_ub_h2, s2_delta_ub3_h2,
                               s2_delta_ub4_h2, gamma_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub4_h2);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub_h2);
        }
        if constexpr (phase == Fill) {
            kdaImp2.PackInitial(addrUB[s1_ub_h2] * 512);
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
            ub_to_gm_out1_h0(iter - 1, out1_ub_h0);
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
            vec_v_kds2_h0(iter - 1, v_kds2_ub_h0, kds2_ub_h0, beta2_ub_h0);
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
            vec_prepare_qdkd_kikr_h1(iter, qd_ub_h1, kd_ub_h1, kd2_ub_h1, qd2_ub_h1, ki_ub_h1, kr_ub_h1,
                                     gamma_pre_ub_h1, qn_ub_h1, kn_ub_h1, gamma2_pre_ub_h1);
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
            ub_to_l1_v_kds2_h0(iter - 1, v_kds2_h0, v_kds2_ub_h0);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2_h0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds2_ub_h0);
        if constexpr (phase != Fill) {
            syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out2_ub_h2);
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(ss1_ub_h2);
        AscendC::Mutex::Lock<PIPE_MTE3>(s1_ub_h2);
        if constexpr (phase != Drain) {
            ub_to_l1_s1_h2(iter, s1_h2, ss1_ub_h2, s1_ub_h2);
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
            ub_to_gm_out2_h2(iter - 1, out2_ub_h2);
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
            vec_tril_h2(iter, mqk_ub_h2, l_ub_h2, kdki_ub_h2, qdki_ub_h2, beta2_ub_h2);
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
            ub_to_l1_qdkd_h1(iter, qd_h1, kd_h1, kd2_h1, qd2_h1, qd_ub_h1, kd_ub_h1, kd2_ub_h1, qd2_ub_h1);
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
            vec_iter_partial2_h0<0>(iter - 1, fp_s1_partial_h0, s1_partial_ub_h0, fp_s2_h0, ss2_ub_h0,
                                    s2_delta_ub1_h0, s2_delta_ub2_h0, gamma_ub_h0);
            Wait<PIPE_V, FIXtoV_UBReady>();
            vec_iter_partial2_h0<1>(iter - 1, fp_s1_partial_h0, s1_partial_ub_h0, fp_s2_h0, ss2_ub_h0,
                                    s2_delta_ub1_h0, s2_delta_ub2_h0, gamma_ub_h0);
        }
        if constexpr (phase == Drain) {
            vec_iter_partial2_h0(iter - 1, fp_s1_partial_h0, s1_partial_ub_h0, fp_s2_h0, ss2_ub_h0,
                                 s2_delta_ub1_h0, s2_delta_ub2_h0, gamma_ub_h0);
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
            ub_to_l1_kikr_h1(iter, ki_h1, kr_h1, gamma_h1, beta_h1, ki_ub_h1, kr_ub_h1, gamma_pre_ub_h1,
                             beta_ub_h1);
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
            vec_tril_inv2_h2(iter, m_ub_h2, l_ub_h2, m1_ub_h2);
        }
        AscendC::Mutex::Unlock<PIPE_V>(m1_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(l_ub_h2);
        AscendC::Mutex::Unlock<PIPE_V>(m_ub_h2);
        if constexpr (phase != Fill) {
            Wait<PIPE_MTE3, FIXtoMTE3_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE3>(out2_ub_h0);
        if constexpr (phase != Fill) {
            ub_to_gm_out2_h0(iter - 1, out2_ub_h0);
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
            vec_iter_final2_h0(iter - 1, fp_s1_h0, s1_ub_h0, fp_s1_partial_h0, s1_partial_ub_h0, s2_delta_ub3_h0,
                               s2_delta_ub4_h0, gamma_ub_h0);
        }
        AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub3_h0);
        AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub4_h0);
        if constexpr (phase != Drain) {
            syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta2_ub_h1);
        }
        if constexpr (phase == Fill) {
            kdaImp0.PackInitial(addrUB[s1_ub_h0] * 512);
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_ub_h0);
        AscendC::Mutex::Unlock<PIPE_V>(fp_s1_h0);
        AscendC::Mutex::Lock<PIPE_MTE3>(m_ub_h2);
        if constexpr (phase != Drain) {
            ub_to_l1_mm_h2(iter, mm_h2, m_ub_h2);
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
            vec_prepare_g1_h0(iter, gamma1_pre_ub_h0, beta1_ub_h0, qn1_ub_h0, kn1_ub_h0);
            ub_to_l1_s1_h1(iter, s1_h1, ss1_ub_h1, s1_ub_h1);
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
            ub_to_l1_mqk_h2(iter, mqk_h2, mqk_ub_h2);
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
            vec_tril_h1(iter, mqk_ub_h1, l_ub_h1, kdki_ub_h1, qdki_ub_h1, beta2_ub_h1);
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
