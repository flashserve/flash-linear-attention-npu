#pragma once

#include "chunk_kda_bwd_32_matmul.h"
#include "chunk_kda_bwd_32_vec.h"

namespace KdaBackward {
// Keep mutex ownership balanced even on the first and last iteration.
template <bool Wide>
template <Phase phase>
__aicore__ inline void Cube<Wide>::Step(int iter, int pairs)
{
    AscendC::Mutex::Lock<PIPE_MTE2>(dhu_l1);
    if constexpr (phase != Phase::Drain) {
        dhu_load_impl<0>(iter, dhu_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE2>(dhu_l1);

    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dvbc_u1);
        fin_dvb_fix_impl<1>(iter - 1, fin_dvb_u1, fin_dvbc_u1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dvbc_u1);
        syncCV.Signal<FIXtoV_UBReady>();
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(dhu_l1);
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(dhu_tqa);
        dhu_tq_load_impl<0>(iter, dhu_tqa, dhu_tqb, dhu_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_l1);
    if constexpr (phase != Phase::Drain) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(dhu_tqa);
    }

    AscendC::Mutex::Lock<PIPE_MTE2>(prep_l1);
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(dhu_tqc);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(dhu_tqa);
        dhu_tq_mmad_impl<0>(iter, dhu_tqc, dhu_tqa, dhu_tqb);
        prep_load_impl<0>(iter, prep_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE2>(prep_l1);
    if constexpr (phase != Phase::Drain) {
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(dhu_tqc);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(dhu_tqa);
    }

    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<VtoMTE1_UBRelease, 1>();
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(dhu_rh_l1_u1);
    if constexpr (phase != Phase::Fill) {
        dhu_rh_load_impl<1>(iter - 1, dhu_rh_full_u1, dhu_rh_l1_u1);
        syncCV.Signal<MTE1toV_UBReady>();
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_rh_l1_u1);

    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<MTE3toFIX_UBRelease, 1>();
        syncCV.Wait<MTE3toMTE1_L1Ready, 3>();
        syncCV.Wait<MTE3toMTE1_L1Ready, 5>();
    }

    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a0);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_b1_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(prep_qc);
        prep_dq_fix_impl<0>(iter - 1, prep_dq_ub, prep_qc);
        fin_ix1_t0_load_impl<0>(iter - 1, fin_ix1a0, fin_ix1b0, prep_da, fin_dak_l1, fin_kneg_b1_l1);
        syncCV.Signal<FIXtoV_UBReady>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_b1_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(prep_qc);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_b1_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_b1_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a0);
        fin_iy1_t0_load_impl<0>(iter - 1, fin_iy1a0, fin_iy1b0, prep_da, fin_dak_l1, fin_qpos_b1_l1,
                                fin_bkpos_b1_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_b1_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a0);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_b1_l1);

    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_ix1c0);
        fin_ix1_t0_mmad_impl<0>(iter - 1, fin_ix1c0, fin_ix1a0, fin_ix1b0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a0);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a0);
        fin_ix0_t0_load_impl<0>(iter - 1, fin_ix0a0, fin_ix0b0, prep_da, fin_dak_l1, fin_kneg_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a0);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_iy1c0);
        fin_iy1_t0_mmad_impl<0>(iter - 1, fin_iy1c0, fin_iy1a0, fin_iy1b0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a0);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_l1);
    if constexpr (phase != Phase::Fill) {
        fin_ix0_t1_load_impl<0>(iter - 1, fin_ix0a1, fin_ix0b1, prep_da, fin_dak_l1, fin_kneg_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_ix0c0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a0);
        fin_ix0_t0_mmad_impl<0>(iter - 1, fin_ix0c0, fin_ix0a0, fin_ix0b0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a0);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_b1_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_b1_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a1);
        fin_iy1_t1_load_impl<0>(iter - 1, fin_iy1a1, fin_iy1b1, prep_da, fin_dak_l1, fin_qpos_b1_l1,
                                fin_bkpos_b1_l1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_b1_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_b1_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a1);
        fin_ix0_t1_mmad_impl<0>(iter - 1, fin_ix0c1, fin_ix0a1, fin_ix0b1, fin_ix0c0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a2);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_l1);
    if constexpr (phase != Phase::Fill) {
        fin_ix0_t2_load_impl<0>(iter - 1, fin_ix0a2, fin_ix0b2, prep_da, fin_dak_l1, fin_kneg_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a2);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a1);
        fin_iy1_t1_mmad_impl<0>(iter - 1, fin_iy1c1, fin_iy1a1, fin_iy1b1, fin_iy1c0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a1);
        syncCV.Wait<MTE3toMTE1_L1Ready, 3>();
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_bke_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(dhu_twa_u1);
        dhu_tw_load_impl<1>(iter - 1, dhu_twa_u1, dhu_twb_u1, fin_bke_l1_u1, fin_dw_l1_u1);
        syncCV.Signal<MTE1toMTE3_L1Release>();
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(dhu_twa_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bke_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a2);
        fin_ix0_t2_mmad_impl<0>(iter - 1, fin_ix0c2, fin_ix0a2, fin_ix0b2, fin_ix0c1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a2);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_ix0c2);
    }

    AscendC::Mutex::Lock<PIPE_MTE2>(dhu_kg_l1);
    if constexpr (phase != Phase::Drain) {
        dhu_kg_load_impl<0>(iter, dhu_kg_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE2>(dhu_kg_l1);

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a0);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_l1);
    if constexpr (phase != Phase::Fill) {
        fin_iy0_t0_load_impl<0>(iter - 1, fin_iy0a0, fin_iy0b0, prep_da, fin_dak_l1, fin_qpos_l1, fin_bkpos_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a0);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(dhu_twa_u1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(dhu_twc_u1);
        dhu_tw_mmad_impl<1>(iter - 1, dhu_twc_u1, dhu_twa_u1, dhu_twb_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(dhu_twa_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(dhu_twc_u1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
    if constexpr (phase != Phase::Fill) {
        fin_iy0_t1_load_impl<0>(iter - 1, fin_iy0a1, fin_iy0b1, prep_da, fin_dak_l1, fin_qpos_l1, fin_bkpos_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_iy0c0);
        fin_iy0_t0_mmad_impl<0>(iter - 1, fin_iy0c0, fin_iy0a0, fin_iy0b0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a0);
        syncCV.Wait<MTE3toFIX_UBRelease, 2>();
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(dhu_twc_u1);
        dhu_tw_fix_impl<1>(iter - 1, dhu_tw_u1, dhu_twc_u1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(dhu_twc_u1);
        syncCV.Signal<FIXtoV_UBReady>();
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_b1_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
    if constexpr (phase != Phase::Fill) {
        fin_ix1_t1_load_impl<0>(iter - 1, fin_ix1a1, fin_ix1b1, prep_da, fin_dak_l1, fin_kneg_b1_l1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_b1_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a1);
        fin_iy0_t1_mmad_impl<0>(iter - 1, fin_iy0c1, fin_iy0a1, fin_iy0b1, fin_iy0c0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a2);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
    if constexpr (phase != Phase::Fill) {
        fin_iy0_t2_load_impl<0>(iter - 1, fin_iy0a2, fin_iy0b2, prep_da, fin_dak_l1, fin_qpos_l1, fin_bkpos_l1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a2);
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_l1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a1);
        fin_ix1_t1_mmad_impl<0>(iter - 1, fin_ix1c1, fin_ix1a1, fin_ix1b1, fin_ix1c0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a2);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_b1_l1);
    if constexpr (phase != Phase::Fill) {
        fin_ix1_t2_load_impl<0>(iter - 1, fin_ix1a2, fin_ix1b2, prep_da, fin_dak_l1, fin_kneg_b1_l1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a2);
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_b1_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a2);
        fin_iy0_t2_mmad_impl<0>(iter - 1, fin_iy0c2, fin_iy0a2, fin_iy0b2, fin_iy0c1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a2);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_iy0c2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a2);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_b1_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_b1_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
    if constexpr (phase != Phase::Fill) {
        fin_iy1_t2_load_impl<0>(iter - 1, fin_iy1a2, fin_iy1b2, prep_da, fin_dak_l1, fin_qpos_b1_l1,
                                fin_bkpos_b1_l1);
    }
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_b1_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_b1_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a2);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a2);
        fin_ix1_t2_mmad_impl<0>(iter - 1, fin_ix1c2, fin_ix1a2, fin_ix1b2, fin_ix1c1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a2);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_ix1c2);
        syncCV.Wait<MTE3toMTE1_UBRelease, 1>();
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_gate_state_l1);
    if constexpr (phase != Phase::Fill) {
        fin_gate_state_load_impl<0>(iter - 1, fin_gate_state_remote, fin_gate_state_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_gate_state_l1);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE1toV_UBReady>();
    }
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a2);
        fin_iy1_t2_mmad_impl<0>(iter - 1, fin_iy1c2, fin_iy1a2, fin_iy1b2, fin_iy1c1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a2);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_iy1c2);
        syncCV.Wait<MTE3toFIX_UBRelease, 1>();
    }

    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<VtoFIX_UBRelease, 1>();
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba_u1);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_ix1c2);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_ix0c2);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_iy1c2);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_iy0c2);
        fin_intra_fix_impl<0>(iter - 1, fin_x_ub, fin_y_ub, fin_z_ub, fin_ix0c2, fin_ix1c2, fin_iy0c2, fin_iy1c2);
        fin_dkgb_load_impl<1>(iter - 1, fin_dkgba_u1, fin_dkgbb_u1, fin_dw_l1_u1, prep_l1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1_u1);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<FIXtoV_UBReady>();
        syncCV.Signal<FIXtoV_UBReady>();
        syncCV.Signal<FIXtoV_UBReady>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_ix0c2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba_u1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_iy1c2);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_iy0c2);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_ix1c2);
    }

    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dkgbc0_u1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba_u1);
        fin_dkgb_mmad_impl<1>(iter - 1, fin_dkgbc0_u1, fin_dkgba_u1, fin_dkgbb_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(prep_qa_u1);
        prep_dq_load_impl<1>(iter - 1, prep_qa_u1, prep_qb_u1, prep_l1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(prep_qa_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE2>(fin_l1);
    if constexpr (phase != Phase::Drain) {
        fin_load_l1_impl<0>(iter, fin_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE2>(fin_l1);
    if constexpr (phase == Phase::Fill) {
        syncCV.Wait<VtoFIX_UBRelease, 1>();
    }
    if constexpr (phase == Phase::Steady) {
        syncCV.Wait<VtoFIX_UBRelease, 2>();
    }
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(dhu_tqc);
        dhu_tq_fix_impl<0>(iter, dhu_tq, dhu_tqc);
        syncCV.Signal<FIXtoV_UBReady>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(dhu_tqc);
    }
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(prep_qa_u1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(prep_qc_u1);
        prep_dq_mmad_impl<1>(iter - 1, prep_qc_u1, prep_qa_u1, prep_qb_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(prep_qa_u1);
    }

    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(prep_qc_u1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_daka_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1_u1);
    if constexpr (phase != Phase::Fill) {
        fin_dak_load_impl<1>(iter - 1, fin_daka_u1, fin_dakb_u1, prep_l1_u1, fin_dw_l1_u1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_daka_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_daka_u1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dakc_u1);
        fin_dak_mmad_impl<1>(iter - 1, fin_dakc_u1, fin_daka_u1, fin_dakb_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dakc_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_daka_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1);
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(prep_va);
        prep_dv0_load_impl<0>(iter, prep_va, prep_vb, prep_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1);
    if constexpr (phase != Phase::Drain) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(prep_va);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(prep_vc);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(prep_va);
        prep_dv0_mmad_impl<0>(iter, prep_vc, prep_va, prep_vb);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(prep_va);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(prep_vc);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(prep_aa_u1);
        prep_daqk_load_impl<1>(iter - 1, prep_aa_u1, prep_ab_u1, prep_l1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(prep_aa_u1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba1_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1_u1);
    if constexpr (phase != Phase::Fill) {
        fin_dkgb_residual_load_impl<1>(iter - 1, fin_dkgba1_u1, fin_dkgbb1_u1, fin_dw_l1_u1, prep_l1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba1_u1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(prep_aa_u1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(prep_ac_u1);
        prep_daqk_mmad_impl<1>(iter - 1, prep_ac_u1, prep_aa_u1, prep_ab_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(prep_ac_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(prep_aa_u1);
    }
    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<VtoMTE1_UBRelease, 1>();
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1);
    if constexpr (phase != Phase::Drain) {
        dhu_h_load_impl<0>(iter, dhu_h_ub, prep_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toV_UBReady>();
    }
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba1_u1);
        fin_dkgb_residual_mmad_impl<1>(iter - 1, fin_dkgbc_u1, fin_dkgba1_u1, fin_dkgbb1_u1, fin_dkgbc0_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba1_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dkgbc_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(dhu_dh_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dksa_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_l1_u1);
    if constexpr (phase != Phase::Fill) {
        fin_dks_load_impl<1>(iter - 1, fin_dksa_u1, fin_dksb_u1, fin_l1_u1, dhu_dh_l1_u1);
    }
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_dh_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dksa_u1);
    }

    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(prep_vc);
        prep_dv0_fix_impl<0>(iter, prep_dv0_ub, prep_vc);
        syncCV.Signal<FIXtoV_UBReady>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(prep_vc);
    }

    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dksc_u1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dksa_u1);
        fin_dks_mmad_impl<1>(iter - 1, fin_dksc_u1, fin_dksa_u1, fin_dksb_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dksa_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dksc_u1);
    }
    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<MTE3toMTE1_L1Ready, 2>();
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(dhu_dsa);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(dhu_dh_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(dhu_kg_l1);
    if constexpr (phase != Phase::Drain) {
        dhu_dvs_load_impl<0>(iter, dhu_dsa, dhu_dsb, dhu_kg_l1, dhu_dh_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_dh_l1);
    if constexpr (phase != Phase::Drain) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(dhu_dsa);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_kg_l1);
    if (phase == Phase::Steady || (phase == Phase::Drain && pairs > 1)) {
        syncCV.Wait<VtoFIX_UBRelease, 2>();
    }
    if ((phase == Phase::Drain && pairs == 1)) {
        syncCV.Wait<VtoFIX_UBRelease, 1>();
    }
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dkgbc_u1);
        fin_dkgb_fix_impl<1>(iter - 1, fin_dkgb_u1, fin_dkgbc_u1);
        syncCV.Signal<FIXtoV_UBReady>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dkgbc_u1);
    }

    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(dhu_dsc);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(dhu_dsa);
        dhu_dvs_mmad_impl<0>(iter, dhu_dsc, dhu_dsa, dhu_dsb);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(dhu_dsc);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(dhu_dsa);
    }
    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<MTE3toMTE1_L1Ready, 1>();
        syncCV.Wait<VtoMTE1_UBRelease, 1>();
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(gate_suffix_l1);
    if constexpr (phase != Phase::Fill) {
        gate_suffix_load_impl<0>(iter - 1, gate_suffix_remote, gate_suffix_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(gate_suffix_l1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE1toV_UBReady>();
    }
    if constexpr (phase == Phase::Fill) {
        syncCV.Wait<VtoFIX_UBRelease, 1>();
    }
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(dhu_dsc);
        dhu_dvs_fix_impl<0>(iter, dhu_ds_acc, dhu_dsc);
        syncCV.Signal<FIXtoV_UBReady>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(dhu_dsc);
    }
    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<MTE3toFIX_UBRelease, 1>();
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dksc_u1);
        fin_dks_fix_impl<1>(iter - 1, fin_dks_u1, fin_dksc_u1);
        syncCV.Signal<FIXtoV_UBReady>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dksc_u1);
    }

    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<MTE3toMTE1_L1Ready, 1>();
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dvba);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(dhu_dvs_l1);
    if constexpr (phase != Phase::Drain) {
        fin_dvb_load_impl<0>(iter, fin_dvba, fin_dvbb, fin_l1, dhu_dvs_l1);
    }
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    if constexpr (phase != Phase::Drain) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dvba);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_dvs_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_l1);
    if constexpr (phase == Phase::Steady) {
        syncCV.Wait<MTE3toFIX_UBRelease, 3>();
    }
    if constexpr (phase == Phase::Drain) {
        syncCV.Wait<MTE3toFIX_UBRelease, 2>();
    }
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dakc_u1);
        fin_dak_fix_impl<1>(iter - 1, fin_dak_raw_u1, fin_dakc_u1);
        syncCV.Signal<FIXtoV_UBReady>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dakc_u1);
    }
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dvbc);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dvba);
        fin_dvb_mmad_impl<0>(iter, fin_dvbc, fin_dvba, fin_dvbb);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dvba);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dvbc);
    }

    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(prep_ac_u1);
        prep_daqk_fix_impl<1>(iter - 1, prep_da_raw_u1, prep_ac_u1);
        syncCV.Signal<FIXtoV_UBReady>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(prep_ac_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE2>(dhu_l1_u1);
    if constexpr (phase != Phase::Drain) {
        dhu_load_impl<1>(iter, dhu_l1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE2>(dhu_l1_u1);
    if constexpr (phase == Phase::Fill) {
        syncCV.Wait<MTE3toFIX_UBRelease, 1>();
    }
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dvbc);
        fin_dvb_fix_impl<0>(iter, fin_dvb, fin_dvbc);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dvbc);
        syncCV.Signal<FIXtoV_UBReady>();
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(dhu_l1_u1);
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(dhu_tqa_u1);
        dhu_tq_load_impl<1>(iter, dhu_tqa_u1, dhu_tqb_u1, dhu_l1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_l1_u1);
    if constexpr (phase != Phase::Drain) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(dhu_tqa_u1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(dhu_tqc_u1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(dhu_tqa_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE2>(prep_l1_u1);
    if constexpr (phase != Phase::Drain) {
        prep_load_impl<1>(iter, prep_l1_u1);
        dhu_tq_mmad_impl<1>(iter, dhu_tqc_u1, dhu_tqa_u1, dhu_tqb_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(dhu_tqc_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(dhu_tqa_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE2>(prep_l1_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<VtoMTE1_UBRelease, 1>();
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(dhu_rh_l1);
    if constexpr (phase != Phase::Drain) {
        dhu_rh_load_impl<0>(iter, dhu_rh_full, dhu_rh_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_rh_l1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toV_UBReady>();
    }
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }

    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<MTE3toMTE1_L1Ready, 7>();
    }

    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<VtoFIX_UBRelease, 1>();
        syncCV.Wait<MTE3toMTE1_L1Ready, 1>();
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_b1_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a0_u1);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(prep_qc_u1);
        fin_ix1_t0_load_impl<1>(iter - 1, fin_ix1a0_u1, fin_ix1b0_u1, prep_da_u1, fin_dak_l1_u1, fin_kneg_b1_l1_u1);
        prep_dq_fix_impl<1>(iter - 1, prep_dq_ub_u1, prep_qc_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a0_u1);
        syncCV.Signal<FIXtoV_UBReady>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_b1_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(prep_qc_u1);
    }

    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a0_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_b1_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_b1_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
    if constexpr (phase != Phase::Fill) {
        fin_iy1_t0_load_impl<1>(iter - 1, fin_iy1a0_u1, fin_iy1b0_u1, prep_da_u1, fin_dak_l1_u1, fin_qpos_b1_l1_u1,
                                fin_bkpos_b1_l1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_b1_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a0_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_b1_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);

    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_ix1c0_u1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a0_u1);
        fin_ix1_t0_mmad_impl<1>(iter - 1, fin_ix1c0_u1, fin_ix1a0_u1, fin_ix1b0_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a0_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a0_u1);
        fin_ix0_t0_load_impl<1>(iter - 1, fin_ix0a0_u1, fin_ix0b0_u1, prep_da_u1, fin_dak_l1_u1, fin_kneg_l1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a0_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_iy1c0_u1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a0_u1);
        fin_iy1_t0_mmad_impl<1>(iter - 1, fin_iy1c0_u1, fin_iy1a0_u1, fin_iy1b0_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a0_u1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a1_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
    if constexpr (phase != Phase::Fill) {
        fin_ix0_t1_load_impl<1>(iter - 1, fin_ix0a1_u1, fin_ix0b1_u1, prep_da_u1, fin_dak_l1_u1, fin_kneg_l1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_ix0c0_u1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a0_u1);
        fin_ix0_t0_mmad_impl<1>(iter - 1, fin_ix0c0_u1, fin_ix0a0_u1, fin_ix0b0_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a0_u1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a1_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_b1_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_b1_l1_u1);
    if constexpr (phase != Phase::Fill) {
        fin_iy1_t1_load_impl<1>(iter - 1, fin_iy1a1_u1, fin_iy1b1_u1, prep_da_u1, fin_dak_l1_u1, fin_qpos_b1_l1_u1,
                                fin_bkpos_b1_l1_u1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_b1_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_b1_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a1_u1);
        fin_ix0_t1_mmad_impl<1>(iter - 1, fin_ix0c1_u1, fin_ix0a1_u1, fin_ix0b1_u1, fin_ix0c0_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a1_u1);
    }

    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a2_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
    if constexpr (phase != Phase::Fill) {
        fin_ix0_t2_load_impl<1>(iter - 1, fin_ix0a2_u1, fin_ix0b2_u1, prep_da_u1, fin_dak_l1_u1, fin_kneg_l1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a2_u1);
    }
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a1_u1);
        fin_iy1_t1_mmad_impl<1>(iter - 1, fin_iy1c1_u1, fin_iy1a1_u1, fin_iy1b1_u1, fin_iy1c0_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a1_u1);
    }
    if constexpr (phase == Phase::Fill) {
        syncCV.Wait<MTE3toMTE1_L1Ready, 2>();
    }
    if constexpr (phase == Phase::Steady) {
        syncCV.Wait<MTE3toMTE1_L1Ready, 3>();
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_bke_l1);
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(dhu_twa);
        dhu_tw_load_impl<0>(iter, dhu_twa, dhu_twb, fin_bke_l1, fin_dw_l1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(dhu_twa);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bke_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a2_u1);
        fin_ix0_t2_mmad_impl<1>(iter - 1, fin_ix0c2_u1, fin_ix0a2_u1, fin_ix0b2_u1, fin_ix0c1_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_ix0c2_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a2_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE2>(dhu_kg_l1_u1);
    if constexpr (phase != Phase::Drain) {
        dhu_kg_load_impl<1>(iter, dhu_kg_l1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE2>(dhu_kg_l1_u1);

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a0_u1);
        fin_iy0_t0_load_impl<1>(iter - 1, fin_iy0a0_u1, fin_iy0b0_u1, prep_da_u1, fin_dak_l1_u1, fin_qpos_l1_u1,
                                fin_bkpos_l1_u1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a0_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_l1_u1);
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(dhu_twc);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(dhu_twa);
        dhu_tw_mmad_impl<0>(iter, dhu_twc, dhu_twa, dhu_twb);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(dhu_twa);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(dhu_twc);
    }
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a1_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
    if constexpr (phase != Phase::Fill) {
        fin_iy0_t1_load_impl<1>(iter - 1, fin_iy0a1_u1, fin_iy0b1_u1, prep_da_u1, fin_dak_l1_u1, fin_qpos_l1_u1,
                                fin_bkpos_l1_u1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_iy0c0_u1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a0_u1);
        fin_iy0_t0_mmad_impl<1>(iter - 1, fin_iy0c0_u1, fin_iy0a0_u1, fin_iy0b0_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a0_u1);
    }
    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<MTE3toFIX_UBRelease, 1>();
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(dhu_twc);
        dhu_tw_fix_impl<0>(iter, dhu_tw, dhu_twc);
        syncCV.Signal<FIXtoV_UBReady>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(dhu_twc);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a1_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_b1_l1_u1);
    if constexpr (phase != Phase::Fill) {
        fin_ix1_t1_load_impl<1>(iter - 1, fin_ix1a1_u1, fin_ix1b1_u1, prep_da_u1, fin_dak_l1_u1, fin_kneg_b1_l1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_b1_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a1_u1);
        fin_iy0_t1_mmad_impl<1>(iter - 1, fin_iy0c1_u1, fin_iy0a1_u1, fin_iy0b1_u1, fin_iy0c0_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a1_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a2_u1);
        fin_iy0_t2_load_impl<1>(iter - 1, fin_iy0a2_u1, fin_iy0b2_u1, prep_da_u1, fin_dak_l1_u1, fin_qpos_l1_u1,
                                fin_bkpos_l1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a2_u1);
    }
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a1_u1);
        fin_ix1_t1_mmad_impl<1>(iter - 1, fin_ix1c1_u1, fin_ix1a1_u1, fin_ix1b1_u1, fin_ix1c0_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a1_u1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a2_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_b1_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
    if constexpr (phase != Phase::Fill) {
        fin_ix1_t2_load_impl<1>(iter - 1, fin_ix1a2_u1, fin_ix1b2_u1, prep_da_u1, fin_dak_l1_u1, fin_kneg_b1_l1_u1);
    }
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_b1_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a2_u1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a2_u1);
        fin_iy0_t2_mmad_impl<1>(iter - 1, fin_iy0c2_u1, fin_iy0a2_u1, fin_iy0b2_u1, fin_iy0c1_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a2_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_iy0c2_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a2_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_b1_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_b1_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
    if constexpr (phase != Phase::Fill) {
        fin_iy1_t2_load_impl<1>(iter - 1, fin_iy1a2_u1, fin_iy1b2_u1, prep_da_u1, fin_dak_l1_u1, fin_qpos_b1_l1_u1,
                                fin_bkpos_b1_l1_u1);
    }
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a2_u1);
    }
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_b1_l1_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_b1_l1_u1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a2_u1);
        fin_ix1_t2_mmad_impl<1>(iter - 1, fin_ix1c2_u1, fin_ix1a2_u1, fin_ix1b2_u1, fin_ix1c1_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a2_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_ix1c2_u1);
        syncCV.Wait<MTE3toMTE1_UBRelease, 1>();
    }
    if constexpr (phase == Phase::Drain) {
        syncCV.Wait<MTE3toMTE1_L1Ready, 1>();
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_gate_state_l1_u1);
    if constexpr (phase != Phase::Fill) {
        fin_gate_state_load_impl<1>(iter - 1, fin_gate_state_remote_u1, fin_gate_state_l1_u1);
    }
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_gate_state_l1_u1);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE1toV_UBReady>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a2_u1);
        fin_iy1_t2_mmad_impl<1>(iter - 1, fin_iy1c2_u1, fin_iy1a2_u1, fin_iy1b2_u1, fin_iy1c1_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a2_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_iy1c2_u1);
        syncCV.Wait<MTE3toFIX_UBRelease, 3>();
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_ix1c2_u1);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_iy1c2_u1);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_ix0c2_u1);
    }
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba);
    }
    if constexpr (phase != Phase::Fill) {
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_iy0c2_u1);
        fin_intra_fix_impl<1>(iter - 1, fin_x_ub_u1, fin_y_ub_u1, fin_z_ub_u1, fin_ix0c2_u1, fin_ix1c2_u1,
                              fin_iy0c2_u1, fin_iy1c2_u1);
    }
    if constexpr (phase != Phase::Drain) {
        fin_dkgb_load_impl<0>(iter, fin_dkgba, fin_dkgbb, fin_dw_l1, prep_l1);
    }
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_iy0c2_u1);
        syncCV.Signal<FIXtoV_UBReady>();
        syncCV.Signal<FIXtoV_UBReady>();
        syncCV.Signal<FIXtoV_UBReady>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1);
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_iy1c2_u1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_ix0c2_u1);
    }
    if constexpr (phase != Phase::Drain) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba);
    }
    if constexpr (phase != Phase::Fill) {
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_ix1c2_u1);
    }

    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dkgbc0);
        fin_dkgb_mmad_impl<0>(iter, fin_dkgbc0, fin_dkgba, fin_dkgbb);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(prep_qa);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1);
    if constexpr (phase != Phase::Drain) {
        prep_dq_load_impl<0>(iter, prep_qa, prep_qb, prep_l1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(prep_qa);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1);
    AscendC::Mutex::Lock<PIPE_MTE2>(fin_l1_u1);
    if constexpr (phase != Phase::Drain) {
        fin_load_l1_impl<1>(iter, fin_l1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE2>(fin_l1_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<VtoFIX_UBRelease, 1>();
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(dhu_tqc_u1);
        dhu_tq_fix_impl<1>(iter, dhu_tq_u1, dhu_tqc_u1);
        syncCV.Signal<FIXtoV_UBReady>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(dhu_tqc_u1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(prep_qc);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(prep_qa);
        prep_dq_mmad_impl<0>(iter, prep_qc, prep_qa, prep_qb);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(prep_qc);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(prep_qa);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1);
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_daka);
        fin_dak_load_impl<0>(iter, fin_daka, fin_dakb, prep_l1, fin_dw_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1);
    if constexpr (phase != Phase::Drain) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_daka);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1);
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dakc);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_daka);
        fin_dak_mmad_impl<0>(iter, fin_dakc, fin_daka, fin_dakb);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_daka);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dakc);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1_u1);
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(prep_va_u1);
        prep_dv0_load_impl<1>(iter, prep_va_u1, prep_vb_u1, prep_l1_u1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(prep_va_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1_u1);
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(prep_va_u1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(prep_vc_u1);
        prep_dv0_mmad_impl<1>(iter, prep_vc_u1, prep_va_u1, prep_vb_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(prep_vc_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(prep_va_u1);
    }

    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(prep_aa);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1);
    if constexpr (phase != Phase::Drain) {
        prep_daqk_load_impl<0>(iter, prep_aa, prep_ab, prep_l1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(prep_aa);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1);
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1);
    if constexpr (phase != Phase::Drain) {
        fin_dkgb_residual_load_impl<0>(iter, fin_dkgba1, fin_dkgbb1, fin_dw_l1, prep_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1);
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(prep_aa);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(prep_ac);
        prep_daqk_mmad_impl<0>(iter, prep_ac, prep_aa, prep_ab);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(prep_aa);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(prep_ac);
    }

    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<VtoMTE1_UBRelease, 1>();
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1_u1);
    if constexpr (phase != Phase::Drain) {
        dhu_h_load_impl<1>(iter, dhu_h_ub_u1, prep_l1_u1);
        syncCV.Signal<MTE1toV_UBReady>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1_u1);
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba1);
        fin_dkgb_residual_mmad_impl<0>(iter, fin_dkgbc, fin_dkgba1, fin_dkgbb1, fin_dkgbc0);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dkgbc);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(dhu_dh_l1);
    AscendC::Mutex::Lock<PIPE_MTE1>(fin_l1);
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dksa);
        fin_dks_load_impl<0>(iter, fin_dksa, fin_dksb, fin_l1, dhu_dh_l1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_dh_l1);
    if constexpr (phase != Phase::Drain) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dksa);
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_l1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<VtoFIX_UBRelease, 2>();
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(prep_vc_u1);
        prep_dv0_fix_impl<1>(iter, prep_dv0_ub_u1, prep_vc_u1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(prep_vc_u1);
        syncCV.Signal<FIXtoV_UBReady>();
    }

    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dksa);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dksc);
        fin_dks_mmad_impl<0>(iter, fin_dksc, fin_dksa, fin_dksb);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dksc);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dksa);
        syncCV.Wait<MTE3toMTE1_L1Ready, 2>();
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(dhu_dsa_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(dhu_dh_l1_u1);
    AscendC::Mutex::Lock<PIPE_MTE1>(dhu_kg_l1_u1);
    if constexpr (phase != Phase::Drain) {
        dhu_dvs_load_impl<1>(iter, dhu_dsa_u1, dhu_dsb_u1, dhu_kg_l1_u1, dhu_dh_l1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_kg_l1_u1);
    if constexpr (phase != Phase::Drain) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(dhu_dsa_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_dh_l1_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
        syncCV.Wait<VtoFIX_UBRelease, 1>();
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dkgbc);
        fin_dkgb_fix_impl<0>(iter, fin_dkgb, fin_dkgbc);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dkgbc);
        syncCV.Signal<FIXtoV_UBReady>();
    }

    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(dhu_dsa_u1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(dhu_dsc_u1);
        dhu_dvs_mmad_impl<1>(iter, dhu_dsc_u1, dhu_dsa_u1, dhu_dsb_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(dhu_dsa_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(dhu_dsc_u1);
    }
    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<MTE3toMTE1_L1Ready, 1>();
        syncCV.Wait<VtoMTE1_UBRelease, 1>();
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(gate_suffix_l1_u1);
    if constexpr (phase != Phase::Fill) {
        gate_suffix_load_impl<1>(iter - 1, gate_suffix_remote_u1, gate_suffix_l1_u1);
        syncCV.Signal<MTE1toV_UBReady>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(gate_suffix_l1_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }

    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(dhu_dsc_u1);
        dhu_dvs_fix_impl<1>(iter, dhu_ds_acc_u1, dhu_dsc_u1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(dhu_dsc_u1);
        syncCV.Signal<FIXtoV_UBReady>();
        syncCV.Wait<MTE3toFIX_UBRelease, 1>();
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dksc);
        fin_dks_fix_impl<0>(iter, fin_dks, fin_dksc);
        syncCV.Signal<FIXtoV_UBReady>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dksc);
    }

    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<MTE3toMTE1_L1Ready, 1>();
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(dhu_dvs_l1_u1);
    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dvba_u1);
    }

    AscendC::Mutex::Lock<PIPE_MTE1>(fin_l1_u1);
    if constexpr (phase != Phase::Drain) {
        fin_dvb_load_impl<1>(iter, fin_dvba_u1, fin_dvbb_u1, fin_l1_u1, dhu_dvs_l1_u1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dvba_u1);
        syncCV.Signal<MTE1toMTE3_L1Release>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_dvs_l1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE1>(fin_l1_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<MTE3toFIX_UBRelease, 3>();
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dakc);
        fin_dak_fix_impl<0>(iter, fin_dak_raw, fin_dakc);
        syncCV.Signal<FIXtoV_UBReady>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dakc);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dvbc_u1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dvba_u1);
        fin_dvb_mmad_impl<1>(iter, fin_dvbc_u1, fin_dvba_u1, fin_dvbb_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dvbc_u1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dvba_u1);
    }

    if constexpr (phase != Phase::Drain) {
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(prep_ac);
        prep_daqk_fix_impl<0>(iter, prep_da_raw, prep_ac);
        syncCV.Signal<FIXtoV_UBReady>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(prep_ac);
    }
}

template <bool Wide>
__aicore__ inline void Cube<Wide>::Process(int pairs)
{
    syncCV.Init();
    Step<Phase::Fill>(0, pairs);
    for (int iter = 1; iter < pairs; ++iter) {
        Step<Phase::Steady>(iter, pairs);
    }
    Step<Phase::Drain>(pairs, pairs);
    syncCV.Finalize();
}
} // namespace KdaBackward

namespace KdaBackward {
// Keep mutex ownership balanced even on the first and last iteration.
template <bool Wide>
template <Phase phase>
__aicore__ inline void Vector<Wide>::Step(int iter, int pairs)
{
    AscendC::Mutex::Lock<PIPE_V>(fin_dak_raw);
    AscendC::Mutex::Lock<PIPE_V>(fin_dak);
    if constexpr (phase != Phase::Fill) {
        fin_dak_tril_impl<0>(iter - 1, fin_dak, fin_dak_raw);
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_dak_raw);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dak);
    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<FIXtoV_UBReady, 1>();
    }

    AscendC::Mutex::Lock<PIPE_V>(fin_dvb_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dw_bf_u1);
    if constexpr (phase != Phase::Fill) {
        fin_dw_cast_impl<1>(iter - 1, fin_dw_bf_u1, fin_dvb_u1);
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_dvb_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dw_bf_u1);

    AscendC::Mutex::Lock<PIPE_MTE3>(prep_da_post);
    if constexpr (phase != Phase::Fill) {
        prep_daqk_publish_impl<0>(iter - 1, prep_da, prep_da_post);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(prep_da_post);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }

    AscendC::Mutex::Lock<PIPE_MTE3>(fin_dak);
    if constexpr (phase != Phase::Fill) {
        fin_dak_publish_impl<0>(iter - 1, fin_dak_l1, fin_dak);
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dak);

    AscendC::Mutex::Lock<PIPE_MTE3>(fin_gate_state);
    if constexpr (phase != Phase::Fill) {
        fin_gate_state_publish_impl<0>(iter - 1, fin_gate_state_l1, fin_gate_state);
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_gate_state);

    AscendC::Mutex::Lock<PIPE_V>(fin_vec_in_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_bke_nz_u1);
    if constexpr (phase != Phase::Fill) {
        dhu_bke_compute_impl<1>(iter - 1, fin_bke_nz_u1, fin_vec_in_u1);
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_bke_nz_u1);
    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<MTE1toMTE3_L1Release, 2>();
    }

    AscendC::Mutex::Lock<PIPE_MTE3>(fin_dw_bf_u1);
    if constexpr (phase != Phase::Fill) {
        fin_dw_publish_impl<1>(iter - 1, fin_dw_l1_u1, fin_dw_bf_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dw_bf_u1);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }

    AscendC::Mutex::Lock<PIPE_MTE3>(fin_bke_nz_u1);
    if constexpr (phase != Phase::Fill) {
        dhu_bke_publish_impl<1>(iter - 1, fin_bke_l1_u1, fin_bke_nz_u1);
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_bke_nz_u1);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE3toFIX_UBRelease>();
    }

    AscendC::Mutex::Lock<PIPE_MTE2>(dhu_gk);
    if constexpr (phase != Phase::Drain) {
        dhu_gk_load_impl<0>(iter, dhu_gk);
    }

    AscendC::Mutex::Unlock<PIPE_MTE2>(dhu_gk);

    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<FIXtoV_UBReady, 2>();
    }

    AscendC::Mutex::Lock<PIPE_V>(dhu_partial_u1);
    AscendC::Mutex::Lock<PIPE_V>(dhu_tw_u1);
    AscendC::Mutex::Lock<PIPE_V>(dhu_state);
    if constexpr (phase != Phase::Fill) {
        dhu_state_final_impl<1>(iter - 1, dhu_state, dhu_partial_u1, dhu_tw_u1);
    }
    AscendC::Mutex::Unlock<PIPE_V>(dhu_partial_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<VtoFIX_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_V>(dhu_state);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_tw_u1);

    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<MTE1toV_UBReady, 2>();
        syncCV.Wait<FIXtoV_UBReady, 3>();
    }

    AscendC::Mutex::Lock<PIPE_V>(prep_da_vec);
    AscendC::Mutex::Lock<PIPE_V>(fin_dq);
    AscendC::Mutex::Lock<PIPE_V>(prep_dq_ub);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_x);
    AscendC::Mutex::Lock<PIPE_V>(fin_vec_in);
    AscendC::Mutex::Lock<PIPE_V>(fin_x_ub);
    AscendC::Mutex::Lock<PIPE_V>(fin_gate_state_remote);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_base);
    if constexpr (phase != Phase::Fill) {
        fin_intra_x_impl<0>(iter - 1, fin_dq, fin_dg_x, fin_x_ub, prep_da_vec, prep_dq_ub, fin_dg_base, fin_vec_in,
                            fin_gate_state_remote);
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_dq);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_x);
    AscendC::Mutex::Unlock<PIPE_V>(prep_dq_ub);
    AscendC::Mutex::Unlock<PIPE_V>(fin_x_ub);
    AscendC::Mutex::Unlock<PIPE_V>(prep_da_vec);
    AscendC::Mutex::Unlock<PIPE_V>(fin_gate_state_remote);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_base);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<VtoFIX_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in);
    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<FIXtoV_UBReady, 1>();
    }

    AscendC::Mutex::Lock<PIPE_V>(dhu_partial);
    AscendC::Mutex::Lock<PIPE_V>(dhu_state);
    AscendC::Mutex::Lock<PIPE_V>(dhu_tq);
    AscendC::Mutex::Lock<PIPE_V>(dhu_gk);
    if constexpr (phase != Phase::Drain) {
        dhu_state_partial_impl<0>(iter, dhu_partial, dhu_state, dhu_tq, dhu_gk);
    }
    AscendC::Mutex::Unlock<PIPE_V>(dhu_partial);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<VtoMTE1_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_V>(dhu_state);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_gk);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_tq);

    AscendC::Mutex::Lock<PIPE_V>(fin_vec_in);
    AscendC::Mutex::Lock<PIPE_V>(prep_da_vec);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_x);
    AscendC::Mutex::Lock<PIPE_V>(fin_dk_y);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_y);
    AscendC::Mutex::Lock<PIPE_V>(fin_db);
    AscendC::Mutex::Lock<PIPE_V>(fin_dk_base);
    AscendC::Mutex::Lock<PIPE_V>(fin_y_ub);
    AscendC::Mutex::Lock<PIPE_V>(fin_db_base);
    if constexpr (phase != Phase::Fill) {
        fin_intra_y_impl<0>(iter - 1, fin_dk_y, fin_db, fin_dg_y, fin_y_ub, fin_dg_x, fin_dk_base, fin_db_base,
                            fin_vec_in, prep_da_vec);
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_y);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_x);
    AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in);
    AscendC::Mutex::Unlock<PIPE_V>(fin_y_ub);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dk_base);
    AscendC::Mutex::Unlock<PIPE_V>(fin_db_base);
    AscendC::Mutex::Unlock<PIPE_V>(prep_da_vec);
    AscendC::Mutex::Unlock<PIPE_V>(fin_db);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dk_y);

    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<MTE1toV_UBReady, 1>();
    }

    AscendC::Mutex::Lock<PIPE_V>(dhu_h_ub);
    AscendC::Mutex::Lock<PIPE_V>(dhu_rh);
    AscendC::Mutex::Lock<PIPE_V>(dhu_state);
    if constexpr (phase != Phase::Drain) {
        dhu_snapshot_impl<0>(iter, dhu_dh, dhu_rh, dhu_state, dhu_h_ub);
    }
    AscendC::Mutex::Unlock<PIPE_V>(dhu_rh);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_h_ub);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<VtoMTE1_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_V>(dhu_dh);

    AscendC::Mutex::Lock<PIPE_V>(fin_vec_in);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_y);
    AscendC::Mutex::Lock<PIPE_V>(fin_dk_y);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_intra);
    AscendC::Mutex::Lock<PIPE_V>(fin_z_ub);
    AscendC::Mutex::Lock<PIPE_V>(fin_dk);
    if constexpr (phase != Phase::Fill) {
        fin_intra_z_impl<0>(iter - 1, fin_dk, fin_dg_intra, fin_z_ub, fin_dg_y, fin_dk_y, fin_vec_in);
        syncCV.Signal<VtoFIX_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_dk_y);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_intra);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dk);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_y);
    AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in);
    AscendC::Mutex::Unlock<PIPE_V>(fin_z_ub);
    if constexpr (phase == Phase::Fill) {
        syncCV.Wait<MTE1toMTE3_L1Release, 2>();
    }
    if constexpr (phase == Phase::Steady) {
        syncCV.Wait<MTE1toMTE3_L1Release, 6>();
    }

    AscendC::Mutex::Lock<PIPE_MTE3>(dhu_rh);
    if constexpr (phase != Phase::Drain) {
        dhu_rh_publish_impl<0>(iter, dhu_rh_l1, dhu_rh);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(dhu_rh);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }
    if constexpr (phase == Phase::Fill) {
        syncCV.Wait<MTE1toMTE3_L1Release, 2>();
    }
    if constexpr (phase == Phase::Steady) {
        syncCV.Wait<MTE1toMTE3_L1Release, 4>();
    }

    AscendC::Mutex::Lock<PIPE_MTE3>(dhu_dh);
    if constexpr (phase != Phase::Drain) {
        dhu_dh_publish_impl<0>(iter, dhu_dh_l1, dhu_dh);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(dhu_dh);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE3toFIX_UBRelease>();
    }

    AscendC::Mutex::Lock<PIPE_V>(gate_suffix_vec);
    AscendC::Mutex::Lock<PIPE_V>(gate_suffix);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_intra);
    if constexpr (phase != Phase::Fill) {
        gate_partial_compute_impl<0>(iter - 1, gate_suffix, gate_suffix_vec, fin_dg_intra);
    }

    AscendC::Mutex::Unlock<PIPE_V>(gate_suffix_vec);
    AscendC::Mutex::Unlock<PIPE_V>(gate_suffix);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_intra);
    if constexpr (phase == Phase::Drain) {
        syncCV.Wait<MTE1toMTE3_L1Release, 2>();
    }

    AscendC::Mutex::Lock<PIPE_MTE3>(gate_suffix);
    if constexpr (phase != Phase::Fill) {
        gate_suffix_publish_impl<0>(iter - 1, gate_suffix_l1, gate_suffix);
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(gate_suffix);

    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<MTE1toV_UBReady, 1>();
    }

    AscendC::Mutex::Lock<PIPE_V>(gate_suffix_vec);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg);
    AscendC::Mutex::Lock<PIPE_V>(fin_vec_in);
    AscendC::Mutex::Lock<PIPE_V>(gate_out);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_intra);
    AscendC::Mutex::Lock<PIPE_V>(gate_suffix_remote);
    if constexpr (phase != Phase::Fill) {
        gate_final_impl<0>(iter - 1, gate_out, fin_dg, gate_suffix_vec, gate_suffix_remote, fin_vec_in,
                           fin_dg_intra);
    }
    AscendC::Mutex::Unlock<PIPE_V>(gate_suffix_remote);
    AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in);
    AscendC::Mutex::Unlock<PIPE_V>(gate_suffix_vec);
    AscendC::Mutex::Unlock<PIPE_V>(gate_out);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_intra);

    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<FIXtoV_UBReady, 1>();
    }
    if constexpr (phase == Phase::Fill) {
        syncCV.Wait<FIXtoV_UBReady, 1>();
    }
    if constexpr (phase == Phase::Steady) {
        syncCV.Wait<FIXtoV_UBReady, 2>();
    }

    AscendC::Mutex::Lock<PIPE_V>(dhu_ds_acc);
    AscendC::Mutex::Lock<PIPE_V>(dhu_dvs);
    AscendC::Mutex::Lock<PIPE_V>(prep_dv0_ub);
    if constexpr (phase != Phase::Drain) {
        dhu_dvs_add_impl<0>(iter, dhu_dvs, dhu_ds_acc, prep_dv0_ub);
    }
    AscendC::Mutex::Unlock<PIPE_V>(dhu_ds_acc);
    AscendC::Mutex::Unlock<PIPE_V>(prep_dv0_ub);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_dvs);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_dg);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_db);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_dv);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_dq);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_dk);
    if constexpr (phase != Phase::Fill) {
        store_gradients_impl<0>(iter - 1, fin_dq, fin_dk, fin_dv, fin_db, fin_dg);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dk);
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_db);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE3toFIX_UBRelease>();
    }
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE3toFIX_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dg);
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dv);
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dq);
    if constexpr (phase == Phase::Steady) {
        syncCV.Wait<FIXtoV_UBReady, 1>();
    }
    if constexpr (phase == Phase::Drain) {
        syncCV.Wait<FIXtoV_UBReady, 2>();
    }

    AscendC::Mutex::Lock<PIPE_V>(fin_bkpos_b1_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dv_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_base_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dk_base_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_gate_state_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_db_base_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dkgb_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_qpos_b1_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_kneg_b1_u1);
    AscendC::Mutex::Lock<PIPE_V>(dhu_rh_full_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_bkpos_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_vec_in_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dvb_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_qpos_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dks_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_kneg_u1);
    if constexpr (phase != Phase::Fill) {
        fin_base_vec_impl<1>(iter - 1, fin_dv_u1, fin_dk_base_u1, fin_db_base_u1, fin_dg_base_u1, fin_gate_state_u1,
                             fin_kneg_u1, fin_qpos_u1, fin_bkpos_u1, fin_kneg_b1_u1, fin_qpos_b1_u1,
                             fin_bkpos_b1_u1, fin_dvb_u1, fin_dks_u1, fin_dkgb_u1, fin_vec_in_u1, dhu_rh_full_u1);
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_qpos_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_gate_state_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<VtoMTE1_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_bkpos_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_kneg_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_kneg_b1_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_base_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_qpos_b1_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_bkpos_b1_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_db_base_u1);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_rh_full_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dvb_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dks_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dkgb_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dv_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dk_base_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<MTE1toMTE3_L1Release, 1>();
    }

    AscendC::Mutex::Lock<PIPE_MTE3>(dhu_dvs);
    if constexpr (phase != Phase::Drain) {
        dhu_dvs_publish_impl<0>(iter, dhu_dvs_l1, dhu_dvs);
    }
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE3toFIX_UBRelease>();
    }
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(dhu_dvs);
    AscendC::Mutex::Lock<PIPE_MTE3>(gate_out);
    if constexpr (phase != Phase::Fill) {
        store_gate_impl<0>(iter - 1, gate_out);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(gate_out);

    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<FIXtoV_UBReady, 2>();
    }

    AscendC::Mutex::Lock<PIPE_V>(prep_da_vec_u1);
    AscendC::Mutex::Lock<PIPE_V>(prep_da_post_u1);
    AscendC::Mutex::Lock<PIPE_V>(prep_da_raw_u1);
    if constexpr (phase != Phase::Fill) {
        prep_daqk_scale_impl<1>(iter - 1, prep_da_post_u1, prep_da_vec_u1, prep_da_raw_u1);
    }
    AscendC::Mutex::Unlock<PIPE_V>(prep_da_post_u1);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<VtoFIX_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_V>(prep_da_raw_u1);
    AscendC::Mutex::Unlock<PIPE_V>(prep_da_vec_u1);
    AscendC::Mutex::Lock<PIPE_MTE2>(fin_vec_in);
    if constexpr (phase != Phase::Drain) {
        fin_load_vec_impl<0>(iter, fin_vec_in);
    }
    AscendC::Mutex::Unlock<PIPE_MTE2>(fin_vec_in);
    if constexpr (phase == Phase::Drain) {
        syncCV.Wait<MTE1toMTE3_L1Release, 1>();
        syncCV.Wait<MTE1toMTE3_L1Release, 2>();
        syncCV.Wait<MTE1toMTE3_L1Release, 1>();
    }

    if constexpr (phase == Phase::Steady) {
        syncCV.Wait<MTE1toMTE3_L1Release, 2>();
    }
    if constexpr (phase == Phase::Drain) {
        syncCV.Wait<MTE1toMTE3_L1Release, 1>();
    }

    AscendC::Mutex::Lock<PIPE_MTE3>(fin_kneg_u1);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_qpos_u1);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_bkpos_u1);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_kneg_b1_u1);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_bkpos_b1_u1);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_qpos_b1_u1);
    if constexpr (phase != Phase::Fill) {
        fin_local_publish_impl<1>(iter - 1, fin_kneg_l1_u1, fin_qpos_l1_u1, fin_bkpos_l1_u1, fin_kneg_b1_l1_u1,
                                  fin_qpos_b1_l1_u1, fin_bkpos_b1_l1_u1, fin_kneg_u1, fin_qpos_u1, fin_bkpos_u1,
                                  fin_kneg_b1_u1, fin_qpos_b1_u1, fin_bkpos_b1_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_bkpos_u1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_qpos_u1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_kneg_u1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_bkpos_b1_u1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_qpos_b1_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE3toFIX_UBRelease>();
    }
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE3toMTE1_UBRelease>();
        syncCV.Signal<MTE3toMTE1_L1Ready>();
        syncCV.Signal<MTE3toFIX_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_kneg_b1_u1);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE3toMTE1_L1Ready>();
        syncCV.Signal<MTE3toMTE1_L1Ready>();
        syncCV.Signal<MTE3toMTE1_L1Ready>();
        syncCV.Signal<MTE3toMTE1_L1Ready>();
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }

    AscendC::Mutex::Lock<PIPE_V>(fin_dak_raw_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dak_u1);
    if constexpr (phase != Phase::Fill) {
        fin_dak_tril_impl<1>(iter - 1, fin_dak_u1, fin_dak_raw_u1);
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_dak_raw_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dak_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<FIXtoV_UBReady, 1>();
    }

    AscendC::Mutex::Lock<PIPE_V>(fin_dw_bf);
    AscendC::Mutex::Lock<PIPE_V>(fin_dvb);
    if constexpr (phase != Phase::Drain) {
        fin_dw_cast_impl<0>(iter, fin_dw_bf, fin_dvb);
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_dvb);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dw_bf);

    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<MTE1toMTE3_L1Release, 1>();
    }

    AscendC::Mutex::Lock<PIPE_MTE3>(prep_da_post_u1);
    if constexpr (phase != Phase::Fill) {
        prep_daqk_publish_impl<1>(iter - 1, prep_da_u1, prep_da_post_u1);
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(prep_da_post_u1);

    AscendC::Mutex::Lock<PIPE_MTE3>(fin_dak_u1);
    if constexpr (phase != Phase::Fill) {
        fin_dak_publish_impl<1>(iter - 1, fin_dak_l1_u1, fin_dak_u1);
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dak_u1);

    AscendC::Mutex::Lock<PIPE_MTE3>(fin_gate_state_u1);
    if constexpr (phase != Phase::Fill) {
        fin_gate_state_publish_impl<1>(iter - 1, fin_gate_state_l1_u1, fin_gate_state_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_gate_state_u1);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }

    AscendC::Mutex::Lock<PIPE_V>(fin_bke_nz);
    AscendC::Mutex::Lock<PIPE_V>(fin_vec_in);
    if constexpr (phase != Phase::Drain) {
        dhu_bke_compute_impl<0>(iter, fin_bke_nz, fin_vec_in);
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in);
    AscendC::Mutex::Unlock<PIPE_V>(fin_bke_nz);

    AscendC::Mutex::Lock<PIPE_MTE3>(fin_dw_bf);
    if constexpr (phase != Phase::Drain) {
        fin_dw_publish_impl<0>(iter, fin_dw_l1, fin_dw_bf);
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dw_bf);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE3toFIX_UBRelease>();
    }
    if constexpr (phase == Phase::Fill) {
        syncCV.Wait<MTE1toMTE3_L1Release, 1>();
    }

    AscendC::Mutex::Lock<PIPE_MTE3>(fin_bke_nz);
    if constexpr (phase != Phase::Drain) {
        dhu_bke_publish_impl<0>(iter, fin_bke_l1, fin_bke_nz);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_bke_nz);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE3toFIX_UBRelease>();
    }

    AscendC::Mutex::Lock<PIPE_MTE2>(dhu_gk_u1);
    if constexpr (phase != Phase::Drain) {
        dhu_gk_load_impl<1>(iter, dhu_gk_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE2>(dhu_gk_u1);

    if constexpr (phase == Phase::Fill) {
        syncCV.Wait<FIXtoV_UBReady, 1>();
    }
    if constexpr (phase == Phase::Steady) {
        syncCV.Wait<FIXtoV_UBReady, 2>();
    }

    AscendC::Mutex::Lock<PIPE_V>(dhu_tw);
    AscendC::Mutex::Lock<PIPE_V>(dhu_partial);
    AscendC::Mutex::Lock<PIPE_V>(dhu_state_u1);
    if constexpr (phase != Phase::Drain) {
        dhu_state_final_impl<0>(iter, dhu_state_u1, dhu_partial, dhu_tw);
    }
    AscendC::Mutex::Unlock<PIPE_V>(dhu_state_u1);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_tw);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_partial);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<VtoFIX_UBRelease>();
    }

    if constexpr (phase == Phase::Steady) {
        syncCV.Wait<FIXtoV_UBReady, 3>();
    }
    if constexpr (phase == Phase::Drain) {
        syncCV.Wait<FIXtoV_UBReady, 4>();
    }
    if constexpr (phase == Phase::Steady) {
        syncCV.Wait<MTE1toV_UBReady, 2>();
    }
    if constexpr (phase == Phase::Drain) {
        syncCV.Wait<MTE1toV_UBReady, 1>();
    }

    AscendC::Mutex::Lock<PIPE_V>(fin_dq_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_gate_state_remote_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_x_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_x_ub_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_base_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_vec_in_u1);
    AscendC::Mutex::Lock<PIPE_V>(prep_da_vec_u1);
    AscendC::Mutex::Lock<PIPE_V>(prep_dq_ub_u1);
    if constexpr (phase != Phase::Fill) {
        fin_intra_x_impl<1>(iter - 1, fin_dq_u1, fin_dg_x_u1, fin_x_ub_u1, prep_da_vec_u1, prep_dq_ub_u1,
                            fin_dg_base_u1, fin_vec_in_u1, fin_gate_state_remote_u1);
    }
    AscendC::Mutex::Unlock<PIPE_V>(prep_dq_ub_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dq_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_x_u1);
    AscendC::Mutex::Unlock<PIPE_V>(prep_da_vec_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_x_ub_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_gate_state_remote_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_base_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<FIXtoV_UBReady, 1>();
    }

    AscendC::Mutex::Lock<PIPE_V>(dhu_tq_u1);
    AscendC::Mutex::Lock<PIPE_V>(dhu_gk_u1);
    AscendC::Mutex::Lock<PIPE_V>(dhu_state_u1);
    AscendC::Mutex::Lock<PIPE_V>(dhu_partial_u1);
    if constexpr (phase != Phase::Drain) {
        dhu_state_partial_impl<1>(iter, dhu_partial_u1, dhu_state_u1, dhu_tq_u1, dhu_gk_u1);
        syncCV.Signal<VtoMTE1_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_V>(dhu_tq_u1);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_partial_u1);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_gk_u1);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_state_u1);

    AscendC::Mutex::Lock<PIPE_V>(fin_vec_in_u1);
    AscendC::Mutex::Lock<PIPE_V>(prep_da_vec_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dk_y_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_y_ub_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_db_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_x_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_y_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_db_base_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dk_base_u1);
    if constexpr (phase != Phase::Fill) {
        fin_intra_y_impl<1>(iter - 1, fin_dk_y_u1, fin_db_u1, fin_dg_y_u1, fin_y_ub_u1, fin_dg_x_u1, fin_dk_base_u1,
                            fin_db_base_u1, fin_vec_in_u1, prep_da_vec_u1);
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_dk_y_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_db_base_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<VtoFIX_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_db_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dk_base_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_y_ub_u1);
    AscendC::Mutex::Unlock<PIPE_V>(prep_da_vec_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<VtoFIX_UBRelease>();
        syncCV.Signal<VtoFIX_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_x_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_y_u1);

    if constexpr (phase == Phase::Fill) {
        syncCV.Wait<MTE1toV_UBReady, 2>();
    }
    if constexpr (phase == Phase::Steady) {
        syncCV.Wait<MTE1toV_UBReady, 1>();
    }

    AscendC::Mutex::Lock<PIPE_V>(dhu_state_u1);
    AscendC::Mutex::Lock<PIPE_V>(dhu_h_ub_u1);
    AscendC::Mutex::Lock<PIPE_V>(dhu_rh_u1);
    if constexpr (phase != Phase::Drain) {
        dhu_snapshot_impl<1>(iter, dhu_dh_u1, dhu_rh_u1, dhu_state_u1, dhu_h_ub_u1);
    }
    AscendC::Mutex::Unlock<PIPE_V>(dhu_h_ub_u1);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_dh_u1);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_rh_u1);

    AscendC::Mutex::Lock<PIPE_V>(fin_dk_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_intra_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_y_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dk_y_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_z_ub_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_vec_in_u1);
    if constexpr (phase != Phase::Fill) {
        fin_intra_z_impl<1>(iter - 1, fin_dk_u1, fin_dg_intra_u1, fin_z_ub_u1, fin_dg_y_u1, fin_dk_y_u1,
                            fin_vec_in_u1);
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_intra_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_y_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_z_ub_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dk_u1);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<VtoMTE1_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dk_y_u1);
    if constexpr (phase == Phase::Fill) {
        syncCV.Wait<MTE1toMTE3_L1Release, 11>();
    }
    if constexpr (phase == Phase::Steady) {
        syncCV.Wait<MTE1toMTE3_L1Release, 12>();
    }

    AscendC::Mutex::Lock<PIPE_MTE3>(dhu_rh_u1);
    if constexpr (phase != Phase::Drain) {
        dhu_rh_publish_impl<1>(iter, dhu_rh_l1_u1, dhu_rh_u1);
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(dhu_rh_u1);

    AscendC::Mutex::Lock<PIPE_MTE3>(dhu_dh_u1);
    if constexpr (phase != Phase::Drain) {
        dhu_dh_publish_impl<1>(iter, dhu_dh_l1_u1, dhu_dh_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(dhu_dh_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }

    AscendC::Mutex::Lock<PIPE_V>(gate_suffix_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_intra_u1);
    AscendC::Mutex::Lock<PIPE_V>(gate_suffix_vec_u1);
    if constexpr (phase != Phase::Fill) {
        gate_partial_compute_impl<1>(iter - 1, gate_suffix_u1, gate_suffix_vec_u1, fin_dg_intra_u1);
    }
    AscendC::Mutex::Unlock<PIPE_V>(gate_suffix_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_intra_u1);
    AscendC::Mutex::Unlock<PIPE_V>(gate_suffix_vec_u1);

    if constexpr (phase == Phase::Drain) {
        syncCV.Wait<MTE1toMTE3_L1Release, 1>();
    }

    AscendC::Mutex::Lock<PIPE_MTE3>(gate_suffix_u1);
    if constexpr (phase != Phase::Fill) {
        gate_suffix_publish_impl<1>(iter - 1, gate_suffix_l1_u1, gate_suffix_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(gate_suffix_u1);
    if constexpr (phase != Phase::Fill) {
        syncCV.Signal<MTE3toMTE1_L1Ready>();
    }
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE3toFIX_UBRelease>();
    }

    if constexpr (phase != Phase::Fill) {
        syncCV.Wait<MTE1toV_UBReady, 1>();
    }

    AscendC::Mutex::Lock<PIPE_V>(gate_out_u1);
    AscendC::Mutex::Lock<PIPE_V>(gate_suffix_vec_u1);
    AscendC::Mutex::Lock<PIPE_V>(gate_suffix_remote_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_vec_in_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_intra_u1);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_u1);
    if constexpr (phase != Phase::Fill) {
        gate_final_impl<1>(iter - 1, gate_out_u1, fin_dg_u1, gate_suffix_vec_u1, gate_suffix_remote_u1,
                           fin_vec_in_u1, fin_dg_intra_u1);
    }
    AscendC::Mutex::Unlock<PIPE_V>(gate_suffix_vec_u1);
    AscendC::Mutex::Unlock<PIPE_V>(gate_out_u1);
    AscendC::Mutex::Unlock<PIPE_V>(gate_suffix_remote_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_intra_u1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in_u1);

    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<FIXtoV_UBReady, 1>();
        syncCV.Wait<FIXtoV_UBReady, 2>();
    }

    AscendC::Mutex::Lock<PIPE_V>(prep_dv0_ub_u1);
    AscendC::Mutex::Lock<PIPE_V>(dhu_ds_acc_u1);
    AscendC::Mutex::Lock<PIPE_V>(dhu_dvs_u1);
    if constexpr (phase != Phase::Drain) {
        dhu_dvs_add_impl<1>(iter, dhu_dvs_u1, dhu_ds_acc_u1, prep_dv0_ub_u1);
    }
    AscendC::Mutex::Unlock<PIPE_V>(prep_dv0_ub_u1);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_ds_acc_u1);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_dvs_u1);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_dq_u1);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_dg_u1);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_db_u1);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_dv_u1);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_dk_u1);
    if constexpr (phase != Phase::Fill) {
        store_gradients_impl<1>(iter - 1, fin_dq_u1, fin_dk_u1, fin_dv_u1, fin_db_u1, fin_dg_u1);
    }
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE3toFIX_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dv_u1);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE3toFIX_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dg_u1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_db_u1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dk_u1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_dq_u1);

    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<FIXtoV_UBReady, 1>();
    }

    AscendC::Mutex::Lock<PIPE_V>(fin_bkpos_b1);
    AscendC::Mutex::Lock<PIPE_V>(fin_kneg_b1);
    AscendC::Mutex::Lock<PIPE_V>(fin_bkpos);
    AscendC::Mutex::Lock<PIPE_V>(dhu_rh_full);
    AscendC::Mutex::Lock<PIPE_V>(fin_qpos);
    AscendC::Mutex::Lock<PIPE_V>(fin_qpos_b1);
    AscendC::Mutex::Lock<PIPE_V>(fin_kneg);
    AscendC::Mutex::Lock<PIPE_V>(fin_db_base);
    AscendC::Mutex::Lock<PIPE_V>(fin_dk_base);
    AscendC::Mutex::Lock<PIPE_V>(fin_dv);
    AscendC::Mutex::Lock<PIPE_V>(fin_dkgb);
    AscendC::Mutex::Lock<PIPE_V>(fin_dks);
    AscendC::Mutex::Lock<PIPE_V>(fin_dg_base);
    AscendC::Mutex::Lock<PIPE_V>(fin_gate_state);
    AscendC::Mutex::Lock<PIPE_V>(fin_dvb);
    AscendC::Mutex::Lock<PIPE_V>(fin_vec_in);
    if constexpr (phase != Phase::Drain) {
        fin_base_vec_impl<0>(iter, fin_dv, fin_dk_base, fin_db_base, fin_dg_base, fin_gate_state, fin_kneg,
                             fin_qpos, fin_bkpos, fin_kneg_b1, fin_qpos_b1, fin_bkpos_b1, fin_dvb, fin_dks,
                             fin_dkgb, fin_vec_in, dhu_rh_full);
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_vec_in);
    AscendC::Mutex::Unlock<PIPE_V>(fin_bkpos);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dvb);
    AscendC::Mutex::Unlock<PIPE_V>(fin_kneg_b1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dks);
    AscendC::Mutex::Unlock<PIPE_V>(fin_bkpos_b1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dkgb);
    AscendC::Mutex::Unlock<PIPE_V>(dhu_rh_full);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dv);
    AscendC::Mutex::Unlock<PIPE_V>(fin_kneg);
    AscendC::Mutex::Unlock<PIPE_V>(fin_qpos_b1);
    AscendC::Mutex::Unlock<PIPE_V>(fin_qpos);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<VtoMTE1_UBRelease>();
        syncCV.Signal<VtoFIX_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_V>(fin_dg_base);
    AscendC::Mutex::Unlock<PIPE_V>(fin_dk_base);
    AscendC::Mutex::Unlock<PIPE_V>(fin_gate_state);
    AscendC::Mutex::Unlock<PIPE_V>(fin_db_base);

    AscendC::Mutex::Lock<PIPE_MTE3>(dhu_dvs_u1);
    if constexpr (phase != Phase::Drain) {
        dhu_dvs_publish_impl<1>(iter, dhu_dvs_l1_u1, dhu_dvs_u1);
        syncCV.Signal<MTE3toMTE1_L1Ready>();
        syncCV.Signal<MTE3toFIX_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(dhu_dvs_u1);
    AscendC::Mutex::Lock<PIPE_MTE3>(gate_out_u1);
    if constexpr (phase != Phase::Fill) {
        store_gate_impl<1>(iter - 1, gate_out_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(gate_out_u1);

    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<FIXtoV_UBReady, 2>();
    }

    AscendC::Mutex::Lock<PIPE_V>(prep_da_post);
    AscendC::Mutex::Lock<PIPE_V>(prep_da_raw);
    AscendC::Mutex::Lock<PIPE_V>(prep_da_vec);
    if constexpr (phase != Phase::Drain) {
        prep_daqk_scale_impl<0>(iter, prep_da_post, prep_da_vec, prep_da_raw);
    }
    AscendC::Mutex::Unlock<PIPE_V>(prep_da_raw);
    if (phase == Phase::Steady || (phase == Phase::Fill && pairs > 1)) {
        syncCV.Signal<VtoFIX_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_V>(prep_da_vec);
    AscendC::Mutex::Unlock<PIPE_V>(prep_da_post);
    AscendC::Mutex::Lock<PIPE_MTE2>(fin_vec_in_u1);
    if constexpr (phase != Phase::Drain) {
        fin_load_vec_impl<1>(iter, fin_vec_in_u1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE2>(fin_vec_in_u1);

    if constexpr (phase != Phase::Drain) {
        syncCV.Wait<MTE1toMTE3_L1Release, 2>();
    }

    AscendC::Mutex::Lock<PIPE_MTE3>(fin_qpos_b1);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_kneg_b1);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_kneg);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_bkpos_b1);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_bkpos);
    AscendC::Mutex::Lock<PIPE_MTE3>(fin_qpos);
    if constexpr (phase != Phase::Drain) {
        fin_local_publish_impl<0>(iter, fin_kneg_l1, fin_qpos_l1, fin_bkpos_l1, fin_kneg_b1_l1, fin_qpos_b1_l1,
                                  fin_bkpos_b1_l1, fin_kneg, fin_qpos, fin_bkpos, fin_kneg_b1, fin_qpos_b1,
                                  fin_bkpos_b1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_qpos_b1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_kneg_b1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_bkpos_b1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_bkpos);
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_qpos);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE3toFIX_UBRelease>();
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(fin_kneg);
    if constexpr (phase != Phase::Drain) {
        syncCV.Signal<MTE3toMTE1_L1Ready>();
        syncCV.Signal<MTE3toMTE1_L1Ready>();
        syncCV.Signal<MTE3toMTE1_L1Ready>();
        syncCV.Signal<MTE3toMTE1_L1Ready>();
        syncCV.Signal<MTE3toMTE1_L1Ready>();
        syncCV.Signal<MTE3toMTE1_L1Ready>();
        syncCV.Signal<MTE3toMTE1_UBRelease>();
        syncCV.Signal<MTE3toFIX_UBRelease>();
        syncCV.Signal<MTE3toFIX_UBRelease>();
    }
}

template <bool Wide>
__aicore__ inline void Vector<Wide>::Process(int pairs)
{
    syncCV.Init();
    Step<Phase::Fill>(0, pairs);
    for (int iter = 1; iter < pairs; ++iter) {
        Step<Phase::Steady>(iter, pairs);
    }
    Step<Phase::Drain>(pairs, pairs);
    syncCV.Finalize();
}
} // namespace KdaBackward
