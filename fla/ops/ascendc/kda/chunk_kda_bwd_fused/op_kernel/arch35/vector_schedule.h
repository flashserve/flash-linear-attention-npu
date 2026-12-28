#pragma once
#include "vector_compute.h"

namespace KdaBackward {
// Keep mutex ownership balanced even on the first and last iteration.
template <bool General, bool Wide>
template <Phase phase>
__aicore__ inline void Vector<General, Wide>::Step(int iter, int pairs)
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

template <bool General, bool Wide>
__aicore__ inline void Vector<General, Wide>::Process(int pairs)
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
