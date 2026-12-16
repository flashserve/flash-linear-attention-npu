#pragma once

#include "../chunk_kda_fwd_32.h"

namespace KdaExport {

template <typename T, bool IsVarlen = false, bool HasTail = false>
using BaseKernel = ::Kernel<T, IsVarlen, HasTail>;

// Generic optional-output kernel. The base class deliberately remains the
// original three-parameter fast implementation: adding an unused template
// parameter changes device code generation for this kernel on Ascend 950.
template <typename T, bool IsVarlen = false, bool HasTail = false>
class KernelRecompute : public BaseKernel<T, IsVarlen, HasTail>
{
public:
	static constexpr bool FastInfer = false;
#if defined(__DAV_C310_CUBE__)
	using BaseKernel<T, IsVarlen, HasTail>::syncCV;
	using BaseKernel<T, IsVarlen, HasTail>::task_count;
	using BaseKernel<T, IsVarlen, HasTail>::block_num;
	using BaseKernel<T, IsVarlen, HasTail>::is_varlen;
	using BaseKernel<T, IsVarlen, HasTail>::hv_real;
	using BaseKernel<T, IsVarlen, HasTail>::cu_base;
	using BaseKernel<T, IsVarlen, HasTail>::addrL1;
	using BaseKernel<T, IsVarlen, HasTail>::stateAccA_slot;
	using BaseKernel<T, IsVarlen, HasTail>::stateAccB_slot;
	using BaseKernel<T, IsVarlen, HasTail>::y1_auto_unroll_id_1_slot;
	using BaseKernel<T, IsVarlen, HasTail>::y2_auto_unroll_id_1_slot;
	using BaseKernel<T, IsVarlen, HasTail>::y1_a_slot;
	using BaseKernel<T, IsVarlen, HasTail>::y2_a_slot;
	using BaseKernel<T, IsVarlen, HasTail>::y1_a_auto_unroll_id_1_slot;
	using BaseKernel<T, IsVarlen, HasTail>::y2_a_auto_unroll_id_1_slot;
	using BaseKernel<T, IsVarlen, HasTail>::addrL0C;
	using BaseKernel<T, IsVarlen, HasTail>::y1_c_slot;
	using BaseKernel<T, IsVarlen, HasTail>::y2_c_slot;
	using BaseKernel<T, IsVarlen, HasTail>::y1_c_auto_unroll_id_1_slot;
	using BaseKernel<T, IsVarlen, HasTail>::y2_c_auto_unroll_id_1_slot;
	using BaseKernel<T, IsVarlen, HasTail>::Init;
	using BaseKernel<T, IsVarlen, HasTail>::copy_l0c_to_l1_bf16;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_y1_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_state_acc_a_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_iter_out_a_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_iter_out_a_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_writeback_score_delta_a_primary;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_kplus_kminus_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_ub_kds1_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_kplus_kminus_u1_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_kplus_kminus_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_kplus_kminus_u1_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_kplus_qplus_score_b_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_ub_kplus_kminus_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_ub_kplus_kminus_u1_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_kplus_qplus_score_a_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_ub_gamma_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_ub_kds1_u0_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_y2_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_state_acc_a_u0_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_iter_out_b_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_iter_out_a_u0_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_writeback_score_delta_b_primary;
	using BaseKernel<T, IsVarlen, HasTail>::stage_ub_kds1_u0_x2;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_kplus_qplus_score_a_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_kplus_qplus_score_a_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_ub_kds1_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_y1_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_state_acc_a_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_iter_out_a_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_iter_out_a_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_writeback_score_delta_a_unrolled;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_kplus_kminus_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_ub_kds1_u1_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_kplus_kminus_u0_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_kplus_kminus_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_kplus_qplus_score_b_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_kplus_kminus_u0_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_ub_kplus_kminus_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_ub_kplus_kminus_u0_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_kplus_qplus_score_a_u1_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_ub_gamma_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_ub_kds1_u1_x2;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_y2_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_state_acc_a_u1_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_iter_out_b_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_iter_out_a_u1_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_writeback_score_delta_b_unrolled;
	using BaseKernel<T, IsVarlen, HasTail>::stage_ub_kds1_u1_x3;
	using BaseKernel<T, IsVarlen, HasTail>::stage_l0ab_kplus_qplus_score_a_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_kplus_qplus_score_a_u0_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_ub_kds1_u0_x3;
	using BaseKernel<T, IsVarlen, HasTail>::stage_finish_pipeline;
	uint64_t seq_len = 0, total_tokens = 0, has_tail_ = 0;
	uint64_t task_head = 0, task_tokens = 0;
	AscendC::GlobalTensor<T> v_new_gm;

	__aicore__ inline void copy_l0c_to_l1_y1(int loop_id, uint32_t stateAccA_slot, uint32_t y1_c_slot, uint32_t chunkInGroup);
	template <bool STEADY>
	__aicore__ inline void stage_l1_y1_u0(int iter, int group_count);
	template <bool STEADY>
	__aicore__ inline void stage_l1_y1_u0_x1(int iter, int group_count);
	template <bool STEADY>
	__aicore__ inline void stage_l1_y1_u1(int iter, int group_count);
	template <bool STEADY>
	__aicore__ inline void stage_l1_y1_u1_x1(int iter, int group_count);
	template <bool STEADY>
	__aicore__ inline void RunPipelineStages(int iter, int groupCount);
	__aicore__ inline void Process(int group_count);
#elif defined(__DAV_C310_VEC__)
	using BaseKernel<T, IsVarlen, HasTail>::syncCV;
	using BaseKernel<T, IsVarlen, HasTail>::g_gm;
	using BaseKernel<T, IsVarlen, HasTail>::q_gm;
	using BaseKernel<T, IsVarlen, HasTail>::k_gm;
	using BaseKernel<T, IsVarlen, HasTail>::v_gm;
	using BaseKernel<T, IsVarlen, HasTail>::b_gm;
	using BaseKernel<T, IsVarlen, HasTail>::tmp_gm;
	using BaseKernel<T, IsVarlen, HasTail>::o_gm;
	using BaseKernel<T, IsVarlen, HasTail>::aqk_gm;
	using BaseKernel<T, IsVarlen, HasTail>::akk_gm;
	using BaseKernel<T, IsVarlen, HasTail>::g32_gm;
	using BaseKernel<T, IsVarlen, HasTail>::b32_gm;
	using BaseKernel<T, IsVarlen, HasTail>::gate_flags;
	using BaseKernel<T, IsVarlen, HasTail>::dt_gm;
	using BaseKernel<T, IsVarlen, HasTail>::a_gm;
	using BaseKernel<T, IsVarlen, HasTail>::istate_gm;
	using BaseKernel<T, IsVarlen, HasTail>::fstate_gm;
	using BaseKernel<T, IsVarlen, HasTail>::has_istate;
	using BaseKernel<T, IsVarlen, HasTail>::out_fstate;
	using BaseKernel<T, IsVarlen, HasTail>::a;
	using BaseKernel<T, IsVarlen, HasTail>::group_count;
	using BaseKernel<T, IsVarlen, HasTail>::seq_len;
	using BaseKernel<T, IsVarlen, HasTail>::has_tail_;
	using BaseKernel<T, IsVarlen, HasTail>::scale16;
	using BaseKernel<T, IsVarlen, HasTail>::subid;
	using BaseKernel<T, IsVarlen, HasTail>::gqkdb_cnt;
	using BaseKernel<T, IsVarlen, HasTail>::v_cnt;
	using BaseKernel<T, IsVarlen, HasTail>::out_cnt;
	using BaseKernel<T, IsVarlen, HasTail>::arrive_cnt;
	using BaseKernel<T, IsVarlen, HasTail>::task_count;
	using BaseKernel<T, IsVarlen, HasTail>::block_num;
	using BaseKernel<T, IsVarlen, HasTail>::hv_real;
	using BaseKernel<T, IsVarlen, HasTail>::is_varlen;
	using BaseKernel<T, IsVarlen, HasTail>::nheads_qk;
	using BaseKernel<T, IsVarlen, HasTail>::total_tokens;
	using BaseKernel<T, IsVarlen, HasTail>::out_token_major;
	using BaseKernel<T, IsVarlen, HasTail>::cu_base;
	using BaseKernel<T, IsVarlen, HasTail>::task_empty;
	using BaseKernel<T, IsVarlen, HasTail>::task_tokens;
	using BaseKernel<T, IsVarlen, HasTail>::qk_group;
	using BaseKernel<T, IsVarlen, HasTail>::g_base;
	using BaseKernel<T, IsVarlen, HasTail>::q_base;
	using BaseKernel<T, IsVarlen, HasTail>::k_base;
	using BaseKernel<T, IsVarlen, HasTail>::v_base;
	using BaseKernel<T, IsVarlen, HasTail>::b_base;
	using BaseKernel<T, IsVarlen, HasTail>::dt_base;
	using BaseKernel<T, IsVarlen, HasTail>::tmp_base;
	using BaseKernel<T, IsVarlen, HasTail>::o_base;
	using BaseKernel<T, IsVarlen, HasTail>::istate_base;
	using BaseKernel<T, IsVarlen, HasTail>::fstate_base;
	using BaseKernel<T, IsVarlen, HasTail>::aqk_base;
	using BaseKernel<T, IsVarlen, HasTail>::akk_base;
	using BaseKernel<T, IsVarlen, HasTail>::g_ub;
	using BaseKernel<T, IsVarlen, HasTail>::q_ub;
	using BaseKernel<T, IsVarlen, HasTail>::k_ub;
	using BaseKernel<T, IsVarlen, HasTail>::dt_ub;
	using BaseKernel<T, IsVarlen, HasTail>::tmp_ub;
	using BaseKernel<T, IsVarlen, HasTail>::strict_tril_mask;
	using BaseKernel<T, IsVarlen, HasTail>::identity;
	using BaseKernel<T, IsVarlen, HasTail>::addrUB;
	using BaseKernel<T, IsVarlen, HasTail>::qhat_ub;
	using BaseKernel<T, IsVarlen, HasTail>::khat_ub;
	using BaseKernel<T, IsVarlen, HasTail>::beta_ub;
	using BaseKernel<T, IsVarlen, HasTail>::beta_b_ub;
	using BaseKernel<T, IsVarlen, HasTail>::gate_pre_b_ub;
	using BaseKernel<T, IsVarlen, HasTail>::gate_sc_ub;
	using BaseKernel<T, IsVarlen, HasTail>::gate_pre_ub;
	using BaseKernel<T, IsVarlen, HasTail>::qplus_ub;
	using BaseKernel<T, IsVarlen, HasTail>::qplusb_ub;
	using BaseKernel<T, IsVarlen, HasTail>::kplus_ub;
	using BaseKernel<T, IsVarlen, HasTail>::kplusb_ub;
	using BaseKernel<T, IsVarlen, HasTail>::kminus_ub;
	using BaseKernel<T, IsVarlen, HasTail>::kres_ub;
	using BaseKernel<T, IsVarlen, HasTail>::gamma_ub;
	using BaseKernel<T, IsVarlen, HasTail>::kplus_kminus_ub;
	using BaseKernel<T, IsVarlen, HasTail>::qplus_kminus_ub;
	using BaseKernel<T, IsVarlen, HasTail>::l_ub;
	using BaseKernel<T, IsVarlen, HasTail>::masked_qk_ub;
	using BaseKernel<T, IsVarlen, HasTail>::m_ub;
	using BaseKernel<T, IsVarlen, HasTail>::m1_ub;
	using BaseKernel<T, IsVarlen, HasTail>::s1_partial_ub;
	using BaseKernel<T, IsVarlen, HasTail>::s1_ub;
	using BaseKernel<T, IsVarlen, HasTail>::ss1_ub;
	using BaseKernel<T, IsVarlen, HasTail>::score_delta_a_ub1;
	using BaseKernel<T, IsVarlen, HasTail>::score_delta_a_ub2;
	using BaseKernel<T, IsVarlen, HasTail>::score_delta_a_ub4;
	using BaseKernel<T, IsVarlen, HasTail>::s2_partial_ub;
	using BaseKernel<T, IsVarlen, HasTail>::ss2_ub;
	using BaseKernel<T, IsVarlen, HasTail>::score_delta_b_ub1;
	using BaseKernel<T, IsVarlen, HasTail>::score_delta_b_ub2;
	using BaseKernel<T, IsVarlen, HasTail>::score_delta_b_ub4;
	using BaseKernel<T, IsVarlen, HasTail>::qhat_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::khat_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::beta_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::beta_b_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::gate_pre_b_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::gate_sc_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::gate_pre_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::kminus_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::kres_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::gamma_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::kplus_kminus_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::qplus_kminus_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::l_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::masked_qk_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::m_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::m1_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::s1_partial_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::s1_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::ss1_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::score_delta_a_ub1_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::score_delta_a_ub2_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::score_delta_a_ub4_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::s2_partial_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::ss2_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::kplus_score2_ub_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::score_delta_b_ub1_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::score_delta_b_ub2_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::score_delta_b_ub4_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::beta;
	using BaseKernel<T, IsVarlen, HasTail>::qplus;
	using BaseKernel<T, IsVarlen, HasTail>::kplus;
	using BaseKernel<T, IsVarlen, HasTail>::kplusb;
	using BaseKernel<T, IsVarlen, HasTail>::kminus;
	using BaseKernel<T, IsVarlen, HasTail>::kres;
	using BaseKernel<T, IsVarlen, HasTail>::gamma;
	using BaseKernel<T, IsVarlen, HasTail>::s2;
	using BaseKernel<T, IsVarlen, HasTail>::beta_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::qd_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::kd_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::ki_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::kr_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::gamma_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::mm_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::s1_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::s2_auto_unroll_id_1;
	using BaseKernel<T, IsVarlen, HasTail>::KdaAddrV;
	using BaseKernel<T, IsVarlen, HasTail>::InitState;
	using BaseKernel<T, IsVarlen, HasTail>::LoadInitState;
	using BaseKernel<T, IsVarlen, HasTail>::StoreFinalState;
	using BaseKernel<T, IsVarlen, HasTail>::gm_ub_single;
	using BaseKernel<T, IsVarlen, HasTail>::Init;
	using BaseKernel<T, IsVarlen, HasTail>::WriteEmptyFinalState;
	using BaseKernel<T, IsVarlen, HasTail>::vec_iter_partial1;
	using BaseKernel<T, IsVarlen, HasTail>::vec_iter_partial2;
	using BaseKernel<T, IsVarlen, HasTail>::stage_prepare_g1_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_v_corr1_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_qplus_kplus_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_kminus_kres_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_iter_final1_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_s1_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_v_corr2_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_masked_qk_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_v_corr1_u0_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_out1_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_tril_inv_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_iter_final2_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_mm_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_s1_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_out1_u0_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_v_corr1_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_qplus_kplus_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_kminus_kres_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_iter_final1_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_s1_u1_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_masked_qk_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_v_corr1_u1_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_out1_u1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_tril_inv_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_iter_final2_u1_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_mm_u0;
	using BaseKernel<T, IsVarlen, HasTail>::stage_s1_u0_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_out1_u1_x1;
	using BaseKernel<T, IsVarlen, HasTail>::stage_v_corr1_u0_x2;
	using BaseKernel<T, IsVarlen, HasTail>::stage_finish_pipeline;
	uint64_t task_chunk_base = 0;
	uint64_t gk_base, qg_base, kg_base, v_new_base, h_base;
	AscendC::GlobalTensor<float> gk_gm;
	AscendC::GlobalTensor<T> qg_gm, kg_gm, v_new_gm, h_gm;
	uint32_t task_head = 0;

	__aicore__ inline void BindRecomputeOutputs(GM_ADDR gk, GM_ADDR qg, GM_ADDR kg,
		GM_ADDR vNew, GM_ADDR h, const __gm__ KdaFd32TilingData *td);
	__aicore__ inline void BindRecomputeTask();
	__aicore__ inline void StorePreviousHToGm(__ubuf__ void *sUb, int loopId, int chunkInGroup);
	__aicore__ inline void BindTaskVarlen(uint32_t fh);
	template <bool varlen>
	__aicore__ inline void BindTask(uint32_t fh);

	template <uint32_t id>
	__aicore__ inline void vec_prepare_qplus_kplus_kminus_kres(__ubuf__ void *qplus_ub, __ubuf__ void *qplusb_ub, __ubuf__ void *kplus_ub, __ubuf__ void *kplusb_ub,
		__ubuf__ void *kminus_ub, __ubuf__ void *kres_ub, __ubuf__ void *gate_sc_ub, __ubuf__ void *gamma_ub, int loopId);
	template <int U>
	__aicore__ inline void vec_prepare_qplus_kplus_kminus_kres(int loop_id, uint32_t qplus_ub, uint32_t kplus_ub, uint32_t kplusb_ub, uint32_t qplusb_ub, uint32_t kminus_ub, uint32_t kres_ub, uint32_t gate_pre_ub, uint32_t qhat_ub, uint32_t khat_ub, uint32_t gate_sc_ub, uint32_t gate_pre_b_ub);
	__aicore__ inline void vec_tril(__ubuf__ void *masked_qk_ub, __ubuf__ void *l_ub, __ubuf__ void *kplus_kminus_ub, __ubuf__ void *qplus_kminus_ub, __ubuf__ void *beta_ub);
	__aicore__ inline void vec_tril(int loop_id, uint32_t masked_qk_ub, uint32_t l_ub, uint32_t kplus_kminus_ub, uint32_t qplus_kminus_ub, uint32_t beta_b_ub);

	template <bool STEADY>
	__aicore__ inline void stage_prepare_qplus_kplus_kminus_kres_u0(int iter, int group_count);
	template <bool STEADY>
	__aicore__ inline void stage_iter_partial1_u0(int iter, int group_count);
	template <bool STEADY>
	__aicore__ inline void stage_iter_partial2_u0(int iter, int group_count);
	template <bool STEADY>
	__aicore__ inline void stage_iter_partial1_u1(int iter, int group_count);
	template <bool STEADY>
	__aicore__ inline void stage_iter_partial2_u1(int iter, int group_count);
	template <bool STEADY>
	__aicore__ inline void stage_tril_u0(int iter, int group_count);
	template <bool STEADY>
	__aicore__ inline void stage_tril_u1(int iter, int group_count);
	template <bool STEADY>
	__aicore__ inline void RunPipelineStages(int iter, int groupCount);
	__aicore__ inline void Process(int dense_group_count);
#endif
};

#if defined(__DAV_C310_CUBE__)
#include "chunk_kda_fwd_32_recompute_matmul.h"
#include "chunk_kda_fwd_32_export.h"
#elif defined(__DAV_C310_VEC__)
#include "chunk_kda_fwd_32_recompute_vec.h"
#include "chunk_kda_fwd_32_export.h"
#endif

namespace KdaForward {
namespace Chunk32 {

#if defined(__DAV_C310_CUBE__)
template <bool IsVarlen, bool HasTail>
__aicore__ inline __attribute__((noinline)) void RunKernelExportCube(
    GM_ADDR workspace, GM_ADDR vNew, const __gm__ KdaFd32TilingData *td)
{
    KernelExport<bfloat16_t, IsVarlen, HasTail> kda;
    kda.tmp_gm = workspace;
    kda.task_count = td->taskCount;
    kda.block_num = td->blockNum;
    kda.is_varlen = td->varlenMode;
    kda.hv_real = td->hvNumReal;
    kda.cu_base = (uint64_t)((__gm__ uint8_t *)td + offsetof(KdaFd32TilingData, cuData));
    kda.total_tokens = td->seqLen;
    kda.v_new_gm.SetGlobalBuffer((__gm__ bfloat16_t *)vNew);
    kda.Init();
    kda.Process((int)td->nChunks);
}

#elif defined(__DAV_C310_VEC__)
template <bool IsVarlen, bool HasTail>
__aicore__ inline __attribute__((noinline)) void RunKernelExport(
    GM_ADDR aLog, GM_ADDR g, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR dtBias,
    GM_ADDR workspace, GM_ADDR attnOut, GM_ADDR initialState, GM_ADDR finalState,
    GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk, GM_ADDR qg, GM_ADDR kg, GM_ADDR vNew, GM_ADDR h,
    const __gm__ KdaFd32TilingData *td)
{
    KernelExport<bfloat16_t, IsVarlen, HasTail> kda;
    kda.Init(td->nChunks, td->scaleBf16, td->gateScaleBits,
                    aLog, g, q, k, v, beta, dtBias, workspace, attnOut,
                    initialState, finalState, td->hasInitialState, td->outputFinalState,
                    td->seqLen, td->qkGroup, td->taskCount, td->hvNumReal, td->blockNum,
                    td->varlenMode,
                    (uint64_t)((__gm__ uint8_t *)td + offsetof(KdaFd32TilingData, cuData)),
                    td->epsilonBits, td->gateFlags);
    kda.BindScoreOutputs(aqk, akk);
    kda.BindRecomputeOutputs(gk, qg, kg, vNew, h, td);
    kda.out_token_major = td->outTokenMajor;
    kda.Process((int)td->nChunks);
}
#endif

__aicore__ inline void Run(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR initialState,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR attnOut,
    GM_ADDR finalState, GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk,
    GM_ADDR w, GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR vNew, GM_ADDR h,
    GM_ADDR qgScaled, GM_ADDR uSeed, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)cuSeqlens; (void)chunkIndices;
    (void)w; (void)u; (void)qgScaled; (void)uSeed;
    const __gm__ KdaFd32TilingData *td = reinterpret_cast<const __gm__ KdaFd32TilingData *>(tiling);
#if defined(__DAV_C310_CUBE__)
    (void)q; (void)k; (void)v; (void)g; (void)beta; (void)aLog; (void)dtBias;
    (void)attnOut; (void)initialState; (void)finalState;
    if (td->varlenMode == 0 && td->seqLen % tokens_per_group == 0) {
        RunKernelExportCube<false, false>(workspace, vNew, td);
    } else if (td->varlenMode == 0) {
        RunKernelExportCube<false, true>(workspace, vNew, td);
    } else {
        RunKernelExportCube<true, true>(workspace, vNew, td);
    }
#elif defined(__DAV_C310_VEC__)
    if (td->varlenMode == 0 && td->seqLen % tokens_per_group == 0) {
        RunKernelExport<false, false>(aLog, g, q, k, v, beta, dtBias, workspace, attnOut, initialState, finalState, gk, aqk, akk, qg, kg, vNew, h, td);
    } else if (td->varlenMode == 0) {
        RunKernelExport<false, true>(aLog, g, q, k, v, beta, dtBias, workspace, attnOut, initialState, finalState, gk, aqk, akk, qg, kg, vNew, h, td);
    } else {
        RunKernelExport<true, true>(aLog, g, q, k, v, beta, dtBias, workspace, attnOut, initialState, finalState, gk, aqk, akk, qg, kg, vNew, h, td);
    }
#endif
}

} // namespace Chunk32
} // namespace KdaForward

} // namespace KdaExport
