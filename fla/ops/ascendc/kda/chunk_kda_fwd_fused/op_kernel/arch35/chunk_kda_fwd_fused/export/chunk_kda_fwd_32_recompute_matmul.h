#pragma once

// Optional-output specializations. The base Kernel remains the original fast path.

template <typename T, bool IsVarlen, bool HasTail>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::copy_l0c_to_l1_y1(int loop_id, uint32_t stateAccA_slot, uint32_t y1_c_slot, uint32_t chunkInGroup) {
		AscendC::LocalTensor<float> y1_l0c = L0c<float>(addrL0C[y1_c_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> y1_l1 = L1b<T>(addrL1[stateAccA_slot]*l1_addr_unit);

		this->template copy_l0c_to_l1_bf16<chunk_size,value_dim>(y1_l1, y1_l0c);
		if constexpr (!FastInfer) {
			const int64_t rowBase = tokens_per_group * (int64_t)loop_id + chunk_size * (int64_t)chunkInGroup;
			int64_t validRows = chunk_size;
			if (has_tail_) {
				validRows = (int64_t)seq_len - rowBase;
				validRows = validRows < 0 ? 0 : (validRows > chunk_size ? chunk_size : validRows);
			}
			if (validRows > 0) {
				AscendC::SetFixpipeNz2ndFlag(1, 1, 1);
				AscendC::DataCopyCO12DstParams p;
				p.sid = 0;
				p.nSize = value_dim;
				p.mSize = validRows;
				p.dstStride = value_dim;
				p.srcStride = chunk_size;
				p.quantPre = QuantMode_t::F322BF16;
				p.reluPre = false;
				p.unitFlag = 0;
				p.nz2ndEn = true;
				const int64_t globalRow = task_head * total_tokens + task_tokens + rowBase;
				AscendC::DataCopy(v_new_gm[globalRow * value_dim], y1_l0c, p);
			}
		}
	}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::stage_l1_y1_u0(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y1_c_slot);
		    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y1_a_slot);
		    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y1_c_slot);
		}
		AscendC::Mutex::Lock<PIPE_FIX>(stateAccA_slot);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  copy_l0c_to_l1_y1(iter - 1, stateAccA_slot, y1_c_slot, 0);
	}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::stage_l1_y1_u0_x1(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y2_a_slot);
		    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y2_c_slot);
		    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y2_c_slot);
		}
		AscendC::Mutex::Lock<PIPE_FIX>(stateAccB_slot);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  copy_l0c_to_l1_y1(iter - 1, stateAccB_slot, y2_c_slot, 1);
	}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::stage_l1_y1_u1(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y1_a_auto_unroll_id_1_slot);
		    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y1_c_auto_unroll_id_1_slot);
		}
		AscendC::Mutex::Lock<PIPE_FIX>(y1_auto_unroll_id_1_slot);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y1_c_auto_unroll_id_1_slot);
		    copy_l0c_to_l1_y1(iter - 1, y1_auto_unroll_id_1_slot, y1_c_auto_unroll_id_1_slot, 2);
		}
	}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::stage_l1_y1_u1_x1(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y2_a_auto_unroll_id_1_slot);
		    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y2_c_auto_unroll_id_1_slot);
		}
		AscendC::Mutex::Lock<PIPE_FIX>(y2_auto_unroll_id_1_slot);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y2_c_auto_unroll_id_1_slot);
		    copy_l0c_to_l1_y1(iter - 1, y2_auto_unroll_id_1_slot, y2_c_auto_unroll_id_1_slot, 3);
		}
	}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::RunPipelineStages(int iter, int groupCount) {
		// 静态流水顺序：准备、score/求逆、state 更新和输出写回不得交叉移动。
		this->template stage_l0ab_y1_u0<STEADY>(iter, groupCount);
		this->template stage_state_acc_a_u0<STEADY>(iter, groupCount);
		this->template stage_l1_y1_u0<STEADY>(iter, groupCount);
		this->template stage_l0ab_iter_out_a_u0<STEADY>(iter, groupCount);
		this->template stage_iter_out_a_u0<STEADY>(iter, groupCount);
		this->template stage_writeback_score_delta_a_primary<STEADY>(iter, groupCount);
		this->template stage_l0ab_kplus_kminus_u1<STEADY>(iter, groupCount);
		this->template stage_ub_kds1_u0<STEADY>(iter, groupCount);
		this->template stage_l0ab_kplus_kminus_u1_x1<STEADY>(iter, groupCount);
		this->template stage_kplus_kminus_u1<STEADY>(iter, groupCount);
		this->template stage_kplus_kminus_u1_x1<STEADY>(iter, groupCount);
		this->template stage_l0ab_kplus_qplus_score_b_u0<STEADY>(iter, groupCount);
		this->template stage_ub_kplus_kminus_u1<STEADY>(iter, groupCount);
		this->template stage_ub_kplus_kminus_u1_x1<STEADY>(iter, groupCount);
		this->template stage_kplus_qplus_score_a_u0<STEADY>(iter, groupCount);
		this->template stage_ub_gamma_u1<STEADY>(iter, groupCount);
		this->template stage_ub_kds1_u0_x1<STEADY>(iter, groupCount);
		this->template stage_l0ab_y2_u0<STEADY>(iter, groupCount);
		this->template stage_state_acc_a_u0_x1<STEADY>(iter, groupCount);
		this->template stage_l1_y1_u0_x1<STEADY>(iter, groupCount);
		this->template stage_l0ab_iter_out_b_u0<STEADY>(iter, groupCount);
		this->template stage_iter_out_a_u0_x1<STEADY>(iter, groupCount);
		this->template stage_writeback_score_delta_b_primary<STEADY>(iter, groupCount);
		this->template stage_ub_kds1_u0_x2<STEADY>(iter, groupCount);
		this->template stage_l0ab_kplus_qplus_score_a_u1<STEADY>(iter, groupCount);
		this->template stage_kplus_qplus_score_a_u1<STEADY>(iter, groupCount);
		this->template stage_ub_kds1_u1<STEADY>(iter, groupCount);
		this->template stage_l0ab_y1_u1<STEADY>(iter, groupCount);
		this->template stage_state_acc_a_u1<STEADY>(iter, groupCount);
		this->template stage_l1_y1_u1<STEADY>(iter, groupCount);
		this->template stage_l0ab_iter_out_a_u1<STEADY>(iter, groupCount);
		this->template stage_iter_out_a_u1<STEADY>(iter, groupCount);
		this->template stage_writeback_score_delta_a_unrolled<STEADY>(iter, groupCount);
		this->template stage_l0ab_kplus_kminus_u0<STEADY>(iter, groupCount);
		this->template stage_ub_kds1_u1_x1<STEADY>(iter, groupCount);
		this->template stage_l0ab_kplus_kminus_u0_x1<STEADY>(iter, groupCount);
		this->template stage_kplus_kminus_u0<STEADY>(iter, groupCount);
		this->template stage_l0ab_kplus_qplus_score_b_u1<STEADY>(iter, groupCount);
		this->template stage_kplus_kminus_u0_x1<STEADY>(iter, groupCount);
		this->template stage_ub_kplus_kminus_u0<STEADY>(iter, groupCount);
		this->template stage_ub_kplus_kminus_u0_x1<STEADY>(iter, groupCount);
		this->template stage_kplus_qplus_score_a_u1_x1<STEADY>(iter, groupCount);
		this->template stage_ub_gamma_u0<STEADY>(iter, groupCount);
		this->template stage_ub_kds1_u1_x2<STEADY>(iter, groupCount);
		this->template stage_l0ab_y2_u1<STEADY>(iter, groupCount);
		this->template stage_state_acc_a_u1_x1<STEADY>(iter, groupCount);
		this->template stage_l1_y1_u1_x1<STEADY>(iter, groupCount);
		this->template stage_l0ab_iter_out_b_u1<STEADY>(iter, groupCount);
		this->template stage_iter_out_a_u1_x1<STEADY>(iter, groupCount);
		this->template stage_writeback_score_delta_b_unrolled<STEADY>(iter, groupCount);
		this->template stage_ub_kds1_u1_x3<STEADY>(iter, groupCount);
		this->template stage_l0ab_kplus_qplus_score_a_u0<STEADY>(iter, groupCount);
		this->template stage_kplus_qplus_score_a_u0_x1<STEADY>(iter, groupCount);
		this->template stage_ub_kds1_u0_x3<STEADY>(iter, groupCount);
		this->template stage_finish_pipeline<STEADY>(iter, groupCount);
	}

template <typename T, bool IsVarlen, bool HasTail>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::Process(int group_count) {

		const int pipelineStages = 2;

		// 任务循环:与 AIV 侧使用同一任务序列
		// (task_count=0 → legacy 单任务)。AIC 无 GM 视图,任务间只需重置
		// 同步生命周期;stage 计数全部由 iter 参数驱动。
		const uint32_t task_begin = AscendC::GetBlockIdx();
		const uint32_t task_end = task_count ? (uint32_t)task_count : (task_begin + 1);
		const uint32_t task_step = task_count ? (uint32_t)block_num : 1;
		for (uint32_t task = task_begin; task < task_end; task += task_step) {
			// 每任务组数:IsVarlen 从 cu_seqlens 解析(与 AIV 同一数据);空序列跳过
			int groupCount = group_count;
			if (is_varlen) {
				const uint32_t seq = task / (uint32_t)hv_real;
				const __gm__ int64_t *cu = (const __gm__ int64_t *)cu_base;
				const int64_t len = cu[seq + 1] - cu[seq];
				if (len <= 0) {
					continue;
				}
				groupCount = (int)((len + tokens_per_group - 1) / tokens_per_group);
			}
			if constexpr (!FastInfer) {
				task_tokens = 0;
				task_head = task;
				if (is_varlen) {
					const uint32_t seq = task / (uint32_t)hv_real;
					const __gm__ int64_t *cu = (const __gm__ int64_t *)cu_base;
					task_tokens = (uint64_t)cu[seq];
					seq_len = (uint64_t)(cu[seq + 1] - cu[seq]);
					task_head = task % (uint32_t)hv_real;
				} else {
					seq_len = total_tokens;
					task_head = hv_real ? task % (uint32_t)hv_real : task;
					task_tokens = hv_real ? (task / (uint32_t)hv_real) * (uint64_t)hv_real * seq_len : 0;
				}
				has_tail_ = (seq_len % tokens_per_group != 0) ? 1 : 0;
			}
			syncCV.Init();

			// 边沿组直接复用 stage;守卫、同步和 buffer 管理均留在 stage 内。
        for (int iter = 0; iter < pipelineStages - 1 && iter < groupCount; iter++) {
				this->template RunPipelineStages<false>(iter, groupCount);
			}

        for (int iter = pipelineStages - 1; iter < groupCount; iter++) {
				this->template RunPipelineStages<true>(iter, groupCount);
			}
        for (int iter = groupCount; iter < groupCount + pipelineStages - 1; iter++) {
				this->template RunPipelineStages<false>(iter, groupCount);
			}

			syncCV.Finalize();
		}  // task 循环

	}
