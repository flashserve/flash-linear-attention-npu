#pragma once

// Optional-output specializations. The base Kernel remains the original fast path.

template <typename T>
__simd_vf__ inline void ChunkKda32BackupRawQKVf(
    __ubuf__ T *dst, __ubuf__ T *q, __ubuf__ T *k)
{
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::RegTensor<T> rawQ, rawK;
    AscendC::Reg::DataCopy(rawQ, q);
    AscendC::Reg::DataCopy(rawK, k);
    AscendC::Reg::DataCopy(dst, rawQ, mask);
    AscendC::Reg::DataCopy(dst + key_dim, rawK, mask);
}

template <typename T, bool IsVarlen, bool HasTail>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::BindRecomputeOutputs(
		GM_ADDR gk, GM_ADDR qg, GM_ADDR kg, GM_ADDR vNew, GM_ADDR h,
		const __gm__ KdaFd32TilingData *td)
	{
		if constexpr (!FastInfer) {
			gk_base = (uint64_t)gk;
			qg_base = (uint64_t)qg;
			kg_base = (uint64_t)kg;
			v_new_base = (uint64_t)vNew;
			h_base = (uint64_t)h;
		}
	}

template <typename T, bool IsVarlen, bool HasTail>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::BindRecomputeTask()
	{
		if constexpr (!FastInfer) {
			gk_gm.SetGlobalBuffer((__gm__ float *)gk_base + (task_head * total_tokens + task_tokens) * key_dim);
			qg_gm.SetGlobalBuffer((__gm__ T *)qg_base + (task_head * total_tokens + task_tokens) * key_dim);
			kg_gm.SetGlobalBuffer((__gm__ T *)kg_base + (task_head * total_tokens + task_tokens) * key_dim);
			h_gm.SetGlobalBuffer((__gm__ T *)h_base);
		}
	}

template <typename T, bool IsVarlen, bool HasTail>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::StorePreviousHToGm(__ubuf__ void *sUb, int loopId, int chunkInGroup)
	{
		if constexpr (FastInfer) {
			return;
		} else {
		const int64_t chunkRowBase = tokens_per_group * (int64_t)loopId + chunk_size * (int64_t)chunkInGroup;
		if (chunkRowBase >= (int64_t)seq_len) {
			return;
		}
		const int64_t chunkGlobal = task_chunk_base + chunkRowBase / chunk_size;
		const uint64_t offset = (chunkGlobal * hv_real + task_head) * key_dim * value_dim
			+ (uint64_t)subid * state_k_half * value_dim;
		const uint32_t srcAddr = KdaAddrV(sUb);
		AscendC::DataCopyParams gather;
		gather.blockCount = value_dim * sizeof(T) / block_bytes;
		gather.blockLen = 1;
		gather.srcStride = fv_block_bytes / block_bytes - 1;
		gather.dstStride = 0;
		AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
		AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
		for (uint16_t row = 0; row < state_k_half; ++row) {
			AscendC::LocalTensor<T> src(
				AscendC::TPosition::VECCALC, srcAddr + row * fractal_len * sizeof(T), value_dim);
			AscendC::DataCopy(h_gm[offset + (uint64_t)row * value_dim], src, gather);
		}
		AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
		AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
		}
	}

template <typename T, bool IsVarlen, bool HasTail>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::BindTaskVarlen(uint32_t fh)
	{
		const uint32_t hv = (uint32_t)hv_real;
		const uint32_t seq = fh / hv;
		const uint32_t head = fh - seq * hv;
		if constexpr (!FastInfer) {
			task_head = head;
		}
		const uint32_t qk_head = head / qk_group;
		const __gm__ int64_t *cu = (const __gm__ int64_t *)cu_base;
		const int64_t tok0 = cu[seq];
		const int64_t tok1 = cu[seq + 1];
		const int64_t len = tok1 - tok0;
		task_empty = (len <= 0) ? 1 : 0;
		if constexpr (!FastInfer) {
			task_tokens = (uint64_t)tok0;
			task_chunk_base = 0;
			for (uint32_t prev = 0; prev < seq; ++prev) {
				const int64_t prevLen = cu[prev + 1] - cu[prev];
				task_chunk_base += prevLen > 0 ? (prevLen + chunk_size - 1) / chunk_size : 0;
			}
		}
		seq_len = task_empty ? 1 : (uint64_t)len;
		group_count = task_empty ? 0 : (uint32_t)((len + tokens_per_group - 1) / tokens_per_group);
		has_tail_ = (seq_len % tokens_per_group != 0) ? 1 : 0;
		const uint64_t qkOffset = is_varlen == 2
			? ((uint64_t)qk_head * total_tokens + (uint64_t)tok0) * key_dim
			: ((uint64_t)tok0 * nheads_qk + qk_head) * key_dim;
		const uint64_t gOffset = is_varlen == 2
			? ((uint64_t)head * total_tokens + (uint64_t)tok0) * key_dim
			: ((uint64_t)tok0 * hv + head) * key_dim;
		const uint64_t vOffset = is_varlen == 2
			? ((uint64_t)head * total_tokens + (uint64_t)tok0) * value_dim
			: ((uint64_t)tok0 * hv + head) * value_dim;
		g_gm.SetGlobalBuffer((__gm__ T *)g_base + gOffset);
		q_gm.SetGlobalBuffer((__gm__ T *)q_base + qkOffset);
		k_gm.SetGlobalBuffer((__gm__ T *)k_base + qkOffset);
		v_gm.SetGlobalBuffer((__gm__ T *)v_base + vOffset);
		// beta 由 host 整调用一次转置为头连续 [HV, T_total](
		// 淘汰标量环):本头行基 = head*T_total + tok0
		b_gm.SetGlobalBuffer((__gm__ T *)b_base + (uint64_t)head*total_tokens + (uint64_t)tok0);
		dt_gm.SetGlobalBuffer((__gm__ float *)dt_base + key_dim*head);
		tmp_gm.SetGlobalBuffer((__gm__ T *)tmp_base + ((uint64_t)tok0*hv + head)*value_dim);
		o_gm.SetGlobalBuffer((__gm__ T *)o_base + ((uint64_t)tok0*hv + head)*value_dim);
		aqk_gm.SetGlobalBuffer((__gm__ T *)aqk_base + ((uint64_t)head*total_tokens + (uint64_t)tok0)*chunk_size);
		akk_gm.SetGlobalBuffer((__gm__ T *)akk_base + ((uint64_t)head*total_tokens + (uint64_t)tok0)*chunk_size);
		if (has_istate) {
			istate_gm.SetGlobalBuffer((__gm__ float *)istate_base + key_dim*value_dim*fh + (uint64_t)subid*(key_dim/2)*value_dim);
		}
		if (out_fstate) {
			fstate_gm.SetGlobalBuffer((__gm__ float *)fstate_base + key_dim*value_dim*fh + (uint64_t)subid*(key_dim/2)*value_dim);
		}
		a = a_gm.GetValue(head);
		a = -a;
		// exp(A_log) 下溢成 +0(A_log < -87.3)时 a = -0:-inf 尾行填充
		// 会算 0×(-inf)=NaN。钳到最小正规负数即可(-FLT_MIN × -inf = +inf,仍得
		// step_gate=-0),对有效行的扰动 ~1e-38 量级,可忽略。
		if (a == 0.0f) {
			a = -1.17549435e-38f;
		}
		if (gate_flags & 1) {
			g32_gm.SetGlobalBuffer((__gm__ float *)g_base + gOffset);
		}
		if (gate_flags & 2) {
			b32_gm.SetGlobalBuffer((__gm__ float *)b_base + (uint64_t)head*total_tokens + (uint64_t)tok0);
		}
		if (!task_empty) {
			this->template gm_ub_single<1, key_dim, 4>(dt_ub, dt_gm);
		}
		gqkdb_cnt = 0; v_cnt = 0; out_cnt = 0; arrive_cnt = 0;
		if constexpr (!FastInfer) {
			BindRecomputeTask();
		}
	}

template <typename T, bool IsVarlen, bool HasTail>
template <bool varlen>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::BindTask(uint32_t fh)
	{
		if constexpr (varlen) {
			BindTaskVarlen(fh);
			return;
		}
		task_empty = 0;
		if constexpr (!FastInfer) {
			task_chunk_base = hv_real ? (fh / hv_real) * ((seq_len + chunk_size - 1) / chunk_size) : 0;
			task_head = hv_real ? fh % hv_real : fh;
			task_tokens = hv_real ? (fh / hv_real) * hv_real * seq_len : 0;
		}
		const uint32_t bias_head = hv_real ? (uint32_t)(fh % hv_real) : fh;
		const uint32_t qk_head = fh / qk_group;
		g_gm.SetGlobalBuffer((__gm__ T *)g_base + seq_len*key_dim*fh);
		q_gm.SetGlobalBuffer((__gm__ T *)q_base + seq_len*key_dim*qk_head);
		k_gm.SetGlobalBuffer((__gm__ T *)k_base + seq_len*key_dim*qk_head);
		v_gm.SetGlobalBuffer((__gm__ T *)v_base + seq_len*value_dim*fh);
		b_gm.SetGlobalBuffer((__gm__ T *)b_base + seq_len*fh);
		dt_gm.SetGlobalBuffer((__gm__ float *)dt_base + key_dim*bias_head);  // 每头 key_dim 个 dt_bias(按通道跳,不是按 token 组)
		tmp_gm.SetGlobalBuffer((__gm__ T *)tmp_base + seq_len*value_dim*fh);
		if (out_token_major) {
			const uint32_t batch = fh / hv_real;
			const uint32_t head = fh - batch * hv_real;
			o_gm.SetGlobalBuffer((__gm__ T *)o_base + ((uint64_t)batch*seq_len*hv_real + head)*value_dim);
		} else {
			o_gm.SetGlobalBuffer((__gm__ T *)o_base + seq_len*value_dim*fh);
		}
		aqk_gm.SetGlobalBuffer((__gm__ T *)aqk_base + seq_len*chunk_size*fh);
		akk_gm.SetGlobalBuffer((__gm__ T *)akk_base + seq_len*chunk_size*fh);
		// state GM 按任务 + k 半幅寻址:[B*HV,K,V] fp32,本 AIV 取 k∈[subid*64,+64)
		if (has_istate) {
			istate_gm.SetGlobalBuffer((__gm__ float *)istate_base + key_dim*value_dim*fh + (uint64_t)subid*(key_dim/2)*value_dim);
		}
		if (out_fstate) {
			fstate_gm.SetGlobalBuffer((__gm__ float *)fstate_base + key_dim*value_dim*fh + (uint64_t)subid*(key_dim/2)*value_dim);
		}
		a = a_gm.GetValue(bias_head);
		a = -a;
		// 同上:exp(A_log) 下溢成 +0 时钳到最小正规负数,防 -inf 尾行出 NaN。
		if (a == 0.0f) {
			a = -1.17549435e-38f;
		}
		if (gate_flags & 1) {
			g32_gm.SetGlobalBuffer((__gm__ float *)g_base + seq_len*key_dim*fh);
		}
		if (gate_flags & 2) {
			b32_gm.SetGlobalBuffer((__gm__ float *)b_base + seq_len*fh);
		}
		this->template gm_ub_single<1, key_dim, 4>(dt_ub, dt_gm);
		gqkdb_cnt = 0; v_cnt = 0; out_cnt = 0; arrive_cnt = 0;
		if constexpr (!FastInfer) {
			BindRecomputeTask();
		}
	}

template <typename T, bool IsVarlen, bool HasTail>
template <uint32_t id>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::vec_prepare_qplus_kplus_kminus_kres(__ubuf__ void *qplus_ub, __ubuf__ void *qplusb_ub, __ubuf__ void *kplus_ub, __ubuf__ void *kplusb_ub,
		__ubuf__ void *kminus_ub, __ubuf__ void *kres_ub, __ubuf__ void *gate_sc_ub, __ubuf__ void *gamma_ub, int loopId)
	{
		uint32_t scale_bits = (uint32_t)scale16 << bits_per_16b_elem;
		float scale = *((float *)&scale_bits);
		// 各 16KiB staging 借用本 stage 的空窗：主用 addrUB[27](303)，auto 用 addrUB[9](88)。
		// auto 的 88-119 已消费完主 khat/gate_sc 和上一迭代 score_delta，且不覆盖 out2_ub_auto。
		// 两条路径都必须在本函数末尾同步 drain GM，之后才允许进入这些槽的后续生命周期。
		constexpr uint32_t gk_scratch_index = id == 0 ? 27 : 9;
		__ubuf__ float *gk_stage = nullptr;
		if constexpr (!FastInfer) {
			gk_stage = (__ubuf__ float *)Ub(addrUB[gk_scratch_index] * ub_addr_unit).GetPhyAddr();
		}

		if (seq_len == 1 && subid == 0) {
			ChunkKda32BackupRawQKVf<T>(
				(__ubuf__ T *)dt_ub, (__ubuf__ T *)q_ub[id], (__ubuf__ T *)k_ub[id]);
		}

		__VEC_SCOPE__{
			RegTensor<float> vreg_scale;
			RegTensor<float> vreg_gs1, vreg_gs2, vreg_gss3, vreg_gss4, vreg_ngs1_exp, vreg_ngs2_exp, vreg_ngss3_exp, vreg_ngss4_exp;
			RegTensor<float> vreg_gamma_exp1, vreg_gamma_exp2, vreg_gamma_exp3, vreg_zero, vreg_gs3, vreg_gs4;
			RegTensor<float> vreg_gamma_exp1_f32_low, vreg_gamma_exp1_f32_high;

			MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();

			Duplicate(vreg_zero, (float)0.0);
			Duplicate(vreg_scale, scale);
			Duplicate(vreg_gs1, (float)0.0);
			Duplicate(vreg_gs2, (float)0.0);
			Duplicate(vreg_gss3, (float)0.0);
			Duplicate(vreg_gss4, (float)0.0);

			{
				DataCopy(vreg_gs3, (__ubuf__ float *)tmp_ub[id] + 2*tmp_slot_elems);
				DataCopy(vreg_gs4, (__ubuf__ float *)tmp_ub[id] + 3*tmp_slot_elems);
				Exp(vreg_gamma_exp1, vreg_gs3, preg_all);
				Exp(vreg_gamma_exp2, vreg_gs4, preg_all);
				Adds(vreg_gamma_exp1_f32_low, vreg_gamma_exp1, (float)0.0, preg_all);
				Adds(vreg_gamma_exp1_f32_high, vreg_gamma_exp2, (float)0.0, preg_all);

				DataCopy(vreg_gamma_exp2, (__ubuf__ float *)gamma_ub);
				DataCopy(vreg_gamma_exp3, (__ubuf__ float *)gamma_ub + half_channels);

				Exp(vreg_ngss3_exp, vreg_gamma_exp2, preg_all);
				Exp(vreg_ngss4_exp, vreg_gamma_exp3, preg_all);
				Interleave((RegTensor<uint32_t> &)vreg_ngss3_exp, (RegTensor<uint32_t> &)vreg_ngss4_exp, (RegTensor<uint32_t> &)vreg_ngss3_exp, (RegTensor<uint32_t> &)vreg_ngss4_exp);

				DataCopy((__ubuf__ float *)gamma_ub, vreg_ngss3_exp, preg_all);
				DataCopy((__ubuf__ float *)gamma_ub + half_channels, vreg_ngss4_exp, preg_all);

				FusedExpSub(vreg_gamma_exp2, vreg_gamma_exp2, vreg_gs3, preg_all);
				FusedExpSub(vreg_gamma_exp3, vreg_gamma_exp3, vreg_gs4, preg_all);

			}

			// qg 与 qPlus 同值；多 token 时复用已消费的 q_ub 行保存 ND qg，
			// 不改变 qPlus 的 NZ 布局，也不需要额外 NZ->ND 暂存区。
        for (uint16_t i = 0; i < (uint16_t)chunk_half_rows; i++) {
				RegTensor<T> vreg_kk1, vreg_kk2, vreg_qq1, vreg_qq2;
				RegTensor<float> vreg_gg1, vreg_gg2, vreg_gg3, vreg_gg4;
				RegTensor<float> vreg_gs1_exp, vreg_gs2_exp, vreg_gss3_exp, vreg_gss4_exp;
				RegTensor<float> vreg_kk1_f32_low, vreg_kk1_f32_high;
				RegTensor<float> vreg_kk2_f32_low, vreg_kk2_f32_high;
				RegTensor<float> vreg_qq1_f32_low, vreg_qq1_f32_high;
				RegTensor<float> vreg_qq2_f32_low, vreg_qq2_f32_high;
				DataCopy(vreg_kk1, (__ubuf__ T *)k_ub[id] + i*key_dim);
				DataCopy(vreg_kk2, (__ubuf__ T *)k_ub[id] + i*key_dim + chunk_half_rows*key_dim);

				Cast<float, T, bf2fZero>(vreg_kk1_f32_low, vreg_kk1, preg_all);
				Cast<float, T, bf2fOne>(vreg_kk1_f32_high, vreg_kk1, preg_all);
				Cast<float, T, bf2fZero>(vreg_kk2_f32_low, vreg_kk2, preg_all);
				Cast<float, T, bf2fOne>(vreg_kk2_f32_high, vreg_kk2, preg_all);

				DataCopy(vreg_gg1, (__ubuf__ float *)g_ub[id] + i*half_channels);
				DataCopy(vreg_gg2, (__ubuf__ float *)gate_sc_ub + i*half_channels);
				DataCopy(vreg_gg3, (__ubuf__ float *)g_ub[id] + i*half_channels + chunk_half_rows*half_channels);
				DataCopy(vreg_gg4, (__ubuf__ float *)gate_sc_ub + i*half_channels + chunk_half_rows*half_channels);

				Add(vreg_gs1, vreg_gg1, vreg_gs1, preg_all);
				Add(vreg_gs2, vreg_gg2, vreg_gs2, preg_all);
				// Add(vreg_gs3, vreg_gg3, vreg_gs3, preg_all);
				// Add(vreg_gs4, vreg_gg4, vreg_gs4, preg_all);
				Add(vreg_gss3, vreg_gg3, vreg_gss3, preg_all);
				Add(vreg_gss4, vreg_gg4, vreg_gss4, preg_all);

				FusedExpSub(vreg_ngs1_exp, vreg_zero, vreg_gs1, preg_all);
				FusedExpSub(vreg_ngs2_exp, vreg_zero, vreg_gs2, preg_all);
				FusedExpSub(vreg_ngss3_exp, vreg_zero, vreg_gss3, preg_all);
				FusedExpSub(vreg_ngss4_exp, vreg_zero, vreg_gss4, preg_all);
				Exp(vreg_gs1_exp, vreg_gs1, preg_all);
				Exp(vreg_gs2_exp, vreg_gs2, preg_all);
				//Exp(vreg_gs3, vreg_gs3, preg_all);
				//Exp(vreg_gs4, vreg_gs4, preg_all);
				Exp(vreg_gss3_exp, vreg_gss3, preg_all);
				Exp(vreg_gss4_exp, vreg_gss4, preg_all);

				// kMinus/kRes 与 qPlus/kPlus 的全部中间计算均保持 FP32。
				Mul(vreg_gg1, vreg_kk1_f32_low, vreg_ngs1_exp, preg_all);
				Mul(vreg_gg3, vreg_kk1_f32_high, vreg_ngs2_exp, preg_all);
				Mul(vreg_gg2, vreg_kk2_f32_low, vreg_ngss3_exp, preg_all);
				Mul(vreg_gg4, vreg_kk2_f32_high, vreg_ngss4_exp, preg_all);

				RegTensor<float> vreg_kres1_f32_low, vreg_kres1_f32_high;
				RegTensor<float> vreg_kres2_f32_low, vreg_kres2_f32_high;
				Mul(vreg_kres1_f32_low, vreg_gg1, vreg_gamma_exp1_f32_low, preg_all);
				Mul(vreg_kres1_f32_high, vreg_gg3, vreg_gamma_exp1_f32_high, preg_all);
				Mul(vreg_kres2_f32_low, vreg_gg2, vreg_gamma_exp2, preg_all);
				Mul(vreg_kres2_f32_high, vreg_gg4, vreg_gamma_exp3, preg_all);
				Mul(vreg_kres1_f32_low, vreg_kres1_f32_low, vreg_gamma_exp2, preg_all);
				Mul(vreg_kres1_f32_high, vreg_kres1_f32_high, vreg_gamma_exp3, preg_all);

				RegTensor<T> vreg_pack;
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg3, vreg_gg3, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg1, vreg_gg1, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg1, (RegTensor<uint16_t> &)vreg_gg3, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kminus_ub + i*block_elems_16b, vreg_pack, 33, preg_all);
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg4, vreg_gg4, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg2, vreg_gg2, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg2, (RegTensor<uint16_t> &)vreg_gg4, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kminus_ub + i*block_elems_16b + chunk_half_rows*block_elems_16b, vreg_pack, 33, preg_all);

				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_kres1_f32_high, vreg_kres1_f32_high, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_kres1_f32_low, vreg_kres1_f32_low, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_kres1_f32_low, (RegTensor<uint16_t> &)vreg_kres1_f32_high, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kres_ub + i*block_elems_16b, vreg_pack, 33, preg_all);
				if constexpr (!FastInfer) {
					DataCopy((__ubuf__ T *)k_ub[id] + i*key_dim, vreg_pack, preg_all);
				}
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_kres2_f32_high, vreg_kres2_f32_high, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_kres2_f32_low, vreg_kres2_f32_low, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_kres2_f32_low, (RegTensor<uint16_t> &)vreg_kres2_f32_high, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kres_ub + i*block_elems_16b + chunk_half_rows*block_elems_16b, vreg_pack, 33, preg_all);
				if constexpr (!FastInfer) {
					DataCopy((__ubuf__ T *)k_ub[id] + (i + chunk_half_rows)*key_dim, vreg_pack, preg_all);
				}

				// 前半 kPlus。
				Mul(vreg_gg1, vreg_kk1_f32_low, vreg_gs1_exp, preg_all);
				Mul(vreg_gg3, vreg_kk1_f32_high, vreg_gs2_exp, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg1, vreg_gg1, preg_all);
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg3, vreg_gg3, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg1, (RegTensor<uint16_t> &)vreg_gg3, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kplus_ub + i*block_elems_16b, vreg_pack, 33, preg_all);

				// 后半先保留 kPlusB，再乘 anchor 得到 kPlus。
				Mul(vreg_gg1, vreg_kk2_f32_low, vreg_gss3_exp, preg_all);
				Mul(vreg_gg3, vreg_kk2_f32_high, vreg_gss4_exp, preg_all);
				Mul(vreg_gg2, vreg_gg1, vreg_gamma_exp1_f32_low, preg_all);
				Mul(vreg_gg4, vreg_gg3, vreg_gamma_exp1_f32_high, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg1, vreg_gg1, preg_all);
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg3, vreg_gg3, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg1, (RegTensor<uint16_t> &)vreg_gg3, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kplusb_ub + i*block_elems_16b, vreg_pack, 17, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg2, vreg_gg2, preg_all);
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg4, vreg_gg4, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg2, (RegTensor<uint16_t> &)vreg_gg4, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kplus_ub + i*block_elems_16b + chunk_half_rows*block_elems_16b, vreg_pack, 33, preg_all);

				// k 全部写回后再处理 q，缩短 FP32 寄存器跨 Stage 的生命周期。
				DataCopy(vreg_qq1, (__ubuf__ T *)q_ub[id] + i*key_dim);
				DataCopy(vreg_qq2, (__ubuf__ T *)q_ub[id] + i*key_dim + chunk_half_rows*key_dim);
				Cast<float, T, bf2fZero>(vreg_qq1_f32_low, vreg_qq1, preg_all);
				Cast<float, T, bf2fOne>(vreg_qq1_f32_high, vreg_qq1, preg_all);
				Cast<float, T, bf2fZero>(vreg_qq2_f32_low, vreg_qq2, preg_all);
				Cast<float, T, bf2fOne>(vreg_qq2_f32_high, vreg_qq2, preg_all);
				Mul(vreg_qq1_f32_low, vreg_qq1_f32_low, vreg_scale, preg_all);
				Mul(vreg_qq1_f32_high, vreg_qq1_f32_high, vreg_scale, preg_all);
				Mul(vreg_qq2_f32_low, vreg_qq2_f32_low, vreg_scale, preg_all);
				Mul(vreg_qq2_f32_high, vreg_qq2_f32_high, vreg_scale, preg_all);

				Mul(vreg_gg1, vreg_qq1_f32_low, vreg_gs1_exp, preg_all);
				Mul(vreg_gg3, vreg_qq1_f32_high, vreg_gs2_exp, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg1, vreg_gg1, preg_all);
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg3, vreg_gg3, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg1, (RegTensor<uint16_t> &)vreg_gg3, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)qplus_ub + i*block_elems_16b, vreg_pack, 33, preg_all);
				if constexpr (!FastInfer) {
					DataCopy((__ubuf__ T *)q_ub[id] + i*key_dim, vreg_pack, preg_all);
				}

				Mul(vreg_gg1, vreg_qq2_f32_low, vreg_gss3_exp, preg_all);
				Mul(vreg_gg3, vreg_qq2_f32_high, vreg_gss4_exp, preg_all);
				Mul(vreg_gg2, vreg_gg1, vreg_gamma_exp1_f32_low, preg_all);
				Mul(vreg_gg4, vreg_gg3, vreg_gamma_exp1_f32_high, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg1, vreg_gg1, preg_all);
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg3, vreg_gg3, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg1, (RegTensor<uint16_t> &)vreg_gg3, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)qplusb_ub + i*block_elems_16b, vreg_pack, 17, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg2, vreg_gg2, preg_all);
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg4, vreg_gg4, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg2, (RegTensor<uint16_t> &)vreg_gg4, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)qplus_ub + i*block_elems_16b + chunk_half_rows*block_elems_16b, vreg_pack, 33, preg_all);
				if constexpr (!FastInfer) {
					DataCopy((__ubuf__ T *)q_ub[id] + (i + chunk_half_rows)*key_dim, vreg_pack, preg_all);
				}
				if constexpr (!FastInfer) {
					constexpr float log2e = 1.44269504088896340736f;
					Add(vreg_gg1, vreg_gss3, vreg_gs3, preg_all);
					Add(vreg_gg2, vreg_gss4, vreg_gs4, preg_all);
					Muls(vreg_gg1, vreg_gg1, log2e, preg_all);
					Muls(vreg_gg2, vreg_gg2, log2e, preg_all);
					Muls(vreg_gg3, vreg_gs1, log2e, preg_all);
					Muls(vreg_gg4, vreg_gs2, log2e, preg_all);
					Interleave((RegTensor<uint32_t> &)vreg_gg3, (RegTensor<uint32_t> &)vreg_gg4,
						(RegTensor<uint32_t> &)vreg_gg3, (RegTensor<uint32_t> &)vreg_gg4);
					Interleave((RegTensor<uint32_t> &)vreg_gg1, (RegTensor<uint32_t> &)vreg_gg2,
						(RegTensor<uint32_t> &)vreg_gg1, (RegTensor<uint32_t> &)vreg_gg2);
					DataCopy(gk_stage + i*key_dim, vreg_gg3, preg_all);
					DataCopy(gk_stage + i*key_dim + half_channels, vreg_gg4, preg_all);
					DataCopy(gk_stage + (i + chunk_half_rows)*key_dim, vreg_gg1, preg_all);
					DataCopy(gk_stage + (i + chunk_half_rows)*key_dim + half_channels, vreg_gg2, preg_all);
			}

			}
			// T=1:kRes 因子恒为 2^(γ−G)=2^0=1(γ≡G),行 0 直接写归一化 k
			// (其余行乘的 v_new 恒 0,无需处理)。
			if (seq_len == 1 && !task_empty && subid == 0) {
				RegTensor<T> vreg_k0;
				DataCopy(vreg_k0, (__ubuf__ T *)k_ub[id]);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kres_ub, vreg_k0, 33, preg_all);
			}
		}
		if constexpr (!FastInfer) {
			const int64_t rowBase = tokens_per_group * (int64_t)loopId
				+ tokens_per_prepare_pair * (int64_t)id + chunk_size * (int64_t)subid;
			int64_t validRows = chunk_size;
			if constexpr (HasTail) {
				if (has_tail_) {
					validRows = (int64_t)seq_len - rowBase;
					validRows = validRows < 0 ? 0 : (validRows > chunk_size ? chunk_size : validRows);
				}
			}
			if (validRows > 0) {
				AscendC::LocalTensor<float> gkSrc(
					AscendC::TPosition::VECCALC, addrUB[gk_scratch_index] * ub_addr_unit, validRows * key_dim);
				AscendC::LocalTensor<T> qSrc(AscendC::TPosition::VECCALC, KdaAddrV(q_ub[id]), validRows * key_dim);
				AscendC::LocalTensor<T> kSrc(AscendC::TPosition::VECCALC, KdaAddrV(k_ub[id]), validRows * key_dim);
				AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(id);
				AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(id);
				AscendC::DataCopy(gk_gm[rowBase * key_dim], gkSrc, (uint32_t)validRows * key_dim);
				AscendC::DataCopy(qg_gm[rowBase * key_dim], qSrc, (uint32_t)validRows * key_dim);
				AscendC::DataCopy(kg_gm[rowBase * key_dim], kSrc, (uint32_t)validRows * key_dim);
				AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(id);
				AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(id);
			}
		}
		AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(id);

	}

template <typename T, bool IsVarlen, bool HasTail>
template <int U>  // 0=主流水槽位,1=auto_unroll 流水第二槽位
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::vec_prepare_qplus_kplus_kminus_kres(int loop_id, uint32_t qplus_ub, uint32_t kplus_ub, uint32_t kplusb_ub, uint32_t qplusb_ub, uint32_t kminus_ub, uint32_t kres_ub, uint32_t gate_pre_ub, uint32_t qhat_ub, uint32_t khat_ub, uint32_t gate_sc_ub, uint32_t gate_pre_b_ub) {
		AscendC::LocalTensor<uint8_t> qplus_ub_addr = Ub(addrUB[qplus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> qplusb_ub_addr = Ub(addrUB[qplusb_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kplus_ub_addr = Ub(addrUB[kplus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kplusb_ub_addr = Ub(addrUB[kplusb_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kminus_ub_addr = Ub(addrUB[kminus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kres_ub_addr = Ub(addrUB[kres_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> gate_sc_ub_addr = Ub(addrUB[gate_sc_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gate_pre_ub]*ub_addr_unit);

		this->template vec_prepare_qplus_kplus_kminus_kres<U>((__ubuf__ void *)qplus_ub_addr.GetPhyAddr(), (__ubuf__ void *)qplusb_ub_addr.GetPhyAddr(), (__ubuf__ void *)kplus_ub_addr.GetPhyAddr(), (__ubuf__ void *)kplusb_ub_addr.GetPhyAddr(), (__ubuf__ void *)kminus_ub_addr.GetPhyAddr(), (__ubuf__ void *)kres_ub_addr.GetPhyAddr(), (__ubuf__ void *)gate_sc_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr(), loop_id);
	}

template <typename T, bool IsVarlen, bool HasTail>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::vec_tril(__ubuf__ void *masked_qk_ub, __ubuf__ void *l_ub, __ubuf__ void *kplus_kminus_ub, __ubuf__ void *qplus_kminus_ub, __ubuf__ void *beta_ub)
	{

		// T=1:qk 配对路径的 gate 因子恒相消(Aqk = qPlus·kMinusᵀ 与 gate 无关),
		// 用归一化裸 q/k 重算 score[0,0] 覆写 fp32 GEMM 结果。归一化 q/k 在
		// q_ub/k_ub(prepare_g3 写回,行 0 在 subid 0);点积完成后再乘 scale。
		if (seq_len == 1 && !task_empty && subid == 0) {
			__VEC_SCOPE__{
				MaskReg preg_all0 = CreateMask<uint16_t, MaskPattern::ALL>();
				uint32_t scale_bits0 = (uint32_t)scale16 << bits_per_16b_elem;
				float scale0 = *((float *)&scale_bits0);
				RegTensor<float> vreg_scale0, vreg_q0l, vreg_q0h, vreg_k0l, vreg_k0h;
				RegTensor<T> vreg_q0, vreg_k0;
				Duplicate(vreg_scale0, scale0);
				DataCopy(vreg_q0, (__ubuf__ T *)dt_ub);   // T=1 原始 q 备份
				DataCopy(vreg_k0, (__ubuf__ T *)dt_ub + key_dim);
				Cast<float, T, bf2fZero>(vreg_q0l, vreg_q0, preg_all0);
            Cast<float, T, bf2fOne>(vreg_q0h, vreg_q0, preg_all0);
				Cast<float, T, bf2fZero>(vreg_k0l, vreg_k0, preg_all0);
				Cast<float, T, bf2fOne >(vreg_k0h, vreg_k0, preg_all0);
				// 先完成 FP32 点积，再乘 scale；避免 qn·scale 的额外 BF16 往返。
				Mul(vreg_q0l, vreg_q0l, vreg_k0l, preg_all0);
				Mul(vreg_q0h, vreg_q0h, vreg_k0h, preg_all0);
				Add(vreg_q0l, vreg_q0l, vreg_q0h, preg_all0);
				ReduceSum(vreg_q0l, vreg_q0l, preg_all0);
				Mul(vreg_q0l, vreg_q0l, vreg_scale0, preg_all0);
				// 覆写 fp32 score[0,0](fractal 首元素,lane 0),后续 mask/cast 走原路径
				RegTensor<float> vreg_m0, vreg_idx0, vreg_one0;
				MaskReg preg_lane0;
				DataCopy(vreg_m0, (__ubuf__ float *)qplus_kminus_ub);
				Duplicate(vreg_one0, (float)1.0);
				Arange(vreg_idx0, 0.0f);
				Compare<float, CMPMODE::LT>(preg_lane0, vreg_idx0, vreg_one0, preg_all0);
				Select(vreg_m0, vreg_q0l, vreg_m0, preg_lane0);
				DataCopy((__ubuf__ float *)qplus_kminus_ub, vreg_m0, preg_all0);
				LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
			}
		}
		__VEC_SCOPE__{
			MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();

			int16_t i = 0;
			{
				RegTensor<T> vreg_qk34;
				// RegTensor<float> vreg_kk3, vreg_kk4;
				Duplicate((RegTensor<uint16_t> &)vreg_qk34, (uint16_t)0);
				// Duplicate(vreg_kk3, (float)0.0);
				// Duplicate(vreg_kk4, (float)0.0);
            for (uint16_t j = 0; j < 2; j++) {
					RegTensor<float> vreg_tril_mask1, vreg_tril_mask2;
					RegTensor<float> vreg_identity1, vreg_identity2;
					RegTensor<float> vreg_beta1, vreg_beta2;
					RegTensor<float> vreg_qk1, vreg_qk2, vreg_kk1, vreg_kk2;

					DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_beta1, (__ubuf__ float *)beta_ub + i*chunk_half_rows + j*(chunk_half_rows/2) + subid*chunk_size);
					Interleave((RegTensor<float> &)vreg_beta1, (RegTensor<float> &)vreg_beta2, (RegTensor<float> &)vreg_beta1, (RegTensor<float> &)vreg_beta1);

					DataCopy(vreg_kk1, (__ubuf__ float *)kplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len));
					DataCopy(vreg_kk2, (__ubuf__ float *)kplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len);

					DataCopy(vreg_qk1, (__ubuf__ float *)qplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len));
					DataCopy(vreg_qk2, (__ubuf__ float *)qplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len);

					Mul(vreg_kk1, vreg_kk1, vreg_beta1, preg_all);
					Mul(vreg_kk2, vreg_kk2, vreg_beta2, preg_all);

					DataCopy(vreg_tril_mask1, (__ubuf__ float *)strict_tril_mask + j*(8*fractal_len));
					DataCopy(vreg_tril_mask2, (__ubuf__ float *)strict_tril_mask + j*(8*fractal_len) + 4*fractal_len);

					Mul(vreg_kk1, vreg_kk1, vreg_tril_mask1, preg_all);
					Mul(vreg_kk2, vreg_kk2, vreg_tril_mask2, preg_all);

					DataCopy(vreg_identity1, (__ubuf__ float *)identity + j*(8*fractal_len));
					DataCopy(vreg_identity2, (__ubuf__ float *)identity + j*(8*fractal_len) + 4*fractal_len);

					Add(vreg_tril_mask1, vreg_tril_mask1, vreg_identity1, preg_all);
					Add(vreg_tril_mask2, vreg_tril_mask2, vreg_identity2, preg_all);

					// Add(vreg_kk1, vreg_kk1, vreg_identity1, preg_all);
					// Add(vreg_kk2, vreg_kk2, vreg_identity2, preg_all);

					Mul(vreg_qk1, vreg_qk1, vreg_tril_mask1, preg_all);
					Mul(vreg_qk2, vreg_qk2, vreg_tril_mask2, preg_all);

					Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qk1, vreg_qk1, preg_all);
					Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qk2, vreg_qk2, preg_all);

					DataCopy((__ubuf__ float *)l_ub + i*(3*fractal_elems) + j*(8*fractal_len), vreg_kk1, preg_all);
					DataCopy((__ubuf__ float *)l_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len, vreg_kk2, preg_all);
					// DataCopy((__ubuf__ float *)l_ub + i*(3*fractal_elems) + 2*fractal_elems + j*(8*fractal_len), vreg_kk3, preg_all);
					// DataCopy((__ubuf__ float *)l_ub + i*(3*fractal_elems) + 2*fractal_elems + j*(8*fractal_len) + 4*fractal_len, vreg_kk4, preg_all);
					DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i*(3*fractal_elems) + j*(8*fractal_len)), (RegTensor<uint32_t> &)vreg_qk1, preg_all);
					DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len), (RegTensor<uint32_t> &)vreg_qk2, preg_all);
					DataCopy((__ubuf__ T *)masked_qk_ub + 2*fractal_elems + j*(8*fractal_len), vreg_qk34, preg_all);
				}
			}

			i = 1;
        for (uint16_t j = 0; j < 2; j++) {
				RegTensor<float> vreg_tril_mask1, vreg_tril_mask2;
				RegTensor<float> vreg_identity1, vreg_identity2;
				RegTensor<float> vreg_beta1, vreg_beta2;
				RegTensor<float> vreg_qk1, vreg_qk2, vreg_qk3, vreg_qk4, vreg_kk1, vreg_kk2, vreg_kkk1, vreg_kkk2;

				DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_beta1, (__ubuf__ float *)beta_ub + i*chunk_half_rows + j*(chunk_half_rows/2) + subid*chunk_size);
				Interleave((RegTensor<float> &)vreg_beta1, (RegTensor<float> &)vreg_beta2, (RegTensor<float> &)vreg_beta1, (RegTensor<float> &)vreg_beta1);

				DataCopy(vreg_kk1, (__ubuf__ float *)kplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len));
				DataCopy(vreg_kk2, (__ubuf__ float *)kplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len);

				DataCopy(vreg_kkk1, (__ubuf__ float *)kplus_kminus_ub + i*16*16 + j*(8*fractal_len));
				DataCopy(vreg_kkk2, (__ubuf__ float *)kplus_kminus_ub + i*16*16 + j*(8*fractal_len) + 4*fractal_len);

				DataCopy(vreg_qk1, (__ubuf__ float *)qplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len));
				DataCopy(vreg_qk2, (__ubuf__ float *)qplus_kminus_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len);

				DataCopy(vreg_qk3, (__ubuf__ float *)qplus_kminus_ub + i*16*16*1 + j*(8*fractal_len));
				DataCopy(vreg_qk4, (__ubuf__ float *)qplus_kminus_ub + i*16*16*1 + j*(8*fractal_len) + 4*fractal_len);

				//Muls(vreg_kkk1, vreg_kkk1, (float)-1.0, preg_all);
				//Muls(vreg_kkk2, vreg_kkk2, (float)-1.0, preg_all);

				Mul(vreg_kk1, vreg_kk1, vreg_beta1, preg_all);
				Mul(vreg_kk2, vreg_kk2, vreg_beta2, preg_all);
				Mul(vreg_kkk1, vreg_kkk1, vreg_beta1, preg_all);
				Mul(vreg_kkk2, vreg_kkk2, vreg_beta2, preg_all);

				DataCopy(vreg_tril_mask1, (__ubuf__ float *)strict_tril_mask + j*(8*fractal_len));
				DataCopy(vreg_tril_mask2, (__ubuf__ float *)strict_tril_mask + j*(8*fractal_len) + 4*fractal_len);

				Mul(vreg_kk1, vreg_kk1, vreg_tril_mask1, preg_all);
				Mul(vreg_kk2, vreg_kk2, vreg_tril_mask2, preg_all);

				DataCopy(vreg_identity1, (__ubuf__ float *)identity + j*(8*fractal_len));
				DataCopy(vreg_identity2, (__ubuf__ float *)identity + j*(8*fractal_len) + 4*fractal_len);

				Add(vreg_tril_mask1, vreg_tril_mask1, vreg_identity1, preg_all);
				Add(vreg_tril_mask2, vreg_tril_mask2, vreg_identity2, preg_all);

				// Add(vreg_kk1, vreg_kk1, vreg_identity1, preg_all);
				// Add(vreg_kk2, vreg_kk2, vreg_identity2, preg_all);

				Mul(vreg_qk1, vreg_qk1, vreg_tril_mask1, preg_all);
				Mul(vreg_qk2, vreg_qk2, vreg_tril_mask2, preg_all);

				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qk1, vreg_qk1, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qk2, vreg_qk2, preg_all);

				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qk3, vreg_qk3, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qk4, vreg_qk4, preg_all);

				DataCopy((__ubuf__ float *)l_ub + i*(3*fractal_elems) + j*(8*fractal_len), vreg_kk1, preg_all);
				DataCopy((__ubuf__ float *)l_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len, vreg_kk2, preg_all);
				DataCopy((__ubuf__ float *)l_ub + i*16*16 + j*(8*fractal_len), vreg_kkk1, preg_all);
				DataCopy((__ubuf__ float *)l_ub + i*16*16 + j*(8*fractal_len) + 4*fractal_len, vreg_kkk2, preg_all);
				DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i*(3*fractal_elems) + j*(8*fractal_len)), (RegTensor<uint32_t> &)vreg_qk1, preg_all);
				DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i*(3*fractal_elems) + j*(8*fractal_len) + 4*fractal_len), (RegTensor<uint32_t> &)vreg_qk2, preg_all);
				DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i*16*16*1 + j*(8*fractal_len)), (RegTensor<uint32_t> &)vreg_qk3, preg_all);
				DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i*16*16*1 + j*(8*fractal_len) + 4*fractal_len), (RegTensor<uint32_t> &)vreg_qk4, preg_all);
			}
		}

	}

template <typename T, bool IsVarlen, bool HasTail>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::vec_tril(int loop_id, uint32_t masked_qk_ub, uint32_t l_ub, uint32_t kplus_kminus_ub, uint32_t qplus_kminus_ub, uint32_t beta_b_ub) {
		AscendC::LocalTensor<uint8_t> masked_qk_ub_addr = Ub(addrUB[masked_qk_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> l_ub_addr = Ub(addrUB[l_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kplus_kminus_ub_addr = Ub(addrUB[kplus_kminus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> qplus_kminus_ub_addr = Ub(addrUB[qplus_kminus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> beta_ub_addr = Ub(addrUB[beta_b_ub]*ub_addr_unit);

		vec_tril((__ubuf__ void *)masked_qk_ub_addr.GetPhyAddr(), (__ubuf__ void *)l_ub_addr.GetPhyAddr(), (__ubuf__ void *)kplus_kminus_ub_addr.GetPhyAddr(), (__ubuf__ void *)qplus_kminus_ub_addr.GetPhyAddr(), (__ubuf__ void *)beta_ub_addr.GetPhyAddr());
		asc_vf_call<ChunkKda32ScoreNzToNdVf<T>>(
			(__ubuf__ T *)masked_qk_ub_addr.GetPhyAddr(),
			(__ubuf__ T *)masked_qk_ub_addr.GetPhyAddr() + chunk_size * chunk_size);
	}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::stage_prepare_qplus_kplus_kminus_kres_u0(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_MTE3>(m_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(mm_auto_unroll_id_1);
		    syncCV.template WaitIntraBlock<MTE1toMTE3_L1Release>(s1_auto_unroll_id_1);
		}
		AscendC::Mutex::Lock<PIPE_V>(qplus_ub);
		AscendC::Mutex::Lock<PIPE_V>(qplusb_ub);
		AscendC::Mutex::Lock<PIPE_V>(gate_pre_b_ub);
		AscendC::Mutex::Lock<PIPE_V>(gate_sc_ub);
		AscendC::Mutex::Lock<PIPE_V>(kplus_ub);
		AscendC::Mutex::Lock<PIPE_MTE3>(s1_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(kplusb_ub);
		AscendC::Mutex::Lock<PIPE_V>(qhat_ub);
		AscendC::Mutex::Lock<PIPE_V>(kminus_ub);
		AscendC::Mutex::Lock<PIPE_V>(khat_ub);
		AscendC::Mutex::Lock<PIPE_V>(kres_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  this->template vec_prepare_qplus_kplus_kminus_kres<0>(iter - 0, qplus_ub, kplus_ub, kplusb_ub, qplusb_ub, kminus_ub, kres_ub, gate_pre_ub, qhat_ub, khat_ub, gate_sc_ub, gate_pre_b_ub);
	}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::stage_iter_partial1_u0(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.template SetIntraBlock<MTE3toFIX_UBRelease>(kplus_score2_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(khat_ub);
		AscendC::Mutex::Unlock<PIPE_MTE3>(gate_pre_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.template SetIntraBlock<MTE3toFIX_UBRelease>(score_delta_b_ub4);
		AscendC::Mutex::Unlock<PIPE_MTE3>(kres_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(beta_ub);
		AscendC::Mutex::Unlock<PIPE_MTE3>(beta_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(ki_auto_unroll_id_1);
		    syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(beta_auto_unroll_id_1);
		    syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(gamma_auto_unroll_id_1);
		}
		AscendC::Mutex::Unlock<PIPE_V>(gate_sc_ub);
		AscendC::Mutex::Unlock<PIPE_V>(gate_pre_b_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(kr_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_MTE3>(kminus_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub4);
		AscendC::Mutex::Unlock<PIPE_V>(qhat_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.template WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub2);
		    syncCV.template WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub1);
		    syncCV.template WaitIntraBlock<MTE1toV_UBReady>(gamma_ub);
		}
		AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub2);
		AscendC::Mutex::Lock<PIPE_V>(gamma_ub);
		AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub1);
		AscendC::Mutex::Lock<PIPE_V>(ss1_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
			if constexpr (!FastInfer) {
				StorePreviousHToGm((__ubuf__ void *)Ub(addrUB[s1_ub] * ub_addr_unit).GetPhyAddr(), iter - 1, 0);
			}
			vec_iter_partial1(iter - 1, s2_partial_ub, ss1_ub, score_delta_a_ub1, score_delta_a_ub2, gamma_ub);
		}
	}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::stage_iter_partial2_u0(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_V>(m1_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(m_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(l_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.template SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub2);
		    syncCV.template SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub1);
		    syncCV.template SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub4);
		    syncCV.template WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub1);
		    syncCV.template WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub2);
		}
		AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub2);
		AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub1);
		AscendC::Mutex::Lock<PIPE_V>(gamma_ub);
		AscendC::Mutex::Lock<PIPE_V>(ss2_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
			if constexpr (!FastInfer) {
				StorePreviousHToGm((__ubuf__ void *)Ub(addrUB[s1_ub] * ub_addr_unit).GetPhyAddr(), iter - 1, 1);
			}
			vec_iter_partial2(iter - 1, s1_partial_ub, ss2_ub, score_delta_b_ub1, score_delta_b_ub2, gamma_ub);
		}
	}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::stage_iter_partial1_u1(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_MTE3>(beta_ub);
		AscendC::Mutex::Unlock<PIPE_MTE3>(gate_pre_ub);
		AscendC::Mutex::Unlock<PIPE_MTE3>(kminus_ub);
		AscendC::Mutex::Unlock<PIPE_MTE3>(kres_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub4_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(khat_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(gate_pre_b_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(beta_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(gate_sc_ub_auto_unroll_id_1);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  syncCV.template SetIntraBlock<MTE3toFIX_UBRelease>(qplus_kminus_ub_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_V>(qhat_ub_auto_unroll_id_1);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(beta);
		    syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(kminus);
		    syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(gamma);
		    syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(kres);
		}
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.template WaitIntraBlock<MTE1toV_UBReady>(gamma_ub_auto_unroll_id_1);
		    syncCV.template WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub1_auto_unroll_id_1);
		    syncCV.template WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub2_auto_unroll_id_1);
		}
		AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub1_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(gamma_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub2_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(ss1_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
			if constexpr (!FastInfer) {
				StorePreviousHToGm((__ubuf__ void *)Ub(addrUB[s1_ub] * ub_addr_unit).GetPhyAddr(), iter - 1, 2);
			}
			vec_iter_partial1(iter - 1, s2_partial_ub_auto_unroll_id_1, ss1_ub_auto_unroll_id_1, score_delta_a_ub1_auto_unroll_id_1, score_delta_a_ub2_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
		}
	}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::stage_iter_partial2_u1(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_V>(m1_ub);
		AscendC::Mutex::Unlock<PIPE_V>(l_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(score_delta_b_ub2);
		AscendC::Mutex::Unlock<PIPE_V>(m_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.template SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub2_auto_unroll_id_1);
		    syncCV.template SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub1_auto_unroll_id_1);
		    syncCV.template SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub4_auto_unroll_id_1);
		    syncCV.template WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub1_auto_unroll_id_1);
		    syncCV.template WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub2_auto_unroll_id_1);
		}
		AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub2_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(ss2_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub1_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(gamma_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
			if constexpr (!FastInfer) {
				StorePreviousHToGm((__ubuf__ void *)Ub(addrUB[s1_ub] * ub_addr_unit).GetPhyAddr(), iter - 1, 3);
			}
			vec_iter_partial2(iter - 1, s1_partial_ub_auto_unroll_id_1, ss2_ub_auto_unroll_id_1, score_delta_b_ub1_auto_unroll_id_1, score_delta_b_ub2_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
		}
	}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::stage_tril_u0(int iter, int group_count) {
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(s2_auto_unroll_id_1);
		AscendC::Mutex::Unlock<PIPE_MTE3>(ss2_ub_auto_unroll_id_1);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(qd_auto_unroll_id_1);
		    syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(kd_auto_unroll_id_1);
		    syncCV.template SetIntraBlock<FIXtoV_UBReady>(qplus_kminus_ub);
		    syncCV.template SetIntraBlock<FIXtoV_UBReady>(kplus_kminus_ub);
		}
		if (STEADY || (iter < group_count && (group_count > 1 || iter > 0))) {
		    syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(beta);
		    syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(gamma);
		}
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    syncCV.template SetIntraBlock<MTE1toV_UBReady>(beta_b_ub);
		    syncCV.template SetIntraBlock<MTE1toV_UBReady>(gamma_ub);
		    syncCV.template WaitIntraBlock<MTE1toV_UBReady>(beta_b_ub);
		    syncCV.template WaitIntraBlock<FIXtoV_UBReady>(kplus_kminus_ub);
		    syncCV.template WaitIntraBlock<FIXtoV_UBReady>(qplus_kminus_ub);
		}
		AscendC::Mutex::Lock<PIPE_V>(kplus_kminus_ub);
		AscendC::Mutex::Lock<PIPE_V>(masked_qk_ub);
		AscendC::Mutex::Lock<PIPE_V>(qplus_kminus_ub);
		AscendC::Mutex::Lock<PIPE_V>(beta_b_ub);
		AscendC::Mutex::Lock<PIPE_V>(l_ub);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))  vec_tril(iter - 0, masked_qk_ub, l_ub, kplus_kminus_ub, qplus_kminus_ub, beta_b_ub);
	}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::stage_tril_u1(int iter, int group_count) {
		AscendC::Mutex::Unlock<PIPE_MTE3>(ss2_ub);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(s2);
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(qplus);
		    syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(kplus);
		    syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(kplusb);
		}
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.template SetIntraBlock<FIXtoV_UBReady>(qplus_kminus_ub_auto_unroll_id_1);
		    syncCV.template SetIntraBlock<FIXtoV_UBReady>(kplus_kminus_ub_auto_unroll_id_1);
		    syncCV.template SetIntraBlock<MTE1toV_UBReady>(gamma_ub_auto_unroll_id_1);
		    syncCV.template SetIntraBlock<MTE1toV_UBReady>(beta_b_ub_auto_unroll_id_1);
		}
		if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
		    syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(gamma_auto_unroll_id_1);
		    syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(beta_auto_unroll_id_1);
		}
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
		    syncCV.template WaitIntraBlock<FIXtoV_UBReady>(kplus_kminus_ub_auto_unroll_id_1);
		    syncCV.template WaitIntraBlock<FIXtoV_UBReady>(qplus_kminus_ub_auto_unroll_id_1);
		    syncCV.template WaitIntraBlock<MTE1toV_UBReady>(beta_b_ub_auto_unroll_id_1);
		}
		AscendC::Mutex::Lock<PIPE_V>(l_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(beta_b_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(qplus_kminus_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(masked_qk_ub_auto_unroll_id_1);
		AscendC::Mutex::Lock<PIPE_V>(kplus_kminus_ub_auto_unroll_id_1);
		if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))  vec_tril(iter - 1, masked_qk_ub_auto_unroll_id_1, l_ub_auto_unroll_id_1, kplus_kminus_ub_auto_unroll_id_1, qplus_kminus_ub_auto_unroll_id_1, beta_b_ub_auto_unroll_id_1);
	}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::RunPipelineStages(int iter, int groupCount) {
		this->template stage_prepare_g1_u0<STEADY>(iter, groupCount);
		this->template stage_v_corr1_u0<STEADY>(iter, groupCount);
		this->template stage_qplus_kplus_u1<STEADY>(iter, groupCount);
		this->template stage_kminus_kres_u1<STEADY>(iter, groupCount);
		this->template stage_iter_partial1_u0<STEADY>(iter, groupCount);
		this->template stage_iter_final1_u0<STEADY>(iter, groupCount);
		this->template stage_s1_u0<STEADY>(iter, groupCount);
		this->template stage_tril_u1<STEADY>(iter, groupCount);
		this->template stage_v_corr2_u0<STEADY>(iter, groupCount);
		this->template stage_masked_qk_u1<STEADY>(iter, groupCount);
		this->template stage_v_corr1_u0_x1<STEADY>(iter, groupCount);
		this->template stage_out1_u0<STEADY>(iter, groupCount);
		this->template stage_tril_inv_u1<STEADY>(iter, groupCount);
		this->template stage_iter_partial2_u0<STEADY>(iter, groupCount);
		this->template stage_iter_final2_u1<STEADY>(iter, groupCount);
		this->template stage_mm_u1<STEADY>(iter, groupCount);
		this->template stage_prepare_qplus_kplus_kminus_kres_u0<STEADY>(iter, groupCount);
		this->template stage_s1_u1<STEADY>(iter, groupCount);
		this->template stage_out1_u0_x1<STEADY>(iter, groupCount);
		this->template stage_v_corr1_u1<STEADY>(iter, groupCount);
		this->template stage_qplus_kplus_u0<STEADY>(iter, groupCount);
		this->template stage_kminus_kres_u0<STEADY>(iter, groupCount);
		this->template stage_iter_partial1_u1<STEADY>(iter, groupCount);
		this->template stage_iter_final1_u1<STEADY>(iter, groupCount);
		this->template stage_s1_u1_x1<STEADY>(iter, groupCount);
		this->template stage_tril_u0<STEADY>(iter, groupCount);
		this->template stage_masked_qk_u0<STEADY>(iter, groupCount);
		this->template stage_v_corr1_u1_x1<STEADY>(iter, groupCount);
		this->template stage_out1_u1<STEADY>(iter, groupCount);
		this->template stage_tril_inv_u0<STEADY>(iter, groupCount);
		this->template stage_iter_partial2_u1<STEADY>(iter, groupCount);
		this->template stage_iter_final2_u1_x1<STEADY>(iter, groupCount);
		this->template stage_mm_u0<STEADY>(iter, groupCount);
		this->template stage_s1_u0_x1<STEADY>(iter, groupCount);
		this->template stage_out1_u1_x1<STEADY>(iter, groupCount);
		this->template stage_v_corr1_u0_x2<STEADY>(iter, groupCount);
		this->template stage_finish_pipeline<STEADY>(iter, groupCount);
	}

template <typename T, bool IsVarlen, bool HasTail>
	__aicore__ inline void KernelRecompute<T, IsVarlen, HasTail>::Process(int dense_group_count) {

		const int pipelineStages = 2;

		// 任务循环:task_count=0 表示单任务
		// fh = batch*HV + value_head。AIC 侧 Process 走同一任务序列(配平前提)。
		const uint32_t task_begin = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
		const uint32_t task_end = task_count ? (uint32_t)task_count : (task_begin + 1);
		const uint32_t task_step = task_count ? (uint32_t)block_num : 1;
		for (uint32_t task = task_begin; task < task_end; task += task_step) {
			this->template BindTask<IsVarlen>(task);
			// IsVarlen 空序列:不进流水,仅在请求时写 final=initial(或 0);
			// AIC 侧以同一 cu_seqlens 解析跳过同一任务,跨核旗语不挂账。
			if constexpr (IsVarlen) {
				if (task_empty) {
					WriteEmptyFinalState();
					continue;
				}
			}
			// 每任务组数:IsVarlen 逐任务解析(BindTask 写入),dense 恒为入口值
			const int current_group_count = IsVarlen ? (int)this->group_count : dense_group_count;

			syncCV.Init();

			AscendC::Mutex::Lock<PIPE_V>(s1_ub);
			if (has_istate) {
				LoadInitState((__ubuf__ void *)Ub(addrUB[s1_ub]*ub_addr_unit).GetPhyAddr());
			} else {
				InitState((__ubuf__ void *)Ub(addrUB[s1_ub]*ub_addr_unit).GetPhyAddr());
			}
			AscendC::Mutex::Unlock<PIPE_V>(s1_ub);

			this->template RunPipelineStages<false>(0, current_group_count);

        for (int iter = pipelineStages - 1; iter < current_group_count; iter++) {
				this->template RunPipelineStages<true>(iter, current_group_count);
			}
			this->template RunPipelineStages<false>(current_group_count, current_group_count);

			syncCV.Finalize();

			// final_state:末组状态已全部落回 slot 23(epilogue 的 vec_iter_final 收尾),
			// V 管同序读 s_ub,无需额外同步;MTE3 写出由 V_MTE3(0) 自保。
			if (out_fstate) {
				StoreFinalState((__ubuf__ void *)Ub(addrUB[s1_ub]*ub_addr_unit).GetPhyAddr());
			}
		}  // task 循环

	}
