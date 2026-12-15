#pragma once
#if defined(__DAV_C310_VEC__)
#include "c_api/reg_compute/load/loadalign.h"
#include "c_api/reg_compute/store/storealign.h"
#include "c_api/reg_compute/compute/reg_mask.h"
#endif
#if defined(__DAV_C310_VEC__)

template <typename T>
__simd_vf__ inline void ChunkKda32HNzToNdVf(__ubuf__ T *src, __ubuf__ T *dst)
{
    AscendC::Reg::MaskReg storeMask = AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    constexpr uint16_t channelFragments = value_dim / fractal_len;
    constexpr uint16_t rowBlock = 8;
    #pragma unroll
    for (uint16_t fv = 0; fv < channelFragments; ++fv) {
        #pragma unroll
        for (uint16_t rowStart = 0; rowStart < state_k_half; rowStart += rowBlock) {
            AscendC::Reg::RegTensor<T> rows;
            AscendC::Reg::LoadAlign(rows,
                src + fv * state_k_half * fractal_len + rowStart * fractal_len);
            AscendC::Reg::StoreAlign<T, AscendC::Reg::DataCopyMode::DATA_BLOCK_COPY>(
                dst + rowStart * value_dim + fv * fractal_len,
                rows, value_dim * sizeof(T) / block_bytes, storeMask);
        }
    }
}

#endif

template <typename T, bool IsVarlen = false, bool HasTail = false>
class KernelExport : public KernelRecompute<T, IsVarlen, HasTail>
{
public:
    using KernelRecompute<T, IsVarlen, HasTail>::FastInfer;
    using KernelRecompute<T, IsVarlen, HasTail>::syncCV;
#if defined(__DAV_C310_CUBE__)
    using KernelRecompute<T, IsVarlen, HasTail>::seq_len;
    using KernelRecompute<T, IsVarlen, HasTail>::total_tokens;
    using KernelRecompute<T, IsVarlen, HasTail>::has_tail_;
    using KernelRecompute<T, IsVarlen, HasTail>::task_head;
    using KernelRecompute<T, IsVarlen, HasTail>::task_tokens;
    using KernelRecompute<T, IsVarlen, HasTail>::v_new_gm;
    using KernelRecompute<T, IsVarlen, HasTail>::task_count;
    using KernelRecompute<T, IsVarlen, HasTail>::block_num;
    using KernelRecompute<T, IsVarlen, HasTail>::hv_real;
    using KernelRecompute<T, IsVarlen, HasTail>::cu_base;
#elif defined(__DAV_C310_VEC__)
    using KernelRecompute<T, IsVarlen, HasTail>::subid;
    using KernelRecompute<T, IsVarlen, HasTail>::has_tail_;
    using KernelRecompute<T, IsVarlen, HasTail>::seq_len;
    using KernelRecompute<T, IsVarlen, HasTail>::task_count;
    using KernelRecompute<T, IsVarlen, HasTail>::block_num;
    using KernelRecompute<T, IsVarlen, HasTail>::task_empty;
    using KernelRecompute<T, IsVarlen, HasTail>::group_count;
    using KernelRecompute<T, IsVarlen, HasTail>::has_istate;
    using KernelRecompute<T, IsVarlen, HasTail>::out_fstate;
    using KernelRecompute<T, IsVarlen, HasTail>::out_cnt;
    using KernelRecompute<T, IsVarlen, HasTail>::out_token_major;
    using KernelRecompute<T, IsVarlen, HasTail>::hv_real;
    using KernelRecompute<T, IsVarlen, HasTail>::o_gm;
    using KernelRecompute<T, IsVarlen, HasTail>::gate_flags;
    using KernelRecompute<T, IsVarlen, HasTail>::scale16;
    using KernelRecompute<T, IsVarlen, HasTail>::q_ub;
    using KernelRecompute<T, IsVarlen, HasTail>::g_ub;
    using KernelRecompute<T, IsVarlen, HasTail>::akk_gm;
    using KernelRecompute<T, IsVarlen, HasTail>::aqk_gm;
    using KernelRecompute<T, IsVarlen, HasTail>::k_ub;
    using KernelRecompute<T, IsVarlen, HasTail>::dt_ub;
    using KernelRecompute<T, IsVarlen, HasTail>::tmp_ub;
    using KernelRecompute<T, IsVarlen, HasTail>::qg_gm;
    using KernelRecompute<T, IsVarlen, HasTail>::kg_gm;
    using KernelRecompute<T, IsVarlen, HasTail>::gk_gm;
    using KernelRecompute<T, IsVarlen, HasTail>::h_gm;
    using KernelRecompute<T, IsVarlen, HasTail>::task_chunk_base;
    using KernelRecompute<T, IsVarlen, HasTail>::task_head;
    using KernelRecompute<T, IsVarlen, HasTail>::StoreScoreNdToGm;
    using KernelRecompute<T, IsVarlen, HasTail>::LoadInitState;
    using KernelRecompute<T, IsVarlen, HasTail>::InitState;
    using KernelRecompute<T, IsVarlen, HasTail>::StoreFinalState;
    using KernelRecompute<T, IsVarlen, HasTail>::WriteEmptyFinalState;
    using KernelRecompute<T, IsVarlen, HasTail>::vec_tril;
    using KernelRecompute<T, IsVarlen, HasTail>::vec_tril_inv1;
    using KernelRecompute<T, IsVarlen, HasTail>::vec_tril_inv2;
#endif

	const uint32_t addrUB[31] = {0, 32, 32, 64, 96, 128, 144, 144, 144, 146, 146, 147, 148, 148, 148, 180, 196, 228, 244, 261, 277, 277, 278, 295, 295, 299, 315, 319, 335, 352};
	const uint32_t qn1_ub = 16;
	const uint32_t qn_ub = 16;
	const uint32_t kn1_ub = 2;
	const uint32_t kn_ub = 2;
	const uint32_t qg_nd_ub = 17;
	const uint32_t kg_nd_ub = 15;
	const uint32_t gk_nd_ub = 0;
	const uint32_t beta1_ub = 26;
	const uint32_t beta_ub = 26;
	const uint32_t beta2_ub = 11;
	const uint32_t gg1_ub = 3;
	const uint32_t gamma1_pre_ub = 21;
	const uint32_t gamma2_pre_ub = 21;
	const uint32_t gg_ub = 3;
	const uint32_t gamma_pre_ub = 21;
	const uint32_t qd_ub = 28;
	const uint32_t qd2_ub = 29;
	const uint32_t kd_ub = 14;
	const uint32_t kd2_ub = 5;
	const uint32_t ki_ub = 22;
	const uint32_t kr_ub = 18;
	const uint32_t gamma_ub = 8;
	const uint32_t kdki_ub = 25;
	const uint32_t qdki_ub = 3;
	const uint32_t l_ub = 17;
	const uint32_t mqk_nz_ub = 26;
	const uint32_t mqk_nd_ub = 24;
	const uint32_t m_nz_ub = 2;
	const uint32_t m_nd_ub = 24;
	const uint32_t m1_ub = 5;
	const uint32_t s1_partial_ub = 4;
	const uint32_t s1_ub = 4;
	const uint32_t ss1_ub = 4;
	const uint32_t kds1_ub = 16;
	const uint32_t v_kds1_ub = 27;
	const uint32_t out1_ub = 14;
	const uint32_t s1_delta_ub1 = 17;
	const uint32_t s1_delta_ub2 = 27;
	const uint32_t s1_delta_ub3 = 19;
	const uint32_t s1_delta_ub4 = 25;
	const uint32_t s2_partial_ub = 4;
	const uint32_t s2_ub = 4;
	const uint32_t ss2_ub = 4;
	const uint32_t h1_nd_ub = 16;
	const uint32_t h2_nd_ub = 0;
	const uint32_t kds2_ub = 0;
	const uint32_t v_kds2_ub = 14;
	const uint32_t out2_ub = 5;
	const uint32_t s2_delta_ub1 = 19;
	const uint32_t s2_delta_ub2 = 29;
	const uint32_t s2_delta_ub3 = 27;
	const uint32_t s2_delta_ub4 = 25;

	const uint32_t addrL1[31] = {0, 32, 40, 72, 88, 104, 136, 152, 168, 184, 200, 216, 232, 248, 264, 280, 296, 312, 328, 344, 360, 376, 392, 408, 424, 440, 448, 464, 480, 496};
	const uint32_t beta = 15;
	const uint32_t qd = 14;
	const uint32_t qd2 = 13;
	const uint32_t kd = 12;
	const uint32_t kd2 = 11;
	const uint32_t ki = 10;
	const uint32_t kr = 9;
	const uint32_t gamma = 8;
	const uint32_t mqk = 7;
	const uint32_t mm = 6;
	const uint32_t s1 = 5;
	const uint32_t v_kds1 = 4;
	const uint32_t y1 = 3;
	const uint32_t s2 = 2;
	const uint32_t v_kds2 = 1;
	const uint32_t y2 = 0;

	const uint32_t addrL0A[9] = {0, 0, 24, 24, 48, 52, 52, 52};
	const uint32_t kdki_a = 1;
	const uint32_t qdki_a = 3;
	const uint32_t kds_qds1_a = 1;
	const uint32_t y1_a = 4;
	const uint32_t iter_out1_a = 3;
	const uint32_t kds_qds2_a = 1;
	const uint32_t y2_a = 4;
	const uint32_t iter_out2_a = 3;

	const uint32_t addrL0B[9] = {0, 0, 32, 32, 48, 56, 56, 56};
	const uint32_t kdki_b = 1;
	const uint32_t qdki_b = 3;
	const uint32_t kds_qds1_b = 1;
	const uint32_t y1_b = 4;
	const uint32_t iter_out1_b = 3;
	const uint32_t kds_qds2_b = 1;
	const uint32_t y2_b = 4;
	const uint32_t iter_out2_b = 3;

	const uint32_t addrL0C[9] = {0, 16, 32, 48, 64, 80, 96, 112};
	const uint32_t kdki_c = 3;
	const uint32_t qdki_c = 3;
	const uint32_t kds1_c = 2;
	const uint32_t qds1_c = 0;
	const uint32_t y1_c = 1;
	const uint32_t out1_c = 0;
	const uint32_t s1_delta_c1 = 4;
	const uint32_t s1_delta_c2 = 7;
	const uint32_t s1_delta_c3 = 6;
	const uint32_t s1_delta_c4 = 5;
	const uint32_t kds2_c = 3;
	const uint32_t qds2_c = 0;
	const uint32_t y2_c = 7;
	const uint32_t out2_c = 0;
	const uint32_t s2_delta_c1 = 5;
	const uint32_t s2_delta_c2 = 1;
	const uint32_t s2_delta_c3 = 7;
	const uint32_t s2_delta_c4 = 3;

	// Define operator functions

#if defined(__DAV_C310_VEC__)

    template <bool isAuto>
    __aicore__ inline int64_t ExportRowBase(int loop_id)
    {
        return (2 * chunk_size) * (int64_t)loop_id
            + (2 * chunk_size) * (int64_t)isAuto + chunk_size * (int64_t)subid;
    }

    __aicore__ inline int64_t ExportValidRows(int64_t rowBase)
    {
        int64_t validRows = chunk_size;
        if constexpr (HasTail) {
            if (has_tail_) {
                validRows = (int64_t)seq_len - rowBase;
                validRows = validRows < 0 ? 0 : (validRows > chunk_size ? chunk_size : validRows);
            }
        }
        return validRows;
    }

    template <bool isAuto>
    __aicore__ inline void ExportScoreNdToGm(
        AscendC::GlobalTensor<T> &dst, AscendC::LocalTensor<uint8_t> &src, int loopId)
    {
        const int64_t rowBase = ExportRowBase<isAuto>(loopId);
        const int64_t validRows = ExportValidRows(rowBase);
        if (validRows <= 0) return;
        AscendC::LocalTensor<T> srcT = src.template ReinterpretCast<T>();
        AscendC::DataCopy(dst[(uint64_t)rowBase * chunk_size], srcT, (uint32_t)validRows * chunk_size);
    }

    template <bool isAuto>
    __aicore__ inline void ExportVector(int loop_id, uint32_t slot,
        AscendC::GlobalTensor<T> &dst, uint32_t width)
    {
        const int64_t rowBase = ExportRowBase<isAuto>(loop_id);
        const int64_t validRows = ExportValidRows(rowBase);
        if (validRows <= 0) return;
        AscendC::LocalTensor<T> src(AscendC::TPosition::VECCALC,
            addrUB[slot] * ub_addr_unit, validRows * width);
        AscendC::DataCopy(dst[rowBase * width], src, (uint32_t)validRows * width);
    }

    template <bool isAuto>
    __aicore__ inline void ExportGate(int loop_id, uint32_t slot)
    {
        const int64_t rowBase = ExportRowBase<isAuto>(loop_id);
        const int64_t validRows = ExportValidRows(rowBase);
        if (validRows <= 0) return;
        AscendC::LocalTensor<float> src(AscendC::TPosition::VECCALC,
            addrUB[slot] * ub_addr_unit, validRows * key_dim);
        AscendC::DataCopy(gk_gm[rowBase * key_dim], src, (uint32_t)validRows * key_dim);
    }

    template <int chunkInGroup>
    __aicore__ inline void ExportH(int loop_id, uint32_t slot)
    {
        const int64_t chunkRowBase = (2 * chunk_size) * (int64_t)loop_id + chunk_size * (int64_t)chunkInGroup;
        if (chunkRowBase >= (int64_t)seq_len) return;
        const int64_t chunkGlobal = task_chunk_base + chunkRowBase / chunk_size;
        const uint64_t offset = (chunkGlobal * hv_real + task_head) * key_dim * value_dim
            + (uint64_t)subid * state_k_half * value_dim;
        AscendC::LocalTensor<T> src(AscendC::TPosition::VECCALC,
            addrUB[slot] * ub_addr_unit, state_k_half * value_dim);
        AscendC::DataCopy(h_gm[offset], src, (uint32_t)state_k_half * value_dim);
    }


    template <uint32_t id>
    __aicore__ inline void VecPrepareExport(__ubuf__ void *qplus_ub, __ubuf__ void *qplusb_ub, __ubuf__ void *kplus_ub, __ubuf__ void *kplusb_ub,
		__ubuf__ void *kminus_ub, __ubuf__ void *kres_ub, __ubuf__ void *gate_sc_ub, __ubuf__ void *gamma_ub, __ubuf__ T *qg_nd, __ubuf__ T *kg_nd, __ubuf__ float *gk_nd, int loopId) {
		uint32_t scale_bits = (uint32_t)scale16 << bits_per_16b_elem;
		float scale = *((float *)&scale_bits);
		

		if (seq_len == 1 && subid == 0) {
			ChunkKda32BackupRawQKVf<T>(
				(__ubuf__ T *)dt_ub, (__ubuf__ T *)q_ub[id], (__ubuf__ T *)k_ub[id]);
		}

		__ubuf__ float *gk_stage = gk_nd;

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
					DataCopy(kg_nd + i*key_dim, vreg_pack, preg_all);
				}
				Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_kres2_f32_high, vreg_kres2_f32_high, preg_all);
				Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_kres2_f32_low, vreg_kres2_f32_low, preg_all);
				Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_kres2_f32_low, (RegTensor<uint16_t> &)vreg_kres2_f32_high, preg_all);
				DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kres_ub + i*block_elems_16b + chunk_half_rows*block_elems_16b, vreg_pack, 33, preg_all);
				if constexpr (!FastInfer) {
					DataCopy(kg_nd + (i + chunk_half_rows)*key_dim, vreg_pack, preg_all);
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
					DataCopy(qg_nd + i*key_dim, vreg_pack, preg_all);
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
					DataCopy(qg_nd + (i + chunk_half_rows)*key_dim, vreg_pack, preg_all);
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
		
		AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(id);

	    }

#endif
#if defined(__DAV_C310_CUBE__)

    __aicore__ inline void matmul_kdki(int loop_id, uint32_t kdki_c, uint32_t kdki_a, uint32_t kdki_b) {
        const uint32_t kplus_kminus_c_slot = kdki_c;
        const uint32_t kplus_kminus_a_slot = kdki_a;
        const uint32_t kplus_kminus_b_slot = kdki_b;
        {

		AscendC::LocalTensor<T> kd_l0a_1 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> kd_l0a_2 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> kd2_l0a_1 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit + 2*chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> kd2_l0a_2 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit + 2*chunk_size*key_dim*sizeof(T) + chunk_half_rows*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki1_l0b_1 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> ki2_l0b_1 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit + chunk_half_rows*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki1_l0b_2 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki2_l0b_2 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit + chunk_half_rows*key_dim*sizeof(T) + chunk_size*key_dim*sizeof(T));

		AscendC::LocalTensor<float> kdki1_l0c_1 = L0c<float>(addrL0C[kplus_kminus_c_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> kdki1_l0c_2 = L0c<float>(addrL0C[kplus_kminus_c_slot]*l0_addr_unit + chunk_size*fractal_len*sizeof(float));
		AscendC::LocalTensor<float> kdki2_l0c_1 = L0c<float>(addrL0C[kplus_kminus_c_slot]*l0_addr_unit + state_k_half*fractal_len*sizeof(float) + fractal_elems*sizeof(float)*1);
		AscendC::LocalTensor<float> kdki2_l0c_2 = L0c<float>(addrL0C[kplus_kminus_c_slot]*l0_addr_unit + state_k_half*fractal_len*sizeof(float) + fractal_elems*sizeof(float)*3);

		this->template mmad<chunk_size,key_dim,chunk_half_rows>(kdki1_l0c_1, kd_l0a_1, ki1_l0b_1);
		this->template mmad<chunk_size,key_dim,chunk_half_rows>(kdki1_l0c_2, kd_l0a_2, ki1_l0b_2);
		this->template mmad<chunk_half_rows,key_dim,chunk_half_rows>(kdki2_l0c_1, kd2_l0a_1, ki2_l0b_1);
		this->template mmad<chunk_half_rows,key_dim,chunk_half_rows>(kdki2_l0c_2, kd2_l0a_2, ki2_l0b_2);

	
        }
    }

    __aicore__ inline void matmul_qdki(int loop_id, uint32_t qdki_c, uint32_t qdki_a, uint32_t qdki_b) {
        const uint32_t kplus_kminus_c_slot = qdki_c;
        const uint32_t kplus_kminus_a_slot = qdki_a;
        const uint32_t kplus_kminus_b_slot = qdki_b;
        {

		AscendC::LocalTensor<T> kd_l0a_1 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> kd_l0a_2 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> kd2_l0a_1 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit + 2*chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> kd2_l0a_2 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit + 2*chunk_size*key_dim*sizeof(T) + chunk_half_rows*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki1_l0b_1 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> ki2_l0b_1 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit + chunk_half_rows*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki1_l0b_2 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki2_l0b_2 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit + chunk_half_rows*key_dim*sizeof(T) + chunk_size*key_dim*sizeof(T));

		AscendC::LocalTensor<float> kdki1_l0c_1 = L0c<float>(addrL0C[kplus_kminus_c_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> kdki1_l0c_2 = L0c<float>(addrL0C[kplus_kminus_c_slot]*l0_addr_unit + chunk_size*fractal_len*sizeof(float));
		AscendC::LocalTensor<float> kdki2_l0c_1 = L0c<float>(addrL0C[kplus_kminus_c_slot]*l0_addr_unit + state_k_half*fractal_len*sizeof(float) + fractal_elems*sizeof(float)*1);
		AscendC::LocalTensor<float> kdki2_l0c_2 = L0c<float>(addrL0C[kplus_kminus_c_slot]*l0_addr_unit + state_k_half*fractal_len*sizeof(float) + fractal_elems*sizeof(float)*3);

		this->template mmad<chunk_size,key_dim,chunk_half_rows>(kdki1_l0c_1, kd_l0a_1, ki1_l0b_1);
		this->template mmad<chunk_size,key_dim,chunk_half_rows>(kdki1_l0c_2, kd_l0a_2, ki1_l0b_2);
		this->template mmad<chunk_half_rows,key_dim,chunk_half_rows>(kdki2_l0c_1, kd2_l0a_1, ki2_l0b_1);
		this->template mmad<chunk_half_rows,key_dim,chunk_half_rows>(kdki2_l0c_2, kd2_l0a_2, ki2_l0b_2);

	
        }
    }

    __aicore__ inline void matmul_kds_qds1(int loop_id, uint32_t kds1_c, uint32_t qds1_c, uint32_t kds_qds1_a, uint32_t kds_qds1_b) {
        const uint32_t kds1_c_slot = kds1_c;
        const uint32_t qds1_c_slot = qds1_c;
        const uint32_t kplus_qplus_score_a_a_slot = kds_qds1_a;
        const uint32_t kplus_qplus_score_a_b_slot = kds_qds1_b;
        {

		AscendC::LocalTensor<T> kd_l0a = L0a<T>(addrL0A[kplus_qplus_score_a_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> qd_l0a = L0a<T>(addrL0A[kplus_qplus_score_a_a_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> s_l0b = L0b<T>(addrL0B[kplus_qplus_score_a_b_slot]*l0_addr_unit);

		AscendC::LocalTensor<float> kds_l0c = L0c<float>(addrL0C[kds1_c_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> qds_l0c = L0c<float>(addrL0C[qds1_c_slot]*l0_addr_unit);

		this->template mmad<chunk_size,key_dim,value_dim>(kds_l0c, kd_l0a, s_l0b);
		this->template mmad<chunk_size,key_dim,value_dim>(qds_l0c, qd_l0a, s_l0b);

	
        }
    }

    __aicore__ inline void matmul_y1(int loop_id, uint32_t y1_c, uint32_t y1_a, uint32_t y1_b) {
        const uint32_t y1_c_slot = y1_c;
        const uint32_t y1_a_slot = y1_a;
        const uint32_t y1_b_slot = y1_b;
        {

		AscendC::LocalTensor<T> m_l0a = L0a<T>(addrL0A[y1_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> v_kds_l0b = L0b<T>(addrL0B[y1_b_slot]*l0_addr_unit);

		AscendC::LocalTensor<float> y_l0c = L0c<float>(addrL0C[y1_c_slot]*l0_addr_unit);

		this->template mmad<chunk_size,chunk_size,value_dim>(y_l0c, m_l0a, v_kds_l0b);

	
        }
    }

    __aicore__ inline void matmul_iter_out1(int loop_id, uint32_t out1_c, uint32_t s1_delta_c1, uint32_t s1_delta_c2, uint32_t s1_delta_c3, uint32_t s1_delta_c4, uint32_t iter_out1_a, uint32_t iter_out1_b, uint32_t qds1_c) {
        const uint32_t out1_c_slot = out1_c;
        const uint32_t score_delta_a_c1_slot = s1_delta_c1;
        const uint32_t score_delta_a_c2_slot = s1_delta_c2;
        const uint32_t score_delta_a_c3_slot = s1_delta_c3;
        const uint32_t score_delta_a_c4_slot = s1_delta_c4;
        const uint32_t iter_out_a_a_slot = iter_out1_a;
        const uint32_t iter_out_a_b_slot = iter_out1_b;
        const uint32_t qds1_c_slot = qds1_c;
        {

		AscendC::LocalTensor<T> kr_l0a = L0a<T>(addrL0A[iter_out_a_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> mqk_l0a = L0a<T>(addrL0A[iter_out_a_a_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> y_l0b_1 = L0b<T>(addrL0B[iter_out_a_b_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> y_l0b_2 = L0b<T>(addrL0B[iter_out_a_b_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(T));
		AscendC::LocalTensor<T> y_l0b_3 = L0b<T>(addrL0B[iter_out_a_b_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(T)*2);
		AscendC::LocalTensor<T> y_l0b_4 = L0b<T>(addrL0B[iter_out_a_b_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(T)*3);

		AscendC::LocalTensor<float> s_delta_l0c_1 = L0c<float>(addrL0C[score_delta_a_c1_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> s_delta_l0c_2 = L0c<float>(addrL0C[score_delta_a_c2_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> s_delta_l0c_3 = L0c<float>(addrL0C[score_delta_a_c3_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> s_delta_l0c_4 = L0c<float>(addrL0C[score_delta_a_c4_slot]*l0_addr_unit);

		AscendC::LocalTensor<float> out_l0c_1 = L0c<float>(addrL0C[out1_c_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> out_l0c_2 = L0c<float>(addrL0C[out1_c_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(float));
		AscendC::LocalTensor<float> out_l0c_3 = L0c<float>(addrL0C[out1_c_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(float)*2);
		AscendC::LocalTensor<float> out_l0c_4 = L0c<float>(addrL0C[out1_c_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(float)*3);

		this->template mmad_acc<chunk_size,chunk_size,value_tile>(out_l0c_1, mqk_l0a, y_l0b_1);
		this->template mmad_acc<chunk_size,chunk_size,value_tile>(out_l0c_2, mqk_l0a, y_l0b_2);
		this->template mmad_acc<chunk_size,chunk_size,value_tile>(out_l0c_3, mqk_l0a, y_l0b_3);
		this->template mmad_acc<chunk_size,chunk_size,value_tile>(out_l0c_4, mqk_l0a, y_l0b_4);

		this->template mmad<key_dim,chunk_size,value_tile>(s_delta_l0c_1, kr_l0a, y_l0b_1);
		this->template mmad<key_dim,chunk_size,value_tile>(s_delta_l0c_2, kr_l0a, y_l0b_2);
		this->template mmad<key_dim,chunk_size,value_tile>(s_delta_l0c_3, kr_l0a, y_l0b_3);
		this->template mmad<key_dim,chunk_size,value_tile>(s_delta_l0c_4, kr_l0a, y_l0b_4);
	
        }
    }

    __aicore__ inline void matmul_kds_qds2(int loop_id, uint32_t kds2_c, uint32_t qds2_c, uint32_t kds_qds2_a, uint32_t kds_qds2_b) {
        const uint32_t kds1_c_slot = kds2_c;
        const uint32_t qds1_c_slot = qds2_c;
        const uint32_t kplus_qplus_score_a_a_slot = kds_qds2_a;
        const uint32_t kplus_qplus_score_a_b_slot = kds_qds2_b;
        {

		AscendC::LocalTensor<T> kd_l0a = L0a<T>(addrL0A[kplus_qplus_score_a_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> qd_l0a = L0a<T>(addrL0A[kplus_qplus_score_a_a_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> s_l0b = L0b<T>(addrL0B[kplus_qplus_score_a_b_slot]*l0_addr_unit);

		AscendC::LocalTensor<float> kds_l0c = L0c<float>(addrL0C[kds1_c_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> qds_l0c = L0c<float>(addrL0C[qds1_c_slot]*l0_addr_unit);

		this->template mmad<chunk_size,key_dim,value_dim>(kds_l0c, kd_l0a, s_l0b);
		this->template mmad<chunk_size,key_dim,value_dim>(qds_l0c, qd_l0a, s_l0b);

	
        }
    }

    __aicore__ inline void matmul_y2(int loop_id, uint32_t y2_c, uint32_t y2_a, uint32_t y2_b) {
        const uint32_t y1_c_slot = y2_c;
        const uint32_t y1_a_slot = y2_a;
        const uint32_t y1_b_slot = y2_b;
        {

		AscendC::LocalTensor<T> m_l0a = L0a<T>(addrL0A[y1_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> v_kds_l0b = L0b<T>(addrL0B[y1_b_slot]*l0_addr_unit);

		AscendC::LocalTensor<float> y_l0c = L0c<float>(addrL0C[y1_c_slot]*l0_addr_unit);

		this->template mmad<chunk_size,chunk_size,value_dim>(y_l0c, m_l0a, v_kds_l0b);

	
        }
    }

    __aicore__ inline void matmul_iter_out2(int loop_id, uint32_t out2_c, uint32_t s2_delta_c1, uint32_t s2_delta_c2, uint32_t s2_delta_c3, uint32_t s2_delta_c4, uint32_t iter_out2_a, uint32_t iter_out2_b, uint32_t qds2_c) {
        const uint32_t out1_c_slot = out2_c;
        const uint32_t score_delta_a_c1_slot = s2_delta_c1;
        const uint32_t score_delta_a_c2_slot = s2_delta_c2;
        const uint32_t score_delta_a_c3_slot = s2_delta_c3;
        const uint32_t score_delta_a_c4_slot = s2_delta_c4;
        const uint32_t iter_out_a_a_slot = iter_out2_a;
        const uint32_t iter_out_a_b_slot = iter_out2_b;
        const uint32_t qds1_c_slot = qds2_c;
        {

		AscendC::LocalTensor<T> kr_l0a = L0a<T>(addrL0A[iter_out_a_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> mqk_l0a = L0a<T>(addrL0A[iter_out_a_a_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> y_l0b_1 = L0b<T>(addrL0B[iter_out_a_b_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> y_l0b_2 = L0b<T>(addrL0B[iter_out_a_b_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(T));
		AscendC::LocalTensor<T> y_l0b_3 = L0b<T>(addrL0B[iter_out_a_b_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(T)*2);
		AscendC::LocalTensor<T> y_l0b_4 = L0b<T>(addrL0B[iter_out_a_b_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(T)*3);

		AscendC::LocalTensor<float> s_delta_l0c_1 = L0c<float>(addrL0C[score_delta_a_c1_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> s_delta_l0c_2 = L0c<float>(addrL0C[score_delta_a_c2_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> s_delta_l0c_3 = L0c<float>(addrL0C[score_delta_a_c3_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> s_delta_l0c_4 = L0c<float>(addrL0C[score_delta_a_c4_slot]*l0_addr_unit);

		AscendC::LocalTensor<float> out_l0c_1 = L0c<float>(addrL0C[out1_c_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> out_l0c_2 = L0c<float>(addrL0C[out1_c_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(float));
		AscendC::LocalTensor<float> out_l0c_3 = L0c<float>(addrL0C[out1_c_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(float)*2);
		AscendC::LocalTensor<float> out_l0c_4 = L0c<float>(addrL0C[out1_c_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(float)*3);

		this->template mmad_acc<chunk_size,chunk_size,value_tile>(out_l0c_1, mqk_l0a, y_l0b_1);
		this->template mmad_acc<chunk_size,chunk_size,value_tile>(out_l0c_2, mqk_l0a, y_l0b_2);
		this->template mmad_acc<chunk_size,chunk_size,value_tile>(out_l0c_3, mqk_l0a, y_l0b_3);
		this->template mmad_acc<chunk_size,chunk_size,value_tile>(out_l0c_4, mqk_l0a, y_l0b_4);

		this->template mmad<key_dim,chunk_size,value_tile>(s_delta_l0c_1, kr_l0a, y_l0b_1);
		this->template mmad<key_dim,chunk_size,value_tile>(s_delta_l0c_2, kr_l0a, y_l0b_2);
		this->template mmad<key_dim,chunk_size,value_tile>(s_delta_l0c_3, kr_l0a, y_l0b_3);
		this->template mmad<key_dim,chunk_size,value_tile>(s_delta_l0c_4, kr_l0a, y_l0b_4);
	
        }
    }

    __aicore__ inline void l1_to_ub_gamma(int loop_id, uint32_t gamma_ub, uint32_t beta2_ub, uint32_t gamma, uint32_t beta) {
        const uint32_t gamma_ub_slot = gamma_ub;
        const uint32_t betaB_ub_slot = beta2_ub;
        const uint32_t gamma_slot = gamma;
        const uint32_t beta_slot = beta;
        {

		AscendC::LocalTensor<float> gamma_ub = Ub<float>(addrUB[gamma_ub_slot]*ub_addr_unit);
		AscendC::LocalTensor<float> beta_ub = Ub<float>(addrUB[betaB_ub_slot]*ub_addr_unit);

		AscendC::LocalTensor<float> gamma = L1b<float>(addrL1[gamma_slot]*l1_addr_unit);
		AscendC::LocalTensor<float> beta = L1b<float>(addrL1[beta_slot]*l1_addr_unit);

		this->template copy_l1_to_ub<0, 2*key_dim, 4>(gamma_ub, gamma);
		this->template copy_l1_to_ub<0, 2*chunk_size, 4>(beta_ub, beta);
		this->template copy_l1_to_ub<1, 2*key_dim, 4>(gamma_ub, gamma);
		this->template copy_l1_to_ub<1, 2*chunk_size, 4>(beta_ub, beta);
	
        }
    }

    __aicore__ inline void l1_to_l0ab_kdki(int loop_id, uint32_t kdki_a, uint32_t kdki_b, uint32_t kd, uint32_t kd2, uint32_t ki) {
        const uint32_t kplus_kminus_a_slot = kdki_a;
        const uint32_t kplus_kminus_b_slot = kdki_b;
        const uint32_t kPlus_slot = kd;
        const uint32_t kPlusB_slot = kd2;
        const uint32_t kMinus_slot = ki;
        {

		AscendC::LocalTensor<T> kd_1 = L1b<T>(addrL1[kPlus_slot]*l1_addr_unit);
		AscendC::LocalTensor<T> kd_2 = L1b<T>(addrL1[kPlus_slot]*l1_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> kd2_1 = L1b<T>(addrL1[kPlusB_slot]*l1_addr_unit);
		AscendC::LocalTensor<T> kd2_2 = L1b<T>(addrL1[kPlusB_slot]*l1_addr_unit + chunk_half_rows*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki1_1 = L1b<T>(addrL1[kMinus_slot]*l1_addr_unit);
		AscendC::LocalTensor<T> ki2_1 = L1b<T>(addrL1[kMinus_slot]*l1_addr_unit + fractal_elems*sizeof(T));
		AscendC::LocalTensor<T> ki1_2 = L1b<T>(addrL1[kMinus_slot]*l1_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki2_2 = L1b<T>(addrL1[kMinus_slot]*l1_addr_unit + fractal_elems*sizeof(T) + chunk_size*key_dim*sizeof(T));

		AscendC::LocalTensor<T> kd_l0a_1 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> kd_l0a_2 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> kd2_l0a_1 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit + 2*chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> kd2_l0a_2 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit + 2*chunk_size*key_dim*sizeof(T) + chunk_half_rows*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki1_l0b_1 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> ki2_l0b_1 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit + chunk_half_rows*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki1_l0b_2 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki2_l0b_2 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit + chunk_half_rows*key_dim*sizeof(T) + chunk_size*key_dim*sizeof(T));

		this->template copy_l1_to_l0a<chunk_size,key_dim,0>(kd_1, kd_l0a_1);
		this->template copy_l1_to_l0a<chunk_size,key_dim,0>(kd_2, kd_l0a_2);
		this->template copy_l1_to_l0a<chunk_half_rows,key_dim,0>(kd2_1, kd2_l0a_1);
		this->template copy_l1_to_l0a<chunk_half_rows,key_dim,0>(kd2_2, kd2_l0a_2);
		this->template copy_l1_to_l0b<chunk_half_rows,key_dim,chunk_half_rows>(ki1_1, ki1_l0b_1);
		this->template copy_l1_to_l0b<chunk_half_rows,key_dim,chunk_half_rows>(ki2_1, ki2_l0b_1);
		this->template copy_l1_to_l0b<chunk_half_rows,key_dim,chunk_half_rows>(ki1_2, ki1_l0b_2);
		this->template copy_l1_to_l0b<chunk_half_rows,key_dim,chunk_half_rows>(ki2_2, ki2_l0b_2);
	
        }
    }

    __aicore__ inline void l1_to_l0ab_qdki(int loop_id, uint32_t qdki_a, uint32_t qdki_b, uint32_t qd, uint32_t qd2, uint32_t ki) {
        const uint32_t kplus_kminus_a_slot = qdki_a;
        const uint32_t kplus_kminus_b_slot = qdki_b;
        const uint32_t kPlus_slot = qd;
        const uint32_t kPlusB_slot = qd2;
        const uint32_t kMinus_slot = ki;
        {

		AscendC::LocalTensor<T> kd_1 = L1b<T>(addrL1[kPlus_slot]*l1_addr_unit);
		AscendC::LocalTensor<T> kd_2 = L1b<T>(addrL1[kPlus_slot]*l1_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> kd2_1 = L1b<T>(addrL1[kPlusB_slot]*l1_addr_unit);
		AscendC::LocalTensor<T> kd2_2 = L1b<T>(addrL1[kPlusB_slot]*l1_addr_unit + chunk_half_rows*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki1_1 = L1b<T>(addrL1[kMinus_slot]*l1_addr_unit);
		AscendC::LocalTensor<T> ki2_1 = L1b<T>(addrL1[kMinus_slot]*l1_addr_unit + fractal_elems*sizeof(T));
		AscendC::LocalTensor<T> ki1_2 = L1b<T>(addrL1[kMinus_slot]*l1_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki2_2 = L1b<T>(addrL1[kMinus_slot]*l1_addr_unit + fractal_elems*sizeof(T) + chunk_size*key_dim*sizeof(T));

		AscendC::LocalTensor<T> kd_l0a_1 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> kd_l0a_2 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> kd2_l0a_1 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit + 2*chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> kd2_l0a_2 = L0a<T>(addrL0A[kplus_kminus_a_slot]*l0_addr_unit + 2*chunk_size*key_dim*sizeof(T) + chunk_half_rows*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki1_l0b_1 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> ki2_l0b_1 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit + chunk_half_rows*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki1_l0b_2 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> ki2_l0b_2 = L0b<T>(addrL0B[kplus_kminus_b_slot]*l0_addr_unit + chunk_half_rows*key_dim*sizeof(T) + chunk_size*key_dim*sizeof(T));

		this->template copy_l1_to_l0a<chunk_size,key_dim,0>(kd_1, kd_l0a_1);
		this->template copy_l1_to_l0a<chunk_size,key_dim,0>(kd_2, kd_l0a_2);
		this->template copy_l1_to_l0a<chunk_half_rows,key_dim,0>(kd2_1, kd2_l0a_1);
		this->template copy_l1_to_l0a<chunk_half_rows,key_dim,0>(kd2_2, kd2_l0a_2);
		this->template copy_l1_to_l0b<chunk_half_rows,key_dim,chunk_half_rows>(ki1_1, ki1_l0b_1);
		this->template copy_l1_to_l0b<chunk_half_rows,key_dim,chunk_half_rows>(ki2_1, ki2_l0b_1);
		this->template copy_l1_to_l0b<chunk_half_rows,key_dim,chunk_half_rows>(ki1_2, ki1_l0b_2);
		this->template copy_l1_to_l0b<chunk_half_rows,key_dim,chunk_half_rows>(ki2_2, ki2_l0b_2);
	
        }
    }

    __aicore__ inline void l1_to_l0ab_kds_qds1(int loop_id, uint32_t kds_qds1_a, uint32_t kds_qds1_b, uint32_t kd, uint32_t qd, uint32_t s1) {
        const uint32_t kplus_qplus_score_a_a_slot = kds_qds1_a;
        const uint32_t kplus_qplus_score_a_b_slot = kds_qds1_b;
        const uint32_t kPlus_slot = kd;
        const uint32_t qPlus_slot = qd;
        const uint32_t scoreA_slot = s1;
        {

		AscendC::LocalTensor<T> kd_1 = L1b<T>(addrL1[kPlus_slot]*l1_addr_unit);
		AscendC::LocalTensor<T> qd_1 = L1b<T>(addrL1[qPlus_slot]*l1_addr_unit);
		AscendC::LocalTensor<T> s_1 = L1b<T>(addrL1[scoreA_slot]*l1_addr_unit);

		AscendC::LocalTensor<T> kd_l0a = L0a<T>(addrL0A[kplus_qplus_score_a_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> qd_l0a = L0a<T>(addrL0A[kplus_qplus_score_a_a_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> s_l0b = L0b<T>(addrL0B[kplus_qplus_score_a_b_slot]*l0_addr_unit);

		this->template copy_l1_to_l0a<chunk_size,key_dim,0>(kd_1, kd_l0a);
		this->template copy_l1_to_l0a<chunk_size,key_dim,0>(qd_1, qd_l0a);
		this->template copy_l1_to_l0b_transpose<key_dim,value_dim,0>(s_1, s_l0b);
	
        }
    }

    __aicore__ inline void l1_to_l0ab_y1(int loop_id, uint32_t y1_a, uint32_t y1_b, uint32_t mm, uint32_t v_kds1) {
        const uint32_t y1_a_slot = y1_a;
        const uint32_t y1_b_slot = y1_b;
        const uint32_t m_slot = mm;
        const uint32_t vCorrA_slot = v_kds1;
        {

		AscendC::LocalTensor<T> m1 = L1b<T>(addrL1[m_slot]*l1_addr_unit);
		AscendC::LocalTensor<T> v_corr_a = L1b<T>(addrL1[vCorrA_slot]*l1_addr_unit);

		AscendC::LocalTensor<T> m_l0a = L0a<T>(addrL0A[y1_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> v_kds_l0b = L0b<T>(addrL0B[y1_b_slot]*l0_addr_unit);

		this->template copy_l1_to_l0a<chunk_size,chunk_size,0>(m1, m_l0a);
		this->template copy_l1_to_l0b_transpose<chunk_size,value_dim,0>(v_corr_a, v_kds_l0b);
	
        }
    }

    __aicore__ inline void l1_to_l0ab_iter_out1(int loop_id, uint32_t iter_out1_a, uint32_t iter_out1_b, uint32_t kr, uint32_t mqk, uint32_t y1) {
        const uint32_t iter_out_a_a_slot = iter_out1_a;
        const uint32_t iter_out_a_b_slot = iter_out1_b;
        const uint32_t kRes_slot = kr;
        const uint32_t maskedQk_slot = mqk;
        const uint32_t stateAccA_slot = y1;
        {

		AscendC::LocalTensor<T> kr1 = L1b<T>(addrL1[kRes_slot]*l1_addr_unit);
		AscendC::LocalTensor<T> mqk1 = L1b<T>(addrL1[maskedQk_slot]*l1_addr_unit);
		AscendC::LocalTensor<T> y1_1 = L1b<T>(addrL1[stateAccA_slot]*l1_addr_unit);
		AscendC::LocalTensor<T> y1_2 = L1b<T>(addrL1[stateAccA_slot]*l1_addr_unit + chunk_size*chunk_size*sizeof(T));
		AscendC::LocalTensor<T> y1_3 = L1b<T>(addrL1[stateAccA_slot]*l1_addr_unit + chunk_size*chunk_size*sizeof(T)*2);
		AscendC::LocalTensor<T> y1_4 = L1b<T>(addrL1[stateAccA_slot]*l1_addr_unit + chunk_size*chunk_size*sizeof(T)*3);

		AscendC::LocalTensor<T> kr_l0a = L0a<T>(addrL0A[iter_out_a_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> mqk_l0a = L0a<T>(addrL0A[iter_out_a_a_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> y_l0b_1 = L0b<T>(addrL0B[iter_out_a_b_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> y_l0b_2 = L0b<T>(addrL0B[iter_out_a_b_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(T));
		AscendC::LocalTensor<T> y_l0b_3 = L0b<T>(addrL0B[iter_out_a_b_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(T)*2);
		AscendC::LocalTensor<T> y_l0b_4 = L0b<T>(addrL0B[iter_out_a_b_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(T)*3);

		this->template copy_l1_to_l0a_transpose<chunk_size,key_dim,0>(kr1, kr_l0a);
		this->template copy_l1_to_l0a<chunk_size,chunk_size,0>(mqk1, mqk_l0a);
		this->template copy_l1_to_l0b_transpose<chunk_size,value_tile,0>(y1_1, y_l0b_1);
		this->template copy_l1_to_l0b_transpose<chunk_size,value_tile,0>(y1_2, y_l0b_2);
		this->template copy_l1_to_l0b_transpose<chunk_size,value_tile,0>(y1_3, y_l0b_3);
		this->template copy_l1_to_l0b_transpose<chunk_size,value_tile,0>(y1_4, y_l0b_4);
	
        }
    }

    __aicore__ inline void l1_to_l0ab_kds_qds2(int loop_id, uint32_t kds_qds2_a, uint32_t kds_qds2_b, uint32_t kd, uint32_t qd, uint32_t s2) {
        const uint32_t kplus_qplus_score_b_a_slot = kds_qds2_a;
        const uint32_t kplus_qplus_score_b_b_slot = kds_qds2_b;
        const uint32_t kPlus_slot = kd;
        const uint32_t qPlus_slot = qd;
        const uint32_t scoreB_slot = s2;
        {

		AscendC::LocalTensor<T> kd_2 = L1b<T>(addrL1[kPlus_slot]*l1_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> qd_2 = L1b<T>(addrL1[qPlus_slot]*l1_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> s_2 = L1b<T>(addrL1[scoreB_slot]*l1_addr_unit);

		AscendC::LocalTensor<T> kd_l0a = L0a<T>(addrL0A[kplus_qplus_score_b_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> qd_l0a = L0a<T>(addrL0A[kplus_qplus_score_b_a_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> s_l0b = L0b<T>(addrL0B[kplus_qplus_score_b_b_slot]*l0_addr_unit);

		this->template copy_l1_to_l0a<chunk_size,key_dim,0>(kd_2, kd_l0a);
		this->template copy_l1_to_l0a<chunk_size,key_dim,0>(qd_2, qd_l0a);
		this->template copy_l1_to_l0b_transpose<key_dim,value_dim,0>(s_2, s_l0b);
	
        }
    }

    __aicore__ inline void l1_to_l0ab_y2(int loop_id, uint32_t y2_a, uint32_t y2_b, uint32_t mm, uint32_t v_kds2) {
        const uint32_t y2_a_slot = y2_a;
        const uint32_t y2_b_slot = y2_b;
        const uint32_t m_slot = mm;
        const uint32_t vCorrB_slot = v_kds2;
        {

		AscendC::LocalTensor<T> m2 = L1b<T>(addrL1[m_slot]*l1_addr_unit + chunk_size*chunk_size*sizeof(T));
		AscendC::LocalTensor<T> v_corr_b = L1b<T>(addrL1[vCorrB_slot]*l1_addr_unit);

		AscendC::LocalTensor<T> m_l0a = L0a<T>(addrL0A[y2_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> v_kds_l0b = L0b<T>(addrL0B[y2_b_slot]*l0_addr_unit);

		this->template copy_l1_to_l0a<chunk_size,chunk_size,0>(m2, m_l0a);
		this->template copy_l1_to_l0b_transpose<chunk_size,value_dim,0>(v_corr_b, v_kds_l0b);
	
        }
    }

    __aicore__ inline void l1_to_l0ab_iter_out2(int loop_id, uint32_t iter_out2_a, uint32_t iter_out2_b, uint32_t kr, uint32_t mqk, uint32_t y2) {
        const uint32_t iter_out_b_a_slot = iter_out2_a;
        const uint32_t iter_out_b_b_slot = iter_out2_b;
        const uint32_t kRes_slot = kr;
        const uint32_t maskedQk_slot = mqk;
        const uint32_t stateAccB_slot = y2;
        {

		AscendC::LocalTensor<T> kr2 = L1b<T>(addrL1[kRes_slot]*l1_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> mqk2 = L1b<T>(addrL1[maskedQk_slot]*l1_addr_unit + chunk_size*chunk_size*sizeof(T));
		AscendC::LocalTensor<T> y2_1 = L1b<T>(addrL1[stateAccB_slot]*l1_addr_unit);
		AscendC::LocalTensor<T> y2_2 = L1b<T>(addrL1[stateAccB_slot]*l1_addr_unit + chunk_size*chunk_size*sizeof(T));
		AscendC::LocalTensor<T> y2_3 = L1b<T>(addrL1[stateAccB_slot]*l1_addr_unit + chunk_size*chunk_size*sizeof(T)*2);
		AscendC::LocalTensor<T> y2_4 = L1b<T>(addrL1[stateAccB_slot]*l1_addr_unit + chunk_size*chunk_size*sizeof(T)*3);

		AscendC::LocalTensor<T> kr_l0a = L0a<T>(addrL0A[iter_out_b_a_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> mqk_l0a = L0a<T>(addrL0A[iter_out_b_a_slot]*l0_addr_unit + chunk_size*key_dim*sizeof(T));
		AscendC::LocalTensor<T> y_l0b_1 = L0b<T>(addrL0B[iter_out_b_b_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> y_l0b_2 = L0b<T>(addrL0B[iter_out_b_b_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(T));
		AscendC::LocalTensor<T> y_l0b_3 = L0b<T>(addrL0B[iter_out_b_b_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(T)*2);
		AscendC::LocalTensor<T> y_l0b_4 = L0b<T>(addrL0B[iter_out_b_b_slot]*l0_addr_unit + chunk_size*chunk_size*sizeof(T)*3);

		this->template copy_l1_to_l0a_transpose<chunk_size,key_dim,0>(kr2, kr_l0a);
		this->template copy_l1_to_l0a<chunk_size,chunk_size,0>(mqk2, mqk_l0a);
		this->template copy_l1_to_l0b_transpose<chunk_size,value_tile,0>(y2_1, y_l0b_1);
		this->template copy_l1_to_l0b_transpose<chunk_size,value_tile,0>(y2_2, y_l0b_2);
		this->template copy_l1_to_l0b_transpose<chunk_size,value_tile,0>(y2_3, y_l0b_3);
		this->template copy_l1_to_l0b_transpose<chunk_size,value_tile,0>(y2_4, y_l0b_4);
	
        }
    }

    __aicore__ inline void l0c_to_ub_kdki(int loop_id, uint32_t kdki_ub, uint32_t kdki_c) {
        const uint32_t kplus_kminus_ub_slot = kdki_ub;
        const uint32_t kplus_kminus_c_slot = kdki_c;
        {

		AscendC::LocalTensor<float> kplus_kminus_l0c = L0c<float>(addrL0C[kplus_kminus_c_slot]*l0_addr_unit);

		AscendC::LocalTensor<float> kplus_kminus_ub = Ub<float>(addrUB[kplus_kminus_ub_slot]*ub_addr_unit);

		this->template copy_l0c_to_ub_f32<false,2*chunk_size,chunk_size>(kplus_kminus_ub, kplus_kminus_l0c);
	
        }
    }

    __aicore__ inline void l0c_to_ub_qdki(int loop_id, uint32_t qdki_ub, uint32_t qdki_c) {
        const uint32_t kplus_kminus_ub_slot = qdki_ub;
        const uint32_t kplus_kminus_c_slot = qdki_c;
        {

		AscendC::LocalTensor<float> kplus_kminus_l0c = L0c<float>(addrL0C[kplus_kminus_c_slot]*l0_addr_unit);

		AscendC::LocalTensor<float> kplus_kminus_ub = Ub<float>(addrUB[kplus_kminus_ub_slot]*ub_addr_unit);

		this->template copy_l0c_to_ub_f32<false,2*chunk_size,chunk_size>(kplus_kminus_ub, kplus_kminus_l0c);
	
        }
    }

    __aicore__ inline void l0c_to_ub_kds1(int loop_id, uint32_t kds1_ub, uint32_t kds1_c) {
        const uint32_t kds1_ub_slot = kds1_ub;
        const uint32_t kds1_c_slot = kds1_c;
        {

		AscendC::LocalTensor<float> kds_l0c_1 = L0c<float>(addrL0C[kds1_c_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> kds_l0c_2 = L0c<float>(addrL0C[kds1_c_slot]*l0_addr_unit + fractal_elems*sizeof(float));
		AscendC::LocalTensor<T> kds_ub = Ub<T>(addrUB[kds1_ub_slot]*ub_addr_unit);

		this->template copy_l0c_to_ub_bf16<true,0,chunk_size,value_dim>(kds_ub, kds_l0c_1);
		this->template copy_l0c_to_ub_bf16<true,1,chunk_size,value_dim>(kds_ub, kds_l0c_2);
	
        }
    }

    __aicore__ inline void l0c_to_l1_y1(int loop_id, uint32_t y1, uint32_t y1_c) {
        const uint32_t stateAccA_slot = y1;
        const uint32_t y1_c_slot = y1_c;
        {

		AscendC::LocalTensor<float> y1_l0c = L0c<float>(addrL0C[y1_c_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> y1_l1 = L1b<T>(addrL1[stateAccA_slot]*l1_addr_unit);

		this->template copy_l0c_to_l1_bf16<chunk_size,value_dim>(y1_l1, y1_l0c);
		if constexpr (!FastInfer) {
			const int64_t rowBase = (2 * chunk_size) * (int64_t)loop_id + chunk_size * (int64_t)0;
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
    }

    __aicore__ inline void l0c_to_ub_out1(int loop_id, uint32_t out1_ub, uint32_t out1_c) {
        const uint32_t kds1_ub_slot = out1_ub;
        const uint32_t kds1_c_slot = out1_c;
        {

		AscendC::LocalTensor<float> kds_l0c_1 = L0c<float>(addrL0C[kds1_c_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> kds_l0c_2 = L0c<float>(addrL0C[kds1_c_slot]*l0_addr_unit + fractal_elems*sizeof(float));
		AscendC::LocalTensor<T> kds_ub = Ub<T>(addrUB[kds1_ub_slot]*ub_addr_unit);

		this->template copy_l0c_to_ub_bf16<true,0,chunk_size,value_dim>(kds_ub, kds_l0c_1);
		this->template copy_l0c_to_ub_bf16<true,1,chunk_size,value_dim>(kds_ub, kds_l0c_2);
	
        }
    }

    __aicore__ inline void l0c_to_ub_1_iter1(int loop_id, uint32_t s1_delta_ub1, uint32_t s1_delta_c1) {
        const uint32_t score_delta_a_ub1_slot = s1_delta_ub1;
        const uint32_t score_delta_a_c1_slot = s1_delta_c1;
        {

		AscendC::LocalTensor<float> s_delta_l0c_1 = L0c<float>(addrL0C[score_delta_a_c1_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> s_delta_ub_1 = Ub<float>(addrUB[score_delta_a_ub1_slot]*ub_addr_unit);

		this->template copy_l0c_to_ub_f32<false,key_dim,value_tile>(s_delta_ub_1, s_delta_l0c_1);
	
        }
    }

    __aicore__ inline void l0c_to_ub_2_iter1(int loop_id, uint32_t s1_delta_ub2, uint32_t s1_delta_c2) {
        const uint32_t score_delta_a_ub1_slot = s1_delta_ub2;
        const uint32_t score_delta_a_c1_slot = s1_delta_c2;
        {

		AscendC::LocalTensor<float> s_delta_l0c_1 = L0c<float>(addrL0C[score_delta_a_c1_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> s_delta_ub_1 = Ub<float>(addrUB[score_delta_a_ub1_slot]*ub_addr_unit);

		this->template copy_l0c_to_ub_f32<false,key_dim,value_tile>(s_delta_ub_1, s_delta_l0c_1);
	
        }
    }

    __aicore__ inline void l0c_to_ub_3_iter1(int loop_id, uint32_t s1_delta_ub3, uint32_t s1_delta_c3) {
        const uint32_t score_delta_a_ub1_slot = s1_delta_ub3;
        const uint32_t score_delta_a_c1_slot = s1_delta_c3;
        {

		AscendC::LocalTensor<float> s_delta_l0c_1 = L0c<float>(addrL0C[score_delta_a_c1_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> s_delta_ub_1 = Ub<float>(addrUB[score_delta_a_ub1_slot]*ub_addr_unit);

		this->template copy_l0c_to_ub_f32<false,key_dim,value_tile>(s_delta_ub_1, s_delta_l0c_1);
	
        }
    }

    __aicore__ inline void l0c_to_ub_4_iter1(int loop_id, uint32_t s1_delta_ub4, uint32_t s1_delta_c4) {
        const uint32_t score_delta_a_ub1_slot = s1_delta_ub4;
        const uint32_t score_delta_a_c1_slot = s1_delta_c4;
        {

		AscendC::LocalTensor<float> s_delta_l0c_1 = L0c<float>(addrL0C[score_delta_a_c1_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> s_delta_ub_1 = Ub<float>(addrUB[score_delta_a_ub1_slot]*ub_addr_unit);

		this->template copy_l0c_to_ub_f32<false,key_dim,value_tile>(s_delta_ub_1, s_delta_l0c_1);
	
        }
    }

    __aicore__ inline void l0c_to_ub_kds_qds2(int loop_id, uint32_t kds2_ub, uint32_t kds2_c) {
        const uint32_t kds1_ub_slot = kds2_ub;
        const uint32_t kds1_c_slot = kds2_c;
        {

		AscendC::LocalTensor<float> kds_l0c_1 = L0c<float>(addrL0C[kds1_c_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> kds_l0c_2 = L0c<float>(addrL0C[kds1_c_slot]*l0_addr_unit + fractal_elems*sizeof(float));
		AscendC::LocalTensor<T> kds_ub = Ub<T>(addrUB[kds1_ub_slot]*ub_addr_unit);

		this->template copy_l0c_to_ub_bf16<true,0,chunk_size,value_dim>(kds_ub, kds_l0c_1);
		this->template copy_l0c_to_ub_bf16<true,1,chunk_size,value_dim>(kds_ub, kds_l0c_2);
	
        }
    }

    __aicore__ inline void l0c_to_l1_y2(int loop_id, uint32_t y2, uint32_t y2_c) {
        const uint32_t stateAccA_slot = y2;
        const uint32_t y1_c_slot = y2_c;
        {

		AscendC::LocalTensor<float> y1_l0c = L0c<float>(addrL0C[y1_c_slot]*l0_addr_unit);
		AscendC::LocalTensor<T> y1_l1 = L1b<T>(addrL1[stateAccA_slot]*l1_addr_unit);

		this->template copy_l0c_to_l1_bf16<chunk_size,value_dim>(y1_l1, y1_l0c);
		if constexpr (!FastInfer) {
			const int64_t rowBase = (2 * chunk_size) * (int64_t)loop_id + chunk_size * (int64_t)1;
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
    }

    __aicore__ inline void l0c_to_ub_out2(int loop_id, uint32_t out2_ub, uint32_t out2_c) {
        const uint32_t kds1_ub_slot = out2_ub;
        const uint32_t kds1_c_slot = out2_c;
        {

		AscendC::LocalTensor<float> kds_l0c_1 = L0c<float>(addrL0C[kds1_c_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> kds_l0c_2 = L0c<float>(addrL0C[kds1_c_slot]*l0_addr_unit + fractal_elems*sizeof(float));
		AscendC::LocalTensor<T> kds_ub = Ub<T>(addrUB[kds1_ub_slot]*ub_addr_unit);

		this->template copy_l0c_to_ub_bf16<true,0,chunk_size,value_dim>(kds_ub, kds_l0c_1);
		this->template copy_l0c_to_ub_bf16<true,1,chunk_size,value_dim>(kds_ub, kds_l0c_2);
	
        }
    }

    __aicore__ inline void l0c_to_ub_1_iter2(int loop_id, uint32_t s2_delta_ub1, uint32_t s2_delta_c1) {
        const uint32_t score_delta_a_ub1_slot = s2_delta_ub1;
        const uint32_t score_delta_a_c1_slot = s2_delta_c1;
        {

		AscendC::LocalTensor<float> s_delta_l0c_1 = L0c<float>(addrL0C[score_delta_a_c1_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> s_delta_ub_1 = Ub<float>(addrUB[score_delta_a_ub1_slot]*ub_addr_unit);

		this->template copy_l0c_to_ub_f32<false,key_dim,value_tile>(s_delta_ub_1, s_delta_l0c_1);
	
        }
    }

    __aicore__ inline void l0c_to_ub_2_iter2(int loop_id, uint32_t s2_delta_ub2, uint32_t s2_delta_c2) {
        const uint32_t score_delta_a_ub1_slot = s2_delta_ub2;
        const uint32_t score_delta_a_c1_slot = s2_delta_c2;
        {

		AscendC::LocalTensor<float> s_delta_l0c_1 = L0c<float>(addrL0C[score_delta_a_c1_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> s_delta_ub_1 = Ub<float>(addrUB[score_delta_a_ub1_slot]*ub_addr_unit);

		this->template copy_l0c_to_ub_f32<false,key_dim,value_tile>(s_delta_ub_1, s_delta_l0c_1);
	
        }
    }

    __aicore__ inline void l0c_to_ub_3_iter2(int loop_id, uint32_t s2_delta_ub3, uint32_t s2_delta_c3) {
        const uint32_t score_delta_a_ub1_slot = s2_delta_ub3;
        const uint32_t score_delta_a_c1_slot = s2_delta_c3;
        {

		AscendC::LocalTensor<float> s_delta_l0c_1 = L0c<float>(addrL0C[score_delta_a_c1_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> s_delta_ub_1 = Ub<float>(addrUB[score_delta_a_ub1_slot]*ub_addr_unit);

		this->template copy_l0c_to_ub_f32<false,key_dim,value_tile>(s_delta_ub_1, s_delta_l0c_1);
	
        }
    }

    __aicore__ inline void l0c_to_ub_4_iter2(int loop_id, uint32_t s2_delta_ub4, uint32_t s2_delta_c4) {
        const uint32_t score_delta_a_ub1_slot = s2_delta_ub4;
        const uint32_t score_delta_a_c1_slot = s2_delta_c4;
        {

		AscendC::LocalTensor<float> s_delta_l0c_1 = L0c<float>(addrL0C[score_delta_a_c1_slot]*l0_addr_unit);
		AscendC::LocalTensor<float> s_delta_ub_1 = Ub<float>(addrUB[score_delta_a_ub1_slot]*ub_addr_unit);

		this->template copy_l0c_to_ub_f32<false,key_dim,value_tile>(s_delta_ub_1, s_delta_l0c_1);
	
        }
    }


    __aicore__ inline void Process(int)
    {
        const int pipelineStages = 2;
        const uint32_t task_begin = AscendC::GetBlockIdx();
        const uint32_t task_end = task_count ? (uint32_t)task_count : (task_begin + 1);
        const uint32_t task_step = task_count ? (uint32_t)block_num : 1;
        for (uint32_t task = task_begin; task < task_end; task += task_step) {
            task_tokens = 0;
            task_head = hv_real ? task % (uint32_t)hv_real : task;
            if constexpr (IsVarlen) {
                const uint32_t seq = hv_real ? task / (uint32_t)hv_real : 0;
                const __gm__ int64_t *cu = (const __gm__ int64_t *)cu_base;
                const int64_t tok0 = cu[seq];
                const int64_t tok1 = cu[seq + 1];
                const int64_t len = tok1 - tok0;
                const bool taskEmpty = len <= 0;
                task_tokens = (uint64_t)tok0;
                seq_len = taskEmpty ? 1 : (uint64_t)len;
                if (taskEmpty) {
                    continue;
                }
            } else {
                seq_len = total_tokens;
                task_tokens = hv_real ? (task / (uint32_t)hv_real) * (uint64_t)hv_real * seq_len : 0;
            }
            const int pairGroupCount = ((int64_t)seq_len + (2 * chunk_size) - 1) / (2 * chunk_size);
            has_tail_ = (seq_len % (2 * chunk_size) != 0) ? 1 : 0;
            syncCV.Init();
            for (int iter = 0; iter < pipelineStages - 1 && iter < pairGroupCount; ++iter) {
                this->template RunPipelineStages<false>(iter, pairGroupCount);
            }
            for (int iter = pipelineStages - 1; iter < pairGroupCount; ++iter) {
                this->template RunPipelineStages<true>(iter, pairGroupCount);
            }
            for (int iter = pairGroupCount; iter < pairGroupCount + pipelineStages - 1; ++iter) {
                this->template RunPipelineStages<false>(iter, pairGroupCount);
            }
            syncCV.Finalize();
        }
    }

    template <bool STEADY>
    __aicore__ inline void RunPipelineStages(int iter, int groupCount) {
            // Single-group initialization is paired on AIC and AIV.
            if (!STEADY && groupCount == 1 && iter == 0) {
                syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(gamma);
                syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(kd2);
                syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(ki);
                syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(s1);
            }

			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(kds1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(qdki_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(s1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(gamma);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(ki);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(kr);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(beta);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toMTE1_L1Ready>(beta);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<VtoMTE1_UBRelease>(gamma_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toMTE1_L1Ready>(gamma);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<VtoMTE1_UBRelease>(beta2_ub);
			 AscendC::Mutex::Lock<PIPE_MTE1>(gamma);
			 AscendC::Mutex::Lock<PIPE_MTE1>(beta);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l1_to_ub_gamma(iter - 1, gamma_ub, beta2_ub, gamma, beta);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE1toV_UBReady>(beta2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(qd2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE1toV_UBReady>(gamma_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(beta);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(kd2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(qd);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(kd);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(gamma);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(beta);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toFIX_UBRelease>(out1_ub);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  if (groupCount != 1) { syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(gamma); }
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toMTE1_L1Ready>(ki);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toMTE1_L1Ready>(kd);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toMTE1_L1Ready>(kd2);
			 AscendC::Mutex::Lock<PIPE_MTE1>(kd2);
			 AscendC::Mutex::Lock<PIPE_MTE1>(ki);
			 AscendC::Mutex::Lock<PIPE_MTE1>(kd);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kdki_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l1_to_l0ab_kdki(iter - 1, kdki_a, kdki_b, kd, kd2, ki);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(ki);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  if (groupCount != 1) { syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(kd2); }
			 AscendC::Mutex::Unlock<PIPE_MTE1>(kd2);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(kd);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kdki_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toMTE1_L1Ready>(qd2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toMTE1_L1Ready>(qd);
			 AscendC::Mutex::Lock<PIPE_MTE1>(qd2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kdki_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kdki_c);
			 AscendC::Mutex::Lock<PIPE_MTE1>(qd);
			 AscendC::Mutex::Lock<PIPE_MTE1>(ki);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(qdki_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  matmul_kdki(iter - 1, kdki_c, kdki_a, kdki_b);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l1_to_l0ab_qdki(iter - 1, qdki_a, qdki_b, qd, qd2, ki);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(qd2);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(ki);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kdki_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kdki_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(qdki_a);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  if (groupCount != 1) { syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(ki); }
			 AscendC::Mutex::Unlock<PIPE_MTE1>(qd2);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(qd);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<VtoFIX_UBRelease>(kdki_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kdki_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_ub_kdki(iter - 1, kdki_ub, kdki_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kdki_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(kdki_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toMTE1_L1Ready>(s1);
			 AscendC::Mutex::Lock<PIPE_MTE1>(kd);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a);
			 AscendC::Mutex::Lock<PIPE_MTE1>(qd);
			 AscendC::Mutex::Lock<PIPE_MTE1>(s1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l1_to_l0ab_kds_qds1(iter - 1, kds_qds1_a, kds_qds1_b, kd, qd, s1);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(s1);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(kd);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  if (groupCount != 1) { syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(s1); }
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(qd);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qdki_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(qdki_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  matmul_qdki(iter - 1, qdki_c, qdki_a, qdki_b);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(qdki_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(qdki_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<VtoFIX_UBRelease>(qdki_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(qdki_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_ub_qdki(iter - 1, qdki_ub, qdki_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(qdki_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(qdki_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds1_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds1_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds1_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  matmul_kds_qds1(iter - 1, kds1_c, qds1_c, kds_qds1_a, kds_qds1_b);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds1_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds1_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<VtoFIX_UBRelease>(kds1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds1_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_ub_kds1(iter - 1, kds1_ub, kds1_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(kds1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds1_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(out2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(mm);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toMTE1_L1Ready>(mm);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toMTE1_L1Ready>(v_kds1);
			 AscendC::Mutex::Lock<PIPE_MTE1>(v_kds1);
			 AscendC::Mutex::Lock<PIPE_MTE1>(mm);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y1_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l1_to_l0ab_y1(iter - 1, y1_a, y1_b, mm, v_kds1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y1_a);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds1);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(mm);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toFIX_UBRelease>(kds2_ub);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y1_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y1_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  matmul_y1(iter - 1, y1_c, y1_a, y1_b);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y1_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y1_a);
			 AscendC::Mutex::Lock<PIPE_FIX>(y1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y1_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_l1_y1(iter - 1, y1, y1_c);
			 AscendC::Mutex::Unlock<PIPE_FIX>(y1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y1_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(mqk);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toMTE1_L1Ready>(kr);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toMTE1_L1Ready>(mqk);
			 AscendC::Mutex::Lock<PIPE_MTE1>(y1);
			 AscendC::Mutex::Lock<PIPE_MTE1>(mqk);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a);
			 AscendC::Mutex::Lock<PIPE_MTE1>(kr);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l1_to_l0ab_iter_out1(iter - 1, iter_out1_a, iter_out1_b, kr, mqk, y1);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(kr);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(mqk);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(y1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out1_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  matmul_iter_out1(iter - 1, out1_c, s1_delta_c1, s1_delta_c2, s1_delta_c3, s1_delta_c4, iter_out1_a, iter_out1_b, qds1_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out1_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out1_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_ub_2_iter1(iter - 1, s1_delta_ub2, s1_delta_c2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<VtoFIX_UBRelease>(s1_delta_ub1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_ub_1_iter1(iter - 1, s1_delta_ub1, s1_delta_c1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<VtoFIX_UBRelease>(s1_delta_ub3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_ub_3_iter1(iter - 1, s1_delta_ub3, s1_delta_c3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toFIX_UBRelease>(out1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out1_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_ub_out1(iter - 1, out1_ub, out1_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out1_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<VtoFIX_UBRelease>(s1_delta_ub4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s1_delta_c4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_ub_4_iter1(iter - 1, s1_delta_ub4, s1_delta_c4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s1_delta_c4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(s2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toMTE1_L1Ready>(s2);
			 AscendC::Mutex::Lock<PIPE_MTE1>(kd);
			 AscendC::Mutex::Lock<PIPE_MTE1>(qd);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a);
			 AscendC::Mutex::Lock<PIPE_MTE1>(s2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l1_to_l0ab_kds_qds2(iter - 1, kds_qds2_a, kds_qds2_b, kd, qd, s2);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(qd);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(s2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(s2);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(kd);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(kd);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(qd);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(kds_qds2_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kds2_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(qds2_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  matmul_kds_qds2(iter - 1, kds2_c, qds2_c, kds_qds2_a, kds_qds2_b);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(kds_qds2_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds2_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toFIX_UBRelease>(kds2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(kds2_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_ub_kds_qds2(iter - 1, kds2_ub, kds2_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kds2_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(kds2_ub);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<VtoMTE1_UBRelease>(beta2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toMTE1_L1Ready>(v_kds2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(y2_a);
			 AscendC::Mutex::Lock<PIPE_MTE1>(mm);
			 AscendC::Mutex::Lock<PIPE_MTE1>(v_kds2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l1_to_l0ab_y2(iter - 1, y2_a, y2_b, mm, v_kds2);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(mm);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(v_kds2);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(mm);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(v_kds2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(y2_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(y2_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(y2_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  matmul_y2(iter - 1, y2_c, y2_a, y2_b);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(y2_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(y2_a);
			 AscendC::Mutex::Lock<PIPE_FIX>(y2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(y2_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_l1_y2(iter - 1, y2, y2_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(y2_c);
			 AscendC::Mutex::Unlock<PIPE_FIX>(y2);
			 AscendC::Mutex::Lock<PIPE_MTE1>(kr);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a);
			 AscendC::Mutex::Lock<PIPE_MTE1>(mqk);
			 AscendC::Mutex::Lock<PIPE_MTE1>(y2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l1_to_l0ab_iter_out2(iter - 1, iter_out2_a, iter_out2_b, kr, mqk, y2);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(mqk);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(kr);
			 AscendC::Mutex::Unlock<PIPE_MTE1>(y2);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(kr);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(mqk);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(iter_out2_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  matmul_iter_out2(iter - 1, out2_c, s2_delta_c1, s2_delta_c2, s2_delta_c3, s2_delta_c4, iter_out2_a, iter_out2_b, qds2_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s2_delta_c1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s2_delta_c2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(iter_out2_a);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s2_delta_c3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(out2_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s2_delta_c4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_ub_2_iter2(iter - 1, s2_delta_ub2, s2_delta_c2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<VtoFIX_UBRelease>(s2_delta_ub1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_ub_1_iter2(iter - 1, s2_delta_ub1, s2_delta_c1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<VtoFIX_UBRelease>(out2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(out2_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_ub_out2(iter - 1, out2_ub, out2_c);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(out2_c);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<VtoFIX_UBRelease>(s2_delta_ub3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_ub_3_iter2(iter - 1, s2_delta_ub3, s2_delta_c3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<VtoFIX_UBRelease>(s2_delta_ub4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(s2_delta_c4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  l0c_to_ub_4_iter2(iter - 1, s2_delta_ub4, s2_delta_c4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(s2_delta_c4);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(kdki_ub);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub);
		
    }
#elif defined(__DAV_C310_VEC__)

    __aicore__ inline void vec_prepare_g1(int loop_id, uint32_t gg1_ub, uint32_t gamma1_pre_ub, uint32_t beta1_ub, uint32_t qn1_ub, uint32_t kn1_ub) {
        const uint32_t gate_sc1_ub = gg1_ub;
        const uint32_t gate_pre_a_ub = gamma1_pre_ub;
        const uint32_t beta_a_ub = beta1_ub;
        const uint32_t qhat1_ub = qn1_ub;
        const uint32_t khat1_ub = kn1_ub;
        {

		AscendC::LocalTensor<uint8_t> gate_sc1_ub_addr = Ub(addrUB[gate_sc1_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gate_pre_a_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> beta_ub_addr = Ub(addrUB[beta_a_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> qq2_ub_addr = Ub(addrUB[qhat1_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kk2_ub_addr = Ub(addrUB[khat1_ub]*ub_addr_unit);

		if (gate_flags & 1) {
			this->template vec_prepare_g3<0, true, true, IsVarlen, HasTail>((__ubuf__ void *)gate_sc1_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr(), (__ubuf__ void *)beta_ub_addr.GetPhyAddr(), (__ubuf__ void *)qq2_ub_addr.GetPhyAddr(), (__ubuf__ void *)kk2_ub_addr.GetPhyAddr());
		} else {
			this->template vec_prepare_g3<0, false, false, IsVarlen, HasTail>((__ubuf__ void *)gate_sc1_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr(), (__ubuf__ void *)beta_ub_addr.GetPhyAddr(), (__ubuf__ void *)qq2_ub_addr.GetPhyAddr(), (__ubuf__ void *)kk2_ub_addr.GetPhyAddr());
		}
	
        }
    }

    __aicore__ inline void vec_prepare_g2(int loop_id, uint32_t gg_ub, uint32_t gamma2_pre_ub, uint32_t qn_ub, uint32_t kn_ub, uint32_t beta_ub, uint32_t gg1_ub, uint32_t gamma1_pre_ub, uint32_t beta1_ub, uint32_t qn1_ub, uint32_t kn1_ub) {
        // Aliased prepare outputs; arithmetic is in prepare_g1/qdkd.
    }

    __aicore__ inline void vec_prepare_qdkd_kikr(int loop_id, uint32_t qd_ub, uint32_t kd_ub, uint32_t kd2_ub, uint32_t qd2_ub, uint32_t ki_ub, uint32_t kr_ub, uint32_t gamma_pre_ub, uint32_t qg_nd_ub, uint32_t kg_nd_ub, uint32_t gk_nd_ub, uint32_t qn_ub, uint32_t kn_ub, uint32_t gg_ub, uint32_t gamma2_pre_ub) {
        AscendC::LocalTensor<uint8_t> qd_ub_addr = Ub(addrUB[qd_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> qd2_ub_addr = Ub(addrUB[qd2_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> kd_ub_addr = Ub(addrUB[kd_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> kd2_ub_addr = Ub(addrUB[kd2_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> ki_ub_addr = Ub(addrUB[ki_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> kr_ub_addr = Ub(addrUB[kr_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> gg_ub_addr = Ub(addrUB[gg_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> gamma_pre_ub_addr = Ub(addrUB[gamma_pre_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> qg_nd_ub_addr = Ub(addrUB[qg_nd_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> kg_nd_ub_addr = Ub(addrUB[kg_nd_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> gk_nd_ub_addr = Ub(addrUB[gk_nd_ub]*ub_addr_unit);

        this->template VecPrepareExport<0>((__ubuf__ void *)qd_ub_addr.GetPhyAddr(), (__ubuf__ void *)qd2_ub_addr.GetPhyAddr(), (__ubuf__ void *)kd_ub_addr.GetPhyAddr(), (__ubuf__ void *)kd2_ub_addr.GetPhyAddr(), (__ubuf__ void *)ki_ub_addr.GetPhyAddr(), (__ubuf__ void *)kr_ub_addr.GetPhyAddr(), (__ubuf__ void *)gg_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_pre_ub_addr.GetPhyAddr(), (__ubuf__ T *)qg_nd_ub_addr.GetPhyAddr(), (__ubuf__ T *)kg_nd_ub_addr.GetPhyAddr(), (__ubuf__ float *)gk_nd_ub_addr.GetPhyAddr(), loop_id);
    }

    __aicore__ inline void vec_tril(int loop_id, uint32_t mqk_nz_ub, uint32_t mqk_nd_ub, uint32_t l_ub, uint32_t kdki_ub, uint32_t qdki_ub, uint32_t beta2_ub) {
        AscendC::LocalTensor<uint8_t> mqk_nz_ub_addr = Ub(addrUB[mqk_nz_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> mqk_nd_ub_addr = Ub(addrUB[mqk_nd_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> l_ub_addr = Ub(addrUB[l_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> kdki_ub_addr = Ub(addrUB[kdki_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> qdki_ub_addr = Ub(addrUB[qdki_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> beta2_ub_addr = Ub(addrUB[beta2_ub]*ub_addr_unit);

        this->vec_tril((__ubuf__ void *)mqk_nz_ub_addr.GetPhyAddr(), (__ubuf__ void *)l_ub_addr.GetPhyAddr(), (__ubuf__ void *)kdki_ub_addr.GetPhyAddr(), (__ubuf__ void *)qdki_ub_addr.GetPhyAddr(), (__ubuf__ void *)beta2_ub_addr.GetPhyAddr());
        asc_vf_call<ChunkKda32ScoreNzToNdVf<T>>((__ubuf__ T *)mqk_nz_ub_addr.GetPhyAddr(), (__ubuf__ T *)mqk_nd_ub_addr.GetPhyAddr());
    }

    __aicore__ inline void vec_tril_inv1(int loop_id, uint32_t m1_ub, uint32_t l_ub) {
        AscendC::LocalTensor<uint8_t> m1_ub_addr = Ub(addrUB[m1_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> l_ub_addr = Ub(addrUB[l_ub]*ub_addr_unit);

        this->vec_tril_inv1((__ubuf__ void *)m1_ub_addr.GetPhyAddr(), (__ubuf__ void *)l_ub_addr.GetPhyAddr());
    }

    __aicore__ inline void vec_tril_inv2(int loop_id, uint32_t m_nz_ub, uint32_t m_nd_ub, uint32_t l_ub, uint32_t m1_ub) {
        AscendC::LocalTensor<uint8_t> m_nz_ub_addr = Ub(addrUB[m_nz_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> m_nd_ub_addr = Ub(addrUB[m_nd_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> l_ub_addr = Ub(addrUB[l_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> m1_ub_addr = Ub(addrUB[m1_ub]*ub_addr_unit);

        this->vec_tril_inv2((__ubuf__ void *)m_nz_ub_addr.GetPhyAddr(), (__ubuf__ void *)m1_ub_addr.GetPhyAddr(), (__ubuf__ void *)l_ub_addr.GetPhyAddr());
        asc_vf_call<ChunkKda32ScoreNzToNdVf<T>>((__ubuf__ T *)m_nz_ub_addr.GetPhyAddr(), (__ubuf__ T *)m_nd_ub_addr.GetPhyAddr());
    }

    __aicore__ inline void vec_v_kds1(int loop_id, uint32_t v_kds1_ub, uint32_t kds1_ub, uint32_t beta2_ub) {
        const uint32_t v_corr1_ub = v_kds1_ub;
        const uint32_t kplus_score1_ub = kds1_ub;
        const uint32_t beta_b_ub = beta2_ub;
        {

		AscendC::LocalTensor<uint8_t> beta_ub_addr = Ub(addrUB[beta_b_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kplus_score_ub_addr = Ub(addrUB[kplus_score1_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> v_corr_ub_addr = Ub(addrUB[v_corr1_ub]*ub_addr_unit);

		this->template vec_v_corr<0,0,IsVarlen,HasTail>((__ubuf__ void *)v_corr_ub_addr.GetPhyAddr(), (__ubuf__ void *)kplus_score_ub_addr.GetPhyAddr(), (__ubuf__ void *)beta_ub_addr.GetPhyAddr());
	
        }
    }

    __aicore__ inline void vec_iter_partial1(int loop_id, uint32_t s2_partial_ub, uint32_t h1_nd_ub, uint32_t ss1_ub, uint32_t s1_delta_ub1, uint32_t s1_delta_ub2, uint32_t gamma_ub) {
        AscendC::LocalTensor<uint8_t> s2_partial_ub_addr = Ub(addrUB[s2_partial_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> h1_nd_ub_addr = Ub(addrUB[h1_nd_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> ss1_ub_addr = Ub(addrUB[ss1_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> s1_delta_ub1_addr = Ub(addrUB[s1_delta_ub1]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> s1_delta_ub2_addr = Ub(addrUB[s1_delta_ub2]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gamma_ub]*ub_addr_unit);

        asc_vf_call<ChunkKda32HNzToNdVf<T>>((__ubuf__ T *)ss1_ub_addr.GetPhyAddr(), (__ubuf__ T *)h1_nd_ub_addr.GetPhyAddr());
        this->template vec_iter_half<0,0>((__ubuf__ void *)ss1_ub_addr.GetPhyAddr(), (__ubuf__ void *)s1_delta_ub1_addr.GetPhyAddr(), (__ubuf__ void *)s1_delta_ub2_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr());
    }

    __aicore__ inline void vec_iter_final1(int loop_id, uint32_t s2_ub, uint32_t s2_partial_ub, uint32_t s1_delta_ub3, uint32_t s1_delta_ub4, uint32_t gamma_ub) {
        const uint32_t score_delta_a_ub3 = s1_delta_ub3;
        const uint32_t score_delta_a_ub4 = s1_delta_ub4;
        {

		AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gamma_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> s_ub_addr = Ub(addrUB[s2_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> score_delta_a_ub_addr = Ub(addrUB[score_delta_a_ub3]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> score_delta_b_ub_addr = Ub(addrUB[score_delta_a_ub4]*ub_addr_unit);

		this->template vec_iter_half<1,0>((__ubuf__ void *)s_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_a_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_b_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr());
	
        }
    }

    __aicore__ inline void vec_v_kds2(int loop_id, uint32_t v_kds2_ub, uint32_t kds2_ub, uint32_t beta2_ub) {
        const uint32_t v_corr2_ub = v_kds2_ub;
        const uint32_t kplus_score2_ub = kds2_ub;
        const uint32_t beta_b_ub = beta2_ub;
        {

		AscendC::LocalTensor<uint8_t> beta_ub_addr = Ub(addrUB[beta_b_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kplus_score_ub_addr = Ub(addrUB[kplus_score2_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> v_corr_ub_addr = Ub(addrUB[v_corr2_ub]*ub_addr_unit);

		this->template vec_v_corr<0,1,IsVarlen,HasTail>((__ubuf__ void *)v_corr_ub_addr.GetPhyAddr(), (__ubuf__ void *)kplus_score_ub_addr.GetPhyAddr(), (__ubuf__ void *)beta_ub_addr.GetPhyAddr());
	
        }
    }

    __aicore__ inline void vec_iter_partial2(int loop_id, uint32_t s1_partial_ub, uint32_t h2_nd_ub, uint32_t ss2_ub, uint32_t s2_delta_ub1, uint32_t s2_delta_ub2, uint32_t gamma_ub) {
        AscendC::LocalTensor<uint8_t> s1_partial_ub_addr = Ub(addrUB[s1_partial_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> h2_nd_ub_addr = Ub(addrUB[h2_nd_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> ss2_ub_addr = Ub(addrUB[ss2_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> s2_delta_ub1_addr = Ub(addrUB[s2_delta_ub1]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> s2_delta_ub2_addr = Ub(addrUB[s2_delta_ub2]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gamma_ub]*ub_addr_unit);

        asc_vf_call<ChunkKda32HNzToNdVf<T>>((__ubuf__ T *)ss2_ub_addr.GetPhyAddr(), (__ubuf__ T *)h2_nd_ub_addr.GetPhyAddr());
        this->template vec_iter_half<0,1>((__ubuf__ void *)ss2_ub_addr.GetPhyAddr(), (__ubuf__ void *)s2_delta_ub1_addr.GetPhyAddr(), (__ubuf__ void *)s2_delta_ub2_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr());
    }

    __aicore__ inline void vec_iter_final2(int loop_id, uint32_t s1_ub, uint32_t s1_partial_ub, uint32_t s2_delta_ub3, uint32_t s2_delta_ub4, uint32_t gamma_ub) {
        const uint32_t s1_ub_auto_unroll_id_1 = s1_ub;
        const uint32_t score_delta_b_ub3 = s2_delta_ub3;
        const uint32_t score_delta_b_ub4 = s2_delta_ub4;
        {

		AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gamma_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> s_ub_addr = Ub(addrUB[s1_partial_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> score_delta_a_ub_addr = Ub(addrUB[score_delta_b_ub3]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> score_delta_b_ub_addr = Ub(addrUB[score_delta_b_ub4]*ub_addr_unit);

		this->template vec_iter_half<1,1>((__ubuf__ void *)s_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_a_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_b_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr());
	
        }
    }

    __aicore__ inline void ub_to_gm_qg(int loop_id, uint32_t qg_nd_ub) {
        this->template ExportVector<false>(loop_id, qg_nd_ub, qg_gm, key_dim);
    }

    __aicore__ inline void ub_to_gm_kg(int loop_id, uint32_t kg_nd_ub) {
        this->template ExportVector<false>(loop_id, kg_nd_ub, kg_gm, key_dim);
    }

    __aicore__ inline void ub_to_gm_gk(int loop_id, uint32_t gk_nd_ub) {
        this->template ExportGate<false>(loop_id, gk_nd_ub);
    }

    __aicore__ inline void ub_to_l1_qdkd(int loop_id, uint32_t qd, uint32_t kd, uint32_t kd2, uint32_t qd2, uint32_t qd_ub, uint32_t kd_ub, uint32_t kd2_ub, uint32_t qd2_ub) {
        const uint32_t qplus = qd;
        const uint32_t kplus = kd;
        const uint32_t kplusb = kd2;
        const uint32_t qplusb = qd2;
        const uint32_t qplus_ub = qd_ub;
        const uint32_t kplus_ub = kd_ub;
        const uint32_t kplusb_ub = kd2_ub;
        const uint32_t qplusb_ub = qd2_ub;
        {

		AscendC::LocalTensor<uint8_t> qplus_ub_addr = Ub(addrUB[qplus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> qplusb_ub_addr = Ub(addrUB[qplusb_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kplus_ub_addr = Ub(addrUB[kplus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kplusb_ub_addr = Ub(addrUB[kplusb_ub]*ub_addr_unit);

		AscendC::LocalTensor<uint8_t> qd_addr = L1b(addrL1[qplus]*l1_addr_unit + chunk_size*key_dim*sizeof(T)*subid);
		AscendC::LocalTensor<uint8_t> qd2_addr = L1b(addrL1[qplusb]*l1_addr_unit + chunk_half_rows*key_dim*sizeof(T)*subid);
		AscendC::LocalTensor<uint8_t> kd_addr = L1b(addrL1[kplus]*l1_addr_unit + chunk_size*key_dim*sizeof(T)*subid);
		AscendC::LocalTensor<uint8_t> kd2_addr = L1b(addrL1[kplusb]*l1_addr_unit + chunk_half_rows*key_dim*sizeof(T)*subid);

		this->template ub_l1_src_strided_nz<chunk_size, key_dim, sizeof(T)>(qplus_ub_addr, qd_addr);
		this->template ub_l1_src_strided_nz<chunk_half_rows, key_dim, sizeof(T)>(qplusb_ub_addr, qd2_addr);
		this->template ub_l1_src_strided_nz<chunk_size, key_dim, sizeof(T)>(kplus_ub_addr, kd_addr);
		this->template ub_l1_src_strided_nz<chunk_half_rows, key_dim, sizeof(T)>(kplusb_ub_addr, kd2_addr);
	
        }
    }

    __aicore__ inline void ub_to_l1_kikr(int loop_id, uint32_t ki, uint32_t kr, uint32_t gamma, uint32_t beta, uint32_t ki_ub, uint32_t kr_ub, uint32_t gamma_pre_ub, uint32_t beta_ub) {
        const uint32_t kminus = ki;
        const uint32_t kres = kr;
        const uint32_t kminus_ub = ki_ub;
        const uint32_t kres_ub = kr_ub;
        const uint32_t gate_pre_ub = gamma_pre_ub;
        {

		AscendC::LocalTensor<uint8_t> kminus_ub_addr = Ub(addrUB[kminus_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> kres_ub_addr = Ub(addrUB[kres_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gate_pre_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> beta_ub_addr = Ub(addrUB[beta_ub]*ub_addr_unit);

		AscendC::LocalTensor<uint8_t> ki_addr = L1b(addrL1[kminus]*l1_addr_unit + chunk_size*key_dim*sizeof(T)*subid);
		AscendC::LocalTensor<uint8_t> kr_addr = L1b(addrL1[kres]*l1_addr_unit + chunk_size*key_dim*sizeof(T)*subid);
		AscendC::LocalTensor<uint8_t> gamma_addr = L1b(addrL1[gamma]*l1_addr_unit + key_dim*sizeof(float)*subid);
		AscendC::LocalTensor<uint8_t> beta_addr = L1b(addrL1[beta]*l1_addr_unit + chunk_size*sizeof(float)*subid);

		this->template ub_l1_src_strided_nz<chunk_size, key_dim, sizeof(T)>(kminus_ub_addr, ki_addr);
		this->template ub_l1_src_strided_nz<chunk_size, key_dim, sizeof(T)>(kres_ub_addr, kr_addr);
		this->template ub_l1_single<1, key_dim, sizeof(float)>(gamma_ub_addr, gamma_addr);
		this->template ub_l1_single<1, chunk_size, sizeof(float)>(beta_ub_addr, beta_addr);
	
        }
    }

    __aicore__ inline void ub_to_l1_mm(int loop_id, uint32_t mm, uint32_t m_nz_ub) {
        AscendC::LocalTensor<uint8_t> m_nz_ub_addr = Ub(addrUB[m_nz_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> mm_addr = L1b(addrL1[mm]*l1_addr_unit + chunk_size*chunk_size*sizeof(T)*subid);
        this->template ub_l1_single<chunk_size, chunk_size, sizeof(T)>(m_nz_ub_addr, mm_addr);
    }

    __aicore__ inline void ub_to_l1_mqk(int loop_id, uint32_t mqk, uint32_t mqk_nz_ub) {
        AscendC::LocalTensor<uint8_t> mqk_nz_ub_addr = Ub(addrUB[mqk_nz_ub]*ub_addr_unit);
        AscendC::LocalTensor<uint8_t> mqk_addr = L1b(addrL1[mqk]*l1_addr_unit + chunk_size*chunk_size*sizeof(T)*subid);
        this->template ub_l1_single<chunk_size, chunk_size, sizeof(T)>(mqk_nz_ub_addr, mqk_addr);
    }

    __aicore__ inline void ub_to_gm_akk(int loop_id, uint32_t m_nd_ub) {
        AscendC::LocalTensor<uint8_t> m_nd_ub_addr = Ub(addrUB[m_nd_ub]*ub_addr_unit);
        this->template ExportScoreNdToGm<false>(akk_gm, m_nd_ub_addr, loop_id);
    }

    __aicore__ inline void ub_to_gm_aqk(int loop_id, uint32_t mqk_nd_ub) {
        AscendC::LocalTensor<uint8_t> mqk_nd_ub_addr = Ub(addrUB[mqk_nd_ub]*ub_addr_unit);
        this->template ExportScoreNdToGm<false>(aqk_gm, mqk_nd_ub_addr, loop_id);
    }

    __aicore__ inline void ub_to_l1_s1(int loop_id, uint32_t s1, uint32_t ss1_ub, uint32_t s1_ub) {
        {

		AscendC::LocalTensor<uint8_t> s1_ub_addr = Ub(addrUB[s1_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> s1_addr = L1b(addrL1[s1]*l1_addr_unit + state_k_half*fractal_len*sizeof(T)*subid);

		this->template ub_l1_dst_strided_nz<state_k_half, value_dim, sizeof(T)>(s1_ub_addr, s1_addr);
	
        }
    }

    __aicore__ inline void ub_to_l1_v_kds1(int loop_id, uint32_t v_kds1, uint32_t v_kds1_ub) {
        const uint32_t v_corr1 = v_kds1;
        const uint32_t v_corr1_ub = v_kds1_ub;
        {

		AscendC::LocalTensor<uint8_t> v_corr1_ub_addr = Ub(addrUB[v_corr1_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> v_corr1_addr = L1b(addrL1[v_corr1]*l1_addr_unit + chunk_half_rows*fractal_len*sizeof(T)*subid);

		this->template ub_l1_src_strided_dst_strided_nz<chunk_half_rows, key_dim, sizeof(T)>(v_corr1_ub_addr, v_corr1_addr);
	
        }
    }

    __aicore__ inline void ub_to_gm_h1(int loop_id, uint32_t h1_nd_ub) {
        this->template ExportH<0>(loop_id, h1_nd_ub);
    }

    __aicore__ inline void ub_to_gm_out1(int loop_id, uint32_t out1_ub) {
        {

		AscendC::LocalTensor<uint8_t> out_ub_addr = Ub(addrUB[out1_ub]*ub_addr_unit);

		// 尾块:本半 chunk 的头内行基 = chunk_size*out_cnt + chunk_half_rows*subid;只写有效行,valid_rows<=0 整块跳过
		// (本函数无旗语,跳过不影响同步配平)
		const int64_t row_base = chunk_size*(int64_t)out_cnt + chunk_half_rows*(int64_t)subid;
		int64_t valid_rows = chunk_half_rows;
		if (HasTail && has_tail_) {
			valid_rows = (int64_t)seq_len - row_base;
		}
		if (IsVarlen || out_token_major) {
			// valid_rows 可能超过 16(尾块第二组):UB 槽只有 16 行,先钳到 chunk_half_rows
			const int64_t wr = valid_rows >= chunk_half_rows ? chunk_half_rows : valid_rows;
			if (wr > 0) {
				AscendC::LocalTensor<T> src(AscendC::TPosition::VECCALC, addrUB[out1_ub]*ub_addr_unit, chunk_half_rows*value_dim);
				AscendC::DataCopyParams dp;
				dp.blockCount = (uint16_t)wr; dp.blockLen = value_dim*sizeof(T)/block_bytes;
				dp.srcStride = 0;
				dp.dstStride = (uint32_t)(hv_real - 1)*value_dim*sizeof(T)/block_bytes;
				AscendC::DataCopy(o_gm[row_base*hv_real*value_dim], src, dp);
			}
		} else if (valid_rows >= chunk_half_rows) {
			this->template ub_gm_single<chunk_half_rows, value_dim, 2>(o_gm[row_base*value_dim], (__ubuf__ void *)out_ub_addr.GetPhyAddr());
		} else if (valid_rows > 0) {
			AscendC::LocalTensor<T> src(AscendC::TPosition::VECCALC, addrUB[out1_ub]*ub_addr_unit, chunk_half_rows*value_dim);
			AscendC::DataCopy(o_gm[row_base*value_dim], src, (uint32_t)valid_rows*value_dim);
		}
    out_cnt++;
	
        }
    }

    __aicore__ inline void ub_to_l1_s2(int loop_id, uint32_t s2, uint32_t ss2_ub, uint32_t s2_ub) {
        const uint32_t s1 = s2;
        const uint32_t ss1_ub = ss2_ub;
        const uint32_t s1_ub = s2_ub;
        {

		AscendC::LocalTensor<uint8_t> s1_ub_addr = Ub(addrUB[s1_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> s1_addr = L1b(addrL1[s1]*l1_addr_unit + state_k_half*fractal_len*sizeof(T)*subid);

		this->template ub_l1_dst_strided_nz<state_k_half, value_dim, sizeof(T)>(s1_ub_addr, s1_addr);
	
        }
    }

    __aicore__ inline void ub_to_l1_v_kds2(int loop_id, uint32_t v_kds2, uint32_t v_kds2_ub) {
        const uint32_t v_corr1 = v_kds2;
        const uint32_t v_corr1_ub = v_kds2_ub;
        {

		AscendC::LocalTensor<uint8_t> v_corr1_ub_addr = Ub(addrUB[v_corr1_ub]*ub_addr_unit);
		AscendC::LocalTensor<uint8_t> v_corr1_addr = L1b(addrL1[v_corr1]*l1_addr_unit + chunk_half_rows*fractal_len*sizeof(T)*subid);

		this->template ub_l1_src_strided_dst_strided_nz<chunk_half_rows, key_dim, sizeof(T)>(v_corr1_ub_addr, v_corr1_addr);
	
        }
    }

    __aicore__ inline void ub_to_gm_h2(int loop_id, uint32_t h2_nd_ub) {
        this->template ExportH<1>(loop_id, h2_nd_ub);
    }

    __aicore__ inline void ub_to_gm_out2(int loop_id, uint32_t out2_ub) {
        const uint32_t out1_ub = out2_ub;
        {

		AscendC::LocalTensor<uint8_t> out_ub_addr = Ub(addrUB[out1_ub]*ub_addr_unit);

		// 尾块:本半 chunk 的头内行基 = chunk_size*out_cnt + chunk_half_rows*subid;只写有效行,valid_rows<=0 整块跳过
		// (本函数无旗语,跳过不影响同步配平)
		const int64_t row_base = chunk_size*(int64_t)out_cnt + chunk_half_rows*(int64_t)subid;
		int64_t valid_rows = chunk_half_rows;
		if (HasTail && has_tail_) {
			valid_rows = (int64_t)seq_len - row_base;
		}
		if (IsVarlen || out_token_major) {
			// valid_rows 可能超过 16(尾块第二组):UB 槽只有 16 行,先钳到 chunk_half_rows
			const int64_t wr = valid_rows >= chunk_half_rows ? chunk_half_rows : valid_rows;
			if (wr > 0) {
				AscendC::LocalTensor<T> src(AscendC::TPosition::VECCALC, addrUB[out1_ub]*ub_addr_unit, chunk_half_rows*value_dim);
				AscendC::DataCopyParams dp;
				dp.blockCount = (uint16_t)wr; dp.blockLen = value_dim*sizeof(T)/block_bytes;
				dp.srcStride = 0;
				dp.dstStride = (uint32_t)(hv_real - 1)*value_dim*sizeof(T)/block_bytes;
				AscendC::DataCopy(o_gm[row_base*hv_real*value_dim], src, dp);
			}
		} else if (valid_rows >= chunk_half_rows) {
			this->template ub_gm_single<chunk_half_rows, value_dim, 2>(o_gm[row_base*value_dim], (__ubuf__ void *)out_ub_addr.GetPhyAddr());
		} else if (valid_rows > 0) {
			AscendC::LocalTensor<T> src(AscendC::TPosition::VECCALC, addrUB[out1_ub]*ub_addr_unit, chunk_half_rows*value_dim);
			AscendC::DataCopy(o_gm[row_base*value_dim], src, (uint32_t)valid_rows*value_dim);
		}
    out_cnt++;
	
        }
    }

    template <bool STEADY>
    __aicore__ inline void RunPipelineStages(int iter, int groupCount) {
            // Single-group initialization is paired on AIC and AIV.
            if (!STEADY && groupCount == 1 && iter == 0) {
                syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(gamma);
                syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(kd2);
                syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(ki);
                syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(s1);
            }

			 AscendC::Mutex::Lock<PIPE_V>(kn_ub);
			 AscendC::Mutex::Lock<PIPE_V>(qd_ub);
			 AscendC::Mutex::Lock<PIPE_V>(gk_nd_ub);
			 AscendC::Mutex::Lock<PIPE_V>(kg_nd_ub);
			 AscendC::Mutex::Lock<PIPE_V>(qg_nd_ub);
			 AscendC::Mutex::Lock<PIPE_V>(gg_ub);
			 AscendC::Mutex::Lock<PIPE_V>(ki_ub);
			 AscendC::Mutex::Lock<PIPE_V>(qd2_ub);
			 AscendC::Mutex::Lock<PIPE_V>(gamma2_pre_ub);
			 AscendC::Mutex::Lock<PIPE_V>(kd_ub);
			 AscendC::Mutex::Lock<PIPE_V>(qn_ub);
			 AscendC::Mutex::Lock<PIPE_V>(kr_ub);
			 AscendC::Mutex::Lock<PIPE_V>(kd2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  vec_prepare_qdkd_kikr(iter - 1, qd_ub, kd_ub, kd2_ub, qd2_ub, ki_ub, kr_ub, gamma_pre_ub, qg_nd_ub, kg_nd_ub, gk_nd_ub, qn_ub, kn_ub, gg_ub, gamma2_pre_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(kd2_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(ki_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(gg_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(gamma_pre_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(kds1_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(gk_nd_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(qdki_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(kg_nd_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(qd_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(kr_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(qg_nd_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(kn_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(qd2_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(qn_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(kd_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toMTE3_L1Release>(s1);
			 AscendC::Mutex::Lock<PIPE_MTE3>(s1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_l1_s1(iter - 1, s1, ss1_ub, s1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(s1);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(ss1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toMTE3_L1Release>(beta);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toMTE3_L1Release>(kr);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toMTE3_L1Release>(gamma);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toMTE3_L1Release>(ki);
			 AscendC::Mutex::Lock<PIPE_MTE3>(ki_ub);
			 AscendC::Mutex::Lock<PIPE_MTE3>(beta_ub);
			 AscendC::Mutex::Lock<PIPE_MTE3>(gamma_pre_ub);
			 AscendC::Mutex::Lock<PIPE_MTE3>(kr_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_l1_kikr(iter - 1, ki, kr, gamma, beta, ki_ub, kr_ub, gamma_pre_ub, beta_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(gamma);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(ki);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(kr);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(gamma_pre_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(beta);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(kr_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(ki_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(beta_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toMTE3_L1Release>(qd);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toMTE3_L1Release>(qd2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toMTE3_L1Release>(kd);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toMTE3_L1Release>(kd2);
			 AscendC::Mutex::Lock<PIPE_MTE3>(qd_ub);
			 AscendC::Mutex::Lock<PIPE_MTE3>(qd2_ub);
			 AscendC::Mutex::Lock<PIPE_MTE3>(kd_ub);
			 AscendC::Mutex::Lock<PIPE_MTE3>(kd2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_l1_qdkd(iter - 1, qd, kd, kd2, qd2, qd_ub, kd_ub, kd2_ub, qd2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE1toV_UBReady>(beta2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(qd2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE1toV_UBReady>(gamma_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(kd2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(qd);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(kd);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(kd_ub);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(beta);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toFIX_UBRelease>(out1_ub);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  if (groupCount != 1) { syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(gamma); }
			 AscendC::Mutex::Unlock<PIPE_MTE3>(qd_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(qd2_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(kd2_ub);
			 AscendC::Mutex::Lock<PIPE_MTE3>(qg_nd_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_gm_qg(iter - 1, qg_nd_ub);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  if (groupCount != 1) { syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(kd2); }
			 AscendC::Mutex::Unlock<PIPE_MTE3>(qg_nd_ub);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(qd2);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  if (groupCount != 1) { syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(ki); }
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(kdki_ub);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  if (groupCount != 1) { syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(s1); }
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(qdki_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<FIXtoV_UBReady>(qdki_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<FIXtoV_UBReady>(kdki_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toV_UBReady>(beta2_ub);
			 AscendC::Mutex::Lock<PIPE_V>(mqk_nz_ub);
			 AscendC::Mutex::Lock<PIPE_V>(l_ub);
			 AscendC::Mutex::Lock<PIPE_V>(qdki_ub);
			 AscendC::Mutex::Lock<PIPE_V>(kdki_ub);
			 AscendC::Mutex::Lock<PIPE_V>(mqk_nd_ub);
			 AscendC::Mutex::Lock<PIPE_V>(beta2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  vec_tril(iter - 1, mqk_nz_ub, mqk_nd_ub, l_ub, kdki_ub, qdki_ub, beta2_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(mqk_nz_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(mqk_nd_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub4);
			 AscendC::Mutex::Unlock<PIPE_V>(beta2_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(l_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(kdki_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(qdki_ub);
			 AscendC::Mutex::Lock<PIPE_V>(m1_ub);
			 AscendC::Mutex::Lock<PIPE_V>(l_ub);
			 AscendC::Mutex::Lock<PIPE_MTE3>(mqk_nd_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  vec_tril_inv1(iter - 1, m1_ub, l_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_gm_aqk(iter - 1, mqk_nd_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(l_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(mqk_nd_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(m1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(kds1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<FIXtoV_UBReady>(kds1_ub);
			 AscendC::Mutex::Lock<PIPE_V>(kds1_ub);
			 AscendC::Mutex::Lock<PIPE_V>(v_kds1_ub);
			 AscendC::Mutex::Lock<PIPE_V>(beta2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  vec_v_kds1(iter - 1, v_kds1_ub, kds1_ub, beta2_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(v_kds1_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(beta2_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(kds1_ub);
			 AscendC::Mutex::Lock<PIPE_V>(m_nd_ub);
			 AscendC::Mutex::Lock<PIPE_V>(l_ub);
			 AscendC::Mutex::Lock<PIPE_V>(m_nz_ub);
			 AscendC::Mutex::Lock<PIPE_V>(m1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  vec_tril_inv2(iter - 1, m_nz_ub, m_nd_ub, l_ub, m1_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(m_nz_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(m_nd_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(m1_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(l_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(out2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toMTE3_L1Release>(v_kds1);
			 AscendC::Mutex::Lock<PIPE_MTE3>(v_kds1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_l1_v_kds1(iter - 1, v_kds1, v_kds1_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toMTE3_L1Release>(mm);
			 AscendC::Mutex::Lock<PIPE_MTE3>(m_nz_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_l1_mm(iter - 1, mm, m_nz_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(m_nz_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(mm);
			 AscendC::Mutex::Lock<PIPE_MTE3>(gk_nd_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_gm_gk(iter - 1, gk_nd_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toFIX_UBRelease>(kds2_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(gk_nd_ub);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toMTE3_L1Release>(mqk);
			 AscendC::Mutex::Lock<PIPE_MTE3>(mqk_nz_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_l1_mqk(iter - 1, mqk, mqk_nz_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(mqk_nz_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(mqk);
			 AscendC::Mutex::Lock<PIPE_MTE3>(kg_nd_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_gm_kg(iter - 1, kg_nd_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(kg_nd_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toV_UBReady>(gamma_ub);
			 AscendC::Mutex::Lock<PIPE_V>(h1_nd_ub);
			 AscendC::Mutex::Lock<PIPE_V>(ss1_ub);
			 AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub1);
			 AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub2);
			 AscendC::Mutex::Lock<PIPE_V>(gamma_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  vec_iter_partial1(iter - 1, s2_partial_ub, h1_nd_ub, ss1_ub, s1_delta_ub1, s1_delta_ub2, gamma_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(h1_nd_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(s2_partial_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(gamma_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub2);
			 AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<FIXtoMTE3_UBReady>(out1_ub);
			 AscendC::Mutex::Lock<PIPE_MTE3>(out1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_gm_out1(iter - 1, out1_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(out1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub4);
			 AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub);
			 AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub4);
			 AscendC::Mutex::Lock<PIPE_MTE3>(h1_nd_ub);
			 AscendC::Mutex::Lock<PIPE_V>(s1_delta_ub3);
			 AscendC::Mutex::Lock<PIPE_V>(gamma_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  vec_iter_final1(iter - 1, s2_ub, s2_partial_ub, s1_delta_ub3, s1_delta_ub4, gamma_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_gm_h1(iter - 1, h1_nd_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub1);
			 AscendC::Mutex::Unlock<PIPE_V>(gamma_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub4);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(h1_nd_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub3);
			 AscendC::Mutex::Unlock<PIPE_V>(s1_delta_ub4);
			 AscendC::Mutex::Unlock<PIPE_V>(s2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toMTE3_L1Release>(s2);
			 AscendC::Mutex::Lock<PIPE_MTE3>(s2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_l1_s2(iter - 1, s2, ss2_ub, s2_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(ss2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(s2);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(qd);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(s2);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(kd);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(kds2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<FIXtoV_UBReady>(kds2_ub);
			 AscendC::Mutex::Lock<PIPE_V>(v_kds2_ub);
			 AscendC::Mutex::Lock<PIPE_V>(kds2_ub);
			 AscendC::Mutex::Lock<PIPE_V>(beta2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  vec_v_kds2(iter - 1, v_kds2_ub, kds2_ub, beta2_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(v_kds2_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(kds2_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(beta2_ub);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<VtoMTE1_UBRelease>(beta2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<MTE1toMTE3_L1Release>(v_kds2);
			 AscendC::Mutex::Lock<PIPE_V>(qn1_ub);
			 AscendC::Mutex::Lock<PIPE_MTE3>(v_kds2_ub);
			 AscendC::Mutex::Lock<PIPE_V>(kn1_ub);
			 AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub);
			 AscendC::Mutex::Lock<PIPE_V>(gg1_ub);
			 AscendC::Mutex::Lock<PIPE_V>(beta1_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_l1_v_kds2(iter - 1, v_kds2, v_kds2_ub);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  vec_prepare_g1(iter - 0, gg1_ub, gamma1_pre_ub, beta1_ub, qn1_ub, kn1_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(qn1_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(beta1_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(gg1_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(gamma1_pre_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(v_kds2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2);
			 AscendC::Mutex::Unlock<PIPE_V>(kn1_ub);
			 AscendC::Mutex::Lock<PIPE_MTE3>(m_nd_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_gm_akk(iter - 1, m_nd_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(m_nd_ub);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(mm);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(v_kds2);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(kr);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<MTE1toMTE3_L1Release>(mqk);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub1);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub2);
			 AscendC::Mutex::Lock<PIPE_V>(ss2_ub);
			 AscendC::Mutex::Lock<PIPE_V>(gamma_ub);
			 AscendC::Mutex::Lock<PIPE_V>(h2_nd_ub);
			 AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub1);
			 AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub2);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  vec_iter_partial2(iter - 1, s1_partial_ub, h2_nd_ub, ss2_ub, s2_delta_ub1, s2_delta_ub2, gamma_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub2);
			 AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub1);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub3);
			 AscendC::Mutex::Unlock<PIPE_V>(s1_partial_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(gamma_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(h2_nd_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<FIXtoMTE3_UBReady>(out2_ub);
			 AscendC::Mutex::Lock<PIPE_MTE3>(out2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_gm_out2(iter - 1, out2_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(out2_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub4);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  syncCV.template WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub3);
			 AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub4);
			 AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub);
			 AscendC::Mutex::Lock<PIPE_V>(s2_delta_ub3);
			 AscendC::Mutex::Lock<PIPE_MTE3>(h2_nd_ub);
			 AscendC::Mutex::Lock<PIPE_V>(gamma_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  vec_iter_final2(iter - 1, s1_ub, s1_partial_ub, s2_delta_ub3, s2_delta_ub4, gamma_ub);
			if (STEADY || (iter - 1 >= 0 && iter - 1 < groupCount))  ub_to_gm_h2(iter - 1, h2_nd_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(gamma_ub);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<VtoFIX_UBRelease>(kdki_ub);
			 AscendC::Mutex::Unlock<PIPE_MTE3>(h2_nd_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub3);
			 AscendC::Mutex::Unlock<PIPE_V>(s1_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(s2_delta_ub4);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  syncCV.template SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub);
			 AscendC::Mutex::Lock<PIPE_V>(beta1_ub);
			 AscendC::Mutex::Lock<PIPE_V>(qn1_ub);
			 AscendC::Mutex::Lock<PIPE_V>(kn1_ub);
			 AscendC::Mutex::Lock<PIPE_V>(gg1_ub);
			 AscendC::Mutex::Lock<PIPE_V>(gamma1_pre_ub);
			if (STEADY || (iter - 0 >= 0 && iter - 0 < groupCount))  vec_prepare_g2(iter - 0, gg_ub, gamma2_pre_ub, qn_ub, kn_ub, beta_ub, gg1_ub, gamma1_pre_ub, beta1_ub, qn1_ub, kn1_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(kn_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(qn_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(gg_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(beta_ub);
			 AscendC::Mutex::Unlock<PIPE_V>(gamma2_pre_ub);
		
    }

    __aicore__ inline void Process(int)
    {
        const int pipelineStages = 2;
        const uint32_t task_begin = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        const uint32_t task_end = task_count ? (uint32_t)task_count : (task_begin + 1);
        const uint32_t task_step = task_count ? (uint32_t)block_num : 1;
        for (uint32_t task = task_begin; task < task_end; task += task_step) {
            this->template BindTask<IsVarlen>(task);
            if (task_empty) {
                WriteEmptyFinalState();
                continue;
            }
            const int pairGroupCount = ((int64_t)seq_len + (2 * chunk_size) - 1) / (2 * chunk_size);
            has_tail_ = (seq_len % (2 * chunk_size) != 0) ? 1 : 0;
            syncCV.Init();
#ifndef KDA_EXPORT_SYNC_ONLY
            AscendC::Mutex::Lock<PIPE_V>(s1_ub);
            if (has_istate) {
                LoadInitState((__ubuf__ void *)Ub(addrUB[s1_ub] * ub_addr_unit).GetPhyAddr());
            } else {
                InitState((__ubuf__ void *)Ub(addrUB[s1_ub] * ub_addr_unit).GetPhyAddr());
            }
            AscendC::Mutex::Unlock<PIPE_V>(s1_ub);
#endif
            for (int iter = 0; iter < pipelineStages - 1 && iter < pairGroupCount; ++iter) {
                this->template RunPipelineStages<false>(iter, pairGroupCount);
            }
            for (int iter = pipelineStages - 1; iter < pairGroupCount; ++iter) {
                this->template RunPipelineStages<true>(iter, pairGroupCount);
            }
            for (int iter = pairGroupCount; iter < pairGroupCount + pipelineStages - 1; ++iter) {
                this->template RunPipelineStages<false>(iter, pairGroupCount);
            }
            syncCV.Finalize();
#ifndef KDA_EXPORT_SYNC_ONLY
            if (out_fstate) {
                StoreFinalState((__ubuf__ void *)Ub(addrUB[s1_ub] * ub_addr_unit).GetPhyAddr());
            }
#endif
        }
    }

#endif
};
