#pragma once

#include "kernel_operator.h"
#include "kernel_tensor.h"

using namespace AscendC;
using namespace MicroAPI;

constexpr static AscendC::MicroAPI::CastTrait castTraitZero = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitOne = {
    AscendC::MicroAPI::RegLayout::ONE,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitTwo = {
    AscendC::MicroAPI::RegLayout::TWO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitThree = {
    AscendC::MicroAPI::RegLayout::THREE,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitRintZero = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitRintOne = {
    AscendC::MicroAPI::RegLayout::ONE,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitRintTwo = {
    AscendC::MicroAPI::RegLayout::TWO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitRintThree = {
    AscendC::MicroAPI::RegLayout::THREE,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::MicroAPI::CastTrait bf2fZero = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::MicroAPI::CastTrait bf2fOne = {
    AscendC::MicroAPI::RegLayout::ONE,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::MicroAPI::CastTrait f2bfZero = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::MicroAPI::CastTrait f2bfOne = {
    AscendC::MicroAPI::RegLayout::ONE,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};








class KernelExport : public Kernel<bfloat16_t>
{
public:
	SyncCV syncCV;
	__gm__ void *g_gm, *q_gm, *k_gm, *v_gm, *b_gm, *dt_gm, *tmp_gm, *o_gm, *aqk_gm, *akk_gm, *gk_gm, *qg_gm, *kg_gm, *h_gm;
	uint64_t gate_flags = 0;  // bit0: g FP32; bit1: beta FP32
	__gm__ void *a_gm;
	float a;
	uint32_t N;
	uint32_t hv_num = 96;
	uint16_t scale16;
	float scale32;
	float gate_scale;

	uint32_t coreid, subid;

	uint32_t gqkdb_cnt = 0, v_cnt = 0, out_cnt = 0;

	uint32_t arrive_cnt = 0;

	__ubuf__ void *g_ub[2], *q_ub[2], *k_ub[2], *v_ub[4], *b_ub[4], *dt_ub, *tmp_ub[2], *strict_tril_mask, *identity;

	__aicore__ inline void InitState(__ubuf__ void *s_ub)
	{
		__VEC_SCOPE__{
			MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();
			RegTensor<uint16_t> vreg;
			Duplicate(vreg, (uint16_t)0);
			for(uint16_t i = 0; i < 64; i += 4) {
				DataCopy((__ubuf__ uint16_t *)s_ub + (i + 0)*128, vreg, preg_all);
				DataCopy((__ubuf__ uint16_t *)s_ub + (i + 1)*128, vreg, preg_all);
				DataCopy((__ubuf__ uint16_t *)s_ub + (i + 2)*128, vreg, preg_all);
				DataCopy((__ubuf__ uint16_t *)s_ub + (i + 3)*128, vreg, preg_all);
			}
		}
	}

	template<uint64_t m, uint64_t n, uint64_t element_size>
	__aicore__ inline void gm_ub_single(__ubuf__ void * ub, __gm__ void * mem)
	{    
		uint64_t cfg0 = 0;
        //[3:0]: sid for out smmu - that is, smmu TLB prefetch hint, invalid for v100. Set to 0
        //[24:4]: burst number
        cfg0 += (1 << 4);
        //[45:25]: length of burst in unit of Byte
        cfg0 += ((m*n*element_size) << 25);
        //[51:46]: left padding count
		//[57:52]: right padding count
		//[58]: padding date select bit
		//[59]: reserved
        //[63:60]: L2 Cache Ctrl bit, set to 0 for now

        uint64_t cfg1 = 0; // set to 0 with only 1 burst
        //[39:0]: dst burst stride
        //[60:40]: src burst stride
        //[63:61]: reserved
		
        /*
		// SPR.PAD_VAL_OUTTOUB
		set_pad_val_outtoub(0);

		//SPR.LOOP_SIZE_OUTTOUB
        uint64_t loop_size = 0;
        //[20:0]: loop1_size, set to 1
        loop_size = 1;
        //[42:21]: loop2_size, set to 1
        loop_size += (1 << 21);
        set_loop_size_outtoub(loop_size); 
        
        //SPR.LOOP1_STRIDE_OUTTOUB, set to 0
        //[39:0]: dst loop1 stride, in unit of Byte
        //[60:40]: src loop1 stride, in unit of byte
        set_loop1_stride_outtoub(0);

        //SPR.LOOP2_STRIDE_OUTTOUB
        //[39:0]: dst loops stride, in unit of Byte
        //[60:40]: src loop2 stride, in unit of Byte
        set_loop2_stride_outtoub(0);

        //SPR.CTRL (here only consider bits for atomic operations), already set to none with set_atomic_none()
        //[8:6]: atomic operation enable bits
        //[10:9]: atomic operation type, add/max/min

        //SPR.PCIE_RD_CTRL, not set here for now, set to 0 in Init()
        //[0]: enable bit for sending request to PCIe
        //[2:1]: max burst len of single read request ctrl bit*/

        copy_gm_to_ubuf_align_v2((__ubuf__ float *)ub, (__gm__ float *)mem, cfg0, cfg1);
    }

	__aicore__ inline void Init(uint64_t N_, uint64_t scale_, uint64_t gate_scale_, __gm__ void* a_gm_, __gm__ void *g_gm_, __gm__ void *q_gm_, 
								__gm__ void *k_gm_, __gm__ void *v_gm_, __gm__ void *b_gm_, __gm__ void *dt_gm_, __gm__ void *tmp_gm_, __gm__ void *o_gm_)
	{
		coreid = get_block_idx();
        subid = get_subblockid()&1;

		N = N_;
		scale16 = (uint16_t)scale_;
		gate_scale = *((float *)(&gate_scale_));
		a_gm = a_gm_; 
		if (gate_flags & 1) {
			g_gm = (__gm__ void *)((__gm__ float *)g_gm_ + N*128*128*coreid);
		} else {
			g_gm = (__gm__ void *)((__gm__ bfloat16_t *)g_gm_ + N*128*128*coreid);
		} 
		q_gm = (__gm__ void *)((__gm__ bfloat16_t *)q_gm_ + N*128*128*coreid);
		k_gm = (__gm__ void *)((__gm__ bfloat16_t *)k_gm_ + N*128*128*coreid); 
		v_gm = (__gm__ void *)((__gm__ bfloat16_t *)v_gm_ + N*128*128*coreid); 
		if (gate_flags & 2) {
			b_gm = (__gm__ void *)((__gm__ float *)b_gm_ + N*128*coreid);
		} else {
			b_gm = (__gm__ void *)((__gm__ bfloat16_t *)b_gm_ + N*128*coreid);
		} 
		dt_gm = (__gm__ void *)((__gm__ float *)dt_gm_ + 128*coreid); 
		tmp_gm = (__gm__ void *)((__gm__ bfloat16_t *)tmp_gm_ + N*128*128*coreid); 
		o_gm = (__gm__ void *)((__gm__ bfloat16_t *)o_gm_ + 128*coreid);
		a = *((__gm__ float *)a_gm + coreid);
		a = -a;

		uint64_t addr = 368*512; 
		q_ub[0] = (__ubuf__ void *)get_imm(addr); addr += 16*512; 
		q_ub[1] = (__ubuf__ void *)get_imm(addr); addr += 16*512 + 256; 
		g_ub[0] = (__ubuf__ void *)get_imm(addr); addr += 16*512; 
		g_ub[1] = (__ubuf__ void *)get_imm(addr); addr += 16*512; 
		k_ub[0] = (__ubuf__ void *)get_imm(addr); addr += 16*512; 
		k_ub[1] = (__ubuf__ void *)get_imm(addr); addr += 16*512; 
		v_ub[0] = (__ubuf__ void *)get_imm(addr); addr += 8*512; 
		v_ub[1] = (__ubuf__ void *)get_imm(addr); addr += 8*512; 
		v_ub[2] = (__ubuf__ void *)get_imm(addr); addr += 8*512; 
		v_ub[3] = (__ubuf__ void *)get_imm(addr); addr += 8*512; 
		b_ub[0] = (__ubuf__ void *)get_imm(addr); addr += 256; 
		b_ub[1] = (__ubuf__ void *)get_imm(addr); addr += 256; 
		b_ub[2] = (__ubuf__ void *)get_imm(addr); addr += 256; 
		b_ub[3] = (__ubuf__ void *)get_imm(addr); addr += 256; 
		dt_ub = (__ubuf__ void *)get_imm(addr); addr += 1*512; 
		tmp_ub[0] = (__ubuf__ void *)get_imm(addr); addr += 5*512; 
		tmp_ub[1] = (__ubuf__ void *)get_imm(addr); addr += 5*512; 

		strict_tril_mask = (__ubuf__ void *)((__ubuf__ uint8_t *)tmp_ub[0] + 3*512);
		identity = (__ubuf__ void *)((__ubuf__ uint8_t *)tmp_ub[1] + 3*512);

		for(int i = 0; i < 16; i ++) {
			((__ubuf__ float *)identity)[i*16 + i] = (float)1.0;
			((__ubuf__ float *)strict_tril_mask)[i*16 + i] = (float)0.0;
			for(int j = 0; j < i; j ++) {
				((__ubuf__ float *)strict_tril_mask)[i*16 + j] = (float)1.0;
				((__ubuf__ float *)identity)[i*16 + j] = (float)0.0;
			}
			for(int j = i + 1; j < 16; j ++) {
				((__ubuf__ float *)strict_tril_mask)[i*16 + j] = (float)0.0;
				((__ubuf__ float *)identity)[i*16 + j] = (float)0.0;
			}
		}

		// UB2GM Init
		//SPR.LOOP_SIZE_UBTOOUT
        uint64_t loop_size = 0;
        //[20:0]: loop1_size, set to 1
        loop_size = 1;
        //[42:21]: loop2_size, set to 1
        loop_size += (1 << 21);
        set_loop_size_ubtoout(loop_size); 
        
        //SPR.LOOP1_STRIDE_UBTOOUT, set to 0
        //[39:0]: dst loop1 stride, in unit of Byte
        //[60:40]: src loop1 stride, in unit of byte
        set_loop1_stride_ubtoout(0);

        //SPR.LOOP2_STRIDE_UBTOOUT
        //[39:0]: dst loops stride, in unit of Byte
        //[60:40]: src loop2 stride, in unit of Byte
        set_loop2_stride_ubtoout(0);

		// GM2UB Init
		// SPR.PAD_VAL_OUTTOUB
		set_pad_val_outtoub(0);

		//SPR.LOOP_SIZE_OUTTOUB
        //loop_size = 0;
        //[20:0]: loop1_size, set to 1
        loop_size = 1;
        //[42:21]: loop2_size, set to 1
        loop_size += (1 << 21);
        set_loop_size_outtoub(loop_size); 
        
        //SPR.LOOP1_STRIDE_OUTTOUB, set to 0
        //[39:0]: dst loop1 stride, in unit of Byte
        //[60:40]: src loop1 stride, in unit of byte
        set_loop1_stride_outtoub(0);

        //SPR.LOOP2_STRIDE_OUTTOUB
        //[39:0]: dst loops stride, in unit of Byte
        //[60:40]: src loop2 stride, in unit of Byte
        set_loop2_stride_outtoub(0);

		//set SPR
        set_atomic_none();
        set_pcie_wr_ctrl(0);
		set_pcie_rd_ctrl(0);

		gm_ub_single<1, 128, 4>(dt_ub, dt_gm);
	}

	template<uint32_t id, bool gate_f32, bool beta_f32>
	__aicore__ inline void vec_prepare_g3(__ubuf__ void *gg1_ub, __ubuf__ void *gamma_ub, __ubuf__ void *beta_ub, __ubuf__ void *qq2_ub, __ubuf__ void *kk2_ub)
	{
		// if(gqkdb_cnt == 0) {
		// 	for(int i = 0; i < 2; i ++) {
		// 		wait_flag(PIPE_V, PIPE_MTE2, i);
				
		// 		gm_ub_single<32, 128, 2>(g_ub[id], (__gm__ void *)((__gm__ bfloat16_t *)g_gm + 64*128*gqkdb_cnt + 32*128*subid));
		// 		gm_ub_single<32, 128, 2>(q_ub[id], (__gm__ void *)((__gm__ bfloat16_t *)q_gm + 64*128*gqkdb_cnt + 32*128*subid));
		// 		gm_ub_single<32, 128, 2>(k_ub[id], (__gm__ void *)((__gm__ bfloat16_t *)k_gm + 64*128*gqkdb_cnt + 32*128*subid));
		// 		gm_ub_single<1, 32, 2>(b_ub[id], (__gm__ void *)((__gm__ bfloat16_t *)b_gm + 1*64*gqkdb_cnt + 1*32*subid));
		// 		gm_ub_single<1, 32, 4>(dt_ub[id], (__gm__ void *)((__gm__ float *)dt_gm + 1*64*gqkdb_cnt + 1*32*subid));

		// 		gqkdb_cnt ++;
				
		// 		set_flag(PIPE_MTE2, PIPE_V, i);
		// 	}
		// }

		wait_flag(PIPE_V, PIPE_MTE2, id);
				
		if constexpr (gate_f32) {
			gm_ub_single<16, 128, 4>(g_ub[id], (__gm__ void *)((__gm__ float *)g_gm + 64*128*gqkdb_cnt + 32*128*subid));
			gm_ub_single<16, 128, 4>((__ubuf__ void *)((__ubuf__ uint8_t *)gg1_ub + 16*512), (__gm__ void *)((__gm__ float *)g_gm + 64*128*gqkdb_cnt + 32*128*subid + 16*128));
		} else {
			gm_ub_single<32, 128, 2>(g_ub[id], (__gm__ void *)((__gm__ bfloat16_t *)g_gm + 64*128*gqkdb_cnt + 32*128*subid));
		}
		gm_ub_single<32, 128, 2>(q_ub[id], (__gm__ void *)((__gm__ bfloat16_t *)q_gm + 64*128*gqkdb_cnt + 32*128*subid));
		gm_ub_single<32, 128, 2>(k_ub[id], (__gm__ void *)((__gm__ bfloat16_t *)k_gm + 64*128*gqkdb_cnt + 32*128*subid));
		if constexpr (beta_f32) {
			gm_ub_single<1, 32, 4>(b_ub[id], (__gm__ void *)((__gm__ float *)b_gm + 1*64*gqkdb_cnt + 1*32*subid));
		} else {
			gm_ub_single<1, 32, 2>(b_ub[id], (__gm__ void *)((__gm__ bfloat16_t *)b_gm + 1*64*gqkdb_cnt + 1*32*subid));
		}
		//gm_ub_single<1, 32, 4>(dt_ub[id], (__gm__ void *)((__gm__ float *)dt_gm + 1*64*gqkdb_cnt + 1*32*subid));

		gqkdb_cnt ++;
		
		set_flag(PIPE_MTE2, PIPE_V, id);
		
		wait_flag(PIPE_MTE2, PIPE_V, id);

		// // debug
		// pipe_barrier(PIPE_ALL);
		// if(id == 0 && subid == 0) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<32,128,2>(tmp_gm, k_ub[id]);
		// 	ub_gm_single<1,32,4>(tmp_gm, dt_ub[id]);
		// }
		// pipe_barrier(PIPE_ALL);

		__ubuf__ float *q_sq_sum = (__ubuf__ float *)tmp_ub[id];
		__ubuf__ float *k_sq_sum = (__ubuf__ float *)tmp_ub[id] + 64;
		__ubuf__ float *q_sq_sum2 = (__ubuf__ float *)tmp_ub[id];
		__ubuf__ float *k_sq_sum2 = (__ubuf__ float *)tmp_ub[id] + 64;
		__VEC_SCOPE__{
			MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();

			{
				RegTensor<float> vreg_scale, vreg_gamma1, vreg_gamma2, vreg_dt1, vreg_dt2;

				UnalignReg ureg_q, ureg_k;

				Duplicate(vreg_scale, gate_scale);

				Duplicate(vreg_gamma1, (float)0.0);
				Duplicate(vreg_gamma2, (float)0.0);

				DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_dt1, vreg_dt2, (__ubuf__ float *)dt_ub);

				uint16_t offset_id = 0;
				
				for(uint16_t i = 0; i < 8; i ++) {
					RegTensor<bfloat16_t> vreg_g1, vreg_g2, vreg_q1, vreg_q2, vreg_k1, vreg_k2;
					RegTensor<float> vreg_gg1, vreg_gg2, vreg_gg3, vreg_gg4, 
									vreg_qq1, vreg_qq2, vreg_qq3, vreg_qq4, vreg_kk1, vreg_kk2, vreg_kk3, vreg_kk4;
					// DataCopy<bfloat16_t, LoadDist::DIST_DINTLV_B16>(vreg_g1, vreg_g2, (__ubuf__ bfloat16_t *)g_ub[id] + i*256 + offset_id*16*128*2);
					if constexpr (gate_f32) {
						DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_gg1, vreg_gg2, (__ubuf__ float *)(offset_id == 0 ? g_ub[id] : (__ubuf__ void *)((__ubuf__ uint8_t *)gg1_ub + 16*512)) + i*256);
						DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_gg3, vreg_gg4, (__ubuf__ float *)(offset_id == 0 ? g_ub[id] : (__ubuf__ void *)((__ubuf__ uint8_t *)gg1_ub + 16*512)) + i*256 + 128);
					} else {
						DataCopy(vreg_g1, (__ubuf__ bfloat16_t *)g_ub[id] + i*256 + offset_id*16*128);
						DataCopy(vreg_g2, (__ubuf__ bfloat16_t *)g_ub[id] + i*256 + offset_id*16*128 + 128);
					}
					// DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_dt1, (__ubuf__ float *)dt_ub[id] + i*2 + offset_id*16*4);
					// DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_dt2, (__ubuf__ float *)dt_ub[id] + i*2 + offset_id*16*4 + 1);
					// DataCopy<bfloat16_t, LoadDist::DIST_DINTLV_B16>(vreg_q1, vreg_q2, (__ubuf__ bfloat16_t *)q_ub[id] + i*256 + offset_id*16*128*2);
					// DataCopy<bfloat16_t, LoadDist::DIST_DINTLV_B16>(vreg_k1, vreg_k2, (__ubuf__ bfloat16_t *)k_ub[id] + i*256 + offset_id*16*128*2);
					DataCopy(vreg_q1, (__ubuf__ bfloat16_t *)q_ub[id] + i*256 + offset_id*16*128);
					DataCopy(vreg_q2, (__ubuf__ bfloat16_t *)q_ub[id] + i*256 + offset_id*16*128 + 128);
					DataCopy(vreg_k1, (__ubuf__ bfloat16_t *)k_ub[id] + i*256 + offset_id*16*128);
					DataCopy(vreg_k2, (__ubuf__ bfloat16_t *)k_ub[id] + i*256 + offset_id*16*128 + 128);

					if constexpr (!gate_f32) {
						Cast<float, bfloat16_t, f2bfZero>(vreg_gg1, vreg_g1, preg_all);
						Cast<float, bfloat16_t, f2bfOne>(vreg_gg2, vreg_g1, preg_all);
						Cast<float, bfloat16_t, f2bfZero>(vreg_gg3, vreg_g2, preg_all);
						Cast<float, bfloat16_t, f2bfOne>(vreg_gg4, vreg_g2, preg_all);
					}

					Cast<float, bfloat16_t, f2bfZero>(vreg_qq1, vreg_q1, preg_all);
					Cast<float, bfloat16_t, f2bfOne>(vreg_qq2, vreg_q1, preg_all);
					Cast<float, bfloat16_t, f2bfZero>(vreg_qq3, vreg_q2, preg_all);
					Cast<float, bfloat16_t, f2bfOne>(vreg_qq4, vreg_q2, preg_all);

					DataCopy((__ubuf__ float*)q_ub[id] + i*128 + offset_id*16*64, vreg_qq1, preg_all);
					DataCopy((__ubuf__ float*)q_ub[id] + i*128 + offset_id*16*64 + 64, vreg_qq3, preg_all);
					DataCopy((__ubuf__ float*)qq2_ub + i*128 + offset_id*16*64, vreg_qq2, preg_all);
					DataCopy((__ubuf__ float*)qq2_ub + i*128 + offset_id*16*64 + 64, vreg_qq4, preg_all);

					Cast<float, bfloat16_t, f2bfZero>(vreg_kk1, vreg_k1, preg_all);
					Cast<float, bfloat16_t, f2bfOne>(vreg_kk2, vreg_k1, preg_all);
					Cast<float, bfloat16_t, f2bfZero>(vreg_kk3, vreg_k2, preg_all);
					Cast<float, bfloat16_t, f2bfOne>(vreg_kk4, vreg_k2, preg_all);

					DataCopy((__ubuf__ float*)k_ub[id] + i*128 + offset_id*16*64, vreg_kk1, preg_all);
					DataCopy((__ubuf__ float*)k_ub[id] + i*128 + offset_id*16*64 + 64, vreg_kk3, preg_all);
					DataCopy((__ubuf__ float*)kk2_ub + i*128 + offset_id*16*64, vreg_kk2, preg_all);
					DataCopy((__ubuf__ float*)kk2_ub + i*128 + offset_id*16*64 + 64, vreg_kk4, preg_all);

					Add(vreg_gg1, vreg_gg1, vreg_dt1, preg_all);
					Add(vreg_gg2, vreg_gg2, vreg_dt2, preg_all);
					Add(vreg_gg3, vreg_gg3, vreg_dt1, preg_all);
					Add(vreg_gg4, vreg_gg4, vreg_dt2, preg_all);

					Mul(vreg_qq1, vreg_qq1, vreg_qq1, preg_all);
					Mul(vreg_qq2, vreg_qq2, vreg_qq2, preg_all);
					Mul(vreg_qq3, vreg_qq3, vreg_qq3, preg_all);
					Mul(vreg_qq4, vreg_qq4, vreg_qq4, preg_all);

					Muls(vreg_gg1, vreg_gg1, a, preg_all);
					Muls(vreg_gg2, vreg_gg2, a, preg_all);
					Muls(vreg_gg3, vreg_gg3, a, preg_all);
					Muls(vreg_gg4, vreg_gg4, a, preg_all);
					
					Exp(vreg_gg1, vreg_gg1, preg_all);
					Exp(vreg_gg2, vreg_gg2, preg_all);
					Exp(vreg_gg3, vreg_gg3, preg_all);
					Exp(vreg_gg4, vreg_gg4, preg_all);

					Mul(vreg_kk1, vreg_kk1, vreg_kk1, preg_all);
					Mul(vreg_kk2, vreg_kk2, vreg_kk2, preg_all);
					Mul(vreg_kk3, vreg_kk3, vreg_kk3, preg_all);
					Mul(vreg_kk4, vreg_kk4, vreg_kk4, preg_all);

					Adds(vreg_gg1, vreg_gg1, (float)1.0, preg_all);
					Adds(vreg_gg2, vreg_gg2, (float)1.0, preg_all);
					Adds(vreg_gg3, vreg_gg3, (float)1.0, preg_all);
					Adds(vreg_gg4, vreg_gg4, (float)1.0, preg_all);

					Div(vreg_gg1, vreg_scale, vreg_gg1, preg_all);
					Div(vreg_gg2, vreg_scale, vreg_gg2, preg_all);
					Div(vreg_gg3, vreg_scale, vreg_gg3, preg_all);
					Div(vreg_gg4, vreg_scale, vreg_gg4, preg_all);

					Add(vreg_qq1, vreg_qq1, vreg_qq2, preg_all);
					ReduceSum(vreg_qq1, vreg_qq1, preg_all);
					Add(vreg_qq3, vreg_qq3, vreg_qq4, preg_all);
					ReduceSum(vreg_qq3, vreg_qq3, preg_all);

					DataCopy((__ubuf__ float *)g_ub[id] + i*128 + offset_id*8*128, vreg_gg1, preg_all);
					DataCopy((__ubuf__ float *)g_ub[id] + i*128 + offset_id*8*128 + 64, vreg_gg3, preg_all);
					DataCopy((__ubuf__ float *)gg1_ub + i*128 + offset_id*8*128, vreg_gg2, preg_all);
					DataCopy((__ubuf__ float *)gg1_ub + i*128 + offset_id*8*128 + 64, vreg_gg4, preg_all);

					Add(vreg_kk1, vreg_kk1, vreg_kk2, preg_all);
					ReduceSum(vreg_kk1, vreg_kk1, preg_all);
					Add(vreg_kk3, vreg_kk3, vreg_kk4, preg_all);
					ReduceSum(vreg_kk3, vreg_kk3, preg_all);

					DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)q_sq_sum, vreg_qq1, ureg_q, 1);
					DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)k_sq_sum, vreg_kk1, ureg_k, 1);
					DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)q_sq_sum, vreg_qq3, ureg_q, 1);
					DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)k_sq_sum, vreg_kk3, ureg_k, 1);

					Add(vreg_gg1, vreg_gg1, vreg_gg3, preg_all);
					Add(vreg_gg2, vreg_gg2, vreg_gg4, preg_all);
					Add(vreg_gamma1, vreg_gamma1, vreg_gg1, preg_all);
					Add(vreg_gamma2, vreg_gamma2, vreg_gg2, preg_all);

				}

				DataCopy((__ubuf__ float *)tmp_ub[id] + 128, vreg_gamma1, preg_all);
				DataCopy((__ubuf__ float *)tmp_ub[id] + 128 + 64, vreg_gamma2, preg_all);

				// vstas(ureg_q, (__ubuf__ float *&)q_sq_sum, 0, POST_UPDATE);
				// vstas(ureg_k, (__ubuf__ float *&)k_sq_sum, 0, POST_UPDATE);

				offset_id = 1;
				
				for(uint16_t i = 0; i < 8; i ++) {
					RegTensor<bfloat16_t> vreg_g1, vreg_g2, vreg_q1, vreg_q2, vreg_k1, vreg_k2;
					RegTensor<float> vreg_gg1, vreg_gg2, vreg_gg3, vreg_gg4, 
									vreg_qq1, vreg_qq2, vreg_qq3, vreg_qq4, vreg_kk1, vreg_kk2, vreg_kk3, vreg_kk4;
					// DataCopy<bfloat16_t, LoadDist::DIST_DINTLV_B16>(vreg_g1, vreg_g2, (__ubuf__ bfloat16_t *)g_ub[id] + i*256 + offset_id*16*128*2);
					if constexpr (gate_f32) {
						DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_gg1, vreg_gg2, (__ubuf__ float *)(offset_id == 0 ? g_ub[id] : (__ubuf__ void *)((__ubuf__ uint8_t *)gg1_ub + 16*512)) + i*256);
						DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_gg3, vreg_gg4, (__ubuf__ float *)(offset_id == 0 ? g_ub[id] : (__ubuf__ void *)((__ubuf__ uint8_t *)gg1_ub + 16*512)) + i*256 + 128);
					} else {
						DataCopy(vreg_g1, (__ubuf__ bfloat16_t *)g_ub[id] + i*256 + offset_id*16*128);
						DataCopy(vreg_g2, (__ubuf__ bfloat16_t *)g_ub[id] + i*256 + offset_id*16*128 + 128);
					}
					// DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_dt1, (__ubuf__ float *)dt_ub[id] + i*2 + offset_id*16);
					// DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_dt2, (__ubuf__ float *)dt_ub[id] + i*2 + offset_id*16 + 1);
					// DataCopy<bfloat16_t, LoadDist::DIST_DINTLV_B16>(vreg_q1, vreg_q2, (__ubuf__ bfloat16_t *)q_ub[id] + i*256 + offset_id*16*128*2);
					// DataCopy<bfloat16_t, LoadDist::DIST_DINTLV_B16>(vreg_k1, vreg_k2, (__ubuf__ bfloat16_t *)k_ub[id] + i*256 + offset_id*16*128*2);
					DataCopy(vreg_q1, (__ubuf__ bfloat16_t *)q_ub[id] + i*256 + offset_id*16*128);
					DataCopy(vreg_q2, (__ubuf__ bfloat16_t *)q_ub[id] + i*256 + offset_id*16*128 + 128);
					DataCopy(vreg_k1, (__ubuf__ bfloat16_t *)k_ub[id] + i*256 + offset_id*16*128);
					DataCopy(vreg_k2, (__ubuf__ bfloat16_t *)k_ub[id] + i*256 + offset_id*16*128 + 128);

					if constexpr (!gate_f32) {
						Cast<float, bfloat16_t, f2bfZero>(vreg_gg1, vreg_g1, preg_all);
						Cast<float, bfloat16_t, f2bfOne>(vreg_gg2, vreg_g1, preg_all);
						Cast<float, bfloat16_t, f2bfZero>(vreg_gg3, vreg_g2, preg_all);
						Cast<float, bfloat16_t, f2bfOne>(vreg_gg4, vreg_g2, preg_all);
					}

					Cast<float, bfloat16_t, f2bfZero>(vreg_qq1, vreg_q1, preg_all);
					Cast<float, bfloat16_t, f2bfOne>(vreg_qq2, vreg_q1, preg_all);
					Cast<float, bfloat16_t, f2bfZero>(vreg_qq3, vreg_q2, preg_all);
					Cast<float, bfloat16_t, f2bfOne>(vreg_qq4, vreg_q2, preg_all);

					DataCopy((__ubuf__ float*)q_ub[id] + i*128 + offset_id*16*64, vreg_qq1, preg_all);
					DataCopy((__ubuf__ float*)q_ub[id] + i*128 + offset_id*16*64 + 64, vreg_qq3, preg_all);
					DataCopy((__ubuf__ float*)qq2_ub + i*128 + offset_id*16*64, vreg_qq2, preg_all);
					DataCopy((__ubuf__ float*)qq2_ub + i*128 + offset_id*16*64 + 64, vreg_qq4, preg_all);

					Cast<float, bfloat16_t, f2bfZero>(vreg_kk1, vreg_k1, preg_all);
					Cast<float, bfloat16_t, f2bfOne>(vreg_kk2, vreg_k1, preg_all);
					Cast<float, bfloat16_t, f2bfZero>(vreg_kk3, vreg_k2, preg_all);
					Cast<float, bfloat16_t, f2bfOne>(vreg_kk4, vreg_k2, preg_all);

					DataCopy((__ubuf__ float*)k_ub[id] + i*128 + offset_id*16*64, vreg_kk1, preg_all);
					DataCopy((__ubuf__ float*)k_ub[id] + i*128 + offset_id*16*64 + 64, vreg_kk3, preg_all);
					DataCopy((__ubuf__ float*)kk2_ub + i*128 + offset_id*16*64, vreg_kk2, preg_all);
					DataCopy((__ubuf__ float*)kk2_ub + i*128 + offset_id*16*64 + 64, vreg_kk4, preg_all);

					Add(vreg_gg1, vreg_gg1, vreg_dt1, preg_all);
					Add(vreg_gg2, vreg_gg2, vreg_dt2, preg_all);
					Add(vreg_gg3, vreg_gg3, vreg_dt1, preg_all);
					Add(vreg_gg4, vreg_gg4, vreg_dt2, preg_all);

					Mul(vreg_qq1, vreg_qq1, vreg_qq1, preg_all);
					Mul(vreg_qq2, vreg_qq2, vreg_qq2, preg_all);
					Mul(vreg_qq3, vreg_qq3, vreg_qq3, preg_all);
					Mul(vreg_qq4, vreg_qq4, vreg_qq4, preg_all);

					Muls(vreg_gg1, vreg_gg1, a, preg_all);
					Muls(vreg_gg2, vreg_gg2, a, preg_all);
					Muls(vreg_gg3, vreg_gg3, a, preg_all);
					Muls(vreg_gg4, vreg_gg4, a, preg_all);
					
					Exp(vreg_gg1, vreg_gg1, preg_all);
					Exp(vreg_gg2, vreg_gg2, preg_all);
					Exp(vreg_gg3, vreg_gg3, preg_all);
					Exp(vreg_gg4, vreg_gg4, preg_all);

					Mul(vreg_kk1, vreg_kk1, vreg_kk1, preg_all);
					Mul(vreg_kk2, vreg_kk2, vreg_kk2, preg_all);
					Mul(vreg_kk3, vreg_kk3, vreg_kk3, preg_all);
					Mul(vreg_kk4, vreg_kk4, vreg_kk4, preg_all);

					Adds(vreg_gg1, vreg_gg1, (float)1.0, preg_all);
					Adds(vreg_gg2, vreg_gg2, (float)1.0, preg_all);
					Adds(vreg_gg3, vreg_gg3, (float)1.0, preg_all);
					Adds(vreg_gg4, vreg_gg4, (float)1.0, preg_all);

					Div(vreg_gg1, vreg_scale, vreg_gg1, preg_all);
					Div(vreg_gg2, vreg_scale, vreg_gg2, preg_all);
					Div(vreg_gg3, vreg_scale, vreg_gg3, preg_all);
					Div(vreg_gg4, vreg_scale, vreg_gg4, preg_all);

					Add(vreg_qq1, vreg_qq1, vreg_qq2, preg_all);
					ReduceSum(vreg_qq1, vreg_qq1, preg_all);
					Add(vreg_qq3, vreg_qq3, vreg_qq4, preg_all);
					ReduceSum(vreg_qq3, vreg_qq3, preg_all);

					DataCopy((__ubuf__ float *)g_ub[id] + i*128 + offset_id*8*128, vreg_gg1, preg_all);
					DataCopy((__ubuf__ float *)g_ub[id] + i*128 + offset_id*8*128 + 64, vreg_gg3, preg_all);
					DataCopy((__ubuf__ float *)gg1_ub + i*128 + offset_id*8*128, vreg_gg2, preg_all);
					DataCopy((__ubuf__ float *)gg1_ub + i*128 + offset_id*8*128 + 64, vreg_gg4, preg_all);

					Add(vreg_kk1, vreg_kk1, vreg_kk2, preg_all);
					ReduceSum(vreg_kk1, vreg_kk1, preg_all);
					Add(vreg_kk3, vreg_kk3, vreg_kk4, preg_all);
					ReduceSum(vreg_kk3, vreg_kk3, preg_all);

					DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)q_sq_sum, vreg_qq1, ureg_q, 1);
					DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)k_sq_sum, vreg_kk1, ureg_k, 1);
					DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)q_sq_sum, vreg_qq3, ureg_q, 1);
					DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)k_sq_sum, vreg_kk3, ureg_k, 1);

					Add(vreg_gg1, vreg_gg1, vreg_gg3, preg_all);
					Add(vreg_gg2, vreg_gg2, vreg_gg4, preg_all);
					Add(vreg_gamma1, vreg_gamma1, vreg_gg1, preg_all);
					Add(vreg_gamma2, vreg_gamma2, vreg_gg2, preg_all);

				}

				DataCopy((__ubuf__ float *)gamma_ub, vreg_gamma1, preg_all);
				DataCopy((__ubuf__ float *)gamma_ub + 64, vreg_gamma2, preg_all);

				vstas(ureg_q, (__ubuf__ float *&)q_sq_sum, 0, POST_UPDATE);
				vstas(ureg_k, (__ubuf__ float *&)k_sq_sum, 0, POST_UPDATE);

				{
					RegTensor<float> vreg_qsum, vreg_ksum, vreg_bb, vreg_ones, vreg_zeros;
					Duplicate(vreg_ones, (float)1.0);
					Duplicate(vreg_zeros, (float)0.0);
					if constexpr (beta_f32) {
						DataCopy(vreg_bb, (__ubuf__ float *)b_ub[id]);
					} else {
						DataCopy<uint16_t, LoadDist::DIST_US_B16>((RegTensor<uint16_t> &)vreg_bb, (__ubuf__ uint16_t *)b_ub[id]);
						ShiftLefts((RegTensor<uint32_t> &)vreg_bb, (RegTensor<uint32_t> &)vreg_bb, (int16_t)16, preg_all);
					}
					FusedExpSub(vreg_bb, vreg_zeros, vreg_bb, preg_all);
					Adds(vreg_bb, vreg_bb, (float)1.0, preg_all);
					Div(vreg_bb, vreg_ones, vreg_bb, preg_all);

					LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
					DataCopy((__ubuf__ float *)beta_ub, vreg_bb, preg_all);
					DataCopy(vreg_qsum, (__ubuf__ float *)q_sq_sum2);
					DataCopy(vreg_ksum, (__ubuf__ float *)k_sq_sum2);
					Sqrt(vreg_qsum, vreg_qsum, preg_all);
					Sqrt(vreg_ksum, vreg_ksum, preg_all);
					Div(vreg_qsum, vreg_ones, vreg_qsum, preg_all);
					Div(vreg_ksum, vreg_ones, vreg_ksum, preg_all);
					DataCopy((__ubuf__ float *)q_sq_sum2, vreg_qsum, preg_all);
					DataCopy((__ubuf__ float *)k_sq_sum2, vreg_ksum, preg_all);
					LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
				}

				for(uint16_t i = 0; i < 16; i ++) {
					RegTensor<float> vreg_kk1, vreg_kk2, vreg_kk3, vreg_kk4, vreg_qq1, vreg_qq2, vreg_qq3, vreg_qq4;
					RegTensor<float> vreg_kn1, vreg_kn2, vreg_qn1, vreg_qn2;
					//DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_qq1, vreg_qq2, (__ubuf__ float *)q_ub[id] + i*128);
					DataCopy(vreg_qq1, (__ubuf__ float *)q_ub[id] + i*128);
					DataCopy(vreg_qq3, (__ubuf__ float *)q_ub[id] + i*128 + 64);
					DataCopy(vreg_qq2, (__ubuf__ float *)qq2_ub + i*128);
					DataCopy(vreg_qq4, (__ubuf__ float *)qq2_ub + i*128 + 64);
					//DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_qq3, vreg_qq4, (__ubuf__ float *)qq2_ub + i*128);
					//DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_kk1, vreg_kk2, (__ubuf__ float *)k_ub[id] + i*128);
					DataCopy(vreg_kk1, (__ubuf__ float *)k_ub[id] + i*128);
					DataCopy(vreg_kk3, (__ubuf__ float *)k_ub[id] + i*128 + 64);
					DataCopy(vreg_kk2, (__ubuf__ float *)kk2_ub + i*128);
					DataCopy(vreg_kk4, (__ubuf__ float *)kk2_ub + i*128 + 64);
					//DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_kk3, vreg_kk4, (__ubuf__ float *)kk2_ub + i*128);

					DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_qn1, (__ubuf__ float *)q_sq_sum2 + i*2);
					DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_qn2, (__ubuf__ float *)q_sq_sum2 + i*2 + 1);
					DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_kn1, (__ubuf__ float *)k_sq_sum2 + i*2);
					DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_kn2, (__ubuf__ float *)k_sq_sum2 + i*2 + 1);

					Mul(vreg_qq1, vreg_qq1, vreg_qn1, preg_all);
					Mul(vreg_qq2, vreg_qq2, vreg_qn1, preg_all);
					Mul(vreg_qq3, vreg_qq3, vreg_qn2, preg_all);
					Mul(vreg_qq4, vreg_qq4, vreg_qn2, preg_all);

					Mul(vreg_kk1, vreg_kk1, vreg_kn1, preg_all);
					Mul(vreg_kk2, vreg_kk2, vreg_kn1, preg_all);
					Mul(vreg_kk3, vreg_kk3, vreg_kn2, preg_all);
					Mul(vreg_kk4, vreg_kk4, vreg_kn2, preg_all);

					Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_qq1, vreg_qq1, preg_all);
					Cast<bfloat16_t, float, f2bfOne >((RegTensor<bfloat16_t> &)vreg_qq2, vreg_qq2, preg_all);
					Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_qq3, vreg_qq3, preg_all);
					Cast<bfloat16_t, float, f2bfOne >((RegTensor<bfloat16_t> &)vreg_qq4, vreg_qq4, preg_all);

					Or((RegTensor<uint16_t>&)vreg_qq1, (RegTensor<uint16_t>&)vreg_qq1, (RegTensor<uint16_t>&)vreg_qq2, preg_all);
					Or((RegTensor<uint16_t>&)vreg_qq3, (RegTensor<uint16_t>&)vreg_qq3, (RegTensor<uint16_t>&)vreg_qq4, preg_all);

					Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_kk1, vreg_kk1, preg_all);
					Cast<bfloat16_t, float, f2bfOne >((RegTensor<bfloat16_t> &)vreg_kk2, vreg_kk2, preg_all);
					Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_kk3, vreg_kk3, preg_all);
					Cast<bfloat16_t, float, f2bfOne >((RegTensor<bfloat16_t> &)vreg_kk4, vreg_kk4, preg_all);

					Or((RegTensor<uint16_t>&)vreg_kk1, (RegTensor<uint16_t>&)vreg_kk1, (RegTensor<uint16_t>&)vreg_kk2, preg_all);
					Or((RegTensor<uint16_t>&)vreg_kk3, (RegTensor<uint16_t>&)vreg_kk3, (RegTensor<uint16_t>&)vreg_kk4, preg_all);

					DataCopy((__ubuf__ bfloat16_t *)q_ub[id] + i*256, (RegTensor<bfloat16_t> &)vreg_qq1, preg_all);
					DataCopy((__ubuf__ bfloat16_t *)q_ub[id] + i*256 + 128, (RegTensor<bfloat16_t> &)vreg_qq3, preg_all);
					DataCopy((__ubuf__ bfloat16_t *)k_ub[id] + i*256, (RegTensor<bfloat16_t> &)vreg_kk1, preg_all);
					DataCopy((__ubuf__ bfloat16_t *)k_ub[id] + i*256 + 128, (RegTensor<bfloat16_t> &)vreg_kk3, preg_all);
				}
			}
		}
		// // debug
		// pipe_barrier(PIPE_ALL);
		// if(id == 0 && subid == 0) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<32,128,2>(tmp_gm, k_ub[id]);
		// 	ub_gm_single<32,64,4>(tmp_gm, gg1_ub);
		// 	//ub_gm_single<1,32,4>(tmp_gm, dt_ub[id]);
		// }
		// pipe_barrier(PIPE_ALL);
	}

	template<uint32_t id>
	__aicore__ inline void vec_prepare_qdkd_kikr(__ubuf__ void *qd_ub, __ubuf__ void *qd2_ub, __ubuf__ void *kd_ub, __ubuf__ void *kd2_ub, 
											__ubuf__ void *ki_ub, __ubuf__ void *kr_ub, __ubuf__ void *gg_ub, __ubuf__ void *gamma_ub, __ubuf__ void *gk_nd_ub, __ubuf__ void *qg_nd_ub, __ubuf__ void *kg_nd_ub) 
	{
		bfloat16_t scale = (bfloat16_t)1.0;

		__VEC_SCOPE__{
			RegTensor<bfloat16_t> vreg_scale16;
			RegTensor<float> vreg_gs1, vreg_gs2, vreg_gss3, vreg_gss4, vreg_ngs1_exp, vreg_ngs2_exp, vreg_ngss3_exp, vreg_ngss4_exp;
			RegTensor<float> vreg_gamma_exp1, vreg_gamma_exp2, vreg_zero;
			RegTensor<float> vreg_kg_last1, vreg_kg_last2;

			MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();

			Duplicate(vreg_zero, (float)0.0);
			Duplicate((RegTensor<uint16_t> &)vreg_scale16, (uint16_t)scale16);
			Duplicate(vreg_gs1, (float)0.0);
			Duplicate(vreg_gs2, (float)0.0);
			Duplicate(vreg_gss3, (float)0.0);
			Duplicate(vreg_gss4, (float)0.0);

			{
				RegTensor<float> vreg_gs3, vreg_gs4; 
				DataCopy(vreg_gs3, (__ubuf__ float *)tmp_ub[id] + 128);
				DataCopy(vreg_gs4, (__ubuf__ float *)tmp_ub[id] + 128 + 64);
				Exp(vreg_gamma_exp1, vreg_gs3, preg_all);
				Exp(vreg_gamma_exp2, vreg_gs4, preg_all);
				Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_gamma_exp1, vreg_gamma_exp1, preg_all);
				Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_gamma_exp2, vreg_gamma_exp2, preg_all);
				Or((RegTensor<uint16_t> &)vreg_gamma_exp1, (RegTensor<uint16_t> &)vreg_gamma_exp1, (RegTensor<uint16_t> &)vreg_gamma_exp2, preg_all);

				RegTensor<float> vreg_gamma_exp3;
				DataCopy(vreg_gamma_exp2, (__ubuf__ float *)gamma_ub);
				DataCopy(vreg_gamma_exp3, (__ubuf__ float *)gamma_ub + 64);

				// Preserve the complete chunk gamma2 before the native exp overwrite.
				DataCopy(vreg_kg_last1, (__ubuf__ float *)gamma_ub);
				DataCopy(vreg_kg_last2, (__ubuf__ float *)gamma_ub + 64);

				Exp(vreg_ngss3_exp, vreg_gamma_exp2, preg_all);
				Exp(vreg_ngss4_exp, vreg_gamma_exp3, preg_all);
				Interleave((RegTensor<uint32_t> &)vreg_ngss3_exp, (RegTensor<uint32_t> &)vreg_ngss4_exp, (RegTensor<uint32_t> &)vreg_ngss3_exp, (RegTensor<uint32_t> &)vreg_ngss4_exp);

				DataCopy((__ubuf__ float *)gamma_ub, vreg_ngss3_exp, preg_all);
				DataCopy((__ubuf__ float *)gamma_ub + 64, vreg_ngss4_exp, preg_all);

				FusedExpSub(vreg_gamma_exp2, vreg_gamma_exp2, vreg_gs3, preg_all);
				FusedExpSub(vreg_gamma_exp3, vreg_gamma_exp3, vreg_gs4, preg_all);
				Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_gamma_exp2, vreg_gamma_exp2, preg_all);
				Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_gamma_exp3, vreg_gamma_exp3, preg_all);
				Or((RegTensor<uint16_t> &)vreg_gamma_exp2, (RegTensor<uint16_t> &)vreg_gamma_exp2, (RegTensor<uint16_t> &)vreg_gamma_exp3, preg_all);

			}

			for(uint16_t i = 0; i < 16; i ++) {
				RegTensor<bfloat16_t> vreg_kk1, vreg_kk2, vreg_qq1, vreg_qq2;
				RegTensor<float> vreg_gg1, vreg_gg2, vreg_gg3, vreg_gg4;
				RegTensor<bfloat16_t> vreg_kkk, vreg_qqq;
				RegTensor<float> vreg_gs1_exp, vreg_gs2_exp, vreg_gss3_exp, vreg_gss4_exp;
				DataCopy(vreg_qq1, (__ubuf__ bfloat16_t *)q_ub[id] + i*128);
				DataCopy(vreg_kk1, (__ubuf__ bfloat16_t *)k_ub[id] + i*128);
				//DataCopy(vreg_qq2, (__ubuf__ bfloat16_t *)q_ub[id] + i*128*2 + 128);
				DataCopy(vreg_qq2, (__ubuf__ bfloat16_t *)q_ub[id] + i*128 + 16*128);
				DataCopy(vreg_kk2, (__ubuf__ bfloat16_t *)k_ub[id] + i*128 + 16*128);
				//DataCopy(vreg_qq4, (__ubuf__ bfloat16_t *)q_ub[id] + i*128*2 + 16*128 + 128);

				Mul((RegTensor<bfloat16_t> &)vreg_qq1, (RegTensor<bfloat16_t> &)vreg_qq1, vreg_scale16, preg_all);
				Mul((RegTensor<bfloat16_t> &)vreg_qq2, (RegTensor<bfloat16_t> &)vreg_qq2, vreg_scale16, preg_all);

				DataCopy(vreg_gg1, (__ubuf__ float *)g_ub[id] + i*64);
				DataCopy(vreg_gg2, (__ubuf__ float *)gg_ub + i*64);
				DataCopy(vreg_gg3, (__ubuf__ float *)g_ub[id] + i*64 + 16*64);
				DataCopy(vreg_gg4, (__ubuf__ float *)gg_ub + i*64 + 16*64);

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

				// ki kr
				Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_ngs1_exp, vreg_ngs1_exp, preg_all);
				Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_ngs2_exp, vreg_ngs2_exp, preg_all);
				Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_ngss3_exp, vreg_ngss3_exp, preg_all);
				Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_ngss4_exp, vreg_ngss4_exp, preg_all);

				Or((RegTensor<uint16_t> &)vreg_ngs1_exp, (RegTensor<uint16_t> &)vreg_ngs1_exp, (RegTensor<uint16_t> &)vreg_ngs2_exp, preg_all);
				Or((RegTensor<uint16_t> &)vreg_ngss3_exp, (RegTensor<uint16_t> &)vreg_ngss3_exp, (RegTensor<uint16_t> &)vreg_ngss4_exp, preg_all);

				// ki
				Mul((RegTensor<bfloat16_t> &)vreg_gg1, (RegTensor<bfloat16_t> &)vreg_kk1, (RegTensor<bfloat16_t> &)vreg_ngs1_exp, preg_all);
				Mul((RegTensor<bfloat16_t> &)vreg_gg2, (RegTensor<bfloat16_t> &)vreg_kk2, (RegTensor<bfloat16_t> &)vreg_ngss3_exp, preg_all);

				// kr
				Mul((RegTensor<bfloat16_t> &)vreg_gg3, (RegTensor<bfloat16_t> &)vreg_gg1, (RegTensor<bfloat16_t> &)vreg_gamma_exp1, preg_all);
				Mul((RegTensor<bfloat16_t> &)vreg_gg4, (RegTensor<bfloat16_t> &)vreg_gg2, (RegTensor<bfloat16_t> &)vreg_gamma_exp2, preg_all);
				Mul((RegTensor<bfloat16_t> &)vreg_gg3, (RegTensor<bfloat16_t> &)vreg_gg3, (RegTensor<bfloat16_t> &)vreg_gamma_exp2, preg_all);

				DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ bfloat16_t *)ki_ub + i*16, (RegTensor<bfloat16_t> &)vreg_gg1, 33, preg_all);
				DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ bfloat16_t *)ki_ub + i*16 + 16*16, (RegTensor<bfloat16_t> &)vreg_gg2, 33, preg_all);

				DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ bfloat16_t *)kr_ub + i*16, (RegTensor<bfloat16_t> &)vreg_gg3, 33, preg_all);
				DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ bfloat16_t *)kr_ub + i*16 + 16*16, (RegTensor<bfloat16_t> &)vreg_gg4, 33, preg_all);
				
				// kd qd
				Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_gs1_exp, vreg_gs1_exp, preg_all);
				Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_gs2_exp, vreg_gs2_exp, preg_all);
				// Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_gs3, vreg_gs3, preg_all);
				// Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_gs4, vreg_gs4, preg_all);
				Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_gss3_exp, vreg_gss3_exp, preg_all);
				Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_gss4_exp, vreg_gss4_exp, preg_all);

				Or((RegTensor<uint16_t> &)vreg_gs1_exp, (RegTensor<uint16_t> &)vreg_gs1_exp, (RegTensor<uint16_t> &)vreg_gs2_exp, preg_all);
				// DeInterleave((RegTensor<uint16_t> &)vreg_gs3, (RegTensor<uint16_t> &)vreg_gs4, (RegTensor<uint16_t> &)vreg_gs3, (RegTensor<uint16_t> &)vreg_gs4);
				Or((RegTensor<uint16_t> &)vreg_gss3_exp, (RegTensor<uint16_t> &)vreg_gss3_exp, (RegTensor<uint16_t> &)vreg_gss4_exp, preg_all);

				// Public qg is scaled: q_hat * exp(cumulative natural-log gate) * public scale.
				RegTensor<bfloat16_t> vreg_qg1, vreg_qg2;
				DataCopy(vreg_qg1, (__ubuf__ bfloat16_t *)q_ub[id] + i*128);
				DataCopy(vreg_qg2, (__ubuf__ bfloat16_t *)q_ub[id] + i*128 + 16*128);
				Mul(vreg_qg1, vreg_qg1, (RegTensor<bfloat16_t> &)vreg_gs1_exp, preg_all);
				Mul(vreg_qg2, vreg_qg2, (RegTensor<bfloat16_t> &)vreg_gss3_exp, preg_all);
				Mul(vreg_qg2, vreg_qg2, (RegTensor<bfloat16_t> &)vreg_gamma_exp1, preg_all);
				Mul(vreg_qg1, vreg_qg1, vreg_scale16, preg_all);
				Mul(vreg_qg2, vreg_qg2, vreg_scale16, preg_all);
				DataCopy((__ubuf__ bfloat16_t *)qg_nd_ub + i*128, vreg_qg1, preg_all);
				DataCopy((__ubuf__ bfloat16_t *)qg_nd_ub + (i + 16)*128, vreg_qg2, preg_all);

				// Public kg: k_hat * exp(last gate - cumulative gate).
				RegTensor<float> vreg_kg1, vreg_kg2, vreg_kg_base1, vreg_kg_base2;
				FusedExpSub(vreg_kg1, vreg_kg_last1, vreg_gs1, preg_all);
				FusedExpSub(vreg_kg2, vreg_kg_last2, vreg_gs2, preg_all);
				Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_kg1, vreg_kg1, preg_all);
				Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_kg2, vreg_kg2, preg_all);
				Or((RegTensor<uint16_t> &)vreg_kg1, (RegTensor<uint16_t> &)vreg_kg1, (RegTensor<uint16_t> &)vreg_kg2, preg_all);
				DataCopy(vreg_qg1, (__ubuf__ bfloat16_t *)k_ub[id] + i*128);
				Mul(vreg_qg1, vreg_qg1, (RegTensor<bfloat16_t> &)vreg_kg1, preg_all);
				DataCopy((__ubuf__ bfloat16_t *)kg_nd_ub + i*128, vreg_qg1, preg_all);
				DataCopy(vreg_kg_base1, (__ubuf__ float *)tmp_ub[id] + 128);
				DataCopy(vreg_kg_base2, (__ubuf__ float *)tmp_ub[id] + 128 + 64);
				Sub(vreg_kg_base1, vreg_kg_last1, vreg_kg_base1, preg_all);
				Sub(vreg_kg_base2, vreg_kg_last2, vreg_kg_base2, preg_all);
				FusedExpSub(vreg_kg1, vreg_kg_base1, vreg_gss3, preg_all);
				FusedExpSub(vreg_kg2, vreg_kg_base2, vreg_gss4, preg_all);
				Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_kg1, vreg_kg1, preg_all);
				Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_kg2, vreg_kg2, preg_all);
				Or((RegTensor<uint16_t> &)vreg_kg1, (RegTensor<uint16_t> &)vreg_kg1, (RegTensor<uint16_t> &)vreg_kg2, preg_all);
				DataCopy(vreg_qg2, (__ubuf__ bfloat16_t *)k_ub[id] + i*128 + 16*128);
				Mul(vreg_qg2, vreg_qg2, (RegTensor<bfloat16_t> &)vreg_kg1, preg_all);
				DataCopy((__ubuf__ bfloat16_t *)kg_nd_ub + (i + 16)*128, vreg_qg2, preg_all);

				Mul((RegTensor<bfloat16_t> &)vreg_kk1, (RegTensor<bfloat16_t> &)vreg_kk1, (RegTensor<bfloat16_t> &)vreg_gs1_exp, preg_all);
				Mul((RegTensor<bfloat16_t> &)vreg_qq1, (RegTensor<bfloat16_t> &)vreg_qq1, (RegTensor<bfloat16_t> &)vreg_gs1_exp, preg_all);
				// Mul((RegTensor<bfloat16_t> &)vreg_qq1, (RegTensor<bfloat16_t> &)vreg_qq1, (RegTensor<bfloat16_t> &)vreg_scale16, preg_all);
				Mul((RegTensor<bfloat16_t> &)vreg_kkk, (RegTensor<bfloat16_t> &)vreg_kk2, (RegTensor<bfloat16_t> &)vreg_gss3_exp, preg_all);
				Mul((RegTensor<bfloat16_t> &)vreg_qqq, (RegTensor<bfloat16_t> &)vreg_qq2, (RegTensor<bfloat16_t> &)vreg_gss3_exp, preg_all);
				// Mul((RegTensor<bfloat16_t> &)vreg_qqq, (RegTensor<bfloat16_t> &)vreg_qqq, (RegTensor<bfloat16_t> &)vreg_scale16, preg_all);
				Mul((RegTensor<bfloat16_t> &)vreg_kk2, (RegTensor<bfloat16_t> &)vreg_kkk, (RegTensor<bfloat16_t> &)vreg_gamma_exp1, preg_all);
				Mul((RegTensor<bfloat16_t> &)vreg_qq2, (RegTensor<bfloat16_t> &)vreg_qqq, (RegTensor<bfloat16_t> &)vreg_gamma_exp1, preg_all);

				DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ bfloat16_t *)kd_ub + i*16, (RegTensor<bfloat16_t> &)vreg_kk1, 33, preg_all);
				DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ bfloat16_t *)qd_ub + i*16, (RegTensor<bfloat16_t> &)vreg_qq1, 33, preg_all);
				DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ bfloat16_t *)kd_ub + i*16 + 16*16, (RegTensor<bfloat16_t> &)vreg_kk2, 33, preg_all);
				DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ bfloat16_t *)qd_ub + i*16 + 16*16, (RegTensor<bfloat16_t> &)vreg_qq2, 33, preg_all);
				DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ bfloat16_t *)kd2_ub + i*16, (RegTensor<bfloat16_t> &)vreg_kkk, 17, preg_all);
				DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ bfloat16_t *)qd2_ub + i*16, (RegTensor<bfloat16_t> &)vreg_qqq, 17, preg_all);

					// Public gk: cumulative natural-log gate converted to log2 units.
					constexpr float log2e = 1.44269504088896340736f;
					RegTensor<float> vreg_gs3, vreg_gs4;
					DataCopy(vreg_gs3, (__ubuf__ float *)tmp_ub[id] + 128);
					DataCopy(vreg_gs4, (__ubuf__ float *)tmp_ub[id] + 128 + 64);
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
					DataCopy((__ubuf__ float *)gk_nd_ub + i*128, vreg_gg3, preg_all);
					DataCopy((__ubuf__ float *)gk_nd_ub + i*128 + 64, vreg_gg4, preg_all);
					DataCopy((__ubuf__ float *)gk_nd_ub + (i + 16)*128, vreg_gg1, preg_all);
					DataCopy((__ubuf__ float *)gk_nd_ub + (i + 16)*128 + 64, vreg_gg2, preg_all);

			}
		}

		set_flag(PIPE_V, PIPE_MTE2, id);

		// // debug
		// pipe_barrier(PIPE_ALL);
		// if(subid == 1 && arrive_cnt == 0) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<32,128,2>(tmp_gm, k_ub[id]);
		// 	ub_gm_single<33,128,2>(tmp_gm, ki_ub);
		// 	//ub_gm_single<1,32,4>(tmp_gm, dt_ub[id]);
		// }
		// arrive_cnt ++;
		// pipe_barrier(PIPE_ALL);
		
		
		// if(gqkdb_cnt < N*2) {
		// 	wait_flag(PIPE_V, PIPE_MTE2, id);
			
		// 	gm_ub_single<32, 128, 2>(g_ub[id], (__gm__ void *)((__gm__ bfloat16_t *)g_gm + 64*128*gqkdb_cnt + 32*128*subid));
		// 	gm_ub_single<32, 128, 2>(q_ub[id], (__gm__ void *)((__gm__ bfloat16_t *)q_gm + 64*128*gqkdb_cnt + 32*128*subid));
		// 	gm_ub_single<32, 128, 2>(k_ub[id], (__gm__ void *)((__gm__ bfloat16_t *)k_gm + 64*128*gqkdb_cnt + 32*128*subid));
		// 	gm_ub_single<1, 32, 2>(b_ub[id], (__gm__ void *)((__gm__ bfloat16_t *)b_gm + 1*64*gqkdb_cnt + 1*32*subid));
		// 	gm_ub_single<1, 32, 4>(dt_ub[id], (__gm__ void *)((__gm__ float *)dt_gm + 1*64*gqkdb_cnt + 1*32*subid));

		// 	gqkdb_cnt ++;
			
		// 	set_flag(PIPE_MTE2, PIPE_V, id);
		// }

	}

	template<uint16_t unroll_id, uint16_t iter_id>
	__aicore__ inline void vec_v_kds(__ubuf__ void *v_kds_ub, __ubuf__ void *kds_ub, __ubuf__ void *beta_ub)
	{
		uint16_t vid = unroll_id*2 + iter_id;

		// if(v_cnt == 0) {
		// 	for(int i = 0; i < 4; i ++){
		// 		wait_flag(PIPE_V, PIPE_MTE2, 2 + i);

		// 		gm_ub_single<16, 128, 2>(v_ub[vid], (__gm__ void *)((__gm__ bfloat16_t *)k_gm + 32*128*v_cnt + 16*128*subid));
		// 		v_cnt ++;

		// 		set_flag(PIPE_MTE2, PIPE_V, 2 + i);
		// 	}
		// }
		wait_flag(PIPE_V, PIPE_MTE2, vid + 2);

		gm_ub_single<16, 128, 2>(v_ub[vid], (__gm__ void *)((__gm__ bfloat16_t *)v_gm + 32*128*v_cnt + 16*128*subid));
		v_cnt ++;

		set_flag(PIPE_MTE2, PIPE_V, vid + 2);

		wait_flag(PIPE_MTE2, PIPE_V, vid + 2);

		// // debug
		// pipe_barrier(PIPE_ALL);
		// //for(volatile int i = 0; i < 1000*1000*100; i ++);
		// if(subid == 1 && arrive_cnt == 1) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<16,128,2>(tmp_gm, v_ub[vid]);
		// 	ub_gm_single<16,128,2>(tmp_gm, kds_ub);
		// }
		// arrive_cnt ++;
		// pipe_barrier(PIPE_ALL);

		__VEC_SCOPE__{
			MaskReg preg_all = CreateMask<uint8_t, MaskPattern::ALL>();
			if constexpr (iter_id == 0) {
				RegTensor<float> vreg_b32;
				RegTensor<bfloat16_t> vreg_b16;
				DataCopy(vreg_b32, (__ubuf__ float *)beta_ub);
				Cast<bfloat16_t, float, f2bfZero>(vreg_b16, vreg_b32, preg_all);
				//DataCopy((__ubuf__ bfloat16_t *)beta_ub, vreg_b16, preg_all);
				DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)beta_ub, (RegTensor<uint32_t> &)vreg_b16, preg_all);
				LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
			}	
			for(uint16_t i = 0; i < 8; i ++) {
				RegTensor<bfloat16_t> vreg_beta1, vreg_beta2, vreg_v1, vreg_v2, vreg_kds1, vreg_kds2, vreg_v_kds1, vreg_v_kds2;
				DataCopy(vreg_kds1, (__ubuf__ bfloat16_t *)kds_ub + i*256 + 0);
				DataCopy(vreg_kds2, (__ubuf__ bfloat16_t *)kds_ub + i*256 + 128);
				DataCopy(vreg_v1, (__ubuf__ bfloat16_t *)v_ub[vid] + i*256 + 0);
				DataCopy(vreg_v2, (__ubuf__ bfloat16_t *)v_ub[vid] + i*256 + 128);
				Sub(vreg_v_kds1, vreg_v1, vreg_kds1, preg_all);
				Sub(vreg_v_kds2, vreg_v2, vreg_kds2, preg_all);
				DataCopy<bfloat16_t, LoadDist::DIST_BRC_B16>(vreg_beta1, (__ubuf__ bfloat16_t *)beta_ub + i*2 + 0 + iter_id*32 + subid*16);
				DataCopy<bfloat16_t, LoadDist::DIST_BRC_B16>(vreg_beta2, (__ubuf__ bfloat16_t *)beta_ub + i*2 + 1 + iter_id*32 + subid*16);
				Mul(vreg_v_kds1, vreg_v_kds1, vreg_beta1, preg_all);
				Mul(vreg_v_kds2, vreg_v_kds2, vreg_beta2, preg_all);
				DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ bfloat16_t *)v_kds_ub + i*32, (RegTensor<bfloat16_t> &)vreg_v_kds1, 17, preg_all);
				DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ bfloat16_t *)v_kds_ub + i*32 + 16, (RegTensor<bfloat16_t> &)vreg_v_kds2, 17, preg_all);
			}
		}
		set_flag(PIPE_V, PIPE_MTE2, vid + 2);

		// // debug
		// pipe_barrier(PIPE_ALL);
		// //for(volatile int i = 0; i < 1000*1000*100; i ++);
		// if(subid == 1 && arrive_cnt == 1) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	ub_gm_single<16,128,2>(tmp_gm, v_ub[vid]);
		// 	//ub_gm_single<16,128,2>(tmp_gm, kds_ub);
		// }
		// arrive_cnt ++;
		// pipe_barrier(PIPE_ALL);

		// // debug
		// pipe_barrier(PIPE_ALL);
		// //for(volatile int i = 0; i < 1000*1000*100; i ++);
		// if(subid == 0 && arrive_cnt == 1) {
		// 	// for(int i = 0; i < 32*128; i ++) ((__ubuf__ uint16_t *)(g_ub[id]))[i] = 0;
		// 	//ub_gm_single<32,128,2>(tmp_gm, k_ub[id]);
		// 	ub_gm_single<17,128,2>(tmp_gm, v_kds_ub);
		// 	//ub_gm_single<1,32,4>(tmp_gm, dt_ub[id]);
		// }
		// arrive_cnt ++;
		// pipe_barrier(PIPE_ALL);

		// if(v_cnt < N*4) {
		// 	wait_flag(PIPE_V, PIPE_MTE2, vid + 2);

		// 	gm_ub_single<16, 128, 2>(v_ub[vid], (__gm__ void *)((__gm__ bfloat16_t *)k_gm + 32*128*v_cnt + 16*128*subid));
		// 	v_cnt ++;

		// 	set_flag(PIPE_MTE2, PIPE_V, vid + 2);
		// }
	}

		__aicore__ inline void vec_h_nz_to_nd(__ubuf__ void *src_void, __ubuf__ void *dst_void)
		{
			__ubuf__ bfloat16_t *src = (__ubuf__ bfloat16_t *)src_void;
			__ubuf__ bfloat16_t *dst = (__ubuf__ bfloat16_t *)dst_void;
			__VEC_SCOPE__{
				MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();
				for (uint16_t fv = 0; fv < 8; fv ++) {
					for (uint16_t row = 0; row < 64; row += 8) {
						RegTensor<bfloat16_t> rows;
						DataCopy(rows, src + fv*64*16 + row*16);
						DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + row*128 + fv*16, rows, 8, preg_all);
					}
				}
			}
		}



	__aicore__ inline void UseBaseView()
	{
		auto &base = static_cast<Kernel<bfloat16_t>&>(*this);
		base.seq_len = N * tokens_per_group;
		base.total_tokens = N * tokens_per_group;
		base.subid = subid;
		base.scale16 = scale16;
		base.gate_scale = gate_scale;
		base.a = a;
		base.gate_flags = gate_flags;
		base.has_tail_ = 0;
		base.is_varlen = 0;
		base.hv_real = hv_num;
		base.nheads_qk = hv_num;
		base.out_token_major = 1;
		base.strict_tril_mask = strict_tril_mask;
		base.identity = identity;
		base.dt_ub = dt_ub;
		base.task_empty = 0;
		for (uint32_t id = 0; id < 2; ++id) {
			base.g_ub[id] = g_ub[id];
			base.q_ub[id] = q_ub[id];
			base.k_ub[id] = k_ub[id];
			base.tmp_ub[id] = tmp_ub[id];
		}
		for (uint32_t id = 0; id < 4; ++id) {
			base.v_ub[id] = v_ub[id];
			base.b_ub[id] = b_ub[id];
		}
	}

	// Define Buffer Addresses and Variables' Buffer IDs

	const uint32_t addrUB[31] = {0, 0, 17, 26, 28, 60, 92, 93, 93, 94, 94, 94, 111, 128, 128, 129, 145, 145, 162, 163, 195, 212, 221, 222, 254, 270, 287, 303, 319, 351};
	const uint32_t qn1_ub = 15;
	const uint32_t qn_ub = 15;
	const uint32_t kn1_ub = 24;
	const uint32_t kn_ub = 24;
	const uint32_t beta1_ub = 8;
	const uint32_t beta_ub = 8;
	const uint32_t beta2_ub = 14;
	const uint32_t gg1_ub = 28;
	const uint32_t gamma1_pre_ub = 22;
	const uint32_t gamma2_pre_ub = 22;
	const uint32_t gg_ub = 28;
	const uint32_t gamma_pre_ub = 22;
	const uint32_t qd_ub = 20;
	const uint32_t qd2_ub = 21;
	const uint32_t kd_ub = 12;
	const uint32_t kd2_ub = 2;
	const uint32_t ki_ub = 29;
	const uint32_t kr_ub = 25;
	const uint32_t gamma_ub = 3;
	const uint32_t kdki_ub = 21;
	const uint32_t qdki_ub = 24;
	const uint32_t l_ub = 27;
	const uint32_t mqk_ub = 28;
	const uint32_t m_ub = 29;
	const uint32_t m1_ub = 12;
	const uint32_t s1_partial_ub = 23;
	const uint32_t s1_ub = 23;
	const uint32_t ss1_ub = 23;
	const uint32_t kds1_ub = 24;
	const uint32_t v_kds1_ub = 4;
	const uint32_t out1_ub = 1;
	const uint32_t s1_delta_ub1 = 24;
	const uint32_t s1_delta_ub2 = 29;
	const uint32_t s1_delta_ub3 = 20;
	const uint32_t s1_delta_ub4 = 28;
	const uint32_t s2_partial_ub = 23;
	const uint32_t s2_ub = 23;
	const uint32_t ss2_ub = 23;
	const uint32_t kds2_ub = 4;
	const uint32_t v_kds2_ub = 21;
	const uint32_t out2_ub = 4;
	const uint32_t s2_delta_ub1 = 26;
	const uint32_t s2_delta_ub2 = 11;
	const uint32_t s2_delta_ub3 = 27;
	const uint32_t s2_delta_ub4 = 12;
	const uint32_t aqk_nd_ub = 2;
	const uint32_t akk_nz_ub = 4;
	const uint32_t akk_nd_ub = 26;
	const uint32_t kg_nd_ub = 1;
	const uint32_t qg_nd_ub = 17;
	const uint32_t h1_nd_ub = 4;
	const uint32_t h2_nd_ub = 4;
	const uint32_t gk_nd_ub = 19;
	const uint32_t qn1_ub_auto_unroll_id_1 = 15;
	const uint32_t qn_ub_auto_unroll_id_1 = 15;
	const uint32_t kn1_ub_auto_unroll_id_1 = 11;
	const uint32_t kn_ub_auto_unroll_id_1 = 11;
	const uint32_t beta1_ub_auto_unroll_id_1 = 18;
	const uint32_t beta_ub_auto_unroll_id_1 = 18;
	const uint32_t beta2_ub_auto_unroll_id_1 = 14;
	const uint32_t gg1_ub_auto_unroll_id_1 = 5;
	const uint32_t gamma1_pre_ub_auto_unroll_id_1 = 6;
	const uint32_t gamma2_pre_ub_auto_unroll_id_1 = 6;
	const uint32_t gg_ub_auto_unroll_id_1 = 5;
	const uint32_t gamma_pre_ub_auto_unroll_id_1 = 6;
	const uint32_t qd_ub_auto_unroll_id_1 = 20;
	const uint32_t qd2_ub_auto_unroll_id_1 = 27;
	const uint32_t kd_ub_auto_unroll_id_1 = 1;
	const uint32_t kd2_ub_auto_unroll_id_1 = 26;
	const uint32_t ki_ub_auto_unroll_id_1 = 12;
	const uint32_t kr_ub_auto_unroll_id_1 = 17;
	const uint32_t gamma_ub_auto_unroll_id_1 = 3;
	const uint32_t kdki_ub_auto_unroll_id_1 = 26;
	const uint32_t qdki_ub_auto_unroll_id_1 = 27;
	const uint32_t l_ub_auto_unroll_id_1 = 21;
	const uint32_t mqk_ub_auto_unroll_id_1 = 11;
	const uint32_t m_ub_auto_unroll_id_1 = 2;
	const uint32_t m1_ub_auto_unroll_id_1 = 27;
	const uint32_t s1_partial_ub_auto_unroll_id_1 = 23;
	const uint32_t s1_ub_auto_unroll_id_1 = 23;
	const uint32_t ss1_ub_auto_unroll_id_1 = 23;
	const uint32_t kds1_ub_auto_unroll_id_1 = 26;
	const uint32_t v_kds1_ub_auto_unroll_id_1 = 1;
	const uint32_t out1_ub_auto_unroll_id_1 = 12;
	const uint32_t s1_delta_ub1_auto_unroll_id_1 = 12;
	const uint32_t s1_delta_ub2_auto_unroll_id_1 = 27;
	const uint32_t s1_delta_ub3_auto_unroll_id_1 = 19;
	const uint32_t s1_delta_ub4_auto_unroll_id_1 = 25;
	const uint32_t s2_partial_ub_auto_unroll_id_1 = 23;
	const uint32_t s2_ub_auto_unroll_id_1 = 23;
	const uint32_t ss2_ub_auto_unroll_id_1 = 23;
	const uint32_t kds2_ub_auto_unroll_id_1 = 4;
	const uint32_t v_kds2_ub_auto_unroll_id_1 = 27;
	const uint32_t out2_ub_auto_unroll_id_1 = 12;
	const uint32_t s2_delta_ub1_auto_unroll_id_1 = 27;
	const uint32_t s2_delta_ub2_auto_unroll_id_1 = 24;
	const uint32_t s2_delta_ub3_auto_unroll_id_1 = 29;
	const uint32_t s2_delta_ub4_auto_unroll_id_1 = 28;
	const uint32_t aqk_nd_ub_auto_unroll_id_1 = 5;
	const uint32_t akk_nz_ub_auto_unroll_id_1 = 1;
	const uint32_t akk_nd_ub_auto_unroll_id_1 = 2;
	const uint32_t kg_nd_ub_auto_unroll_id_1 = 29;
	const uint32_t qg_nd_ub_auto_unroll_id_1 = 25;
	const uint32_t h1_nd_ub_auto_unroll_id_1 = 4;
	const uint32_t h2_nd_ub_auto_unroll_id_1 = 4;
	const uint32_t gk_nd_ub_auto_unroll_id_1 = 19;

	const uint32_t addrL1[31] = {0, 32, 64, 96, 128, 160, 192, 224, 232, 236, 268, 276, 280, 284, 300, 304, 312, 316, 348, 380, 384, 400, 416, 448, 452, 460, 468, 472, 488, 504};
	const uint32_t beta = 0;
	const uint32_t qd = 27;
	const uint32_t qd2 = 29;
	const uint32_t kd = 28;
	const uint32_t kd2 = 3;
	const uint32_t ki = 2;
	const uint32_t kr = 21;
	const uint32_t gamma = 1;
	const uint32_t mqk = 26;
	const uint32_t mm = 25;
	const uint32_t s1 = 22;
	const uint32_t v_kds1 = 0;
	const uint32_t y1 = 24;
	const uint32_t s2 = 17;
	const uint32_t v_kds2 = 6;
	const uint32_t y2 = 1;
	const uint32_t beta_auto_unroll_id_1 = 8;
	const uint32_t qd_auto_unroll_id_1 = 20;
	const uint32_t qd2_auto_unroll_id_1 = 2;
	const uint32_t kd_auto_unroll_id_1 = 13;
	const uint32_t kd2_auto_unroll_id_1 = 27;
	const uint32_t ki_auto_unroll_id_1 = 22;
	const uint32_t kr_auto_unroll_id_1 = 5;
	const uint32_t gamma_auto_unroll_id_1 = 29;
	const uint32_t mqk_auto_unroll_id_1 = 14;
	const uint32_t mm_auto_unroll_id_1 = 11;
	const uint32_t s1_auto_unroll_id_1 = 4;
	const uint32_t v_kds1_auto_unroll_id_1 = 4;
	const uint32_t y1_auto_unroll_id_1 = 10;
	const uint32_t s2_auto_unroll_id_1 = 18;
	const uint32_t v_kds2_auto_unroll_id_1 = 15;
	const uint32_t y2_auto_unroll_id_1 = 20;

	const uint32_t addrL0A[9] = {0, 10, 26, 26, 26, 36, 36, 36};
	const uint32_t kdki_a = 7;
	const uint32_t qdki_a = 7;
	const uint32_t kds_qds1_a = 1;
	const uint32_t y1_a = 4;
	const uint32_t iter_out1_a = 4;
	const uint32_t kds_qds2_a = 1;
	const uint32_t y2_a = 0;
	const uint32_t iter_out2_a = 0;
	const uint32_t kdki_a_auto_unroll_id_1 = 7;
	const uint32_t qdki_a_auto_unroll_id_1 = 7;
	const uint32_t kds_qds1_a_auto_unroll_id_1 = 1;
	const uint32_t y1_a_auto_unroll_id_1 = 4;
	const uint32_t iter_out1_a_auto_unroll_id_1 = 4;
	const uint32_t kds_qds2_a_auto_unroll_id_1 = 1;
	const uint32_t y2_a_auto_unroll_id_1 = 7;
	const uint32_t iter_out2_a_auto_unroll_id_1 = 0;

	const uint32_t addrL0B[9] = {0, 8, 40, 40, 40, 48, 48, 48};
	const uint32_t kdki_b = 7;
	const uint32_t qdki_b = 7;
	const uint32_t kds_qds1_b = 1;
	const uint32_t y1_b = 4;
	const uint32_t iter_out1_b = 4;
	const uint32_t kds_qds2_b = 1;
	const uint32_t y2_b = 0;
	const uint32_t iter_out2_b = 0;
	const uint32_t kdki_b_auto_unroll_id_1 = 7;
	const uint32_t qdki_b_auto_unroll_id_1 = 7;
	const uint32_t kds_qds1_b_auto_unroll_id_1 = 1;
	const uint32_t y1_b_auto_unroll_id_1 = 4;
	const uint32_t iter_out1_b_auto_unroll_id_1 = 4;
	const uint32_t kds_qds2_b_auto_unroll_id_1 = 1;
	const uint32_t y2_b_auto_unroll_id_1 = 7;
	const uint32_t iter_out2_b_auto_unroll_id_1 = 0;

	const uint32_t addrL0C[9] = {0, 16, 32, 48, 64, 80, 96, 112};
	const uint32_t kdki_c = 0;
	const uint32_t qdki_c = 3;
	const uint32_t kds1_c = 5;
	const uint32_t qds1_c = 0;
	const uint32_t y1_c = 7;
	const uint32_t out1_c = 0;
	const uint32_t s1_delta_c1 = 5;
	const uint32_t s1_delta_c2 = 4;
	const uint32_t s1_delta_c3 = 2;
	const uint32_t s1_delta_c4 = 3;
	const uint32_t kds2_c = 2;
	const uint32_t qds2_c = 4;
	const uint32_t y2_c = 7;
	const uint32_t out2_c = 4;
	const uint32_t s2_delta_c1 = 1;
	const uint32_t s2_delta_c2 = 6;
	const uint32_t s2_delta_c3 = 0;
	const uint32_t s2_delta_c4 = 5;
	const uint32_t kdki_c_auto_unroll_id_1 = 0;
	const uint32_t qdki_c_auto_unroll_id_1 = 2;
	const uint32_t kds1_c_auto_unroll_id_1 = 6;
	const uint32_t qds1_c_auto_unroll_id_1 = 3;
	const uint32_t y1_c_auto_unroll_id_1 = 6;
	const uint32_t out1_c_auto_unroll_id_1 = 3;
	const uint32_t s1_delta_c1_auto_unroll_id_1 = 4;
	const uint32_t s1_delta_c2_auto_unroll_id_1 = 2;
	const uint32_t s1_delta_c3_auto_unroll_id_1 = 0;
	const uint32_t s1_delta_c4_auto_unroll_id_1 = 7;
	const uint32_t kds2_c_auto_unroll_id_1 = 2;
	const uint32_t qds2_c_auto_unroll_id_1 = 7;
	const uint32_t y2_c_auto_unroll_id_1 = 5;
	const uint32_t out2_c_auto_unroll_id_1 = 7;
	const uint32_t s2_delta_c1_auto_unroll_id_1 = 6;
	const uint32_t s2_delta_c2_auto_unroll_id_1 = 0;
	const uint32_t s2_delta_c3_auto_unroll_id_1 = 2;
	const uint32_t s2_delta_c4_auto_unroll_id_1 = 1;

	// Define operator functions

	__aicore__ inline void vec_prepare_g1(int loop_id, uint32_t gg1_ub, uint32_t gamma1_pre_ub, uint32_t beta1_ub, uint32_t qn1_ub, uint32_t kn1_ub) {
		__ubuf__ void *gg1_ub_addr = (__ubuf__ void*)get_imm(addrUB[gg1_ub]*512);
		__ubuf__ void *gamma_ub_addr = (__ubuf__ void*)get_imm(addrUB[gamma1_pre_ub]*512);
		__ubuf__ void *beta_ub_addr = (__ubuf__ void*)get_imm(addrUB[beta1_ub]*512);
		__ubuf__ void *qq2_ub_addr = (__ubuf__ void*)get_imm(addrUB[qn1_ub]*512);
		__ubuf__ void *kk2_ub_addr = (__ubuf__ void*)get_imm(addrUB[kn1_ub]*512);
		
		if (gate_flags & 1) {
			vec_prepare_g3<0, true, true>(gg1_ub_addr, gamma_ub_addr, beta_ub_addr, qq2_ub_addr, kk2_ub_addr);
		} else {
			vec_prepare_g3<0, false, false>(gg1_ub_addr, gamma_ub_addr, beta_ub_addr, qq2_ub_addr, kk2_ub_addr);
		}
	}
	__aicore__ inline void vec_prepare_g2(int loop_id, uint32_t gg_ub, uint32_t gamma2_pre_ub, uint32_t qn_ub, uint32_t kn_ub, uint32_t beta_ub, uint32_t gg1_ub, uint32_t gamma1_pre_ub, uint32_t beta1_ub, uint32_t qn1_ub, uint32_t kn1_ub) {
		// Place Holder: No code required
	}
	__aicore__ inline void vec_iter_partial1(int loop_id, uint32_t s2_partial_ub, uint32_t h1_nd_ub, uint32_t ss1_ub, uint32_t s1_delta_ub1, uint32_t s1_delta_ub2, uint32_t gamma_ub) {
		__ubuf__ void *h_nd_ub_addr = (__ubuf__ void*)get_imm(addrUB[h1_nd_ub]*512);

		__ubuf__ void *gamma_ub_addr = (__ubuf__ void*)get_imm(addrUB[gamma_ub]*512);
		__ubuf__ void *s_ub_addr = (__ubuf__ void*)get_imm(addrUB[ss1_ub]*512);
		__ubuf__ void *s1_delta_ub_addr = (__ubuf__ void*)get_imm(addrUB[s1_delta_ub1]*512);
		__ubuf__ void *s2_delta_ub_addr = (__ubuf__ void*)get_imm(addrUB[s1_delta_ub2]*512);

		vec_h_nz_to_nd(s_ub_addr, h_nd_ub_addr);
		this->template vec_iter_half<0,0>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
	}
	__aicore__ inline void vec_iter_final1(int loop_id, uint32_t s2_ub, uint32_t s2_partial_ub, uint32_t s1_delta_ub3, uint32_t s1_delta_ub4, uint32_t gamma_ub) {
		__ubuf__ void *gamma_ub_addr = (__ubuf__ void*)get_imm(addrUB[gamma_ub]*512);
		__ubuf__ void *s_ub_addr = (__ubuf__ void*)get_imm(addrUB[s2_ub]*512);
		__ubuf__ void *s1_delta_ub_addr = (__ubuf__ void*)get_imm(addrUB[s1_delta_ub3]*512);
		__ubuf__ void *s2_delta_ub_addr = (__ubuf__ void*)get_imm(addrUB[s1_delta_ub4]*512);

		this->template vec_iter_half<1,0>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
	}
	__aicore__ inline void vec_tril(int loop_id, uint32_t mqk_ub, uint32_t l_ub, uint32_t aqk_nd_ub, uint32_t kdki_ub, uint32_t qdki_ub, uint32_t beta2_ub) {
		__ubuf__ void *mqk_ub_addr = (__ubuf__ void*)get_imm(addrUB[mqk_ub]*512);
		__ubuf__ void *l_ub_addr = (__ubuf__ void*)get_imm(addrUB[l_ub]*512);
		__ubuf__ void *kdki_ub_addr = (__ubuf__ void*)get_imm(addrUB[kdki_ub]*512);
		__ubuf__ void *qdki_ub_addr = (__ubuf__ void*)get_imm(addrUB[qdki_ub]*512);
		__ubuf__ void *beta_ub_addr = (__ubuf__ void*)get_imm(addrUB[beta2_ub]*512);

		UseBaseView();
		this->Kernel<bfloat16_t>::vec_tril(mqk_ub_addr, l_ub_addr, kdki_ub_addr, qdki_ub_addr, beta_ub_addr);
	
		__ubuf__ bfloat16_t *src = (__ubuf__ bfloat16_t *)get_imm(addrUB[mqk_ub]*512);
		__ubuf__ bfloat16_t *dst = (__ubuf__ bfloat16_t *)get_imm(addrUB[aqk_nd_ub]*512);
		__VEC_SCOPE__{
			MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();
			LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
			RegTensor<bfloat16_t> r0, r1, r2, r3, r4, r5, r6, r7;
		DataCopy(r0, src + 0);
		DataCopy(r1, src + 512);
		DataCopy(r2, src + 128);
		DataCopy(r3, src + 640);
		DataCopy(r4, src + 256);
		DataCopy(r5, src + 768);
		DataCopy(r6, src + 384);
		DataCopy(r7, src + 896);
			LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 0, r0, 3, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 16, r1, 3, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 384, r2, 3, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 400, r3, 3, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 768, r4, 3, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 784, r5, 3, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 1152, r6, 3, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 1168, r7, 3, preg_all);
		}
}
	__aicore__ inline void vec_v_kds2(int loop_id, uint32_t v_kds2_ub, uint32_t kds2_ub, uint32_t beta2_ub) {
		__ubuf__ void *beta_ub_addr = (__ubuf__ void*)get_imm(addrUB[beta2_ub]*512);
		__ubuf__ void *kds_ub_addr = (__ubuf__ void*)get_imm(addrUB[kds2_ub]*512);
		__ubuf__ void *v_kds_ub_addr = (__ubuf__ void*)get_imm(addrUB[v_kds2_ub]*512);

		vec_v_kds<0,1>(v_kds_ub_addr, kds_ub_addr, beta_ub_addr);
	}
	__aicore__ inline void vec_tril_inv1(int loop_id, uint32_t m1_ub, uint32_t l_ub) {
		__ubuf__ void *m1_ub_addr = (__ubuf__ void*)get_imm(addrUB[m1_ub]*512);
		__ubuf__ void *l_ub_addr = (__ubuf__ void*)get_imm(addrUB[l_ub]*512);
		this->identity = identity;
		this->Kernel<bfloat16_t>::vec_tril_inv1(m1_ub_addr, l_ub_addr);
}
	__aicore__ inline void vec_tril_inv2(int loop_id, uint32_t m_ub, uint32_t l_ub, uint32_t m1_ub) {
		__ubuf__ void *m_ub_addr = (__ubuf__ void*)get_imm(addrUB[m_ub]*512);
		__ubuf__ void *l_ub_addr = (__ubuf__ void*)get_imm(addrUB[l_ub]*512);
		__ubuf__ void *m1_ub_addr = (__ubuf__ void*)get_imm(addrUB[m1_ub]*512);
		this->identity = identity;
		this->Kernel<bfloat16_t>::vec_tril_inv2(m_ub_addr, m1_ub_addr, l_ub_addr);
}
	__aicore__ inline void vec_iter_partial2(int loop_id, uint32_t s1_partial_ub, uint32_t h2_nd_ub, uint32_t ss2_ub, uint32_t s2_delta_ub1, uint32_t s2_delta_ub2, uint32_t gamma_ub) {
		__ubuf__ void *h_nd_ub_addr = (__ubuf__ void*)get_imm(addrUB[h2_nd_ub]*512);

		__ubuf__ void *gamma_ub_addr = (__ubuf__ void*)get_imm(addrUB[gamma_ub]*512);
		__ubuf__ void *s_ub_addr = (__ubuf__ void*)get_imm(addrUB[ss2_ub]*512);
		__ubuf__ void *s1_delta_ub_addr = (__ubuf__ void*)get_imm(addrUB[s2_delta_ub1]*512);
		__ubuf__ void *s2_delta_ub_addr = (__ubuf__ void*)get_imm(addrUB[s2_delta_ub2]*512);
		
		vec_h_nz_to_nd(s_ub_addr, h_nd_ub_addr);
		this->template vec_iter_half<0,1>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
	}
	__aicore__ inline void vec_iter_final2(int loop_id, uint32_t s1_ub_auto_unroll_id_1, uint32_t s1_partial_ub, uint32_t s2_delta_ub3, uint32_t s2_delta_ub4, uint32_t gamma_ub) {
		__ubuf__ void *gamma_ub_addr = (__ubuf__ void*)get_imm(addrUB[gamma_ub]*512);
		__ubuf__ void *s_ub_addr = (__ubuf__ void*)get_imm(addrUB[s1_partial_ub]*512);
		__ubuf__ void *s1_delta_ub_addr = (__ubuf__ void*)get_imm(addrUB[s2_delta_ub3]*512);
		__ubuf__ void *s2_delta_ub_addr = (__ubuf__ void*)get_imm(addrUB[s2_delta_ub4]*512);
		
		this->template vec_iter_half<1,1>(s_ub_addr, s1_delta_ub_addr, s2_delta_ub_addr, gamma_ub_addr);
	}
	__aicore__ inline void vec_prepare_qdkd_kikr(int loop_id, uint32_t qd_ub, uint32_t kd_ub, uint32_t kd2_ub, uint32_t qd2_ub, uint32_t ki_ub, uint32_t kr_ub, uint32_t gamma_pre_ub, uint32_t gk_nd_ub, uint32_t qg_nd_ub, uint32_t kg_nd_ub, uint32_t qn_ub, uint32_t kn_ub, uint32_t gg_ub, uint32_t gamma2_pre_ub) {
		__ubuf__ void *gk_nd_ub_addr = (__ubuf__ void*)get_imm(addrUB[gk_nd_ub]*512);
		__ubuf__ void *qg_nd_ub_addr = (__ubuf__ void*)get_imm(addrUB[qg_nd_ub]*512);
		__ubuf__ void *kg_nd_ub_addr = (__ubuf__ void*)get_imm(addrUB[kg_nd_ub]*512);

		__ubuf__ void *qd_ub_addr = (__ubuf__ void*)get_imm(addrUB[qd_ub]*512);
		__ubuf__ void *qd2_ub_addr = (__ubuf__ void*)get_imm(addrUB[qd2_ub]*512);
		__ubuf__ void *kd_ub_addr = (__ubuf__ void*)get_imm(addrUB[kd_ub]*512);
		__ubuf__ void *kd2_ub_addr = (__ubuf__ void*)get_imm(addrUB[kd2_ub]*512);
		__ubuf__ void *ki_ub_addr = (__ubuf__ void*)get_imm(addrUB[ki_ub]*512);
		__ubuf__ void *kr_ub_addr = (__ubuf__ void*)get_imm(addrUB[kr_ub]*512);
		__ubuf__ void *gg_ub_addr = (__ubuf__ void*)get_imm(addrUB[gg_ub]*512);
		__ubuf__ void *gamma_ub_addr = (__ubuf__ void*)get_imm(addrUB[gamma_pre_ub]*512);

		vec_prepare_qdkd_kikr<0>(qd_ub_addr, qd2_ub_addr, kd_ub_addr, kd2_ub_addr, ki_ub_addr, kr_ub_addr, gg_ub_addr, gamma_ub_addr, gk_nd_ub_addr, qg_nd_ub_addr, kg_nd_ub_addr);
	}
	__aicore__ inline void vec_v_kds1(int loop_id, uint32_t v_kds1_ub, uint32_t kds1_ub, uint32_t beta2_ub) {
		__ubuf__ void *beta_ub_addr = (__ubuf__ void*)get_imm(addrUB[beta2_ub]*512);
		__ubuf__ void *kds_ub_addr = (__ubuf__ void*)get_imm(addrUB[kds1_ub]*512);
		__ubuf__ void *v_kds_ub_addr = (__ubuf__ void*)get_imm(addrUB[v_kds1_ub]*512);

		vec_v_kds<0,0>(v_kds_ub_addr, kds_ub_addr, beta_ub_addr);
	}
	__aicore__ inline void vec_akk_nz_to_nd(int loop_id, uint32_t akk_nd_ub, uint32_t akk_nz_ub) {
		__ubuf__ bfloat16_t *src = (__ubuf__ bfloat16_t *)get_imm(addrUB[akk_nz_ub]*512);
		__ubuf__ bfloat16_t *dst = (__ubuf__ bfloat16_t *)get_imm(addrUB[akk_nd_ub]*512);
		__VEC_SCOPE__{
			MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();
			LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
			RegTensor<bfloat16_t> r0, r1, r2, r3, r4, r5, r6, r7;
		DataCopy(r0, src + 0);
		DataCopy(r1, src + 512);
		DataCopy(r2, src + 128);
		DataCopy(r3, src + 640);
		DataCopy(r4, src + 256);
		DataCopy(r5, src + 768);
		DataCopy(r6, src + 384);
		DataCopy(r7, src + 896);
			LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 0, r0, 2, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 16, r1, 2, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 256, r2, 2, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 272, r3, 2, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 512, r4, 2, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 528, r5, 2, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 768, r6, 2, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 784, r7, 2, preg_all);
		}
}
	__aicore__ inline void vec_prepare_g1_auto_unroll_id_1(int loop_id, uint32_t gg1_ub_auto_unroll_id_1, uint32_t gamma1_pre_ub_auto_unroll_id_1, uint32_t beta1_ub_auto_unroll_id_1, uint32_t qn1_ub_auto_unroll_id_1, uint32_t kn1_ub_auto_unroll_id_1) {
		__ubuf__ void *gg1_ub_addr = (__ubuf__ void*)get_imm(addrUB[gg1_ub_auto_unroll_id_1]*512);
		__ubuf__ void *gamma_ub_addr = (__ubuf__ void*)get_imm(addrUB[gamma1_pre_ub_auto_unroll_id_1]*512);
		__ubuf__ void *beta_ub_addr = (__ubuf__ void*)get_imm(addrUB[beta1_ub_auto_unroll_id_1]*512);
		__ubuf__ void *qq2_ub_addr = (__ubuf__ void*)get_imm(addrUB[qn1_ub_auto_unroll_id_1]*512);
		__ubuf__ void *kk2_ub_addr = (__ubuf__ void*)get_imm(addrUB[kn1_ub_auto_unroll_id_1]*512);
		
		if (gate_flags & 1) {
			vec_prepare_g3<1, true, true>(gg1_ub_addr, gamma_ub_addr, beta_ub_addr, qq2_ub_addr, kk2_ub_addr);
		} else {
			vec_prepare_g3<1, false, false>(gg1_ub_addr, gamma_ub_addr, beta_ub_addr, qq2_ub_addr, kk2_ub_addr);
		}
	}
	__aicore__ inline void vec_prepare_g2_auto_unroll_id_1(int loop_id, uint32_t gg_ub_auto_unroll_id_1, uint32_t gamma2_pre_ub_auto_unroll_id_1, uint32_t qn_ub_auto_unroll_id_1, uint32_t kn_ub_auto_unroll_id_1, uint32_t beta_ub_auto_unroll_id_1, uint32_t gg1_ub_auto_unroll_id_1, uint32_t gamma1_pre_ub_auto_unroll_id_1, uint32_t beta1_ub_auto_unroll_id_1, uint32_t qn1_ub_auto_unroll_id_1, uint32_t kn1_ub_auto_unroll_id_1) {
		// Place Holder: No code required
	}
	__aicore__ inline void vec_iter_partial1_auto_unroll_id_1(int loop_id, uint32_t s2_partial_ub_auto_unroll_id_1, uint32_t h1_nd_ub_auto_unroll_id_1, uint32_t ss1_ub_auto_unroll_id_1, uint32_t s1_delta_ub1_auto_unroll_id_1, uint32_t s1_delta_ub2_auto_unroll_id_1, uint32_t gamma_ub_auto_unroll_id_1) {
		vec_iter_partial1(loop_id, s2_partial_ub_auto_unroll_id_1, h1_nd_ub_auto_unroll_id_1, ss1_ub_auto_unroll_id_1, s1_delta_ub1_auto_unroll_id_1, s1_delta_ub2_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
}
	__aicore__ inline void vec_iter_final1_auto_unroll_id_1(int loop_id, uint32_t s2_ub_auto_unroll_id_1, uint32_t s2_partial_ub_auto_unroll_id_1, uint32_t s1_delta_ub3_auto_unroll_id_1, uint32_t s1_delta_ub4_auto_unroll_id_1, uint32_t gamma_ub_auto_unroll_id_1) {
		vec_iter_final1(loop_id, s2_ub_auto_unroll_id_1, s2_partial_ub_auto_unroll_id_1, s1_delta_ub3_auto_unroll_id_1, s1_delta_ub4_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
	}
	__aicore__ inline void vec_tril_auto_unroll_id_1(int loop_id, uint32_t mqk_ub_auto_unroll_id_1, uint32_t l_ub_auto_unroll_id_1, uint32_t aqk_nd_ub_auto_unroll_id_1, uint32_t kdki_ub_auto_unroll_id_1, uint32_t qdki_ub_auto_unroll_id_1, uint32_t beta2_ub_auto_unroll_id_1) {
		vec_tril(loop_id, mqk_ub_auto_unroll_id_1, l_ub_auto_unroll_id_1, aqk_nd_ub_auto_unroll_id_1, kdki_ub_auto_unroll_id_1, qdki_ub_auto_unroll_id_1, beta2_ub_auto_unroll_id_1);
}
	__aicore__ inline void vec_v_kds2_auto_unroll_id_1(int loop_id, uint32_t v_kds2_ub_auto_unroll_id_1, uint32_t kds2_ub_auto_unroll_id_1, uint32_t beta2_ub_auto_unroll_id_1) {
		__ubuf__ void *beta_ub_addr = (__ubuf__ void*)get_imm(addrUB[beta2_ub_auto_unroll_id_1]*512);
		__ubuf__ void *kds_ub_addr = (__ubuf__ void*)get_imm(addrUB[kds2_ub_auto_unroll_id_1]*512);
		__ubuf__ void *v_kds_ub_addr = (__ubuf__ void*)get_imm(addrUB[v_kds2_ub_auto_unroll_id_1]*512);

		vec_v_kds<1,1>(v_kds_ub_addr, kds_ub_addr, beta_ub_addr);
	}
	__aicore__ inline void vec_tril_inv1_auto_unroll_id_1(int loop_id, uint32_t m1_ub_auto_unroll_id_1, uint32_t l_ub_auto_unroll_id_1) {
		__ubuf__ void *m1_ub_addr = (__ubuf__ void*)get_imm(addrUB[m1_ub_auto_unroll_id_1]*512);
		__ubuf__ void *l_ub_addr = (__ubuf__ void*)get_imm(addrUB[l_ub_auto_unroll_id_1]*512);
		this->identity = identity;
		this->Kernel<bfloat16_t>::vec_tril_inv1(m1_ub_addr, l_ub_addr);
}
	__aicore__ inline void vec_tril_inv2_auto_unroll_id_1(int loop_id, uint32_t m_ub_auto_unroll_id_1, uint32_t l_ub_auto_unroll_id_1, uint32_t m1_ub_auto_unroll_id_1) {
		__ubuf__ void *m_ub_addr = (__ubuf__ void*)get_imm(addrUB[m_ub_auto_unroll_id_1]*512);
		__ubuf__ void *l_ub_addr = (__ubuf__ void*)get_imm(addrUB[l_ub_auto_unroll_id_1]*512);
		__ubuf__ void *m1_ub_addr = (__ubuf__ void*)get_imm(addrUB[m1_ub_auto_unroll_id_1]*512);
		this->identity = identity;
		this->Kernel<bfloat16_t>::vec_tril_inv2(m_ub_addr, m1_ub_addr, l_ub_addr);
}
	__aicore__ inline void vec_iter_partial2_auto_unroll_id_1(int loop_id, uint32_t s1_partial_ub_auto_unroll_id_1, uint32_t h2_nd_ub_auto_unroll_id_1, uint32_t ss2_ub_auto_unroll_id_1, uint32_t s2_delta_ub1_auto_unroll_id_1, uint32_t s2_delta_ub2_auto_unroll_id_1, uint32_t gamma_ub_auto_unroll_id_1) {
		vec_iter_partial2(loop_id, s1_partial_ub_auto_unroll_id_1, h2_nd_ub_auto_unroll_id_1, ss2_ub_auto_unroll_id_1, s2_delta_ub1_auto_unroll_id_1, s2_delta_ub2_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
}
	__aicore__ inline void vec_iter_final2_auto_unroll_id_1(int loop_id, uint32_t s1_ub, uint32_t s1_partial_ub_auto_unroll_id_1, uint32_t s2_delta_ub3_auto_unroll_id_1, uint32_t s2_delta_ub4_auto_unroll_id_1, uint32_t gamma_ub_auto_unroll_id_1) {
		vec_iter_final2(loop_id, s1_ub, s1_partial_ub_auto_unroll_id_1, s2_delta_ub3_auto_unroll_id_1, s2_delta_ub4_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
	}
	__aicore__ inline void vec_prepare_qdkd_kikr_auto_unroll_id_1(int loop_id, uint32_t qd_ub_auto_unroll_id_1, uint32_t kd_ub_auto_unroll_id_1, uint32_t kd2_ub_auto_unroll_id_1, uint32_t qd2_ub_auto_unroll_id_1, uint32_t ki_ub_auto_unroll_id_1, uint32_t kr_ub_auto_unroll_id_1, uint32_t gamma_pre_ub_auto_unroll_id_1, uint32_t gk_nd_ub_auto_unroll_id_1, uint32_t qg_nd_ub_auto_unroll_id_1, uint32_t kg_nd_ub_auto_unroll_id_1, uint32_t qn_ub_auto_unroll_id_1, uint32_t kn_ub_auto_unroll_id_1, uint32_t gg_ub_auto_unroll_id_1, uint32_t gamma2_pre_ub_auto_unroll_id_1) {
		__ubuf__ void *gk_nd_ub_addr = (__ubuf__ void*)get_imm(addrUB[gk_nd_ub_auto_unroll_id_1]*512);
		__ubuf__ void *qg_nd_ub_addr = (__ubuf__ void*)get_imm(addrUB[qg_nd_ub_auto_unroll_id_1]*512);
		__ubuf__ void *kg_nd_ub_addr = (__ubuf__ void*)get_imm(addrUB[kg_nd_ub_auto_unroll_id_1]*512);

		__ubuf__ void *qd_ub_addr = (__ubuf__ void*)get_imm(addrUB[qd_ub_auto_unroll_id_1]*512);
		__ubuf__ void *qd2_ub_addr = (__ubuf__ void*)get_imm(addrUB[qd2_ub_auto_unroll_id_1]*512);
		__ubuf__ void *kd_ub_addr = (__ubuf__ void*)get_imm(addrUB[kd_ub_auto_unroll_id_1]*512);
		__ubuf__ void *kd2_ub_addr = (__ubuf__ void*)get_imm(addrUB[kd2_ub_auto_unroll_id_1]*512);
		__ubuf__ void *ki_ub_addr = (__ubuf__ void*)get_imm(addrUB[ki_ub_auto_unroll_id_1]*512);
		__ubuf__ void *kr_ub_addr = (__ubuf__ void*)get_imm(addrUB[kr_ub_auto_unroll_id_1]*512);
		__ubuf__ void *gg_ub_addr = (__ubuf__ void*)get_imm(addrUB[gg_ub_auto_unroll_id_1]*512);
		__ubuf__ void *gamma_ub_addr = (__ubuf__ void*)get_imm(addrUB[gamma_pre_ub_auto_unroll_id_1]*512);

		vec_prepare_qdkd_kikr<1>(qd_ub_addr, qd2_ub_addr, kd_ub_addr, kd2_ub_addr, ki_ub_addr, kr_ub_addr, gg_ub_addr, gamma_ub_addr, gk_nd_ub_addr, qg_nd_ub_addr, kg_nd_ub_addr);
	}
	__aicore__ inline void vec_v_kds1_auto_unroll_id_1(int loop_id, uint32_t v_kds1_ub_auto_unroll_id_1, uint32_t kds1_ub_auto_unroll_id_1, uint32_t beta2_ub_auto_unroll_id_1) {
		__ubuf__ void *beta_ub_addr = (__ubuf__ void*)get_imm(addrUB[beta2_ub_auto_unroll_id_1]*512);
		__ubuf__ void *kds_ub_addr = (__ubuf__ void*)get_imm(addrUB[kds1_ub_auto_unroll_id_1]*512);
		__ubuf__ void *v_kds_ub_addr = (__ubuf__ void*)get_imm(addrUB[v_kds1_ub_auto_unroll_id_1]*512);

		vec_v_kds<1,0>(v_kds_ub_addr, kds_ub_addr, beta_ub_addr);
	}
	__aicore__ inline void vec_akk_nz_to_nd_auto_unroll_id_1(int loop_id, uint32_t akk_nd_ub_auto_unroll_id_1, uint32_t akk_nz_ub_auto_unroll_id_1) {
		__ubuf__ bfloat16_t *src = (__ubuf__ bfloat16_t *)get_imm(addrUB[akk_nz_ub_auto_unroll_id_1]*512);
		__ubuf__ bfloat16_t *dst = (__ubuf__ bfloat16_t *)get_imm(addrUB[akk_nd_ub_auto_unroll_id_1]*512);
		__VEC_SCOPE__{
			MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();
			LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
			RegTensor<bfloat16_t> r0, r1, r2, r3, r4, r5, r6, r7;
		DataCopy(r0, src + 0);
		DataCopy(r1, src + 512);
		DataCopy(r2, src + 128);
		DataCopy(r3, src + 640);
		DataCopy(r4, src + 256);
		DataCopy(r5, src + 768);
		DataCopy(r6, src + 384);
		DataCopy(r7, src + 896);
			LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 0, r0, 2, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 16, r1, 2, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 256, r2, 2, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 272, r3, 2, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 512, r4, 2, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 528, r5, 2, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 768, r6, 2, preg_all);
		DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(dst + 784, r7, 2, preg_all);
		}
}
	__aicore__ inline void ub_to_l1_v_kds1(int loop_id, uint32_t v_kds1, uint32_t v_kds1_ub) {
		this->template ub_l1_src_strided_dst_strided_nz<16, 128, 2>(
			Ub(addrUB[v_kds1_ub]*ub_addr_unit),
			L1b(addrL1[v_kds1]*l1_addr_unit + 16*16*2*subid));
	}
	__aicore__ inline void ub_to_l1_qdkd(int loop_id, uint32_t qd, uint32_t kd, uint32_t kd2, uint32_t qd2, uint32_t qd_ub, uint32_t kd_ub, uint32_t kd2_ub, uint32_t qd2_ub) {
		this->template ub_l1_src_strided_nz<32, 128, 2>(
			Ub(addrUB[qd_ub]*ub_addr_unit), L1b(addrL1[qd]*l1_addr_unit + 32*128*2*subid));
		this->template ub_l1_src_strided_nz<16, 128, 2>(
			Ub(addrUB[qd2_ub]*ub_addr_unit), L1b(addrL1[qd2]*l1_addr_unit + 16*128*2*subid));
		this->template ub_l1_src_strided_nz<32, 128, 2>(
			Ub(addrUB[kd_ub]*ub_addr_unit), L1b(addrL1[kd]*l1_addr_unit + 32*128*2*subid));
		this->template ub_l1_src_strided_nz<16, 128, 2>(
			Ub(addrUB[kd2_ub]*ub_addr_unit), L1b(addrL1[kd2]*l1_addr_unit + 16*128*2*subid));
	}
	__aicore__ inline void ub_to_l1_kikr(int loop_id, uint32_t ki, uint32_t kr, uint32_t gamma, uint32_t beta, uint32_t ki_ub, uint32_t kr_ub, uint32_t gamma_pre_ub, uint32_t beta_ub) {
		this->template ub_l1_src_strided_nz<32, 128, 2>(
			Ub(addrUB[ki_ub]*ub_addr_unit), L1b(addrL1[ki]*l1_addr_unit + 32*128*2*subid));
		this->template ub_l1_src_strided_nz<32, 128, 2>(
			Ub(addrUB[kr_ub]*ub_addr_unit), L1b(addrL1[kr]*l1_addr_unit + 32*128*2*subid));
		this->template ub_l1_single<1, 128, 4>(
			Ub(addrUB[gamma_pre_ub]*ub_addr_unit), L1b(addrL1[gamma]*l1_addr_unit + 512*subid));
		this->template ub_l1_single<1, 32, 4>(
			Ub(addrUB[beta_ub]*ub_addr_unit), L1b(addrL1[beta]*l1_addr_unit + 128*subid));
	}
	__aicore__ inline void ub_to_l1_s2(int loop_id, uint32_t s2, uint32_t ss2_ub, uint32_t s2_ub) {
		ub_to_l1_s1(loop_id, s2, ss2_ub, s2_ub);
	}
	__aicore__ inline void ub_to_l1_mqk(int loop_id, uint32_t mqk, uint32_t mqk_ub) {
		this->template ub_l1_single<32, 32, 2>(
			Ub(addrUB[mqk_ub]*ub_addr_unit),
			L1b(addrL1[mqk]*l1_addr_unit + 32*32*2*subid));
	}
	__aicore__ inline void ub_to_l1_v_kds2(int loop_id, uint32_t v_kds2, uint32_t v_kds2_ub) {
		ub_to_l1_v_kds1(loop_id, v_kds2, v_kds2_ub);
	}
	__aicore__ inline void ub_to_gm_out1(int loop_id, uint32_t out1_ub) {
		AscendC::LocalTensor<bfloat16_t> src(AscendC::TPosition::VECCALC, addrUB[out1_ub]*512, 16*128);
		AscendC::GlobalTensor<bfloat16_t> gm;
		gm.SetGlobalBuffer((__gm__ bfloat16_t *)o_gm
			+ (32*out_cnt + 16*subid)*hv_num*128);
		AscendC::DataCopyParams copy_params;
		copy_params.blockCount = 16;
		copy_params.blockLen = 8;
		copy_params.srcStride = 0;
		copy_params.dstStride = (hv_num - 1) * 8;
		AscendC::DataCopy(gm, src, copy_params);
		out_cnt ++;
	}
	__aicore__ inline void ub_to_l1_mm(int loop_id, uint32_t mm, uint32_t m_ub) {
		this->template ub_l1_single<32, 32, 2>(
			Ub(addrUB[m_ub]*ub_addr_unit),
			L1b(addrL1[mm]*l1_addr_unit + 32*32*2*subid));
	}
	__aicore__ inline void ub_to_l1_s1(int loop_id, uint32_t s1, uint32_t ss1_ub, uint32_t s1_ub) {
		this->template ub_l1_dst_strided_nz<64, 128, 2>(
			Ub(addrUB[s1_ub]*ub_addr_unit),
			L1b(addrL1[s1]*l1_addr_unit + 64*16*2*subid));
	}
	__aicore__ inline void ub_to_gm_out2(int loop_id, uint32_t out2_ub) {
		ub_to_gm_out1(loop_id, out2_ub);
	}
	__aicore__ inline void ub_to_gm_aqk(int loop_id, uint32_t aqk_nd_ub) {
		uint64_t row = 128 * (uint64_t)loop_id + 0 + 32 * subid;
		AscendC::LocalTensor<bfloat16_t> src(AscendC::TPosition::VECCALC, addrUB[aqk_nd_ub]*512, 32*48);
		AscendC::GlobalTensor<bfloat16_t> gm;
		gm.SetGlobalBuffer((__gm__ bfloat16_t *)aqk_gm + row * 32);
		AscendC::DataCopyParams copy_params;
		copy_params.blockCount = 32;
		copy_params.blockLen = 2;
		copy_params.srcStride = 1;
		copy_params.dstStride = 0;
		AscendC::DataCopy(gm, src, copy_params);
}
	__aicore__ inline void ub_to_gm_akk(int loop_id, uint32_t akk_nd_ub) {
		__ubuf__ void *nd_ub = (__ubuf__ void*)get_imm(addrUB[akk_nd_ub]*512);
		uint64_t row = 128 * (uint64_t)loop_id + 0 + 32 * subid;
		__gm__ void *gm = (__gm__ void *)((__gm__ bfloat16_t *)akk_gm + row * 32);
		AscendC::GlobalTensor<bfloat16_t> gm_view;
		gm_view.SetGlobalBuffer((__gm__ bfloat16_t *)gm);
		this->template ub_gm_single<32, 32, 2>(gm_view, nd_ub);
}
	__aicore__ inline void ub_to_gm_gk(int loop_id, uint32_t gk_nd_ub) {
		uint64_t row = 128 * (uint64_t)loop_id + 0 + 32 * subid;
		AscendC::LocalTensor<float> src(AscendC::TPosition::VECCALC, addrUB[gk_nd_ub]*512, 32*128);
		AscendC::GlobalTensor<float> gm;
		gm.SetGlobalBuffer((__gm__ float *)gk_gm + row * 128);
		AscendC::DataCopy(gm, src, (uint32_t)(32*128));
}
	__aicore__ inline void ub_to_gm_qg(int loop_id, uint32_t qg_nd_ub) {
		__ubuf__ void *nd_ub = (__ubuf__ void*)get_imm(addrUB[qg_nd_ub]*512);
		uint64_t row = 128 * (uint64_t)loop_id + 0 + 32 * subid;
		__gm__ void *gm = (__gm__ void *)((__gm__ bfloat16_t *)qg_gm + row * 128);
		AscendC::GlobalTensor<bfloat16_t> gm_view;
		gm_view.SetGlobalBuffer((__gm__ bfloat16_t *)gm);
		this->template ub_gm_single<32, 128, 2>(gm_view, nd_ub);
}
	__aicore__ inline void ub_to_gm_kg(int loop_id, uint32_t kg_nd_ub) {
		__ubuf__ void *nd_ub = (__ubuf__ void*)get_imm(addrUB[kg_nd_ub]*512);
		uint64_t row = 128 * (uint64_t)loop_id + 0 + 32 * subid;
		__gm__ void *gm = (__gm__ void *)((__gm__ bfloat16_t *)kg_gm + row * 128);
		AscendC::GlobalTensor<bfloat16_t> gm_view;
		gm_view.SetGlobalBuffer((__gm__ bfloat16_t *)gm);
		this->template ub_gm_single<32, 128, 2>(gm_view, nd_ub);
}
	__aicore__ inline void ub_to_gm_h1(int loop_id, uint32_t h1_nd_ub) {
		uint64_t chunk = 4 * (uint64_t)loop_id + 0;
		AscendC::LocalTensor<bfloat16_t> src(AscendC::TPosition::VECCALC,
			addrUB[h1_nd_ub]*512, 64*128);
		AscendC::GlobalTensor<bfloat16_t> gm;
		gm.SetGlobalBuffer((__gm__ bfloat16_t *)h_gm
			+ chunk*hv_num*128*128 + 64*128*subid);
		AscendC::DataCopy(gm, src, (uint32_t)(64*128));
	}
	__aicore__ inline void ub_to_gm_h2(int loop_id, uint32_t h2_nd_ub) {
		uint64_t chunk = 4 * (uint64_t)loop_id + 1;
		AscendC::LocalTensor<bfloat16_t> src(AscendC::TPosition::VECCALC,
			addrUB[h2_nd_ub]*512, 64*128);
		AscendC::GlobalTensor<bfloat16_t> gm;
		gm.SetGlobalBuffer((__gm__ bfloat16_t *)h_gm
			+ chunk*hv_num*128*128 + 64*128*subid);
		AscendC::DataCopy(gm, src, (uint32_t)(64*128));
	}
	__aicore__ inline void ub_to_l1_v_kds1_auto_unroll_id_1(int loop_id, uint32_t v_kds1_auto_unroll_id_1, uint32_t v_kds1_ub_auto_unroll_id_1) {
		ub_to_l1_v_kds1(loop_id, v_kds1_auto_unroll_id_1, v_kds1_ub_auto_unroll_id_1);
	}
	__aicore__ inline void ub_to_l1_qdkd_auto_unroll_id_1(int loop_id, uint32_t qd_auto_unroll_id_1, uint32_t kd_auto_unroll_id_1, uint32_t kd2_auto_unroll_id_1, uint32_t qd2_auto_unroll_id_1, uint32_t qd_ub_auto_unroll_id_1, uint32_t kd_ub_auto_unroll_id_1, uint32_t kd2_ub_auto_unroll_id_1, uint32_t qd2_ub_auto_unroll_id_1) {
		ub_to_l1_qdkd(loop_id, qd_auto_unroll_id_1, kd_auto_unroll_id_1, kd2_auto_unroll_id_1, qd2_auto_unroll_id_1, qd_ub_auto_unroll_id_1, kd_ub_auto_unroll_id_1, kd2_ub_auto_unroll_id_1, qd2_ub_auto_unroll_id_1);
	}
	__aicore__ inline void ub_to_l1_kikr_auto_unroll_id_1(int loop_id, uint32_t ki_auto_unroll_id_1, uint32_t kr_auto_unroll_id_1, uint32_t gamma_auto_unroll_id_1, uint32_t beta_auto_unroll_id_1, uint32_t ki_ub_auto_unroll_id_1, uint32_t kr_ub_auto_unroll_id_1, uint32_t gamma_pre_ub_auto_unroll_id_1, uint32_t beta_ub_auto_unroll_id_1) {
		ub_to_l1_kikr(loop_id, ki_auto_unroll_id_1, kr_auto_unroll_id_1, gamma_auto_unroll_id_1, beta_auto_unroll_id_1, ki_ub_auto_unroll_id_1, kr_ub_auto_unroll_id_1, gamma_pre_ub_auto_unroll_id_1, beta_ub_auto_unroll_id_1);
	}
	__aicore__ inline void ub_to_l1_s2_auto_unroll_id_1(int loop_id, uint32_t s2_auto_unroll_id_1, uint32_t ss2_ub_auto_unroll_id_1, uint32_t s2_ub_auto_unroll_id_1) {
		ub_to_l1_s2(loop_id, s2_auto_unroll_id_1, ss2_ub_auto_unroll_id_1, s2_ub_auto_unroll_id_1);
	}
	__aicore__ inline void ub_to_l1_mqk_auto_unroll_id_1(int loop_id, uint32_t mqk_auto_unroll_id_1, uint32_t mqk_ub_auto_unroll_id_1) {
		ub_to_l1_mqk(loop_id, mqk_auto_unroll_id_1, mqk_ub_auto_unroll_id_1);
	}
	__aicore__ inline void ub_to_l1_v_kds2_auto_unroll_id_1(int loop_id, uint32_t v_kds2_auto_unroll_id_1, uint32_t v_kds2_ub_auto_unroll_id_1) {
		ub_to_l1_v_kds2(loop_id, v_kds2_auto_unroll_id_1, v_kds2_ub_auto_unroll_id_1);
	}
	__aicore__ inline void ub_to_gm_out1_auto_unroll_id_1(int loop_id, uint32_t out1_ub_auto_unroll_id_1) {
		ub_to_gm_out1(loop_id, out1_ub_auto_unroll_id_1);
	}
	__aicore__ inline void ub_to_l1_mm_auto_unroll_id_1(int loop_id, uint32_t mm_auto_unroll_id_1, uint32_t m_ub_auto_unroll_id_1) {
		ub_to_l1_mm(loop_id, mm_auto_unroll_id_1, m_ub_auto_unroll_id_1);
	}
	__aicore__ inline void ub_to_l1_s1_auto_unroll_id_1(int loop_id, uint32_t s1_auto_unroll_id_1, uint32_t ss1_ub_auto_unroll_id_1, uint32_t s1_ub_auto_unroll_id_1) {
		ub_to_l1_s1(loop_id, s1_auto_unroll_id_1, ss1_ub_auto_unroll_id_1, s1_ub_auto_unroll_id_1);
	}
	__aicore__ inline void ub_to_gm_out2_auto_unroll_id_1(int loop_id, uint32_t out2_ub_auto_unroll_id_1) {
		ub_to_gm_out2(loop_id, out2_ub_auto_unroll_id_1);
	}
	__aicore__ inline void ub_to_gm_aqk_auto_unroll_id_1(int loop_id, uint32_t aqk_nd_ub_auto_unroll_id_1) {
		uint64_t row = 128 * (uint64_t)loop_id + 64 + 32 * subid;
		AscendC::LocalTensor<bfloat16_t> src(AscendC::TPosition::VECCALC, addrUB[aqk_nd_ub_auto_unroll_id_1]*512, 32*48);
		AscendC::GlobalTensor<bfloat16_t> gm;
		gm.SetGlobalBuffer((__gm__ bfloat16_t *)aqk_gm + row * 32);
		AscendC::DataCopyParams copy_params;
		copy_params.blockCount = 32;
		copy_params.blockLen = 2;
		copy_params.srcStride = 1;
		copy_params.dstStride = 0;
		AscendC::DataCopy(gm, src, copy_params);
}
	__aicore__ inline void ub_to_gm_akk_auto_unroll_id_1(int loop_id, uint32_t akk_nd_ub_auto_unroll_id_1) {
		__ubuf__ void *nd_ub = (__ubuf__ void*)get_imm(addrUB[akk_nd_ub_auto_unroll_id_1]*512);
		uint64_t row = 128 * (uint64_t)loop_id + 64 + 32 * subid;
		__gm__ void *gm = (__gm__ void *)((__gm__ bfloat16_t *)akk_gm + row * 32);
		AscendC::GlobalTensor<bfloat16_t> gm_view;
		gm_view.SetGlobalBuffer((__gm__ bfloat16_t *)gm);
		this->template ub_gm_single<32, 32, 2>(gm_view, nd_ub);
}
	__aicore__ inline void ub_to_gm_gk_auto_unroll_id_1(int loop_id, uint32_t gk_nd_ub_auto_unroll_id_1) {
		uint64_t row = 128 * (uint64_t)loop_id + 64 + 32 * subid;
		AscendC::LocalTensor<float> src(AscendC::TPosition::VECCALC, addrUB[gk_nd_ub_auto_unroll_id_1]*512, 32*128);
		AscendC::GlobalTensor<float> gm;
		gm.SetGlobalBuffer((__gm__ float *)gk_gm + row * 128);
		AscendC::DataCopy(gm, src, (uint32_t)(32*128));
}
	__aicore__ inline void ub_to_gm_qg_auto_unroll_id_1(int loop_id, uint32_t qg_nd_ub_auto_unroll_id_1) {
		__ubuf__ void *nd_ub = (__ubuf__ void*)get_imm(addrUB[qg_nd_ub_auto_unroll_id_1]*512);
		uint64_t row = 128 * (uint64_t)loop_id + 64 + 32 * subid;
		__gm__ void *gm = (__gm__ void *)((__gm__ bfloat16_t *)qg_gm + row * 128);
		AscendC::GlobalTensor<bfloat16_t> gm_view;
		gm_view.SetGlobalBuffer((__gm__ bfloat16_t *)gm);
		this->template ub_gm_single<32, 128, 2>(gm_view, nd_ub);
}
	__aicore__ inline void ub_to_gm_kg_auto_unroll_id_1(int loop_id, uint32_t kg_nd_ub_auto_unroll_id_1) {
		__ubuf__ void *nd_ub = (__ubuf__ void*)get_imm(addrUB[kg_nd_ub_auto_unroll_id_1]*512);
		uint64_t row = 128 * (uint64_t)loop_id + 64 + 32 * subid;
		__gm__ void *gm = (__gm__ void *)((__gm__ bfloat16_t *)kg_gm + row * 128);
		AscendC::GlobalTensor<bfloat16_t> gm_view;
		gm_view.SetGlobalBuffer((__gm__ bfloat16_t *)gm);
		this->template ub_gm_single<32, 128, 2>(gm_view, nd_ub);
}
	__aicore__ inline void ub_to_gm_h1_auto_unroll_id_1(int loop_id, uint32_t h1_nd_ub_auto_unroll_id_1) {
		uint64_t chunk = 4 * (uint64_t)loop_id + 2;
		AscendC::LocalTensor<bfloat16_t> src(AscendC::TPosition::VECCALC,
			addrUB[h1_nd_ub_auto_unroll_id_1]*512, 64*128);
		AscendC::GlobalTensor<bfloat16_t> gm;
		gm.SetGlobalBuffer((__gm__ bfloat16_t *)h_gm
			+ chunk*hv_num*128*128 + 64*128*subid);
		AscendC::DataCopy(gm, src, (uint32_t)(64*128));
	}
	__aicore__ inline void ub_to_gm_h2_auto_unroll_id_1(int loop_id, uint32_t h2_nd_ub_auto_unroll_id_1) {
		uint64_t chunk = 4 * (uint64_t)loop_id + 3;
		AscendC::LocalTensor<bfloat16_t> src(AscendC::TPosition::VECCALC,
			addrUB[h2_nd_ub_auto_unroll_id_1]*512, 64*128);
		AscendC::GlobalTensor<bfloat16_t> gm;
		gm.SetGlobalBuffer((__gm__ bfloat16_t *)h_gm
			+ chunk*hv_num*128*128 + 64*128*subid);
		AscendC::DataCopy(gm, src, (uint32_t)(64*128));
	}
	// Define Kernel Process
	__aicore__ inline void Process(int N) {

		int iterN = 2;

		syncCV.Init();

		get_buf(PIPE_V, s1_ub, 0);
		InitState((__ubuf__ void *)get_imm(addrUB[s1_ub]*512));
		rls_buf(PIPE_V, s1_ub, 0);

		

		for(int iter = 0; iter < iterN - 1 && iter < N; iter ++) {
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toV_UBReady>(gamma_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub2);
			 get_buf(PIPE_MTE3, qg_nd_ub, 0);
			 get_buf(PIPE_V, h1_nd_ub, 0);
			 get_buf(PIPE_V, gamma_ub, 0);
			 get_buf(PIPE_V, s1_delta_ub2, 0);
			 get_buf(PIPE_V, ss1_ub, 0);
			 get_buf(PIPE_V, s1_delta_ub1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_qg(iter - 1, qg_nd_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_partial1(iter - 1, s2_partial_ub, h1_nd_ub, ss1_ub, s1_delta_ub1, s1_delta_ub2, gamma_ub);
			 rls_buf(PIPE_V, s1_delta_ub1, 0);
			 rls_buf(PIPE_V, s1_delta_ub2, 0);
			 rls_buf(PIPE_V, gamma_ub, 0);
			 rls_buf(PIPE_V, s2_partial_ub, 0);
			 rls_buf(PIPE_V, h1_nd_ub, 0);
			 rls_buf(PIPE_MTE3, qg_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub3);
			 get_buf(PIPE_MTE3, aqk_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_aqk(iter - 1, aqk_nd_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4);
			 rls_buf(PIPE_MTE3, aqk_nd_ub, 0);
			 get_buf(PIPE_MTE3, akk_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_akk(iter - 1, akk_nd_ub);
			 rls_buf(PIPE_MTE3, akk_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub3);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub4);
			 get_buf(PIPE_V, gamma_ub, 0);
			 get_buf(PIPE_V, s1_delta_ub3, 0);
			 get_buf(PIPE_V, s2_partial_ub, 0);
			 get_buf(PIPE_V, s1_delta_ub4, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_final1(iter - 1, s2_ub, s2_partial_ub, s1_delta_ub3, s1_delta_ub4, gamma_ub);
			 rls_buf(PIPE_V, gamma_ub, 0);
			 rls_buf(PIPE_V, s2_ub, 0);
			 rls_buf(PIPE_V, s1_delta_ub3, 0);
			 rls_buf(PIPE_V, s1_delta_ub4, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s2);
			 get_buf(PIPE_V, qd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, qn_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kn_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kr_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, ki_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gamma2_pre_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kd2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gg_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, qd2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, s2_ub, 0);
			 get_buf(PIPE_V, kg_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gk_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, qg_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_s2(iter - 1, s2, ss2_ub, s2_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_prepare_qdkd_kikr_auto_unroll_id_1(iter - 1, qd_ub_auto_unroll_id_1, kd_ub_auto_unroll_id_1, kd2_ub_auto_unroll_id_1, qd2_ub_auto_unroll_id_1, ki_ub_auto_unroll_id_1, kr_ub_auto_unroll_id_1, gamma_pre_ub_auto_unroll_id_1, gk_nd_ub_auto_unroll_id_1, qg_nd_ub_auto_unroll_id_1, kg_nd_ub_auto_unroll_id_1, qn_ub_auto_unroll_id_1, kn_ub_auto_unroll_id_1, gg_ub_auto_unroll_id_1, gamma2_pre_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, kd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, kn_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, kr_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_MTE3, ss2_ub, 0);
			 rls_buf(PIPE_V, ki_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, kd2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub2);
			 rls_buf(PIPE_V, qn_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gg_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, qd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, qd2_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gamma_pre_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, kg_nd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, qg_nd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gk_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2);
			 get_buf(PIPE_MTE3, h1_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_h1(iter - 1, h1_nd_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kds2_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd);
			 rls_buf(PIPE_MTE3, h1_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(kds2_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd2_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(kds2_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd2_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, qd2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kds2_ub, 0);
			 get_buf(PIPE_V, beta2_ub, 0);
			 get_buf(PIPE_MTE3, kd2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, kd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, v_kds2_ub, 0);
			 get_buf(PIPE_MTE3, qd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_v_kds2(iter - 1, v_kds2_ub, kds2_ub, beta2_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_qdkd_auto_unroll_id_1(iter - 1, qd_auto_unroll_id_1, kd_auto_unroll_id_1, kd2_auto_unroll_id_1, qd2_auto_unroll_id_1, qd_ub_auto_unroll_id_1, kd_ub_auto_unroll_id_1, kd2_ub_auto_unroll_id_1, qd2_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, v_kds2_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub3);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta2_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out1_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd_auto_unroll_id_1);
			 rls_buf(PIPE_V, kds2_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd2_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd2_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, kd2_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_MTE3, kd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_MTE3, qd2_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_MTE3, qd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, beta2_ub, 0);
			 get_buf(PIPE_V, beta1_ub, 0);
			 get_buf(PIPE_V, kn1_ub, 0);
			 get_buf(PIPE_V, gamma1_pre_ub, 0);
			 get_buf(PIPE_V, qn1_ub, 0);
			 get_buf(PIPE_V, gg1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_prepare_g1(iter - 0, gg1_ub, gamma1_pre_ub, beta1_ub, qn1_ub, kn1_ub);
			 rls_buf(PIPE_V, qn1_ub, 0);
			 rls_buf(PIPE_V, kn1_ub, 0);
			 rls_buf(PIPE_V, gamma1_pre_ub, 0);
			 rls_buf(PIPE_V, gg1_ub, 0);
			 rls_buf(PIPE_V, beta1_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_kds2);
			 get_buf(PIPE_MTE3, v_kds2_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_v_kds2(iter - 1, v_kds2, v_kds2_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2);
			 rls_buf(PIPE_MTE3, v_kds2_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(gamma_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(beta_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(ki_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kr_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, beta_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, gamma_pre_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, kr_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, ki_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_kikr_auto_unroll_id_1(iter - 1, ki_auto_unroll_id_1, kr_auto_unroll_id_1, gamma_auto_unroll_id_1, beta_auto_unroll_id_1, ki_ub_auto_unroll_id_1, kr_ub_auto_unroll_id_1, gamma_pre_ub_auto_unroll_id_1, beta_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, beta_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_MTE3, gamma_pre_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds2);
			 rls_buf(PIPE_MTE3, ki_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_MTE3, kr_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub4);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kr_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(ki_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out1_ub);
			 get_buf(PIPE_MTE3, out1_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_out1(iter - 1, out1_ub);
			 rls_buf(PIPE_MTE3, out1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mqk);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1);
			 get_buf(PIPE_V, qn1_ub, 0);
			 get_buf(PIPE_V, gamma1_pre_ub, 0);
			 get_buf(PIPE_V, beta1_ub, 0);
			 get_buf(PIPE_V, gg1_ub, 0);
			 get_buf(PIPE_V, kn1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_prepare_g2(iter - 0, gg_ub, gamma2_pre_ub, qn_ub, kn_ub, beta_ub, gg1_ub, gamma1_pre_ub, beta1_ub, qn1_ub, kn1_ub);
			 rls_buf(PIPE_V, beta_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2);
			 rls_buf(PIPE_V, gamma2_pre_ub, 0);
			 rls_buf(PIPE_V, kn_ub, 0);
			 rls_buf(PIPE_V, gg_ub, 0);
			 rls_buf(PIPE_V, qn_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub2);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub1);
			 get_buf(PIPE_V, h2_nd_ub, 0);
			 get_buf(PIPE_V, gamma_ub, 0);
			 get_buf(PIPE_V, s2_delta_ub2, 0);
			 get_buf(PIPE_V, ss2_ub, 0);
			 get_buf(PIPE_V, s2_delta_ub1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_partial2(iter - 1, s1_partial_ub, h2_nd_ub, ss2_ub, s2_delta_ub1, s2_delta_ub2, gamma_ub);
			 rls_buf(PIPE_V, gamma_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd);
			 rls_buf(PIPE_V, h2_nd_ub, 0);
			 rls_buf(PIPE_V, s1_partial_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(kdki_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, s2_delta_ub1, 0);
			 rls_buf(PIPE_V, s2_delta_ub2, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub3);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub4);
			 get_buf(PIPE_V, s2_delta_ub4, 0);
			 get_buf(PIPE_V, s2_delta_ub3, 0);
			 get_buf(PIPE_V, s1_partial_ub, 0);
			 get_buf(PIPE_V, gamma_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_final2(iter - 1, s1_ub_auto_unroll_id_1, s1_partial_ub, s2_delta_ub3, s2_delta_ub4, gamma_ub);
			 rls_buf(PIPE_V, s1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s2_delta_ub3, 0);
			 rls_buf(PIPE_V, gamma_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, s2_delta_ub4, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub1_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(qdki_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s1_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, s1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_s1_auto_unroll_id_1(iter - 1, s1_auto_unroll_id_1, ss1_ub_auto_unroll_id_1, s1_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, ss1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(kdki_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(qdki_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE1toV_UBReady>(beta2_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(qdki_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(kdki_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toV_UBReady>(beta2_ub_auto_unroll_id_1);
			 get_buf(PIPE_V, qdki_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kdki_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, mqk_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, aqk_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_tril_auto_unroll_id_1(iter - 1, mqk_ub_auto_unroll_id_1, l_ub_auto_unroll_id_1, aqk_nd_ub_auto_unroll_id_1, kdki_ub_auto_unroll_id_1, qdki_ub_auto_unroll_id_1, beta2_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(kds1_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, kdki_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, qdki_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, mqk_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, aqk_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, kg_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_kg_auto_unroll_id_1(iter - 1, kg_nd_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, kg_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, h2_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_h2(iter - 1, h2_nd_ub);
			 rls_buf(PIPE_MTE3, h2_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out2_ub);
			 get_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, m1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_tril_inv1_auto_unroll_id_1(iter - 1, m1_ub_auto_unroll_id_1, l_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, m1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, gk_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_gk_auto_unroll_id_1(iter - 1, gk_nd_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub3_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, gk_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, m_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, m1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_tril_inv2_auto_unroll_id_1(iter - 1, m_ub_auto_unroll_id_1, l_ub_auto_unroll_id_1, m1_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub2_auto_unroll_id_1);
			 rls_buf(PIPE_V, m1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, m_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(kds1_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mm_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(kds1_ub_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, m_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kds1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, v_kds1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_v_kds1_auto_unroll_id_1(iter - 1, v_kds1_ub_auto_unroll_id_1, kds1_ub_auto_unroll_id_1, beta2_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_mm_auto_unroll_id_1(iter - 1, mm_auto_unroll_id_1, m_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub);
			 rls_buf(PIPE_V, v_kds1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, kds1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_MTE3, m_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mqk_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, mqk_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_mqk_auto_unroll_id_1(iter - 1, mqk_auto_unroll_id_1, mqk_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mqk_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, mqk_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_kds1_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, v_kds1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_v_kds1_auto_unroll_id_1(iter - 1, v_kds1_auto_unroll_id_1, v_kds1_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, v_kds1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds1_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_UBRelease>(akk_nz_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out2_ub);
			 get_buf(PIPE_MTE3, out2_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_out2(iter - 1, out2_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, out2_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE1toV_UBReady>(akk_nz_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toV_UBReady>(akk_nz_ub_auto_unroll_id_1);
			 get_buf(PIPE_V, akk_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, akk_nz_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_akk_nz_to_nd_auto_unroll_id_1(iter - 1, akk_nd_ub_auto_unroll_id_1, akk_nz_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, akk_nz_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, akk_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub1_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toV_UBReady>(gamma_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub2_auto_unroll_id_1);
			 get_buf(PIPE_V, ss1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, s1_delta_ub2_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, s1_delta_ub1_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, qg_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, h1_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_qg_auto_unroll_id_1(iter - 1, qg_nd_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_partial1_auto_unroll_id_1(iter - 1, s2_partial_ub_auto_unroll_id_1, h1_nd_ub_auto_unroll_id_1, ss1_ub_auto_unroll_id_1, s1_delta_ub1_auto_unroll_id_1, s1_delta_ub2_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub3_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, qg_nd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s1_delta_ub2_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, h1_nd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s1_delta_ub1_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s2_partial_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub4_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, aqk_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_aqk_auto_unroll_id_1(iter - 1, aqk_nd_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, aqk_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, akk_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_akk_auto_unroll_id_1(iter - 1, akk_nd_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, akk_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub4_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub3_auto_unroll_id_1);
			 get_buf(PIPE_V, s1_delta_ub3_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, s2_partial_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, s1_delta_ub4_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_final1_auto_unroll_id_1(iter - 1, s2_ub_auto_unroll_id_1, s2_partial_ub_auto_unroll_id_1, s1_delta_ub3_auto_unroll_id_1, s1_delta_ub4_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, s1_delta_ub3_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s2_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s1_delta_ub4_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s2_auto_unroll_id_1);
			 get_buf(PIPE_V, qn_ub, 0);
			 get_buf(PIPE_V, kn_ub, 0);
			 get_buf(PIPE_V, gamma2_pre_ub, 0);
			 get_buf(PIPE_V, gg_ub, 0);
			 get_buf(PIPE_V, kr_ub, 0);
			 get_buf(PIPE_MTE3, s2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, qd_ub, 0);
			 get_buf(PIPE_V, qd2_ub, 0);
			 get_buf(PIPE_V, kd_ub, 0);
			 get_buf(PIPE_V, kg_nd_ub, 0);
			 get_buf(PIPE_V, qg_nd_ub, 0);
			 get_buf(PIPE_V, kd2_ub, 0);
			 get_buf(PIPE_V, gk_nd_ub, 0);
			 get_buf(PIPE_V, ki_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_prepare_qdkd_kikr(iter - 0, qd_ub, kd_ub, kd2_ub, qd2_ub, ki_ub, kr_ub, gamma_pre_ub, gk_nd_ub, qg_nd_ub, kg_nd_ub, qn_ub, kn_ub, gg_ub, gamma2_pre_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_s2_auto_unroll_id_1(iter - 1, s2_auto_unroll_id_1, ss2_ub_auto_unroll_id_1, s2_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, kd_ub, 0);
			 rls_buf(PIPE_V, qn_ub, 0);
			 rls_buf(PIPE_V, kd2_ub, 0);
			 rls_buf(PIPE_MTE3, ss2_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, ki_ub, 0);
			 rls_buf(PIPE_V, kn_ub, 0);
			 rls_buf(PIPE_V, kr_ub, 0);
			 rls_buf(PIPE_V, kg_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2_auto_unroll_id_1);
			 rls_buf(PIPE_V, qd2_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub4_auto_unroll_id_1);
			 rls_buf(PIPE_V, qd_ub, 0);
			 rls_buf(PIPE_V, qg_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub2_auto_unroll_id_1);
			 rls_buf(PIPE_V, gk_nd_ub, 0);
			 rls_buf(PIPE_V, gg_ub, 0);
			 rls_buf(PIPE_V, gamma_pre_ub, 0);
			 get_buf(PIPE_MTE3, h1_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_h1_auto_unroll_id_1(iter - 1, h1_nd_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, h1_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kds2_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(kds2_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(kds2_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd2);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd2);
			 get_buf(PIPE_MTE3, kd2_ub, 0);
			 get_buf(PIPE_MTE3, qd_ub, 0);
			 get_buf(PIPE_MTE3, qd2_ub, 0);
			 get_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, v_kds2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, kd_ub, 0);
			 get_buf(PIPE_V, kds2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_v_kds2_auto_unroll_id_1(iter - 1, v_kds2_ub_auto_unroll_id_1, kds2_ub_auto_unroll_id_1, beta2_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_l1_qdkd(iter - 0, qd, kd, kd2, qd2, qd_ub, kd_ub, kd2_ub, qd2_ub);
			 rls_buf(PIPE_MTE3, kd2_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd2);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kdki_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd2);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub3);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd);
			 rls_buf(PIPE_MTE3, kd_ub, 0);
			 rls_buf(PIPE_MTE3, qd2_ub, 0);
			 rls_buf(PIPE_MTE3, qd_ub, 0);
			 rls_buf(PIPE_V, kds2_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, v_kds2_ub_auto_unroll_id_1, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta2_ub);
			 rls_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out1_ub_auto_unroll_id_1);
			 get_buf(PIPE_V, kn1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, qn1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gamma1_pre_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gg1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, beta1_ub_auto_unroll_id_1, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_prepare_g1_auto_unroll_id_1(iter - 0, gg1_ub_auto_unroll_id_1, gamma1_pre_ub_auto_unroll_id_1, beta1_ub_auto_unroll_id_1, qn1_ub_auto_unroll_id_1, kn1_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, gamma1_pre_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gg1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, qn1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, kn1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, beta1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_kds2_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, v_kds2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_v_kds2_auto_unroll_id_1(iter - 1, v_kds2_auto_unroll_id_1, v_kds2_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, v_kds2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub1_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(gamma);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kr);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(beta);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(ki);
			 get_buf(PIPE_MTE3, ki_ub, 0);
			 get_buf(PIPE_MTE3, kr_ub, 0);
			 get_buf(PIPE_MTE3, beta_ub, 0);
			 get_buf(PIPE_MTE3, gamma_pre_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_l1_kikr(iter - 0, ki, kr, gamma, beta, ki_ub, kr_ub, gamma_pre_ub, beta_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub3_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, beta_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma);
			 rls_buf(PIPE_MTE3, ki_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kr);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(ki);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, gamma_pre_ub, 0);
			 rls_buf(PIPE_MTE3, kr_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds2_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out1_ub_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, out1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_out1_auto_unroll_id_1(iter - 1, out1_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, out1_ub_auto_unroll_id_1, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mqk_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_auto_unroll_id_1);
			 get_buf(PIPE_V, qn1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gamma1_pre_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gg1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, beta1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kn1_ub_auto_unroll_id_1, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_prepare_g2_auto_unroll_id_1(iter - 0, gg_ub_auto_unroll_id_1, gamma2_pre_ub_auto_unroll_id_1, qn_ub_auto_unroll_id_1, kn_ub_auto_unroll_id_1, beta_ub_auto_unroll_id_1, gg1_ub_auto_unroll_id_1, gamma1_pre_ub_auto_unroll_id_1, beta1_ub_auto_unroll_id_1, qn1_ub_auto_unroll_id_1, kn1_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, beta_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_auto_unroll_id_1);
			 rls_buf(PIPE_V, qn_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, kn_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gamma2_pre_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gg_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_auto_unroll_id_1);
			 get_buf(PIPE_V, s2_delta_ub2_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, s2_delta_ub1_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, h2_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, ss2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_partial2_auto_unroll_id_1(iter - 1, s1_partial_ub_auto_unroll_id_1, h2_nd_ub_auto_unroll_id_1, ss2_ub_auto_unroll_id_1, s2_delta_ub1_auto_unroll_id_1, s2_delta_ub2_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, s2_delta_ub1_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, h2_nd_ub_auto_unroll_id_1, 0);
			if (iter - -1 >= 0 && iter - -1 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(qdki_ub);
			 rls_buf(PIPE_V, s2_delta_ub2_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s1_partial_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub3_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub4_auto_unroll_id_1);
			 get_buf(PIPE_V, s2_delta_ub4_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, s1_partial_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, s2_delta_ub3_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_final2_auto_unroll_id_1(iter - 1, s1_ub, s1_partial_ub_auto_unroll_id_1, s2_delta_ub3_auto_unroll_id_1, s2_delta_ub4_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, s2_delta_ub4_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub);
			 rls_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s2_delta_ub3_auto_unroll_id_1, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s1);
			 get_buf(PIPE_MTE3, s1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_l1_s1(iter - 0, s1, ss1_ub, s1_ub);
			 rls_buf(PIPE_MTE3, ss1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(kdki_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(qdki_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toV_UBReady>(beta2_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toV_UBReady>(beta2_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(qdki_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(kdki_ub);
			 get_buf(PIPE_V, kdki_ub, 0);
			 get_buf(PIPE_V, qdki_ub, 0);
			 get_buf(PIPE_V, mqk_ub, 0);
			 get_buf(PIPE_V, beta2_ub, 0);
			 get_buf(PIPE_V, l_ub, 0);
			 get_buf(PIPE_V, aqk_nd_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_tril(iter - 0, mqk_ub, l_ub, aqk_nd_ub, kdki_ub, qdki_ub, beta2_ub);
			 rls_buf(PIPE_V, aqk_nd_ub, 0);
			 rls_buf(PIPE_V, l_ub, 0);
			 rls_buf(PIPE_V, qdki_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(kds1_ub);
			 rls_buf(PIPE_V, beta2_ub, 0);
			 rls_buf(PIPE_V, kdki_ub, 0);
			 rls_buf(PIPE_V, mqk_ub, 0);
			 get_buf(PIPE_MTE3, kg_nd_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_gm_kg(iter - 0, kg_nd_ub);
			 rls_buf(PIPE_MTE3, kg_nd_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, h2_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_h2_auto_unroll_id_1(iter - 1, h2_nd_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, h2_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, l_ub, 0);
			 get_buf(PIPE_V, m1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_tril_inv1(iter - 0, m1_ub, l_ub);
			 rls_buf(PIPE_V, l_ub, 0);
			 rls_buf(PIPE_V, m1_ub, 0);
			 get_buf(PIPE_MTE3, gk_nd_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_gm_gk(iter - 0, gk_nd_ub);
			 rls_buf(PIPE_MTE3, gk_nd_ub, 0);
			 get_buf(PIPE_V, m_ub, 0);
			 get_buf(PIPE_V, m1_ub, 0);
			 get_buf(PIPE_V, l_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_tril_inv2(iter - 0, m_ub, l_ub, m1_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(out2_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, m1_ub, 0);
			 rls_buf(PIPE_V, l_ub, 0);
			 rls_buf(PIPE_V, m_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(kds1_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(kds1_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mm);
			 get_buf(PIPE_V, kds1_ub, 0);
			 get_buf(PIPE_V, v_kds1_ub, 0);
			 get_buf(PIPE_V, beta2_ub, 0);
			 get_buf(PIPE_MTE3, m_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_l1_mm(iter - 0, mm, m_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_v_kds1(iter - 0, v_kds1_ub, kds1_ub, beta2_ub);
			 rls_buf(PIPE_V, beta2_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm);
			 rls_buf(PIPE_V, kds1_ub, 0);
			 rls_buf(PIPE_MTE3, m_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub2);
			 rls_buf(PIPE_V, v_kds1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mqk);
			 get_buf(PIPE_MTE3, mqk_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_l1_mqk(iter - 0, mqk, mqk_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mqk);
			 rls_buf(PIPE_MTE3, mqk_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub4);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_kds1);
			 get_buf(PIPE_MTE3, v_kds1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_l1_v_kds1(iter - 0, v_kds1, v_kds1_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_UBRelease>(akk_nz_ub);
			 rls_buf(PIPE_MTE3, v_kds1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out2_ub_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, out2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_out2_auto_unroll_id_1(iter - 1, out2_ub_auto_unroll_id_1);
			if (iter - -1 >= 0 && iter - -1 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta);
			 rls_buf(PIPE_MTE3, out2_ub_auto_unroll_id_1, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toV_UBReady>(akk_nz_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toV_UBReady>(akk_nz_ub);
			 get_buf(PIPE_V, akk_nz_ub, 0);
			 get_buf(PIPE_V, akk_nd_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_akk_nz_to_nd(iter - 0, akk_nd_ub, akk_nz_ub);
			 rls_buf(PIPE_V, akk_nz_ub, 0);
			 rls_buf(PIPE_V, akk_nd_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1);
		}

		for(int iter = iterN - 1; iter < N; iter ++) {
			syncCV.WaitIntraBlock<MTE1toV_UBReady>(gamma_ub);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub1);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub2);
			get_buf(PIPE_MTE3, qg_nd_ub, 0);
			get_buf(PIPE_V, h1_nd_ub, 0);
			get_buf(PIPE_V, gamma_ub, 0);
			get_buf(PIPE_V, s1_delta_ub2, 0);
			get_buf(PIPE_V, ss1_ub, 0);
			get_buf(PIPE_V, s1_delta_ub1, 0);
			ub_to_gm_qg(iter - 1, qg_nd_ub);
			vec_iter_partial1(iter - 1, s2_partial_ub, h1_nd_ub, ss1_ub, s1_delta_ub1, s1_delta_ub2, gamma_ub);
			rls_buf(PIPE_V, s1_delta_ub1, 0);
			rls_buf(PIPE_V, s1_delta_ub2, 0);
			rls_buf(PIPE_V, gamma_ub, 0);
			rls_buf(PIPE_V, s2_partial_ub, 0);
			rls_buf(PIPE_V, h1_nd_ub, 0);
			rls_buf(PIPE_MTE3, qg_nd_ub, 0);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub3);
			get_buf(PIPE_MTE3, aqk_nd_ub, 0);
			ub_to_gm_aqk(iter - 1, aqk_nd_ub);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4);
			rls_buf(PIPE_MTE3, aqk_nd_ub, 0);
			get_buf(PIPE_MTE3, akk_nd_ub, 0);
			ub_to_gm_akk(iter - 1, akk_nd_ub);
			rls_buf(PIPE_MTE3, akk_nd_ub, 0);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub3);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub4);
			get_buf(PIPE_V, gamma_ub, 0);
			get_buf(PIPE_V, s1_delta_ub3, 0);
			get_buf(PIPE_V, s2_partial_ub, 0);
			get_buf(PIPE_V, s1_delta_ub4, 0);
			vec_iter_final1(iter - 1, s2_ub, s2_partial_ub, s1_delta_ub3, s1_delta_ub4, gamma_ub);
			rls_buf(PIPE_V, gamma_ub, 0);
			rls_buf(PIPE_V, s2_ub, 0);
			rls_buf(PIPE_V, s1_delta_ub3, 0);
			rls_buf(PIPE_V, s1_delta_ub4, 0);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s2);
			get_buf(PIPE_V, qd_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, qn_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, kn_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, kr_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, ki_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, gamma2_pre_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, kd2_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, gg_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, kd_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, qd2_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_MTE3, s2_ub, 0);
			get_buf(PIPE_V, kg_nd_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, gk_nd_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, qg_nd_ub_auto_unroll_id_1, 0);
			ub_to_l1_s2(iter - 1, s2, ss2_ub, s2_ub);
			vec_prepare_qdkd_kikr_auto_unroll_id_1(iter - 1, qd_ub_auto_unroll_id_1, kd_ub_auto_unroll_id_1, kd2_ub_auto_unroll_id_1, qd2_ub_auto_unroll_id_1, ki_ub_auto_unroll_id_1, kr_ub_auto_unroll_id_1, gamma_pre_ub_auto_unroll_id_1, gk_nd_ub_auto_unroll_id_1, qg_nd_ub_auto_unroll_id_1, kg_nd_ub_auto_unroll_id_1, qn_ub_auto_unroll_id_1, kn_ub_auto_unroll_id_1, gg_ub_auto_unroll_id_1, gamma2_pre_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, kd_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, kn_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, kr_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_MTE3, ss2_ub, 0);
			rls_buf(PIPE_V, ki_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, kd2_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub2);
			rls_buf(PIPE_V, qn_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, gg_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, qd_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, qd2_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, gamma_pre_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, kg_nd_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, qg_nd_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, gk_nd_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2);
			get_buf(PIPE_MTE3, h1_nd_ub, 0);
			ub_to_gm_h1(iter - 1, h1_nd_ub);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kds2_ub);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd);
			rls_buf(PIPE_MTE3, h1_nd_ub, 0);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(kds2_ub);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd_auto_unroll_id_1);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd2_auto_unroll_id_1);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd_auto_unroll_id_1);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(kds2_ub);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd2_auto_unroll_id_1);
			get_buf(PIPE_MTE3, qd2_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, kds2_ub, 0);
			get_buf(PIPE_V, beta2_ub, 0);
			get_buf(PIPE_MTE3, kd2_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_MTE3, kd_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, v_kds2_ub, 0);
			get_buf(PIPE_MTE3, qd_ub_auto_unroll_id_1, 0);
			vec_v_kds2(iter - 1, v_kds2_ub, kds2_ub, beta2_ub);
			ub_to_l1_qdkd_auto_unroll_id_1(iter - 1, qd_auto_unroll_id_1, kd_auto_unroll_id_1, kd2_auto_unroll_id_1, qd2_auto_unroll_id_1, qd_ub_auto_unroll_id_1, kd_ub_auto_unroll_id_1, kd2_ub_auto_unroll_id_1, qd2_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, v_kds2_ub, 0);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub3);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd_auto_unroll_id_1);
			syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta2_ub_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out1_ub);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub1);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd_auto_unroll_id_1);
			rls_buf(PIPE_V, kds2_ub, 0);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd2_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd2_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, kd2_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_MTE3, kd_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_MTE3, qd2_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_MTE3, qd_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, beta2_ub, 0);
			get_buf(PIPE_V, beta1_ub, 0);
			get_buf(PIPE_V, kn1_ub, 0);
			get_buf(PIPE_V, gamma1_pre_ub, 0);
			get_buf(PIPE_V, qn1_ub, 0);
			get_buf(PIPE_V, gg1_ub, 0);
			vec_prepare_g1(iter - 0, gg1_ub, gamma1_pre_ub, beta1_ub, qn1_ub, kn1_ub);
			rls_buf(PIPE_V, qn1_ub, 0);
			rls_buf(PIPE_V, kn1_ub, 0);
			rls_buf(PIPE_V, gamma1_pre_ub, 0);
			rls_buf(PIPE_V, gg1_ub, 0);
			rls_buf(PIPE_V, beta1_ub, 0);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_kds2);
			get_buf(PIPE_MTE3, v_kds2_ub, 0);
			ub_to_l1_v_kds2(iter - 1, v_kds2, v_kds2_ub);
			syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2);
			rls_buf(PIPE_MTE3, v_kds2_ub, 0);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(gamma_auto_unroll_id_1);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(beta_auto_unroll_id_1);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(ki_auto_unroll_id_1);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kr_auto_unroll_id_1);
			get_buf(PIPE_MTE3, beta_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_MTE3, gamma_pre_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_MTE3, kr_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_MTE3, ki_ub_auto_unroll_id_1, 0);
			ub_to_l1_kikr_auto_unroll_id_1(iter - 1, ki_auto_unroll_id_1, kr_auto_unroll_id_1, gamma_auto_unroll_id_1, beta_auto_unroll_id_1, ki_ub_auto_unroll_id_1, kr_ub_auto_unroll_id_1, gamma_pre_ub_auto_unroll_id_1, beta_ub_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, beta_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_MTE3, gamma_pre_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds2);
			rls_buf(PIPE_MTE3, ki_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_MTE3, kr_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub4);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kr_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(ki_auto_unroll_id_1);
			syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out1_ub);
			get_buf(PIPE_MTE3, out1_ub, 0);
			ub_to_gm_out1(iter - 1, out1_ub);
			rls_buf(PIPE_MTE3, out1_ub, 0);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mqk);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1);
			get_buf(PIPE_V, qn1_ub, 0);
			get_buf(PIPE_V, gamma1_pre_ub, 0);
			get_buf(PIPE_V, beta1_ub, 0);
			get_buf(PIPE_V, gg1_ub, 0);
			get_buf(PIPE_V, kn1_ub, 0);
			vec_prepare_g2(iter - 0, gg_ub, gamma2_pre_ub, qn_ub, kn_ub, beta_ub, gg1_ub, gamma1_pre_ub, beta1_ub, qn1_ub, kn1_ub);
			rls_buf(PIPE_V, beta_ub, 0);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2);
			rls_buf(PIPE_V, gamma2_pre_ub, 0);
			rls_buf(PIPE_V, kn_ub, 0);
			rls_buf(PIPE_V, gg_ub, 0);
			rls_buf(PIPE_V, qn_ub, 0);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub2);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub1);
			get_buf(PIPE_V, h2_nd_ub, 0);
			get_buf(PIPE_V, gamma_ub, 0);
			get_buf(PIPE_V, s2_delta_ub2, 0);
			get_buf(PIPE_V, ss2_ub, 0);
			get_buf(PIPE_V, s2_delta_ub1, 0);
			vec_iter_partial2(iter - 1, s1_partial_ub, h2_nd_ub, ss2_ub, s2_delta_ub1, s2_delta_ub2, gamma_ub);
			rls_buf(PIPE_V, gamma_ub, 0);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd);
			rls_buf(PIPE_V, h2_nd_ub, 0);
			rls_buf(PIPE_V, s1_partial_ub, 0);
			syncCV.SetIntraBlock<VtoFIX_UBRelease>(kdki_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, s2_delta_ub1, 0);
			rls_buf(PIPE_V, s2_delta_ub2, 0);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub3);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub4);
			get_buf(PIPE_V, s2_delta_ub4, 0);
			get_buf(PIPE_V, s2_delta_ub3, 0);
			get_buf(PIPE_V, s1_partial_ub, 0);
			get_buf(PIPE_V, gamma_ub, 0);
			vec_iter_final2(iter - 1, s1_ub_auto_unroll_id_1, s1_partial_ub, s2_delta_ub3, s2_delta_ub4, gamma_ub);
			rls_buf(PIPE_V, s1_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, s2_delta_ub3, 0);
			rls_buf(PIPE_V, gamma_ub, 0);
			syncCV.SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, s2_delta_ub4, 0);
			syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub1_auto_unroll_id_1);
			syncCV.SetIntraBlock<VtoFIX_UBRelease>(qdki_ub_auto_unroll_id_1);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s1_auto_unroll_id_1);
			get_buf(PIPE_MTE3, s1_ub_auto_unroll_id_1, 0);
			ub_to_l1_s1_auto_unroll_id_1(iter - 1, s1_auto_unroll_id_1, ss1_ub_auto_unroll_id_1, s1_ub_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, ss1_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1_auto_unroll_id_1);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(kdki_ub_auto_unroll_id_1);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(qdki_ub_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2);
			syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE1toV_UBReady>(beta2_ub_auto_unroll_id_1);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(qdki_ub_auto_unroll_id_1);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(kdki_ub_auto_unroll_id_1);
			syncCV.WaitIntraBlock<MTE1toV_UBReady>(beta2_ub_auto_unroll_id_1);
			get_buf(PIPE_V, qdki_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, kdki_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, mqk_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, aqk_nd_ub_auto_unroll_id_1, 0);
			vec_tril_auto_unroll_id_1(iter - 1, mqk_ub_auto_unroll_id_1, l_ub_auto_unroll_id_1, aqk_nd_ub_auto_unroll_id_1, kdki_ub_auto_unroll_id_1, qdki_ub_auto_unroll_id_1, beta2_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<VtoFIX_UBRelease>(kds1_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, kdki_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, qdki_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, mqk_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, aqk_nd_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_MTE3, kg_nd_ub_auto_unroll_id_1, 0);
			ub_to_gm_kg_auto_unroll_id_1(iter - 1, kg_nd_ub_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, kg_nd_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1_auto_unroll_id_1);
			get_buf(PIPE_MTE3, h2_nd_ub, 0);
			ub_to_gm_h2(iter - 1, h2_nd_ub);
			rls_buf(PIPE_MTE3, h2_nd_ub, 0);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out2_ub);
			get_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, m1_ub_auto_unroll_id_1, 0);
			vec_tril_inv1_auto_unroll_id_1(iter - 1, m1_ub_auto_unroll_id_1, l_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, m1_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_MTE3, gk_nd_ub_auto_unroll_id_1, 0);
			ub_to_gm_gk_auto_unroll_id_1(iter - 1, gk_nd_ub_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub3_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, gk_nd_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, m_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, m1_ub_auto_unroll_id_1, 0);
			vec_tril_inv2_auto_unroll_id_1(iter - 1, m_ub_auto_unroll_id_1, l_ub_auto_unroll_id_1, m1_ub_auto_unroll_id_1);
			syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub2_auto_unroll_id_1);
			rls_buf(PIPE_V, m1_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, m_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(kds1_ub_auto_unroll_id_1);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mm_auto_unroll_id_1);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(kds1_ub_auto_unroll_id_1);
			get_buf(PIPE_MTE3, m_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, kds1_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, v_kds1_ub_auto_unroll_id_1, 0);
			vec_v_kds1_auto_unroll_id_1(iter - 1, v_kds1_ub_auto_unroll_id_1, kds1_ub_auto_unroll_id_1, beta2_ub_auto_unroll_id_1);
			ub_to_l1_mm_auto_unroll_id_1(iter - 1, mm_auto_unroll_id_1, m_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm_auto_unroll_id_1);
			syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub);
			rls_buf(PIPE_V, v_kds1_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, kds1_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_MTE3, m_ub_auto_unroll_id_1, 0);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mqk_auto_unroll_id_1);
			get_buf(PIPE_MTE3, mqk_ub_auto_unroll_id_1, 0);
			ub_to_l1_mqk_auto_unroll_id_1(iter - 1, mqk_auto_unroll_id_1, mqk_ub_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mqk_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, mqk_ub_auto_unroll_id_1, 0);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_kds1_auto_unroll_id_1);
			get_buf(PIPE_MTE3, v_kds1_ub_auto_unroll_id_1, 0);
			ub_to_l1_v_kds1_auto_unroll_id_1(iter - 1, v_kds1_auto_unroll_id_1, v_kds1_ub_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, v_kds1_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds1_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE3toMTE1_UBRelease>(akk_nz_ub_auto_unroll_id_1);
			syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out2_ub);
			get_buf(PIPE_MTE3, out2_ub, 0);
			ub_to_gm_out2(iter - 1, out2_ub);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, out2_ub, 0);
			syncCV.SetIntraBlock<MTE1toV_UBReady>(akk_nz_ub_auto_unroll_id_1);
			syncCV.WaitIntraBlock<MTE1toV_UBReady>(akk_nz_ub_auto_unroll_id_1);
			get_buf(PIPE_V, akk_nd_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, akk_nz_ub_auto_unroll_id_1, 0);
			vec_akk_nz_to_nd_auto_unroll_id_1(iter - 1, akk_nd_ub_auto_unroll_id_1, akk_nz_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, akk_nz_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, akk_nd_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2_auto_unroll_id_1);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1_auto_unroll_id_1);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub1_auto_unroll_id_1);
			syncCV.WaitIntraBlock<MTE1toV_UBReady>(gamma_ub_auto_unroll_id_1);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub2_auto_unroll_id_1);
			get_buf(PIPE_V, ss1_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, s1_delta_ub2_auto_unroll_id_1, 0);
			get_buf(PIPE_V, s1_delta_ub1_auto_unroll_id_1, 0);
			get_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_MTE3, qg_nd_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, h1_nd_ub_auto_unroll_id_1, 0);
			ub_to_gm_qg_auto_unroll_id_1(iter - 1, qg_nd_ub_auto_unroll_id_1);
			vec_iter_partial1_auto_unroll_id_1(iter - 1, s2_partial_ub_auto_unroll_id_1, h1_nd_ub_auto_unroll_id_1, ss1_ub_auto_unroll_id_1, s1_delta_ub1_auto_unroll_id_1, s1_delta_ub2_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub3_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, qg_nd_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, s1_delta_ub2_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, h1_nd_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, s1_delta_ub1_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, s2_partial_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub4_auto_unroll_id_1);
			get_buf(PIPE_MTE3, aqk_nd_ub_auto_unroll_id_1, 0);
			ub_to_gm_aqk_auto_unroll_id_1(iter - 1, aqk_nd_ub_auto_unroll_id_1);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, aqk_nd_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_MTE3, akk_nd_ub_auto_unroll_id_1, 0);
			ub_to_gm_akk_auto_unroll_id_1(iter - 1, akk_nd_ub_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, akk_nd_ub_auto_unroll_id_1, 0);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub4_auto_unroll_id_1);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub3_auto_unroll_id_1);
			get_buf(PIPE_V, s1_delta_ub3_auto_unroll_id_1, 0);
			get_buf(PIPE_V, s2_partial_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, s1_delta_ub4_auto_unroll_id_1, 0);
			get_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			vec_iter_final1_auto_unroll_id_1(iter - 1, s2_ub_auto_unroll_id_1, s2_partial_ub_auto_unroll_id_1, s1_delta_ub3_auto_unroll_id_1, s1_delta_ub4_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, s1_delta_ub3_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, s2_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, s1_delta_ub4_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s2_auto_unroll_id_1);
			get_buf(PIPE_V, qn_ub, 0);
			get_buf(PIPE_V, kn_ub, 0);
			get_buf(PIPE_V, gamma2_pre_ub, 0);
			get_buf(PIPE_V, gg_ub, 0);
			get_buf(PIPE_V, kr_ub, 0);
			get_buf(PIPE_MTE3, s2_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, qd_ub, 0);
			get_buf(PIPE_V, qd2_ub, 0);
			get_buf(PIPE_V, kd_ub, 0);
			get_buf(PIPE_V, kg_nd_ub, 0);
			get_buf(PIPE_V, qg_nd_ub, 0);
			get_buf(PIPE_V, kd2_ub, 0);
			get_buf(PIPE_V, gk_nd_ub, 0);
			get_buf(PIPE_V, ki_ub, 0);
			vec_prepare_qdkd_kikr(iter - 0, qd_ub, kd_ub, kd2_ub, qd2_ub, ki_ub, kr_ub, gamma_pre_ub, gk_nd_ub, qg_nd_ub, kg_nd_ub, qn_ub, kn_ub, gg_ub, gamma2_pre_ub);
			ub_to_l1_s2_auto_unroll_id_1(iter - 1, s2_auto_unroll_id_1, ss2_ub_auto_unroll_id_1, s2_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, kd_ub, 0);
			rls_buf(PIPE_V, qn_ub, 0);
			rls_buf(PIPE_V, kd2_ub, 0);
			rls_buf(PIPE_MTE3, ss2_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, ki_ub, 0);
			rls_buf(PIPE_V, kn_ub, 0);
			rls_buf(PIPE_V, kr_ub, 0);
			rls_buf(PIPE_V, kg_nd_ub, 0);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2_auto_unroll_id_1);
			rls_buf(PIPE_V, qd2_ub, 0);
			syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub4_auto_unroll_id_1);
			rls_buf(PIPE_V, qd_ub, 0);
			rls_buf(PIPE_V, qg_nd_ub, 0);
			syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub2_auto_unroll_id_1);
			rls_buf(PIPE_V, gk_nd_ub, 0);
			rls_buf(PIPE_V, gg_ub, 0);
			rls_buf(PIPE_V, gamma_pre_ub, 0);
			get_buf(PIPE_MTE3, h1_nd_ub_auto_unroll_id_1, 0);
			ub_to_gm_h1_auto_unroll_id_1(iter - 1, h1_nd_ub_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, h1_nd_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kds2_ub_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2_auto_unroll_id_1);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(kds2_ub_auto_unroll_id_1);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(kds2_ub_auto_unroll_id_1);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd2);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd2);
			get_buf(PIPE_MTE3, kd2_ub, 0);
			get_buf(PIPE_MTE3, qd_ub, 0);
			get_buf(PIPE_MTE3, qd2_ub, 0);
			get_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, v_kds2_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_MTE3, kd_ub, 0);
			get_buf(PIPE_V, kds2_ub_auto_unroll_id_1, 0);
			vec_v_kds2_auto_unroll_id_1(iter - 1, v_kds2_ub_auto_unroll_id_1, kds2_ub_auto_unroll_id_1, beta2_ub_auto_unroll_id_1);
			ub_to_l1_qdkd(iter - 0, qd, kd, kd2, qd2, qd_ub, kd_ub, kd2_ub, qd2_ub);
			rls_buf(PIPE_MTE3, kd2_ub, 0);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd2);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kdki_ub);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd2);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub3);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd);
			rls_buf(PIPE_MTE3, kd_ub, 0);
			rls_buf(PIPE_MTE3, qd2_ub, 0);
			rls_buf(PIPE_MTE3, qd_ub, 0);
			rls_buf(PIPE_V, kds2_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, v_kds2_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta2_ub);
			rls_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out1_ub_auto_unroll_id_1);
			get_buf(PIPE_V, kn1_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, qn1_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, gamma1_pre_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, gg1_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, beta1_ub_auto_unroll_id_1, 0);
			vec_prepare_g1_auto_unroll_id_1(iter - 0, gg1_ub_auto_unroll_id_1, gamma1_pre_ub_auto_unroll_id_1, beta1_ub_auto_unroll_id_1, qn1_ub_auto_unroll_id_1, kn1_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, gamma1_pre_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, gg1_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, qn1_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, kn1_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, beta1_ub_auto_unroll_id_1, 0);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_kds2_auto_unroll_id_1);
			get_buf(PIPE_MTE3, v_kds2_ub_auto_unroll_id_1, 0);
			ub_to_l1_v_kds2_auto_unroll_id_1(iter - 1, v_kds2_auto_unroll_id_1, v_kds2_ub_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, v_kds2_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub1_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2_auto_unroll_id_1);
			syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub_auto_unroll_id_1);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(gamma);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kr);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(beta);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(ki);
			get_buf(PIPE_MTE3, ki_ub, 0);
			get_buf(PIPE_MTE3, kr_ub, 0);
			get_buf(PIPE_MTE3, beta_ub, 0);
			get_buf(PIPE_MTE3, gamma_pre_ub, 0);
			ub_to_l1_kikr(iter - 0, ki, kr, gamma, beta, ki_ub, kr_ub, gamma_pre_ub, beta_ub);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub3_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, beta_ub, 0);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma);
			rls_buf(PIPE_MTE3, ki_ub, 0);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kr);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(ki);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, gamma_pre_ub, 0);
			rls_buf(PIPE_MTE3, kr_ub, 0);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds2_auto_unroll_id_1);
			syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out1_ub_auto_unroll_id_1);
			get_buf(PIPE_MTE3, out1_ub_auto_unroll_id_1, 0);
			ub_to_gm_out1_auto_unroll_id_1(iter - 1, out1_ub_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, out1_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mqk_auto_unroll_id_1);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_auto_unroll_id_1);
			get_buf(PIPE_V, qn1_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, gamma1_pre_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, gg1_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, beta1_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, kn1_ub_auto_unroll_id_1, 0);
			vec_prepare_g2_auto_unroll_id_1(iter - 0, gg_ub_auto_unroll_id_1, gamma2_pre_ub_auto_unroll_id_1, qn_ub_auto_unroll_id_1, kn_ub_auto_unroll_id_1, beta_ub_auto_unroll_id_1, gg1_ub_auto_unroll_id_1, gamma1_pre_ub_auto_unroll_id_1, beta1_ub_auto_unroll_id_1, qn1_ub_auto_unroll_id_1, kn1_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, beta_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_auto_unroll_id_1);
			rls_buf(PIPE_V, qn_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, kn_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, gamma2_pre_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, gg_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4_auto_unroll_id_1);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_auto_unroll_id_1);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_auto_unroll_id_1);
			get_buf(PIPE_V, s2_delta_ub2_auto_unroll_id_1, 0);
			get_buf(PIPE_V, s2_delta_ub1_auto_unroll_id_1, 0);
			get_buf(PIPE_V, h2_nd_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, ss2_ub_auto_unroll_id_1, 0);
			vec_iter_partial2_auto_unroll_id_1(iter - 1, s1_partial_ub_auto_unroll_id_1, h2_nd_ub_auto_unroll_id_1, ss2_ub_auto_unroll_id_1, s2_delta_ub1_auto_unroll_id_1, s2_delta_ub2_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, s2_delta_ub1_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, h2_nd_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2);
			syncCV.SetIntraBlock<VtoFIX_UBRelease>(qdki_ub);
			rls_buf(PIPE_V, s2_delta_ub2_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, s1_partial_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma_auto_unroll_id_1);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub3_auto_unroll_id_1);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub4_auto_unroll_id_1);
			get_buf(PIPE_V, s2_delta_ub4_auto_unroll_id_1, 0);
			get_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, s1_partial_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, s2_delta_ub3_auto_unroll_id_1, 0);
			vec_iter_final2_auto_unroll_id_1(iter - 1, s1_ub, s1_partial_ub_auto_unroll_id_1, s2_delta_ub3_auto_unroll_id_1, s2_delta_ub4_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, s2_delta_ub4_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, s1_ub, 0);
			syncCV.SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub);
			rls_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			rls_buf(PIPE_V, s2_delta_ub3_auto_unroll_id_1, 0);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s1);
			get_buf(PIPE_MTE3, s1_ub, 0);
			ub_to_l1_s1(iter - 0, s1, ss1_ub, s1_ub);
			rls_buf(PIPE_MTE3, ss1_ub, 0);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(kdki_ub);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1);
			syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(qdki_ub);
			syncCV.SetIntraBlock<MTE1toV_UBReady>(beta2_ub);
			syncCV.WaitIntraBlock<MTE1toV_UBReady>(beta2_ub);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(qdki_ub);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(kdki_ub);
			get_buf(PIPE_V, kdki_ub, 0);
			get_buf(PIPE_V, qdki_ub, 0);
			get_buf(PIPE_V, mqk_ub, 0);
			get_buf(PIPE_V, beta2_ub, 0);
			get_buf(PIPE_V, l_ub, 0);
			get_buf(PIPE_V, aqk_nd_ub, 0);
			vec_tril(iter - 0, mqk_ub, l_ub, aqk_nd_ub, kdki_ub, qdki_ub, beta2_ub);
			rls_buf(PIPE_V, aqk_nd_ub, 0);
			rls_buf(PIPE_V, l_ub, 0);
			rls_buf(PIPE_V, qdki_ub, 0);
			syncCV.SetIntraBlock<VtoFIX_UBRelease>(kds1_ub);
			rls_buf(PIPE_V, beta2_ub, 0);
			rls_buf(PIPE_V, kdki_ub, 0);
			rls_buf(PIPE_V, mqk_ub, 0);
			get_buf(PIPE_MTE3, kg_nd_ub, 0);
			ub_to_gm_kg(iter - 0, kg_nd_ub);
			rls_buf(PIPE_MTE3, kg_nd_ub, 0);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki_auto_unroll_id_1);
			get_buf(PIPE_MTE3, h2_nd_ub_auto_unroll_id_1, 0);
			ub_to_gm_h2_auto_unroll_id_1(iter - 1, h2_nd_ub_auto_unroll_id_1);
			rls_buf(PIPE_MTE3, h2_nd_ub_auto_unroll_id_1, 0);
			get_buf(PIPE_V, l_ub, 0);
			get_buf(PIPE_V, m1_ub, 0);
			vec_tril_inv1(iter - 0, m1_ub, l_ub);
			rls_buf(PIPE_V, l_ub, 0);
			rls_buf(PIPE_V, m1_ub, 0);
			get_buf(PIPE_MTE3, gk_nd_ub, 0);
			ub_to_gm_gk(iter - 0, gk_nd_ub);
			rls_buf(PIPE_MTE3, gk_nd_ub, 0);
			get_buf(PIPE_V, m_ub, 0);
			get_buf(PIPE_V, m1_ub, 0);
			get_buf(PIPE_V, l_ub, 0);
			vec_tril_inv2(iter - 0, m_ub, l_ub, m1_ub);
			syncCV.SetIntraBlock<VtoFIX_UBRelease>(out2_ub_auto_unroll_id_1);
			rls_buf(PIPE_V, m1_ub, 0);
			rls_buf(PIPE_V, l_ub, 0);
			rls_buf(PIPE_V, m_ub, 0);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(kds1_ub);
			syncCV.WaitIntraBlock<FIXtoV_UBReady>(kds1_ub);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mm);
			get_buf(PIPE_V, kds1_ub, 0);
			get_buf(PIPE_V, v_kds1_ub, 0);
			get_buf(PIPE_V, beta2_ub, 0);
			get_buf(PIPE_MTE3, m_ub, 0);
			ub_to_l1_mm(iter - 0, mm, m_ub);
			vec_v_kds1(iter - 0, v_kds1_ub, kds1_ub, beta2_ub);
			rls_buf(PIPE_V, beta2_ub, 0);
			syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub1);
			syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm);
			rls_buf(PIPE_V, kds1_ub, 0);
			rls_buf(PIPE_MTE3, m_ub, 0);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub2);
			rls_buf(PIPE_V, v_kds1_ub, 0);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mqk);
			get_buf(PIPE_MTE3, mqk_ub, 0);
			ub_to_l1_mqk(iter - 0, mqk, mqk_ub);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mqk);
			rls_buf(PIPE_MTE3, mqk_ub, 0);
			syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub4);
			syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_kds1);
			get_buf(PIPE_MTE3, v_kds1_ub, 0);
			ub_to_l1_v_kds1(iter - 0, v_kds1, v_kds1_ub);
			syncCV.SetIntraBlock<MTE3toMTE1_UBRelease>(akk_nz_ub);
			rls_buf(PIPE_MTE3, v_kds1_ub, 0);
			syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds1);
			syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out2_ub_auto_unroll_id_1);
			get_buf(PIPE_MTE3, out2_ub_auto_unroll_id_1, 0);
			ub_to_gm_out2_auto_unroll_id_1(iter - 1, out2_ub_auto_unroll_id_1);
			syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta);
			rls_buf(PIPE_MTE3, out2_ub_auto_unroll_id_1, 0);
			syncCV.SetIntraBlock<MTE1toV_UBReady>(akk_nz_ub);
			syncCV.WaitIntraBlock<MTE1toV_UBReady>(akk_nz_ub);
			get_buf(PIPE_V, akk_nz_ub, 0);
			get_buf(PIPE_V, akk_nd_ub, 0);
			vec_akk_nz_to_nd(iter - 0, akk_nd_ub, akk_nz_ub);
			rls_buf(PIPE_V, akk_nz_ub, 0);
			rls_buf(PIPE_V, akk_nd_ub, 0);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2);
			syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1);
		}

		for(int iter = N; iter < N + iterN - 1; iter ++) {
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toV_UBReady>(gamma_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub2);
			 get_buf(PIPE_MTE3, qg_nd_ub, 0);
			 get_buf(PIPE_V, h1_nd_ub, 0);
			 get_buf(PIPE_V, gamma_ub, 0);
			 get_buf(PIPE_V, s1_delta_ub2, 0);
			 get_buf(PIPE_V, ss1_ub, 0);
			 get_buf(PIPE_V, s1_delta_ub1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_qg(iter - 1, qg_nd_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_partial1(iter - 1, s2_partial_ub, h1_nd_ub, ss1_ub, s1_delta_ub1, s1_delta_ub2, gamma_ub);
			 rls_buf(PIPE_V, s1_delta_ub1, 0);
			 rls_buf(PIPE_V, s1_delta_ub2, 0);
			 rls_buf(PIPE_V, gamma_ub, 0);
			 rls_buf(PIPE_V, s2_partial_ub, 0);
			 rls_buf(PIPE_V, h1_nd_ub, 0);
			 rls_buf(PIPE_MTE3, qg_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub3);
			 get_buf(PIPE_MTE3, aqk_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_aqk(iter - 1, aqk_nd_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4);
			 rls_buf(PIPE_MTE3, aqk_nd_ub, 0);
			 get_buf(PIPE_MTE3, akk_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_akk(iter - 1, akk_nd_ub);
			 rls_buf(PIPE_MTE3, akk_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub3);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub4);
			 get_buf(PIPE_V, gamma_ub, 0);
			 get_buf(PIPE_V, s1_delta_ub3, 0);
			 get_buf(PIPE_V, s2_partial_ub, 0);
			 get_buf(PIPE_V, s1_delta_ub4, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_final1(iter - 1, s2_ub, s2_partial_ub, s1_delta_ub3, s1_delta_ub4, gamma_ub);
			 rls_buf(PIPE_V, gamma_ub, 0);
			 rls_buf(PIPE_V, s2_ub, 0);
			 rls_buf(PIPE_V, s1_delta_ub3, 0);
			 rls_buf(PIPE_V, s1_delta_ub4, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s2);
			 get_buf(PIPE_V, qd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, qn_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kn_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kr_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, ki_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gamma2_pre_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kd2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gg_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, qd2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, s2_ub, 0);
			 get_buf(PIPE_V, kg_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gk_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, qg_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_s2(iter - 1, s2, ss2_ub, s2_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_prepare_qdkd_kikr_auto_unroll_id_1(iter - 1, qd_ub_auto_unroll_id_1, kd_ub_auto_unroll_id_1, kd2_ub_auto_unroll_id_1, qd2_ub_auto_unroll_id_1, ki_ub_auto_unroll_id_1, kr_ub_auto_unroll_id_1, gamma_pre_ub_auto_unroll_id_1, gk_nd_ub_auto_unroll_id_1, qg_nd_ub_auto_unroll_id_1, kg_nd_ub_auto_unroll_id_1, qn_ub_auto_unroll_id_1, kn_ub_auto_unroll_id_1, gg_ub_auto_unroll_id_1, gamma2_pre_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, kd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, kn_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, kr_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_MTE3, ss2_ub, 0);
			 rls_buf(PIPE_V, ki_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, kd2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub2);
			 rls_buf(PIPE_V, qn_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gg_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, qd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, qd2_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gamma_pre_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, kg_nd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, qg_nd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gk_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2);
			 get_buf(PIPE_MTE3, h1_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_h1(iter - 1, h1_nd_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kds2_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd);
			 rls_buf(PIPE_MTE3, h1_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(kds2_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd2_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(kds2_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd2_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, qd2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kds2_ub, 0);
			 get_buf(PIPE_V, beta2_ub, 0);
			 get_buf(PIPE_MTE3, kd2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, kd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, v_kds2_ub, 0);
			 get_buf(PIPE_MTE3, qd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_v_kds2(iter - 1, v_kds2_ub, kds2_ub, beta2_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_qdkd_auto_unroll_id_1(iter - 1, qd_auto_unroll_id_1, kd_auto_unroll_id_1, kd2_auto_unroll_id_1, qd2_auto_unroll_id_1, qd_ub_auto_unroll_id_1, kd_ub_auto_unroll_id_1, kd2_ub_auto_unroll_id_1, qd2_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, v_kds2_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub3);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta2_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out1_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd_auto_unroll_id_1);
			 rls_buf(PIPE_V, kds2_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd2_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd2_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, kd2_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_MTE3, kd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_MTE3, qd2_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_MTE3, qd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, beta2_ub, 0);
			 get_buf(PIPE_V, beta1_ub, 0);
			 get_buf(PIPE_V, kn1_ub, 0);
			 get_buf(PIPE_V, gamma1_pre_ub, 0);
			 get_buf(PIPE_V, qn1_ub, 0);
			 get_buf(PIPE_V, gg1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_prepare_g1(iter - 0, gg1_ub, gamma1_pre_ub, beta1_ub, qn1_ub, kn1_ub);
			 rls_buf(PIPE_V, qn1_ub, 0);
			 rls_buf(PIPE_V, kn1_ub, 0);
			 rls_buf(PIPE_V, gamma1_pre_ub, 0);
			 rls_buf(PIPE_V, gg1_ub, 0);
			 rls_buf(PIPE_V, beta1_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_kds2);
			 get_buf(PIPE_MTE3, v_kds2_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_v_kds2(iter - 1, v_kds2, v_kds2_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2);
			 rls_buf(PIPE_MTE3, v_kds2_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(gamma_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(beta_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(ki_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kr_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, beta_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, gamma_pre_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, kr_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, ki_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_kikr_auto_unroll_id_1(iter - 1, ki_auto_unroll_id_1, kr_auto_unroll_id_1, gamma_auto_unroll_id_1, beta_auto_unroll_id_1, ki_ub_auto_unroll_id_1, kr_ub_auto_unroll_id_1, gamma_pre_ub_auto_unroll_id_1, beta_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, beta_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_MTE3, gamma_pre_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds2);
			 rls_buf(PIPE_MTE3, ki_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_MTE3, kr_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub4);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kr_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(ki_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out1_ub);
			 get_buf(PIPE_MTE3, out1_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_out1(iter - 1, out1_ub);
			 rls_buf(PIPE_MTE3, out1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mqk);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1);
			 get_buf(PIPE_V, qn1_ub, 0);
			 get_buf(PIPE_V, gamma1_pre_ub, 0);
			 get_buf(PIPE_V, beta1_ub, 0);
			 get_buf(PIPE_V, gg1_ub, 0);
			 get_buf(PIPE_V, kn1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_prepare_g2(iter - 0, gg_ub, gamma2_pre_ub, qn_ub, kn_ub, beta_ub, gg1_ub, gamma1_pre_ub, beta1_ub, qn1_ub, kn1_ub);
			 rls_buf(PIPE_V, beta_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2);
			 rls_buf(PIPE_V, gamma2_pre_ub, 0);
			 rls_buf(PIPE_V, kn_ub, 0);
			 rls_buf(PIPE_V, gg_ub, 0);
			 rls_buf(PIPE_V, qn_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub2);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub1);
			 get_buf(PIPE_V, h2_nd_ub, 0);
			 get_buf(PIPE_V, gamma_ub, 0);
			 get_buf(PIPE_V, s2_delta_ub2, 0);
			 get_buf(PIPE_V, ss2_ub, 0);
			 get_buf(PIPE_V, s2_delta_ub1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_partial2(iter - 1, s1_partial_ub, h2_nd_ub, ss2_ub, s2_delta_ub1, s2_delta_ub2, gamma_ub);
			 rls_buf(PIPE_V, gamma_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd);
			 rls_buf(PIPE_V, h2_nd_ub, 0);
			 rls_buf(PIPE_V, s1_partial_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(kdki_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, s2_delta_ub1, 0);
			 rls_buf(PIPE_V, s2_delta_ub2, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub3);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub4);
			 get_buf(PIPE_V, s2_delta_ub4, 0);
			 get_buf(PIPE_V, s2_delta_ub3, 0);
			 get_buf(PIPE_V, s1_partial_ub, 0);
			 get_buf(PIPE_V, gamma_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_final2(iter - 1, s1_ub_auto_unroll_id_1, s1_partial_ub, s2_delta_ub3, s2_delta_ub4, gamma_ub);
			 rls_buf(PIPE_V, s1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s2_delta_ub3, 0);
			 rls_buf(PIPE_V, gamma_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, s2_delta_ub4, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub1_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(qdki_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s1_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, s1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_s1_auto_unroll_id_1(iter - 1, s1_auto_unroll_id_1, ss1_ub_auto_unroll_id_1, s1_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, ss1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(kdki_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(qdki_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE1toV_UBReady>(beta2_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(qdki_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(kdki_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toV_UBReady>(beta2_ub_auto_unroll_id_1);
			 get_buf(PIPE_V, qdki_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kdki_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, mqk_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, aqk_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_tril_auto_unroll_id_1(iter - 1, mqk_ub_auto_unroll_id_1, l_ub_auto_unroll_id_1, aqk_nd_ub_auto_unroll_id_1, kdki_ub_auto_unroll_id_1, qdki_ub_auto_unroll_id_1, beta2_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(kds1_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, kdki_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, qdki_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, mqk_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, aqk_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, kg_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_kg_auto_unroll_id_1(iter - 1, kg_nd_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, kg_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, h2_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_h2(iter - 1, h2_nd_ub);
			 rls_buf(PIPE_MTE3, h2_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out2_ub);
			 get_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, m1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_tril_inv1_auto_unroll_id_1(iter - 1, m1_ub_auto_unroll_id_1, l_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, m1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, gk_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_gk_auto_unroll_id_1(iter - 1, gk_nd_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub3_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, gk_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, m_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, m1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_tril_inv2_auto_unroll_id_1(iter - 1, m_ub_auto_unroll_id_1, l_ub_auto_unroll_id_1, m1_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub2_auto_unroll_id_1);
			 rls_buf(PIPE_V, m1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, m_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, l_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(kds1_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mm_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(kds1_ub_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, m_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kds1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, v_kds1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_v_kds1_auto_unroll_id_1(iter - 1, v_kds1_ub_auto_unroll_id_1, kds1_ub_auto_unroll_id_1, beta2_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_mm_auto_unroll_id_1(iter - 1, mm_auto_unroll_id_1, m_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub);
			 rls_buf(PIPE_V, v_kds1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, kds1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_MTE3, m_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mqk_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, mqk_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_mqk_auto_unroll_id_1(iter - 1, mqk_auto_unroll_id_1, mqk_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mqk_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, mqk_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_kds1_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, v_kds1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_v_kds1_auto_unroll_id_1(iter - 1, v_kds1_auto_unroll_id_1, v_kds1_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, v_kds1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds1_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_UBRelease>(akk_nz_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out2_ub);
			 get_buf(PIPE_MTE3, out2_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_out2(iter - 1, out2_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, out2_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE1toV_UBReady>(akk_nz_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toV_UBReady>(akk_nz_ub_auto_unroll_id_1);
			 get_buf(PIPE_V, akk_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, akk_nz_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_akk_nz_to_nd_auto_unroll_id_1(iter - 1, akk_nd_ub_auto_unroll_id_1, akk_nz_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, akk_nz_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, akk_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub1_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toV_UBReady>(gamma_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub2_auto_unroll_id_1);
			 get_buf(PIPE_V, ss1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, s1_delta_ub2_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, s1_delta_ub1_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, qg_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, h1_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_qg_auto_unroll_id_1(iter - 1, qg_nd_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_partial1_auto_unroll_id_1(iter - 1, s2_partial_ub_auto_unroll_id_1, h1_nd_ub_auto_unroll_id_1, ss1_ub_auto_unroll_id_1, s1_delta_ub1_auto_unroll_id_1, s1_delta_ub2_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub3_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, qg_nd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s1_delta_ub2_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, h1_nd_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s1_delta_ub1_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s2_partial_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub4_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, aqk_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_aqk_auto_unroll_id_1(iter - 1, aqk_nd_ub_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub4_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, aqk_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, akk_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_akk_auto_unroll_id_1(iter - 1, akk_nd_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, akk_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub4_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s1_delta_ub3_auto_unroll_id_1);
			 get_buf(PIPE_V, s1_delta_ub3_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, s2_partial_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, s1_delta_ub4_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_final1_auto_unroll_id_1(iter - 1, s2_ub_auto_unroll_id_1, s2_partial_ub_auto_unroll_id_1, s1_delta_ub3_auto_unroll_id_1, s1_delta_ub4_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, s1_delta_ub3_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s2_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s1_delta_ub4_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s2_auto_unroll_id_1);
			 get_buf(PIPE_V, qn_ub, 0);
			 get_buf(PIPE_V, kn_ub, 0);
			 get_buf(PIPE_V, gamma2_pre_ub, 0);
			 get_buf(PIPE_V, gg_ub, 0);
			 get_buf(PIPE_V, kr_ub, 0);
			 get_buf(PIPE_MTE3, s2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, qd_ub, 0);
			 get_buf(PIPE_V, qd2_ub, 0);
			 get_buf(PIPE_V, kd_ub, 0);
			 get_buf(PIPE_V, kg_nd_ub, 0);
			 get_buf(PIPE_V, qg_nd_ub, 0);
			 get_buf(PIPE_V, kd2_ub, 0);
			 get_buf(PIPE_V, gk_nd_ub, 0);
			 get_buf(PIPE_V, ki_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_prepare_qdkd_kikr(iter - 0, qd_ub, kd_ub, kd2_ub, qd2_ub, ki_ub, kr_ub, gamma_pre_ub, gk_nd_ub, qg_nd_ub, kg_nd_ub, qn_ub, kn_ub, gg_ub, gamma2_pre_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_s2_auto_unroll_id_1(iter - 1, s2_auto_unroll_id_1, ss2_ub_auto_unroll_id_1, s2_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, kd_ub, 0);
			 rls_buf(PIPE_V, qn_ub, 0);
			 rls_buf(PIPE_V, kd2_ub, 0);
			 rls_buf(PIPE_MTE3, ss2_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, ki_ub, 0);
			 rls_buf(PIPE_V, kn_ub, 0);
			 rls_buf(PIPE_V, kr_ub, 0);
			 rls_buf(PIPE_V, kg_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2_auto_unroll_id_1);
			 rls_buf(PIPE_V, qd2_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub4_auto_unroll_id_1);
			 rls_buf(PIPE_V, qd_ub, 0);
			 rls_buf(PIPE_V, qg_nd_ub, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(s2_delta_ub2_auto_unroll_id_1);
			 rls_buf(PIPE_V, gk_nd_ub, 0);
			 rls_buf(PIPE_V, gg_ub, 0);
			 rls_buf(PIPE_V, gamma_pre_ub, 0);
			 get_buf(PIPE_MTE3, h1_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_h1_auto_unroll_id_1(iter - 1, h1_nd_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, h1_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kds2_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(kds2_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(kds2_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd2);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd2);
			 get_buf(PIPE_MTE3, kd2_ub, 0);
			 get_buf(PIPE_MTE3, qd_ub, 0);
			 get_buf(PIPE_MTE3, qd2_ub, 0);
			 get_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, v_kds2_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_MTE3, kd_ub, 0);
			 get_buf(PIPE_V, kds2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_v_kds2_auto_unroll_id_1(iter - 1, v_kds2_ub_auto_unroll_id_1, kds2_ub_auto_unroll_id_1, beta2_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_l1_qdkd(iter - 0, qd, kd, kd2, qd2, qd_ub, kd_ub, kd2_ub, qd2_ub);
			 rls_buf(PIPE_MTE3, kd2_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd2);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kdki_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd2);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub3);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd);
			 rls_buf(PIPE_MTE3, kd_ub, 0);
			 rls_buf(PIPE_MTE3, qd2_ub, 0);
			 rls_buf(PIPE_MTE3, qd_ub, 0);
			 rls_buf(PIPE_V, kds2_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, v_kds2_ub_auto_unroll_id_1, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta2_ub);
			 rls_buf(PIPE_V, beta2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out1_ub_auto_unroll_id_1);
			 get_buf(PIPE_V, kn1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, qn1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gamma1_pre_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gg1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, beta1_ub_auto_unroll_id_1, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_prepare_g1_auto_unroll_id_1(iter - 0, gg1_ub_auto_unroll_id_1, gamma1_pre_ub_auto_unroll_id_1, beta1_ub_auto_unroll_id_1, qn1_ub_auto_unroll_id_1, kn1_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, gamma1_pre_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gg1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, qn1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, kn1_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, beta1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_kds2_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, v_kds2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_l1_v_kds2_auto_unroll_id_1(iter - 1, v_kds2_auto_unroll_id_1, v_kds2_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, v_kds2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub1_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds2_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(gamma);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kr);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(beta);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(ki);
			 get_buf(PIPE_MTE3, ki_ub, 0);
			 get_buf(PIPE_MTE3, kr_ub, 0);
			 get_buf(PIPE_MTE3, beta_ub, 0);
			 get_buf(PIPE_MTE3, gamma_pre_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_l1_kikr(iter - 0, ki, kr, gamma, beta, ki_ub, kr_ub, gamma_pre_ub, beta_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s2_delta_ub3_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, beta_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma);
			 rls_buf(PIPE_MTE3, ki_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kr);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(ki);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, gamma_pre_ub, 0);
			 rls_buf(PIPE_MTE3, kr_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds2_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out1_ub_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, out1_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_out1_auto_unroll_id_1(iter - 1, out1_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, out1_ub_auto_unroll_id_1, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mqk_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_auto_unroll_id_1);
			 get_buf(PIPE_V, qn1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gamma1_pre_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gg1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, beta1_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, kn1_ub_auto_unroll_id_1, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_prepare_g2_auto_unroll_id_1(iter - 0, gg_ub_auto_unroll_id_1, gamma2_pre_ub_auto_unroll_id_1, qn_ub_auto_unroll_id_1, kn_ub_auto_unroll_id_1, beta_ub_auto_unroll_id_1, gg1_ub_auto_unroll_id_1, gamma1_pre_ub_auto_unroll_id_1, beta1_ub_auto_unroll_id_1, qn1_ub_auto_unroll_id_1, kn1_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, beta_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_auto_unroll_id_1);
			 rls_buf(PIPE_V, qn_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, kn_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gamma2_pre_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gg_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub4_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub1_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub2_auto_unroll_id_1);
			 get_buf(PIPE_V, s2_delta_ub2_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, s2_delta_ub1_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, h2_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, ss2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_partial2_auto_unroll_id_1(iter - 1, s1_partial_ub_auto_unroll_id_1, h2_nd_ub_auto_unroll_id_1, ss2_ub_auto_unroll_id_1, s2_delta_ub1_auto_unroll_id_1, s2_delta_ub2_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, s2_delta_ub1_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, h2_nd_ub_auto_unroll_id_1, 0);
			if (iter - -1 >= 0 && iter - -1 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(qdki_ub);
			 rls_buf(PIPE_V, s2_delta_ub2_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s1_partial_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s2_delta_ub3_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub3_auto_unroll_id_1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(s2_delta_ub4_auto_unroll_id_1);
			 get_buf(PIPE_V, s2_delta_ub4_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, s1_partial_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, s2_delta_ub3_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  vec_iter_final2_auto_unroll_id_1(iter - 1, s1_ub, s1_partial_ub_auto_unroll_id_1, s2_delta_ub3_auto_unroll_id_1, s2_delta_ub4_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, s2_delta_ub4_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub);
			 rls_buf(PIPE_V, gamma_ub_auto_unroll_id_1, 0);
			 rls_buf(PIPE_V, s2_delta_ub3_auto_unroll_id_1, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s1);
			 get_buf(PIPE_MTE3, s1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_l1_s1(iter - 0, s1, ss1_ub, s1_ub);
			 rls_buf(PIPE_MTE3, ss1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(kdki_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_kds1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(qdki_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toV_UBReady>(beta2_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toV_UBReady>(beta2_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(qdki_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(kdki_ub);
			 get_buf(PIPE_V, kdki_ub, 0);
			 get_buf(PIPE_V, qdki_ub, 0);
			 get_buf(PIPE_V, mqk_ub, 0);
			 get_buf(PIPE_V, beta2_ub, 0);
			 get_buf(PIPE_V, l_ub, 0);
			 get_buf(PIPE_V, aqk_nd_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_tril(iter - 0, mqk_ub, l_ub, aqk_nd_ub, kdki_ub, qdki_ub, beta2_ub);
			 rls_buf(PIPE_V, aqk_nd_ub, 0);
			 rls_buf(PIPE_V, l_ub, 0);
			 rls_buf(PIPE_V, qdki_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(kds1_ub);
			 rls_buf(PIPE_V, beta2_ub, 0);
			 rls_buf(PIPE_V, kdki_ub, 0);
			 rls_buf(PIPE_V, mqk_ub, 0);
			 get_buf(PIPE_MTE3, kg_nd_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_gm_kg(iter - 0, kg_nd_ub);
			 rls_buf(PIPE_MTE3, kg_nd_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, h2_nd_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_h2_auto_unroll_id_1(iter - 1, h2_nd_ub_auto_unroll_id_1);
			 rls_buf(PIPE_MTE3, h2_nd_ub_auto_unroll_id_1, 0);
			 get_buf(PIPE_V, l_ub, 0);
			 get_buf(PIPE_V, m1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_tril_inv1(iter - 0, m1_ub, l_ub);
			 rls_buf(PIPE_V, l_ub, 0);
			 rls_buf(PIPE_V, m1_ub, 0);
			 get_buf(PIPE_MTE3, gk_nd_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_gm_gk(iter - 0, gk_nd_ub);
			 rls_buf(PIPE_MTE3, gk_nd_ub, 0);
			 get_buf(PIPE_V, m_ub, 0);
			 get_buf(PIPE_V, m1_ub, 0);
			 get_buf(PIPE_V, l_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_tril_inv2(iter - 0, m_ub, l_ub, m1_ub);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(out2_ub_auto_unroll_id_1);
			 rls_buf(PIPE_V, m1_ub, 0);
			 rls_buf(PIPE_V, l_ub, 0);
			 rls_buf(PIPE_V, m_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(kds1_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<FIXtoV_UBReady>(kds1_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mm);
			 get_buf(PIPE_V, kds1_ub, 0);
			 get_buf(PIPE_V, v_kds1_ub, 0);
			 get_buf(PIPE_V, beta2_ub, 0);
			 get_buf(PIPE_MTE3, m_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_l1_mm(iter - 0, mm, m_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_v_kds1(iter - 0, v_kds1_ub, kds1_ub, beta2_ub);
			 rls_buf(PIPE_V, beta2_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<VtoFIX_UBRelease>(s1_delta_ub1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub_auto_unroll_id_1);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm);
			 rls_buf(PIPE_V, kds1_ub, 0);
			 rls_buf(PIPE_MTE3, m_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub2);
			 rls_buf(PIPE_V, v_kds1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mqk);
			 get_buf(PIPE_MTE3, mqk_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_l1_mqk(iter - 0, mqk, mqk_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mqk);
			 rls_buf(PIPE_MTE3, mqk_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(s1_delta_ub4);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_kds1);
			 get_buf(PIPE_MTE3, v_kds1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  ub_to_l1_v_kds1(iter - 0, v_kds1, v_kds1_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_UBRelease>(akk_nz_ub);
			 rls_buf(PIPE_MTE3, v_kds1_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_kds1);
			if (iter - 1 >= 0 && iter - 1 < N)  syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out2_ub_auto_unroll_id_1);
			 get_buf(PIPE_MTE3, out2_ub_auto_unroll_id_1, 0);
			if (iter - 1 >= 0 && iter - 1 < N)  ub_to_gm_out2_auto_unroll_id_1(iter - 1, out2_ub_auto_unroll_id_1);
			if (iter - -1 >= 0 && iter - -1 < N)  syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta);
			 rls_buf(PIPE_MTE3, out2_ub_auto_unroll_id_1, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<MTE1toV_UBReady>(akk_nz_ub);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.WaitIntraBlock<MTE1toV_UBReady>(akk_nz_ub);
			 get_buf(PIPE_V, akk_nz_ub, 0);
			 get_buf(PIPE_V, akk_nd_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  vec_akk_nz_to_nd(iter - 0, akk_nd_ub, akk_nz_ub);
			 rls_buf(PIPE_V, akk_nz_ub, 0);
			 rls_buf(PIPE_V, akk_nd_ub, 0);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub2);
			if (iter - 0 >= 0 && iter - 0 < N)  syncCV.SetIntraBlock<FIXtoV_UBReady>(s1_delta_ub1);
		}

		syncCV.Finalize();

	}
};

__aicore__ inline void RunScheduledAiv(uint64_t N, uint64_t hv_num, uint64_t scale, uint64_t gate_scale, __gm__ void *a,
                            __gm__ void *q, __gm__ void *k, __gm__ void *v, __gm__ void *g, __gm__ void *beta, __gm__ void *dt,
                            __gm__ void *o, __gm__ void *tmp, __gm__ void *aqk, __gm__ void *akk, __gm__ void *gk, __gm__ void *qg, __gm__ void *kg, __gm__ void *v_new, __gm__ void *h, uint64_t gateFlags)
{
    KernelExport kda;
    kda.gate_flags = gateFlags;
    kda.Init(N, scale, gate_scale, a, g, q, k, v, beta, dt, tmp, o);
    kda.hv_num = (uint32_t)hv_num;
    kda.UseBaseView();
    kda.aqk_gm = (__gm__ void *)((__gm__ bfloat16_t *)aqk + N*128*32*kda.coreid);
    kda.akk_gm = (__gm__ void *)((__gm__ bfloat16_t *)akk + N*128*32*kda.coreid);
    kda.gk_gm = (__gm__ void *)((__gm__ float *)gk + N*128*128*kda.coreid);
    kda.qg_gm = (__gm__ void *)((__gm__ bfloat16_t *)qg + N*128*128*kda.coreid);
    kda.kg_gm = (__gm__ void *)((__gm__ bfloat16_t *)kg + N*128*128*kda.coreid);
    kda.h_gm = (__gm__ void *)((__gm__ bfloat16_t *)h + 128*128*kda.coreid);
    kda.Process(N);
}
