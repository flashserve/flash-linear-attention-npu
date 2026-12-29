#pragma once

#include "data_move.h"

namespace KdaForward::Chunk32
{
template <class Layout> class VectorOps : public VectorDataMove<Layout>
{
protected:
    using Head = VectorCompute<Layout>;
    __aicore__ inline __ubuf__ void *Ptr(uint32_t slot)
    {
        return (__ubuf__ void *)Ub(Layout::addrUB[slot] * 512).GetPhyAddr();
    }
    template <bool Full, int Slot>
    __aicore__ inline void vec_prepare_g(Head &head, int loop_id, uint32_t gamma1_pre_ub, uint32_t beta1_ub,
                                         uint32_t qn1_ub, uint32_t kn1_ub)
    {
        auto gamma_ub_addr = Ptr(gamma1_pre_ub);
        auto beta_ub_addr = Ptr(beta1_ub);
        auto qq2_ub_addr = Ptr(qn1_ub);
        auto kk2_ub_addr = Ptr(kn1_ub);
        head.template vec_prepare_g3<Full, Slot>(loop_id, gamma_ub_addr, beta_ub_addr, qq2_ub_addr, kk2_ub_addr);
    }

    // Final selects the second 64-column state part. Half selects the 32-token chunk.
    // Quarter 0/1 updates 32 columns at a time. The default updates the whole part.
    template <bool Full, int Final, int Half, int Quarter = 2>
    __aicore__ inline void vec_iter(Head &head, uint32_t state, uint32_t delta0, uint32_t delta1, uint32_t gamma)
    {
        head.template vec_iter_half<Full, Final, Half, Quarter>(Ptr(state), Ptr(delta0), Ptr(delta1), Ptr(gamma));
    }

    // Read both column stripes before overwriting the tile.
    __aicore__ inline void PackScore(__ubuf__ void *address)
    {
        auto data = (__ubuf__ bfloat16_t *)address;
        __VEC_SCOPE__
        {
            MaskReg all = CreateMask<bfloat16_t, MaskPattern::ALL>();
            RegTensor<bfloat16_t> a, b, c, d, e, f, g, h;
            DataCopy(a, data + 0);
            DataCopy(b, data + 128);
            DataCopy(c, data + 256);
            DataCopy(d, data + 384);
            DataCopy(e, data + 512);
            DataCopy(f, data + 640);
            DataCopy(g, data + 768);
            DataCopy(h, data + 896);
            LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(data + 0, a, 2, all);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(data + 16, e, 2, all);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(data + 256, b, 2, all);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(data + 272, f, 2, all);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(data + 512, c, 2, all);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(data + 528, g, 2, all);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(data + 768, d, 2, all);
            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(data + 784, h, 2, all);
        }
    }

    __aicore__ inline void vec_tril(Head &head, uint32_t mqk_ub, uint32_t l_ub, uint32_t kdki_ub, uint32_t qdki_ub,
                                    uint32_t beta2_ub)
    {
        auto mqk_ub_addr = Ptr(mqk_ub);
        auto l_ub_addr = Ptr(l_ub);
        auto kdki_ub_addr = Ptr(kdki_ub);
        auto qdki_ub_addr = Ptr(qdki_ub);
        auto beta_ub_addr = Ptr(beta2_ub);
        head.vec_tril(mqk_ub_addr, l_ub_addr, kdki_ub_addr, qdki_ub_addr, beta_ub_addr);
        PackScore(mqk_ub_addr);
    }

    template <bool Full, int Slot>
    __aicore__ inline void vec_prepare_qdkd_kikr(Head &head, uint32_t qd_ub, uint32_t kd_ub, uint32_t kd2_ub,
                                                 uint32_t qd2_ub, uint32_t ki_ub, uint32_t kr_ub,
                                                 uint32_t gamma_pre_ub, uint32_t qn_ub, uint32_t kn_ub)
    {
        auto qd_ub_addr = Ptr(qd_ub);
        auto qd2_ub_addr = Ptr(qd2_ub);
        auto kd_ub_addr = Ptr(kd_ub);
        auto kd2_ub_addr = Ptr(kd2_ub);
        auto ki_ub_addr = Ptr(ki_ub);
        auto kr_ub_addr = Ptr(kr_ub);
        auto gamma_ub_addr = Ptr(gamma_pre_ub);
        auto qOdd = Ptr(qn_ub);
        auto kOdd = Ptr(kn_ub);
        head.template vec_prepare_qdkd_kikr<Full, Slot>(qd_ub_addr, qd2_ub_addr, kd_ub_addr, kd2_ub_addr, ki_ub_addr,
                                                  kr_ub_addr, gamma_ub_addr, qOdd, kOdd);
    }

    template <int Slot, int Half>
    __aicore__ inline void vec_v_kds(Head &head, uint32_t v_kds1_ub, uint32_t kds1_ub, uint32_t beta2_ub)
    {
        auto beta_ub_addr = Ptr(beta2_ub);
        auto kds_ub_addr = Ptr(kds1_ub);
        auto v_kds_ub_addr = Ptr(v_kds1_ub);
        head.template vec_v_kds<Slot, Half>(v_kds_ub_addr, kds_ub_addr, beta_ub_addr);
    }
};
} // namespace KdaForward::Chunk32
