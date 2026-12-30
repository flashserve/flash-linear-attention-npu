#pragma once

namespace KdaForward::Chunk32
{
template <uint64_t M, uint64_t N, uint64_t ElementSize>
__aicore__ inline void ub_l1_single(const AscendC::LocalTensor<uint8_t> &ub,
                                     const AscendC::LocalTensor<uint8_t> &l1)
{
    using Element = typename AscendC::Std::conditional<ElementSize == 4, float, bfloat16_t>::type;
    AscendC::DataCopy(l1.ReinterpretCast<Element>(), ub.ReinterpretCast<Element>(), M * N);
}

template <uint64_t M, uint64_t N, uint16_t SrcGap, uint16_t DstGap>
__aicore__ inline void CopyNz(const AscendC::LocalTensor<uint8_t> &ub,
                              const AscendC::LocalTensor<uint8_t> &l1)
{
    AscendC::DataCopyParams p;
    p.blockCount = N * sizeof(bfloat16_t) / 32;
    p.blockLen = M;
    p.srcStride = SrcGap;
    p.dstStride = DstGap;
    AscendC::DataCopy(l1.ReinterpretCast<bfloat16_t>(), ub.ReinterpretCast<bfloat16_t>(), p);
}

template <class Layout> class VectorDataMove : public ScheduleKernel
{
protected:
    using Head = VectorCompute<Layout>;
    __aicore__ inline void ub_to_l1_v_kds(Head &head, uint32_t v_kds1, uint32_t v_kds1_ub)
    {
        auto v_kds1_ub_addr = Ub(Layout::addrUB[v_kds1_ub] * 512);
        auto v_kds1_addr = L1b(Layout::addrL1[v_kds1] * 1024 + 16 * 16 * 2 * head.subid);
        CopyNz<16, 128, 1, 16>(v_kds1_ub_addr, v_kds1_addr);
    }

    // EarlyReady signals QD or KI as soon as its transfer completes, before the other operands.
    template <bool EarlyReady = false>
    __aicore__ inline void ub_to_l1_qdkd(Head &head, uint32_t qd, uint32_t kd, uint32_t kd2, uint32_t qd2,
                                         uint32_t qd_ub, uint32_t kd_ub, uint32_t kd2_ub, uint32_t qd2_ub)
    {
        auto qd_ub_addr = Ub(Layout::addrUB[qd_ub] * 512);
        auto qd2_ub_addr = Ub(Layout::addrUB[qd2_ub] * 512);
        auto kd_ub_addr = Ub(Layout::addrUB[kd_ub] * 512);
        auto kd2_ub_addr = Ub(Layout::addrUB[kd2_ub] * 512);
        auto qd_addr = L1b(Layout::addrL1[qd] * 1024 + 32 * 128 * 2 * head.subid);
        auto qd2_addr = L1b(Layout::addrL1[qd2] * 1024 + 16 * 128 * 2 * head.subid);
        auto kd_addr = L1b(Layout::addrL1[kd] * 1024 + 32 * 128 * 2 * head.subid);
        auto kd2_addr = L1b(Layout::addrL1[kd2] * 1024 + 16 * 128 * 2 * head.subid);
        CopyNz<32, 128, 1, 0>(qd_ub_addr, qd_addr);
        CopyNz<16, 128, 1, 0>(qd2_ub_addr, qd2_addr);
        if constexpr (EarlyReady)
        {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd);
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd2);
        }
        CopyNz<32, 128, 1, 0>(kd_ub_addr, kd_addr);
        CopyNz<16, 128, 1, 0>(kd2_ub_addr, kd2_addr);
    }

    template <bool EarlyReady = false>
    __aicore__ inline void ub_to_l1_kikr(Head &head, uint32_t ki, uint32_t kr, uint32_t gamma, uint32_t beta,
                                         uint32_t ki_ub, uint32_t kr_ub, uint32_t gamma_pre_ub, uint32_t beta_ub)
    {
        auto ki_ub_addr = Ub(Layout::addrUB[ki_ub] * 512);
        auto kr_ub_addr = Ub(Layout::addrUB[kr_ub] * 512);
        auto gamma_ub_addr = Ub(Layout::addrUB[gamma_pre_ub] * 512);
        auto beta_ub_addr = Ub(Layout::addrUB[beta_ub] * 512);
        auto ki_addr = L1b(Layout::addrL1[ki] * 1024 + 32 * 128 * 2 * head.subid);
        auto kr_addr = L1b(Layout::addrL1[kr] * 1024 + 32 * 128 * 2 * head.subid);
        auto gamma_addr = L1b(Layout::addrL1[gamma] * 1024 + 512 * head.subid);
        auto beta_addr = L1b(Layout::addrL1[beta] * 1024 + 128 * head.subid);
        if constexpr (Layout::Unroll == 1) {
            CopyNz<16, 128, 1, 0>(Ub(Layout::KiAUb * 512),
                                  L1b((Layout::KiAOffset(ki) + head.subid * 4) * 1024));
        }
        CopyNz<32, 128, 1, 0>(ki_ub_addr, ki_addr);
        if constexpr (EarlyReady)
        {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(ki);
        }
        CopyNz<32, 128, 1, 0>(kr_ub_addr, kr_addr);
        ub_l1_single<1, 128, 4>(gamma_ub_addr, gamma_addr);
        ub_l1_single<1, 32, 4>(beta_ub_addr, beta_addr);
    }

    __aicore__ inline void ub_to_l1_mqk(Head &head, uint32_t mqk, uint32_t mqk_ub)
    {
        auto mqk_ub_addr = Ub(Layout::addrUB[mqk_ub] * 512);
        auto mqk_addr = L1b(Layout::addrL1[mqk] * 1024 + 32 * 32 * 2 * head.subid);
        ub_l1_single<32, 32, 2>(mqk_ub_addr, mqk_addr);
    }

    __aicore__ inline void ub_to_gm_out(Head &head, int block, uint32_t src, uint32_t half)
    {
        head.StoreOutput(Layout::addrUB[src] * 512, block, half);
    }

    __aicore__ inline void ub_to_l1_mm(Head &head, uint32_t mm, uint32_t m_ub)
    {
        auto m_ub_addr = Ub(Layout::addrUB[m_ub] * 512);
        auto mm_addr = L1b(Layout::addrL1[mm] * 1024 + 32 * 32 * 2 * head.subid);
        ub_l1_single<32, 32, 2>(m_ub_addr, mm_addr);
    }

    // Only the first state read of a head can use the zero-initialized resident buffer.
    template <int Slot, bool Initial>
    __aicore__ inline void ub_to_l1_state(Head &head, int step, uint32_t dst, uint32_t src)
    {
        auto state = Ub(Layout::addrUB[src] * 512);
        if constexpr (Initial)
        {
            if (step == 0 && !head.initial)
            {
                state = Ub(Layout::StateSlot(Slot) * 512);
            }
        }
        auto target = L1b(Layout::addrL1[dst] * 1024 + 64 * 16 * 2 * head.subid);
        CopyNz<64, 128, 0, 64>(state, target);
    }
};
} // namespace KdaForward::Chunk32
