#pragma once
#include "c_api/asc_cube.h"

namespace KdaForward::Chunk32 {
template <int M>
__aicore__ inline void CopyNzPair(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> src)
{
    // Independent NZ tiles split along M. Keep the original per-tile completion events.
    asc_copy_l0c2ub((__ubuf__ float *)dst.GetPhyAddr(), (__cc__ float *)src.GetPhyAddr(),
                     32, M, M * 8, M, 1, false, 0, 0, static_cast<uint64_t>(QuantMode_t::NoQuant),
                     0, false, false, static_cast<uint64_t>(QuantMode_post::NoConv),
                     0, false, 0, false, false, false, false);
}

__aicore__ inline void CopyBf16Pair(AscendC::LocalTensor<bfloat16_t> dst, AscendC::LocalTensor<float> src)
{
    static constexpr AscendC::FixpipeConfig cfg = {AscendC::CO2Layout::ROW_MAJOR, true};
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> p;
    p.nSize = 128;
    p.mSize = 32;
    p.srcStride = 32;
    p.dstStride = 128;
    p.quantPre = QuantMode_t::F322BF16;
    p.dualDstCtl = 1;
    AscendC::Fixpipe<bfloat16_t, float, cfg>(dst, src, p);
}
} // namespace KdaForward::Chunk32

namespace KdaForward::Chunk32
{
template <class Layout> class CubeOps : public ScheduleKernel
{
public:
    __aicore__ inline void SetExport(const ExportBuffers &exports, uint64_t offset, uint64_t stride, uint64_t tokens)
    {
        vNew = (__gm__ bfloat16_t *)exports.vNew + offset * 128;
        akk = (__gm__ bfloat16_t *)exports.akk + offset * 32;
        headStride = stride;
        length = tokens;
    }

protected:
    __gm__ bfloat16_t *vNew, *akk;
    uint64_t headStride, length;
    __aicore__ inline void matmul_y(uint32_t y1_c, uint32_t y1_a, uint32_t y1_b)
    {
        auto m_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[y1_a] * 1024);
        auto v_kds_l0b_addr = L0b<bfloat16_t>(Layout::addrL0B[y1_b] * 1024);
        auto y_l0c_addr = L0c<float>(Layout::addrL0C[y1_c] * 1024);
        mmad<32, 32, 128>(y_l0c_addr, m_l0a_addr, v_kds_l0b_addr);
    }

    __aicore__ inline void matmul_iter_out(uint32_t out1_c, uint32_t s1_delta_c1, uint32_t s1_delta_c2,
                                           uint32_t s1_delta_c3, uint32_t s1_delta_c4, uint32_t iter_out1_a,
                                           uint32_t iter_out1_b, uint32_t qds1_c)
    {
        auto kr_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[iter_out1_a] * 1024);
        auto mqk_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[iter_out1_a] * 1024 + 32 * 128 * 2);
        auto y_l0b_addr1 = L0b<bfloat16_t>(Layout::addrL0B[iter_out1_b] * 1024);
        auto y_l0b_addr2 = L0b<bfloat16_t>(Layout::addrL0B[iter_out1_b] * 1024 + 32 * 32 * 2);
        auto y_l0b_addr3 = L0b<bfloat16_t>(Layout::addrL0B[iter_out1_b] * 1024 + 32 * 32 * 2 * 2);
        auto y_l0b_addr4 = L0b<bfloat16_t>(Layout::addrL0B[iter_out1_b] * 1024 + 32 * 32 * 2 * 3);
        auto s_delta_l0c_addr1 = L0c<float>(Layout::addrL0C[s1_delta_c1] * 1024);
        auto s_delta_l0c_addr2 = L0c<float>(Layout::addrL0C[s1_delta_c2] * 1024);
        auto s_delta_l0c_addr3 = L0c<float>(Layout::addrL0C[s1_delta_c3] * 1024);
        auto s_delta_l0c_addr4 = L0c<float>(Layout::addrL0C[s1_delta_c4] * 1024);
        auto out_l0c_addr1 = L0c<float>(Layout::addrL0C[out1_c] * 1024);
        auto out_l0c_addr2 = L0c<float>(Layout::addrL0C[out1_c] * 1024 + 32 * 32 * 4);
        auto out_l0c_addr3 = L0c<float>(Layout::addrL0C[out1_c] * 1024 + 32 * 32 * 4 * 2);
        auto out_l0c_addr4 = L0c<float>(Layout::addrL0C[out1_c] * 1024 + 32 * 32 * 4 * 3);
        mmad<128, 32, 32>(s_delta_l0c_addr1, kr_l0a_addr, y_l0b_addr1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c1);
        mmad<128, 32, 32>(s_delta_l0c_addr2, kr_l0a_addr, y_l0b_addr2);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c2);
        mmad<128, 32, 32>(s_delta_l0c_addr3, kr_l0a_addr, y_l0b_addr3);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c3);
        mmad<128, 32, 32>(s_delta_l0c_addr4, kr_l0a_addr, y_l0b_addr4);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c4);
        mmad_acc<32, 32, 32>(out_l0c_addr1, mqk_l0a_addr, y_l0b_addr1);
        mmad_acc<32, 32, 32>(out_l0c_addr2, mqk_l0a_addr, y_l0b_addr2);
        mmad_acc<32, 32, 32>(out_l0c_addr3, mqk_l0a_addr, y_l0b_addr3);
        mmad_acc<32, 32, 32>(out_l0c_addr4, mqk_l0a_addr, y_l0b_addr4);
    }

    __aicore__ inline void matmul_dki(uint32_t kdki_c, uint32_t kdki_a, uint32_t kdki_b)
    {
        auto kd_l0a_addr1 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024);
        auto kd_l0a_addr2 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024 + 32 * 128 * 2);
        auto kd2_l0a_addr1 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024 + 2 * 32 * 128 * 2);
        auto kd2_l0a_addr2 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024 + 2 * 32 * 128 * 2 + 16 * 128 * 2);
        auto ki1_l0b_addr1 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024);
        auto ki2_l0b_addr1 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024 + 16 * 128 * 2);
        auto ki1_l0b_addr2 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024 + 32 * 128 * 2);
        auto ki2_l0b_addr2 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024 + 16 * 128 * 2 + 32 * 128 * 2);
        auto kdki1_l0c_addr1 = L0c<float>(Layout::addrL0C[kdki_c] * 1024);
        auto kdki1_l0c_addr2 = L0c<float>(Layout::addrL0C[kdki_c] * 1024 + 32 * 16 * 4);
        auto kdki2_l0c_addr1 = L0c<float>(Layout::addrL0C[kdki_c] * 1024 + 64 * 16 * 4 + 16 * 16 * 4 * 1);
        auto kdki2_l0c_addr2 = L0c<float>(Layout::addrL0C[kdki_c] * 1024 + 64 * 16 * 4 + 16 * 16 * 4 * 3);
        mmad<32, 128, 16>(kdki1_l0c_addr1, kd_l0a_addr1, ki1_l0b_addr1);
        mmad<32, 128, 16>(kdki1_l0c_addr2, kd_l0a_addr2, ki1_l0b_addr2);
        mmad<16, 128, 16>(kdki2_l0c_addr1, kd2_l0a_addr1, ki2_l0b_addr1);
        mmad<16, 128, 16>(kdki2_l0c_addr2, kd2_l0a_addr2, ki2_l0b_addr2);
    }

    // H1U2 can release KDS to FIX before QDS finishes.
    template <bool SignalKds = false>
    __aicore__ inline void matmul_kds_qds(uint32_t kds1_c, uint32_t qds1_c, uint32_t kds_qds1_a,
                                          uint32_t kds_qds1_b)
    {
        auto kd_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[kds_qds1_a] * 1024);
        auto qd_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[kds_qds1_a] * 1024 + 32 * 128 * 2);
        auto s_l0b_addr = L0b<bfloat16_t>(Layout::addrL0B[kds_qds1_b] * 1024);
        auto kds_l0c_addr = L0c<float>(Layout::addrL0C[kds1_c] * 1024);
        auto qds_l0c_addr = L0c<float>(Layout::addrL0C[qds1_c] * 1024);
        mmad<32, 128, 128>(kds_l0c_addr, kd_l0a_addr, s_l0b_addr);
        if constexpr (SignalKds)
        {
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds1_c);
        }
        mmad<32, 128, 128>(qds_l0c_addr, qd_l0a_addr, s_l0b_addr);
    }

    __aicore__ inline void matmul_mm(uint32_t mm1_c, uint32_t mm1_a, uint32_t mm1_b)
    {
        auto inv_b_l0a_addr1 = L0a<bfloat16_t>(Layout::addrL0A[mm1_a] * 1024);
        auto inv_b_l0a_addr2 = L0a<bfloat16_t>(Layout::addrL0A[mm1_a] * 1024 + 16 * 16 * 2);
        auto inv_a_l0b_addr1 = L0b<bfloat16_t>(Layout::addrL0B[mm1_b] * 1024);
        auto inv_a_l0b_addr2 = L0b<bfloat16_t>(Layout::addrL0B[mm1_b] * 1024 + 16 * 16 * 2);
        auto mm_l0c_addr1 = L0c<float>(Layout::addrL0C[mm1_c] * 1024);
        auto mm_l0c_addr2 = L0c<float>(Layout::addrL0C[mm1_c] * 1024 + 16 * 16 * 4);
        mmad<16, 16, 16>(mm_l0c_addr1, inv_b_l0a_addr1, inv_a_l0b_addr1);
        mmad<16, 16, 16>(mm_l0c_addr2, inv_b_l0a_addr2, inv_a_l0b_addr2);
    }

    __aicore__ inline void l1_to_l0ab_y1(uint32_t y1_a, uint32_t y1_b, uint32_t m, uint32_t v_kds1)
    {
        auto m1_addr = L1b<bfloat16_t>(Layout::addrL1[m] * 1024);
        auto v_kds1_addr = L1b<bfloat16_t>(Layout::addrL1[v_kds1] * 1024);
        auto m_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[y1_a] * 1024);
        auto v_kds_l0b_addr = L0b<bfloat16_t>(Layout::addrL0B[y1_b] * 1024);
        copy_l1_to_l0a<32, 32, 0>(m1_addr, m_l0a_addr);
        copy_l1_to_l0b_transpose<32, 128, 0>(v_kds1_addr, v_kds_l0b_addr);
    }

    __aicore__ inline void l1_to_l0ab_iter_out1(uint32_t iter_out1_a, uint32_t iter_out1_b, uint32_t kr,
                                                uint32_t mqk, uint32_t y1)
    {
        auto kr1_addr = L1b<bfloat16_t>(Layout::addrL1[kr] * 1024);
        auto mqk1_addr = L1b<bfloat16_t>(Layout::addrL1[mqk] * 1024);
        auto y1_addr1 = L1b<bfloat16_t>(Layout::addrL1[y1] * 1024);
        auto y1_addr2 = L1b<bfloat16_t>(Layout::addrL1[y1] * 1024 + 32 * 32 * 2);
        auto y1_addr3 = L1b<bfloat16_t>(Layout::addrL1[y1] * 1024 + 32 * 32 * 2 * 2);
        auto y1_addr4 = L1b<bfloat16_t>(Layout::addrL1[y1] * 1024 + 32 * 32 * 2 * 3);
        auto kr_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[iter_out1_a] * 1024);
        auto mqk_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[iter_out1_a] * 1024 + 32 * 128 * 2);
        auto y_l0b_addr1 = L0b<bfloat16_t>(Layout::addrL0B[iter_out1_b] * 1024);
        auto y_l0b_addr2 = L0b<bfloat16_t>(Layout::addrL0B[iter_out1_b] * 1024 + 32 * 32 * 2);
        auto y_l0b_addr3 = L0b<bfloat16_t>(Layout::addrL0B[iter_out1_b] * 1024 + 32 * 32 * 2 * 2);
        auto y_l0b_addr4 = L0b<bfloat16_t>(Layout::addrL0B[iter_out1_b] * 1024 + 32 * 32 * 2 * 3);
        copy_l1_to_l0a_transpose<32, 128, 0>(kr1_addr, kr_l0a_addr);
        copy_l1_to_l0a<32, 32, 0>(mqk1_addr, mqk_l0a_addr);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr1, y_l0b_addr1);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr2, y_l0b_addr2);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr3, y_l0b_addr3);
        copy_l1_to_l0b_transpose<32, 32, 0>(y1_addr4, y_l0b_addr4);
    }

    __aicore__ inline void l1_to_l0ab_dki(uint32_t kdki_a, uint32_t kdki_b, uint32_t kd, uint32_t kd2, uint32_t ki)
    {
        auto kd_addr1 = L1b<bfloat16_t>(Layout::addrL1[kd] * 1024);
        auto kd_addr2 = L1b<bfloat16_t>(Layout::addrL1[kd] * 1024 + 32 * 128 * 2);
        auto kd2_addr1 = L1b<bfloat16_t>(Layout::addrL1[kd2] * 1024);
        auto kd2_addr2 = L1b<bfloat16_t>(Layout::addrL1[kd2] * 1024 + 16 * 128 * 2);
        auto ki1_addr1 = L1b<bfloat16_t>(Layout::addrL1[ki] * 1024);
        auto ki2_addr1 = L1b<bfloat16_t>(Layout::addrL1[ki] * 1024 + 16 * 16 * 2);
        auto ki1_addr2 = L1b<bfloat16_t>(Layout::addrL1[ki] * 1024 + 32 * 128 * 2);
        auto ki2_addr2 = L1b<bfloat16_t>(Layout::addrL1[ki] * 1024 + 16 * 16 * 2 + 32 * 128 * 2);
        auto kd_l0a_addr1 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024);
        auto kd_l0a_addr2 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024 + 32 * 128 * 2);
        auto kd2_l0a_addr1 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024 + 2 * 32 * 128 * 2);
        auto kd2_l0a_addr2 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024 + 2 * 32 * 128 * 2 + 16 * 128 * 2);
        auto ki1_l0b_addr1 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024);
        auto ki2_l0b_addr1 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024 + 16 * 128 * 2);
        auto ki1_l0b_addr2 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024 + 32 * 128 * 2);
        auto ki2_l0b_addr2 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024 + 16 * 128 * 2 + 32 * 128 * 2);
        copy_l1_to_l0a<32, 128, 0>(kd_addr1, kd_l0a_addr1);
        copy_l1_to_l0a<32, 128, 0>(kd_addr2, kd_l0a_addr2);
        copy_l1_to_l0a<16, 128, 0>(kd2_addr1, kd2_l0a_addr1);
        copy_l1_to_l0a<16, 128, 0>(kd2_addr2, kd2_l0a_addr2);
        copy_l1_to_l0b<16, 128, 16>(ki1_addr1, ki1_l0b_addr1);
        copy_l1_to_l0b<16, 128, 16>(ki2_addr1, ki2_l0b_addr1);
        copy_l1_to_l0b<16, 128, 16>(ki1_addr2, ki1_l0b_addr2);
        copy_l1_to_l0b<16, 128, 16>(ki2_addr2, ki2_l0b_addr2);
    }

    __aicore__ inline void prefetch_d2(uint32_t kds_qds2_a, uint32_t kd, uint32_t qd)
    {
        auto kd_addr2 = L1b<bfloat16_t>(Layout::addrL1[kd] * 1024 + 32 * 128 * 2);
        auto qd_addr2 = L1b<bfloat16_t>(Layout::addrL1[qd] * 1024 + 32 * 128 * 2);
        auto kd_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[kds_qds2_a] * 1024);
        auto qd_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[kds_qds2_a] * 1024 + 32 * 128 * 2);
        copy_l1_to_l0a<32, 128, 0>(kd_addr2, kd_l0a_addr);
        copy_l1_to_l0a<32, 128, 0>(qd_addr2, qd_l0a_addr);
    }

    __aicore__ inline void l1_to_ub_gamma(uint32_t gamma_ub, uint32_t beta2_ub, uint32_t gamma, uint32_t beta)
    {
        auto gamma_ub_addr = Ub<float>(Layout::addrUB[gamma_ub] * 512);
        auto beta_ub_addr = Ub<float>(Layout::addrUB[beta2_ub] * 512);
        auto gamma_addr = L1b<float>(Layout::addrL1[gamma] * 1024);
        auto beta_addr = L1b<float>(Layout::addrL1[beta] * 1024);
        copy_l1_to_ub<0, 256, 4>(gamma_ub_addr, gamma_addr);
        copy_l1_to_ub<0, 64, 4>(beta_ub_addr, beta_addr);
        copy_l1_to_ub<1, 256, 4>(gamma_ub_addr, gamma_addr);
        copy_l1_to_ub<1, 64, 4>(beta_ub_addr, beta_addr);
    }

    __aicore__ inline void l1_to_l0ab_y2(uint32_t y2_a, uint32_t y2_b, uint32_t m, uint32_t v_kds2)
    {
        auto m2_addr = L1b<bfloat16_t>(Layout::addrL1[m] * 1024 + 32 * 32 * 2);
        auto v_kds2_addr = L1b<bfloat16_t>(Layout::addrL1[v_kds2] * 1024);
        auto m_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[y2_a] * 1024);
        auto v_kds_l0b_addr = L0b<bfloat16_t>(Layout::addrL0B[y2_b] * 1024);
        copy_l1_to_l0a<32, 32, 0>(m2_addr, m_l0a_addr);
        copy_l1_to_l0b_transpose<32, 128, 0>(v_kds2_addr, v_kds_l0b_addr);
    }

    __aicore__ inline void l1_to_l0ab_iter_out2(uint32_t iter_out2_a, uint32_t iter_out2_b, uint32_t kr,
                                                uint32_t mqk, uint32_t y2)
    {
        auto kr2_addr = L1b<bfloat16_t>(Layout::addrL1[kr] * 1024 + 32 * 128 * 2);
        auto mqk2_addr = L1b<bfloat16_t>(Layout::addrL1[mqk] * 1024 + 32 * 32 * 2);
        auto y2_addr1 = L1b<bfloat16_t>(Layout::addrL1[y2] * 1024);
        auto y2_addr2 = L1b<bfloat16_t>(Layout::addrL1[y2] * 1024 + 32 * 32 * 2);
        auto y2_addr3 = L1b<bfloat16_t>(Layout::addrL1[y2] * 1024 + 32 * 32 * 2 * 2);
        auto y2_addr4 = L1b<bfloat16_t>(Layout::addrL1[y2] * 1024 + 32 * 32 * 2 * 3);
        auto kr_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[iter_out2_a] * 1024);
        auto mqk_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[iter_out2_a] * 1024 + 32 * 128 * 2);
        auto y_l0b_addr1 = L0b<bfloat16_t>(Layout::addrL0B[iter_out2_b] * 1024);
        auto y_l0b_addr2 = L0b<bfloat16_t>(Layout::addrL0B[iter_out2_b] * 1024 + 32 * 32 * 2);
        auto y_l0b_addr3 = L0b<bfloat16_t>(Layout::addrL0B[iter_out2_b] * 1024 + 32 * 32 * 2 * 2);
        auto y_l0b_addr4 = L0b<bfloat16_t>(Layout::addrL0B[iter_out2_b] * 1024 + 32 * 32 * 2 * 3);
        copy_l1_to_l0a_transpose<32, 128, 0>(kr2_addr, kr_l0a_addr);
        copy_l1_to_l0a<32, 32, 0>(mqk2_addr, mqk_l0a_addr);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr1, y_l0b_addr1);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr2, y_l0b_addr2);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr3, y_l0b_addr3);
        copy_l1_to_l0b_transpose<32, 32, 0>(y2_addr4, y_l0b_addr4);
    }

    __aicore__ inline void prefetch_d1(uint32_t kds_qds1_a, uint32_t kd, uint32_t qd)
    {
        auto kd_addr1 = L1b<bfloat16_t>(Layout::addrL1[kd] * 1024);
        auto qd_addr1 = L1b<bfloat16_t>(Layout::addrL1[qd] * 1024);
        auto kd_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[kds_qds1_a] * 1024);
        auto qd_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[kds_qds1_a] * 1024 + 32 * 128 * 2);
        copy_l1_to_l0a<32, 128, 0>(kd_addr1, kd_l0a_addr);
        copy_l1_to_l0a<32, 128, 0>(qd_addr1, qd_l0a_addr);
    }

    __aicore__ inline void l1_to_l0ab_mm1(uint32_t mm1_a, uint32_t mm1_b, uint32_t mm)
    {
        auto inv_a_addr1 = L1b<bfloat16_t>(Layout::addrL1[mm] * 1024);
        auto inv_a_addr2 = L1b<bfloat16_t>(Layout::addrL1[mm] * 1024 + 32 * 32 * 2);
        auto inv_b_addr1 = L1b<bfloat16_t>(Layout::addrL1[mm] * 1024 + 16 * 16 * 2);
        auto inv_b_addr2 = L1b<bfloat16_t>(Layout::addrL1[mm] * 1024 + 16 * 16 * 2 + 32 * 32 * 2);
        auto inv_b_l0a_addr1 = L0a<bfloat16_t>(Layout::addrL0A[mm1_a] * 1024);
        auto inv_b_l0a_addr2 = L0a<bfloat16_t>(Layout::addrL0A[mm1_a] * 1024 + 16 * 16 * 2);
        auto inv_a_l0b_addr1 = L0b<bfloat16_t>(Layout::addrL0B[mm1_b] * 1024);
        auto inv_a_l0b_addr2 = L0b<bfloat16_t>(Layout::addrL0B[mm1_b] * 1024 + 16 * 16 * 2);
        copy_l1_to_l0a<16, 16, 0>(inv_b_addr1, inv_b_l0a_addr1);
        copy_l1_to_l0a<16, 16, 0>(inv_b_addr2, inv_b_l0a_addr2);
        copy_l1_to_l0b_transpose<16, 16, 0>(inv_a_addr1, inv_a_l0b_addr1);
        copy_l1_to_l0b_transpose<16, 16, 0>(inv_a_addr2, inv_a_l0b_addr2);
    }

    __aicore__ inline void l1_to_l0ab_mm2(uint32_t mm2_a, uint32_t mm2_b, uint32_t mmt, uint32_t mm, uint32_t mm1)
    {
        auto inv_c_addr1 = L1b<bfloat16_t>(Layout::addrL1[mm] * 1024 + 16 * 16 * 2 * 3);
        auto inv_c_addr2 = L1b<bfloat16_t>(Layout::addrL1[mm] * 1024 + 16 * 16 * 2 * 3 + 32 * 32 * 2);
        auto mm1_addr1 = L1b<bfloat16_t>(Layout::addrL1[mm1] * 1024);
        auto mm1_addr2 = L1b<bfloat16_t>(Layout::addrL1[mm1] * 1024 + 16 * 16 * 2);
        auto inv_c_l0a_addr1 = L0a<bfloat16_t>(Layout::addrL0A[mm2_a] * 1024);
        auto inv_c_l0a_addr2 = L0a<bfloat16_t>(Layout::addrL0A[mm2_a] * 1024 + 16 * 16 * 2);
        auto mm1_l0b_addr1 = L0b<bfloat16_t>(Layout::addrL0B[mm2_b] * 1024);
        auto mm1_l0b_addr2 = L0b<bfloat16_t>(Layout::addrL0B[mm2_b] * 1024 + 16 * 16 * 2);
        copy_l1_to_l0a<16, 16, 0>(inv_c_addr1, inv_c_l0a_addr1);
        copy_l1_to_l0a<16, 16, 0>(inv_c_addr2, inv_c_l0a_addr2);
        copy_l1_to_l0b_transpose<16, 16, 0>(mm1_addr1, mm1_l0b_addr1);
        copy_l1_to_l0b_transpose<16, 16, 0>(mm1_addr2, mm1_l0b_addr2);
    }

    template <int Rows, int Cols, int Stride>
    __aicore__ inline void StoreC(__gm__ bfloat16_t *base, AscendC::LocalTensor<float> src, uint64_t row, int lane)
    {
        if (row < length) {
            AscendC::SetFixpipeNz2ndFlag(1, 1, 1);
            AscendC::DataCopyCO12DstParams params{};
            params.nSize = Cols;
            params.mSize = length - row < Rows ? length - row : Rows;
            params.dstStride = Stride;
            params.srcStride = Rows;
            params.quantPre = QuantMode_t::F322BF16;
            params.nz2ndEn = true;
            AscendC::GlobalTensor<bfloat16_t> dst;
            dst.SetGlobalBuffer(base + (row + (Layout::Unroll == 1 ? lane * headStride : 0)) * Stride);
            AscendC::DataCopy(dst, src, params);
        }
    }

    __aicore__ inline void l0c_to_l1_mm2(uint32_t m, uint32_t mm2_c, int step, int lane)
    {
        auto mm2_l0c_addr1 = L0c<float>(Layout::addrL0C[mm2_c] * 1024);
        auto mm2_l0c_addr2 = L0c<float>(Layout::addrL0C[mm2_c] * 1024 + 16 * 16 * 4);
        auto m_addr1 = L1b<bfloat16_t>(Layout::addrL1[m] * 1024 + 16 * 16 * 2);
        auto m_addr2 = L1b<bfloat16_t>(Layout::addrL1[m] * 1024 + 16 * 16 * 2 + 32 * 32 * 2);
        copy_l0c_to_l1_bf16<16, 16>(m_addr1, mm2_l0c_addr1);
        copy_l0c_to_l1_bf16<16, 16>(m_addr2, mm2_l0c_addr2);
        // Only the second Cube product contains the completed lower-left inverse.
        const uint64_t row = 64ULL * (Layout::Unroll * step + (Layout::Unroll == 2 ? lane : 0));
        StoreC<16, 16, 32>(akk, mm2_l0c_addr1, row + 16, lane);
        StoreC<16, 16, 32>(akk, mm2_l0c_addr2, row + 48, lane);
    }

    __aicore__ inline void l0c_to_l1_y(uint32_t y1, uint32_t y1_c, int step, int lane, int half)
    {
        auto y1_l0c_addr = L0c<float>(Layout::addrL0C[y1_c] * 1024);
        auto y1_l1_addr = L1b<bfloat16_t>(Layout::addrL1[y1] * 1024);
        copy_l0c_to_l1_bf16<32, 128>(y1_l1_addr, y1_l0c_addr);
        const uint64_t row = 64ULL * (Layout::Unroll * step + (Layout::Unroll == 2 ? lane : 0)) + half * 32;
        StoreC<32, 128, 128>(vNew, y1_l0c_addr, row, lane);
    }

    __aicore__ inline void l0c_to_ub_delta(uint32_t s1_delta_ub1, uint32_t s1_delta_c1)
    {
        auto s_delta_l0c_addr1 = L0c<float>(Layout::addrL0C[s1_delta_c1] * 1024);
        auto s_delta_ub_addr1 = Ub<float>(Layout::addrUB[s1_delta_ub1] * 512);
        CopyNzPair<128>(s_delta_ub_addr1, s_delta_l0c_addr1);
    }

    __aicore__ inline void l0c_to_ub_dki(uint32_t kdki_ub, uint32_t kdki_c)
    {
        auto kdki_l0c_addr = L0c<float>(Layout::addrL0C[kdki_c] * 1024);
        auto kdki_ub_addr = Ub<float>(Layout::addrUB[kdki_ub] * 512);
        CopyNzPair<64>(kdki_ub_addr, kdki_l0c_addr);
    }

    // H2U1 writes each AIV separately. H1U2 uses one paired Fixpipe transfer.
    template <bool Paired> __aicore__ inline void l0c_to_ub_bf16_pair(uint32_t kds1_ub, uint32_t kds1_c)
    {
        auto kds_l0c_addr1 = L0c<float>(Layout::addrL0C[kds1_c] * 1024);
        auto kds_ub_addr = Ub<bfloat16_t>(Layout::addrUB[kds1_ub] * 512);
        if constexpr (Paired)
        {
            CopyBf16Pair(kds_ub_addr, kds_l0c_addr1);
        }
        else
        {
            auto kds_l0c_addr2 = L0c<float>(Layout::addrL0C[kds1_c] * 1024 + 16 * 16 * 4);
            copy_l0c_to_ub_bf16<true, 0, 32, 128>(kds_ub_addr, kds_l0c_addr1);
            copy_l0c_to_ub_bf16<true, 1, 32, 128>(kds_ub_addr, kds_l0c_addr2);
        }
    }

    __aicore__ inline void l0c_to_l1_mm1(uint32_t mm1, uint32_t mm1_c)
    {
        auto mm1_l0c_addr1 = L0c<float>(Layout::addrL0C[mm1_c] * 1024);
        auto mm1_l0c_addr2 = L0c<float>(Layout::addrL0C[mm1_c] * 1024 + 16 * 16 * 4);
        auto mm1_addr1 = L1b<bfloat16_t>(Layout::addrL1[mm1] * 1024);
        auto mm1_addr2 = L1b<bfloat16_t>(Layout::addrL1[mm1] * 1024 + 16 * 16 * 2);
        copy_l0c_to_l1_bf16<16, 16>(mm1_addr1, mm1_l0c_addr1);
        copy_l0c_to_l1_bf16<16, 16>(mm1_addr2, mm1_l0c_addr2);
    }

    __aicore__ inline void load_state_l0b(uint32_t dst, uint32_t src)
    {
        auto s = L1b<bfloat16_t>(Layout::addrL1[src] * 1024);
        auto b = L0b<bfloat16_t>(Layout::addrL0B[dst] * 1024);
        copy_l1_to_l0b_transpose<128, 128, 0>(s, b);
    }
};
} // namespace KdaForward::Chunk32
