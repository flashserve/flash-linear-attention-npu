#pragma once

#include "chunk_kda_fwd_32_common.h"
#include "c_api/asc_cube.h"

namespace KdaForward::Chunk32
{
constexpr uint32_t l0a_window_bytes = 64 * 1024;
constexpr uint32_t l0b_window_bytes = 64 * 1024;
constexpr uint32_t l0c_window_bytes = 256 * 1024;
constexpr uint32_t ub_window_bytes = 248 * 1024;

template <typename U>
__aicore__ inline AscendC::LocalTensor<U> L0a(uint32_t byteOff)
{
    return AscendC::LocalTensor<U>(AscendC::TPosition::A2, byteOff, (l0a_window_bytes - byteOff) / sizeof(U));
}

template <typename U>
__aicore__ inline AscendC::LocalTensor<U> L0b(uint32_t byteOff)
{
    return AscendC::LocalTensor<U>(AscendC::TPosition::B2, byteOff, (l0b_window_bytes - byteOff) / sizeof(U));
}

template <typename U>
__aicore__ inline AscendC::LocalTensor<U> L0c(uint32_t byteOff)
{
    return AscendC::LocalTensor<U>(AscendC::TPosition::CO1, byteOff, (l0c_window_bytes - byteOff) / sizeof(U));
}

template <typename U>
__aicore__ inline AscendC::LocalTensor<U> L1b(uint32_t byteOff)
{
    return AscendC::LocalTensor<U>(AscendC::TPosition::A1, byteOff, (l1_window_bytes - byteOff) / sizeof(U));
}

template <typename U>
__aicore__ inline AscendC::LocalTensor<U> Ub(uint32_t byteOff)
{
    return AscendC::LocalTensor<U>(AscendC::TPosition::VECCALC, byteOff, (ub_window_bytes - byteOff) / sizeof(U));
}

template <uint64_t M, uint64_t N, uint64_t Gap, bool Transpose = false>
__aicore__ inline void LoadL0(const AscendC::LocalTensor<bfloat16_t> &src,
                              const AscendC::LocalTensor<bfloat16_t> &dst)
{
    AscendC::LoadData2DParamsV2 p;
    p.mStartPosition = 0;
    p.kStartPosition = 0;
    p.mStep = M / fractal_len;
    p.kStep = N / fractal_len;
    p.srcStride = (M + Gap) / fractal_len;
    p.dstStride = (Transpose ? N : M) / fractal_len;
    p.ifTranspose = Transpose;
    p.sid = 0;
    AscendC::LoadData(dst, src, p);
}

template <uint64_t M, uint64_t N>
__aicore__ inline void copy_l0c_to_l1_bf16(const AscendC::LocalTensor<bfloat16_t> &l1,
                                           const AscendC::LocalTensor<float> &l0c)
{
    AscendC::DataCopyCO12DstParams p;
    p.nSize = N;
    p.mSize = M;
    p.dstStride = M;
    p.srcStride = M;
    p.quantPre = QuantMode_t::F322BF16;
    p.nz2ndEn = false;
    AscendC::DataCopy(l1, l0c, p);
}

template <uint64_t M, uint64_t K, uint64_t N, bool Accumulate = false>
__aicore__ inline void Matmul(const AscendC::LocalTensor<float> &c,
                              const AscendC::LocalTensor<bfloat16_t> &a,
                              const AscendC::LocalTensor<bfloat16_t> &b)
{
    AscendC::MmadParams p;
    p.m = M;
    p.n = N;
    p.k = K;
    p.unitFlag = 0;
    p.cmatrixSource = false;
    p.cmatrixInitVal = !Accumulate;
    p.disableGemv = true;
    AscendC::Mmad(c, a, b, p);
}

template <int M>
__aicore__ inline void CopyNzPair(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> src)
{
    // Independent NZ tiles split along M. Keep the original per-tile completion events.
    asc_copy_l0c2ub((__ubuf__ float *)dst.GetPhyAddr(), (__cc__ float *)src.GetPhyAddr(),
                     32, M, M * 8, M, 1, false, 0, 0, static_cast<uint64_t>(QuantMode_t::NoQuant),
                     0, false, false, static_cast<uint64_t>(QuantMode_post::NoConv),
                     0, false, 0, false, false, false, false);
}

template <class Layout> class CubeOps : public ScheduleKernel
{
public:
    __aicore__ inline void Init()
    {
        constexpr uint32_t quant_pre_m1_shift = 13;
        constexpr uint32_t quant_pre_exponent_shift = 10;
        constexpr uint64_t quant_pre_ieee754_one_exponent = 127;
        constexpr uint64_t ctrl_hif8_mask = uint64_t{1} << 45;
        constexpr uint64_t ctrl_saturation_mask = uint64_t{1} << 48;
        constexpr uint64_t ctrl_mmad_n_first_mask = uint64_t{1} << 51;
        // SPR.QUANT_PRE[31:13]：M1 使用 TF32 位模式 1.0，符号位和尾数位均为 0。
        constexpr uint64_t quantPreM1 =
            (quant_pre_ieee754_one_exponent << quant_pre_exponent_shift) << quant_pre_m1_shift;
        set_quant_pre(quantPreM1);

        // loop3_size 为 1 时源/目的 stride 无效，因此只需配置低 16 位。
        constexpr uint64_t loop3Size = 1;
        set_loop3_para(loop3Size);

        // SPR.CTRL：关闭 HiF8，开启饱和模式，并选择 N-first mmad 方向。
        // CTRL[49] 的 FP8 NaN preservation mode 保持原值。
        uint64_t ctrl = get_ctrl();
        ctrl &= ~ctrl_hif8_mask;
        ctrl |= ctrl_saturation_mask | ctrl_mmad_n_first_mask;
        set_ctrl(ctrl);
    }

    __aicore__ inline void SetExport(const ExportBuffers &exports, uint64_t offset, uint64_t stride, uint64_t tokens)
    {
        vNew = (__gm__ bfloat16_t *)exports.vNew + offset * 128;
        headStride = stride;
        length = tokens;
    }

protected:
    __gm__ bfloat16_t *vNew = nullptr;
    uint64_t headStride = 0, length = 0;


    __aicore__ inline void stage_state_acc(uint32_t y1_c, uint32_t y1_a, uint32_t y1_b)
    {
        auto m_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[y1_a] * 1024);
        auto v_kds_l0b_addr = L0b<bfloat16_t>(Layout::addrL0B[y1_b] * 1024);
        auto y_l0c_addr = L0c<float>(Layout::addrL0C[y1_c] * 1024);
        Matmul<32, 32, 128>(y_l0c_addr, m_l0a_addr, v_kds_l0b_addr);
    }

    __aicore__ inline void stage_iter_out(uint32_t out1_c, uint32_t s1_delta_c1, uint32_t s1_delta_c2,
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
        Matmul<128, 32, 32>(s_delta_l0c_addr1, kr_l0a_addr, y_l0b_addr1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c1);
        Matmul<128, 32, 32>(s_delta_l0c_addr2, kr_l0a_addr, y_l0b_addr2);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c2);
        Matmul<128, 32, 32>(s_delta_l0c_addr3, kr_l0a_addr, y_l0b_addr3);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c3);
        Matmul<128, 32, 32>(s_delta_l0c_addr4, kr_l0a_addr, y_l0b_addr4);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(s1_delta_c4);
        Matmul<32, 32, 32, true>(out_l0c_addr1, mqk_l0a_addr, y_l0b_addr1);
        Matmul<32, 32, 32, true>(out_l0c_addr2, mqk_l0a_addr, y_l0b_addr2);
        Matmul<32, 32, 32, true>(out_l0c_addr3, mqk_l0a_addr, y_l0b_addr3);
        Matmul<32, 32, 32, true>(out_l0c_addr4, mqk_l0a_addr, y_l0b_addr4);
    }

    __aicore__ inline void stage_kplus_kminus(uint32_t kdki_c, uint32_t kdki_a, uint32_t kdki_b)
    {
        auto kd_l0a_addr1 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024);
        auto kd_l0a_addr2 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024 + 32 * 128 * 2);
        auto kd2_l0a_addr1 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024 + 2 * 32 * 128 * 2);
        auto kd2_l0a_addr2 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024 + 2 * 32 * 128 * 2 + 16 * 128 * 2);
        auto ki1_l0b_addr1 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024);
        auto ki2_l0b_addr1 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024 + 8 * 1024);
        auto ki1_l0b_addr2 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024 + 4 * 1024);
        auto ki2_l0b_addr2 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024 + 16 * 1024);
        // Each AIV receives [A, unused, B, C]. B and C share the same 16 query rows.
        auto kdki1_l0c_addr1 = L0c<float>(Layout::addrL0C[kdki_c] * 1024);
        auto kdki1_l0c_addr2 = L0c<float>(Layout::addrL0C[kdki_c] * 1024 + 32 * 16 * 4);
        auto kdki2_l0c_addr1 = L0c<float>(Layout::addrL0C[kdki_c] * 1024 + 64 * 16 * 4);
        auto kdki2_l0c_addr2 = L0c<float>(Layout::addrL0C[kdki_c] * 1024 + 64 * 16 * 4 + 16 * 16 * 4 * 2);
        Matmul<16, 128, 16>(kdki1_l0c_addr1, kd_l0a_addr1, ki1_l0b_addr1);
        Matmul<16, 128, 16>(kdki1_l0c_addr2, kd_l0a_addr2, ki1_l0b_addr2);
        Matmul<16, 128, 32>(kdki2_l0c_addr1, kd2_l0a_addr1, ki2_l0b_addr1);
        Matmul<16, 128, 32>(kdki2_l0c_addr2, kd2_l0a_addr2, ki2_l0b_addr2);
    }

    // H1U2 can release KDS to FIX before QDS finishes.
    template <bool SignalKds = false>
    __aicore__ inline void stage_kplus_qplus_score(uint32_t kds1_c, uint32_t qds1_c, uint32_t kds_qds1_a,
                                          uint32_t kds_qds1_b)
    {
        auto kd_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[kds_qds1_a] * 1024);
        auto qd_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[kds_qds1_a] * 1024 + 32 * 128 * 2);
        auto s_l0b_addr = L0b<bfloat16_t>(Layout::addrL0B[kds_qds1_b] * 1024);
        auto kds_l0c_addr = L0c<float>(Layout::addrL0C[kds1_c] * 1024);
        auto qds_l0c_addr = L0c<float>(Layout::addrL0C[qds1_c] * 1024);
        Matmul<32, 128, 128>(kds_l0c_addr, kd_l0a_addr, s_l0b_addr);
        if constexpr (SignalKds)
        {
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(kds1_c);
        }
        Matmul<32, 128, 128>(qds_l0c_addr, qd_l0a_addr, s_l0b_addr);
    }

    __aicore__ inline void stage_l0ab_y1(uint32_t y1_a, uint32_t y1_b, uint32_t m, uint32_t v_kds1)
    {
        auto m1_addr = L1b<bfloat16_t>(Layout::addrL1[m] * 1024);
        auto v_kds1_addr = L1b<bfloat16_t>(Layout::addrL1[v_kds1] * 1024);
        auto m_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[y1_a] * 1024);
        auto v_kds_l0b_addr = L0b<bfloat16_t>(Layout::addrL0B[y1_b] * 1024);
        LoadL0<32, 32, 0>(m1_addr, m_l0a_addr);
        LoadL0<32, 128, 0, true>(v_kds1_addr, v_kds_l0b_addr);
    }

    __aicore__ inline void stage_l0ab_iter_out_a(uint32_t iter_out1_a, uint32_t iter_out1_b, uint32_t kr,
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
        LoadL0<32, 128, 0, true>(kr1_addr, kr_l0a_addr);
        LoadL0<32, 32, 0>(mqk1_addr, mqk_l0a_addr);
        LoadL0<32, 32, 0, true>(y1_addr1, y_l0b_addr1);
        LoadL0<32, 32, 0, true>(y1_addr2, y_l0b_addr2);
        LoadL0<32, 32, 0, true>(y1_addr3, y_l0b_addr3);
        LoadL0<32, 32, 0, true>(y1_addr4, y_l0b_addr4);
    }

    template <bool EarlyQ = false, bool ReuseKi = false>
    __aicore__ inline void stage_l0ab_kplus_kminus(uint32_t kdki_a, uint32_t kdki_b, uint32_t kd, uint32_t kd2, uint32_t ki)
    {
        auto kd_addr1 = L1b<bfloat16_t>(Layout::addrL1[kd] * 1024);
        auto kd_addr2 = L1b<bfloat16_t>(Layout::addrL1[kd] * 1024 + 32 * 128 * 2);
        auto kd2_addr1 = L1b<bfloat16_t>(Layout::addrL1[kd2] * 1024);
        auto kd2_addr2 = L1b<bfloat16_t>(Layout::addrL1[kd2] * 1024 + 16 * 128 * 2);
        auto kiBC_addr1 = L1b<bfloat16_t>(Layout::addrL1[ki] * 1024);
        auto kiBC_addr2 = L1b<bfloat16_t>(Layout::addrL1[ki] * 1024 + 32 * 128 * 2);
        auto kd_l0a_addr1 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024);
        auto kd_l0a_addr2 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024 + 32 * 128 * 2);
        auto kd2_l0a_addr1 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024 + 2 * 32 * 128 * 2);
        auto kd2_l0a_addr2 = L0a<bfloat16_t>(Layout::addrL0A[kdki_a] * 1024 + 2 * 32 * 128 * 2 + 16 * 128 * 2);
        auto ki1_l0b_addr1 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024);
        auto ki2_l0b_addr1 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024 + 8 * 1024);
        auto ki1_l0b_addr2 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024 + 4 * 1024);
        auto ki2_l0b_addr2 = L0b<bfloat16_t>(Layout::addrL0B[kdki_b] * 1024 + 16 * 1024);
        LoadL0<16, 128, 16>(kd_addr1, kd_l0a_addr1);
        LoadL0<16, 128, 16>(kd_addr2, kd_l0a_addr2);
        LoadL0<16, 128, 0>(kd2_addr1, kd2_l0a_addr1);
        LoadL0<16, 128, 0>(kd2_addr2, kd2_l0a_addr2);
        if constexpr (EarlyQ) {
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
            Wait<PIPE_MTE1, MTE3toMTE1_L1Ready>();
        }
        if constexpr (!ReuseKi) {
            auto kiA = L1b<bfloat16_t>(Layout::KiAOffset(ki) * 1024);
            LoadL0<16, 128, 0>(kiA, ki1_l0b_addr1);
            LoadL0<16, 128, 0>(kiA[2048], ki1_l0b_addr2);
            LoadL0<32, 128, 0>(kiBC_addr1, ki2_l0b_addr1);
            LoadL0<32, 128, 0>(kiBC_addr2, ki2_l0b_addr2);
        }
    }

    __aicore__ inline void stage_l0ab_kplus_qplus_score_b(uint32_t kds_qds2_a, uint32_t kd, uint32_t qd)
    {
        auto kd_addr2 = L1b<bfloat16_t>(Layout::addrL1[kd] * 1024 + 32 * 128 * 2);
        auto qd_addr2 = L1b<bfloat16_t>(Layout::addrL1[qd] * 1024 + 32 * 128 * 2);
        auto kd_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[kds_qds2_a] * 1024);
        auto qd_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[kds_qds2_a] * 1024 + 32 * 128 * 2);
        LoadL0<32, 128, 0>(kd_addr2, kd_l0a_addr);
        LoadL0<32, 128, 0>(qd_addr2, qd_l0a_addr);
    }

    __aicore__ inline void stage_ub_gamma(uint32_t gamma_ub, uint32_t beta2_ub, uint32_t gamma, uint32_t beta)
    {
        auto gamma_ub_addr = Ub<float>(Layout::addrUB[gamma_ub] * 512);
        auto beta_ub_addr = Ub<float>(Layout::addrUB[beta2_ub] * 512);
        auto gamma_addr = L1b<float>(Layout::addrL1[gamma] * 1024);
        auto beta_addr = L1b<float>(Layout::addrL1[beta] * 1024);
        AscendC::DataCopyL1ToUB<float, 0>(gamma_ub_addr, gamma_addr, 256);
        AscendC::DataCopyL1ToUB<float, 0>(beta_ub_addr, beta_addr, 64);
        AscendC::DataCopyL1ToUB<float, 1>(gamma_ub_addr, gamma_addr, 256);
        AscendC::DataCopyL1ToUB<float, 1>(beta_ub_addr, beta_addr, 64);
    }

    __aicore__ inline void stage_l0ab_y2(uint32_t y2_a, uint32_t y2_b, uint32_t m, uint32_t v_kds2)
    {
        auto m2_addr = L1b<bfloat16_t>(Layout::addrL1[m] * 1024 + 32 * 32 * 2);
        auto v_kds2_addr = L1b<bfloat16_t>(Layout::addrL1[v_kds2] * 1024);
        auto m_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[y2_a] * 1024);
        auto v_kds_l0b_addr = L0b<bfloat16_t>(Layout::addrL0B[y2_b] * 1024);
        LoadL0<32, 32, 0>(m2_addr, m_l0a_addr);
        LoadL0<32, 128, 0, true>(v_kds2_addr, v_kds_l0b_addr);
    }

    __aicore__ inline void stage_l0ab_iter_out_b(uint32_t iter_out2_a, uint32_t iter_out2_b, uint32_t kr,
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
        LoadL0<32, 128, 0, true>(kr2_addr, kr_l0a_addr);
        LoadL0<32, 32, 0>(mqk2_addr, mqk_l0a_addr);
        LoadL0<32, 32, 0, true>(y2_addr1, y_l0b_addr1);
        LoadL0<32, 32, 0, true>(y2_addr2, y_l0b_addr2);
        LoadL0<32, 32, 0, true>(y2_addr3, y_l0b_addr3);
        LoadL0<32, 32, 0, true>(y2_addr4, y_l0b_addr4);
    }

    __aicore__ inline void stage_l0ab_kplus_qplus_score_a(uint32_t kds_qds1_a, uint32_t kd, uint32_t qd)
    {
        auto kd_addr1 = L1b<bfloat16_t>(Layout::addrL1[kd] * 1024);
        auto qd_addr1 = L1b<bfloat16_t>(Layout::addrL1[qd] * 1024);
        auto kd_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[kds_qds1_a] * 1024);
        auto qd_l0a_addr = L0a<bfloat16_t>(Layout::addrL0A[kds_qds1_a] * 1024 + 32 * 128 * 2);
        LoadL0<32, 128, 0>(kd_addr1, kd_l0a_addr);
        LoadL0<32, 128, 0>(qd_addr1, qd_l0a_addr);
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

    template <bool Full>
    __aicore__ inline void stage_l1_y(uint32_t y1, uint32_t y1_c, int step, int lane, int half)
    {
        auto y1_l0c_addr = L0c<float>(Layout::addrL0C[y1_c] * 1024);
        auto y1_l1_addr = L1b<bfloat16_t>(Layout::addrL1[y1] * 1024);
        copy_l0c_to_l1_bf16<32, 128>(y1_l1_addr, y1_l0c_addr);
        if constexpr (Full) {
            const uint64_t row = 64ULL * (Layout::Unroll * step + (Layout::Unroll == 2 ? lane : 0)) + half * 32;
            StoreC<32, 128, 128>(vNew, y1_l0c_addr, row, lane);
        }
    }

    __aicore__ inline void stage_ub_1_iter(uint32_t s1_delta_ub1, uint32_t s1_delta_c1)
    {
        auto s_delta_l0c_addr1 = L0c<float>(Layout::addrL0C[s1_delta_c1] * 1024);
        auto s_delta_ub_addr1 = Ub<float>(Layout::addrUB[s1_delta_ub1] * 512);
        CopyNzPair<128>(s_delta_ub_addr1, s_delta_l0c_addr1);
    }

    __aicore__ inline void stage_ub_kplus_kminus(uint32_t kdki_ub, uint32_t kdki_c)
    {
        auto kdki_l0c_addr = L0c<float>(Layout::addrL0C[kdki_c] * 1024);
        auto kdki_ub_addr = Ub<float>(Layout::addrUB[kdki_ub] * 512);
        CopyNzPair<64>(kdki_ub_addr, kdki_l0c_addr);
    }

    template <typename T>
    __aicore__ inline void CopyHalf(AscendC::LocalTensor<T> dst, AscendC::LocalTensor<float> src, bool subBlockId)
    {
        constexpr auto quant = sizeof(T) == sizeof(float) ? QuantMode_t::NoQuant : QuantMode_t::F322BF16;
        asc_copy_l0c2ub((__ubuf__ T *)dst.GetPhyAddr(), (__cc__ float *)src.GetPhyAddr(),
                        128, 16, 128, 32, 0, subBlockId, 0, 0, static_cast<uint64_t>(quant),
                        0, false, true, static_cast<uint64_t>(QuantMode_post::NoConv),
                        0, false, 0, false, false, false, false);
    }

    // Preserve FP32 for KDS subtraction. Only the attention output is rounded to BF16.
    template <typename T>
    __aicore__ inline void l0c_to_ub_pair(uint32_t slot, uint32_t src)
    {
        auto first = L0c<float>(Layout::addrL0C[src] * 1024);
        auto second = L0c<float>(Layout::addrL0C[src] * 1024 + 16 * 16 * sizeof(float));
        auto dst = Ub<T>(Layout::addrUB[slot] * 512);
        asc_set_l0c_copy_nz_para(1, 0, 0);
        AscendC::PipeBarrier<PIPE_FIX>();
        CopyHalf(dst, first, false);
        CopyHalf(dst, second, true);
    }

    __aicore__ inline void stage_ub_kds(uint32_t slot, uint32_t src)
    {
        l0c_to_ub_pair<float>(slot, src);
    }

    __aicore__ inline void stage_ub_out(uint32_t slot, uint32_t src)
    {
        l0c_to_ub_pair<bfloat16_t>(slot, src);
    }

    __aicore__ inline void stage_l0b_state(uint32_t dst, uint32_t src)
    {
        auto s = L1b<bfloat16_t>(Layout::addrL1[src] * 1024);
        auto b = L0b<bfloat16_t>(Layout::addrL0B[dst] * 1024);
        LoadL0<128, 128, 0, true>(s, b);
    }
};
} // namespace KdaForward::Chunk32
