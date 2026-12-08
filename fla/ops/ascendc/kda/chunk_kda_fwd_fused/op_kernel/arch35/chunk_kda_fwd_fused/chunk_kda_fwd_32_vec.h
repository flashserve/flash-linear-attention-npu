// Vector 侧实现：状态读写、中间计算以及 C/V 同步。

#include "kernel_operator.h"

#ifdef __DAV_C310_VEC__

#include "kernel_tensor.h"

using namespace AscendC;
using namespace MicroAPI;

static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

static constexpr AscendC::MicroAPI::CastTrait castTraitOne = {
    AscendC::MicroAPI::RegLayout::ONE,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

static constexpr AscendC::MicroAPI::CastTrait castTraitTwo = {
    AscendC::MicroAPI::RegLayout::TWO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

static constexpr AscendC::MicroAPI::CastTrait castTraitThree = {
    AscendC::MicroAPI::RegLayout::THREE,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

static constexpr AscendC::MicroAPI::CastTrait castTraitRintZero = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

static constexpr AscendC::MicroAPI::CastTrait castTraitRintOne = {
    AscendC::MicroAPI::RegLayout::ONE,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

static constexpr AscendC::MicroAPI::CastTrait castTraitRintTwo = {
    AscendC::MicroAPI::RegLayout::TWO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

static constexpr AscendC::MicroAPI::CastTrait castTraitRintThree = {
    AscendC::MicroAPI::RegLayout::THREE,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

static constexpr AscendC::MicroAPI::CastTrait bf2fZero = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

static constexpr AscendC::MicroAPI::CastTrait bf2fOne = {
    AscendC::MicroAPI::RegLayout::ONE,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

static constexpr AscendC::MicroAPI::CastTrait f2bfZero = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

static constexpr AscendC::MicroAPI::CastTrait f2bfOne = {
    AscendC::MicroAPI::RegLayout::ONE,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// UB/L1 整片句柄：无 TPipe 的轻量裸地址包装，地址表数值保持不变。
// 本 kernel 的 UB/L1 窗口字节数是 LocalTensor 长度上限，不是硬件总量。
constexpr uint32_t ub_window_bytes = 192 * 1024;

__aicore__ inline AscendC::LocalTensor<uint8_t> Ub(uint32_t byteOff)
{
    return AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECCALC, byteOff, ub_window_bytes);
}

__aicore__ inline AscendC::LocalTensor<uint8_t> L1b(uint32_t byteOff)
{
    return AscendC::LocalTensor<uint8_t>(AscendC::TPosition::A1, byteOff, l1_window_bytes);
}

// KDA 形状常量与 AIC 侧一致；数值相同但语义不同的轴使用不同名称。
constexpr uint32_t tokens_per_prepare_pair = 2 * chunk_size; // 两个 V 各准备一个 chunk。
constexpr uint32_t half_channels = key_dim / 2;              // Cast 偶/奇通道拆分的半宽。
constexpr uint32_t row_pair = 2;                             // 变换/修正循环每次处理一对相邻行。
constexpr uint32_t vector_register_bytes = 256;
constexpr uint32_t fp32_lanes = vector_register_bytes / sizeof(float);
constexpr uint32_t tmp_slot_elems = fp32_lanes; // tmp_ub 暂存数组之间的元素间隔。
constexpr uint32_t block_bytes = 32;            // DataCopy 的块粒度字节数。
constexpr uint32_t block_elems_16b = block_bytes / sizeof(uint16_t);
constexpr uint32_t block_words32 = block_bytes / sizeof(uint32_t);
constexpr uint32_t bits_per_16b_elem = 8 * sizeof(uint16_t);

// state IO 使用 s_ub NZ 分形。
constexpr uint32_t state_half_elems = state_k_half * value_dim;
constexpr uint32_t fv_block_bytes = state_k_half * fractal_len * sizeof(uint16_t);
constexpr uint32_t state_fill_unroll = 4; // InitState 清零每次迭代写的行数。

constexpr uint32_t dma_loop2_size_shift = 21;
constexpr uint64_t dma_single_loop_size = uint64_t{1} | (uint64_t{1} << dma_loop2_size_shift);
constexpr uint32_t fp32_negative_inf_bits = 0xFF800000u;
constexpr uint16_t bf16_negative_inf_bits = 0xFF80u;

// T 使用 bf16；g/beta 由 gate_flags 选择 bf16 或 fp32 原生视图。
// 内部 s_ub/masked_qk 等跟随 T，a_log/dt_bias/state GM 恒为 fp32。

template <typename T, bool IsVarlen, bool HasTail>
template <typename U>
__aicore__ inline uint32_t Kernel<T, IsVarlen, HasTail>::KdaAddrV(U *p)
{
    return static_cast<uint32_t>(reinterpret_cast<uint64_t>(p));
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::InitState(__ubuf__ void *s_ub)
{
    __VEC_SCOPE__
    {
        MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();
        RegTensor<uint16_t> vreg;
        Duplicate(vreg, (uint16_t)0);
        for (uint16_t i = 0; i < (uint16_t)state_k_half; i += state_fill_unroll) {
            DataCopy((__ubuf__ uint16_t *)s_ub + (i + 0) * value_dim, vreg, preg_all);
            DataCopy((__ubuf__ uint16_t *)s_ub + (i + 1) * value_dim, vreg, preg_all);
            DataCopy((__ubuf__ uint16_t *)s_ub + (i + 2) * value_dim, vreg, preg_all);
            DataCopy((__ubuf__ uint16_t *)s_ub + (i + 3) * value_dim, vreg, preg_all);
        }
    }
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::LoadStateNdScatter(__ubuf__ void *s_ub, __ubuf__ void *stage_f32)
{
    __VEC_SCOPE__
    {
        MaskReg preg_f32 = CreateMask<uint8_t, MaskPattern::ALL>();
        MaskReg preg_bf16 = CreateMask<uint16_t, MaskPattern::ALL>();
        for (uint16_t r = 0; r < (uint16_t)state_k_half; r++) {
            RegTensor<float> vreg_f0, vreg_f1;
            RegTensor<T> vreg_b;
            DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_f0, vreg_f1, (__ubuf__ float *)stage_f32 + r * value_dim);
            Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_f0, vreg_f0, preg_f32);
            Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_f1, vreg_f1, preg_f32);
            Or((RegTensor<uint16_t> &)vreg_b, (RegTensor<uint16_t> &)vreg_f0, (RegTensor<uint16_t> &)vreg_f1,
               preg_bf16);
            DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)s_ub + r * fractal_len, vreg_b,
                                                                 fv_block_bytes / block_bytes, preg_bf16);
        }
    }
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::StoreStateGatherCast(__ubuf__ void *stage_f32, __ubuf__ void *s_ub)
{
    __VEC_SCOPE__
    {
        MaskReg preg_f32 = CreateMask<uint8_t, MaskPattern::ALL>();
        MaskReg preg_bf16 = CreateMask<uint16_t, MaskPattern::ALL>();
        for (uint16_t r = 0; r < (uint16_t)state_k_half; r++) {
            RegTensor<T> vreg_b;
            RegTensor<float> vreg_f0, vreg_f1;
            DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(vreg_b, (__ubuf__ T *)s_ub + r * fractal_len,
                                                                 fv_block_bytes / block_bytes, preg_bf16);
            Cast<float, T, bf2fZero>(vreg_f0, vreg_b, preg_f32);
            Cast<float, T, bf2fOne>(vreg_f1, vreg_b, preg_f32);
            DataCopy<float, StoreDist::DIST_INTLV_B32>((__ubuf__ float *)stage_f32 + r * value_dim, vreg_f0, vreg_f1,
                                                       preg_f32);
        }
    }
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::LoadInitState(__ubuf__ void *s_ub)
{
    // 初始状态的 FP32 ND 暂存区,借用从 g_ub[0] 开始的连续 32KiB 输入区
    // (指针别名,不分配新 UB;范围可覆盖多个输入 buffer,借用期靠下方
    // V_MTE2(0/1) 预支/归还挡住 prologue 装数)。
    __ubuf__ void *istate_ub = g_ub[0];
    AscendC::LocalTensor<float> stage(AscendC::TPosition::VECCALC, KdaAddrV(istate_ub), state_half_elems);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
    AscendC::DataCopy(stage, istate_gm[0], state_half_elems); // 一次连续 32KB(ND 行主序)
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
    LoadStateNdScatter(s_ub, (__ubuf__ void *)stage.GetPhyAddr());
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::FixTailBetaF32(__ubuf__ void *beta_ub, float valid_cnt)
{
    __VEC_SCOPE__
    {
        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> vreg_col, vreg_rv, vreg_beta, vreg_zero;
        MaskReg preg_keep;
        Arange(vreg_col, 0.0f);
        Duplicate(vreg_rv, valid_cnt, preg_all);
        Duplicate(vreg_zero, (float)0.0, preg_all);
        DataCopy(vreg_beta, (__ubuf__ float *)beta_ub);
        Compare<float, CMPMODE::LT>(preg_keep, vreg_col, vreg_rv, preg_all);
        Select(vreg_beta, vreg_beta, vreg_zero, preg_keep);
        DataCopy((__ubuf__ float *)beta_ub, vreg_beta, preg_all);
    }
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::StoreFinalState(__ubuf__ void *s_ub)
{
    AscendC::LocalTensor<float> stage(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[0]), state_half_elems);
    StoreStateGatherCast((__ubuf__ void *)stage.GetPhyAddr(), s_ub);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(fstate_gm[0], stage, state_half_elems); // 一次连续 32KB(ND 行主序)
    // 多任务执行时必须自排干:stage 借用 g_ub[0],MTE3 读未完成时下一任务
    // 的 MTE2 装载会冲掉它(单任务靠 kernel 退出隐式排干,多任务无此保障)
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
}

template <typename T, bool IsVarlen, bool HasTail>
template <uint64_t m, uint64_t n, uint64_t element_size>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::ub_gm_single(
    const AscendC::GlobalTensor<typename AscendC::Std::conditional<element_size == 4, float, T>::type> &mem,
    __ubuf__ void *ub)
{
    using EleT = typename AscendC::Std::conditional<element_size == 4, float, T>::type;
    AscendC::LocalTensor<EleT> src(AscendC::TPosition::VECCALC, KdaAddrV(ub), m * n);
    AscendC::DataCopy(mem, src, m * n); // 原 copy_ubuf_to_gm_align_v2 单 burst 连续
}

template <typename T, bool IsVarlen, bool HasTail>
template <uint64_t m, uint64_t n, uint64_t element_size>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::gm_ub_single(
    __ubuf__ void *ub,
    const AscendC::GlobalTensor<typename AscendC::Std::conditional<element_size == 4, float, T>::type> &mem)
{
    using EleT = typename AscendC::Std::conditional<element_size == 4, float, T>::type;
    AscendC::LocalTensor<EleT> dst(AscendC::TPosition::VECCALC, KdaAddrV(ub), m * n);
    AscendC::DataCopy(dst, mem, m * n);
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void
Kernel<T, IsVarlen, HasTail>::Init(uint64_t N_, uint64_t scale_, uint64_t gate_scale_, GM_ADDR a_gm_, GM_ADDR g_gm_,
                                   GM_ADDR q_gm_, GM_ADDR k_gm_, GM_ADDR v_gm_, GM_ADDR b_gm_, GM_ADDR dt_gm_,
                                   GM_ADDR tmp_gm_, GM_ADDR o_gm_, GM_ADDR istate_gm_, GM_ADDR fstate_gm_,
                                   uint64_t has_istate_, uint64_t out_fstate_, uint64_t seq_len_, uint64_t qk_group_,
                                   uint64_t task_count_, uint64_t hv_real_, uint64_t block_num_, uint64_t is_varlen_,
                                   uint64_t cu_base_, uint64_t epsilon_bits_, uint64_t gate_flags_)
{
    coreid = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    subid = AscendC::GetSubBlockIdx() & 1;
    // GVA(issue #829):一核一 value head,q/k 头按组映射 qk_head = head / (HV/H);
    // qk_group_=1 时退化为 H==HV 原契约。batch 拍平后 fh/qk_group 恰为
    // batch*H + qk 头(HV = H*qk_group 整除),见 BindTask。
    qk_group = (uint32_t)qk_group_;
    task_count = task_count_;
    hv_real = hv_real_;
    block_num = block_num_;
    is_varlen = is_varlen_;
    cu_base = cu_base_;
    nheads_qk = hv_real_ / qk_group_; // varlen 下 q/k 的行距头数(H);dense 不用

    group_count = N_;
    // 头间 GM 步长用真实 T(尾块时 < group_count*tokens_per_group);legacy 入口不传 seq_len 则无尾块
    seq_len = seq_len_ ? seq_len_ : (uint64_t)N_ * tokens_per_group;
    total_tokens = seq_len; // varlen 下 BindTask 逐任务改写 seq_len,此行距保持不变
    has_tail_ = (seq_len % tokens_per_group != 0) ? 1 : 0;
    scale16 = (uint16_t)scale_;
    gate_scale = *((float *)(&gate_scale_));
    epsilon = *((float *)(&epsilon_bits_));
    gate_flags = gate_flags_;
    // 只存基址;按任务的视图偏移全在 BindTask(Process 每个任务开头调用)
    a_base = (uint64_t)a_gm_;
    g_base = (uint64_t)g_gm_;
    q_base = (uint64_t)q_gm_;
    k_base = (uint64_t)k_gm_;
    v_base = (uint64_t)v_gm_;
    b_base = (uint64_t)b_gm_;
    dt_base = (uint64_t)dt_gm_;
    tmp_base = (uint64_t)tmp_gm_;
    o_base = (uint64_t)o_gm_;
    istate_base = (uint64_t)istate_gm_;
    fstate_base = (uint64_t)fstate_gm_;
    a_gm.SetGlobalBuffer((__gm__ float *)a_gm_);
    has_istate = (uint32_t)has_istate_;
    out_fstate = (uint32_t)out_fstate_;

    // UB 布局表（字节），以下名称仅用于标识地址。
    constexpr uint32_t qkg_slot_bytes = chunk_size * key_dim * sizeof(T);
    constexpr uint32_t v_slot_bytes = chunk_half_rows * value_dim * sizeof(T);
    constexpr uint32_t beta_slot_bytes = ub_addr_unit / 2; // raw bf16 与 beta_eff fp32 复用。
    constexpr uint32_t dt_slot_bytes = key_dim * sizeof(float);
    constexpr uint32_t tmp_slot_bytes = 5 * ub_addr_unit; // 暂存数组区 + 16x16 fp32 表。
    constexpr uint32_t tmp_table_off = 3 * ub_addr_unit;  // strict_tril_mask/identity 的槽内偏移。
    constexpr uint32_t ub_dynamic_start_slot = 368;
    uint64_t addr = ub_dynamic_start_slot * ub_addr_unit;
    q_ub[0] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += qkg_slot_bytes;
    q_ub[1] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += qkg_slot_bytes + ub_addr_unit / 2;
    g_ub[0] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += qkg_slot_bytes;
    // 原 g_ub[1] 与 g_ub[0] 组成 fp32 raw slot 0(16KB);
    // 第二个独立槽移到 addrUB[0] 腾出的 16KB,bf16 仍只使用各槽前 8KB。
    g_ub[1] = (__ubuf__ void *)Ub(0).GetPhyAddr();
    addr += qkg_slot_bytes;
    k_ub[0] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += qkg_slot_bytes;
    k_ub[1] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += qkg_slot_bytes;
    v_ub[0] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += v_slot_bytes;
    v_ub[1] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += v_slot_bytes;
    v_ub[2] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += v_slot_bytes;
    v_ub[3] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += v_slot_bytes;
    b_ub[0] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += beta_slot_bytes;
    b_ub[1] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += beta_slot_bytes;
    b_ub[2] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += beta_slot_bytes;
    b_ub[3] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += beta_slot_bytes;
    dt_ub = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += dt_slot_bytes;
    tmp_ub[0] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += tmp_slot_bytes;
    tmp_ub[1] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
    addr += tmp_slot_bytes;

    strict_tril_mask = (__ubuf__ void *)((__ubuf__ uint8_t *)tmp_ub[0] + tmp_table_off);
    identity = (__ubuf__ void *)((__ubuf__ uint8_t *)tmp_ub[1] + tmp_table_off);

    for (int i = 0; i < (int)fractal_len; i++) {
        ((__ubuf__ float *)identity)[i * fractal_len + i] = (float)1.0;
        ((__ubuf__ float *)strict_tril_mask)[i * fractal_len + i] = (float)0.0;
        for (int j = 0; j < i; j++) {
            ((__ubuf__ float *)strict_tril_mask)[i * fractal_len + j] = (float)1.0;
            ((__ubuf__ float *)identity)[i * fractal_len + j] = (float)0.0;
        }
        for (int j = i + 1; j < (int)fractal_len; j++) {
            ((__ubuf__ float *)strict_tril_mask)[i * fractal_len + j] = (float)0.0;
            ((__ubuf__ float *)identity)[i * fractal_len + j] = (float)0.0;
        }
    }

    // UB↔GM 均使用 loop1_size = loop2_size = 1；loop2_size 从 bit 21 开始。
    set_loop_size_ubtoout(dma_single_loop_size);
    set_loop_size_outtoub(dma_single_loop_size);

    // 单层循环下 stride 无效，源和目的 stride 均配置为 0。
    set_loop1_stride_ubtoout(0);
    set_loop2_stride_ubtoout(0);
    set_loop1_stride_outtoub(0);
    set_loop2_stride_outtoub(0);
    set_pad_val_outtoub(0);

    // Legacy DMA/SPR setup: no identical public AscendC replacement on Ascend950.
    AscendC::SetAtomicNone();
    set_pcie_wr_ctrl(0);
    set_pcie_rd_ctrl(0);
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::BindTaskVarlen(uint32_t fh)
{
    const uint32_t hv = (uint32_t)hv_real;
    const uint32_t seq = fh / hv;
    const uint32_t head = fh - seq * hv;
    const uint32_t qk_head = head / qk_group;
    const __gm__ int64_t *cu = (const __gm__ int64_t *)cu_base;
    const int64_t tok0 = cu[seq];
    const int64_t tok1 = cu[seq + 1];
    const int64_t len = tok1 - tok0;
    task_empty = (len <= 0) ? 1 : 0;
    task_tokens = (uint64_t)tok0;
    seq_len = task_empty ? 1 : (uint64_t)len;
    group_count = task_empty ? 0 : (uint32_t)((len + tokens_per_group - 1) / tokens_per_group);
    has_tail_ = (seq_len % tokens_per_group != 0) ? 1 : 0;
    const uint64_t qkOffset = is_varlen == 2 ? ((uint64_t)qk_head * total_tokens + (uint64_t)tok0) * key_dim :
                                               ((uint64_t)tok0 * nheads_qk + qk_head) * key_dim;
    const uint64_t gOffset = is_varlen == 2 ? ((uint64_t)head * total_tokens + (uint64_t)tok0) * key_dim :
                                              ((uint64_t)tok0 * hv + head) * key_dim;
    const uint64_t vOffset = is_varlen == 2 ? ((uint64_t)head * total_tokens + (uint64_t)tok0) * value_dim :
                                              ((uint64_t)tok0 * hv + head) * value_dim;
    g_gm.SetGlobalBuffer((__gm__ T *)g_base + gOffset);
    q_gm.SetGlobalBuffer((__gm__ T *)q_base + qkOffset);
    k_gm.SetGlobalBuffer((__gm__ T *)k_base + qkOffset);
    v_gm.SetGlobalBuffer((__gm__ T *)v_base + vOffset);
    // beta 由 host 整调用一次转置为头连续 [HV, T_total](
    // 淘汰标量环):本头行基 = head*T_total + tok0
    b_gm.SetGlobalBuffer((__gm__ T *)b_base + (uint64_t)head * total_tokens + (uint64_t)tok0);
    dt_gm.SetGlobalBuffer((__gm__ float *)dt_base + key_dim * head);
    tmp_gm.SetGlobalBuffer((__gm__ T *)tmp_base + ((uint64_t)tok0 * hv + head) * value_dim);
    o_gm.SetGlobalBuffer((__gm__ T *)o_base + ((uint64_t)tok0 * hv + head) * value_dim);
    if (has_istate) {
        istate_gm.SetGlobalBuffer((__gm__ float *)istate_base + key_dim * value_dim * fh +
                                  (uint64_t)subid * (key_dim / 2) * value_dim);
    }
    if (out_fstate) {
        fstate_gm.SetGlobalBuffer((__gm__ float *)fstate_base + key_dim * value_dim * fh +
                                  (uint64_t)subid * (key_dim / 2) * value_dim);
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
        b32_gm.SetGlobalBuffer((__gm__ float *)b_base + (uint64_t)head * total_tokens + (uint64_t)tok0);
    }
    if (!task_empty) {
        gm_ub_single<1, key_dim, 4>(dt_ub, dt_gm);
    }
    gqkdb_cnt = 0;
    v_cnt = 0;
    out_cnt = 0;
    arrive_cnt = 0;
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::WriteEmptyFinalState()
{
    if (!out_fstate || has_istate) {
        return;
    }
    AscendC::LocalTensor<float> stage(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[0]), state_half_elems);
    AscendC::Duplicate<float>(stage, 0.0f, state_half_elems);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(fstate_gm[0], stage, state_half_elems);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool varlen>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::BindTask(uint32_t fh)
{
    if constexpr (varlen) {
        BindTaskVarlen(fh);
        return;
    }
    task_empty = 0;
    const uint32_t bias_head = hv_real ? (uint32_t)(fh % hv_real) : fh;
    const uint32_t qk_head = fh / qk_group;
    g_gm.SetGlobalBuffer((__gm__ T *)g_base + seq_len * key_dim * fh);
    q_gm.SetGlobalBuffer((__gm__ T *)q_base + seq_len * key_dim * qk_head);
    k_gm.SetGlobalBuffer((__gm__ T *)k_base + seq_len * key_dim * qk_head);
    v_gm.SetGlobalBuffer((__gm__ T *)v_base + seq_len * value_dim * fh);
    b_gm.SetGlobalBuffer((__gm__ T *)b_base + seq_len * fh);
    dt_gm.SetGlobalBuffer((__gm__ float *)dt_base +
                          key_dim * bias_head); // 每头 key_dim 个 dt_bias(按通道跳,不是按 token 组)
    tmp_gm.SetGlobalBuffer((__gm__ T *)tmp_base + seq_len * value_dim * fh);
    if (out_token_major) {
        const uint32_t batch = fh / hv_real;
        const uint32_t head = fh - batch * hv_real;
        o_gm.SetGlobalBuffer((__gm__ T *)o_base + ((uint64_t)batch * seq_len * hv_real + head) * value_dim);
    } else {
        o_gm.SetGlobalBuffer((__gm__ T *)o_base + seq_len * value_dim * fh);
    }
    // state GM 按任务 + k 半幅寻址:[B*HV,K,V] fp32,本 AIV 取 k∈[subid*64,+64)
    if (has_istate) {
        istate_gm.SetGlobalBuffer((__gm__ float *)istate_base + key_dim * value_dim * fh +
                                  (uint64_t)subid * (key_dim / 2) * value_dim);
    }
    if (out_fstate) {
        fstate_gm.SetGlobalBuffer((__gm__ float *)fstate_base + key_dim * value_dim * fh +
                                  (uint64_t)subid * (key_dim / 2) * value_dim);
    }
    a = a_gm.GetValue(bias_head);
    a = -a;
    // 同上:exp(A_log) 下溢成 +0 时钳到最小正规负数,防 -inf 尾行出 NaN。
    if (a == 0.0f) {
        a = -1.17549435e-38f;
    }
    if (gate_flags & 1) {
        g32_gm.SetGlobalBuffer((__gm__ float *)g_base + seq_len * key_dim * fh);
    }
    if (gate_flags & 2) {
        b32_gm.SetGlobalBuffer((__gm__ float *)b_base + seq_len * fh);
    }
    gm_ub_single<1, key_dim, 4>(dt_ub, dt_gm);
    gqkdb_cnt = 0;
    v_cnt = 0;
    out_cnt = 0;
    arrive_cnt = 0;
}

template <typename T, bool IsVarlen, bool HasTail>
template <uint64_t m, uint64_t n, uint64_t element_size>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::ub_l1_single(const AscendC::LocalTensor<uint8_t> &ub,
                                                                  const AscendC::LocalTensor<uint8_t> &l1)
{
    using EleT = typename AscendC::Std::conditional<element_size == 4, float, T>::type;
    AscendC::LocalTensor<EleT> dst = l1.template ReinterpretCast<EleT>();
    AscendC::LocalTensor<EleT> src = ub.template ReinterpretCast<EleT>();
    AscendC::DataCopy(dst, src, m * n); // 原 copy_ubuf_to_cbuf 1 burst
}

template <typename T, bool IsVarlen, bool HasTail>
template <uint64_t m, uint64_t n, uint64_t element_size>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::ub_l1_src_strided_nz(const AscendC::LocalTensor<uint8_t> &ub,
                                                                          const AscendC::LocalTensor<uint8_t> &l1)
{
    using EleT = typename AscendC::Std::conditional<element_size == 4, float, T>::type;
    AscendC::LocalTensor<EleT> dst = l1.template ReinterpretCast<EleT>();
    AscendC::LocalTensor<EleT> src = ub.template ReinterpretCast<EleT>();
    AscendC::DataCopyParams p; // 原 cfg:bursts=(n*es)/block_bytes, len=m(32B), srcGap=1, dstGap=0
    p.blockCount = (n * element_size) / block_bytes;
    p.blockLen = m;
    p.srcStride = 1;
    p.dstStride = 0;
    AscendC::DataCopy(dst, src, p);
}

template <typename T, bool IsVarlen, bool HasTail>
template <uint64_t m, uint64_t n, uint64_t element_size>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::ub_l1_dst_strided_nz(const AscendC::LocalTensor<uint8_t> &ub,
                                                                          const AscendC::LocalTensor<uint8_t> &l1)
{
    using EleT = typename AscendC::Std::conditional<element_size == 4, float, T>::type;
    AscendC::LocalTensor<EleT> dst = l1.template ReinterpretCast<EleT>();
    AscendC::LocalTensor<EleT> src = ub.template ReinterpretCast<EleT>();
    AscendC::DataCopyParams p; // 原 cfg:bursts=(n*es)/block_bytes, len=m, srcGap=0, dstGap=m
    p.blockCount = (n * element_size) / block_bytes;
    p.blockLen = m;
    p.srcStride = 0;
    p.dstStride = m;
    AscendC::DataCopy(dst, src, p);
}

template <typename T, bool IsVarlen, bool HasTail>
template <uint64_t m, uint64_t n, uint64_t element_size>
__aicore__ inline void
Kernel<T, IsVarlen, HasTail>::ub_l1_src_strided_dst_strided_nz(const AscendC::LocalTensor<uint8_t> &ub,
                                                               const AscendC::LocalTensor<uint8_t> &l1)
{
    using EleT = typename AscendC::Std::conditional<element_size == 4, float, T>::type;
    AscendC::LocalTensor<EleT> dst = l1.template ReinterpretCast<EleT>();
    AscendC::LocalTensor<EleT> src = ub.template ReinterpretCast<EleT>();
    AscendC::DataCopyParams p; // 原 cfg:bursts=(n*es)/block_bytes, len=m, srcGap=1, dstGap=m
    p.blockCount = (n * element_size) / block_bytes;
    p.blockLen = m;
    p.srcStride = 1;
    p.dstStride = m;
    AscendC::DataCopy(dst, src, p);
}

template <typename T, bool IsVarlen, bool HasTail>
template <uint32_t id, bool gate_f32, bool beta_f32, bool varlen, bool tail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_prepare_g3(__ubuf__ void *gate_sc1_ub, __ubuf__ void *gamma_ub,
                                                                    __ubuf__ void *beta_ub, __ubuf__ void *qq2_ub,
                                                                    __ubuf__ void *kk2_ub)
{
    // 尾块:本 chunk 的头内行基 = tokens_per_prepare_pair*gqkdb_cnt + chunk_size*subid(计数器推出,与流水提前量无关)
    const int64_t row_base = tokens_per_prepare_pair * (int64_t)gqkdb_cnt + chunk_size * (int64_t)subid;
    uint32_t valid_rows = chunk_size;
    if (tail && has_tail_) {
        const int64_t rows_left = (int64_t)seq_len - row_base;
        valid_rows = rows_left <= 0 ? 0 : (rows_left >= chunk_size ? chunk_size : (uint32_t)rows_left);
    }
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(id);

    if constexpr (varlen) {
        // token-major packed 布局:g/q/k 行宽按各自 dtype 取 32B 整数倍,行距 = 头数*行宽;
        // 尾块只装有效行(无效行由下方 raw 填充兜底);beta 走 DataCopyPad。
        if (valid_rows > 0) {
            AscendC::LocalTensor<T> g_t(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[id]), chunk_size * key_dim);
            AscendC::LocalTensor<float> g32_t(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[id]), chunk_size * key_dim);
            AscendC::LocalTensor<T> q_t(AscendC::TPosition::VECCALC, KdaAddrV(q_ub[id]), chunk_size * key_dim);
            AscendC::LocalTensor<T> k_t(AscendC::TPosition::VECCALC, KdaAddrV(k_ub[id]), chunk_size * key_dim);
            AscendC::DataCopyParams sp;
            sp.blockCount = (uint16_t)valid_rows;
            sp.dstStride = 0;
            if constexpr (gate_f32) {
                sp.blockLen = key_dim * sizeof(float) / block_bytes;
                sp.srcStride = is_varlen == 2 ? 0 : (uint32_t)(hv_real - 1) * key_dim * sizeof(float) / block_bytes;
                AscendC::DataCopy(g32_t, g32_gm[row_base * (is_varlen == 2 ? key_dim : hv_real * key_dim)], sp);
            } else {
                sp.blockLen = key_dim * sizeof(T) / block_bytes;
                sp.srcStride = is_varlen == 2 ? 0 : (uint32_t)(hv_real - 1) * key_dim * sizeof(T) / block_bytes;
                AscendC::DataCopy(g_t, g_gm[row_base * (is_varlen == 2 ? key_dim : hv_real * key_dim)], sp);
            }
            sp.blockLen = key_dim * sizeof(T) / block_bytes;
            sp.srcStride = is_varlen == 2 ? 0 : (uint32_t)(nheads_qk - 1) * key_dim * sizeof(T) / block_bytes;
            AscendC::DataCopy(q_t, q_gm[row_base * (is_varlen == 2 ? key_dim : nheads_qk * key_dim)], sp);
            AscendC::DataCopy(k_t, k_gm[row_base * (is_varlen == 2 ? key_dim : nheads_qk * key_dim)], sp);
            // beta 由 host 转置为头连续 [HV,T_total];任意字节对齐走 DataCopyPad
            AscendC::DataCopyParams bp;
            bp.blockCount = 1;
            bp.srcStride = 0;
            bp.dstStride = 0;
            AscendC::DataCopyPadParams pad{false, 0, 0, 0};
            if constexpr (beta_f32) {
                AscendC::LocalTensor<float> b32_t(AscendC::TPosition::VECCALC, KdaAddrV(b_ub[id]), chunk_size);
                bp.blockLen = (uint16_t)(valid_rows * sizeof(float));
                AscendC::DataCopyPad(b32_t, b32_gm[row_base], bp, pad);
            } else {
                AscendC::LocalTensor<T> b_t(AscendC::TPosition::VECCALC, KdaAddrV(b_ub[id]), chunk_size);
                bp.blockLen = (uint16_t)(valid_rows * sizeof(T));
                AscendC::DataCopyPad(b_t, b_gm[row_base], bp, pad);
            }
        }
    } else if (valid_rows == chunk_size) {
        if constexpr (gate_f32) {
            gm_ub_single<chunk_size, key_dim, 4>(g_ub[id], g32_gm[row_base * key_dim]);
        } else {
            gm_ub_single<chunk_size, key_dim, 2>(g_ub[id], g_gm[row_base * key_dim]);
        }
        gm_ub_single<chunk_size, key_dim, 2>(q_ub[id], q_gm[row_base * key_dim]);
        gm_ub_single<chunk_size, key_dim, 2>(k_ub[id], k_gm[row_base * key_dim]);
        if constexpr (beta_f32) {
            gm_ub_single<1, chunk_size, 4>(b_ub[id], b32_gm[row_base]);
        } else {
            gm_ub_single<1, chunk_size, 2>(b_ub[id], b_gm[row_base]);
        }
    } else if (valid_rows > 0) {
        // 尾块:g 按 dtype 钳到 valid_rows;q/k 仍为 16 位;beta 任意字节长走 DataCopyPad
        AscendC::LocalTensor<T> g_t(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[id]), chunk_size * key_dim);
        AscendC::LocalTensor<float> g32_t(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[id]), chunk_size * key_dim);
        AscendC::LocalTensor<T> q_t(AscendC::TPosition::VECCALC, KdaAddrV(q_ub[id]), chunk_size * key_dim);
        AscendC::LocalTensor<T> k_t(AscendC::TPosition::VECCALC, KdaAddrV(k_ub[id]), chunk_size * key_dim);
        if constexpr (gate_f32) {
            AscendC::DataCopy(g32_t, g32_gm[row_base * key_dim], valid_rows * key_dim);
        } else {
            AscendC::DataCopy(g_t, g_gm[row_base * key_dim], valid_rows * key_dim);
        }
        AscendC::DataCopy(q_t, q_gm[row_base * key_dim], valid_rows * key_dim);
        AscendC::DataCopy(k_t, k_gm[row_base * key_dim], valid_rows * key_dim);
        AscendC::DataCopyParams bp;
        bp.blockCount = 1;
        bp.srcStride = 0;
        bp.dstStride = 0;
        AscendC::DataCopyPadParams pad{false, 0, 0, 0};
        if constexpr (beta_f32) {
            AscendC::LocalTensor<float> b32_t(AscendC::TPosition::VECCALC, KdaAddrV(b_ub[id]), chunk_size);
            bp.blockLen = (uint16_t)(valid_rows * sizeof(float));
            AscendC::DataCopyPad(b32_t, b32_gm[row_base], bp, pad);
        } else {
            AscendC::LocalTensor<T> b_t(AscendC::TPosition::VECCALC, KdaAddrV(b_ub[id]), chunk_size);
            bp.blockLen = (uint16_t)(valid_rows * sizeof(T));
            AscendC::DataCopyPad(b_t, b_gm[row_base], bp, pad);
        }
    }
    // valid_rows == 0:整块无效,跳过装载(下方 raw 清零兜底)

    gqkdb_cnt++;

    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(id);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(id);

    if (valid_rows < chunk_size) {
        // raw 尾行填充(行粒度 256B 对齐;V 管,与随后变换同管顺序)。
        // g 填 -inf:safe gate 后 step_gate
        // = gate_scale/(1+exp(a*(-inf+dt))) = -0(gate_scale = lowerBound,
        // 契约 [-5,0) 恒负),无效行对 gamma/cumsum 天然零贡献——
        // (bf16 0xFF80 / fp32 0xFF800000),避免依赖 host 侧 inf 转换实现;
        // 变换段 Cast 到 fp32 保持 -inf 不变。
        // q/k 在装载阶段清零:
        // 归一化带 epsilon,0/sqrt(0+eps) = +0,无效行经归一化后自然保持 0,
        // 此处的补零是唯一清零位置;cube 侧(qplus/kplus/kminus)消费到的零与
        // 后续计算读取到的尾行均为零。
        if constexpr (gate_f32) {
            float ninf;
            *reinterpret_cast<uint32_t *>(&ninf) = fp32_negative_inf_bits;
            AscendC::LocalTensor<float> g32_t(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[id]), chunk_size * key_dim);
            AscendC::Duplicate<float>(g32_t[valid_rows * key_dim], ninf, (chunk_size - valid_rows) * key_dim);
        } else {
            const uint16_t ninf_bits = bf16_negative_inf_bits;
            T ninf;
            *reinterpret_cast<uint16_t *>(&ninf) = ninf_bits;
            AscendC::LocalTensor<T> g_t(AscendC::TPosition::VECCALC, KdaAddrV(g_ub[id]), chunk_size * key_dim);
            AscendC::Duplicate<T>(g_t[valid_rows * key_dim], ninf, (chunk_size - valid_rows) * key_dim);
        }
        AscendC::LocalTensor<T> q_t(AscendC::TPosition::VECCALC, KdaAddrV(q_ub[id]), chunk_size * key_dim);
        AscendC::LocalTensor<T> k_t(AscendC::TPosition::VECCALC, KdaAddrV(k_ub[id]), chunk_size * key_dim);
        AscendC::Duplicate<T>(q_t[valid_rows * key_dim], (T)0, (chunk_size - valid_rows) * key_dim);
        AscendC::Duplicate<T>(k_t[valid_rows * key_dim], (T)0, (chunk_size - valid_rows) * key_dim);
    }

    __ubuf__ float *q_sq_sum = (__ubuf__ float *)tmp_ub[id];
    __ubuf__ float *k_sq_sum = (__ubuf__ float *)tmp_ub[id] + tmp_slot_elems;
    __ubuf__ float *q_sq_sum2 = (__ubuf__ float *)tmp_ub[id];
    __ubuf__ float *k_sq_sum2 = (__ubuf__ float *)tmp_ub[id] + tmp_slot_elems;
    __VEC_SCOPE__
    {
        MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();

        {
            RegTensor<float> vreg_scale, vreg_gamma1, vreg_gamma2, vreg_dt1, vreg_dt2;

            UnalignReg ureg_q, ureg_k;

            Duplicate(vreg_scale, gate_scale);

            Duplicate(vreg_gamma1, (float)0.0);
            Duplicate(vreg_gamma2, (float)0.0);

            DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_dt1, vreg_dt2, (__ubuf__ float *)dt_ub);

            uint16_t offset_id = 0;

            for (uint16_t i = 0; i < (uint16_t)(chunk_half_rows / row_pair); i++) {
                RegTensor<T> vreg_g1, vreg_g2, vreg_q1, vreg_q2, vreg_k1, vreg_k2;
                RegTensor<float> vreg_gg1, vreg_gg2, vreg_gg3, vreg_gg4, vreg_qq1, vreg_qq2, vreg_qq3, vreg_qq4,
                    vreg_kk1, vreg_kk2, vreg_kk3, vreg_kk4;
                // DataCopy<T, LoadDist::DIST_DINTLV_B16>(vreg_g1, vreg_g2, (__ubuf__ T *)g_ub[id] +
                // i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim)*2);
                if constexpr (gate_f32) {
                    DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_gg1, vreg_gg2,
                                                               (__ubuf__ float *)g_ub[id] + i * (row_pair * key_dim) +
                                                                   offset_id * (chunk_half_rows * key_dim));
                    DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_gg3, vreg_gg4,
                                                               (__ubuf__ float *)g_ub[id] + i * (row_pair * key_dim) +
                                                                   offset_id * (chunk_half_rows * key_dim) + key_dim);
                } else {
                    DataCopy(vreg_g1, (__ubuf__ T *)g_ub[id] + i * (row_pair * key_dim) +
                                          offset_id * (chunk_half_rows * key_dim));
                    DataCopy(vreg_g2, (__ubuf__ T *)g_ub[id] + i * (row_pair * key_dim) +
                                          offset_id * (chunk_half_rows * key_dim) + key_dim);
                }
                // DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_dt1, (__ubuf__ float *)dt_ub[id] + i*2 +
                // offset_id*16*4); DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_dt2, (__ubuf__ float *)dt_ub[id] + i*2
                // + offset_id*16*4 + 1); DataCopy<T, LoadDist::DIST_DINTLV_B16>(vreg_q1, vreg_q2, (__ubuf__ T
                // *)q_ub[id] + i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim)*2); DataCopy<T,
                // LoadDist::DIST_DINTLV_B16>(vreg_k1, vreg_k2, (__ubuf__ T *)k_ub[id] + i*(row_pair*key_dim) +
                // offset_id*(chunk_half_rows*key_dim)*2);
                DataCopy(vreg_q1,
                         (__ubuf__ T *)q_ub[id] + i * (row_pair * key_dim) + offset_id * (chunk_half_rows * key_dim));
                DataCopy(vreg_q2, (__ubuf__ T *)q_ub[id] + i * (row_pair * key_dim) +
                                      offset_id * (chunk_half_rows * key_dim) + key_dim);
                DataCopy(vreg_k1,
                         (__ubuf__ T *)k_ub[id] + i * (row_pair * key_dim) + offset_id * (chunk_half_rows * key_dim));
                DataCopy(vreg_k2, (__ubuf__ T *)k_ub[id] + i * (row_pair * key_dim) +
                                      offset_id * (chunk_half_rows * key_dim) + key_dim);

                if constexpr (!gate_f32) {
                    Cast<float, T, f2bfZero>(vreg_gg1, vreg_g1, preg_all);
                    Cast<float, T, f2bfOne>(vreg_gg2, vreg_g1, preg_all);
                    Cast<float, T, f2bfZero>(vreg_gg3, vreg_g2, preg_all);
                    Cast<float, T, f2bfOne>(vreg_gg4, vreg_g2, preg_all);
                }

                Cast<float, T, f2bfZero>(vreg_qq1, vreg_q1, preg_all);
                Cast<float, T, f2bfOne>(vreg_qq2, vreg_q1, preg_all);
                Cast<float, T, f2bfZero>(vreg_qq3, vreg_q2, preg_all);
                Cast<float, T, f2bfOne>(vreg_qq4, vreg_q2, preg_all);

                DataCopy((__ubuf__ float *)q_ub[id] + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels),
                         vreg_qq1, preg_all);
                DataCopy((__ubuf__ float *)q_ub[id] + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels) + half_channels,
                         vreg_qq3, preg_all);
                DataCopy((__ubuf__ float *)qq2_ub + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels),
                         vreg_qq2, preg_all);
                DataCopy((__ubuf__ float *)qq2_ub + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels) + half_channels,
                         vreg_qq4, preg_all);

                Cast<float, T, f2bfZero>(vreg_kk1, vreg_k1, preg_all);
                Cast<float, T, f2bfOne>(vreg_kk2, vreg_k1, preg_all);
                Cast<float, T, f2bfZero>(vreg_kk3, vreg_k2, preg_all);
                Cast<float, T, f2bfOne>(vreg_kk4, vreg_k2, preg_all);

                DataCopy((__ubuf__ float *)k_ub[id] + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels),
                         vreg_kk1, preg_all);
                DataCopy((__ubuf__ float *)k_ub[id] + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels) + half_channels,
                         vreg_kk3, preg_all);
                DataCopy((__ubuf__ float *)kk2_ub + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels),
                         vreg_kk2, preg_all);
                DataCopy((__ubuf__ float *)kk2_ub + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels) + half_channels,
                         vreg_kk4, preg_all);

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

                DataCopy((__ubuf__ float *)g_ub[id] + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels),
                         vreg_gg1, preg_all);
                DataCopy((__ubuf__ float *)g_ub[id] + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels) + half_channels,
                         vreg_gg3, preg_all);
                DataCopy((__ubuf__ float *)gate_sc1_ub + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels),
                         vreg_gg2, preg_all);
                DataCopy((__ubuf__ float *)gate_sc1_ub + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels) + half_channels,
                         vreg_gg4, preg_all);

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

            DataCopy((__ubuf__ float *)tmp_ub[id] + 2 * tmp_slot_elems, vreg_gamma1, preg_all);
            DataCopy((__ubuf__ float *)tmp_ub[id] + 3 * tmp_slot_elems, vreg_gamma2, preg_all);

            // vstas(ureg_q, (__ubuf__ float *&)q_sq_sum, 0, POST_UPDATE);
            // vstas(ureg_k, (__ubuf__ float *&)k_sq_sum, 0, POST_UPDATE);

            offset_id = 1;

            for (uint16_t i = 0; i < (uint16_t)(chunk_half_rows / row_pair); i++) {
                RegTensor<T> vreg_g1, vreg_g2, vreg_q1, vreg_q2, vreg_k1, vreg_k2;
                RegTensor<float> vreg_gg1, vreg_gg2, vreg_gg3, vreg_gg4, vreg_qq1, vreg_qq2, vreg_qq3, vreg_qq4,
                    vreg_kk1, vreg_kk2, vreg_kk3, vreg_kk4;
                // DataCopy<T, LoadDist::DIST_DINTLV_B16>(vreg_g1, vreg_g2, (__ubuf__ T *)g_ub[id] +
                // i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim)*2);
                if constexpr (gate_f32) {
                    DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_gg1, vreg_gg2,
                                                               (__ubuf__ float *)g_ub[id] + i * (row_pair * key_dim) +
                                                                   offset_id * (chunk_half_rows * key_dim));
                    DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_gg3, vreg_gg4,
                                                               (__ubuf__ float *)g_ub[id] + i * (row_pair * key_dim) +
                                                                   offset_id * (chunk_half_rows * key_dim) + key_dim);
                } else {
                    DataCopy(vreg_g1, (__ubuf__ T *)g_ub[id] + i * (row_pair * key_dim) +
                                          offset_id * (chunk_half_rows * key_dim));
                    DataCopy(vreg_g2, (__ubuf__ T *)g_ub[id] + i * (row_pair * key_dim) +
                                          offset_id * (chunk_half_rows * key_dim) + key_dim);
                }
                // DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_dt1, (__ubuf__ float *)dt_ub[id] + i*2 + offset_id*16);
                // DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_dt2, (__ubuf__ float *)dt_ub[id] + i*2 + offset_id*16 +
                // 1); DataCopy<T, LoadDist::DIST_DINTLV_B16>(vreg_q1, vreg_q2, (__ubuf__ T *)q_ub[id] +
                // i*(row_pair*key_dim) + offset_id*(chunk_half_rows*key_dim)*2); DataCopy<T,
                // LoadDist::DIST_DINTLV_B16>(vreg_k1, vreg_k2, (__ubuf__ T *)k_ub[id] + i*(row_pair*key_dim) +
                // offset_id*(chunk_half_rows*key_dim)*2);
                DataCopy(vreg_q1,
                         (__ubuf__ T *)q_ub[id] + i * (row_pair * key_dim) + offset_id * (chunk_half_rows * key_dim));
                DataCopy(vreg_q2, (__ubuf__ T *)q_ub[id] + i * (row_pair * key_dim) +
                                      offset_id * (chunk_half_rows * key_dim) + key_dim);
                DataCopy(vreg_k1,
                         (__ubuf__ T *)k_ub[id] + i * (row_pair * key_dim) + offset_id * (chunk_half_rows * key_dim));
                DataCopy(vreg_k2, (__ubuf__ T *)k_ub[id] + i * (row_pair * key_dim) +
                                      offset_id * (chunk_half_rows * key_dim) + key_dim);

                if constexpr (!gate_f32) {
                    Cast<float, T, f2bfZero>(vreg_gg1, vreg_g1, preg_all);
                    Cast<float, T, f2bfOne>(vreg_gg2, vreg_g1, preg_all);
                    Cast<float, T, f2bfZero>(vreg_gg3, vreg_g2, preg_all);
                    Cast<float, T, f2bfOne>(vreg_gg4, vreg_g2, preg_all);
                }

                Cast<float, T, f2bfZero>(vreg_qq1, vreg_q1, preg_all);
                Cast<float, T, f2bfOne>(vreg_qq2, vreg_q1, preg_all);
                Cast<float, T, f2bfZero>(vreg_qq3, vreg_q2, preg_all);
                Cast<float, T, f2bfOne>(vreg_qq4, vreg_q2, preg_all);

                DataCopy((__ubuf__ float *)q_ub[id] + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels),
                         vreg_qq1, preg_all);
                DataCopy((__ubuf__ float *)q_ub[id] + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels) + half_channels,
                         vreg_qq3, preg_all);
                DataCopy((__ubuf__ float *)qq2_ub + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels),
                         vreg_qq2, preg_all);
                DataCopy((__ubuf__ float *)qq2_ub + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels) + half_channels,
                         vreg_qq4, preg_all);

                Cast<float, T, f2bfZero>(vreg_kk1, vreg_k1, preg_all);
                Cast<float, T, f2bfOne>(vreg_kk2, vreg_k1, preg_all);
                Cast<float, T, f2bfZero>(vreg_kk3, vreg_k2, preg_all);
                Cast<float, T, f2bfOne>(vreg_kk4, vreg_k2, preg_all);

                DataCopy((__ubuf__ float *)k_ub[id] + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels),
                         vreg_kk1, preg_all);
                DataCopy((__ubuf__ float *)k_ub[id] + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels) + half_channels,
                         vreg_kk3, preg_all);
                DataCopy((__ubuf__ float *)kk2_ub + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels),
                         vreg_kk2, preg_all);
                DataCopy((__ubuf__ float *)kk2_ub + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels) + half_channels,
                         vreg_kk4, preg_all);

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

                DataCopy((__ubuf__ float *)g_ub[id] + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels),
                         vreg_gg1, preg_all);
                DataCopy((__ubuf__ float *)g_ub[id] + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels) + half_channels,
                         vreg_gg3, preg_all);
                DataCopy((__ubuf__ float *)gate_sc1_ub + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels),
                         vreg_gg2, preg_all);
                DataCopy((__ubuf__ float *)gate_sc1_ub + i * (row_pair * half_channels) +
                             offset_id * (chunk_half_rows * half_channels) + half_channels,
                         vreg_gg4, preg_all);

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
            DataCopy((__ubuf__ float *)gamma_ub + half_channels, vreg_gamma2, preg_all);

            vstas(ureg_q, (__ubuf__ float *&)q_sq_sum, 0, POST_UPDATE);
            vstas(ureg_k, (__ubuf__ float *&)k_sq_sum, 0, POST_UPDATE);

            {
                RegTensor<float> vreg_qsum, vreg_ksum, vreg_bb, vreg_ones, vreg_zeros;
                Duplicate(vreg_ones, (float)1.0);
                Duplicate(vreg_zeros, (float)0.0);
                if constexpr (beta_f32) {
                    DataCopy(vreg_bb, (__ubuf__ float *)b_ub[id]);
                } else {
                    // bf16 位技巧:bf16 = fp32 高 16 位,零扩展装载后 <<16 即得 fp32 位模式
                    DataCopy<uint16_t, LoadDist::DIST_US_B16>((RegTensor<uint16_t> &)vreg_bb,
                                                              (__ubuf__ uint16_t *)b_ub[id]);
                    ShiftLefts((RegTensor<uint32_t> &)vreg_bb, (RegTensor<uint32_t> &)vreg_bb,
                               (int16_t)bits_per_16b_elem, preg_all);
                }
                FusedExpSub(vreg_bb, vreg_zeros, vreg_bb, preg_all);
                Adds(vreg_bb, vreg_bb, (float)1.0, preg_all);
                Div(vreg_bb, vreg_ones, vreg_bb, preg_all);

                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                DataCopy((__ubuf__ float *)beta_ub, vreg_bb, preg_all);
                DataCopy(vreg_qsum, (__ubuf__ float *)q_sq_sum2);
                DataCopy(vreg_ksum, (__ubuf__ float *)k_sq_sum2);
                // rstd = 1/sqrt(sum + epsilon);
                // 两个 pass 的平方和已先行汇入 tmp_ub,此处是唯一取 rstd 的单点
                Adds(vreg_qsum, vreg_qsum, epsilon, preg_all);
                Adds(vreg_ksum, vreg_ksum, epsilon, preg_all);
                Sqrt(vreg_qsum, vreg_qsum, preg_all);
                Sqrt(vreg_ksum, vreg_ksum, preg_all);
                Div(vreg_qsum, vreg_ones, vreg_qsum, preg_all);
                Div(vreg_ksum, vreg_ones, vreg_ksum, preg_all);
                DataCopy((__ubuf__ float *)q_sq_sum2, vreg_qsum, preg_all);
                DataCopy((__ubuf__ float *)k_sq_sum2, vreg_ksum, preg_all);
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            }

            for (uint16_t i = 0; i < (uint16_t)(chunk_size / row_pair); i++) {
                RegTensor<float> vreg_kk1, vreg_kk2, vreg_kk3, vreg_kk4, vreg_qq1, vreg_qq2, vreg_qq3, vreg_qq4;
                RegTensor<float> vreg_kn1, vreg_kn2, vreg_qn1, vreg_qn2;
                // DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_qq1, vreg_qq2, (__ubuf__ float *)q_ub[id] +
                // i*(row_pair*half_channels));
                DataCopy(vreg_qq1, (__ubuf__ float *)q_ub[id] + i * (row_pair * half_channels));
                DataCopy(vreg_qq3, (__ubuf__ float *)q_ub[id] + i * (row_pair * half_channels) + half_channels);
                DataCopy(vreg_qq2, (__ubuf__ float *)qq2_ub + i * (row_pair * half_channels));
                DataCopy(vreg_qq4, (__ubuf__ float *)qq2_ub + i * (row_pair * half_channels) + half_channels);
                // DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_qq3, vreg_qq4, (__ubuf__ float *)qq2_ub +
                // i*(row_pair*half_channels)); DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_kk1, vreg_kk2, (__ubuf__
                // float *)k_ub[id] + i*(row_pair*half_channels));
                DataCopy(vreg_kk1, (__ubuf__ float *)k_ub[id] + i * (row_pair * half_channels));
                DataCopy(vreg_kk3, (__ubuf__ float *)k_ub[id] + i * (row_pair * half_channels) + half_channels);
                DataCopy(vreg_kk2, (__ubuf__ float *)kk2_ub + i * (row_pair * half_channels));
                DataCopy(vreg_kk4, (__ubuf__ float *)kk2_ub + i * (row_pair * half_channels) + half_channels);
                // DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_kk3, vreg_kk4, (__ubuf__ float *)kk2_ub +
                // i*(row_pair*half_channels));

                DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_qn1, (__ubuf__ float *)q_sq_sum2 + i * row_pair);
                DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_qn2, (__ubuf__ float *)q_sq_sum2 + i * row_pair + 1);
                DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_kn1, (__ubuf__ float *)k_sq_sum2 + i * row_pair);
                DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_kn2, (__ubuf__ float *)k_sq_sum2 + i * row_pair + 1);

                Mul(vreg_qq1, vreg_qq1, vreg_qn1, preg_all);
                Mul(vreg_qq2, vreg_qq2, vreg_qn1, preg_all);
                Mul(vreg_qq3, vreg_qq3, vreg_qn2, preg_all);
                Mul(vreg_qq4, vreg_qq4, vreg_qn2, preg_all);

                Mul(vreg_kk1, vreg_kk1, vreg_kn1, preg_all);
                Mul(vreg_kk2, vreg_kk2, vreg_kn1, preg_all);
                Mul(vreg_kk3, vreg_kk3, vreg_kn2, preg_all);
                Mul(vreg_kk4, vreg_kk4, vreg_kn2, preg_all);

                Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qq1, vreg_qq1, preg_all);
                Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_qq2, vreg_qq2, preg_all);
                Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qq3, vreg_qq3, preg_all);
                Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_qq4, vreg_qq4, preg_all);

                Or((RegTensor<uint16_t> &)vreg_qq1, (RegTensor<uint16_t> &)vreg_qq1, (RegTensor<uint16_t> &)vreg_qq2,
                   preg_all);
                Or((RegTensor<uint16_t> &)vreg_qq3, (RegTensor<uint16_t> &)vreg_qq3, (RegTensor<uint16_t> &)vreg_qq4,
                   preg_all);

                Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_kk1, vreg_kk1, preg_all);
                Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_kk2, vreg_kk2, preg_all);
                Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_kk3, vreg_kk3, preg_all);
                Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_kk4, vreg_kk4, preg_all);

                Or((RegTensor<uint16_t> &)vreg_kk1, (RegTensor<uint16_t> &)vreg_kk1, (RegTensor<uint16_t> &)vreg_kk2,
                   preg_all);
                Or((RegTensor<uint16_t> &)vreg_kk3, (RegTensor<uint16_t> &)vreg_kk3, (RegTensor<uint16_t> &)vreg_kk4,
                   preg_all);

                DataCopy((__ubuf__ T *)q_ub[id] + i * (row_pair * key_dim), (RegTensor<T> &)vreg_qq1, preg_all);
                DataCopy((__ubuf__ T *)q_ub[id] + i * (row_pair * key_dim) + key_dim, (RegTensor<T> &)vreg_qq3,
                         preg_all);
                DataCopy((__ubuf__ T *)k_ub[id] + i * (row_pair * key_dim), (RegTensor<T> &)vreg_kk1, preg_all);
                DataCopy((__ubuf__ T *)k_ub[id] + i * (row_pair * key_dim) + key_dim, (RegTensor<T> &)vreg_kk3,
                         preg_all);
            }
        }
    }

    if (valid_rows < chunk_size) {
        // 变换后修正只剩 beta:beta_eff 无效车道清零(sigmoid(0)=0.5/陈旧值,
        // Select 位选杀 NaN)。gamma 无需修正:raw g 尾行已填 -inf,无效行
        // step_gate 恒 -0;q/k 无需二次清零:装载期补零 + epsilon
        // 归一化天然归零。
        FixTailBetaF32(beta_ub, (float)valid_rows);
    }
}

template <typename T, bool IsVarlen, bool HasTail>
template <uint32_t id>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_prepare_qplus_kplus_kminus_kres(
    __ubuf__ void *qplus_ub, __ubuf__ void *qplusb_ub, __ubuf__ void *kplus_ub, __ubuf__ void *kplusb_ub,
    __ubuf__ void *kminus_ub, __ubuf__ void *kres_ub, __ubuf__ void *gate_sc_ub, __ubuf__ void *gamma_ub)
{
    uint32_t scale_bits = (uint32_t)scale16 << bits_per_16b_elem;
    float scale = *((float *)&scale_bits);

    __VEC_SCOPE__
    {
        RegTensor<float> vreg_scale;
        RegTensor<float> vreg_gs1, vreg_gs2, vreg_gss3, vreg_gss4, vreg_ngs1_exp, vreg_ngs2_exp, vreg_ngss3_exp,
            vreg_ngss4_exp;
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
            DataCopy(vreg_gs3, (__ubuf__ float *)tmp_ub[id] + 2 * tmp_slot_elems);
            DataCopy(vreg_gs4, (__ubuf__ float *)tmp_ub[id] + 3 * tmp_slot_elems);
            Exp(vreg_gamma_exp1, vreg_gs3, preg_all);
            Exp(vreg_gamma_exp2, vreg_gs4, preg_all);
            Adds(vreg_gamma_exp1_f32_low, vreg_gamma_exp1, (float)0.0, preg_all);
            Adds(vreg_gamma_exp1_f32_high, vreg_gamma_exp2, (float)0.0, preg_all);

            DataCopy(vreg_gamma_exp2, (__ubuf__ float *)gamma_ub);
            DataCopy(vreg_gamma_exp3, (__ubuf__ float *)gamma_ub + half_channels);

            Exp(vreg_ngss3_exp, vreg_gamma_exp2, preg_all);
            Exp(vreg_ngss4_exp, vreg_gamma_exp3, preg_all);
            Interleave((RegTensor<uint32_t> &)vreg_ngss3_exp, (RegTensor<uint32_t> &)vreg_ngss4_exp,
                       (RegTensor<uint32_t> &)vreg_ngss3_exp, (RegTensor<uint32_t> &)vreg_ngss4_exp);

            DataCopy((__ubuf__ float *)gamma_ub, vreg_ngss3_exp, preg_all);
            DataCopy((__ubuf__ float *)gamma_ub + half_channels, vreg_ngss4_exp, preg_all);

            FusedExpSub(vreg_gamma_exp2, vreg_gamma_exp2, vreg_gs3, preg_all);
            FusedExpSub(vreg_gamma_exp3, vreg_gamma_exp3, vreg_gs4, preg_all);
        }

        for (uint16_t i = 0; i < (uint16_t)chunk_half_rows; i++) {
            RegTensor<T> vreg_kk1, vreg_kk2, vreg_qq1, vreg_qq2;
            RegTensor<float> vreg_gg1, vreg_gg2, vreg_gg3, vreg_gg4;
            RegTensor<float> vreg_gs1_exp, vreg_gs2_exp, vreg_gss3_exp, vreg_gss4_exp;
            RegTensor<float> vreg_kk1_f32_low, vreg_kk1_f32_high;
            RegTensor<float> vreg_kk2_f32_low, vreg_kk2_f32_high;
            RegTensor<float> vreg_qq1_f32_low, vreg_qq1_f32_high;
            RegTensor<float> vreg_qq2_f32_low, vreg_qq2_f32_high;
            DataCopy(vreg_kk1, (__ubuf__ T *)k_ub[id] + i * key_dim);
            DataCopy(vreg_kk2, (__ubuf__ T *)k_ub[id] + i * key_dim + chunk_half_rows * key_dim);

            Cast<float, T, bf2fZero>(vreg_kk1_f32_low, vreg_kk1, preg_all);
            Cast<float, T, bf2fOne>(vreg_kk1_f32_high, vreg_kk1, preg_all);
            Cast<float, T, bf2fZero>(vreg_kk2_f32_low, vreg_kk2, preg_all);
            Cast<float, T, bf2fOne>(vreg_kk2_f32_high, vreg_kk2, preg_all);

            DataCopy(vreg_gg1, (__ubuf__ float *)g_ub[id] + i * half_channels);
            DataCopy(vreg_gg2, (__ubuf__ float *)gate_sc_ub + i * half_channels);
            DataCopy(vreg_gg3, (__ubuf__ float *)g_ub[id] + i * half_channels + chunk_half_rows * half_channels);
            DataCopy(vreg_gg4, (__ubuf__ float *)gate_sc_ub + i * half_channels + chunk_half_rows * half_channels);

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
            // Exp(vreg_gs3, vreg_gs3, preg_all);
            // Exp(vreg_gs4, vreg_gs4, preg_all);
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
            Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg1, (RegTensor<uint16_t> &)vreg_gg3,
               preg_all);
            DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kminus_ub + i * block_elems_16b,
                                                                 vreg_pack, 33, preg_all);
            Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg4, vreg_gg4, preg_all);
            Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg2, vreg_gg2, preg_all);
            Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg2, (RegTensor<uint16_t> &)vreg_gg4,
               preg_all);
            DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kminus_ub + i * block_elems_16b +
                                                                     chunk_half_rows * block_elems_16b,
                                                                 vreg_pack, 33, preg_all);

            Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_kres1_f32_high, vreg_kres1_f32_high, preg_all);
            Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_kres1_f32_low, vreg_kres1_f32_low, preg_all);
            Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_kres1_f32_low,
               (RegTensor<uint16_t> &)vreg_kres1_f32_high, preg_all);
            DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kres_ub + i * block_elems_16b, vreg_pack,
                                                                 33, preg_all);
            Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_kres2_f32_high, vreg_kres2_f32_high, preg_all);
            Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_kres2_f32_low, vreg_kres2_f32_low, preg_all);
            Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_kres2_f32_low,
               (RegTensor<uint16_t> &)vreg_kres2_f32_high, preg_all);
            DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kres_ub + i * block_elems_16b +
                                                                     chunk_half_rows * block_elems_16b,
                                                                 vreg_pack, 33, preg_all);

            // 前半 kPlus。
            Mul(vreg_gg1, vreg_kk1_f32_low, vreg_gs1_exp, preg_all);
            Mul(vreg_gg3, vreg_kk1_f32_high, vreg_gs2_exp, preg_all);
            Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg1, vreg_gg1, preg_all);
            Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg3, vreg_gg3, preg_all);
            Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg1, (RegTensor<uint16_t> &)vreg_gg3,
               preg_all);
            DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kplus_ub + i * block_elems_16b,
                                                                 vreg_pack, 33, preg_all);

            // 后半先保留 kPlusB，再乘 anchor 得到 kPlus。
            Mul(vreg_gg1, vreg_kk2_f32_low, vreg_gss3_exp, preg_all);
            Mul(vreg_gg3, vreg_kk2_f32_high, vreg_gss4_exp, preg_all);
            Mul(vreg_gg2, vreg_gg1, vreg_gamma_exp1_f32_low, preg_all);
            Mul(vreg_gg4, vreg_gg3, vreg_gamma_exp1_f32_high, preg_all);
            Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg1, vreg_gg1, preg_all);
            Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg3, vreg_gg3, preg_all);
            Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg1, (RegTensor<uint16_t> &)vreg_gg3,
               preg_all);
            DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kplusb_ub + i * block_elems_16b,
                                                                 vreg_pack, 17, preg_all);
            Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg2, vreg_gg2, preg_all);
            Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg4, vreg_gg4, preg_all);
            Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg2, (RegTensor<uint16_t> &)vreg_gg4,
               preg_all);
            DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)kplus_ub + i * block_elems_16b +
                                                                     chunk_half_rows * block_elems_16b,
                                                                 vreg_pack, 33, preg_all);

            // k 全部写回后再处理 q，缩短 FP32 寄存器跨 Stage 的生命周期。
            DataCopy(vreg_qq1, (__ubuf__ T *)q_ub[id] + i * key_dim);
            DataCopy(vreg_qq2, (__ubuf__ T *)q_ub[id] + i * key_dim + chunk_half_rows * key_dim);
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
            Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg1, (RegTensor<uint16_t> &)vreg_gg3,
               preg_all);
            DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)qplus_ub + i * block_elems_16b,
                                                                 vreg_pack, 33, preg_all);

            Mul(vreg_gg1, vreg_qq2_f32_low, vreg_gss3_exp, preg_all);
            Mul(vreg_gg3, vreg_qq2_f32_high, vreg_gss4_exp, preg_all);
            Mul(vreg_gg2, vreg_gg1, vreg_gamma_exp1_f32_low, preg_all);
            Mul(vreg_gg4, vreg_gg3, vreg_gamma_exp1_f32_high, preg_all);
            Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg1, vreg_gg1, preg_all);
            Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg3, vreg_gg3, preg_all);
            Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg1, (RegTensor<uint16_t> &)vreg_gg3,
               preg_all);
            DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)qplusb_ub + i * block_elems_16b,
                                                                 vreg_pack, 17, preg_all);
            Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_gg2, vreg_gg2, preg_all);
            Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_gg4, vreg_gg4, preg_all);
            Or((RegTensor<uint16_t> &)vreg_pack, (RegTensor<uint16_t> &)vreg_gg2, (RegTensor<uint16_t> &)vreg_gg4,
               preg_all);
            DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)qplus_ub + i * block_elems_16b +
                                                                     chunk_half_rows * block_elems_16b,
                                                                 vreg_pack, 33, preg_all);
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

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_tril(__ubuf__ void *masked_qk_ub, __ubuf__ void *l_ub,
                                                              __ubuf__ void *kplus_kminus_ub,
                                                              __ubuf__ void *qplus_kminus_ub, __ubuf__ void *beta_ub)
{
    // T=1:qk 配对路径的 gate 因子恒相消(Aqk = qPlus·kMinusᵀ 与 gate 无关),
    // 用归一化裸 q/k 重算 score[0,0] 覆写 fp32 GEMM 结果。归一化 q/k 在
    // q_ub/k_ub(prepare_g3 写回,行 0 在 subid 0);scale 乘进 BF16(qn·scale)。
    if (seq_len == 1 && !task_empty && subid == 0) {
        __VEC_SCOPE__
        {
            MaskReg preg_all0 = CreateMask<uint16_t, MaskPattern::ALL>();
            uint32_t scale_bits0 = (uint32_t)scale16 << bits_per_16b_elem;
            float scale0 = *((float *)&scale_bits0);
            RegTensor<float> vreg_scale0, vreg_q0l, vreg_q0h, vreg_k0l, vreg_k0h;
            RegTensor<T> vreg_q0, vreg_k0;
            Duplicate(vreg_scale0, scale0);
            DataCopy(vreg_q0, (__ubuf__ T *)q_ub[0]); // 行 0:归一化 bf16
            DataCopy(vreg_k0, (__ubuf__ T *)k_ub[0]);
            Cast<float, T, bf2fZero>(vreg_q0l, vreg_q0, preg_all0);
            Cast<float, T, bf2fOne>(vreg_q0h, vreg_q0, preg_all0);
            Cast<float, T, bf2fZero>(vreg_k0l, vreg_k0, preg_all0);
            Cast<float, T, bf2fOne>(vreg_k0h, vreg_k0, preg_all0);
            Mul(vreg_q0l, vreg_q0l, vreg_scale0, preg_all0);
            Mul(vreg_q0h, vreg_q0h, vreg_scale0, preg_all0);
            // BF16(qn·scale) 往返:与 qPlus 同一舍入位置
            Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_q0l, vreg_q0l, preg_all0);
            Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_q0h, vreg_q0h, preg_all0);
            Or((RegTensor<uint16_t> &)vreg_q0, (RegTensor<uint16_t> &)vreg_q0l, (RegTensor<uint16_t> &)vreg_q0h,
               preg_all0);
            Cast<float, T, bf2fZero>(vreg_q0l, vreg_q0, preg_all0);
            Cast<float, T, bf2fOne>(vreg_q0h, vreg_q0, preg_all0);
            // fp32 点积,与 GEMM 的 L0C fp32 累加语义一致
            Mul(vreg_q0l, vreg_q0l, vreg_k0l, preg_all0);
            Mul(vreg_q0h, vreg_q0h, vreg_k0h, preg_all0);
            Add(vreg_q0l, vreg_q0l, vreg_q0h, preg_all0);
            ReduceSum(vreg_q0l, vreg_q0l, preg_all0);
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

    __VEC_SCOPE__
    {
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

                DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_beta1, (__ubuf__ float *)beta_ub + i * chunk_half_rows +
                                                                        j * (chunk_half_rows / 2) + subid * chunk_size);
                Interleave((RegTensor<float> &)vreg_beta1, (RegTensor<float> &)vreg_beta2,
                           (RegTensor<float> &)vreg_beta1, (RegTensor<float> &)vreg_beta1);

                DataCopy(vreg_kk1, (__ubuf__ float *)kplus_kminus_ub + i * (3 * fractal_elems) + j * (8 * fractal_len));
                DataCopy(vreg_kk2, (__ubuf__ float *)kplus_kminus_ub + i * (3 * fractal_elems) + j * (8 * fractal_len) +
                                       4 * fractal_len);

                DataCopy(vreg_qk1, (__ubuf__ float *)qplus_kminus_ub + i * (3 * fractal_elems) + j * (8 * fractal_len));
                DataCopy(vreg_qk2, (__ubuf__ float *)qplus_kminus_ub + i * (3 * fractal_elems) + j * (8 * fractal_len) +
                                       4 * fractal_len);

                Mul(vreg_kk1, vreg_kk1, vreg_beta1, preg_all);
                Mul(vreg_kk2, vreg_kk2, vreg_beta2, preg_all);

                DataCopy(vreg_tril_mask1, (__ubuf__ float *)strict_tril_mask + j * (8 * fractal_len));
                DataCopy(vreg_tril_mask2, (__ubuf__ float *)strict_tril_mask + j * (8 * fractal_len) + 4 * fractal_len);

                Mul(vreg_kk1, vreg_kk1, vreg_tril_mask1, preg_all);
                Mul(vreg_kk2, vreg_kk2, vreg_tril_mask2, preg_all);

                DataCopy(vreg_identity1, (__ubuf__ float *)identity + j * (8 * fractal_len));
                DataCopy(vreg_identity2, (__ubuf__ float *)identity + j * (8 * fractal_len) + 4 * fractal_len);

                Add(vreg_tril_mask1, vreg_tril_mask1, vreg_identity1, preg_all);
                Add(vreg_tril_mask2, vreg_tril_mask2, vreg_identity2, preg_all);

                // Add(vreg_kk1, vreg_kk1, vreg_identity1, preg_all);
                // Add(vreg_kk2, vreg_kk2, vreg_identity2, preg_all);

                Mul(vreg_qk1, vreg_qk1, vreg_tril_mask1, preg_all);
                Mul(vreg_qk2, vreg_qk2, vreg_tril_mask2, preg_all);

                Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qk1, vreg_qk1, preg_all);
                Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_qk2, vreg_qk2, preg_all);

                DataCopy((__ubuf__ float *)l_ub + i * (3 * fractal_elems) + j * (8 * fractal_len), vreg_kk1, preg_all);
                DataCopy((__ubuf__ float *)l_ub + i * (3 * fractal_elems) + j * (8 * fractal_len) + 4 * fractal_len,
                         vreg_kk2, preg_all);
                // DataCopy((__ubuf__ float *)l_ub + i*(3*fractal_elems) + 2*fractal_elems + j*(8*fractal_len),
                // vreg_kk3, preg_all); DataCopy((__ubuf__ float *)l_ub + i*(3*fractal_elems) + 2*fractal_elems +
                // j*(8*fractal_len) + 4*fractal_len, vreg_kk4, preg_all);
                DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                    (__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i * (3 * fractal_elems) + j * (8 * fractal_len)),
                    (RegTensor<uint32_t> &)vreg_qk1, preg_all);
                DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                    (__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i * (3 * fractal_elems) + j * (8 * fractal_len) +
                                          4 * fractal_len),
                    (RegTensor<uint32_t> &)vreg_qk2, preg_all);
                DataCopy((__ubuf__ T *)masked_qk_ub + 2 * fractal_elems + j * (8 * fractal_len), vreg_qk34, preg_all);
            }
        }

        i = 1;
        for (uint16_t j = 0; j < 2; j++) {
            RegTensor<float> vreg_tril_mask1, vreg_tril_mask2;
            RegTensor<float> vreg_identity1, vreg_identity2;
            RegTensor<float> vreg_beta1, vreg_beta2;
            RegTensor<float> vreg_qk1, vreg_qk2, vreg_qk3, vreg_qk4, vreg_kk1, vreg_kk2, vreg_kkk1, vreg_kkk2;

            DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_beta1, (__ubuf__ float *)beta_ub + i * chunk_half_rows +
                                                                    j * (chunk_half_rows / 2) + subid * chunk_size);
            Interleave((RegTensor<float> &)vreg_beta1, (RegTensor<float> &)vreg_beta2, (RegTensor<float> &)vreg_beta1,
                       (RegTensor<float> &)vreg_beta1);

            DataCopy(vreg_kk1, (__ubuf__ float *)kplus_kminus_ub + i * (3 * fractal_elems) + j * (8 * fractal_len));
            DataCopy(vreg_kk2, (__ubuf__ float *)kplus_kminus_ub + i * (3 * fractal_elems) + j * (8 * fractal_len) +
                                   4 * fractal_len);

            DataCopy(vreg_kkk1, (__ubuf__ float *)kplus_kminus_ub + i * 16 * 16 + j * (8 * fractal_len));
            DataCopy(vreg_kkk2,
                     (__ubuf__ float *)kplus_kminus_ub + i * 16 * 16 + j * (8 * fractal_len) + 4 * fractal_len);

            DataCopy(vreg_qk1, (__ubuf__ float *)qplus_kminus_ub + i * (3 * fractal_elems) + j * (8 * fractal_len));
            DataCopy(vreg_qk2, (__ubuf__ float *)qplus_kminus_ub + i * (3 * fractal_elems) + j * (8 * fractal_len) +
                                   4 * fractal_len);

            DataCopy(vreg_qk3, (__ubuf__ float *)qplus_kminus_ub + i * 16 * 16 * 1 + j * (8 * fractal_len));
            DataCopy(vreg_qk4,
                     (__ubuf__ float *)qplus_kminus_ub + i * 16 * 16 * 1 + j * (8 * fractal_len) + 4 * fractal_len);

            // Muls(vreg_kkk1, vreg_kkk1, (float)-1.0, preg_all);
            // Muls(vreg_kkk2, vreg_kkk2, (float)-1.0, preg_all);

            Mul(vreg_kk1, vreg_kk1, vreg_beta1, preg_all);
            Mul(vreg_kk2, vreg_kk2, vreg_beta2, preg_all);
            Mul(vreg_kkk1, vreg_kkk1, vreg_beta1, preg_all);
            Mul(vreg_kkk2, vreg_kkk2, vreg_beta2, preg_all);

            DataCopy(vreg_tril_mask1, (__ubuf__ float *)strict_tril_mask + j * (8 * fractal_len));
            DataCopy(vreg_tril_mask2, (__ubuf__ float *)strict_tril_mask + j * (8 * fractal_len) + 4 * fractal_len);

            Mul(vreg_kk1, vreg_kk1, vreg_tril_mask1, preg_all);
            Mul(vreg_kk2, vreg_kk2, vreg_tril_mask2, preg_all);

            DataCopy(vreg_identity1, (__ubuf__ float *)identity + j * (8 * fractal_len));
            DataCopy(vreg_identity2, (__ubuf__ float *)identity + j * (8 * fractal_len) + 4 * fractal_len);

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

            DataCopy((__ubuf__ float *)l_ub + i * (3 * fractal_elems) + j * (8 * fractal_len), vreg_kk1, preg_all);
            DataCopy((__ubuf__ float *)l_ub + i * (3 * fractal_elems) + j * (8 * fractal_len) + 4 * fractal_len,
                     vreg_kk2, preg_all);
            DataCopy((__ubuf__ float *)l_ub + i * 16 * 16 + j * (8 * fractal_len), vreg_kkk1, preg_all);
            DataCopy((__ubuf__ float *)l_ub + i * 16 * 16 + j * (8 * fractal_len) + 4 * fractal_len, vreg_kkk2,
                     preg_all);
            DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                (__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i * (3 * fractal_elems) + j * (8 * fractal_len)),
                (RegTensor<uint32_t> &)vreg_qk1, preg_all);
            DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub +
                                                                               i * (3 * fractal_elems) +
                                                                               j * (8 * fractal_len) + 4 * fractal_len),
                                                         (RegTensor<uint32_t> &)vreg_qk2, preg_all);
            DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                (__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub + i * 16 * 16 * 1 + j * (8 * fractal_len)),
                (RegTensor<uint32_t> &)vreg_qk3, preg_all);
            DataCopy<uint32_t, StoreDist::DIST_PACK_B32>((__ubuf__ uint32_t *)((__ubuf__ T *)masked_qk_ub +
                                                                               i * 16 * 16 * 1 + j * (8 * fractal_len) +
                                                                               4 * fractal_len),
                                                         (RegTensor<uint32_t> &)vreg_qk4, preg_all);
        }
    }
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_tril_inv1(__ubuf__ void *m1_ub, __ubuf__ void *l_ub)
{
    __ubuf__ float *l_ub1 = (__ubuf__ float *)l_ub + 1 * fractal_len;
    __ubuf__ float *l_ub2 = (__ubuf__ float *)l_ub + 2 * fractal_len;
    __ubuf__ float *l_ub3 = (__ubuf__ float *)l_ub + 3 * fractal_len;
    __ubuf__ float *l_ub4 = (__ubuf__ float *)l_ub + 4 * fractal_len;
    __ubuf__ float *id_ub1 = (__ubuf__ float *)identity + 0 * fractal_len;
    __ubuf__ float *id_ub2 = (__ubuf__ float *)identity + 1 * fractal_len;
    __ubuf__ float *id_ub3 = (__ubuf__ float *)identity + 2 * fractal_len;
    __ubuf__ float *id_ub4 = (__ubuf__ float *)identity + 3 * fractal_len;
    __ubuf__ uint32_t *m_ub1 = (__ubuf__ uint32_t *)m1_ub;
    // __ubuf__ float *m_ub2 = (__ubuf__ float *)m_ub + 1*fractal_len;
    // __ubuf__ float *m_ub3 = (__ubuf__ float *)m_ub + 2*fractal_len;
    // __ubuf__ float *m_ub4 = (__ubuf__ float *)m_ub + 3*fractal_len;
    __VEC_SCOPE__
    {
        // MaskReg preg_all = CreateMask<uint32_t, MaskPattern::ALL>();
        // MaskReg preg_val = CreateMask<uint32_t, MaskPattern::Q>();
        AscendC::Reg::MaskReg preg_val = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::Q>();
        AscendC::Reg::RegTensor<float> vreg1, vreg2, vreg3, vreg4, vreg5, vreg6, vreg7, vreg8, vreg9, vreg10, vreg11,
            vreg12, vreg13, vreg14, vreg15, vreg16;
        AscendC::Reg::RegTensor<float> vreg_s1, vreg_s2, vreg_s3, vreg_s4;

        // line 1
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg1, id_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg2, id_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg3, id_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg4, id_ub4, fp32_lanes);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg5, id_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg6, id_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg7, id_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg8, id_ub4, fp32_lanes);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg9, id_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg10, id_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg11, id_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg12, id_ub4, fp32_lanes);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg13, id_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg14, id_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg15, id_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg16, id_ub4, fp32_lanes);

        // // line 2
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg1, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg1, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg1, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg1, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg2, vreg2, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg3, vreg3, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg4, vreg4, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg5, vreg5, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg1, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg1, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg1, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg1, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg6, vreg6, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg7, vreg7, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg8, vreg8, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg9, vreg9, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg1, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg1, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg1, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg1, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg10, vreg10, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg11, vreg11, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-12 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-12 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-12 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg1, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg1, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg1, vreg_s3, preg_val);

        AscendC::Reg::Sub(vreg14, vreg14, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s3, preg_val);

        // vcvt((vector_bf16 &)vreg1, vreg1, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg1, fractal_len, preg_val);

        // // line 3

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg2, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg2, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg2, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg2, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg3, vreg3, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg4, vreg4, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg5, vreg5, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg6, vreg6, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg2, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg2, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg2, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg2, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg7, vreg7, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg8, vreg8, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg9, vreg9, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg10, vreg10, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg2, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg2, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg2, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg2, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg11, vreg11, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-12 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-12 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg2, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg2, vreg_s2, preg_val);

        AscendC::Reg::Sub(vreg15, vreg15, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s2, preg_val);

        // vcvt((vector_bf16 &)vreg2, vreg2, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg2, fractal_len, preg_val);

        // // line 4

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg3, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg3, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg3, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg3, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg4, vreg4, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg5, vreg5, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg6, vreg6, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg7, vreg7, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg3, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg3, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg3, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg3, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg8, vreg8, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg9, vreg9, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg10, vreg10, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg11, vreg11, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg3, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg3, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg3, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg3, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg12, vreg12, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-12 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg3, vreg_s1, preg_val);

        AscendC::Reg::Sub(vreg16, vreg16, vreg_s1, preg_val);

        // vcvt((vector_bf16 &)vreg3, vreg3, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg3, fractal_len, preg_val);

        // // line 5

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg4, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg4, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg4, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg4, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg5, vreg5, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg6, vreg6, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg7, vreg7, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg8, vreg8, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg4, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg4, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg4, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg4, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg9, vreg9, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg10, vreg10, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg11, vreg11, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg4, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg4, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg4, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg4, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg13, vreg13, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s4, preg_val);

        // vcvt((vector_bf16 &)vreg4, vreg4, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg4, fractal_len, preg_val);

        // // line 6

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg5, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg5, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg5, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg5, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg6, vreg6, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg7, vreg7, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg8, vreg8, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg9, vreg9, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg5, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg5, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg5, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg5, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg10, vreg10, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg11, vreg11, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg5, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg5, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg5, vreg_s3, preg_val);

        AscendC::Reg::Sub(vreg14, vreg14, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s3, preg_val);

        // vcvt((vector_bf16 &)vreg5, vreg5, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg5, fractal_len, preg_val);

        // // line 7

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg6, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg6, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg6, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg6, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg7, vreg7, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg8, vreg8, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg9, vreg9, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg10, vreg10, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg6, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg6, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg6, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg6, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg11, vreg11, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg6, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg6, vreg_s2, preg_val);

        AscendC::Reg::Sub(vreg15, vreg15, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s2, preg_val);

        // vcvt((vector_bf16 &)vreg6, vreg6, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg6, fractal_len, preg_val);

        // // line 8

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg7, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg7, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg7, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg7, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg8, vreg8, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg9, vreg9, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg10, vreg10, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg11, vreg11, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg7, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg7, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg7, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg7, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg12, vreg12, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg7, vreg_s1, preg_val);

        AscendC::Reg::Sub(vreg16, vreg16, vreg_s1, preg_val);

        // vcvt((vector_bf16 &)vreg7, vreg7, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg7, fractal_len, preg_val);

        // // line 9

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg8, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg8, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg8, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg8, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg9, vreg9, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg10, vreg10, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg11, vreg11, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg8, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg8, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg8, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg8, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg13, vreg13, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s4, preg_val);

        // vcvt((vector_bf16 &)vreg8, vreg8, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg8, fractal_len, preg_val);

        // // line 10

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg9, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg9, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg9, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg9, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg10, vreg10, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg11, vreg11, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg9, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg9, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg9, vreg_s3, preg_val);

        AscendC::Reg::Sub(vreg14, vreg14, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s3, preg_val);

        // vcvt((vector_bf16 &)vreg9, vreg9, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg9, fractal_len, preg_val);

        // // line 11

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg10, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg10, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg10, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg10, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg11, vreg11, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg10, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg10, vreg_s2, preg_val);

        AscendC::Reg::Sub(vreg15, vreg15, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s2, preg_val);

        // vcvt((vector_bf16 &)vreg10, vreg10, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg10, fractal_len, preg_val);

        // // line 12

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg11, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg11, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg11, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg11, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg12, vreg12, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg11, vreg_s1, preg_val);

        AscendC::Reg::Sub(vreg16, vreg16, vreg_s1, preg_val);

        // vcvt((vector_bf16 &)vreg11, vreg11, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg11, fractal_len, preg_val);

        // // line 13

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg12, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg12, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg12, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg12, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg13, vreg13, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s4, preg_val);

        // vcvt((vector_bf16 &)vreg12, vreg12, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg12, fractal_len, preg_val);

        // // line 14

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg13, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg13, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg13, vreg_s3, preg_val);

        AscendC::Reg::Sub(vreg14, vreg14, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s3, preg_val);

        // vcvt((vector_bf16 &)vreg13, vreg13, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg13, fractal_len, preg_val);

        // // line 15

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg14, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg14, vreg_s2, preg_val);

        AscendC::Reg::Sub(vreg15, vreg15, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s2, preg_val);

        // vcvt((vector_bf16 &)vreg14, vreg14, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg14, fractal_len, preg_val);

        // // line 16

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg15, vreg_s1, preg_val);

        AscendC::Reg::Sub(vreg16, vreg16, vreg_s1, preg_val);

        // vcvt((vector_bf16 &)vreg15, vreg15, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg15, fractal_len, preg_val);

        // vcvt((vector_bf16 &)vreg16, vreg16, preg_val, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg16, fractal_len, preg_val);
    }
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_tril_inv2(__ubuf__ void *m_ub, __ubuf__ void *m1_ub,
                                                                   __ubuf__ void *l_ub)
{
    __ubuf__ float *l1_ub1 = (__ubuf__ float *)l_ub + fractal_elems + 0 * fractal_len;
    __ubuf__ float *l1_ub2 = (__ubuf__ float *)l_ub + fractal_elems + 1 * fractal_len;
    __ubuf__ float *l1_ub3 = (__ubuf__ float *)l_ub + fractal_elems + 2 * fractal_len;
    __ubuf__ float *l1_ub4 = (__ubuf__ float *)l_ub + fractal_elems + 3 * fractal_len;
    __ubuf__ float *l_ub1 = (__ubuf__ float *)l_ub + 3 * fractal_elems + 1 * fractal_len;
    __ubuf__ float *l_ub2 = (__ubuf__ float *)l_ub + 3 * fractal_elems + 2 * fractal_len;
    __ubuf__ float *l_ub3 = (__ubuf__ float *)l_ub + 3 * fractal_elems + 3 * fractal_len;
    __ubuf__ float *l_ub4 = (__ubuf__ float *)l_ub + 3 * fractal_elems + 4 * fractal_len;
    __ubuf__ float *id_ub1 = (__ubuf__ float *)identity + 0 * fractal_len - fractal_len;
    __ubuf__ float *id_ub2 = (__ubuf__ float *)identity + 1 * fractal_len - fractal_len;
    __ubuf__ float *id_ub3 = (__ubuf__ float *)identity + 2 * fractal_len - fractal_len;
    __ubuf__ float *id_ub4 = (__ubuf__ float *)identity + 3 * fractal_len - fractal_len;
    __ubuf__ uint32_t *m_ub0 = (__ubuf__ uint32_t *)m_ub;
    __ubuf__ uint32_t *m_ub1 = (__ubuf__ uint32_t *)m_ub + fractal_elems / 2;
    __ubuf__ uint32_t *m_ub2 = (__ubuf__ uint32_t *)m_ub + 3 * (fractal_elems / 2) - fractal_len / 2;
    // __ubuf__ float *m_ub2 = (__ubuf__ float *)m_ub + 1*fractal_len;
    // __ubuf__ float *m_ub3 = (__ubuf__ float *)m_ub + 2*fractal_len;
    // __ubuf__ float *m_ub4 = (__ubuf__ float *)m_ub + 3*fractal_len;
    __VEC_SCOPE__
    {
        // MaskReg preg_all = CreateMask<uint32_t, MaskPattern::ALL>();
        // MaskReg preg_val = CreateMask<uint32_t, MaskPattern::Q>();
        AscendC::Reg::MaskReg preg_val = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::H>();
        AscendC::Reg::MaskReg preg_vq = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::Q>();
        AscendC::Reg::MaskReg preg_vb = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::VL32>();
        AscendC::Reg::MaskReg preg_vq2;
        pxor(preg_vq2, preg_vq, preg_val, preg_val);

        AscendC::Reg::RegTensor<float> vreg1, vreg2, vreg3, vreg4, vreg5, vreg6, vreg7, vreg8, vreg9, vreg10, vreg11,
            vreg12, vreg13, vreg14, vreg15, vreg16;
        AscendC::Reg::RegTensor<float> vreg_s1, vreg_s2, vreg_s3, vreg_s4;
        AscendC::Reg::RegTensor<float> vreg_zero;

        vdup((AscendC::Reg::RegTensor<uint8_t> &)vreg_zero, (uint8_t)0, preg_val, MODE_ZEROING);

        // line 1
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg1, id_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg2, id_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg3, id_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg4, id_ub4, fp32_lanes);
        AscendC::Reg::Select(vreg1, vreg_zero, vreg1, preg_vq);
        AscendC::Reg::Select(vreg2, vreg_zero, vreg2, preg_vq);
        AscendC::Reg::Select(vreg3, vreg_zero, vreg3, preg_vq);
        AscendC::Reg::Select(vreg4, vreg_zero, vreg4, preg_vq);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg5, id_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg6, id_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg7, id_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg8, id_ub4, fp32_lanes);
        AscendC::Reg::Select(vreg5, vreg_zero, vreg5, preg_vq);
        AscendC::Reg::Select(vreg6, vreg_zero, vreg6, preg_vq);
        AscendC::Reg::Select(vreg7, vreg_zero, vreg7, preg_vq);
        AscendC::Reg::Select(vreg8, vreg_zero, vreg8, preg_vq);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg9, id_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg10, id_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg11, id_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg12, id_ub4, fp32_lanes);
        AscendC::Reg::Select(vreg9, vreg_zero, vreg9, preg_vq);
        AscendC::Reg::Select(vreg10, vreg_zero, vreg10, preg_vq);
        AscendC::Reg::Select(vreg11, vreg_zero, vreg11, preg_vq);
        AscendC::Reg::Select(vreg12, vreg_zero, vreg12, preg_vq);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg13, id_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg14, id_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg15, id_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE, AscendC::Reg::LoadDist::DIST_NORM>(
            vreg16, id_ub4, fp32_lanes);

        AscendC::Reg::Select(vreg13, vreg_zero, vreg13, preg_vq);
        AscendC::Reg::Select(vreg14, vreg_zero, vreg14, preg_vq);
        AscendC::Reg::Select(vreg15, vreg_zero, vreg15, preg_vq);
        AscendC::Reg::Select(vreg16, vreg_zero, vreg16, preg_vq);

        for (uint16_t i = 0; i < (uint16_t)fractal_len; i++) {
            AscendC::Reg::RegTensor<float> vreg0;
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg0, (__ubuf__ float *&)m1_ub, fractal_len);
            AscendC::Reg::Select(vreg0, vreg0, vreg_zero, preg_vq);

            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l1_ub1, fp32_lanes);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l1_ub2, fp32_lanes);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l1_ub3, fp32_lanes);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l1_ub4, fp32_lanes);

            AscendC::Reg::Mul(vreg_s1, vreg0, vreg_s1, preg_val);
            AscendC::Reg::Mul(vreg_s2, vreg0, vreg_s2, preg_val);
            AscendC::Reg::Mul(vreg_s3, vreg0, vreg_s3, preg_val);
            AscendC::Reg::Mul(vreg_s4, vreg0, vreg_s4, preg_val);

            AscendC::Reg::Sub(vreg1, vreg1, vreg_s1, preg_val);
            AscendC::Reg::Sub(vreg2, vreg2, vreg_s2, preg_val);
            AscendC::Reg::Sub(vreg3, vreg3, vreg_s3, preg_val);
            AscendC::Reg::Sub(vreg4, vreg4, vreg_s4, preg_val);

            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l1_ub1, fp32_lanes);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l1_ub2, fp32_lanes);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l1_ub3, fp32_lanes);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l1_ub4, fp32_lanes);

            AscendC::Reg::Mul(vreg_s1, vreg0, vreg_s1, preg_val);
            AscendC::Reg::Mul(vreg_s2, vreg0, vreg_s2, preg_val);
            AscendC::Reg::Mul(vreg_s3, vreg0, vreg_s3, preg_val);
            AscendC::Reg::Mul(vreg_s4, vreg0, vreg_s4, preg_val);

            AscendC::Reg::Sub(vreg5, vreg5, vreg_s1, preg_val);
            AscendC::Reg::Sub(vreg6, vreg6, vreg_s2, preg_val);
            AscendC::Reg::Sub(vreg7, vreg7, vreg_s3, preg_val);
            AscendC::Reg::Sub(vreg8, vreg8, vreg_s4, preg_val);

            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l1_ub1, fp32_lanes);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l1_ub2, fp32_lanes);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l1_ub3, fp32_lanes);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l1_ub4, fp32_lanes);

            AscendC::Reg::Mul(vreg_s1, vreg0, vreg_s1, preg_val);
            AscendC::Reg::Mul(vreg_s2, vreg0, vreg_s2, preg_val);
            AscendC::Reg::Mul(vreg_s3, vreg0, vreg_s3, preg_val);
            AscendC::Reg::Mul(vreg_s4, vreg0, vreg_s4, preg_val);

            AscendC::Reg::Sub(vreg9, vreg9, vreg_s1, preg_val);
            AscendC::Reg::Sub(vreg10, vreg10, vreg_s2, preg_val);
            AscendC::Reg::Sub(vreg11, vreg11, vreg_s3, preg_val);
            AscendC::Reg::Sub(vreg12, vreg12, vreg_s4, preg_val);

            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l1_ub1, (-12) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l1_ub2, (-12) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l1_ub3, (-12) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l1_ub4, (-12) * 16 + 1);

            AscendC::Reg::Mul(vreg_s1, vreg0, vreg_s1, preg_val);
            AscendC::Reg::Mul(vreg_s2, vreg0, vreg_s2, preg_val);
            AscendC::Reg::Mul(vreg_s3, vreg0, vreg_s3, preg_val);
            AscendC::Reg::Mul(vreg_s4, vreg0, vreg_s4, preg_val);

            AscendC::Reg::Sub(vreg13, vreg13, vreg_s1, preg_val);
            AscendC::Reg::Sub(vreg14, vreg14, vreg_s2, preg_val);
            AscendC::Reg::Sub(vreg15, vreg15, vreg_s3, preg_val);
            AscendC::Reg::Sub(vreg16, vreg16, vreg_s4, preg_val);

            AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg0, vreg0, preg_vq);
            vsts((AscendC::Reg::RegTensor<uint32_t> &)vreg_zero, m_ub0, fractal_elems, NORM_B32, preg_vb);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(
                m_ub0, (AscendC::Reg::RegTensor<uint32_t> &)vreg0, block_words32, preg_vq);
        }

        // // line 2
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg1, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg1, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg1, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg1, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg2, vreg2, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg3, vreg3, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg4, vreg4, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg5, vreg5, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg1, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg1, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg1, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg1, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg6, vreg6, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg7, vreg7, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg8, vreg8, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg9, vreg9, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg1, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg1, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg1, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg1, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg10, vreg10, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg11, vreg11, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-12 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-12 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-12 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg1, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg1, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg1, vreg_s3, preg_val);

        AscendC::Reg::Sub(vreg14, vreg14, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s3, preg_val);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg1, vreg1, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg1, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg1, block_words32, preg_vq2);

        // // line 3

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg2, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg2, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg2, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg2, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg3, vreg3, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg4, vreg4, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg5, vreg5, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg6, vreg6, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg2, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg2, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg2, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg2, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg7, vreg7, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg8, vreg8, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg9, vreg9, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg10, vreg10, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg2, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg2, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg2, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg2, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg11, vreg11, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-12 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-12 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg2, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg2, vreg_s2, preg_val);

        AscendC::Reg::Sub(vreg15, vreg15, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s2, preg_val);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg2, vreg2, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg2, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg2, block_words32, preg_vq2);

        // // line 4

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg3, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg3, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg3, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg3, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg4, vreg4, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg5, vreg5, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg6, vreg6, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg7, vreg7, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg3, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg3, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg3, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg3, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg8, vreg8, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg9, vreg9, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg10, vreg10, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg11, vreg11, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg3, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg3, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg3, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg3, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg12, vreg12, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-12 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg3, vreg_s1, preg_val);

        AscendC::Reg::Sub(vreg16, vreg16, vreg_s1, preg_val);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg3, vreg3, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg3, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg3, block_words32, preg_vq2);

        // // line 5

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg4, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg4, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg4, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg4, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg5, vreg5, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg6, vreg6, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg7, vreg7, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg8, vreg8, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg4, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg4, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg4, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg4, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg9, vreg9, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg10, vreg10, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg11, vreg11, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg4, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg4, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg4, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg4, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg13, vreg13, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s4, preg_val);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg4, vreg4, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg4, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg4, block_words32, preg_vq2);

        // // line 6

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg5, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg5, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg5, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg5, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg6, vreg6, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg7, vreg7, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg8, vreg8, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg9, vreg9, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg5, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg5, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg5, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg5, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg10, vreg10, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg11, vreg11, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg5, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg5, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg5, vreg_s3, preg_val);

        AscendC::Reg::Sub(vreg14, vreg14, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s3, preg_val);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg5, vreg5, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg5, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg5, block_words32, preg_vq2);

        // // line 7

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg6, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg6, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg6, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg6, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg7, vreg7, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg8, vreg8, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg9, vreg9, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg10, vreg10, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg6, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg6, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg6, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg6, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg11, vreg11, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg6, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg6, vreg_s2, preg_val);

        AscendC::Reg::Sub(vreg15, vreg15, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s2, preg_val);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg6, vreg6, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg6, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg6, block_words32, preg_vq2);

        // // line 8

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg7, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg7, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg7, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg7, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg8, vreg8, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg9, vreg9, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg10, vreg10, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg11, vreg11, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg7, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg7, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg7, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg7, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg12, vreg12, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg7, vreg_s1, preg_val);

        AscendC::Reg::Sub(vreg16, vreg16, vreg_s1, preg_val);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg7, vreg7, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg7, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg7, block_words32, preg_vq2);

        // // line 9

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, fp32_lanes);

        AscendC::Reg::Mul(vreg_s1, vreg8, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg8, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg8, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg8, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg9, vreg9, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg10, vreg10, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg11, vreg11, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg8, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg8, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg8, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg8, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg13, vreg13, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s4, preg_val);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg8, vreg8, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg8, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg8, block_words32, preg_vq2);

        // // line 10

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg9, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg9, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg9, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg9, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg10, vreg10, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg11, vreg11, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg9, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg9, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg9, vreg_s3, preg_val);

        AscendC::Reg::Sub(vreg14, vreg14, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s3, preg_val);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg9, vreg9, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg9, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg9, block_words32, preg_vq2);

        // // line 11

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg10, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg10, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg10, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg10, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg11, vreg11, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg12, vreg12, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg10, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg10, vreg_s2, preg_val);

        AscendC::Reg::Sub(vreg15, vreg15, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s2, preg_val);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg10, vreg10, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg10, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg10, block_words32, preg_vq2);

        // // line 12

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, fp32_lanes);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg11, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg11, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg11, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg11, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg12, vreg12, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg13, vreg13, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s4, preg_val);

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg11, vreg_s1, preg_val);

        AscendC::Reg::Sub(vreg16, vreg16, vreg_s1, preg_val);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg11, vreg11, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg11, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg11, block_words32, preg_vq2);

        // // line 13

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg12, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg12, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg12, vreg_s3, preg_val);
        AscendC::Reg::Mul(vreg_s4, vreg12, vreg_s4, preg_val);

        AscendC::Reg::Sub(vreg13, vreg13, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg14, vreg14, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s3, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s4, preg_val);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg12, vreg12, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg12, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg12, block_words32, preg_vq2);

        // // line 14

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg13, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg13, vreg_s2, preg_val);
        AscendC::Reg::Mul(vreg_s3, vreg13, vreg_s3, preg_val);

        AscendC::Reg::Sub(vreg14, vreg14, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg15, vreg15, vreg_s2, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s3, preg_val);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg13, vreg13, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg13, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg13, block_words32, preg_vq2);

        // // line 15

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0 + 1) * fractal_len + 1);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg14, vreg_s1, preg_val);
        AscendC::Reg::Mul(vreg_s2, vreg14, vreg_s2, preg_val);

        AscendC::Reg::Sub(vreg15, vreg15, vreg_s1, preg_val);
        AscendC::Reg::Sub(vreg16, vreg16, vreg_s2, preg_val);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg14, vreg14, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg14, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg14, block_words32, preg_vq2);

        // // line 16

        AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0 + 1) * fractal_len + 1);

        AscendC::Reg::Mul(vreg_s1, vreg15, vreg_s1, preg_val);

        AscendC::Reg::Sub(vreg16, vreg16, vreg_s1, preg_val);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg15, vreg15, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg15, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg15, block_words32, preg_vq2);

        AscendC::Reg::Cast<T, float, castTraitRintZero>((AscendC::Reg::RegTensor<T> &)vreg16, vreg16, preg_val);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub1, (AscendC::Reg::RegTensor<uint32_t> &)vreg16, block_words32, preg_vq);
        AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B32>(
            m_ub2, (AscendC::Reg::RegTensor<uint32_t> &)vreg16, block_words32, preg_vq2);
    }
}

template <typename T, bool IsVarlen, bool HasTail>
template <uint16_t unroll_id, uint16_t iter_id, bool varlen, bool tail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_v_corr(__ubuf__ void *v_corr_ub, __ubuf__ void *kplus_score_ub,
                                                                __ubuf__ void *beta_ub)
{
    uint16_t vid = unroll_id * 2 + iter_id;

    // 尾块:本半 chunk 的头内行基 = chunk_size*v_cnt + chunk_half_rows*subid
    const int64_t row_base = chunk_size * (int64_t)v_cnt + chunk_half_rows * (int64_t)subid;
    uint32_t valid_rows = chunk_half_rows;
    if (tail && has_tail_) {
        const int64_t rows_left = (int64_t)seq_len - row_base;
        valid_rows = rows_left <= 0 ? 0 : (rows_left >= chunk_half_rows ? chunk_half_rows : (uint32_t)rows_left);
    }
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(vid + 2);

    if constexpr (varlen) {
        if (valid_rows > 0) {
            AscendC::LocalTensor<T> v_t(AscendC::TPosition::VECCALC, KdaAddrV(v_ub[vid]), chunk_half_rows * value_dim);
            AscendC::DataCopyParams sp;
            sp.blockCount = (uint16_t)valid_rows;
            sp.blockLen = value_dim * sizeof(T) / block_bytes;
            sp.dstStride = 0;
            sp.srcStride = is_varlen == 2 ? 0 : (uint32_t)(hv_real - 1) * value_dim * sizeof(T) / block_bytes;
            AscendC::DataCopy(v_t, v_gm[row_base * (is_varlen == 2 ? value_dim : hv_real * value_dim)], sp);
        }
    } else if (valid_rows == chunk_half_rows) {
        gm_ub_single<chunk_half_rows, value_dim, 2>(v_ub[vid], v_gm[row_base * value_dim]);
    } else if (valid_rows > 0) {
        AscendC::LocalTensor<T> v_t(AscendC::TPosition::VECCALC, KdaAddrV(v_ub[vid]), chunk_half_rows * value_dim);
        AscendC::DataCopy(v_t, v_gm[row_base * value_dim], valid_rows * value_dim);
    }
    v_cnt++;

    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(vid + 2);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(vid + 2);

    if (valid_rows < chunk_half_rows) {
        // raw 尾行清零:v_corr=(v-kplus_score)·beta_eff,陈旧/未初始化数据会经 0×NaN 污染
        AscendC::LocalTensor<T> v_t(AscendC::TPosition::VECCALC, KdaAddrV(v_ub[vid]), chunk_half_rows * value_dim);
        AscendC::Duplicate<T>(v_t[valid_rows * value_dim], (T)0, (chunk_half_rows - valid_rows) * value_dim);
    }

    __VEC_SCOPE__
    {
        MaskReg preg_all = CreateMask<uint8_t, MaskPattern::ALL>();
        for (uint16_t i = 0; i < (uint16_t)(chunk_half_rows / row_pair); i++) {
            RegTensor<T> vreg_v1, vreg_v2, vreg_kplus_score1, vreg_kplus_score2, vreg_v_corr1, vreg_v_corr2;
            // v_corr=(v−kds)·beta:beta_eff 保持 FP32,sub/mul 全程 FP32,仅写回时转 BF16。
            RegTensor<float> vreg_v1l, vreg_v1h, vreg_v2l, vreg_v2h;
            RegTensor<float> vreg_s1l, vreg_s1h, vreg_s2l, vreg_s2h;
            RegTensor<float> vreg_beta1f, vreg_beta2f;
            DataCopy(vreg_kplus_score1, (__ubuf__ T *)kplus_score_ub + i * (row_pair * value_dim));
            DataCopy(vreg_kplus_score2, (__ubuf__ T *)kplus_score_ub + i * (row_pair * value_dim) + value_dim);
            DataCopy(vreg_v1, (__ubuf__ T *)v_ub[vid] + i * (row_pair * value_dim));
            DataCopy(vreg_v2, (__ubuf__ T *)v_ub[vid] + i * (row_pair * value_dim) + value_dim);
            DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_beta1f, (__ubuf__ float *)beta_ub + i * row_pair +
                                                                     iter_id * chunk_size + subid * chunk_half_rows);
            DataCopy<float, LoadDist::DIST_BRC_B32>(vreg_beta2f, (__ubuf__ float *)beta_ub + i * row_pair + 1 +
                                                                     iter_id * chunk_size + subid * chunk_half_rows);
            Cast<float, T, bf2fZero>(vreg_v1l, vreg_v1, preg_all);
            Cast<float, T, bf2fOne>(vreg_v1h, vreg_v1, preg_all);
            Cast<float, T, bf2fZero>(vreg_s1l, vreg_kplus_score1, preg_all);
            Cast<float, T, bf2fOne>(vreg_s1h, vreg_kplus_score1, preg_all);
            Sub(vreg_v1l, vreg_v1l, vreg_s1l, preg_all);
            Sub(vreg_v1h, vreg_v1h, vreg_s1h, preg_all);
            Mul(vreg_v1l, vreg_v1l, vreg_beta1f, preg_all);
            Mul(vreg_v1h, vreg_v1h, vreg_beta1f, preg_all);
            Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_v1l, vreg_v1l, preg_all);
            Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_v1h, vreg_v1h, preg_all);
            Or((RegTensor<uint16_t> &)vreg_v_corr1, (RegTensor<uint16_t> &)vreg_v1l, (RegTensor<uint16_t> &)vreg_v1h,
               preg_all);
            Cast<float, T, bf2fZero>(vreg_v2l, vreg_v2, preg_all);
            Cast<float, T, bf2fOne>(vreg_v2h, vreg_v2, preg_all);
            Cast<float, T, bf2fZero>(vreg_s2l, vreg_kplus_score2, preg_all);
            Cast<float, T, bf2fOne>(vreg_s2h, vreg_kplus_score2, preg_all);
            Sub(vreg_v2l, vreg_v2l, vreg_s2l, preg_all);
            Sub(vreg_v2h, vreg_v2h, vreg_s2h, preg_all);
            Mul(vreg_v2l, vreg_v2l, vreg_beta2f, preg_all);
            Mul(vreg_v2h, vreg_v2h, vreg_beta2f, preg_all);
            Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_v2l, vreg_v2l, preg_all);
            Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_v2h, vreg_v2h, preg_all);
            Or((RegTensor<uint16_t> &)vreg_v_corr2, (RegTensor<uint16_t> &)vreg_v2l, (RegTensor<uint16_t> &)vreg_v2h,
               preg_all);
            DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                (__ubuf__ T *)v_corr_ub + i * (row_pair * block_elems_16b), (RegTensor<T> &)vreg_v_corr1, 17, preg_all);
            DataCopy<T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>((__ubuf__ T *)v_corr_ub +
                                                                     i * (row_pair * block_elems_16b) + block_elems_16b,
                                                                 (RegTensor<T> &)vreg_v_corr2, 17, preg_all);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(vid + 2);
}

template <typename T, bool IsVarlen, bool HasTail>
template <uint16_t part_id, uint64_t iter_id>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_iter_half(__ubuf__ void *s_ub, __ubuf__ void *score_delta_a_ub,
                                                                   __ubuf__ void *score_delta_b_ub,
                                                                   __ubuf__ void *gamma_ub)
{
    __VEC_SCOPE__
    {
        MaskReg preg_all = CreateMask<uint8_t, MaskPattern::ALL>();
        for (uint16_t i = 0; i < (uint16_t)((value_dim / 2) / value_tile); i++) {
            for (uint16_t j = 0; j < (uint16_t)((value_dim / 2) / fractal_len); j++) {
                RegTensor<float> vreg_g1, vreg_g2;
                RegTensor<T> vreg_s1, vreg_s2;
                RegTensor<float> vreg_s11, vreg_s12, vreg_s21, vreg_s22;
                RegTensor<float> vreg_s_delta11, vreg_s_delta12, vreg_s_delta21, vreg_s_delta22;
                DataCopy(vreg_s1, (__ubuf__ T *)s_ub + part_id * (state_k_half * (value_dim / 2)) +
                                      i * (state_k_half * fractal_len) + j * fractal_elems);
                DataCopy(vreg_s2, (__ubuf__ T *)s_ub + part_id * (state_k_half * (value_dim / 2)) +
                                      i * (state_k_half * fractal_len) + j * fractal_elems + 8 * fractal_len);
                Cast<float, T, bf2fZero>(vreg_s11, vreg_s1, preg_all);
                Cast<float, T, bf2fOne>(vreg_s12, vreg_s1, preg_all);
                Cast<float, T, bf2fZero>(vreg_s21, vreg_s2, preg_all);
                Cast<float, T, bf2fOne>(vreg_s22, vreg_s2, preg_all);

                DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g1, (__ubuf__ float *)gamma_ub + j * fractal_len +
                                                                     subid * half_channels + iter_id * key_dim);
                DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g2, (__ubuf__ float *)gamma_ub + j * fractal_len +
                                                                     fractal_len / 2 + subid * half_channels +
                                                                     iter_id * key_dim);

                Mul(vreg_s11, vreg_s11, vreg_g1, preg_all);
                Mul(vreg_s12, vreg_s12, vreg_g1, preg_all);
                Mul(vreg_s21, vreg_s21, vreg_g2, preg_all);
                Mul(vreg_s22, vreg_s22, vreg_g2, preg_all);

                DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta11, vreg_s_delta12,
                                                           (__ubuf__ float *)score_delta_a_ub +
                                                               i * (state_k_half * fractal_len) + j * fractal_elems);
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta21, vreg_s_delta22,
                                                           (__ubuf__ float *)score_delta_a_ub +
                                                               i * (state_k_half * fractal_len) + j * fractal_elems +
                                                               8 * fractal_len);

                Add(vreg_s11, vreg_s11, vreg_s_delta11, preg_all);
                Add(vreg_s12, vreg_s12, vreg_s_delta12, preg_all);
                Add(vreg_s21, vreg_s21, vreg_s_delta21, preg_all);
                Add(vreg_s22, vreg_s22, vreg_s_delta22, preg_all);

                Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_s11, vreg_s11, preg_all);
                Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_s12, vreg_s12, preg_all);
                Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_s21, vreg_s21, preg_all);
                Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_s22, vreg_s22, preg_all);

                Or((RegTensor<uint16_t> &)vreg_s1, (RegTensor<uint16_t> &)vreg_s11, (RegTensor<uint16_t> &)vreg_s12,
                   preg_all);
                Or((RegTensor<uint16_t> &)vreg_s2, (RegTensor<uint16_t> &)vreg_s21, (RegTensor<uint16_t> &)vreg_s22,
                   preg_all);

                DataCopy((__ubuf__ T *)s_ub + part_id * (state_k_half * (value_dim / 2)) +
                             i * (state_k_half * fractal_len) + j * fractal_elems,
                         vreg_s1, preg_all);
                DataCopy((__ubuf__ T *)s_ub + part_id * (state_k_half * (value_dim / 2)) +
                             i * (state_k_half * fractal_len) + j * fractal_elems + 8 * fractal_len,
                         vreg_s2, preg_all);
            }
        }
        for (uint16_t i = 0; i < (uint16_t)((value_dim / 2) / value_tile); i++) {
            for (uint16_t j = 0; j < (uint16_t)((value_dim / 2) / fractal_len); j++) {
                RegTensor<float> vreg_g1, vreg_g2;
                RegTensor<T> vreg_s1, vreg_s2;
                RegTensor<float> vreg_s11, vreg_s12, vreg_s21, vreg_s22;
                RegTensor<float> vreg_s_delta11, vreg_s_delta12, vreg_s_delta21, vreg_s_delta22;
                DataCopy(vreg_s1, (__ubuf__ T *)s_ub + part_id * (state_k_half * (value_dim / 2)) +
                                      state_k_half * value_tile + i * (state_k_half * fractal_len) + j * fractal_elems);
                DataCopy(vreg_s2, (__ubuf__ T *)s_ub + part_id * (state_k_half * (value_dim / 2)) +
                                      state_k_half * value_tile + i * (state_k_half * fractal_len) + j * fractal_elems +
                                      8 * fractal_len);
                Cast<float, T, bf2fZero>(vreg_s11, vreg_s1, preg_all);
                Cast<float, T, bf2fOne>(vreg_s12, vreg_s1, preg_all);
                Cast<float, T, bf2fZero>(vreg_s21, vreg_s2, preg_all);
                Cast<float, T, bf2fOne>(vreg_s22, vreg_s2, preg_all);

                DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g1, (__ubuf__ float *)gamma_ub + j * fractal_len +
                                                                     subid * half_channels + iter_id * key_dim);
                DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g2, (__ubuf__ float *)gamma_ub + j * fractal_len +
                                                                     fractal_len / 2 + subid * half_channels +
                                                                     iter_id * key_dim);

                Mul(vreg_s11, vreg_s11, vreg_g1, preg_all);
                Mul(vreg_s12, vreg_s12, vreg_g1, preg_all);
                Mul(vreg_s21, vreg_s21, vreg_g2, preg_all);
                Mul(vreg_s22, vreg_s22, vreg_g2, preg_all);

                DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta11, vreg_s_delta12,
                                                           (__ubuf__ float *)score_delta_b_ub +
                                                               i * (state_k_half * fractal_len) + j * fractal_elems);
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta21, vreg_s_delta22,
                                                           (__ubuf__ float *)score_delta_b_ub +
                                                               i * (state_k_half * fractal_len) + j * fractal_elems +
                                                               8 * fractal_len);

                Add(vreg_s11, vreg_s11, vreg_s_delta11, preg_all);
                Add(vreg_s12, vreg_s12, vreg_s_delta12, preg_all);
                Add(vreg_s21, vreg_s21, vreg_s_delta21, preg_all);
                Add(vreg_s22, vreg_s22, vreg_s_delta22, preg_all);

                Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_s11, vreg_s11, preg_all);
                Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_s12, vreg_s12, preg_all);
                Cast<T, float, f2bfZero>((RegTensor<T> &)vreg_s21, vreg_s21, preg_all);
                Cast<T, float, f2bfOne>((RegTensor<T> &)vreg_s22, vreg_s22, preg_all);

                Or((RegTensor<uint16_t> &)vreg_s1, (RegTensor<uint16_t> &)vreg_s11, (RegTensor<uint16_t> &)vreg_s12,
                   preg_all);
                Or((RegTensor<uint16_t> &)vreg_s2, (RegTensor<uint16_t> &)vreg_s21, (RegTensor<uint16_t> &)vreg_s22,
                   preg_all);

                DataCopy((__ubuf__ T *)s_ub + part_id * (state_k_half * (value_dim / 2)) + state_k_half * value_tile +
                             i * (state_k_half * fractal_len) + j * fractal_elems,
                         vreg_s1, preg_all);
                DataCopy((__ubuf__ T *)s_ub + part_id * (state_k_half * (value_dim / 2)) + state_k_half * value_tile +
                             i * (state_k_half * fractal_len) + j * fractal_elems + 8 * fractal_len,
                         vreg_s2, preg_all);
            }
        }
    }
}

template <typename T, bool IsVarlen, bool HasTail>
template <int U> // 0=主流水槽位,1=auto_unroll 流水第二槽位
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_prepare_g1(int loop_id, uint32_t gate_sc1_ub,
                                                                    uint32_t gate_pre_a_ub, uint32_t beta_a_ub,
                                                                    uint32_t qhat1_ub, uint32_t khat1_ub)
{
    AscendC::LocalTensor<uint8_t> gate_sc1_ub_addr = Ub(addrUB[gate_sc1_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gate_pre_a_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> beta_ub_addr = Ub(addrUB[beta_a_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> qq2_ub_addr = Ub(addrUB[qhat1_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> kk2_ub_addr = Ub(addrUB[khat1_ub] * ub_addr_unit);

    if (gate_flags & 1) {
        this->template vec_prepare_g3<U, true, true, IsVarlen, HasTail>(
            (__ubuf__ void *)gate_sc1_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr(),
            (__ubuf__ void *)beta_ub_addr.GetPhyAddr(), (__ubuf__ void *)qq2_ub_addr.GetPhyAddr(),
            (__ubuf__ void *)kk2_ub_addr.GetPhyAddr());
    } else {
        this->template vec_prepare_g3<U, false, false, IsVarlen, HasTail>(
            (__ubuf__ void *)gate_sc1_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr(),
            (__ubuf__ void *)beta_ub_addr.GetPhyAddr(), (__ubuf__ void *)qq2_ub_addr.GetPhyAddr(),
            (__ubuf__ void *)kk2_ub_addr.GetPhyAddr());
    }
}

template <typename T, bool IsVarlen, bool HasTail>
template <int U> // 0=主流水槽位,1=auto_unroll 流水第二槽位
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_prepare_qplus_kplus_kminus_kres(
    int loop_id, uint32_t qplus_ub, uint32_t kplus_ub, uint32_t kplusb_ub, uint32_t qplusb_ub, uint32_t kminus_ub,
    uint32_t kres_ub, uint32_t gate_pre_ub, uint32_t qhat_ub, uint32_t khat_ub, uint32_t gate_sc_ub,
    uint32_t gate_pre_b_ub)
{
    AscendC::LocalTensor<uint8_t> qplus_ub_addr = Ub(addrUB[qplus_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> qplusb_ub_addr = Ub(addrUB[qplusb_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> kplus_ub_addr = Ub(addrUB[kplus_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> kplusb_ub_addr = Ub(addrUB[kplusb_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> kminus_ub_addr = Ub(addrUB[kminus_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> kres_ub_addr = Ub(addrUB[kres_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> gate_sc_ub_addr = Ub(addrUB[gate_sc_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gate_pre_ub] * ub_addr_unit);

    this->template vec_prepare_qplus_kplus_kminus_kres<U>(
        (__ubuf__ void *)qplus_ub_addr.GetPhyAddr(), (__ubuf__ void *)qplusb_ub_addr.GetPhyAddr(),
        (__ubuf__ void *)kplus_ub_addr.GetPhyAddr(), (__ubuf__ void *)kplusb_ub_addr.GetPhyAddr(),
        (__ubuf__ void *)kminus_ub_addr.GetPhyAddr(), (__ubuf__ void *)kres_ub_addr.GetPhyAddr(),
        (__ubuf__ void *)gate_sc_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr());
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_tril(int loop_id, uint32_t masked_qk_ub, uint32_t l_ub,
                                                              uint32_t kplus_kminus_ub, uint32_t qplus_kminus_ub,
                                                              uint32_t beta_b_ub)
{
    AscendC::LocalTensor<uint8_t> masked_qk_ub_addr = Ub(addrUB[masked_qk_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> l_ub_addr = Ub(addrUB[l_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> kplus_kminus_ub_addr = Ub(addrUB[kplus_kminus_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> qplus_kminus_ub_addr = Ub(addrUB[qplus_kminus_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> beta_ub_addr = Ub(addrUB[beta_b_ub] * ub_addr_unit);

    vec_tril((__ubuf__ void *)masked_qk_ub_addr.GetPhyAddr(), (__ubuf__ void *)l_ub_addr.GetPhyAddr(),
             (__ubuf__ void *)kplus_kminus_ub_addr.GetPhyAddr(), (__ubuf__ void *)qplus_kminus_ub_addr.GetPhyAddr(),
             (__ubuf__ void *)beta_ub_addr.GetPhyAddr());
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_tril_inv(int loop_id, uint32_t m_ub, uint32_t l_ub,
                                                                  uint32_t m1_ub)
{
    AscendC::LocalTensor<uint8_t> m_ub_addr = Ub(addrUB[m_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> l_ub_addr = Ub(addrUB[l_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> m1_ub_addr = Ub(addrUB[m1_ub] * ub_addr_unit);

    vec_tril_inv1((__ubuf__ void *)m1_ub_addr.GetPhyAddr(), (__ubuf__ void *)l_ub_addr.GetPhyAddr());

    // vec_tril_cast((__ubuf__ void *)m_ub_addr.GetPhyAddr(), (__ubuf__ void *)l_ub_addr.GetPhyAddr());

    vec_tril_inv2((__ubuf__ void *)m_ub_addr.GetPhyAddr(), (__ubuf__ void *)m1_ub_addr.GetPhyAddr(),
                  (__ubuf__ void *)l_ub_addr.GetPhyAddr());
}

template <typename T, bool IsVarlen, bool HasTail>
template <int U> // 流水槽位组
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_v_corr1(int loop_id, uint32_t v_corr1_ub,
                                                                 uint32_t kplus_score1_ub, uint32_t beta_b_ub)
{
    AscendC::LocalTensor<uint8_t> beta_ub_addr = Ub(addrUB[beta_b_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> kplus_score_ub_addr = Ub(addrUB[kplus_score1_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> v_corr_ub_addr = Ub(addrUB[v_corr1_ub] * ub_addr_unit);

    this->template vec_v_corr<U, 0, IsVarlen, HasTail>((__ubuf__ void *)v_corr_ub_addr.GetPhyAddr(),
                                                       (__ubuf__ void *)kplus_score_ub_addr.GetPhyAddr(),
                                                       (__ubuf__ void *)beta_ub_addr.GetPhyAddr());
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_iter_partial1(int loop_id, uint32_t s2_partial_ub,
                                                                       uint32_t ss1_ub, uint32_t score_delta_a_ub1,
                                                                       uint32_t score_delta_a_ub2, uint32_t gamma_ub)
{
    AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gamma_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> s_ub_addr = Ub(addrUB[ss1_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> score_delta_a_ub_addr = Ub(addrUB[score_delta_a_ub1] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> score_delta_b_ub_addr = Ub(addrUB[score_delta_a_ub2] * ub_addr_unit);

    this->template vec_iter_half<0, 0>(
        (__ubuf__ void *)s_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_a_ub_addr.GetPhyAddr(),
        (__ubuf__ void *)score_delta_b_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr());
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_iter_final1(int loop_id, uint32_t s2_ub,
                                                                     uint32_t s2_partial_ub, uint32_t score_delta_a_ub3,
                                                                     uint32_t score_delta_a_ub4, uint32_t gamma_ub)
{
    AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gamma_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> s_ub_addr = Ub(addrUB[s2_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> score_delta_a_ub_addr = Ub(addrUB[score_delta_a_ub3] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> score_delta_b_ub_addr = Ub(addrUB[score_delta_a_ub4] * ub_addr_unit);

    this->template vec_iter_half<1, 0>(
        (__ubuf__ void *)s_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_a_ub_addr.GetPhyAddr(),
        (__ubuf__ void *)score_delta_b_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr());
}

template <typename T, bool IsVarlen, bool HasTail>
template <int U> // 流水槽位组
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_v_corr2(int loop_id, uint32_t v_corr2_ub,
                                                                 uint32_t kplus_score2_ub, uint32_t beta_b_ub)
{
    AscendC::LocalTensor<uint8_t> beta_ub_addr = Ub(addrUB[beta_b_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> kplus_score_ub_addr = Ub(addrUB[kplus_score2_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> v_corr_ub_addr = Ub(addrUB[v_corr2_ub] * ub_addr_unit);

    this->template vec_v_corr<U, 1, IsVarlen, HasTail>((__ubuf__ void *)v_corr_ub_addr.GetPhyAddr(),
                                                       (__ubuf__ void *)kplus_score_ub_addr.GetPhyAddr(),
                                                       (__ubuf__ void *)beta_ub_addr.GetPhyAddr());
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_iter_partial2(int loop_id, uint32_t s1_partial_ub,
                                                                       uint32_t ss2_ub, uint32_t score_delta_b_ub1,
                                                                       uint32_t score_delta_b_ub2, uint32_t gamma_ub)
{
    AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gamma_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> s_ub_addr = Ub(addrUB[ss2_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> score_delta_a_ub_addr = Ub(addrUB[score_delta_b_ub1] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> score_delta_b_ub_addr = Ub(addrUB[score_delta_b_ub2] * ub_addr_unit);

    this->template vec_iter_half<0, 1>(
        (__ubuf__ void *)s_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_a_ub_addr.GetPhyAddr(),
        (__ubuf__ void *)score_delta_b_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr());
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::vec_iter_final2(int loop_id, uint32_t s1_ub_auto_unroll_id_1,
                                                                     uint32_t s1_partial_ub, uint32_t score_delta_b_ub3,
                                                                     uint32_t score_delta_b_ub4, uint32_t gamma_ub)
{
    AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gamma_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> s_ub_addr = Ub(addrUB[s1_partial_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> score_delta_a_ub_addr = Ub(addrUB[score_delta_b_ub3] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> score_delta_b_ub_addr = Ub(addrUB[score_delta_b_ub4] * ub_addr_unit);

    this->template vec_iter_half<1, 1>(
        (__ubuf__ void *)s_ub_addr.GetPhyAddr(), (__ubuf__ void *)score_delta_a_ub_addr.GetPhyAddr(),
        (__ubuf__ void *)score_delta_b_ub_addr.GetPhyAddr(), (__ubuf__ void *)gamma_ub_addr.GetPhyAddr());
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::ub_to_l1_qplus_kplus(int loop_id, uint32_t qplus, uint32_t kplus,
                                                                          uint32_t kplusb, uint32_t qplusb,
                                                                          uint32_t qplus_ub, uint32_t kplus_ub,
                                                                          uint32_t kplusb_ub, uint32_t qplusb_ub)
{
    AscendC::LocalTensor<uint8_t> qplus_ub_addr = Ub(addrUB[qplus_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> qplusb_ub_addr = Ub(addrUB[qplusb_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> kplus_ub_addr = Ub(addrUB[kplus_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> kplusb_ub_addr = Ub(addrUB[kplusb_ub] * ub_addr_unit);

    AscendC::LocalTensor<uint8_t> qd_addr =
        L1b(addrL1[qplus] * l1_addr_unit + chunk_size * key_dim * sizeof(T) * subid);
    AscendC::LocalTensor<uint8_t> qd2_addr =
        L1b(addrL1[qplusb] * l1_addr_unit + chunk_half_rows * key_dim * sizeof(T) * subid);
    AscendC::LocalTensor<uint8_t> kd_addr =
        L1b(addrL1[kplus] * l1_addr_unit + chunk_size * key_dim * sizeof(T) * subid);
    AscendC::LocalTensor<uint8_t> kd2_addr =
        L1b(addrL1[kplusb] * l1_addr_unit + chunk_half_rows * key_dim * sizeof(T) * subid);

    this->template ub_l1_src_strided_nz<chunk_size, key_dim, sizeof(T)>(qplus_ub_addr, qd_addr);
    this->template ub_l1_src_strided_nz<chunk_half_rows, key_dim, sizeof(T)>(qplusb_ub_addr, qd2_addr);
    this->template ub_l1_src_strided_nz<chunk_size, key_dim, sizeof(T)>(kplus_ub_addr, kd_addr);
    this->template ub_l1_src_strided_nz<chunk_half_rows, key_dim, sizeof(T)>(kplusb_ub_addr, kd2_addr);
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::ub_to_l1_kminus_kres(int loop_id, uint32_t kminus, uint32_t kres,
                                                                          uint32_t gamma, uint32_t beta,
                                                                          uint32_t kminus_ub, uint32_t kres_ub,
                                                                          uint32_t gate_pre_ub, uint32_t beta_ub)
{
    AscendC::LocalTensor<uint8_t> kminus_ub_addr = Ub(addrUB[kminus_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> kres_ub_addr = Ub(addrUB[kres_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> gamma_ub_addr = Ub(addrUB[gate_pre_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> beta_ub_addr = Ub(addrUB[beta_ub] * ub_addr_unit);

    AscendC::LocalTensor<uint8_t> ki_addr =
        L1b(addrL1[kminus] * l1_addr_unit + chunk_size * key_dim * sizeof(T) * subid);
    AscendC::LocalTensor<uint8_t> kr_addr = L1b(addrL1[kres] * l1_addr_unit + chunk_size * key_dim * sizeof(T) * subid);
    AscendC::LocalTensor<uint8_t> gamma_addr = L1b(addrL1[gamma] * l1_addr_unit + key_dim * sizeof(float) * subid);
    AscendC::LocalTensor<uint8_t> beta_addr = L1b(addrL1[beta] * l1_addr_unit + chunk_size * sizeof(float) * subid);

    this->template ub_l1_src_strided_nz<chunk_size, key_dim, sizeof(T)>(kminus_ub_addr, ki_addr);
    this->template ub_l1_src_strided_nz<chunk_size, key_dim, sizeof(T)>(kres_ub_addr, kr_addr);
    this->template ub_l1_single<1, key_dim, sizeof(float)>(gamma_ub_addr, gamma_addr);
    this->template ub_l1_single<1, chunk_size, sizeof(float)>(beta_ub_addr, beta_addr);
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::ub_to_l1_mm(int loop_id, uint32_t mm, uint32_t m_ub)
{
    AscendC::LocalTensor<uint8_t> m_ub_addr = Ub(addrUB[m_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> mm_addr =
        L1b(addrL1[mm] * l1_addr_unit + chunk_size * chunk_size * sizeof(T) * subid);

    this->template ub_l1_single<chunk_size, chunk_size, sizeof(T)>(m_ub_addr, mm_addr);
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::ub_to_l1_masked_qk(int loop_id, uint32_t masked_qk,
                                                                        uint32_t masked_qk_ub)
{
    AscendC::LocalTensor<uint8_t> masked_qk_ub_addr = Ub(addrUB[masked_qk_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> masked_qk_addr =
        L1b(addrL1[masked_qk] * l1_addr_unit + chunk_size * chunk_size * sizeof(T) * subid);

    this->template ub_l1_single<chunk_size, chunk_size, sizeof(T)>(masked_qk_ub_addr, masked_qk_addr);
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::ub_to_l1_s1(int loop_id, uint32_t s1, uint32_t ss1_ub,
                                                                 uint32_t s1_ub)
{
    AscendC::LocalTensor<uint8_t> s1_ub_addr = Ub(addrUB[s1_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> s1_addr =
        L1b(addrL1[s1] * l1_addr_unit + state_k_half * fractal_len * sizeof(T) * subid);

    this->template ub_l1_dst_strided_nz<state_k_half, value_dim, sizeof(T)>(s1_ub_addr, s1_addr);
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::ub_to_l1_v_corr1(int loop_id, uint32_t v_corr1,
                                                                      uint32_t v_corr1_ub)
{
    AscendC::LocalTensor<uint8_t> v_corr1_ub_addr = Ub(addrUB[v_corr1_ub] * ub_addr_unit);
    AscendC::LocalTensor<uint8_t> v_corr1_addr =
        L1b(addrL1[v_corr1] * l1_addr_unit + chunk_half_rows * fractal_len * sizeof(T) * subid);

    this->template ub_l1_src_strided_dst_strided_nz<chunk_half_rows, key_dim, sizeof(T)>(v_corr1_ub_addr, v_corr1_addr);
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::ub_to_gm_out1(int loop_id, uint32_t out1_ub)
{
    AscendC::LocalTensor<uint8_t> out_ub_addr = Ub(addrUB[out1_ub] * ub_addr_unit);

    // 尾块:本半 chunk 的头内行基 = chunk_size*out_cnt + chunk_half_rows*subid;只写有效行,valid_rows<=0 整块跳过
    // (本函数无旗语,跳过不影响同步配平)
    const int64_t row_base = chunk_size * (int64_t)out_cnt + chunk_half_rows * (int64_t)subid;
    int64_t valid_rows = chunk_half_rows;
    if (HasTail && has_tail_) {
        valid_rows = (int64_t)seq_len - row_base;
    }
    if (IsVarlen || out_token_major) {
        // valid_rows 可能超过 16(尾块第二组):UB 槽只有 16 行,先钳到 chunk_half_rows
        const int64_t wr = valid_rows >= chunk_half_rows ? chunk_half_rows : valid_rows;
        if (wr > 0) {
            AscendC::LocalTensor<T> src(AscendC::TPosition::VECCALC, addrUB[out1_ub] * ub_addr_unit,
                                        chunk_half_rows * value_dim);
            AscendC::DataCopyParams dp;
            dp.blockCount = (uint16_t)wr;
            dp.blockLen = value_dim * sizeof(T) / block_bytes;
            dp.srcStride = 0;
            dp.dstStride = (uint32_t)(hv_real - 1) * value_dim * sizeof(T) / block_bytes;
            AscendC::DataCopy(o_gm[row_base * hv_real * value_dim], src, dp);
        }
    } else if (valid_rows >= chunk_half_rows) {
        this->template ub_gm_single<chunk_half_rows, value_dim, 2>(o_gm[row_base * value_dim],
                                                                   (__ubuf__ void *)out_ub_addr.GetPhyAddr());
    } else if (valid_rows > 0) {
        AscendC::LocalTensor<T> src(AscendC::TPosition::VECCALC, addrUB[out1_ub] * ub_addr_unit,
                                    chunk_half_rows * value_dim);
        AscendC::DataCopy(o_gm[row_base * value_dim], src, (uint32_t)valid_rows * value_dim);
    }
    out_cnt++;
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_prepare_g1_u0(int iter, int group_count)
{
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_corr1);
    AscendC::Mutex::Lock<PIPE_V>(qhat1_ub);
    AscendC::Mutex::Lock<PIPE_V>(gate_sc1_ub);
    AscendC::Mutex::Lock<PIPE_V>(gate_pre_a_ub);
    AscendC::Mutex::Lock<PIPE_V>(beta_a_ub);
    AscendC::Mutex::Lock<PIPE_V>(khat1_ub);
    AscendC::Mutex::Lock<PIPE_MTE3>(v_corr1_ub);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        vec_prepare_g1<0>(iter - 0, gate_sc1_ub, gate_pre_a_ub, beta_a_ub, qhat1_ub, khat1_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_v_corr1_u0(int iter, int group_count)
{
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        ub_to_l1_v_corr1(iter - 1, v_corr1, v_corr1_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_qplus_kplus_u1(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_V>(gate_pre_a_ub);
    AscendC::Mutex::Unlock<PIPE_MTE3>(v_corr1_ub);
    AscendC::Mutex::Unlock<PIPE_V>(gate_sc1_ub);
    AscendC::Mutex::Unlock<PIPE_V>(qhat1_ub);
    AscendC::Mutex::Unlock<PIPE_V>(khat1_ub);
    AscendC::Mutex::Unlock<PIPE_V>(beta_a_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_corr1);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd2_auto_unroll_id_1);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd2_auto_unroll_id_1);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qd_auto_unroll_id_1);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kd_auto_unroll_id_1);
    }
    AscendC::Mutex::Lock<PIPE_MTE3>(qplus_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_MTE3>(kplusb_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_MTE3>(qplusb_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_MTE3>(kplus_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        ub_to_l1_qplus_kplus(iter - 1, qd_auto_unroll_id_1, kd_auto_unroll_id_1, kd2_auto_unroll_id_1,
                             qd2_auto_unroll_id_1, qplus_ub_auto_unroll_id_1, kplus_ub_auto_unroll_id_1,
                             kplusb_ub_auto_unroll_id_1, qplusb_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_kminus_kres_u1(int iter, int group_count)
{
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd2_auto_unroll_id_1);
        syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(score_delta_a_ub2_auto_unroll_id_1);
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd2_auto_unroll_id_1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(kplusb_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qd_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(kplus_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(qplusb_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(qplus_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kd_auto_unroll_id_1);
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(masked_qk_auto_unroll_id_1);
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub1);
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub2);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(ki_auto_unroll_id_1);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(gamma_auto_unroll_id_1);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(beta_auto_unroll_id_1);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kr_auto_unroll_id_1);
    }
    AscendC::Mutex::Lock<PIPE_MTE3>(gate_pre_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(gate_sc1_ub);
    AscendC::Mutex::Lock<PIPE_V>(gate_pre_a_ub);
    AscendC::Mutex::Lock<PIPE_V>(qhat1_ub);
    AscendC::Mutex::Lock<PIPE_V>(khat1_ub);
    AscendC::Mutex::Lock<PIPE_MTE3>(beta_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(beta_a_ub);
    AscendC::Mutex::Lock<PIPE_MTE3>(kres_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_MTE3>(kminus_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        ub_to_l1_kminus_kres(iter - 1, ki_auto_unroll_id_1, kr_auto_unroll_id_1, gamma_auto_unroll_id_1,
                             beta_auto_unroll_id_1, kminus_ub_auto_unroll_id_1, kres_ub_auto_unroll_id_1,
                             gate_pre_ub_auto_unroll_id_1, beta_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_iter_partial1_u0(int iter, int group_count)
{
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(kplus_score2_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(khat_ub);
    AscendC::Mutex::Unlock<PIPE_MTE3>(gate_pre_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(score_delta_b_ub4);
    AscendC::Mutex::Unlock<PIPE_MTE3>(kres_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(beta_ub);
    AscendC::Mutex::Unlock<PIPE_MTE3>(beta_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(ki_auto_unroll_id_1);
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta_auto_unroll_id_1);
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma_auto_unroll_id_1);
    }
    AscendC::Mutex::Unlock<PIPE_V>(gate_sc_ub);
    AscendC::Mutex::Unlock<PIPE_V>(gate_pre_b_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kr_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(kminus_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub4);
    AscendC::Mutex::Unlock<PIPE_V>(qhat_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub2);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub1);
        syncCV.WaitIntraBlock<MTE1toV_UBReady>(gamma_ub);
    }
    AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub2);
    AscendC::Mutex::Lock<PIPE_V>(gamma_ub);
    AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub1);
    AscendC::Mutex::Lock<PIPE_V>(ss1_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        vec_iter_partial1(iter - 1, s2_partial_ub, ss1_ub, score_delta_a_ub1, score_delta_a_ub2, gamma_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_iter_final1_u0(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(kplus_kminus_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub2);
    AscendC::Mutex::Unlock<PIPE_V>(s2_partial_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(kplus_score2_ub);
    AscendC::Mutex::Unlock<PIPE_V>(gamma_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub3);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd2_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub4);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub3);
    }
    AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub4);
    AscendC::Mutex::Lock<PIPE_V>(gamma_ub);
    AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub);
    AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub3);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        vec_iter_final1(iter - 1, s2_ub, s2_partial_ub, score_delta_a_ub3, score_delta_a_ub4, gamma_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_s1_u0(int iter, int group_count)
{
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(out2_ub);
        syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub);
    }
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub3);
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub4);
    AscendC::Mutex::Unlock<PIPE_V>(s2_ub);
    AscendC::Mutex::Unlock<PIPE_V>(gamma_ub);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd2_auto_unroll_id_1);
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(ki_auto_unroll_id_1);
    }
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s2);
    AscendC::Mutex::Lock<PIPE_MTE3>(s2_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        ub_to_l1_s1(iter - 1, s2, ss2_ub, s2_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_tril_u1(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_MTE3>(ss2_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qplus);
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kplus);
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kplusb);
    }
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<FIXtoV_UBReady>(qplus_kminus_ub_auto_unroll_id_1);
        syncCV.SetIntraBlock<FIXtoV_UBReady>(kplus_kminus_ub_auto_unroll_id_1);
        syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub_auto_unroll_id_1);
        syncCV.SetIntraBlock<MTE1toV_UBReady>(beta_b_ub_auto_unroll_id_1);
    }
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma_auto_unroll_id_1);
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta_auto_unroll_id_1);
    }
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(kplus_kminus_ub_auto_unroll_id_1);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(qplus_kminus_ub_auto_unroll_id_1);
        syncCV.WaitIntraBlock<MTE1toV_UBReady>(beta_b_ub_auto_unroll_id_1);
    }
    AscendC::Mutex::Lock<PIPE_V>(l_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(beta_b_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(qplus_kminus_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(masked_qk_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(kplus_kminus_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        vec_tril(iter - 1, masked_qk_ub_auto_unroll_id_1, l_ub_auto_unroll_id_1, kplus_kminus_ub_auto_unroll_id_1,
                 qplus_kminus_ub_auto_unroll_id_1, beta_b_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_v_corr2_u0(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_V>(l_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(masked_qk_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(beta_b_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(qplus_kminus_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(kplus_kminus_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<FIXtoV_UBReady>(kplus_score2_ub);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(kplus_score2_ub);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(masked_qk_auto_unroll_id_1);
    }
    AscendC::Mutex::Lock<PIPE_V>(beta_b_ub);
    AscendC::Mutex::Lock<PIPE_V>(kplus_score2_ub);
    AscendC::Mutex::Lock<PIPE_V>(v_corr2_ub);
    AscendC::Mutex::Lock<PIPE_MTE3>(masked_qk_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        vec_v_corr2<0>(iter - 1, v_corr2_ub, kplus_score2_ub, beta_b_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_masked_qk_u1(int iter, int group_count)
{
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        ub_to_l1_masked_qk(iter - 1, masked_qk_auto_unroll_id_1, masked_qk_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_v_corr1_u0_x1(int iter, int group_count)
{
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta_b_ub);
    AscendC::Mutex::Unlock<PIPE_MTE3>(masked_qk_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(beta_b_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(score_delta_a_ub3_auto_unroll_id_1);
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_b_ub3);
    }
    AscendC::Mutex::Unlock<PIPE_V>(v_corr2_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(masked_qk_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(kplus_score2_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_corr2);
    AscendC::Mutex::Lock<PIPE_V>(l_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(m1_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_MTE3>(v_corr2_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        ub_to_l1_v_corr1(iter - 1, v_corr2, v_corr2_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_out1_u0(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_V>(m1_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_corr2);
    AscendC::Mutex::Unlock<PIPE_MTE3>(v_corr2_ub);
    AscendC::Mutex::Unlock<PIPE_V>(l_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out1_ub);
    AscendC::Mutex::Lock<PIPE_MTE3>(out1_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        ub_to_gm_out1(iter - 1, out1_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_tril_inv_u1(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_MTE3>(out1_ub);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm);
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(masked_qk);
    }
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kres);
    AscendC::Mutex::Lock<PIPE_V>(m1_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(m_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(l_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        vec_tril_inv(iter - 1, m_ub_auto_unroll_id_1, l_ub_auto_unroll_id_1, m1_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_iter_partial2_u0(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_V>(m1_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(m_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(l_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub2);
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub1);
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub4);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub1);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub2);
    }
    AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub2);
    AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub1);
    AscendC::Mutex::Lock<PIPE_V>(gamma_ub);
    AscendC::Mutex::Lock<PIPE_V>(ss2_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        vec_iter_partial2(iter - 1, s1_partial_ub, ss2_ub, score_delta_b_ub1, score_delta_b_ub2, gamma_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_iter_final2_u1(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub2);
    AscendC::Mutex::Unlock<PIPE_V>(s1_partial_ub);
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub1);
    AscendC::Mutex::Unlock<PIPE_V>(gamma_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub3);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub3);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub4);
    }
    AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub3);
    AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub);
    AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub4);
    AscendC::Mutex::Lock<PIPE_V>(gamma_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        vec_iter_final2(iter - 1, s1_ub_auto_unroll_id_1, s1_partial_ub, score_delta_b_ub3, score_delta_b_ub4,
                        gamma_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_mm_u1(int iter, int group_count)
{
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(kplus_score1_ub_auto_unroll_id_1);
        syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub);
    }
    AscendC::Mutex::Unlock<PIPE_V>(s1_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub3);
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub4);
    AscendC::Mutex::Unlock<PIPE_V>(gamma_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mm_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_MTE3>(m_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        ub_to_l1_mm(iter - 1, mm_auto_unroll_id_1, m_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_prepare_qplus_kplus_kminus_kres_u0(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_MTE3>(m_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm_auto_unroll_id_1);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s1_auto_unroll_id_1);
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
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        vec_prepare_qplus_kplus_kminus_kres<0>(iter - 0, qplus_ub, kplus_ub, kplusb_ub, qplusb_ub, kminus_ub, kres_ub,
                                               gate_pre_ub, qhat_ub, khat_ub, gate_sc_ub, gate_pre_b_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_s1_u1(int iter, int group_count)
{
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        ub_to_l1_s1(iter - 1, s1_auto_unroll_id_1, ss1_ub_auto_unroll_id_1, s1_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_out1_u0_x1(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_V>(gate_pre_ub);
    AscendC::Mutex::Unlock<PIPE_V>(qplus_ub);
    AscendC::Mutex::Unlock<PIPE_V>(kres_ub);
    AscendC::Mutex::Unlock<PIPE_V>(kminus_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(gate_sc_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_b_ub2_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(qplusb_ub);
    AscendC::Mutex::Unlock<PIPE_MTE3>(ss1_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(kplus_ub);
    AscendC::Mutex::Unlock<PIPE_V>(kplusb_ub);
    AscendC::Mutex::Unlock<PIPE_V>(qhat_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_a_ub4_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(khat_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_b_ub1_auto_unroll_id_1);
        syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out2_ub);
    }
    AscendC::Mutex::Lock<PIPE_MTE3>(out2_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        ub_to_gm_out1(iter - 1, out2_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_v_corr1_u1(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_MTE3>(out2_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(out1_ub_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<FIXtoV_UBReady>(kplus_score1_ub_auto_unroll_id_1);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(kplus_score1_ub_auto_unroll_id_1);
    }
    AscendC::Mutex::Lock<PIPE_V>(beta_b_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(kplus_score1_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(v_corr1_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        vec_v_corr1<1>(iter - 1, v_corr1_ub_auto_unroll_id_1, kplus_score1_ub_auto_unroll_id_1,
                       beta_b_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(beta_b_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(kplus_score1_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(v_corr1_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_corr1_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(gate_sc1_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(khat1_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(qhat1_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_MTE3>(v_corr1_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(gate_pre_a_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(beta_a_ub_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        vec_prepare_g1<1>(iter - 0, gate_sc1_ub_auto_unroll_id_1, gate_pre_a_ub_auto_unroll_id_1,
                          beta_a_ub_auto_unroll_id_1, qhat1_ub_auto_unroll_id_1, khat1_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        ub_to_l1_v_corr1(iter - 1, v_corr1_auto_unroll_id_1, v_corr1_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_qplus_kplus_u0(int iter, int group_count)
{
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(score_delta_a_ub1_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(beta_a_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(qhat1_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(khat1_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(gate_sc1_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(gate_pre_a_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(v_corr1_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_corr1_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kplusb);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kplus);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qplusb);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(qplus);
    }
    AscendC::Mutex::Lock<PIPE_MTE3>(kplus_ub);
    AscendC::Mutex::Lock<PIPE_MTE3>(qplusb_ub);
    AscendC::Mutex::Lock<PIPE_MTE3>(qplus_ub);
    AscendC::Mutex::Lock<PIPE_MTE3>(kplusb_ub);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        ub_to_l1_qplus_kplus(iter - 0, qplus, kplus, kplusb, qplusb, qplus_ub, kplus_ub, kplusb_ub, qplusb_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_kminus_kres_u0(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_MTE3>(kplusb_ub);
    AscendC::Mutex::Unlock<PIPE_MTE3>(kplus_ub);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kplusb);
        syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(qplus_kminus_ub);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(qplus_ub);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kplus);
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qplusb);
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(qplus);
        syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(score_delta_a_ub1);
    }
    AscendC::Mutex::Unlock<PIPE_MTE3>(qplusb_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub1_auto_unroll_id_1);
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub2_auto_unroll_id_1);
    }
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(gamma);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(beta);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kminus);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(kres);
    }
    AscendC::Mutex::Lock<PIPE_V>(beta_a_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_MTE3>(beta_ub);
    AscendC::Mutex::Lock<PIPE_V>(khat1_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(gate_sc1_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(gate_pre_a_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(qhat1_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_MTE3>(gate_pre_ub);
    AscendC::Mutex::Lock<PIPE_MTE3>(kminus_ub);
    AscendC::Mutex::Lock<PIPE_MTE3>(kres_ub);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        ub_to_l1_kminus_kres(iter - 0, kminus, kres, gamma, beta, kminus_ub, kres_ub, gate_pre_ub, beta_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_iter_partial1_u1(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_MTE3>(beta_ub);
    AscendC::Mutex::Unlock<PIPE_MTE3>(gate_pre_ub);
    AscendC::Mutex::Unlock<PIPE_MTE3>(kminus_ub);
    AscendC::Mutex::Unlock<PIPE_MTE3>(kres_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub4_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(khat_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(gate_pre_b_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(beta_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(gate_sc_ub_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(qplus_kminus_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(qhat_ub_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(beta);
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kminus);
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(gamma);
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(kres);
    }
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.WaitIntraBlock<MTE1toV_UBReady>(gamma_ub_auto_unroll_id_1);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub1_auto_unroll_id_1);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub2_auto_unroll_id_1);
    }
    AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub1_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(gamma_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub2_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(ss1_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        vec_iter_partial1(iter - 1, s2_partial_ub_auto_unroll_id_1, ss1_ub_auto_unroll_id_1,
                          score_delta_a_ub1_auto_unroll_id_1, score_delta_a_ub2_auto_unroll_id_1,
                          gamma_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_iter_final1_u1(int iter, int group_count)
{
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(kplus_kminus_ub);
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub2_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub1_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(s2_partial_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_a_ub3_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s2);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub3_auto_unroll_id_1);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_a_ub4_auto_unroll_id_1);
    }
    AscendC::Mutex::Lock<PIPE_V>(gamma_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(s2_partial_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub4_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(score_delta_a_ub3_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        vec_iter_final1(iter - 1, s2_ub_auto_unroll_id_1, s2_partial_ub_auto_unroll_id_1,
                        score_delta_a_ub3_auto_unroll_id_1, score_delta_a_ub4_auto_unroll_id_1,
                        gamma_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_s1_u1_x1(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub4_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_a_ub3_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out1_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(s2_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_b_ub4_auto_unroll_id_1);
    if (STEADY || (iter < group_count && (group_count > 1 || iter > 0))) {
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kminus);
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qplusb);
    }
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s2_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_MTE3>(s2_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        ub_to_l1_s1(iter - 1, s2_auto_unroll_id_1, ss2_ub_auto_unroll_id_1, s2_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_tril_u0(int iter, int group_count)
{
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s2_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(ss2_ub_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(qd_auto_unroll_id_1);
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kd_auto_unroll_id_1);
        syncCV.SetIntraBlock<FIXtoV_UBReady>(qplus_kminus_ub);
        syncCV.SetIntraBlock<FIXtoV_UBReady>(kplus_kminus_ub);
    }
    if (STEADY || (iter < group_count && (group_count > 1 || iter > 0))) {
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(beta);
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(gamma);
    }
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.SetIntraBlock<MTE1toV_UBReady>(beta_b_ub);
        syncCV.SetIntraBlock<MTE1toV_UBReady>(gamma_ub);
        syncCV.WaitIntraBlock<MTE1toV_UBReady>(beta_b_ub);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(kplus_kminus_ub);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(qplus_kminus_ub);
    }
    AscendC::Mutex::Lock<PIPE_V>(kplus_kminus_ub);
    AscendC::Mutex::Lock<PIPE_V>(masked_qk_ub);
    AscendC::Mutex::Lock<PIPE_V>(qplus_kminus_ub);
    AscendC::Mutex::Lock<PIPE_V>(beta_b_ub);
    AscendC::Mutex::Lock<PIPE_V>(l_ub);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        vec_tril(iter - 0, masked_qk_ub, l_ub, kplus_kminus_ub, qplus_kminus_ub, beta_b_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_masked_qk_u0(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_V>(beta_b_ub);
    AscendC::Mutex::Unlock<PIPE_V>(qplus_kminus_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<FIXtoV_UBReady>(kplus_score2_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(l_ub);
    AscendC::Mutex::Unlock<PIPE_V>(masked_qk_ub);
    AscendC::Mutex::Unlock<PIPE_V>(kplus_kminus_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_b_ub3_auto_unroll_id_1);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(kplus_score2_ub_auto_unroll_id_1);
    }
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(masked_qk);
    AscendC::Mutex::Lock<PIPE_V>(beta_b_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(v_corr2_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(kplus_score2_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_MTE3>(masked_qk_ub);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        ub_to_l1_masked_qk(iter - 0, masked_qk, masked_qk_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_v_corr1_u1_x1(int iter, int group_count)
{
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        vec_v_corr2<1>(iter - 1, v_corr2_ub_auto_unroll_id_1, kplus_score2_ub_auto_unroll_id_1,
                       beta_b_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(masked_qk_ub);
    AscendC::Mutex::Unlock<PIPE_V>(v_corr2_ub_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.SetIntraBlock<VtoMTE1_UBRelease>(beta_b_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(beta_b_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(kplus_score2_ub_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(masked_qk);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(v_corr2_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(l_ub);
    AscendC::Mutex::Lock<PIPE_V>(m1_ub);
    AscendC::Mutex::Lock<PIPE_MTE3>(v_corr2_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        ub_to_l1_v_corr1(iter - 1, v_corr2_auto_unroll_id_1, v_corr2_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_out1_u1(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_V>(l_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(v_corr2_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(m1_ub);
    AscendC::Mutex::Unlock<PIPE_MTE3>(v_corr2_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out1_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_MTE3>(out1_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        ub_to_gm_out1(iter - 1, out1_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_tril_inv_u0(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_MTE3>(out1_ub_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.SetIntraBlock<MTE3toFIX_UBRelease>(score_delta_a_ub3);
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(mm_auto_unroll_id_1);
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_corr2_auto_unroll_id_1);
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(kr_auto_unroll_id_1);
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_corr1_auto_unroll_id_1);
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_corr1);
    }
    AscendC::Mutex::Lock<PIPE_V>(m1_ub);
    AscendC::Mutex::Lock<PIPE_V>(l_ub);
    AscendC::Mutex::Lock<PIPE_V>(m_ub);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        vec_tril_inv(iter - 0, m_ub, l_ub, m1_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_iter_partial2_u1(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_V>(m1_ub);
    AscendC::Mutex::Unlock<PIPE_V>(l_ub);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_b_ub2);
    AscendC::Mutex::Unlock<PIPE_V>(m_ub);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub2_auto_unroll_id_1);
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub1_auto_unroll_id_1);
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub4_auto_unroll_id_1);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub1_auto_unroll_id_1);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub2_auto_unroll_id_1);
    }
    AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub2_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(ss2_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub1_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(gamma_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        vec_iter_partial2(iter - 1, s1_partial_ub_auto_unroll_id_1, ss2_ub_auto_unroll_id_1,
                          score_delta_b_ub1_auto_unroll_id_1, score_delta_b_ub2_auto_unroll_id_1,
                          gamma_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_iter_final2_u1_x1(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub2_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub1_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(s1_partial_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count)) {
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(out2_ub_auto_unroll_id_1);
        syncCV.SetIntraBlock<FIXtoV_UBReady>(score_delta_b_ub3_auto_unroll_id_1);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub3_auto_unroll_id_1);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(score_delta_b_ub4_auto_unroll_id_1);
    }
    AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub3_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(gamma_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(score_delta_b_ub4_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(s1_partial_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        vec_iter_final2(iter - 1, s1_ub, s1_partial_ub_auto_unroll_id_1, score_delta_b_ub3_auto_unroll_id_1,
                        score_delta_b_ub4_auto_unroll_id_1, gamma_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_mm_u0(int iter, int group_count)
{
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.SetIntraBlock<VtoMTE1_UBRelease>(gamma_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub3_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(score_delta_b_ub4_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(kplus_score1_ub);
    AscendC::Mutex::Unlock<PIPE_V>(s1_ub);
    AscendC::Mutex::Unlock<PIPE_V>(gamma_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.SetIntraBlock<FIXtoMTE3_UBReady>(out2_ub_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(mm);
    AscendC::Mutex::Lock<PIPE_MTE3>(m_ub);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        ub_to_l1_mm(iter - 0, mm, m_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_s1_u0_x1(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_MTE3>(m_ub);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(mm);
        syncCV.WaitIntraBlock<MTE1toMTE3_L1Release>(s1);
    }
    AscendC::Mutex::Lock<PIPE_V>(qhat_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_MTE3>(s1_ub);
    AscendC::Mutex::Lock<PIPE_V>(qplus_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(kminus_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(kres_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(gate_sc_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(gate_pre_b_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(qplusb_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(kplus_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(kplusb_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_V>(khat_ub_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        ub_to_l1_s1(iter - 0, s1, ss1_ub, s1_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_out1_u1_x1(int iter, int group_count)
{
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        vec_prepare_qplus_kplus_kminus_kres<1>(
            iter - 0, qplus_ub_auto_unroll_id_1, kplus_ub_auto_unroll_id_1, kplusb_ub_auto_unroll_id_1,
            qplusb_ub_auto_unroll_id_1, kminus_ub_auto_unroll_id_1, kres_ub_auto_unroll_id_1,
            gate_pre_ub_auto_unroll_id_1, qhat_ub_auto_unroll_id_1, khat_ub_auto_unroll_id_1,
            gate_sc_ub_auto_unroll_id_1, gate_pre_b_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(qplusb_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(qplus_ub_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(s1);
    AscendC::Mutex::Unlock<PIPE_V>(gate_pre_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(gate_sc_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(kplus_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_MTE3>(ss1_ub);
    AscendC::Mutex::Unlock<PIPE_V>(kres_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(kplusb_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(khat_ub_auto_unroll_id_1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(out1_ub);
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_a_ub2);
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_a_ub4);
    }
    AscendC::Mutex::Unlock<PIPE_V>(kminus_ub_auto_unroll_id_1);
    AscendC::Mutex::Unlock<PIPE_V>(qhat_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        syncCV.WaitIntraBlock<FIXtoMTE3_UBReady>(out2_ub_auto_unroll_id_1);
    AscendC::Mutex::Lock<PIPE_MTE3>(out2_ub_auto_unroll_id_1);
    if (STEADY || (iter - 1 >= 0 && iter - 1 < group_count))
        ub_to_gm_out1(iter - 1, out2_ub_auto_unroll_id_1);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_v_corr1_u0_x2(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_MTE3>(out2_ub_auto_unroll_id_1);
    if (STEADY || (iter < group_count && (group_count > 1 || iter > 0)))
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(s1);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.SetIntraBlock<FIXtoV_UBReady>(kplus_score1_ub);
        syncCV.WaitIntraBlock<FIXtoV_UBReady>(kplus_score1_ub);
    }
    AscendC::Mutex::Lock<PIPE_V>(beta_b_ub);
    AscendC::Mutex::Lock<PIPE_V>(kplus_score1_ub);
    AscendC::Mutex::Lock<PIPE_V>(v_corr1_ub);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count))
        vec_v_corr1<0>(iter - 0, v_corr1_ub, kplus_score1_ub, beta_b_ub);
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::stage_finish_pipeline(int iter, int group_count)
{
    AscendC::Mutex::Unlock<PIPE_V>(kplus_score1_ub);
    AscendC::Mutex::Unlock<PIPE_V>(v_corr1_ub);
    AscendC::Mutex::Unlock<PIPE_V>(beta_b_ub);
    if (STEADY || (iter - 0 >= 0 && iter - 0 < group_count)) {
        syncCV.SetIntraBlock<VtoFIX_UBRelease>(score_delta_b_ub1);
        syncCV.SetIntraBlock<MTE1toMTE3_L1Release>(v_corr2);
    }
}

template <typename T, bool IsVarlen, bool HasTail>
template <bool STEADY>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::RunPipelineStages(int iter, int groupCount)
{
    stage_prepare_g1_u0<STEADY>(iter, groupCount);
    stage_v_corr1_u0<STEADY>(iter, groupCount);
    stage_qplus_kplus_u1<STEADY>(iter, groupCount);
    stage_kminus_kres_u1<STEADY>(iter, groupCount);
    stage_iter_partial1_u0<STEADY>(iter, groupCount);
    stage_iter_final1_u0<STEADY>(iter, groupCount);
    stage_s1_u0<STEADY>(iter, groupCount);
    stage_tril_u1<STEADY>(iter, groupCount);
    stage_v_corr2_u0<STEADY>(iter, groupCount);
    stage_masked_qk_u1<STEADY>(iter, groupCount);
    stage_v_corr1_u0_x1<STEADY>(iter, groupCount);
    stage_out1_u0<STEADY>(iter, groupCount);
    stage_tril_inv_u1<STEADY>(iter, groupCount);
    stage_iter_partial2_u0<STEADY>(iter, groupCount);
    stage_iter_final2_u1<STEADY>(iter, groupCount);
    stage_mm_u1<STEADY>(iter, groupCount);
    stage_prepare_qplus_kplus_kminus_kres_u0<STEADY>(iter, groupCount);
    stage_s1_u1<STEADY>(iter, groupCount);
    stage_out1_u0_x1<STEADY>(iter, groupCount);
    stage_v_corr1_u1<STEADY>(iter, groupCount);
    stage_qplus_kplus_u0<STEADY>(iter, groupCount);
    stage_kminus_kres_u0<STEADY>(iter, groupCount);
    stage_iter_partial1_u1<STEADY>(iter, groupCount);
    stage_iter_final1_u1<STEADY>(iter, groupCount);
    stage_s1_u1_x1<STEADY>(iter, groupCount);
    stage_tril_u0<STEADY>(iter, groupCount);
    stage_masked_qk_u0<STEADY>(iter, groupCount);
    stage_v_corr1_u1_x1<STEADY>(iter, groupCount);
    stage_out1_u1<STEADY>(iter, groupCount);
    stage_tril_inv_u0<STEADY>(iter, groupCount);
    stage_iter_partial2_u1<STEADY>(iter, groupCount);
    stage_iter_final2_u1_x1<STEADY>(iter, groupCount);
    stage_mm_u0<STEADY>(iter, groupCount);
    stage_s1_u0_x1<STEADY>(iter, groupCount);
    stage_out1_u1_x1<STEADY>(iter, groupCount);
    stage_v_corr1_u0_x2<STEADY>(iter, groupCount);
    stage_finish_pipeline<STEADY>(iter, groupCount);
}

template <typename T, bool IsVarlen, bool HasTail>
__aicore__ inline void Kernel<T, IsVarlen, HasTail>::Process(int dense_group_count)
{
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
            LoadInitState((__ubuf__ void *)Ub(addrUB[s1_ub] * ub_addr_unit).GetPhyAddr());
        } else {
            InitState((__ubuf__ void *)Ub(addrUB[s1_ub] * ub_addr_unit).GetPhyAddr());
        }
        AscendC::Mutex::Unlock<PIPE_V>(s1_ub);

        RunPipelineStages<false>(0, current_group_count);

        for (int iter = pipelineStages - 1; iter < current_group_count; iter++) {
            RunPipelineStages<true>(iter, current_group_count);
        }
        RunPipelineStages<false>(current_group_count, current_group_count);

        syncCV.Finalize();

        // final_state:末组状态已全部落回 slot 23(epilogue 的 vec_iter_final 收尾),
        // V 管同序读 s_ub,无需额外同步;MTE3 写出由 V_MTE3(0) 自保。
        if (out_fstate) {
            StoreFinalState((__ubuf__ void *)Ub(addrUB[s1_ub] * ub_addr_unit).GetPhyAddr());
        }
    } // task 循环
}

#endif
