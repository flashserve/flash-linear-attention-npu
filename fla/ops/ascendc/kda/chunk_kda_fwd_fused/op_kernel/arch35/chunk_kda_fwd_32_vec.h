#pragma once

#include "chunk_kda_fwd_32_common.h"
#include "kernel_tensor.h"

namespace KdaForward::Chunk32
{
using namespace AscendC;
using namespace AscendC::MicroAPI;

static constexpr CastTrait bf2fZero = {
    RegLayout::ZERO,
    SatMode::UNKNOWN,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

static constexpr CastTrait bf2fOne = {
    RegLayout::ONE,
    SatMode::UNKNOWN,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

static constexpr CastTrait f2bfZero = {
    RegLayout::ZERO,
    SatMode::SAT,
    MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

static constexpr CastTrait f2bfOne = {
    RegLayout::ONE,
    SatMode::SAT,
    MaskMergeMode::ZEROING,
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

template <class Layout> class VectorCompute
{
public:
    // Each AIV owns 64 x 128 FP32 elements per head. State conversion scratch
    // overlaps transient slots only before fill and after drain.
    static constexpr uint32_t Scratch = Layout::Scratch;
    static constexpr uint32_t Unroll = Layout::Unroll;
    __gm__ void *g_gm, *q_gm, *k_gm, *v_gm, *b_gm, *dt_gm, *o_gm;
    __gm__ void *a_gm;
    float a;
    uint64_t length;
    ExportBuffers outputs;
    uint64_t stateIndex, headCount, valueRow, queryRow, prepareRow;
    bool saveBeta, saveQuery;

    template <typename T>
    __aicore__ inline void StoreRows(GM_ADDR base, uint64_t offset, __ubuf__ void *src, uint32_t count)
    {
        AscendC::GlobalTensor<T> dst;
        dst.SetGlobalBuffer((__gm__ T *)base + offset);
        auto local = Ub((uint32_t)(uint64_t)src).ReinterpretCast<T>();
        AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPad(dst, local, copy);
    }

    uint32_t qStride, vStride;
    uint32_t gateFlags;
    __gm__ float *initial, *final;
    uint32_t validV[2];
    uint16_t scale16;

    float gate_scale;
    uint32_t subid;
    float epsilon;
    __ubuf__ float *state32;

    __ubuf__ void *g_ub[2], *q_ub[2], *k_ub[2], *v_ub[2], *b_ub[2], *dt_ub, *tmp_ub[2], *strict_tril_mask,
        *identity;
    // GM state is [K,V]. Use the inactive schedule region to gather eight 64x16
    // stripes before fill, and scatter them back only after drain.
    __aicore__ inline void InitState()
    {
        auto resident = state32;
        if (!initial) {
            AscendC::Duplicate<float>(Ub((uint32_t)(uint64_t)resident).ReinterpretCast<float>(), 0.0f, 8192);
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
        auto stage = Ub(Scratch * 512).ReinterpretCast<float>();
        AscendC::GlobalTensor<float> src;
        src.SetGlobalBuffer(initial);
        AscendC::DataCopyParams stripes{64, 2, 14, 0};
        for (int i = 0; i < 8; ++i)
            AscendC::DataCopy(stage[i * 1024], src[i * 16], stripes);
        AscendC::PipeBarrier<PIPE_ALL>();
        auto raw = (__ubuf__ float *)stage.GetPhyAddr();
        __VEC_SCOPE__
        {
            MaskReg all = CreateMask<uint8_t, MaskPattern::ALL>();
            for (uint16_t i = 0; i < 64; ++i) {
                RegTensor<float> even, odd;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(even, odd, raw + i * 128);
                DataCopy(resident + i * 128, even, all);
                DataCopy(resident + i * 128 + 64, odd, all);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // A BF16 Cube slot can be shared. Materialize the first snapshot
    // under its Vector lock, immediately before the corresponding MTE3 read.
    template <bool Full>
    __aicore__ inline void PackInitial(uint32_t offset)
    {
        if (!initial)
            return;
        auto resident = state32;
        auto output = (__ubuf__ bfloat16_t *)Ub(offset).GetPhyAddr();
        __VEC_SCOPE__
        {
            MaskReg all = CreateMask<uint8_t, MaskPattern::ALL>();
            for (uint16_t i = 0; i < 64; ++i) {
                RegTensor<float> even, odd;
                RegTensor<bfloat16_t> lo, hi, packed;
                DataCopy(even, resident + i * 128);
                DataCopy(odd, resident + i * 128 + 64);
                Cast<bfloat16_t, float, f2bfZero>(lo, even, all);
                Cast<bfloat16_t, float, f2bfOne>(hi, odd, all);
                Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)hi, all);
                if constexpr (Full) {
                    DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                        output + (i % 8) * 1024 + (i / 8) * 16, packed, 8, all);
                } else {
                    DataCopy(output + i * 128, packed, all);
                }
            }
        }
    }

    __aicore__ inline void StoreState()
    {
        if (!final)
            return;
        AscendC::PipeBarrier<PIPE_ALL>();
        auto stage = Ub(Scratch * 512).ReinterpretCast<float>();
        auto raw = (__ubuf__ float *)stage.GetPhyAddr();
        auto resident = state32;
        __VEC_SCOPE__
        {
            MaskReg all = CreateMask<uint8_t, MaskPattern::ALL>();
            for (uint16_t i = 0; i < 64; ++i) {
                RegTensor<float> even, odd;
                DataCopy(even, resident + i * 128);
                DataCopy(odd, resident + i * 128 + 64);
                DataCopy<float, StoreDist::DIST_INTLV_B32>(raw + i * 128, even, odd, all);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<float> dst;
        dst.SetGlobalBuffer(final);
        AscendC::DataCopyParams stripes{64, 2, 0, 14};
        for (int i = 0; i < 8; ++i)
            AscendC::DataCopy(dst[i * 16], stage[i * 1024], stripes);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    template <uint32_t rows, uint32_t cols, uint32_t width>
    __aicore__ inline void gm_ub_single(__ubuf__ void *ub, __gm__ void *mem)
    {
        using D = typename AscendC::Std::conditional<width == 4, float, bfloat16_t>::type;
        AscendC::GlobalTensor<D> src;
        src.SetGlobalBuffer((__gm__ D *)mem);
        AscendC::LocalTensor<D> dst(AscendC::TPosition::VECIN, (uint32_t)(uint64_t)ub, rows * cols);
        AscendC::DataCopy(dst, src, rows * cols);
    }
    // BNSD inputs have head-contiguous reads but V2 requires BSND output.
    uint32_t outputStride;
    __aicore__ inline void StoreOutput(uint32_t offset, uint64_t step, uint32_t chunk)
    {
        const uint64_t row = 64 * step + 32 * chunk + 16 * subid;
        if (row >= length)
            return;
        AscendC::GlobalTensor<bfloat16_t> dst;
        dst.SetGlobalBuffer((__gm__ bfloat16_t *)o_gm + row * outputStride * 128);
        AscendC::LocalTensor<bfloat16_t> src(AscendC::TPosition::VECCALC, offset, 16 * 128);
        AscendC::DataCopyParams copy{};
        copy.blockCount = ValidRows(row, 16);
        copy.blockLen = 128 * sizeof(bfloat16_t) / 32;
        copy.dstStride = (outputStride - 1) * copy.blockLen;
        AscendC::DataCopy(dst, src, copy);
    }

    template <bool Full, bool Scores>
    __aicore__ inline void Init(const __gm__ KdaFd32TilingData *td, GM_ADDR a_gm_, GM_ADDR g_gm_, GM_ADDR q_gm_,
                                GM_ADDR k_gm_, GM_ADDR v_gm_, GM_ADDR b_gm_, GM_ADDR dt_gm_, GM_ADDR o_gm_,
                                GM_ADDR initialState, GM_ADDR finalState, uint32_t firstTask, uint32_t head_slot,
                                uint64_t start, uint64_t tokens, const ExportBuffers &exports, uint64_t chunkBegin)
    {
        const uint32_t task = firstTask + head_slot;
        const uint32_t head = task % td->hvNumReal;
        const uint32_t hv = td->hvNumReal;
        const uint32_t flat = td->varlenMode ? head : task;
        const uint32_t qHead = flat / td->qkGroup;
        const uint32_t batch = td->varlenMode ? 0 : task / hv;
        subid = AscendC::GetSubBlockIdx();
        length = tokens;
        if constexpr (Scores) {
            outputs = exports;
            valueRow = flat * td->seqLen + start;
        }
        if constexpr (Full) {
            queryRow = qHead * td->seqLen + start;
            headCount = hv;
            stateIndex = chunkBegin * hv + head;
            saveBeta = td->exportSavedValues;
            saveQuery = saveBeta && head % td->qkGroup == 0;
        }
        gateFlags = td->gateFlags;
        const uint64_t stateOffset = (uint64_t(task) * 128 + subid * 64) * 128;
        initial = td->hasInitialState ? (__gm__ float *)initialState + stateOffset : nullptr;
        final = td->outputFinalState ? (__gm__ float *)finalState + stateOffset : nullptr;
        const uint32_t stateSlot = Layout::StateSlot(head_slot);
        state32 = (__ubuf__ float *)Ub(stateSlot * 512).GetPhyAddr();
        if (!tokens)
            return;
        epsilon = __builtin_bit_cast(float, static_cast<uint32_t>(td->epsilonBits));
        scale16 = td->scaleBf16;
        gate_scale = __builtin_bit_cast(float, static_cast<uint32_t>(td->gateScaleBits));
        a_gm = a_gm_;
        const bool tnd = td->varlenMode == 1;
        qStride = tnd ? td->headNum : 1;
        vStride = tnd ? hv : 1;
        const uint64_t qRow = tnd ? start * qStride + qHead : qHead * td->seqLen + start;
        const uint64_t vRow = tnd ? start * hv + head : flat * td->seqLen + start;
        q_gm = (__gm__ bfloat16_t *)q_gm_ + qRow * 128;
        k_gm = (__gm__ bfloat16_t *)k_gm_ + qRow * 128;
        v_gm = (__gm__ bfloat16_t *)v_gm_ + vRow * 128;
        g_gm = g_gm_ + vRow * 128 * ((gateFlags & 1) ? 4 : 2);
        // The host always supplies beta in head-major order.
        b_gm = b_gm_ + (flat * td->seqLen + start) * ((gateFlags & 2) ? 4 : 2);
        dt_gm = (__gm__ float *)dt_gm_ + 128 * head;
        outputStride = td->outTokenMajor || td->varlenMode ? hv : 1;
        const uint64_t outRow =
            td->outTokenMajor || td->varlenMode ? (batch * td->seqLen + start) * hv + head : vRow;
        o_gm = (__gm__ bfloat16_t *)o_gm_ + outRow * 128;
        a = *((__gm__ float *)a_gm + head);
        a = a == 0.0F ? -1.17549435e-38F : -a;
        // H1 and H2 prefetch into two slots. V always uses two 16-row slots.
        constexpr uint32_t slots = Layout::InputSlots;
        uint32_t addr = Layout::InputBase * 512;
        for (uint32_t i = 0; i < slots; ++i) {
            q_ub[i] = (__ubuf__ void *)Ub(addr + i * 16 * 512).GetPhyAddr();
            g_ub[i] = (__ubuf__ void *)Ub(addr + (slots * 16 + i * 32) * 512).GetPhyAddr();
            k_ub[i] = (__ubuf__ void *)Ub(addr + (slots * 48 + i * 16) * 512).GetPhyAddr();
        }
        addr += slots * 64 * 512;
        v_ub[0] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
        v_ub[1] = (__ubuf__ void *)Ub(addr + 8 * 512).GetPhyAddr();
        addr += 16 * 512;
        for (uint32_t i = 0; i < slots; ++i)
            b_ub[i] = (__ubuf__ void *)Ub(addr + i * 512).GetPhyAddr();
        addr += slots * 512;
        dt_ub = (__ubuf__ void *)Ub(addr + head_slot * 512).GetPhyAddr();
        addr += Layout::DtSlots * 512;
        tmp_ub[0] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
        addr += Layout::TempStride * 512;
        tmp_ub[1] = (__ubuf__ void *)Ub(addr).GetPhyAddr();
        strict_tril_mask = (__ubuf__ void *)((__ubuf__ uint8_t *)tmp_ub[0] + 3 * 512);
        identity = (__ubuf__ void *)((__ubuf__ uint8_t *)tmp_ub[1] + 2 * 512);
        for (int i = 0; i < 16; i++) {
            ((__ubuf__ float *)identity)[i * 16 + i] = (float)1.0;
            ((__ubuf__ float *)strict_tril_mask)[i * 16 + i] = (float)0.0;
            for (int j = 0; j < i; j++) {
                ((__ubuf__ float *)strict_tril_mask)[i * 16 + j] = (float)1.0;
                ((__ubuf__ float *)identity)[i * 16 + j] = (float)0.0;
            }
            for (int j = i + 1; j < 16; j++) {
                ((__ubuf__ float *)strict_tril_mask)[i * 16 + j] = (float)0.0;
                ((__ubuf__ float *)identity)[i * 16 + j] = (float)0.0;
            }
        }

        gm_ub_single<1, 128, 4>(dt_ub, dt_gm);
    }
    __aicore__ inline uint32_t ValidRows(uint64_t row, uint32_t count) const
    {
        if (row >= length)
            return 0;
        return length - row < count ? length - row : count;
    }

    template <class D>
    __aicore__ inline void LoadRows(__ubuf__ void *ub, __gm__ void *gm, uint64_t row, uint32_t rows,
                                    uint32_t stride)
    {
        if (!rows)
            return;
        AscendC::GlobalTensor<D> src;
        src.SetGlobalBuffer((__gm__ D *)gm + row * stride * 128);
        AscendC::LocalTensor<D> dst(AscendC::TPosition::VECIN, (uint32_t)(uint64_t)ub, rows * 128);
        if (stride == 1) {
            AscendC::DataCopy(dst, src, rows * 128);
        } else {
            AscendC::DataCopyParams copy{};
            copy.blockCount = rows;
            copy.blockLen = 128 * sizeof(D) / 32;
            copy.srcStride = (stride - 1) * copy.blockLen;
            AscendC::DataCopy(dst, src, copy);
        }
    }

    template <class D> __aicore__ inline void LoadBeta(__ubuf__ void *ub, uint64_t row, uint32_t rows)
    {
        if (!rows)
            return;
        AscendC::GlobalTensor<D> src;
        src.SetGlobalBuffer((__gm__ D *)b_gm + row);
        AscendC::LocalTensor<D> dst(AscendC::TPosition::VECIN, (uint32_t)(uint64_t)ub, 32);
        if (rows == 32) {
            AscendC::DataCopy(dst, src, 32);
        } else {
            AscendC::DataCopyParams copy{1, static_cast<uint16_t>(rows * sizeof(D)), 0, 0};
            AscendC::DataCopyPadParams pad{false, 0, 0, 0};
            AscendC::DataCopyPad(dst, src, copy, pad);
        }
    }

    // H1U2 indexes consecutive steps by slot. Multi-head schedules advance one step per head.
    template <uint32_t id> __aicore__ inline void stage_prepare_g_prefetch(uint32_t step)
    {
        const uint64_t row = 64ULL * (Unroll * step + (Unroll == 2 ? id : 0)) + 32 * subid;
        const uint32_t rows = ValidRows(row, 32);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(id);
        if (gateFlags & 1)
            LoadRows<float>(g_ub[id], g_gm, row, rows, vStride);
        else
            LoadRows<bfloat16_t>((__ubuf__ bfloat16_t *)g_ub[id] + 4096, g_gm, row, rows, vStride);
        LoadRows<bfloat16_t>(q_ub[id], q_gm, row, rows, qStride);
        LoadRows<bfloat16_t>(k_ub[id], k_gm, row, rows, qStride);
        if (gateFlags & 2)
            LoadBeta<float>(b_ub[id], row, rows);
        else
            LoadBeta<bfloat16_t>((__ubuf__ bfloat16_t *)b_ub[id] + 128, row, rows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(id);
    }

    __aicore__ inline void ZeroRows(__ubuf__ void *ub, uint32_t rows, uint32_t capacity)
    {
        if (rows < capacity) {
            auto dst = Ub((uint32_t)(uint64_t)ub).ReinterpretCast<uint16_t>();
            AscendC::Duplicate<uint16_t>(dst[rows * 128], 0, (capacity - rows) * 128);
        }
    }

    template <uint32_t id> __aicore__ inline void PrepareInputs(uint32_t rows)
    {
        auto gate = (__ubuf__ float *)g_ub[id];
        auto beta = Ub((uint32_t)(uint64_t)b_ub[id]).ReinterpretCast<float>();
        if (!(gateFlags & 1)) {
            // Expand forwards from the upper half. Each source row is read before its bytes are reused.
            auto raw = (__ubuf__ bfloat16_t *)gate + 4096;
            __VEC_SCOPE__
            {
                MaskReg all = CreateMask<uint8_t, MaskPattern::ALL>();
                for (uint16_t i = 0; i < 32; ++i) {
                    RegTensor<bfloat16_t> packed;
                    RegTensor<float> even, odd;
                    DataCopy(packed, raw + i * 128);
                    Cast<float, bfloat16_t, bf2fZero>(even, packed, all);
                    Cast<float, bfloat16_t, bf2fOne>(odd, packed, all);
                    DataCopy<float, StoreDist::DIST_INTLV_B32>(gate + i * 128, even, odd, all);
                }
            }
        }
        if (!(gateFlags & 2)) {
            AscendC::Cast(beta, beta.ReinterpretCast<bfloat16_t>()[128], AscendC::RoundMode::CAST_NONE, 32);
        }
        if (rows < 32) {
            // Padded keys contribute zero. A -inf raw gate gives exactly zero log decay.
            ZeroRows(q_ub[id], rows, 32);
            ZeroRows(k_ub[id], rows, 32);
            auto g = Ub((uint32_t)(uint64_t)gate).ReinterpretCast<float>();
            AscendC::Duplicate<float>(g[rows * 128], __builtin_bit_cast(float, 0xff800000U), (32 - rows) * 128);
            uint64_t mask[2] = {0xffffffffULL << rows, 0};
            AscendC::Duplicate<float>(beta, 0.0f, mask, 1, 1, 8);
        }
    }

    template <bool Full, uint32_t id>
    __aicore__ inline void stage_prepare_g_compute(uint32_t step, __ubuf__ void *gamma_ub, __ubuf__ void *beta_ub,
                                          __ubuf__ void *qq2_ub, __ubuf__ void *kk2_ub)
    {
        prepareRow = 64ULL * (Unroll * step + (Unroll == 2 ? id : 0)) + 32 * subid;
        const auto rows = ValidRows(prepareRow, 32);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(id);
        PrepareInputs<id>(rows);
        __ubuf__ float *q_sq_sum = (__ubuf__ float *)tmp_ub[id];
        __ubuf__ float *k_sq_sum = (__ubuf__ float *)tmp_ub[id] + 64;
        __ubuf__ float *q_sq_sum2 = (__ubuf__ float *)tmp_ub[id];
        __ubuf__ float *k_sq_sum2 = (__ubuf__ float *)tmp_ub[id] + 64;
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
                for (uint16_t i = 0; i < 8; i++) {
                    RegTensor<bfloat16_t> vreg_q1, vreg_q2, vreg_k1, vreg_k2;
                    RegTensor<float> vreg_gg1, vreg_gg2, vreg_gg3, vreg_gg4, vreg_qq1, vreg_qq2, vreg_qq3,
                        vreg_qq4, vreg_kk1, vreg_kk2, vreg_kk3, vreg_kk4;
                    DataCopy<float, LoadDist::DIST_DINTLV_B32>(
                        vreg_gg1, vreg_gg2, (__ubuf__ float *)g_ub[id] + (offset_id * 16 + i * 2 + 0) * 128);
                    DataCopy<float, LoadDist::DIST_DINTLV_B32>(
                        vreg_gg3, vreg_gg4, (__ubuf__ float *)g_ub[id] + (offset_id * 16 + i * 2 + 1) * 128);
                    DataCopy(vreg_q1, (__ubuf__ bfloat16_t *)q_ub[id] + i * 256 + offset_id * 16 * 128);
                    DataCopy(vreg_q2, (__ubuf__ bfloat16_t *)q_ub[id] + i * 256 + offset_id * 16 * 128 + 128);
                    DataCopy(vreg_k1, (__ubuf__ bfloat16_t *)k_ub[id] + i * 256 + offset_id * 16 * 128);
                    DataCopy(vreg_k2, (__ubuf__ bfloat16_t *)k_ub[id] + i * 256 + offset_id * 16 * 128 + 128);
                    Cast<float, bfloat16_t, f2bfZero>(vreg_qq1, vreg_q1, preg_all);
                    Cast<float, bfloat16_t, f2bfOne>(vreg_qq2, vreg_q1, preg_all);
                    Cast<float, bfloat16_t, f2bfZero>(vreg_qq3, vreg_q2, preg_all);
                    Cast<float, bfloat16_t, f2bfOne>(vreg_qq4, vreg_q2, preg_all);
                    Cast<float, bfloat16_t, f2bfZero>(vreg_kk1, vreg_k1, preg_all);
                    Cast<float, bfloat16_t, f2bfOne>(vreg_kk2, vreg_k1, preg_all);
                    Cast<float, bfloat16_t, f2bfZero>(vreg_kk3, vreg_k2, preg_all);
                    Cast<float, bfloat16_t, f2bfOne>(vreg_kk4, vreg_k2, preg_all);
                    DataCopy((__ubuf__ float *)k_ub[id] + i * 128 + offset_id * 16 * 64, vreg_kk1, preg_all);
                    DataCopy((__ubuf__ float *)k_ub[id] + i * 128 + offset_id * 16 * 64 + 64, vreg_kk3, preg_all);
                    DataCopy((__ubuf__ float *)kk2_ub + i * 128 + offset_id * 16 * 64, vreg_kk2, preg_all);
                    DataCopy((__ubuf__ float *)kk2_ub + i * 128 + offset_id * 16 * 64 + 64, vreg_kk4, preg_all);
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
                    DataCopy((__ubuf__ float *)g_ub[id] + (offset_id * 16 + i * 2) * 128 + 0, vreg_gg1, preg_all);
                    DataCopy((__ubuf__ float *)g_ub[id] + (offset_id * 16 + i * 2) * 128 + 64, vreg_gg2, preg_all);
                    DataCopy((__ubuf__ float *)g_ub[id] + (offset_id * 16 + i * 2) * 128 + 128, vreg_gg3,
                             preg_all);
                    DataCopy((__ubuf__ float *)g_ub[id] + (offset_id * 16 + i * 2) * 128 + 192, vreg_gg4,
                             preg_all);
                    Add(vreg_kk1, vreg_kk1, vreg_kk2, preg_all);
                    ReduceSum(vreg_kk1, vreg_kk1, preg_all);
                    Add(vreg_kk3, vreg_kk3, vreg_kk4, preg_all);
                    ReduceSum(vreg_kk3, vreg_kk3, preg_all);
                    DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)q_sq_sum, vreg_qq1,
                                                                          ureg_q, 1);
                    DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)k_sq_sum, vreg_kk1,
                                                                          ureg_k, 1);
                    DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)q_sq_sum, vreg_qq3,
                                                                          ureg_q, 1);
                    DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)k_sq_sum, vreg_kk3,
                                                                          ureg_k, 1);
                    Add(vreg_gg1, vreg_gg1, vreg_gg3, preg_all);
                    Add(vreg_gg2, vreg_gg2, vreg_gg4, preg_all);
                    Add(vreg_gamma1, vreg_gamma1, vreg_gg1, preg_all);
                    Add(vreg_gamma2, vreg_gamma2, vreg_gg2, preg_all);
                }
                DataCopy((__ubuf__ float *)tmp_ub[id] + 128, vreg_gamma1, preg_all);
                DataCopy((__ubuf__ float *)tmp_ub[id] + 128 + 64, vreg_gamma2, preg_all);
                offset_id = 1;
                for (uint16_t i = 0; i < 8; i++) {
                    RegTensor<bfloat16_t> vreg_q1, vreg_q2, vreg_k1, vreg_k2;
                    RegTensor<float> vreg_gg1, vreg_gg2, vreg_gg3, vreg_gg4, vreg_qq1, vreg_qq2, vreg_qq3,
                        vreg_qq4, vreg_kk1, vreg_kk2, vreg_kk3, vreg_kk4;
                    DataCopy<float, LoadDist::DIST_DINTLV_B32>(
                        vreg_gg1, vreg_gg2, (__ubuf__ float *)g_ub[id] + (offset_id * 16 + i * 2 + 0) * 128);
                    DataCopy<float, LoadDist::DIST_DINTLV_B32>(
                        vreg_gg3, vreg_gg4, (__ubuf__ float *)g_ub[id] + (offset_id * 16 + i * 2 + 1) * 128);
                    DataCopy(vreg_q1, (__ubuf__ bfloat16_t *)q_ub[id] + i * 256 + offset_id * 16 * 128);
                    DataCopy(vreg_q2, (__ubuf__ bfloat16_t *)q_ub[id] + i * 256 + offset_id * 16 * 128 + 128);
                    DataCopy(vreg_k1, (__ubuf__ bfloat16_t *)k_ub[id] + i * 256 + offset_id * 16 * 128);
                    DataCopy(vreg_k2, (__ubuf__ bfloat16_t *)k_ub[id] + i * 256 + offset_id * 16 * 128 + 128);
                    Cast<float, bfloat16_t, f2bfZero>(vreg_qq1, vreg_q1, preg_all);
                    Cast<float, bfloat16_t, f2bfOne>(vreg_qq2, vreg_q1, preg_all);
                    Cast<float, bfloat16_t, f2bfZero>(vreg_qq3, vreg_q2, preg_all);
                    Cast<float, bfloat16_t, f2bfOne>(vreg_qq4, vreg_q2, preg_all);
                    Cast<float, bfloat16_t, f2bfZero>(vreg_kk1, vreg_k1, preg_all);
                    Cast<float, bfloat16_t, f2bfOne>(vreg_kk2, vreg_k1, preg_all);
                    Cast<float, bfloat16_t, f2bfZero>(vreg_kk3, vreg_k2, preg_all);
                    Cast<float, bfloat16_t, f2bfOne>(vreg_kk4, vreg_k2, preg_all);
                    DataCopy((__ubuf__ float *)k_ub[id] + i * 128 + offset_id * 16 * 64, vreg_kk1, preg_all);
                    DataCopy((__ubuf__ float *)k_ub[id] + i * 128 + offset_id * 16 * 64 + 64, vreg_kk3, preg_all);
                    DataCopy((__ubuf__ float *)kk2_ub + i * 128 + offset_id * 16 * 64, vreg_kk2, preg_all);
                    DataCopy((__ubuf__ float *)kk2_ub + i * 128 + offset_id * 16 * 64 + 64, vreg_kk4, preg_all);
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
                    DataCopy((__ubuf__ float *)g_ub[id] + (offset_id * 16 + i * 2) * 128 + 0, vreg_gg1, preg_all);
                    DataCopy((__ubuf__ float *)g_ub[id] + (offset_id * 16 + i * 2) * 128 + 64, vreg_gg2, preg_all);
                    DataCopy((__ubuf__ float *)g_ub[id] + (offset_id * 16 + i * 2) * 128 + 128, vreg_gg3,
                             preg_all);
                    DataCopy((__ubuf__ float *)g_ub[id] + (offset_id * 16 + i * 2) * 128 + 192, vreg_gg4,
                             preg_all);
                    Add(vreg_kk1, vreg_kk1, vreg_kk2, preg_all);
                    ReduceSum(vreg_kk1, vreg_kk1, preg_all);
                    Add(vreg_kk3, vreg_kk3, vreg_kk4, preg_all);
                    ReduceSum(vreg_kk3, vreg_kk3, preg_all);
                    DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)q_sq_sum, vreg_qq1,
                                                                          ureg_q, 1);
                    DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)k_sq_sum, vreg_kk1,
                                                                          ureg_k, 1);
                    DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)q_sq_sum, vreg_qq3,
                                                                          ureg_q, 1);
                    DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>((__ubuf__ float *&)k_sq_sum, vreg_kk3,
                                                                          ureg_k, 1);
                    Add(vreg_gg1, vreg_gg1, vreg_gg3, preg_all);
                    Add(vreg_gg2, vreg_gg2, vreg_gg4, preg_all);
                    Add(vreg_gamma1, vreg_gamma1, vreg_gg1, preg_all);
                    Add(vreg_gamma2, vreg_gamma2, vreg_gg2, preg_all);
                }
                DataCopy((__ubuf__ float *)gamma_ub, vreg_gamma1, preg_all);
                DataCopy((__ubuf__ float *)gamma_ub + 64, vreg_gamma2, preg_all);
                AscendC::Reg::StoreUnAlignPost((__ubuf__ float *&)q_sq_sum, ureg_q, 0);
                AscendC::Reg::StoreUnAlignPost((__ubuf__ float *&)k_sq_sum, ureg_k, 0);
                {
                    RegTensor<float> vreg_qsum, vreg_ksum, vreg_bb, vreg_ones, vreg_zeros;
                    Duplicate(vreg_ones, (float)1.0);
                    Duplicate(vreg_zeros, (float)0.0);
                    DataCopy(vreg_bb, (__ubuf__ float *)b_ub[id]);
                    FusedExpSub(vreg_bb, vreg_zeros, vreg_bb, preg_all);
                    Adds(vreg_bb, vreg_bb, (float)1.0, preg_all);
                    Div(vreg_bb, vreg_ones, vreg_bb, preg_all);
                    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                    DataCopy((__ubuf__ float *)beta_ub, vreg_bb, preg_all);
                    if constexpr (Full) {
                        DataCopy((__ubuf__ float *)b_ub[id], vreg_bb, preg_all);
                    }
                    DataCopy(vreg_qsum, (__ubuf__ float *)q_sq_sum2);
                    DataCopy(vreg_ksum, (__ubuf__ float *)k_sq_sum2);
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
            }
        }
    }
    template <bool Full, uint32_t id>
    __aicore__ inline void stage_prepare_qplus_kplus_kminus_kres(__ubuf__ void *qd_ub, __ubuf__ void *qd2_ub, __ubuf__ void *kd_ub,
                                                 __ubuf__ void *kd2_ub, __ubuf__ void *ki_ub, __ubuf__ void *kr_ub,
                                                 __ubuf__ void *gamma_ub, __ubuf__ void *kiFirst, __ubuf__ void *qOdd, __ubuf__ void *kOdd)
    {
        const float scale = __builtin_bit_cast(float, static_cast<uint32_t>(scale16) << 16);
        __VEC_SCOPE__
        {
            RegTensor<float> vreg_scale, anchorEven, anchorOdd, vreg_gamma_exp3;
            RegTensor<float> vreg_gs1, vreg_gs2, vreg_gss3, vreg_gss4, vreg_ngs1_exp, vreg_ngs2_exp,
                vreg_ngss3_exp, vreg_ngss4_exp;
            RegTensor<float> vreg_gamma_exp2, vreg_zero;
            MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();
            Duplicate(vreg_zero, (float)0.0);
            Duplicate(vreg_scale, scale);
            Duplicate(vreg_gs1, (float)0.0);
            Duplicate(vreg_gs2, (float)0.0);
            Duplicate(vreg_gss3, (float)0.0);
            Duplicate(vreg_gss4, (float)0.0);
            {
                RegTensor<float> vreg_gs3, vreg_gs4;
                DataCopy(vreg_gs3, (__ubuf__ float *)tmp_ub[id] + 128);
                DataCopy(vreg_gs4, (__ubuf__ float *)tmp_ub[id] + 128 + 64);
                Exp(anchorEven, vreg_gs3, preg_all);
                Exp(anchorOdd, vreg_gs4, preg_all);
                DataCopy(vreg_gamma_exp2, (__ubuf__ float *)gamma_ub);
                DataCopy(vreg_gamma_exp3, (__ubuf__ float *)gamma_ub + 64);
                Exp(vreg_ngss3_exp, vreg_gamma_exp2, preg_all);
                Exp(vreg_ngss4_exp, vreg_gamma_exp3, preg_all);
                Interleave((RegTensor<uint32_t> &)vreg_ngss3_exp, (RegTensor<uint32_t> &)vreg_ngss4_exp,
                           (RegTensor<uint32_t> &)vreg_ngss3_exp, (RegTensor<uint32_t> &)vreg_ngss4_exp);
                DataCopy((__ubuf__ float *)gamma_ub, vreg_ngss3_exp, preg_all);
                DataCopy((__ubuf__ float *)gamma_ub + 64, vreg_ngss4_exp, preg_all);
                FusedExpSub(vreg_gamma_exp2, vreg_gamma_exp2, vreg_gs3, preg_all);
                FusedExpSub(vreg_gamma_exp3, vreg_gamma_exp3, vreg_gs4, preg_all);
            }
            for (uint16_t i = 0; i < 16; i++) {
                RegTensor<float> vreg_gg1, vreg_gg2, vreg_gg3, vreg_gg4;
                RegTensor<float> vreg_gs1_exp, vreg_gs2_exp, vreg_gss3_exp, vreg_gss4_exp;
                DataCopy(vreg_gg1, (__ubuf__ float *)g_ub[id] + (i + 0) * 128 + 0);
                DataCopy(vreg_gg2, (__ubuf__ float *)g_ub[id] + (i + 0) * 128 + 64);
                DataCopy(vreg_gg3, (__ubuf__ float *)g_ub[id] + (i + 16) * 128 + 0);
                DataCopy(vreg_gg4, (__ubuf__ float *)g_ub[id] + (i + 16) * 128 + 64);
                Add(vreg_gs1, vreg_gg1, vreg_gs1, preg_all);
                Add(vreg_gs2, vreg_gg2, vreg_gs2, preg_all);
                Add(vreg_gss3, vreg_gg3, vreg_gss3, preg_all);
                Add(vreg_gss4, vreg_gg4, vreg_gss4, preg_all);
                RegTensor<float> keyAEven, keyAOdd, keyANorm;
                DataCopy(keyAEven, (__ubuf__ float *)k_ub[id] + i * 64);
                DataCopy(keyAOdd, (__ubuf__ float *)kOdd + i * 64);
                DataCopy<float, LoadDist::DIST_BRC_B32>(keyANorm, (__ubuf__ float *)tmp_ub[id] + 64 + i);
                Mul(keyAEven, keyAEven, keyANorm, preg_all);
                Mul(keyAOdd, keyAOdd, keyANorm, preg_all);
                RegTensor<float> queryAEven, queryAOdd, queryANorm;
                RegTensor<bfloat16_t> rawQA;
                DataCopy(rawQA, (__ubuf__ bfloat16_t *)q_ub[id] + i * 128);
                Cast<float, bfloat16_t, f2bfZero>(queryAEven, rawQA, preg_all);
                Cast<float, bfloat16_t, f2bfOne>(queryAOdd, rawQA, preg_all);
                DataCopy<float, LoadDist::DIST_BRC_B32>(queryANorm, (__ubuf__ float *)tmp_ub[id] + 0 + i);
                Mul(queryAEven, queryAEven, queryANorm, preg_all);
                Mul(queryAOdd, queryAOdd, queryANorm, preg_all);
                RegTensor<float> keyBEven, keyBOdd, keyBNorm;
                DataCopy(keyBEven, (__ubuf__ float *)k_ub[id] + (i + 16) * 64);
                DataCopy(keyBOdd, (__ubuf__ float *)kOdd + (i + 16) * 64);
                DataCopy<float, LoadDist::DIST_BRC_B32>(keyBNorm, (__ubuf__ float *)tmp_ub[id] + 64 + (i + 16));
                Mul(keyBEven, keyBEven, keyBNorm, preg_all);
                Mul(keyBOdd, keyBOdd, keyBNorm, preg_all);
                RegTensor<float> queryBEven, queryBOdd, queryBNorm;
                RegTensor<bfloat16_t> rawQB;
                DataCopy(rawQB, (__ubuf__ bfloat16_t *)q_ub[id] + (i + 16) * 128);
                Cast<float, bfloat16_t, f2bfZero>(queryBEven, rawQB, preg_all);
                Cast<float, bfloat16_t, f2bfOne>(queryBOdd, rawQB, preg_all);
                DataCopy<float, LoadDist::DIST_BRC_B32>(queryBNorm, (__ubuf__ float *)tmp_ub[id] + 0 + (i + 16));
                Mul(queryBEven, queryBEven, queryBNorm, preg_all);
                Mul(queryBOdd, queryBOdd, queryBNorm, preg_all);
                // Reuse consumed odd channels for normalized ND rows before applying the gates.
                if constexpr (Full) {
                    RegTensor<bfloat16_t> lo, hi, norm;
                    Cast<bfloat16_t, float, f2bfZero>(lo, queryAEven, preg_all);
                    Cast<bfloat16_t, float, f2bfOne>(hi, queryAOdd, preg_all);
                    Or((RegTensor<uint16_t> &)norm, (RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)hi, preg_all);
                    DataCopy((__ubuf__ bfloat16_t *)qOdd + i * 128, norm, preg_all);
                    Cast<bfloat16_t, float, f2bfZero>(lo, queryBEven, preg_all);
                    Cast<bfloat16_t, float, f2bfOne>(hi, queryBOdd, preg_all);
                    Or((RegTensor<uint16_t> &)norm, (RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)hi, preg_all);
                    DataCopy((__ubuf__ bfloat16_t *)qOdd + (i + 16) * 128, norm, preg_all);
                    Cast<bfloat16_t, float, f2bfZero>(lo, keyAEven, preg_all);
                    Cast<bfloat16_t, float, f2bfOne>(hi, keyAOdd, preg_all);
                    Or((RegTensor<uint16_t> &)norm, (RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)hi, preg_all);
                    DataCopy((__ubuf__ bfloat16_t *)kOdd + i * 128, norm, preg_all);
                    Cast<bfloat16_t, float, f2bfZero>(lo, keyBEven, preg_all);
                    Cast<bfloat16_t, float, f2bfOne>(hi, keyBOdd, preg_all);
                    Or((RegTensor<uint16_t> &)norm, (RegTensor<uint16_t> &)lo, (RegTensor<uint16_t> &)hi, preg_all);
                    DataCopy((__ubuf__ bfloat16_t *)kOdd + (i + 16) * 128, norm, preg_all);
                }
                FusedExpSub(vreg_ngs1_exp, vreg_zero, vreg_gs1, preg_all);
                FusedExpSub(vreg_ngs2_exp, vreg_zero, vreg_gs2, preg_all);
                FusedExpSub(vreg_ngss3_exp, vreg_zero, vreg_gss3, preg_all);
                FusedExpSub(vreg_ngss4_exp, vreg_zero, vreg_gss4, preg_all);
                Exp(vreg_gs1_exp, vreg_gs1, preg_all);
                Exp(vreg_gs2_exp, vreg_gs2, preg_all);
                Exp(vreg_gss3_exp, vreg_gss3, preg_all);
                Exp(vreg_gss4_exp, vreg_gss4, preg_all);
                RegTensor<bfloat16_t> packed;
                RegTensor<float> minusAEven, minusAOdd;
                RegTensor<float> resAEven, resAOdd;
                Mul(minusAEven, keyAEven, vreg_ngs1_exp, preg_all);
                Mul(minusAOdd, keyAOdd, vreg_ngs2_exp, preg_all);
                Mul(resAEven, minusAEven, anchorEven, preg_all);
                Mul(resAOdd, minusAOdd, anchorOdd, preg_all);
                // B pairs the local second-half Q/K with K[j] * exp(G[15] - G[j]).
                RegTensor<bfloat16_t> crossEven, crossOdd;
                Cast<bfloat16_t, float, f2bfZero>(crossEven, resAEven, preg_all);
                Cast<bfloat16_t, float, f2bfOne>(crossOdd, resAOdd, preg_all);
                Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)crossEven,
                   (RegTensor<uint16_t> &)crossOdd, preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)ki_ub + i * 16, packed, 33, preg_all);
                Mul(resAEven, resAEven, vreg_gamma_exp2, preg_all);
                Mul(resAOdd, resAOdd, vreg_gamma_exp3, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)minusAEven, minusAEven, preg_all);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)minusAOdd, minusAOdd, preg_all);
                Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)minusAEven,
                   (RegTensor<uint16_t> &)minusAOdd, preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)kiFirst + i * 16, packed, 17, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)resAEven, resAEven, preg_all);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)resAOdd, resAOdd, preg_all);
                Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)resAEven, (RegTensor<uint16_t> &)resAOdd,
                   preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)kr_ub + i * 16, packed, 33, preg_all);
                if constexpr (Full) {
                    DataCopy((__ubuf__ bfloat16_t *)k_ub[id] + i * 128, packed, preg_all);
                }
                RegTensor<float> minusBEven, minusBOdd;
                RegTensor<float> resBEven, resBOdd;
                Mul(minusBEven, keyBEven, vreg_ngss3_exp, preg_all);
                Mul(minusBOdd, keyBOdd, vreg_ngss4_exp, preg_all);
                Mul(resBEven, minusBEven, vreg_gamma_exp2, preg_all);
                Mul(resBOdd, minusBOdd, vreg_gamma_exp3, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)minusBEven, minusBEven, preg_all);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)minusBOdd, minusBOdd, preg_all);
                Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)minusBEven,
                   (RegTensor<uint16_t> &)minusBOdd, preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)ki_ub + i * 16 + 16 * 16, packed, 33, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)resBEven, resBEven, preg_all);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)resBOdd, resBOdd, preg_all);
                Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)resBEven, (RegTensor<uint16_t> &)resBOdd,
                   preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)kr_ub + i * 16 + 16 * 16, packed, 33, preg_all);
                if constexpr (Full) {
                    DataCopy((__ubuf__ bfloat16_t *)k_ub[id] + (i + 16) * 128, packed, preg_all);
                }
                Mul(keyAEven, keyAEven, vreg_gs1_exp, preg_all);
                Mul(keyAOdd, keyAOdd, vreg_gs2_exp, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)keyAEven, keyAEven, preg_all);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)keyAOdd, keyAOdd, preg_all);
                Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)keyAEven, (RegTensor<uint16_t> &)keyAOdd,
                   preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)kd_ub + i * 16, packed, 33, preg_all);
                Mul(keyBEven, keyBEven, vreg_gss3_exp, preg_all);
                Mul(keyBOdd, keyBOdd, vreg_gss4_exp, preg_all);
                RegTensor<float> keyFullEven, keyFullOdd;
                Mul(keyFullEven, keyBEven, anchorEven, preg_all);
                Mul(keyFullOdd, keyBOdd, anchorOdd, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)keyFullEven, keyFullEven, preg_all);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)keyFullOdd, keyFullOdd, preg_all);
                Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)keyFullEven,
                   (RegTensor<uint16_t> &)keyFullOdd, preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)kd_ub + i * 16 + 16 * 16, packed, 33, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)keyBEven, keyBEven, preg_all);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)keyBOdd, keyBOdd, preg_all);
                Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)keyBEven, (RegTensor<uint16_t> &)keyBOdd,
                   preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)kd2_ub + i * 16, packed, 17, preg_all);
                Mul(queryAEven, queryAEven, vreg_scale, preg_all);
                Mul(queryAOdd, queryAOdd, vreg_scale, preg_all);
                Mul(queryAEven, queryAEven, vreg_gs1_exp, preg_all);
                Mul(queryAOdd, queryAOdd, vreg_gs2_exp, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)queryAEven, queryAEven, preg_all);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)queryAOdd, queryAOdd, preg_all);
                Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)queryAEven,
                   (RegTensor<uint16_t> &)queryAOdd, preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)qd_ub + i * 16, packed, 33, preg_all);
                if constexpr (Full) {
                    DataCopy((__ubuf__ bfloat16_t *)q_ub[id] + i * 128, packed, preg_all);
                }
                Mul(queryBEven, queryBEven, vreg_scale, preg_all);
                Mul(queryBOdd, queryBOdd, vreg_scale, preg_all);
                Mul(queryBEven, queryBEven, vreg_gss3_exp, preg_all);
                Mul(queryBOdd, queryBOdd, vreg_gss4_exp, preg_all);
                RegTensor<float> queryFullEven, queryFullOdd;
                Mul(queryFullEven, queryBEven, anchorEven, preg_all);
                Mul(queryFullOdd, queryBOdd, anchorOdd, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)queryFullEven, queryFullEven, preg_all);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)queryFullOdd, queryFullOdd, preg_all);
                Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)queryFullEven,
                   (RegTensor<uint16_t> &)queryFullOdd, preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)qd_ub + i * 16 + 16 * 16, packed, 33, preg_all);
                if constexpr (Full) {
                    DataCopy((__ubuf__ bfloat16_t *)q_ub[id] + (i + 16) * 128, packed, preg_all);
                }
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)queryBEven, queryBEven, preg_all);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)queryBOdd, queryBOdd, preg_all);
                Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)queryBEven,
                   (RegTensor<uint16_t> &)queryBOdd, preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)qd2_ub + i * 16, packed, 17, preg_all);
                if constexpr (Full) {
                    constexpr float log2e = 1.44269504088896340736f;
                    RegTensor<float> vreg_gk_gs3, vreg_gk_gs4;
                    DataCopy(vreg_gk_gs3, (__ubuf__ float *)tmp_ub[id] + 128);
                    DataCopy(vreg_gk_gs4, (__ubuf__ float *)tmp_ub[id] + 128 + 64);
                    Add(vreg_gg1, vreg_gss3, vreg_gk_gs3, preg_all);
                    Add(vreg_gg2, vreg_gss4, vreg_gk_gs4, preg_all);
                    Muls(vreg_gg1, vreg_gg1, log2e, preg_all);
                    Muls(vreg_gg2, vreg_gg2, log2e, preg_all);
                    Muls(vreg_gg3, vreg_gs1, log2e, preg_all);
                    Muls(vreg_gg4, vreg_gs2, log2e, preg_all);
                    Interleave((RegTensor<uint32_t> &)vreg_gg3, (RegTensor<uint32_t> &)vreg_gg4,
                    (RegTensor<uint32_t> &)vreg_gg3, (RegTensor<uint32_t> &)vreg_gg4);
                    Interleave((RegTensor<uint32_t> &)vreg_gg1, (RegTensor<uint32_t> &)vreg_gg2,
                    (RegTensor<uint32_t> &)vreg_gg1, (RegTensor<uint32_t> &)vreg_gg2);
                    DataCopy((__ubuf__ float *)g_ub[id] + i * 128, vreg_gg3, preg_all);
                    DataCopy((__ubuf__ float *)g_ub[id] + i * 128 + 64, vreg_gg4, preg_all);
                    DataCopy((__ubuf__ float *)g_ub[id] + (i + 16) * 128, vreg_gg1, preg_all);
                    DataCopy((__ubuf__ float *)g_ub[id] + (i + 16) * 128 + 64, vreg_gg2, preg_all);
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(id);
    }

    template <uint32_t id>
    __aicore__ inline void ExportNormalized(__ubuf__ void *qOdd, __ubuf__ void *kOdd)
    {
        const uint32_t rows = ValidRows(prepareRow, 32);
        if (rows && saveQuery) {
            const uint64_t qRow = queryRow + prepareRow;
            StoreRows<bfloat16_t>(outputs.qHat, qRow * 128, qOdd, rows * 128);
            StoreRows<bfloat16_t>(outputs.kHat, qRow * 128, kOdd, rows * 128);
            StoreRows<float>(outputs.qRstd, qRow, tmp_ub[id], rows);
            StoreRows<float>(outputs.kRstd, qRow, (__ubuf__ float *)tmp_ub[id] + 64, rows);
        }
    }

    template <uint32_t id>
    __aicore__ inline void ExportGated()
    {
        const uint32_t rows = ValidRows(prepareRow, 32);
        if (rows) {
            const uint64_t vRow = valueRow + prepareRow;
            StoreRows<float>(outputs.gk, vRow * 128, g_ub[id], rows * 128);
            StoreRows<bfloat16_t>(outputs.qg, vRow * 128, q_ub[id], rows * 128);
            StoreRows<bfloat16_t>(outputs.kg, vRow * 128, k_ub[id], rows * 128);
            if (saveBeta) {
                StoreRows<float>(outputs.betaEff, vRow, b_ub[id], rows);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(id);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(id);
        }
    }
    __aicore__ inline void stage_tril(__ubuf__ void *mqk_ub, __ubuf__ void *l_ub, __ubuf__ void *kdki_ub,
                                    __ubuf__ void *qdki_ub, __ubuf__ void *beta_ub)
    {
        __VEC_SCOPE__
        {
            MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();
            int16_t i = 0;
            {
                RegTensor<bfloat16_t> vreg_qk34;
                Duplicate((RegTensor<uint16_t> &)vreg_qk34, (uint16_t)0);
                for (uint16_t j = 0; j < 2; j++) {
                    RegTensor<float> vreg_tril_mask1, vreg_tril_mask2;
                    RegTensor<float> vreg_identity1, vreg_identity2;
                    RegTensor<float> vreg_beta1, vreg_beta2;
                    RegTensor<float> vreg_qk1, vreg_qk2, vreg_kk1, vreg_kk2;
                    DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_beta1, (__ubuf__ float *)beta_ub + i * 16 +
                                                                            j * 8 + subid * 32);
                    Interleave((RegTensor<float> &)vreg_beta1, (RegTensor<float> &)vreg_beta2,
                               (RegTensor<float> &)vreg_beta1, (RegTensor<float> &)vreg_beta1);
                    DataCopy(vreg_kk1, (__ubuf__ float *)kdki_ub + i * 16 * 16 * 3 + j * 16 * 8);
                    DataCopy(vreg_kk2, (__ubuf__ float *)kdki_ub + i * 16 * 16 * 3 + j * 16 * 8 + 16 * 4);
                    DataCopy(vreg_qk1, (__ubuf__ float *)qdki_ub + i * 16 * 16 * 3 + j * 16 * 8);
                    DataCopy(vreg_qk2, (__ubuf__ float *)qdki_ub + i * 16 * 16 * 3 + j * 16 * 8 + 16 * 4);
                    Mul(vreg_kk1, vreg_kk1, vreg_beta1, preg_all);
                    Muls(vreg_kk1, vreg_kk1, -1.0f, preg_all);
                    Mul(vreg_kk2, vreg_kk2, vreg_beta2, preg_all);
                    Muls(vreg_kk2, vreg_kk2, -1.0f, preg_all);
                    DataCopy(vreg_tril_mask1, (__ubuf__ float *)strict_tril_mask + j * 16 * 8);
                    DataCopy(vreg_tril_mask2, (__ubuf__ float *)strict_tril_mask + j * 16 * 8 + 16 * 4);
                    Mul(vreg_kk1, vreg_kk1, vreg_tril_mask1, preg_all);
                    Mul(vreg_kk2, vreg_kk2, vreg_tril_mask2, preg_all);
                    DataCopy(vreg_identity1, (__ubuf__ float *)identity + j * 16 * 8);
                    DataCopy(vreg_identity2, (__ubuf__ float *)identity + j * 16 * 8 + 16 * 4);
                    Add(vreg_tril_mask1, vreg_tril_mask1, vreg_identity1, preg_all);
                    Add(vreg_tril_mask2, vreg_tril_mask2, vreg_identity2, preg_all);
                    Mul(vreg_qk1, vreg_qk1, vreg_tril_mask1, preg_all);
                    Mul(vreg_qk2, vreg_qk2, vreg_tril_mask2, preg_all);
                    Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_qk1, vreg_qk1, preg_all);
                    Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_qk2, vreg_qk2, preg_all);
                    DataCopy((__ubuf__ float *)l_ub + i * 16 * 16 * 3 + j * 16 * 8, vreg_kk1, preg_all);
                    DataCopy((__ubuf__ float *)l_ub + i * 16 * 16 * 3 + j * 16 * 8 + 16 * 4, vreg_kk2, preg_all);
                    DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                        (__ubuf__ uint32_t *)((__ubuf__ bfloat16_t *)mqk_ub + i * 16 * 16 * 3 + j * 16 * 8),
                        (RegTensor<uint32_t> &)vreg_qk1, preg_all);
                    DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                        (__ubuf__ uint32_t *)((__ubuf__ bfloat16_t *)mqk_ub + i * 16 * 16 * 3 + j * 16 * 8 +
                                              16 * 4),
                        (RegTensor<uint32_t> &)vreg_qk2, preg_all);
                    DataCopy((__ubuf__ bfloat16_t *)mqk_ub + 16 * 16 * 2 + j * 16 * 8, vreg_qk34, preg_all);
                }
            }
            i = 1;
            for (uint16_t j = 0; j < 2; j++) {
                RegTensor<float> vreg_tril_mask1, vreg_tril_mask2;
                RegTensor<float> vreg_identity1, vreg_identity2;
                RegTensor<float> vreg_beta1, vreg_beta2;
                RegTensor<float> vreg_qk1, vreg_qk2, vreg_qk3, vreg_qk4, vreg_kk1, vreg_kk2, vreg_kkk1, vreg_kkk2;
                DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_beta1,
                                                        (__ubuf__ float *)beta_ub + i * 16 + j * 8 + subid * 32);
                Interleave((RegTensor<float> &)vreg_beta1, (RegTensor<float> &)vreg_beta2,
                           (RegTensor<float> &)vreg_beta1, (RegTensor<float> &)vreg_beta1);
                DataCopy(vreg_kk1, (__ubuf__ float *)kdki_ub + i * 16 * 16 * 3 + j * 16 * 8);
                DataCopy(vreg_kk2, (__ubuf__ float *)kdki_ub + i * 16 * 16 * 3 + j * 16 * 8 + 16 * 4);
                DataCopy(vreg_kkk1, (__ubuf__ float *)kdki_ub + i * 16 * 16 * 2 + j * 16 * 8);
                DataCopy(vreg_kkk2, (__ubuf__ float *)kdki_ub + i * 16 * 16 * 2 + j * 16 * 8 + 16 * 4);
                DataCopy(vreg_qk1, (__ubuf__ float *)qdki_ub + i * 16 * 16 * 3 + j * 16 * 8);
                DataCopy(vreg_qk2, (__ubuf__ float *)qdki_ub + i * 16 * 16 * 3 + j * 16 * 8 + 16 * 4);
                DataCopy(vreg_qk3, (__ubuf__ float *)qdki_ub + i * 16 * 16 * 2 + j * 16 * 8);
                DataCopy(vreg_qk4, (__ubuf__ float *)qdki_ub + i * 16 * 16 * 2 + j * 16 * 8 + 16 * 4);
                Mul(vreg_kk1, vreg_kk1, vreg_beta1, preg_all);
                Muls(vreg_kk1, vreg_kk1, -1.0f, preg_all);
                Mul(vreg_kk2, vreg_kk2, vreg_beta2, preg_all);
                Muls(vreg_kk2, vreg_kk2, -1.0f, preg_all);
                Mul(vreg_kkk1, vreg_kkk1, vreg_beta1, preg_all);
                Muls(vreg_kkk1, vreg_kkk1, -1.0f, preg_all);
                Mul(vreg_kkk2, vreg_kkk2, vreg_beta2, preg_all);
                Muls(vreg_kkk2, vreg_kkk2, -1.0f, preg_all);
                DataCopy(vreg_tril_mask1, (__ubuf__ float *)strict_tril_mask + j * 16 * 8);
                DataCopy(vreg_tril_mask2, (__ubuf__ float *)strict_tril_mask + j * 16 * 8 + 16 * 4);
                Mul(vreg_kk1, vreg_kk1, vreg_tril_mask1, preg_all);
                Mul(vreg_kk2, vreg_kk2, vreg_tril_mask2, preg_all);
                DataCopy(vreg_identity1, (__ubuf__ float *)identity + j * 16 * 8);
                DataCopy(vreg_identity2, (__ubuf__ float *)identity + j * 16 * 8 + 16 * 4);
                Add(vreg_tril_mask1, vreg_tril_mask1, vreg_identity1, preg_all);
                Add(vreg_tril_mask2, vreg_tril_mask2, vreg_identity2, preg_all);
                Mul(vreg_qk1, vreg_qk1, vreg_tril_mask1, preg_all);
                Mul(vreg_qk2, vreg_qk2, vreg_tril_mask2, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_qk1, vreg_qk1, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_qk2, vreg_qk2, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_qk3, vreg_qk3, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_qk4, vreg_qk4, preg_all);
                DataCopy((__ubuf__ float *)l_ub + i * 16 * 16 * 3 + j * 16 * 8, vreg_kk1, preg_all);
                DataCopy((__ubuf__ float *)l_ub + i * 16 * 16 * 3 + j * 16 * 8 + 16 * 4, vreg_kk2, preg_all);
                DataCopy((__ubuf__ float *)l_ub + i * 16 * 16 + j * 16 * 8, vreg_kkk1, preg_all);
                DataCopy((__ubuf__ float *)l_ub + i * 16 * 16 + j * 16 * 8 + 16 * 4, vreg_kkk2, preg_all);
                DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                    (__ubuf__ uint32_t *)((__ubuf__ bfloat16_t *)mqk_ub + i * 16 * 16 * 3 + j * 16 * 8),
                    (RegTensor<uint32_t> &)vreg_qk1, preg_all);
                DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                    (__ubuf__ uint32_t *)((__ubuf__ bfloat16_t *)mqk_ub + i * 16 * 16 * 3 + j * 16 * 8 + 16 * 4),
                    (RegTensor<uint32_t> &)vreg_qk2, preg_all);
                DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                    (__ubuf__ uint32_t *)((__ubuf__ bfloat16_t *)mqk_ub + i * 16 * 16 * 1 + j * 16 * 8),
                    (RegTensor<uint32_t> &)vreg_qk3, preg_all);
                DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                    (__ubuf__ uint32_t *)((__ubuf__ bfloat16_t *)mqk_ub + i * 16 * 16 * 1 + j * 16 * 8 + 16 * 4),
                    (RegTensor<uint32_t> &)vreg_qk4, preg_all);
            }
        }
    }
    // The producer stores -L, so adding each solved row performs forward substitution.
    template <int Col = 0>
    __simd_callee__ static inline void SolvePanel(RegTensor<float> (&rows)[16], __ubuf__ float *lower, MaskReg &mask)
    {
        // After row 15, advance to (Col + 2, Col + 1) in the next column.
        constexpr int nextColumn = (Col + 2 - 15) * 16 + 1;
        RegTensor<float> scale;
#pragma unroll
        for (uint16_t i = Col + 1; i < 16; ++i) {
            LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_BRC_B32>(
                scale, lower, i == 15 ? nextColumn : 16);
            MulAddDst(rows[i], rows[Col], scale, mask);
        }
        if constexpr (Col < 14) {
            SolvePanel<Col + 1>(rows, lower, mask);
        }
    }

    // The top rows of the inverse are [A^-1, 0]. Keep A^-1 in FP32 for the bottom rows.
    __no_simd_vf_fusion__ __simd_vf__ static inline void stage_tril_inv_top(__ubuf__ float *top, __ubuf__ float *lower,
                                                                   __ubuf__ float *eye)
    {
        RegTensor<float> rows[16];
        MaskReg left = CreateMask<uint32_t, MaskPattern::Q>();
#pragma unroll
        for (uint16_t i = 0; i < 16; ++i) {
            LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(rows[i], eye, 16);
        }
        SolvePanel(rows, lower + 16, left);
#pragma unroll
        for (uint16_t i = 0; i < 16; ++i) {
            StoreAlign<float, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_NORM_B32>(top, rows[i], 16, left);
        }
    }

    // Solve C X = [-B A^-1, I] in FP32 and store the inverse as four BF16 NZ blocks.
    __no_simd_vf_fusion__ __simd_vf__ static inline void stage_tril_inv_bottom(__ubuf__ uint32_t *dst, __ubuf__ float *top,
                                                                      __ubuf__ float *lower, __ubuf__ float *eye)
    {
        RegTensor<float> rows[16], zero, x, scale;
        MaskReg left = CreateMask<uint32_t, MaskPattern::Q>();
        MaskReg full = CreateMask<uint32_t, MaskPattern::H>();
        MaskReg right;
        AscendC::Reg::Xor(right, left, full, full);
        Duplicate(zero, 0.0f, full);
        // The left lanes are masked out. The right lanes load one row of the 16x16 identity.
        __ubuf__ float *eyeRight = eye - 16;
        __ubuf__ float *cross = lower + 256;
        __ubuf__ uint32_t *first = dst;
        __ubuf__ uint32_t *bottomLeft = dst + 128;
        __ubuf__ uint32_t *bottomRight = dst + 384 - 8;
#pragma unroll
        for (uint16_t i = 0; i < 16; ++i) {
            LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(rows[i], eyeRight, 16);
            Select(rows[i], zero, rows[i], left);
        }
        for (uint16_t k = 0; k < 16; ++k) {
            LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(x, top, 16);
            Select(x, x, zero, left);
#pragma unroll
            for (uint16_t i = 0; i < 16; ++i) {
                LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_BRC_B32>(
                    scale, cross, i == 15 ? 1 - 15 * 16 : 16);
                MulAddDst(rows[i], x, scale, full);
            }
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)x, x, left);
            StoreAlign<uint32_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B32>(
                first, (RegTensor<uint32_t> &)x, 8, left);
        }
        for (uint16_t i = 0; i < 4; ++i) {
            StoreAlign(dst + 256 + i * 32, (RegTensor<uint32_t> &)zero, full);
        }
        SolvePanel(rows, lower + 768 + 16, full);
#pragma unroll
        for (uint16_t i = 0; i < 16; ++i) {
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)rows[i], rows[i], full);
            StoreAlign<uint32_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B32>(
                bottomLeft, (RegTensor<uint32_t> &)rows[i], 8, left);
            StoreAlign<uint32_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B32>(
                bottomRight, (RegTensor<uint32_t> &)rows[i], 8, right);
        }
    }

    template <uint16_t slot> __aicore__ inline void stage_v_corr_load(uint32_t chunk)
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot + 2);
        const uint64_t row = 32ULL * chunk + 16 * subid;
        validV[slot] = ValidRows(row, 16);
        LoadRows<bfloat16_t>(v_ub[slot], v_gm, row, validV[slot], vStride);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slot + 2);
    }
    template <uint16_t unroll_id, uint16_t iter_id>
    __aicore__ inline void stage_v_corr(__ubuf__ void *v_kds_ub, __ubuf__ void *kds_ub, __ubuf__ void *beta_ub)
    {
        uint16_t vid = iter_id;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(vid + 2);
        ZeroRows(v_ub[vid], validV[vid], 16);
        __VEC_SCOPE__
        {
            MaskReg preg_all = CreateMask<uint8_t, MaskPattern::ALL>();
            for (uint16_t i = 0; i < 8; i++) {
                RegTensor<bfloat16_t> vreg_v1, vreg_v2, vreg_v_kds1, vreg_v_kds2;
                DataCopy(vreg_v1, (__ubuf__ bfloat16_t *)v_ub[vid] + i * 256 + 0);
                DataCopy(vreg_v2, (__ubuf__ bfloat16_t *)v_ub[vid] + i * 256 + 128);
                RegTensor<float> value1Even, value1Odd;
                Cast<float, bfloat16_t, bf2fZero>(value1Even, vreg_v1, preg_all);
                Cast<float, bfloat16_t, bf2fOne>(value1Odd, vreg_v1, preg_all);
                RegTensor<float> score1Even, score1Odd;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(score1Even, score1Odd,
                                                           (__ubuf__ float *)kds_ub + i * 256);
                RegTensor<float> beta1;
                DataCopy<float, LoadDist::DIST_BRC_B32>(beta1, (__ubuf__ float *)beta_ub + iter_id * 32 +
                                                                   subid * 16 + i * 2 + 0);
                Sub(value1Even, value1Even, score1Even, preg_all);
                Sub(value1Odd, value1Odd, score1Odd, preg_all);
                Mul(value1Even, value1Even, beta1, preg_all);
                Mul(value1Odd, value1Odd, beta1, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)value1Even, value1Even, preg_all);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)value1Odd, value1Odd, preg_all);
                Or((RegTensor<uint16_t> &)vreg_v_kds1, (RegTensor<uint16_t> &)value1Even,
                   (RegTensor<uint16_t> &)value1Odd, preg_all);
                RegTensor<float> value2Even, value2Odd;
                Cast<float, bfloat16_t, bf2fZero>(value2Even, vreg_v2, preg_all);
                Cast<float, bfloat16_t, bf2fOne>(value2Odd, vreg_v2, preg_all);
                RegTensor<float> score2Even, score2Odd;
                DataCopy<float, LoadDist::DIST_DINTLV_B32>(score2Even, score2Odd,
                                                           (__ubuf__ float *)kds_ub + i * 256 + 128);
                RegTensor<float> beta2;
                DataCopy<float, LoadDist::DIST_BRC_B32>(beta2, (__ubuf__ float *)beta_ub + iter_id * 32 +
                                                                   subid * 16 + i * 2 + 1);
                Sub(value2Even, value2Even, score2Even, preg_all);
                Sub(value2Odd, value2Odd, score2Odd, preg_all);
                Mul(value2Even, value2Even, beta2, preg_all);
                Mul(value2Odd, value2Odd, beta2, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)value2Even, value2Even, preg_all);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)value2Odd, value2Odd, preg_all);
                Or((RegTensor<uint16_t> &)vreg_v_kds2, (RegTensor<uint16_t> &)value2Even,
                   (RegTensor<uint16_t> &)value2Odd, preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)v_kds_ub + i * 32, (RegTensor<bfloat16_t> &)vreg_v_kds1, 17, preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)v_kds_ub + i * 32 + 16, (RegTensor<bfloat16_t> &)vreg_v_kds2, 17,
                    preg_all);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(vid + 2);
    }
    template <bool Full, uint16_t part_id, uint64_t iter_id, int quarter = 2>
    __aicore__ inline void stage_iter_half(__ubuf__ void *s_ub, __ubuf__ void *s1_delta_ub,
                                         __ubuf__ void *s2_delta_ub, __ubuf__ void *gamma_ub)
    {
        __ubuf__ float *resident = state32;
        if constexpr (quarter == 2) {
            __VEC_SCOPE__
            {
                MaskReg preg_all = CreateMask<uint8_t, MaskPattern::ALL>();
                #pragma unroll 1
                for (uint16_t i = 0; i < 2; i++) {
                    for (uint16_t j = 0; j < 4; j++) {
                        RegTensor<float> vreg_g1, vreg_g2;
                        RegTensor<bfloat16_t> vreg_s1, vreg_s2;
                        RegTensor<float> vreg_s11, vreg_s12, vreg_s21, vreg_s22;
                        RegTensor<float> vreg_s_delta11, vreg_s_delta12, vreg_s_delta21, vreg_s_delta22;
                        DataCopy(vreg_s11,
                                 resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 0);
                        DataCopy(vreg_s12,
                                 resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 64);
                        DataCopy(vreg_s21,
                                 resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 128);
                        DataCopy(vreg_s22,
                                 resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 192);
                        DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g1, (__ubuf__ float *)gamma_ub + j * 16 + 0 +
                                                                             subid * 64 + iter_id * 128);
                        DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g2, (__ubuf__ float *)gamma_ub + j * 16 + 8 +
                                                                             subid * 64 + iter_id * 128);
                        Mul(vreg_s11, vreg_s11, vreg_g1, preg_all);
                        Mul(vreg_s12, vreg_s12, vreg_g1, preg_all);
                        Mul(vreg_s21, vreg_s21, vreg_g2, preg_all);
                        Mul(vreg_s22, vreg_s22, vreg_g2, preg_all);
                        DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta11, vreg_s_delta12,
                                                                   (__ubuf__ float *)s1_delta_ub + i * 64 * 16 +
                                                                       j * 16 * 16);
                        DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta21, vreg_s_delta22,
                                                                   (__ubuf__ float *)s1_delta_ub + i * 64 * 16 +
                                                                       j * 16 * 16 + 128);
                        Add(vreg_s11, vreg_s11, vreg_s_delta11, preg_all);
                        Add(vreg_s12, vreg_s12, vreg_s_delta12, preg_all);
                        Add(vreg_s21, vreg_s21, vreg_s_delta21, preg_all);
                        Add(vreg_s22, vreg_s22, vreg_s_delta22, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 0,
                                 vreg_s11, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 64,
                                 vreg_s12, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 128,
                                 vreg_s21, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 192,
                                 vreg_s22, preg_all);
                        Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_s11, vreg_s11, preg_all);
                        Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_s12, vreg_s12, preg_all);
                        Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_s21, vreg_s21, preg_all);
                        Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_s22, vreg_s22, preg_all);
                        Or((RegTensor<uint16_t> &)vreg_s1, (RegTensor<uint16_t> &)vreg_s11,
                           (RegTensor<uint16_t> &)vreg_s12, preg_all);
                        Or((RegTensor<uint16_t> &)vreg_s2, (RegTensor<uint16_t> &)vreg_s21,
                           (RegTensor<uint16_t> &)vreg_s22, preg_all);
                        if constexpr (Full) {
                            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                                (__ubuf__ bfloat16_t *)s_ub + (part_id * 4 + 0 + i) * 16 +
                                    (j * 16 + 0) * 128, vreg_s1, 8, preg_all);
                            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                                (__ubuf__ bfloat16_t *)s_ub + (part_id * 4 + 0 + i) * 16 +
                                    (j * 16 + 8) * 128, vreg_s2, 8, preg_all);
                        } else {
                            DataCopy((__ubuf__ bfloat16_t *)s_ub + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 +
                                         j * 16 * 16,
                                     vreg_s1, preg_all);
                            DataCopy((__ubuf__ bfloat16_t *)s_ub + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 +
                                         j * 16 * 16 + 128,
                                     vreg_s2, preg_all);
                        }
                    }
                }
                #pragma unroll 1
                for (uint16_t i = 0; i < 2; i++) {
                    for (uint16_t j = 0; j < 4; j++) {
                        RegTensor<float> vreg_g1, vreg_g2;
                        RegTensor<bfloat16_t> vreg_s1, vreg_s2;
                        RegTensor<float> vreg_s11, vreg_s12, vreg_s21, vreg_s22;
                        RegTensor<float> vreg_s_delta11, vreg_s_delta12, vreg_s_delta21, vreg_s_delta22;
                        DataCopy(vreg_s11,
                                 resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 0);
                        DataCopy(vreg_s12,
                                 resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 64);
                        DataCopy(vreg_s21,
                                 resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 128);
                        DataCopy(vreg_s22,
                                 resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 192);
                        DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g1, (__ubuf__ float *)gamma_ub + j * 16 + 0 +
                                                                             subid * 64 + iter_id * 128);
                        DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g2, (__ubuf__ float *)gamma_ub + j * 16 + 8 +
                                                                             subid * 64 + iter_id * 128);
                        Mul(vreg_s11, vreg_s11, vreg_g1, preg_all);
                        Mul(vreg_s12, vreg_s12, vreg_g1, preg_all);
                        Mul(vreg_s21, vreg_s21, vreg_g2, preg_all);
                        Mul(vreg_s22, vreg_s22, vreg_g2, preg_all);
                        DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta11, vreg_s_delta12,
                                                                   (__ubuf__ float *)s2_delta_ub + i * 64 * 16 +
                                                                       j * 16 * 16);
                        DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta21, vreg_s_delta22,
                                                                   (__ubuf__ float *)s2_delta_ub + i * 64 * 16 +
                                                                       j * 16 * 16 + 128);
                        Add(vreg_s11, vreg_s11, vreg_s_delta11, preg_all);
                        Add(vreg_s12, vreg_s12, vreg_s_delta12, preg_all);
                        Add(vreg_s21, vreg_s21, vreg_s_delta21, preg_all);
                        Add(vreg_s22, vreg_s22, vreg_s_delta22, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 0,
                                 vreg_s11, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 64,
                                 vreg_s12, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 128,
                                 vreg_s21, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 192,
                                 vreg_s22, preg_all);
                        Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_s11, vreg_s11, preg_all);
                        Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_s12, vreg_s12, preg_all);
                        Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_s21, vreg_s21, preg_all);
                        Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_s22, vreg_s22, preg_all);
                        Or((RegTensor<uint16_t> &)vreg_s1, (RegTensor<uint16_t> &)vreg_s11,
                           (RegTensor<uint16_t> &)vreg_s12, preg_all);
                        Or((RegTensor<uint16_t> &)vreg_s2, (RegTensor<uint16_t> &)vreg_s21,
                           (RegTensor<uint16_t> &)vreg_s22, preg_all);
                        if constexpr (Full) {
                            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                                (__ubuf__ bfloat16_t *)s_ub + (part_id * 4 + 2 + i) * 16 +
                                    (j * 16 + 0) * 128, vreg_s1, 8, preg_all);
                            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                                (__ubuf__ bfloat16_t *)s_ub + (part_id * 4 + 2 + i) * 16 +
                                    (j * 16 + 8) * 128, vreg_s2, 8, preg_all);
                        } else {
                            DataCopy((__ubuf__ bfloat16_t *)s_ub + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 +
                                         j * 16 * 16,
                                     vreg_s1, preg_all);
                            DataCopy((__ubuf__ bfloat16_t *)s_ub + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 +
                                         j * 16 * 16 + 128,
                                     vreg_s2, preg_all);
                        }
                    }
                }
            }
        }
        if constexpr (quarter == 0) {
            __VEC_SCOPE__
            {
                MaskReg preg_all = CreateMask<uint8_t, MaskPattern::ALL>();
                for (uint16_t i = 0; i < 2; i++) {
                    for (uint16_t j = 0; j < 4; j++) {
                        RegTensor<float> vreg_g1, vreg_g2;
                        RegTensor<bfloat16_t> vreg_s1, vreg_s2;
                        RegTensor<float> vreg_s11, vreg_s12, vreg_s21, vreg_s22;
                        RegTensor<float> vreg_s_delta11, vreg_s_delta12, vreg_s_delta21, vreg_s_delta22;
                        DataCopy(vreg_s11,
                                 resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 0);
                        DataCopy(vreg_s12,
                                 resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 64);
                        DataCopy(vreg_s21,
                                 resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 128);
                        DataCopy(vreg_s22,
                                 resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 192);
                        DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g1, (__ubuf__ float *)gamma_ub + j * 16 + 0 +
                                                                             subid * 64 + iter_id * 128);
                        DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g2, (__ubuf__ float *)gamma_ub + j * 16 + 8 +
                                                                             subid * 64 + iter_id * 128);
                        Mul(vreg_s11, vreg_s11, vreg_g1, preg_all);
                        Mul(vreg_s12, vreg_s12, vreg_g1, preg_all);
                        Mul(vreg_s21, vreg_s21, vreg_g2, preg_all);
                        Mul(vreg_s22, vreg_s22, vreg_g2, preg_all);
                        DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta11, vreg_s_delta12,
                                                                   (__ubuf__ float *)s1_delta_ub + i * 64 * 16 +
                                                                       j * 16 * 16);
                        DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta21, vreg_s_delta22,
                                                                   (__ubuf__ float *)s1_delta_ub + i * 64 * 16 +
                                                                       j * 16 * 16 + 128);
                        Add(vreg_s11, vreg_s11, vreg_s_delta11, preg_all);
                        Add(vreg_s12, vreg_s12, vreg_s_delta12, preg_all);
                        Add(vreg_s21, vreg_s21, vreg_s_delta21, preg_all);
                        Add(vreg_s22, vreg_s22, vreg_s_delta22, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 0,
                                 vreg_s11, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 64,
                                 vreg_s12, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 128,
                                 vreg_s21, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 192,
                                 vreg_s22, preg_all);
                        Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_s11, vreg_s11, preg_all);
                        Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_s12, vreg_s12, preg_all);
                        Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_s21, vreg_s21, preg_all);
                        Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_s22, vreg_s22, preg_all);
                        Or((RegTensor<uint16_t> &)vreg_s1, (RegTensor<uint16_t> &)vreg_s11,
                           (RegTensor<uint16_t> &)vreg_s12, preg_all);
                        Or((RegTensor<uint16_t> &)vreg_s2, (RegTensor<uint16_t> &)vreg_s21,
                           (RegTensor<uint16_t> &)vreg_s22, preg_all);
                        if constexpr (Full) {
                            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                                (__ubuf__ bfloat16_t *)s_ub + (part_id * 4 + 0 + i) * 16 +
                                    (j * 16 + 0) * 128, vreg_s1, 8, preg_all);
                            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                                (__ubuf__ bfloat16_t *)s_ub + (part_id * 4 + 0 + i) * 16 +
                                    (j * 16 + 8) * 128, vreg_s2, 8, preg_all);
                        } else {
                            DataCopy((__ubuf__ bfloat16_t *)s_ub + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 +
                                         j * 16 * 16,
                                     vreg_s1, preg_all);
                            DataCopy((__ubuf__ bfloat16_t *)s_ub + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 +
                                         j * 16 * 16 + 128,
                                     vreg_s2, preg_all);
                        }
                    }
                }
            }
        }
        if constexpr (quarter == 1) {
            __VEC_SCOPE__
            {
                MaskReg preg_all = CreateMask<uint8_t, MaskPattern::ALL>();
                for (uint16_t i = 0; i < 2; i++) {
                    for (uint16_t j = 0; j < 4; j++) {
                        RegTensor<float> vreg_g1, vreg_g2;
                        RegTensor<bfloat16_t> vreg_s1, vreg_s2;
                        RegTensor<float> vreg_s11, vreg_s12, vreg_s21, vreg_s22;
                        RegTensor<float> vreg_s_delta11, vreg_s_delta12, vreg_s_delta21, vreg_s_delta22;
                        DataCopy(vreg_s11,
                                 resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 0);
                        DataCopy(vreg_s12,
                                 resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 64);
                        DataCopy(vreg_s21,
                                 resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 128);
                        DataCopy(vreg_s22,
                                 resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 192);
                        DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g1, (__ubuf__ float *)gamma_ub + j * 16 + 0 +
                                                                             subid * 64 + iter_id * 128);
                        DataCopy<float, LoadDist::DIST_E2B_B32>(vreg_g2, (__ubuf__ float *)gamma_ub + j * 16 + 8 +
                                                                             subid * 64 + iter_id * 128);
                        Mul(vreg_s11, vreg_s11, vreg_g1, preg_all);
                        Mul(vreg_s12, vreg_s12, vreg_g1, preg_all);
                        Mul(vreg_s21, vreg_s21, vreg_g2, preg_all);
                        Mul(vreg_s22, vreg_s22, vreg_g2, preg_all);
                        DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta11, vreg_s_delta12,
                                                                   (__ubuf__ float *)s2_delta_ub + i * 64 * 16 +
                                                                       j * 16 * 16);
                        DataCopy<float, LoadDist::DIST_DINTLV_B32>(vreg_s_delta21, vreg_s_delta22,
                                                                   (__ubuf__ float *)s2_delta_ub + i * 64 * 16 +
                                                                       j * 16 * 16 + 128);
                        Add(vreg_s11, vreg_s11, vreg_s_delta11, preg_all);
                        Add(vreg_s12, vreg_s12, vreg_s_delta12, preg_all);
                        Add(vreg_s21, vreg_s21, vreg_s_delta21, preg_all);
                        Add(vreg_s22, vreg_s22, vreg_s_delta22, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 0,
                                 vreg_s11, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 64,
                                 vreg_s12, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 128,
                                 vreg_s21, preg_all);
                        DataCopy(resident + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 + j * 16 * 16 + 192,
                                 vreg_s22, preg_all);
                        Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_s11, vreg_s11, preg_all);
                        Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_s12, vreg_s12, preg_all);
                        Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg_s21, vreg_s21, preg_all);
                        Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)vreg_s22, vreg_s22, preg_all);
                        Or((RegTensor<uint16_t> &)vreg_s1, (RegTensor<uint16_t> &)vreg_s11,
                           (RegTensor<uint16_t> &)vreg_s12, preg_all);
                        Or((RegTensor<uint16_t> &)vreg_s2, (RegTensor<uint16_t> &)vreg_s21,
                           (RegTensor<uint16_t> &)vreg_s22, preg_all);
                        if constexpr (Full) {
                            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                                (__ubuf__ bfloat16_t *)s_ub + (part_id * 4 + 2 + i) * 16 +
                                    (j * 16 + 0) * 128, vreg_s1, 8, preg_all);
                            DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                                (__ubuf__ bfloat16_t *)s_ub + (part_id * 4 + 2 + i) * 16 +
                                    (j * 16 + 8) * 128, vreg_s2, 8, preg_all);
                        } else {
                            DataCopy((__ubuf__ bfloat16_t *)s_ub + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 +
                                         j * 16 * 16,
                                     vreg_s1, preg_all);
                            DataCopy((__ubuf__ bfloat16_t *)s_ub + part_id * 64 * 64 + 1 * 64 * 32 + i * 64 * 16 +
                                         j * 16 * 16 + 128,
                                     vreg_s2, preg_all);
                        }
                    }
                }
            }
        }
    }
};

} // namespace KdaForward::Chunk32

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

    __aicore__ inline void CopyScore(AscendC::LocalTensor<uint8_t> tile, AscendC::LocalTensor<uint8_t> target,
                                     GM_ADDR base, uint64_t row, uint16_t rows, uint32_t slot)
    {
        auto src = tile.ReinterpretCast<bfloat16_t>();
        auto nz = target.ReinterpretCast<bfloat16_t>();
        AscendC::DataCopyParams columns{32, 1, 1, 0};
        AscendC::DataCopy(nz, src, columns);
        AscendC::DataCopy(nz[512], src[16], columns);
        if constexpr (Layout::Unroll == 1) {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(slot);
        }
        if (base && rows) {
            AscendC::GlobalTensor<bfloat16_t> dst;
            dst.SetGlobalBuffer((__gm__ bfloat16_t *)base + row * 32);
            AscendC::DataCopy(dst, src, rows * 32);
        }
    }

    __aicore__ inline void stage_v_corr_l1(Head &head, uint32_t v_kds1, uint32_t v_kds1_ub)
    {
        auto v_kds1_ub_addr = Ub(Layout::addrUB[v_kds1_ub] * 512);
        auto v_kds1_addr = L1b(Layout::addrL1[v_kds1] * 1024 + 16 * 16 * 2 * head.subid);
        CopyNz<16, 128, 1, 16>(v_kds1_ub_addr, v_kds1_addr);
    }

    // EarlyReady signals QD or KI as soon as its transfer completes, before the other operands.
    template <bool EarlyReady = false>
    __aicore__ inline void stage_qplus_kplus(Head &head, uint32_t qd, uint32_t kd, uint32_t kd2, uint32_t qd2,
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
    __aicore__ inline void stage_kminus_kres(Head &head, uint32_t ki, uint32_t kr, uint32_t gamma, uint32_t beta,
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
        CopyNz<16, 128, 1, 0>(Ub(Layout::KiAUb * 512),
                              L1b((Layout::KiAOffset(ki) + head.subid * 4) * 1024));
        CopyNz<32, 128, 1, 0>(ki_ub_addr, ki_addr);
        if constexpr (EarlyReady)
        {
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(ki);
        }
        CopyNz<32, 128, 1, 0>(kr_ub_addr, kr_addr);
        ub_l1_single<1, 128, 4>(gamma_ub_addr, gamma_addr);
        ub_l1_single<1, 32, 4>(beta_ub_addr, beta_addr);
    }

    template <bool Scores>
    __aicore__ inline void stage_masked_qk(Head &head, uint32_t mqk, uint32_t mqk_ub, int block)
    {
        auto mqk_ub_addr = Ub(Layout::addrUB[mqk_ub] * 512);
        auto mqk_addr = L1b(Layout::addrL1[mqk] * 1024 + 32 * 32 * 2 * head.subid);
        const uint64_t row = block * 64ULL + head.subid * 32;
        if constexpr (Scores) {
            CopyScore(mqk_ub_addr, mqk_addr, head.outputs.aqk, head.valueRow + row, head.ValidRows(row, 32), mqk);
        } else {
            ub_l1_single<32, 32, 2>(mqk_ub_addr, mqk_addr);
        }
    }

    __aicore__ inline void stage_out1(Head &head, int block, uint32_t src, uint32_t half)
    {
        head.StoreOutput(Layout::addrUB[src] * 512, block, half);
    }

    template <bool Scores>
    __aicore__ inline void stage_tril_inv_l1(Head &head, uint32_t mm, uint32_t m_ub, int block)
    {
        auto m_ub_addr = Ub(Layout::addrUB[m_ub] * 512);
        auto mm_addr = L1b(Layout::addrL1[mm] * 1024 + 32 * 32 * 2 * head.subid);
        const uint64_t row = block * 64ULL + head.subid * 32;
        if constexpr (Scores) {
            CopyScore(m_ub_addr, mm_addr, head.outputs.akk, head.valueRow + row, head.ValidRows(row, 32), mm);
        } else {
            ub_l1_single<32, 32, 2>(m_ub_addr, mm_addr);
        }
    }

    __aicore__ inline void StoreSnapshot(Head &head, uint64_t chunk, AscendC::LocalTensor<bfloat16_t> nd)
    {
        if (chunk * 32 < head.length) {
            const uint64_t index = head.stateIndex + chunk * head.headCount;
            AscendC::GlobalTensor<bfloat16_t> dstH;
            dstH.SetGlobalBuffer((__gm__ bfloat16_t *)head.outputs.h + index * 128 * 128 + head.subid * 64 * 128);
            AscendC::DataCopy(dstH, nd, 64 * 128);
        }
    }

    // Only the first state read of a head can use the zero-initialized resident buffer.
    template <bool Full, int Slot, bool Initial>
    __aicore__ inline void stage_s1(Head &head, int step, uint32_t dst, uint32_t src, int half)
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
        if constexpr (Full) {
            // Snapshot is produced in ND during FP32 -> BF16 packing. Gather columns only on chip.
            auto nd = state.template ReinterpretCast<bfloat16_t>();
            auto nz = target.template ReinterpretCast<bfloat16_t>();
            const uint64_t chunk = 2ULL * (Layout::Unroll * step + (Layout::Unroll == 2 ? Slot : 0)) + half;
            // H1U2: FIX reuses the upper 8 KiB of s2_ub_h1 for KDS once L1 is ready.
            // Finish the snapshot first. Keep the staggered H2U1 writes unchanged.
            const bool gmFirst = (Layout::Unroll == 2 && Slot == 1 && half == 1) ||
                                 (Layout::Unroll == 1 && head.subid == 1);
            if (gmFirst) {
                StoreSnapshot(head, chunk, nd);
            }
            AscendC::DataCopyParams stripe{64, 1, 7, 0};
            for (int col = 0; col < 8; ++col) {
                AscendC::DataCopy(nz[col * 128 * 16], nd[col * 16], stripe);
            }
            syncCV.SetIntraBlock<MTE3toMTE1_L1Ready>(dst);
            if (!gmFirst) {
                StoreSnapshot(head, chunk, nd);
            }
        } else {
            CopyNz<64, 128, 0, 64>(state, target);
        }
    }
};
} // namespace KdaForward::Chunk32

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
    __aicore__ inline void stage_prepare_g(Head &head, int loop_id, uint32_t gamma1_pre_ub, uint32_t beta1_ub,
                                         uint32_t qn1_ub, uint32_t kn1_ub)
    {
        auto gamma_ub_addr = Ptr(gamma1_pre_ub);
        auto beta_ub_addr = Ptr(beta1_ub);
        auto qq2_ub_addr = Ptr(qn1_ub);
        auto kk2_ub_addr = Ptr(kn1_ub);
        head.template stage_prepare_g_compute<Full, Slot>(loop_id, gamma_ub_addr, beta_ub_addr, qq2_ub_addr, kk2_ub_addr);
    }

    // Partial and final update the first and second 64-column state parts.
    // Half selects the 32-token chunk. Quarter optionally selects 32 columns.
    template <bool Full, int Half, int Quarter = 2>
    __aicore__ inline void stage_iter_partial(Head &head, uint32_t state, uint32_t delta0, uint32_t delta1, uint32_t gamma)
    {
        head.template stage_iter_half<Full, 0, Half, Quarter>(Ptr(state), Ptr(delta0), Ptr(delta1), Ptr(gamma));
    }

    template <bool Full, int Half, int Quarter = 2>
    __aicore__ inline void stage_iter_final(Head &head, uint32_t state, uint32_t delta0, uint32_t delta1, uint32_t gamma)
    {
        head.template stage_iter_half<Full, 1, Half, Quarter>(Ptr(state), Ptr(delta0), Ptr(delta1), Ptr(gamma));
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

    template <bool Scores>
    __aicore__ inline void stage_tril(Head &head, uint32_t mqk_ub, uint32_t l_ub, uint32_t kdki_ub, uint32_t qdki_ub,
                                    uint32_t beta2_ub)
    {
        auto mqk_ub_addr = Ptr(mqk_ub);
        auto l_ub_addr = Ptr(l_ub);
        auto kdki_ub_addr = Ptr(kdki_ub);
        auto qdki_ub_addr = Ptr(qdki_ub);
        auto beta_ub_addr = Ptr(beta2_ub);
        head.stage_tril(mqk_ub_addr, l_ub_addr, kdki_ub_addr, qdki_ub_addr, beta_ub_addr);
        if constexpr (Scores) {
            PackScore(mqk_ub_addr);
        }
    }

    template <bool Full, int Slot>
    __aicore__ inline void stage_prepare_qplus_kplus_kminus_kres(Head &head, uint32_t qd_ub, uint32_t kd_ub, uint32_t kd2_ub,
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
        auto kiFirst = (__ubuf__ void *)Ub(Layout::KiAUb * 512).GetPhyAddr();
        auto kOdd = Ptr(kn_ub);
        head.template stage_prepare_qplus_kplus_kminus_kres<Full, Slot>(qd_ub_addr, qd2_ub_addr, kd_ub_addr, kd2_ub_addr, ki_ub_addr,
                                                  kr_ub_addr, gamma_ub_addr, kiFirst, Ptr(qn_ub), kOdd);
    }

    template <int Slot, int Half>
    __aicore__ inline void stage_v_corr(Head &head, uint32_t v_kds1_ub, uint32_t kds1_ub, uint32_t beta2_ub)
    {
        auto beta_ub_addr = Ptr(beta2_ub);
        auto kds_ub_addr = Ptr(kds1_ub);
        auto v_kds_ub_addr = Ptr(v_kds1_ub);
        head.template stage_v_corr<Slot, Half>(v_kds_ub_addr, kds_ub_addr, beta_ub_addr);
    }
};
} // namespace KdaForward::Chunk32
