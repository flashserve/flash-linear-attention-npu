#pragma once

namespace KdaForward::Chunk32
{
template <class Layout> class ResidentHead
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
                DataCopy(output + i * 128, packed, all);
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
        outputs = exports;
        valueRow = flat * td->seqLen + start;
        queryRow = qHead * td->seqLen + start;
        headCount = hv;
        stateIndex = chunkBegin * hv + head;
        saveBeta = td->exportSavedValues;
        saveQuery = saveBeta && head % td->qkGroup == 0;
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
    template <uint32_t id> __aicore__ inline void Prefetch(uint32_t step)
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

    template <uint32_t id>
    __aicore__ inline void vec_prepare_g3(uint32_t step, __ubuf__ void *gamma_ub, __ubuf__ void *beta_ub,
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
                    DataCopy((__ubuf__ float *)q_ub[id] + i * 128 + offset_id * 16 * 64, vreg_qq1, preg_all);
                    DataCopy((__ubuf__ float *)q_ub[id] + i * 128 + offset_id * 16 * 64 + 64, vreg_qq3, preg_all);
                    DataCopy((__ubuf__ float *)qq2_ub + i * 128 + offset_id * 16 * 64, vreg_qq2, preg_all);
                    DataCopy((__ubuf__ float *)qq2_ub + i * 128 + offset_id * 16 * 64 + 64, vreg_qq4, preg_all);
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
                    DataCopy((__ubuf__ float *)q_ub[id] + i * 128 + offset_id * 16 * 64, vreg_qq1, preg_all);
                    DataCopy((__ubuf__ float *)q_ub[id] + i * 128 + offset_id * 16 * 64 + 64, vreg_qq3, preg_all);
                    DataCopy((__ubuf__ float *)qq2_ub + i * 128 + offset_id * 16 * 64, vreg_qq2, preg_all);
                    DataCopy((__ubuf__ float *)qq2_ub + i * 128 + offset_id * 16 * 64 + 64, vreg_qq4, preg_all);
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
                    DataCopy((__ubuf__ float *)b_ub[id], vreg_bb, preg_all);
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
    template <uint32_t id>
    __aicore__ inline void vec_prepare_qdkd_kikr(__ubuf__ void *qd_ub, __ubuf__ void *qd2_ub, __ubuf__ void *kd_ub,
                                                 __ubuf__ void *kd2_ub, __ubuf__ void *ki_ub, __ubuf__ void *kr_ub,
                                                 __ubuf__ void *gamma_ub, __ubuf__ void *qOdd, __ubuf__ void *kOdd)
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
                DataCopy(queryAEven, (__ubuf__ float *)q_ub[id] + i * 64);
                DataCopy(queryAOdd, (__ubuf__ float *)qOdd + i * 64);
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
                DataCopy(queryBEven, (__ubuf__ float *)q_ub[id] + (i + 16) * 64);
                DataCopy(queryBOdd, (__ubuf__ float *)qOdd + (i + 16) * 64);
                DataCopy<float, LoadDist::DIST_BRC_B32>(queryBNorm, (__ubuf__ float *)tmp_ub[id] + 0 + (i + 16));
                Mul(queryBEven, queryBEven, queryBNorm, preg_all);
                Mul(queryBOdd, queryBOdd, queryBNorm, preg_all);
                // Reuse consumed odd channels for normalized ND rows before applying the gates.
                if (saveQuery) {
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
                Mul(resAEven, resAEven, vreg_gamma_exp2, preg_all);
                Mul(resAOdd, resAOdd, vreg_gamma_exp3, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)minusAEven, minusAEven, preg_all);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)minusAOdd, minusAOdd, preg_all);
                Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)minusAEven,
                   (RegTensor<uint16_t> &)minusAOdd, preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)ki_ub + i * 16, packed, 33, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)resAEven, resAEven, preg_all);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)resAOdd, resAOdd, preg_all);
                Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)resAEven, (RegTensor<uint16_t> &)resAOdd,
                   preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)kr_ub + i * 16, packed, 33, preg_all);
                DataCopy((__ubuf__ bfloat16_t *)k_ub[id] + i * 128, packed, preg_all);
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
                DataCopy((__ubuf__ bfloat16_t *)k_ub[id] + (i + 16) * 128, packed, preg_all);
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
                DataCopy((__ubuf__ bfloat16_t *)q_ub[id] + i * 128, packed, preg_all);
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
                DataCopy((__ubuf__ bfloat16_t *)q_ub[id] + (i + 16) * 128, packed, preg_all);
                Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)queryBEven, queryBEven, preg_all);
                Cast<bfloat16_t, float, f2bfOne>((RegTensor<bfloat16_t> &)queryBOdd, queryBOdd, preg_all);
                Or((RegTensor<uint16_t> &)packed, (RegTensor<uint16_t> &)queryBEven,
                   (RegTensor<uint16_t> &)queryBOdd, preg_all);
                DataCopy<bfloat16_t, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                    (__ubuf__ bfloat16_t *)qd2_ub + i * 16, packed, 17, preg_all);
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
        const uint32_t rows = ValidRows(prepareRow, 32);
        if (rows) {
            const uint64_t vRow = valueRow + prepareRow;
            const uint64_t qRow = queryRow + prepareRow;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(4);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(4);
            StoreRows<float>(outputs.gk, vRow * 128, g_ub[id], rows * 128);
            StoreRows<bfloat16_t>(outputs.qg, vRow * 128, q_ub[id], rows * 128);
            StoreRows<bfloat16_t>(outputs.kg, vRow * 128, k_ub[id], rows * 128);
            if (saveBeta) {
                StoreRows<float>(outputs.betaEff, vRow, b_ub[id], rows);
            }
            if (saveQuery) {
                StoreRows<bfloat16_t>(outputs.qHat, qRow * 128, qOdd, rows * 128);
                StoreRows<bfloat16_t>(outputs.kHat, qRow * 128, kOdd, rows * 128);
                StoreRows<float>(outputs.qRstd, qRow, tmp_ub[id], rows);
                StoreRows<float>(outputs.kRstd, qRow, (__ubuf__ float *)tmp_ub[id] + 64, rows);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(4);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(id);
    }
    __aicore__ inline void vec_tril(__ubuf__ void *mqk_ub, __ubuf__ void *l_ub, __ubuf__ void *kdki_ub,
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
                    Mul(vreg_kk2, vreg_kk2, vreg_beta2, preg_all);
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
                DataCopy(vreg_kkk1, (__ubuf__ float *)kdki_ub + i * 16 * 16 + j * 16 * 8);
                DataCopy(vreg_kkk2, (__ubuf__ float *)kdki_ub + i * 16 * 16 + j * 16 * 8 + 16 * 4);
                DataCopy(vreg_qk1, (__ubuf__ float *)qdki_ub + i * 16 * 16 * 3 + j * 16 * 8);
                DataCopy(vreg_qk2, (__ubuf__ float *)qdki_ub + i * 16 * 16 * 3 + j * 16 * 8 + 16 * 4);
                DataCopy(vreg_qk3, (__ubuf__ float *)qdki_ub + i * 16 * 16 * 1 + j * 16 * 8);
                DataCopy(vreg_qk4, (__ubuf__ float *)qdki_ub + i * 16 * 16 * 1 + j * 16 * 8 + 16 * 4);
                Muls(vreg_kkk1, vreg_kkk1, (float)-1.0, preg_all);
                Muls(vreg_kkk2, vreg_kkk2, (float)-1.0, preg_all);
                Mul(vreg_kk1, vreg_kk1, vreg_beta1, preg_all);
                Mul(vreg_kk2, vreg_kk2, vreg_beta2, preg_all);
                Mul(vreg_kkk1, vreg_kkk1, vreg_beta1, preg_all);
                Mul(vreg_kkk2, vreg_kkk2, vreg_beta2, preg_all);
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
    __aicore__ inline void vec_tril_cast(__ubuf__ void *m_ub, __ubuf__ void *l_ub)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> vreg1, vreg2, vreg3, vreg4;
            RegTensor<bfloat16_t> vreg0;
            MaskReg preg_all = CreateMask<uint16_t, MaskPattern::ALL>();
            Duplicate(vreg0, (uint16_t)0);
            DataCopy(vreg1, (__ubuf__ float *)l_ub + 16 * 16 + 0 * 16 * 4);
            DataCopy(vreg2, (__ubuf__ float *)l_ub + 16 * 16 + 1 * 16 * 4);
            DataCopy(vreg3, (__ubuf__ float *)l_ub + 16 * 16 + 2 * 16 * 4);
            DataCopy(vreg4, (__ubuf__ float *)l_ub + 16 * 16 + 3 * 16 * 4);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg1, vreg1, preg_all);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg2, vreg2, preg_all);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg3, vreg3, preg_all);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg4, vreg4, preg_all);
            DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                (__ubuf__ uint32_t *)((__ubuf__ bfloat16_t *)m_ub + 16 * 16 + 0 * 16 * 4),
                (RegTensor<uint32_t> &)vreg1, preg_all);
            DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                (__ubuf__ uint32_t *)((__ubuf__ bfloat16_t *)m_ub + 16 * 16 + 1 * 16 * 4),
                (RegTensor<uint32_t> &)vreg2, preg_all);
            DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                (__ubuf__ uint32_t *)((__ubuf__ bfloat16_t *)m_ub + 16 * 16 + 2 * 16 * 4),
                (RegTensor<uint32_t> &)vreg3, preg_all);
            DataCopy<uint32_t, StoreDist::DIST_PACK_B32>(
                (__ubuf__ uint32_t *)((__ubuf__ bfloat16_t *)m_ub + 16 * 16 + 3 * 16 * 4),
                (RegTensor<uint32_t> &)vreg4, preg_all);
            DataCopy((__ubuf__ bfloat16_t *)m_ub + 16 * 16 * 2 + 0 * 16 * 8, vreg0, preg_all);
            DataCopy((__ubuf__ bfloat16_t *)m_ub + 16 * 16 * 2 + 1 * 16 * 8, vreg0, preg_all);
        }
    }
    __aicore__ inline void vec_tril_inv(__ubuf__ void *m_ub, __ubuf__ void *l_ub)
    {
        __ubuf__ float *l_ub1 = (__ubuf__ float *)l_ub + 16 * 1;
        __ubuf__ float *l_ub2 = (__ubuf__ float *)l_ub + 16 * 2;
        __ubuf__ float *l_ub3 = (__ubuf__ float *)l_ub + 16 * 3;
        __ubuf__ float *l_ub4 = (__ubuf__ float *)l_ub + 16 * 4;
        __ubuf__ float *id_ub1 = (__ubuf__ float *)identity + 16 * 0;
        __ubuf__ float *id_ub2 = (__ubuf__ float *)identity + 16 * 1;
        __ubuf__ float *id_ub3 = (__ubuf__ float *)identity + 16 * 2;
        __ubuf__ float *id_ub4 = (__ubuf__ float *)identity + 16 * 3;
        __ubuf__ uint32_t *m_ub1 = (__ubuf__ uint32_t *)m_ub;
        __VEC_SCOPE__
        {
            MaskReg preg_val = CreateMask<uint32_t, MaskPattern::Q>();
            RegTensor<float> vreg1, vreg2, vreg3, vreg4, vreg5, vreg6, vreg7, vreg8, vreg9, vreg10, vreg11, vreg12,
                vreg13, vreg14, vreg15, vreg16;
            RegTensor<float> vreg_s1, vreg_s2, vreg_s3, vreg_s4;
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg1, id_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg2, id_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg3, id_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg4, id_ub4, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg5, id_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg6, id_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg7, id_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg8, id_ub4, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg9, id_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg10, id_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg11, id_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg12, id_ub4, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg13, id_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg14, id_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg15, id_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_NORM>(vreg16, id_ub4, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, 4 * 16);
            Mul(vreg_s1, vreg1, vreg_s1, preg_val);
            Mul(vreg_s2, vreg1, vreg_s2, preg_val);
            Mul(vreg_s3, vreg1, vreg_s3, preg_val);
            Mul(vreg_s4, vreg1, vreg_s4, preg_val);
            Sub(vreg2, vreg2, vreg_s1, preg_val);
            Sub(vreg3, vreg3, vreg_s2, preg_val);
            Sub(vreg4, vreg4, vreg_s3, preg_val);
            Sub(vreg5, vreg5, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, 4 * 16);
            Mul(vreg_s1, vreg1, vreg_s1, preg_val);
            Mul(vreg_s2, vreg1, vreg_s2, preg_val);
            Mul(vreg_s3, vreg1, vreg_s3, preg_val);
            Mul(vreg_s4, vreg1, vreg_s4, preg_val);
            Sub(vreg6, vreg6, vreg_s1, preg_val);
            Sub(vreg7, vreg7, vreg_s2, preg_val);
            Sub(vreg8, vreg8, vreg_s3, preg_val);
            Sub(vreg9, vreg9, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8 + 1) * 16 + 1);
            Mul(vreg_s1, vreg1, vreg_s1, preg_val);
            Mul(vreg_s2, vreg1, vreg_s2, preg_val);
            Mul(vreg_s3, vreg1, vreg_s3, preg_val);
            Mul(vreg_s4, vreg1, vreg_s4, preg_val);
            Sub(vreg10, vreg10, vreg_s1, preg_val);
            Sub(vreg11, vreg11, vreg_s2, preg_val);
            Sub(vreg12, vreg12, vreg_s3, preg_val);
            Sub(vreg13, vreg13, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-12 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-12 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-12 + 1) * 16 + 1);
            Mul(vreg_s1, vreg1, vreg_s1, preg_val);
            Mul(vreg_s2, vreg1, vreg_s2, preg_val);
            Mul(vreg_s3, vreg1, vreg_s3, preg_val);
            Sub(vreg14, vreg14, vreg_s1, preg_val);
            Sub(vreg15, vreg15, vreg_s2, preg_val);
            Sub(vreg16, vreg16, vreg_s3, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg1, vreg1, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg1,
                                                                             8, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, 4 * 16);
            Mul(vreg_s1, vreg2, vreg_s1, preg_val);
            Mul(vreg_s2, vreg2, vreg_s2, preg_val);
            Mul(vreg_s3, vreg2, vreg_s3, preg_val);
            Mul(vreg_s4, vreg2, vreg_s4, preg_val);
            Sub(vreg3, vreg3, vreg_s1, preg_val);
            Sub(vreg4, vreg4, vreg_s2, preg_val);
            Sub(vreg5, vreg5, vreg_s3, preg_val);
            Sub(vreg6, vreg6, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, 4 * 16);
            Mul(vreg_s1, vreg2, vreg_s1, preg_val);
            Mul(vreg_s2, vreg2, vreg_s2, preg_val);
            Mul(vreg_s3, vreg2, vreg_s3, preg_val);
            Mul(vreg_s4, vreg2, vreg_s4, preg_val);
            Sub(vreg7, vreg7, vreg_s1, preg_val);
            Sub(vreg8, vreg8, vreg_s2, preg_val);
            Sub(vreg9, vreg9, vreg_s3, preg_val);
            Sub(vreg10, vreg10, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8 + 1) * 16 + 1);
            Mul(vreg_s1, vreg2, vreg_s1, preg_val);
            Mul(vreg_s2, vreg2, vreg_s2, preg_val);
            Mul(vreg_s3, vreg2, vreg_s3, preg_val);
            Mul(vreg_s4, vreg2, vreg_s4, preg_val);
            Sub(vreg11, vreg11, vreg_s1, preg_val);
            Sub(vreg12, vreg12, vreg_s2, preg_val);
            Sub(vreg13, vreg13, vreg_s3, preg_val);
            Sub(vreg14, vreg14, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-12 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-12 + 1) * 16 + 1);
            Mul(vreg_s1, vreg2, vreg_s1, preg_val);
            Mul(vreg_s2, vreg2, vreg_s2, preg_val);
            Sub(vreg15, vreg15, vreg_s1, preg_val);
            Sub(vreg16, vreg16, vreg_s2, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg2, vreg2, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg2,
                                                                             8, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, 4 * 16);
            Mul(vreg_s1, vreg3, vreg_s1, preg_val);
            Mul(vreg_s2, vreg3, vreg_s2, preg_val);
            Mul(vreg_s3, vreg3, vreg_s3, preg_val);
            Mul(vreg_s4, vreg3, vreg_s4, preg_val);
            Sub(vreg4, vreg4, vreg_s1, preg_val);
            Sub(vreg5, vreg5, vreg_s2, preg_val);
            Sub(vreg6, vreg6, vreg_s3, preg_val);
            Sub(vreg7, vreg7, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, 4 * 16);
            Mul(vreg_s1, vreg3, vreg_s1, preg_val);
            Mul(vreg_s2, vreg3, vreg_s2, preg_val);
            Mul(vreg_s3, vreg3, vreg_s3, preg_val);
            Mul(vreg_s4, vreg3, vreg_s4, preg_val);
            Sub(vreg8, vreg8, vreg_s1, preg_val);
            Sub(vreg9, vreg9, vreg_s2, preg_val);
            Sub(vreg10, vreg10, vreg_s3, preg_val);
            Sub(vreg11, vreg11, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8 + 1) * 16 + 1);
            Mul(vreg_s1, vreg3, vreg_s1, preg_val);
            Mul(vreg_s2, vreg3, vreg_s2, preg_val);
            Mul(vreg_s3, vreg3, vreg_s3, preg_val);
            Mul(vreg_s4, vreg3, vreg_s4, preg_val);
            Sub(vreg12, vreg12, vreg_s1, preg_val);
            Sub(vreg13, vreg13, vreg_s2, preg_val);
            Sub(vreg14, vreg14, vreg_s3, preg_val);
            Sub(vreg15, vreg15, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-12 + 1) * 16 + 1);
            Mul(vreg_s1, vreg3, vreg_s1, preg_val);
            Sub(vreg16, vreg16, vreg_s1, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg3, vreg3, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg3,
                                                                             8, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, 4 * 16);
            Mul(vreg_s1, vreg4, vreg_s1, preg_val);
            Mul(vreg_s2, vreg4, vreg_s2, preg_val);
            Mul(vreg_s3, vreg4, vreg_s3, preg_val);
            Mul(vreg_s4, vreg4, vreg_s4, preg_val);
            Sub(vreg5, vreg5, vreg_s1, preg_val);
            Sub(vreg6, vreg6, vreg_s2, preg_val);
            Sub(vreg7, vreg7, vreg_s3, preg_val);
            Sub(vreg8, vreg8, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, 4 * 16);
            Mul(vreg_s1, vreg4, vreg_s1, preg_val);
            Mul(vreg_s2, vreg4, vreg_s2, preg_val);
            Mul(vreg_s3, vreg4, vreg_s3, preg_val);
            Mul(vreg_s4, vreg4, vreg_s4, preg_val);
            Sub(vreg9, vreg9, vreg_s1, preg_val);
            Sub(vreg10, vreg10, vreg_s2, preg_val);
            Sub(vreg11, vreg11, vreg_s3, preg_val);
            Sub(vreg12, vreg12, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-8 + 1) * 16 + 1);
            Mul(vreg_s1, vreg4, vreg_s1, preg_val);
            Mul(vreg_s2, vreg4, vreg_s2, preg_val);
            Mul(vreg_s3, vreg4, vreg_s3, preg_val);
            Mul(vreg_s4, vreg4, vreg_s4, preg_val);
            Sub(vreg13, vreg13, vreg_s1, preg_val);
            Sub(vreg14, vreg14, vreg_s2, preg_val);
            Sub(vreg15, vreg15, vreg_s3, preg_val);
            Sub(vreg16, vreg16, vreg_s4, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg4, vreg4, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg4,
                                                                             8, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, 4 * 16);
            Mul(vreg_s1, vreg5, vreg_s1, preg_val);
            Mul(vreg_s2, vreg5, vreg_s2, preg_val);
            Mul(vreg_s3, vreg5, vreg_s3, preg_val);
            Mul(vreg_s4, vreg5, vreg_s4, preg_val);
            Sub(vreg6, vreg6, vreg_s1, preg_val);
            Sub(vreg7, vreg7, vreg_s2, preg_val);
            Sub(vreg8, vreg8, vreg_s3, preg_val);
            Sub(vreg9, vreg9, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4 + 1) * 16 + 1);
            Mul(vreg_s1, vreg5, vreg_s1, preg_val);
            Mul(vreg_s2, vreg5, vreg_s2, preg_val);
            Mul(vreg_s3, vreg5, vreg_s3, preg_val);
            Mul(vreg_s4, vreg5, vreg_s4, preg_val);
            Sub(vreg10, vreg10, vreg_s1, preg_val);
            Sub(vreg11, vreg11, vreg_s2, preg_val);
            Sub(vreg12, vreg12, vreg_s3, preg_val);
            Sub(vreg13, vreg13, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-8 + 1) * 16 + 1);
            Mul(vreg_s1, vreg5, vreg_s1, preg_val);
            Mul(vreg_s2, vreg5, vreg_s2, preg_val);
            Mul(vreg_s3, vreg5, vreg_s3, preg_val);
            Sub(vreg14, vreg14, vreg_s1, preg_val);
            Sub(vreg15, vreg15, vreg_s2, preg_val);
            Sub(vreg16, vreg16, vreg_s3, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg5, vreg5, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg5,
                                                                             8, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, 4 * 16);
            Mul(vreg_s1, vreg6, vreg_s1, preg_val);
            Mul(vreg_s2, vreg6, vreg_s2, preg_val);
            Mul(vreg_s3, vreg6, vreg_s3, preg_val);
            Mul(vreg_s4, vreg6, vreg_s4, preg_val);
            Sub(vreg7, vreg7, vreg_s1, preg_val);
            Sub(vreg8, vreg8, vreg_s2, preg_val);
            Sub(vreg9, vreg9, vreg_s3, preg_val);
            Sub(vreg10, vreg10, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4 + 1) * 16 + 1);
            Mul(vreg_s1, vreg6, vreg_s1, preg_val);
            Mul(vreg_s2, vreg6, vreg_s2, preg_val);
            Mul(vreg_s3, vreg6, vreg_s3, preg_val);
            Mul(vreg_s4, vreg6, vreg_s4, preg_val);
            Sub(vreg11, vreg11, vreg_s1, preg_val);
            Sub(vreg12, vreg12, vreg_s2, preg_val);
            Sub(vreg13, vreg13, vreg_s3, preg_val);
            Sub(vreg14, vreg14, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-8 + 1) * 16 + 1);
            Mul(vreg_s1, vreg6, vreg_s1, preg_val);
            Mul(vreg_s2, vreg6, vreg_s2, preg_val);
            Sub(vreg15, vreg15, vreg_s1, preg_val);
            Sub(vreg16, vreg16, vreg_s2, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg6, vreg6, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg6,
                                                                             8, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, 4 * 16);
            Mul(vreg_s1, vreg7, vreg_s1, preg_val);
            Mul(vreg_s2, vreg7, vreg_s2, preg_val);
            Mul(vreg_s3, vreg7, vreg_s3, preg_val);
            Mul(vreg_s4, vreg7, vreg_s4, preg_val);
            Sub(vreg8, vreg8, vreg_s1, preg_val);
            Sub(vreg9, vreg9, vreg_s2, preg_val);
            Sub(vreg10, vreg10, vreg_s3, preg_val);
            Sub(vreg11, vreg11, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4 + 1) * 16 + 1);
            Mul(vreg_s1, vreg7, vreg_s1, preg_val);
            Mul(vreg_s2, vreg7, vreg_s2, preg_val);
            Mul(vreg_s3, vreg7, vreg_s3, preg_val);
            Mul(vreg_s4, vreg7, vreg_s4, preg_val);
            Sub(vreg12, vreg12, vreg_s1, preg_val);
            Sub(vreg13, vreg13, vreg_s2, preg_val);
            Sub(vreg14, vreg14, vreg_s3, preg_val);
            Sub(vreg15, vreg15, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-8 + 1) * 16 + 1);
            Mul(vreg_s1, vreg7, vreg_s1, preg_val);
            Sub(vreg16, vreg16, vreg_s1, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg7, vreg7, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg7,
                                                                             8, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, 4 * 16);
            Mul(vreg_s1, vreg8, vreg_s1, preg_val);
            Mul(vreg_s2, vreg8, vreg_s2, preg_val);
            Mul(vreg_s3, vreg8, vreg_s3, preg_val);
            Mul(vreg_s4, vreg8, vreg_s4, preg_val);
            Sub(vreg9, vreg9, vreg_s1, preg_val);
            Sub(vreg10, vreg10, vreg_s2, preg_val);
            Sub(vreg11, vreg11, vreg_s3, preg_val);
            Sub(vreg12, vreg12, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (-4 + 1) * 16 + 1);
            Mul(vreg_s1, vreg8, vreg_s1, preg_val);
            Mul(vreg_s2, vreg8, vreg_s2, preg_val);
            Mul(vreg_s3, vreg8, vreg_s3, preg_val);
            Mul(vreg_s4, vreg8, vreg_s4, preg_val);
            Sub(vreg13, vreg13, vreg_s1, preg_val);
            Sub(vreg14, vreg14, vreg_s2, preg_val);
            Sub(vreg15, vreg15, vreg_s3, preg_val);
            Sub(vreg16, vreg16, vreg_s4, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg8, vreg8, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg8,
                                                                             8, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0 + 1) * 16 + 1);
            Mul(vreg_s1, vreg9, vreg_s1, preg_val);
            Mul(vreg_s2, vreg9, vreg_s2, preg_val);
            Mul(vreg_s3, vreg9, vreg_s3, preg_val);
            Mul(vreg_s4, vreg9, vreg_s4, preg_val);
            Sub(vreg10, vreg10, vreg_s1, preg_val);
            Sub(vreg11, vreg11, vreg_s2, preg_val);
            Sub(vreg12, vreg12, vreg_s3, preg_val);
            Sub(vreg13, vreg13, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (-4 + 1) * 16 + 1);
            Mul(vreg_s1, vreg9, vreg_s1, preg_val);
            Mul(vreg_s2, vreg9, vreg_s2, preg_val);
            Mul(vreg_s3, vreg9, vreg_s3, preg_val);
            Sub(vreg14, vreg14, vreg_s1, preg_val);
            Sub(vreg15, vreg15, vreg_s2, preg_val);
            Sub(vreg16, vreg16, vreg_s3, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg9, vreg9, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg9,
                                                                             8, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0 + 1) * 16 + 1);
            Mul(vreg_s1, vreg10, vreg_s1, preg_val);
            Mul(vreg_s2, vreg10, vreg_s2, preg_val);
            Mul(vreg_s3, vreg10, vreg_s3, preg_val);
            Mul(vreg_s4, vreg10, vreg_s4, preg_val);
            Sub(vreg11, vreg11, vreg_s1, preg_val);
            Sub(vreg12, vreg12, vreg_s2, preg_val);
            Sub(vreg13, vreg13, vreg_s3, preg_val);
            Sub(vreg14, vreg14, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (-4 + 1) * 16 + 1);
            Mul(vreg_s1, vreg10, vreg_s1, preg_val);
            Mul(vreg_s2, vreg10, vreg_s2, preg_val);
            Sub(vreg15, vreg15, vreg_s1, preg_val);
            Sub(vreg16, vreg16, vreg_s2, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg10, vreg10, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg10,
                                                                             8, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, 4 * 16);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0 + 1) * 16 + 1);
            Mul(vreg_s1, vreg11, vreg_s1, preg_val);
            Mul(vreg_s2, vreg11, vreg_s2, preg_val);
            Mul(vreg_s3, vreg11, vreg_s3, preg_val);
            Mul(vreg_s4, vreg11, vreg_s4, preg_val);
            Sub(vreg12, vreg12, vreg_s1, preg_val);
            Sub(vreg13, vreg13, vreg_s2, preg_val);
            Sub(vreg14, vreg14, vreg_s3, preg_val);
            Sub(vreg15, vreg15, vreg_s4, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (-4 + 1) * 16 + 1);
            Mul(vreg_s1, vreg11, vreg_s1, preg_val);
            Sub(vreg16, vreg16, vreg_s1, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg11, vreg11, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg11,
                                                                             8, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s4, l_ub4, (0 + 1) * 16 + 1);
            Mul(vreg_s1, vreg12, vreg_s1, preg_val);
            Mul(vreg_s2, vreg12, vreg_s2, preg_val);
            Mul(vreg_s3, vreg12, vreg_s3, preg_val);
            Mul(vreg_s4, vreg12, vreg_s4, preg_val);
            Sub(vreg13, vreg13, vreg_s1, preg_val);
            Sub(vreg14, vreg14, vreg_s2, preg_val);
            Sub(vreg15, vreg15, vreg_s3, preg_val);
            Sub(vreg16, vreg16, vreg_s4, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg12, vreg12, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg12,
                                                                             8, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s3, l_ub3, (0 + 1) * 16 + 1);
            Mul(vreg_s1, vreg13, vreg_s1, preg_val);
            Mul(vreg_s2, vreg13, vreg_s2, preg_val);
            Mul(vreg_s3, vreg13, vreg_s3, preg_val);
            Sub(vreg14, vreg14, vreg_s1, preg_val);
            Sub(vreg15, vreg15, vreg_s2, preg_val);
            Sub(vreg16, vreg16, vreg_s3, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg13, vreg13, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg13,
                                                                             8, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0 + 1) * 16 + 1);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s2, l_ub2, (0 + 1) * 16 + 1);
            Mul(vreg_s1, vreg14, vreg_s1, preg_val);
            Mul(vreg_s2, vreg14, vreg_s2, preg_val);
            Sub(vreg15, vreg15, vreg_s1, preg_val);
            Sub(vreg16, vreg16, vreg_s2, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg14, vreg14, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg14,
                                                                             8, preg_val);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                    AscendC::Reg::LoadDist::DIST_BRC_B32>(vreg_s1, l_ub1, (0 + 1) * 16 + 1);
            Mul(vreg_s1, vreg15, vreg_s1, preg_val);
            Sub(vreg16, vreg16, vreg_s1, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg15, vreg15, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg15,
                                                                             8, preg_val);
            Cast<bfloat16_t, float, f2bfZero>((RegTensor<bfloat16_t> &)vreg16, vreg16, preg_val);
            AscendC::Reg::StoreAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::Reg::StoreDist::DIST_PACK_B32>(m_ub1, (RegTensor<uint32_t> &)vreg16,
                                                                             8, preg_val);
        }
    }
    template <uint16_t slot> __aicore__ inline void load_v(uint32_t chunk)
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot + 2);
        const uint64_t row = 32ULL * chunk + 16 * subid;
        validV[slot] = ValidRows(row, 16);
        LoadRows<bfloat16_t>(v_ub[slot], v_gm, row, validV[slot], vStride);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slot + 2);
    }
    template <uint16_t unroll_id, uint16_t iter_id>
    __aicore__ inline void vec_v_kds(__ubuf__ void *v_kds_ub, __ubuf__ void *kds_ub, __ubuf__ void *beta_ub)
    {
        uint16_t vid = iter_id;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(vid + 2);
        ZeroRows(v_ub[vid], validV[vid], 16);
        __VEC_SCOPE__
        {
            MaskReg preg_all = CreateMask<uint8_t, MaskPattern::ALL>();
            for (uint16_t i = 0; i < 8; i++) {
                RegTensor<bfloat16_t> vreg_v1, vreg_v2, vreg_kds1, vreg_kds2, vreg_v_kds1, vreg_v_kds2;
                DataCopy(vreg_kds1, (__ubuf__ bfloat16_t *)kds_ub + i * 256 + 0);
                DataCopy(vreg_kds2, (__ubuf__ bfloat16_t *)kds_ub + i * 256 + 128);
                DataCopy(vreg_v1, (__ubuf__ bfloat16_t *)v_ub[vid] + i * 256 + 0);
                DataCopy(vreg_v2, (__ubuf__ bfloat16_t *)v_ub[vid] + i * 256 + 128);
                RegTensor<float> value1Even, value1Odd;
                Cast<float, bfloat16_t, bf2fZero>(value1Even, vreg_v1, preg_all);
                Cast<float, bfloat16_t, bf2fOne>(value1Odd, vreg_v1, preg_all);
                RegTensor<float> score1Even, score1Odd;
                Cast<float, bfloat16_t, bf2fZero>(score1Even, vreg_kds1, preg_all);
                Cast<float, bfloat16_t, bf2fOne>(score1Odd, vreg_kds1, preg_all);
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
                Cast<float, bfloat16_t, bf2fZero>(score2Even, vreg_kds2, preg_all);
                Cast<float, bfloat16_t, bf2fOne>(score2Odd, vreg_kds2, preg_all);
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
    template <uint16_t part_id, uint64_t iter_id, int quarter = 2>
    __aicore__ inline void vec_iter_half(__ubuf__ void *s_ub, __ubuf__ void *s1_delta_ub,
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
                        DataCopy((__ubuf__ bfloat16_t *)s_ub + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 +
                                     j * 16 * 16,
                                 vreg_s1, preg_all);
                        DataCopy((__ubuf__ bfloat16_t *)s_ub + part_id * 64 * 64 + 0 * 64 * 32 + i * 64 * 16 +
                                     j * 16 * 16 + 128,
                                 vreg_s2, preg_all);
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
};

} // namespace KdaForward::Chunk32
