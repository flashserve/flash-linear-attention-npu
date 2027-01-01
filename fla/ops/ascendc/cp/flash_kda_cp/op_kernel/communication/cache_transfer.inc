// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
#ifdef FLA_CP_OVERLAP_SCAN
// The output layout is [token, head, K]. A long segment has no early
// cross-head Prepare. Until this worker releases the next head, its rows are
// private and unused. Store complete, evicted batches there, never Qg (which
// is already in its own head's output rows).
template<bool Save>
__aicore__ inline void TransferRows(TPipe& pipe, GM_ADDR buffer, GM_ADDR rows, int heads, int count)
{
    constexpr int STEP = 512;
    auto local = LocalTensor<bfloat16_t>(TPosition::VECCALC, 0, STEP * K);
    for (int r = 0; r < count; r += STEP) {
        const int span = count - r < STEP ? count - r : STEP;
        auto compact = Gm<bfloat16_t>(buffer)[r * K];
        auto row = Gm<bfloat16_t>(rows)[r * heads * K];
        DataCopyParams load{static_cast<uint16_t>(span), K / 16,
                            static_cast<uint16_t>(Save ? 0 : (heads - 1) * K / 16), 0};
        DataCopyParams store{static_cast<uint16_t>(span), K / 16, 0,
                             static_cast<uint16_t>(Save ? (heads - 1) * K / 16 : 0)};
        if constexpr (Save) {
            DataCopy(local, compact, load);
        } else {
            DataCopy(local, row, load);
        }
        Fence<HardEvent::MTE2_MTE3>(pipe);
        if constexpr (Save) {
            DataCopy(row, local, store);
        } else {
            DataCopy(compact, local, store);
        }
        Fence<HardEvent::MTE3_MTE2>(pipe);
    }
}

template<bool Save>
__aicore__ inline void TransferBank(__gm__ ScanGroup& group, const Inputs& src, int h, int batch, int slot, int primary)
{
    if ASCEND_IS_AIV {
        TPipe pipe;
        // Both lanes finish the preceding summary before the spare bank is
        // prepared again. Each lane copies its own disjoint half. On replay
        // only Aqk and gk return to compact slots. OutputCube reads the rest.
        const int perHead = src.tokens / BANK_ROWS;
        const int lane = GetSubBlockIdx();
        constexpr int half = BANK_TILES / 2;
        constexpr int fullRows = half * BT;
        const int tile = slot + lane * half;
        const int stride = src.heads * K * 2;
        auto rows = FutureRows(src.output + h * K * 2, src.heads * K, perHead, batch, lane, primary);
        auto& s = group.cache;
        if constexpr (Save) {
            TransferRows<Save>(pipe, Bytes(s.w + tile * TILE), rows, src.heads, fullRows);
            TransferRows<Save>(pipe, Bytes(s.u + tile * TILE), rows + fullRows * stride, src.heads, fullRows);
            TransferRows<Save>(pipe, Bytes(s.kg + tile * TILE), rows + 2 * fullRows * stride, src.heads, fullRows);
        }
        TransferRows<Save>(pipe, Bytes(s.aqk + tile * BT * BT), rows + 3 * fullRows * stride, src.heads, fullRows / 2);
        // Each FP32 gate vector occupies two rows of BF16 storage. Copy the bits.
        TransferRows<Save>(pipe, Bytes(s.gk + tile * K), rows + 7 * fullRows / 2 * stride, src.heads, 2 * half);
        CrossCoreSetFlag<2, PIPE_MTE3>(6);
        CrossCoreWaitFlag<2, PIPE_MTE2>(7);
    }
    if ASCEND_IS_AIC {
        // Join both writers before the next Prepare or Finish claims these rows.
        CrossCoreWaitFlag<2, PIPE_MTE2>(6);
        CrossCoreSetFlag<2, PIPE_MTE2>(7);
    }
}
#endif
