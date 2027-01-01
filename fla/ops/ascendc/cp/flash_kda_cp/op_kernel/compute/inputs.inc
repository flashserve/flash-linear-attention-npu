// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
// Both dimensions fit in the ABI's int32 fields. Their product and the
// BF16 byte offset need 64 bits, including the first multiplication.
__aicore__ inline uint64_t RowBytes(int outer, int stride, int inner)
{
    return (static_cast<uint64_t>(outer) * stride + inner) * K * sizeof(bfloat16_t);
}

struct Inputs {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR gate;
    GM_ADDR beta;
    GM_ADDR aLog;
    GM_ADDR output;
    int tokens;
    int heads;
    int qkGroup;
    int mode;
    float scale;
    float bound;
#ifdef FLA_CP_EXTENDED
    GM_ADDR bias = nullptr;
#if defined(FLA_CP_IO) && !defined(FLA_CP_SEGMENTS)
    bool savePrepare = true;
#endif
    const __gm__ Contract::ForwardIO *io = nullptr;
#endif
};
