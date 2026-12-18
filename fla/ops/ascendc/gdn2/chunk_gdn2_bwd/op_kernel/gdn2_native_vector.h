// All rows stay in FP32. Ping-pong the partial scans, so overlapping
// input/output ranges are never passed to the same vector instruction.
template <bool Backward, uint32_t Width>
CATLASS_DEVICE void ScanRows(LocalTensor<float> rowsBuf, LocalTensor<float> spare, uint32_t rows)
{
    auto src = rowsBuf, dst = spare;
    bool copyBack = false;
    for (uint32_t step = 1; step < rows; step <<= 1) {
        const uint32_t keep = step * Width;
        const uint32_t active = (rows - step) * Width;
        if constexpr (Backward) {
            Add(dst, src, src[keep], active);
            Adds(dst[active], src[active], 0.0f, keep);
        } else {
            Adds(dst, src, 0.0f, keep);
            Add(dst[keep], src[keep], src, active);
        }
        VB();
        auto tmp = src;
        src = dst;
        dst = tmp;
        copyBack = !copyBack;
    }
    if (copyBack)
        Copy(rowsBuf, src, rows * Width);
}
CATLASS_DEVICE uint64_t Prefix(Work w)
{
    return p.x + w.id * Tile::token;
}
// The stable wrapper leaves the upper triangle unspecified on aligned
// A3 tiles. Explicitly clear it, including possible NaNs in cache padding.
// Compact masks use one bit per FP32 lane. UB[167,168) is free while
// the tiled path runs. PairRows restores the masks after direct fallback.
CATLASS_DEVICE void InitTriangleMasks()
{
    auto bits = Ub(167).template ReinterpretCast<uint64_t>();
    for (uint32_t row = 0; row < 32; ++row) {
        uint32_t r = sub * 32 + row;
        uint64_t one = uint64_t(1) << r;
        bits.SetValue(row, one | (one - 1));
        bits.SetValue(32 + row, one - 1);
    }
    for (uint32_t i = 0; i < 2; ++i) {
        bits.SetValue(64 + 4 * i, reinterpret_cast<uint64_t>(bits[i * 32].GetPhyAddr()));
        bits.SetValue(65 + 4 * i, 0);
    }
    Fence<HardEvent::S_V>();
    Zero(Ub(167)[160], 8);
}
CATLASS_DEVICE void ClearUpper(LocalTensor<float> dst, bool diagonal)
{
    SetCmpMask(Ub(167).template ReinterpretCast<uint64_t>()[diagonal ? 68 : 64]);
    VB();
    SetVectorMask<float>(64);
    Select<float, SELMODE::VSEL_TENSOR_TENSOR_MODE>(dst, dst, Ub(167)[160], 32, {1, 1, 0, 8, 8, 0});
    ResetMask();
    VB();
}
// Dense scores are [B*H,T,64]. Only the final chunk has fewer than 64 rows.
CATLASS_DEVICE uint64_t ScoreRow(Work w)
{
    return (uint64_t(w.seq) * p.heads + w.head) * (p.tokens / p.sequences) + uint64_t(w.chunk) * C;
}
CATLASS_DEVICE void PackScores(Work w, uint64_t bank, Input input)
{
    const auto t = p.input[input];
    auto x = Ub(48);
    const uint32_t start = sub * 32;
    if (w.rows < C)
        Zero(x, 2048);
    if (w.rows > start) {
        const auto offset = (ScoreRow(w) + start) * C;
        const uint32_t rows = w.rows - start > 32 ? 32 : w.rows - start;
        ReadRows<bfloat16_t>(x, t, offset, C, rows, C, 176);
        ClearUpper(x, false);
    }
    StoreWs(bank + (input == AQK ? Tile::J : Tile::A32) + sub * 2048, x, 2048);
}
CATLASS_DEVICE void QueueToken(uint32_t kib, Input input, Work w, uint16_t rows = 32)
{
    const auto t = p.input[input];
    GlobalTensor<bfloat16_t> src;
    src.SetGlobalBuffer((__gm__ bfloat16_t *)t.address);
    const auto off = TokenOffset(t, w, sub * 32);
    DataCopyPad(Ub(kib).template ReinterpretCast<bfloat16_t>(), src[off],
                DataCopyExtParams{rows, D * 2, uint32_t((t.strides[0] - D) * 2), 0, 0},
                DataCopyPadExtParams<bfloat16_t>{});
}
CATLASS_DEVICE void Expand(LocalTensor<float> dst, uint32_t kib, uint32_t count = 32 * D)
{
    Cast(dst, Ub(kib).template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, count);
}
// Overlap expansion of the saved state and residual with the
// remaining five inputs. The BF16 state bytes at 64..88 KiB become
// FP32 write gates and triangular scores after the first cast.
CATLASS_DEVICE void PackSaved(Work w, uint64_t bank)
{
    constexpr uint32_t part = 32 * D, count = 64 * D;
    const uint32_t pos = sub * part;
    const uint32_t start = sub * 32;
    const uint16_t valid = w.rows <= start ? 0 : w.rows >= start + 32 ? 32 : w.rows - start;
    const uint32_t n = valid * D;
    const auto res = p.input[SAVED_R], h = p.input[SAVED_H], a = p.input[A];
    const uint64_t row = uint64_t(w.chunk) * C + sub * 32;
    const uint64_t chunk = uint64_t(w.seq) * w.chunks + w.chunk;
    GlobalTensor<bfloat16_t> rin, hin, ain;
    rin.SetGlobalBuffer((__gm__ bfloat16_t *)res.address);
    hin.SetGlobalBuffer((__gm__ bfloat16_t *)h.address);
    ain.SetGlobalBuffer((__gm__ bfloat16_t *)a.address);
    auto state = Ub(0), gamma = Ub(48), write = Ub(64), score = Ub(80);
    auto x = Ub(128), y = Ub(144), z = Ub(176);
    auto t = Ub(64).template ReinterpretCast<bfloat16_t>();
    auto tri = Ub(120).template ReinterpretCast<bfloat16_t>();
    Fence<HardEvent::V_MTE2>();
    DataCopy(t, hin[chunk * h.strides[0] + w.head * h.strides[1] + sub * count], count);
    if (valid) DataCopy(t[count], rin[w.seq * res.strides[0] + w.head * res.strides[1] + row * res.strides[2]], n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
    if (valid) {
        DataCopy(gamma, ws[Prefix(w) + pos], n);
        QueueToken(88, K, w, valid);
        QueueToken(96, B, w, valid);
        QueueToken(104, V, w, valid);
        QueueToken(112, WG, w, valid);
        DataCopy(tri, ain[ScoreRow(w) * C + sub * 2048], valid*C);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
    Cast(state, t, RoundMode::CAST_NONE, count + n);
    if (n < part) Duplicate(state[count+n], 0.0f, part-n);
    Fence<HardEvent::V_MTE3>();
    DataCopy(ws[bank + Tile::STATE_UPDATE + sub * count], state, count);
    DataCopy(ws[bank + Tile::RS + pos], state[count], part);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
    if (valid) {
        Exp(gamma, gamma, n);
        Expand(x, 88, n);
        Expand(y, 96, n);
        Expand(z, 104, n);
        VB();
        Expand(write, 112, n);
        Cast(score, tri, RoundMode::CAST_NONE, valid*C);
        Mul(x, x, y, n);
        VB();
        Mul(x, x, gamma, n);
        Mul(z, z, write, n);
        VB();
        Muls(x, x, -1.0f, n);
    }
    if (n < part) {
        Duplicate(x[n], 0.0f, part-n);
        Duplicate(z[n], 0.0f, part-n);
        Duplicate(score[valid*C], 0.0f, (32-valid)*C);
    }
    ClearUpper(score, false);
    Fence<HardEvent::V_MTE3>();
    DataCopy(ws[bank + Tile::E + pos], x, part);
    DataCopy(ws[bank + Tile::Z + pos], z, part);
    DataCopy(ws[bank + Tile::A32 + sub * 2048], score, 2048);
    Fence<HardEvent::MTE3_V>();
    Fence<HardEvent::MTE3_MTE2>();
}
CATLASS_DEVICE void PackRows(Work w, uint64_t bank)
{
    if (p.input[SAVED_W].address)
        PackSaved(w, bank);
    else
        PackScores(w, bank, A);
}
// The public state, R and dR stay [*,128]. A cube group owns
// 64 columns and its two AIVs split the rows of that stripe.
CATLASS_DEVICE void WriteVStripe(GlobalTensor<float> dst, LocalTensor<float> x, uint16_t rows)
{
    Fence<HardEvent::V_MTE3>();
    DataCopy(dst, x, DataCopyParams{rows, 8, 0, 8});
    Fence<HardEvent::MTE3_V>();
    Fence<HardEvent::MTE3_MTE2>();
}
CATLASS_DEVICE void PrepareVStripe(Work w, uint64_t bank, bool backward)
{
    auto x = Ub(0);
    const uint32_t col = VColumn();
    if (backward) {
        const uint32_t start = sub * 32;
        if (w.rows < start + 32)
            Zero(x, 32 * 64);
        if (w.rows > start) {
            const uint32_t rows = w.rows >= start + 32 ? 32 : w.rows - start;
            ReadToken(x, DO, w, start, rows, col, 64);
        }
        StoreWs(bank + Tile::DO32 + start * 64, x, 32 * 64);
    }
    if (backward ? (ZeroTerminal(w) || w.chunk + 1 < w.chunks) : w.chunk != 0)
        return;
    const auto t = p.input[backward ? DHT : H0];
    const uint32_t row = sub * 64;
    if (t.address)
        ReadRows<float>(x, t, StateOffset(t, w, row) + col, D, 64, 64, 0);
    else
        Zero(x, 64 * 64);
    const auto state = backward ? DS(w, bank) : p.s + w.id * Tile::state;
    WriteVStripe(ws[state + row * D + col], x, 64);
}

CATLASS_DEVICE void StateVStripe(uint32_t stage, Work w, uint64_t bank)
{
    const uint32_t slot = bank == Bank(0) ? 0 : 1;
    const uint32_t col = VColumn(), row = sub * 64;
    const uint32_t statePos = row * D + col;
    auto carried = Ub(slot ? 128 : 96), y = Ub(32);
    if (stage == 4 && ZeroStart(w)) {
        NotifyCube(slot);
        Zero(carried, 64 * 64);
        return;
    }
    if (stage == 11 && ZeroTerminal(w)) {
        Zero(carried, 64 * 64);
        return;
    }
    if (stage == 4) {
        auto x = Ub(0);
        const uint32_t start = sub * 32;
        const auto dst = (p.r + w.id * Tile::token) + start * D + col;
        const auto delta = bank + Tile::RS;
        Fence<HardEvent::V_MTE2>();
        DataCopy(x, ws[dst], DataCopyParams{32, 8, 8, 0});
        DataCopy(y, ws[delta + start * 64], 32 * 64);
        Fence<HardEvent::MTE2_V>();
        Sub(x, x, y, 32 * 64);
        VB();
        WriteVStripe(ws[dst], x, 32);
        NotifyCube(slot);
        if (w.chunk + 1 == w.chunks)
            return;
    }
    if (stage == 4 || stage == 11) {
        const auto state = (stage == 4 ? p.s + w.id * Tile::state : DS(w, bank));
        auto bc = Ub(68);
        Brcb(bc, Ub(slot ? 169 : 168), 8, {1, 8});
        VB();
        Fence<HardEvent::V_MTE2>();
        DataCopy(carried, ws[state + statePos], DataCopyParams{64, 8, 8, 0});
        Fence<HardEvent::MTE2_V>();
        Mul(carried, carried, bc, 64, 64, {1, 1, 0, 8, 8, 1});
        VB();
        return;
    }
    if (stage == 6) {
        if (w.chunk + 1 == w.chunks)
            return;
        LoadWs(y, bank + Tile::STATE_UPDATE + row * 64, 64 * 64);
        Add(carried, carried, y, 64 * 64);
        VB();
        WriteVStripe(ws[p.s + (w.id + 1) * Tile::state + statePos], carried, 64);
        return;
    }
    // S13. Each chain's previous dS slot survives the 64-chunk window
    // boundary because the ring contains one additional state.
    if (!w.chunk && !p.output[DH0].address)
        return;
    LoadWs(y, bank + Tile::YSTATE + row * 64, 64 * 64);
    Sub(carried, carried, y, 64 * 64);
    VB();
    if (w.chunk) {
        const uint64_t prev = w.chunks > 64 && w.chunk % 65 == 0 ? w.first + 64 : w.first - 1;
        WriteVStripe(ws[p.ds + prev * Tile::state + statePos], carried, 64);
    } else {
        const auto t = p.output[DH0];
        GlobalTensor<float> dst;
        dst.SetGlobalBuffer((__gm__ float *)t.address);
        WriteVStripe(dst[StateOffset(t, w, row) + col], carried, 64);
    }
}
// With no terminal cotangent the last dR only needs Aqk and dO.
// Its state update also consumes QG, but never K or a previous dS.
CATLASS_DEVICE void PrepTerminal(Work w, uint64_t bank)
{
    constexpr uint32_t part = 32 * D;
    const uint32_t pos = sub * part, start = sub * 32;
    const uint16_t rows = w.rows <= start ? 0 : w.rows >= start + 32 ? 32 : w.rows - start;
    const uint32_t n = rows * D;
    auto q = Ub(0), g = Ub(16), dout = Ub(32), score = Ub(48);
    if (rows) {
        GlobalTensor<bfloat16_t> aqk;
        aqk.SetGlobalBuffer((__gm__ bfloat16_t *)p.input[AQK].address);
        Fence<HardEvent::V_MTE2>();
        DataCopy(g, ws[Prefix(w) + pos], n);
        QueueToken(64, Q, w, rows);
        if (!SplitV())
            QueueToken(72, DO, w, rows);
        DataCopy(Ub(80).template ReinterpretCast<bfloat16_t>(), aqk[ScoreRow(w)*C + sub*2048], rows*C);
        Fence<HardEvent::MTE2_V>();
        Exp(g, g, n);
        Expand(q, 64, n);
        if (!SplitV())
            Expand(dout, 72, n);
        Cast(score, Ub(80).template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, rows*C);
        VB();
        Mul(q, q, g, n);
        VB();
        Muls(q, q, -p.scale, n);
    }
    if (rows < 32) {
        Duplicate(q[n], 0.0f, part-n);
        if (!SplitV())
            Duplicate(dout[n], 0.0f, part-n);
        Duplicate(score[rows*C], 0.0f, (32-rows)*C);
    }
    ClearUpper(score, false);
    Fence<HardEvent::V_MTE3>();
    DataCopy(ws[bank + Tile::QG + pos], q, part);
    if (!SplitV())
        DataCopy(ws[bank + Tile::DO32 + pos], dout, part);
    DataCopy(ws[bank + Tile::J + sub * 2048], score, 2048);
    Fence<HardEvent::MTE3_V>();
    Fence<HardEvent::MTE3_MTE2>();
    if (SplitV())
        PrepareVStripe(w, bank, true);
}
CATLASS_DEVICE void PrepRows(Work w, uint64_t bank, bool backward)
{
    if (backward && ZeroTerminal(w))
        return PrepTerminal(w, bank);
    const uint32_t part = 32 * D, pos = sub * part;
    const uint32_t end = (w.rows - 1) * D;
    auto first = Scan()[pos], last = Ub(160);
    auto x = Ub(0), delta = Ub(16), gamma = Ub(32);
    // Before either state update runs, the two 32 KiB state buffers are
    // available for four parallel BF16 loads. Keep the decay in UB 168/169.
    Fence<HardEvent::V_MTE2>();
    DataCopy(first, ws[Prefix(w) + pos], part);
    DataCopy(last, ws[Prefix(w) + end], D);
    if (w.rows == C) {
        QueueToken(96, K, w);
        if (backward) {
            QueueToken(104, Q, w);
            if (!SplitV())
                QueueToken(112, DO, w);
            const auto scores = p.input[AQK];
            GlobalTensor<bfloat16_t> aqk;
            aqk.SetGlobalBuffer((__gm__ bfloat16_t *)scores.address);
            DataCopy(Ub(120).template ReinterpretCast<bfloat16_t>(), aqk[ScoreRow(w) * C + sub * 2048], 2048);
        }
    }
    Fence<HardEvent::MTE2_V>();
    Exp(Ub(bank == Bank(0) ? 168 : 169), last[sub * 64], 64);
    for (uint32_t c = 0; c < D; c += 64)
        Sub(delta[c], last[c], first[c], 64, 32, {1, 1, 1, 16, 0, 16});
    VB();
    Exp(delta, delta, part);
    if (backward)
        Exp(gamma, first, part);
    if (w.rows == C) {
        auto q = Ub(48), dout = Ub(128), score = Ub(144);
        Expand(x, 96);
        if (backward) {
            Expand(q, 104);
            if (!SplitV())
                Expand(dout, 112);
            Cast(score, Ub(120).template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, 2048);
        }
        VB();
        Mul(x, x, delta, part);
        if (backward) {
            Mul(q, q, gamma, part);
            VB();
            Muls(q, q, -p.scale, part);
            ClearUpper(score, false);
        }
        Fence<HardEvent::V_MTE3>();
        DataCopy(ws[bank + Tile::KT + pos], x, part);
        if (backward) {
            DataCopy(ws[bank + Tile::QG + pos], q, part);
            if (!SplitV())
                DataCopy(ws[bank + Tile::DO32 + pos], dout, part);
            DataCopy(ws[bank + Tile::J + sub * 2048], score, 2048);
        }
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::MTE3_MTE2>();
    } else {
        ReadHalf(x, K, w);
        Mul(x, x, delta, part);
        VB();
        StoreWs(bank + Tile::KT + pos, x, part);
        if (backward) {
            ReadHalf(x, Q, w);
            Mul(x, x, gamma, part);
            VB();
            Muls(x, x, -p.scale, part);
            VB();
            StoreWs(bank + Tile::QG + pos, x, part);
            if (!SplitV()) {
                ReadHalf(x, DO, w);
                StoreWs(bank + Tile::DO32 + pos, x, part);
            }
            PackScores(w, bank, AQK);
        }
    }
    if (SplitV())
        return PrepareVStripe(w, bank, backward);
    const uint32_t count = Tile::state / 2, offset = sub * count;
    if (!backward && w.chunk != 0)
        return;
    if (backward && (ZeroTerminal(w) || w.chunk + 1 < w.chunks))
        return;
    Tensor t = p.input[backward ? DHT : H0];
    Load(x, t, StateOffset(t, w, sub * (D / 2)), count);
    StoreWs((backward ? DS(w, bank) : p.s + w.id * Tile::state) + offset, x, count);
}
CATLASS_DEVICE void StateRows(uint32_t stage, Work w, uint64_t bank)
{
    if (SplitV())
        return StateVStripe(stage, w, bank);
    auto x = Ub(0), y = Ub(32), mult = Ub(64), bc = Ub(68);
    const uint32_t count = Tile::state / 2, offset = sub * count;
    const uint32_t part = 32 * D, pos = sub * part;
    if (stage == 4 && ZeroStart(w)) {
        NotifyCube(bank == Bank(0) ? 0 : 1);
        Zero(Ub(bank == Bank(0) ? 96 : 128), count);
        return;
    }
    if (stage == 11 && ZeroTerminal(w)) {
        Zero(Ub(bank == Bank(0) ? 96 : 128), count);
        return;
    }
    if (stage == 4) {
        const auto dst = (p.r + w.id * Tile::token) + pos;
        Fence<HardEvent::V_MTE2>();
        DataCopy(x, ws[dst], part);
        DataCopy(y, ws[bank + Tile::RS + pos], part);
        Fence<HardEvent::MTE2_V>();
        Sub(x, x, y, part);
        VB();
        StoreWs(dst, x, part);
        NotifyCube(bank == Bank(0) ? 0 : 1);
    }
    // Across stages 4 to 6 the two slots keep their scaled state in
    // distinct 32 KiB buffers. The other slot's stage 4 uses 0..70 KiB.
    auto carried = Ub(bank == Bank(0) ? 96 : 128);
    if (stage == 6 && w.chunk + 1 < w.chunks) {
        x = carried;
        LoadWs(y, bank + Tile::STATE_UPDATE + offset, count);
        Add(x, x, y, count);
        VB();
        StoreWs(p.s + (w.id + 1) * Tile::state + offset, x, count);
    }
    if (stage == 6)
        return;
    if (stage == 4 && w.chunk + 1 == w.chunks)
        return;
    x = carried;
    if (stage == 4 || stage == 11) {
        mult = Ub(bank == Bank(0) ? 168 : 169);
        Brcb(bc, mult, 8, {1, 8});
        VB();
        LoadWs(x, (stage == 4 ? p.s + w.id * Tile::state : DS(w, bank)) + offset, count);
        for (uint32_t c = 0; c < D; c += 64)
            Mul(x[c], x[c], bc, 64, 64, {1, 1, 0, 16, 16, 1});
        VB();
        return;
    }
    if (stage == 13) {
        // L0C holds Y^T dR minus QG^T dO.
        LoadWs(y, bank + Tile::YSTATE + offset, count);
        Sub(x, x, y, count);
        VB();
        if (!w.chunk) {
            const auto t = p.output[DH0];
            Store(t, StateOffset(t, w, sub * 64), x, count);
            Fence<HardEvent::MTE3_MTE2>();
        }
    }
    if (!p.strategy) {
        if (w.chunk) {
            const uint64_t prev = w.chunks > 64 && w.chunk % 65 == 0 ? w.first + 64 : w.first - 1;
            StoreWs(p.ds + prev * Tile::state + offset, x, count);
        }
    } else if (w.chunk) {
        // The next reverse step reads this half directly. F and the local
        // contraction still depend on the other half for the current step.
        StoreWs(bank + ((w.chunk & 1) ? Tile::DSLOCAL : Tile::STATE_BASE) + offset, x, count);
    }
}
// Saved mode has no consumer of the prefix before the global barrier.
// The AIVs therefore own 64 columns each. W keeps row ownership.
// FP32 gate/scan and W use UB [0,32), [32,48) KiB.
// BF16 inputs G and W use [96,104), [104,112) KiB.
// The gate parameters use [136,139). The triangle masks at 167 KiB persist.
CATLASS_DEVICE void QueueColumns(uint32_t kib, Input input, Work w, uint32_t col)
{
    const auto t = p.input[input];
    GlobalTensor<bfloat16_t> src;
    src.SetGlobalBuffer((__gm__ bfloat16_t *)t.address);
    DataCopyPad(Ub(kib).template ReinterpretCast<bfloat16_t>(), src[TokenOffset(t, w, 0) + col],
                DataCopyExtParams{uint16_t(w.rows), 128, uint32_t((t.strides[0] - 64) * 2), 0, 0},
                DataCopyPadExtParams<bfloat16_t>{});
}
template <bool Saved>
CATLASS_DEVICE void FirstRows(Work w, uint64_t bank)
{
    constexpr uint32_t width = 64, part = 32 * D;
    const uint32_t col = sub * width, start = sub * 32, n = w.rows * width;
    const uint32_t valid = w.rows <= start ? 0 : w.rows >= start + 32 ? 32 : w.rows - start;
    const uint32_t pos = sub * part;
    auto g = Ub(0), scratch = Ub(16), y = Ub(32);
    auto gb = Ub(96).template ReinterpretCast<bfloat16_t>();
    auto yb = Ub(104).template ReinterpretCast<bfloat16_t>();
    auto bias = Ub(136), coeff = Ub(137), scalar = Ub(138);
    const auto gate = p.input[G], b = p.input[BIAS], a = p.input[ALOG];
    const auto wy = p.input[SAVED_W];
    GlobalTensor<bfloat16_t> gateIn, wyIn;
    gateIn.SetGlobalBuffer((__gm__ bfloat16_t *)gate.address);
    if constexpr (Saved)
        wyIn.SetGlobalBuffer((__gm__ bfloat16_t *)wy.address);
    Fence<HardEvent::V_MTE2>();
    if (a.address) {
        GlobalTensor<float> src;
        src.SetGlobalBuffer((__gm__ float *)a.address);
        DataCopyPad(scalar, src[w.head * a.strides[0]], DataCopyExtParams{1, 4, 0, 0, 0},
                    DataCopyPadExtParams<float>{true, 0, 7, 0.0f});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
    }
    if (b.address) {
        GlobalTensor<float> src;
        src.SetGlobalBuffer((__gm__ float *)b.address);
        const auto index = uint64_t(w.head) * (b.rank == 1 ? D : b.strides[0]) + col;
        DataCopy(bias, src[index], width);
    }
    DataCopyPad(gb, gateIn[TokenOffset(gate, w, 0) + col],
                DataCopyExtParams{uint16_t(w.rows), width * 2, uint32_t((gate.strides[0] - width) * 2), 0, 0},
                DataCopyPadExtParams<bfloat16_t>{});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
    // Queue the WY inputs while both halves finish the gate activation.
    if constexpr (!Saved) {
        QueueColumns(104, K, w, col);
        QueueColumns(112, B, w, col);
        QueueColumns(120, V, w, col);
        QueueColumns(128, WG, w, col);
        GlobalTensor<bfloat16_t> ain;
        ain.SetGlobalBuffer((__gm__ bfloat16_t *)p.input[A].address);
        if (valid)
            DataCopy(Ub(140).template ReinterpretCast<bfloat16_t>(), ain[ScoreRow(w) * C + sub * 2048], valid * C);
    } else if (valid) {
        const uint64_t row = uint64_t(w.chunk) * C + start;
        const auto yw = w.seq * wy.strides[0] + w.head * wy.strides[1] + row * wy.strides[2];
        DataCopy(yb, wyIn[yw], valid * D);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID5);

    if (a.address) {
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
        Duplicate(coeff, scalar.GetValue(0), width);
        VB();
        Exp(coeff, coeff, width);
        VB();
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
    Cast(g, gb, RoundMode::CAST_NONE, n);
    if (w.rows < C)
        Duplicate(g[n], 0.0f, C * width - n);
    VB();
    if (b.address) {
        Add(g, g, bias, 64, w.rows, {1, 1, 1, 8, 8, 0});
        VB();
    }
    if (a.address) {
        Mul(g, g, coeff, 64, w.rows, {1, 1, 1, 8, 8, 0});
        VB();
    }
    SigmoidRows(g, g, scratch, n);
    Muls(g, g, p.lowerBound, n);
    VB();
    ScanRows<false, width>(g, scratch, w.rows);
    Fence<HardEvent::V_MTE3>();
    DataCopy(ws[Prefix(w) + col], g, DataCopyParams{uint16_t(C), 8, 0, 8});

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
    if constexpr (!Saved) {
        auto erase = Ub(48), val = Ub(64), write = Ub(80), score = Ub(144);
        Exp(scratch, g, n);
        Cast(y, yb, RoundMode::CAST_NONE, n);
        Cast(erase, Ub(112).template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, n);
        Cast(val, Ub(120).template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, n);
        Cast(write, Ub(128).template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, n);
        if (valid)
            Cast(score, Ub(140).template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, valid * C);
        if (valid < 32)
            Duplicate(score[valid * C], 0.0f, (32 - valid) * C);
        VB();
        Mul(y, y, erase, n);
        Mul(val, val, write, n);
        VB();
        Mul(y, y, scratch, n);
        if (w.rows < C) {
            Duplicate(y[n], 0.0f, part - n);
            Duplicate(val[n], 0.0f, part - n);
        }
        ClearUpper(score, false);
        Fence<HardEvent::V_MTE3>();
        DataCopy(ws[bank + Tile::E + col], y, DataCopyParams{uint16_t(C), 8, 0, 8});
        DataCopy(ws[bank + Tile::Z + col], val, DataCopyParams{uint16_t(C), 8, 0, 8});
        DataCopy(ws[bank + Tile::A32 + sub * 2048], score, 2048);
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::MTE3_MTE2>();
        return;
    }
    if (valid)
        Cast(y, yb, RoundMode::CAST_NONE, valid * D);
    if (valid < 32)
        Duplicate(y[valid * D], 0.0f, part - valid * D);
    Fence<HardEvent::V_MTE3>();
    DataCopy(ws[p.y + w.id * Tile::token + pos], y, part);
    Fence<HardEvent::MTE3_V>();
    Fence<HardEvent::MTE3_MTE2>();
}
CATLASS_DEVICE void VectorRows(uint32_t stage, Work w, uint64_t bank)
{
    const uint32_t part = 32 * D, pos = sub * part;
    if (stage == 14 && !p.strategy && !DirectDout(w)) {
        ReadHalf(Ub(0), DO, w);
        StoreWs(bank + Tile::DO32 + pos, Ub(0), part);
    }
    if (stage == 14)
        PackRows(w, bank);
    else if (stage == 2 || stage == 9)
        PrepRows(w, bank, stage == 9);
    else if (stage == 21)
        Local(w, bank);
    else
        StateRows(stage, w, bank);
}

// Keep all five cast tiles disjoint until the final MTE3 fence.
CATLASS_DEVICE void EmitHalf(Output output, Work w, uint32_t rows, uint32_t kib)
{
    const auto t = p.output[output];
    GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer((__gm__ bfloat16_t *)t.address);
    DataCopyPad(dst[TokenOffset(t, w, sub * 32)], Ub(kib).template ReinterpretCast<bfloat16_t>(),
                DataCopyExtParams{uint16_t(rows), D * 2, 0, uint32_t((t.strides[0] - D) * 2), 0});
}
CATLASS_DEVICE void TokenGrad(Work w, uint64_t bank, uint32_t rows, LocalTensor<float> tail, bool resident)
{
    const uint32_t n = rows * D, pos = sub * 32 * D;
    auto q = Ub(0), k = Ub(16), b = Ub(32), g = Ub(48), gamma = Ub(64);
    auto dq = Ub(80), db = Ub(96), tmp = Ub(112), dk = Ub(128), dg = Ub(144);
    auto last = Ub(162);
    // Bands leaves q/k/b/prefix at 0/16/32/48 KiB, and Lq/Lb/Rk
    // at 112/128/144 KiB for this AIV's rows.
    if (!resident) {
        ReadHalf(q, Q, w);
        ReadHalf(k, K, w);
        ReadHalf(b, B, w);
        LoadWs(g, Prefix(w) + pos, n);
    }
    Exp(gamma, g, n);
    VB();
    Fence<HardEvent::V_MTE2>();
    DataCopy(dq, ws[Q0(w, bank) + pos], n);
    DataCopy(db, ws[bank + Tile::E0 + pos], n);
    DataCopy(last, ws[Prefix(w) + (w.rows - 1) * D], D);
    Fence<HardEvent::MTE2_V>();
    Mul(dq, dq, gamma, n);
    Mul(db, db, gamma, n);
    VB();
    if (!resident)
        LoadWs(tmp, bank + Tile::QG + pos, n);
    Add(dq, dq, tmp, n);
    VB();
    Muls(dq, dq, p.scale, n);
    if (resident)
        Copy(tmp, dk, n);
    else
        LoadWs(tmp, bank + Tile::KT + pos, n);
    // Keep dY unsigned through both matrix products. Apply the sign here
    // and at dA accumulation instead of a separate dY read and write.
    Sub(db, tmp, db, n);
    VB();
    Mul(dk, db, b, n);
    Mul(db, db, k, n);
    Mul(q, dq, q, n);
    VB();
    Mul(tmp, db, b, n);
    VB();
    Add(q, q, tmp, n);
    VB();
    Cast(Ub(176).template ReinterpretCast<bfloat16_t>(), db, RoundMode::CAST_RINT, n);

    if (!ZeroTerminal(w)) {
        for (uint32_t c = 0; c < D; c += 64)
            Sub(g[c], last[c], g[c], 64, rows, {1, 1, 1, 16, 0, 16});
        VB();
        Exp(g, g, n);
        VB();
        LoadWs(tmp, bank + Tile::F + pos, n);
        Mul(tmp, tmp, g, n);
        VB();
        Mul(gamma, k, tmp, n);
        Add(dk, dk, tmp, n);
        VB();
        Sub(q, q, gamma, n);
        VB();
        SumRows(gamma, rows);
        Copy(tail, gamma);
    }
    if (resident)
        Copy(tmp, dg, n);
    else
        LoadWs(tmp, bank + Tile::DO32 + pos, n);
    Add(dk, dk, tmp, n);
    Mul(tmp, tmp, k, n);
    VB();
    Sub(dg, q, tmp, n);
    VB();
    Cast(Ub(184).template ReinterpretCast<bfloat16_t>(), dq, RoundMode::CAST_RINT, n);
    Cast(Ub(96).template ReinterpretCast<bfloat16_t>(), dk, RoundMode::CAST_RINT, n);
    Fence<HardEvent::V_MTE3>();
    DataCopy(ws[bank + Tile::DGLOCAL + pos], dg, n);
    // A full resident tile has already computed its state contraction.
    // Release both halves before the independent token output DMAs.
    if (resident && w.rows == C) {
        Add(tail[sub * 64], tail[sub * 64], Ub(164), 64);
        Fence<HardEvent::V_MTE3>();
        DataCopy(ws[bank + Tile::TAIL + sub * D], tail, D);
        CrossCoreSetFlag<1, PIPE_MTE3>(10);
    }
    EmitHalf(DB, w, rows, 176);
    EmitHalf(DQ, w, rows, 184);
    EmitHalf(DK, w, rows, 96);
    if (resident && w.rows == C)
        return;
    if (w.rows < C) {
        LoadWs(tmp, bank + Tile::DZ + pos, n);
        Fence<HardEvent::MTE3_MTE2>();
        ReadHalf(q, V, w);
        ReadHalf(k, WG, w);
        Mul(q, q, tmp, n);
        Mul(k, k, tmp, n);
        VB();
        Cast(Ub(48).template ReinterpretCast<bfloat16_t>(), k, RoundMode::CAST_RINT, n);
        Cast(Ub(56).template ReinterpretCast<bfloat16_t>(), q, RoundMode::CAST_RINT, n);
        Fence<HardEvent::V_MTE3>();
        EmitHalf(DV, w, rows, 48);
        EmitHalf(DWG, w, rows, 56);
    }
    Fence<HardEvent::MTE3_V>();
    Fence<HardEvent::MTE3_MTE2>();
}
// Once the band products have started, UB 96..160 KiB can
// supply DV and DW without waiting for their matrix results.
CATLASS_DEVICE void ValueGrad(Work w, uint64_t bank)
{
    constexpr uint32_t n = 32 * D;
    auto dz = Ub(96), v = Ub(112), weight = Ub(128);
    Fence<HardEvent::V_MTE2>();
    DataCopy(dz, ws[bank + Tile::DZ + sub * n], n);
    QueueToken(144, V, w);
    QueueToken(152, WG, w);
    Fence<HardEvent::MTE2_V>();
    Expand(v, 144);
    Expand(weight, 152);
    VB();
    Mul(v, v, dz, n);
    Mul(weight, weight, dz, n);
    VB();
    Cast(Ub(176).template ReinterpretCast<bfloat16_t>(), weight, RoundMode::CAST_RINT, n);
    Cast(Ub(184).template ReinterpretCast<bfloat16_t>(), v, RoundMode::CAST_RINT, n);
    Fence<HardEvent::V_MTE3>();
    EmitHalf(DV, w, 32, 176);
    EmitHalf(DWG, w, 32, 184);
    Fence<HardEvent::MTE3_V>();
    Fence<HardEvent::MTE3_MTE2>();
}
CATLASS_DEVICE void StateGrad(Work w, uint64_t bank)
{
    auto x = Ub(96), y = Ub(128), partial = Ub(164), expLast = Ub(165);
    const uint32_t part = 64 * D;
    if (ZeroTerminal(w) || ZeroStart(w)) {
        Zero(partial, 64);
        return;
    }
    Fence<HardEvent::V_MTE2>();
    const auto state = p.input[SAVED_W].address ? bank + Tile::STATE_UPDATE : p.s + w.id * Tile::state;
    DataCopy(x, ws[state + sub * part], part);
    DataCopy(y, ws[DS(w, bank) + sub * part], part);
    DataCopy(expLast, ws[Prefix(w) + (w.rows - 1) * D + sub * 64], 64);
    Fence<HardEvent::MTE2_V>();
    Mul(x, x, y, part);
    VB();
    WholeReduceSum(partial, x, 64, 64, 1, 1, 16);
    WholeReduceSum(partial[64], x[64], 64, 64, 1, 1, 16);
    VB();
    Add(partial, partial, partial[64], 64);

    Exp(expLast, expLast, 64);
    VB();
    Mul(partial, partial, expLast, 64);
    VB();
}
// Each AIV owns 64 columns across the whole chunk. Both halves read
// the same two tail records after event 10, but write disjoint columns.
CATLASS_DEVICE void GateGrad(Work w, uint64_t bank)
{
    constexpr uint32_t width = 64;
    const uint32_t col = sub * width, rows = w.rows, n = rows * width;
    if (!rows)
        return;
    auto dg = Ub(0), spare = Ub(16), x = Ub(32), sig = Ub(48), tmp = Ub(64);
    auto da = Ub(80), coeff = Ub(112), bias = Ub(113), tail = Ub(114), sum = Ub(115);
    const auto out = p.output[DG];
    const uint64_t off = TokenOffset(out, w, 0) + col;
    const auto b = p.input[BIAS], a = p.input[ALOG], gate = p.input[G];
    auto narrowG = Ub(104).template ReinterpretCast<bfloat16_t>();
    auto scalar = Ub(116);
    GlobalTensor<bfloat16_t> rawGate;
    rawGate.SetGlobalBuffer((__gm__ bfloat16_t *)gate.address);
    Fence<HardEvent::V_MTE2>();
    if (a.address) {
        GlobalTensor<float> src;
        src.SetGlobalBuffer((__gm__ float *)a.address);
        DataCopyPad(scalar, src[w.head * a.strides[0]], DataCopyExtParams{1, 4, 0, 0, 0},
                    DataCopyPadExtParams<float>{true, 0, 7, 0.0f});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID5);
    }
    DataCopy(tail, ws[bank + Tile::TAIL + col], width);
    DataCopy(sum, ws[bank + Tile::TAIL + D + col], width);
    DataCopy(dg, ws[bank + Tile::DGLOCAL + col], DataCopyParams{uint16_t(rows), 8, 8, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
    // Fetch gates and bias while the vector core scans the suffix.
    DataCopyPad(narrowG, rawGate[TokenOffset(gate, w, 0) + col],
                DataCopyExtParams{uint16_t(rows), width * 2, uint32_t((gate.strides[0] - width) * 2), 0, 0},
                DataCopyPadExtParams<bfloat16_t>{});
    if (b.address) {
        GlobalTensor<float> src;
        src.SetGlobalBuffer((__gm__ float *)b.address);
        DataCopy(bias, src[uint64_t(w.head) * D + col], width);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
    Add(tail, tail, sum, width);
    VB();
    ScanRows<true, width>(dg, spare, rows);
    Add(dg, dg, tail, 64, rows, {1, 1, 1, 8, 8, 0});
    VB();
    {
        if (a.address) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID5);
            Duplicate(coeff, scalar.GetValue(0), width);
            VB();
            Exp(coeff, coeff, width);
        } else {
            Duplicate(coeff, 1.0f, width);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
        Cast(x, narrowG, RoundMode::CAST_NONE, n);
        VB();
        if (b.address) {
            Add(x, x, bias, 64, rows, {1, 1, 1, 8, 8, 0});
            VB();
        }
        Mul(sig, x, coeff, 64, rows, {1, 1, 1, 8, 8, 0});
        VB();
        SigmoidRows(sig, sig, tmp, n);
        Muls(tmp, sig, -1.0f, n);
        VB();
        Adds(tmp, tmp, 1.0f, n);
        VB();
        Mul(tmp, tmp, sig, n);
        VB();
        Mul(tmp, tmp, coeff, 64, rows, {1, 1, 1, 8, 8, 0});
        VB();
        Muls(tmp, tmp, p.lowerBound, n);
        VB();
        Mul(dg, dg, tmp, n);
        VB();
        Mul(da, dg, x, n);
        VB();
    }
    GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer((__gm__ bfloat16_t *)out.address);
    auto narrow = Ub(120).template ReinterpretCast<bfloat16_t>();
    Cast(narrow, dg, RoundMode::CAST_RINT, n);
    DataCopyExtParams copy{uint16_t(rows), width * sizeof(bfloat16_t), 0,
                           uint32_t((out.strides[0] - width) * sizeof(bfloat16_t)), 0};
    Fence<HardEvent::V_MTE3>();
    DataCopyPad(dst[off], narrow, copy);
    if (!a.address && !b.address) {
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::MTE3_MTE2>();
        return;
    }
    uint32_t active = rows;
    for (uint32_t step = 32; step; step >>= 1) {
        if (active > step) {
            const uint32_t count = (active - step) * width;
            Add(dg, dg, dg[step * width], count);
            Add(da, da, da[step * width], count);
            VB();
            active = step;
        }
    }
    // No scalar updates or shared writes. Each half supplies its own
    // channel-wise sums for both d_dt_bias and d_A_log.
    const auto raw = p.raw + w.id * (2 * D) + col;
    Fence<HardEvent::V_MTE3>();
    DataCopy(ws[raw], dg, width);
    DataCopy(ws[raw + D], da, width);
    Fence<HardEvent::MTE3_V>();
    Fence<HardEvent::MTE3_MTE2>();
}
CATLASS_DEVICE void LocalRows(Work w, uint64_t bank, bool resident)
{
    auto tail = Ub(160);
    Zero(tail);
    if (w.rows > sub * 32) {
        const uint32_t left = w.rows - sub * 32;
        TokenGrad(w, bank, left > 32 ? 32 : left, tail, resident);
    }
    if (!resident || w.rows < C) {
        if (!resident)
            StateGrad(w, bank);
        Add(tail[sub * 64], tail[sub * 64], Ub(164), 64);
        VB();
        StoreWs(bank + Tile::TAIL + sub * D, tail);
        CrossCoreSetFlag<1, PIPE_MTE3>(10);
    }
    CrossCoreWaitFlag(10);
    GateGrad(w, bank);
}

CATLASS_DEVICE void BandCube(Work w, uint64_t bank)
{
    WaitVectors(6);
    static_assert(Tile::DAERASE == Tile::DAWRITE + C * C && Tile::Z == Tile::E + C * D && Tile::KT == Tile::QG + C * D);
    const auto x = bank + Tile::DAWRITE;
    if (w.rows <= 16) {
        Product128<RM, RM, true, true, 0, 0, float, 16>(ws[x],ws[bank+Tile::INTER_R],ws[bank+Tile::QG],
            2*C,D,16,C,D,D);
        Gemm<CM, RM>(x, bank + Tile::E, bank + Tile::DO32, 16, D, 2 * C, C, D, D);
    } else {
        Gemm<RM, RM>(x, bank + Tile::INTER_R, bank + Tile::QG, 2 * C, D, C, C, D, D);
        Gemm<CM, RM>(x, bank + Tile::E, bank + Tile::DO32, C, D, 2 * C, C, D, D);
    }
    NotifyVectors(7);
}
CATLASS_DEVICE bool Bands(Work w, uint64_t bank)
{
    const uint32_t n = 32 * D, pos = n * sub, off = sub * 2048;
    auto q0 = Ub(0), k0 = Ub(16), b0 = Ub(32), g = Ub(48);
    auto left = Ub(64), right = Ub(80), x = Ub(96), m = Ub(104);
    auto k = Ub(112), bk = Ub(128), q = Ub(144);
    auto center = Ub(160), test = Ub(162);
    LoadWs(center, Prefix(w) + (w.rows - 1) * D);
    Abs(test, center, D);
    Muls(center, center, 0.5f, D);
    VB();
    Max(test, test, test[64], 64);
    VB();
    WholeReduceMax(test[64], test, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    VB();
    ScalarReady();
    bool direct = test.GetValue(64) > 80.0f;
    if (!direct) {
        Fence<HardEvent::V_MTE2>();
        DataCopy(g, ws[Prefix(w) + pos], n);

        if (w.rows == C) {
            QueueToken(112, K, w);
            QueueToken(120, B, w);
            QueueToken(128, Q, w);
        }
        Fence<HardEvent::MTE2_V>();
        for (uint32_t c = 0; c < D; c += 64)
            Sub(left[c], g[c], center[c], 64, 32, {1, 1, 1, 16, 16, 0});
        VB();
        Muls(right, left, -1.0f, n);
        VB();
        Exp(left, left, n);
        Exp(right, right, n);
        VB();
        if (w.rows == C) {
            Expand(k0, 112);
            Expand(b0, 120);
            Expand(q0, 128);
            VB();
        } else {
            ReadHalf(k0, K, w);
            ReadHalf(b0, B, w);
            ReadHalf(q0, Q, w);
        }
        Mul(bk, b0, k0, n);
        Mul(q, q0, left, n);
        VB();
        Muls(q, q, p.scale, n);
        Mul(k, k0, right, n);
        Mul(bk, bk, left, n);
        VB();

        WaitCube(bank == Bank(0) ? 8 : 9);
        Fence<HardEvent::V_MTE2>();
        DataCopy(x, ws[X(w, bank) + off], 2048);
        DataCopy(m, ws[bank + Tile::DMAT + off], 2048);
        Fence<HardEvent::MTE2_V>();
        ClearUpper(x, false);
        ClearUpper(m, true);
        Muls(m, m, -1.0f, 2048);
        VB();
    } else {
        WaitCube(bank == Bank(0) ? 8 : 9);
        Zero(k, n);
        Zero(bk, n);
        Zero(q, n);
        Zero(x, 2048);
        Zero(m, 2048);
    }
    Fence<HardEvent::V_MTE3>();
    DataCopy(ws[bank + Tile::INTER_R + pos], k, n);
    DataCopy(ws[bank + Tile::E + pos], q, n);
    DataCopy(ws[bank + Tile::Z + pos], bk, n);
    DataCopy(ws[bank + Tile::DAWRITE + off], x, 2048);
    DataCopy(ws[bank + Tile::DAERASE + off], m, 2048);
    Fence<HardEvent::MTE3_MTE2>();
    Fence<HardEvent::MTE3_V>();
    NotifyCube(6);
    if (w.rows == C)
        ValueGrad(w, bank);
    if (!direct)
        StateGrad(w, bank);
    WaitCube(7);
    if (direct) {
        PairRows(w, bank, true);
        Fence<HardEvent::V_S>();
        InitTriangleMasks();
        return false;
    }
    Fence<HardEvent::V_MTE2>();
    DataCopy(k, ws[bank + Tile::QG + pos], n);
    DataCopy(bk, ws[bank + Tile::KT + pos], n);
    if (w.rows > 16) DataCopy(q, ws[bank + Tile::DO32 + pos], n);
    else if (!sub) DataCopy(q, ws[bank + Tile::DO32], 16*D);
    Fence<HardEvent::MTE2_V>();
    Mul(k, k, left, n);
    Mul(bk, bk, left, n);
    Mul(q, q, right, n);
    VB();
    return true;
}

// Reduce up to 128 consecutive chunk partials per DMA. The second half of
// each record holds per-channel dA_log. Collapse channels after the last chunk.
CATLASS_DEVICE void ReduceTiles()
{
    if (sub || (!p.output[DALOG].address && !p.output[DBIAS].address))
        return;
    auto sums = Ub(136), part = Ub(0);
    constexpr uint32_t stride = 2 * D;
    for (uint32_t h = cluster; h < p.heads; h += p.clusters) {
        Zero(sums, stride);
        for (uint32_t seq = 0; seq < p.sequences; ++seq) {
            const uint64_t n = p.works / (uint64_t(p.sequences) * p.heads);
            const auto first = (uint64_t(seq) * p.heads + h) * n;
            for (uint64_t j = 0; j < n; j += 128) {
                uint32_t active = n - j < 128 ? n - j : 128;
                LoadWs(part, p.raw + (first + j) * stride, active * stride);
                for (uint32_t step = 64; step; step >>= 1) {
                    if (active > step) {
                        Add(part, part, part[step * stride], (active - step) * stride);
                        VB();
                        active = step;
                    }
                }
                Add(sums, sums, part, stride);
                VB();
            }
        }
        const auto a = p.output[DALOG], b = p.output[DBIAS];
        if (a.address) {
            auto scalar = Ub(140);
            ReduceSum(scalar, sums[D], part, D);
            VB();
            Store(a, h * a.strides[0], scalar, 1);
        }
        if (b.address)
            Store(b, uint64_t(h) * (b.rank == 1 ? D : b.strides[0]), sums, D);
    }
}
