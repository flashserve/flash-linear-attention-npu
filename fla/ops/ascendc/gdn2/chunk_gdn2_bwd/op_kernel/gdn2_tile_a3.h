// A3 tile operations. Included inside Kernel, which owns the UB and workspace.
// All byte offsets are relative to a single AIV's 192 KiB buffer.
CATLASS_DEVICE LocalTensor<float> Ub(uint32_t kib) {
    return resource.ubBuf.GetBufferByByte<float>(kib * 1024);
}

template<HardEvent E> CATLASS_DEVICE void Fence() {
    SetFlag<E>(EVENT_ID6);
    WaitFlag<E>(EVENT_ID6);
}

template<class Type>
CATLASS_DEVICE void ReadRows(LocalTensor<float> dst, Tensor t, uint64_t offset,
                             uint32_t stride, uint32_t rows, uint32_t width, uint32_t scratch) {
    GlobalTensor<Type> src;
    src.SetGlobalBuffer((__gm__ Type*)t.address);
    DataCopyExtParams copy{uint16_t(rows), uint32_t(width * sizeof(Type)),
                           uint32_t((stride - width) * sizeof(Type)), 0, 0};
    Fence<HardEvent::V_MTE2>();
    if constexpr (sizeof(Type) == 4) {
        DataCopyPad(dst, src[offset], copy, DataCopyPadExtParams<float>{});
        Fence<HardEvent::MTE2_V>();
    } else {
        auto tmp = Ub(scratch).template ReinterpretCast<Type>();
        DataCopyPad(tmp, src[offset], copy, DataCopyPadExtParams<Type>{});
        Fence<HardEvent::MTE2_V>();
        Cast(dst, tmp, RoundMode::CAST_NONE, rows * width);
        VB();
    }
}

CATLASS_DEVICE void ReadToken(LocalTensor<float> dst, Input input, Work w, uint32_t start,
                              uint32_t rows, uint32_t col = 0, uint32_t width = D, uint32_t scratch = 176) {
    Tensor t = p.input[input];
    const auto offset = TokenOffset(t, w, start) + col;
    const auto stride = t.strides[0];
    if (t.dtype == 0) ReadRows<float>(dst, t, offset, stride, rows, width, scratch);
    else if (t.dtype == 1) ReadRows<bfloat16_t>(dst, t, offset, stride, rows, width, scratch);
    else ReadRows<half>(dst, t, offset, stride, rows, width, scratch);
}

CATLASS_DEVICE void StoreColumns(uint64_t offset, LocalTensor<float> src, uint32_t rows) {
    Fence<HardEvent::V_MTE3>();
    DataCopy(ws[offset + sub * 64], src, DataCopyParams{uint16_t(rows), 8, 0, 8});
    Fence<HardEvent::MTE3_V>();
}

// Compute all three local terms in a single triangular traversal. Each AIV
// owns 64 independent channels, so both use the same X and dM coefficients.
// Only evaluate causal exponent differences, including for very small gates.
CATLASS_DEVICE void PairRows(Work w, uint64_t bank, bool native = false) {
    auto prefix = Ub(0), key = Ub(16), query = Ub(32), erase = Ub(48);
    auto rk = Ub(64), lq = Ub(80), lb = Ub(96);
    auto decay = Ub(112), dx = Ub(128), dm = Ub(144);
    auto scores = Ub(160), deriv = Ub(168);
    auto bx = Ub(176), bm = Ub(178);
    const uint32_t rows = w.rows;
    Fence<HardEvent::V_MTE2>();
    const auto position = native ? p.x + w.id * Tile::token : bank + Tile::GPREFIX;
    DataCopy(prefix, ws[position + sub * 64], DataCopyParams{uint16_t(rows), 8, 8, 0});
    Fence<HardEvent::MTE2_V>();
    ReadToken(key, K, w, 0, rows, sub * 64, 64);
    ReadToken(query, Q, w, 0, rows, sub * 64, 64);
    ReadToken(erase, B, w, 0, rows, sub * 64, 64);
    Mul(erase, erase, key, rows * 64);
    Muls(query, query, p.scale, rows * 64);
    Zero(rk, rows * 64);

    for (uint32_t base = 0; base < rows; base += 32) {
        const uint32_t end = base + 32 < rows ? base + 32 : rows;
        LoadWs(scores, (native ? bank + Tile::XLOCAL : X(w, bank)) + base * 64, (end - base) * 64);
        LoadWs(deriv, bank + Tile::DMAT + base * 64, (end - base) * 64);
        // The inverse unit triangular matrix has a constant diagonal.
        for (uint32_t i = base; i < end; ++i) deriv.SetValue((i - base) * 64 + i, 0.0f);
        Fence<HardEvent::S_V>();
        Muls(deriv, deriv, -1.0f, (end - base) * 64);
        VB();
        for (uint32_t i = base; i < end; ++i) {
            const uint32_t offset = (i - base) * 64;
            const uint8_t n = i + 1;
            const uint32_t count = n * 64;
            Brcb(bx, scores[offset], 8, {1, 8});
            Brcb(bm, deriv[offset], 8, {1, 8});
            Sub(decay, prefix[i * 64], prefix, 64, n, {1, 1, 1, 8, 0, 8});
            VB();
            Exp(decay, decay, count);
            VB();
            Mul(dx, decay, bx, 64, n, {1, 1, 0, 8, 8, 1});
            Mul(dm, decay, bm, 64, n, {1, 1, 0, 8, 8, 1});
            VB();
            Mul(decay, dx, query[i * 64], 64, n, {1, 1, 1, 8, 8, 0});
            Mul(dx, dx, key, count);
            VB();
            Add(rk, rk, decay, count);
            Mul(decay, dm, erase[i * 64], 64, n, {1, 1, 1, 8, 8, 0});
            Mul(dm, dm, key, count);
            VB();
            Add(rk, rk, decay, count);
            // Fold only initialized rows. The lower half survives each step.
            uint32_t active = n;
            for (uint32_t step = 32; step; step >>= 1) {
                if (active > step) {
                    Add(dx, dx, dx[step * 64], (active - step) * 64);
                    Add(dm, dm, dm[step * 64], (active - step) * 64);
                    VB();
                    active = step;
                }
            }
            Adds(lq[i * 64], dx, 0.0f, 64);
            Adds(lb[i * 64], dm, 0.0f, 64);
            VB();
        }
    }
    // Stage 20 has consumed the packed operands. Reuse their storage.
    StoreColumns(bank + Tile::QG, lq, rows);
    StoreColumns(bank + Tile::KT, lb, rows);
    StoreColumns(bank + Tile::DO32, rk, rows);
    CrossCoreSetFlag<1, PIPE_MTE3>(11);
    CrossCoreWaitFlag(11);
    Fence<HardEvent::MTE3_MTE2>();
}

// Compute the prefix once per AIV, keeping raw parameters resident for the
// entire chunk. Backward gates also use the same numerically stable sigmoid.
CATLASS_DEVICE void GateTile(Work w, LocalTensor<float> x, LocalTensor<float> coeff) {
    ReadToken(x, G, w, 0, w.rows);
    auto bias = Ub(164);
    if (p.input[BIAS].address) {
        const Tensor t = p.input[BIAS];
        Load(bias, t, uint64_t(w.head) * (t.rank == 1 ? D : t.strides[0]));
        for (uint32_t c = 0; c < D; c += 64)
            Add(x[c], x[c], bias[c], 64, w.rows, {1,1,1,16,16,0});
    }
    if (p.input[ALOG].address) {
        Load(coeff, p.input[ALOG], w.head * p.input[ALOG].strides[0], 1);
        ScalarReady();
        Duplicate(coeff, coeff.GetValue(0), D);
        VB();
        Exp(coeff, coeff, D);
    } else {
        Duplicate(coeff, 1.0f, D);
    }
    VB();
}
CATLASS_DEVICE void SigmoidRows(LocalTensor<float> dst, LocalTensor<float> x,
                                LocalTensor<float> scratch, uint32_t n) {
    Abs(scratch, x, n);
    VB();
    Muls(scratch, scratch, -1.0f, n);
    Mins(dst, x, 0.0f, n);
    VB();
    Exp(scratch, scratch, n);
    Exp(dst, dst, n);
    VB();
    Adds(scratch, scratch, 1.0f, n);
    VB();
    Div(dst, dst, scratch, n);
    VB();
}
CATLASS_DEVICE void PrefixRows(Work w) {
    auto g = Scan(), scratch = Ub(32), a = Ub(166);
    const uint32_t n = w.rows * D;
    if (w.rows < C) Zero(g, Tile::token);
    if (p.gateMode == 2) {
        GateTile(w, g, a);
        if (p.safe) {
            for (uint32_t c = 0; c < D; c += 64)
                Mul(g[c], g[c], a[c], 64, w.rows, {1,1,1,16,16,0});
            VB();
            SigmoidRows(g, g, scratch, n);
            Muls(g, g, p.lowerBound, n);
        } else {
            Abs(scratch, g, n); VB();
            Muls(scratch, scratch, -1.0f, n);
            Maxs(g, g, 0.0f, n); VB();
            Exp(scratch, scratch, n); VB();
            Adds(scratch, scratch, 1.0f, n); VB();
            Ln(scratch, scratch, n); VB();
            Add(g, g, scratch, n);
            Muls(a, a, -1.0f, D); VB();
            for (uint32_t c = 0; c < D; c += 64)
                Mul(g[c], g[c], a[c], 64, w.rows, {1,1,1,16,16,0});
        }
        VB();
    } else {
        ReadToken(g, G, w, 0, w.rows);
    }
    if (p.gateMode != 1) {
        for (uint32_t row = 1; row < w.rows; ++row) {
            Add(g[row * D], g[(row - 1) * D], g[row * D], D);
            VB();
        }
    }
    // DG has TND layout and is not an input. It holds the prefix only until
    // this chunk's local pass replaces it with the final gradient.
    if (w.rows > sub * 32) {
        const uint32_t left = w.rows - sub * 32;
        WriteHalf(DG, w, left > 32 ? 32 : left, g[sub * 32 * D]);
    }
}
CATLASS_DEVICE void ReadPrefix(Work w, uint64_t bank, bool local) {
    auto g = Scan();
    const Tensor t = p.output[DG];
    if (w.rows < C) Zero(g, Tile::token);
    ReadRows<float>(g, t, TokenOffset(t, w, 0), t.strides[0], w.rows, D, 0);
    if (local) {
        const uint32_t part = Tile::token / 2;
        StoreWs(bank + Tile::GPREFIX + sub * part, g[sub * part], part);
    }
}
// The stable wrapper leaves the upper triangle unspecified on aligned
// A3 tiles. Explicitly clear it, including possible NaNs in cache padding.
CATLASS_DEVICE void ClearUpper(LocalTensor<float> dst, uint32_t first, bool diagonal) {
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t keep = first + i + (diagonal ? 0 : 1);
        if (keep < 64) {
            uint64_t mask[2] = {~uint64_t(0) << keep, 0};
            Duplicate(dst[i * 64], 0.0f, mask, 1, 1, 8);
        }
    }
    VB();
}
CATLASS_DEVICE void PackScores(Work w, uint64_t bank, Input input) {
    const auto t = p.input[input];
    auto x = Ub(48);
    const uint32_t start = sub * 32;
    if (w.rows < C) Zero(x, 2048);
    if (w.rows > start) {
        const auto offset = w.id * t.strides[0] + start * t.strides[1];
        if (w.rows == C) {
            Load(x, t, offset, 2048);
            ClearUpper(x, start, false);
        } else {
            for (uint32_t row = start; row < start + 32 && row < w.rows; ++row)
                Load(x[(row - start) * C], t, offset + (row - start) * t.strides[1], row + 1);
        }
    }
    StoreWs(bank + Tile::A32 + sub * 2048, x, 2048);
}
CATLASS_DEVICE void ReadHalf(LocalTensor<float> dst, Input input, Work w) {
    const uint32_t start = sub * 32;
    if (w.rows < start + 32) Zero(dst, 32 * D);
    if (w.rows > start) ReadToken(dst, input, w, start, w.rows >= start + 32 ? 32 : w.rows - start);
}
CATLASS_DEVICE void PackRows(Work w, uint64_t bank, bool local) {
    if (local) {
        if (p.strategy) LoadWs(Scan(), bank + Tile::GPREFIX, Tile::token);
        else ReadPrefix(w, bank, true);
    } else PrefixRows(w);
    const uint32_t part = 32 * D, pos = sub * part;
    auto x = Ub(0), y = Ub(16), gamma = Ub(32);
    Exp(gamma, Scan()[pos], part);
    ReadHalf(x, K, w);
    ReadHalf(y, B, w);
    Mul(x, x, y, part); VB();
    Mul(x, x, gamma, part); VB();
    StoreWs(bank + Tile::E + pos, x, part);
    ReadHalf(x, V, w);
    ReadHalf(y, WG, w);
    Mul(x, x, y, part); VB();
    StoreWs(bank + Tile::Z + pos, x, part);
    PackScores(w, bank, A);
}
CATLASS_DEVICE void PrepRows(Work w, uint64_t bank, bool backward) {
    ReadPrefix(w, bank, backward && p.strategy);
    if (!(backward && p.strategy)) {
        const uint32_t end = (w.rows - 1) * D + sub * 64;
        StoreWs(bank + Tile::GPREFIX + end, Scan()[end], 64);
    }
    const uint32_t part = 32 * D, pos = sub * part;
    auto x = Ub(0), delta = Ub(16), gamma = Ub(32);
    for (uint32_t c = 0; c < D; c += 64)
        Sub(delta[c], Scan()[(w.rows - 1) * D + c], Scan()[pos + c], 64, 32, {1,1,1,16,0,16});
    VB();
    Exp(delta, delta, part);
    ReadHalf(x, K, w);
    Mul(x, x, delta, part); VB();
    StoreWs(bank + Tile::KT + pos, x, part);
    if (backward) {
        Exp(gamma, Scan()[pos], part);
        ReadHalf(x, Q, w);
        Mul(x, x, gamma, part); VB();
        Muls(x, x, p.scale, part); VB();
        StoreWs(bank + Tile::QG + pos, x, part);
        if (!p.strategy) {
            ReadHalf(x, DO, w);
            StoreWs(bank + Tile::DO32 + pos, x, part);
        }
    }
    const uint32_t count = Tile::state / 2, offset = sub * count;
    if (!backward && w.chunk != 0) return;
    if (backward && w.chunk + 1 < w.chunks && !p.strategy) return;
    if (backward && w.chunk + 1 < w.chunks) {
        LoadWs(x, bank + Tile::STATE_BASE + offset, count);
    } else {
        Tensor t = p.input[backward ? DHT : H0];
        Load(x, t, StateOffset(t, w, sub * (D / 2)), count);
    }
    StoreWs((backward ? DS(w, bank) : p.s + w.id * Tile::state) + offset, x, count);
}
CATLASS_DEVICE void StateRows(uint32_t stage, Work w, uint64_t bank) {
    auto x = Ub(0), y = Ub(32), mult = Ub(64), bc = Ub(68);
    const uint32_t count = Tile::state / 2, offset = sub * count;
    const uint32_t part = 32 * D, pos = sub * part;
    if (stage == 4 || stage == 11) {
        const auto dst = (stage == 4 ? p.r + w.id * Tile::token : DR(w, bank)) + pos;
        LoadWs(x, dst, part);
        LoadWs(y, bank + (stage == 4 ? Tile::RS : Tile::INTER_R) + pos, part);
        if (stage == 4) Sub(x, x, y, part);
        else Add(x, x, y, part);
        VB();
        StoreWs(dst, x, part);
    }
    // Across stages 4 to 6 the two slots keep their scaled state in
    // distinct 32 KiB buffers. The other slot's stage 4 uses 0..70 KiB.
    auto carried = Ub(bank == Bank(0) ? 96 : 128);
    if (stage == 6 && w.chunk + 1 < w.chunks) {
        x = carried;
        LoadWs(y, bank + Tile::STATE_UPDATE + offset, count);
        Add(x, x, y, count); VB();
        StoreWs(p.s + (w.id + 1) * Tile::state + offset, x, count);
    }
    if (stage != 4 && stage != 13) return;
    if (stage == 4 && w.chunk + 1 == w.chunks) return;
    if (stage == 4) x = carried;
    LoadWs(mult, bank + Tile::GPREFIX + (w.rows - 1) * D + sub * 64, 64);
    Exp(mult, mult, 64); VB();
    Brcb(bc, mult, 8, {1,8}); VB();
    LoadWs(x, (stage == 4 ? p.s + w.id * Tile::state : DS(w, bank)) + offset, count);
    for (uint32_t c = 0; c < D; c += 64)
        Mul(x[c], x[c], bc, 64, 64, {1,1,0,16,16,1});
    VB();
    if (stage == 13) {
        LoadWs(y, bank + Tile::QSTATE + offset, count);
        Add(x, x, y, count); VB();
        LoadWs(y, bank + Tile::YSTATE + offset, count);
        Sub(x, x, y, count); VB();
        if (!w.chunk) {
            const auto t = p.output[DH0];
            Store(t, StateOffset(t, w, sub * 64), x, count);
            Fence<HardEvent::MTE3_MTE2>();
        }
    }
    if (stage == 4) return;
    if (!p.strategy) {
        if (w.chunk) StoreWs(p.ds + (w.id - 1) * Tile::state + offset, x, count);
    } else StoreWs(bank + Tile::STATE_BASE + offset, x, count);
}
CATLASS_DEVICE void SavedRows(Work w) {
    PrefixRows(w);
    const uint32_t part = 32 * D, pos = sub * part;
    const uint32_t count = Tile::state / 2, offset = sub * count;
    auto x = Ub(0);
    ReadHalf(x, SAVED_W, w);
    StoreWs(p.y + w.id * Tile::token + pos, x, part);
    ReadHalf(x, SAVED_R, w);
    StoreWs(p.r + w.id * Tile::token + pos, x, part);
    const auto states = p.input[SAVED_H];
    Load(x, states, w.id * states.strides[0] + offset, count);
    StoreWs(p.s + w.id * Tile::state + offset, x, count);
}
CATLASS_DEVICE void VectorRows(uint32_t stage, Work w, uint64_t bank) {
    const uint32_t part = 32 * D, pos = sub * part;
    if (stage == 0 || stage == 14) PackRows(w, bank, stage == 14);
    else if (stage == 2 || stage == 9) PrepRows(w, bank, stage == 9);
    else if (stage == 7) {
        ReadHalf(Ub(0), DO, w);
        StoreWs(bank + Tile::DO32 + pos, Ub(0), part);
        PackScores(w, bank, AQK);
    } else if (stage == 16) {
        if (TileGradients()) return;
        LoadWs(Ub(0), bank + Tile::DY + pos, part);
        Muls(Ub(0), Ub(0), -1.0f, part); VB();
        StoreWs(bank + Tile::DY + pos, Ub(0), part);
    } else if (stage == 18) {
        LoadWs(Ub(0), bank + Tile::DAWRITE + sub * 2048, 2048);
        LoadWs(Ub(8), bank + Tile::DAERASE + sub * 2048, 2048);
        if (TileGradients()) Sub(Ub(0), Ub(0), Ub(8), 2048);
        else Add(Ub(0), Ub(0), Ub(8), 2048);
        VB();
        StoreWs(bank + Tile::DA + sub * 2048, Ub(0), 2048);
    } else if (stage == 21) Local(w, bank);
    else StateRows(stage, w, bank);
}

// TND gradient output. Emit one strided transfer per 32-row tile, including
// narrowing on-chip for BF16/FP16 token gradients.
template<class Type>
CATLASS_DEVICE void WriteRows(Tensor t, Work w, uint32_t start, uint32_t rows,
                              LocalTensor<float> src) {
    GlobalTensor<Type> dst;
    dst.SetGlobalBuffer((__gm__ Type*)t.address);
    const auto offset = TokenOffset(t, w, start);
    DataCopyExtParams copy{uint16_t(rows), uint32_t(D * sizeof(Type)), 0,
                           uint32_t((t.strides[0] - D) * sizeof(Type)), 0};
    if constexpr (sizeof(Type) == 4) {
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(dst[offset], src, copy);
    } else {
        auto tmp = Ub(176).template ReinterpretCast<Type>();
        Cast(tmp, src, RoundMode::CAST_RINT, rows * D);
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(dst[offset], tmp, copy);
    }
    Fence<HardEvent::MTE3_V>();
    Fence<HardEvent::MTE3_MTE2>();
}
CATLASS_DEVICE void WriteHalf(Output output, Work w, uint32_t rows, LocalTensor<float> src) {
    const Tensor t = p.output[output];
    if (!rows) return;
    if (t.dtype == 0) WriteRows<float>(t, w, sub * 32, rows, src);
    else if (t.dtype == 1) WriteRows<bfloat16_t>(t, w, sub * 32, rows, src);
    else WriteRows<half>(t, w, sub * 32, rows, src);
}
CATLASS_DEVICE void SumRows(LocalTensor<float> x, uint32_t rows) {
    for (uint32_t step = 32; step; step >>= 1) {
        if (rows > step) {
            Add(x, x, x[step * D], (rows - step) * D);
            VB();
            rows = step;
        }
    }
}
CATLASS_DEVICE void TokenGrad(Work w, uint64_t bank, uint32_t rows, LocalTensor<float> tail, bool resident) {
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
        LoadWs(g, bank + Tile::GPREFIX + pos, n);
    }
    Exp(gamma, g, n); VB();
    LoadWs(dq, Q0(w, bank) + pos, n);
    LoadWs(db, bank + Tile::E0 + pos, n);
    Mul(dq, dq, gamma, n);
    Mul(db, db, gamma, n); VB();
    if (!resident) LoadWs(tmp, bank + Tile::QG + pos, n);
    Add(dq, dq, tmp, n); VB();
    Muls(dq, dq, p.scale, n);
    if (resident) Copy(tmp, dk, n);
    else LoadWs(tmp, bank + Tile::KT + pos, n);
    // Keep dY unsigned through both matrix products. Apply the sign here
    // and at dA accumulation instead of a separate dY read and write.
    Sub(db, tmp, db, n); VB();
    Mul(dk, db, b, n);
    Mul(db, db, k, n);
    Mul(q, dq, q, n); VB();
    Mul(tmp, db, b, n); VB();
    Add(q, q, tmp, n); VB();
    WriteHalf(DB, w, rows, db);
    LoadWs(last, bank + Tile::GPREFIX + (w.rows - 1) * D);
    for (uint32_t c = 0; c < D; c += 64)
        Sub(g[c], last[c], g[c], 64, rows, {1,1,1,16,0,16});
    VB();
    Exp(g, g, n); VB();
    LoadWs(tmp, bank + Tile::F + pos, n);
    Mul(tmp, tmp, g, n); VB();
    Mul(gamma, k, tmp, n);
    Add(dk, dk, tmp, n); VB();
    Sub(q, q, gamma, n); VB();
    SumRows(gamma, rows);
    Copy(tail, gamma);
    if (resident) Copy(tmp, dg, n);
    else LoadWs(tmp, bank + Tile::DO32 + pos, n);
    Add(dk, dk, tmp, n);
    Mul(tmp, tmp, k, n); VB();
    Sub(dg, q, tmp, n); VB();
    StoreWs(bank + Tile::DGLOCAL + pos, dg, n);
    WriteHalf(DQ, w, rows, dq);
    WriteHalf(DK, w, rows, dk);
    LoadWs(tmp, bank + Tile::DZ + pos, n);
    ReadHalf(q, V, w);
    ReadHalf(k, WG, w);
    Mul(q, q, tmp, n);
    Mul(k, k, tmp, n); VB();
    WriteHalf(DV, w, rows, k);
    WriteHalf(DWG, w, rows, q);
}
CATLASS_DEVICE void StateGrad(Work w, uint64_t bank, LocalTensor<float> tail) {
    auto x = Ub(0), y = Ub(32), partial = Ub(64), expLast = Ub(68);
    const uint32_t part = 64 * D;
    LoadWs(x, p.s + w.id * Tile::state + sub * part, part);
    LoadWs(y, DS(w, bank) + sub * part, part);
    Mul(x, x, y, part); VB();
    WholeReduceSum(partial, x, 64, 64, 1, 1, 16);
    WholeReduceSum(partial[64], x[64], 64, 64, 1, 1, 16);
    VB();
    Add(partial, partial, partial[64], 64);
    LoadWs(expLast, bank + Tile::GPREFIX + (w.rows - 1) * D + sub * 64, 64);
    Exp(expLast, expLast, 64); VB();
    Mul(partial, partial, expLast, 64); VB();
    Add(tail[sub * 64], tail[sub * 64], partial, 64); VB();
    StoreWs(bank + Tile::TAIL + sub * D, tail);
}
CATLASS_DEVICE void GateGrad(Work w, uint64_t bank) {
    auto dg = Ub(0), x = Ub(32), sig = Ub(64), da = Ub(96), tmp = Ub(128);
    auto a = Ub(166), tail = Ub(160), sum = Ub(162);
    const uint32_t n = w.rows * D;
    LoadWs(tail, bank + Tile::TAIL);
    LoadWs(sum, bank + Tile::TAIL + D);
    Add(tail, tail, sum, D); VB();
    LoadWs(dg, bank + Tile::DGLOCAL, n);
    for (uint32_t pos = n; pos; pos -= D) {
        Add(dg[pos - D], dg[pos - D], pos == n ? tail : dg[pos], D);
        VB();
    }
    if (p.gateMode != 2) {
        WriteRows<float>(p.output[DG], w, 0, w.rows, dg);
        return;
    }
    GateTile(w, x, a);
    for (uint32_t c = 0; c < D; c += 64)
        Mul(sig[c], x[c], a[c], 64, w.rows, {1,1,1,16,16,0});
    VB();
    SigmoidRows(sig, sig, tmp, n);
    Muls(tmp, sig, -1.0f, n); VB();
    Adds(tmp, tmp, 1.0f, n); VB();
    Mul(tmp, tmp, sig, n); VB();
    for (uint32_t c = 0; c < D; c += 64)
        Mul(tmp[c], tmp[c], a[c], 64, w.rows, {1,1,1,16,16,0});
    VB();
    Muls(tmp, tmp, p.lowerBound, n); VB();
    Mul(dg, dg, tmp, n); VB();
    Mul(da, dg, x, n); VB();
    WriteRows<float>(p.output[DG], w, 0, w.rows, dg);
    SumRows(dg, w.rows);
    SumRows(da, w.rows);
    const auto raw = p.raw + w.id * (2 * D);
    StoreWs(raw, dg);
    Zero(sum);
    ReduceSum(sum, da, tail, D); VB();
    StoreWs(raw + D, sum);
}
CATLASS_DEVICE void LocalRows(Work w, uint64_t bank, bool resident) {
    auto tail = Ub(160);
    Zero(tail);
    if (w.rows > sub * 32) {
        const uint32_t left = w.rows - sub * 32;
        TokenGrad(w, bank, left > 32 ? 32 : left, tail, resident);
    }
    StateGrad(w, bank, tail);
    CrossCoreSetFlag<1, PIPE_MTE3>(10);
    CrossCoreWaitFlag(10);
    if (!sub) GateGrad(w, bank);
}

CATLASS_DEVICE bool Tiled() {
    return D == 128 && p.keyDim == D && p.valueDim == D && p.packed &&
           !p.input[A].dtype && !p.input[AQK].dtype && !p.input[SAVED_H].dtype &&
           !p.input[H0].dtype && !p.input[DHT].dtype && !p.output[DH0].dtype &&
           !p.output[DG].dtype && p.heads <= UINT32_MAX / (D * sizeof(float));
}

CATLASS_DEVICE bool TileGradients() {
    return Tiled() && !p.input[QRSTD].address && !p.input[KRSTD].address &&
           (p.gateMode != 2 || p.safe);
}
// Center each channel's prefix before factoring the causal products into
// four GEMMs. Only use this factorization when all exponent magnitudes are
// bounded. Large decays keep the direct difference path.
CATLASS_DEVICE bool HasBands() {
    return Tiled() && p.gateMode == 2 && p.safe && p.chunkSize == C;
}
CATLASS_DEVICE void BandCube(uint64_t bank) {
    WaitVectors(6);
    const auto x = bank + Tile::DAWRITE, m = bank + Tile::DAERASE;
    Gemm<RM,RM>(x, bank + Tile::Z, bank + Tile::QG, C, D, C, C, D, D);
    Gemm<RM,RM>(m, bank + Tile::Z, bank + Tile::KT, C, D, C, C, D, D);
    Gemm<CM,RM>(x, bank + Tile::E, bank + Tile::DO32, C, D, C, C, D, D);
    Gemm<CM,RM>(m, bank + Tile::INTER_R, bank + Tile::RS, C, D, C, C, D, D);
    NotifyVectors(7);
}
CATLASS_DEVICE bool Bands(Work w, uint64_t bank) {
    const uint32_t n = 32 * D, pos = n * sub, off = sub * 2048;
    auto q0 = Ub(0), k0 = Ub(16), b0 = Ub(32), g = Ub(48);
    auto left = Ub(64), right = Ub(80), x = Ub(96), m = Ub(104);
    auto k = Ub(112), bk = Ub(128), q = Ub(144);
    auto center = Ub(160), test = Ub(162);
    LoadWs(center, bank + Tile::GPREFIX + (w.rows - 1) * D);
    Abs(test, center, D);
    Muls(center, center, 0.5f, D); VB();
    Max(test, test, test[64], 64); VB();
    WholeReduceMax(test[64], test, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    VB(); ScalarReady();
    bool direct = test.GetValue(64) > 80.0f || w.rows < C;
    if (!direct) {
        LoadWs(g, bank + Tile::GPREFIX + pos, n);
        for (uint32_t c = 0; c < D; c += 64)
            Sub(left[c], g[c], center[c], 64, 32, {1,1,1,16,16,0});
        VB();
        Muls(right, left, -1.0f, n); VB();
        Exp(left, left, n);
        Exp(right, right, n); VB();
        ReadHalf(k0, K, w);
        ReadHalf(b0, B, w);
        ReadHalf(q0, Q, w);
        Mul(bk, b0, k0, n);
        Mul(q, q0, left, n); VB();
        Mul(k, k0, right, n);
        Mul(bk, bk, left, n); VB();
        LoadWs(x, X(w, bank) + off, 2048);
        LoadWs(m, bank + Tile::DMAT + off, 2048);
        ClearUpper(x, sub * 32, false);
        ClearUpper(m, sub * 32, true);
        Muls(m, m, -1.0f, 2048); VB();
    } else {
        Zero(k, n);
        Zero(bk, n);
        Zero(q, n);
        Zero(x, 2048);
        Zero(m, 2048);
    }
    StoreWs(bank + Tile::Z + pos, k, n);
    StoreWs(bank + Tile::E + pos, q, n);
    StoreWs(bank + Tile::INTER_R + pos, bk, n);
    StoreWs(bank + Tile::DAWRITE + off, x, 2048);
    StoreWs(bank + Tile::DAERASE + off, m, 2048);
    NotifyCube(6);
    WaitCube(7);
    if (direct) { PairRows(w, bank); return false; }
    LoadWs(k, bank + Tile::QG + pos, n);
    LoadWs(bk, bank + Tile::KT + pos, n);
    LoadWs(q, bank + Tile::DO32 + pos, n);
    LoadWs(x, bank + Tile::RS + pos, n);
    Mul(k, k, left, n);
    Mul(bk, bk, left, n);
    Muls(q, q, p.scale, n); VB();
    Add(q, q, x, n); VB();
    Mul(q, q, right, n); VB();
    if (TileGradients()) return true;
    StoreWs(bank + Tile::QG + pos, k, n);
    StoreWs(bank + Tile::KT + pos, bk, n);
    StoreWs(bank + Tile::DO32 + pos, q, n);
    return false;
}

// Reduce up to 128 consecutive chunk partials per DMA. The second half of
// each record holds dA_log in lane 0. Other lanes of that half are unused.
CATLASS_DEVICE void ReduceTiles() {
    if (sub) return;
    auto sums = Ub(136), part = Ub(0);
    constexpr uint32_t stride = 2 * D;
    for (uint32_t h = cluster; h < p.heads; h += p.clusters) {
        Zero(sums, stride);
        for (uint32_t seq = 0; seq < p.sequences; ++seq) {
            const uint64_t n = meta.GetValue(uint64_t(seq) * 4 + 3);
            const auto first = meta.GetValue(uint64_t(seq) * 4 + 2) + uint64_t(h) * n;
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
                Add(sums, sums, part, stride); VB();
            }
        }
        const auto a = p.output[DALOG], b = p.output[DBIAS];
        Store(a, h * a.strides[0], sums[D], 1);
        if (b.address) Store(b, uint64_t(h) * (b.rank == 1 ? D : b.strides[0]), sums, D);
    }
}
