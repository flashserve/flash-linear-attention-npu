// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
template<uint32_t Gate>
// Share Prepare across call sites in large DAV_2201 specializations to
// keep relative jumps in range.
#ifdef FLA_CP_OUTLINE_PREPARE
__aicore__ __attribute__((noinline))
#else
__aicore__ inline
#endif
void PrepareBatch(__gm__ ScanGroup& group, const Inputs& src, int h, int pos, int span,
                                   int offset = 0, GM_ADDR workspace = nullptr, GM_ADDR tail = nullptr, GM_ADDR rows = nullptr
#ifdef FLA_CP_SCAN_VARIANT
                                   , __gm__ ScanCache* extra = nullptr, int localPieces = 0, int headStep = 0
#endif
                                   )
{
    const int count = (span + BT - 1) / BT;
    KdaPrepare::PrepareKernelArgs a{};
#ifdef FLA_CP_SCAN_VARIANT
    Bind(a, extra ? *extra : group.cache, span);
#else
    Bind(a, group.cache, span);
#endif
    if (workspace) {
        a.workspace = workspace;
        if (tail) a.qgScaled = tail;
        a.gk += offset * K * sizeof(float);
        a.w += offset * TILE * sizeof(bfloat16_t);
        a.u += offset * TILE * sizeof(bfloat16_t);
        a.kg += offset * TILE * sizeof(bfloat16_t);
        if constexpr (!OVERLAP_SCAN) {
            a.qgScaled += offset * TILE * sizeof(bfloat16_t);
        }
        a.aqk += offset * BT * BT * sizeof(bfloat16_t);
    }
    // Keep the FP32 inverse shared by all input transforms.
    a.tiling.normMode = src.mode & Contract::Norm;
    a.tiling.betaMode = (src.mode & Contract::Sigmoid) != 0;
    a.tiling.gateMode = (src.mode & Contract::RawGate) ? (src.bound < 0 ? 2 : 1) : 0;
    a.tiling.scale = src.scale;
    a.tiling.lowerBound = src.bound;
    a.tiling.totalChunks = count;
    // For an even number of full chunks, reinterpret the
    // two halves of this one head as independent work for
    // the two AIVs. Both still use the same physical A_log.
    if (span % (2 * BT) == 0) {
        a.tiling.seqLen = span / 2;
        a.tiling.totalChunks = count / 2;
        a.tiling.qkHeadNum = a.tiling.valueHeadNum = 2;
        a.tiling.headsPerPartition = 2;
    }
#ifdef FLA_CP_SCAN_VARIANT
    if (localPieces) {
        // Each subcore starts from that head's own Q/K group, values and A_log.
        // An inactive lane still initializes its table, so it uses the first head.
        if ASCEND_IS_AIV {
            if (localPieces == 2 && GetSubBlockIdx()) h += headStep;
        }
        // Cube stores each U to a separate padded tile. No W is needed.
        a.w = nullptr;
        a.tiling.totalChunks = 1;
        a.tiling.qkHeadNum = a.tiling.valueHeadNum = localPieces;
        a.tiling.headsPerPartition = localPieces;
    }
#endif
    // pos is always rank-local, independent of the current window size.
    const uint64_t row = static_cast<uint64_t>(h) * src.tokens + pos;
    const uint64_t offsetBytes = row * K * sizeof(bfloat16_t);
    // Map the logical value head before Prepare splits its token interval
    // between the two AIVs. The virtual lane index is not a Q/K head.
    const int qkHead = h / src.qkGroup;
    const uint64_t qkBytes = RowBytes(qkHead, src.tokens, pos);
    a.q = src.q + qkBytes;
    a.k = src.k + qkBytes;
    a.v = src.v + offsetBytes;
#ifdef FLA_CP_EXTENDED
#ifdef FLA_CP_IO
#ifdef FLA_CP_SEGMENTS
    // Dynamic segments have a single output pass and never replay.
    a.io = src.io;
#else
    a.inputView = src.io;
    a.io = src.savePrepare ? src.io : nullptr;
#endif
    a.valueRow = row;
    a.qkRow = qkBytes / (K * sizeof(bfloat16_t));
    a.ownsQk = h % src.qkGroup == 0;
#endif
    static_assert(BT == Contract::ScoreChunk);
    a.directScores = !a.tiling.normMode && src.tokens <= Contract::DirectScoreTokens;
#ifdef FLA_CP_IO
    // A single panel may also use direct dots for exported scores.
    // Check the requested outputs, not this pass's write permission.
    if (src.tokens <= Contract::ScoreChunk / 4 && src.io && src.io->aqk) a.directScores = true;
#endif
    a.tiling.hasDtBias = src.bias != nullptr;
    if (a.tiling.hasDtBias) a.dtBias = src.bias + uint64_t(h) * K * sizeof(float);
    a.gateFloat = (src.mode & Contract::GateFloat) != 0;
    a.betaFloat = (src.mode & Contract::BetaFloat) != 0;
    a.rawGate = src.gate + row * K * (a.gateFloat ? sizeof(float) : sizeof(bfloat16_t));
    a.beta = src.beta + row * (a.betaFloat ? sizeof(float) : sizeof(bfloat16_t));
#else
    a.rawGate = src.gate + offsetBytes;
    a.beta = src.beta + row * sizeof(bfloat16_t);
#endif
#ifdef FLA_CP_IO
    if (src.io) {
        auto strides = src.io->stride;
        a.q = src.q + (strides[0][0]*qkHead + strides[0][1]*pos)*2;
        a.k = src.k + (strides[1][0]*qkHead + strides[1][1]*pos)*2;
        a.v = src.v + (strides[2][0]*h + strides[2][1]*pos)*2;
        a.rawGate = src.gate + (strides[3][0]*h + strides[3][1]*pos)*(a.gateFloat ? 4 : 2);
        a.beta = src.beta + (strides[4][0]*h + strides[4][1]*pos)*(a.betaFloat ? 4 : 2);
    }
#endif
    a.aLog = (src.mode & Contract::HasAlpha) ? src.aLog + h * 4 : nullptr;
#ifdef FLA_CP_OVERLAP_SCAN
    auto dst = src.output + RowBytes(pos, src.heads, h);
#ifdef FLA_CP_COLUMNS
    if (rows) {
        // U and the final result share a column owner. Both cores need
        // the entire Qg row, so it lives in U's original cache instead.
#ifdef FLA_CP_RAGGED
        a.u = dst;
        a.uHeads = src.heads;
        a.shortU = Bytes(group.cache.x);
#else
        a.u = dst;
        a.uHeads = src.heads;
#endif
    }
#endif
    Prepare<Gate, true, LOCAL_X>(a, rows ? rows : dst, rows ? 1 : src.heads);
#else
    Prepare<Gate, true, LOCAL_X>(a);
#endif
}

// Paired uses separate Qg scratch for each head (qg, x). Columns
// shares Qg within a team and stores partial U in that bank's x.
// These lanes are otherwise used only by the single-head replay.
template<uint32_t Gate, bool Ragged>
__aicore__ inline void PrepareOwner(__gm__ ScanGroup& group, const Inputs& src, int h, int pos, int span,
                                    int offset, GM_ADDR workspace, GM_ADDR rows, bool mate = false)
{
    if constexpr (!Ragged) {
        PrepareBatch<Gate>(group, src, h, pos, span, offset, workspace, nullptr, rows);
    } else {
        const int paired = span / (2 * BT) * (2 * BT);
        // Keep the two-AIV mapping for complete jobs. Only the odd chunk
        // and short chunk share one single-head Prepare invocation.
        for (int done = 0; done < span;) {
            const int n = !done && paired ? paired : span - done;
            const int tile = offset + done / BT;
            auto& cache = group.cache;
            auto qg = mate ? Bytes(cache.x) : Bytes(cache.qg);
            const int valid = n % BT;
            if (valid) {
                const int last = tile + n / BT;
                // Clear only private padding, never the following sequence.
                // The second lane is idle on this single-head job.
                if ASCEND_IS_AIV {
                    if (GetSubBlockIdx() == 0) {
                        TPipe pipe;
                        LocalTensor<bfloat16_t> zero(TPosition::VECCALC, 0, TILE);
                        Duplicate(zero, bfloat16_t(0), TILE);
                        Fence<HardEvent::V_MTE3>(pipe);
                        const int start = last * TILE + valid * K, count = (BT - valid) * K;
                        DataCopy(Gm<bfloat16_t>(Bytes(cache.w))[start], zero, count);
                        DataCopy(Gm<bfloat16_t>(Bytes(cache.kg))[start], zero, count);
                        auto u = rows ? Bytes(cache.x) : Bytes(cache.u + last * TILE);
                        DataCopy(Gm<bfloat16_t>(u)[valid * K], zero, count);
                        DataCopy(Gm<bfloat16_t>(qg)[valid * K], zero, count);
                        DataCopy(Gm<bfloat16_t>(Bytes(cache.aqk))[(last * BT + valid) * BT], zero, (BT - valid) * BT);
                        Fence<HardEvent::MTE3_V>(pipe);
                        Fence<HardEvent::MTE3_MTE2>(pipe);
                    }
                }
            }
            PrepareBatch<Gate>(group, src, h, pos + done, n, tile, workspace, qg,
                               rows ? rows + done * K * sizeof(bfloat16_t) : nullptr);
            done += n;
        }
    }
}
