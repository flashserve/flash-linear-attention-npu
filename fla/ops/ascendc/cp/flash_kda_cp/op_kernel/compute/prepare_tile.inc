// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by flash_kda_cp.h. Keep declaration order.
// Prepare accesses only the current worker's scratch. Its local task
// and workspace indices start at zero, independent of the physical block.
// Keep the bounded-gate hot path free of per-tile fallback decisions.
// Both variants use the same TPipe, Cube code, message order and GM slots.
template<uint32_t Gate, bool OnePhysicalHead, bool NegateRhsK, bool aligned>
__aicore__ __attribute__((noinline)) void PrepareUnbounded(
    const KdaPrepare::PrepareKernelArgs& args, TPipe *pipe
#ifdef FLA_CP_OVERLAP_SCAN
    , GM_ADDR rows, uint32_t rowHeads
#endif
) {
    using PrepareVector = KdaPrepare::Arch22::Vector<1, Gate, bfloat16_t, bfloat16_t, OnePhysicalHead, NegateRhsK>;
#ifdef FLA_CP_OVERLAP_SCAN
    PrepareVector vector(args, rows, rowHeads);
#else
    PrepareVector vector(args);
#endif
    vector.Init(args, pipe, true);
    vector.template Process<aligned>();
}

template<uint32_t Gate, bool OnePhysicalHead = false, bool NegateRhsK = false>
#ifdef FLA_CP_OVERLAP_SCAN
__aicore__ inline void Prepare(const KdaPrepare::PrepareKernelArgs& args, GM_ADDR rows = nullptr, uint32_t rowHeads = 0)
#else
__aicore__ inline void Prepare(const KdaPrepare::PrepareKernelArgs& args)
#endif
{
    TPipe pipe;
#ifdef FLA_CP_ALIGNED_PREPARE
    constexpr bool aligned = OnePhysicalHead && Gate == 2;
#else
    constexpr bool aligned = false;
#endif
    if ASCEND_IS_AIV {
#ifdef FLA_CP_EXTENDED
        if (args.tiling.gateMode != 2 || args.directScores) {
            PrepareUnbounded<Gate,OnePhysicalHead,NegateRhsK,aligned>(args,&pipe
#ifdef FLA_CP_OVERLAP_SCAN
                , rows,rowHeads
#endif
            );
            return;
        }
#endif
        using PrepareVector = KdaPrepare::Arch22::Vector<1, Gate, bfloat16_t, bfloat16_t, OnePhysicalHead, NegateRhsK, true>;
#ifdef FLA_CP_OVERLAP_SCAN
        PrepareVector vector(args, rows, rowHeads);
#else
        PrepareVector vector(args);
#endif
        vector.Init(args, &pipe, true);
        vector.template Process<aligned>();
    }
    if ASCEND_IS_AIC {
        KdaPrepare::Arch22::Cube<1, Gate> cube(args);
        cube.Init(args, &pipe, true);
        cube.template Process<aligned>();
    }
}

// Direct-launch C0. All PEs use the same head-to-worker mapping.
// The packed test buffers are BNSD, the output is BSND.
template<uint32_t Gate>
__global__ __mix__(1, 2) void KdaC0(uint64_t ffts, GM_ADDR arena, GM_ADDR q, GM_ADDR k, GM_ADDR v,
                                   GM_ADDR gate, GM_ADDR beta, GM_ADDR aLog, GM_ADDR output, GM_ADDR meta,
                                   GM_ADDR entries, GM_ADDR tails, int epoch, int groups)
{
    util_set_ffts_config(ffts);
    const auto& view = *reinterpret_cast<__gm__ View*>(meta);
    int worker = GetBlockIdx();
    if ASCEND_IS_AIV {
        worker /= GetSubBlockNum();
    }
    arena += worker * GROUP_BYTES;
    auto& scratch = *reinterpret_cast<__gm__ Scratch*>(arena + SCRATCH_OFFSET);
    const int tokens = view.tokens;
    const int heads = view.heads;
    for (int h = worker; h < heads; h += groups) {
        const int ticket = (epoch - 1) * 128 + h + 1;
        for (int i = 0; i < view.segments; ++i) {
            const auto& desc = view.parts[i];
            Segment seg{desc.start, desc.stop, desc.from, desc.to, desc.part};
            auto* state = arena + STATE_OFFSET;
            if ASCEND_IS_AIV {
                const int offset = GetSubBlockIdx() * STATE_BYTES / 2;
                if (seg.from < 0) {
                    CopyHalf(state + offset, arena + STATE_OFFSET + STATE_BYTES + offset);
                }
                Transfer(arena, state, seg, ticket, true);
            }
            for (int t = seg.start; t < seg.stop; t += BT) {
                const int valid = seg.stop - t < BT ? seg.stop - t : BT;
                KdaPrepare::PrepareKernelArgs a{};
                Bind(a, scratch, valid);
                a.tiling.gateMode = Gate;
                const int pos = h * tokens + t;
                a.q = q + pos * K * 2;
                a.k = k + pos * K * 2;
                a.v = v + pos * K * 2;
                a.rawGate = gate + pos * K * 2;
                a.beta = beta + pos * 2;
                a.aLog = aLog + h * 4;
                Prepare<Gate>(a);
                if ASCEND_IS_AIC {
                    CubeStep(scratch, output + (t * heads + h) * K * 2, valid, heads * K);
                }
                if ASCEND_IS_AIV {
                    const auto offset = static_cast<uint64_t>(i * heads + h) * STATE_BYTES;
                    VectorStep(scratch, state, valid,
                               entries && t == seg.start ? entries + offset : nullptr,
                               tails && t + valid == seg.stop ? tails + offset : nullptr);
                }
            }
            if ASCEND_IS_AIV {
                Transfer(arena, state, seg, ticket, false);
            }
        }
    }
}
