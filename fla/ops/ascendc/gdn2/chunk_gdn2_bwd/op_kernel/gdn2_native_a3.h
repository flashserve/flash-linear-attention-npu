#pragma once
#include "gdn2_kernel.h"

// Dense A3 fast path. The public gate and cache tensors stay BF16.
// Intermediates and all Cube accumulators are FP32.
namespace Gdn2 {
class Native128 : public Kernel<128> {
    static constexpr uint32_t D = 128;
    using Tile = BankLayout<D>;

public:
    using Params = Gdn2::Params;
    CATLASS_DEVICE void operator()(Params const &params)
    {
        p = params;
        ws.SetGlobalBuffer((__gm__ float *)p.workspace);
        if ASCEND_IS_AIC {
            cluster = GetBlockIdx();
            SetHF32Mode(false);
            CubeStart();
        }
        if ASCEND_IS_AIV {
            cluster = GetBlockIdx() / GetSubBlockNum();
            sub = GetSubBlockIdx();
        }
        if ASCEND_IS_AIV {
            InitTriangleMasks();
        }
        if (p.input[SAVED_W].address) {
            if ASCEND_IS_AIV {
                LoadSavedStates();
            }
            SyncAll<false>();
        } else {
            Independent();
            SyncAll<false>();
            Chains(1, false);
            if (!p.strategy)
                SyncAll<false>();
        }
        if (p.strategy == 0) {
            Windowed();
        } else {
            Chains(5, true);
            SyncAll<false>();
        }
        if ASCEND_IS_AIC {
            CubeFinish();
        }
        if ASCEND_IS_AIV {
            ReduceTiles();
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    CATLASS_DEVICE uint64_t X(Work, uint64_t b)
    {
        return b + Tile::XLOCAL;
    }
    CATLASS_DEVICE uint64_t Q0(Work, uint64_t b)
    {
        return b + Tile::Q0LOCAL;
    }
    CATLASS_DEVICE uint64_t DR(Work w, uint64_t b)
    {
        return p.strategy ? b + Tile::DRLOCAL : p.dr + w.first * Tile::token;
    }
    CATLASS_DEVICE uint64_t DS(Work w, uint64_t b)
    {
        if (p.strategy && (w.chunk & 1))
            return b + Tile::STATE_BASE;
        return p.strategy ? b + Tile::DSLOCAL : p.ds + w.first * Tile::state;
    }
    CATLASS_DEVICE Work At(uint64_t id)
    {
        const uint64_t length = p.tokens / p.sequences;
        const uint64_t chunks = (length + C - 1) / C;
        Work w;
        w.id = id;
        w.chunks = chunks;
        w.chunk = id % chunks;
        w.first = chunks <= 64 ? id : ((id / chunks) * 65 + w.chunk % 65);
        w.seq = (id / chunks) / p.heads;
        w.head = (id / chunks) % p.heads;
        w.start = w.seq * length + uint64_t(w.chunk) * C;
        w.rows = (w.chunk + 1 < chunks) ? C : length - uint64_t(w.chunk) * C;
        return w;
    }
    CATLASS_DEVICE uint64_t TokenOffset(Tensor t, Work w, uint32_t row)
    {
        return (w.start + row) * t.strides[0] + w.head * D;
    }
    uint32_t inSlot = 0, abSlot = 0, outSlot = 0;
    CATLASS_DEVICE void CubeStart()
    {
        for (uint32_t i = 0; i < 2; ++i) {
            SetFlag<HardEvent::MTE1_MTE2>(i);
            SetFlag<HardEvent::M_MTE1>(i);
            SetFlag<HardEvent::FIX_M>(i);
        }
    }
    CATLASS_DEVICE void CubeFinish()
    {
        for (uint32_t i = 0; i < 2; ++i) {
            WaitFlag<HardEvent::MTE1_MTE2>(i);
            WaitFlag<HardEvent::M_MTE1>(i);
            WaitFlag<HardEvent::FIX_M>(i);
        }
    }
    // On the 128-channel path m*k never exceeds 8192 floats. The L1
    // input pairs occupy 2*32 KiB + 2*64 KiB. Each bank uses the remaining
    // 160 KiB for dO (later dZ), the incoming state, and its gradient.
    // Cache offsets are in KiB, positive on fill and negative on a hit.
    template <class LA, class LB, bool Start = true, bool Finish = true, int32_t CacheA = 0, int32_t CacheB = 0,
              class Element = float, uint32_t step = 256 / sizeof(Element)>
    CATLASS_DEVICE void Product128(GlobalTensor<Element> a, GlobalTensor<Element> b, GlobalTensor<float> c, uint32_t m,
                                   uint32_t n, uint32_t k, uint32_t lda, uint32_t ldb, uint32_t ldc,
                                   uint32_t resultSlot = 2, uint32_t owner = 0)
    {
        using MM =
            Catlass::Gemm::Block::BlockMmad<Catlass::Gemm::MmadAtlasA2Pingpong<false>,
                                            Catlass::GemmShape<128, 128, 128>, Catlass::GemmShape<128, 128, step>,
                                            Catlass::Gemm::GemmType<Element, LA>, Catlass::Gemm::GemmType<Element, LB>,
                                            Catlass::Gemm::GemmType<float, RM>>;
        using AL1 = typename MM::LayoutAInL1;
        using BL1 = typename MM::LayoutBInL1;
        using AL0 = typename MM::LayoutAInL0;
        using BL0 = typename MM::LayoutBInL0;
        using CL0 = typename MM::LayoutCInL0;
        typename MM::CopyGmToL1A loadA;
        typename MM::CopyGmToL1B loadB;
        typename MM::CopyL1ToL0A moveA;
        typename MM::CopyL1ToL0B moveB;
        typename MM::TileMmad multiply;
        constexpr uint32_t l1Bytes = 128 * 128 * sizeof(float);
        constexpr uint32_t abBytes = 128 * 64 * sizeof(float);
        constexpr uint32_t cBytes = 128 * 128 * sizeof(float);
        static_assert(Arch::L1_SIZE >= 512 * 1024 && Arch::L0A_SIZE >= 2 * abBytes && Arch::L0B_SIZE >= 2 * abBytes &&
                      Arch::L0C_SIZE >= 2 * cBytes);
        const uint32_t i = inSlot;
        inSlot ^= 1;
        const uint32_t r = resultSlot < 2 ? resultSlot : outSlot;
        if (resultSlot >= 2)
            outSlot ^= 1;
        const uint32_t aOff = CacheA ? (owner * 160 + (CacheA > 0 ? CacheA : -CacheA)) * 1024 : i * abBytes;
        const uint32_t bOff = CacheB ? (owner * 160 + (CacheB > 0 ? CacheB : -CacheB)) * 1024 : (i + 1) * l1Bytes;
        auto a1 = resource.l1Buf.template GetBufferByByte<Element>(aOff);
        auto b1 = resource.l1Buf.template GetBufferByByte<Element>(bOff);
        auto c0 = resource.l0CBuf.template GetBufferByByte<float>(r * cBytes);
        auto al1 = AL1::template MakeLayout<Element>(m, k);
        auto bl1 = BL1::template MakeLayout<Element>(k, n);
        WaitFlag<HardEvent::MTE1_MTE2>(i);
        if constexpr (CacheA >= 0)
            loadA(a1, a, al1, LA(m, k, lda));
        if constexpr (CacheB >= 0)
            loadB(b1, b, bl1, LB(k, n, ldb));
        SetFlag<HardEvent::MTE2_MTE1>(i);
        const auto al0 = AL0::template MakeLayout<Element>(m, step);
        const auto bl0 = BL0::template MakeLayout<Element>(step, n);
        WaitFlag<HardEvent::MTE2_MTE1>(i);
        for (uint32_t base = 0; base < k; base += step) {
            const uint32_t j = abSlot;
            abSlot ^= 1;
            auto a0 = resource.l0ABuf.template GetBufferByByte<Element>(j * abBytes);
            auto b0 = resource.l0BBuf.template GetBufferByByte<Element>(j * abBytes);
            WaitFlag<HardEvent::M_MTE1>(j);
            moveA(a0, a1[al1.GetOffset(Catlass::MatrixCoord(0, base))], al0, al1);
            moveB(b0, b1[bl1.GetOffset(Catlass::MatrixCoord(base, 0))], bl0, bl1);
            if (base + step == k)
                SetFlag<HardEvent::MTE1_MTE2>(i);
            SetFlag<HardEvent::MTE1_M>(j);
            if (Start && base == 0)
                WaitFlag<HardEvent::FIX_M>(r);
            WaitFlag<HardEvent::MTE1_M>(j);
            multiply(c0, a0, b0, m, n, step, Start && base == 0, 0);
            SetFlag<HardEvent::M_MTE1>(j);
        }
        if constexpr (Finish) {
            typename MM::CopyL0CToGm store;
            const auto cl0 = CL0::MakeLayoutInL0C(Catlass::MakeCoord(m, n));
            SetFlag<HardEvent::M_FIX>(r);
            WaitFlag<HardEvent::M_FIX>(r);
            store(c, c0, RM(m, n, ldc), cl0);
            SetFlag<HardEvent::FIX_M>(r);
        }
    }
    template <class LA, class LB>
    CATLASS_DEVICE void Gemm(uint64_t a, uint64_t b, uint64_t c, uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                             uint32_t ldb, uint32_t ldc)
    {
        Product128<LA, LB>(ws[a], ws[b], ws[c], m, n, k, lda, ldb, ldc);
    }
    CATLASS_DEVICE bool DirectDout(Work w)
    {
        return p.input[SAVED_W].address && w.rows == C && p.input[DO].strides[0] <= 65535;
    }
    // For short batches, use a pair of resident groups per state chain.
    // Their 64-column stripes share K. Private bank matrices use compact rows.
    CATLASS_DEVICE bool SplitV()
    {
        return p.strategy == 0 && uint64_t(p.sequences) * p.heads <= p.clusters / 2;
    }
    CATLASS_DEVICE uint32_t VColumn()
    {
        return (cluster & 1u) * 64;
    }
    CATLASS_DEVICE bool ZeroTerminal(Work w)
    {
        return !p.input[DHT].address && w.chunk + 1 == w.chunks;
    }
    CATLASS_DEVICE bool ZeroStart(Work w)
    {
        return !p.input[SAVED_W].address && !p.input[H0].address && !w.chunk;
    }
    CATLASS_DEVICE void Cube(uint32_t stage, Work w, uint64_t bank)
    {
        if (stage == 3 && ZeroStart(w))
            return;
        if (stage == 5 && w.chunk + 1 == w.chunks)
            return;
        uint64_t y = p.y + w.id * Tile::token, r = p.r + w.id * Tile::token, s = p.s + w.id * Tile::state;
        if (stage == 15 && p.input[SAVED_W].address) {
            s = bank + Tile::STATE_UPDATE;
            r = bank + Tile::RS;
        }
        uint64_t x = X(w, bank), q0 = Q0(w, bank), dr = DR(w, bank), ds = DS(w, bank);
        const uint32_t owner = bank == Bank(0) ? 0 : 1;
        if (stage == 1) {
            Product128<RM, RM, true, true, 192>(ws[bank + Tile::A32], ws[bank + Tile::E], ws[y], C, D, C, C, D, D, 2,
                                                owner);
            Product128<RM, RM, true, true, -192>(ws[bank + Tile::A32], ws[bank + Tile::Z], ws[r], C, D, C, C, D, D, 2,
                                                 owner);
            return;
        }
        if (SplitV() && (stage == 3 || stage == 5 || stage == 10)) {
            const auto col = VColumn();
            if (stage == 3) {
                Product128<RM, RM>(ws[y], ws[s + col], ws[bank + Tile::RS], C, 64, D, D, D, 64);
            } else if (stage == 5) {
                Product128<CM, RM>(ws[bank + Tile::KT], ws[r + col], ws[bank + Tile::STATE_UPDATE], D, 64, C, D, D, 64);
            } else {
                auto dout = ws[bank + Tile::DO32];
                if (ZeroTerminal(w)) {
                    Product128<CM, RM, true, true, 0, 192>(ws[bank + Tile::J], dout, ws[dr + col], C, 64, C, C, 64, D,
                                                           owner, owner);
                } else {
                    Product128<CM, RM, true, false, 0, 192>(ws[bank + Tile::J], dout, ws[dr + col], C, 64, C, C, 64,
                                                            D, owner, owner);
                    Product128<RM, RM, false, true>(ws[bank + Tile::KT], ws[ds + col], ws[dr + col], C, 64, D, D, D, D,
                                                    owner);
                }
                SetFlag<HardEvent::FIX_MTE2>(EVENT_ID2);
                Product128<CM, RM, true, false, 0, -192>(ws[bank + Tile::QG], dout, ws[bank + Tile::YSTATE], D, 64, C,
                                                         D, 64, 64, owner, owner);
                WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID2);
                Product128<CM, RM, false, true>(ws[y], ws[dr + col], ws[bank + Tile::YSTATE], D, 64, C, D, D, 64,
                                                owner);
            }
            return;
        }
        if (stage == 10) {
            const uint32_t slot = owner;
            // Form dR directly in L0C and keep dO for the state update.
            auto dout = ws[bank + Tile::DO32];
            if (ZeroTerminal(w) && w.rows <= 16) {
                Product128<CM, RM, true, true, 0, 192, float, 16>(ws[bank + Tile::J], dout, ws[dr],
                    C, D, 16, C, D, D, slot, owner);
                SetFlag<HardEvent::FIX_MTE2>(EVENT_ID2);
                Product128<CM, RM, true, false, 0, -192, float, 16>(ws[bank + Tile::QG], dout, ws[bank + Tile::YSTATE],
                    D, D, 16, D, D, D, slot, owner);
                WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID2);
                Product128<CM, RM, false, true, 0, 0, float, 16>(ws[y], ws[dr], ws[bank + Tile::YSTATE],
                    D, D, 16, D, D, D, slot);
                return;
            }
            if (ZeroTerminal(w)) {
                Product128<CM, RM, true, true, 0, 192>(ws[bank + Tile::J], dout, ws[dr], C, D, C, C, D, D, slot,
                                                       owner);
            } else {
                Product128<CM, RM, true, false, 0, 192>(ws[bank + Tile::J], dout, ws[dr], C, D, C, C, D, D, slot,
                                                        owner);
                Product128<RM, RM, false, true, 0, 288>(ws[bank + Tile::KT], ws[ds], ws[dr], C, D, D, D, D, D, slot,
                                                        owner);
            }
            SetFlag<HardEvent::FIX_MTE2>(EVENT_ID2);
            Product128<CM, RM, true, false, 0, -192>(ws[bank + Tile::QG], dout, ws[bank + Tile::YSTATE], D, D, C, D, D,
                                                     D, slot, owner);
            WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID2);
            Product128<CM, RM, false, true>(ws[y], ws[dr], ws[bank + Tile::YSTATE], D, D, C, D, D, D, slot);
            return;
        }
        if (stage == 15) {
            // dZ = A^T dR. Associate the state product with dZ instead of
            // materializing dY. A cached residual may include rounding, so the
            // inverse derivative on the saved path still uses original E and Z.
            const auto dz = bank + Tile::DZ, e0 = bank + Tile::E0;
            if (DirectDout(w)) {
                // dO and both saved matrices are BF16. Feed their original bytes
                // directly to Cube. The output and the complete K reduction stay FP32.
                const auto d = p.input[DO], v = p.input[SAVED_R], h = p.input[SAVED_H];
                GlobalTensor<bfloat16_t> grad, residual, state;
                grad.SetGlobalBuffer((__gm__ bfloat16_t *)d.address);
                residual.SetGlobalBuffer((__gm__ bfloat16_t *)v.address);
                state.SetGlobalBuffer((__gm__ bfloat16_t *)h.address);
                const auto doOff = TokenOffset(d, w, 0);
                const auto rOff = w.seq * v.strides[0] + w.head * v.strides[1] + uint64_t(w.chunk) * C * v.strides[2];
                const auto sOff = (uint64_t(w.seq) * w.chunks + w.chunk) * h.strides[0] + w.head * h.strides[1];
                Product128<RM, CM, true, true, 192>(grad[doOff], residual[rOff], ws[x], C, C, D, d.strides[0], D, C, 2,
                                                    owner);
                Product128<RM, CM, true, true, -192>(grad[doOff], state[sOff], ws[q0], C, D, D, d.strides[0], D, D, 2,
                                                     owner);
                // X and Q0 have no dependency on the freshly packed matrices.
                if (!p.strategy) WaitVectors(4 + owner);
            } else {
                auto dout = ws[bank + Tile::DO32];
                if (p.strategy && !(ZeroTerminal(w) && w.rows <= 16)) {
                    Product128<RM, CM, true, true, -192>(dout, ws[r], ws[x], C, C, D, D, D, C, 2, owner);
                } else {
                    Product128<RM, CM, true, true, 192>(dout, ws[r], ws[x], C, C, D, D, D, C, 2, owner);
                }
                Product128<RM, CM, true, true, -192, 224>(dout, ws[s], ws[q0], C, D, D, D, D, D, 2, owner);
            }
            Gemm<CM, RM>(bank + Tile::A32, dr, dz, C, D, C, C, D, D);
            SetFlag<HardEvent::FIX_MTE2>(EVENT_ID2);
            if (ZeroTerminal(w)) {
                WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID2);
                Product128<RM, CM, true, true, 192>(ws[dz], ws[s], ws[e0], C, D, D, D, D, D, 2, owner);
            } else if (p.strategy && !DirectDout(w)) {
                // Same ND-to-NZ bytes for RM(dS) and CM(dS^T).
                Product128<RM, CM, true, true, 0, -288>(ws[r], ws[ds], ws[bank + Tile::F], C, D, D, D, D, D, 2, owner);
                WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID2);
                Product128<RM, CM, true, true, 192, -224>(ws[dz], ws[s], ws[e0], C, D, D, D, D, D, 2, owner);
            } else {
                Gemm<RM, CM>(r, ds, bank + Tile::F, C, D, D, D, D, D);
                WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID2);
                Product128<RM, CM, true, true, 192>(ws[dz], ws[s], ws[e0], C, D, D, D, D, D, 2, owner);
            }
            if (p.input[SAVED_W].address) {
                SetFlag<HardEvent::FIX_MTE2>(EVENT_ID2);
                Product128<RM, CM, true, false, -192>(ws[dz], ws[bank + Tile::Z], ws[bank + Tile::DA], C, C, D, D, D, C,
                                                      0, owner);
                WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID2);
                Product128<RM, CM, false, true>(ws[e0], ws[bank + Tile::E], ws[bank + Tile::DA], C, C, D, D, D, C, 0);
                SetFlag<HardEvent::FIX_MTE2>(EVENT_ID2);
                WaitFlag<HardEvent::FIX_MTE2>(EVENT_ID2);
                Gemm<RM, CM>(bank + Tile::DA, bank + Tile::A32, bank + Tile::DMAT, C, C, C, C, C, C);
            } else {
                Product128<RM, CM, true, true, -192>(ws[dz], ws[r], ws[bank + Tile::DMAT], C, C, D, D, D, C, 2, owner);
            }

            return;
        }
        if (stage == 3)
            Gemm<RM, RM>(y, s, bank + Tile::RS, C, D, D, D, D, D);
        if (stage == 5)
            Gemm<CM, RM>(bank + Tile::KT, r, bank + Tile::STATE_UPDATE, D, D, C, D, D, D);
    }
    template <uint32_t S>
    CATLASS_DEVICE void Step(Work first, Work second, bool a, bool b)
    {
        for (uint32_t slot = 0; slot < 2; ++slot) {
            if (!(slot == 0 ? a : b))
                continue;
            const auto w = slot == 0 ? first : second;
            const auto bank = Bank(slot);
            if ASCEND_IS_AIC {
                if constexpr (S == 3 || S == 5 || S == 10 || S == 15) {
                    WaitVectors(S == 15 ? 4 + slot : slot);
                    Cube(S, w, bank);
                    NotifyVectors(S == 15 ? 8 + slot : 2 + slot);
                    if constexpr (S == 15) BandCube(w, bank);
                }
            }
            if ASCEND_IS_AIV {
                if constexpr (S == 4 || S == 6 || S == 13)
                    WaitCube(2 + slot);
                if constexpr (S == 2 || S == 4 || S == 6 || S == 9 || S == 11 || S == 13 || S == 14 || S == 21)
                    VectorRows(S, w, bank);
                if constexpr (S == 2 || S == 9)
                    NotifyCube(slot);
                if constexpr (S == 14)
                    NotifyCube(4 + slot);
            }
        }
    }
    CATLASS_DEVICE void Batch(uint32_t phase, Work a, Work b, bool x, bool y)
    {
        if (phase == 1) {
            Step<2>(a, b, x, y);
            Step<3>(a, b, x, y);
            Step<4>(a, b, x, y);
            Step<5>(a, b, x, y);
            Step<6>(a, b, x, y);
            return;
        }
        // Stage 10 reads Aqk from J. Refill the separate A32 bank and
        // expand saved operands while Cube is processing both dR tiles.
        Step<9>(a, b, x, y);
        Step<10>(a, b, x, y);
        Step<14>(a, b, x, y);
        Step<11>(a, b, x, y);
        Step<13>(a, b, x, y);
        Step<15>(a, b, x, y);
        Step<21>(a, b, x, y);
    }
    CATLASS_DEVICE Work InRange(uint64_t i, uint32_t start, uint32_t chunks, uint32_t advance, bool local)
    {
        // While paired groups finish the recurrence, each single group can
        // start its own head. Exclude those tiles from the shared pass.
        const uint64_t chains = uint64_t(p.sequences) * p.heads;
        if (local)
            return At(cluster * uint64_t(chunks) + start + i / p.clusters);
        if (advance) {
            const uint64_t paired = chains - p.clusters;
            if (i < advance * 2 * paired) {
                const uint64_t head = i % (2 * paired);
                return At((head < paired ? head : head + p.clusters - paired) * chunks + start + i / (2 * paired));
            }
            i += advance * (p.clusters - paired);
        }
        return At((i % chains) * chunks + start + i / chains);
    }
    // Prepare two local gradient tiles, then refill a bank as soon as
    // its own token gradients have retired. This lets Cube start the next
    // chunk while Vector is still finishing its neighbour.
    CATLASS_DEVICE void Publish(Work w, uint32_t slot)
    {
        const bool early = DirectDout(w);
        if (early)
            NotifyCube(slot);
        VectorRows(14, w, Bank(slot));
        NotifyCube(early ? 4 + slot : slot);
    }
    CATLASS_DEVICE void Slices(uint32_t rows, uint32_t start, uint32_t chunks, uint32_t advance, bool local)
    {
        const uint64_t chains = uint64_t(p.sequences) * p.heads;
        const uint64_t count = local ? uint64_t(advance) * p.clusters
                                     : chains * rows - advance * (2 * p.clusters - chains);
        const uint64_t stride = p.clusters;
        if ASCEND_IS_AIC {
            uint32_t slot = 0;
            for (uint64_t id = cluster; id < count; id += stride) {
                const auto w = InRange(id, start, chunks, advance, local);
                WaitVectors(slot);
                Cube(15, w, Bank(slot));
                NotifyVectors(8 + slot);
                BandCube(w, Bank(slot));
                slot ^= 1;
            }
        }
        if ASCEND_IS_AIV {
            if (cluster < count)
                Publish(InRange(cluster, start, chunks, advance, local), 0);
            if (cluster + stride < count)
                Publish(InRange(cluster + stride, start, chunks, advance, local), 1);
            uint32_t slot = 0;
            for (uint64_t id = cluster; id < count; id += stride) {
                Local(InRange(id, start, chunks, advance, local), Bank(slot));
                if (id + 2 * stride < count)
                    Publish(InRange(id + 2 * stride, start, chunks, advance, local), slot);
                slot ^= 1;
            }
        }
    }
    // For one chain per group, the next tile may be expanded during
    // the current Cube contraction. Publish the prepared bank only after
    // both halves of its input state gradient have been written.
    CATLASS_DEVICE void StreamChain(uint64_t base, uint32_t start, uint32_t end, bool back)
    {
        if ASCEND_IS_AIV {
            auto first = At(base + (back ? end - 1 : start));
            PrepRows(first, Bank(0), back);
        }
        for (uint32_t j = 0; j < end - start; ++j) {
            const auto w = At(base + (back ? end - 1 - j : start + j));
            const uint32_t slot = j & 1;
            const auto bank = Bank(slot);
            if ASCEND_IS_AIC {
                WaitVectors(slot);
                Cube(back ? 10 : 3, w, bank);
                NotifyVectors(2 + slot);
                if (!back) {
                    WaitVectors(slot);
                    Cube(5, w, bank);
                    NotifyVectors(2 + slot);
                }
            }
            if ASCEND_IS_AIV {
                NotifyCube(slot);
                if (j + 1 < end - start)
                    PrepRows(At(back ? w.id - 1 : w.id + 1), Bank(slot ^ 1), back);
                if (back)
                    StateRows(11, w, bank);
                WaitCube(2 + slot);
                if (back)
                    StateRows(13, w, bank);
                else {
                    StateRows(4, w, bank);
                    WaitCube(2 + slot);
                    StateRows(6, w, bank);
                }
            }
        }
    }
    // A pair of chains can stream through S9/S10/S11/S13 in
    // alternating order. Refill a slot only after its previous state has
    // been committed. S11 takes ownership of the UB after the refill.
    CATLASS_DEVICE void ForwardPair(uint64_t first, uint64_t second, uint32_t chunks)
    {
        if ASCEND_IS_AIV {
            PrepRows(At(first), Bank(0), false);
            NotifyCube(0);
            PrepRows(At(second), Bank(1), false);
            NotifyCube(1);
        }
        for (uint32_t j = 0; j < chunks; ++j) {
            const Work a = At(first + j), b = At(second + j);
            Step<3>(a, b, true, true);
            Step<4>(a, b, true, true);
            Step<5>(a, b, true, true);
            if ASCEND_IS_AIV {
                for (uint32_t slot = 0; slot < 2; ++slot) {
                    const Work w = slot ? b : a;
                    WaitCube(2 + slot);
                    StateRows(6, w, Bank(slot));
                    // Forward prep only needs UB up to 104 KiB. The other
                    // slot's scaled state remains live at 128..160 KiB.
                    if (j + 1 < chunks) {
                        PrepRows(At(w.id + 1), Bank(slot), false);
                        NotifyCube(slot);
                    }
                }
            }
        }
    }
    CATLASS_DEVICE void StreamPair(uint64_t first, uint64_t second, uint32_t start, uint32_t end)
    {
        if ASCEND_IS_AIC {
            for (uint32_t j = end; j > start; --j) {
                for (uint32_t slot = 0; slot < 2; ++slot) {
                    WaitVectors(slot);
                    Cube(10, At((slot ? second : first) + j - 1), Bank(slot));
                    NotifyVectors(2 + slot);
                }
            }
        }
        if ASCEND_IS_AIV {
            PrepRows(At(first + end - 1), Bank(0), true);
            NotifyCube(0);
            PrepRows(At(second + end - 1), Bank(1), true);
            NotifyCube(1);
            for (uint32_t j = end; j > start; --j) {
                for (uint32_t slot = 0; slot < 2; ++slot) {
                    const Work w = At((slot ? second : first) + j - 1);
                    const uint64_t bank = Bank(slot);
                    StateRows(11, w, bank);
                    WaitCube(2 + slot);
                    StateRows(13, w, bank);
                    if (j > start + 1) {
                        PrepRows(At(w.id - 1), bank, true);
                        NotifyCube(slot);
                    }
                }
            }
        }
    }
    CATLASS_DEVICE void Windowed()
    {
        const uint64_t chains = uint64_t(p.sequences) * p.heads;
        const uint32_t chunks = p.works / chains;
        for (uint32_t end = chunks; end;) {
            const uint32_t start = end > 64 ? end - 64 : 0;

            const uint64_t firstChain = SplitV() ? cluster / 2 : cluster;
            for (uint64_t id = firstChain; id < chains; id += 2 * p.clusters) {
                const bool both = id + p.clusters < chains;
                if (!both) {
                    StreamChain(id * chunks, start, end, true);
                    continue;
                }
                StreamPair(id * chunks, (id + p.clusters) * chunks, start, end);
            }
            const bool partial = chains > p.clusters && chains < 2 * p.clusters;
            const uint32_t advance = partial ? (end - start) / 8 : 0;
            if (advance && cluster >= chains - p.clusters) {
                if ASCEND_IS_AIV {
                    CrossCoreSetFlag<1, PIPE_MTE3>(11);
                    CrossCoreWaitFlag(11);
                }
                Slices(end - start, start, chunks, advance, true);
            }
            SyncAll<false>();
            Slices(end - start, start, chunks, advance, false);
            SyncAll<false>();
            end = start;
        }
    }
    CATLASS_DEVICE Work HeadMajorWork(uint64_t i)
    {
        const uint64_t chains = uint64_t(p.sequences) * p.heads;
        return At((i % chains) * (p.works / chains) + i / chains);
    }
    CATLASS_DEVICE void Independent()
    {
        uint32_t slot = 0;
        for (uint64_t id = cluster; id < p.works; id += p.clusters) {
            const auto w = HeadMajorWork(id);
            if ASCEND_IS_AIC {
                WaitVectors(slot);
                Cube(1, w, Bank(slot));
                NotifyVectors(2 + slot);
            }
            if ASCEND_IS_AIV {
                if (id >= 2 * p.clusters)
                    WaitCube(2 + slot);
                FirstRows<false>(w, Bank(slot));
                NotifyCube(slot);
            }
            slot ^= 1;
        }
        if ASCEND_IS_AIV {
            if (cluster < p.works)
                WaitCube(2);
            if (cluster + p.clusters < p.works)
                WaitCube(3);
        }
    }
    CATLASS_DEVICE void Chains(uint32_t phase, bool reverse)
    {
        uint64_t chains = uint64_t(p.sequences) * p.heads;
        const uint64_t firstChain = phase == 1 && SplitV() ? cluster / 2 : cluster;
        const uint64_t chunks = p.works / chains;
        for (uint64_t chain = firstChain; chain < chains; chain += uint64_t(p.clusters) * 2) {
            if (phase == 1 && chain + p.clusters < chains) {
                ForwardPair(chain * chunks, (chain + p.clusters) * chunks, chunks);
                continue;
            }
            if (phase == 1 && !p.strategy && chain + p.clusters >= chains) {
                StreamChain(chain * chunks, 0, chunks, false);
                continue;
            }
            const bool both = chain + p.clusters < chains;
            for (uint64_t j = 0; j < chunks; ++j) {
                const uint64_t index = chain * chunks + (reverse ? chunks - 1 - j : j);
                Work b{};
                if (both)
                    b = At(index + uint64_t(p.clusters) * chunks);
                Batch(phase, At(index), b, true, both);
            }
        }
    }
    // Preserve the forward rounding of the saved WY rows, residuals and pre-chunk state.
    CATLASS_DEVICE void LoadSavedStates()
    {
        for (uint64_t id = cluster; id < p.works; id += p.clusters)
            FirstRows<true>(HeadMajorWork(id), 0);
    }
#include "gdn2_native_vector.h"
    CATLASS_DEVICE void Local(Work w, uint64_t bank)
    {
        const bool resident = Bands(w, bank);
        LocalRows(w, bank, resident);
    }
};
} // namespace Gdn2
