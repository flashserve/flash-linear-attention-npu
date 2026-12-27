#pragma once
#include "../common_headers.h"

#include "cube_sync.h"

#include "layout.h"
namespace KdaBackward {
template <bool General, bool Wide>
class Cube : public Layout {
public:
    Sequence seq;
    CubeSync syncCV;

    template <class T>
    __aicore__ inline __gm__ T *ReadTile(uint64_t address, int64_t chunk, uint64_t start, KdaBackward::Tile tile) const
    {
        if constexpr (General)
            return seq.Read<T>(address, chunk, start, tile);
        return reinterpret_cast<__gm__ T *>(address) + start;
    }

    __aicore__ inline uint32_t GateStride(int64_t chunk) const
    {
        return General && seq.Partial(chunk) ? 1 : headNum;
    }

    int64_t seqlen = 0;
    int64_t chunkNum = 0;
    int64_t headNum = 0;
    float scale = 0.0f;
    float lowerBound = -5.0f;
    uint64_t aqk_gm = 0, vNew_gm = 0, dO_gm = 0, h_gm = 0;
    uint64_t qg_scaled_gm = 0, kg_gm = 0, gk_gm = 0;
    uint64_t q_gm = 0, k_gm = 0, v_gm = 0, akk_gm = 0;
    uint64_t rawG_gm = 0, beta_gm = 0, aLog_gm = 0, dtBias_gm = 0;
    uint64_t q_rstd_gm = 0, k_rstd_gm = 0;
    uint64_t dq_gm = 0, dk_gm = 0, dv_gm = 0, db_gm = 0, dg_gm = 0;
    uint64_t dA_gm = 0, dBias_gm = 0;

    // V2 Prepare-derived microtasks. Every matrix load produces an independent
    // L0A/L0B bundle, and its MMAD releases that bundle through the scheduler's
    // shared A-side MTE1/M event.
    using KdaArch = Catlass::Arch::Ascend950;
    using KdaDT = bfloat16_t;
    using KdaAcc = float;
    using KdaRM = Catlass::layout::RowMajor;
    using KdaCM = Catlass::layout::ColumnMajor;
    using PrepCopyA = Catlass::Gemm::Tile::PackedTileCopyTla<KdaArch, KdaDT, KdaRM, KdaDT, KdaCM, float, KdaRM>;
    using PrepCopyQ = Catlass::Gemm::Tile::PackedTileCopyTla<KdaArch, KdaDT, KdaRM, KdaDT, KdaCM, float, KdaRM>;
    using PrepCopyD = Catlass::Gemm::Tile::PackedTileCopyTla<KdaArch, KdaDT, KdaCM, KdaDT, KdaRM, bfloat16_t, KdaRM>;
    using PrepCopyAUB = Common::Tile::PackedTileCopyTlaToUB<KdaArch, KdaDT, KdaRM, KdaDT, KdaCM, float, KdaRM>;
    using PrepCopyQUB = Common::Tile::PackedTileCopyTlaToUB<KdaArch, KdaDT, KdaRM, KdaDT, KdaCM, float, KdaRM>;
    using PrepCopyDUB = Common::Tile::PackedTileCopyTlaToUB<KdaArch, KdaDT, KdaCM, KdaDT, KdaRM, bfloat16_t, KdaRM>;

    static constexpr AscendC::FixpipeConfig KDA_CFG_NZ_UB = {AscendC::CO2Layout::NZ, true};

    __aicore__ inline int64_t KdaChunk(int loop_id, int lane) const
    {
        // Consume an odd last lane on a safe input. Its outputs and atomics are suppressed.
        const int64_t index = chunkNum - 1 - (2 * loop_id + lane);
        return General && index < 0 ? 0 : index;
    }

    __aicore__ inline int64_t KdaTokenOffset(int64_t chunk, int width) const
    {
        if constexpr (General)
            return (seq.token + chunk * 32) * width;
        return (AscendC::GetBlockIdx() * seqlen + chunk * 32) * width;
    }

    __aicore__ inline int64_t KdaGateOffset(int64_t chunk) const
    {
        if constexpr (General)
            return (seq.gate + chunk * 32 * headNum) * 128;
        return chunk * 32 * headNum * 128 + AscendC::GetBlockIdx() * 128;
    }

    __aicore__ inline int64_t KdaStateOffset(int64_t chunk) const
    {
        if constexpr (General)
            return (seq.state + chunk * headNum) * 16384;
        return (chunk * headNum + AscendC::GetBlockIdx()) * 128 * 128;
    }

    template <typename T>
    __aicore__ inline AscendC::LocalTensor<T> KdaL1(uint32_t id, uint32_t bytes)
    {
        return AscendC::LocalTensor<T>(AscendC::TPosition::A1, addrL1[id] * 1024, bytes / sizeof(T));
    }

    template <typename T>
    __aicore__ inline AscendC::LocalTensor<T> KdaL0A(uint32_t id, uint32_t bytes)
    {
        return AscendC::LocalTensor<T>(AscendC::TPosition::A2, addrL0A[id] * 1024, bytes / sizeof(T));
    }

    template <typename T>
    __aicore__ inline AscendC::LocalTensor<T> KdaL0B(uint32_t id, uint32_t bytes)
    {
        return AscendC::LocalTensor<T>(AscendC::TPosition::B2, addrL0B[id] * 1024, bytes / sizeof(T));
    }

    template <typename T>
    __aicore__ inline AscendC::LocalTensor<T> KdaL0C(uint32_t id, uint32_t bytes)
    {
        return AscendC::LocalTensor<T>(AscendC::TPosition::CO1, addrL0C[id] * 1024, bytes / sizeof(T));
    }

    template <typename T>
    __aicore__ inline AscendC::LocalTensor<T> KdaUB(uint32_t id, uint32_t bytes)
    {
        return AscendC::LocalTensor<T>(AscendC::TPosition::VECCALC, addrUB[id] * 512, bytes / sizeof(T));
    }

    template <typename T>
    __aicore__ inline void KdaCopyL1UbBand(uint32_t dst, uint32_t src, uint32_t countPerBand,
                                           uint32_t srcByteOffset = 0, uint32_t srcAivByteStride = 0)
    {
        const uint32_t aivStride = srcAivByteStride == 0 ? countPerBand * sizeof(T) : srcAivByteStride;
        const uint32_t bytes = countPerBand * sizeof(T);
        auto ub = KdaUB<T>(dst, bytes);
        auto l1 = KdaL1<T>(src, srcByteOffset + aivStride + bytes);
        const AscendC::DataCopyParams params{1, static_cast<uint16_t>(bytes / 32), 0, 0};
        AscendC::DataCopyL1ToUB<T, 0>(ub, l1[srcByteOffset / sizeof(T)], params);
        AscendC::DataCopyL1ToUB<T, 1>(ub, l1[(srcByteOffset + aivStride) / sizeof(T)], params);
    }

    template <typename TileCopy>
    __aicore__ inline void KdaLoadL0AB(AscendC::LocalTensor<KdaDT> l1A, AscendC::LocalTensor<KdaDT> l1B,
                                       AscendC::LocalTensor<KdaDT> l0A, AscendC::LocalTensor<KdaDT> l0B, uint32_t m,
                                       uint32_t n, uint32_t k, bool loadA = true)
    {
        auto tensorL1A = tla::MakeTensor(l1A, tla::MakeLayout<KdaDT, typename TileCopy::LayoutTagL1A>(m, k),
                                         Catlass::Arch::PositionL1{});
        auto tensorL1B = tla::MakeTensor(l1B, tla::MakeLayout<KdaDT, typename TileCopy::LayoutTagL1B>(k, n),
                                         Catlass::Arch::PositionL1{});
        auto tensorL0A = tla::MakeTensor(l0A, tla::MakeLayout<KdaDT, typename TileCopy::LayoutTagL0A>(m, k),
                                         Catlass::Arch::PositionL0A{});
        auto tensorL0B = tla::MakeTensor(l0B, tla::MakeLayout<KdaDT, typename TileCopy::LayoutTagL0B>(k, n),
                                         Catlass::Arch::PositionL0B{});
        auto tileA = tla::GetTile(tensorL1A, tla::MakeCoord(0, 0), tla::MakeShape(m, k));
        auto tileB = tla::GetTile(tensorL1B, tla::MakeCoord(0, 0), tla::MakeShape(k, n));
        if (loadA)
            typename TileCopy::CopyL1ToL0A{}(tensorL0A, tileA);
        typename TileCopy::CopyL1ToL0B{}(tensorL0B, tileB);
    }

    template <typename TileCopy, bool PAIR_A, bool PAIR_B>
    __aicore__ inline void KdaLoadL0ABPair(AscendC::LocalTensor<KdaDT> l1A, AscendC::LocalTensor<KdaDT> l1B,
                                           AscendC::LocalTensor<KdaDT> l0A, AscendC::LocalTensor<KdaDT> l0B, uint32_t m,
                                           uint32_t n, uint32_t k)
    {
        auto tensorL0A = tla::MakeTensor(l0A, tla::MakeLayout<KdaDT, typename TileCopy::LayoutTagL0A>(m, 2 * k),
                                         Catlass::Arch::PositionL0A{});
        auto tensorL0B = tla::MakeTensor(l0B, tla::MakeLayout<KdaDT, typename TileCopy::LayoutTagL0B>(2 * k, n),
                                         Catlass::Arch::PositionL0B{});
        for (uint32_t part = 0; part < 2; ++part) {
            auto sourceA = PAIR_A ? l1A[part * m * k] : l1A;
            auto sourceB = PAIR_B ? l1B[part * k * n] : l1B;
            auto tensorL1A = tla::MakeTensor(sourceA, tla::MakeLayout<KdaDT, typename TileCopy::LayoutTagL1A>(m, k),
                                             Catlass::Arch::PositionL1{});
            auto tensorL1B = tla::MakeTensor(sourceB, tla::MakeLayout<KdaDT, typename TileCopy::LayoutTagL1B>(k, n),
                                             Catlass::Arch::PositionL1{});
            auto tileA = tla::GetTile(tensorL1A, tla::MakeCoord(0, 0), tla::MakeShape(m, k));
            auto tileB = tla::GetTile(tensorL1B, tla::MakeCoord(0, 0), tla::MakeShape(k, n));
            auto dstA = tla::GetTile(tensorL0A, tla::MakeCoord(0, part * k), tla::MakeShape(m, k));
            auto dstB = tla::GetTile(tensorL0B, tla::MakeCoord(part * k, 0), tla::MakeShape(k, n));
            typename TileCopy::CopyL1ToL0A{}(dstA, tileA);
            typename TileCopy::CopyL1ToL0B{}(dstB, tileB);
        }
    }

    template <typename TileCopy>
    __aicore__ inline void KdaMmadL0(AscendC::LocalTensor<KdaDT> l0A, AscendC::LocalTensor<KdaDT> l0B,
                                     AscendC::LocalTensor<float> l0C, uint32_t m, uint32_t n, uint32_t k,
                                     bool first = true)
    {
        auto tensorL0A = tla::MakeTensor(l0A, tla::MakeLayout<KdaDT, typename TileCopy::LayoutTagL0A>(m, k),
                                         Catlass::Arch::PositionL0A{});
        auto tensorL0B = tla::MakeTensor(l0B, tla::MakeLayout<KdaDT, typename TileCopy::LayoutTagL0B>(k, n),
                                         Catlass::Arch::PositionL0B{});
        auto tensorL0C = tla::MakeTensor(l0C, tla::MakeLayoutL0C(m, n), Catlass::Arch::PositionL0C{});
        auto tileC = tla::GetTile(tensorL0C, tla::MakeCoord(0, 0), tla::MakeShape(m, n));
        Catlass::Gemm::Tile::TileMmadTla<KdaArch, KdaDT, typename TileCopy::LayoutTagL1A>{}(tileC, tensorL0A, tensorL0B,
                                                                                            m, n, k, first, 0);
    }

    template <int LANE>
    __aicore__ inline void prep_load_impl(int loop_id, uint32_t prep_l1)
    {
        const int64_t chunk = KdaChunk(loop_id, LANE);
        auto l1 = KdaL1<KdaDT>(prep_l1, 50 * 1024);
        auto l1DO = l1[0].template ReinterpretCast<KdaDT>();
        auto l1V = l1[8 * 1024 / sizeof(KdaDT)].template ReinterpretCast<KdaDT>();
        auto l1H = l1[16 * 1024 / sizeof(KdaDT)].template ReinterpretCast<KdaDT>();
        auto l1A = l1[48 * 1024 / sizeof(KdaDT)].template ReinterpretCast<KdaDT>();
        AscendC::GlobalTensor<KdaDT> gmDO, gmV, gmH, gmA;
        gmDO.SetGlobalBuffer(ReadTile<KdaDT>(dO_gm, chunk, KdaGateOffset(chunk), KdaBackward::DO));
        gmV.SetGlobalBuffer(ReadTile<KdaDT>(vNew_gm, chunk, KdaTokenOffset(chunk, 128), KdaBackward::VN));
        gmH.SetGlobalBuffer(reinterpret_cast<__gm__ KdaDT *>(h_gm) + KdaStateOffset(chunk));
        gmA.SetGlobalBuffer(ReadTile<KdaDT>(aqk_gm, chunk, KdaTokenOffset(chunk, 32), KdaBackward::AQK));
        auto tensorDO = tla::MakeTensor(
            gmDO,
            tla::MakeLayout(tla::MakeShape(32, 128), tla::MakeStride(int64_t(GateStride(chunk)) * 128, tla::Int<1>{})),
            Catlass::Arch::PositionGM{});
        auto tensorV = tla::MakeTensor(gmV, tla::MakeLayout<KdaDT, KdaCM>(128, 32), Catlass::Arch::PositionGM{});
        auto tensorH = tla::MakeTensor(gmH, tla::MakeLayout<KdaDT, KdaCM>(128, 128), Catlass::Arch::PositionGM{});
        auto tensorA = tla::MakeTensor(gmA, tla::MakeLayout<KdaDT, KdaCM>(32, 32), Catlass::Arch::PositionGM{});
        auto blockDO = tla::GetTile(tensorDO, tla::MakeCoord(0, 0), tla::MakeShape(32, 128));
        auto blockV = tla::GetTile(tensorV, tla::MakeCoord(0, 0), tla::MakeShape(128, 32));
        auto blockH = tla::GetTile(tensorH, tla::MakeCoord(0, 0), tla::MakeShape(128, 128));
        auto blockA = tla::GetTile(tensorA, tla::MakeCoord(0, 0), tla::MakeShape(32, 32));
        auto tensorL1DO = tla::MakeTensor(l1DO, tla::MakeLayout<KdaDT, typename PrepCopyA::LayoutTagL1A>(32, 128),
                                          Catlass::Arch::PositionL1{});
        auto tensorL1V = tla::MakeTensor(l1V, tla::MakeLayout<KdaDT, typename PrepCopyA::LayoutTagL1B>(128, 32),
                                         Catlass::Arch::PositionL1{});
        auto tensorL1H = tla::MakeTensor(l1H, tla::MakeLayout<KdaDT, typename PrepCopyQ::LayoutTagL1B>(128, 128),
                                         Catlass::Arch::PositionL1{});
        auto tensorL1A = tla::MakeTensor(l1A, tla::MakeLayout<KdaDT, typename PrepCopyD::LayoutTagL1A>(32, 32),
                                         Catlass::Arch::PositionL1{});
        typename PrepCopyA::template CopyGmToL1A<decltype(blockDO)>{}(tensorL1DO, blockDO);
        typename PrepCopyA::template CopyGmToL1B<decltype(blockV)>{}(tensorL1V, blockV);
        typename PrepCopyQ::template CopyGmToL1B<decltype(blockH)>{}(tensorL1H, blockH);
        typename PrepCopyD::template CopyGmToL1A<decltype(blockA)>{}(tensorL1A, blockA);
    }

    template <int LANE>
    __aicore__ inline void prep_daqk_load_impl(int loop_id, uint32_t prep_aa, uint32_t prep_ab, uint32_t prep_l1)
    {
        auto l1 = KdaL1<KdaDT>(prep_l1, 50 * 1024);
        KdaLoadL0AB<PrepCopyA>(l1[0], l1[8 * 1024 / sizeof(KdaDT)], KdaL0A<KdaDT>(prep_aa, 8192),
                               KdaL0B<KdaDT>(prep_ab, 8192), 32, 32, 128);
    }

    template <int LANE>
    __aicore__ inline void prep_daqk_mmad_impl(int loop_id, uint32_t prep_ac, uint32_t prep_aa, uint32_t prep_ab)
    {
        KdaMmadL0<PrepCopyA>(KdaL0A<KdaDT>(prep_aa, 8192), KdaL0B<KdaDT>(prep_ab, 8192),
                             KdaL0C<float>(prep_ac, 4 * 1024), 32, 32, 128);
    }

    template <int LANE>
    __aicore__ inline void prep_dq_load_impl(int loop_id, uint32_t prep_qa, uint32_t prep_qb, uint32_t prep_l1)
    {
        auto l1 = KdaL1<KdaDT>(prep_l1, 50 * 1024);
        KdaLoadL0AB<PrepCopyQ>(l1[0], l1[16 * 1024 / sizeof(KdaDT)], KdaL0A<KdaDT>(prep_qa, 8192),
                               KdaL0B<KdaDT>(prep_qb, 16384), 32, 128, 128);
    }

    template <int LANE>
    __aicore__ inline void prep_dq_mmad_impl(int loop_id, uint32_t prep_qc, uint32_t prep_qa, uint32_t prep_qb)
    {
        KdaMmadL0<PrepCopyQ>(KdaL0A<KdaDT>(prep_qa, 8192), KdaL0B<KdaDT>(prep_qb, 16384),
                             KdaL0C<float>(prep_qc, 16 * 1024), 32, 128, 128);
    }

    template <int LANE>
    __aicore__ inline void prep_dv0_load_impl(int loop_id, uint32_t prep_va, uint32_t prep_vb, uint32_t prep_l1)
    {
        auto l1 = KdaL1<KdaDT>(prep_l1, 50 * 1024);
        KdaLoadL0AB<PrepCopyD>(l1[48 * 1024 / sizeof(KdaDT)], l1[0], KdaL0A<KdaDT>(prep_va, 2048),
                               KdaL0B<KdaDT>(prep_vb, 8192), 32, 128, 32);
    }

    template <int LANE>
    __aicore__ inline void prep_dv0_mmad_impl(int loop_id, uint32_t prep_vc, uint32_t prep_va, uint32_t prep_vb)
    {
        KdaMmadL0<PrepCopyD>(KdaL0A<KdaDT>(prep_va, 2048), KdaL0B<KdaDT>(prep_vb, 8192),
                             KdaL0C<float>(prep_vc, 16 * 1024), 32, 128, 32);
    }

    template <typename DirectCopy, typename OutT>
    __aicore__ inline void KdaFixBands(AscendC::LocalTensor<float> l0C, AscendC::LocalTensor<OutT> ub, uint32_t m,
                                       uint32_t n, uint32_t cStride)
    {
        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> params;
        params.nSize = n;
        params.mSize = m;
        params.srcStride = m;
        params.dstStride = cStride;
        params.quantPre = QuantMode_t::NoQuant;
        params.reluEn = false;
        params.unitFlag = 0;
        params.dualDstCtl = 1;
        params.subBlockId = 0;
        AscendC::Fixpipe<OutT, float, ::CFG_ROW_MAJOR_UB>(ub[0], l0C[0], params);
    }

    // FP32 NZ output uses one M-split dual-target Fixpipe. BF16 keeps two band stores.
    // Each destination 16x16 panel contains 256 elements, so adjacent N panels are
    // band * 16 elements apart.
    template <typename DirectCopy, typename OutT>
    __aicore__ inline void KdaFixBandsNZ(AscendC::LocalTensor<float> l0C, AscendC::LocalTensor<OutT> ub, uint32_t m,
                                         uint32_t n)
    {
        if constexpr (std::is_same_v<OutT, float>) {
            AscendC::FixpipeParamsC310<AscendC::CO2Layout::NZ> params;
            params.nSize = n;
            params.mSize = m;
            params.srcStride = m;
            params.dstStride = (m / 2) * 16;
            params.quantPre = QuantMode_t::NoQuant;
            params.reluEn = false;
            params.unitFlag = 0;
            params.dualDstCtl = 1;
            params.subBlockId = 0;
            AscendC::Fixpipe<OutT, float, KDA_CFG_NZ_UB>(ub[0], l0C[0], params);
        } else {
            const uint32_t band = m / 2;
            for (uint32_t aiv = 0; aiv < 2; ++aiv) {
                AscendC::FixpipeParamsC310<AscendC::CO2Layout::NZ> params;
                params.nSize = n;
                params.mSize = band;
                params.srcStride = m;
                params.dstStride = band * 16;
                params.quantPre =
                    Catlass::Gemm::Tile::CopyL0CToDstQuantMode<KdaArch, float, OutT,
                                                               Catlass::Gemm::Tile::ScaleGranularity::NO_QUANT>::VALUE;
                params.reluEn = false;
                params.unitFlag = 0;
                params.dualDstCtl = 0;
                params.subBlockId = static_cast<uint8_t>(aiv);
                AscendC::Fixpipe<OutT, float, KDA_CFG_NZ_UB>(ub[0], l0C[aiv * band * 16], params);
            }
        }
    }

    // Forward copy_l0c_to_ub_f32<false>: full-M FP32 NZ with M-split dual targets.
    // For M=128, each AIV receives 64 rows and adjacent fv panels are 1024 elements apart.
    template <typename DirectCopy>
    __aicore__ inline void KdaFixDualNzF32(AscendC::LocalTensor<float> l0C, AscendC::LocalTensor<float> ub, uint32_t m,
                                           uint32_t n)
    {
        AscendC::FixpipeParamsC310<AscendC::CO2Layout::NZ> params;
        params.nSize = n;
        params.mSize = m;
        params.srcStride = m;
        params.dstStride = m * 8;
        params.quantPre = QuantMode_t::NoQuant;
        params.reluEn = false;
        params.unitFlag = 0;
        params.dualDstCtl = 1;
        params.subBlockId = 0;
        AscendC::Fixpipe<float, float, KDA_CFG_NZ_UB>(ub[0], l0C[0], params);
    }

    template <int LANE>
    __aicore__ inline void prep_daqk_fix_impl(int loop_id, uint32_t prep_da_raw, uint32_t prep_ac)
    {
        KdaFixBands<PrepCopyAUB, float>(KdaL0C<float>(prep_ac, 4 * 1024), KdaUB<float>(prep_da_raw, 2 * 1024), 32, 32,
                                        32);
    }

    template <int LANE>
    __aicore__ inline void prep_dq_fix_impl(int loop_id, uint32_t prep_dq_ub, uint32_t prep_qc)
    {
        KdaFixBands<PrepCopyQUB, float>(KdaL0C<float>(prep_qc, 16 * 1024), KdaUB<float>(prep_dq_ub, 8 * 1024), 32, 128,
                                        128);
    }

    template <int LANE>
    __aicore__ inline void prep_dv0_fix_impl(int loop_id, uint32_t prep_dv0_ub, uint32_t prep_vc)
    {
        KdaFixBandsNZ<PrepCopyDUB, float>(KdaL0C<float>(prep_vc, 16 * 1024), KdaUB<float>(prep_dv0_ub, 8 * 1024), 32,
                                          128);
    }

    // Dhu AIC microtasks derived from the V2 arch35 reverse state scan.
    using DhuCopyDS = Catlass::Gemm::Tile::PackedTileCopyTla<KdaArch, KdaDT, KdaRM, KdaDT, KdaRM, float, KdaRM>;
    using DhuCopyTerm = Catlass::Gemm::Tile::PackedTileCopyTla<KdaArch, KdaDT, KdaCM, KdaDT, KdaRM, float, KdaRM>;
    using DhuCopyTermUB = Common::Tile::PackedTileCopyTlaToUB<KdaArch, KdaDT, KdaCM, KdaDT, KdaRM, float, KdaRM>;

    template <int LANE>
    __aicore__ inline void dhu_kg_load_impl(int loop_id, uint32_t dhu_kg_l1)
    {
        const int64_t chunk = KdaChunk(loop_id, LANE);
        auto l1 = KdaL1<KdaDT>(dhu_kg_l1, 8 * 1024);
        AscendC::GlobalTensor<KdaDT> gmKg;
        gmKg.SetGlobalBuffer(ReadTile<KdaDT>(kg_gm, chunk, KdaTokenOffset(chunk, 128), KdaBackward::KG));
        auto tensorKg = tla::MakeTensor(gmKg, tla::MakeLayout<KdaDT, KdaRM>(32, 128), Catlass::Arch::PositionGM{});
        auto blockKg = tla::GetTile(tensorKg, tla::MakeCoord(0, 0), tla::MakeShape(32, 128));
        auto dstKg = tla::MakeTensor(l1[0].template ReinterpretCast<KdaDT>(),
                                     tla::MakeLayout<KdaDT, typename DhuCopyDS::LayoutTagL1A>(32, 128),
                                     Catlass::Arch::PositionL1{});
        typename DhuCopyDS::template CopyGmToL1A<decltype(blockKg)>{}(dstKg, blockKg);
    }

    template <int LANE>
    __aicore__ inline void dhu_load_impl(int loop_id, uint32_t dhu_l1)
    {
        const int64_t chunk = KdaChunk(loop_id, LANE);
        auto l1 = KdaL1<KdaDT>(dhu_l1, 16 * 1024);
        AscendC::GlobalTensor<KdaDT> gmQg, gmDO;
        const int64_t token = KdaTokenOffset(chunk, 128);
        gmQg.SetGlobalBuffer(ReadTile<KdaDT>(qg_scaled_gm, chunk, token, KdaBackward::QG));
        gmDO.SetGlobalBuffer(ReadTile<KdaDT>(dO_gm, chunk, KdaGateOffset(chunk), KdaBackward::DO));
        auto tensorQg = tla::MakeTensor(gmQg, tla::MakeLayout<KdaDT, KdaCM>(128, 32), Catlass::Arch::PositionGM{});
        auto tensorDO = tla::MakeTensor(
            gmDO,
            tla::MakeLayout(tla::MakeShape(32, 128), tla::MakeStride(int64_t(GateStride(chunk)) * 128, tla::Int<1>{})),
            Catlass::Arch::PositionGM{});
        auto blockQg = tla::GetTile(tensorQg, tla::MakeCoord(0, 0), tla::MakeShape(128, 32));
        auto blockDO = tla::GetTile(tensorDO, tla::MakeCoord(0, 0), tla::MakeShape(32, 128));
        auto dstQg = tla::MakeTensor(l1[0].template ReinterpretCast<KdaDT>(),
                                     tla::MakeLayout<KdaDT, typename DhuCopyTerm::LayoutTagL1A>(128, 32),
                                     Catlass::Arch::PositionL1{});
        auto dstDO = tla::MakeTensor(l1[8 * 1024 / sizeof(KdaDT)].template ReinterpretCast<KdaDT>(),
                                     tla::MakeLayout<KdaDT, typename DhuCopyTerm::LayoutTagL1B>(32, 128),
                                     Catlass::Arch::PositionL1{});
        typename DhuCopyTerm::template CopyGmToL1A<decltype(blockQg)>{}(dstQg, blockQg);
        typename DhuCopyTerm::template CopyGmToL1B<decltype(blockDO)>{}(dstDO, blockDO);
    }

    // One L1->UB call per AIV. Eight 2048B bursts are gathered from the
    // interleaved compact L1 panels and padded to NZ65 in UB.
    template <int LANE>
    __aicore__ inline void dhu_h_load_impl(int loop_id, uint32_t dhu_h_ub, uint32_t prep_l1)
    {
        auto ub = KdaUB<KdaDT>(dhu_h_ub, 33 * 512);
        auto h = KdaL1<KdaDT>(prep_l1, 48 * 1024)[8192];
        const AscendC::DataCopyParams params{8, 64, 64, 1};
        AscendC::DataCopyL1ToUB<KdaDT, 0>(ub, h, params);
        AscendC::DataCopyL1ToUB<KdaDT, 1>(ub, h[1024], params);
    }

    template <int LANE>
    __aicore__ inline void dhu_dvs_load_impl(int loop_id, uint32_t dhu_dsa, uint32_t dhu_dsb, uint32_t dhu_kg_l1,
                                             uint32_t dhu_dh_l1)
    {
        KdaLoadL0AB<DhuCopyDS>(KdaL1<KdaDT>(dhu_kg_l1, 8 * 1024), KdaL1<KdaDT>(dhu_dh_l1, 32 * 1024),
                               KdaL0A<KdaDT>(dhu_dsa, 8192), KdaL0B<KdaDT>(dhu_dsb, 32768), 32, 128, 128);
    }

    template <int LANE>
    __aicore__ inline void dhu_dvs_mmad_impl(int loop_id, uint32_t dhu_dsc, uint32_t dhu_dsa, uint32_t dhu_dsb)
    {
        KdaMmadL0<DhuCopyDS>(KdaL0A<KdaDT>(dhu_dsa, 8192), KdaL0B<KdaDT>(dhu_dsb, 32768),
                             KdaL0C<float>(dhu_dsc, 16 * 1024), 32, 128, 128);
    }

    template <int LANE>
    __aicore__ inline void dhu_tq_load_impl(int loop_id, uint32_t dhu_tqa, uint32_t dhu_tqb, uint32_t dhu_l1)
    {
        auto l1 = KdaL1<KdaDT>(dhu_l1, 16 * 1024);
        KdaLoadL0AB<DhuCopyTerm>(l1[0], l1[8 * 1024 / sizeof(KdaDT)], KdaL0A<KdaDT>(dhu_tqa, 8192),
                                 KdaL0B<KdaDT>(dhu_tqb, 8192), 128, 128, 32);
    }

    template <int LANE>
    __aicore__ inline void dhu_tq_mmad_impl(int loop_id, uint32_t dhu_tqc, uint32_t dhu_tqa, uint32_t dhu_tqb)
    {
        KdaMmadL0<DhuCopyTerm>(KdaL0A<KdaDT>(dhu_tqa, 8192), KdaL0B<KdaDT>(dhu_tqb, 8192),
                               KdaL0C<float>(dhu_tqc, 64 * 1024), 128, 128, 32);
    }

    template <int LANE>
    __aicore__ inline void dhu_tw_load_impl(int loop_id, uint32_t dhu_twa, uint32_t dhu_twb, uint32_t fin_bke_l1,
                                            uint32_t fin_dw_l1)
    {
        // termW = (beta*k*2^gk).T @ P; P stays in fin_dw_l1 for
        // termW, dKgb and dAkk. No fin_dv NZ/L1 is produced.
        KdaLoadL0AB<DhuCopyTerm>(KdaL1<KdaDT>(fin_bke_l1, 8 * 1024), KdaL1<KdaDT>(fin_dw_l1, 8 * 1024),
                                 KdaL0A<KdaDT>(dhu_twa, 8192), KdaL0B<KdaDT>(dhu_twb, 8192), 128, 128, 32);
    }

    template <int LANE>
    __aicore__ inline void dhu_tw_mmad_impl(int loop_id, uint32_t dhu_twc, uint32_t dhu_twa, uint32_t dhu_twb)
    {
        KdaMmadL0<DhuCopyTerm>(KdaL0A<KdaDT>(dhu_twa, 8192), KdaL0B<KdaDT>(dhu_twb, 8192),
                               KdaL0C<float>(dhu_twc, 64 * 1024), 128, 128, 32);
    }

    template <int LANE>
    __aicore__ inline void dhu_rh_load_impl(int loop_id, uint32_t dhu_rh_full, uint32_t dhu_rh_l1)
    {
        // fin_base_vec consumes the full rH vector only on AIV1. Avoid the
        // unread AIV0 L1->UB copy while retaining the same graph and ready event.
        AscendC::DataCopyL1ToUB<float, 1>(KdaUB<float>(dhu_rh_full, 512), KdaL1<float>(dhu_rh_l1, 512),
                                          AscendC::DataCopyParams{1, 16, 0, 0});
    }

    template <int LANE>
    __aicore__ inline void dhu_dvs_fix_impl(int loop_id, uint32_t dhu_ds_acc, uint32_t dhu_dsc)
    {
        KdaFixBandsNZ<PrepCopyDUB, bfloat16_t>(KdaL0C<float>(dhu_dsc, 16 * 1024),
                                               KdaUB<bfloat16_t>(dhu_ds_acc, 4 * 1024), 32, 128);
    }

    template <int LANE>
    __aicore__ inline void dhu_tq_fix_impl(int loop_id, uint32_t dhu_tq, uint32_t dhu_tqc)
    {
        KdaFixDualNzF32<PrepCopyQUB>(KdaL0C<float>(dhu_tqc, 64 * 1024), KdaUB<float>(dhu_tq, 32 * 1024), 128, 128);
    }

    template <int LANE>
    __aicore__ inline void dhu_tw_fix_impl(int loop_id, uint32_t dhu_tw, uint32_t dhu_twc)
    {
        KdaFixDualNzF32<PrepCopyQUB>(KdaL0C<float>(dhu_twc, 64 * 1024), KdaUB<float>(dhu_tw, 32 * 1024), 128, 128);
    }

    // Finalize AIC microtasks for one 32-token chunk: direct ReWY and two 16-row Intra bands.
    using FinCopyCMRM = Catlass::Gemm::Tile::PackedTileCopyTla<KdaArch, KdaDT, KdaCM, KdaDT, KdaRM, float, KdaRM>;
    using FinCopyDks = Catlass::Gemm::Tile::PackedTileCopyTla<KdaArch, KdaDT, KdaRM, KdaDT, KdaCM, float, KdaRM>;

    // fin_l1 offsets: vNew=0, Akk=8K (10 KiB total).
    // h is reused directly from prep_l1 by the two dKgb loads.
    // q/k/v are consumed only from the AIV ND buffers and are not loaded here.
    template <int LANE>
    __aicore__ inline void fin_load_l1_impl(int loop_id, uint32_t fin_l1)
    {
        const int64_t chunk = KdaChunk(loop_id, LANE);
        auto l1 = KdaL1<KdaDT>(fin_l1, 10 * 1024);
        AscendC::GlobalTensor<KdaDT> vn, akk;
        const int64_t token = KdaTokenOffset(chunk, 128);
        vn.SetGlobalBuffer(ReadTile<KdaDT>(vNew_gm, chunk, token, KdaBackward::VN));
        akk.SetGlobalBuffer(ReadTile<KdaDT>(akk_gm, chunk, KdaTokenOffset(chunk, 32), KdaBackward::AKK));
        auto tvn = tla::MakeTensor(vn, tla::MakeLayout<KdaDT, KdaRM>(32, 128), Catlass::Arch::PositionGM{});
        auto takk = tla::MakeTensor(akk, tla::MakeLayout<KdaDT, KdaCM>(32, 32), Catlass::Arch::PositionGM{});
        auto bvn = tla::GetTile(tvn, tla::MakeCoord(0, 0), tla::MakeShape(32, 128));
        auto bakk = tla::GetTile(takk, tla::MakeCoord(0, 0), tla::MakeShape(32, 32));
        auto dvn = tla::MakeTensor(l1[0], tla::MakeLayout<KdaDT, typename PrepCopyQ::LayoutTagL1A>(32, 128),
                                   Catlass::Arch::PositionL1{});
        auto dakk = tla::MakeTensor(l1[8 * 1024 / sizeof(KdaDT)],
                                    tla::MakeLayout<KdaDT, typename FinCopyCMRM::LayoutTagL1A>(32, 32),
                                    Catlass::Arch::PositionL1{});
        typename PrepCopyQ::template CopyGmToL1A<decltype(bvn)>{}(dvn, bvn);
        typename FinCopyCMRM::template CopyGmToL1A<decltype(bakk)>{}(dakk, bakk);
    }

    template <int LANE>
    __aicore__ inline void fin_dvb_load_impl(int loop_id, uint32_t fin_dvba, uint32_t fin_dvbb, uint32_t fin_l1,
                                             uint32_t dhu_dvs_l1)
    {
        auto l1 = KdaL1<KdaDT>(fin_l1, 10 * 1024);
        KdaLoadL0AB<FinCopyCMRM>(l1[8 * 1024 / sizeof(KdaDT)], KdaL1<KdaDT>(dhu_dvs_l1, 8 * 1024),
                                 KdaL0A<KdaDT>(fin_dvba, 2048), KdaL0B<KdaDT>(fin_dvbb, 8192), 32, 128, 32);
    }

    template <int LANE>
    __aicore__ inline void fin_dvb_mmad_impl(int loop_id, uint32_t fin_dvbc, uint32_t fin_dvba, uint32_t fin_dvbb)
    {
        KdaMmadL0<FinCopyCMRM>(KdaL0A<KdaDT>(fin_dvba, 2048), KdaL0B<KdaDT>(fin_dvbb, 8192),
                               KdaL0C<float>(fin_dvbc, 16 * 1024), 32, 128, 32);
    }

    template <int LANE>
    __aicore__ inline void fin_dks_load_impl(int loop_id, uint32_t fin_dksa, uint32_t fin_dksb, uint32_t fin_l1,
                                             uint32_t dhu_dh_l1)
    {
        auto l1 = KdaL1<KdaDT>(fin_l1, 10 * 1024);
        // dhu_dh_l1 already has the nZ dh.T layout required by FinCopyDks.
        KdaLoadL0AB<FinCopyDks>(l1[0], KdaL1<KdaDT>(dhu_dh_l1, 32 * 1024), KdaL0A<KdaDT>(fin_dksa, 8192),
                                KdaL0B<KdaDT>(fin_dksb, 32768), 32, 128, 128);
    }

    template <int LANE>
    __aicore__ inline void fin_dks_mmad_impl(int loop_id, uint32_t fin_dksc, uint32_t fin_dksa, uint32_t fin_dksb)
    {
        KdaMmadL0<FinCopyDks>(KdaL0A<KdaDT>(fin_dksa, 8192), KdaL0B<KdaDT>(fin_dksb, 32768),
                              KdaL0C<float>(fin_dksc, 16 * 1024), 32, 128, 128);
    }

    template <int LANE>
    __aicore__ inline void fin_dkgb_load_impl(int loop_id, uint32_t fin_dkgba, uint32_t fin_dkgbb, uint32_t fin_dw_l1,
                                              uint32_t prep_l1)
    {
        auto prep = KdaL1<KdaDT>(prep_l1, 50 * 1024);
        KdaLoadL0AB<PrepCopyQ>(KdaL1<KdaDT>(fin_dw_l1, 16 * 1024), prep[16 * 1024 / sizeof(KdaDT)],
                               KdaL0A<KdaDT>(fin_dkgba, 8192), KdaL0B<KdaDT>(fin_dkgbb, 32768), 32, 128, 128);
    }

    template <int LANE>
    __aicore__ inline void fin_dkgb_mmad_impl(int loop_id, uint32_t fin_dkgbc, uint32_t fin_dkgba, uint32_t fin_dkgbb)
    {
        KdaMmadL0<PrepCopyQ>(KdaL0A<KdaDT>(fin_dkgba, 8192), KdaL0B<KdaDT>(fin_dkgbb, 32768),
                             KdaL0C<float>(fin_dkgbc, 16 * 1024), 32, 128, 128);
    }

    template <int LANE>
    __aicore__ inline void fin_dkgb_residual_load_impl(int loop_id, uint32_t fin_dkgba1, uint32_t fin_dkgbb1,
                                                       uint32_t fin_dw_l1, uint32_t prep_l1)
    {
        auto prep = KdaL1<KdaDT>(prep_l1, 50 * 1024);
        KdaLoadL0AB<PrepCopyQ>(KdaL1<KdaDT>(fin_dw_l1, 16 * 1024)[4096], prep[16 * 1024 / sizeof(KdaDT)],
                               KdaL0A<KdaDT>(fin_dkgba1, 8192), KdaL0B<KdaDT>(fin_dkgbb1, 32768), 32, 128, 128);
    }

    template <int LANE>
    __aicore__ inline void fin_dkgb_residual_mmad_impl(int loop_id, uint32_t fin_dkgbc, uint32_t fin_dkgba1,
                                                       uint32_t fin_dkgbb1, uint32_t fin_dkgbc0)
    {
        (void)fin_dkgbc;
        KdaMmadL0<PrepCopyQ>(KdaL0A<KdaDT>(fin_dkgba1, 8192), KdaL0B<KdaDT>(fin_dkgbb1, 32768),
                             KdaL0C<float>(fin_dkgbc0, 16 * 1024), 32, 128, 128, false);
    }

    template <int LANE>
    __aicore__ inline void fin_dak_load_impl(int loop_id, uint32_t fin_daka, uint32_t fin_dakb, uint32_t prep_l1,
                                             uint32_t fin_dw_l1)
    {
        auto l1 = KdaL1<KdaDT>(prep_l1, 50 * 1024);
        KdaLoadL0ABPair<PrepCopyA, true, false>(KdaL1<KdaDT>(fin_dw_l1, 16 * 1024), l1[8 * 1024 / sizeof(KdaDT)],
                                                KdaL0A<KdaDT>(fin_daka, 16384), KdaL0B<KdaDT>(fin_dakb, 16384), 32, 32,
                                                128);
    }

    template <int LANE>
    __aicore__ inline void fin_dak_mmad_impl(int loop_id, uint32_t fin_dakc, uint32_t fin_daka, uint32_t fin_dakb)
    {
        KdaMmadL0<PrepCopyA>(KdaL0A<KdaDT>(fin_daka, 16384), KdaL0B<KdaDT>(fin_dakb, 16384),
                             KdaL0C<float>(fin_dakc, 4 * 1024), 32, 32, 256);
    }

    template <int LANE>
    __aicore__ inline void fin_dvb_fix_impl(int loop_id, uint32_t fin_dvb, uint32_t fin_dvbc)
    {
        KdaFixBands<PrepCopyQUB, float>(KdaL0C<float>(fin_dvbc, 16384), KdaUB<float>(fin_dvb, 8192), 32, 128, 128);
    }
    template <int LANE>
    __aicore__ inline void fin_dks_fix_impl(int loop_id, uint32_t fin_dks, uint32_t fin_dksc)
    {
        KdaFixBands<PrepCopyQUB, float>(KdaL0C<float>(fin_dksc, 16384), KdaUB<float>(fin_dks, 8192), 32, 128, 128);
    }
    template <int LANE>
    __aicore__ inline void fin_dkgb_fix_impl(int loop_id, uint32_t fin_dkgb, uint32_t fin_dkgbc)
    {
        KdaFixBands<PrepCopyQUB, float>(KdaL0C<float>(fin_dkgbc, 16384), KdaUB<float>(fin_dkgb, 8192), 32, 128, 128);
    }
    template <int LANE>
    __aicore__ inline void fin_dak_fix_impl(int loop_id, uint32_t fin_dak_raw, uint32_t fin_dakc)
    {
        KdaFixBands<PrepCopyQUB, float>(KdaL0C<float>(fin_dakc, 4096), KdaUB<float>(fin_dak_raw, 2048), 32, 32, 32);
    }

    // Intra source has 32 rows; each target band has 16 rows. X stacks two 16-row terms.
    template <bool TRANSPOSE_A, bool CONCAT_RIGHT, bool STACK_LEFT, int TERM>
    __aicore__ inline void KdaIntraLoad(AscendC::LocalTensor<KdaDT> a, AscendC::LocalTensor<KdaDT> b,
                                        AscendC::LocalTensor<KdaDT> l0A, AscendC::LocalTensor<KdaDT> l0B,
                                        uint32_t rowBegin, AscendC::LocalTensor<KdaDT> aSecond = {},
                                        AscendC::LocalTensor<KdaDT> bSecond = {})
    {
        using ALayout = std::conditional_t<TRANSPOSE_A, KdaCM, KdaRM>;
        using Copy = Catlass::Gemm::Tile::PackedTileCopyTla<KdaArch, KdaDT, ALayout, KdaDT, KdaRM, float, KdaRM>;
        constexpr uint32_t reduction = CONCAT_RIGHT ? 64U : 32U;
        constexpr uint32_t outputRows = STACK_LEFT ? 32U : 16U;
        auto ta = tla::MakeTensor(l0A, tla::MakeLayout<KdaDT, typename Copy::LayoutTagL0A>(outputRows, reduction),
                                  Catlass::Arch::PositionL0A{});
        auto tb = tla::MakeTensor(l0B, tla::MakeLayout<KdaDT, typename Copy::LayoutTagL0B>(reduction, 128),
                                  Catlass::Arch::PositionL0B{});
        for (uint32_t part = 0; part < ((CONCAT_RIGHT || STACK_LEFT) ? 2U : 1U); ++part) {
            auto sourceA = part == 0 ? a : aSecond;
            auto sourceB = (part == 0 || STACK_LEFT) ? b : bSecond;
            auto sa = tla::MakeTensor(sourceA[TERM == 1U ? 1024U : 0U],
                                      tla::MakeLayout<KdaDT, typename Copy::LayoutTagL1A>(32, 32),
                                      Catlass::Arch::PositionL1{});
            auto sb = tla::MakeTensor(sourceB[TERM == 0U ? 4096U : 0U],
                                      tla::MakeLayout<KdaDT, typename Copy::LayoutTagL1B>(32, 128),
                                      Catlass::Arch::PositionL1{});
            auto tileA = tla::GetTile(sa, tla::MakeCoord(rowBegin, 0), tla::MakeShape(16, 32));
            auto tileB = tla::GetTile(sb, tla::MakeCoord(0, 0), tla::MakeShape(32, 128));
            auto dstA = tla::GetTile(ta, tla::MakeCoord(STACK_LEFT ? part * 16U : 0U, CONCAT_RIGHT ? part * 32U : 0U),
                                     tla::MakeShape(16, 32));
            auto dstB = tla::GetTile(tb, tla::MakeCoord(CONCAT_RIGHT ? part * 32U : 0U, 0), tla::MakeShape(32, 128));
            typename Copy::CopyL1ToL0A{}(dstA, tileA);
            if (!STACK_LEFT || part == 0)
                typename Copy::CopyL1ToL0B{}(dstB, tileB);
        }
    }

    template <bool TRANSPOSE_A, bool CONCAT_RIGHT, bool STACK_LEFT, int TERM>
    __aicore__ inline void KdaIntraMmadOnly(AscendC::LocalTensor<KdaDT> l0A, AscendC::LocalTensor<KdaDT> l0B,
                                            AscendC::LocalTensor<float> l0C, bool first)
    {
        using ALayout = std::conditional_t<TRANSPOSE_A, KdaCM, KdaRM>;
        using Copy = Catlass::Gemm::Tile::PackedTileCopyTla<KdaArch, KdaDT, ALayout, KdaDT, KdaRM, float, KdaRM>;
        constexpr uint32_t reduction = CONCAT_RIGHT ? 64U : 32U;
        constexpr uint32_t outputRows = STACK_LEFT ? 32U : 16U;
        auto ta = tla::MakeTensor(l0A, tla::MakeLayout<KdaDT, typename Copy::LayoutTagL0A>(outputRows, reduction),
                                  Catlass::Arch::PositionL0A{});
        auto tb = tla::MakeTensor(l0B, tla::MakeLayout<KdaDT, typename Copy::LayoutTagL0B>(reduction, 128),
                                  Catlass::Arch::PositionL0B{});
        auto tc = tla::MakeTensor(l0C, tla::MakeLayoutL0C(outputRows, 128), Catlass::Arch::PositionL0C{});
        auto tileC = tla::GetTile(tc, tla::MakeCoord(0, 0), tla::MakeShape(outputRows, 128));
        Catlass::Gemm::Tile::TileMmadTla<KdaArch, KdaDT, typename Copy::LayoutTagL1A>{}(tileC, ta, tb, first, 0);
    }

#define KDA_INTRA_X_LOAD(B, T)                                                                                         \
    template <int LANE>                                                                                                \
    __aicore__ inline void fin_ix##B##_t##T##_load_impl(int loop_id, uint32_t fin_ix##B##a##T,                         \
                                                        uint32_t fin_ix##B##b##T, uint32_t prep_da,                    \
                                                        uint32_t fin_dak_l1, uint32_t fin_kneg_l1)                     \
    {                                                                                                                  \
        KdaIntraLoad<false, false, true, T>(KdaL1<KdaDT>(prep_da, 4 * 1024), KdaL1<KdaDT>(fin_kneg_l1, 16 * 1024),     \
                                            KdaL0A<KdaDT>(fin_ix##B##a##T, 2048),                                      \
                                            KdaL0B<KdaDT>(fin_ix##B##b##T, 8192), B * 16,                              \
                                            KdaL1<KdaDT>(fin_dak_l1, 4 * 1024));                                       \
    }
#define KDA_INTRA_X_MMAD_FIRST(B)                                                                                      \
    template <int LANE>                                                                                                \
    __aicore__ inline void fin_ix##B##_t0_mmad_impl(int loop_id, uint32_t fin_ix##B##c0, uint32_t fin_ix##B##a0,       \
                                                    uint32_t fin_ix##B##b0)                                            \
    {                                                                                                                  \
        KdaIntraMmadOnly<false, false, true, 0>(KdaL0A<KdaDT>(fin_ix##B##a0, 2048),                                    \
                                                KdaL0B<KdaDT>(fin_ix##B##b0, 8192),                                    \
                                                KdaL0C<float>(fin_ix##B##c0, 16384), true);                            \
    }
#define KDA_INTRA_X_MMAD_NEXT(B, T, P)                                                                                 \
    template <int LANE>                                                                                                \
    __aicore__ inline void fin_ix##B##_t##T##_mmad_impl(int loop_id, uint32_t fin_ix##B##c##T,                         \
                                                        uint32_t fin_ix##B##a##T, uint32_t fin_ix##B##b##T,            \
                                                        uint32_t fin_ix##B##c##P)                                      \
    {                                                                                                                  \
        (void)fin_ix##B##c##T;                                                                                         \
        KdaIntraMmadOnly<false, false, true, T>(KdaL0A<KdaDT>(fin_ix##B##a##T, 2048),                                  \
                                                KdaL0B<KdaDT>(fin_ix##B##b##T, 8192),                                  \
                                                KdaL0C<float>(fin_ix##B##c##P, 16384), false);                         \
    }
#define KDA_INTRA_Y_LOAD(B, T)                                                                                         \
    template <int LANE>                                                                                                \
    __aicore__ inline void fin_iy##B##_t##T##_load_impl(                                                               \
        int loop_id, uint32_t fin_iy##B##a##T, uint32_t fin_iy##B##b##T, uint32_t prep_da, uint32_t fin_dak_l1,        \
        uint32_t fin_qpos_l1, uint32_t fin_bkpos_l1)                                                                   \
    {                                                                                                                  \
        KdaIntraLoad<true, true, false, T>(KdaL1<KdaDT>(prep_da, 4 * 1024), KdaL1<KdaDT>(fin_qpos_l1, 16 * 1024),      \
                                           KdaL0A<KdaDT>(fin_iy##B##a##T, 2048),                                       \
                                           KdaL0B<KdaDT>(fin_iy##B##b##T, 16384), B * 16,                              \
                                           KdaL1<KdaDT>(fin_dak_l1, 4 * 1024), KdaL1<KdaDT>(fin_bkpos_l1, 16 * 1024)); \
    }
#define KDA_INTRA_Y_MMAD_FIRST(B)                                                                                      \
    template <int LANE>                                                                                                \
    __aicore__ inline void fin_iy##B##_t0_mmad_impl(int loop_id, uint32_t fin_iy##B##c0, uint32_t fin_iy##B##a0,       \
                                                    uint32_t fin_iy##B##b0)                                            \
    {                                                                                                                  \
        KdaIntraMmadOnly<true, true, false, 0>(KdaL0A<KdaDT>(fin_iy##B##a0, 2048),                                     \
                                               KdaL0B<KdaDT>(fin_iy##B##b0, 16384),                                    \
                                               KdaL0C<float>(fin_iy##B##c0, 8192), true);                              \
    }
#define KDA_INTRA_Y_MMAD_NEXT(B, T, P)                                                                                 \
    template <int LANE>                                                                                                \
    __aicore__ inline void fin_iy##B##_t##T##_mmad_impl(int loop_id, uint32_t fin_iy##B##c##T,                         \
                                                        uint32_t fin_iy##B##a##T, uint32_t fin_iy##B##b##T,            \
                                                        uint32_t fin_iy##B##c##P)                                      \
    {                                                                                                                  \
        (void)fin_iy##B##c##T;                                                                                         \
        KdaIntraMmadOnly<true, true, false, T>(KdaL0A<KdaDT>(fin_iy##B##a##T, 2048),                                   \
                                               KdaL0B<KdaDT>(fin_iy##B##b##T, 16384),                                  \
                                               KdaL0C<float>(fin_iy##B##c##P, 8192), false);                           \
    }
#define KDA_INTRA_BAND_TASKS(B)                                                                                        \
    KDA_INTRA_X_LOAD(B, 0)                                                                                             \
    KDA_INTRA_X_LOAD(B, 1) KDA_INTRA_X_LOAD(B, 2) KDA_INTRA_X_MMAD_FIRST(B) KDA_INTRA_X_MMAD_NEXT(B, 1, 0)             \
        KDA_INTRA_X_MMAD_NEXT(B, 2, 1) KDA_INTRA_Y_LOAD(B, 0) KDA_INTRA_Y_LOAD(B, 1) KDA_INTRA_Y_LOAD(B, 2)            \
            KDA_INTRA_Y_MMAD_FIRST(B) KDA_INTRA_Y_MMAD_NEXT(B, 1, 0) KDA_INTRA_Y_MMAD_NEXT(B, 2, 1)
    KDA_INTRA_BAND_TASKS(0)
    KDA_INTRA_BAND_TASKS(1)

    template <int LANE>
    __aicore__ inline void fin_intra_fix_impl(int loop_id, uint32_t fin_x_ub, uint32_t fin_y_ub, uint32_t fin_z_ub,
                                              uint32_t fin_ix0c2, uint32_t fin_ix1c2, uint32_t fin_iy0c2,
                                              uint32_t fin_iy1c2)
    {
        auto x = KdaUB<float>(fin_x_ub, 8 * 1024);
        auto y = KdaUB<float>(fin_y_ub, 8 * 1024);
        auto z = KdaUB<float>(fin_z_ub, 8 * 1024);
        for (uint32_t aiv = 0; aiv < 2; ++aiv) {
            auto srcX = aiv == 0 ? KdaL0C<float>(fin_ix0c2, 16 * 1024) : KdaL0C<float>(fin_ix1c2, 16 * 1024);
            auto srcY = aiv == 0 ? KdaL0C<float>(fin_iy0c2, 8 * 1024) : KdaL0C<float>(fin_iy1c2, 8 * 1024);
            AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> paramsXY;
            paramsXY.nSize = 128;
            paramsXY.mSize = 16;
            paramsXY.srcStride = 32;
            paramsXY.dstStride = 128;
            paramsXY.quantPre = QuantMode_t::NoQuant;
            paramsXY.reluEn = false;
            paramsXY.unitFlag = 0;
            paramsXY.dualDstCtl = 0;
            paramsXY.subBlockId = static_cast<uint8_t>(aiv);
            AscendC::Fixpipe<float, float, ::CFG_ROW_MAJOR_UB>(x[0], srcX[0], paramsXY);
            AscendC::Fixpipe<float, float, ::CFG_ROW_MAJOR_UB>(y[0], srcX[16 * 16], paramsXY);
            AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> paramsZ;
            paramsZ.nSize = 128;
            paramsZ.mSize = 16;
            paramsZ.srcStride = 16;
            paramsZ.dstStride = 128;
            paramsZ.quantPre = QuantMode_t::NoQuant;
            paramsZ.reluEn = false;
            paramsZ.unitFlag = 0;
            paramsZ.dualDstCtl = 0;
            paramsZ.subBlockId = static_cast<uint8_t>(aiv);
            AscendC::Fixpipe<float, float, ::CFG_ROW_MAJOR_UB>(z[0], srcY[0], paramsZ);
        }
    }

    // AIC-issued cross-core transfers. Intra X/Y/Z now go directly from L0C to UB.
    template <int LANE>
    __aicore__ inline void fin_gate_state_load_impl(int loop_id, uint32_t fin_gate_state_remote,
                                                    uint32_t fin_gate_state_l1)
    {
        AscendC::DataCopyL1ToUB<float, 1>(KdaUB<float>(fin_gate_state_remote, 512),
                                          KdaL1<float>(fin_gate_state_l1, 512), AscendC::DataCopyParams{1, 16, 0, 0});
    }

    template <int LANE>
    __aicore__ inline void gate_suffix_load_impl(int loop_id, uint32_t gate_suffix_remote, uint32_t gate_suffix_l1)
    {
        auto dst = KdaUB<float>(gate_suffix_remote, 512);
        auto src = KdaL1<float>(gate_suffix_l1, 1024);
        AscendC::DataCopyL1ToUB<float, 0>(dst, src[128], AscendC::DataCopyParams{1, 16, 0, 0});
    }

    // All matrix tasks now have explicit L0 producers and consumers in input.txt.

    // Define Kernel Process
    enum class Phase {
        Fill,
        Steady,
        Drain
    };

    // Keep mutex ownership balanced even on the first and last iteration.
    template <Phase phase>
    __aicore__ inline void Step(int iter, int pairs)
    {
        AscendC::Mutex::Lock<PIPE_MTE2>(dhu_l1);
        if constexpr (phase != Phase::Drain) {
            dhu_load_impl<0>(iter, dhu_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(dhu_l1);
        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<VtoFIX_UBRelease, 2>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(prep_qc);
            prep_dq_fix_impl<0>(iter - 1, prep_dq_ub, prep_qc);
        }

        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(prep_qc);
        }

        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<FIXtoV_UBReady>();
        }

        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(prep_ac);
            prep_daqk_fix_impl<0>(iter - 1, prep_da_raw, prep_ac);
            syncCV.Signal<FIXtoV_UBReady>();
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(prep_ac);
        }
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(dhu_tqa);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(dhu_l1);
        if constexpr (phase != Phase::Drain) {
            dhu_tq_load_impl<0>(iter, dhu_tqa, dhu_tqb, dhu_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_l1);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Phase::Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(dhu_tqa);
        }

        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dvbc_u1);
            fin_dvb_fix_impl<1>(iter - 1, fin_dvb_u1, fin_dvbc_u1);
            syncCV.Signal<FIXtoV_UBReady>();
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dvbc_u1);
        }

        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(dhu_tqa);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(dhu_tqc);
            dhu_tq_mmad_impl<0>(iter, dhu_tqc, dhu_tqa, dhu_tqb);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(dhu_tqc);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(dhu_tqa);
        }
        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<MTE3toMTE1_L1Ready, 9>();
        }

        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
        if constexpr (phase != Phase::Fill) {
            fin_ix0_t0_load_impl<0>(iter - 1, fin_ix0a0, fin_ix0b0, prep_da, fin_dak_l1, fin_kneg_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a0);
        }

        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_b1_l1);
        if constexpr (phase != Phase::Fill) {
            fin_ix1_t0_load_impl<0>(iter - 1, fin_ix1a0, fin_ix1b0, prep_da, fin_dak_l1, fin_kneg_b1_l1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_b1_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_ix0c0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a0);
            fin_ix0_t0_mmad_impl<0>(iter - 1, fin_ix0c0, fin_ix0a0, fin_ix0b0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a0);
        }
        AscendC::Mutex::Lock<PIPE_MTE2>(prep_l1);
        if constexpr (phase != Phase::Drain) {
            prep_load_impl<0>(iter, prep_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(prep_l1);

        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_l1);
        if constexpr (phase != Phase::Fill) {
            fin_ix0_t1_load_impl<0>(iter - 1, fin_ix0a1, fin_ix0b1, prep_da, fin_dak_l1, fin_kneg_l1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);

        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_b1_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_b1_l1);
        if constexpr (phase != Phase::Fill) {
            fin_iy1_t1_load_impl<0>(iter - 1, fin_iy1a1, fin_iy1b1, prep_da, fin_dak_l1, fin_qpos_b1_l1,
                                    fin_bkpos_b1_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_b1_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_b1_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a1);
            fin_ix0_t1_mmad_impl<0>(iter - 1, fin_ix0c1, fin_ix0a1, fin_ix0b1, fin_ix0c0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_ix1c0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a0);
            fin_ix1_t0_mmad_impl<0>(iter - 1, fin_ix1c0, fin_ix1a0, fin_ix1b0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a0);
        }

        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a0);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_b1_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_b1_l1);
        if constexpr (phase != Phase::Fill) {
            fin_iy1_t0_load_impl<0>(iter - 1, fin_iy1a0, fin_iy1b0, prep_da, fin_dak_l1, fin_qpos_b1_l1,
                                    fin_bkpos_b1_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_b1_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_b1_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
        if constexpr (phase != Phase::Fill) {
            fin_ix0_t2_load_impl<0>(iter - 1, fin_ix0a2, fin_ix0b2, prep_da, fin_dak_l1, fin_kneg_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_iy1c0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a0);
            fin_iy1_t0_mmad_impl<0>(iter - 1, fin_iy1c0, fin_iy1a0, fin_iy1b0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a1);
            fin_iy1_t1_mmad_impl<0>(iter - 1, fin_iy1c1, fin_iy1a1, fin_iy1b1, fin_iy1c0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a1);
            syncCV.Wait<MTE3toMTE1_L1Ready, 1>();
            syncCV.Wait<MTE3toMTE1_L1Ready, 1>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(dhu_twa_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_bke_l1_u1);
        if constexpr (phase != Phase::Fill) {
            dhu_tw_load_impl<1>(iter - 1, dhu_twa_u1, dhu_twb_u1, fin_bke_l1_u1, fin_dw_l1_u1);
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(dhu_twa_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bke_l1_u1);

        AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a0);
            fin_iy0_t0_load_impl<0>(iter - 1, fin_iy0a0, fin_iy0b0, prep_da, fin_dak_l1, fin_qpos_l1, fin_bkpos_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a0);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(dhu_twa_u1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(dhu_twc_u1);
            dhu_tw_mmad_impl<1>(iter - 1, dhu_twc_u1, dhu_twa_u1, dhu_twb_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(dhu_twa_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(dhu_twc_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
        if constexpr (phase != Phase::Fill) {
            fin_iy0_t1_load_impl<0>(iter - 1, fin_iy0a1, fin_iy0b1, prep_da, fin_dak_l1, fin_qpos_l1, fin_bkpos_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_iy0c0);
            fin_iy0_t0_mmad_impl<0>(iter - 1, fin_iy0c0, fin_iy0a0, fin_iy0b0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a0);
            syncCV.Wait<MTE3toFIX_UBRelease, 5>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(dhu_twc_u1);
            dhu_tw_fix_impl<1>(iter - 1, dhu_tw_u1, dhu_twc_u1);
            syncCV.Signal<FIXtoV_UBReady>();
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(dhu_twc_u1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_b1_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a1);
            fin_iy0_t1_mmad_impl<0>(iter - 1, fin_iy0c1, fin_iy0a1, fin_iy0b1, fin_iy0c0);
            fin_ix1_t1_load_impl<0>(iter - 1, fin_ix1a1, fin_ix1b1, prep_da, fin_dak_l1, fin_kneg_b1_l1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_b1_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a2);
            fin_ix0_t2_mmad_impl<0>(iter - 1, fin_ix0c2, fin_ix0a2, fin_ix0b2, fin_ix0c1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_ix0c2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_l1);
        if constexpr (phase != Phase::Fill) {
            fin_iy0_t2_load_impl<0>(iter - 1, fin_iy0a2, fin_iy0b2, prep_da, fin_dak_l1, fin_qpos_l1, fin_bkpos_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a1);
            fin_ix1_t1_mmad_impl<0>(iter - 1, fin_ix1c1, fin_ix1a1, fin_ix1b1, fin_ix1c0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_b1_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
        if constexpr (phase != Phase::Fill) {
            fin_ix1_t2_load_impl<0>(iter - 1, fin_ix1a2, fin_ix1b2, prep_da, fin_dak_l1, fin_kneg_b1_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_b1_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a2);
            fin_iy0_t2_mmad_impl<0>(iter - 1, fin_iy0c2, fin_iy0a2, fin_iy0b2, fin_iy0c1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_iy0c2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a2);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_b1_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_b1_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a2);
            fin_iy1_t2_load_impl<0>(iter - 1, fin_iy1a2, fin_iy1b2, prep_da, fin_dak_l1, fin_qpos_b1_l1,
                                    fin_bkpos_b1_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_b1_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_b1_l1);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a2);
            fin_ix1_t2_mmad_impl<0>(iter - 1, fin_ix1c2, fin_ix1a2, fin_ix1b2, fin_ix1c1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_ix1c2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a2);
        }

        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<VtoMTE1_UBRelease, 1>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_gate_state_l1);
        if constexpr (phase != Phase::Fill) {
            fin_gate_state_load_impl<0>(iter - 1, fin_gate_state_remote, fin_gate_state_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_gate_state_l1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE1toV_UBReady>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a2);
            fin_iy1_t2_mmad_impl<0>(iter - 1, fin_iy1c2, fin_iy1a2, fin_iy1b2, fin_iy1c1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a2);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_iy1c2);
        }

        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(prep_va);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_iy0c2);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_iy1c2);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_ix0c2);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_ix1c2);
            fin_intra_fix_impl<0>(iter - 1, fin_x_ub, fin_y_ub, fin_z_ub, fin_ix0c2, fin_ix1c2, fin_iy0c2, fin_iy1c2);
        }
        if constexpr (phase != Phase::Drain) {
            prep_dv0_load_impl<0>(iter, prep_va, prep_vb, prep_l1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(prep_va);
        }
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_ix0c2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_ix1c2);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_iy1c2);
            syncCV.Signal<FIXtoV_UBReady>();
            syncCV.Signal<FIXtoV_UBReady>();
            syncCV.Signal<FIXtoV_UBReady>();
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_iy0c2);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_daka_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1_u1);
        if constexpr (phase != Phase::Fill) {
            fin_dak_load_impl<1>(iter - 1, fin_daka_u1, fin_dakb_u1, prep_l1_u1, fin_dw_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_daka_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE2>(dhu_kg_l1);
        if constexpr (phase != Phase::Drain) {
            dhu_kg_load_impl<0>(iter, dhu_kg_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(dhu_kg_l1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dakc_u1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_daka_u1);
            fin_dak_mmad_impl<1>(iter - 1, fin_dakc_u1, fin_daka_u1, fin_dakb_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_daka_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dakc_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(prep_aa_u1);
            prep_daqk_load_impl<1>(iter - 1, prep_aa_u1, prep_ab_u1, prep_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(prep_aa_u1);
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Wait<VtoFIX_UBRelease, 1>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(dhu_tqc);
            dhu_tq_fix_impl<0>(iter, dhu_tq, dhu_tqc);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(dhu_tqc);
            syncCV.Signal<FIXtoV_UBReady>();
        }
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(prep_aa_u1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(prep_ac_u1);
            prep_daqk_mmad_impl<1>(iter - 1, prep_ac_u1, prep_aa_u1, prep_ab_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(prep_ac_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(prep_aa_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1_u1);
        if constexpr (phase != Phase::Fill) {
            fin_dkgb_load_impl<1>(iter - 1, fin_dkgba_u1, fin_dkgbb_u1, fin_dw_l1_u1, prep_l1_u1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1_u1);

        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba_u1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dkgbc0_u1);
            fin_dkgb_mmad_impl<1>(iter - 1, fin_dkgbc0_u1, fin_dkgba_u1, fin_dkgbb_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba_u1);
        }

        if constexpr (phase != Phase::Drain) {
            syncCV.Wait<VtoMTE1_UBRelease, 1>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1);
        if constexpr (phase != Phase::Drain) {
            dhu_h_load_impl<0>(iter, dhu_h_ub, prep_l1);
            syncCV.Signal<MTE1toV_UBReady>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(prep_qa_u1);
            prep_dq_load_impl<1>(iter - 1, prep_qa_u1, prep_qb_u1, prep_l1_u1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(prep_qa_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(prep_qc_u1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(prep_qa_u1);
            prep_dq_mmad_impl<1>(iter - 1, prep_qc_u1, prep_qa_u1, prep_qb_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(prep_qa_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(prep_qc_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba1_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1_u1);
        if constexpr (phase != Phase::Fill) {
            fin_dkgb_residual_load_impl<1>(iter - 1, fin_dkgba1_u1, fin_dkgbb1_u1, fin_dw_l1_u1, prep_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba1_u1);
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba1_u1);
            fin_dkgb_residual_mmad_impl<1>(iter - 1, fin_dkgbc_u1, fin_dkgba1_u1, fin_dkgbb1_u1, fin_dkgbc0_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba1_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dkgbc_u1);
        }

        AscendC::Mutex::Lock<PIPE_MTE2>(fin_l1);
        if constexpr (phase != Phase::Drain) {
            fin_load_l1_impl<0>(iter, fin_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(fin_l1);

        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dkgbc_u1);
            fin_dkgb_fix_impl<1>(iter - 1, fin_dkgb_u1, fin_dkgbc_u1);
            syncCV.Signal<FIXtoV_UBReady>();
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dkgbc_u1);
        }

        if constexpr (phase != Phase::Drain) {
            syncCV.Wait<MTE3toMTE1_L1Ready, 1>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(dhu_kg_l1);
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(dhu_dsa);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(dhu_dh_l1);
        if constexpr (phase != Phase::Drain) {
            dhu_dvs_load_impl<0>(iter, dhu_dsa, dhu_dsb, dhu_kg_l1, dhu_dh_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_kg_l1);
        if constexpr (phase != Phase::Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(dhu_dsa);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_dh_l1);
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(prep_va);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(prep_vc);
            prep_dv0_mmad_impl<0>(iter, prep_vc, prep_va, prep_vb);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(prep_vc);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(prep_va);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(dhu_dsc);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(dhu_dsa);
            dhu_dvs_mmad_impl<0>(iter, dhu_dsc, dhu_dsa, dhu_dsb);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(dhu_dsc);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(dhu_dsa);
        }

        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<MTE3toMTE1_L1Ready, 2>();
        }
        if constexpr (phase == Phase::Drain) {
            syncCV.Wait<MTE3toMTE1_L1Ready, 1>();
        }
        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<MTE3toMTE1_UBRelease, 1>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(gate_suffix_l1);
        if constexpr (phase != Phase::Fill) {
            gate_suffix_load_impl<0>(iter - 1, gate_suffix_remote, gate_suffix_l1);
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(gate_suffix_l1);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE1toV_UBReady>();
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Wait<VtoFIX_UBRelease, 2>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_l1_u1);
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(dhu_dsc);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(dhu_dh_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dksa_u1);
            fin_dks_load_impl<1>(iter - 1, fin_dksa_u1, fin_dksb_u1, fin_l1_u1, dhu_dh_l1_u1);
        }
        if constexpr (phase != Phase::Drain) {
            dhu_dvs_fix_impl<0>(iter, dhu_ds_acc, dhu_dsc);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_dh_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dksa_u1);
        }
        if constexpr (phase != Phase::Drain) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(dhu_dsc);
        }
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<FIXtoV_UBReady>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_l1_u1);

        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(prep_vc);
            prep_dv0_fix_impl<0>(iter, prep_dv0_ub, prep_vc);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(prep_vc);
            syncCV.Signal<FIXtoV_UBReady>();
        }
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dksc_u1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dksa_u1);
            fin_dks_mmad_impl<1>(iter - 1, fin_dksc_u1, fin_dksa_u1, fin_dksb_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dksc_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dksa_u1);
            syncCV.Wait<VtoFIX_UBRelease, 1>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dksc_u1);
            fin_dks_fix_impl<1>(iter - 1, fin_dks_u1, fin_dksc_u1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dksc_u1);
            syncCV.Signal<FIXtoV_UBReady>();
        }

        if constexpr (phase == Phase::Fill) {
            syncCV.Wait<MTE3toMTE1_L1Ready, 2>();
        }
        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<MTE3toMTE1_L1Ready, 1>();
        }
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dvba);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(dhu_dvs_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_l1);
        if constexpr (phase != Phase::Drain) {
            fin_dvb_load_impl<0>(iter, fin_dvba, fin_dvbb, fin_l1, dhu_dvs_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_dvs_l1);
        if constexpr (phase != Phase::Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dvba);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_l1);
        if (phase == Phase::Steady || (phase == Phase::Fill && pairs > 1)) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<MTE3toFIX_UBRelease, 1>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dakc_u1);
            fin_dak_fix_impl<1>(iter - 1, fin_dak_raw_u1, fin_dakc_u1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dakc_u1);
            syncCV.Signal<FIXtoV_UBReady>();
        }
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dvba);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dvbc);
            fin_dvb_mmad_impl<0>(iter, fin_dvbc, fin_dvba, fin_dvbb);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dvbc);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dvba);
        }

        if constexpr (phase == Phase::Fill) {
            syncCV.Wait<MTE3toMTE1_UBRelease, 1>();
        }
        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<MTE3toMTE1_UBRelease, 2>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(dhu_rh_l1);
        if constexpr (phase != Phase::Drain) {
            dhu_rh_load_impl<0>(iter, dhu_rh_full, dhu_rh_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_rh_l1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
            syncCV.Signal<MTE1toV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE2>(dhu_l1_u1);
        if constexpr (phase != Phase::Drain) {
            dhu_load_impl<1>(iter, dhu_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(dhu_l1_u1);
        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<VtoFIX_UBRelease, 3>();
        }
        if constexpr (phase == Phase::Drain) {
            syncCV.Wait<VtoFIX_UBRelease, 2>();
        }
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(prep_qc_u1);
            prep_dq_fix_impl<1>(iter - 1, prep_dq_ub_u1, prep_qc_u1);
        }

        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(prep_qc_u1);
        }

        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<FIXtoV_UBReady>();
        }

        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(prep_ac_u1);
            prep_daqk_fix_impl<1>(iter - 1, prep_da_raw_u1, prep_ac_u1);
            syncCV.Signal<FIXtoV_UBReady>();
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(prep_ac_u1);
        }
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(dhu_tqa_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(dhu_l1_u1);
        if constexpr (phase != Phase::Drain) {
            dhu_tq_load_impl<1>(iter, dhu_tqa_u1, dhu_tqb_u1, dhu_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_l1_u1);
        if constexpr (phase != Phase::Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(dhu_tqa_u1);
        }
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }

        if constexpr (phase == Phase::Fill) {
            syncCV.Wait<VtoFIX_UBRelease, 1>();
        }
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dvbc);
            fin_dvb_fix_impl<0>(iter, fin_dvb, fin_dvbc);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dvbc);
            syncCV.Signal<FIXtoV_UBReady>();
        }

        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(dhu_tqa_u1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(dhu_tqc_u1);
            dhu_tq_mmad_impl<1>(iter, dhu_tqc_u1, dhu_tqa_u1, dhu_tqb_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(dhu_tqa_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(dhu_tqc_u1);
        }
        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<MTE3toMTE1_L1Ready, 4>();
            syncCV.Wait<MTE3toMTE1_L1Ready, 5>();
        }

        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a0_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_l1_u1);
        if constexpr (phase != Phase::Fill) {
            fin_ix0_t0_load_impl<1>(iter - 1, fin_ix0a0_u1, fin_ix0b0_u1, prep_da_u1, fin_dak_l1_u1, fin_kneg_l1_u1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a0_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_l1_u1);

        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a0_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_b1_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
        if constexpr (phase != Phase::Fill) {
            fin_ix1_t0_load_impl<1>(iter - 1, fin_ix1a0_u1, fin_ix1b0_u1, prep_da_u1, fin_dak_l1_u1, fin_kneg_b1_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_b1_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a0_u1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_ix0c0_u1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a0_u1);
            fin_ix0_t0_mmad_impl<1>(iter - 1, fin_ix0c0_u1, fin_ix0a0_u1, fin_ix0b0_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a0_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE2>(prep_l1_u1);
        if constexpr (phase != Phase::Drain) {
            prep_load_impl<1>(iter, prep_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(prep_l1_u1);

        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a1_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
        if constexpr (phase != Phase::Fill) {
            fin_ix0_t1_load_impl<1>(iter - 1, fin_ix0a1_u1, fin_ix0b1_u1, prep_da_u1, fin_dak_l1_u1, fin_kneg_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a1_u1);
        }

        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a1_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_b1_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_b1_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
        if constexpr (phase != Phase::Fill) {
            fin_iy1_t1_load_impl<1>(iter - 1, fin_iy1a1_u1, fin_iy1b1_u1, prep_da_u1, fin_dak_l1_u1, fin_qpos_b1_l1_u1,
                                    fin_bkpos_b1_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_b1_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_b1_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a1_u1);
            fin_ix0_t1_mmad_impl<1>(iter - 1, fin_ix0c1_u1, fin_ix0a1_u1, fin_ix0b1_u1, fin_ix0c0_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a1_u1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_ix1c0_u1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a0_u1);
            fin_ix1_t0_mmad_impl<1>(iter - 1, fin_ix1c0_u1, fin_ix1a0_u1, fin_ix1b0_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a0_u1);
        }

        AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_b1_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_b1_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a0_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
        if constexpr (phase != Phase::Fill) {
            fin_iy1_t0_load_impl<1>(iter - 1, fin_iy1a0_u1, fin_iy1b0_u1, prep_da_u1, fin_dak_l1_u1, fin_qpos_b1_l1_u1,
                                    fin_bkpos_b1_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_b1_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_b1_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a0_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a2_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
        if constexpr (phase != Phase::Fill) {
            fin_ix0_t2_load_impl<1>(iter - 1, fin_ix0a2_u1, fin_ix0b2_u1, prep_da_u1, fin_dak_l1_u1, fin_kneg_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a2_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_iy1c0_u1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a0_u1);
            fin_iy1_t0_mmad_impl<1>(iter - 1, fin_iy1c0_u1, fin_iy1a0_u1, fin_iy1b0_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a0_u1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a1_u1);
            fin_iy1_t1_mmad_impl<1>(iter - 1, fin_iy1c1_u1, fin_iy1a1_u1, fin_iy1b1_u1, fin_iy1c0_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a1_u1);
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Wait<MTE3toMTE1_L1Ready, 2>();
        }

        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1);
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(dhu_twa);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_bke_l1);
        if constexpr (phase != Phase::Drain) {
            dhu_tw_load_impl<0>(iter, dhu_twa, dhu_twb, fin_bke_l1, fin_dw_l1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(dhu_twa);
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bke_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1);

        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a0_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
        if constexpr (phase != Phase::Fill) {
            fin_iy0_t0_load_impl<1>(iter - 1, fin_iy0a0_u1, fin_iy0b0_u1, prep_da_u1, fin_dak_l1_u1, fin_qpos_l1_u1,
                                    fin_bkpos_l1_u1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a0_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_l1_u1);
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(dhu_twa);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(dhu_twc);
            dhu_tw_mmad_impl<0>(iter, dhu_twc, dhu_twa, dhu_twb);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(dhu_twa);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(dhu_twc);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a1_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
        if constexpr (phase != Phase::Fill) {
            fin_iy0_t1_load_impl<1>(iter - 1, fin_iy0a1_u1, fin_iy0b1_u1, prep_da_u1, fin_dak_l1_u1, fin_qpos_l1_u1,
                                    fin_bkpos_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a0_u1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_iy0c0_u1);
            fin_iy0_t0_mmad_impl<1>(iter - 1, fin_iy0c0_u1, fin_iy0a0_u1, fin_iy0b0_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a0_u1);
        }
        if constexpr (phase == Phase::Fill) {
            syncCV.Wait<MTE3toFIX_UBRelease, 1>();
        }
        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<MTE3toFIX_UBRelease, 2>();
        }
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(dhu_twc);
            dhu_tw_fix_impl<0>(iter, dhu_tw, dhu_twc);
            syncCV.Signal<FIXtoV_UBReady>();
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(dhu_twc);
        }
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a1_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_b1_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a1_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
        if constexpr (phase != Phase::Fill) {
            fin_iy0_t1_mmad_impl<1>(iter - 1, fin_iy0c1_u1, fin_iy0a1_u1, fin_iy0b1_u1, fin_iy0c0_u1);
            fin_ix1_t1_load_impl<1>(iter - 1, fin_ix1a1_u1, fin_ix1b1_u1, prep_da_u1, fin_dak_l1_u1, fin_kneg_b1_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_b1_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a1_u1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix0a2_u1);
            fin_ix0_t2_mmad_impl<1>(iter - 1, fin_ix0c2_u1, fin_ix0a2_u1, fin_ix0b2_u1, fin_ix0c1_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_ix0c2_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix0a2_u1);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a2_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
        if constexpr (phase != Phase::Fill) {
            fin_iy0_t2_load_impl<1>(iter - 1, fin_iy0a2_u1, fin_iy0b2_u1, prep_da_u1, fin_dak_l1_u1, fin_qpos_l1_u1,
                                    fin_bkpos_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a2_u1);
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a1_u1);
            fin_ix1_t1_mmad_impl<1>(iter - 1, fin_ix1c1_u1, fin_ix1a1_u1, fin_ix1b1_u1, fin_ix1c0_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a1_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_kneg_b1_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a2_u1);
            fin_ix1_t2_load_impl<1>(iter - 1, fin_ix1a2_u1, fin_ix1b2_u1, prep_da_u1, fin_dak_l1_u1, fin_kneg_b1_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a2_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_kneg_b1_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy0a2_u1);
            fin_iy0_t2_mmad_impl<1>(iter - 1, fin_iy0c2_u1, fin_iy0a2_u1, fin_iy0b2_u1, fin_iy0c1_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_iy0c2_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy0a2_u1);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a2_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_da_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dak_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_bkpos_b1_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_qpos_b1_l1_u1);
        if constexpr (phase != Phase::Fill) {
            fin_iy1_t2_load_impl<1>(iter - 1, fin_iy1a2_u1, fin_iy1b2_u1, prep_da_u1, fin_dak_l1_u1, fin_qpos_b1_l1_u1,
                                    fin_bkpos_b1_l1_u1);
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_bkpos_b1_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dak_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_qpos_b1_l1_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_da_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a2_u1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_ix1a2_u1);
            fin_ix1_t2_mmad_impl<1>(iter - 1, fin_ix1c2_u1, fin_ix1a2_u1, fin_ix1b2_u1, fin_ix1c1_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_ix1a2_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_ix1c2_u1);
        }
        if constexpr (phase == Phase::Drain) {
            syncCV.Wait<MTE3toMTE1_UBRelease, 1>();
        }

        AscendC::Mutex::Lock<PIPE_MTE1>(fin_gate_state_l1_u1);
        if constexpr (phase != Phase::Fill) {
            fin_gate_state_load_impl<1>(iter - 1, fin_gate_state_remote_u1, fin_gate_state_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_gate_state_l1_u1);
        if constexpr (phase != Phase::Fill) {
            syncCV.Signal<MTE1toV_UBReady>();
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_iy1a2_u1);
            fin_iy1_t2_mmad_impl<1>(iter - 1, fin_iy1c2_u1, fin_iy1a2_u1, fin_iy1b2_u1, fin_iy1c1_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_iy1c2_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_iy1a2_u1);
        }

        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<MTE3toFIX_UBRelease, 1>();
        }
        if constexpr (phase == Phase::Drain) {
            syncCV.Wait<MTE3toFIX_UBRelease, 2>();
        }
        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<MTE3toFIX_UBRelease, 1>();
        }

        AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1_u1);
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(prep_va_u1);
        }
        if constexpr (phase != Phase::Fill) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_ix0c2_u1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_iy1c2_u1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_ix1c2_u1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_iy0c2_u1);
        }
        if constexpr (phase != Phase::Drain) {
            prep_dv0_load_impl<1>(iter, prep_va_u1, prep_vb_u1, prep_l1_u1);
        }
        if constexpr (phase != Phase::Fill) {
            fin_intra_fix_impl<1>(iter - 1, fin_x_ub_u1, fin_y_ub_u1, fin_z_ub_u1, fin_ix0c2_u1, fin_ix1c2_u1,
                                  fin_iy0c2_u1, fin_iy1c2_u1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_iy0c2_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1_u1);
        if constexpr (phase != Phase::Fill) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_ix0c2_u1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_ix1c2_u1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_iy1c2_u1);
            syncCV.Signal<FIXtoV_UBReady>();
            syncCV.Signal<FIXtoV_UBReady>();
            syncCV.Signal<FIXtoV_UBReady>();
        }
        if constexpr (phase != Phase::Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(prep_va_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1);
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_daka);
            fin_dak_load_impl<0>(iter, fin_daka, fin_dakb, prep_l1, fin_dw_l1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_daka);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1);
        AscendC::Mutex::Lock<PIPE_MTE2>(dhu_kg_l1_u1);
        if constexpr (phase != Phase::Drain) {
            dhu_kg_load_impl<1>(iter, dhu_kg_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(dhu_kg_l1_u1);
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_daka);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dakc);
            fin_dak_mmad_impl<0>(iter, fin_dakc, fin_daka, fin_dakb);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dakc);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_daka);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1);
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(prep_aa);
            prep_daqk_load_impl<0>(iter, prep_aa, prep_ab, prep_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1);
        if constexpr (phase != Phase::Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(prep_aa);
            syncCV.Wait<VtoFIX_UBRelease, 1>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(dhu_tqc_u1);
            dhu_tq_fix_impl<1>(iter, dhu_tq_u1, dhu_tqc_u1);
            syncCV.Signal<FIXtoV_UBReady>();
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(dhu_tqc_u1);
        }

        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(prep_ac);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(prep_aa);
            prep_daqk_mmad_impl<0>(iter, prep_ac, prep_aa, prep_ab);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(prep_aa);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(prep_ac);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1);
        if constexpr (phase != Phase::Drain) {
            fin_dkgb_load_impl<0>(iter, fin_dkgba, fin_dkgbb, fin_dw_l1, prep_l1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1);

        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dkgbc0);
            fin_dkgb_mmad_impl<0>(iter, fin_dkgbc0, fin_dkgba, fin_dkgbb);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba);
        }

        if constexpr (phase != Phase::Drain) {
            syncCV.Wait<VtoMTE1_UBRelease, 2>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1_u1);
        if constexpr (phase != Phase::Drain) {
            dhu_h_load_impl<1>(iter, dhu_h_ub_u1, prep_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toV_UBReady>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1);
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(prep_qa);
            prep_dq_load_impl<0>(iter, prep_qa, prep_qb, prep_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1);
        if constexpr (phase != Phase::Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(prep_qa);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(prep_qc);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(prep_qa);
            prep_dq_mmad_impl<0>(iter, prep_qc, prep_qa, prep_qb);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(prep_qc);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(prep_qa);
        }

        AscendC::Mutex::Lock<PIPE_MTE1>(fin_dw_l1);
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(prep_l1);
        if constexpr (phase != Phase::Drain) {
            fin_dkgb_residual_load_impl<0>(iter, fin_dkgba1, fin_dkgbb1, fin_dw_l1, prep_l1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_dw_l1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(prep_l1);
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dkgba1);
            fin_dkgb_residual_mmad_impl<0>(iter, fin_dkgbc, fin_dkgba1, fin_dkgbb1, fin_dkgbc0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dkgba1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dkgbc);
        }

        AscendC::Mutex::Lock<PIPE_MTE2>(fin_l1_u1);
        if constexpr (phase != Phase::Drain) {
            fin_load_l1_impl<1>(iter, fin_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(fin_l1_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Wait<VtoFIX_UBRelease, 4>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dkgbc);
            fin_dkgb_fix_impl<0>(iter, fin_dkgb, fin_dkgbc);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dkgbc);
            syncCV.Signal<FIXtoV_UBReady>();
        }

        if constexpr (phase != Phase::Drain) {
            syncCV.Wait<MTE3toMTE1_L1Ready, 1>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(dhu_kg_l1_u1);
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(dhu_dsa_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(dhu_dh_l1_u1);
        if constexpr (phase != Phase::Drain) {
            dhu_dvs_load_impl<1>(iter, dhu_dsa_u1, dhu_dsb_u1, dhu_kg_l1_u1, dhu_dh_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_dh_l1_u1);
        if constexpr (phase != Phase::Drain) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(dhu_dsa_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_kg_l1_u1);
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(prep_va_u1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(prep_vc_u1);
            prep_dv0_mmad_impl<1>(iter, prep_vc_u1, prep_va_u1, prep_vb_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(prep_va_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(prep_vc_u1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(dhu_dsc_u1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(dhu_dsa_u1);
            dhu_dvs_mmad_impl<1>(iter, dhu_dsc_u1, dhu_dsa_u1, dhu_dsb_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(dhu_dsa_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(dhu_dsc_u1);
        }

        if constexpr (phase != Phase::Fill) {
            syncCV.Wait<VtoMTE1_UBRelease, 1>();
        }
        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<MTE3toMTE1_L1Ready, 2>();
        }
        if constexpr (phase == Phase::Drain) {
            syncCV.Wait<MTE3toMTE1_L1Ready, 1>();
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(gate_suffix_l1_u1);
        if constexpr (phase != Phase::Fill) {
            gate_suffix_load_impl<1>(iter - 1, gate_suffix_remote_u1, gate_suffix_l1_u1);
            syncCV.Signal<MTE1toV_UBReady>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(gate_suffix_l1_u1);

        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dksa);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_l1);
        AscendC::Mutex::Lock<PIPE_MTE1>(dhu_dh_l1);
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(dhu_dsc_u1);
            dhu_dvs_fix_impl<1>(iter, dhu_ds_acc_u1, dhu_dsc_u1);
            fin_dks_load_impl<0>(iter, fin_dksa, fin_dksb, fin_l1, dhu_dh_l1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dksa);
        }
        if (phase == Phase::Steady || (phase == Phase::Fill && pairs > 1)) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<FIXtoV_UBReady>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_dh_l1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_l1);
        if constexpr (phase != Phase::Drain) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(dhu_dsc_u1);
        }

        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(prep_vc_u1);
            prep_dv0_fix_impl<1>(iter, prep_dv0_ub_u1, prep_vc_u1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(prep_vc_u1);
            syncCV.Signal<FIXtoV_UBReady>();
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dksc);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dksa);
            fin_dks_mmad_impl<0>(iter, fin_dksc, fin_dksa, fin_dksb);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dksc);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dksa);
        }

        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dksc);
            fin_dks_fix_impl<0>(iter, fin_dks, fin_dksc);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dksc);
            syncCV.Signal<FIXtoV_UBReady>();
        }

        if constexpr (phase == Phase::Fill) {
            syncCV.Wait<MTE3toMTE1_L1Ready, 2>();
        }
        if constexpr (phase == Phase::Steady) {
            syncCV.Wait<MTE3toMTE1_L1Ready, 1>();
        }
        if constexpr (phase != Phase::Drain) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(fin_dvba_u1);
        }
        AscendC::Mutex::Lock<PIPE_MTE1>(dhu_dvs_l1_u1);
        AscendC::Mutex::Lock<PIPE_MTE1>(fin_l1_u1);
        if constexpr (phase != Phase::Drain) {
            fin_dvb_load_impl<1>(iter, fin_dvba_u1, fin_dvbb_u1, fin_l1_u1, dhu_dvs_l1_u1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(fin_dvba_u1);
        }
        if (phase == Phase::Steady || (phase == Phase::Fill && pairs > 1)) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_dvs_l1_u1);
        AscendC::Mutex::Unlock<PIPE_MTE1>(fin_l1_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Wait<MTE3toFIX_UBRelease, 2>();
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(fin_dakc);
            fin_dak_fix_impl<0>(iter, fin_dak_raw, fin_dakc);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(fin_dakc);
            syncCV.Signal<FIXtoV_UBReady>();
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(fin_dvbc_u1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(fin_dvba_u1);
            fin_dvb_mmad_impl<1>(iter, fin_dvbc_u1, fin_dvba_u1, fin_dvbb_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(fin_dvbc_u1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(fin_dvba_u1);
        }

        AscendC::Mutex::Lock<PIPE_MTE1>(dhu_rh_l1_u1);
        if constexpr (phase != Phase::Drain) {
            dhu_rh_load_impl<1>(iter, dhu_rh_full_u1, dhu_rh_l1_u1);
        }
        AscendC::Mutex::Unlock<PIPE_MTE1>(dhu_rh_l1_u1);
        if constexpr (phase != Phase::Drain) {
            syncCV.Signal<MTE1toMTE3_L1Release>();
            syncCV.Signal<MTE1toV_UBReady>();
        }
    }

    __aicore__ inline void Process(int pairs)
    {
        syncCV.Init();
        Step<Phase::Fill>(0, pairs);
        for (int iter = 1; iter < pairs; ++iter) {
            Step<Phase::Steady>(iter, pairs);
        }
        Step<Phase::Drain>(pairs, pairs);
        syncCV.Finalize();
    }
};

} // namespace KdaBackward
