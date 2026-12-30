/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#define CATLASS_ARCH 3510

#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "../block/block_scheduler_gdn_fwd_h.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "../../epilogue/block/block_epilogue_gdn_fwdh_update.hpp"
#include "../../epilogue/block/block_epilogue_gdn_fwdh_vnew.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "kernel_utils/block/block_mmad_pingpong_tla.hpp"
#include "kernel_utils/block/block_mmad_pingpong_tla_multi.hpp"
#include "kernel_utils/block/block_mmad_pingpong_tla_preloadA_l1B.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm_coord.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

using _0 = tla::Int<0>;
using _1 = tla::Int<1>;
using _2 = tla::Int<2>;
using _4 = tla::Int<4>;
using _8 = tla::Int<8>;
using _16 = tla::Int<16>;
using _32 = tla::Int<32>;
using _64 = tla::Int<64>;
using _128 = tla::Int<128>;
using _256 = tla::Int<256>;
using _512 = tla::Int<512>;
using _1024 = tla::Int<1024>;
using _2048 = tla::Int<2048>;
using _4096 = tla::Int<4096>;
using _8192 = tla::Int<8192>;
using _16384 = tla::Int<16384>;
using _32768 = tla::Int<32768>;
using _65536 = tla::Int<65536>;


#include "kernel_operator.h"
using namespace Catlass;
using namespace tla;

namespace Catlass::Gemm::Kernel {

// One VF register owns 64 independent value columns. Keeping the recurrent
// state and decayed updates in UB avoids feeding the rounded public h/v_new
// tensors back into the scan.
static __simd_vf__ inline void FwdHResidual(__ubuf__ float *v, __ubuf__ float *w, __ubuf__ float *h,
                                           uint16_t rows, uint16_t keys)
{
    using namespace AscendC::MicroAPI;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> acc, coeff, value, product;
    for (uint16_t t = 0; t < rows; ++t) {
        Duplicate(acc, 0.0f, mask);
        for (uint16_t i = 0; i < keys; ++i) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, w + t * keys + i);
            LoadAlign(value, h + i * 64);
            Mul(product, coeff, value, mask);
            Add(acc, acc, product, mask);
        }
        LoadAlign(value, v + t * 64);
        Sub(value, value, acc, mask);
        StoreAlign(v + t * 64, value, mask);
    }
}

static __simd_vf__ inline void FwdHScale(__ubuf__ float *v, __ubuf__ float *gate, uint16_t rows)
{
    using namespace AscendC::MicroAPI;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> last, coeff, value;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(last, gate + rows - 1);
    for (uint16_t t = 0; t < rows; ++t) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, gate + t);
        Sub(coeff, last, coeff, mask);
        Exp(coeff, coeff, mask);
        LoadAlign(value, v + t * 64);
        Mul(value, value, coeff, mask);
        StoreAlign(v + t * 64, value, mask);
    }
}

static __simd_vf__ inline void FwdHAccumulate(__ubuf__ float *h, __ubuf__ float *k, __ubuf__ float *v,
                                             __ubuf__ float *gate, __ubuf__ float *keyGate,
                                             uint16_t rows, uint16_t keys)
{
    using namespace AscendC::MicroAPI;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> acc, coeff, value, product, last;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(last, gate + rows - 1);
    for (uint16_t i = 0; i < keys; ++i) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, keyGate + i);
        Add(coeff, coeff, last, mask);
        Exp(coeff, coeff, mask);
        LoadAlign(acc, h + i * 64);
        Mul(acc, acc, coeff, mask);
        for (uint16_t t = 0; t < rows; ++t) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, k + t * keys + i);
            LoadAlign(value, v + t * 64);
            Mul(product, coeff, value, mask);
            Add(acc, acc, product, mask);
        }
        StoreAlign(h + i * 64, acc, mask);
    }
}

// AIV prepares the two NZ planes directly in UB. A 64-column strip
// occupies four 16-column NZ blocks. The Cube reads them as a single tile.
namespace StateStrip {
using namespace AscendC::MicroAPI;
constexpr CastTrait DOWN = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr CastTrait UP = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

template <typename T, bool SaveState, bool ScalarGate, bool KeyGate, bool Update>
static __simd_vf__ inline void Pack(__ubuf__ float *src, __ubuf__ T *high,
                                    __ubuf__ T *rounded, __ubuf__ float *product, __ubuf__ float *gate,
                                    __ubuf__ float *keyGate, uint16_t rows, uint16_t valid)
{
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    MaskReg blocks = CreateMask<T, MaskPattern::ALL>();
    RegTensor<float> x, reconstructed, residual;
    RegTensor<T> hi, lo, packed, unused;
    RegTensor<float> last, coeff, y;
    if constexpr (ScalarGate && (!SaveState || Update)) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(last, gate + valid - 1);
    } else {
        Duplicate(last, 0.0f, full);
    }
    if constexpr (Update && !KeyGate) {
        Exp(last, last, full);
    }
    for (uint16_t i = 0; i < rows; ++i) {
        LoadAlign(x, src + i * 64);
        if constexpr (Update) {
            if constexpr (KeyGate) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, keyGate + i);
                Add(coeff, coeff, last, full);
                Exp(coeff, coeff, full);
                Mul(x, x, coeff, full);
            } else {
                Mul(x, x, last, full);
            }
            LoadAlign(y, product + i * 64);
            Add(x, x, y, full);
            StoreAlign(src + i * 64, x, full);
        }
        if constexpr (!SaveState) {
            LoadAlign(y, product + i * 64);
            Sub(x, x, y, full);
            Cast<T, float, DOWN>(hi, x, full);
            StoreAlign<T, StoreDist::DIST_PACK_B32>(rounded + i * 64, hi, full);
            if constexpr (ScalarGate) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, gate + i);
                Sub(coeff, last, coeff, full);
                Exp(coeff, coeff, full);
                Mul(x, x, coeff, full);
            }
        }
        Cast<T, float, DOWN>(hi, x, full);
        Cast<float, T, UP>(reconstructed, hi, full);
        Sub(residual, x, reconstructed, full);
        Cast<T, float, DOWN>(lo, residual, full);
        if constexpr (SaveState) {
            StoreAlign<T, StoreDist::DIST_PACK_B32>(rounded + i * 64, hi, full);
        }
        // The even lanes hold 64 high values followed by 64 residuals.
        // Store eight C0 blocks at NZ row stride, keeping both planes adjacent.
        DeInterleave(packed, unused, hi, lo);
        StoreAlign<T, DataCopyMode::DATA_BLOCK_COPY>(high + i * 16, packed, static_cast<uint32_t>(rows), blocks);
    }
}
} // namespace StateStrip

static __simd_vf__ inline void FwdHCarry(__ubuf__ float *h, __ubuf__ float *k,
                                             __ubuf__ float *gate, __ubuf__ float *keyGate,
                                             uint16_t rows, uint16_t keys)
{
    using namespace AscendC::MicroAPI;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> acc, coeff, value, last;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(last, gate + rows - 1);
    for (uint16_t i = 0; i < keys; ++i) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, keyGate + i);
        Add(coeff, coeff, last, mask);
        Exp(coeff, coeff, mask);
        LoadAlign(acc, h + i * 64);
        Mul(acc, acc, coeff, mask);
        LoadAlign(value, k + i * 64);
        Add(acc, acc, value, mask);
        StoreAlign(h + i * 64, acc, mask);
    }
}

struct GDNFwdHTileShapes128 {
    using L1TileShape = tla::Shape<_128, _128, _128>;
    using L0TileShape = L1TileShape;
};

struct GDNFwdHTileShapes256 {
    using L1TileShape = tla::Shape<_128, _256, _128>;
    using L0TileShape = tla::Shape<_128, _256, _64>;
};

template <bool KGated, bool ScalarGated, bool UseExp2>
struct GDNFwdHGateTag {
    static constexpr bool value = KGated;
    static constexpr bool scalarGated = ScalarGated;
    static constexpr bool useExp2 = UseExp2;
};

template<
    typename INPUT_TYPE,
    typename G_TYPE,
    typename STATE_TYPE,
    typename WORKSPACE_TYPE,
    typename TileShapes = GDNFwdHTileShapes128,
    bool kGated = false,
    bool scalarGated = true,
    bool useExp2 = false
>
class GDNFwdHKernel {
public:

    using ArchTag = Arch::Ascend950;
    using CubeScheduler = typename Catlass::Gemm::Block::BlockSchedulerGdnFwdHCube;
    using VecScheduler = typename Catlass::Gemm::Block::BlockSchedulerGdnFwdHVec;

    using DispatchPolicyTlaMulti = Gemm::MmadPingpongTlaMulti<ArchTag, false, false, 2>;
    using DispatchPolicyTlaTail = Gemm::MmadPingpongTlaMulti<ArchTag, true, false, 1>;
    using DispatchPolicyDirectUb = Common::MmadPingpong<ArchTag, false, false, 2>;
    using DispatchPolicyTlaPreloadAL1B = Gemm::MmadPingpongTlaPreloadAL1B<ArchTag, true>;
    using L1TileShapeVTla = typename TileShapes::L1TileShape;
    using L0TileShapeVTla = typename TileShapes::L0TileShape;

    using WType = Gemm::GemmType<INPUT_TYPE, layout::RowMajor>;
    using HType = Gemm::GemmType<INPUT_TYPE, layout::RowMajor>;
    using VworkType = Gemm::GemmType<WORKSPACE_TYPE, layout::RowMajor>;
    using KType = Gemm::GemmType<INPUT_TYPE, layout::ColumnMajor>;
    using HworkType = Gemm::GemmType<WORKSPACE_TYPE, layout::RowMajor>;
    using VType = Gemm::GemmType<INPUT_TYPE, layout::RowMajor>;
    using GType = Gemm::GemmType<G_TYPE, layout::RowMajor>;
    using UType = Gemm::GemmType<INPUT_TYPE, layout::RowMajor>;
    using FinalStateType = Gemm::GemmType<STATE_TYPE, layout::RowMajor>;
    using VUpdateType = Gemm::GemmType<INPUT_TYPE, layout::zN>;

    // cube 1
    using TileCopyWH = Catlass::Gemm::Tile::PackedTileCopyTla<ArchTag, INPUT_TYPE, layout::RowMajor, INPUT_TYPE, layout::RowMajor, WORKSPACE_TYPE, layout::RowMajor>;
    using TileCopyWHDirectUb = Common::Tile::PackedTileCopyTlaToUB<
        ArchTag, INPUT_TYPE, layout::RowMajor, INPUT_TYPE, layout::RowMajor,
        WORKSPACE_TYPE, layout::RowMajor, void, Gemm::Tile::CopyL0CToUBMode::NO_SPLIT>;
    using BlockMmadWH = Gemm::Block::BlockMmadTla<DispatchPolicyTlaMulti, L1TileShapeVTla, L0TileShapeVTla, INPUT_TYPE, INPUT_TYPE, WORKSPACE_TYPE, void, TileCopyWH>;
    using BlockMmadWHTail = Gemm::Block::BlockMmadTla<DispatchPolicyTlaTail, L1TileShapeVTla, L0TileShapeVTla, INPUT_TYPE, INPUT_TYPE, WORKSPACE_TYPE, void, TileCopyWH>;
    using BlockMmadWHDirectUb = Common::BlockMmadTla<
        DispatchPolicyDirectUb, L1TileShapeVTla, L0TileShapeVTla,
        INPUT_TYPE, INPUT_TYPE, WORKSPACE_TYPE, void, TileCopyWHDirectUb>;

    // cube 2
    using TileCopyKV = Catlass::Gemm::Tile::PackedTileCopyTla<ArchTag, INPUT_TYPE, layout::ColumnMajor, INPUT_TYPE, layout::zN, WORKSPACE_TYPE, layout::RowMajor>;
    using TileCopyKVDirectUb = Common::Tile::PackedTileCopyTlaToUB<
        ArchTag, INPUT_TYPE, layout::ColumnMajor, INPUT_TYPE, layout::zN,
        WORKSPACE_TYPE, layout::RowMajor, void, Gemm::Tile::CopyL0CToUBMode::NO_SPLIT>;
    using TileMmadKV = Gemm::Tile::TileMmadTla<ArchTag, INPUT_TYPE, typename TileCopyKV::LayoutTagL1A>;
    using BlockMmadKV = Gemm::Block::BlockMmadTla<DispatchPolicyTlaMulti, L1TileShapeVTla, L0TileShapeVTla, INPUT_TYPE, INPUT_TYPE, WORKSPACE_TYPE, void, TileCopyKV>;
    using BlockMmadKVTail = Gemm::Block::BlockMmadTla<DispatchPolicyTlaTail, L1TileShapeVTla, L0TileShapeVTla, INPUT_TYPE, INPUT_TYPE, WORKSPACE_TYPE, void, TileCopyKV>;
    using BlockMmadKVDirectUb = Common::BlockMmadTla<
        DispatchPolicyDirectUb, L1TileShapeVTla, L0TileShapeVTla,
        INPUT_TYPE, INPUT_TYPE, WORKSPACE_TYPE, void, TileCopyKVDirectUb>;

    // vec 1
    using DispatchPolicyGDNFwdHVnew = Epilogue::EpilogueAtlasGDNFwdHVnew;
    using GateTag = GDNFwdHGateTag<kGated, scalarGated, useExp2>;
    using EpilogueGDNFwdHVnew = Epilogue::Block::BlockEpilogue<DispatchPolicyGDNFwdHVnew, VType, GType, UType, VworkType, VUpdateType, FinalStateType, GateTag>;

    // vec 2
    using DispatchPolicyGDNFwdHUpdate = Epilogue::EpilogueAtlasGDNFwdHUpdate;
    using EpilogueGDNFwdHUpdate = Epilogue::Block::BlockEpilogue<DispatchPolicyGDNFwdHUpdate, HType, GType, HType, HworkType, FinalStateType, GateTag>;

    using GDNFwdHOffsets = Catlass::Gemm::Block::GDNFwdHOffsets;

    using ElementK = INPUT_TYPE;
    using ElementW = INPUT_TYPE;
    using ElementU = INPUT_TYPE;
    using ElementG = G_TYPE;
    using ElementH = INPUT_TYPE;
    using ElementV = INPUT_TYPE;
    using ElementVUpdate = INPUT_TYPE;
    using ElementVWork = WORKSPACE_TYPE;
    using ElementHWork = WORKSPACE_TYPE;
    using ElementInitialState = STATE_TYPE;
    using ElementFinalState = STATE_TYPE;

    using LayoutW = Catlass::layout::RowMajor;
    using LayoutH = Catlass::layout::RowMajor;
    using LayoutV = Catlass::layout::RowMajor;
    using LayoutK = Catlass::layout::ColumnMajor;
    using LayoutVUpdate = typename VUpdateType::Layout;

    static constexpr uint64_t DIRECT_UB_FREE_FLAG_BEGIN = 1;
    static constexpr uint64_t DIRECT_UB_READY_FLAG_BEGIN = 6;
    static constexpr uint64_t DIRECT_UB_FLAG_STRIDE = 16;
    static constexpr uint32_t DIRECT_UB_STAGES = 2;
    static constexpr uint32_t DIRECT_VEC_NUM = 2;

    uint32_t batch;
    uint32_t seqlen;
    uint32_t kNumHead;
    uint32_t vNumHead;
    uint32_t kHeadDim;
    uint32_t vHeadDim;
    uint32_t chunkSize;
    bool useInitialState;
    bool storeFinalState;
    uint32_t isVariedLen;
    uint32_t shapeBatch;
    uint32_t tokenBatch;
    uint32_t vWorkspaceOffset;
    uint32_t vUpdateWorkspaceOffset;
    uint32_t hWorkspaceOffset;
    uint32_t numSeqWorkspaceOffset;
    uint32_t numChunksWorkspaceOffset;
    uint32_t kDecayWorkspaceOffset;
    bool useDirectFp32Ub;

    AscendC::GlobalTensor<ElementK> gmK;
    AscendC::GlobalTensor<ElementW> gmW;
    AscendC::GlobalTensor<ElementU> gmU;
    AscendC::GlobalTensor<ElementG> gmG;
    AscendC::GlobalTensor<ElementG> gmGk;
    AscendC::GlobalTensor<ElementInitialState> gmInitialState;
    AscendC::GlobalTensor<ElementH> gmH;
    AscendC::GlobalTensor<ElementV> gmV;
    AscendC::GlobalTensor<ElementFinalState> gmFinalState;
    AscendC::GlobalTensor<ElementVWork> gmVWorkspace;
    AscendC::GlobalTensor<ElementV> gmVUpdateWorkspace;
    AscendC::GlobalTensor<ElementHWork> gmHWorkspace;
    AscendC::GlobalTensor<ElementK> gmKDecayWorkspace;

    AscendC::GlobalTensor<int64_t> gmSeqlen;
    AscendC::GlobalTensor<int64_t> gmNumSeq;
    AscendC::GlobalTensor<int64_t> gmNumChunks;

    AscendC::LocalTensor<ElementHWork> ubHUpdatePing;
    AscendC::LocalTensor<ElementHWork> ubHUpdatePong;
    AscendC::LocalTensor<ElementVWork> ubVWorkPing;
    AscendC::LocalTensor<ElementVWork> ubVWorkPong;

    AscendC::LocalTensor<ElementV> l1VUpdatePing;
    AscendC::LocalTensor<ElementV> l1VUpdatePong;

    CubeScheduler cubeBlockScheduler;
    VecScheduler vecBlockScheduler;

    Arch::Resource<ArchTag> resource;


    __aicore__ inline GDNFwdHKernel() {}

    __aicore__ inline void Init(GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g, GM_ADDR gk, GM_ADDR inital_state, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
        GM_ADDR h, GM_ADDR v_new, GM_ADDR final_state, GM_ADDR tiling, GM_ADDR user) {

        __gm__ ChunkGatedDeltaRuleFwdHTilingData *__restrict gdnFwdHTilingData = reinterpret_cast<__gm__ ChunkGatedDeltaRuleFwdHTilingData *__restrict>(tiling);

        batch = gdnFwdHTilingData->batch;
        seqlen = gdnFwdHTilingData->seqlen;
        kNumHead = gdnFwdHTilingData->kNumHead;
        vNumHead = gdnFwdHTilingData->vNumHead;
        kHeadDim = gdnFwdHTilingData->kHeadDim;
        vHeadDim = gdnFwdHTilingData->vHeadDim;
        chunkSize = gdnFwdHTilingData->chunkSize;
        useInitialState = gdnFwdHTilingData->useInitialState;
        storeFinalState = gdnFwdHTilingData->storeFinalState;
        isVariedLen = gdnFwdHTilingData->isVariedLen;
        shapeBatch = gdnFwdHTilingData->shapeBatch;
        tokenBatch = gdnFwdHTilingData->tokenBatch;
        vWorkspaceOffset = gdnFwdHTilingData->vWorkspaceOffset;
        vUpdateWorkspaceOffset = gdnFwdHTilingData->vUpdateWorkspaceOffset;
        hWorkspaceOffset = gdnFwdHTilingData->hWorkspaceOffset;
        numSeqWorkspaceOffset = gdnFwdHTilingData->numSeqWorkspaceOffset;
        numChunksWorkspaceOffset = gdnFwdHTilingData->numChunksWorkspaceOffset;
        kDecayWorkspaceOffset = gdnFwdHTilingData->kDecayWorkspaceOffset;
        uint64_t denseTaskCount = static_cast<uint64_t>(shapeBatch) * vNumHead;
        useDirectFp32Ub = std::is_same<ElementVWork, float>::value &&
                          !isVariedLen && chunkSize <= 64 &&
                          seqlen % chunkSize == 0 &&
                          kHeadDim == 128 && vHeadDim == 128 &&
                          denseTaskCount >= AscendC::GetBlockNum();

        gmK.SetGlobalBuffer((__gm__ ElementK *)k);
        gmW.SetGlobalBuffer((__gm__ ElementW *)w);
        gmU.SetGlobalBuffer((__gm__ ElementU *)u);
        gmG.SetGlobalBuffer((__gm__ ElementG *)(scalarGated ? g : gk));
        gmGk.SetGlobalBuffer((__gm__ ElementG *)(kGated ? gk : g));
        gmInitialState.SetGlobalBuffer((__gm__ ElementInitialState *)inital_state);
        gmH.SetGlobalBuffer((__gm__ ElementH *)h);
        gmV.SetGlobalBuffer((__gm__ ElementV *)v_new);
        gmFinalState.SetGlobalBuffer((__gm__ ElementFinalState *)final_state);
        gmVWorkspace.SetGlobalBuffer((__gm__ ElementVWork *)(user + vWorkspaceOffset));
        gmVUpdateWorkspace.SetGlobalBuffer((__gm__ ElementV *)(user + vUpdateWorkspaceOffset));
        gmHWorkspace.SetGlobalBuffer((__gm__ ElementHWork *)(user + hWorkspaceOffset));
        gmKDecayWorkspace.SetGlobalBuffer((__gm__ ElementK *)(user + kDecayWorkspaceOffset));

        gmSeqlen.SetGlobalBuffer((__gm__ int64_t *)cu_seqlens);
        gmNumSeq.SetGlobalBuffer((__gm__ int64_t *)(user + numSeqWorkspaceOffset));
        gmNumChunks.SetGlobalBuffer((__gm__ int64_t *)(user + numChunksWorkspaceOffset));

        ubHUpdatePing = resource.ubBuf.template GetBufferByByte<ElementHWork>(32 * 1024);
        ubHUpdatePong = resource.ubBuf.template GetBufferByByte<ElementHWork>(96 * 1024);
        ubVWorkPing = resource.ubBuf.template GetBufferByByte<ElementVWork>(32 * 1024);
        ubVWorkPong = resource.ubBuf.template GetBufferByByte<ElementVWork>(96 * 1024);

        l1VUpdatePing = resource.l1Buf.template GetBufferByByte<ElementV>(0);
        l1VUpdatePong = resource.l1Buf.template GetBufferByByte<ElementV>(chunkSize * vHeadDim * sizeof(ElementV));

        if ASCEND_IS_AIC {
            cubeBlockScheduler.Init(cu_seqlens, chunk_indices, tiling, user);
        }

        if ASCEND_IS_AIV {
            vecBlockScheduler.Init(cu_seqlens, chunk_indices, tiling, user);
        }
    }

    template <typename TilingData>
    __aicore__ inline void InitFromData(
        GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g, GM_ADDR gk, GM_ADDR inital_state,
        GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR h, GM_ADDR v_new,
        GM_ADDR final_state, const TilingData& tilingData, GM_ADDR user) {
        batch = tilingData.batch;
        seqlen = tilingData.seqlen;
        kNumHead = tilingData.kNumHead;
        vNumHead = tilingData.vNumHead;
        kHeadDim = tilingData.kHeadDim;
        vHeadDim = tilingData.vHeadDim;
        chunkSize = tilingData.chunkSize;
        useInitialState = tilingData.useInitialState;
        storeFinalState = tilingData.storeFinalState;
        isVariedLen = tilingData.isVariedLen;
        shapeBatch = tilingData.shapeBatch;
        tokenBatch = tilingData.tokenBatch;
        vWorkspaceOffset = tilingData.vWorkspaceOffset;
        vUpdateWorkspaceOffset = tilingData.vUpdateWorkspaceOffset;
        hWorkspaceOffset = tilingData.hWorkspaceOffset;
        numSeqWorkspaceOffset = tilingData.numSeqWorkspaceOffset;
        numChunksWorkspaceOffset = tilingData.numChunksWorkspaceOffset;
        kDecayWorkspaceOffset = tilingData.kDecayWorkspaceOffset;
        uint64_t denseTaskCount = static_cast<uint64_t>(shapeBatch) * vNumHead;
        useDirectFp32Ub = std::is_same<ElementVWork, float>::value &&
                          !isVariedLen && chunkSize <= 64 &&
                          seqlen % chunkSize == 0 &&
                          kHeadDim == 128 && vHeadDim == 128 &&
                          denseTaskCount >= AscendC::GetBlockNum();

        gmK.SetGlobalBuffer((__gm__ ElementK *)k);
        gmW.SetGlobalBuffer((__gm__ ElementW *)w);
        gmU.SetGlobalBuffer((__gm__ ElementU *)u);
        gmG.SetGlobalBuffer((__gm__ ElementG *)(scalarGated ? g : gk));
        gmInitialState.SetGlobalBuffer((__gm__ ElementInitialState *)inital_state);
        gmH.SetGlobalBuffer((__gm__ ElementH *)h);
        gmV.SetGlobalBuffer((__gm__ ElementV *)v_new);
        gmFinalState.SetGlobalBuffer((__gm__ ElementFinalState *)final_state);
        gmVWorkspace.SetGlobalBuffer((__gm__ ElementVWork *)(user + vWorkspaceOffset));
        gmVUpdateWorkspace.SetGlobalBuffer((__gm__ ElementV *)(user + vUpdateWorkspaceOffset));
        gmHWorkspace.SetGlobalBuffer((__gm__ ElementHWork *)(user + hWorkspaceOffset));
        gmGk.SetGlobalBuffer((__gm__ ElementG *)(kGated ? gk : g));
        gmKDecayWorkspace.SetGlobalBuffer((__gm__ ElementK *)(user + kDecayWorkspaceOffset));
        gmSeqlen.SetGlobalBuffer((__gm__ int64_t *)cu_seqlens);
        gmNumSeq.SetGlobalBuffer((__gm__ int64_t *)(user + numSeqWorkspaceOffset));
        gmNumChunks.SetGlobalBuffer((__gm__ int64_t *)(user + numChunksWorkspaceOffset));

        ubHUpdatePing = resource.ubBuf.template GetBufferByByte<ElementHWork>(32 * 1024);
        ubHUpdatePong = resource.ubBuf.template GetBufferByByte<ElementHWork>(96 * 1024);
        ubVWorkPing = resource.ubBuf.template GetBufferByByte<ElementVWork>(32 * 1024);
        ubVWorkPong = resource.ubBuf.template GetBufferByByte<ElementVWork>(96 * 1024);

        l1VUpdatePing = resource.l1Buf.template GetBufferByByte<ElementV>(0);
        l1VUpdatePong = resource.l1Buf.template GetBufferByByte<ElementV>(chunkSize * vHeadDim * sizeof(ElementV));

        if ASCEND_IS_AIC {
            cubeBlockScheduler.InitFromData(cu_seqlens, chunk_indices, tilingData, user);
        }
        if ASCEND_IS_AIV {
            vecBlockScheduler.InitFromData(cu_seqlens, chunk_indices, tilingData, user);
        }
    }

    // Tail helpers borrow the stream's V_MTE2 free token and restore it before returning.
    __aicore__ inline void ComputeTailVWorkspace(
        const GDNFwdHOffsets& offsets, uint32_t tailEventId)
    {
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();
        uint32_t rowsPerSubBlock = CeilDiv(offsets.blockTokens, subBlockNum);
        uint32_t rowBegin = subBlockIdx * rowsPerSubBlock;
        uint32_t rowEnd = Min(rowBegin + rowsPerSubBlock, offsets.blockTokens);
        if (rowBegin >= rowEnd) {
            return;
        }
        AscendC::ResetMask();
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(tailEventId);

        constexpr uint32_t TAIL_INPUT_OFFSET = 166 * 1024;
        constexpr uint32_t TAIL_FLOAT_OFFSET = 167 * 1024;
        constexpr uint32_t TAIL_ACCUM_OFFSET = 168 * 1024;
        constexpr uint32_t TAIL_WEIGHT_INPUT_OFFSET = 169 * 1024;
        constexpr uint32_t TAIL_WEIGHT_FLOAT_OFFSET = 170 * 1024;
        AscendC::LocalTensor<ElementH> inputUb =
            resource.ubBuf.template GetBufferByByte<ElementH>(TAIL_INPUT_OFFSET);
        AscendC::LocalTensor<float> floatUb =
            resource.ubBuf.template GetBufferByByte<float>(TAIL_FLOAT_OFFSET);
        AscendC::LocalTensor<float> accumUb =
            resource.ubBuf.template GetBufferByByte<float>(TAIL_ACCUM_OFFSET);
        AscendC::LocalTensor<ElementW> weightInputUb =
            resource.ubBuf.template GetBufferByByte<ElementW>(TAIL_WEIGHT_INPUT_OFFSET);
        AscendC::LocalTensor<float> weightFloatUb =
            resource.ubBuf.template GetBufferByByte<float>(TAIL_WEIGHT_FLOAT_OFFSET);

        for (uint32_t tokenRow = rowBegin; tokenRow < rowEnd; ++tokenRow) {
            AscendC::DataCopy(
                weightInputUb,
                gmW[offsets.wOffset + tokenRow * kHeadDim],
                kHeadDim);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(tailEventId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(tailEventId);
            AscendC::Cast(
                weightFloatUb, weightInputUb, AscendC::RoundMode::CAST_NONE,
                kHeadDim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_S>(tailEventId);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(tailEventId);

            AscendC::Duplicate(accumUb, 0.0f, offsets.vBlockDim);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t kIdx = 0; kIdx < kHeadDim; ++kIdx) {
                AscendC::DataCopy(
                    inputUb, gmH[offsets.hSrcOffset + kIdx * vHeadDim],
                    offsets.vBlockDim);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(tailEventId);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(tailEventId);
                AscendC::Cast(
                    floatUb, inputUb, AscendC::RoundMode::CAST_NONE,
                    offsets.vBlockDim);
                AscendC::PipeBarrier<PIPE_V>();
                float weight = weightFloatUb.GetValue(kIdx);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(tailEventId);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(tailEventId);
                AscendC::Muls(floatUb, floatUb, weight, offsets.vBlockDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accumUb, accumUb, floatUb, offsets.vBlockDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(tailEventId);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(tailEventId);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(tailEventId);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(tailEventId);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(tailEventId);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(tailEventId);
            AscendC::DataCopy(
                gmVWorkspace[offsets.vWorkOffset + tokenRow * offsets.vBlockDim],
                accumUb, offsets.vBlockDim);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(tailEventId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(tailEventId);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(tailEventId);
    }

    __aicore__ inline void ComputeTailHWorkspace(
        const GDNFwdHOffsets& offsets, uint32_t tailEventId)
    {
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();
        uint32_t rowsPerSubBlock = CeilDiv(kHeadDim, subBlockNum);
        uint32_t rowBegin = subBlockIdx * rowsPerSubBlock;
        uint32_t rowEnd = Min(rowBegin + rowsPerSubBlock, kHeadDim);
        AscendC::ResetMask();
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(tailEventId);

        constexpr uint32_t TAIL_INPUT_OFFSET = 166 * 1024;
        constexpr uint32_t TAIL_FLOAT_OFFSET = 167 * 1024;
        constexpr uint32_t TAIL_ACCUM_OFFSET = 168 * 1024;
        constexpr uint32_t TAIL_WEIGHT_INPUT_OFFSET = 169 * 1024;
        constexpr uint32_t TAIL_WEIGHT_FLOAT_OFFSET = 170 * 1024;
        AscendC::LocalTensor<ElementV> inputUb =
            resource.ubBuf.template GetBufferByByte<ElementV>(TAIL_INPUT_OFFSET);
        AscendC::LocalTensor<float> floatUb =
            resource.ubBuf.template GetBufferByByte<float>(TAIL_FLOAT_OFFSET);
        AscendC::LocalTensor<float> accumUb =
            resource.ubBuf.template GetBufferByByte<float>(TAIL_ACCUM_OFFSET);
        AscendC::LocalTensor<ElementK> weightInputUb =
            resource.ubBuf.template GetBufferByByte<ElementK>(TAIL_WEIGHT_INPUT_OFFSET);
        AscendC::LocalTensor<float> weightFloatUb =
            resource.ubBuf.template GetBufferByByte<float>(TAIL_WEIGHT_FLOAT_OFFSET);

        for (uint32_t kRow = rowBegin; kRow < rowEnd; ++kRow) {
            AscendC::Duplicate(accumUb, 0.0f, offsets.vBlockDim);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t tokenRow = 0; tokenRow < offsets.blockTokens; ++tokenRow) {
                AscendC::DataCopy(
                    weightInputUb,
                    gmKDecayWorkspace[offsets.kDecayWorkOffset + tokenRow * kHeadDim],
                    kHeadDim);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(tailEventId);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(tailEventId);
                AscendC::Cast(
                    weightFloatUb, weightInputUb, AscendC::RoundMode::CAST_NONE,
                    kHeadDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_S>(tailEventId);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(tailEventId);
                AscendC::DataCopy(
                    inputUb,
                    gmVUpdateWorkspace[offsets.vWorkOffset + tokenRow * offsets.vBlockDim],
                    offsets.vBlockDim);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(tailEventId);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(tailEventId);
                AscendC::Cast(
                    floatUb, inputUb, AscendC::RoundMode::CAST_NONE,
                    offsets.vBlockDim);
                AscendC::PipeBarrier<PIPE_V>();
                float weight = weightFloatUb.GetValue(kRow);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(tailEventId);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(tailEventId);
                AscendC::Muls(floatUb, floatUb, weight, offsets.vBlockDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accumUb, accumUb, floatUb, offsets.vBlockDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(tailEventId);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(tailEventId);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(tailEventId);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(tailEventId);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(tailEventId);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(tailEventId);
            AscendC::DataCopy(
                gmHWorkspace[offsets.hWorkOffset + kRow * offsets.vBlockDim],
                accumUb, offsets.vBlockDim);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(tailEventId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(tailEventId);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(tailEventId);
    }

    template <AscendC::HardEvent Event>
    __aicore__ inline void SyncStrip(AscendC::TPipe &pipe)
    {
        auto id = pipe.FetchEventID<Event>();
        AscendC::SetFlag<Event>(id);
        AscendC::WaitFlag<Event>(id);
    }

    template <typename T>
    __aicore__ inline void LoadFloat(AscendC::TPipe &pipe, AscendC::LocalTensor<float> dst,
                                     AscendC::GlobalTensor<T> src, uint32_t count)
    {
        // A short gate must not overwrite the split operand at 128 KiB
        // while MTE3 is still reading it. Larger weights only use the VF path.
        // The last gate row need not end at a 32-byte boundary.
        auto raw = resource.ubBuf.template GetBufferByByte<T>(count <= 128 ? 112 * 1024 : 128 * 1024);
        SyncStrip<AscendC::HardEvent::V_MTE2>(pipe);
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        if constexpr (std::is_same<T, float>::value) {
            AscendC::DataCopyPad(dst, src, params, pad);
            SyncStrip<AscendC::HardEvent::MTE2_V>(pipe);
        } else {
            AscendC::DataCopyPad(raw, src, params, pad);
            SyncStrip<AscendC::HardEvent::MTE2_V>(pipe);
            AscendC::Cast(dst, raw, AscendC::RoundMode::CAST_NONE, count);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    template <typename T>
    __aicore__ inline AscendC::DataCopyParams StripCopy(uint32_t rows, bool load)
    {
        uint16_t gap = static_cast<uint16_t>((vHeadDim - 64) * sizeof(T) / 32);
        return AscendC::DataCopyParams{static_cast<uint16_t>(rows), static_cast<uint16_t>(64 * sizeof(T) / 32),
                                       static_cast<uint16_t>(load ? gap : 0), static_cast<uint16_t>(load ? 0 : gap)};
    }

    __aicore__ inline void ExportStrip(AscendC::TPipe &pipe, AscendC::GlobalTensor<ElementV> dst,
                                       AscendC::LocalTensor<float> src, uint32_t rows)
    {
        auto rounded = resource.ubBuf.template GetBufferByByte<ElementV>(160 * 1024);
        AscendC::Cast(rounded, src, AscendC::RoundMode::CAST_RINT, rows * 64);
        SyncStrip<AscendC::HardEvent::V_MTE3>(pipe);
        AscendC::DataCopy(dst, rounded, StripCopy<ElementV>(rows, false));
        SyncStrip<AscendC::HardEvent::MTE3_V>(pipe);
    }

    // A pair of AIVs owns the two 64-column strips of one Cube tile.
    // L1 holds disjoint high and residual operands, followed by W or K.
    // UB (KiB): state 0, value 32, Cube result 64, U 96, gate staging 112,
    // adjacent NZ high/low 128..160, rounded export 160, scalar/key gates 176/177.
    // The VF fallback reuses 64..128 for weights without an in-flight Cube.
    static constexpr uint32_t PAGE = 32 * 1024;
    static constexpr AscendC::FixpipeConfig STATE_FIX_UB = {AscendC::CO2Layout::ROW_MAJOR, true};
    using DT = INPUT_TYPE;

    template <bool SaveState, bool Update = false>
    __aicore__ inline void SendOperand(AscendC::TPipe &pipe, AscendC::LocalTensor<float> x,
                                       uint32_t rows, uint32_t aligned, AscendC::GlobalTensor<DT> output,
                                       uint32_t previousRows = 0)
    {
        auto hi = resource.ubBuf.template GetBufferByByte<DT>(4 * PAGE);
        auto lo = hi[aligned * 64];
        auto rounded = resource.ubBuf.template GetBufferByByte<DT>(5 * PAGE);
        auto l1 = resource.l1Buf.template GetBufferByByte<DT>(0);
        if (aligned > rows) {
            // Produce exact zero operands for padded rows.
            auto tail = resource.ubBuf.template GetBufferByByte<float>(2 * PAGE);
            AscendC::Duplicate(x[rows * 64], 0.0f, (aligned - rows) * 64);
            AscendC::Duplicate(tail[rows * 64], 0.0f, (aligned - rows) * 64);
            AscendC::PipeBarrier<PIPE_V>();
        }
        auto product = resource.ubBuf.template GetBufferByByte<float>(2 * PAGE);
        auto gate = resource.ubBuf.template GetBufferByByte<float>(176 * 1024);
        auto keyGate = resource.ubBuf.template GetBufferByByte<float>(177 * 1024);
        StateStrip::Pack<DT, SaveState, scalarGated, kGated, Update>(
            (__ubuf__ float *)x.GetPhyAddr(), (__ubuf__ DT *)hi.GetPhyAddr(),
            (__ubuf__ DT *)rounded.GetPhyAddr(),
            (__ubuf__ float *)product.GetPhyAddr(), (__ubuf__ float *)gate.GetPhyAddr(),
            (__ubuf__ float *)keyGate.GetPhyAddr(), aligned, Update ? previousRows : rows);
        SyncStrip<AscendC::HardEvent::V_MTE3>(pipe);
        const uint32_t off = AscendC::GetSubBlockIdx() * aligned * 64;
        AscendC::DataCopy(l1[off], hi, aligned * 64);
        AscendC::DataCopy(l1[128 * 128 + off], lo, aligned * 64);
        Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecBlockScheduler.vec1Done[0]);
        // Both exports use the original rounded values, never the residual.
        AscendC::DataCopy(output, rounded, StripCopy<DT>(rows, false));
    }

    template <typename GmLayout>
    __aicore__ inline void StateProduct(AscendC::TPipe &pipe, AscendC::GlobalTensor<DT> gm,
                                        uint32_t m, uint32_t k, uint32_t validM, uint32_t validK)
    {
        using TileCopy = Catlass::Gemm::Tile::PackedTileCopyTla<
            ArchTag, DT, GmLayout, DT, layout::RowMajor, float, layout::RowMajor>;
        constexpr uint32_t n = 128;
        auto l1A = resource.l1Buf.template GetBufferByByte<DT>(2 * PAGE);
        auto l1B = resource.l1Buf.template GetBufferByByte<DT>(0);
        if (validM != m || validK != k) {
            AscendC::InitConstValue(l1A, AscendC::InitConstValueParams<DT>(
                1, static_cast<uint16_t>(m * k * sizeof(DT) / 32), 0, static_cast<DT>(0)));
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        auto tensorGm = tla::MakeTensor(
            gm, tla::MakeLayout<DT, GmLayout>(m, k), Arch::PositionGM{});
        auto block = tla::GetTile(tensorGm, tla::MakeCoord(0, 0), tla::MakeShape(validM, validK));
        auto tensorL1A = tla::MakeTensor(
            l1A, tla::MakeLayout<DT, typename TileCopy::LayoutTagL1A>(m, k), Arch::PositionL1{});
        typename TileCopy::template CopyGmToL1A<decltype(block)>{}(tensorL1A, block);
        auto l0A = resource.l0ABuf.template GetBufferByByte<DT>(0);
        auto l0C = resource.l0CBuf.template GetBufferByByte<float>(0);
        auto tensorL0A = tla::MakeTensor(
            l0A, tla::MakeLayout<DT, typename TileCopy::LayoutTagL0A>(m, k), Arch::PositionL0A{});
        auto tensorL0C = tla::MakeTensor(l0C, tla::MakeLayoutL0C(m, n), Arch::PositionL0C{});
        auto tileA = tla::GetTile(tensorL1A, tla::MakeCoord(0, 0), tla::MakeShape(m, k));
        auto tileC = tla::GetTile(tensorL0C, tla::MakeCoord(0, 0), tla::MakeShape(m, n));
        SyncStrip<AscendC::HardEvent::MTE2_MTE1>(pipe);
        typename TileCopy::CopyL1ToL0A{}(tensorL0A, tileA);
        SyncStrip<AscendC::HardEvent::MTE1_MTE2>(pipe);
        Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec1Done[0]);
        // One FP32 accumulator and one Fixpipe copy for both terms.
        for (uint32_t part = 0; part < 2; ++part) {
            auto tensorL1B = tla::MakeTensor(l1B[part * 128 * 128],
                tla::MakeLayout<DT, typename TileCopy::LayoutTagL1B>(k, n), Arch::PositionL1{});
            auto l0B = resource.l0BBuf.template GetBufferByByte<DT>(part * PAGE);
            auto tensorL0B = tla::MakeTensor(l0B,
                tla::MakeLayout<DT, typename TileCopy::LayoutTagL0B>(k, n), Arch::PositionL0B{});
            auto tileB = tla::GetTile(tensorL1B, tla::MakeCoord(0, 0), tla::MakeShape(k, n));
            typename TileCopy::CopyL1ToL0B{}(tensorL0B, tileB);
            SyncStrip<AscendC::HardEvent::MTE1_M>(pipe);
            Catlass::Gemm::Tile::TileMmadTla<ArchTag, DT, typename TileCopy::LayoutTagL1A>{}(
                tileC, tensorL0A, tensorL0B, part == 0, 0);
        }
        SyncStrip<AscendC::HardEvent::M_MTE1>(pipe);
        SyncStrip<AscendC::HardEvent::M_FIX>(pipe);
        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> params;
        params.mSize = m;
        params.nSize = n;
        params.srcStride = m;
        params.dstStride = 64;
        params.dualDstCtl = 2;
        params.unitFlag = 0;
        params.quantPre = QuantMode_t::NoQuant;
        auto dst = resource.ubBuf.template GetBufferByByte<float>(2 * PAGE);
        AscendC::Fixpipe<float, float, STATE_FIX_UB>(dst, l0C, params);
        Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(cubeBlockScheduler.cube1Done[0]);
        SyncStrip<AscendC::HardEvent::FIX_M>(pipe);
    }

    __aicore__ inline void ProcessStateCube()
    {
        AscendC::TPipe pipe;
        AscendC::SetMMLayoutTransform(true);
        AscendC::SetHF32Mode(false);
        const uint32_t tiles = vHeadDim / 128;
        const uint32_t sequences = isVariedLen ? cubeBlockScheduler.tokenBatch : shapeBatch;
        const uint32_t tokens = cubeBlockScheduler.totalTokens;
        for (uint32_t task = AscendC::GetBlockIdx(); task < sequences * vNumHead * tiles;
             task += AscendC::GetBlockNum()) {
            // Match the two AIV task indices 2*task and 2*task+1, including
            // empty sequences. Packed sequences share the same GM batch.
            const uint32_t seq = task / tiles / vNumHead;
            const uint64_t head = isVariedLen ? task / tiles % vNumHead : task / tiles;
            const uint64_t keyHead = head / (vNumHead / kNumHead);
            const uint32_t start = isVariedLen ? gmSeqlen.GetValue(seq) : 0;
            const uint32_t end = isVariedLen ? gmSeqlen.GetValue(seq + 1) : tokens;
            for (uint32_t pos = start; pos < end; pos += chunkSize) {
                const uint32_t rows = Min(chunkSize, end - pos);
                if (rows >= 16) {
                    const uint32_t padded = (rows + 15) / 16 * 16;
                    StateProduct<layout::RowMajor>(pipe, gmW[(head * tokens + pos) * 128],
                                                   padded, 128, rows, 128);
                    StateProduct<layout::ColumnMajor>(pipe, gmK[(keyHead * tokens + pos) * 128],
                                                      128, padded, 128, rows);
                }
            }
        }
        AscendC::SetMMLayoutTransform(false);
    }

    __aicore__ inline void ProcessFp32()
    {
        const bool paired = kHeadDim == 128 && vHeadDim % 128 == 0;
        if ASCEND_IS_AIC {
            if (paired) {
                ProcessStateCube();
            }
        }
        if ASCEND_IS_AIV {
            AscendC::TPipe pipe;
            // K and chunk size are at most 128. Each AIV owns a disjoint
            // 64-column strip for the complete sequence, including empty ones.
            auto state = resource.ubBuf.template GetBufferByByte<float>(0);
            auto value = resource.ubBuf.template GetBufferByByte<float>(32 * 1024);
            auto weights = resource.ubBuf.template GetBufferByByte<float>(64 * 1024);
            auto raw = resource.ubBuf.template GetBufferByByte<ElementU>(96 * 1024);
            auto gate = resource.ubBuf.template GetBufferByByte<float>(176 * 1024);
            auto keyGate = resource.ubBuf.template GetBufferByByte<float>(177 * 1024);
            auto hPtr = (__ubuf__ float *)reinterpret_cast<uint64_t>(state.GetPhyAddr());
            auto vPtr = (__ubuf__ float *)reinterpret_cast<uint64_t>(value.GetPhyAddr());
            auto wPtr = (__ubuf__ float *)reinterpret_cast<uint64_t>(weights.GetPhyAddr());
            auto gPtr = (__ubuf__ float *)reinterpret_cast<uint64_t>(gate.GetPhyAddr());
            auto gkPtr = (__ubuf__ float *)reinterpret_cast<uint64_t>(keyGate.GetPhyAddr());
            const uint32_t strips = vHeadDim / 64;
            const uint32_t tasks = (isVariedLen ? vecBlockScheduler.tokenBatch : shapeBatch) * vNumHead * strips;
            const uint32_t tokens = vecBlockScheduler.totalTokens;
            for (uint32_t task = AscendC::GetBlockIdx(); task < tasks;
                 task += AscendC::GetBlockNum() * AscendC::GetSubBlockNum()) {
                const uint32_t col = task % strips * 64;
                const uint32_t head = task / strips % vNumHead;
                const uint32_t seq = task / strips / vNumHead;
                const uint32_t start = isVariedLen ? gmSeqlen.GetValue(seq) : 0;
                const uint32_t end = isVariedLen ? gmSeqlen.GetValue(seq + 1) : tokens;
                const uint32_t batchIdx = isVariedLen ? 0 : seq;
                const uint32_t chunkBase = isVariedLen ? vecBlockScheduler.GetVarlenChunkOffset(seq) :
                    seq * ((tokens + chunkSize - 1) / chunkSize);
                const uint64_t stateOffset = static_cast<uint64_t>(task / strips) * kHeadDim * vHeadDim + col;
                if (useInitialState) {
                    AscendC::DataCopy(state, gmInitialState[stateOffset], StripCopy<float>(kHeadDim, true));
                    SyncStrip<AscendC::HardEvent::MTE2_V>(pipe);
                } else {
                    AscendC::Duplicate(state, 0.0f, kHeadDim * 64);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                for (uint32_t pos = start, chunk = chunkBase; pos < end; pos += chunkSize, ++chunk) {
                    const uint32_t rows = Min(chunkSize, end - pos);
                    const uint64_t idx = (static_cast<uint64_t>(batchIdx) * vNumHead + head) * tokens + pos;
                    const uint64_t keyIdx = (static_cast<uint64_t>(batchIdx) * kNumHead +
                                             head / (vNumHead / kNumHead)) * tokens + pos;
                    const uint64_t hIdx = (static_cast<uint64_t>(chunk) * vNumHead + head) * kHeadDim * vHeadDim;
                    const bool useCube = paired && rows >= 16;
                    // U uses an independent staging buffer. Overlap its load with the NZ pack.
                    SyncStrip<AscendC::HardEvent::V_MTE2>(pipe);
                    AscendC::DataCopy(raw, gmU[idx * vHeadDim + col], StripCopy<ElementU>(rows, true));
                    if (useCube) {
                        // Only a complete previous chunk defers its carry to this pack.
                        if (pos == start) {
                            SendOperand<true>(pipe, state, kHeadDim, kHeadDim, gmH[hIdx + col]);
                        } else {
                            SendOperand<true, true>(pipe, state, kHeadDim, kHeadDim, gmH[hIdx + col], chunkSize);
                        }
                    } else {
                        ExportStrip(pipe, gmH[hIdx + col], state, kHeadDim);
                    }
                    SyncStrip<AscendC::HardEvent::MTE2_V>(pipe);
                    AscendC::Cast(value, raw, AscendC::RoundMode::CAST_NONE, rows * 64);
                    if constexpr (scalarGated) {
                        if (useCube && rows % 16 != 0) {
                            // Clear from the aligned base before loading a short gate.
                            AscendC::Duplicate(gate, 0.0f, 128);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        LoadFloat(pipe, gate, gmG[idx], rows);
                    } else {
                        AscendC::Duplicate(gate, 0.0f, rows);
                    }
                    if constexpr (kGated) {
                        LoadFloat(pipe, keyGate, gmGk[(idx + rows - 1) * kHeadDim], kHeadDim);
                    } else {
                        AscendC::Duplicate(keyGate, 0.0f, kHeadDim);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    // Public gk is always log2, independent of the scalar gate.
                    constexpr float LN2 = 0.6931471805599453f;
                    if constexpr (useExp2) {
                        AscendC::Muls(gate, gate, LN2, rows);
                    }
                    AscendC::Muls(keyGate, keyGate, LN2, kHeadDim);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (useCube) {
                        Arch::CrossCoreWaitFlag(vecBlockScheduler.cube1Done[0]);
                        SyncStrip<AscendC::HardEvent::MTE3_V>(pipe);
                        SendOperand<false>(pipe, value, rows, (rows + 15) / 16 * 16, gmV[idx * vHeadDim + col]);
                        Arch::CrossCoreWaitFlag(vecBlockScheduler.cube1Done[0]);
                        if (end - pos - rows < 16) {
                            FwdHCarry(hPtr, wPtr, gPtr, gkPtr, rows, kHeadDim);
                        }
                        SyncStrip<AscendC::HardEvent::MTE3_V>(pipe);
                    } else {
                        LoadFloat(pipe, weights, gmW[idx * kHeadDim], rows * kHeadDim);
                        FwdHResidual(vPtr, wPtr, hPtr, rows, kHeadDim);
                        AscendC::PipeBarrier<PIPE_V>();
                        ExportStrip(pipe, gmV[idx * vHeadDim + col], value, rows);
                        if constexpr (scalarGated) {
                            FwdHScale(vPtr, gPtr, rows);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        LoadFloat(pipe, weights, gmK[keyIdx * kHeadDim], rows * kHeadDim);
                        FwdHAccumulate(hPtr, wPtr, vPtr, gPtr, gkPtr, rows, kHeadDim);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }
                SyncStrip<AscendC::HardEvent::V_MTE3>(pipe);
                AscendC::DataCopy(gmFinalState[stateOffset], state, StripCopy<float>(kHeadDim, false));
                SyncStrip<AscendC::HardEvent::MTE3_MTE2>(pipe);
                SyncStrip<AscendC::HardEvent::MTE3_V>(pipe);
            }
        }
    }

    __aicore__ inline void Process() {
        // FwdH can run after another stage in a megakernel. Start its AIC/AIV
        // handshake only after every core has retired the preceding stage.
        AscendC::SyncAll<false>();

        if ASCEND_IS_AIC {
            uint32_t coreIdx = AscendC::GetBlockIdx();
            uint32_t coreNum = vecBlockScheduler.cubeCoreNum;

            BlockMmadWH blockMmadWH(resource, chunkSize * cubeBlockScheduler.vBlockSize * sizeof(ElementV) * PING_PONG_STAGES);
            BlockMmadKV blockMmadKV(resource, chunkSize * cubeBlockScheduler.vBlockSize * sizeof(ElementV) * PING_PONG_STAGES);
            BlockMmadWHTail blockMmadWHTail(resource, chunkSize * cubeBlockScheduler.vBlockSize * sizeof(ElementV) * PING_PONG_STAGES);
            BlockMmadKVTail blockMmadKVTail(resource, chunkSize * cubeBlockScheduler.vBlockSize * sizeof(ElementV) * PING_PONG_STAGES);
            bool useBoundedMmad = isVariedLen || (seqlen % chunkSize != 0);

            auto wLayout = tla::MakeLayout<ElementW, LayoutW>(shapeBatch * kNumHead * cubeBlockScheduler.totalTokens, kHeadDim);
            auto hLayout = tla::MakeLayout<ElementH, LayoutH>(shapeBatch * vNumHead * cubeBlockScheduler.totalChunks * kHeadDim, vHeadDim);

            auto kLayout = tla::MakeLayout<ElementK, LayoutK>(kHeadDim, shapeBatch * kNumHead * cubeBlockScheduler.totalTokens);
            auto hworkLayout = tla::MakeLayout<ElementHWork, LayoutH>(kHeadDim, cubeBlockScheduler.vBlockSize);

            AscendC::SyncAll<false>();
            uint32_t currStage = 0; // 0: C1, 1: C2
            while (cubeBlockScheduler.isRunning) {
                if (currStage == 0) {
                    /* C1: v_work = w @ h[i] */
                    cubeBlockScheduler.InitTasks();
                    if (useDirectFp32Ub) {
                        BlockMmadWHDirectUb blockMmadWHDirectUb(
                            resource, chunkSize * cubeBlockScheduler.vBlockSize * sizeof(ElementV) * PING_PONG_STAGES);
                        for (uint32_t i = 0; i < PING_PONG_STAGES; ++i) {
                            uint32_t streamId = cubeBlockScheduler.GetStreamId(i);
                            const auto& stream = cubeBlockScheduler.GetStream(i);
                            if (cubeBlockScheduler.StreamIsDone(stream)) {
                                continue;
                            }

                            const GDNFwdHOffsets& cube1Offsets = cubeBlockScheduler.GetCurTaskOffsets(stream);
                            Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec2Done[streamId]);
                            if (cube1Offsets.blockTokens < 16) {
                                Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(
                                    cubeBlockScheduler.cube1Done[streamId]);
                                continue;
                            }
                            int64_t cube1OffsetW = cube1Offsets.wOffset;
                            int64_t cube1OffsetH = cube1Offsets.hSrcOffset;
                            auto tensorW = tla::MakeTensor(gmW[cube1OffsetW], wLayout, Catlass::Arch::PositionGM{});
                            auto tensorH = tla::MakeTensor(gmH[cube1OffsetH], hLayout, Catlass::Arch::PositionGM{});
                            GemmCoord cube1Shape {cube1Offsets.blockTokens, cube1Offsets.vBlockDim, kHeadDim};
                            auto tensorBlockW = GetTile(tensorW, tla::MakeCoord(0, 0), tla::MakeShape(cube1Shape.m(), cube1Shape.k()));
                            auto tensorBlockH = GetTile(tensorH, tla::MakeCoord(0, 0), tla::MakeShape(cube1Shape.k(), cube1Shape.n()));

                            auto ubLayout = tla::MakeLayout<ElementVWork, LayoutV>(cube1Shape.m(), cube1Shape.n());
                            auto tensorUbPing = tla::MakeTensor(ubVWorkPing, ubLayout, Catlass::Arch::PositionUB{});
                            auto tensorUbPong = tla::MakeTensor(ubVWorkPong, ubLayout, Catlass::Arch::PositionUB{});
                            using UbTensor = decltype(tensorUbPing);
                            UbTensor tensorUbList[BlockMmadWHDirectUb::MAX_CUBE_VEC_SYNC_NUM];
                            for (uint32_t ubIdx = 0; ubIdx < BlockMmadWHDirectUb::MAX_CUBE_VEC_SYNC_NUM; ++ubIdx) {
                                tensorUbList[ubIdx] = (ubIdx & 1U) ? tensorUbPong : tensorUbPing;
                            }
                            uint32_t ubListId = streamId;
                            uint32_t rowsPerSubBlock = CeilDiv(cube1Shape.m(), DIRECT_VEC_NUM);
                            blockMmadWHDirectUb(
                                tensorBlockW, tensorBlockH, tensorUbList, cube1Shape, rowsPerSubBlock, 0,
                                DIRECT_UB_FREE_FLAG_BEGIN, DIRECT_UB_READY_FLAG_BEGIN, ubListId,
                                DIRECT_VEC_NUM, DIRECT_UB_STAGES);
                        }
                    } else if (useBoundedMmad) {
                        for (uint32_t i = 0; i < PING_PONG_STAGES; ++i) {
                            uint32_t streamId = cubeBlockScheduler.GetStreamId(i);
                            const auto& stream = cubeBlockScheduler.GetStream(i);
                            if (cubeBlockScheduler.StreamIsDone(stream)) {
                                continue;
                            }

                            const GDNFwdHOffsets& cube1Offsets = cubeBlockScheduler.GetCurTaskOffsets(stream);
                            Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec2Done[streamId]);
                            if (cube1Offsets.blockTokens < 16) {
                                // Vector side owns short chunks; only signal.
                                Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(
                                    cubeBlockScheduler.cube1Done[streamId]);
                                continue;
                            }
                            auto vLayout = tla::MakeLayout<ElementVWork, LayoutV>(
                                cube1Offsets.blockTokens, cube1Offsets.vBlockDim);
                            auto tensorW = tla::MakeTensor(
                                gmW[cube1Offsets.wOffset], wLayout, Catlass::Arch::PositionGM{});
                            auto tensorH = tla::MakeTensor(
                                gmH[cube1Offsets.hSrcOffset], hLayout, Catlass::Arch::PositionGM{});
                            auto tensorV = tla::MakeTensor(
                                gmVWorkspace[cube1Offsets.vWorkOffset], vLayout,
                                Catlass::Arch::PositionGM{});
                            GemmCoord cube1Shape{
                                cube1Offsets.blockTokens, cube1Offsets.vBlockDim, kHeadDim};
                            auto tensorBlockW = GetTile(
                                tensorW, tla::MakeCoord(0, 0),
                                tla::MakeShape(cube1Shape.m(), cube1Shape.k()));
                            auto tensorBlockH = GetTile(
                                tensorH, tla::MakeCoord(0, 0),
                                tla::MakeShape(cube1Shape.k(), cube1Shape.n()));
                            auto tensorBlockV = GetTile(
                                tensorV, tla::MakeCoord(0, 0),
                                tla::MakeShape(cube1Shape.m(), cube1Shape.n()));

                            if (cube1Offsets.blockTokens < chunkSize) {
                                blockMmadWHTail.preSetFlags();
                                blockMmadWHTail(
                                    tensorBlockW, tensorBlockH, tensorBlockV,
                                    cube1Shape, EmptyClass{}, true);
                                blockMmadWHTail.finalWaitFlags();
                            } else {
                                blockMmadWH.preSetFlags();
                                blockMmadWH(
                                    tensorBlockW, tensorBlockH, tensorBlockV, cube1Shape);
                                blockMmadWH.finalWaitFlags();
                            }
                            AscendC::PipeBarrier<PIPE_ALL>();
                            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(
                                cubeBlockScheduler.cube1Done[streamId]);
                        }
                    } else {
                        blockMmadWH.preSetFlags();
                        for (uint32_t i = 0; i < PING_PONG_STAGES; ++i) {
                            uint32_t streamId = cubeBlockScheduler.GetStreamId(i);
                            const auto& stream = cubeBlockScheduler.GetStream(i);
                            if (cubeBlockScheduler.StreamIsDone(stream)) {
                                continue;
                            }

                            const GDNFwdHOffsets& cube1Offsets = cubeBlockScheduler.GetCurTaskOffsets(stream);
                            Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec2Done[streamId]);
                            if (cube1Offsets.blockTokens < 16) {
                                Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(
                                    cubeBlockScheduler.cube1Done[streamId]);
                                continue;
                            }
                            auto vLayout = tla::MakeLayout<ElementVWork, LayoutV>(cube1Offsets.blockTokens, cube1Offsets.vBlockDim);
                            int64_t cube1OffsetW = cube1Offsets.wOffset;
                            int64_t cube1OffsetH = cube1Offsets.hSrcOffset;
                            int64_t cube1OffsetVwork = cube1Offsets.vWorkOffset;
                            auto tensorW = tla::MakeTensor(gmW[cube1OffsetW], wLayout, Catlass::Arch::PositionGM{});
                            auto tensorH = tla::MakeTensor(gmH[cube1OffsetH], hLayout, Catlass::Arch::PositionGM{});
                            auto tensorV = tla::MakeTensor(gmVWorkspace[cube1OffsetVwork], vLayout, Catlass::Arch::PositionGM{});
                            GemmCoord cube1Shape {cube1Offsets.blockTokens, cube1Offsets.vBlockDim, kHeadDim};
                            auto tensorBlockW = GetTile(tensorW, tla::MakeCoord(0, 0), tla::MakeShape(cube1Shape.m(), cube1Shape.k()));
                            auto tensorBlockH = GetTile(tensorH, tla::MakeCoord(0, 0), tla::MakeShape(cube1Shape.k(), cube1Shape.n()));
                            auto tensorBlockV = GetTile(tensorV, tla::MakeCoord(0, 0), tla::MakeShape(cube1Shape.m(), cube1Shape.n()));

                            blockMmadWH(tensorBlockW, tensorBlockH, tensorBlockV, cube1Shape);
                            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(cubeBlockScheduler.cube1Done[streamId]);
                        }
                        blockMmadWH.finalWaitFlags();
                    }
                } else {
                    /* C2: h[i+1] = k.T @ v_work */
                    if (useDirectFp32Ub) {
                        BlockMmadKVDirectUb blockMmadKVDirectUb(
                            resource, chunkSize * cubeBlockScheduler.vBlockSize * sizeof(ElementV) * PING_PONG_STAGES);
                        for (uint32_t i = 0; i < PING_PONG_STAGES; ++i) {
                            uint32_t streamId = cubeBlockScheduler.GetStreamId(i);
                            const auto& stream = cubeBlockScheduler.GetStream(i);
                            if (cubeBlockScheduler.StreamIsDone(stream)) {
                                continue;
                            }
                            const GDNFwdHOffsets& cube2Offsets = cubeBlockScheduler.GetCurTaskOffsets(stream);
                            Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec1Done[streamId]);

                            if (cubeBlockScheduler.NeedProcessStage2(stream)) {
                                if (cube2Offsets.blockTokens < 16) {
                                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(
                                        cubeBlockScheduler.cube2Done[streamId]);
                                    continue;
                                }
                                int64_t cube2OffsetK = kGated ? cube2Offsets.kDecayWorkOffset : cube2Offsets.wkOffset;
                                int64_t cube2OffsetVwork = cube2Offsets.vWorkOffset;
                                auto tensorK = kGated
                                    ? tla::MakeTensor(gmKDecayWorkspace[cube2OffsetK], kLayout, Catlass::Arch::PositionGM{})
                                    : tla::MakeTensor(gmK[cube2OffsetK], kLayout, Catlass::Arch::PositionGM{});
                                auto vUpdateLayout = tla::MakeLayout<ElementVUpdate, LayoutVUpdate>(cube2Offsets.blockTokens, cube2Offsets.vBlockDim);
                                auto tensorVwork = tla::MakeTensor(gmVUpdateWorkspace[cube2OffsetVwork], vUpdateLayout, Catlass::Arch::PositionGM{});
                                GemmCoord cube2Shape{kHeadDim, cube2Offsets.vBlockDim, cube2Offsets.blockTokens};
                                auto tensorBlockK = GetTile(tensorK, tla::MakeCoord(0, 0), tla::MakeShape(cube2Shape.m(), cube2Shape.k()));
                                auto tensorBlockVwork = GetTile(tensorVwork, tla::MakeCoord(0, 0), tla::MakeShape(cube2Shape.k(), cube2Shape.n()));

                                auto ubLayout = tla::MakeLayout<ElementHWork, LayoutH>(cube2Shape.m(), cube2Shape.n());
                                auto tensorUbPing = tla::MakeTensor(ubHUpdatePing, ubLayout, Catlass::Arch::PositionUB{});
                                auto tensorUbPong = tla::MakeTensor(ubHUpdatePong, ubLayout, Catlass::Arch::PositionUB{});
                                using UbTensor = decltype(tensorUbPing);
                                UbTensor tensorUbList[BlockMmadKVDirectUb::MAX_CUBE_VEC_SYNC_NUM];
                                for (uint32_t ubIdx = 0; ubIdx < BlockMmadKVDirectUb::MAX_CUBE_VEC_SYNC_NUM; ++ubIdx) {
                                    tensorUbList[ubIdx] = (ubIdx & 1U) ? tensorUbPong : tensorUbPing;
                                }
                                uint32_t ubListId = streamId;
                                uint32_t rowsPerSubBlock = CeilDiv(cube2Shape.m(), DIRECT_VEC_NUM);
                                blockMmadKVDirectUb(
                                    tensorBlockK, tensorBlockVwork, tensorUbList, cube2Shape, rowsPerSubBlock, 0,
                                    DIRECT_UB_FREE_FLAG_BEGIN, DIRECT_UB_READY_FLAG_BEGIN, ubListId,
                                    DIRECT_VEC_NUM, DIRECT_UB_STAGES);
                            }
                        }
                    } else if (useBoundedMmad) {
                        for (uint32_t i = 0; i < PING_PONG_STAGES; ++i) {
                            uint32_t streamId = cubeBlockScheduler.GetStreamId(i);
                            const auto& stream = cubeBlockScheduler.GetStream(i);
                            if (cubeBlockScheduler.StreamIsDone(stream)) {
                                continue;
                            }
                            const GDNFwdHOffsets& cube2Offsets =
                                cubeBlockScheduler.GetCurTaskOffsets(stream);
                            Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec1Done[streamId]);

                            if (cubeBlockScheduler.NeedProcessStage2(stream)) {
                                int64_t cube2OffsetK = kGated
                                    ? cube2Offsets.kDecayWorkOffset
                                    : cube2Offsets.wkOffset;
                                auto tensorK = kGated
                                    ? tla::MakeTensor(
                                          gmKDecayWorkspace[cube2OffsetK], kLayout,
                                          Catlass::Arch::PositionGM{})
                                    : tla::MakeTensor(
                                          gmK[cube2OffsetK], kLayout,
                                          Catlass::Arch::PositionGM{});
                                auto vUpdateLayout = tla::MakeLayout<ElementVUpdate, LayoutVUpdate>(
                                    cube2Offsets.blockTokens, cube2Offsets.vBlockDim);
                                auto tensorVwork = tla::MakeTensor(
                                    gmVUpdateWorkspace[cube2Offsets.vWorkOffset], vUpdateLayout,
                                    Catlass::Arch::PositionGM{});
                                auto tensorHwork = tla::MakeTensor(
                                    gmHWorkspace[cube2Offsets.hWorkOffset], hworkLayout,
                                    Catlass::Arch::PositionGM{});
                                GemmCoord cube2Shape{
                                    kHeadDim, cube2Offsets.vBlockDim, cube2Offsets.blockTokens};
                                auto tensorBlockK = GetTile(
                                    tensorK, tla::MakeCoord(0, 0),
                                    tla::MakeShape(cube2Shape.m(), cube2Shape.k()));
                                auto tensorBlockVwork = GetTile(
                                    tensorVwork, tla::MakeCoord(0, 0),
                                    tla::MakeShape(cube2Shape.k(), cube2Shape.n()));
                                auto tensorBlockHwork = GetTile(
                                    tensorHwork, tla::MakeCoord(0, 0),
                                    tla::MakeShape(cube2Shape.m(), cube2Shape.n()));

                                if (cube2Offsets.blockTokens < chunkSize) {
                                    blockMmadKVTail.preSetFlags();
                                    blockMmadKVTail(
                                        tensorBlockK, tensorBlockVwork, tensorBlockHwork,
                                        cube2Shape, EmptyClass{}, true);
                                    blockMmadKVTail.finalWaitFlags();
                                } else {
                                    blockMmadKV.preSetFlags();
                                    blockMmadKV(
                                        tensorBlockK, tensorBlockVwork, tensorBlockHwork,
                                        cube2Shape);
                                    blockMmadKV.finalWaitFlags();
                                }
                                AscendC::PipeBarrier<PIPE_ALL>();
                            }
                            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(
                                cubeBlockScheduler.cube2Done[streamId]);
                        }
                    } else {
                        blockMmadKV.preSetFlags();
                        for (uint32_t i = 0; i < PING_PONG_STAGES; ++i) {
                            uint32_t streamId = cubeBlockScheduler.GetStreamId(i);
                            const auto& stream = cubeBlockScheduler.GetStream(i);
                            if (cubeBlockScheduler.StreamIsDone(stream)) {
                                continue;
                            }
                            const GDNFwdHOffsets& cube2Offsets = cubeBlockScheduler.GetCurTaskOffsets(stream);
                            Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec1Done[streamId]);

                            if (cubeBlockScheduler.NeedProcessStage2(stream)) {
                                if (cube2Offsets.blockTokens < 16) {
                                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(
                                        cubeBlockScheduler.cube2Done[streamId]);
                                    continue;
                                }
                                // step 3: h[i+1] = k.T @ v_work
                                int64_t cube2OffsetK = kGated ? cube2Offsets.kDecayWorkOffset : cube2Offsets.wkOffset;
                                int64_t cube2OffsetVwork = cube2Offsets.vWorkOffset;
                                auto tensorK = kGated
                                    ? tla::MakeTensor(gmKDecayWorkspace[cube2OffsetK], kLayout, Catlass::Arch::PositionGM{})
                                    : tla::MakeTensor(gmK[cube2OffsetK], kLayout, Catlass::Arch::PositionGM{});
                                auto vUpdateLayout = tla::MakeLayout<ElementVUpdate, LayoutVUpdate>(cube2Offsets.blockTokens, cube2Offsets.vBlockDim);
                                auto tensorVwork = tla::MakeTensor(gmVUpdateWorkspace[cube2OffsetVwork], vUpdateLayout, Catlass::Arch::PositionGM{});
                                auto tensorHwork = tla::MakeTensor(gmHWorkspace[cube2Offsets.hWorkOffset], hworkLayout, Catlass::Arch::PositionGM{});
                                GemmCoord cube2Shape{kHeadDim, cube2Offsets.vBlockDim, cube2Offsets.blockTokens};
                                auto tensorBlockK = GetTile(tensorK, tla::MakeCoord(0, 0), tla::MakeShape(cube2Shape.m(), cube2Shape.k()));
                                auto tensorBlockVwork = GetTile(tensorVwork, tla::MakeCoord(0, 0), tla::MakeShape(cube2Shape.k(), cube2Shape.n()));
                                auto tensorBlockHwork = GetTile(tensorHwork, tla::MakeCoord(0, 0), tla::MakeShape(cube2Shape.m(), cube2Shape.n()));

                                blockMmadKV(tensorBlockK, tensorBlockVwork, tensorBlockHwork, cube2Shape);
                            }
                            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(cubeBlockScheduler.cube2Done[streamId]);
                        }
                        blockMmadKV.finalWaitFlags();
                    }
                }
                currStage ^= 0x01;
            }
            Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec2Done[0]);
            Arch::CrossCoreWaitFlag(cubeBlockScheduler.vec2Done[1]);
            if (useDirectFp32Ub) {
                for (uint32_t slot = 0; slot < DIRECT_UB_STAGES; ++slot) {
                    AscendC::CrossCoreWaitFlag<0x4, PIPE_FIX>(DIRECT_UB_FREE_FLAG_BEGIN + slot);
                    AscendC::CrossCoreWaitFlag<0x4, PIPE_FIX>(
                        DIRECT_UB_FREE_FLAG_BEGIN + DIRECT_UB_FLAG_STRIDE + slot);
                }
            }

        }

        if ASCEND_IS_AIV {
            bool useBoundedMmad = isVariedLen || (seqlen % chunkSize != 0);
            uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
            uint32_t subBlockNum = AscendC::GetSubBlockNum();
            uint32_t coreIdx = AscendC::GetBlockIdx() / subBlockNum;
            uint32_t coreNum = AscendC::GetBlockNum();
            uint32_t taskCount =
                (isVariedLen ? vecBlockScheduler.tokenBatch : shapeBatch) * vNumHead;
            uint32_t tasksPerCore = taskCount > coreNum ? PING_PONG_STAGES : 1;
            uint32_t taskStride = coreNum * tasksPerCore;
            uint32_t rowsPerSubBlock = (kHeadDim + subBlockNum - 1) / subBlockNum;
            uint32_t rowBegin = subBlockIdx * rowsPerSubBlock;
            uint32_t rowEnd = Min(rowBegin + rowsPerSubBlock, kHeadDim);
            uint32_t hRowsPerTile = (32 * 1024) / (vHeadDim * sizeof(ElementH));
            uint32_t stateRowsPerTile =
                (64 * 1024) / (vHeadDim * sizeof(ElementInitialState));
            uint32_t rowsPerTile = Min(hRowsPerTile, stateRowsPerTile);
            uint32_t totalChunks =
                isVariedLen ? vecBlockScheduler.totalChunks : ((seqlen + chunkSize - 1) / chunkSize);
            uint32_t stateBlockSize = kHeadDim * vHeadDim;
            uint32_t pingpongFlag = 1;
            AscendC::LocalTensor<ElementInitialState> stateUbTensorPing =
                resource.ubBuf.template GetBufferByByte<ElementInitialState>(0);
            AscendC::LocalTensor<ElementInitialState> stateUbTensorPong =
                resource.ubBuf.template GetBufferByByte<ElementInitialState>(96 * 1024);
            AscendC::LocalTensor<ElementH> hUbTensorPing =
                resource.ubBuf.template GetBufferByByte<ElementH>(64 * 1024);
            AscendC::LocalTensor<ElementH> hUbTensorPong =
                resource.ubBuf.template GetBufferByByte<ElementH>(160 * 1024);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            for (uint32_t slot = 0; slot < tasksPerCore; ++slot) {
                for (uint32_t taskIdx = coreIdx * tasksPerCore + slot;
                     taskIdx < taskCount; taskIdx += taskStride) {
                    uint32_t batchIdx = taskIdx / vNumHead;
                    uint32_t vHeadIdx = taskIdx % vNumHead;
                    uint32_t chunkOffset =
                        isVariedLen ? vecBlockScheduler.GetVarlenChunkOffset(batchIdx) : 0;
                    uint32_t shapeBatchIdx = isVariedLen ? 0 : batchIdx;
                    uint32_t hBaseOffset =
                        ((shapeBatchIdx * totalChunks + chunkOffset) * vNumHead + vHeadIdx) *
                        stateBlockSize;
                    uint32_t initialStateBaseOffset = taskIdx * stateBlockSize;
                    if (isVariedLen &&
                        vecBlockScheduler.GetVarlenBatchChunks(batchIdx) == 0) {
                        // 空序列没有 chunk：h/v_new 没有对应槽位，直接把初始状态写回 final_state。
                        if (storeFinalState &&
                            std::is_same<ElementFinalState, float>::value) {
                            for (uint32_t rowOffset = rowBegin; rowOffset < rowEnd;
                                 rowOffset += rowsPerTile) {
                                uint32_t rowsThisTile = Min(rowsPerTile, rowEnd - rowOffset);
                                uint32_t stateTileElems = rowsThisTile * vHeadDim;
                                uint32_t stateOffset =
                                    initialStateBaseOffset + rowOffset * vHeadDim;
                                AscendC::LocalTensor<ElementInitialState> stateUbTensor =
                                    pingpongFlag ? stateUbTensorPing : stateUbTensorPong;
                                auto eventId = pingpongFlag ? EVENT_ID1 : EVENT_ID0;
                                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
                                if (useInitialState) {
                                    AscendC::DataCopy(
                                        stateUbTensor, gmInitialState[stateOffset], stateTileElems);
                                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(eventId);
                                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(eventId);
                                } else {
                                    AscendC::Duplicate(
                                        stateUbTensor, static_cast<ElementInitialState>(0),
                                        stateTileElems);
                                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventId);
                                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventId);
                                }
                                AscendC::DataCopy(gmFinalState[stateOffset], stateUbTensor,
                                                  stateTileElems);
                                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
                                pingpongFlag = 1 - pingpongFlag;
                            }
                        }
                        continue;
                    }
                    for (uint32_t rowOffset = rowBegin; rowOffset < rowEnd; rowOffset += rowsPerTile) {
                        uint32_t rowsThisTile = Min(rowsPerTile, rowEnd - rowOffset);
                        uint32_t stateTileElems = rowsThisTile * vHeadDim;
                        uint32_t hOffset = hBaseOffset + rowOffset * vHeadDim;
                        AscendC::LocalTensor<ElementInitialState> stateUbTensor =
                            pingpongFlag ? stateUbTensorPing : stateUbTensorPong;
                        AscendC::LocalTensor<ElementH> hUbTensor =
                            pingpongFlag ? hUbTensorPing : hUbTensorPong;
                        auto eventId = pingpongFlag ? EVENT_ID1 : EVENT_ID0;
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
                        if (useInitialState) {
                            uint32_t initialStateOffset =
                                initialStateBaseOffset + rowOffset * vHeadDim;
                            if constexpr (!std::is_same<ElementInitialState, ElementH>::value) {
                                AscendC::DataCopy(
                                    stateUbTensor, gmInitialState[initialStateOffset], stateTileElems);
                                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventId);
                                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventId);
                                AscendC::Cast(
                                    hUbTensor, stateUbTensor, AscendC::RoundMode::CAST_RINT,
                                    stateTileElems);
                                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventId);
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventId);
                                AscendC::DataCopy(gmH[hOffset], hUbTensor, stateTileElems);
                            } else {
                                AscendC::DataCopy(
                                    stateUbTensor, gmInitialState[initialStateOffset], stateTileElems);
                                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(eventId);
                                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(eventId);
                                AscendC::DataCopy(gmH[hOffset], stateUbTensor, stateTileElems);
                            }
                        } else {
                            AscendC::Duplicate(hUbTensor, static_cast<ElementH>(0), stateTileElems);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventId);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventId);
                            AscendC::DataCopy(gmH[hOffset], hUbTensor, stateTileElems);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
                        pingpongFlag = 1 - pingpongFlag;
                    }
                }
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

            AscendC::SyncAll<false>();

            if (useDirectFp32Ub) {
                for (uint32_t slot = 0; slot < DIRECT_UB_STAGES; ++slot) {
                    AscendC::CrossCoreSetFlag<0x4, PIPE_V>(DIRECT_UB_FREE_FLAG_BEGIN + slot);
                }
            }
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecBlockScheduler.vec2Done[0]);
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecBlockScheduler.vec2Done[1]);

            EpilogueGDNFwdHVnew epilogueGDNFwdHVnew(resource);
            EpilogueGDNFwdHUpdate epilogueGDNFwdHUpdate(resource);
            uint32_t pongBaseEvent = 4;

            if (storeFinalState && std::is_same<ElementFinalState, float>::value) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0); // preset final_state
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0 + pongBaseEvent);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2); // preset h
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2 + pongBaseEvent);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0); // preset h_update
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0 + pongBaseEvent);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2); // preset h
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2 + pongBaseEvent);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1); // preset u
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1 + pongBaseEvent);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3); // preset g
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3 + pongBaseEvent);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0); // preset h_update
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0 + pongBaseEvent);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2); // preset h
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2 + pongBaseEvent);
            uint32_t currStage = 0; // 0: V1, 1: V2
            bool event0FromMte3[PING_PONG_STAGES] = {false, false};
            bool event2FromMte3[PING_PONG_STAGES] = {!(storeFinalState && std::is_same<ElementFinalState, float>::value),
                                                      !(storeFinalState && std::is_same<ElementFinalState, float>::value)};
            while (vecBlockScheduler.isRunning) {
                if (currStage == 0) {
                    /* V1:
                     * gmV = gmU - gmVWorkspace
                     * g_buf = gmG[-1] - gmG
                     * g_buf = exp(g_buf)
                     * gmVWorkspace = g_buf * gmV
                     */
                    vecBlockScheduler.InitTasks();
                    for (uint32_t i = 0; i < PING_PONG_STAGES; ++i) {
                        uint32_t streamId = vecBlockScheduler.GetStreamId(i);
                        const auto& stream = vecBlockScheduler.GetStream(i);
                        if (vecBlockScheduler.StreamIsDone(stream)) {
                            continue;
                        }
                        const GDNFwdHOffsets& vec1Offsets = vecBlockScheduler.GetCurTaskOffsets(stream);
                        AscendC::LocalTensor<ElementV> l1VUpdate = (i == 0) ? l1VUpdatePing : l1VUpdatePong;
                        // Short chunks are computed by the vector side;
                        // the cube-side tail mmad object is not reusable.
                        bool tailVectorPath = vec1Offsets.blockTokens < 16;
                        if (tailVectorPath) {
                            Arch::CrossCoreWaitFlag(
                                vecBlockScheduler.cube1Done[streamId]);
                            ComputeTailVWorkspace(
                                vec1Offsets, EVENT_ID3 + (i == 0 ? 0 : pongBaseEvent));
                        }
                        bool waitWsFromMte3 = storeFinalState && std::is_same<ElementFinalState, float>::value &&
                                              event0FromMte3[streamId];
                        bool useDirectForTask = useDirectFp32Ub && !tailVectorPath;
                        epilogueGDNFwdHVnew(
                            gmV[vec1Offsets.uvOffset], gmVUpdateWorkspace[vec1Offsets.vWorkOffset], l1VUpdate,
                            gmG[vec1Offsets.gOffset], gmU[vec1Offsets.uvOffset], gmVWorkspace[vec1Offsets.vWorkOffset],
                            gmGk[vec1Offsets.gkOffset], gmK[vec1Offsets.wkOffset], gmKDecayWorkspace[vec1Offsets.kDecayWorkOffset],
                            vec1Offsets.blockTokens, kHeadDim, vec1Offsets.vBlockDim, vHeadDim,
                            vecBlockScheduler.cube1Done[streamId], vecBlockScheduler.vec1Done[streamId],
                            vec1Offsets.isInitialState, vec1Offsets.isFinalState, storeFinalState,
                            waitWsFromMte3, (i == 0), tailVectorPath, useDirectForTask,
                            DIRECT_UB_FREE_FLAG_BEGIN, DIRECT_UB_READY_FLAG_BEGIN
                        );
                        if (storeFinalState && std::is_same<ElementFinalState, float>::value) {
                            event0FromMte3[streamId] = false;
                        }
                    }
                } else {
                    /* V2: h[i+1] += h_work if i < num_chunks - 1 else None */
                    for (uint32_t i = 0; i < PING_PONG_STAGES; ++i) {
                        uint32_t streamId = vecBlockScheduler.GetStreamId(i);
                        const auto& stream = vecBlockScheduler.GetStream(i);
                        if (vecBlockScheduler.StreamIsDone(stream)) {
                            continue;
                        }
                        const GDNFwdHOffsets& vec2Offsets = vecBlockScheduler.GetCurTaskOffsets(stream);
                        if (vecBlockScheduler.NeedProcessStage2(stream)) {
                            bool tailVectorPath =
                                vec2Offsets.blockTokens < 16 && !useBoundedMmad;
                            if (tailVectorPath) {
                                Arch::CrossCoreWaitFlag(
                                    vecBlockScheduler.cube2Done[streamId]);
                                ComputeTailHWorkspace(
                                    vec2Offsets, EVENT_ID3 + (i == 0 ? 0 : pongBaseEvent));
                            }
                            if (storeFinalState && std::is_same<ElementFinalState, float>::value) {
                                // Update always writes the FP32 state through MTE3,
                                // including intermediate chunks.
                                event0FromMte3[streamId] = true;
                                event2FromMte3[streamId] = !vec2Offsets.isFinalState;
                            }
                            // step 4:  h[i+1] += h_work if i < num_chunks - 1 else None
                            epilogueGDNFwdHUpdate(
                                gmH[vec2Offsets.hDstOffset], gmFinalState[vec2Offsets.finalStateOffset],
                                gmG[vec2Offsets.gOffset],
                                gmH[vec2Offsets.hSrcOffset],
                                gmHWorkspace[vec2Offsets.hWorkOffset],
                                gmGk[vec2Offsets.gkOffset],
                                gmInitialState[vec2Offsets.initialStateOffset],
                                vec2Offsets.blockTokens, kHeadDim, vec2Offsets.vBlockDim, vHeadDim, vecBlockScheduler.cube2Done[streamId],
                                vec2Offsets.isInitialState, vec2Offsets.isFinalState, storeFinalState,
                                useInitialState, (i == 0), tailVectorPath,
                                useDirectFp32Ub && !tailVectorPath,
                                DIRECT_UB_FREE_FLAG_BEGIN, DIRECT_UB_READY_FLAG_BEGIN
                            );
                        } else {
                            if (!useDirectFp32Ub) {
                                Arch::CrossCoreWaitFlag(vecBlockScheduler.cube2Done[streamId]);
                            }
                        }
                        Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(vecBlockScheduler.vec2Done[streamId]);
                    }
                }
                currStage ^= 0x01;
            }

            if (storeFinalState && std::is_same<ElementFinalState, float>::value) {
                if (event0FromMte3[0]) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                }
                if (event0FromMte3[1]) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0 + pongBaseEvent);
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0 + pongBaseEvent);
                }
                if (event2FromMte3[0]) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                }
                if (event2FromMte3[1]) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2 + pongBaseEvent);
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2 + pongBaseEvent);
                }
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0); // preset h_update
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0 + pongBaseEvent);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2); // preset h
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2 + pongBaseEvent);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1); // preset u
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1 + pongBaseEvent);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3); // preset g
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3 + pongBaseEvent);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0); // drain h_update
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0 + pongBaseEvent);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2); // drain h
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2 + pongBaseEvent);

        }
    }

};

}
