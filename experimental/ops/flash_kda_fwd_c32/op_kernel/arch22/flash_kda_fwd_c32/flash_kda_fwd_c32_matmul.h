
#ifndef FLASH_KDA_C32_STATE_CUBE_ENDPOINTS
#define FLASH_KDA_C32_STATE_CUBE_ENDPOINTS
#if defined(__DAV_C220_CUBE__)
namespace FlashKdaC32StateIO {
template<uint32_t Columns>
__aicore__ inline void LoadSeedBand(AscendC::LocalTensor<bfloat16_t> output,GM_ADDR seed,
    uint32_t sequence,uint32_t heads,uint32_t head,uint32_t band) {
    AscendC::GlobalTensor<bfloat16_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(seed)+(uint64_t(sequence)*heads+head)*16384+band*Columns);
    AscendC::Nd2NzParams copy{};copy.ndNum=1;copy.nValue=128;copy.dValue=Columns;copy.srcDValue=128;
    copy.dstNzNStride=1;copy.dstNzC0Stride=128;AscendC::DataCopy(output,source,copy);
}
} // namespace FlashKdaC32StateIO
#endif
#endif
// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Cube products, data movement and L0 slot/event lifetimes.
// Included once for each isolated configuration by flash_kda_fwd_c32.h.

// ==========================================================================
// Bulk Copy
// ==========================================================================
namespace KdaForward::Arch22::Chunk32 {
// Source NZ fractal: [kBand][rowBand], destination L0A: [rowBand][kBand].
// One repeat moves one 16x16 BF16 fractal (512 B); dstGap=0 is contiguous.
template <uint32_t Rows,uint32_t K>
__aicore__ inline void BulkLeft(AscendC::LocalTensor<bfloat16_t> dst,
                                  AscendC::LocalTensor<bfloat16_t> src) {
    static_assert(Rows%16==0 && K%16==0 && K/16<=255);
    AscendC::LoadData2DParams p{};
    p.repeatTimes=K/16;p.srcStride=Rows/16;p.dstGap=0;p.ifTranspose=false;
    for(uint32_t row=0;row<Rows/16;++row)
        AscendC::LoadData(dst[row*K*16],src[row*256],p);
}
// Source NZ [nBand][kBand], L0B [kBand][nBand], with a transpose in each fractal.
template <uint32_t K,uint32_t N>
__aicore__ inline void BulkRight(AscendC::LocalTensor<bfloat16_t> dst,
                                   AscendC::LocalTensor<bfloat16_t> src) {
    static_assert(K%16==0 && N%16==0 && N/16<=255);
    AscendC::LoadData2DParams p{};
    p.repeatTimes=N/16;p.srcStride=K/16;p.dstGap=0;p.ifTranspose=true;
    for(uint32_t k=0;k<K/16;++k)
        AscendC::LoadData(dst[k*N*16],src[k*256],p);
}
__aicore__ inline void BulkDeltaLeft(AscendC::LocalTensor<bfloat16_t> dst,
                                        AscendC::LocalTensor<bfloat16_t> src) {
    // Transpose the same contiguous 16 fractals used by the old eight repeats-of-two.
    AscendC::LoadData2DParams p{};
    p.repeatTimes=KeyDim*Chunk/256;p.srcStride=1;p.dstGap=0;p.ifTranspose=true;
    AscendC::LoadData(dst,src,p);
}
} // namespace KdaForward::Arch22::Chunk32


// ==========================================================================
// Score
// ==========================================================================
namespace KdaForward::Arch22::Chunk32 {
constexpr AscendC::FixpipeConfig ScoreNdOutput{AscendC::CO2Layout::ROW_MAJOR, false};

// S1 consumes the three centered BF16 factors produced by S0. The operands
// are 32x128 ND matrices in GM. Each output is a 32x32 FP32 ND matrix in GM.
// The 32x32 probe computes the whole matrix in one MMAD per score. S2 must
// zero the strict upper triangle before reading or gathering it. For gate=-5
// that unused region can overflow FP32; lower entries remain independent.
__aicore__ inline void LoadScoreFactor32(
    AscendC::LocalTensor<bfloat16_t> dst,
    AscendC::GlobalTensor<bfloat16_t> src)
{
    AscendC::Nd2NzParams copy{};
    copy.ndNum = 1;
    copy.nValue = Chunk;
    copy.dValue = KeyDim;
    copy.srcDValue = KeyDim;
    copy.dstNzNStride = 1;
    copy.dstNzC0Stride = Chunk;
    AscendC::DataCopy(dst, src, copy);
}

__aicore__ inline void LoadScoreLeft16(
    AscendC::LocalTensor<bfloat16_t> dst,
    AscendC::LocalTensor<bfloat16_t> src,
    uint32_t rowBand)
{
    AscendC::LoadData2DParams copy{};
    copy.repeatTimes = KeyDim / 16;
    copy.srcStride = Chunk / 16;
    AscendC::LoadData(dst, src[rowBand * 16 * 16], copy);
}

__aicore__ inline void LoadScoreRight16(
    AscendC::LocalTensor<bfloat16_t> dst,
    AscendC::LocalTensor<bfloat16_t> src,
    uint32_t colBand)
{
    // The NZ fractal already has the source row in the B2 N direction.
    // Transposing the fractal would mix token rows with K channels.
    AscendC::LoadData2DParams copy{};
    copy.repeatTimes = 1;
    copy.srcStride = 1;
    for (uint32_t kBlock = 0; kBlock < KeyDim / 16; ++kBlock) {
        // Nd2Nz stores each K tile as two adjacent 16-row fractals.
        AscendC::LoadData(
            dst[kBlock * 16 * 16],
            src[kBlock * Chunk * 16 + colBand * 16 * 16], copy);
    }
}

// Caller owns L1/L0 lifetimes and starts the three GM->L1 copies before this
// call. l0c must
// remain free until its final Fixpipe completes. The serial event schedule is
// intentionally conservative; the complete fused kernel will pipeline it.
__aicore__ inline void ComputeScoreTriangular32(
    AscendC::LocalTensor<bfloat16_t> l1QScore,
    AscendC::LocalTensor<bfloat16_t> l1KScorePlus,
    AscendC::LocalTensor<bfloat16_t> l1KScoreMinus,
    AscendC::LocalTensor<bfloat16_t> l0a,
    AscendC::LocalTensor<bfloat16_t> l0b,
    AscendC::LocalTensor<float> l0c,
    AscendC::GlobalTensor<float> score
    )
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    // The upper triangle is masked by S2 before any scalar or vector read.
    // For extreme negative gates its unused values may overflow FP32; each
    // output MAC is independent, so the finite lower triangle is unchanged.
    // One 32x32 MMAD per score removes four tiny MMAD/Fixpipe pairs and
    // repeatedly loading the same K blocks into L0A/B.
    AscendC::LoadData2DParams right{};
    right.repeatTimes = 1;
    right.srcStride = 1;
    for (uint32_t kBlock = 0; kBlock < KeyDim / 16; ++kBlock)
        for (uint32_t colBand = 0; colBand < Chunk / 16; ++colBand)
            AscendC::LoadData(
                l0b[kBlock * Chunk * 16 + colBand * 16 * 16],
                l1KScoreMinus[kBlock * Chunk * 16 + colBand * 16 * 16], right);
    for (uint32_t scoreKind = 0; scoreKind < 2; ++scoreKind) {
        auto left = scoreKind == 0 ? l1KScorePlus : l1QScore;
        for (uint32_t rowBand = 0; rowBand < Chunk / 16; ++rowBand)
            LoadScoreLeft16(l0a[rowBand * KeyDim * 16], left, rowBand);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
        AscendC::MmadParams mm{};
        mm.m = Chunk;
        mm.n = Chunk;
        mm.k = KeyDim;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(l0c, l0a, l0b, mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        auto store = AscendC::FixpipeParamsV220(Chunk, Chunk, Chunk, Chunk, false);
        store.quantPre = QuantMode_t::NoQuant;
        AscendC::Fixpipe<float, float, ScoreNdOutput>(
            score[scoreKind * Chunk * Chunk], l0c, store);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

} // namespace KdaForward::Arch22::Chunk32


// ==========================================================================
// Projection
// ==========================================================================
namespace KdaForward::Arch22::Chunk32 {
constexpr AscendC::FixpipeConfig ProjectNdOutput{AscendC::CO2Layout::ROW_MAJOR, false};

// Input ND matrices are loaded into their own NZ regions of L1. The caller
// keeps them live until every Cube consumer has finished reading L0A/B.
template <uint32_t Columns = KeyDim>
__aicore__ inline void LoadProjectFactor32(
    AscendC::LocalTensor<bfloat16_t> dst,
    AscendC::GlobalTensor<bfloat16_t> src)
{
    AscendC::Nd2NzParams copy{};
    copy.ndNum = 1;
    copy.nValue = Chunk;
    copy.dValue = Columns;
    copy.srcDValue = Columns;
    copy.dstNzNStride = 1;
    copy.dstNzC0Stride = Chunk;
    AscendC::DataCopy(dst, src, copy);
}

template <uint32_t Columns = ValueDim>
__aicore__ inline void LoadProjectState128(
    AscendC::LocalTensor<bfloat16_t> dst,
    AscendC::GlobalTensor<bfloat16_t> src)
{
    AscendC::Nd2NzParams copy{};
    copy.ndNum = 1;
    copy.nValue = KeyDim;
    copy.dValue = Columns;
    copy.srcDValue = Columns;
    copy.dstNzNStride = 1;
    copy.dstNzC0Stride = KeyDim;
    AscendC::DataCopy(dst, src, copy);
}

__aicore__ inline void LoadProjectLeft16x128(
    AscendC::LocalTensor<bfloat16_t> dst,
    AscendC::LocalTensor<bfloat16_t> src,
    uint32_t rowBand)
{
    AscendC::LoadData2DParams load{};
    load.repeatTimes = KeyDim / 16;
    load.srcStride = Chunk / 16;
    AscendC::LoadData(dst, src[rowBand * 16 * 16], load);
}

__aicore__ inline void LoadProjectRight128x16(
    AscendC::LocalTensor<bfloat16_t> dst,
    AscendC::LocalTensor<bfloat16_t> src,
    uint32_t colBand)
{
    // H arrives in KxV row-major order. Its NZ tile is K-rows x V-cols,
    // whereas B2 needs V-rows x K-cols. Transpose each 16x16 fractal.
    AscendC::LoadData2dTransposeParams load{};
    load.repeatTimes = KeyDim / 16;
    load.srcStride = 1;
    AscendC::LoadDataWithTranspose(dst, src[colBand * KeyDim * 16], load);
}

// S3 projects Kplus@H to FP32 D in GM. S8a projects Qplus@H into a
// dedicated 16 KiB L0C bank and leaves it there until S8b. Both issue one
// full 32x128 MMAD; KeepL0C determines whether Fixpipe runs.
template <bool KeepL0C, uint32_t Columns = ValueDim, bool BulkCopy = false, typename DType = float>
__aicore__ inline void ProjectState32(
    AscendC::LocalTensor<bfloat16_t> leftL1,
    AscendC::LocalTensor<bfloat16_t> stateL1,
    AscendC::LocalTensor<bfloat16_t> l0a,
    AscendC::LocalTensor<bfloat16_t> l0b,
    AscendC::LocalTensor<float> l0c,
    AscendC::GlobalTensor<DType> dOut)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    // Both S3 and S8a issue one full-size MMAD. E stays in the same NZ
    // ordering as S8b's full-size accumulation.
    if constexpr (BulkCopy) {
        BulkLeft<Chunk,KeyDim>(l0a,leftL1);
        BulkRight<KeyDim,Columns>(l0b,stateL1);
    } else {
    AscendC::LoadData2DParams left{};
    left.repeatTimes=1;
    for(uint32_t rowBand=0;rowBand<Chunk/16;++rowBand)
        for(uint32_t kBand=0;kBand<KeyDim/16;++kBand)
            AscendC::LoadData(
                l0a[rowBand*KeyDim*16+kBand*16*16],
                leftL1[kBand*Chunk*16+rowBand*16*16],left);
    AscendC::LoadData2dTransposeParams right{};
    right.repeatTimes=1;
    right.srcStride=1;
    for(uint32_t colBand=0;colBand<Columns/16;++colBand)
        for(uint32_t kBand=0;kBand<KeyDim/16;++kBand)
            AscendC::LoadDataWithTranspose(
                l0b[kBand*Columns*16+colBand*16*16],
                stateL1[colBand*KeyDim*16+kBand*16*16],right);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::MmadParams mm{};
    mm.m=Chunk;mm.n=Columns;mm.k=KeyDim;mm.cmatrixInitVal=true;
    AscendC::Mmad(l0c,l0a,l0b,mm);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    if constexpr (!KeepL0C) {
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        // FixpipeParamsV220 takes N, M, source M stride, destination D.
        auto store=AscendC::FixpipeParamsV220(
            Columns,Chunk,Chunk,Columns,false);
        store.quantPre=sizeof(DType)==2 ? QuantMode_t::F322BF16 : QuantMode_t::NoQuant;
        AscendC::Fixpipe<DType,float,ProjectNdOutput>(dOut,l0c,store);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// S8b consumes the full NZ E left by ProjectState32<true>. A is 32x32 BF16
// and Y is 32x128 BF16 in L1 NZ. The MMAD must accumulate into E; the final
// Fixpipe writes BF16 at the caller's actual row stride (128 for head-major,
// H*128 for BSND). It adds no output adaptation launch.
template <uint32_t Columns = ValueDim>
__aicore__ inline void AccumulateOutput32(
    AscendC::LocalTensor<bfloat16_t> aL1,
    AscendC::LocalTensor<bfloat16_t> yL1,
    AscendC::LocalTensor<bfloat16_t> l0a,
    AscendC::LocalTensor<bfloat16_t> l0b,
    AscendC::LocalTensor<float> eL0c,
    AscendC::GlobalTensor<bfloat16_t> output,
    uint32_t outputRowStride)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::LoadData2DParams left{};
    left.repeatTimes=1;
    for(uint32_t rowBand=0;rowBand<Chunk/16;++rowBand)
        for(uint32_t kBand=0;kBand<Chunk/16;++kBand)
            AscendC::LoadData(
                l0a[rowBand*Chunk*16+kBand*16*16],
                aL1[kBand*Chunk*16+rowBand*16*16],left);
    AscendC::LoadData2dTransposeParams right{};
    right.repeatTimes=1;
    right.srcStride=1;
    for(uint32_t colBand=0;colBand<Columns/16;++colBand)
        for(uint32_t kBand=0;kBand<Chunk/16;++kBand)
            AscendC::LoadDataWithTranspose(
                l0b[kBand*Columns*16+colBand*16*16],
                yL1[colBand*Chunk*16+kBand*16*16],right);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::MmadParams mm{};
    mm.m=Chunk;mm.n=Columns;mm.k=Chunk;mm.cmatrixInitVal=false;
    AscendC::Mmad(eL0c,l0a,l0b,mm);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
    auto store=AscendC::FixpipeParamsV220(
        Columns,Chunk,Chunk,outputRowStride,false);
    store.quantPre=QuantMode_t::F322BF16;
    AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(output,eL0c,store);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace KdaForward::Arch22::Chunk32


// ==========================================================================
// Y
// ==========================================================================
namespace KdaForward::Arch22::Chunk32 {
constexpr AscendC::FixpipeConfig YNzOutput{AscendC::CO2Layout::NZ, false};

// S5: Y = M[32,32] @ Ccorr[32,128]. Both inputs are BF16 NZ in L1;
// Y is rounded BF16 directly into its resident NZ L1 region on DAV_2201.
// No GM Y relay or separate launch is involved. The L0C tile is a short
// result slot and must not alias S8a's retained E bank.
template <uint32_t Columns = ValueDim, bool ColumnBandFixpipe = false, bool BulkCopy = false>
__aicore__ inline void ComputeY32(
    AscendC::LocalTensor<bfloat16_t> mL1,
    AscendC::LocalTensor<bfloat16_t> cL1,
    AscendC::LocalTensor<bfloat16_t> yL1,
    AscendC::LocalTensor<bfloat16_t> l0a,
    AscendC::LocalTensor<bfloat16_t> l0b,
    AscendC::LocalTensor<float> shortL0c)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    // M is NZ [K/16,M/16]; L0A for this MMAD is [M/16,K/16].
    if constexpr (BulkCopy) {
        BulkLeft<Chunk,Chunk>(l0a,mL1);
        BulkRight<Chunk,Columns>(l0b,cL1);
    } else {
    AscendC::LoadData2DParams left{};
    left.repeatTimes=1;
    for (uint32_t rowBand=0;rowBand<Chunk/16;++rowBand)
        for (uint32_t kBand=0;kBand<Chunk/16;++kBand)
            AscendC::LoadData(
                l0a[rowBand*Chunk*16+kBand*16*16],
                mL1[kBand*Chunk*16+rowBand*16*16],left);
    // L0B's full-matrix order is [K/16,N/16], as validated by S6.
    AscendC::LoadData2dTransposeParams right{};
    right.repeatTimes=1;
    right.srcStride=1;
    for (uint32_t colBand=0;colBand<Columns/16;++colBand)
        for (uint32_t kBand=0;kBand<Chunk/16;++kBand)
            AscendC::LoadDataWithTranspose(
                l0b[kBand*Columns*16+colBand*16*16],
                cL1[colBand*Chunk*16+kBand*16*16],right);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::MmadParams mm{};
    mm.m=Chunk;mm.n=Columns;mm.k=Chunk;mm.cmatrixInitVal=true;
    AscendC::Mmad(shortL0c,l0a,l0b,mm);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
    if constexpr (ColumnBandFixpipe) {
        for (uint32_t colBand=0;colBand<Columns/16;++colBand) {
            // One 32x16 NZ column band includes both 16-row fractals.
            auto store=AscendC::FixpipeParamsV220(16,Chunk,Chunk,Chunk,false);
            store.quantPre=QuantMode_t::F322BF16;
            const uint32_t off=colBand*Chunk*16;
            AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(
                yL1[off],shortL0c[off],store);
        }
    } else {
        for (uint32_t colBand=0;colBand<Columns/16;++colBand) {
            for (uint32_t rowBand=0;rowBand<Chunk/16;++rowBand) {
                auto store=AscendC::FixpipeParamsV220(16,16,16,Chunk,false);
                store.quantPre=QuantMode_t::F322BF16;
                uint32_t off=colBand*Chunk*16+rowBand*16*16;
                AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(
                    yL1[off],shortL0c[off],store);
            }
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace KdaForward::Arch22::Chunk32


// ==========================================================================
// Delta
// ==========================================================================
namespace KdaForward::Arch22::Chunk32 {
constexpr AscendC::FixpipeConfig DeltaNdOutput{AscendC::CO2Layout::ROW_MAJOR, false};

// S6: Delta[128,128] = Kres[32,128]^T @ Y[32,128]. Both BF16 inputs
// remain NZ in L1. The complete 64 KiB FP32 Delta occupies one L0C slot;
// the caller must wait for every Fixpipe before releasing Delta to S7.
template <uint32_t Columns = ValueDim, bool BulkCopy = false, typename DeltaType = float>
__aicore__ inline void ComputeDelta32(
    AscendC::LocalTensor<bfloat16_t> kresL1,
    AscendC::LocalTensor<bfloat16_t> yL1,
    AscendC::LocalTensor<bfloat16_t> l0a,
    AscendC::LocalTensor<bfloat16_t> l0b,
    AscendC::LocalTensor<float> deltaL0c,
    AscendC::GlobalTensor<DeltaType> deltaGm)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    if constexpr (BulkCopy) {
        BulkDeltaLeft(l0a,kresL1);
        BulkRight<Chunk,Columns>(l0b,yL1);
    } else {
    AscendC::LoadData2dTransposeParams left{};
    left.repeatTimes=Chunk/16;
    left.srcStride=1;
    for (uint32_t keyBand=0;keyBand<KeyDim/16;++keyBand)
        AscendC::LoadDataWithTranspose(
            l0a[keyBand*Chunk*16],kresL1[keyBand*Chunk*16],left);
    AscendC::LoadData2dTransposeParams right{};
    right.repeatTimes=1;
    right.srcStride=1;
    for (uint32_t valueBand=0;valueBand<Columns/16;++valueBand)
        for (uint32_t kBand=0;kBand<Chunk/16;++kBand)
            AscendC::LoadDataWithTranspose(
                l0b[kBand*Columns*16+valueBand*16*16],
                yL1[valueBand*Chunk*16+kBand*16*16],right);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::MmadParams mm{};
    mm.m=KeyDim;mm.n=Columns;mm.k=Chunk;mm.cmatrixInitVal=true;
    AscendC::Mmad(deltaL0c,l0a,l0b,mm);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
    // FixpipeParamsV220 takes N, M, source-M stride, destination-D stride.
    // The 128x64 value slice needs N=64 and M=128; the full 128x128 path
    // previously hid this interchange because both dimensions were equal.
    auto store=AscendC::FixpipeParamsV220(Columns,KeyDim,KeyDim,Columns,false);
    store.quantPre=sizeof(DeltaType)==2 ? QuantMode_t::F322BF16 : QuantMode_t::NoQuant;
    AscendC::Fixpipe<DeltaType,float,DeltaNdOutput>(deltaGm,deltaL0c,store);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace KdaForward::Arch22::Chunk32


// ==========================================================================
// Matmul Events
// ==========================================================================
namespace KdaForward::Arch22::Chunk32 {
constexpr uint32_t MapOperandsBytes=16*KiB,MapProductsBytes=128*KiB,MapDiagnosticBytes=224*KiB;
__aicore__ inline uint32_t MapVecFlag(uint32_t j,uint32_t s) {return ((j*2+s)/15)&1U;}
__aicore__ inline uint32_t MapCubeFlag(uint32_t j,uint32_t s) {return 2+(((j*2+s)/15)&1U);}
#if defined(__DAV_C220_CUBE__)
// Private helpers own their flags through the same TPipe as their buffers.
struct MapEvents {
    AscendC::TEventID gm,load,input,result,free,l1;
    template<bool ScalarRetire=false> __aicore__ void Init(AscendC::TPipe& p) {
        gm=p.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();load=p.AllocEventID<AscendC::HardEvent::MTE1_M>();
        if constexpr(ScalarRetire)input=p.AllocEventID<AscendC::HardEvent::M_S>();
        else input=p.AllocEventID<AscendC::HardEvent::M_MTE1>();
        result=p.AllocEventID<AscendC::HardEvent::M_FIX>();
        free=p.AllocEventID<AscendC::HardEvent::FIX_M>();l1=p.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    }
    template<bool ScalarRetire=false> __aicore__ void Release(AscendC::TPipe& p) {
        p.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(gm);p.ReleaseEventID<AscendC::HardEvent::MTE1_M>(load);
        if constexpr(ScalarRetire)p.ReleaseEventID<AscendC::HardEvent::M_S>(input);
        else p.ReleaseEventID<AscendC::HardEvent::M_MTE1>(input);
        p.ReleaseEventID<AscendC::HardEvent::M_FIX>(result);
        p.ReleaseEventID<AscendC::HardEvent::FIX_M>(free);p.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(l1);
    }
};
#endif
}


// ==========================================================================
// Slots
// ==========================================================================
#ifndef KDA_C32_NEXT_INPUT_POLICY
#define KDA_C32_NEXT_INPUT_POLICY 0
#endif
#ifndef KDA_C32_Y_FULL_FIX
#define KDA_C32_Y_FULL_FIX false
#endif
static_assert(KDA_C32_NEXT_INPUT_POLICY>=0 && KDA_C32_NEXT_INPUT_POLICY<=2);

namespace KdaForward::Arch22::Chunk32 {
// Independent operand slots; no double-head scheduling or Delta double buffer.
constexpr uint32_t SlotsL0ABytes=26*KiB, SlotsL0BBytes=56*KiB;
class ConsumerL0Slots {
    enum ASlot:uint32_t { AD=0,AE=1,AK=2,ASmall=3 };
    enum CSlot:uint32_t { CD=0,CY=1,CDelta=2,CE0=3,CE1=4 };
    AscendC::LocalTensor<bfloat16_t> a_,b_;
    AscendC::LocalTensor<float> c_;
    AscendC::TEventID aFree_[4]{},ready_[5]{},cFree_[5]{},result_[5]{};
    AscendC::TEventID stateFree_{},gmReady_{},yRead_{},yWrite_{};
    bool cachedD_=false;
    bool cachedE_=false,cachedK_=false;
    template<AscendC::HardEvent E> __aicore__ inline void Set(AscendC::TEventID id) {
        AscendC::SetFlag<E>(static_cast<event_t>(id));
    }
    template<AscendC::HardEvent E> __aicore__ inline void Wait(AscendC::TEventID id) {
        AscendC::WaitFlag<E>(static_cast<event_t>(id));
    }
    __aicore__ inline void InputReady(uint32_t slot) {
        Set<AscendC::HardEvent::MTE1_M>(ready_[slot]);
    }
    __aicore__ inline void Consume(uint32_t slot) {
        Wait<AscendC::HardEvent::MTE1_M>(ready_[slot]);
    }
    __aicore__ inline void AcquireA(uint32_t slot) {
        Wait<AscendC::HardEvent::M_MTE1>(aFree_[slot]);
    }
    __aicore__ inline void ReleaseA(uint32_t slot) {
        Set<AscendC::HardEvent::M_MTE1>(aFree_[slot]);
    }
    __aicore__ inline void AcquireC(uint32_t slot) {
        Wait<AscendC::HardEvent::FIX_M>(cFree_[slot]);
    }
    __aicore__ inline void ResultReady(uint32_t slot) {
        Set<AscendC::HardEvent::M_FIX>(result_[slot]);
        Wait<AscendC::HardEvent::M_FIX>(result_[slot]);
    }
    __aicore__ inline void ReleaseC(uint32_t slot) {
        Set<AscendC::HardEvent::FIX_M>(cFree_[slot]);
    }
    __aicore__ inline void RetireUnusedCache(uint32_t slot,bool& cached) {
        if(cached) {
            // LOAD may still be in flight: retire through M, then return
            // the free token. Do not manufacture a free before its last write.
            InputReady(slot);Consume(slot);ReleaseA(slot);cached=false;
        }
    }
public:
    __aicore__ inline void Init(AscendC::LocalTensor<bfloat16_t> a,
        AscendC::LocalTensor<bfloat16_t> b,AscendC::LocalTensor<float> c) {
        a_=a;b_=b;c_=c;
        auto *p=GetTPipePtr();
        for(uint32_t i=0;i<4;++i) aFree_[i]=p->AllocEventID<AscendC::HardEvent::M_MTE1>();
        stateFree_=p->AllocEventID<AscendC::HardEvent::M_MTE1>();
        for(uint32_t i=0;i<5;++i) {
            ready_[i]=p->AllocEventID<AscendC::HardEvent::MTE1_M>();
            cFree_[i]=p->AllocEventID<AscendC::HardEvent::FIX_M>();
            result_[i]=p->AllocEventID<AscendC::HardEvent::M_FIX>();
        }
        gmReady_=p->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
        yRead_=p->AllocEventID<AscendC::HardEvent::FIX_MTE1>();
        yWrite_=p->AllocEventID<AscendC::HardEvent::FIX_MTE2>();
    }
    __aicore__ inline void BeginTask() {
        cachedD_=false;
        cachedE_=false;cachedK_=false;
        for(uint32_t i=0;i<4;++i) ReleaseA(i);
        Set<AscendC::HardEvent::M_MTE1>(stateFree_);
        for(uint32_t i=0;i<5;++i) ReleaseC(i);
    }
    __aicore__ inline void EndTask() {
        if constexpr (KDA_C32_NEXT_INPUT_POLICY!=0) {
            RetireUnusedCache(AD,cachedD_);
            RetireUnusedCache(AE,cachedE_);
            RetireUnusedCache(AK,cachedK_);
        }
        for(uint32_t i=0;i<4;++i) AcquireA(i);
        Wait<AscendC::HardEvent::M_MTE1>(stateFree_);
        for(uint32_t i=0;i<5;++i) AcquireC(i);
        AscendC::PipeBarrier<PIPE_ALL>(); // Only task boundary, all outputs drained.
    }
    __aicore__ inline void Release() {
        auto *p=GetTPipePtr();
        for(uint32_t i=0;i<4;++i) p->ReleaseEventID<AscendC::HardEvent::M_MTE1>(aFree_[i]);
        p->ReleaseEventID<AscendC::HardEvent::M_MTE1>(stateFree_);
        for(uint32_t i=0;i<5;++i) {
            p->ReleaseEventID<AscendC::HardEvent::MTE1_M>(ready_[i]);
            p->ReleaseEventID<AscendC::HardEvent::FIX_M>(cFree_[i]);
            p->ReleaseEventID<AscendC::HardEvent::M_FIX>(result_[i]);
        }
        p->ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(gmReady_);
        p->ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(yRead_);
        p->ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(yWrite_);
    }
    __aicore__ inline void GmToL1Ready() {
        Set<AscendC::HardEvent::MTE2_MTE1>(gmReady_);
        Wait<AscendC::HardEvent::MTE2_MTE1>(gmReady_);
    }
    template<uint32_t N> __aicore__ inline void LoadD(
        AscendC::LocalTensor<bfloat16_t> kp,AscendC::LocalTensor<bfloat16_t> state) {
        GmToL1Ready();
        if(!cachedD_) {AcquireA(AD);
            BulkLeft<Chunk,KeyDim>(a_,kp);}
        cachedD_=false;
        Wait<AscendC::HardEvent::M_MTE1>(stateFree_);
        BulkRight<KeyDim,N>(b_,state);
        InputReady(AD);
    }
    template<uint32_t N,bool Output,typename DType=float> __aicore__ inline void IssueD(AscendC::GlobalTensor<DType> out) {
        Consume(AD);AcquireC(CD);
        AscendC::MmadParams mm{};mm.m=Chunk;mm.n=N;mm.k=KeyDim;mm.cmatrixInitVal=true;
        AscendC::Mmad(c_[Short0L0C/4],a_,b_,mm);
        ReleaseA(AD);
        if constexpr (!Output) Set<AscendC::HardEvent::M_MTE1>(stateFree_);
        ResultReady(CD);
        auto store=AscendC::FixpipeParamsV220(N,Chunk,Chunk,N,false);
        store.quantPre=sizeof(DType)==2 ? QuantMode_t::F322BF16 : QuantMode_t::NoQuant;
        AscendC::Fixpipe<DType,float,ProjectNdOutput>(out,c_[Short0L0C/4],store);
        ReleaseC(CD);
    }
    __aicore__ inline void PreloadKres(AscendC::LocalTensor<bfloat16_t> k) {
        if constexpr(KDA_C32_NEXT_INPUT_POLICY==2) {
            if(!cachedK_) {AcquireA(AK);
                BulkDeltaLeft(a_[16*KiB/2],k);}
            cachedK_=false;
        } else {AcquireA(AK);
            BulkDeltaLeft(a_[16*KiB/2],k);}
        InputReady(AK);
    }
    template<uint32_t N> __aicore__ inline void IssueE(
        AscendC::LocalTensor<bfloat16_t> qp,uint32_t bank) {
        if constexpr(KDA_C32_NEXT_INPUT_POLICY!=0) {
            if(!cachedE_) {AcquireA(AE);
                BulkLeft<Chunk,KeyDim>(a_[8*KiB/2],qp);}
            cachedE_=false;
        } else {AcquireA(AE);
            BulkLeft<Chunk,KeyDim>(a_[8*KiB/2],qp);}
        InputReady(AE);
        Consume(AE);AcquireC(CE0+bank);
        AscendC::MmadParams mm{};mm.m=Chunk;mm.n=N;mm.k=KeyDim;mm.cmatrixInitVal=true;
        AscendC::Mmad(c_[bank*16*KiB/4],a_[8*KiB/2],b_,mm);
        ReleaseA(AE);Set<AscendC::HardEvent::M_MTE1>(stateFree_);
    }
    template<uint32_t N> __aicore__ inline void LoadY(
        AscendC::LocalTensor<bfloat16_t> m,AscendC::LocalTensor<bfloat16_t> corr) {
        GmToL1Ready();AcquireA(ASmall);
        BulkLeft<Chunk,Chunk>(a_[24*KiB/2],m);
        BulkRight<Chunk,N>(b_[32*KiB/2],corr);InputReady(ASmall);
    }
    template<uint32_t N,bool ColumnBand> __aicore__ inline void IssueY(
        AscendC::LocalTensor<bfloat16_t> y) {
        Consume(ASmall);AcquireC(CY);
        AscendC::MmadParams mm{};mm.m=Chunk;mm.n=N;mm.k=Chunk;mm.cmatrixInitVal=true;
        AscendC::Mmad(c_[Short1L0C/4],a_[24*KiB/2],b_[32*KiB/2],mm);
        ReleaseA(ASmall);ResultReady(CY);
        if constexpr(KDA_C32_Y_FULL_FIX) {
            auto p=AscendC::FixpipeParamsV220(N,Chunk,Chunk,Chunk,false);
            p.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(y,c_[Short1L0C/4],p);
        } else for(uint32_t col=0;col<N/16;++col) {
            if constexpr (ColumnBand) {
                auto p=AscendC::FixpipeParamsV220(16,Chunk,Chunk,Chunk,false);
                p.quantPre=QuantMode_t::F322BF16;const uint32_t off=col*Chunk*16;
                AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(y[off],c_[Short1L0C/4+off],p);
            } else {
                for(uint32_t row=0;row<Chunk/16;++row) {
                    auto p=AscendC::FixpipeParamsV220(16,16,16,Chunk,false);
                    p.quantPre=QuantMode_t::F322BF16;const uint32_t off=col*Chunk*16+row*256;
                    AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(y[off],c_[Short1L0C/4+off],p);
                }
            }
        }
        ReleaseC(CY);
        // Global L1 exclusion: no following L1 read/write passes unfinished Y.
        // Kres is already in a distinct L0A slot; never read it during this FIX.
        Set<AscendC::HardEvent::FIX_MTE1>(yRead_);Wait<AscendC::HardEvent::FIX_MTE1>(yRead_);
        Set<AscendC::HardEvent::FIX_MTE2>(yWrite_);Wait<AscendC::HardEvent::FIX_MTE2>(yWrite_);
    }
    template<uint32_t N,typename DeltaType=float> __aicore__ inline void IssueDelta(
        AscendC::LocalTensor<bfloat16_t> y,AscendC::GlobalTensor<DeltaType> out,uint32_t bank) {
        auto by=b_[(40+bank*8)*KiB/2];
        BulkRight<Chunk,N>(by,y);InputReady(4);
        Consume(AK);Consume(4);AcquireC(CDelta);
        AscendC::MmadParams mm{};mm.m=KeyDim;mm.n=N;mm.k=Chunk;mm.cmatrixInitVal=true;
        AscendC::Mmad(c_[DeltaL0C/4],a_[16*KiB/2],by,mm);
        ReleaseA(AK);ResultReady(CDelta);
        auto store=AscendC::FixpipeParamsV220(N,KeyDim,KeyDim,N,false);
        store.quantPre=sizeof(DeltaType)==2 ? QuantMode_t::F322BF16 : QuantMode_t::NoQuant;
        AscendC::Fixpipe<DeltaType,float,DeltaNdOutput>(out,c_[DeltaL0C/4],store);
        ReleaseC(CDelta);
    }
    template<uint32_t N> __aicore__ inline void IssueOutput(
        AscendC::LocalTensor<bfloat16_t> a,AscendC::GlobalTensor<bfloat16_t> out,
        uint32_t rowStride,uint32_t bank,uint32_t outputChunk=0) {
        AcquireA(ASmall);BulkLeft<Chunk,Chunk>(a_[24*KiB/2],a);InputReady(ASmall);
        Consume(ASmall);
        AscendC::MmadParams mm{};mm.m=Chunk;mm.n=N;mm.k=Chunk;mm.cmatrixInitVal=false;
        AscendC::Mmad(c_[bank*16*KiB/4],a_[24*KiB/2],b_[(40+bank*8)*KiB/2],mm);
        ReleaseA(ASmall);ResultReady(CE0+bank);
        auto store=AscendC::FixpipeParamsV220(N,Chunk,Chunk,rowStride,false);
        store.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(out,c_[bank*16*KiB/4],store);
        ReleaseC(CE0+bank);
    }
    __aicore__ inline void PreloadNextKplus(AscendC::LocalTensor<bfloat16_t> kp) {
        GmToL1Ready();AcquireA(AD);
        BulkLeft<Chunk,KeyDim>(a_,kp);cachedD_=true;
    }
    template<bool Output> __aicore__ inline void PreloadNextInputs(
        AscendC::LocalTensor<bfloat16_t> kp,AscendC::LocalTensor<bfloat16_t> qp,
        AscendC::LocalTensor<bfloat16_t> kr) {
        // AD owns the existing acquire/load/fence. AE/AK have independent
        // physical ranges and free channels; ready is deferred to real use.
        PreloadNextKplus(kp);
        if constexpr(KDA_C32_NEXT_INPUT_POLICY!=0 && Output) {
            AcquireA(AE);
            BulkLeft<Chunk,KeyDim>(a_[8*KiB/2],qp);cachedE_=true;
        }
        if constexpr(KDA_C32_NEXT_INPUT_POLICY==2) {
            AcquireA(AK);
            BulkDeltaLeft(a_[16*KiB/2],kr);cachedK_=true;
        }
    }
};
static_assert(SlotsL0ABytes<=64*KiB && SlotsL0BBytes<=64*KiB);
} // namespace KdaForward::Arch22::Chunk32
