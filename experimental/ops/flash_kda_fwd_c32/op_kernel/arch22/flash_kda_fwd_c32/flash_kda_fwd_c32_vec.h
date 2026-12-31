// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Vector gate/normalization/factors, triangular solve and correction.
// Included after common/matmul for each isolated configuration.

// Interface state conversion is an endpoint only. The recurrent snapshot
// remains BF16. All slices are disjoint, and empty workers still reach the
// existing gang startup after returning from this helper.
#ifndef FLASH_KDA_C32_STATE_VECTOR_ENDPOINTS
#define FLASH_KDA_C32_STATE_VECTOR_ENDPOINTS
#if defined(__DAV_C220_VEC__)
namespace FlashKdaC32StateIO {
// Emit immutable one-sequence views from the real runtime GM cu tensor.
// This is metadata DMA inside the same MIX, not a numerical preprocess launch.
template<uint32_t ActiveAic>
__aicore__ inline void PrepareRounds(GM_ADDR cu,GM_ADDR config,GM_ADDR frames,uint32_t sequences) {
    const uint32_t worker=AscendC::GetBlockIdx();
    if(worker>=sequences)return;
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> arena;pipe.InitBuffer(arena,512);
    auto packet=arena.Get<uint64_t>();auto pair=arena.GetWithOffset<int64_t>(4,256);
    AscendC::GlobalTensor<uint64_t> source,destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(config));
    AscendC::GlobalTensor<int64_t> boundaries;boundaries.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(cu));
    AscendC::DataCopyExtParams packetCopy{1,232,0,0,0};
    AscendC::DataCopyPadExtParams<uint64_t> packetPad{true,0,3,0};
    AscendC::DataCopyPad(packet,source,packetCopy,packetPad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    for(uint32_t seq=worker;seq<sequences;seq+=2*ActiveAic) {
        AscendC::DataCopyExtParams pairCopy{1,16,0,0,0};
        AscendC::DataCopyPadExtParams<int64_t> pairPad{true,0,2,0};
        AscendC::DataCopyPad(pair,boundaries[seq],pairCopy,pairPad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        const uint64_t begin=uint64_t(pair.GetValue(0)),length=uint64_t(pair.GetValue(1))-begin;
        packet.SetValue(1,length/32+(length%32!=0));packet.SetValue(5,1);
        packet.SetValue(6,0);packet.SetValue(7,length);packet.SetValue(8,0);packet.SetValue(9,0);
        packet.SetValue(28,begin);
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(frames)+uint64_t(seq)*32);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::DataCopy(destination,packet,32);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}

template<uint32_t ActiveAic>
__aicore__ inline void PrepareSeed(GM_ADDR initial,GM_ADDR cache,uint32_t states,bool valueFirst) {
    const uint32_t worker=AscendC::GetBlockIdx();
    if(worker>=2*states)return;
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> arena;pipe.InitBuffer(arena,145*1024);
    auto input=arena.Get<float>(),packed=arena.GetWithOffset<float>(8192,64*1024);
    auto indices=arena.GetWithOffset<int32_t>(8192,96*1024);
    auto bf=arena.GetWithOffset<bfloat16_t>(8192,128*1024);
    auto base=arena.GetWithOffset<int32_t>(128,144*1024);
    for(uint32_t task=worker;task<2*states;task+=2*ActiveAic) {
        const uint32_t state=task/2,lane=task%2;
        AscendC::GlobalTensor<float> source;source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initial)+uint64_t(state)*16384);
        AscendC::GlobalTensor<bfloat16_t> destination;destination.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cache)+uint64_t(state)*16384+lane*8192);
        if(valueFirst) {
            AscendC::DataCopy(input,source,16384);
            // Gather offsets are bytes, including the within-row column.
            for(uint32_t i=0;i<128;++i)base.SetValue(i,int32_t(i*128*sizeof(float)));
            AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
            for(uint32_t row=0;row<64;++row)AscendC::Adds(indices[row*128],base,int32_t((lane*64+row)*sizeof(float)),128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::PipeBarrier<PIPE_V>();AscendC::Gather(packed,input,indices.ReinterpretCast<uint32_t>(),0,8192);
            AscendC::PipeBarrier<PIPE_V>();AscendC::Cast(bf,packed,AscendC::RoundMode::CAST_RINT,8192);
        } else {
            AscendC::DataCopy(input,source[lane*8192],8192);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(bf,input,AscendC::RoundMode::CAST_RINT,8192);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(destination,bf,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}
template<uint32_t Columns>
__aicore__ inline void LoadSeedHalf(AscendC::LocalTensor<bfloat16_t> output,GM_ADDR seed,
    uint32_t sequence,uint32_t heads,uint32_t head,uint32_t band,uint32_t lane) {
    AscendC::GlobalTensor<bfloat16_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(seed)+(uint64_t(sequence)*heads+head)*16384+lane*8192+band*Columns);
    AscendC::DataCopyParams copy{64,uint16_t(Columns/16),uint16_t((128-Columns)/16),0};
    AscendC::DataCopy(output,source,copy);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
}
template<uint32_t ActiveAic>
__aicore__ inline void TransposeFinal(GM_ADDR canonical,GM_ADDR final,uint32_t states) {
    const uint32_t worker=AscendC::GetBlockIdx();if(worker>=2*states)return;
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> arena;pipe.InitBuffer(arena,129*1024);
    auto input=arena.Get<float>(),output=arena.GetWithOffset<float>(8192,64*1024);
    auto indices=arena.GetWithOffset<int32_t>(8192,96*1024),base=arena.GetWithOffset<int32_t>(128,128*1024);
    for(uint32_t task=worker;task<2*states;task+=2*ActiveAic) {
        const uint32_t state=task/2,lane=task%2;
        AscendC::GlobalTensor<float> source,destination;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(canonical)+uint64_t(state)*16384);
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final)+uint64_t(state)*16384+lane*8192);
        AscendC::DataCopy(input,source,16384);
        for(uint32_t i=0;i<128;++i)base.SetValue(i,int32_t(i*128*sizeof(float)));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        for(uint32_t row=0;row<64;++row)AscendC::Adds(indices[row*128],base,int32_t((lane*64+row)*sizeof(float)),128);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::PipeBarrier<PIPE_V>();AscendC::Gather(output,input,indices.ReinterpretCast<uint32_t>(),0,8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(destination,output,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}
} // namespace FlashKdaC32StateIO
#endif
#endif

// ==========================================================================
// Normalization
// ==========================================================================
namespace KdaForward::Arch22::Chunk32 {
// S0 one-AIV half: normalize 16 BF16 rows of width 128 into FP32. Keep the
// FP32 result until BuildCenteredScoreFactors16 casts its final factors.
// This follows Arch22 Prepare's pairwise 128->64 sum and WholeReduceSum API
// pattern, but deliberately omits its intermediate BF16 cast.
// Raw, normalized, squares, rstd, ones, and blocks must not overlap.
__aicore__ inline void NormalizeQkRows16(
    AscendC::LocalTensor<float> normalized,
    AscendC::LocalTensor<bfloat16_t> raw,
    AscendC::LocalTensor<float> squares,
    AscendC::LocalTensor<float> rstd,
    AscendC::LocalTensor<float> ones,
    AscendC::LocalTensor<float> blocks,
    float epsilon)
{
    constexpr uint32_t rows = Chunk / 2;
    constexpr uint32_t elems = rows * KeyDim;
    AscendC::Cast(normalized, raw, AscendC::RoundMode::CAST_NONE, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(squares, normalized, normalized, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BinaryRepeatParams pairs{1, 1, 1, 16, 16, 16};
    AscendC::Add(squares, squares, squares[64], 64, rows, pairs);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(rstd, squares, 64, rows, 1, 1, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(rstd, rstd, epsilon, rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sqrt(rstd, rstd, rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(ones, 1.0F, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(rstd, ones, rstd, rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(blocks, rstd, 2, {1, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BinaryRepeatParams scale{1, 1, 0, 16, 16, 1};
    AscendC::Mul(normalized, normalized, blocks, 64, rows, scale);
    AscendC::Mul(normalized[64], normalized[64], blocks, 64, rows, scale);
    AscendC::PipeBarrier<PIPE_V>();
}

// Q then K, sixteen rows each, in adjacent raw/output ranges. Every row
// retains the exact 128->64 pairwise tree and existing scalar operations.
__aicore__ inline void NormalizeQkRows32(
    AscendC::LocalTensor<float> normalized,
    AscendC::LocalTensor<bfloat16_t> raw,
    AscendC::LocalTensor<float> squares,
    AscendC::LocalTensor<float> rstd,
    AscendC::LocalTensor<float> ones,
    AscendC::LocalTensor<float> blocks,
    float epsilon)
{
    constexpr uint32_t rows=32,elems=rows*KeyDim;
    AscendC::Cast(normalized,raw,AscendC::RoundMode::CAST_NONE,elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(squares,normalized,normalized,elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BinaryRepeatParams pairs{1,1,1,16,16,16};
    AscendC::Add(squares,squares,squares[64],64,rows,pairs);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(rstd,squares,64,rows,1,1,16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(rstd,rstd,epsilon,rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sqrt(rstd,rstd,rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(ones,1.0F,64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(rstd,ones,rstd,rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(blocks,rstd,4,{1,8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BinaryRepeatParams scale{1,1,0,16,16,1};
    AscendC::Mul(normalized,normalized,blocks,64,rows,scale);
    AscendC::Mul(normalized[64],normalized[64],blocks,64,rows,scale);
    AscendC::PipeBarrier<PIPE_V>();
}
} // namespace KdaForward::Arch22::Chunk32


// ==========================================================================
// Gate
// ==========================================================================
#ifndef KDA_C32_GATE_INPUT_BATCH
#define KDA_C32_GATE_INPUT_BATCH false
#endif
#ifndef KDA_C32_GATE_PREFIX_REPEAT_SCAN
#define KDA_C32_GATE_PREFIX_REPEAT_SCAN false
#endif

namespace KdaForward::Arch22::Chunk32 {
// S0 safe-gate activation and one complete 32-row prefix for one value head.
// Each AIV may independently call this on its own full gate copy. The caller
// loads rawGate[32,128], dtBias[128], aLog[8] and owns the metadata lifetime.
// Output stays in natural-log units for BuildCenteredScoreFactors16; only its
// own 16-row half and row 31 need remain live during factor construction.
// Gate and scratch are disjoint 16 KiB FP32 buffers. aLog is 32B aligned.
__aicore__ inline void ActivateSafeGatePrefix32(
    AscendC::LocalTensor<float> gate,
    AscendC::LocalTensor<float> dtBias,
    AscendC::LocalTensor<float> aLog,
    AscendC::LocalTensor<float> scratch,
    float lowerBound,
    bool hasDtBias,uint32_t validRows=Chunk)
{
    constexpr uint32_t count = Chunk * KeyDim;
    AscendC::Exp(aLog, aLog, 1);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    const float eig = aLog.GetValue(0);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    if (hasDtBias) {
        if constexpr(KDA_C32_GATE_INPUT_BATCH) {
            AscendC::Add(gate,gate,dtBias,64,Chunk,{1,1,1,16,16,0});
            AscendC::Add(gate[64],gate[64],dtBias[64],64,Chunk,{1,1,1,16,16,0});
        } else {
        for (uint32_t row = 0; row < Chunk; ++row) {
            AscendC::Add(gate[row * KeyDim], gate[row * KeyDim], dtBias, KeyDim);
        }
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::Muls(scratch, gate, -eig, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(scratch, scratch, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(scratch, scratch, 1.0F, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(gate, lowerBound, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(gate, gate, scratch, count);
    AscendC::PipeBarrier<PIPE_V>();
    // Padded rows are not tokens: zero log-decay before the prefix scan.
    // Mask after activation so arbitrary finite A_log/dt_bias cannot turn
    // a raw padding sentinel into a non-neutral state transition.
    if(validRows<Chunk) {
        AscendC::Duplicate(gate[validRows*KeyDim],0.0F,(Chunk-validRows)*KeyDim);
        AscendC::PipeBarrier<PIPE_V>();
    }
    if constexpr(KDA_C32_GATE_PREFIX_REPEAT_SCAN) {
        // Separate complete source/destination buffers at every level.
        // Each repeat covers 64 contiguous FP32 values (one half row).
        for(uint32_t level=0;level<5;++level) {
            const uint32_t step=1U<<level;
            auto src=(level&1U)?scratch:gate;
            auto dst=(level&1U)?gate:scratch;
            AscendC::Copy(dst.ReinterpretCast<uint32_t>(),src.ReinterpretCast<uint32_t>(),uint64_t(64),uint8_t(2*step),{1,1,8,8});
            AscendC::Add(dst[step*KeyDim],src[step*KeyDim],src,uint64_t(64),uint8_t(2*(Chunk-step)),{1,1,1,8,8,8});
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Copy(gate.ReinterpretCast<uint32_t>(),scratch.ReinterpretCast<uint32_t>(),uint64_t(64),uint8_t(64),{1,1,8,8});
        AscendC::PipeBarrier<PIPE_V>();
    } else for (uint32_t row = 1; row < Chunk; ++row) {
        AscendC::Add(gate[row * KeyDim], gate[row * KeyDim],
                     gate[(row - 1) * KeyDim], KeyDim);
        AscendC::PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void BuildGateMetadata32(
    AscendC::LocalTensor<float> lastPrefix,
    AscendC::LocalTensor<float> anchor,
    AscendC::LocalTensor<float> gamma,
    AscendC::LocalTensor<float> fullPrefix)
{
    AscendC::Adds(lastPrefix, fullPrefix[(Chunk - 1) * KeyDim], 0.0F, KeyDim);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(anchor, lastPrefix, 0.5F, KeyDim);
    AscendC::Exp(gamma, lastPrefix, KeyDim);
    AscendC::PipeBarrier<PIPE_V>();
}

// S0 beta metadata: sigmoid(rawBeta) in FP32, shared by the S2 and S4
// consumers. The caller keeps the result live through both consumers.
__aicore__ inline void ActivateBeta32(
    AscendC::LocalTensor<float> beta,
    AscendC::LocalTensor<float> scratch)
{
    AscendC::Muls(scratch, beta, -1.0F, Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(scratch, scratch, Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(scratch, scratch, 1.0F, Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(beta, 1.0F, Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(beta, beta, scratch, Chunk);
    AscendC::PipeBarrier<PIPE_V>();
}
} // namespace KdaForward::Arch22::Chunk32


// ==========================================================================
// Factors
// ==========================================================================
#ifndef KDA_C32_FACTOR_SUB_BATCH
#define KDA_C32_FACTOR_SUB_BATCH false
#endif

namespace KdaForward::Arch22::Chunk32 {
// S0's factor construction for one AIV's 16 consecutive rows. q and k have
// already passed the operator's normalization in FP32; prefix is the cumulative gate
// in natural-log units. lastPrefix is row 31 and anchor=lastPrefix/2, both
// replicated in this AIV's UB. The caller owns input loading, normalization,
// gate activation/cumsum, beta/gamma, and the GM handoff.
struct ScoreFactors16 {
    AscendC::LocalTensor<bfloat16_t> qScore;
    AscendC::LocalTensor<bfloat16_t> kScorePlus;
    AscendC::LocalTensor<bfloat16_t> kScoreMinus;
    AscendC::LocalTensor<bfloat16_t> qPlus;
    AscendC::LocalTensor<bfloat16_t> kPlus;
    AscendC::LocalTensor<bfloat16_t> kResidual;
};

template<bool Reverse> __aicore__ inline void RowVectorSub16(
    const AscendC::LocalTensor<float> dst,
    const AscendC::LocalTensor<float> matrix,
    const AscendC::LocalTensor<float> vector)
{
    if constexpr (KDA_C32_FACTOR_SUB_BATCH) {
        AscendC::BinaryRepeatParams p{1,1,1,16,
            static_cast<uint8_t>(Reverse ? 0 : 16),
            static_cast<uint8_t>(Reverse ? 16 : 0)};
        if constexpr (Reverse) {
            AscendC::Sub(dst,vector,matrix,64,16,p);
            AscendC::Sub(dst[64],vector[64],matrix[64],64,16,p);
        } else {
            AscendC::Sub(dst,matrix,vector,64,16,p);
            AscendC::Sub(dst[64],matrix[64],vector[64],64,16,p);
        }
    } else {
        for(uint32_t row=0;row<16;++row) {
            if constexpr (Reverse) AscendC::Sub(dst[row*KeyDim],vector,matrix[row*KeyDim],KeyDim);
            else AscendC::Sub(dst[row*KeyDim],matrix[row*KeyDim],vector,KeyDim);
        }
    }
}

// The two FP32 scratch tensors each contain 16x128 elements. Every call to
// Exp sees an exponent in [-80,80] when gate increments are in [-5,0] and
// the chunk contains 32 tokens. All sources/destinations must be disjoint.
__aicore__ inline void BuildCenteredScoreFactors16(
    const AscendC::LocalTensor<float> q,
    const AscendC::LocalTensor<float> k,
    const AscendC::LocalTensor<float> prefix,
    const AscendC::LocalTensor<float> lastPrefix,
    const AscendC::LocalTensor<float> anchor,
    const ScoreFactors16 &out,
    const AscendC::LocalTensor<float> exponent,
    const AscendC::LocalTensor<float> product,
    float scale)
{
    constexpr uint32_t rows = Chunk / 2;
    constexpr uint32_t elems = rows * KeyDim;
    RowVectorSub16<false>(exponent,prefix,anchor);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, q, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(product, product, scale, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.qScore, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
    // kScorePlus uses the same centered exponent as qScore. Keep exponent
    // live until both FP32 products have been rounded to BF16.
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kScorePlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Adds(exponent, prefix, 0.0F, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, q, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(product, product, scale, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.qPlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
    // kPlus uses the same uncentered exponent as qPlus.
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kPlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();

    RowVectorSub16<true>(exponent,prefix,anchor);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kScoreMinus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();

    RowVectorSub16<true>(exponent,prefix,lastPrefix);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kResidual, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
}

// Experimental P/C path: publish the three S1 operands before generating
// projection factors. The established the chunk controller path keeps the function above.
__aicore__ inline void BuildScoreOperandsFirst16(
    const AscendC::LocalTensor<float> q,
    const AscendC::LocalTensor<float> k,
    const AscendC::LocalTensor<float> prefix,
    const AscendC::LocalTensor<float> anchor,
    const ScoreFactors16 &out,
    const AscendC::LocalTensor<float> exponent,
    const AscendC::LocalTensor<float> product,
    float scale)
{
    constexpr uint32_t elems = (Chunk / 2) * KeyDim;
    RowVectorSub16<false>(exponent,prefix,anchor);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, q, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(product, product, scale, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.qScore, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kScorePlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
    RowVectorSub16<true>(exponent,prefix,anchor);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kScoreMinus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void BuildProjectionOperandsAfterScore16(
    const AscendC::LocalTensor<float> q,
    const AscendC::LocalTensor<float> k,
    const AscendC::LocalTensor<float> prefix,
    const AscendC::LocalTensor<float> lastPrefix,
    const ScoreFactors16 &out,
    const AscendC::LocalTensor<float> exponent,
    const AscendC::LocalTensor<float> product,
    float scale)
{
    constexpr uint32_t elems = (Chunk / 2) * KeyDim;
    AscendC::Adds(exponent, prefix, 0.0F, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, q, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(product, product, scale, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.qPlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kPlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
    RowVectorSub16<true>(exponent,prefix,lastPrefix);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kResidual, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
}
} // namespace KdaForward::Arch22::Chunk32


// ==========================================================================
// Prepare
// ==========================================================================
#ifndef KDA_C32_PREPARE_QK_BATCH
#define KDA_C32_PREPARE_QK_BATCH false
#endif

#ifndef KDA_C32_SCORE_ORDER
#define KDA_C32_SCORE_ORDER 0
#endif
#ifndef KDA_NATIVE_GATE_PREINDEX
#define KDA_NATIVE_GATE_PREINDEX false
#endif

namespace KdaForward::Arch22::Chunk32 {
static_assert(KDA_C32_SCORE_ORDER>=0 && KDA_C32_SCORE_ORDER<=2);

// The complete prefix for the next chunk is independent of the current
// score, solve, state and D. Keep it above the 68 KiB Work slot used by
// S2/S4/S7 so it survives those stages without a GM round trip.
__aicore__ inline void PrepareGatePrefix32(
    AscendC::TBuf<AscendC::TPosition::VECCALC> &ub,
    AscendC::GlobalTensor<float> g,
    AscendC::GlobalTensor<float> betaInput,
    AscendC::GlobalTensor<float> aLogInput,
    AscendC::GlobalTensor<float> dtBiasInput,
    uint32_t token, uint32_t head, uint32_t heads,
    uint32_t bank, float lowerBound)
{
    constexpr uint32_t W = WorkUb;
    auto gate = ub.GetWithOffset<float>(Chunk * KeyDim, W + 116 * KiB);
    auto gateScratch = ub.GetWithOffset<float>(Chunk * KeyDim, W + 16 * KiB);
    auto dtBias = ub.GetWithOffset<float>(KeyDim, W + 101 * KiB);
    auto aLog = ub.GetWithOffset<float>(8, W + 101 * KiB + 512);
    auto betaScratch = ub.GetWithOffset<float>(Chunk, W + 101 * KiB + 544);
    auto betaRaw = ub.GetWithOffset<float>(Chunk * 8, W + 102 * KiB);
    const uint32_t metaOffset = MetadataUb + bank * 2 * KiB;
    auto beta = ub.GetWithOffset<float>(Chunk, metaOffset);
    auto gamma = ub.GetWithOffset<float>(KeyDim, metaOffset + 128);
    auto last = ub.GetWithOffset<float>(KeyDim, metaOffset + 640);
    auto anchor = ub.GetWithOffset<float>(KeyDim, metaOffset + 1152);
    AscendC::DataCopy(betaRaw, betaInput[uint64_t(token) * heads],Chunk * heads);
    AscendC::DataCopyParams gateRows{
        static_cast<uint16_t>(Chunk),16,
        static_cast<uint16_t>((heads-1)*16),0};
    AscendC::DataCopy(gate,g[(uint64_t(token)*heads+head)*KeyDim],gateRows);
    AscendC::DataCopy(dtBias, dtBiasInput[head * KeyDim], KeyDim);
    aLog.SetValue(0, aLogInput.GetValue(head));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    auto betaIndices=ub.GetWithOffset<uint32_t>(Chunk,KDA_NATIVE_GATE_PREINDEX?UbBytes+8*KiB:W+16*KiB);
    if constexpr(KDA_C32_GATE_INPUT_BATCH) {
        // gateScratch is not live until activation below. Retire Gather
        // before that scratch alias is written by gate activation.
        if constexpr(!KDA_NATIVE_GATE_PREINDEX)for(uint32_t row=0;row<Chunk;++row)
            betaIndices.SetValue(row,(row*heads+head)*sizeof(float));
    } else {
        for (uint32_t row = 0; row < Chunk; ++row)
            beta.SetValue(row,betaRaw.GetValue(row * heads + head));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    if constexpr(KDA_C32_GATE_INPUT_BATCH) {
        AscendC::Gather(beta,betaRaw,betaIndices,0,Chunk);
        AscendC::PipeBarrier<PIPE_V>();
    }
    ActivateSafeGatePrefix32(gate, dtBias, aLog, gateScratch,
                             lowerBound, true);
    BuildGateMetadata32(last, anchor, gamma, gate);
    ActivateBeta32(beta, betaScratch);
}

// One of the two AIV lanes of S0. Input q/k/g is BSND, beta is [T,H],
// aLog is [H], and dtBias is [H,128]. Both lanes intentionally read all 32
// gate rows so each has a complete prefix and gamma; Q/K rows are split 16/16.
// Output P consists of six 32x128 BF16 ND matrices in a shared GM record.
// AIV0/1 write disjoint 16-row halves, then the caller signals AIC only after
// the final MTE3 transfer has retired. This stage consumes no state.
template <bool GatePrepared = false, bool PublishScoreEarly = false,
          bool SignalScoreReady = true, uint32_t ScoreOnly = 0>
__aicore__ inline void PrepareFactors32(
    AscendC::TBuf<AscendC::TPosition::VECCALC> &ub,
    AscendC::GlobalTensor<bfloat16_t> q,
    AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,
    AscendC::GlobalTensor<float> betaInput,
    AscendC::GlobalTensor<float> aLogInput,
    AscendC::GlobalTensor<float> dtBiasInput,
    AscendC::GlobalTensor<bfloat16_t> record,
    uint32_t token, uint32_t head, uint32_t heads,
    uint32_t lane, uint32_t bank, float scale, float lowerBound,
    uint32_t scoreReadyFlag = 0
    )
{
    constexpr uint32_t W = WorkUb;
    auto gate = ub.GetWithOffset<float>(Chunk * KeyDim, W + 116 * KiB);
    auto qNorm = ub.GetWithOffset<float>((KDA_C32_PREPARE_QK_BATCH ? Chunk : Chunk/2)*KeyDim, W + 32 * KiB);
    auto kNorm = ub.GetWithOffset<float>((Chunk / 2) * KeyDim, W + 40 * KiB);
    ScoreFactors16 factors{
        ub.GetWithOffset<bfloat16_t>(2048, W + 48 * KiB),
        ub.GetWithOffset<bfloat16_t>(2048, W + 52 * KiB),
        ub.GetWithOffset<bfloat16_t>(2048, W + 56 * KiB),
        ub.GetWithOffset<bfloat16_t>(2048, W + 60 * KiB),
        ub.GetWithOffset<bfloat16_t>(2048, W + 64 * KiB),
        ub.GetWithOffset<bfloat16_t>(2048, W + 68 * KiB),
    };
    auto exponent = ub.GetWithOffset<float>(2048, W + 72 * KiB);
    auto product = ub.GetWithOffset<float>(2048, W + 80 * KiB);
    auto raw = ub.GetWithOffset<bfloat16_t>(KDA_C32_PREPARE_QK_BATCH ? 4096 : 2048, W + 88 * KiB);
    auto squares = ub.GetWithOffset<float>(KDA_C32_PREPARE_QK_BATCH ? 4096 : 2048,
        W + (KDA_C32_PREPARE_QK_BATCH ? 0 : 92*KiB));
    auto rstd = ub.GetWithOffset<float>(64, W + 100 * KiB);
    auto ones = ub.GetWithOffset<float>(64, W + 100 * KiB + 256);
    auto blocks = ub.GetWithOffset<float>(KDA_C32_PREPARE_QK_BATCH ? 256 : 128, W + 100 * KiB + 512);
    const uint32_t metaOffset = MetadataUb + bank * 2 * KiB;
    auto last = ub.GetWithOffset<float>(KeyDim, metaOffset + 640);
    auto anchor = ub.GetWithOffset<float>(KeyDim, metaOffset + 1152);
    if constexpr (!GatePrepared) {
        PrepareGatePrefix32(ub,g,betaInput,aLogInput,dtBiasInput,
                            token,head,heads,bank,lowerBound);
    }

    // A BF16 head row is 8 x 32 B; retain 16 consecutive token rows in UB.
    AscendC::DataCopyParams qkRows{
        static_cast<uint16_t>(Chunk/2),8,
        static_cast<uint16_t>((heads-1)*8),0};
    uint64_t qkOffset=(uint64_t(token+lane*16)*heads+head)*KeyDim;
    AscendC::DataCopy(raw,q[qkOffset],qkRows);
    if constexpr (KDA_C32_PREPARE_QK_BATCH) {
        // Distinct adjacent raw tiles: no Vector->MTE2 release edge between
        // Q and K. Neither source is read until both DMA operations retire.
        auto rawK=ub.GetWithOffset<bfloat16_t>(2048,W+92*KiB);
        AscendC::DataCopy(rawK,k[qkOffset],qkRows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        NormalizeQkRows32(qNorm,raw,squares,rstd,ones,blocks,1.0e-6F);
    } else {
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    NormalizeQkRows16(qNorm, raw, squares, rstd, ones, blocks, 1.0e-6F);
    // The next GM->UB transfer reuses raw. PIPE_V alone does not prevent
    // MTE2 from overwriting Q before the last vector read has retired.
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::DataCopy(raw,k[qkOffset],qkRows);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    NormalizeQkRows16(kNorm, raw, squares, rstd, ones, blocks, 1.0e-6F);
    }

    constexpr uint32_t half = PHalfBytes / sizeof(bfloat16_t);
    if constexpr (PublishScoreEarly) {
        BuildScoreOperandsFirst16(qNorm, kNorm,
            gate[lane * 16 * KeyDim], anchor, factors, exponent, product, scale);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[(QscoreP / 2) + lane * half], factors.qScore, half);
        AscendC::DataCopy(record[(KscorePlusP / 2) + lane * half], factors.kScorePlus, half);
        AscendC::DataCopy(record[(KscoreMinusP / 2) + lane * half], factors.kScoreMinus, half);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        if constexpr (ScoreOnly==1) {
            auto cq=ub.GetWithOffset<float>(2048,StateUb+lane*16*KiB);
            auto ck=ub.GetWithOffset<float>(2048,StateUb+lane*16*KiB+8*KiB);
            AscendC::Copy(cq.ReinterpretCast<uint32_t>(),qNorm.ReinterpretCast<uint32_t>(),uint64_t(64),uint8_t(32),{1,1,8,8});
            AscendC::Copy(ck.ReinterpretCast<uint32_t>(),kNorm.ReinterpretCast<uint32_t>(),uint64_t(64),uint8_t(32),{1,1,8,8});
            AscendC::PipeBarrier<PIPE_V>();
        }
        if constexpr (SignalScoreReady)
            AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(scoreReadyFlag);
        if constexpr (ScoreOnly!=0) return;
        BuildProjectionOperandsAfterScore16(qNorm, kNorm,
            gate[lane * 16 * KeyDim], last, factors, exponent, product, scale);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[(QplusP / 2) + lane * half], factors.qPlus, half);
        AscendC::DataCopy(record[(KplusP / 2) + lane * half], factors.kPlus, half);
        AscendC::DataCopy(record[(KresP / 2) + lane * half], factors.kResidual, half);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    } else {
        BuildCenteredScoreFactors16(
            qNorm, kNorm, gate[lane * 16 * KeyDim], last, anchor,
            factors, exponent, product, scale);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[(QscoreP / 2) + lane * half], factors.qScore, half);
        AscendC::DataCopy(record[(KscorePlusP / 2) + lane * half], factors.kScorePlus, half);
        AscendC::DataCopy(record[(KscoreMinusP / 2) + lane * half], factors.kScoreMinus, half);
        AscendC::DataCopy(record[(QplusP / 2) + lane * half], factors.qPlus, half);
        AscendC::DataCopy(record[(KplusP / 2) + lane * half], factors.kPlus, half);
        AscendC::DataCopy(record[(KresP / 2) + lane * half], factors.kResidual, half);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}

#if defined(__DAV_C220_VEC__)
template<bool Cached>
__aicore__ inline void G4ProjectHalf(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> record,uint32_t half,uint32_t bank,float scale)
{
    constexpr uint32_t W=WorkUb;
    const uint32_t nq=Cached ? StateUb+half*16*KiB : W+32*KiB;
    auto qn=ub.GetWithOffset<float>(2048,nq);
    auto kn=ub.GetWithOffset<float>(2048,nq+8*KiB);
    ScoreFactors16 f{
        ub.GetWithOffset<bfloat16_t>(2048,W+48*KiB),ub.GetWithOffset<bfloat16_t>(2048,W+52*KiB),
        ub.GetWithOffset<bfloat16_t>(2048,W+56*KiB),ub.GetWithOffset<bfloat16_t>(2048,W+60*KiB),
        ub.GetWithOffset<bfloat16_t>(2048,W+64*KiB),ub.GetWithOffset<bfloat16_t>(2048,W+68*KiB)};
    auto gate=ub.GetWithOffset<float>(4096,W+116*KiB);
    auto last=ub.GetWithOffset<float>(128,MetadataUb+bank*2*KiB+640);
    auto ex=ub.GetWithOffset<float>(2048,W+72*KiB),prod=ub.GetWithOffset<float>(2048,W+80*KiB);
    BuildProjectionOperandsAfterScore16(qn,kn,gate[half*2048],last,f,ex,prod,scale);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[QplusP/2+half*2048],f.qPlus,2048);
    AscendC::DataCopy(record[KplusP/2+half*2048],f.kPlus,2048);
    AscendC::DataCopy(record[KresP/2+half*2048],f.kResidual,2048);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}
#endif

} // namespace KdaForward::Arch22::Chunk32


// ==========================================================================
// Inverse
// ==========================================================================
namespace KdaForward::Arch22::Chunk32 {
// S2 candidate for one AIV. The caller supplies a full 32x32 FP32 matrix
// initialized to I and a column-major matrix containing -L (strict lower
// triangle; diagonal and upper entries are ignored). Scratch is one 32x8
// table of all 31 broadcast columns. Each update reads row k directly from
// inverse and writes only rows greater than k, so the source and destination
// ranges are disjoint. The caller retains the unused row-copy slot for now.
//
// This uses the DAV_2201 Vector API pattern already used by Arch22 Prepare's
// LeafInverse32. The caller still owns score packing, beta mask, BF16 cast,
// GM handoff, and the single-owner READY protocol.
__aicore__ inline void InvertUnitLower32(
    AscendC::LocalTensor<float> inverse,
    AscendC::LocalTensor<float> negativeLowerByColumn,
    AscendC::LocalTensor<float> coefficients,
    AscendC::LocalTensor<float> rowCopy)
{
    for (uint32_t k = 0; k + 1 < Chunk; ++k) {
        // All 31 columns were broadcast before the dependency chain. This
        // avoids a Brcb and a Vector barrier for each inverse step.
        const uint32_t first = k + 1;
        const uint32_t remaining = Chunk - first;
        AscendC::BinaryRepeatParams update{1, 1, 0, 4, 0, 1};
        AscendC::MulAddDst(inverse[first * Chunk], inverse[k * Chunk],
                             coefficients[k * Chunk * 8 + first * 8], Chunk, remaining, update);
        AscendC::PipeBarrier<PIPE_V>();
    }
}
} // namespace KdaForward::Arch22::Chunk32


// ==========================================================================
// Solve
// ==========================================================================
#ifndef KDA_C32_SOLVE_PACK_BATCH
#define KDA_C32_SOLVE_PACK_BATCH false
#endif

namespace KdaForward::Arch22::Chunk32 {

// S2's single AIV owner receives two 32x32 FP32 ND scores: B followed by
// Araw. S1 writes only three 16x16 tiles per score, so the upper-right tile
// is uninitialized. This routine never reads any score above the diagonal.
// It materializes -L in column-major order with one batched Gather, creates
// the identity without an external initialization launch, and casts M/A to
// BF16 only after the FP32 inverse is complete. The caller owns all DMA and
// the one-owner READY protocol; tensors must have disjoint physical storage.
__aicore__ inline void SolveScore32(
    AscendC::LocalTensor<float> score,
    AscendC::LocalTensor<float> beta,
    AscendC::LocalTensor<float> inverse,
    AscendC::LocalTensor<float> negativeLowerByColumn,
    AscendC::LocalTensor<float> coefficients,
    AscendC::LocalTensor<float> rowCopy,
    AscendC::LocalTensor<int32_t> baseIndex,
    AscendC::LocalTensor<int32_t> gatherIndex,
    AscendC::LocalTensor<float> gathered,
    AscendC::LocalTensor<float> negativeBeta,
    AscendC::LocalTensor<bfloat16_t> mOut,
    AscendC::LocalTensor<bfloat16_t> aOut)
{
    // S1's GM writes and both GM->UB reads must retire before scalar reads.
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Duplicate(inverse,0.0F,Chunk*Chunk);
    AscendC::Muls(negativeBeta,beta,-1.0F,Chunk);
    for (uint32_t row=0;row+1<Chunk;++row) {
        // Gather reads the entire first score matrix, so initialize its
        // unused strict upper triangle before the batched transfer.
        uint64_t upperMask[2]={0xffffffffULL & ~((uint64_t(1)<<(row+1))-1),0};
        if constexpr (KDA_C32_SOLVE_PACK_BATCH) {
            // Same row mask in B and Araw, separated by 128 32-byte blocks.
            AscendC::Duplicate(score[row*Chunk],0.0F,upperMask,2,1,128);
        } else {
            AscendC::Duplicate(score[row*Chunk],0.0F,upperMask,1,1,1);
            AscendC::Duplicate(score[Chunk*Chunk+row*Chunk],0.0F,upperMask,1,1,1);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for (uint32_t row=0;row<Chunk;++row) {
        inverse.SetValue(row*Chunk+row,1.0F);
        // Gather consumes byte offsets. The 32 row bases are expanded into
        // one 32x32 column-major offset table below.
        baseIndex.SetValue(row,static_cast<int32_t>(row*Chunk*sizeof(float)));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    for (uint32_t col=0;col<Chunk;++col)
        AscendC::Adds(gatherIndex[col*Chunk],baseIndex,
                      static_cast<int32_t>(col*sizeof(float)),Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Gather(gathered,score,gatherIndex.ReinterpretCast<uint32_t>(),0,Chunk*Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (KDA_C32_SOLVE_PACK_BATCH) {
        // Each repeat processes one contiguous column of the transposed B.
        // negativeBeta is shared; the FP32 multiply operands/order are unchanged.
        AscendC::Mul(negativeLowerByColumn,gathered,negativeBeta,Chunk,Chunk,
                     {1,1,1,4,4,0});
    } else {
        for (uint32_t col=0;col<Chunk;++col)
            AscendC::Mul(negativeLowerByColumn[col*Chunk],gathered[col*Chunk],negativeBeta,Chunk);
    }
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t col=0;col<Chunk;++col) {
        // A row r contributes only when r > col.
        uint64_t lowerMask[2]={((uint64_t(1)<<(col+1))-1),0};
        AscendC::Duplicate(negativeLowerByColumn[col*Chunk],0.0F,lowerMask,1,1,1);
    }
    AscendC::PipeBarrier<PIPE_V>();
    // Brcb uses four repeats per 32-element column and 31 columns fit the
    // uint8 repeat budget. Its output is 31 disjoint 32x8 coefficient blocks.
    AscendC::Brcb(coefficients,negativeLowerByColumn,4*(Chunk-1),{1,8});
    AscendC::PipeBarrier<PIPE_V>();
    InvertUnitLower32(inverse, negativeLowerByColumn, coefficients, rowCopy);
    AscendC::Cast(mOut, inverse, AscendC::RoundMode::CAST_RINT, Chunk * Chunk);
    AscendC::Cast(aOut, score[Chunk * Chunk], AscendC::RoundMode::CAST_RINT,
                  Chunk * Chunk);
    AscendC::PipeBarrier<PIPE_V>();
}

} // namespace KdaForward::Arch22::Chunk32


// ==========================================================================
// Update
// ==========================================================================
namespace KdaForward::Arch22::Chunk32 {

// S4, one AIV's 16 consecutive tokens. Beta remains FP32 through the
// correction, and Ccorr is rounded to BF16 only at the GM/L1 handoff.
// Inputs/output and scratch must occupy disjoint UB addresses.
template <uint32_t Columns = ValueDim>
__aicore__ inline void CorrectValues16(
    AscendC::LocalTensor<bfloat16_t> values,
    AscendC::LocalTensor<float> d,
    AscendC::LocalTensor<float> beta,
    AscendC::LocalTensor<float> work,
    AscendC::LocalTensor<bfloat16_t> corrected)
{
    constexpr uint32_t count = (Chunk / 2) * Columns;
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Cast(work, values, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(work, work, d, count);
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < Chunk / 2; ++row) {
        const float weight = beta.GetValue(row);
        AscendC::Muls(work[row * Columns], work[row * Columns],
                      weight, Columns);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(corrected, work, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
}

// Quartet V64 consumer: broadcast all 16 FP32 beta scalars once, then
// multiply their 64-column rows in one strided Vector instruction. The
// correction still rounds to BF16 at the original Ccorr handoff.
__aicore__ inline void CorrectValues16Batch64(
    AscendC::LocalTensor<bfloat16_t> values,
    AscendC::LocalTensor<float> d,
    AscendC::LocalTensor<float> beta,
    AscendC::LocalTensor<float> work,
    AscendC::LocalTensor<float> rowScale,
    AscendC::LocalTensor<bfloat16_t> corrected)
{
    constexpr uint32_t count = (Chunk / 2) * 64;
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Cast(work, values, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(work, work, d, count);
    AscendC::Brcb(rowScale, beta, (Chunk / 2) / 8, {1, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(work, work, rowScale, 64, Chunk / 2,
                 {1, 1, 0, 8, 8, 1});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(corrected, work, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
}

// Full V128 consumer: one beta broadcast, then two disjoint 64-column
// strided multiplies. The FP32 correction and BF16 handoff are unchanged.
__aicore__ inline void CorrectValues16Batch128(
    AscendC::LocalTensor<bfloat16_t> values,
    AscendC::LocalTensor<float> d,
    AscendC::LocalTensor<float> beta,
    AscendC::LocalTensor<float> work,
    AscendC::LocalTensor<float> rowScale,
    AscendC::LocalTensor<bfloat16_t> corrected)
{
    constexpr uint32_t count = (Chunk / 2) * ValueDim;
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Cast(work, values, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(work, work, d, count);
    AscendC::Brcb(rowScale, beta, (Chunk / 2) / 8, {1, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(work, work, rowScale, 64, Chunk / 2,
                 {1, 1, 0, 16, 16, 1});
    AscendC::Mul(work[64], work[64], rowScale, 64, Chunk / 2,
                 {1, 1, 0, 16, 16, 1});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(corrected, work, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
}

// Independent old-state scaling; metadata and prior state must already be ready.
// No Delta wait here. Keep Cast -> Mul and Add -> BF16 as distinct instructions.
template <uint32_t Columns = ValueDim>
__aicore__ inline void PrepareScaledState64(
    AscendC::LocalTensor<bfloat16_t> oldState, AscendC::LocalTensor<float> gamma,
    AscendC::LocalTensor<float> work, AscendC::LocalTensor<float> rowScale)
{
    constexpr uint32_t rows=KeyDim/2, count=rows*Columns;
    // Brcb makes one 32-byte block per row. The two strided Mul calls cover
    // columns 0..63 and 64..127 without 64 scalar reads or row-sized V calls.
    AscendC::Brcb(rowScale, gamma, rows / 8, {1, 8});
    AscendC::Cast(work, oldState, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (Columns == 64) {
        AscendC::Mul(work, work, rowScale, 64, rows,
                     {1, 1, 0, 8, 8, 1});
    } else {
        static_assert(Columns == 128);
        AscendC::Mul(work, work, rowScale, 64, rows,
                     {1, 1, 0, 16, 16, 1});
        AscendC::Mul(work[64], work[64], rowScale, 64, rows,
                     {1, 1, 0, 16, 16, 1});
    }
    AscendC::PipeBarrier<PIPE_V>();
}
template <uint32_t Columns = ValueDim>
__aicore__ inline void FinishState64(
    AscendC::LocalTensor<float> delta,AscendC::LocalTensor<float> work,
    AscendC::LocalTensor<bfloat16_t> newState)
{
    constexpr uint32_t count=(KeyDim/2)*Columns;
    AscendC::Add(work,work,delta,count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(newState, work, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
}

// S7, one AIV's 64 consecutive key channels. oldState/newState are BF16
// 64x128 double-buffer slots. Delta is kept FP32 until the final state cast.
// The caller performs the complete Delta handoff before this call and only
// publishes newState after its V->MTE3 transfer has retired.
template <uint32_t Columns = ValueDim>
__aicore__ inline void UpdateState64(
    AscendC::LocalTensor<bfloat16_t> oldState,
    AscendC::LocalTensor<float> delta,
    AscendC::LocalTensor<float> gamma,
    AscendC::LocalTensor<float> work,
    AscendC::LocalTensor<float> rowScale,
    AscendC::LocalTensor<bfloat16_t> newState)
{
    constexpr uint32_t rows = KeyDim / 2;
    constexpr uint32_t count = rows * Columns;
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    // Brcb makes one 32-byte block per row. The two strided Mul calls cover
    // columns 0..63 and 64..127 without 64 scalar reads or row-sized V calls.
    AscendC::Brcb(rowScale, gamma, rows / 8, {1, 8});
    AscendC::Cast(work, oldState, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (Columns == 64) {
        AscendC::Mul(work, work, rowScale, 64, rows,
                     {1, 1, 0, 8, 8, 1});
    } else {
        static_assert(Columns == 128);
        AscendC::Mul(work, work, rowScale, 64, rows,
                     {1, 1, 0, 16, 16, 1});
        AscendC::Mul(work[64], work[64], rowScale, 64, rows,
                     {1, 1, 0, 16, 16, 1});
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(work,work,delta,count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(newState, work, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
}

} // namespace KdaForward::Arch22::Chunk32


// ==========================================================================
// Producer publication and deferred projection
// ==========================================================================
namespace KdaForward::Arch22::Chunk32 {
#if defined(__DAV_C220_VEC__)
// A producer lane owns both 16-row halves of one chunk. Gate/prefix is
// evaluated once; the two factor halves reuse the existing 16-row UB tiles.
// The other AIV lane supplies the matching local score-ready counter early.
__aicore__ inline void PcPrepareOwnedFactors(
    AscendC::TBuf<AscendC::TPosition::VECCALC> &ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> betaInput,
    AscendC::GlobalTensor<float> aLogInput,
    AscendC::GlobalTensor<float> dtBiasInput,
    AscendC::GlobalTensor<bfloat16_t> record,
    AscendC::GlobalTensor<float> metadata,
    GM_ADDR flagBase,uint32_t aivCount,uint32_t producerIndex,
    uint32_t slot,uint32_t token,uint32_t head,uint32_t heads,
    uint32_t bank,uint32_t factorEpoch,uint32_t scoreReadyFlag,
    float scale,float lowerBound
    )
{
    PrepareGatePrefix32(ub,g,betaInput,aLogInput,dtBiasInput,
                        token,head,heads,bank,lowerBound);
    if constexpr (KDA_C32_SCORE_ORDER!=0) {
        PrepareFactors32<true,true,false,1>(ub,q,k,g,betaInput,aLogInput,dtBiasInput,
            record,token,head,heads,0,bank,scale,lowerBound,scoreReadyFlag);
        PrepareFactors32<true,true,true,(KDA_C32_SCORE_ORDER==2 ? 1U : 2U)>(ub,q,k,g,betaInput,aLogInput,dtBiasInput,
            record,token,head,heads,1,bank,scale,lowerBound,scoreReadyFlag);
        if constexpr (KDA_C32_SCORE_ORDER==1) {
            G4ProjectHalf<true>(ub,record,0,bank,scale);
            G4ProjectHalf<false>(ub,record,1,bank,scale);
        }
    } else {
    PrepareFactors32<true,true,false>(ub,q,k,g,betaInput,aLogInput,
        dtBiasInput,record,token,head,heads,0,bank,scale,lowerBound,
        scoreReadyFlag
        );
    PrepareFactors32<true,true,true>(ub,q,k,g,betaInput,aLogInput,
        dtBiasInput,record,token,head,heads,1,bank,scale,lowerBound,
        scoreReadyFlag
        );
    }
    auto betas=ub.GetWithOffset<float>(Chunk,MetadataUb+bank*2*KiB);
    auto gamma=ub.GetWithOffset<float>(KeyDim,
        MetadataUb+bank*2*KiB+128);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(metadata,betas,Chunk);
    AscendC::DataCopy(metadata[Chunk],gamma,KeyDim);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    if constexpr (KDA_C32_SCORE_ORDER!=2) {
    AscendC::WriteGmBypassDCache<int32_t>(
        PcFactorEpochPtr(flagBase,aivCount,slot,producerIndex),
        int32_t(factorEpoch));
    AscendC::WriteGmBypassDCache<int32_t>(
        PcFactorEpochPtr(flagBase,aivCount,slot,producerIndex^1U),
        int32_t(factorEpoch));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
}

__aicore__ inline void PcG4FinishPending(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> record,GM_ADDR flagBase,uint32_t aivCount,
    uint32_t slot,uint32_t producerIndex,uint32_t bank,uint32_t factorEpoch,float scale)
{
    G4ProjectHalf<true>(ub,record,0,bank,scale);
    G4ProjectHalf<true>(ub,record,1,bank,scale);
    AscendC::WriteGmBypassDCache<int32_t>(
        PcFactorEpochPtr(flagBase,aivCount,slot,producerIndex),
        int32_t(factorEpoch));
    AscendC::WriteGmBypassDCache<int32_t>(
        PcFactorEpochPtr(flagBase,aivCount,slot,producerIndex^1U),
        int32_t(factorEpoch));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif
}


// ==========================================================================
// Unaligned factor input copies
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::NativeTail {
#if defined(__DAV_C220_VEC__)
__aicore__ inline void PrepareGatePrefix32Unaligned(
    AscendC::TBuf<AscendC::TPosition::VECCALC> &ub,
    AscendC::GlobalTensor<float> g,
    AscendC::GlobalTensor<float> betaInput,
    AscendC::GlobalTensor<float> aLogInput,
    AscendC::GlobalTensor<float> dtBiasInput,
    uint32_t token, uint32_t head, uint32_t heads,
    uint32_t bank, float lowerBound,uint32_t validRows=Chunk)
{
    constexpr uint32_t W = WorkUb;
    auto gate = ub.GetWithOffset<float>(Chunk * KeyDim, W + 116 * KiB);
    auto gateScratch = ub.GetWithOffset<float>(Chunk * KeyDim, W + 16 * KiB);
    auto dtBias = ub.GetWithOffset<float>(KeyDim, W + 101 * KiB);
    auto aLog = ub.GetWithOffset<float>(8, W + 101 * KiB + 512);
    auto betaScratch = ub.GetWithOffset<float>(Chunk, W + 101 * KiB + 544);
    auto betaRaw = ub.GetWithOffset<float>(Chunk * 8, W + 102 * KiB);
    const uint32_t metaOffset = MetadataUb + bank * 2 * KiB;
    auto beta = ub.GetWithOffset<float>(Chunk, metaOffset);
    auto gamma = ub.GetWithOffset<float>(KeyDim, metaOffset + 128);
    auto last = ub.GetWithOffset<float>(KeyDim, metaOffset + 640);
    auto anchor = ub.GetWithOffset<float>(KeyDim, metaOffset + 1152);
    AscendC::DataCopyExtParams betaCopy{1,uint32_t(Chunk*heads*sizeof(float)),0,0,0};
    AscendC::DataCopyPadExtParams<float> betaPad{false,0,0,0.0F};
    AscendC::DataCopyPad(betaRaw,betaInput[uint64_t(token)*heads],betaCopy,betaPad);
    AscendC::DataCopyParams gateRows{
        static_cast<uint16_t>(Chunk),16,
        static_cast<uint16_t>((heads-1)*16),0};
    AscendC::DataCopy(gate,g[(uint64_t(token)*heads+head)*KeyDim],gateRows);
    AscendC::DataCopy(dtBias, dtBiasInput[head * KeyDim], KeyDim);
    AscendC::DataCopyExtParams logCopy{1,sizeof(float),0,0,0};
    AscendC::DataCopyPadExtParams<float> logPad{true,0,7,0.0F};
    AscendC::DataCopyPad(aLog,aLogInput[head],logCopy,logPad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    auto betaIndices=ub.GetWithOffset<uint32_t>(Chunk,KDA_NATIVE_GATE_PREINDEX?UbBytes+8*KiB:W+16*KiB);
    if constexpr(KDA_C32_GATE_INPUT_BATCH) {
        // gateScratch is not live until activation below. Retire Gather
        // before that scratch alias is written by gate activation.
        if constexpr(!KDA_NATIVE_GATE_PREINDEX)for(uint32_t row=0;row<Chunk;++row)
            betaIndices.SetValue(row,(row*heads+head)*sizeof(float));
    } else {
        for (uint32_t row = 0; row < Chunk; ++row)
            beta.SetValue(row,betaRaw.GetValue(row * heads + head));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    if constexpr(KDA_C32_GATE_INPUT_BATCH) {
        AscendC::Gather(beta,betaRaw,betaIndices,0,Chunk);
        AscendC::PipeBarrier<PIPE_V>();
    }
    ActivateSafeGatePrefix32(gate, dtBias, aLog, gateScratch,
                             lowerBound, true,validRows);
    BuildGateMetadata32(last, anchor, gamma, gate);
    ActivateBeta32(beta, betaScratch);
}
__aicore__ inline void PcPrepareOwnedFactorsUnaligned(
    AscendC::TBuf<AscendC::TPosition::VECCALC> &ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> betaInput,
    AscendC::GlobalTensor<float> aLogInput,
    AscendC::GlobalTensor<float> dtBiasInput,
    AscendC::GlobalTensor<bfloat16_t> record,
    AscendC::GlobalTensor<float> metadata,
    GM_ADDR flagBase,uint32_t aivCount,uint32_t producerIndex,
    uint32_t slot,uint32_t token,uint32_t head,uint32_t heads,
    uint32_t bank,uint32_t factorEpoch,uint32_t scoreReadyFlag,
    float scale,float lowerBound,uint32_t validRows=Chunk
    )
{
    PrepareGatePrefix32Unaligned(ub,g,betaInput,aLogInput,dtBiasInput,
                        token,head,heads,bank,lowerBound,validRows);
    if constexpr (KDA_C32_SCORE_ORDER!=0) {
        PrepareFactors32<true,true,false,1>(ub,q,k,g,betaInput,aLogInput,dtBiasInput,
            record,token,head,heads,0,bank,scale,lowerBound,scoreReadyFlag);
        PrepareFactors32<true,true,true,(KDA_C32_SCORE_ORDER==2 ? 1U : 2U)>(ub,q,k,g,betaInput,aLogInput,dtBiasInput,
            record,token,head,heads,1,bank,scale,lowerBound,scoreReadyFlag);
        if constexpr (KDA_C32_SCORE_ORDER==1) {
            G4ProjectHalf<true>(ub,record,0,bank,scale);
            G4ProjectHalf<false>(ub,record,1,bank,scale);
        }
    } else {
    PrepareFactors32<true,true,false>(ub,q,k,g,betaInput,aLogInput,
        dtBiasInput,record,token,head,heads,0,bank,scale,lowerBound,
        scoreReadyFlag
        );
    PrepareFactors32<true,true,true>(ub,q,k,g,betaInput,aLogInput,
        dtBiasInput,record,token,head,heads,1,bank,scale,lowerBound,
        scoreReadyFlag
        );
    }
    auto betas=ub.GetWithOffset<float>(Chunk,MetadataUb+bank*2*KiB);
    auto gamma=ub.GetWithOffset<float>(KeyDim,
        MetadataUb+bank*2*KiB+128);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(metadata,betas,Chunk);
    AscendC::DataCopy(metadata[Chunk],gamma,KeyDim);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    if constexpr (KDA_C32_SCORE_ORDER!=2) {
    AscendC::WriteGmBypassDCache<int32_t>(
        PcFactorEpochPtr(flagBase,aivCount,slot,producerIndex),
        int32_t(factorEpoch));
    AscendC::WriteGmBypassDCache<int32_t>(
        PcFactorEpochPtr(flagBase,aivCount,slot,producerIndex^1U),
        int32_t(factorEpoch));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
}
#endif
}


#if FLASH_KDA_C32_ROUTE==6 || FLASH_KDA_C32_ROUTE==7 || FLASH_KDA_C32_ROUTE==13 || FLASH_KDA_C32_ROUTE==14

// ==========================================================================
// H8 variable-length metadata and optional export
// ==========================================================================
#ifndef KDA_NATIVE_VALUE_BANDS
#define KDA_NATIVE_VALUE_BANDS 1
#endif
#ifndef KDA_NATIVE_TRACE
#define KDA_NATIVE_TRACE false
#endif
#ifndef KDA_NATIVE_PACKED_GAMMA
#define KDA_NATIVE_PACKED_GAMMA false
#endif
#ifndef KDA_NATIVE_V_BATCH
#define KDA_NATIVE_V_BATCH false
#endif
#ifndef KDA_NATIVE_MERGED_READY
#define KDA_NATIVE_MERGED_READY false
#endif
#ifndef KDA_NATIVE_PACK_V
#define KDA_NATIVE_PACK_V false
#endif
#ifndef KDA_NATIVE_SINGLE_FREE
#define KDA_NATIVE_SINGLE_FREE false
#endif
namespace KdaForward::Arch22::Chunk32::NativeCuAvRoles {
constexpr uint32_t Tasks=24,ConsumerCount=16,ProducerCount=4,SupplyCount=32;
constexpr uint32_t Bands=KDA_NATIVE_VALUE_BANDS,Columns=128/Bands;
static_assert(Bands==1 && KDA_NATIVE_PACKED_GAMMA && KDA_C32_Y_FULL_FIX);
constexpr uint32_t HeadBytes=PcHeadBytes;
__aicore__ inline uint64_t Scratch(uint32_t h){return uint64_t(Tasks)*HeadBytes;}
__aicore__ inline uint64_t Flags(uint32_t h){return Scratch(h)+uint64_t(ConsumerCount)*RecordBytes;}
__aicore__ inline uint64_t GammaFlags(uint32_t h){return Flags(h)+uint64_t(Tasks)*3648;}
__aicore__ inline uint64_t Identity(uint32_t h){return GammaFlags(h)+uint64_t(Tasks)*512;}
__aicore__ inline __gm__ int32_t* GammaEpoch(GM_ADDR w,uint32_t h,uint32_t head,uint32_t slot){return reinterpret_cast<__gm__ int32_t*>(w+GammaFlags(h)+(head*4+slot)*128);}
struct Config {uint64_t heads,chunks,dual,hasInitial,exportState,reserved;};
__aicore__ inline __gm__ int32_t* DReady(GM_ADDR w,uint32_t consumer){return reinterpret_cast<__gm__ int32_t*>(w+Identity(8)+32*KiB+consumer*128);}
__aicore__ inline __gm__ int32_t* CorrReady(GM_ADDR w,uint32_t consumer){return DReady(w,ConsumerCount+consumer);}

__aicore__ inline void Trace(GM_ADDR workspace,uint32_t heads,uint32_t field,uint64_t value){
    if constexpr(KDA_NATIVE_TRACE)AscendC::WriteGmBypassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t*>(workspace+Identity(heads)+32*KiB+4096+Repair::Group()*1024+field*128),value);
}
__aicore__ inline void VectorTrace(GM_ADDR workspace,uint32_t field,uint64_t value){
    if constexpr(KDA_NATIVE_TRACE)AscendC::WriteGmBypassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t*>(workspace+Identity(8)+32*KiB+4096+(20+Repair::Group()*2+AscendC::GetSubBlockIdx())*1024+field*128),value);
}
#if defined(__DAV_C220_VEC__)
__aicore__ inline void ExportVector(GM_ADDR workspace,GM_ADDR final,uint32_t head){
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,80*KiB);
    auto fp=ub.Get<float>();auto bf=ub.GetWithOffset<bfloat16_t>(8192,64*KiB);
    AscendC::GlobalTensor<bfloat16_t> state;AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final));
    for(uint32_t seq=0;seq<3;++seq){
        const uint32_t consumer=head+(seq==2?0:8);
        state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(8)+consumer*RecordBytes+seq*32*KiB));
        for(uint32_t half=0;half<2;++half){
            AscendC::DataCopy(bf,state[half*8192],8192);AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(fp,bf,AscendC::RoundMode::CAST_NONE,8192);AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(fg[(seq*8+head)*16384+half*8192],fp,8192);AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
}

#endif
