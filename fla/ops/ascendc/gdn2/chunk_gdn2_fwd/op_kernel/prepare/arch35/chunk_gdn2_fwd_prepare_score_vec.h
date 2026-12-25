/** Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause */
#pragma once

#include "kernel_operator.h"
#include "kernel_utils/vector/regbase.hpp"
#include "../chunk_gdn2_fwd_prepare_policy.h"

namespace Gdn2Prepare::Arch35 {

namespace Detail {
using namespace AscendC::MicroAPI;

constexpr CastTrait kScoreBf16Cast = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

__simd_callee__ inline void StoreBf16Row(__ubuf__ bfloat16_t *dst,
    RegTensor<float> &row, MaskReg &mask)
{
    RegTensor<bfloat16_t> packed;
    Cast<bfloat16_t, float, kScoreBf16Cast>(packed, row, mask);
    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst, packed, mask);
}

template <uint16_t Band, bool Tail>
__simd_callee__ inline void UnpackFullScoreBand(__ubuf__ float *raw,
    __ubuf__ bfloat16_t *aqk, __ubuf__ float *lkk, __ubuf__ float *crossBlock,
    float scale, MaskReg &full, MaskReg &lo, MaskReg &hi, uint16_t validRows)
{
    constexpr uint16_t bandRows = Shape::kSubChunkRows;
    constexpr uint16_t columns = Shape::kPrefixRows[Band];
    constexpr uint32_t offset = bandRows * bandRows * Band * (Band + 1);
    // GM relay packs [Q:liveRows*n][K:liveRows*n] in the last live band.
    // Entire inactive bands are not produced by C2. Never read them.
    const uint16_t start = Band * bandRows;
    const uint16_t remaining = validRows > start ? validRows - start : 0;
    const uint16_t liveRows = Tail && remaining < bandRows ? remaining : bandRows;
    for (uint16_t row = 0; row < bandRows; ++row) {
        const uint16_t globalRow = Band * bandRows + row;
        RegTensor<float> qk;
        RegTensor<float> kk;
        RegTensor<float> zero;
        Duplicate(zero, 0.0F, full);
        if (!Tail || row < liveRows) {
            LoadAlign(qk, raw + offset + row * columns);
            LoadAlign(kk, raw + offset + (liveRows + row) * columns);
        } else { qk = zero; kk = zero; }
        uint32_t qkColumns = globalRow + 1;
        uint32_t kkColumns = globalRow;
        MaskReg qkMask = UpdateMask<float>(qkColumns);
        MaskReg kkMask = UpdateMask<float>(kkColumns);
        Muls(qk, qk, scale, qkMask);
        Select(qk, qk, zero, qkMask);
        // Match the basic vector path's Adds(x, 0) when unpacking Lkk.
        Adds(kk, kk, 0.0F, kkMask);
        Select(kk, kk, zero, kkMask);
        StoreBf16Row(aqk + globalRow * 64, qk, full);
        if constexpr (Band < 2) {
            StoreAlign(lkk + globalRow * 64, kk, lo);
        } else {
            StoreAlign(crossBlock + (globalRow - 32) * 32, kk, lo);
            StoreAlign(lkk + globalRow * 64, kk, hi);
        }
    }
}

// Full 64-row panel experiment: P_i=[-D_i^-1 L_i,<i | D_i^-1] for four 16-row leaves.
// Keep original causal Aqk and emit the intermediate P in FP32. No public Akk is omitted.
template <uint16_t Band>
__simd_callee__ inline void UnpackPanelBand(__ubuf__ float *raw,__ubuf__ bfloat16_t *aqk,
    __ubuf__ float *lkk,float scale,MaskReg &full) {
  constexpr uint16_t n=(Band+1)*16, off=256*Band*(Band+1);
  RegTensor<float> zero; Duplicate(zero,0.0f,full);
  for(uint16_t row=0;row<16;++row) {
    const uint16_t r=Band*16+row;
    RegTensor<float> q,k;LoadAlign(q,raw+off+row*n);LoadAlign(k,raw+off+(16+row)*n);
    uint32_t qm=r+1,km=r;MaskReg qmask=UpdateMask<float>(qm),kmask=UpdateMask<float>(km);
    Muls(q,q,scale,qmask);Select(q,q,zero,qmask);Adds(k,k,0.0f,kmask);Select(k,k,zero,kmask);
    StoreBf16Row(aqk+r*64,q,full);StoreAlign(lkk+r*64,k,full);
  }
}
template <uint16_t Band>
__simd_callee__ inline void UnpackPanelBandTail(__ubuf__ float *raw,__ubuf__ bfloat16_t *aqk,
    __ubuf__ float *lkk,float scale,MaskReg &full,uint16_t validRows) {
  constexpr uint16_t n=(Band+1)*16, off=256*Band*(Band+1);
  const uint16_t first=Band*16;
  const uint16_t rem=validRows>first?validRows-first:0;
  const uint16_t live=rem<16?rem:16;
  RegTensor<float> zero; Duplicate(zero,0.0f,full);
  for(uint16_t row=0;row<16;++row) {
    const uint16_t r=Band*16+row;
    RegTensor<float> q,k;
    if(row<live) {LoadAlign(q,raw+off+row*n);LoadAlign(k,raw+off+(live+row)*n);}
    else {q=zero;k=zero;}
    uint32_t qm=r+1,km=r;MaskReg qmask=UpdateMask<float>(qm),kmask=UpdateMask<float>(km);
    Muls(q,q,scale,qmask);Select(q,q,zero,qmask);Adds(k,k,0.0f,kmask);Select(k,k,zero,kmask);
    StoreBf16Row(aqk+r*64,q,full);StoreAlign(lkk+r*64,k,full);
  }
}
// Strict read-after-write of the immediately preceding row uses registers, as in
// the accepted legacy 2x32 routine. Older rows are already visible in UB.
template<uint16_t Block>
__simd_callee__ inline void PanelRowForward(__ubuf__ float *panel,__ubuf__ float *lkk,
    __ubuf__ bfloat16_t *panelBf,uint16_t row,RegTensor<float> &carry,
    RegTensor<float> &one,RegTensor<float> &zero,RegTensor<int32_t> &col,MaskReg &full) {
  constexpr uint16_t start=16*Block;const uint16_t current=start+row;
  RegTensor<float> result;MaskReg diag;CompareScalar<int32_t,AscendC::CMPMODE::EQ>(diag,col,current,full);
  if constexpr(Block==0) {result=zero;} else {
    MaskReg pre;CompareScalar<int32_t,AscendC::CMPMODE::LT>(pre,col,start,full);
    LoadAlign(result,lkk+64*current);Muls(result,result,-1.0f,full);Select(result,result,zero,pre);
  }
  Select(result,one,result,diag);
  for(uint16_t j=0;j+1<row;++j) {
    RegTensor<float> coeff,old;LoadAlign<float,LoadDist::DIST_BRC_B32>(coeff,lkk+64*current+start+j);
    LoadAlign(old,panel+64*(start+j));Mul(old,old,coeff,full);Sub(result,result,old,full);
  }
  if(row>0) {
    RegTensor<float> coeff,product;LoadAlign<float,LoadDist::DIST_BRC_B32>(coeff,lkk+64*current+current-1);
    Mul(product,carry,coeff,full);Sub(result,result,product,full);
  }
  carry=result;StoreAlign(panel+64*current,result,full);StoreBf16Row(panelBf+64*current,result,full);
}
__simd_vf__ inline void InvertOneShortLeaf(__ubuf__ float *raw, __ubuf__ bfloat16_t *aqk,
    __ubuf__ float *lkk, __ubuf__ bfloat16_t *akk, float scale, uint16_t valid) {
    MaskReg full=CreateMask<float,MaskPattern::ALL>();
    RegTensor<float> zero,one,carry; Duplicate(zero,0.0f,full);Duplicate(one,1.0f,full);
    RegTensor<int32_t> col;Arange<int32_t,IndexOrder::INCREASE_ORDER>(col,0);
    for(uint16_t row=0;row<valid;++row) {
        RegTensor<float> q,k;
        LoadAlign(q,raw+16*row);LoadAlign(k,raw+16*(valid+row));
        uint32_t nq=row+1,nk=row;MaskReg qm=UpdateMask<float>(nq),km=UpdateMask<float>(nk);
        Muls(q,q,scale,qm);Select(q,q,zero,qm);Adds(k,k,0.0f,km);Select(k,k,zero,km);
        StoreBf16Row(aqk+64*row,q,full);StoreAlign(lkk+64*row,k,full);
    }
    LocalMemBar<MemType::VEC_STORE,MemType::VEC_LOAD>();
    carry=zero;
    for(uint16_t row=0;row<valid;++row) {
        PanelRowForward<0>(raw,lkk,akk,row,carry,one,zero,col,full);
        LocalMemBar<MemType::VEC_STORE,MemType::VEC_LOAD>();
    }
    for(uint16_t row=valid;row<16;++row) StoreAlign(raw+64*row,zero,full);
}

// Four independent 16x16 diagonal inverses share one FP32 register. All four
// ordered recurrences retain the immediately preceding row through a register.
__simd_callee__ inline void PackedCoefficient(RegTensor<float> &out,__ubuf__ float *lkk,
    uint16_t r,uint16_t j,MaskReg &m16,MaskReg &m32,MaskReg &m48) {
  RegTensor<float> a,b,c,e;
  LoadAlign<float,LoadDist::DIST_BRC_B32>(a,lkk+64*r+j);
  LoadAlign<float,LoadDist::DIST_BRC_B32>(b,lkk+64*(r+16)+16+j);
  LoadAlign<float,LoadDist::DIST_BRC_B32>(c,lkk+64*(r+32)+32+j);
  LoadAlign<float,LoadDist::DIST_BRC_B32>(e,lkk+64*(r+48)+48+j);
  Select(out,c,e,m48);Select(out,b,out,m32);Select(out,a,out,m16);
}
template<uint16_t Group>
__simd_callee__ inline void EmitLeaves(__ubuf__ float *dst,__ubuf__ float *lkk,
    __ubuf__ bfloat16_t *bf,RegTensor<float> &packed,uint16_t row,
    MaskReg &m16,MaskReg &m32,MaskReg &m48,MaskReg &all) {
  const uint16_t r=16*Group+row;RegTensor<float> raw,res,tmp;
  LoadAlign(raw,lkk+64*r);Muls(raw,raw,-1.0f,all);
  if constexpr(Group==0) {Select(res,packed,raw,m16);}
  else if constexpr(Group==1) {Select(tmp,packed,raw,m32);Select(res,raw,tmp,m16);}
  else if constexpr(Group==2) {Select(tmp,packed,raw,m48);Select(res,raw,tmp,m32);}
  else {Select(res,raw,packed,m48);}
  StoreAlign(dst+64*r,res,all);StoreBf16Row(bf+64*r,res,all);
}
template <bool MailboxHistory>
__simd_vf__ inline void InvertFourPanels(__ubuf__ float *raw,__ubuf__ bfloat16_t *aqk,
    __ubuf__ float *lkk,__ubuf__ bfloat16_t *panelBf,__ubuf__ float *packedInv,float scale) {
  MaskReg full=CreateMask<float,MaskPattern::ALL>();uint32_t n0=16,n1=32,n2=48;
  MaskReg m16=UpdateMask<float>(n0),m32=UpdateMask<float>(n1),m48=UpdateMask<float>(n2);
  UnpackPanelBand<0>(raw,aqk,lkk,scale,full);UnpackPanelBand<1>(raw,aqk,lkk,scale,full);
  UnpackPanelBand<2>(raw,aqk,lkk,scale,full);UnpackPanelBand<3>(raw,aqk,lkk,scale,full);
  if constexpr (MailboxHistory) {
    // All raw loads must complete before either the C4 panel or its
    // inverse history overwrites any part of the same 20 KiB mailbox.
    LocalMemBar<MemType::VEC_LOAD,MemType::VEC_STORE>();
  }
  LocalMemBar<MemType::VEC_STORE,MemType::VEC_LOAD>();
  RegTensor<int32_t> col;Arange<int32_t,IndexOrder::INCREASE_ORDER>(col,0);
  RegTensor<int32_t> lowMask,localColumn; Duplicate(lowMask,15,full); And(localColumn,col,lowMask,full);
  RegTensor<float> one,zero,carry;Duplicate(one,1.0f,full);Duplicate(zero,0.0f,full);
  // One VSELR selects all four leaf coefficients from this row's four packed quarters:
  // lane t -> row[g*16+r][g*16+j] where g=t/16, same bits as four UB broadcasts.
  RegTensor<uint32_t> quarter0,quarter1,quarter2,quarter3,quarters;
  Duplicate(quarter0,0U,full); Duplicate(quarter1,16U,full);
  Duplicate(quarter2,32U,full); Duplicate(quarter3,48U,full);
  Select(quarters,quarter2,quarter3,m48);Select(quarters,quarter1,quarters,m32);
  Select(quarters,quarter0,quarters,m16);
  for(uint16_t r=0;r<16;++r) {
    RegTensor<float> coeffRow,h0,h1,h2,h3;
    LoadAlign(h0,lkk+64*r);LoadAlign(h1,lkk+64*(r+16));
    LoadAlign(h2,lkk+64*(r+32));LoadAlign(h3,lkk+64*(r+48));
    Select(coeffRow,h2,h3,m48);Select(coeffRow,h1,coeffRow,m32);Select(coeffRow,h0,coeffRow,m16);
    RegTensor<float> x;MaskReg m;
    CompareScalar<int32_t,AscendC::CMPMODE::EQ>(m,localColumn,r,full);Select(x,one,zero,m);
    for(uint16_t j=0;j+1<r;++j) {
      RegTensor<float> coeff,prior,product;RegTensor<uint32_t> at; Adds(at,quarters,uint32_t(j),full); Gather<float,uint32_t>(coeff,coeffRow,at);
      LoadAlign(prior,packedInv+64*j);Mul(product,coeff,prior,full);Sub(x,x,product,full);
    }
    if(r>0) {RegTensor<float> coeff,product;RegTensor<uint32_t> at; Adds(at,quarters,uint32_t(r-1),full); Gather<float,uint32_t>(coeff,coeffRow,at);
      Mul(product,coeff,carry,full);Sub(x,x,product,full);}
    carry=x;StoreAlign(packedInv+64*r,x,full);
    EmitLeaves<0>(raw,lkk,panelBf,x,r,m16,m32,m48,full);
    EmitLeaves<1>(raw,lkk,panelBf,x,r,m16,m32,m48,full);
    EmitLeaves<2>(raw,lkk,panelBf,x,r,m16,m32,m48,full);
    EmitLeaves<3>(raw,lkk,panelBf,x,r,m16,m32,m48,full);
    LocalMemBar<MemType::VEC_STORE,MemType::VEC_LOAD>();
  }
}

__simd_vf__ inline void InvertTwoPanelsTail(__ubuf__ float *raw,__ubuf__ bfloat16_t *aqk,
    __ubuf__ float *lkk,__ubuf__ bfloat16_t *panelBf,__ubuf__ float *packedInv,float scale,uint16_t validRows) {
  MaskReg full=CreateMask<float,MaskPattern::ALL>();uint32_t n0=16,n1=32,n2=48;
  MaskReg m16=UpdateMask<float>(n0),m32=UpdateMask<float>(n1),m48=UpdateMask<float>(n2);
  UnpackPanelBandTail<0>(raw,aqk,lkk,scale,full,validRows);UnpackPanelBandTail<1>(raw,aqk,lkk,scale,full,validRows);

  LocalMemBar<MemType::VEC_STORE,MemType::VEC_LOAD>();
  RegTensor<int32_t> col;Arange<int32_t,IndexOrder::INCREASE_ORDER>(col,0);
  RegTensor<int32_t> lowMask,localColumn; Duplicate(lowMask,15,full); And(localColumn,col,lowMask,full);
  RegTensor<float> one,zero,carry;Duplicate(one,1.0f,full);Duplicate(zero,0.0f,full);
  // Select 2 initialized quarters; never read absent tail panels or inactive GM rows.
  // lane t -> row[g*16+r][g*16+j] where g=t/16, same bits as four UB broadcasts.
  RegTensor<uint32_t> q0,q1,quarters;Duplicate(q0,0U,full);Duplicate(q1,16U,full);
  Select(quarters,q0,q1,m16);
  for(uint16_t r=0;r<16;++r) {
    RegTensor<float> coeffRow,h0,h1;LoadAlign(h0,lkk+64*r);LoadAlign(h1,lkk+64*(r+16));
    Select(coeffRow,h0,h1,m16);
    RegTensor<float> x;MaskReg m;
    CompareScalar<int32_t,AscendC::CMPMODE::EQ>(m,localColumn,r,full);Select(x,one,zero,m);
    for(uint16_t j=0;j+1<r;++j) {
      RegTensor<float> coeff,prior,product;RegTensor<uint32_t> at; Adds(at,quarters,uint32_t(j),full); Gather<float,uint32_t>(coeff,coeffRow,at);
      LoadAlign(prior,packedInv+64*j);Mul(product,coeff,prior,full);Sub(x,x,product,full);
    }
    if(r>0) {RegTensor<float> coeff,product;RegTensor<uint32_t> at; Adds(at,quarters,uint32_t(r-1),full); Gather<float,uint32_t>(coeff,coeffRow,at);
      Mul(product,coeff,carry,full);Sub(x,x,product,full);}
    carry=x;StoreAlign(packedInv+64*r,x,full);
    EmitLeaves<0>(raw,lkk,panelBf,x,r,m16,m32,m48,full);
    EmitLeaves<1>(raw,lkk,panelBf,x,r,m16,m32,m48,full);
    LocalMemBar<MemType::VEC_STORE,MemType::VEC_LOAD>();
  }
}


__simd_vf__ inline void InvertThreePanelsTail(__ubuf__ float *raw,__ubuf__ bfloat16_t *aqk,
    __ubuf__ float *lkk,__ubuf__ bfloat16_t *panelBf,__ubuf__ float *packedInv,float scale,uint16_t validRows) {
  MaskReg full=CreateMask<float,MaskPattern::ALL>();uint32_t n0=16,n1=32,n2=48;
  MaskReg m16=UpdateMask<float>(n0),m32=UpdateMask<float>(n1),m48=UpdateMask<float>(n2);
  UnpackPanelBandTail<0>(raw,aqk,lkk,scale,full,validRows);UnpackPanelBandTail<1>(raw,aqk,lkk,scale,full,validRows);
  UnpackPanelBandTail<2>(raw,aqk,lkk,scale,full,validRows);
  LocalMemBar<MemType::VEC_STORE,MemType::VEC_LOAD>();
  RegTensor<int32_t> col;Arange<int32_t,IndexOrder::INCREASE_ORDER>(col,0);
  RegTensor<int32_t> lowMask,localColumn; Duplicate(lowMask,15,full); And(localColumn,col,lowMask,full);
  RegTensor<float> one,zero,carry;Duplicate(one,1.0f,full);Duplicate(zero,0.0f,full);
  // Select 3 initialized quarters; never read absent tail panels or inactive GM rows.
  // lane t -> row[g*16+r][g*16+j] where g=t/16, same bits as four UB broadcasts.
  RegTensor<uint32_t> q0,q1,quarters;Duplicate(q0,0U,full);Duplicate(q1,16U,full);
  RegTensor<uint32_t> q2;Duplicate(q2,32U,full);Select(quarters,q1,q2,m32);Select(quarters,q0,quarters,m16);
  for(uint16_t r=0;r<16;++r) {
    RegTensor<float> coeffRow,h0,h1;LoadAlign(h0,lkk+64*r);LoadAlign(h1,lkk+64*(r+16));
    RegTensor<float> h2;LoadAlign(h2,lkk+64*(r+32));Select(coeffRow,h1,h2,m32);Select(coeffRow,h0,coeffRow,m16);
    RegTensor<float> x;MaskReg m;
    CompareScalar<int32_t,AscendC::CMPMODE::EQ>(m,localColumn,r,full);Select(x,one,zero,m);
    for(uint16_t j=0;j+1<r;++j) {
      RegTensor<float> coeff,prior,product;RegTensor<uint32_t> at; Adds(at,quarters,uint32_t(j),full); Gather<float,uint32_t>(coeff,coeffRow,at);
      LoadAlign(prior,packedInv+64*j);Mul(product,coeff,prior,full);Sub(x,x,product,full);
    }
    if(r>0) {RegTensor<float> coeff,product;RegTensor<uint32_t> at; Adds(at,quarters,uint32_t(r-1),full); Gather<float,uint32_t>(coeff,coeffRow,at);
      Mul(product,coeff,carry,full);Sub(x,x,product,full);}
    carry=x;StoreAlign(packedInv+64*r,x,full);
    EmitLeaves<0>(raw,lkk,panelBf,x,r,m16,m32,m48,full);
    EmitLeaves<1>(raw,lkk,panelBf,x,r,m16,m32,m48,full);
    EmitLeaves<2>(raw,lkk,panelBf,x,r,m16,m32,m48,full);
    LocalMemBar<MemType::VEC_STORE,MemType::VEC_LOAD>();
  }
}


__simd_vf__ inline void InvertFourPanelsTail(__ubuf__ float *raw,__ubuf__ bfloat16_t *aqk,
    __ubuf__ float *lkk,__ubuf__ bfloat16_t *panelBf,__ubuf__ float *packedInv,float scale,uint16_t validRows) {
  MaskReg full=CreateMask<float,MaskPattern::ALL>();uint32_t n0=16,n1=32,n2=48;
  MaskReg m16=UpdateMask<float>(n0),m32=UpdateMask<float>(n1),m48=UpdateMask<float>(n2);
  UnpackPanelBandTail<0>(raw,aqk,lkk,scale,full,validRows);UnpackPanelBandTail<1>(raw,aqk,lkk,scale,full,validRows);
  UnpackPanelBandTail<2>(raw,aqk,lkk,scale,full,validRows);UnpackPanelBandTail<3>(raw,aqk,lkk,scale,full,validRows);
  LocalMemBar<MemType::VEC_STORE,MemType::VEC_LOAD>();
  RegTensor<int32_t> col;Arange<int32_t,IndexOrder::INCREASE_ORDER>(col,0);
  RegTensor<int32_t> lowMask,localColumn; Duplicate(lowMask,15,full); And(localColumn,col,lowMask,full);
  RegTensor<float> one,zero,carry;Duplicate(one,1.0f,full);Duplicate(zero,0.0f,full);
  // Select 4 initialized quarters; never read absent tail panels or inactive GM rows.
  // lane t -> row[g*16+r][g*16+j] where g=t/16, same bits as four UB broadcasts.
  RegTensor<uint32_t> quarter0,quarter1,quarter2,quarter3,quarters;
  Duplicate(quarter0,0U,full); Duplicate(quarter1,16U,full);
  Duplicate(quarter2,32U,full); Duplicate(quarter3,48U,full);
  Select(quarters,quarter2,quarter3,m48);Select(quarters,quarter1,quarters,m32);
  Select(quarters,quarter0,quarters,m16);
  for(uint16_t r=0;r<16;++r) {
    RegTensor<float> coeffRow,h0,h1,h2,h3;
    LoadAlign(h0,lkk+64*r);LoadAlign(h1,lkk+64*(r+16));
    LoadAlign(h2,lkk+64*(r+32));LoadAlign(h3,lkk+64*(r+48));
    Select(coeffRow,h2,h3,m48);Select(coeffRow,h1,coeffRow,m32);Select(coeffRow,h0,coeffRow,m16);
    RegTensor<float> x;MaskReg m;
    CompareScalar<int32_t,AscendC::CMPMODE::EQ>(m,localColumn,r,full);Select(x,one,zero,m);
    for(uint16_t j=0;j+1<r;++j) {
      RegTensor<float> coeff,prior,product;RegTensor<uint32_t> at; Adds(at,quarters,uint32_t(j),full); Gather<float,uint32_t>(coeff,coeffRow,at);
      LoadAlign(prior,packedInv+64*j);Mul(product,coeff,prior,full);Sub(x,x,product,full);
    }
    if(r>0) {RegTensor<float> coeff,product;RegTensor<uint32_t> at; Adds(at,quarters,uint32_t(r-1),full); Gather<float,uint32_t>(coeff,coeffRow,at);
      Mul(product,coeff,carry,full);Sub(x,x,product,full);}
    carry=x;StoreAlign(packedInv+64*r,x,full);
    EmitLeaves<0>(raw,lkk,panelBf,x,r,m16,m32,m48,full);
    EmitLeaves<1>(raw,lkk,panelBf,x,r,m16,m32,m48,full);
    EmitLeaves<2>(raw,lkk,panelBf,x,r,m16,m32,m48,full);
    EmitLeaves<3>(raw,lkk,panelBf,x,r,m16,m32,m48,full);
    LocalMemBar<MemType::VEC_STORE,MemType::VEC_LOAD>();
  }
}

template <bool Tail>
__simd_vf__ inline void InvertScore(__ubuf__ float *raw,
    __ubuf__ bfloat16_t *aqk, __ubuf__ float *lkk, __ubuf__ float *crossBlock,
    __ubuf__ float *x0, __ubuf__ float *x1, __ubuf__ float *negX1,
    __ubuf__ bfloat16_t *akk, float scale, uint16_t validRows)
{
    MaskReg full = CreateMask<float, MaskPattern::ALL>();
    uint32_t halfWidth = 32;
    MaskReg lo = UpdateMask<float>(halfWidth);
    RegTensor<int32_t> column;
    MaskReg hi;
    Arange<int32_t, IndexOrder::INCREASE_ORDER>(column, 0);
    CompareScalar<int32_t, AscendC::CMPMODE::GE>(hi, column, 32, full);
    UnpackFullScoreBand<0,Tail>(raw, aqk, lkk, crossBlock, scale, full, lo, hi, validRows);
    UnpackFullScoreBand<1,Tail>(raw, aqk, lkk, crossBlock, scale, full, lo, hi, validRows);
    UnpackFullScoreBand<2,Tail>(raw, aqk, lkk, crossBlock, scale, full, lo, hi, validRows);
    UnpackFullScoreBand<3,Tail>(raw, aqk, lkk, crossBlock, scale, full, lo, hi, validRows);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<float> zero;
    RegTensor<float> one;
    Duplicate(zero, 0.0F, full);
    Duplicate(one, 1.0F, full);
    MaskReg firstColumn;
    CompareScalar<int32_t, AscendC::CMPMODE::EQ>(firstColumn, column, 0, lo);
    RegTensor<float> previous0;
    RegTensor<float> previous1;
    Select(previous0, one, zero, firstColumn);
    Select(previous1, one, zero, firstColumn);
    if constexpr (Tail) { if (validRows <= 32) { previous1 = zero; } }
    StoreAlign(x0, previous0, lo);
    StoreAlign(x1, previous1, lo);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // Compute each row from the preceding rows in the same source order as
    // right-looking updates. Keep multiplication and subtraction separate.
    for (uint16_t row = 1; row < 32; ++row) {
        RegTensor<float> result0;
        RegTensor<float> result1;
        MaskReg diagonal;
        CompareScalar<int32_t, AscendC::CMPMODE::EQ>(diagonal, column, row, lo);
        Select(result0, one, zero, diagonal);
        Select(result1, one, zero, diagonal);
        if constexpr (Tail) {
            if (row >= validRows) { result0 = zero; }
            if (row + 32 >= validRows) { result1 = zero; }
        }
        for (uint16_t source = 0; source + 1 < row; ++source) {
            RegTensor<float> coeff0;
            RegTensor<float> coeff1;
            RegTensor<float> prev0;
            RegTensor<float> prev1;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff0, lkk + row * 64 + source);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff1, lkk + (row + 32) * 64 + 32 + source);
            LoadAlign(prev0, x0 + source * 32);
            LoadAlign(prev1, x1 + source * 32);
            Mul(prev0, prev0, coeff0, lo);
            Mul(prev1, prev1, coeff1, lo);
            Sub(result0, result0, prev0, lo);
            Sub(result1, result1, prev1, lo);
        }
        // Forward the immediately preceding row directly from registers.
        // The rest of the recurrence still loads the older rows from UB.
        RegTensor<float> coefficient0;
        RegTensor<float> coefficient1;
        RegTensor<float> product0;
        RegTensor<float> product1;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(coefficient0, lkk + row * 64 + row - 1);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(coefficient1, lkk + (row + 32) * 64 + 32 + row - 1);
        Mul(product0, previous0, coefficient0, lo);
        Mul(product1, previous1, coefficient1, lo);
        Sub(previous0, result0, product0, lo);
        Sub(previous1, result1, product1, lo);
        StoreAlign(x0 + row * 32, previous0, lo);
        StoreAlign(x1 + row * 32, previous1, lo);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }

    // Akk shares UB with compact raw scores and is written after unpacking.
    for (uint16_t row = 0; row < 32; ++row) {
        RegTensor<float> upper;
        RegTensor<float> lower;
        RegTensor<float> negative;
        LoadAlign(upper, x0 + row * 32);
        LoadAlign(lower, x1 + row * 32);
        StoreBf16Row(akk + row * 64, upper, lo);
        StoreBf16Row(akk + row * 64 + 32, zero, lo);
        StoreBf16Row(akk + (row + 32) * 64, zero, lo);
        StoreBf16Row(akk + (row + 32) * 64 + 32, lower, lo);
        Muls(negative, lower, -1.0F, lo);
        StoreAlign(negX1 + row * 32, negative, lo);
    }
}
} // namespace Detail
} // namespace Gdn2Prepare::Arch35
