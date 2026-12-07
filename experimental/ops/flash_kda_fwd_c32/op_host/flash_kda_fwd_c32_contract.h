// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "../op_kernel/arch22/flash_kda_fwd_c32/flash_kda_fwd_c32_common.h"
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace FlashKdaC32Contract {
constexpr uint64_t PolicyVersion=1,DefaultActiveAic=20;
constexpr int64_t PolicyIdentity=int64_t(PolicyVersion*256+DefaultActiveAic);
constexpr float Scale=0.08838834764831845F,Lower=-5.0F,Epsilon=1e-6F;
using Variant=FlashKdaC32Plan::Variant;
enum class Error {None,Tokens,Heads,Cu,IndicesWithoutCu,Indices};
inline const char* Reason(Error e) {
    switch(e) {
        case Error::None:return "valid";
        case Error::Tokens:return "T must be in [1,131072]";
        case Error::Heads:return "H must be4 or8, without grouped heads";
        case Error::Cu:return "cu must be Host INT64 [0,...,T], strictly increasing, with 1..T positive spans";
        case Error::IndicesWithoutCu:return "chunk_indices requires explicit cu_seqlens";
        case Error::Indices:return "chunk_indices must equal canonical sequence-major (seq,local_chunk) pairs";
    }
    return "unknown contract error";
}
inline Error Metadata(int64_t tokens,int64_t heads,const int64_t* cu,size_t count,
    const int64_t* indices,size_t indexCount,bool indicesPresent,Variant& selected)
{
    selected=Variant::None;
    if(tokens<1 || tokens>131072)return Error::Tokens;
    if(heads!=4 && heads!=8)return Error::Heads;
    selected=FlashKdaC32Plan::Select(uint64_t(tokens),uint64_t(heads),cu,count);
    if(selected==Variant::None)return Error::Cu;
    if(!indicesPresent)return indexCount==0 ? Error::None:Error::Indices;
    if(cu==nullptr || count==0)return Error::IndicesWithoutCu;
    if(indices==nullptr)return Error::Indices;
    size_t at=0;
    for(size_t seq=0;seq+1<count;++seq) {
        const auto chunks=FlashKdaC32Tail::Ceil32(uint64_t(cu[seq+1]-cu[seq]));
        for(uint64_t chunk=0;chunk<chunks;++chunk) {
            if(at+2>indexCount || indices[at]!=int64_t(seq) || indices[at+1]!=int64_t(chunk))return Error::Indices;
            at+=2;
        }
    }
    return at==indexCount ? Error::None:Error::Indices;
}
inline FlashKdaC32Core::Family Family(Variant v)
{
    using F=FlashKdaC32Core::Family;
    switch(v) {
        case Variant::H4DenseShort:case Variant::H4DenseLong:
        case Variant::H4DenseTailShort:case Variant::H4DenseTailLong:case Variant::H4General:return F::H4Dense;
        case Variant::H4CuShort:case Variant::H4CuLong:
        case Variant::H4CuTailShort:case Variant::H4CuTailLong:return F::H4Cu;
        case Variant::H8Dense:case Variant::H8DenseTail:case Variant::H8General:return F::H8Dense;
        default:return F::H8Cu;
    }
}
template<class Shape> inline bool QueryShape(const Shape& s) {
    return s.GetDimNum()==4 && s.GetDim(0)==1 && s.GetDim(1)>=1 && s.GetDim(1)<=131072 &&
        (s.GetDim(2)==4 || s.GetDim(2)==8) && s.GetDim(3)==128;
}
template<class Shape> inline bool DataShape(const Shape& s,size_t index,int64_t tokens,int64_t heads) {
    if(index<4 || index==7)return s.GetDimNum()==4 && s.GetDim(0)==1 && s.GetDim(1)==tokens && s.GetDim(2)==heads && s.GetDim(3)==128;
    if(index==4)return s.GetDimNum()==3 && s.GetDim(0)==1 && s.GetDim(1)==tokens && s.GetDim(2)==heads;
    return s.GetDimNum()==1 && s.GetDim(0)==(index==5 ? heads:heads*128);
}
inline bool Flags(bool safeGate,bool useGate,bool stateVFirst,bool qkNorm,bool betaSigmoid,bool negEig,bool exp2) {
    (void)stateVFirst;return safeGate && useGate && qkNorm && betaSigmoid && !negEig && exp2;
}
inline bool Scalars(double scale,double lower,double epsilon) {
    // scale explicitly permits FP32-equivalent spellings. Other public scalars
    // retain their public semantic ranges; packed lower may round to -0 for
    // a negative double smaller than the FP32 subnormal range.
    return std::isfinite(scale) && std::isfinite(lower) && std::isfinite(epsilon) &&
        std::isfinite(static_cast<float>(scale)) && static_cast<float>(scale)==Scale && lower>=-5.0 && lower<0.0 && epsilon==1e-6;
}
inline bool PackedScalars(float scale,float lower,float epsilon) {
    return std::isfinite(scale) && std::isfinite(lower) && std::isfinite(epsilon) && scale==Scale && lower>=Lower && lower<=0.0F && epsilon==Epsilon;
}
} // namespace FlashKdaC32Contract
