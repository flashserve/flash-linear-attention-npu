#pragma once
#include <cstdint>

namespace Gdn2 {
// Cube and workspace tiles stay 64-wide for both logical chunk sizes.
constexpr uint32_t C=64;
enum Input {Q,K,V,B,WG,G,DO,A,AQK,H0,DHT,QRSTD,KRSTD,ALOG,BIAS,SAVED_W,SAVED_R,SAVED_H,INPUT_COUNT};
enum Output {DQ,DK,DV,DB,DWG,DG,DH0,DALOG,DBIAS,OUTPUT_COUNT};
// Workspace offsets in FP32 elements for one resident work slot.
template<uint32_t D> struct BankLayout {
 static constexpr uint64_t token=C*D, state=D*D, score=C*C;
 enum Region : uint64_t {
  E=0, Z=E+token, QG=Z+token, KT=QG+token, DO32=KT+token, RS=DO32+token,
  STATE_BASE=RS+token, STATE_UPDATE=STATE_BASE+state, QSTATE=STATE_UPDATE+state,
  YSTATE=QSTATE+state, INTER_R=YSTATE+state, DY=INTER_R+token, DZ=DY+token,
  E0=DZ+token, DAWRITE=E0+token, DAERASE=DAWRITE+score, DA=DAERASE+score,
  J=DA+score, DMAT=J+score, F=DMAT+score, XLOCAL=F+token, Q0LOCAL=XLOCAL+score,
  DRLOCAL=Q0LOCAL+token, DSLOCAL=DRLOCAL+token, DGLOCAL=DSLOCAL+state,
  TAIL=DGLOCAL+token, A32=TAIL+2*D, GPREFIX=A32+score, size=GPREFIX+token
 };
};
// dtype: 0=FP32, 1=BF16, 2=FP16. Strides and workspace offsets use elements.
struct Tensor {uint64_t address=0, strides[4]={}; uint32_t rank=0,dtype=0;};
struct Params {
 Tensor input[INPUT_COUNT], output[OUTPUT_COUNT];
 uint64_t metadata=0,workspace=0;
 uint64_t y=0,r=0,s=0,x=0,q0=0,dr=0,ds=0,banks=0,raw=0;
 uint64_t works=0,tokens=0;
 uint32_t keyDim=128,valueDim=128,paddedDim=128,chunkSize=32;
 uint32_t sequences=0,heads=0,clusters=0,packed=0,strategy=0,gateMode=0,safe=0;
 float scale=1.0f,lowerBound=-5.0f;
};
struct Work {
 uint64_t id=0,first=0,start=0;
 uint32_t seq=0,head=0,chunk=0,chunks=0,rows=0;
};
} // namespace Gdn2
