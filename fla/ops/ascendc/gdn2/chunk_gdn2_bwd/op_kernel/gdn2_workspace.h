#pragma once
#include "gdn2_types.h"
#include <stdexcept>
#include <algorithm>

namespace Gdn2 {
inline uint64_t plus(uint64_t a,uint64_t b){if(b>UINT64_MAX-a)throw std::overflow_error("size addition");return a+b;}
inline uint64_t times(uint64_t a,uint64_t b){if(a&&b>UINT64_MAX/a)throw std::overflow_error("size product");return a*b;}
inline uint64_t align512(uint64_t a){return times(plus(a,511)/512,512);}
inline uint64_t workspace(Params &p,uint32_t strategy,bool native=false){
 const uint64_t token=C*p.paddedDim,state=p.paddedDim*p.paddedDim;
 const uint64_t bank=p.paddedDim==64?uint64_t(BankLayout<64>::size):p.paddedDim==128?uint64_t(BankLayout<128>::size):uint64_t(BankLayout<256>::size);
 p.strategy=strategy;uint64_t at=0;
 auto region=[&](uint64_t &o,uint64_t count){o=at/4;at=align512(plus(at,times(count,4)));};
 region(p.y,times(p.works,token));
 // Saved R and H are expanded into a per-core bank just before use.
 if (!native || !p.input[SAVED_W].rank) {
  region(p.r,times(p.works,token));
  region(p.s,times(p.works,state));
 }
 if (!strategy) {
  // Reserve one extra state for the previous window's boundary gradient.
  const uint64_t slots = native ?
      std::min<uint64_t>(p.works, times(times(p.heads,p.sequences),65)) : p.works;
  if (!native) {
   region(p.x,times(slots,4096));
   region(p.q0,times(slots,token));
  }
  region(p.dr,times(slots,token));
  region(p.ds,times(slots,state));
 }
 if (native) region(p.x,times(p.works,token));
 region(p.banks,times(p.clusters,2*bank));at=plus(at,times(p.clusters,8192));
 region(p.raw,p.gateMode==2?times(p.works,2*p.paddedDim):0);return at;
}
} // namespace Gdn2
