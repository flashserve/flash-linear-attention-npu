// Isolated P0 prototype. Not approved for the default production package.
#pragma once
#include "chunk_kda_fwd_prepare_small_layout.h"
#if defined(__clang__)
#define KDA_ADAPTIVE_HD __aicore__
#else
#define KDA_ADAPTIVE_HD
#endif
namespace KdaPrepare::Arch22::Small {
KDA_ADAPTIVE_HD constexpr uint64_t AdaptiveMinusRows(uint32_t rows) {
    uint64_t total=0;
    for(uint32_t i=1;i<=rows;++i)total+=((i+15U)/16U)*16U;
    return total;
}
KDA_ADAPTIVE_HD constexpr uint64_t AdaptiveArenaBytes(uint32_t rows,uint32_t key) {
    return AdaptiveMinusRows(rows)*Pad(key)*sizeof(float);
}
KDA_ADAPTIVE_HD constexpr uint64_t AdaptiveBase(uint32_t core,uint32_t slot,
    uint32_t lane,uint32_t cores,uint32_t rows,uint32_t key,uint32_t value) {
    return static_cast<uint64_t>(cores)*4*RecordFor(key,value).bytes+
        (static_cast<uint64_t>(core)*4+slot*2+lane)*AdaptiveArenaBytes(rows,key);
}
static_assert(AdaptiveMinusRows(64)==2560 && AdaptiveMinusRows(1)==16);
static_assert(AdaptiveArenaBytes(64,128)==1310720);
}
#undef KDA_ADAPTIVE_HD
