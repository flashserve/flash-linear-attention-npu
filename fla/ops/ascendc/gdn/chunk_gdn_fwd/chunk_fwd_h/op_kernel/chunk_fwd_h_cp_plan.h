#pragma once
#include <cstdint>
namespace GDN {
// Host/runtime ABI. All metadata is bounded to the currently executing wave.
struct FwdHCpPlan {
    int64_t stage=0, sequence=0, bos=0, eos=0, chunkOffset=0, headBegin=0;
    int64_t heads=0, segments=1, aic=0, gateFp32=0, stateFp32=1, useGk=0;
    int64_t useExp2=0, stateVFirst=0, hasInitial=0, storeFinal=0;
    int64_t summaryOffset=0, initOffset=0, rightOffset=0, guardOffset=0;
    int64_t physicalBatch=0, chunks=0, bytes=0, sequences=0;
};
static_assert(sizeof(FwdHCpPlan)==24*sizeof(int64_t));
}
