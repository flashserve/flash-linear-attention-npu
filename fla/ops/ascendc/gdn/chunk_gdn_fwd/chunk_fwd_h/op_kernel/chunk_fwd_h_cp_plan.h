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
    int64_t boundary[33]{};
};
constexpr uint32_t FWD_H_CP_PLAN_WORDS = 57;
static_assert(sizeof(FwdHCpPlan)==FWD_H_CP_PLAN_WORDS*sizeof(int64_t));

#if defined(__NPU_ARCH__)
__aicore__
#endif
inline uint32_t FwdHCpGroupCores(uint32_t group, uint32_t groups,
                                uint32_t heads, uint32_t cores, bool replay)
{
    const uint32_t paired = (heads + 1) / 2;
    const uint32_t extraPerGroup = heads - paired;
    const uint32_t extra = cores - groups * paired;
    // In replay the tail takes the first summary group's allocation. Middle
    // segments keep their allocations so shorter, paired-head segments stay
    // paired instead of moving that work to a longer segment.
    const uint32_t priority = replay ? (group + 1 == groups ? 0 : group + 1) : group;
    const uint32_t preceding = priority * extraPerGroup;
    const uint32_t available = extra > preceding ? extra - preceding : 0;
    return paired + (available < extraPerGroup ? available : extraPerGroup);
}
}
