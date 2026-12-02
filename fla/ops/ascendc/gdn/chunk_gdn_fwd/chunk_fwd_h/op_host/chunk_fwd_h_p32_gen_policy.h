#pragma once
// Generalized P32 routing policy (W1). Qualification is the same family as
// UseFwdHP32K256 (FP32 caches ND, dense BNSD, gk-only, FP32 state, no varlen
// metadata), minus the K=V=256 restriction. Returns the P32_GEN mode (1..6) or 0.
// Public validity remains owned by the existing ACLNN/Host checks.
#include <cstdint>

namespace optiling {

inline int UseFwdHP32Gen(bool arch22, bool keyGateOnly, bool fp32Caches, bool ndCaches,
                         bool denseBnsd, bool noSequenceMetadata,
                         bool varlenHeadMajor, bool nonemptyVarlen, bool fp32State,
                         bool stateVFirst, bool saveNewValue, int64_t batch,
                         int64_t headsK, int64_t headsV, int64_t tokens, int64_t chunk,
                         int64_t k, int64_t v)
{
    if (!arch22 || !keyGateOnly || !fp32Caches || !ndCaches ||
        !fp32State || stateVFirst || !saveNewValue) {
        return 0;
    }
    if (batch <= 0 || headsK <= 0 || headsK != headsV || tokens <= 0 || chunk != 64) {
        return 0;
    }
    // The first packed Cube qualification reuses the proven aligned K64/N64
    // body with sequence-local token and global chunk addressing. The host
    // supplies positive per-sequence chunk counts; empty sequences retain the
    // existing general route until its state-only contract is implemented.
    if (varlenHeadMajor && nonemptyVarlen && k == 64 && v == 64) {
        return 9;
    }
    if (varlenHeadMajor && nonemptyVarlen && k == 60 && v == 60) return 12;
    if (varlenHeadMajor && nonemptyVarlen && k == 100 && v == 100) return 13;
    if (varlenHeadMajor && nonemptyVarlen && k == 64 && v == 32) return 14;
    if (varlenHeadMajor && nonemptyVarlen && k == 128 && v == 128) return 15;
    if (!denseBnsd || !noSequenceMetadata) return 0;
    if (k == 64 && v == 64) {
        return 1; // K64/N64
    }
    if (k == 128 && v == 128) {
        return 2; // K128/N64
    }
    if (k == 64 && v == 32) {
        // Full 32-wide Cube with corrected B LoadData geometry. The old N64
        // adapter remains compiled as mode 6 for an isolated rollback until
        // original o/ht and large-shape performance qualify this mode.
        return 3;
    }
    if (k == 128 && v == 32) {
        return 4; // K128/N32 (candidate; 32-wide cube load pending validation)
    }
    if (k == 256 && v == 32) {
        return 5; // K256/N32 (candidate; 32-wide cube load pending validation)
    }
    if (k == 60 && v == 60) {
        return 10; // K60/N64 public W/kg/H direct-load qualification
    }
    if (k == 100 && v == 100) {
        return 11; // K100/N64 public W/kg/H direct-load qualification
    }
    return 0;
}

// Per-core user workspace record bytes for each mode (P=256N + right=256N +
// D=4QN + control=256; mode 6 adds Hprivate=4QN and reserves Wpack/kgpack).
// Must match the kernel-side SLOT layout in arch22/fwdh_gen/probe.h.
inline int64_t FwdHP32GenRecordBytes(int mode)
{
    switch (mode) {
        case 1: return 49408;  // Q64/N64
        case 2: return 65792;  // Q128/N64
        case 3: return 24832;  // Q64/N32
        case 4: return 33024;  // Q128/N32
        case 5: return 49408;  // Q256/N32
        case 6: return 98560;  // Q64/N64 + V32 adapter
        case 7: return 98560;  // Q64/N64 + W/kg pack + Hprivate
        case 8: return 164096; // Q128/N64 + W/kg pack + Hprivate
        case 9: return 49408;  // Q64/N64 packed, direct public caches
        case 10: return 49408; // K60/N64 dense direct public caches
        case 11: return 65792; // K100/N64 dense direct public caches
        case 12: return 49408; // K60/N64 packed direct public caches
        case 13: return 65792; // K100/N64 packed direct public caches
        case 14: return 24832; // K64/V32 packed N32 direct public caches
        case 15: return 65792; // K128/V128 packed direct public caches
        default: return 0;
    }
}

} // namespace optiling
