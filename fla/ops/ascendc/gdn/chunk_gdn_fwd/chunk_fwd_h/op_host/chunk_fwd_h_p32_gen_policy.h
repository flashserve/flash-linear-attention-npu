// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
// FP32 state and key-wise gate on A2/A3. Zero delegates to the existing path.
#include <cstdint>

namespace optiling {

inline int UseFwdHP32Gen(bool arch22, bool keyGateOnly, bool fp32Caches, bool ndCaches,
                         bool denseBnsd, bool noSequenceMetadata,
                         bool varlenHeadMajor, bool validVarlen, bool fp32State,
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
    // supplies nonnegative chunk counts. Empty tasks use a state-only AIV
    // copy and both sides skip the nonempty cross-core transaction.
    if (varlenHeadMajor && validVarlen && k == 64 && v == 64) {
        return 9;
    }
    if (varlenHeadMajor && validVarlen && k == 60 && v == 60) return 12;
    if (varlenHeadMajor && validVarlen && k == 100 && v == 100) return 13;
    if (varlenHeadMajor && validVarlen && k == 64 && v == 32) return 14;
    if (varlenHeadMajor && validVarlen && k == 128 && v == 128) return 15;
    if (!denseBnsd || !noSequenceMetadata) return 0;
    if (k == 64 && v == 64) {
        return 1; // K64/N64
    }
    if (k == 128 && v == 128) {
        return 2; // K128/N64
    }
    if (k == 64 && v == 32) return 3;
    if (k == 60 && v == 60) {
        return 10; // K60/N64 public W/kg/H direct-load qualification
    }
    if (k == 100 && v == 100) {
        return 11; // K100/N64 public W/kg/H direct-load qualification
    }
    return 0;
}

// Per-core P + right + D + control. Match arch22/fwdh_gen/launch.h.
inline int64_t FwdHP32GenRecordBytes(int mode)
{
    switch (mode) {
        case 1: return 49408;  // Q64/N64
        case 2: return 65792;  // Q128/N64
        case 3: return 24832;  // Q64/N32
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
