/**
 * Hardware buffer bases for the fused GDN forward. One LocalTensor per memory
 * level, byte 0 is the hardware base. Tile addresses live in the kernel.
 */

#ifndef CHUNK_GATED_DELTA_RULE_FWD_32_COMMON_H
#define CHUNK_GATED_DELTA_RULE_FWD_32_COMMON_H

#include "../../gdn_onchip_types.h"

namespace GdnFwd32 {

using ::BufferType;
using ::HardwareInfo;
using ::OnChipBuffer;

using namespace AscendC;

constexpr int kBt = 32;
// vsstb splits a 256 B register into 8 datablocks. A block stride divisible by 8
// keeps every write in one UB bank group (8 cycles). +1 puts them in 8 groups.
constexpr int kNzBlkStride = kBt + 1;
constexpr int kHalfNzBlkStride = 17;
constexpr int kDim = 128;
constexpr float kEps = 1e-6f;
constexpr int32_t kVl = 64;

constexpr AscendC::FixpipeConfig kFixUbNz2Nd = {AscendC::CO2Layout::ROW_MAJOR, true};
constexpr AscendC::FixpipeConfig kFixUbNz = {AscendC::CO2Layout::NZ, true};

}  // namespace GdnFwd32

#endif
