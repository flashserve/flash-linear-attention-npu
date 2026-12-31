#pragma once

#include <cstdint>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#define KDA_BWD_FUSED_COMPILE 1
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 3510
#endif
#include "c_api/asc_cube.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/layout/layout.hpp"
#include "kernel_utils/tile/copy_l0c_to_ub.hpp"
#include "kernel_utils/vector/regbase.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#else
#define KDA_BWD_FUSED_COMPILE 0
#endif

// Binary layout must match optiling::ChunkKdaBwdFusedTilingData.
struct ChunkKdaBwdFusedTilingData {
    uint64_t seqLen;
    uint64_t chunkNum;
    uint64_t headNum;
    uint64_t scale;
    uint64_t lowerBound;
    uint64_t taskCount;
    uint64_t blockNum;
};
