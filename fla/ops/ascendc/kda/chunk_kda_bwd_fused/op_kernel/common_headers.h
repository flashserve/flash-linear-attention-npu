#pragma once

struct KdaFusedArgs {
    uint64_t seqlen;
    uint64_t chunkNum;
    uint64_t headNum;
    uint64_t scale;
    uint64_t aqk, vNew, dO, h, qg, kg, w, gk;
    uint64_t q, k, v, akk, rawG, beta, aLog, dtBias;
    uint64_t dq, dk, dv, db, dg, dA, dBias;
};

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/layout/layout.hpp"
#include "kernel_utils/tile/copy_l0c_to_ub.hpp"
#include "kernel_utils/vector/regbase.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
