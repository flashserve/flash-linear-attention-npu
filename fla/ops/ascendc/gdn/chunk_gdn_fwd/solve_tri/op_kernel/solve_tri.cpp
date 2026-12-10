/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * BSD 3-Clause License.
 */
#include "kernel_operator.h"
#include "solve_tri_tiling_key.h"
#include <type_traits>

#ifndef CATLASS_ARCH
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#define CATLASS_ARCH 3510
#else
#define CATLASS_ARCH 2201
#endif
#endif

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/solve_tri_ascend950_16.h"
#include "arch35/solve_tri_ascend950_32.h"
#include "arch35/solve_tri_ascend950_64.h"
#include "arch35/solve_tri_ascend950_128.h"
#else
#include "lib/matmul_intf.h"
#include "solve_tri_cube.h"
#include "solve_tri_vector.h"
#include "solve_tri_fp32.h"
#include "solve_tri_vector_fp32.h"
#endif

using namespace AscendC;

#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 3510)
template <uint64_t CHUNK_SIZE>
__aicore__ inline void RunSolveTriA2A3(GM_ADDR x, GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR xOut,
                                    GM_ADDR workspace, const SolveTriTilingData *tilingData)
{
    if constexpr (CHUNK_SIZE == 64) {
        if ASCEND_IS_AIC {
            NsSolveTri::SolveTriCubeFp32<DTYPE_X> op;
            op.Init(x, cuSeqlens, chunkIndices, xOut, workspace, tilingData);
            op.Process();
        }
        if ASCEND_IS_AIV {
            NsSolveTri::SolveTriVectorFp32<DTYPE_X> op;
            op.Init(x, cuSeqlens, chunkIndices, xOut, workspace, tilingData);
            op.Process();
        }
        // Cross-core users and their local resources have finished.
        PipeBarrier<PIPE_ALL>();
        set_ffts_base_addr(0);
    } else if ASCEND_IS_AIV {
        NsSolveTri::SolveTriVectorFullFp32<DTYPE_X, CHUNK_SIZE> op;
        op.Init(x, cuSeqlens, chunkIndices, xOut, tilingData);
        op.Process();
    }
}
#endif

template <uint64_t CHUNK_SIZE>
__global__ __aicore__ void solve_tri(GM_ADDR x, GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR x_out,
                                    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    using Kernel = std::conditional_t<CHUNK_SIZE == 16, SolveTri16<DTYPE_X, DTYPE_X>,
                   std::conditional_t<CHUNK_SIZE == 32, SolveTri32<DTYPE_X, DTYPE_X>,
                   std::conditional_t<CHUNK_SIZE == 64, SolveTri64<DTYPE_X, DTYPE_X>,
                                      SolveTri128<DTYPE_X, DTYPE_X>>>>;
    Kernel op;
    op.Init(x, cu_seqlens, chunk_indices, x_out, workspace, &tilingData);
    op.Process();
#else
    if constexpr (CHUNK_SIZE == 1) {
        // The legacy entry carries its chunk size in tiling data.
        switch (tilingData.matrixSize) {
            case 16:
                RunSolveTriA2A3<16>(x, cu_seqlens, chunk_indices, x_out, workspace, &tilingData);
                break;
            case 32:
                RunSolveTriA2A3<32>(x, cu_seqlens, chunk_indices, x_out, workspace, &tilingData);
                break;
            case 64:
                RunSolveTriA2A3<64>(x, cu_seqlens, chunk_indices, x_out, workspace, &tilingData);
                break;
            case 128:
                RunSolveTriA2A3<128>(x, cu_seqlens, chunk_indices, x_out, workspace, &tilingData);
                break;
        }
    } else {
        RunSolveTriA2A3<CHUNK_SIZE>(x, cu_seqlens, chunk_indices, x_out, workspace, &tilingData);
    }
#endif
}
