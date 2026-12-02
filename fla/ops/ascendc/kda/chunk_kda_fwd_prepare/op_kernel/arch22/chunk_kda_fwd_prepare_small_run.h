// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_small_vector.h"
#include "chunk_kda_fwd_prepare_small_cube.h"
#include "chunk_kda_fwd_prepare_small_pipeline.h"

namespace KdaPrepare::Arch22::Small {
template<class InputT,class GateT,class BetaT>
__aicore__ inline void Run(const PrepareKernelArgs &args) {
    AscendC::TPipe pipe;
    VectorStage<InputT,GateT,BetaT> vector(args,pipe);
    CubeStage cube(args,pipe);
    Pipeline<VectorStage<InputT,GateT,BetaT>,CubeStage> pipeline(args,vector,cube);
    if ASCEND_IS_AIV {
        vector.Init();
        pipeline.RunVector();
    } else {
        cube.Init();
        pipeline.RunCube();
    }
}
} // namespace KdaPrepare::Arch22::Small
