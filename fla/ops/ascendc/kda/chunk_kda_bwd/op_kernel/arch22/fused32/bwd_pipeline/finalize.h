// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "finalize_stages.h"

namespace KDA::Arch22::Fused32::BackwardPipeline {
// Read-only reuse of the validated FP32 math. The scratch score planes have
// physical stride 64, but products and score loops use x.direct.rows <= 32.
// Public Aqk/Akk and dS keep their own explicit Matrix strides (normally 32).
// This adapter includes no cache generation, state update or launch.
template<class InputT, class GateT, class BetaT>
__aicore__ inline void RunFinalize(GM_ADDR workspace,
    const KDA::Arch22::Pipeline64::Layout &layout,
    const KDA::Arch22::Pipeline64::FinalizeWorkInputs &x) {
    using namespace AscendC;
    if ASCEND_IS_AIC {
        Cube cube;cube.Init(workspace+layout.inputs,workspace+layout.results,0,0,true);
        FinalizeCube(cube,workspace,layout,x);cube.End();
    }
    if ASCEND_IS_AIV {
        MatrixVector vector;vector.Init(workspace+layout.inputs,workspace+layout.results,0,true);
        TBuf<TPosition::VECCALC> arena;vector.Pipe().InitBuffer(arena,DirectContributions::FLOATS*4);
        FinalizeVector<InputT,GateT,BetaT>(vector,arena.Get<float>(),workspace,layout,x);
        vector.End();
    }
}
} // namespace KDA::Arch22::Fused32::BackwardPipeline
