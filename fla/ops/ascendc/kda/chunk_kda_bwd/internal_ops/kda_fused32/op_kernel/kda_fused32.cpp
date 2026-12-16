// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#include "lib/matmul_intf.h"
#include "pipeline.h"

namespace KDA::Arch22::Fused32 {
struct Buffers {
    using Addr = GM_ADDR;
    Addr q, k, v, g, beta, aLog, bias, h0, dht, dO;
    Addr G, aqk, akk, w, qg, kg, vn, h, qhat, khat, qr, kr, betaEff;
    Addr dq, dk, dv, dg, db, dh0, dA, dbias;
    Addr sequenceMetadata, workspace;
};
} // namespace KDA::Arch22::Fused32

using namespace KDA::Arch22::Fused32;

extern "C" __global__ __aicore__ void kda_fused32(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR bias, GM_ADDR h0, GM_ADDR dht, GM_ADDR d_o,
    GM_ADDR g_cache, GM_ADDR aqk, GM_ADDR akk, GM_ADDR w, GM_ADDR qg,
    GM_ADDR kg, GM_ADDR v_new, GM_ADDR h, GM_ADDR qhat, GM_ADDR khat,
    GM_ADDR qr, GM_ADDR kr, GM_ADDR beta_eff, GM_ADDR sequence_metadata,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dg, GM_ADDR db,
    GM_ADDR dh0, GM_ADDR d_a, GM_ADDR d_bias,
    GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(4, KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(Tiling);
    GET_TILING_DATA_WITH_STRUCT(Tiling, t, tiling);
    if (!(t.outputMask & (1U << 0))) dq = nullptr;
    if (!(t.outputMask & (1U << 1))) dk = nullptr;
    if (!(t.outputMask & (1U << 2))) dv = nullptr;
    if (!(t.outputMask & (1U << 3))) dg = nullptr;
    if (!(t.outputMask & (1U << 4))) db = nullptr;
    if (!(t.outputMask & (1U << 5))) dh0 = nullptr;
    if (!(t.outputMask & (1U << 6))) d_a = nullptr;
    if (!(t.outputMask & (1U << 7))) d_bias = nullptr;
    Buffers b{q, k, v, g, beta, a_log, bias, h0, dht, d_o,
              g_cache, aqk, akk, w, qg, kg, v_new, h, qhat, khat, qr, kr, beta_eff,
              dq, dk, dv, dg, db, dh0, d_a, d_bias,
              sequence_metadata, AscendC::GetUserWorkspace(workspace)};
    if (TILING_KEY_IS(4)) {
        BackwardPipeline::RunRecompute<DTYPE_V, DTYPE_G, DTYPE_BETA>(b, t.config, t.backwardPlan, t.blocks);
    } else if (TILING_KEY_IS(2)) {
        BackwardPipeline::RunSaved<DTYPE_V, DTYPE_G, DTYPE_BETA>(b, t.config, t.backwardPlan, t.blocks);
    }
}
