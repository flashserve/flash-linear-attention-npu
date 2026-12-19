/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "flash_gdn_grad_cube.h"
#include "flash_gdn_grad_vector.h"

namespace {

template <bool DisableRecomp, bool IsMode2, bool UseQkL2, GdnBwd32::GvaMode Gva>
__aicore__ inline void DispatchFlashGdnGrad(
    const FlashGdnGradTilingData &tilingData,
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR d_o, GM_ADDR dht, GM_ADDR akk, GM_ADDR aqk,
    GM_ADDR initial_state, GM_ADDR chunk_states, GM_ADDR v_new,
    GM_ADDR qg, GM_ADDR kg, GM_ADDR g_cumsum,
    GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_sigmoid,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR seq_meta,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dh0,
    GM_ADDR dg, GM_ADDR dbeta, GM_ADDR da_log, GM_ADDR ddt_bias,
    GM_ADDR userWs)
{
    if ASCEND_IS_AIC {
        GdnBwd32::FlashGdnGradCube<DisableRecomp, IsMode2, UseQkL2, Gva> cube;
        cube.Init(tilingData, q, k, v, d_o, seq_meta, userWs);
        cube.Process();
    }
    if ASCEND_IS_AIV {
        GdnBwd32::FlashGdnGradVector<DisableRecomp, IsMode2, UseQkL2, Gva, DTYPE_G, DTYPE_BETA> vec;
        vec.Init(tilingData,
                 q, k, v, g, beta, d_o, dht, akk, aqk,
                 initial_state, chunk_states, v_new, qg, kg, g_cumsum,
                 q_rstd, k_rstd, beta_sigmoid, a_log, dt_bias, seq_meta,
                 dq, dk, dv, dh0, dg, dbeta, da_log, ddt_bias, userWs);
        vec.Process();
    }
}

}  // namespace

#define FLASH_GDN_DISPATCH_ARGS \
    tilingData, q, k, v, g, beta, d_o, dht, akk, aqk, \
    initial_state, chunk_states, v_new, qg, kg, g_cumsum, \
    q_rstd, k_rstd, beta_sigmoid, a_log, dt_bias, seq_meta, \
    dq, dk, dv, dh0, dg, dbeta, da_log, ddt_bias, userWs

extern "C" __global__ __aicore__ void flash_gdn_grad(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR d_o, GM_ADDR dht, GM_ADDR akk, GM_ADDR aqk,
    GM_ADDR initial_state, GM_ADDR chunk_states, GM_ADDR v_new,
    GM_ADDR qg, GM_ADDR kg, GM_ADDR g_cumsum,
    GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_sigmoid,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR seq_meta,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dh0,
    GM_ADDR dg, GM_ADDR dbeta, GM_ADDR da_log, GM_ADDR ddt_bias,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FlashGdnGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(FlashGdnGradTilingData, tilingData, tiling);
    if (workspace == nullptr) {
        return;
    }
    GM_ADDR userWs = AscendC::GetUserWorkspace(workspace);
    if (userWs == nullptr) {
        return;
    }
    using Gva = GdnBwd32::GvaMode;
    // Keys 1..4: UseQkL2 = true, GvaMode = kG2 (G == 2)
    if (TILING_KEY_IS(1)) {
        DispatchFlashGdnGrad<false, false, true, Gva::kG2>(FLASH_GDN_DISPATCH_ARGS);
    } else if (TILING_KEY_IS(2)) {
        DispatchFlashGdnGrad<true,  false, true, Gva::kG2>(FLASH_GDN_DISPATCH_ARGS);
    } else if (TILING_KEY_IS(3)) {
        DispatchFlashGdnGrad<false, true,  true, Gva::kG2>(FLASH_GDN_DISPATCH_ARGS);
    } else if (TILING_KEY_IS(4)) {
        DispatchFlashGdnGrad<true,  true,  true, Gva::kG2>(FLASH_GDN_DISPATCH_ARGS);
    // Keys 5..8: UseQkL2 = true, GvaMode = kG1 (G == 1)
    } else if (TILING_KEY_IS(5)) {
        DispatchFlashGdnGrad<false, false, true, Gva::kG1>(FLASH_GDN_DISPATCH_ARGS);
    } else if (TILING_KEY_IS(6)) {
        DispatchFlashGdnGrad<true,  false, true, Gva::kG1>(FLASH_GDN_DISPATCH_ARGS);
    } else if (TILING_KEY_IS(7)) {
        DispatchFlashGdnGrad<false, true,  true, Gva::kG1>(FLASH_GDN_DISPATCH_ARGS);
    } else if (TILING_KEY_IS(8)) {
        DispatchFlashGdnGrad<true,  true,  true, Gva::kG1>(FLASH_GDN_DISPATCH_ARGS);
    // Keys 9..12: UseQkL2 = true, GvaMode = kMultiG (G >= 3)
    } else if (TILING_KEY_IS(9)) {
        DispatchFlashGdnGrad<false, false, true, Gva::kMultiG>(FLASH_GDN_DISPATCH_ARGS);
    } else if (TILING_KEY_IS(10)) {
        DispatchFlashGdnGrad<true,  false, true, Gva::kMultiG>(FLASH_GDN_DISPATCH_ARGS);
    } else if (TILING_KEY_IS(11)) {
        DispatchFlashGdnGrad<false, true,  true, Gva::kMultiG>(FLASH_GDN_DISPATCH_ARGS);
    } else if (TILING_KEY_IS(12)) {
        DispatchFlashGdnGrad<true,  true,  true, Gva::kMultiG>(FLASH_GDN_DISPATCH_ARGS);
    // Keys 13..16: UseQkL2 = false, GvaMode = kGeneric
    } else if (TILING_KEY_IS(13)) {
        DispatchFlashGdnGrad<false, false, false, Gva::kGeneric>(FLASH_GDN_DISPATCH_ARGS);
    } else if (TILING_KEY_IS(14)) {
        DispatchFlashGdnGrad<true,  false, false, Gva::kGeneric>(FLASH_GDN_DISPATCH_ARGS);
    } else if (TILING_KEY_IS(15)) {
        DispatchFlashGdnGrad<false, true,  false, Gva::kGeneric>(FLASH_GDN_DISPATCH_ARGS);
    } else if (TILING_KEY_IS(16)) {
        DispatchFlashGdnGrad<true,  true,  false, Gva::kGeneric>(FLASH_GDN_DISPATCH_ARGS);
    }
}

#undef FLASH_GDN_DISPATCH_ARGS
