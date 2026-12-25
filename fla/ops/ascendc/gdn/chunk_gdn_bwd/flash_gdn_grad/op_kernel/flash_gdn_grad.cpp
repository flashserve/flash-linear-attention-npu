/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "kernel_operator.h"
#ifndef TORCH_MODE
#include "lib/matmul_intf.h"
#endif
#include "flash_gdn_grad_struct.h"
#include "flash_gdn_grad_tiling_key.h"
#include "arch22/flash_gdn_grad_cube.h"
#include "arch22/flash_gdn_grad_vec.h"
#include "arch22/flash_gdn_grad_bt64_cube.h"
#include "arch22/flash_gdn_grad_bt64_vec.h"

namespace GDN::FlashBwd {

template <uint32_t KEY>
struct AuxScalarType;
template <>
struct AuxScalarType<FLASH_GDN_GRAD_BF16> {
    using type = bfloat16_t;
};
template <>
struct AuxScalarType<FLASH_GDN_GRAD_FP32> {
    using type = float;
};

template <uint32_t GATE_KEY, uint32_t BETA_KEY, uint32_t BT_KEY>
__aicore__ inline void DispatchFlashGdnGrad(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR dO,
    GM_ADDR dht, GM_ADDR aqk, GM_ADDR akk, GM_ADDR initialState,
    GM_ADDR chunkStates, GM_ADDR vNew, GM_ADDR qg, GM_ADDR kg,
    GM_ADDR gCumsum, GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaSigmoid,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cuSeqlens, GM_ADDR qkvStrides,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dh0, GM_ADDR dg,
    GM_ADDR dbeta, GM_ADDR dALog, GM_ADDR dBias,
    GM_ADDR workspace, const FlashGdnGradTilingData *__restrict tiling)
{
    (void)qkvStrides;
    using GateT = typename AuxScalarType<GATE_KEY>::type;
    using BetaT = typename AuxScalarType<BETA_KEY>::type;

    if ASCEND_IS_AIC {
        if constexpr (BT_KEY == FLASH_GDN_GRAD_BT64) {
            Arch22::FlashGdnGradBt64Cube cube64;
            cube64.Init(q, k, dO, cuSeqlens, workspace, tiling);
            cube64.Process();
        } else {
            Arch22::FlashGdnGradCube cube;
            cube.Init(q, k, dO, cuSeqlens, workspace, tiling);
            cube.Process();
        }
    }
    if ASCEND_IS_AIV {
        if constexpr (BT_KEY == FLASH_GDN_GRAD_BT64) {
            Arch22::FlashGdnGradBt64Vec<GateT, BetaT> vec64;
            vec64.Init(q, k, v, g, beta, dO, dht, initialState,
                       aLog, dtBias, cuSeqlens, dq, dk, dv, dh0, dg, dbeta,
                       dALog, dBias, workspace, tiling);
            vec64.Process();
        } else {
            Arch22::FlashGdnGradVec<GateT, BetaT> vec;
            vec.Init(q, k, v, g, beta, dO, dht, aqk, akk, initialState,
                     chunkStates, vNew, qg, kg, gCumsum, qRstd, kRstd, betaSigmoid,
                     aLog, dtBias, cuSeqlens, dq, dk, dv, dh0, dg, dbeta,
                     dALog, dBias, workspace, tiling);
            vec.Process();
        }
    }
}

} // namespace GDN::FlashBwd

#ifndef TORCH_MODE
template <uint32_t GATE_KEY, uint32_t BETA_KEY, uint32_t BT_KEY>
__global__ __aicore__ void flash_gdn_grad(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR dO,
    GM_ADDR dht, GM_ADDR aqk, GM_ADDR akk, GM_ADDR initialState,
    GM_ADDR chunkStates, GM_ADDR vNew, GM_ADDR qg, GM_ADDR kg,
    GM_ADDR gCumsum, GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaSigmoid,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cuSeqlens, GM_ADDR qkvStrides,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dh0, GM_ADDR dg,
    GM_ADDR dbeta, GM_ADDR dALog, GM_ADDR dBias,
    GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::AscendCUtils::SetOverflow(1);
    GM_ADDR userWs = AscendC::GetUserWorkspace(workspace);
    if (userWs == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(GDN::FlashBwd::FlashGdnGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(GDN::FlashBwd::FlashGdnGradTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    GDN::FlashBwd::DispatchFlashGdnGrad<GATE_KEY, BETA_KEY, BT_KEY>(
        q, k, v, g, beta, dO, dht, aqk, akk, initialState,
        chunkStates, vNew, qg, kg, gCumsum, qRstd, kRstd, betaSigmoid,
        aLog, dtBias, cuSeqlens, qkvStrides,
        dq, dk, dv, dh0, dg, dbeta, dALog, dBias, userWs, &tilingData);
}
#endif
