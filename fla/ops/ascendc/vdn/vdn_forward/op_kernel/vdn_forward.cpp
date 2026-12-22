// SPDX-License-Identifier: BSD-3-Clause
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "arch22/vdn_forward_a2.h"

template <int HEAD_DIM>
__global__ __aicore__ void vdn_forward(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR bounds, GM_ADDR frameMean,
                                       GM_ADDR downWeight, GM_ADDR upWeight, GM_ADDR dtBias, GM_ADDR aLog,
                                       GM_ADDR textK, GM_ADDR textV, GM_ADDR textBeta, GM_ADDR kSpatial,
                                       GM_ADDR kTemporal, GM_ADDR vSpatial, GM_ADDR vTemporal, GM_ADDR out,
                                       GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(tilingData, tiling);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    VDN::A2ForwardDispatch<HEAD_DIM>(q, k, v, beta, bounds, frameMean, downWeight, upWeight, dtBias, aLog, textK, textV,
                                     textBeta, kSpatial, kTemporal, vSpatial, vTemporal, out, userWorkspace,
                                     tilingData);
}
