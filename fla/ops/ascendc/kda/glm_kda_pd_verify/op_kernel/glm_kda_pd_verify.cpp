#define CATLASS_ARCH 2201
#include "lib/matmul_intf.h"
#include "arch22/window_cube.h"
#include "arch22/window_vector.h"

extern "C" __global__ __aicore__ void glm_kda_pd_verify(GM_ADDR qkv, GM_ADDR g, GM_ADDR beta, GM_ADDR gate,
                                                        GM_ADDR taps, GM_ADDR history, GM_ADDR a, GM_ADDR bias,
                                                        GM_ADDR gamma, GM_ADDR state, GM_ADDR starts, GM_ADDR pages,
                                                        GM_ADDR accepted, GM_ADDR correction, GM_ADDR kg, GM_ADDR decay,
                                                        GM_ADDR key, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(GlmKdaPdVerifyTiling);
    GET_TILING_DATA_WITH_STRUCT(GlmKdaPdVerifyTiling, d, tiling);
    GM_ADDR ws = AscendC::GetUserWorkspace(workspace);
    if ASCEND_IS_AIC {
        glm_pd::WindowCube cube;
        cube.Init(state, starts, pages, ws, d);
        cube.Process();
    } else {
        glm_pd::WindowVector vec;
        vec.Init(qkv, g, gate, beta, a, bias, gamma, starts, pages, correction, kg, decay, key, out, ws, d, taps,
                 history, accepted);
        vec.Process();
    }
}
