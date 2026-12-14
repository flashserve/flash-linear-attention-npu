#define CATLASS_ARCH 2201
#include "lib/matmul_intf.h"
#include "arch22/verify_head.h"
#include "arch22/window_vector.h"
#include "arch22/window_cube.h"
extern "C" __global__ __aicore__ void glm_kda_verify_fused(GM_ADDR qkv, GM_ADDR raw, GM_ADDR gate,
    GM_ADDR merged, GM_ADDR aLog, GM_ADDR bias, GM_ADDR gamma, GM_ADDR state, GM_ADDR starts, GM_ADDR pages,
    GM_ADDR correction, GM_ADDR rawKey, GM_ADDR decay, GM_ADDR key, GM_ADDR gated, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(2,KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(GlmKdaVerifyFusedTiling);
    GET_TILING_DATA_WITH_STRUCT(GlmKdaVerifyFusedTiling, dims, tiling);
    if (TILING_KEY_IS(2)) {
        GM_ADDR ws=AscendC::GetUserWorkspace(workspace);
        bool overlong=false;
        const uint32_t tasks=dims.batch*dims.heads;
        // Each interval is an integral number of complete AIC/AIV task waves.
        // AIVs prepare the next interval and finish an earlier one while AICs project this one.
        const uint32_t group=dims.groupTasks;
        const uint32_t groups=(tasks-1)/group+1;
        if ASCEND_IS_AIV {
            glm_verify::WindowVector op;
            op.Init(qkv,raw,gate,merged,aLog,bias,gamma,starts,pages,correction,rawKey,decay,key,gated,ws,dims);
            for (uint32_t round=0;round<groups+2;++round) {
                if (round<groups) {
                    uint32_t begin=round*group;
                    op.Prepare(begin,begin+(group<tasks-begin ? group : tasks-begin));
                }
                if (round>=2) {
                    uint32_t begin=(round-2)*group;
                    overlong |= op.Finish(begin,begin+(group<tasks-begin ? group : tasks-begin));
                }
                if (round<groups+1) {
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::SyncAll<false>();
                }
            }
        } else {
            glm_verify::WindowCube op;
            op.Init(state,starts,pages,ws,dims);
            for (uint32_t round=0;round<groups+1;++round) {
                if (round>0) {
                    uint32_t begin=(round-1)*group;
                    op.Process(begin,begin+(group<tasks-begin ? group : tasks-begin));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SyncAll<false>();
            }
        }
        if (overlong) {
            glm_verify::VerifyHead<bfloat16_t> op;
            op.Init(qkv,raw,gate,merged,aLog,bias,gamma,state,starts,pages,correction,rawKey,decay,key,gated,dims);
            op.Process<true>();
        }
    } else if (TILING_KEY_IS(1)) {
        glm_verify::VerifyHead<bfloat16_t> op;
        op.Init(qkv,raw,gate,merged,aLog,bias,gamma,state,starts,pages,correction,rawKey,decay,key,gated,dims);
        op.Process();
    } else if (TILING_KEY_IS(0)) {
        glm_verify::VerifyHead<float> op;
        op.Init(qkv,raw,gate,merged,aLog,bias,gamma,state,starts,pages,correction,rawKey,decay,key,gated,dims);
        op.Process();
    }
}
