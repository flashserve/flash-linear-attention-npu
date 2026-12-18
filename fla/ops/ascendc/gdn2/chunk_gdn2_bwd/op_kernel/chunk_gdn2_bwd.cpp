#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "gdn2_kernel.h"
#if CATLASS_ARCH == 2201 && defined(DTYPE_B)
#include "gdn2_native_a3.h"
#endif

extern "C" __global__ __aicore__ void chunk_gdn2_bwd(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR b, GM_ADDR wg, GM_ADDR g, GM_ADDR d_o,
    GM_ADDR akk, GM_ADDR aqk, GM_ADDR h0, GM_ADDR dht, GM_ADDR q_rstd, GM_ADDR k_rstd,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR w_wy, GM_ADDR v_new, GM_ADDR h,
    GM_ADDR sequence_meta,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR db, GM_ADDR dw, GM_ADDR dg,
    GM_ADDR dh0, GM_ADDR d_a_log, GM_ADDR d_dt_bias,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(Gdn2::Params);
    GET_TILING_DATA_WITH_STRUCT(Gdn2::Params, p, tiling);
    GM_ADDR input[] = {q, k, v, b, wg, g, d_o, akk, aqk, h0, dht, q_rstd, k_rstd, a_log, dt_bias, w_wy, v_new, h};
    GM_ADDR output[] = {dq, dk, dv, db, dw, dg, dh0, d_a_log, d_dt_bias};
    for (unsigned i=0; i<Gdn2::INPUT_COUNT; ++i)
        if (p.input[i].rank) p.input[i].address = reinterpret_cast<uint64_t>(input[i]);
    for (unsigned i=0; i<Gdn2::OUTPUT_COUNT; ++i)
        if (p.output[i].rank) p.output[i].address = reinterpret_cast<uint64_t>(output[i]);
    p.metadata = reinterpret_cast<uint64_t>(sequence_meta);
    p.workspace = reinterpret_cast<uint64_t>(AscendC::GetUserWorkspace(workspace));
#if CATLASS_ARCH == 2201 && defined(DTYPE_B)
    if constexpr (std::is_same_v<DTYPE_B, bfloat16_t>) {
        Gdn2::Native128{}(p);
        return;
    }
#endif
    if (p.paddedDim == 64) Gdn2::Kernel<64>{}(p);
    else if (p.paddedDim == 128) Gdn2::Kernel<128>{}(p);
    else Gdn2::Kernel<256>{}(p);
}
