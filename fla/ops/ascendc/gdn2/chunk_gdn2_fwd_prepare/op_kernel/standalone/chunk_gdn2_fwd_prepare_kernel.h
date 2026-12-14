/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#ifndef CHUNK_GDN2_FWD_PREPARE_KERNEL_H
#define CHUNK_GDN2_FWD_PREPARE_KERNEL_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#include "chunk_gdn2_fwd_prepare_policy.h"
#include "chunk_gdn2_fwd_prepare_struct.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "arch35/chunk_gdn2_fwd_prepare_cube.h"
#include "arch35/chunk_gdn2_fwd_prepare_vec.h"
#else
#include "arch22/chunk_gdn2_fwd_prepare_cube.h"
#include "arch22/chunk_gdn2_fwd_prepare_vec.h"
#endif

namespace Gdn2Prepare {

template <int DTYPE>
struct PrepareStorageType;

template <>
struct PrepareStorageType<CHUNK_GDN2_FWD_PREPARE_TPL_BF16> {
    using type = bfloat16_t;
};

template <>
struct PrepareStorageType<CHUNK_GDN2_FWD_PREPARE_TPL_FP32> {
    using type = float;
};

template <typename GateT, typename BetaT, typename CompilePolicy>
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
__aicore__ inline void RunPrepare(const PrepareKernelArgs &args, bool dualBank = false)
#else
__aicore__ inline void RunPrepare(const PrepareKernelArgs &args)
#endif
{
    if ASCEND_IS_AIV {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
        Arch35::ChunkGdn2FwdPrepareVec<GateT, BetaT, CompilePolicy> vec;
        AscendC::TPipe pipe;
        vec.Init(args, &pipe);
#else
        AscendC::TPipe pipe;
        Arch22::ChunkGdn2FwdPrepareVec<GateT, BetaT, CompilePolicy> vec;
        vec.Init(args, &pipe);
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if constexpr (!CompilePolicy::fp16 && CompilePolicy::useExp2 &&
                      CompilePolicy::gateMode == GateMode::SafeSigmoid &&
                      CompilePolicy::normMode == QkNormMode::Identity) {
            if (dualBank) {
                vec.ProcessDual();
            } else {
                vec.Process();
            }
        } else {
            vec.Process();
        }
#else
        vec.Process();
#endif
    }

    if ASCEND_IS_AIC {
        if (args.tiling.stopStage < 2) return;
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
        Arch35::ChunkGdn2FwdPrepareCube<CompilePolicy> cube;
        AscendC::TPipe pipe;
        cube.Init(args, &pipe);
#else
        AscendC::TPipe pipe;
        Arch22::ChunkGdn2FwdPrepareCube<CompilePolicy> cube;
        cube.Init(args, &pipe);
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
        if constexpr (!CompilePolicy::fp16 && CompilePolicy::useExp2 &&
                      CompilePolicy::gateMode == GateMode::SafeSigmoid &&
                      CompilePolicy::normMode == QkNormMode::Identity) {
            if (dualBank) {
                cube.ProcessDual();
            } else {
                cube.Process();
            }
        } else {
            cube.Process();
        }
#else
        cube.Process();
#endif
    }
}

} // namespace Gdn2Prepare

#endif // CHUNK_GDN2_FWD_PREPARE_KERNEL_H
