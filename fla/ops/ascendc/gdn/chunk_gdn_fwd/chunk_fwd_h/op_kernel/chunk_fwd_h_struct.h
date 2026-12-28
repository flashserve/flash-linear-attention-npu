/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file chunk_fwd_h_struct.h
 * \brief Host-side plain tiling data used by the framework-independent size calculator.
 *
 * Kernel code uses the framework-generated ChunkFwdHTilingData. Keeping
 * a differently named host structure avoids shadowing that generated type.
 */

#ifndef CHUNK_FWD_H_STRUCT_H
#define CHUNK_FWD_H_STRUCT_H

#include <cstdint>

// Reserved compatibility capacity for the retired per-core boundary table.
constexpr int64_t CHUNK_FWD_H_MAX_CORE_BOUNDS = 32;

namespace GDN {
// Runtime layout codes shared by this operator's host and kernels.
namespace FwdHLayout {
enum Layout : int64_t {
    BNSD = 0,
    BSND = 1,
};
} // namespace FwdHLayout

} // namespace GDN

struct ChunkFwdHPlainTilingData {
    int64_t batch;
    int64_t seqlen;
    int64_t kNumHead;
    int64_t vNumHead;
    int64_t kHeadDim;
    int64_t vHeadDim;
    int64_t chunkSize;
    bool useInitialState;
    bool storeFinalState;
    int64_t isVariedLen;
    int64_t shapeBatch;
    int64_t tokenBatch;
    int64_t layout;
    int64_t vWorkspaceOffset;
    int64_t vUpdateWorkspaceOffset;
    int64_t kDecayWorkspaceOffset;
    int64_t hWorkspaceOffset;
    // Reserved compatibility fields. coreBoundCount=0 selects uniform partitioning.
    // 否则 coreTaskBounds[i] 为核 i 的 head 任务区间右端（begin=上一核 end，核 0 begin=0），
    // 份数恒等于 blockDim。
    int64_t coreBoundCount;
    int64_t coreTaskBounds[CHUNK_FWD_H_MAX_CORE_BOUNDS];
    // gated 引擎启用位（与 op_host TILING_DATA 版同步——tiling.cpp 逐字段拷贝）：
    // host gatedEligible 原样落盘，kernel 分派以此为准（充分条件）。
    int64_t gatedEngine;
    int64_t cpSegments;
    int64_t cpWorkspaceOffset;
};

#endif // CHUNK_FWD_H_STRUCT_H
