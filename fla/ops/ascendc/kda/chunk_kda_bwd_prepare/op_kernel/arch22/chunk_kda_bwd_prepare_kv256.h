// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "../../../chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/fast_cube_kv256.h"
#include "../chunk_kda_bwd_prepare_struct.h"

namespace KDA::Arch22::PreparePipeline {

constexpr uint64_t PREP_KV256_DO_BYTES = 64ULL * 1024ULL;   // 64x256 FP32
constexpr uint64_t PREP_KV256_DA_BYTES = 16ULL * 1024ULL;   // 64x64 FP32
constexpr uint64_t PREP_KV256_SLOT_BYTES = PREP_KV256_DO_BYTES + PREP_KV256_DA_BYTES; // 80 KiB

__aicore__ inline void PrepKv256TaskCoords(const KDA::ChunkKdaBwdPrepareTilingData &t,
                                           AscendC::GlobalTensor<int64_t> &cuMeta,
                                           AscendC::GlobalTensor<int64_t> &indexMeta,
                                           uint64_t task, uint64_t &token, uint64_t &state, uint32_t &rows) {
    const uint64_t denseChunks = t.denseChunkNum ? static_cast<uint64_t>(t.denseChunkNum) : 1ULL;
    const uint64_t nv = static_cast<uint64_t>(t.NV);
    const uint64_t chunk = task / nv;
    const uint64_t head = task % nv;
    const uint64_t batch = t.isVariable ? 0ULL : (chunk / denseChunks);
    uint64_t begin = t.isVariable ? 0ULL : ((chunk % denseChunks) * 64ULL);
    uint64_t end = static_cast<uint64_t>(t.T);
    if (t.isVariable) {
        const int64_t seq = indexMeta.GetValue(chunk * 2);
        const int64_t local = indexMeta.GetValue(chunk * 2 + 1);
        begin = static_cast<uint64_t>(cuMeta.GetValue(seq) + local * 64);
        end = static_cast<uint64_t>(cuMeta.GetValue(seq + 1));
    }
    token = (batch * nv + head) * static_cast<uint64_t>(t.T) + begin;
    state = task * 256ULL * 256ULL;
    rows = (end - begin < 64ULL) ? static_cast<uint32_t>(end - begin) : 64U;
}

template <class GradT>
__aicore__ inline void PrepKv256PublishDo(
    const KDA::ChunkKdaBwdPrepareTilingData &t,
    AscendC::GlobalTensor<int64_t> &cuMeta,
    AscendC::GlobalTensor<int64_t> &indexMeta,
    AscendC::GlobalTensor<GradT> &doGm,
    GM_ADDR blockWs, uint32_t lane,
    AscendC::LocalTensor<float> doF, AscendC::LocalTensor<float> doRaw,
    event_t evVMte2, event_t evMte2V, event_t evVMte3, event_t evMte3V, event_t evMte3Mte2,
    uint64_t task, uint32_t slot, uint16_t doReadyBase) {
    using namespace AscendC;
    uint64_t token = 0, state = 0;
    uint32_t rows = 0;
    PrepKv256TaskCoords(t, cuMeta, indexMeta, task, token, state, rows);
    const uint32_t r0 = lane * 32U;
    const uint32_t cnt = (rows > r0) ? ((rows - r0 < 32U) ? (rows - r0) : 32U) : 0U;
    GlobalTensor<float> wsDo;
    wsDo.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(blockWs + slot * PREP_KV256_SLOT_BYTES));
    if (cnt < 32U) {
        Duplicate(doF, 0.0f, 32 * 256);
    }
    if (cnt > 0U) {
        SetFlag<HardEvent::V_MTE2>(evVMte2);
        WaitFlag<HardEvent::V_MTE2>(evVMte2);
        if constexpr (sizeof(GradT) == 4) {
            DataCopyExtParams cp{static_cast<uint16_t>(cnt), 256U * 4U, 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            DataCopyPad(doF, doGm[(token + r0) * 256ULL], cp, pad);
        } else {
            auto raw = doRaw.ReinterpretCast<GradT>();
            DataCopyExtParams cp{static_cast<uint16_t>(cnt), static_cast<uint32_t>(256U * sizeof(GradT)), 0, 0, 0};
            DataCopyPadExtParams<GradT> pad{false, 0, 0, GradT(0)};
            DataCopyPad(raw, doGm[(token + r0) * 256ULL], cp, pad);
        }
        SetFlag<HardEvent::MTE2_V>(evMte2V);
        WaitFlag<HardEvent::MTE2_V>(evMte2V);
        if constexpr (sizeof(GradT) != 4) {
            Cast(doF, doRaw.ReinterpretCast<GradT>(), RoundMode::CAST_NONE, cnt * 256U);
        }
    }
    SetFlag<HardEvent::V_MTE3>(evVMte3);
    WaitFlag<HardEvent::V_MTE3>(evVMte3);
    DataCopy(wsDo[r0 * 256U], doF, 32 * 256);
    SetFlag<HardEvent::MTE3_V>(evMte3V);
    WaitFlag<HardEvent::MTE3_V>(evMte3V);
    SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
    WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(static_cast<uint16_t>(doReadyBase + slot));
}

template <class GradT>
__aicore__ inline void RunPrepareKv256(const GeneralBwdPrepareBuffers &b, GM_ADDR cu, GM_ADDR indices,
                                       GM_ADDR workspace, const KDA::ChunkKdaBwdPrepareTilingData &t) {
    using namespace AscendC;
    constexpr uint16_t DO_READY = 0; // 0, 1
    constexpr uint16_t DO_FREE = 2;  // 2, 3
    constexpr uint16_t DA_READY = 4; // 4, 5
    constexpr uint16_t DA_FREE = 6;  // 6, 7

    const auto &l = t.pipeline;
    const uint64_t totalTasks = static_cast<uint64_t>(t.totalChunkNum) * static_cast<uint64_t>(t.NV);
    const uint64_t stride = static_cast<uint64_t>(l.blocks);

    GlobalTensor<int64_t> cuMeta, indexMeta;
    if (t.isVariable) {
        cuMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(cu));
        indexMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(indices));
    }

    if ASCEND_IS_AIV {
        const uint32_t block = GetBlockIdx() / 2U;
        const uint32_t lane = GetSubBlockIdx();
        GM_ADDR blockWs = workspace + static_cast<uint64_t>(block) * l.groupBytes;

        TPipe pipe;
        TBuf<TPosition::VECCALC> doF32Buf, doRawBuf, daBuf;
        pipe.InitBuffer(doF32Buf, 32 * 256 * 4); // 32 KiB (32 rows x 256 FP32)
        pipe.InitBuffer(doRawBuf, 32 * 256 * 4); // 32 KiB
        pipe.InitBuffer(daBuf, 32 * 64 * 4);     // 8 KiB (32 rows x 64 FP32)
        auto doF = doF32Buf.Get<float>();
        auto doRaw = doRawBuf.Get<float>();
        auto daL = daBuf.Get<float>();

        const event_t evMte2V = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
        const event_t evVMte2 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE2>());
        const event_t evVMte3 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE3>());
        const event_t evMte3V = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_V>());
        const event_t evMte3Mte2 = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_MTE2>());

        GlobalTensor<GradT> doGm;
        GlobalTensor<float> dAqkGm;
        doGm.SetGlobalBuffer(reinterpret_cast<__gm__ GradT *>(b.dO));
        dAqkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(b.dAqk));

        // Prologue: publish first task's dO into slot 0
        if (block < totalTasks) {
            PrepKv256PublishDo<GradT>(t, cuMeta, indexMeta, doGm, blockWs, lane, doF, doRaw,
                                      evVMte2, evMte2V, evVMte3, evMte3V, evMte3Mte2, block, 0, DO_READY);
        }

        uint64_t iter = 0;
        for (uint64_t task = block; task < totalTasks; task += stride, ++iter) {
            const uint32_t slot = static_cast<uint32_t>(iter & 1ULL);
            // Prefetch/cast next task's dO into slot^1 while AIC computes current task
            if (task + stride < totalTasks) {
                const uint32_t nextSlot = slot ^ 1U;
                if (iter + 1ULL >= 2ULL) {
                    CrossCoreWaitFlag<0x2, PIPE_MTE3>(static_cast<uint16_t>(DO_FREE + nextSlot));
                }
                PrepKv256PublishDo<GradT>(t, cuMeta, indexMeta, doGm, blockWs, lane, doF, doRaw,
                                          evVMte2, evMte2V, evVMte3, evMte3V, evMte3Mte2, task + stride, nextSlot, DO_READY);
            }

            // Consume current task's dAqk_raw[slot], scale & lower-triangular mask, write to b.dAqk
            uint64_t token = 0, state = 0;
            uint32_t rows = 0;
            PrepKv256TaskCoords(t, cuMeta, indexMeta, task, token, state, rows);
            const uint32_t r0 = lane * 32U;
            const uint32_t cnt = (rows > r0) ? ((rows - r0 < 32U) ? (rows - r0) : 32U) : 0U;

            CrossCoreWaitFlag<0x2, PIPE_MTE2>(DA_READY + slot);
            if (cnt > 0U) {
                GlobalTensor<float> wsDa;
                wsDa.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
                    blockWs + slot * PREP_KV256_SLOT_BYTES + PREP_KV256_DO_BYTES));
                DataCopy(daL, wsDa[r0 * 64U], cnt * 64U);
            }
            CrossCoreSetFlag<0x2, PIPE_MTE2>(DA_FREE + slot);

            if (cnt > 0U) {
                SetFlag<HardEvent::MTE2_V>(evMte2V);
                WaitFlag<HardEvent::MTE2_V>(evMte2V);
                Muls(daL, daL, t.scale, cnt * 64U);
                PipeBarrier<PIPE_V>();
                for (uint32_t r = 0; r < cnt; ++r) {
                    const uint32_t validCols = r0 + r + 1U;
                    if (validCols < 64U) {
                        uint64_t mask[2] = {~((1ULL << validCols) - 1ULL), 0ULL};
                        Duplicate(daL[r * 64U], 0.0f, mask, 1, 1, 8);
                    }
                }
                SetFlag<HardEvent::V_MTE3>(evVMte3);
                WaitFlag<HardEvent::V_MTE3>(evVMte3);
                DataCopy(dAqkGm[(token + r0) * 64ULL], daL, cnt * 64U);
                SetFlag<HardEvent::MTE3_V>(evMte3V);
                WaitFlag<HardEvent::MTE3_V>(evMte3V);
                SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
                WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
            }
        }

        // Drain outstanding DO_FREE credits from AIC
        for (uint64_t i = (iter > 2ULL ? iter - 2ULL : 0ULL); i < iter; ++i) {
            CrossCoreWaitFlag<0x2, PIPE_MTE3>(DO_FREE + static_cast<uint16_t>(i & 1ULL));
        }
        pipe.ReleaseEventID<HardEvent::MTE2_V>(evMte2V);
        pipe.ReleaseEventID<HardEvent::V_MTE2>(evVMte2);
        pipe.ReleaseEventID<HardEvent::V_MTE3>(evVMte3);
        pipe.ReleaseEventID<HardEvent::MTE3_V>(evMte3V);
        pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(evMte3Mte2);
    }

    if ASCEND_IS_AIC {
        const uint32_t block = GetBlockIdx();
        GM_ADDR blockWs = workspace + static_cast<uint64_t>(block) * l.groupBytes;
        Pipeline64::FastCube cube;
        cube.Init();

        uint64_t iter = 0;
        for (uint64_t task = block; task < totalTasks; task += stride, ++iter) {
            uint64_t token = 0, state = 0;
            uint32_t rows = 0;
            PrepKv256TaskCoords(t, cuMeta, indexMeta, task, token, state, rows);
            const uint32_t slot = static_cast<uint32_t>(iter & 1ULL);
            const uint64_t wsSlotAddr = reinterpret_cast<uint64_t>(blockWs) + slot * PREP_KV256_SLOT_BYTES;
            const uint64_t doSlotAddr = wsSlotAddr;
            const uint64_t daSlotAddr = wsSlotAddr + PREP_KV256_DO_BYTES;
            const uint64_t aqkAddr = reinterpret_cast<uint64_t>(b.aqk) + token * 64ULL * 4ULL;
            const uint64_t vNewAddr = reinterpret_cast<uint64_t>(b.vNew) + token * 256ULL * 4ULL;
            const uint64_t hBaseAddr = reinterpret_cast<uint64_t>(b.h) + state * 4ULL;
            const uint64_t dvAddr = reinterpret_cast<uint64_t>(b.dvLocal) + token * 256ULL * 4ULL;
            const uint64_t dqAddr = reinterpret_cast<uint64_t>(b.dqRaw) + token * 256ULL * 4ULL;

            CrossCoreWaitFlag<0x2, PIPE_MTE2>(DO_READY + slot);
            // Pin dO[64, 256] (64 KiB at res[0]) and aqk[64, 64] (16 KiB at res[16384]) in L1
            cube.BeginRes();
            cube.LoadRes(0, doSlotAddr, 64, 256, 64, 256, 256, true);
            cube.LoadRes(16384, aqkAddr, rows, 64, 64, 64, 64, true);
            cube.ReadyRes();
            // dO_fp32[slot] is now safely in L1; release slot immediately for AIV
            CrossCoreSetFlag<0x2, PIPE_MTE2>(DO_FREE + slot);

            // 1. dAqk_raw[64, 64] = dO[64, 256] @ v_new[64, 256]^T
            if (iter >= 2ULL) {
                CrossCoreWaitFlag<0x2, PIPE_FIX>(DA_FREE + slot);
            }
            cube.Gemm(0, 0, false, true, 0, 4096,
                      vNewAddr, 256, true, true, 0, 0,
                      daSlotAddr, 64, true,
                      64, 64, 256, 64, rows, 256);
            CrossCoreSetFlag<0x2, PIPE_FIX>(DA_READY + slot);

            // 2. dv_local[rows, 256] = aqk^T[64, 64] @ dO[64, 256] (2 tiles of 64x128)
            cube.Gemm(0, 0, true, true, 16384, 0,
                      0, 0, false, true, 0, 0,
                      dvAddr, 256, true,
                      64, 128, 64, rows, 128, 64);
            cube.Gemm(0, 0, true, true, 16384, 0,
                      0, 0, false, true, 8192, 0,
                      dvAddr + 128ULL * 4ULL, 256, true,
                      64, 128, 64, rows, 128, 64);

            // 3. dq_raw[rows, 256] = dO[64, 256] @ h^T[256, 256] (2 tiles of 64x128)
            if (t.stateVFirst == 0U) {
                // h is [K=256, V=256], B = h^T => physical [n=128, k=256], tb = true
                cube.Gemm(0, 0, false, true, 0, 4096,
                          hBaseAddr, 256, true, false, 0, 0,
                          dqAddr, 256, true,
                          64, 128, 256, rows, 128, 256);
                cube.Gemm(0, 0, false, true, 0, 4096,
                          hBaseAddr + 128ULL * 256ULL * 4ULL, 256, true, false, 0, 0,
                          dqAddr + 128ULL * 4ULL, 256, true,
                          64, 128, 256, rows, 128, 256);
            } else {
                // h is [V=256, K=256], B = h => physical [k=256, n=128], tb = false
                cube.Gemm(0, 0, false, true, 0, 4096,
                          hBaseAddr, 256, false, false, 0, 0,
                          dqAddr, 256, true,
                          64, 128, 256, rows, 128, 256);
                cube.Gemm(0, 0, false, true, 0, 4096,
                          hBaseAddr + 128ULL * 4ULL, 256, false, false, 0, 0,
                          dqAddr + 128ULL * 4ULL, 256, true,
                          64, 128, 256, rows, 128, 256);
            }
            cube.EndRes();
        }

        // Drain outstanding DA_FREE credits from AIV
        for (uint64_t i = (iter > 2ULL ? iter - 2ULL : 0ULL); i < iter; ++i) {
            CrossCoreWaitFlag<0x2, PIPE_FIX>(DA_FREE + static_cast<uint16_t>(i & 1ULL));
        }
        cube.End();
    }
}

} // namespace KDA::Arch22::PreparePipeline
