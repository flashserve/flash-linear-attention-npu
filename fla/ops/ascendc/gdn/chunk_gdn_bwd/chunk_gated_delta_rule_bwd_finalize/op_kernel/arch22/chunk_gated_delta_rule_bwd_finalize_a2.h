#ifndef GDN_BWD_FINALIZE_A2_H
#define GDN_BWD_FINALIZE_A2_H

#include "chunk_gated_delta_rule_bwd_finalize_struct.h"

#include "kernel_operator.h"
#include "chunk_gated_delta_rule_bwd_finalize_workspace.h"
#include "chunk_gated_delta_rule_bwd_finalize_qk_tail.h"

// 私有适配结构，不复用其它算子的生成 tiling ABI。
struct ChunkBwdDqkwgTilingData {
    int64_t layout;
    uint64_t B, HV, HK, T, K, V, BT, numChunks;
    float scale;
    uint32_t mul0RowNum, aicCoreNum, hkPartitions;
    uint64_t wsMm3Offset, wsMm4Offset, wsMm6Offset, wsMm5Offset;
    uint64_t wsMm7Offset, wsDsTempOffset, wsDgLastOffset, isVarLen;
};

#include "dq/chunk_bwd_dqkwg_cube.h"
#include "dq/chunk_bwd_dqkwg_vector.h"
#include "wy/prepare_wy_repr_bwd_cube.h"
#include "wy/prepare_wy_repr_bwd_vector.h"

namespace GDN {

constexpr float A2_FINALIZE_LN2 = 0.6931471805599453f;

template <class QT>
__aicore__ inline ChunkBwdDqkwgTilingData A2FinalizeDqTiling(
    const ChunkGatedDeltaRuleBwdFinalizeTilingData &t)
{
    ChunkBwdDqkwgTilingData d{};
    d.layout = t.layout;
    d.B = t.B; d.HV = t.HV; d.HK = t.HK; d.T = t.T;
    d.K = t.K; d.V = t.V; d.BT = t.chunkSize;
    d.numChunks = t.isVariable != 0 ? t.totalChunkNum : t.chunkNumForT;
    d.scale = t.scale;
    d.mul0RowNum = t.V == 256 ? 16 : 32;
    d.aicCoreNum = AscendC::GetBlockNum();
    d.hkPartitions = static_cast<uint32_t>(A2FinalizeDqPartitionCount(t, d.aicCoreNum));
    d.isVarLen = t.isVariable;
    const uint64_t dqHeads = A2FinalizeWorkspaceLayout::DqWorkspaceHeads(
        t, d.aicCoreNum, d.hkPartitions, sizeof(QT));
    const uint64_t btk = d.aicCoreNum * dqHeads * d.BT * d.K * sizeof(QT);
    const uint64_t btb = d.aicCoreNum * dqHeads * d.BT * d.BT * sizeof(QT);
    uint64_t offset = 0;
    d.wsMm3Offset = offset; offset += btb;
    d.wsMm4Offset = offset; offset += btk;
    d.wsMm6Offset = offset; offset += btk;
    d.wsMm5Offset = offset; offset += btk;
    d.wsMm7Offset = offset; offset += btk;
    d.wsDsTempOffset = offset; offset += btb;
    d.wsDgLastOffset = offset;
    return d;
}

__aicore__ inline int64_t A2FinalizeVectorRows(int64_t bt, int64_t cols, int64_t factor, uint32_t elementBytes)
{
    int64_t row = bt / 2;
    while (row >= 8) {
        const int64_t matrixBytes = row * cols * elementBytes;
        const int64_t scalarBytes = (row * 4 + 31) / 32 * 32;
        const int64_t tempBytes = factor * row * cols * 4 + 3 * scalarBytes + row * 32;
        if (matrixBytes <= 16 * 1024 && tempBytes <= 128 * 1024) {
            break;
        }
        row /= 2;
    }
    return row;
}

template <class QT>
__aicore__ inline PrepareWyReprBwdTilingData A2FinalizeWyTiling(
    const ChunkGatedDeltaRuleBwdFinalizeTilingData &t)
{
    PrepareWyReprBwdTilingData w{};
    w.layout = t.layout;
    w.B = t.B; w.HV = t.HV; w.HK = t.HK; w.groupSize = t.headRatio;
    w.T = t.T; w.K = t.K; w.V = t.V; w.chunkSize = t.chunkSize;
    w.chunkNum = t.totalChunkNum;
    w.chunkNumPerB = t.isVariable != 0 ? 0 : t.chunkNumForT;
    w.isVariable = t.isVariable;
    w.workspaceBufferCount = 4;
    w.kBytes = t.chunkSize * t.K * sizeof(QT);
    w.vBytes = t.chunkSize * t.V * sizeof(QT);
    w.mBytes = t.chunkSize * t.chunkSize * sizeof(QT);
    int64_t offset = 0;
    w.kbgOffset = offset; offset += w.kBytes;
    w.vbOffset = offset; offset += w.vBytes;
    w.kbetaOffset = offset; offset += w.kBytes;
    w.dkbgOffset = offset; offset += w.kBytes;
    w.dvbOffset = offset; offset += w.vBytes;
    w.da1Offset = offset; offset += w.mBytes;
    w.da2Offset = offset; offset += w.mBytes;
    w.da4Offset = offset; offset += w.mBytes;
    w.da5Offset = offset; offset += w.mBytes;
    w.da6Offset = offset; offset += w.mBytes;
    w.dOffset = offset; offset += w.mBytes;
    w.dkbOffset = offset; offset += w.kBytes;
    w.dkOffset = offset; offset += w.kBytes;
    w.workspaceSlotSize = offset;
    w.kktOffset = 4 * offset;
    w.workspaceCoreSize = w.kktOffset + 4 * w.mBytes;
    w.kVecRow = A2FinalizeVectorRows(t.chunkSize, t.K, 2, sizeof(QT));
    w.vVecRow = A2FinalizeVectorRows(t.chunkSize, t.V, 2, sizeof(QT));
    w.mVecRow = A2FinalizeVectorRows(t.chunkSize, t.chunkSize, 4, sizeof(QT));
    w.kktVecRow = A2FinalizeVectorRows(t.chunkSize, t.chunkSize, 3, sizeof(QT));
    return w;
}

template <typename DT>
__aicore__ inline void A2FinalizeCopyOut(
    const AscendC::GlobalTensor<DT> &dst, const AscendC::LocalTensor<DT> &src,
    int64_t offset, uint32_t count)
{
    AscendC::DataCopyExtParams copy{1, count * static_cast<uint32_t>(sizeof(DT)), 0, 0, 0};
    AscendC::DataCopyPad(dst[offset], src, copy);
}

// S0：仅转换 g/beta 的计算 dtype 和 state_v_first 布局，不改变公开输入。
template <typename QT, typename GT, bool USE_EXP2>
__aicore__ inline void A2FinalizePrepare(
    GM_ADDR g, GM_ADDR beta, GM_ADDR h, GM_ADDR dh, GM_ADDR workspace,
    const ChunkGatedDeltaRuleBwdFinalizeTilingData &t,
    const A2FinalizeWorkspaceLayout &layout, AscendC::TPipe &pipe)
{
    constexpr uint32_t TILE = 1024;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inputBuf, floatBuf;
    pipe.InitBuffer(inputBuf, TILE * sizeof(float));
    pipe.InitBuffer(floatBuf, TILE * sizeof(float));
    auto input = inputBuf.Get<GT>();
    auto output = floatBuf.Get<float>();
    AscendC::GlobalTensor<GT> gGm, betaGm;
    AscendC::GlobalTensor<float> g32Gm, beta32Gm;
    gGm.SetGlobalBuffer(reinterpret_cast<__gm__ GT *>(g));
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ GT *>(beta));
    g32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace + layout.gOffset));
    beta32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace + layout.betaOffset));
    const int64_t physicalAiv = AscendC::GetBlockIdx();
    const int64_t aivNum = AscendC::GetBlockNum() * 2;
    const int64_t scalarCount = t.B * t.HV * t.T;
    for (int64_t start = physicalAiv * TILE; start < scalarCount; start += aivNum * TILE) {
        const uint32_t count = static_cast<uint32_t>(scalarCount - start < TILE ? scalarCount - start : TILE);
        A2FinalizeCopyIn(input, gGm, start, count);
        AscendC::PipeBarrier<PIPE_ALL>();
        if constexpr (std::is_same<GT, float>::value) {
            AscendC::Adds(output, input, 0.0f, count);
        } else {
            AscendC::Cast(output, input, AscendC::RoundMode::CAST_NONE, count);
        }
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (USE_EXP2) {
            AscendC::Muls(output, output, A2_FINALIZE_LN2, count);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        A2FinalizeCopyOut(g32Gm, output, start, count);
        AscendC::PipeBarrier<PIPE_ALL>();
        A2FinalizeCopyIn(input, betaGm, start, count);
        AscendC::PipeBarrier<PIPE_ALL>();
        if constexpr (std::is_same<GT, float>::value) {
            AscendC::Adds(output, input, 0.0f, count);
        } else {
            AscendC::Cast(output, input, AscendC::RoundMode::CAST_NONE, count);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::PipeBarrier<PIPE_ALL>();
        A2FinalizeCopyOut(beta32Gm, output, start, count);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    pipe.Reset();

    if (t.stateVFirst != 0) {
        AscendC::TBuf<AscendC::TPosition::VECCALC> stateInputBuf, stateOutputBuf;
        const uint32_t elems = static_cast<uint32_t>(t.K * t.V);
        pipe.InitBuffer(stateInputBuf, elems * sizeof(QT));
        pipe.InitBuffer(stateOutputBuf, elems * sizeof(QT));
        auto stateInput = stateInputBuf.Get<QT>();
        auto stateOutput = stateOutputBuf.Get<QT>();
        AscendC::GlobalTensor<QT> hGm, dhGm, hStandardGm, dhStandardGm;
        hGm.SetGlobalBuffer(reinterpret_cast<__gm__ QT *>(h));
        dhGm.SetGlobalBuffer(reinterpret_cast<__gm__ QT *>(dh));
        hStandardGm.SetGlobalBuffer(reinterpret_cast<__gm__ QT *>(workspace + layout.hOffset));
        dhStandardGm.SetGlobalBuffer(reinterpret_cast<__gm__ QT *>(workspace + layout.dhOffset));
        const int64_t stateCount = t.totalChunkNum * t.HV;
        for (int64_t state = physicalAiv; state < stateCount; state += aivNum) {
            for (int32_t which = 0; which < 2; ++which) {
                auto &src = which == 0 ? hGm : dhGm;
                auto &dst = which == 0 ? hStandardGm : dhStandardGm;
                AscendC::DataCopy(stateInput, src[state * elems], elems);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t ki = 0; ki < static_cast<uint32_t>(t.K); ++ki) {
                    for (uint32_t vi = 0; vi < static_cast<uint32_t>(t.V); ++vi) {
                        stateOutput.SetValue(ki * t.V + vi, stateInput.GetValue(vi * t.K + ki));
                    }
                }
                AscendC::DataSyncBarrier<AscendC::MemDsbT::UB>();
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(dst[state * elems], stateOutput, elems);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        pipe.Reset();
    }
}

// S3：每个 (chunk, head group) 仅有一个 AIV owner；chunk64/128 统一选择 128/64 个 head。
template <typename GT, bool USE_BETA_SIGMOID, uint32_t CHUNK_SIZE>
__aicore__ inline void A2FinalizeGateTail(
    GM_ADDR betaRaw, GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
    GM_ADDR dbeta, GM_ADDR dg, GM_ADDR workspace,
    const ChunkGatedDeltaRuleBwdFinalizeTilingData &t,
    const A2FinalizeWorkspaceLayout &layout, AscendC::TPipe &pipe)
{
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    static_assert(CHUNK_SIZE == 64 || CHUNK_SIZE == 128, "GateTail chunk class is unsupported");
    constexpr uint32_t HEAD_BATCH = CHUNK_SIZE == 64 ? 128 : 64;
    constexpr uint32_t MAX_ELEMENTS = 8192;
    static_assert(CHUNK_SIZE * HEAD_BATCH == MAX_ELEMENTS, "GateTail chunk/head product mismatch");
    constexpr uint32_t REGION_BYTES = MAX_ELEMENTS * sizeof(float);
    constexpr uint32_t SCALAR_BYTES = 128 * sizeof(float);
    constexpr uint32_t BUFFER_BYTES = 128 * 1024;
    constexpr uint32_t LEFT_OFFSET = 0;
    constexpr uint32_t RIGHT_OFFSET = LEFT_OFFSET + REGION_BYTES;
    // Add 原地写 left；right 在 Add/PIPE_V 后复用为 scan，逆 Gather/PIPE_ALL 后复用为 result。
    constexpr uint32_t VALUES_OFFSET = LEFT_OFFSET;
    constexpr uint32_t SCAN_OFFSET = RIGHT_OFFSET;
    constexpr uint32_t TRANSPOSE_OFFSET = SCAN_OFFSET + REGION_BYTES;
    constexpr uint32_t OUTPUT_OFFSET = TRANSPOSE_OFFSET + REGION_BYTES;
    constexpr uint32_t RESULT_OFFSET = SCAN_OFFSET;
    // DG 的 MTE3/PIPE_ALL 后，DBeta 仅占 values 首 S 字节，四个小向量取其后方。
    constexpr uint32_t RAW_OFFSET = VALUES_OFFSET + SCALAR_BYTES;
    constexpr uint32_t SIGMOID_OFFSET = RAW_OFFSET + SCALAR_BYTES;
    constexpr uint32_t ONES_OFFSET = SIGMOID_OFFSET + SCALAR_BYTES;
    constexpr uint32_t BETA_EFF_OFFSET = ONES_OFFSET + SCALAR_BYTES;
    // 正向 Gather/PIPE_V 后旧 values 已死；seed 只供首轮 scan Add，逆 Gather 才覆盖。
    constexpr uint32_t SEED_OFFSET = VALUES_OFFSET;
    constexpr uint32_t END_OFFSET = OUTPUT_OFFSET + REGION_BYTES;
    static_assert(sizeof(GT) <= sizeof(float), "GateTail GT exceeds reserved float storage");
    static_assert(sizeof(uint32_t) == sizeof(float), "GateTail index region width mismatch");
    static_assert(REGION_BYTES % 32 == 0 && SCALAR_BYTES % 32 == 0 &&
                  (HEAD_BATCH * sizeof(float)) % 32 == 0, "GateTail UB regions must be block aligned");
    static_assert(END_OFFSET <= BUFFER_BYTES, "GateTail UB regions exceed buffer capacity");
    static_assert(5 * SCALAR_BYTES <= REGION_BYTES && HEAD_BATCH * sizeof(float) <= SCALAR_BYTES,
                  "GateTail temporary aliases exceed values region");
    pipe.InitBuffer(buf, BUFFER_BYTES);
    auto left = buf.GetWithOffset<float>(MAX_ELEMENTS, LEFT_OFFSET);
    auto right = buf.GetWithOffset<float>(MAX_ELEMENTS, RIGHT_OFFSET);
    auto values = buf.GetWithOffset<float>(MAX_ELEMENTS, VALUES_OFFSET);
    auto scanBlocks = buf.GetWithOffset<float>(MAX_ELEMENTS, SCAN_OFFSET);
    auto transposeOffsets = buf.GetWithOffset<uint32_t>(MAX_ELEMENTS, TRANSPOSE_OFFSET);
    auto outputOffsets = buf.GetWithOffset<uint32_t>(MAX_ELEMENTS, OUTPUT_OFFSET);
    auto result = buf.GetWithOffset<GT>(MAX_ELEMENTS, RESULT_OFFSET);
    auto raw = buf.GetWithOffset<GT>(128, RAW_OFFSET);
    auto sigmoid = buf.GetWithOffset<float>(128, SIGMOID_OFFSET);
    auto ones = buf.GetWithOffset<float>(128, ONES_OFFSET);
    auto betaEff = buf.GetWithOffset<float>(128, BETA_EFF_OFFSET);
    auto seed = buf.GetWithOffset<float>(HEAD_BATCH, SEED_OFFSET);
    const uint32_t chunkSize = static_cast<uint32_t>(t.chunkSize);
    AscendC::SetMaskNorm();
    AscendC::ResetMask();
    constexpr uint32_t HEAD_LOG2 = CHUNK_SIZE == 64 ? 7U : 6U;
    static_assert((1U << HEAD_LOG2) == HEAD_BATCH, "GateTail index head radix mismatch");
    constexpr uint32_t chunkLog2 = CHUNK_SIZE == 64 ? 6U : 7U;
    const int32_t indexCount = static_cast<int32_t>(chunkSize * HEAD_BATCH);
    // 数据搬入前暂借 left/right 作 base/tmp；所有 reinterpret 只改视图，不转换数值。
    auto indexBase = left.ReinterpretCast<int32_t>();
    auto indexBaseU = indexBase.ReinterpretCast<uint32_t>();
    auto indexTmp = right.ReinterpretCast<uint32_t>();
    auto indexTmpI = indexTmp.ReinterpretCast<int32_t>();
    auto transposeOffsetsI = transposeOffsets.ReinterpretCast<int32_t>();
    auto outputOffsetsI = outputOffsets.ReinterpretCast<int32_t>();
    AscendC::CreateVecIndex<int32_t>(indexBase, int32_t(0), static_cast<uint32_t>(indexCount));
    AscendC::PipeBarrier<PIPE_V>();
    // i=u*HB+r：tmp=u*4，dst=r*BT*4。高位截断后的右移必须保持 unsigned。
    AscendC::ShiftRight<uint32_t>(indexTmp, indexBaseU, uint32_t(HEAD_LOG2), indexCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftLeft<uint32_t>(indexTmp, indexTmp, uint32_t(2), indexCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftLeft<uint32_t>(transposeOffsets, indexBaseU, uint32_t(32U - HEAD_LOG2), indexCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight<uint32_t>(transposeOffsets, transposeOffsets,
                                uint32_t(30U - HEAD_LOG2 - chunkLog2), indexCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add<int32_t>(transposeOffsetsI, transposeOffsetsI, indexTmpI, indexCount);
    AscendC::PipeBarrier<PIPE_V>();
    // i=u*BT+r：同一 base 构造逆表；上一 Add 的 tmp 读取完成后才重写 tmp。
    AscendC::ShiftRight<uint32_t>(indexTmp, indexBaseU, uint32_t(chunkLog2), indexCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftLeft<uint32_t>(indexTmp, indexTmp, uint32_t(2), indexCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftLeft<uint32_t>(outputOffsets, indexBaseU, uint32_t(32U - chunkLog2), indexCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight<uint32_t>(outputOffsets, outputOffsets,
                                uint32_t(30U - chunkLog2 - HEAD_LOG2), indexCount);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add<int32_t>(outputOffsetsI, outputOffsetsI, indexTmpI, indexCount);
    AscendC::PipeBarrier<PIPE_V>();
    // 关闭 base/tmp 的 V 读取后才允许后续 MTE2 重用；临时事件成对归还。
    const auto indexScratchFree = pipe.AllocEventID<AscendC::HardEvent::V_MTE2>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(indexScratchFree);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(indexScratchFree);
    pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(indexScratchFree);
    AscendC::SetMaskNorm();
    AscendC::ResetMask();
    AscendC::GlobalTensor<float> dg1Gm, dg2Gm, dbetaGm, betaEffGm;
    AscendC::GlobalTensor<GT> dbetaOutGm, dgOutGm, betaRawGm;
    dg1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
        std::is_same<GT, float>::value ? dg : workspace + layout.dgDqOffset));
    dg2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace + layout.dgWyOffset));
    dbetaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
        std::is_same<GT, float>::value ? dbeta : workspace + layout.dbetaOffset));
    dgOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ GT *>(dg));
    dbetaOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ GT *>(dbeta));
    if constexpr (USE_BETA_SIGMOID) {
        betaRawGm.SetGlobalBuffer(reinterpret_cast<__gm__ GT *>(betaRaw));
        betaEffGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace + layout.betaOffset));
    }
    const auto wyTiling = A2FinalizeWyTiling<uint16_t>(t);
    const int64_t aivNum = AscendC::GetBlockNum() * 2;
    const int64_t headGroups = (t.HV + HEAD_BATCH - 1) / HEAD_BATCH;
    for (int64_t work = AscendC::GetBlockIdx(); work < t.totalChunkNum * headGroups; work += aivNum) {
        const int64_t chunk = work / headGroups;
        const int64_t hv = (work % headGroups) * HEAD_BATCH;
        const uint32_t heads = static_cast<uint32_t>(t.HV - hv < HEAD_BATCH ? t.HV - hv : HEAD_BATCH);
        PrepareWyReprBwdTaskInfo task;
        PrepareWyReprBwdGetTaskInfo(cuSeqlens, chunkIndices, wyTiling, chunk, task);
        const uint32_t rows = task.curChunkSize;
        const uint32_t elements = chunkSize * HEAD_BATCH;
        // All padding and absent head lanes are initialized before the transpose.
        AscendC::Duplicate(left, 0.0f, elements);
        AscendC::Duplicate(right, 0.0f, elements);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t lane = 0; lane < heads; ++lane) {
            const int64_t base = (hv + lane) * t.T + task.valueBos;
            A2FinalizeCopyIn(left[lane * chunkSize], dg1Gm, base, rows);
            A2FinalizeCopyIn(right[lane * chunkSize], dg2Gm, base, rows);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Add(values, left, right, elements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(scanBlocks, values, transposeOffsets, 0, elements);
        AscendC::PipeBarrier<PIPE_V>();
        if (rows > 0) {
            AscendC::Duplicate(seed, 0.0f, HEAD_BATCH);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetMaskCount();
            AscendC::SetVectorMask<float>(0, HEAD_BATCH);
            const AscendC::BinaryRepeatParams scanParams{1, 1, 1, 8, 8, 8};
            for (uint32_t row = rows; row > 0; --row) {
                auto prefix = row == rows ? seed : scanBlocks[row * HEAD_BATCH];
                AscendC::Add<float, false>(
                    scanBlocks[(row - 1) * HEAD_BATCH], prefix, scanBlocks[(row - 1) * HEAD_BATCH],
                    AscendC::MASK_PLACEHOLDER, 1, scanParams);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetMaskNorm();
            AscendC::ResetMask();
        }
        AscendC::Gather(values, scanBlocks, outputOffsets, 0, elements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::PipeBarrier<PIPE_ALL>();
        if constexpr (!std::is_same<GT, float>::value) {
            AscendC::Cast(result, values, AscendC::RoundMode::CAST_RINT, elements);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t lane = 0; lane < heads; ++lane) {
            const int64_t base = (hv + lane) * t.T + task.valueBos;
            if constexpr (std::is_same<GT, float>::value) {
                A2FinalizeCopyOut(dgOutGm, values[lane * chunkSize], base, rows);
            } else {
                A2FinalizeCopyOut(dgOutGm, result[lane * chunkSize], base, rows);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        // FP32 WY 已按原 Adds(+0) 写出，关闭 sigmoid 时该尾段只搬运同一组字节。
        if constexpr (!std::is_same<GT, float>::value || USE_BETA_SIGMOID) {
            for (uint32_t lane = 0; lane < heads; ++lane) {
                const int64_t base = (hv + lane) * t.T + task.valueBos;
                A2FinalizeCopyIn(values, dbetaGm, base, rows);
                if constexpr (USE_BETA_SIGMOID) {
                    A2FinalizeCopyIn(raw, betaRawGm, base, rows);
                    A2FinalizeCopyIn(betaEff, betaEffGm, base, rows);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                if constexpr (USE_BETA_SIGMOID) {
                    if constexpr (std::is_same<GT, float>::value) {
                        AscendC::Adds(sigmoid, raw, 0.0f, rows);
                    } else {
                        AscendC::Cast(sigmoid, raw, AscendC::RoundMode::CAST_NONE, rows);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    // d(beta_eff)/d(logit) = beta_eff * sigmoid(-logit).
                    // The saved beta includes the forward scale (1 or 2).
                    AscendC::Exp(sigmoid, sigmoid, rows);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(sigmoid, sigmoid, 1.0f, rows);
                    AscendC::Duplicate(ones, 1.0f, rows);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Div(sigmoid, ones, sigmoid, rows);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(sigmoid, sigmoid, betaEff, rows);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(values, values, sigmoid, rows);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                if constexpr (std::is_same<GT, float>::value) {
                    if constexpr (USE_BETA_SIGMOID) {
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    A2FinalizeCopyOut(dbetaOutGm, values, base, rows);
                } else {
                    AscendC::Cast(result, values, AscendC::RoundMode::CAST_RINT, rows);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::PipeBarrier<PIPE_ALL>();
                    A2FinalizeCopyOut(dbetaOutGm, result, base, rows);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
    pipe.Reset();
}

// S4：独占 (chunk, HK)，合并两条 DK 支路后执行可选 Q/K norm。
template <typename QT, bool USE_QK_L2NORM, bool IS_BSND = false>
__aicore__ inline void A2FinalizeQkTail(
    GM_ADDR q, GM_ADDR k, GM_ADDR qRstd, GM_ADDR kRstd,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR dq, GM_ADDR dk,
    GM_ADDR workspace, const ChunkGatedDeltaRuleBwdFinalizeTilingData &t,
    const A2FinalizeWorkspaceLayout &layout, AscendC::TPipe &pipe)
{
    constexpr uint32_t ROWS = std::is_same_v<QT, float> ? 16 : 32;
    constexpr uint32_t K = 128;
    constexpr uint32_t ELEMS = ROWS * K;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 112 * 1024);
    auto qInput = buf.GetWithOffset<QT>(ELEMS, 0);
    auto dqInput = buf.GetWithOffset<QT>(ELEMS, 8 * 1024);
    auto dkInput = buf.GetWithOffset<QT>(ELEMS, 16 * 1024);
    auto dkWyInput = buf.GetWithOffset<QT>(ELEMS, 24 * 1024);
    auto kInput = buf.GetWithOffset<QT>(ELEMS, 32 * 1024);
    auto gradQ = buf.GetWithOffset<float>(ELEMS, 40 * 1024);
    auto gradK = buf.GetWithOffset<float>(ELEMS, 56 * 1024);
    auto x = buf.GetWithOffset<float>(ELEMS, 72 * 1024);
    auto product = buf.GetWithOffset<float>(ELEMS, 88 * 1024);
    auto sum = buf.GetWithOffset<float>(ROWS, 104 * 1024);
    auto reduceWork = buf.GetWithOffset<float>(ROWS * 8, 105 * 1024);
    auto broadcast = buf.GetWithOffset<float>(ROWS * 8, 106 * 1024);
    A2FinalizeQkTailViews<QT> views{qInput, dqInput, dkInput, dkWyInput, kInput,
                                   gradQ, gradK, x, product, sum, reduceWork, broadcast};
    const bool reuseOutputs = A2FinalizeUseOutputReuse(t);
    const A2FinalizeQkTailArgs args{q, k, qRstd, kRstd,
        reuseOutputs ? dq : workspace + layout.dqOffset,
        reuseOutputs ? dk : workspace + layout.dkOffset, dq, dk, USE_QK_L2NORM, t.HK, t.T, IS_BSND};
    A2FinalizeQkTailGm<QT> gm;
    gm.Init(args, workspace + layout.dkWyOffset);
    const auto wyTiling = A2FinalizeWyTiling<QT>(t);
    const int64_t aivNum = AscendC::GetBlockNum() * 2;
    for (int64_t work = AscendC::GetBlockIdx(); work < t.totalChunkNum * t.HK; work += aivNum) {
        const int64_t chunk = work / t.HK;
        const int64_t hk = work % t.HK;
        PrepareWyReprBwdTaskInfo task;
        PrepareWyReprBwdGetTaskInfo(cuSeqlens, chunkIndices, wyTiling, chunk, task);
        for (uint32_t row = 0; row < task.curChunkSize; row += ROWS) {
            const uint32_t rows = task.curChunkSize - row < ROWS ? task.curChunkSize - row : ROWS;
            const int64_t scalarOffset = hk * t.T + task.keyBos + row;
            const int64_t offset = scalarOffset * K;
            A2FinalizeQkTailRows<QT, USE_QK_L2NORM, false, false, IS_BSND>(gm, views, scalarOffset, offset, rows);
        }
    }
    pipe.Reset();
}

template <typename QT, typename GT, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool USE_QK_L2NORM, bool USE_BETA_SIGMOID, bool USE_EXP2,
          bool ENABLE_MHA_OWNER = false, bool IS_BSND = false>
__aicore__ inline void A2FinalizeRun(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR vNew, GM_ADDR dO, GM_ADDR du,
    GM_ADDR g, GM_ADDR beta, GM_ADDR h, GM_ADDR dh, GM_ADDR a,
    GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaRaw,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dbeta, GM_ADDR dg,
    GM_ADDR workspace, const ChunkGatedDeltaRuleBwdFinalizeTilingData &runtimeTiling)
{
    // The existing host geometry/layout dispatch fixes these fields for this instance.
    // Keep a private copy so downstream helpers see the same compile-time constants.
    auto t = runtimeTiling;
    t.V = V_DIM;
    t.chunkSize = CHUNK_SIZE;
    t.layout = IS_BSND ? FinalizeLayout::BSND : FinalizeLayout::BNSD;
    const A2FinalizeWorkspaceLayout layout(t, AscendC::GetBlockNum(),
        std::is_same_v<GT, float>, sizeof(QT));
    if ASCEND_IS_AIC {
        if constexpr (std::is_same_v<QT, float>) AscendC::SetHF32Mode(false);
    }
    if ASCEND_IS_AIV {
        AscendC::TPipe pipe;
        A2FinalizePrepare<QT, GT, USE_EXP2>(g, beta, h, dh, workspace, t, layout, pipe);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SyncAll<false>();
    GM_ADDR standardH = t.stateVFirst != 0 ? workspace + layout.hOffset : h;
    GM_ADDR standardDh = t.stateVFirst != 0 ? workspace + layout.dhOffset : dh;
    const auto dqTiling = A2FinalizeDqTiling<QT>(t);
    const bool dqWideSchedule = !DqkwgUseU32Schedule(
        dqTiling.B, dqTiling.numChunks, dqTiling.HV, dqTiling.HK,
        dqTiling.aicCoreNum, dqTiling.hkPartitions);
    const bool reuseOutputs = A2FinalizeUseOutputReuse(t);
    const int64_t chunkDkBytes = A2FinalizeChunkDkScratchBytes(t, AscendC::GetBlockNum(), sizeof(QT));
    const uint32_t chunkDkSlots = A2FinalizeChunkDkScratchSlots(t, AscendC::GetBlockNum(), sizeof(QT));
    GM_ADDR dq1 = reuseOutputs ? dq : workspace + layout.dqOffset;
    GM_ADDR dk1 = reuseOutputs ? dk : workspace + layout.dkOffset;
    GM_ADDR dw = reuseOutputs ? dv : workspace + layout.dwOffset;
    GM_ADDR stageWorkspace = workspace + layout.stageOffset;
    if ASCEND_IS_AIC {
        ChunkBwdDqkwgCubeProcess<QT, float, IS_BSND> cube(
            q, k, vNew, standardH, dO, standardDh, du, cuSeqlens, chunkIndices,
            dq1, dk1, dw, stageWorkspace);
        cube.Init(dqTiling);
        if (dqWideSchedule) {
            cube.template Process<true>();
        } else {
            cube.template Process<false>();
        }
        // 原 Cube Process 已消费末轮 3 个 clear 信用，不能在这里重复 drain。
    }
    if ASCEND_IS_AIV {
        AscendC::TPipe pipe;
        ChunkBwdDqkwgVectorProcess<QT, float, IS_BSND> vec(
            q, k, vNew, workspace + layout.gOffset, standardH, dO, standardDh, du,
            cuSeqlens, chunkIndices, dq1, dk1, dw,
            std::is_same<GT, float>::value ? dg : workspace + layout.dgDqOffset, stageWorkspace);
        vec.Init(dqTiling, &pipe);
        if (dqWideSchedule) {
            vec.template Process<true>();
        } else {
            vec.template Process<false>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        pipe.Reset();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SyncAll<false>();
    const auto wyTiling = A2FinalizeWyTiling<QT>(t);
    if ASCEND_IS_AIC {
        PrepareWyReprBwdCubeProcess<QT, float, V_DIM, CHUNK_SIZE, IS_BSND> cube(
            k, a, dw, du, cuSeqlens, chunkIndices, stageWorkspace);
        cube.Init(wyTiling);
        cube.Process();
    }
    if ASCEND_IS_AIV {
        AscendC::TPipe pipe;
        GM_ADDR dbeta32 = std::is_same<GT, float>::value ? dbeta : workspace + layout.dbetaOffset;
        PrepareWyReprBwdVectorProcess<QT, float, V_DIM, CHUNK_SIZE, ENABLE_MHA_OWNER, IS_BSND> vec(
            k, v, workspace + layout.betaOffset, workspace + layout.gOffset,
            cuSeqlens, chunkIndices, workspace + layout.dkWyOffset, dv,
            dbeta32, workspace + layout.dgWyOffset, stageWorkspace);
        vec.Init(wyTiling, &pipe, static_cast<uint64_t>(t.seqNum), chunkDkBytes, chunkDkSlots);
        const A2FinalizeQkTailArgs qkTailArgs{q, k, qRstd, kRstd, dq1, dk1, dq, dk, USE_QK_L2NORM, t.HK, t.T, IS_BSND};
        vec.Process(qkTailArgs);
        AscendC::PipeBarrier<PIPE_ALL>();
        pipe.Reset();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SyncAll<false>();
    if ASCEND_IS_AIV {
        AscendC::TPipe pipe;
        A2FinalizeGateTail<GT, USE_BETA_SIGMOID, CHUNK_SIZE>(
            betaRaw, cuSeqlens, chunkIndices, dbeta, dg, workspace, t, layout, pipe);
        if (chunkDkBytes == 0) {
            A2FinalizeQkTail<QT, USE_QK_L2NORM, IS_BSND>(
                q, k, qRstd, kRstd, cuSeqlens, chunkIndices, dq, dk, workspace, t, layout, pipe);
        }
    }
}

// Select layout before the AIC/AIV split; both engines use the same specialization.
// Layout remains private to arch22, preserving the existing TilingKey and tiling ABI.
template <typename QT, typename GT, uint32_t V_DIM, uint32_t CHUNK_SIZE,
          bool USE_QK_L2NORM, bool USE_BETA_SIGMOID, bool USE_EXP2,
          bool ENABLE_MHA_OWNER = false>
__aicore__ inline void A2FinalizeDispatch(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR vNew, GM_ADDR dO, GM_ADDR du,
    GM_ADDR g, GM_ADDR beta, GM_ADDR h, GM_ADDR dh, GM_ADDR a,
    GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaRaw,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR dbeta, GM_ADDR dg,
    GM_ADDR workspace, const ChunkGatedDeltaRuleBwdFinalizeTilingData &t)
{
    if (t.layout == FinalizeLayout::BSND) {
        A2FinalizeRun<QT, GT, V_DIM, CHUNK_SIZE, USE_QK_L2NORM, USE_BETA_SIGMOID,
                      USE_EXP2, ENABLE_MHA_OWNER, true>(
            q, k, v, vNew, dO, du, g, beta, h, dh, a, qRstd, kRstd, betaRaw,
            cuSeqlens, chunkIndices, dq, dk, dv, dbeta, dg, workspace, t);
    } else {
        A2FinalizeRun<QT, GT, V_DIM, CHUNK_SIZE, USE_QK_L2NORM, USE_BETA_SIGMOID,
                      USE_EXP2, ENABLE_MHA_OWNER, false>(
            q, k, v, vNew, dO, du, g, beta, h, dh, a, qRstd, kRstd, betaRaw,
            cuSeqlens, chunkIndices, dq, dk, dv, dbeta, dg, workspace, t);
    }
}

} // namespace GDN

#endif
