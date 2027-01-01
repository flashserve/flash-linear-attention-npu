#pragma once

#include "kernel_operator.h"
#include "../../kda_gate_cumsum/op_kernel/kda_gate_cumsum_kernel.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/chunk_kda_fwd_prepare.h"
#include "arch35/chunk_kda_fwd_post_wu.h"
#include "arch35/chunk_kda_fwd_finalize.h"
#else
#include "chunk_kda_fwd_prepare.h"
#include "chunk_kda_fwd_post_wu.h"
#include "chunk_kda_fwd_finalize.h"
#endif

#if __has_include("../../../gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_kernel/chunk_gated_delta_rule_fwd_h_struct.h")
#include "../../../gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_kernel/chunk_gated_delta_rule_fwd_h_struct.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "../../../gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_kernel/arch35/gemm/kernel/gdn_fwd_h_kernel.hpp"
#else
#include "../../../gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_kernel/gemm/kernel/gdn_fwd_h_kernel.hpp"
#endif
#else
#include "../../chunk_gated_delta_rule_fwd_h/op_kernel/chunk_gated_delta_rule_fwd_h_struct.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "../../chunk_gated_delta_rule_fwd_h/op_kernel/arch35/gemm/kernel/gdn_fwd_h_kernel.hpp"
#else
#include "../../chunk_gated_delta_rule_fwd_h/op_kernel/gemm/kernel/gdn_fwd_h_kernel.hpp"
#endif
#endif

namespace KdaForward {

using namespace AscendC;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
namespace Fp32FwdH {
constexpr uint32_t STRIP = 64;
constexpr uint32_t TILE = 64;

// Combine the previous rank-one update with the current decay. Each row of S
// is read and written once per token. The tile epilogue completes the last update.
__simd_callee__ inline void Predict(__ubuf__ float *state, __ubuf__ float *k, __ubuf__ float *prev,
                                    __ubuf__ float *decay, uint16_t i, MicroAPI::RegTensor<float> &delta,
                                     MicroAPI::RegTensor<float> &acc, MicroAPI::MaskReg &mask)
{
    using namespace AscendC::MicroAPI;
    RegTensor<float> row, oldKey, key, factor;
    LoadAlign(row, state + i * STRIP);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(oldKey, prev + i);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(factor, decay + i);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(key, k + i);
    MulAddDst(row, oldKey, delta, mask);
    Mul(row, row, factor, mask);
    MulAddDst(acc, key, row, mask);
    StoreAlign(state + i * STRIP, row, mask);
}

// S' = exp(g) S, S = S' + k beta (v - k^T S'). Each AIV owns a disjoint
// value strip. No saved BF16 intermediates participate in this recurrence.
template <uint16_t D>
__simd_vf__ inline void UpdateState(__ubuf__ float *state, __ubuf__ float *k, __ubuf__ float *v,
                                    __ubuf__ float *gate, __ubuf__ float *beta, uint16_t rows,
                                    float logBase, float epsilon, float sigmoidScale, uint16_t normalize, uint16_t sigmoid)
{
    using namespace AscendC::MicroAPI;
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> one, key, row, acc, factor, product, residual, coeff, sum;
    Duplicate(one, 1.0f, mask);
    Duplicate(residual, 0.0f, mask);
    for (uint16_t r = 0; r < rows; ++r) {
        if (normalize) {
            RegTensor<float> part;
            Duplicate(sum, 0.0f, mask);
            for (uint16_t i = 0; i < D / STRIP; ++i) {
                LoadAlign(key, k + r * D + i * STRIP);
                Mul(product, key, key, mask);
                ReduceSum(part, product, mask);
                Add(sum, sum, part, mask);
            }
            Duplicate(factor, sum, mask);
            Adds(factor, factor, epsilon, mask);
            Sqrt(factor, factor, mask);
            Div(factor, one, factor, mask);
            for (uint16_t i = 0; i < D / STRIP; ++i) {
                LoadAlign(key, k + r * D + i * STRIP);
                Mul(key, key, factor, mask);
                StoreAlign(k + r * D + i * STRIP, key, mask);
            }
        }
        // The row preceding the tile is zero at chunk boundaries.
        for (uint16_t i = 0; i < D / STRIP; ++i) {
            RegTensor<float> prev, cur;
            LoadAlign(prev, gate + r * D + i * STRIP);
            LoadAlign(cur, gate + (r + 1) * D + i * STRIP);
            Sub(factor, cur, prev, mask);
            Muls(factor, factor, logBase, mask);
            Exp(factor, factor, mask);
            StoreAlign(gate + (TILE + 1) * D + i * STRIP, factor, mask);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        RegTensor<float> acc1, acc2, acc3;
        Duplicate(acc, 0.0f, mask);
        Duplicate(acc1, 0.0f, mask);
        Duplicate(acc2, 0.0f, mask);
        Duplicate(acc3, 0.0f, mask);
        auto *cur = k + r * D;
        auto *prev = r == 0 ? cur : cur - D;
        auto *decay = gate + (TILE + 1) * D;
        for (uint16_t i = 0; i < D; i += 4) {
            Predict(state, cur, prev, decay, i, residual, acc, mask);
            Predict(state, cur, prev, decay, i + 1, residual, acc1, mask);
            Predict(state, cur, prev, decay, i + 2, residual, acc2, mask);
            Predict(state, cur, prev, decay, i + 3, residual, acc3, mask);
        }
        Add(acc, acc, acc1, mask);
        Add(acc2, acc2, acc3, mask);
        Add(acc, acc, acc2, mask);
        LoadAlign(residual, v + r * STRIP);
        Sub(residual, residual, acc, mask);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(coeff, beta + r);
        if (sigmoid) {
            Muls(coeff, coeff, -1.0f, mask);
            Exp(coeff, coeff, mask);
            Adds(coeff, coeff, 1.0f, mask);
            Div(coeff, one, coeff, mask);
            Muls(coeff, coeff, sigmoidScale, mask);
        }
        Mul(residual, residual, coeff, mask);
        StoreAlign(v + r * STRIP, residual, mask);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    #pragma unroll 4
    for (uint16_t i = 0; i < D; ++i) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(key, k + (rows - 1) * D + i);
        LoadAlign(row, state + i * STRIP);
        MulAddDst(row, key, residual, mask);
        StoreAlign(state + i * STRIP, row, mask);
    }
}

template <class T, class Beta, uint16_t D>
class StateUpdate {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;

    template <HardEvent E>
    __aicore__ inline void Sync()
    {
        auto id = pipe.FetchEventID<E>();
        SetFlag<E>(id);
        WaitFlag<E>(id);
    }

    __aicore__ inline __ubuf__ float *Ptr(LocalTensor<float> t)
    {
        return reinterpret_cast<__ubuf__ float *>(t.GetPhyAddr());
    }

public:
    template <typename Tiling>
    __aicore__ inline void Run(GM_ADDR key, GM_ADDR value, GM_ADDR cum, GM_ADDR b, GM_ADDR init,
                              GM_ADDR seq, GM_ADDR out, GM_ADDR h, GM_ADDR vNew, const Tiling &t)
    {
        GlobalTensor<T> k, v, history, delta;
        GlobalTensor<Beta> beta;
        GlobalTensor<float> gk, initial, result;
        GlobalTensor<int64_t> cu;
        k.SetGlobalBuffer((__gm__ T *)key);
        v.SetGlobalBuffer((__gm__ T *)value);
        gk.SetGlobalBuffer((__gm__ float *)cum);
        beta.SetGlobalBuffer((__gm__ Beta *)b);
        history.SetGlobalBuffer((__gm__ T *)h);
        delta.SetGlobalBuffer((__gm__ T *)vNew);
        initial.SetGlobalBuffer((__gm__ float *)init);
        result.SetGlobalBuffer((__gm__ float *)out);
        cu.SetGlobalBuffer((__gm__ int64_t *)seq);
        // One chunk per load. FP32 buffers, raw inputs and rounded outputs
        // occupy at most 162 KiB (D=128, FP32 beta). H and delta do not alias.
        constexpr uint32_t fp32Count = D * STRIP + TILE * (D + STRIP) + (TILE + 2) * D + TILE;
        constexpr uint32_t ioCount = TILE * (D + STRIP) + D * STRIP + TILE * STRIP;
        pipe.InitBuffer(buf, fp32Count * sizeof(float) + ioCount * sizeof(T) + TILE * sizeof(Beta));
        auto state = buf.Get<float>();
        auto keys = state[D * STRIP];
        auto values = keys[TILE * D];
        auto gates = values[TILE * STRIP];
        auto betas = gates[(TILE + 2) * D];
        auto rawK = betas[TILE].template ReinterpretCast<T>();
        auto rawV = rawK[TILE * D];
        auto rawBeta = rawV[TILE * STRIP].template ReinterpretCast<Beta>();
        auto roundedH = rawBeta[TILE].template ReinterpretCast<T>();
        auto roundedV = roundedH[D * STRIP];
        constexpr uint16_t gap = (D - STRIP) / 8;
        int64_t prefix = 0;
        int64_t nextSeq = 0;
        for (int64_t task = GetBlockIdx(); task < t.seqNum * t.vHeadNum * (D / STRIP); task += t.gateUsedCoreNum) {
            const int64_t plane = task / (D / STRIP);
            const int64_t col = task % (D / STRIP) * STRIP;
            const int64_t n = plane / t.vHeadNum;
            const int64_t head = plane % t.vHeadNum;
            const int64_t first = t.isVarLen ? cu.GetValue(n) : 0;
            const int64_t end = t.isVarLen ? cu.GetValue(n + 1) : t.seqlen;
            const int64_t batch = t.isVarLen ? 0 : n;
            const int64_t kh = head / (t.vHeadNum / t.qHeadNum);
            const int64_t offset = plane * D * D + col;
            int64_t chunk = batch * t.totalChunks;
            if (t.isVarLen) {
                // Tasks are ordered by sequence. Advance each prefix only once per AIV.
                for (; nextSeq < n; ++nextSeq) {
                    prefix += (cu.GetValue(nextSeq + 1) - cu.GetValue(nextSeq) + t.chunkSize - 1) / t.chunkSize;
                }
                chunk = prefix;
            }
            if (t.hasInitialState) {
                DataCopy(state, initial[offset], DataCopyParams{D, STRIP / 8, gap, 0});
                Sync<HardEvent::MTE2_V>();
            } else {
                Duplicate(state, 0.0f, D * STRIP);
                PipeBarrier<PIPE_V>();
            }
            for (int64_t pos = first; pos < end; pos += TILE) {
                uint16_t rows = end - pos < TILE ? end - pos : TILE;
                const int64_t token = (batch * t.vHeadNum + head) * t.seqlen + pos;
                const int64_t ki = t.inputSequenceMajor ? (batch * t.seqlen + pos) * t.qHeadNum + kh
                                                       : (batch * t.qHeadNum + kh) * t.seqlen + pos;
                const int64_t vi = t.inputSequenceMajor ? (batch * t.seqlen + pos) * t.vHeadNum + head : token;
                const uint16_t kGap = (t.inputSequenceMajor ? (t.qHeadNum - 1) * D : 0) / 16;
                const uint16_t vGap = ((t.inputSequenceMajor ? t.vHeadNum : 1) * D - STRIP) / 16;
                Sync<HardEvent::V_MTE2>();
                DataCopy(rawK, k[ki * D], DataCopyParams{rows, D / 16, kGap, 0});
                DataCopy(rawV, v[vi * D + col], DataCopyParams{rows, STRIP / 16, vGap, 0});
                if ((pos - first) % t.chunkSize == 0) {
                    // Finalize consumes the state at chunk entry in NT-first order.
                    Cast(roundedH, state, RoundMode::CAST_RINT, D * STRIP);
                    Sync<HardEvent::V_MTE3>();
                    DataCopy(history[(chunk * t.vHeadNum + head) * D * D + col], roundedH,
                             DataCopyParams{D, STRIP / 16, 0, static_cast<uint16_t>(gap / 2)});
                    ++chunk;
                    Duplicate(gates, 0.0f, D);
                    DataCopy(gates[D], gk[token * D], rows * D);
                } else {
                    DataCopy(gates, gk[(token - 1) * D], (rows + 1) * D);
                }
                const DataCopyExtParams betaCopy{1, static_cast<uint32_t>(rows * sizeof(Beta)), 0, 0, 0};
                DataCopyPad(rawBeta, beta[token], betaCopy, DataCopyPadExtParams<Beta>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_V>();
                if constexpr (sizeof(Beta) == sizeof(float)) {
                    Adds(betas, rawBeta, 0.0f, rows);
                } else {
                    Cast(betas, rawBeta, RoundMode::CAST_NONE, rows);
                }
                Cast(keys, rawK, RoundMode::CAST_NONE, rows * D);
                Cast(values, rawV, RoundMode::CAST_NONE, rows * STRIP);
                PipeBarrier<PIPE_V>();
                UpdateState<D>(Ptr(state), Ptr(keys), Ptr(values), Ptr(gates), Ptr(betas),
                               rows, t.logBase, t.epsilon, t.sigmoidScale, t.normalizeKey, t.sigmoidScale != 0.0f);
                PipeBarrier<PIPE_V>();
                Cast(roundedV, values, RoundMode::CAST_RINT, rows * STRIP);
                Sync<HardEvent::V_MTE3>();
                DataCopy(delta[token * D + col], roundedV, DataCopyParams{rows, STRIP / 16, 0, static_cast<uint16_t>(gap / 2)});
                Sync<HardEvent::MTE3_V>();
            }
            Sync<HardEvent::V_MTE3>();
            DataCopy(result[offset], state, DataCopyParams{D, STRIP / 8, 0, gap});
            Sync<HardEvent::MTE3_MTE2>();
            Sync<HardEvent::MTE3_V>();
        }
    }
};
template <typename T, typename Beta, typename Tiling>
__aicore__ inline void Run(GM_ADDR k, GM_ADDR v, GM_ADDR gk, GM_ADDR beta, GM_ADDR initial,
                           GM_ADDR cu, GM_ADDR finalState, GM_ADDR h, GM_ADDR vNew, const Tiling &t)
{
    if ASCEND_IS_AIV {
        if (t.kHeadDim == 128) {
            StateUpdate<T, Beta, 128> op;
            op.Run(k, v, gk, beta, initial, cu, finalState, h, vNew, t);
        } else {
            StateUpdate<T, Beta, 64> op;
            op.Run(k, v, gk, beta, initial, cu, finalState, h, vNew, t);
        }
    }
}
} // namespace Fp32FwdH
#endif

struct GateRuntimeTiling {
    int64_t batch;
    int64_t t;
    int64_t hv;
    int64_t k;
    int64_t rank;
    int64_t chunkSize;
    int64_t seqNum;
    int64_t hasCuSeqlens;
    int64_t hasALog;
    int64_t hasDtBias;
    int64_t dataType;
    int64_t useGateInKernel;
    int64_t safeGate;
    int64_t inputSequenceMajor;
    float lowerBound;
    int64_t usedCoreNum;
};

struct ChunkKdaFwdAddresses {
    GM_ADDR gk;
    GM_ADDR finalState;
    GM_ADDR w;
    GM_ADDR u;
    GM_ADDR qg;
    GM_ADDR kg;
    GM_ADDR vNew;
    GM_ADDR h;
    GM_ADDR qgScaled;
    GM_ADDR uSeed;
};

struct FwdHTilingView {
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
    int64_t vWorkspaceOffset;
    int64_t vUpdateWorkspaceOffset;
    int64_t kDecayWorkspaceOffset;
    int64_t hWorkspaceOffset;
    int64_t numSeqWorkspaceOffset;
    int64_t numChunksWorkspaceOffset;
};

template <typename TilingData>
__aicore__ inline FwdHTilingView MakeFwdHTiling(const TilingData &tiling)
{
    return {
        tiling.isVarLen ? tiling.seqNum : tiling.batch,
        tiling.seqlen,
        tiling.vHeadNum,
        tiling.vHeadNum,
        tiling.kHeadDim,
        tiling.vHeadDim,
        tiling.chunkSize,
        tiling.hasInitialState,
        tiling.storeFinalState,
        tiling.isVarLen ? 1 : 0,
        tiling.isVarLen ? 1 : tiling.batch,
        tiling.isVarLen ? tiling.seqNum : 1,
        tiling.vWorkspaceOffset,
        tiling.vUpdateWorkspaceOffset,
        tiling.kDecayWorkspaceOffset,
        tiling.hWorkspaceOffset,
        tiling.numSeqWorkspaceOffset,
        tiling.numChunksWorkspaceOffset,
    };
}

__aicore__ inline GM_ADDR ResolveStorage(
    GM_ADDR output, GM_ADDR userWorkspace, int64_t offset, bool storeOutput)
{
    return storeOutput ? output : userWorkspace + offset;
}

template <typename TilingData>
__aicore__ inline ChunkKdaFwdAddresses ResolveAddresses(
    GM_ADDR finalState, GM_ADDR gk, GM_ADDR w, GM_ADDR u, GM_ADDR qg,
    GM_ADDR kg, GM_ADDR vNew, GM_ADDR h, GM_ADDR userWorkspace,
    const TilingData &tiling)
{
    return {
        ResolveStorage(gk, userWorkspace, tiling.gkStorageOffset, tiling.storeGk),
        ResolveStorage(finalState, userWorkspace, tiling.finalStateStorageOffset,
                       tiling.storeFinalState),
        ResolveStorage(w, userWorkspace, tiling.wStorageOffset, tiling.storeW),
        ResolveStorage(u, userWorkspace, tiling.uStorageOffset, tiling.storeU),
        ResolveStorage(qg, userWorkspace, tiling.qgStorageOffset, tiling.storeQG),
        ResolveStorage(kg, userWorkspace, tiling.kgStorageOffset, tiling.storeKg),
        ResolveStorage(vNew, userWorkspace, tiling.vNewStorageOffset, tiling.storeVNew),
        ResolveStorage(h, userWorkspace, tiling.hStorageOffset, tiling.storeH),
        userWorkspace + tiling.qgScaledOffset,
        userWorkspace + tiling.outputScratchOffset,
    };
}

template <typename TilingData>
__aicore__ inline GateRuntimeTiling MakeGateTiling(const TilingData &tiling)
{
    return {
        tiling.batch,
        tiling.seqlen,
        tiling.vHeadNum,
        tiling.kHeadDim,
        tiling.inputRank,
        tiling.chunkSize,
        tiling.seqNum,
        tiling.isVarLen ? 1 : 0,
        tiling.hasALog ? 1 : 0,
        tiling.hasDtBias ? 1 : 0,
        tiling.gateDataType,
        tiling.useGateInKernel ? 1 : 0,
        tiling.safeGate ? 1 : 0,
        tiling.inputSequenceMajor ? 1 : 0,
        tiling.lowerBound,
        tiling.gateUsedCoreNum,
    };
}

template <typename TilingData>
__aicore__ inline void RunGateCumsum(
    GM_ADDR g, GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cuSeqlens,
    GM_ADDR gk, const TilingData &tiling)
{
    if (tiling.computeGateInPrepare) {
        return;
    }
    if ASCEND_IS_AIV {
        GateRuntimeTiling gateTiling = MakeGateTiling(tiling);
        TPipe gatePipe;
        if (gateTiling.dataType == 2) {
            KdaGateCumsum::DispatchKdaGateCumsum<float>(
                g, aLog, dtBias, cuSeqlens, gk, gateTiling, &gatePipe);
        } else if (gateTiling.dataType == 1) {
            KdaGateCumsum::DispatchKdaGateCumsum<bfloat16_t>(
                g, aLog, dtBias, cuSeqlens, gk, gateTiling, &gatePipe);
        } else {
            KdaGateCumsum::DispatchKdaGateCumsum<half>(
                g, aLog, dtBias, cuSeqlens, gk, gateTiling, &gatePipe);
        }
    }
}

template <bool SAFE_GATE, typename T, typename GK_T, typename BETA_T,
          typename TilingData, uint32_t COMPILE_BT, uint32_t COMPILE_K,
          uint32_t COMPILE_V>
__aicore__ inline void RunFrontEnd(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR initialState,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR aqk, GM_ADDR akk,
    const ChunkKdaFwdAddresses &addresses, GM_ADDR userWorkspace,
    const TilingData &tiling, TPipe &pipe)
{
    RunGateCumsum(g, aLog, dtBias, cuSeqlens, addresses.gk, tiling);
    if (!tiling.computeGateInPrepare) {
        SyncAll<false>();
    }
    GM_ADDR uSeed = (tiling.fusePostWu || tiling.fusePostWuIntoFwdH)
        ? addresses.u
        : addresses.uSeed;

    KdaPrepare::RunChunkKdaPrepare<SAFE_GATE, T, GK_T, BETA_T,
        TilingData, COMPILE_BT, COMPILE_K, COMPILE_V>(
        q, k, v, addresses.gk, g, aLog, dtBias, beta, initialState,
        cuSeqlens, chunkIndices, aqk, akk, addresses.qg,
        addresses.qgScaled, addresses.w, uSeed, addresses.kg,
        userWorkspace, tiling, pipe, tiling.storeQG);
    SyncAll<false>();
    pipe.Reset();

    if (!tiling.fusePostWu && !tiling.fusePostWuIntoFwdH) {
        KdaPostWu::RunChunkKdaPostWu<T, GK_T, BETA_T>(
            q, k, v, addresses.gk, beta, initialState, cuSeqlens,
            chunkIndices, addresses.w, akk, uSeed,
            addresses.w, addresses.u, addresses.kg, addresses.vNew,
            userWorkspace, tiling, pipe);
        SyncAll<false>();
        pipe.Reset();
    }
}

template <typename T, typename TileShapes, typename TilingData>
__aicore__ inline void RunFwdH(
    GM_ADDR initialState, GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
    const ChunkKdaFwdAddresses &addresses, GM_ADDR userWorkspace,
    const TilingData &tiling)
{
    using FwdHKernel = Catlass::Gemm::Kernel::GDNFwdHKernel<
        T, float, float, float, TileShapes, true, false, true>;
    const auto fwdHTiling = MakeFwdHTiling(tiling);
    FwdHKernel stateOp;
    stateOp.InitFromData(
        addresses.kg, addresses.w, addresses.u, addresses.gk, addresses.gk,
        initialState, cuSeqlens, chunkIndices, addresses.h, addresses.vNew,
        addresses.finalState, fwdHTiling,
        userWorkspace + tiling.fwdHWorkspaceBaseOffset);
    stateOp.Process();
}

template <typename T, typename BETA_T, typename TilingData>
__aicore__ inline void RunGenericBackEnd(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR initialState,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR aqk, GM_ADDR attnOut,
    const ChunkKdaFwdAddresses &addresses, GM_ADDR userWorkspace,
    const TilingData &tiling)
{
    if (tiling.vHeadDim > 128) {
        RunFwdH<T, Catlass::Gemm::Kernel::GDNFwdHTileShapes256>(
            initialState, cuSeqlens, chunkIndices, addresses,
            userWorkspace, tiling);
    } else {
        RunFwdH<T, Catlass::Gemm::Kernel::GDNFwdHTileShapes128>(
            initialState, cuSeqlens, chunkIndices, addresses,
            userWorkspace, tiling);
    }
    SyncAll<false>();
    TPipe pipe;
    KdaFinalize::RunChunkKdaOutput<T, float, BETA_T>(
        q, k, v, addresses.gk, beta, initialState, cuSeqlens,
        chunkIndices, addresses.qgScaled, aqk,
        addresses.vNew, addresses.h, attnOut, userWorkspace, tiling, pipe);
}

template <typename T, typename BETA_T, typename TilingData>
__aicore__ inline void RunGenericBackEnd(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR initialState,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR aqk, GM_ADDR attnOut,
    const ChunkKdaFwdAddresses &addresses, GM_ADDR userWorkspace,
    const TilingData &tiling, TPipe &pipe)
{
    if (tiling.vHeadDim > 128) {
        RunFwdH<T, Catlass::Gemm::Kernel::GDNFwdHTileShapes256>(
            initialState, cuSeqlens, chunkIndices, addresses,
            userWorkspace, tiling);
    } else {
        RunFwdH<T, Catlass::Gemm::Kernel::GDNFwdHTileShapes128>(
            initialState, cuSeqlens, chunkIndices, addresses,
            userWorkspace, tiling);
    }
    SyncAll<false>();
    KdaFinalize::RunChunkKdaOutput<T, float, BETA_T>(
        q, k, v, addresses.gk, beta, initialState, cuSeqlens,
        chunkIndices, addresses.qgScaled, aqk,
        addresses.vNew, addresses.h, attnOut, userWorkspace, tiling, pipe);
}

template <bool SAFE_GATE, typename T, typename BETA_T, typename TilingData,
          uint32_t COMPILE_BT, uint32_t COMPILE_K, uint32_t COMPILE_V>
__aicore__ inline void RunGeneric(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR initialState,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR attnOut,
    GM_ADDR finalState, GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk,
    GM_ADDR w, GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR vNew, GM_ADDR h,
    GM_ADDR userWorkspace, const TilingData &tiling)
{
    const auto addresses = ResolveAddresses(
        finalState, gk, w, u, qg, kg, vNew, h, userWorkspace, tiling);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    TPipe pipe;
    RunFrontEnd<SAFE_GATE, T, float, BETA_T, TilingData,
        COMPILE_BT, COMPILE_K, COMPILE_V>(
        q, k, v, g, beta, aLog, dtBias, initialState, cuSeqlens,
        chunkIndices, aqk, akk, addresses, userWorkspace, tiling, pipe);
    if (!tiling.isVarLen && tiling.seqlen % tiling.chunkSize == 0) {
        pipe.Destroy();
        RunGenericBackEnd<T, BETA_T, TilingData>(
            q, k, v, beta, initialState, cuSeqlens, chunkIndices, aqk,
            attnOut, addresses, userWorkspace, tiling);
    } else {
        RunGenericBackEnd<T, BETA_T, TilingData>(
            q, k, v, beta, initialState, cuSeqlens, chunkIndices, aqk,
            attnOut, addresses, userWorkspace, tiling, pipe);
    }
#else
    {
        TPipe pipe;
        RunFrontEnd<SAFE_GATE, T, float, BETA_T, TilingData,
            COMPILE_BT, COMPILE_K, COMPILE_V>(
            q, k, v, g, beta, aLog, dtBias, initialState, cuSeqlens,
            chunkIndices, aqk, akk, addresses, userWorkspace, tiling, pipe);
    }
    RunGenericBackEnd<T, BETA_T, TilingData>(
        q, k, v, beta, initialState, cuSeqlens, chunkIndices, aqk,
        attnOut, addresses, userWorkspace, tiling);
#endif
}

} // namespace KdaForward
