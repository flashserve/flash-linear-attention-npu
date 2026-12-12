// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "kernel_operator.h"
#include "flash_kda_cp_fwd_tiling.h"
#include "flash_kda_cp_fwd_tiling_key.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 2201
#endif
#include "lib/matmul_intf.h"
#include "arch22/gather_forward.h"
static_assert(KcpStateArch22::kPrepareGroupBytes + KcpStateArch22::kStateScratchBytes<false> ==
              kChunkRecurrenceWorkerBytes);
static_assert(KcpStateArch22::kStateScratchBytes<true> <= KcpStateArch22::kStateScratchBytes<false>);
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#ifndef ACLSHMEM_SOC_950
#define ACLSHMEM_SOC_950
#endif
#include "arch35/gather_forward.h"
#endif

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 3510)
using namespace KcpShmem;
namespace {
constexpr uint32_t kMaxHeads = 128;

__aicore__ inline bool DecodeGather(GM_ADDR context, GM_ADDR meta, const FlashKdaCpFwdTiling& td,
                                    GatherForward& p)
{
    const auto* ctx = reinterpret_cast<__gm__ const int64_t*>(context);
    const auto rank = ctx[1];
    const auto address = static_cast<uint64_t>(ctx[2]);
    const auto capacity = ctx[4];
    const auto mode = ctx[0];
    if (mode < kExchangeAllGather || mode > kExchangeGatherPruned ||
        (td.exchangeMode != kExchangeNone && td.exchangeMode != mode) ||
        rank < 0 || rank >= td.ranks || capacity < td.heads || capacity > kMaxHeads ||
        address == 0 || address % kLine != 0) {
        return false;
    }
    const auto window = BuildGatherWindow(td.ranks, capacity, mode);
    if (ctx[3] != window.bytes) {
        return false;
    }
    const auto* peers = ctx + kForwardWindowHeader;
#if defined(__DAV_C310_VEC__) || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201)
    if ASCEND_IS_AIV {
        if (aclshmem_my_pe() != peers[rank] || aclshmem_n_pes() != td.ranks) {
            return false;
        }
    }
#endif
    p.arena = reinterpret_cast<GM_ADDR>(address);
    p.window = window;
    if (td.preNumRanks > rank || td.postNumRanks >= td.ranks - rank) {
        return false;
    }
    const auto* offsets = reinterpret_cast<__gm__ const int32_t*>(meta);
    if (offsets[0] != 0 || offsets[td.segments] != td.tokens) {
        return false;
    }
    uint32_t chunks = 0;
    for (uint32_t segment = 0; segment < td.segments; ++segment) {
        if (offsets[segment + 1] <= offsets[segment]) {
            return false;
        }
        if (td.savedChunks != 0) {
            chunks += (static_cast<uint32_t>(offsets[segment + 1] - offsets[segment]) + 31U) / 32U;
        }
    }
    if (chunks != td.savedChunks) {
        return false;
    }
    for (uint32_t source = 0; source < td.ranks; ++source) {
        if (peers[source] < 0 || peers[source] >= td.ranks) {
            return false;
        }
    }
    p.offsets = meta;
    p.rankToPe = peers;
    p.rank = rank;
    p.firstSource = rank - td.preNumRanks;
    p.postNumRanks = td.postNumRanks;
    p.exchangeMode = td.exchangeMode;
    return true;
}
} // namespace
#endif

template<bool CONTIGUOUS_HEAD_MAJOR>
__global__ __aicore__ void flash_kda_cp_fwd(
    GM_ADDR commContext, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gate, GM_ADDR beta,
    GM_ADDR alpha, GM_ADDR bias, GM_ADDR offsets, GM_ADDR output, GM_ADDR finalState,
    GM_ADDR h0, GM_ADDR aqk, GM_ADDR akk, GM_ADDR gk, GM_ADDR w, GM_ADDR qg, GM_ADDR kg,
    GM_ADDR vNew, GM_ADDR h, GM_ADDR qHat, GM_ADDR kHat, GM_ADDR qRstd, GM_ADDR kRstd, GM_ADDR betaEff,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FlashKdaCpFwdTiling);
    GET_TILING_DATA(td, tiling);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 3510)
    GatherForward gather{};
    gather.q = q;
    gather.k = k;
    gather.v = v;
    gather.gate = gate;
    gather.beta = beta;
    gather.alpha = td.hasAlpha ? alpha : nullptr;
    gather.bias = td.hasBias ? bias : nullptr;
    gather.output = output;
    gather.finalState = finalState;
    gather.ranks = td.ranks;
    gather.tokens = td.tokens;
    gather.segments = td.segments;
    gather.heads = td.heads;
    gather.workers = td.workers;
    gather.controlWorker = td.controlWorker;
    gather.epoch = td.epoch;
    gather.gateFlags = td.gateFlags;
    gather.wholeWorldSequence = td.wholeWorldSequence;
    gather.queryScale = td.queryScale;
    gather.lowerBound = td.lowerBound;
    if constexpr (!CONTIGUOUS_HEAD_MAJOR) {
        gather.inputStrides = td.useInputStrides ? td.inputStrides : nullptr;
    }
    gather.saveFinal = td.saveFinal;
    gather.stateVFirst = td.stateVFirst;
    gather.relativeScores = td.relativeScores;
    gather.useGateInKernel = td.useGateInKernel;
    gather.useQkL2Norm = td.useQkL2Norm;
    gather.useBetaSigmoid = td.useBetaSigmoid;
    if (td.saveTraining) {
        gather.caches = {h0, aqk, akk, td.disableRecompute ? gk : nullptr, td.disableRecompute ? w : nullptr,
                         td.disableRecompute ? qg : nullptr, td.disableRecompute ? kg : nullptr,
                         td.disableRecompute ? vNew : nullptr, nullptr,
                         qHat, kHat, qRstd, kRstd, betaEff, 0};
    }
    gather.caches.h = td.savedChunks != 0 ? h : nullptr;
    gather.caches.chunks = td.savedChunks;
    if (DecodeGather(commContext, offsets, td, gather)) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
        GM_ADDR user = AscendC::GetUserWorkspace(workspace);
        if (user == nullptr) {
            user = workspace + td.systemWorkspace;
        }
        RunGatherForwardArch22(gather, user);
#else
        if constexpr (!CONTIGUOUS_HEAD_MAJOR) {
            if (Arch35::AllowPrecomputedWindow(gather)) {
                gather.relativeScores = false;
            }
        }
        RunGatherForward<CONTIGUOUS_HEAD_MAJOR>(gather, workspace);
#endif
#if defined(__DAV_C310_VEC__) || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201)
    } else if (gather.arena != nullptr) {
        if ASCEND_IS_AIV {
            if (AscendC::GetBlockIdx() == 0) {
                Mark(gather.arena + gather.window.completed, kError);
                Mark(gather.arena + gather.window.received, kError);
                Mark(gather.arena + gather.window.sent, kError);
            }
        }
#endif
    }
#endif
}
