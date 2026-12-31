#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#define CATLASS_ARCH 3510
#include "arch35/mega_kernel.h"
#include "arch35/mx_qkv.h"
#else
#define CATLASS_ARCH 2201
#include "lib/matmul_intf.h"
#include "arch22/entry.h"
#endif
#include "mega_recurrent_kda_tiling_data.h"

extern "C" __global__ __aicore__ void mega_recurrent_kda(GM_ADDR x, GM_ADDR qkv, GM_ADDR wa, GM_ADDR wb, GM_ADDR beta,
                                                         GM_ADDR gate, GM_ADDR gamma, GM_ADDR wo, GM_ADDR convW,
                                                         GM_ADDR conv, GM_ADDR checkpoint, GM_ADDR u, GM_ADDR key,
                                                         GM_ADDR decay, GM_ADDR indices, GM_ADDR accepted,
                                                         GM_ADDR alphaLog, GM_ADDR bias, GM_ADDR prefix, GM_ADDR plan, GM_ADDR weightScale,
                                                         GM_ADDR out, GM_ADDR convOut, GM_ADDR uOut, GM_ADDR keyOut,
                                                         GM_ADDR decayOut, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
    REGISTER_TILING_DEFAULT(MegaRecurrentKdaArch22TilingData);
    GET_TILING_DATA_WITH_STRUCT(MegaRecurrentKdaArch22TilingData, tilingData, tiling);
    using namespace MegaRecurrentKdaV2;
    V2Params params{};
    params.hiddenStates = x;
    params.qkvWeight = qkv;
    params.decayAWeight = wa;
    params.decayBWeight = wb;
    params.betaWeight = beta;
    params.gateWeight = gate;
    params.wOut = wo;
    params.convWeight = convW;
    params.convState = convOut;
    params.checkpoint = checkpoint;
    params.replayU = uOut;
    params.replayK = keyOut;
    params.replayDecay = decayOut;
    params.stateIndices = indices;
    params.accepted = accepted;
    params.aLog = alphaLog;
    params.dtBias = bias;
    params.gamma = gamma;
    params.out = out;
    params.prefix = prefix;
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (TILING_KEY_IS(0)) {
        RunArch22<false, false, false, true>(tilingData, params, plan, userWorkspace);
    } else if (TILING_KEY_IS(11)) {
        params.weightScale = weightScale;
        RunArch22<false, false, false, false, true>(tilingData, params, plan, userWorkspace);
    } else if (TILING_KEY_IS(6)) {
        params.weightScale = weightScale;
        RunArch22(tilingData, params, plan, userWorkspace);
    } else if (TILING_KEY_IS(7)) {
        params.weightScale = weightScale;
        RunArch22<true>(tilingData, params, plan, userWorkspace);
    } else if (TILING_KEY_IS(8)) {
        params.weightScale = weightScale;
        RunArch22<false, true>(tilingData, params, plan, userWorkspace);
    } else if (TILING_KEY_IS(9)) {
        params.weightScale = weightScale;
        RunArch22<true, true>(tilingData, params, plan, userWorkspace);
    } else if (TILING_KEY_IS(10)) {
        params.weightScale = weightScale;
        RunArch22<false, false, true>(tilingData, params, plan, userWorkspace);
    }
#else
    REGISTER_TILING_DEFAULT(MegaRecurrentKdaTilingData);
    GET_TILING_DATA_WITH_STRUCT(MegaRecurrentKdaTilingData, tilingData, tiling);
    kda::MegaParams params{};
    params.hiddenStates = x;
    params.qkvWeight = qkv;
    params.decayAWeight = wa;
    params.decayBWeight = wb;
    params.betaWeight = beta;
    params.gateWeight = gate;
    params.rows = tilingData.tokens;
    params.hidden = tilingData.hidden;
    params.heads = tilingData.heads;
    params.decayRing = AscendC::GetUserWorkspace(workspace);
    auto &recurrence = params.recurrence;
    recurrence.convW = convW;
    recurrence.conv = convOut;
    recurrence.checkpoint = checkpoint;
    recurrence.u = uOut;
    recurrence.key = keyOut;
    recurrence.decay = decayOut;
    recurrence.gamma = gamma;
    recurrence.outWeight = wo;
    recurrence.output = out;
    recurrence.indices = indices;
    recurrence.accepted = accepted;
    recurrence.prefix = prefix;
    recurrence.plan = plan;
    recurrence.alphaLog = alphaLog;
    recurrence.bias = bias;
    recurrence.batch = tilingData.batch;
    recurrence.sequence = tilingData.sequence;
    recurrence.capacity = tilingData.capacity;
    recurrence.prefix64 = tilingData.prefix64;
    recurrence.convLayout = tilingData.convLayout;
    recurrence.crosses = tilingData.crosses;
    recurrence.staged = tilingData.crosses ? 0 : 3;
    recurrence.convStride = tilingData.convStride;
    recurrence.checkpointStride = tilingData.checkpointStride;
    recurrence.uStride = tilingData.uStride;
    recurrence.keyStride = tilingData.keyStride;
    recurrence.decayStride = tilingData.decayStride;
    recurrence.scale = tilingData.scale;
    recurrence.lower = tilingData.lowerBound;
    recurrence.eps = tilingData.rmsNormEps;

    uint32_t longest = recurrence.sequence;
    bool trueCrosses = (recurrence.crosses == 1);
    uint32_t longCnt = recurrence.batch;
    if (recurrence.sequence) {
        params.activeBatch = recurrence.batch;
        params.hasEmptySeq = false;
        longCnt = recurrence.batch;
        trueCrosses = (params.rows > 64 && (64 % recurrence.sequence != 0));
    } else if (tilingData.crosses == 2 && !recurrence.prefix64 && recurrence.batch <= 512u &&
               ((reinterpret_cast<uintptr_t>(recurrence.prefix) & 7ull) == 0ull)) {
        // Branchless 64-bit batched prefix check: plan[0]/plan[1] already supply trueCrosses/longest!
        const __gm__ uint64_t *ep64 = reinterpret_cast<const __gm__ uint64_t *>(recurrence.prefix);
        const uint32_t pairs = (recurrence.batch + 1u) >> 1;
        uint32_t activeCnt = 0;
        uint64_t p0 = ep64[0];
        uint32_t prev = static_cast<uint32_t>(p0);
        if (recurrence.batch >= 1u) {
            const uint32_t e1 = static_cast<uint32_t>(p0 >> 32);
            activeCnt += uint32_t(e1 > prev);
            prev = e1;
        }
        for (uint32_t i = 1; i < pairs; ++i) {
            const uint64_t pk = ep64[i];
            const uint32_t e0 = static_cast<uint32_t>(pk);
            const uint32_t e1 = static_cast<uint32_t>(pk >> 32);
            activeCnt += uint32_t(e0 > prev) + uint32_t(e1 > e0);
            prev = e1;
        }
        if (!(recurrence.batch & 1u)) {
            const uint32_t eLast = reinterpret_cast<const __gm__ uint32_t *>(recurrence.prefix)[recurrence.batch];
            activeCnt += uint32_t(eLast > prev);
        }
        const __gm__ int32_t *pl = reinterpret_cast<const __gm__ int32_t *>(plan);
        trueCrosses = (pl[0] != 0);
        longest = static_cast<uint32_t>(pl[1]);
        params.activeBatch = activeCnt ? activeCnt : 1u;
        params.hasEmptySeq = (activeCnt != recurrence.batch);
        if (params.heads <= 12u && longest >= 16u && params.activeBatch <= 24u) {
            longCnt = 0;
            const __gm__ int32_t *ep = reinterpret_cast<const __gm__ int32_t *>(recurrence.prefix);
            uint32_t s2 = static_cast<uint32_t>(ep[0]);
            for (uint32_t b = 0; b < recurrence.batch; ++b) {
                const uint32_t e2 = static_cast<uint32_t>(ep[b + 1]);
                if (e2 > s2) {
                    if ((e2 - s2) * 2u > longest) {
                        ++longCnt;
                    }
                    s2 = e2;
                }
            }
        }
    } else if (recurrence.batch <= 512u) {
        uint32_t activeCnt = 0, maxLen = 0;
        bool crosses = false;
        if (!recurrence.prefix64) {
            const __gm__ int32_t *ep = reinterpret_cast<const __gm__ int32_t *>(recurrence.prefix);
            uint32_t s = static_cast<uint32_t>(ep[0]);
            for (uint32_t b = 0; b < recurrence.batch; ++b) {
                const uint32_t e = static_cast<uint32_t>(ep[b + 1]);
                if (e > s) {
                    ++activeCnt;
                    const uint32_t len = e - s;
                    if (len > maxLen) {
                        maxLen = len;
                    }
                    crosses |= (s / 64u != (e - 1u) / 64u);
                    s = e;
                }
            }
            if (params.heads <= 12u && maxLen >= 16u && activeCnt <= 24u) {
                longCnt = 0;
                uint32_t s2 = static_cast<uint32_t>(ep[0]);
                for (uint32_t b = 0; b < recurrence.batch; ++b) {
                    const uint32_t e2 = static_cast<uint32_t>(ep[b + 1]);
                    if (e2 > s2) {
                        if ((e2 - s2) * 2u > maxLen) {
                            ++longCnt;
                        }
                        s2 = e2;
                    }
                }
            }
        } else {
            const __gm__ int64_t *ep = reinterpret_cast<const __gm__ int64_t *>(recurrence.prefix);
            uint32_t s = static_cast<uint32_t>(ep[0]);
            for (uint32_t b = 0; b < recurrence.batch; ++b) {
                const uint32_t e = static_cast<uint32_t>(ep[b + 1]);
                if (e > s) {
                    ++activeCnt;
                    const uint32_t len = e - s;
                    if (len > maxLen) {
                        maxLen = len;
                    }
                    crosses |= (s / 64u != (e - 1u) / 64u);
                    s = e;
                }
            }
            if (params.heads <= 12u && maxLen >= 16u && activeCnt <= 24u) {
                longCnt = 0;
                uint32_t s2 = static_cast<uint32_t>(ep[0]);
                for (uint32_t b = 0; b < recurrence.batch; ++b) {
                    const uint32_t e2 = static_cast<uint32_t>(ep[b + 1]);
                    if (e2 > s2) {
                        if ((e2 - s2) * 2u > maxLen) {
                            ++longCnt;
                        }
                        s2 = e2;
                    }
                }
            }
        }
        longest = maxLen;
        trueCrosses = crosses;
        params.activeBatch = activeCnt ? activeCnt : 1u;
        params.hasEmptySeq = (activeCnt != recurrence.batch);
    } else {
        // Zero stack array O(activeCount <= 384) jump scan for B > 512 empty-slot cases
        kda::Recurrence recJump{};
        const uint32_t activeCnt = recJump.collectActive(recurrence, 0, params.rows, nullptr, longest, trueCrosses);
        params.activeBatch = activeCnt ? activeCnt : 1u;
        params.hasEmptySeq = (activeCnt != recurrence.batch);
        if (params.heads <= 12u && longest >= 16u && params.activeBatch <= 24u) {
            longCnt = 0;
            for (uint32_t r = 0; r < params.rows;) {
                const uint32_t b = recJump.owner(recurrence, r);
                const uint32_t e = recJump.prefix(recurrence, b + 1);
                if ((e - r) * 2u > longest) {
                    ++longCnt;
                }
                r = e;
            }
        }
    }
    Catlass::Arch::Resource<kda::Arch> resource;
    if (TILING_KEY_IS(5)) {
        // Output storage is private until the QKV projection has finished on every core.
        GM_ADDR scales = out + uint64_t(params.rows) * params.hidden;
        params.projectedQkv = params.decayRing;
        params.mxWeightScale = weightScale;
        params.hasT01Workspace = true;
        params.decayRing += uint64_t(params.rows) * params.heads * 3 * 128 * sizeof(kda::Bf);
        recurrence.crosses = (params.rows <= 64) ? 0u : uint32_t(trueCrosses);
        const uint64_t planeCols = 4ull * params.heads * 128 + (params.heads + 15) / 16 * 16;
        const uint32_t minShardLen = (params.heads == 12u) ? 16u : 32u;
        const uint32_t aicCores = AscendC::GetBlockNum();
        const bool preferValueShards =
            params.hasT01Workspace
                ? (params.rows >= minShardLen && params.rows <= 384u && longest >= minShardLen &&
                   params.activeBatch <= 24u &&
                   uint64_t(params.heads) * (params.activeBatch + longCnt) <= 2u * aicCores &&
                   planeCols <= params.hidden && out != x)
                : (recurrence.crosses != 0 && params.rows >= 64u && params.rows <= 384u &&
                   longest > kda::kSliceRows &&
                   uint64_t(params.rows) >= uint64_t(params.activeBatch) * 16u &&
                   planeCols <= params.hidden && out != x);
        const uint32_t paddedRows = (params.rows + 15) / 16 * 16;
        params.prestageValueShards = params.hasT01Workspace && preferValueShards;
        const bool resident = params.hasT01Workspace && !preferValueShards;
        recurrence.staged = preferValueShards ? 0 : ((!recurrence.crosses || resident) ? 3 : 0);
        if (params.hidden == 7168 && (aicCores == 32u || aicCores == 28u)) {
            if (params.heads == 6 && params.rows <= 192 &&
                (params.prestageValueShards || recurrence.staged == 3)) {
                params.coScheduleWaves = 1u;
            } else if (params.heads == 12 && params.rows <= 16 &&
                       !params.prestageValueShards && recurrence.staged == 3) {
                params.coScheduleWaves = 1u;
            } else if (params.heads == 12 && params.rows <= 168 && aicCores == 32u && !params.prestageValueShards && recurrence.staged == 3) {
                params.coScheduleWaves = 2u;
            }
        }
        kda::MegaKernel<false, false, true>{resource}.PrepareFirstMxWave(params);
        if ASCEND_IS_AIV {
            const uint32_t aivId = uint32_t(AscendC::GetBlockIdx());
            const uint32_t aivNum = uint32_t(2 * AscendC::GetBlockNum());
            if ((params.coScheduleWaves > 0 || params.firstWaveReady) && kda::useDecayGemv(params.rows, params.hidden)) {
                GM_ADDR tempDecayA = (params.coScheduleWaves > 0)
                                         ? kda::MegaKernel<false, false, true>{resource}.CoScheduleTempDecayA(params, paddedRows)
                                         : params.decayRing;
                kda::shortDecayA(resource, x, wa, tempDecayA, params.rows, aivId, aivNum, params.hidden);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            kda::QuantizeHiddenSimd(resource, x, out, scales, params.rows, params.hidden,
                aivId, aivNum, tilingData.mxAlgorithm);
        }
        if ASCEND_IS_AIV {
            // Hardware FFTS+ all-AIV -> all-AIC barrier (zero GM atomic SyncAll across all MxQkv paths)
            AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(10u);
            AscendC::CrossCoreWaitFlag<0, PIPE_MTE3>(10u);
            if (!(uint32_t(AscendC::GetBlockIdx()) & 1u)) {
                AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(11u);
            }
        }
        if ASCEND_IS_AIC {
            AscendC::CrossCoreSetFlag<0, PIPE_FIX>(12u);
            AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(12u);
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(11u);
        }
        if (params.coScheduleWaves > 0) {
            kda::MegaKernel<false, false, true>{resource}.ProjectCoScheduledPhase1(params, out, scales);
        } else if ASCEND_IS_AIC {
            if (params.mxFirstHeads) {
                kda::ProjectMxHeads(resource, out, qkv, weightScale, params.projectedQkv,
                                    params.rows, params.heads, params.hidden, 0, params.mxFirstHeads);
            } else {
                kda::ProjectMxQkv(resource, out, scales, qkv, weightScale, params.projectedQkv, params.rows,
                                  params.heads * 384, params.hidden);
            }
            if (params.firstWaveReady && kda::useDecayGemv(params.rows, params.hidden)) {
                kda::MegaKernel<false, false, true>{resource}.ProjectDeferredDecayB(params);
            }
        }
        if (params.prestageValueShards) {
            if ASCEND_IS_AIV {
                GM_ADDR histDst = kda::MegaKernel<true, true, true>{resource}.PrestageHistoryAddr(params);
                kda::MegaKernel<true, true, true>{resource}.CopyConvHistorySnapshot(
                    params, 0, params.rows, histDst, uint32_t(AscendC::GetBlockIdx()),
                    uint32_t(2 * AscendC::GetBlockNum()));
                AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(10u);
                AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(10u);
            }
        }
        if ASCEND_IS_AIC {
            // Hardware FFTS+ all-AIC -> all-AIV barrier (AIC proceeds straight to Stage 2 setup!)
            AscendC::CrossCoreSetFlag<0, PIPE_FIX>(13u);
            AscendC::CrossCoreWaitFlag<0, PIPE_FIX>(13u);
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(14u);
        }
        if ASCEND_IS_AIV {
            AscendC::CrossCoreWaitFlag<2, PIPE_MTE2>(14u);
        }
        if (recurrence.staged == 0) {
            kda::MegaKernel<true, true, true> op(resource);
            op(params);
        } else if (uint64_t(params.rows) >= uint64_t(params.activeBatch) * 16) {
            kda::MegaKernel<false, true, true> op(resource);
            op(params);
        } else {
            kda::MegaKernel<false, false, true> op(resource);
            op(params);
        }
    } else if (TILING_KEY_IS(4)) {
        recurrence.crosses = (params.rows <= 64) ? 0u : uint32_t(trueCrosses);
        recurrence.staged = recurrence.crosses ? 0 : 3;
        if (recurrence.crosses) {
            kda::MegaKernel<true> op(resource);
            op(params);
        } else if (uint64_t(params.rows) >= uint64_t(params.activeBatch) * 16) {
            kda::MegaKernel<false, true> op(resource);
            op(params);
        } else {
            kda::MegaKernel<false> op(resource);
            op(params);
        }
    } else if (TILING_KEY_IS(1)) {
        if (uint64_t(params.rows) >= uint64_t(params.activeBatch) * 16) {
            kda::MegaKernel<false, true> op(resource);
            op(params);
        } else {
            kda::MegaKernel<false> op(resource);
            op(params);
        }
    } else if (TILING_KEY_IS(2)) {
        kda::MegaKernel<true> op(resource);
        op(params);
    } else if (TILING_KEY_IS(3)) {
        kda::MegaKernel<false, true> op(resource);
        op(params);
    }
#endif
}
