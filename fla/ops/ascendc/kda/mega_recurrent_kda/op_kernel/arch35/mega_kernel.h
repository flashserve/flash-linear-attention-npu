#pragma once
#include "short_decay_projection.h"
#include "head_group_ready.h"
#include "mx_qkv.h"
#include "catlass/arch/cross_core_sync.hpp"

namespace kda {
// One BF16 tile in the paired AIV's UB. Beta has one value per row and a padded stride of 16.
constexpr uint32_t kSlotBytes = 20992;
constexpr uint32_t kSliceRows = 16;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kGlobalRows = 64;
CATLASS_DEVICE uint32_t OutputPanels(uint32_t hidden, uint32_t tile)
{
    return (hidden - 1) / tile + 1;
}
CATLASS_DEVICE uint32_t PanelWidth(uint32_t hidden, uint32_t start, uint32_t tile)
{
    return hidden - start < tile ? hidden - start : tile;
}
CATLASS_DEVICE bool SpreadOutputColumns(uint32_t hidden, uint32_t panel, uint32_t groups)
{
    return hidden % 32 == 0 && OutputPanels(hidden, panel) < groups && hidden / 32 >= groups;
}
constexpr uint32_t kFreeSlotFlagBase = 2;
constexpr uint32_t kReadySlotFlagBase = 4;
enum class Plane : uint32_t {
    Q,
    K,
    V,
    Decay,
    Gate,
    Beta
};

struct MegaParams {
    GM_ADDR hiddenStates;
    GM_ADDR qkvWeight;
    GM_ADDR projectedQkv;
    bool firstWaveReady = false;
    bool hasT01Workspace = false;
    bool prestageValueShards = false;
    uint32_t mxFirstHeads = 0;
    uint32_t activeBatch = 0;
    uint32_t coScheduleWaves = 0;
    bool hasEmptySeq = false;
    GM_ADDR mxWeightScale = nullptr;
    GM_ADDR decayAWeight;
    GM_ADDR decayBWeight;
    GM_ADDR gateWeight;
    GM_ADDR betaWeight;
    GM_ADDR decayRing;
    uint32_t rows, heads, hidden;
    RecurrenceArgs recurrence{};
};

// The Vector side publishes the second head group while Cube is computing the first.
using OutputCopy = Catlass::Gemm::Tile::PackedTileCopyTla<Arch, Bf, Row, Bf, Col, Bf, Row>;
template <int32_t HeadDelta, uint32_t LoadK, bool Grouped, uint32_t StreamGroupHeads = 0>
struct StreamingOutputCopy : OutputCopy {
    template <class Source>
    struct CopyGmToL1A : OutputCopy::template CopyGmToL1A<Source> {
        template <class Destination, class Tile>
        CATLASS_DEVICE void operator()(Destination &dst, Tile &src)
        {
            uint32_t width = tla::get<0>(src.layout().stride());
            const uint32_t splitHeads = uint32_t(int32_t(width / kHeadDim / 2) + HeadDelta);
            uint32_t second = splitHeads * kHeadDim / LoadK * LoadK;
            const uint32_t start = uint32_t(tla::get<1>(src.coord()));
            if constexpr (Grouped) {
                const uint32_t half = width / kHeadDim / 2;
                HeadGroupReady(half).WaitGatedTile(start, width - start < LoadK ? width - start : LoadK, half);
            } else if constexpr (StreamGroupHeads > 0) {
                const uint32_t firstWaveK = splitHeads * kHeadDim;
                const uint32_t actualK = width - start < LoadK ? width - start : LoadK;
                for (uint32_t k = start; k < start + actualK; k += kHeadDim) {
                    if (k >= firstWaveK && ((k - firstWaveK) / kHeadDim) % StreamGroupHeads == 0) {
                        AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(HeadGroupReady::kGatedReady);
                    }
                }
            } else if (start == second) {
                AscendC::SyncAll<false>();
            }
            OutputCopy::template CopyGmToL1A<Source>::operator()(dst, src);
        }
    };
};
template <bool SpansTile, bool AllowColumnMajor = SpansTile, bool MxQkv = false>
class MegaKernel {
public:
    using Params = MegaParams;
    Catlass::Arch::Resource<Arch> &resource_;

    CATLASS_DEVICE explicit MegaKernel(Catlass::Arch::Resource<Arch> &res) : resource_(res) {}

    // The first BF16 head projections consume the original input while Vector quantizes it.
    CATLASS_DEVICE void CopyConvHistorySnapshot(const Params &p, uint32_t first, uint32_t rows, GM_ADDR history,
                                                uint32_t id, uint32_t aivWorkers)
    {
        const auto &a = p.recurrence;
        const uint32_t width = p.heads * 128;
        Recurrence rec;
        uint32_t activeSeqs[384];
        uint32_t beginSeq = 0, activeCount = 0;
        if (!p.hasEmptySeq) {
            beginSeq = rec.owner(a, first);
            activeCount = rec.owner(a, first + rows - 1) - beginSeq + 1;
        } else {
            uint32_t dummyL = 0;
            bool dummyC = false;
            activeCount = rec.collectActive(a, first, rows, activeSeqs, dummyL, dummyC);
        }
        for (uint32_t task = id; task < activeCount * p.heads; task += aivWorkers) {
            const uint32_t actIdx = task / p.heads, h = task % p.heads;
            const uint32_t b = p.hasEmptySeq ? activeSeqs[actIdx] : (beginSeq + actIdx);
            const uint32_t start = rec.prefix(a, b);
            const int32_t rawSlot = mem<int32_t>(a.indices).GetValue(b);
            if (rawSlot < 0) {
                continue;
            }
            const uint32_t slot = static_cast<uint32_t>(rawSlot);
            const uint32_t accepted = mem<int32_t>(a.accepted).GetValue(b);
            const uint32_t hs = first > start ? first - start - 1 : (accepted ? accepted - 1 : 0);
            const uint64_t base = uint64_t(slot) * a.convStride + uint64_t(hs) * 3 * width + h * 128;
            auto local = resource_.ubBuf.template GetBufferByByte<Bf>(kMxUbOffset);
            AscendC::DataCopyPad(local, mem<Bf>(a.conv, base),
                                 AscendC::DataCopyExtParams{9, 256, (width - 128) * 2, 0, 0},
                                 AscendC::DataCopyPadExtParams<Bf>{});
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(mem<Bf>(history, uint64_t(actIdx) * 9 * width + h * 128), local,
                                 AscendC::DataCopyExtParams{9, 256, 0, (width - 128) * 2, 0});
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    CATLASS_DEVICE GM_ADDR PrestageHistoryAddr(const Params &p) const
    {
        // Placed at the 512B-aligned tail of `output` [0 .. rows * 7168 * 2):
        // - Disjoint from Phase 1 codes+scales [0 .. rows * 7392) (free tail >= 222 KiB >= max 124.5 KiB history);
        // - Disjoint from Half 0 Out GEMM [0 .. midRow * 14336) and Half 1 yHalf [midRow * 14336 .. + (rows-midRow)*6144)
        //   (free tail >= 392 KiB), and dead before Half 1 Out GEMM wakes on kGatedReady #1!
        // Zero extra workspace bytes beyond kda_workspace.h!
        const uint64_t histBytes =
            ((uint64_t(p.activeBatch ? p.activeBatch : 1u) * 9ull * p.heads * 128ull * sizeof(Bf)) + 511ull) & ~511ull;
        const uint64_t outBytes = uint64_t(p.rows) * p.hidden * sizeof(Bf);
        return p.recurrence.output + ((outBytes - histBytes) & ~511ull);
    }

    CATLASS_DEVICE GM_ADDR CoScheduleTempDecayA(const Params &p, uint32_t planeRows) const
    {
        const uint32_t width = p.heads * 128;
        return p.decayRing + 3ull * uint64_t(planeRows) * width * 2 + uint64_t(planeRows) * 32;
    }

    CATLASS_DEVICE GM_ADDR TailScratchYOutAddr(const Params &p, uint32_t planeRows) const
    {
        const uint64_t tempCap = uint64_t(planeRows) * 256 > 32768ull ? uint64_t(planeRows) * 256 : 32768ull;
        return CoScheduleTempDecayA(p, planeRows) + tempCap;
    }

    CATLASS_DEVICE GM_ADDR TailScratchHistAddr(const Params &p, uint32_t planeRows) const
    {
        const uint32_t width = p.heads * 128;
        return TailScratchYOutAddr(p, planeRows) + uint64_t(planeRows) * width * sizeof(float);
    }

    CATLASS_DEVICE void ProjectCoScheduledPhase0(const Params &p)
    {
        if ASCEND_IS_AIC {
            const uint32_t id = AscendC::GetBlockIdx();
            const uint32_t groups = AscendC::GetBlockNum();
            const uint32_t planeRows = (p.rows + 15) / 16 * 16;
            const uint32_t width = p.heads * 128;
            const bool fullN12Gate = (p.heads == 12u && p.coScheduleWaves == 1u);
            if (fullN12Gate) {
                // Spatial heterogeneous Prelude for N=12 single-wave (rows <= 16):
                // 28-AIC: 16x16 Gate (256 cols, 229 KB/core) + 8x16 DecayA + 1 Beta; remaining 1280 Gate cols co-scheduled with QKV in Phase1.
                // 32-AIC: 24x32 Gate (768 cols, 459 KB/core) + 4x32 DecayA + 1 Beta; remaining 768 Gate cols co-scheduled with QKV in Phase1.
                GM_ADDR gateDest = p.decayRing + 2ull * uint64_t(planeRows) * width * 2;
                GM_ADDR tempDecayA = CoScheduleTempDecayA(p, planeRows);
                GM_ADDR betaDest = p.decayRing + 3ull * uint64_t(planeRows) * width * 2;
                if (groups == 28u) {
                    // 28-AIC optimal 2-beat stagger: Prelude 24x64 Gate (917 KB, overlaps AIV shortDecayA+QuantizeHiddenSimd
                    // cleanly on B=1..3 with zero B=2->4 inversion) + 3 DecayA (48/48/32) + 1 Beta; Phase1 28-core MX-QKV + DecayB.
                    if (id < 24u) {
                        MatmulPlainToGm<64, 1536, 256, 16>(p.hiddenStates, p.gateWeight, gateDest, 0, id * 64u, 0,
                                                           id * 64u, width, p.rows, 7168, 64, true);
                    } else if (id < 27u && !useDecayGemv(p.rows, p.hidden)) {
                        const uint32_t rk = id - 24u;
                        const uint32_t col = rk * 48u;
                        const uint32_t nc = (rk == 2u) ? 32u : 48u;
                        if (nc > 32u) {
                            MatmulPlainToGm<64, 1024, 256, 16>(p.hiddenStates, p.decayAWeight, tempDecayA, 0, col, 0,
                                                               col, 128, p.rows, 7168, nc, false);
                        } else {
                            MatmulPlainToGm<32, 1024, 256, 16>(p.hiddenStates, p.decayAWeight, tempDecayA, 0, col, 0,
                                                               col, 128, p.rows, 7168, nc, false);
                        }
                    } else if (id == 27u) {
                        MatmulPlainToGm<32, 1024, 256, 16>(p.hiddenStates, p.betaWeight, betaDest, 0, 0, 0, 0, 16,
                                                           p.rows, 7168, p.heads, false);
                    }
                } else {
                    if (id < 24u) {
                        MatmulPlainToGm<32, 1024, 256, 16>(p.hiddenStates, p.gateWeight, gateDest, 0, id * 32u, 0,
                                                           id * 32u, width, p.rows, 7168, 32, true);
                    } else if (id < 28u && !useDecayGemv(p.rows, p.hidden)) {
                        const uint32_t col = (id - 24u) * 32u;
                        MatmulPlainToGm<32, 1024, 256, 16>(p.hiddenStates, p.decayAWeight, tempDecayA, 0, col, 0, col,
                                                           128, p.rows, 7168, 32, false);
                    } else if (id == 28u) {
                        MatmulPlainToGm<32, 1024, 256, 16>(p.hiddenStates, p.betaWeight, betaDest, 0, 0, 0, 0, 16,
                                                           p.rows, 7168, p.heads, false);
                    }
                }
                return;
            }
            if (id < 24u) {
                GM_ADDR gateDest = p.decayRing + 2ull * uint64_t(planeRows) * width * 2;
                const uint32_t col = id * 32u;
                const bool oneUse = (p.heads > 6u);
                if (p.rows <= 16) {
                    MatmulPlainToGm<32, 1024, 256, 16>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col, width,
                                                       p.rows, 7168, 32, oneUse);
                } else if (p.rows <= 32) {
                    MatmulPlainToGm<32, 1024, 256, 32>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col, width,
                                                       p.rows, 7168, 32, oneUse);
                } else if (p.rows <= 64) {
                    MatmulPlainToGm<32, 1024, 256, 64>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col, width,
                                                       p.rows, 7168, 32, oneUse);
                } else if (p.rows <= 128) {
                    MatmulPlainToGm<32, 512, 128, 128>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col, width,
                                                       p.rows, 7168, 32, oneUse);
                } else {
                    MatmulPlainToGm<32, 384, 64, 192>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col, width,
                                                      p.rows, 7168, 32, oneUse);
                }
            } else if (id < groups - 1u && !useDecayGemv(p.rows, p.hidden)) {
                GM_ADDR tempDecayA = CoScheduleTempDecayA(p, planeRows);
                const uint32_t rank = id - 24u;
                const uint32_t decayCores = groups - 25u;
                const uint32_t col = (decayCores == 7u) ? (rank * 16u) : (rank * 48u);
                const uint32_t nCols = (decayCores == 7u) ? ((rank == 6u) ? 32u : 16u) : ((rank == 2u) ? 32u : 48u);
                if (p.rows <= 16) {
                    if (nCols > 32u) {
                        MatmulPlainToGm<64, 1024, 256, 16>(p.hiddenStates, p.decayAWeight, tempDecayA, 0, col, 0, col,
                                                           128, p.rows, 7168, nCols, false);
                    } else {
                        MatmulPlainToGm<32, 1024, 256, 16>(p.hiddenStates, p.decayAWeight, tempDecayA, 0, col, 0, col,
                                                           128, p.rows, 7168, nCols, false);
                    }
                } else if (p.rows <= 32) {
                    if (nCols > 32u) {
                        MatmulPlainToGm<64, 512, 128, 32>(p.hiddenStates, p.decayAWeight, tempDecayA, 0, col, 0, col,
                                                          128, p.rows, 7168, nCols, false);
                    } else {
                        MatmulPlainToGm<32, 1024, 256, 32>(p.hiddenStates, p.decayAWeight, tempDecayA, 0, col, 0, col,
                                                           128, p.rows, 7168, nCols, false);
                    }
                } else if (p.rows <= 64) {
                    if (nCols > 32u) {
                        MatmulPlainToGm<64, 512, 128, 64>(p.hiddenStates, p.decayAWeight, tempDecayA, 0, col, 0, col,
                                                          128, p.rows, 7168, nCols, false);
                    } else {
                        MatmulPlainToGm<32, 1024, 256, 64>(p.hiddenStates, p.decayAWeight, tempDecayA, 0, col, 0, col,
                                                           128, p.rows, 7168, nCols, false);
                    }
                } else if (p.rows <= 128) {
                    if (nCols > 32u) {
                        MatmulPlainToGm<64, 512, 128, 128>(p.hiddenStates, p.decayAWeight, tempDecayA, 0, col, 0, col,
                                                           128, p.rows, 7168, nCols, false);
                    } else {
                        MatmulPlainToGm<32, 512, 128, 128>(p.hiddenStates, p.decayAWeight, tempDecayA, 0, col, 0, col,
                                                           128, p.rows, 7168, nCols, false);
                    }
                } else {
                    if (nCols > 32u) {
                        MatmulPlainToGm<64, 384, 64, 192>(p.hiddenStates, p.decayAWeight, tempDecayA, 0, col, 0, col,
                                                          128, p.rows, 7168, nCols, false);
                    } else {
                        MatmulPlainToGm<32, 384, 64, 192>(p.hiddenStates, p.decayAWeight, tempDecayA, 0, col, 0, col,
                                                          128, p.rows, 7168, nCols, false);
                    }
                }
            } else if (id == groups - 1u) {
                GM_ADDR betaDest = p.decayRing + 3ull * uint64_t(planeRows) * width * 2;
                if (p.rows <= 16) {
                    MatmulPlainToGm<32, 1024, 256, 16>(p.hiddenStates, p.betaWeight, betaDest, 0, 0, 0, 0, 16,
                                                       p.rows, 7168, p.heads, false);
                } else if (p.rows <= 32) {
                    MatmulPlainToGm<32, 1024, 256, 32>(p.hiddenStates, p.betaWeight, betaDest, 0, 0, 0, 0, 16,
                                                       p.rows, 7168, p.heads, false);
                } else if (p.rows <= 64) {
                    MatmulPlainToGm<32, 1024, 256, 64>(p.hiddenStates, p.betaWeight, betaDest, 0, 0, 0, 0, 16,
                                                       p.rows, 7168, p.heads, false);
                } else if (p.rows <= 128) {
                    MatmulPlainToGm<32, 512, 128, 128>(p.hiddenStates, p.betaWeight, betaDest, 0, 0, 0, 0, 16,
                                                       p.rows, 7168, p.heads, false);
                } else {
                    MatmulPlainToGm<32, 384, 64, 192>(p.hiddenStates, p.betaWeight, betaDest, 0, 0, 0, 0, 16,
                                                      p.rows, 7168, p.heads, false);
                }
            }
        }
    }

    CATLASS_DEVICE void ProjectCoScheduledPhase1(const Params &p, GM_ADDR codes, GM_ADDR scales)
    {
        if ASCEND_IS_AIC {
            const uint32_t id = AscendC::GetBlockIdx();
            const uint32_t planeRows = (p.rows + 15) / 16 * 16;
            const uint32_t width = p.heads * 128;
            GM_ADDR tempDecayA = CoScheduleTempDecayA(p, planeRows);
            GM_ADDR decayDest = p.decayRing + 1ull * uint64_t(planeRows) * width * 2;
            if (p.coScheduleWaves == 1u) {
                if (p.heads == 12u) {
                    const uint32_t groups = AscendC::GetBlockNum();
                    GM_ADDR gateDest = p.decayRing + 2ull * uint64_t(planeRows) * width * 2;
                    if (groups == 28u) {
                        // 28/28 full-chip MX-QKV (24x160 + 4x192 cols = 1419 KB max) + 12 DecayB piggybacked on lightly-loaded cores.
                        ProjectMxQkv(resource_, codes, scales, p.qkvWeight, p.mxWeightScale, p.projectedQkv,
                                     p.rows, p.heads * 384, p.hidden);
                        if (id < 13u && id != 6u) {
                            const uint32_t h = (id < 6u) ? id : (id - 1u);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            MatmulPlainToGm<128, 128, 128, 16>(tempDecayA, p.decayBWeight, decayDest, 0, h * 128u, 0,
                                                               h * 128u, width, p.rows, 128, 128, false);
                        }
                    } else {
                        // 32/32 full-chip spatial co-schedule: 24x192 MX-QKV (1419 KB) + 8x96 BF16 Gate (1376 KB) + DecayB (32-64 KB).
                        if (id < 24u) {
                            ProjectMxQkvTile<16, 192>(resource_, codes, scales, p.qkvWeight, p.mxWeightScale,
                                                      p.projectedQkv, p.rows, p.heads * 384, 16, p.hidden, 0, 0, 24);
                        } else {
                            const uint32_t r = id - 24u;
                            const uint32_t gCol = 768u + r * 96u;
                            MatmulPlainToGm<96, 1024, 128, 16>(p.hiddenStates, p.gateWeight, gateDest, 0, gCol, 0, gCol,
                                                               width, p.rows, 7168, 96, true);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            MatmulPlainToGm<128, 128, 128, 16>(tempDecayA, p.decayBWeight, decayDest, 0, r * 128u, 0,
                                                               r * 128u, width, p.rows, 128, 128, false);
                            if (r < 4u) {
                                const uint32_t h1 = r + 8u; // heads 8..11
                                AscendC::PipeBarrier<PIPE_ALL>();
                                MatmulPlainToGm<128, 128, 128, 16>(tempDecayA, p.decayBWeight, decayDest, 0, h1 * 128u,
                                                                   0, h1 * 128u, width, p.rows, 128, 128, false);
                            }
                        }
                    }
                } else {
                    ProjectMxQkv(resource_, codes, scales, p.qkvWeight, p.mxWeightScale, p.projectedQkv,
                                 p.rows, p.heads * 384, p.hidden);
                    if (id <= 6u && id != 3u) {
                        const uint32_t h = (id < 3u) ? id : (id - 1u);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        if (p.rows <= 16) {
                            MatmulPlainToGm<128, 128, 128, 16>(tempDecayA, p.decayBWeight, decayDest, 0, h * 128u, 0,
                                                               h * 128u, width, p.rows, 128, 128, false);
                        } else if (p.rows <= 32) {
                            MatmulPlainToGm<128, 128, 128, 32>(tempDecayA, p.decayBWeight, decayDest, 0, h * 128u, 0,
                                                               h * 128u, width, p.rows, 128, 128, false);
                        } else if (p.rows <= 64) {
                            MatmulPlainToGm<128, 128, 128, 64>(tempDecayA, p.decayBWeight, decayDest, 0, h * 128u, 0,
                                                               h * 128u, width, p.rows, 128, 128, false);
                        } else {
                            MatmulPlainToGm<128, 128, 64, 192>(tempDecayA, p.decayBWeight, decayDest, 0, h * 128u, 0,
                                                               h * 128u, width, p.rows, 128, 128, false);
                        }
                    }
                }
            } else {
                const uint32_t groups = AscendC::GetBlockNum();
                if (id < 18u) {
                    ProjectMxCoScheduledQkv18(resource_, codes, p.qkvWeight, p.mxWeightScale, p.projectedQkv,
                                              p.rows, p.heads, p.hidden, 0u);
                } else if (id < (groups == 28u ? 28u : 30u)) {
                    const uint32_t h0 = id - 18u;
                    const uint32_t iters = (groups == 28u && id >= 26u) ? 2u : 1u;
                    for (uint32_t it = 0u; it < iters; ++it) {
                        if (it > 0u) {
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                        const uint32_t h = (it == 0u) ? h0 : (h0 + 2u);
                        if (p.rows <= 16) {
                            MatmulPlainToGm<128, 128, 128, 16>(tempDecayA, p.decayBWeight, decayDest, 0, h * 128u, 0,
                                                               h * 128u, width, p.rows, 128, 128, false);
                        } else if (p.rows <= 32) {
                            MatmulPlainToGm<128, 128, 128, 32>(tempDecayA, p.decayBWeight, decayDest, 0, h * 128u, 0,
                                                               h * 128u, width, p.rows, 128, 128, false);
                        } else if (p.rows <= 64) {
                            MatmulPlainToGm<128, 128, 128, 64>(tempDecayA, p.decayBWeight, decayDest, 0, h * 128u, 0,
                                                               h * 128u, width, p.rows, 128, 128, false);
                        } else {
                            MatmulPlainToGm<128, 128, 64, 192>(tempDecayA, p.decayBWeight, decayDest, 0, h * 128u, 0,
                                                               h * 128u, width, p.rows, 128, 128, false);
                        }
                    }
                }
            }
        }
    }

    CATLASS_DEVICE void ProjectCoScheduledWave1(const Params &p, GM_ADDR codes)
    {
        if ASCEND_IS_AIC {
            const uint32_t id = AscendC::GetBlockIdx();
            const uint32_t groups = AscendC::GetBlockNum();
            if (id < 18u) {
                ProjectMxCoScheduledQkv18(resource_, codes, p.qkvWeight, p.mxWeightScale, p.projectedQkv,
                                          p.rows, p.heads, p.hidden, 6u);
            } else if (groups == 28u) {
                // 28-AIC Wave 1 Gate (768 cols across 10 cores): 8x80 cols (640) + 2x64 cols (128) = 768 exact!
                const uint32_t planeRows = (p.rows + 15) / 16 * 16;
                const uint32_t width = p.heads * 128;
                GM_ADDR gateDest = p.decayRing + 2ull * uint64_t(planeRows) * width * 2;
                const uint32_t r = id - 18u;
                if (r < 8u) {
                    const uint32_t col = 6u * 128u + r * 80u;
                    if (p.rows <= 16) {
                        MatmulPlainToGm<80, 1024, 128, 16>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col,
                                                           width, p.rows, 7168, 80, true);
                    } else if (p.rows <= 32) {
                        MatmulPlainToGm<80, 1024, 128, 32>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col,
                                                           width, p.rows, 7168, 80, true);
                    } else if (p.rows <= 64) {
                        MatmulPlainToGm<80, 512, 128, 64>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col,
                                                          width, p.rows, 7168, 80, true);
                    } else if (p.rows <= 128) {
                        MatmulPlainToGm<80, 512, 128, 128>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col,
                                                           width, p.rows, 7168, 80, true);
                    } else {
                        MatmulPlainToGm<80, 384, 64, 192>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col,
                                                          width, p.rows, 7168, 80, true);
                    }
                } else {
                    const uint32_t col = 6u * 128u + 640u + (r - 8u) * 64u;
                    if (p.rows <= 16) {
                        MatmulPlainToGm<64, 1024, 256, 16>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col,
                                                           width, p.rows, 7168, 64, true);
                    } else if (p.rows <= 32) {
                        MatmulPlainToGm<64, 1024, 256, 32>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col,
                                                           width, p.rows, 7168, 64, true);
                    } else if (p.rows <= 64) {
                        MatmulPlainToGm<64, 512, 128, 64>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col,
                                                          width, p.rows, 7168, 64, true);
                    } else if (p.rows <= 128) {
                        MatmulPlainToGm<64, 512, 128, 128>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col,
                                                           width, p.rows, 7168, 64, true);
                    } else {
                        MatmulPlainToGm<64, 384, 64, 192>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col,
                                                          width, p.rows, 7168, 64, true);
                    }
                }
            } else if (id < 30u) {
                const uint32_t planeRows = (p.rows + 15) / 16 * 16;
                const uint32_t width = p.heads * 128;
                GM_ADDR gateDest = p.decayRing + 2ull * uint64_t(planeRows) * width * 2;
                const uint32_t col = 6u * 128u + (id - 18u) * 64u;
                if (p.rows <= 16) {
                    MatmulPlainToGm<64, 1024, 256, 16>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col,
                                                       width, p.rows, 7168, 64, true);
                } else if (p.rows <= 32) {
                    MatmulPlainToGm<64, 1024, 256, 32>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col,
                                                       width, p.rows, 7168, 64, true);
                } else if (p.rows <= 64) {
                    MatmulPlainToGm<64, 512, 128, 64>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col,
                                                      width, p.rows, 7168, 64, true);
                } else if (p.rows <= 128) {
                    MatmulPlainToGm<64, 512, 128, 128>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col,
                                                       width, p.rows, 7168, 64, true);
                } else {
                    MatmulPlainToGm<64, 384, 64, 192>(p.hiddenStates, p.gateWeight, gateDest, 0, col, 0, col,
                                                      width, p.rows, 7168, 64, true);
                }
            }
        }
    }

    CATLASS_DEVICE void PrepareFirstMxWave(Params &p)
    {
        if (MxQkv && p.coScheduleWaves > 0) {
            p.firstWaveReady = !p.prestageValueShards;
            ProjectCoScheduledPhase0(p);
            return;
        }
        if (MxQkv && p.prestageValueShards) {
            if ASCEND_IS_AIC {
                const uint32_t padded = (p.rows + 15) / 16 * 16;
                Params frame = p;
                frame.recurrence.staged = 3;
                frame.firstWaveReady = false;
                ProjectHeadWave<2>(frame, p.decayRing, padded, 0, 1, AscendC::GetBlockIdx(),
                                   AscendC::GetBlockNum(), false, true);
            }
            return;
        }
        const auto shape = PlanWaves(p.rows);
        const uint32_t frameCap = T01FrameCapacity(p.heads);
        const bool singleWaveSmall = MxQkv && p.recurrence.staged == 3 && p.heads >= 2 && p.heads <= 6 &&
                                     p.rows >= kSliceRows && p.rows <= 384;
        const uint32_t effBatch = p.activeBatch ? p.activeBatch : p.recurrence.batch;
        const bool stagedFrame = !singleWaveSmall && p.rows > 256 &&
                                 (MxQkv ? (p.rows <= frameCap) :
                                          (uint64_t(p.rows) <= uint64_t(effBatch) * 4));
        p.firstWaveReady = singleWaveSmall ||
                           (p.recurrence.staged == 3 && p.rows >= (MxQkv ? 1u : kSliceRows) && p.heads >= 2 &&
                            (shape.count == 1 || stagedFrame));
        const uint32_t cores = AscendC::GetBlockNum();
        if (p.firstWaveReady && p.heads > 6 && p.rows <= frameCap && cores >= 3) {
            const uint32_t left = FirstWaveHeads(p, cores);
            const uint32_t smaller = left < p.heads - left ? left : p.heads - left;
            if (uint64_t(smaller) * 12 >= cores) {
                p.mxFirstHeads = left;
            }
        }
        if ASCEND_IS_AIC {
            if (singleWaveSmall) {
                // Single-wave all-head projection: temporary decayA uses [0, planeRows*256) at p.decayRing
                // (dead after decayB finishes before SyncAll #1, later reused by gated=[0, planeRows*width*2)),
                // while SkippedPlanes=2 stores Decay, Gate, Beta at [1..3]*planeRows*width*2 (100% disjoint!).
                const uint32_t planeRows = (p.rows + 15) / 16 * 16;
                ProjectHeadWave<2>(p, p.decayRing, planeRows, 0, 1, AscendC::GetBlockIdx(),
                                   cores, false, false);
            } else if (p.firstWaveReady) {
                Params frame = p;
                uint32_t planeRows = shape.firstCapacity;
                GM_ADDR planes = p.decayRing + shape.decayRows * 256 + uint64_t(shape.storageRows) * p.heads * 256;
                if (stagedFrame) {
                    const uint32_t capacity = T01FrameCapacity(p.heads);
                    frame.rows = p.rows <= capacity ? p.rows : capacity / kGlobalRows * kGlobalRows;
                    planeRows = (frame.rows + 15) / 16 * 16;
                    planes = p.decayRing + planeRows * 256;
                }
                const bool deferDecay = MxQkv && useDecayGemv(p.rows, p.hidden);
                ProjectHeadWave(frame, planes, planeRows, 0, 2, AscendC::GetBlockIdx(),
                                cores, deferDecay, stagedFrame, -1, deferDecay);
            }
        }
    }

    CATLASS_DEVICE void ProjectDeferredDecayB(const Params &p)
    {
        if ASCEND_IS_AIC {
            const auto shape = PlanWaves(p.rows);
            const uint32_t planeRows = shape.firstCapacity;
            const uint32_t width = p.heads * 128;
            const uint32_t id = AscendC::GetBlockIdx(), groups = AscendC::GetBlockNum();
            GM_ADDR planes = p.decayRing + shape.decayRows * 256 + uint64_t(shape.storageRows) * p.heads * 256;
            if (p.rows > 256 && p.rows <= T01FrameCapacity(p.heads)) {
                planes = p.decayRing + planeRows * 256;
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t h = id; h < p.heads; h += groups) {
                MatmulToGm(p.decayRing, p.decayBWeight, planes + 3ull * planeRows * width * 2,
                           0, h * 128, 0, h * 128, width, p.rows, 128);
            }
        }
    }

    CATLASS_DEVICE void operator()(const Params &p)
    {
        if constexpr (!SpansTile) {
            RunDoubleBuffered(p);
            return;
        } else if constexpr (MxQkv) {
            // Under locked whitelist (1 <= T <= 384, N in {6,12,96}, H == 7168, hasT01Workspace == true),
            // MxQkv && SpansTile is entered exclusively for single-pass RunValueShards; dead RunTilePipeline
            // and multi-frame TryRunSequenceFrames are pruned at compile time.
            RunValueShards(p);
            return;
        } else {
            if (p.heads >= 2 && TryRunSequenceFrames(p, AscendC::GetBlockIdx(), AscendC::GetBlockNum())) {
                return;
            }
            RunTilePipeline(p);
        }
    }

private:

    CATLASS_DEVICE uint32_t TileCapacity(uint32_t heads)
    {
        return ((32768 + uint64_t(heads) * 98304) / (256 + uint64_t(heads) * 256)) / 16 * 16;
    }
    template <class T>
    CATLASS_DEVICE AscendC::GlobalTensor<T> mem(GM_ADDR ptr, uint64_t offset = 0)
    {
        AscendC::GlobalTensor<T> g;
        g.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ptr) + offset);
        return g;
    }
    template <uint16_t ValueRows, uint32_t SkippedPlanes, bool CompactHist = false>
    CATLASS_DEVICE void ConsumeSingleShardRange(const Params &p, uint32_t first, uint32_t planeRows, GM_ADDR planes,
                                                GM_ADDR historySnapshot, GM_ADDR yOut, uint32_t actIdx, uint32_t b,
                                                uint32_t head, uint16_t valueBegin, uint32_t clipBegin,
                                                uint32_t clipEnd, uint32_t &previousHead, uint32_t yRowBase = 0u)
    {
        Recurrence rec;
        const uint32_t width = p.heads * kHeadDim;
        const uint32_t betaStride = (p.heads + 15) / 16 * 16;
        const uint32_t start = rec.prefix(p.recurrence, b);
        const uint32_t endSeq = rec.prefix(p.recurrence, b + 1);
        const uint32_t beginRow = start > clipBegin ? start : clipBegin;
        const uint32_t endRow = endSeq < clipEnd ? endSeq : clipEnd;
        if (beginRow >= endRow) {
            return;
        }
        if (beginRow > start && mem<int32_t>(p.recurrence.indices).GetValue(b) >= 0) {
            previousHead = head;
        }
        AscendC::GlobalTensor<Bf> planeSrc[6];
        for (uint32_t i = SkippedPlanes; i < 6; ++i) {
            planeSrc[i].SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(planes) +
                                        uint64_t(i - SkippedPlanes) * planeRows * width);
        }
        auto *pipe = GetTPipePtr();
        RecurrenceSync sync;
        sync.m2v = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
        sync.m2m3 = pipe->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
        sync.vm3 = pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
        sync.m3v = pipe->AllocEventID<AscendC::HardEvent::MTE3_V>();
        sync.vm2 = pipe->AllocEventID<AscendC::HardEvent::V_MTE2>();
        sync.histM3M2 = pipe->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
        sync.slotM3M2[0] = pipe->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
        sync.slotM3M2[1] = pipe->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();

        GM_ADDR histSnap = CompactHist ? (historySnapshot + uint64_t(actIdx) * 9 * 128 * sizeof(Bf))
                                       : (historySnapshot + uint64_t(actIdx) * 9 * width * sizeof(Bf));
        uint32_t ph = 0;
        uint32_t m0 = endRow - beginRow < kSliceRows ? endRow - beginRow : kSliceRows;
        StageSlice(p, planeSrc, first, head, beginRow, m0, ph, width, betaStride);
        for (uint32_t row = beginRow; row < endRow; row += kSliceRows) {
            const uint32_t m = endRow - row < kSliceRows ? endRow - row : kSliceRows;
            RecurrencePreload prep = rec.preload<AllowColumnMajor, MxQkv, ValueRows, true, CompactHist>(
                resource_, p.recurrence, nullptr, p.heads, head, row, m,
                (row == start && row + m == endSeq) ? b : UINT32_MAX, valueBegin, histSnap,
                previousHead == head, ph, sync);
            if (row + kSliceRows < endRow) {
                const uint32_t nr = row + kSliceRows;
                const uint32_t nm = endRow - nr < kSliceRows ? endRow - nr : kSliceRows;
                const uint32_t nextPh = ph ^ 1u;
                if (sync.pendSlotM3M2[nextPh]) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(sync.slotM3M2[nextPh]);
                    sync.pendSlotM3M2[nextPh] = false;
                }
                StageSlice(p, planeSrc, first, head, nr, nm, nextPh, width, betaStride);
            }
            rec.executePreloaded<AllowColumnMajor, MxQkv, ValueRows, true, CompactHist>(
                resource_, p.recurrence, yOut, nullptr, p.heads, head, row, (row - first) - yRowBase, m,
                LocalTile(ph, Plane::Q), valueBegin, histSnap, ph, prep, sync);
            if (!prep.inactive) {
                previousHead = head;
            }
            ph ^= 1u;
        }
        if (sync.pendVM2) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(sync.vm2);
        }
        if (sync.pendM3V) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(sync.m3v);
        }
        if (sync.pendHistM3M2) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(sync.histM3M2);
        }
        for (uint32_t s = 0; s < 2; ++s) {
            if (sync.pendSlotM3M2[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(sync.slotM3M2[s]);
            }
            pipe->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(sync.slotM3M2[s]);
        }
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(sync.histM3M2);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(sync.vm2);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(sync.m3v);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(sync.vm3);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(sync.m2m3);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(sync.m2v);
    }

    template <bool LowUb = true>
    CATLASS_DEVICE void RunFinishBatchRangeLowUb(const Params &p, GM_ADDR planes, GM_ADDR yBase, GM_ADDR gated,
                                                 uint64_t gatePlaneOff, uint32_t itemOffset,
                                                 uint32_t itemCount, uint32_t id, uint32_t aivWorkers)
    {
        // LowUb=true uses ONLY low UB [0 .. 33,280) (< 50,176), 100% preserving live Recurrence UB state across halves;
        // LowUb=false (single-pass after Recurrence completes) uses full 64-item double-buffer [kMxUbOffset .. +66,048).
        constexpr uint32_t kBatchItems = LowUb ? 32u : 64u;
        constexpr uint32_t kHalfBatch = kBatchItems / 2u;
        constexpr uint32_t kBaseOff = LowUb ? 0u : (MxQkv ? kMxUbOffset : 0u);
        static_assert(512u + 32u * 1024u <= 41984u + (MxQkv ? kMxUbOffset : 0u),
                      "RunFinishBatchRangeLowUb<true> must stay strictly below Recurrence UB state base");
        static_assert((MxQkv ? kMxUbOffset : 0u) + 512u + 64u * 1024u <= Arch::UB_SIZE,
                      "RunFinishBatchRangeLowUb<false> UB footprint exceeds Arch::UB_SIZE");
        const uint32_t itemBegin = itemOffset + uint32_t(uint64_t(itemCount) * id / aivWorkers);
        const uint32_t itemEnd = itemOffset + uint32_t(uint64_t(itemCount) * (id + 1) / aivWorkers);
        if (itemBegin >= itemEnd) {
            return;
        }
        const auto &a = p.recurrence;
        auto gamma = resource_.ubBuf.template GetBufferByByte<float>(kBaseOff);
        auto yBuf = resource_.ubBuf.template GetBufferByByte<float>(kBaseOff + 512);
        auto gateBuf = resource_.ubBuf.template GetBufferByByte<Bf>(kBaseOff + 512 + kBatchItems * 512);
        auto outBuf = resource_.ubBuf.template GetBufferByByte<Bf>(kBaseOff + 512 + kBatchItems * 768);
        auto *pipe = GetTPipePtr();
        AscendC::TEventID evM2V[2] = {
            pipe->AllocEventID<AscendC::HardEvent::MTE2_V>(),
            pipe->AllocEventID<AscendC::HardEvent::MTE2_V>(),
        };
        AscendC::TEventID evVM2[2] = {
            pipe->AllocEventID<AscendC::HardEvent::V_MTE2>(),
            pipe->AllocEventID<AscendC::HardEvent::V_MTE2>(),
        };
        AscendC::TEventID evM3V[2] = {
            pipe->AllocEventID<AscendC::HardEvent::MTE3_V>(),
            pipe->AllocEventID<AscendC::HardEvent::MTE3_V>(),
        };
        AscendC::TEventID evVM3 = pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
        AscendC::TEventID evM3M2 = pipe->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
        AscendC::DataCopy(gamma, mem<float>(a.gamma), 128);
        const uint32_t firstCnt = (itemEnd - itemBegin) < kHalfBatch ? (itemEnd - itemBegin) : kHalfBatch;
        AscendC::DataCopy(yBuf, mem<float>(yBase, uint64_t(itemBegin) * 128), firstCnt * 128);
        AscendC::DataCopy(gateBuf, mem<Bf>(planes, gatePlaneOff + uint64_t(itemBegin) * 128), firstCnt * 128);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evM2V[0]);
        uint32_t step = 0;
        for (uint32_t i0 = itemBegin; i0 < itemEnd; i0 += kHalfBatch, ++step) {
            const uint32_t s = step & 1u, ns = s ^ 1u;
            const uint32_t cnt = itemEnd - i0 < kHalfBatch ? (itemEnd - i0) : kHalfBatch;
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evM2V[s]);
            if (i0 + kHalfBatch < itemEnd) {
                const uint32_t ni = i0 + kHalfBatch;
                const uint32_t ncnt = itemEnd - ni < kHalfBatch ? (itemEnd - ni) : kHalfBatch;
                if (step >= 1u) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVM2[ns]);
                }
                AscendC::DataCopy(yBuf[ns * kHalfBatch * 128], mem<float>(yBase, uint64_t(ni) * 128), ncnt * 128);
                AscendC::DataCopy(gateBuf[ns * kHalfBatch * 128], mem<Bf>(planes, gatePlaneOff + uint64_t(ni) * 128),
                                  ncnt * 128);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evM2V[ns]);
            }
            if (step >= 2u) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evM3V[s]);
            }
            vec::finishBatch((__ubuf__ float *)yBuf[s * kHalfBatch * 128].GetPhyAddr(),
                             (__ubuf__ Bf *)gateBuf[s * kHalfBatch * 128].GetPhyAddr(),
                             (__ubuf__ float *)gamma.GetPhyAddr(), a.eps,
                             (__ubuf__ Bf *)outBuf[s * kHalfBatch * 128].GetPhyAddr(),
                             static_cast<uint16_t>(cnt));
            if (i0 + 2u * kHalfBatch < itemEnd) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVM2[s]);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVM3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVM3);
            AscendC::DataCopy(mem<Bf>(gated, uint64_t(i0) * 128), outBuf[s * kHalfBatch * 128], cnt * 128);
            if (i0 + 2u * kHalfBatch < itemEnd) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evM3V[s]);
            }
        }
        // Strictly order final PIPE_MTE3 store from outBuf before Half 1 StageSlice PIPE_MTE2 load into LocalTile(0)!
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evM3M2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evM3M2);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(evM3M2);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evVM3);
        for (uint32_t s = 0; s < 2u; ++s) {
            pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(evM3V[s]);
            pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(evVM2[s]);
            pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evM2V[s]);
        }
    }

    CATLASS_DEVICE void RunValueShards(const Params &p)
    {
        const uint32_t id = AscendC::GetBlockIdx(), groups = AscendC::GetBlockNum(), width = p.heads * 128;
        const uint32_t aivWorkers = 2 * groups;
        const auto &a = p.recurrence;
        Recurrence rec;
        const bool prestaged = MxQkv && p.prestageValueShards;
        const bool singlePassShard = prestaged || (MxQkv && p.hasT01Workspace && p.rows <= 384);
        const uint32_t tileSpan = singlePassShard ? 384u : 64u;
        const uint32_t decayPad = singlePassShard ? ((p.rows + 15) / 16 * 16) : 128u;
        GM_ADDR gated = prestaged ? p.decayRing : (p.decayRing + uint64_t(decayPad < 128u ? 128u : decayPad) * 256);
        GM_ADDR carry = singlePassShard ? nullptr : (gated + uint64_t(p.heads) * 32768);
        for (uint32_t first = 0; first < p.rows; first += tileSpan) {
            const uint32_t rows = p.rows - first < tileSpan ? p.rows - first : tileSpan, padded = (rows + 15) / 16 * 16;
            Params frame = p;
            frame.hiddenStates += uint64_t(first) * p.hidden * 2;
            frame.recurrence.output += uint64_t(first) * p.hidden * 2;
            frame.rows = rows;
            frame.recurrence.staged = 3;
            frame.firstWaveReady = false;

            uint32_t activeSeqs[384];
            uint32_t activeCount = 0;
            if (!p.hasEmptySeq) {
                const uint32_t b0 = rec.owner(a, first);
                const uint32_t b1 = rec.owner(a, first + rows - 1);
                activeCount = b1 - b0 + 1u;
                for (uint32_t kIdx = 0; kIdx < activeCount && kIdx < 384u; ++kIdx) {
                    activeSeqs[kIdx] = b0 + kIdx;
                }
            } else {
                uint32_t dummyL = 0;
                bool dummyC = false;
                activeCount = rec.collectActive(a, first, rows, activeSeqs, dummyL, dummyC);
            }
            const uint32_t safeActive = activeCount ? activeCount : 1u;

            GM_ADDR history = prestaged ? PrestageHistoryAddr(frame) : gated;
            const uint64_t planeWords = uint64_t(padded) * (4 * width + (p.heads + 15) / 16 * 16);
            const uint64_t histRows = uint64_t(safeActive) * 9;
            const uint64_t reserveRows = padded > histRows ? padded : histRows;
            GM_ADDR fallbackPlanes = singlePassShard ? (gated + reserveRows * width * sizeof(Bf))
                                                     : (carry - planeWords * sizeof(Bf));
            GM_ADDR planes = prestaged ? p.decayRing
                                       : (planeWords <= uint64_t(rows) * p.hidden ? frame.recurrence.output : fallbackPlanes);
            GM_ADDR yOut = prestaged ? frame.recurrence.output : planes;
            const uint64_t gatePlaneOff = (prestaged ? 2ull : 3ull) * uint64_t(padded) * width;

            if (!prestaged) {
                if ASCEND_IS_AIC {
                    ProjectHeadWave<1>(frame, planes, padded, 0, 1, id, groups, false, true);
                }
                if ASCEND_IS_AIV {
                    CopyConvHistorySnapshot(frame, first, rows, history, id, aivWorkers);
                }
                AscendC::SyncAll<false>();
            }

            bool ranCustomPrestaged = false;
            if constexpr (MxQkv) {
                if (prestaged && activeCount > 0 && activeCount <= 24u) {
                    ranCustomPrestaged = true;
                    // Sequence-length-weighted non-uniform ValueRows sharding: s_k in {1, 2, 4, 8}
                    uint8_t seqShards[24];
                    uint32_t seqStarts[24];
                    uint32_t seqLens[24];
                    uint32_t seqMids[24];
                    uint32_t totalShards = activeCount;
                    uint32_t minSeqLen = UINT32_MAX, maxSeqLen = 0u;
                    for (uint32_t kIdx = 0; kIdx < activeCount; ++kIdx) {
                        const uint32_t b = activeSeqs[kIdx];
                        const uint32_t sRow = rec.prefix(a, b);
                        const uint32_t eRow = rec.prefix(a, b + 1);
                        const uint32_t len = eRow - sRow;
                        seqStarts[kIdx] = sRow;
                        seqLens[kIdx] = len;
                        const uint32_t halfAligned = (((len + 1u) / 2u + 15u) / 16u) * 16u;
                        seqMids[kIdx] = (halfAligned < len) ? (sRow + halfAligned) : eRow;
                        if (len < minSeqLen) {
                            minSeqLen = len;
                        }
                        if (len > maxSeqLen) {
                            maxSeqLen = len;
                        }
                        seqShards[kIdx] = 1u;
                    }
                    while (uint64_t(p.heads) * totalShards < aivWorkers) {
                        uint32_t bestK = UINT32_MAX;
                        uint32_t bestScore = 0;
                        for (uint32_t kIdx = 0; kIdx < activeCount; ++kIdx) {
                            const uint32_t s = seqShards[kIdx];
                            const uint32_t L = seqLens[kIdx];
                            const uint32_t score = 3u * L + (16u * L + 64u) / s;
                            if (score > bestScore || (score == bestScore && bestK != UINT32_MAX && s < seqShards[bestK])) {
                                bestScore = score;
                                bestK = kIdx;
                            }
                        }
                        if (bestK == UINT32_MAX) {
                            break;
                        }
                        const uint32_t curS = seqShards[bestK];
                        if (curS >= 8u || uint64_t(p.heads) * (totalShards + curS) > aivWorkers) {
                            break;
                        }
                        totalShards += curS;
                        seqShards[bestK] = static_cast<uint8_t>(curS * 2u);
                    }
                    uint32_t taskPrefix[25];
                    taskPrefix[0] = 0;
                    uint32_t minS = UINT32_MAX, maxS = 0u;
                    for (uint32_t kIdx = 0; kIdx < activeCount; ++kIdx) {
                        const uint32_t sk = seqShards[kIdx];
                        if (sk < minS) {
                            minS = sk;
                        }
                        if (sk > maxS) {
                            maxS = sk;
                        }
                        taskPrefix[kIdx + 1] = taskPrefix[kIdx] + p.heads * sk;
                    }
                    // Keep uniform ConsumeStagedProjections<64, 2> (unrolled FixedCount=4) when non-uniform [1,2,1]
                    // cannot split the >=64-row bottleneck beyond <64> and would demote 32-row sequences to <128, FixedCount=0>.
                    if (maxS <= 2u && minS == 1u && maxSeqLen >= 64u) {
                        ranCustomPrestaged = false;
                    }
                    const uint32_t totalTasks = taskPrefix[activeCount];
                    // Per-sequence parallel half-row streaming Out for N >= 12 (where 22 MB Out GEMM = ~20 us > dual-finish tax):
                    // ALL active sequences run [s_k, mid_k) in parallel in Half 0 and [mid_k, e_k) in parallel in Half 1!
                    const bool streamHalfOut = ranCustomPrestaged &&
                                               (first == 0u && rows == p.rows && p.hidden == 7168 &&
                                                (groups == 32u || groups == 28u) &&
                                                p.heads >= 6u && rows >= 128u && activeCount <= 4u &&
                                                minSeqLen >= 32u && maxSeqLen >= 96u && totalTasks <= aivWorkers);
                    const uint32_t numHalves = streamHalfOut ? 2u : 1u;

                    if (ranCustomPrestaged) {
                    if ASCEND_IS_AIV {
                        uint32_t myAct = 0, myHead = 0, myShard = 0, myS = 0;
                        if (id < totalTasks) {
                            while (myAct + 1 < activeCount && taskPrefix[myAct + 1] <= id) {
                                ++myAct;
                            }
                            const uint32_t local = id - taskPrefix[myAct];
                            myS = seqShards[myAct];
                            myHead = local / myS;
                            myShard = local % myS;
                        }
                        uint32_t prevHead = UINT32_MAX;
                        for (uint32_t hf = 0; hf < numHalves; ++hf) {
                            if (id < totalTasks) {
                                const uint32_t b = activeSeqs[myAct];
                                const uint32_t sK = seqStarts[myAct];
                                const uint32_t mK = seqMids[myAct];
                                const uint32_t eK = sK + seqLens[myAct];
                                const uint32_t c0 = streamHalfOut ? (hf == 0u ? sK : mK) : 0u;
                                const uint32_t c1 = streamHalfOut ? (hf == 0u ? mK : eK) : rows;
                                const uint32_t yBaseRow = streamHalfOut ? c0 : 0u;
                                GM_ADDR yHalf = yOut + uint64_t(yBaseRow) * p.hidden * sizeof(Bf);
                                if (myS == 8u) {
                                    ConsumeSingleShardRange<16, 2>(frame, first, padded, planes, history, yHalf,
                                        myAct, b, myHead, static_cast<uint16_t>(myShard * 16u), c0, c1, prevHead, yBaseRow);
                                } else if (myS == 4u) {
                                    ConsumeSingleShardRange<32, 2>(frame, first, padded, planes, history, yHalf,
                                        myAct, b, myHead, static_cast<uint16_t>(myShard * 32u), c0, c1, prevHead, yBaseRow);
                                } else if (myS == 2u) {
                                    ConsumeSingleShardRange<64, 2>(frame, first, padded, planes, history, yHalf,
                                        myAct, b, myHead, static_cast<uint16_t>(myShard * 64u), c0, c1, prevHead, yBaseRow);
                                } else {
                                    ConsumeSingleShardRange<128, 2>(frame, first, padded, planes, history, yHalf,
                                        myAct, b, myHead, 0, c0, c1, prevHead, yBaseRow);
                                }
                            }
                            if (streamHalfOut) {
                                // All-64-AIV hardware PIPE_MTE3 -> PIPE_MTE2 barrier before finishBatch reads per-seq yHalf
                                AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(2u + hf);
                                AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(2u + hf);
                                for (uint32_t kIdx = 0; kIdx < activeCount; ++kIdx) {
                                    const uint32_t sK = seqStarts[kIdx];
                                    const uint32_t mK = seqMids[kIdx];
                                    const uint32_t eK = sK + seqLens[kIdx];
                                    const uint32_t r0 = (hf == 0u) ? sK : mK;
                                    const uint32_t r1 = (hf == 0u) ? mK : eK;
                                    if (r1 > r0) {
                                        RunFinishBatchRangeLowUb(frame, planes,
                                                                 yOut + uint64_t(r0) * p.hidden * sizeof(Bf),
                                                                 gated + uint64_t(r0) * width * sizeof(Bf),
                                                                 gatePlaneOff + uint64_t(r0) * width,
                                                                 0u, (r1 - r0) * p.heads, id, aivWorkers);
                                    }
                                }
                                // All-64-AIV hardware PIPE_MTE3 barrier before waking paired AIC for Out GEMM
                                AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(hf);
                                AscendC::CrossCoreWaitFlag<0, PIPE_MTE3>(hf);
                                if (!(id & 1u)) {
                                    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(HeadGroupReady::kGatedReady);
                                }
                            }
                        }
                    }
                    if (streamHalfOut) {
                        if ASCEND_IS_AIC {
                            for (uint32_t hf = 0; hf < 2u; ++hf) {
                                AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(HeadGroupReady::kGatedReady);
                                for (uint32_t kIdx = 0; kIdx < activeCount; ++kIdx) {
                                    const uint32_t sK = seqStarts[kIdx];
                                    const uint32_t mK = seqMids[kIdx];
                                    const uint32_t eK = sK + seqLens[kIdx];
                                    const uint32_t r0 = (hf == 0u) ? sK : mK;
                                    const uint32_t r1 = (hf == 0u) ? mK : eK;
                                    if (r1 > r0) {
                                        if (groups == 32u) {
                                            MatmulPlainToGm<224, 256, 64, 192>(
                                                gated, a.outWeight, frame.recurrence.output, r0, id * 224, r0, id * 224,
                                                7168, r1 - r0, width, 224, false);
                                        } else {
                                            for (uint32_t panel = id; panel < OutputPanels(p.hidden, 128); panel += groups) {
                                                MatmulPlainToGm<128, 256, 64, 192>(
                                                    gated, a.outWeight, frame.recurrence.output, r0, panel * 128, r0,
                                                    panel * 128, p.hidden, r1 - r0, width,
                                                    PanelWidth(p.hidden, panel * 128, 128), false);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        if ASCEND_IS_AIV {
                            AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(10u);
                            AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(10u);
                            RunFinishBatchRangeLowUb<false>(frame, planes, yOut, gated, gatePlaneOff, 0,
                                                            rows * p.heads, id, aivWorkers);
                            AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(10u);
                            AscendC::CrossCoreWaitFlag<0, PIPE_MTE3>(10u);
                            if (!(id & 1u)) {
                                AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(11u);
                            }
                        }
                        if ASCEND_IS_AIC {
                            AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(11u);
                            if (rows > 304 && rows <= 384) {
                                if (groups == 32u) {
                                    for (uint32_t panel = id; panel < 64u; panel += 32u) {
                                        MatmulPlainToGm<112, 256, 32, 384>(gated, a.outWeight, frame.recurrence.output, 0,
                                                                           panel * 112, 0, panel * 112, 7168, rows, width,
                                                                           112, false);
                                    }
                                } else {
                                    for (uint32_t panel = id; panel < OutputPanels(p.hidden, 128); panel += groups) {
                                        MatmulPlainToGm<128, 256, 32, 384>(gated, a.outWeight, frame.recurrence.output, 0,
                                                                           panel * 128, 0, panel * 128, p.hidden, rows,
                                                                           width, PanelWidth(p.hidden, panel * 128, 128),
                                                                           false);
                                    }
                                }
                            } else if (rows > 256 && rows <= 304) {
                                for (uint32_t panel = id; panel < OutputPanels(p.hidden, 128); panel += groups) {
                                    MatmulPlainToGm<128, 256, 32, 304>(gated, a.outWeight, frame.recurrence.output, 0,
                                                                       panel * 128, 0, panel * 128, p.hidden, rows,
                                                                       width, PanelWidth(p.hidden, panel * 128, 128),
                                                                       false);
                                }
                            } else if (groups == 32u) {
                                MatmulPlainToGm<224, 256, 64, 256>(gated, a.outWeight, frame.recurrence.output, 0,
                                                                   id * 224, 0, id * 224, 7168, rows, width, 224, false);
                            } else {
                                for (uint32_t panel = id; panel < OutputPanels(p.hidden, 128); panel += groups) {
                                    MatmulPlainToGm<128, 256, 64, 256>(gated, a.outWeight, frame.recurrence.output, 0,
                                                                       panel * 128, 0, panel * 128, p.hidden, rows,
                                                                       width, PanelWidth(p.hidden, panel * 128, 128),
                                                                       false);
                                }
                            }
                        }
                        if (first + tileSpan < p.rows) {
                            AscendC::SyncAll<false>();
                        }
                    }
                    }
                }
            }

            if (!ranCustomPrestaged) {
                if ASCEND_IS_AIV {
                    const uint32_t baseTasks = safeActive * p.heads;
                    if (prestaged) {
                        if (baseTasks * 8 <= aivWorkers) {
                            ConsumeStagedProjections<16, 2>(frame, first, rows, id, aivWorkers, 0, p.heads, true,
                                                            planes, carry, history, yOut);
                        } else if (baseTasks * 4 <= aivWorkers) {
                            ConsumeStagedProjections<32, 2>(frame, first, rows, id, aivWorkers, 0, p.heads, true,
                                                            planes, carry, history, yOut);
                        } else {
                            ConsumeStagedProjections<64, 2>(frame, first, rows, id, aivWorkers, 0, p.heads, true,
                                                            planes, carry, history, yOut);
                        }
                    } else {
                        if (baseTasks * 8 <= aivWorkers) {
                            ConsumeStagedProjections<16>(frame, first, rows, id, aivWorkers, 0, p.heads, true, planes,
                                                         carry, history);
                        } else if (baseTasks * 4 <= aivWorkers) {
                            ConsumeStagedProjections<32>(frame, first, rows, id, aivWorkers, 0, p.heads, true, planes,
                                                         carry, history);
                        } else {
                            ConsumeStagedProjections<64>(frame, first, rows, id, aivWorkers, 0, p.heads, true, planes,
                                                         carry, history);
                        }
                    }
                }
                if ASCEND_IS_AIV {
                    AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(10u);
                    AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(10u);
                    RunFinishBatchRangeLowUb<false>(frame, planes, yOut, gated, gatePlaneOff, 0,
                                                    rows * p.heads, id, aivWorkers);
                    AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(10u);
                    AscendC::CrossCoreWaitFlag<0, PIPE_MTE3>(10u);
                    if (!(id & 1u)) {
                        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(11u);
                    }
                }
                if ASCEND_IS_AIC {
                    AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(11u);
                    const bool even32 = MxQkv && p.hidden == 7168 && groups == 32;
                    if (rows > 304 && rows <= 384) {
                        if (even32) {
                            for (uint32_t panel = id; panel < 64u; panel += 32u) {
                                MatmulPlainToGm<112, 256, 32, 384>(gated, a.outWeight, frame.recurrence.output, 0,
                                                                   panel * 112, 0, panel * 112, 7168, rows, width, 112,
                                                                   false);
                            }
                        } else {
                            for (uint32_t panel = id; panel < OutputPanels(p.hidden, 128); panel += groups) {
                                MatmulPlainToGm<128, 256, 32, 384>(gated, a.outWeight, frame.recurrence.output, 0,
                                                                   panel * 128, 0, panel * 128, p.hidden, rows, width,
                                                                   PanelWidth(p.hidden, panel * 128, 128), false);
                            }
                        }
                    } else if (rows > 256 && rows <= 304) {
                        for (uint32_t panel = id; panel < OutputPanels(p.hidden, 128); panel += groups) {
                            MatmulPlainToGm<128, 256, 32, 304>(gated, a.outWeight, frame.recurrence.output, 0,
                                                               panel * 128, 0, panel * 128, p.hidden, rows, width,
                                                               PanelWidth(p.hidden, panel * 128, 128), false);
                        }
                    } else if (even32) {
                        MatmulPlainToGm<224, 256, 64, 256>(gated, a.outWeight, frame.recurrence.output, 0, id * 224, 0,
                                                           id * 224, 7168, rows, width, 224, false);
                    } else {
                        for (uint32_t panel = id; panel < OutputPanels(p.hidden, 256); panel += groups) {
                            MatmulPlainToGm<256, 256, 64, 256>(gated, a.outWeight, frame.recurrence.output, 0,
                                                               panel * 256, 0, panel * 256, p.hidden, rows, width,
                                                               PanelWidth(p.hidden, panel * 256, 256), false);
                        }
                    }
                }
                if (first + tileSpan < p.rows) {
                    AscendC::SyncAll<false>();
                }
            }
        }
    }
    CATLASS_DEVICE bool ReusesCarry(Recurrence &rec, const RecurrenceArgs &a, uint32_t first, uint32_t rows,
                                   uint32_t firstSeq, uint32_t lastSeq)
    {
        return firstSeq != lastSeq && rec.prefix(a, firstSeq) < first && rec.prefix(a, lastSeq + 1) > first + rows;
    }
    CATLASS_DEVICE void RunTilePipeline(const Params &p)
    {
        uint32_t group = AscendC::GetBlockIdx();
        if ASCEND_IS_AIV {
            if (AscendC::GetSubBlockIdx() != 0) {
                return;
            }
            group /= AscendC::GetTaskRation();
            PublishFreeSlots();
        }
        uint32_t groups = AscendC::GetBlockNum();
        Recurrence rec;
        const auto &a = p.recurrence;
        const uint32_t capacity = TileCapacity(p.heads);
        bool wholeSequences = a.batch >= 2 && p.rows >= 2 * kGlobalRows;
        if (a.sequence) {
            wholeSequences = wholeSequences && a.sequence <= capacity / 2;
        } else if (a.plan) {
            wholeSequences =
                wholeSequences && uint32_t(reinterpret_cast<__gm__ const int32_t *>(a.plan)[1]) <= capacity / 2;
        } else {
            for (uint32_t b = 0; wholeSequences && b < a.batch; ++b) {
                wholeSequences = rec.prefix(a, b + 1) - rec.prefix(a, b) <= capacity / 2;
            }
        }
        uint32_t phase = 0, firstSequence = 0;
        GM_ADDR gated = p.decayRing + (wholeSequences ? capacity * 256 : 32768);
        GM_ADDR carry = wholeSequences ? nullptr : gated + uint64_t(p.heads) * 32768;
        for (uint32_t first = 0; first < p.rows;) {
            uint32_t rows = p.rows - first < kGlobalRows ? p.rows - first : kGlobalRows;
            uint32_t endSequence = firstSequence;
            if (wholeSequences) {
                endSequence = p.rows - first <= capacity ? a.batch : rec.owner(a, first + capacity);
                rows = rec.prefix(a, endSequence) - first;
            }
            ProjectSharedDecay(p, first, rows, group, groups, phase);
            SyncCores();
            const uint32_t cuts = wholeSequences ? endSequence - firstSequence : 4;
            uint32_t stride = p.heads;
            if constexpr (MxQkv) {
                if (!wholeSequences && first && first + rows < p.rows &&
                    ReusesCarry(rec, a, first, rows, rec.owner(a, first), rec.owner(a, first + rows - 1))) {
                    // Consecutive cuts must consume and replace a head's single carry in order.
                    stride = (p.heads + groups - 1) / groups * groups;
                }
            }
            for (uint64_t work = group; work < uint64_t(cuts) * stride; work += groups) {
                uint32_t part = work / stride, head = work % stride;
                if (head >= p.heads) {
                    continue;
                }
                uint32_t offset = wholeSequences ? rec.prefix(a, firstSequence + part) - first :
                                                   (part ? FindSequenceCut(p, first, rows, part * 16) : 0);
                uint32_t end = wholeSequences ?
                                   rec.prefix(a, firstSequence + part + 1) - first :
                                   (part + 1 < cuts ? FindSequenceCut(p, first, rows, (part + 1) * 16) : rows);
                for (uint32_t r = offset; r < end; r += kSliceRows) {
                    uint32_t valid = end - r < kSliceRows ? end - r : kSliceRows;
                    if ASCEND_IS_AIC {
                        WaitFree(phase);
                        if constexpr (!MxQkv) {
                            for (uint32_t i = 0; i < 3; ++i) {
                                Matmul(p.hiddenStates, p.qkvWeight, first + r, (head + i * p.heads) * kHeadDim,
                                       valid, kHeadDim, p.hidden, LocalTile(phase, static_cast<Plane>(i)));
                            }
                        }
                    }
                    uint32_t col = head * kHeadDim;
                    if ASCEND_IS_AIC {
                        Matmul(p.decayRing, p.decayBWeight, r, col, valid, kHeadDim, 128,
                               LocalTile(phase, Plane::Decay));
                        Matmul(p.hiddenStates, p.gateWeight, first + r, col, valid, kHeadDim, p.hidden,
                               LocalTile(phase, Plane::Gate));
                        Matmul(p.hiddenStates, p.betaWeight, first + r, head, valid, 1, p.hidden,
                               LocalTile(phase, Plane::Beta));
                        NotifyReady(phase);
                    }
                    if ASCEND_IS_AIV {
                        WaitReady(phase);
                        if constexpr (MxQkv) {
                            LoadProjected(p, first + r, head, valid, phase);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                        Recurrence{}.consume<AllowColumnMajor, MxQkv>(resource_, p.recurrence, gated, carry, p.heads,
                                                                      head, first + r, r, valid,
                                                                      LocalTile(phase, Plane::Q));
                        NotifyFree(phase);
                    }
                    phase ^= 1;
                }
            }
            SyncCores();
            if (wholeSequences) {
                if ASCEND_IS_AIC {
                    for (uint32_t panel = group; panel < OutputPanels(p.hidden, 256); panel += groups) {
                        MatmulToGm<256, 256, 64, 128>(gated, p.recurrence.outWeight, p.recurrence.output, 0,
                                                      panel * 256, first, panel * 256, p.hidden, rows,
                                                      p.heads * 128, PanelWidth(p.hidden, panel * 256, 256));
                    }
                }
            } else {
                ProjectOutputTiles(p, gated, first, rows, group, groups, phase);
            }
            SyncCores();
            first += rows;
            firstSequence = endSequence;
        }
        if ASCEND_IS_AIC {
            WaitFree(0);
            WaitFree(1);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    CATLASS_DEVICE AscendC::LocalTensor<Bf> LocalTile(uint32_t phase, Plane plane)
    {
        uint32_t offset = (MxQkv ? kMxUbOffset : 0) + phase * kSlotBytes +
                          static_cast<uint32_t>(plane) * kSliceRows * kHeadDim * sizeof(Bf);
        return resource_.ubBuf.template GetBufferByByte<Bf>(offset);
    }
    CATLASS_DEVICE void LoadProjected(const Params &p, uint32_t row, uint32_t head, uint32_t m, uint32_t phase)
    {
        uint32_t width = p.heads * kHeadDim;
        AscendC::GlobalTensor<Bf> src;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(p.projectedQkv));
        for (uint32_t i = 0; i < 3; ++i) {
            auto offset = uint64_t(row) * (3 * width) + i * width + head * kHeadDim;
            AscendC::DataCopyPad(LocalTile(phase, static_cast<Plane>(i)), src[offset],
                AscendC::DataCopyExtParams{static_cast<uint16_t>(m), 256, (3 * width - 128) * 2, 0, 0},
                AscendC::DataCopyPadExtParams<Bf>{});
        }
    }
    template <uint32_t TileM = 16>
    CATLASS_DEVICE void Matmul(GM_ADDR aPtr, GM_ADDR wPtr, uint32_t row, uint32_t col, uint32_t m, uint32_t n,
                               uint32_t k, AscendC::LocalTensor<Bf> buffer)
    {
        AscendC::GlobalTensor<Bf> a, w;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(aPtr) + uint64_t(row) * k);
        w.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(wPtr) + uint64_t(col) * k);
        auto x = tla::MakeTensor(a, tla::MakeLayout<Bf, Row>(m, k), Catlass::Arch::PositionGM{});
        auto weight = tla::MakeTensor(w, tla::MakeLayout<Bf, Col>(k, n), Catlass::Arch::PositionGM{});
        uint32_t stride = (n + 15) / 16 * 16;
        auto ub = tla::MakeTensor(buffer, tla::MakeLayout<Bf, Row>(m, stride), Catlass::Arch::PositionUB{});
        using WideProjection =
            Catlass::Gemm::Block::BlockMmadTla<Policy, tla::Shape<tla::Int<TileM>, tla::Int<128>, tla::Int<512>>,
                                               tla::Shape<tla::Int<TileM>, tla::Int<128>, tla::Int<128>>, Bf, Bf, Bf,
                                               void, Copy, TileMmad>;
        WideProjection op(resource_);
        op(x, weight, ub, Catlass::GemmCoord(m, n, k));
    }
    // Lead with 64 rows when the final 128-row wave would contain at most 64.
    // This releases the first group of sequences to Vector one projection earlier.
    struct Waves {
        uint32_t firstRows, firstCapacity, storageRows, count, span, decayRows;
        CATLASS_DEVICE uint32_t offset(uint32_t i) const
        {
            return i == 0 ? 0 : firstRows + (i - 1) * span;
        }
    };
    CATLASS_DEVICE Waves PlanWaves(uint32_t rows)
    {
        uint32_t span = rows > 128 && rows <= 256 ? 256 : 128;
        uint32_t tail = rows % span;
        uint32_t first = rows <= span ? rows : ((tail && tail <= 64) ? 64 : span);
        uint32_t count = 1 + (rows - first + span - 1) / span;
        uint32_t firstCap = count > 2 ? span : (first + 15) / 16 * 16;
        uint32_t left = rows - first;
        uint32_t secondCap = left >= span ? span : (left + 15) / 16 * 16;
        return {first, firstCap, firstCap + secondCap, count, span, span == 256 ? firstCap : 128};
    }
    CATLASS_DEVICE void StageSlice(const Params &p, AscendC::GlobalTensor<Bf> *planeSrc, uint32_t first,
                                   uint32_t hd, uint32_t rw, uint32_t mm, uint32_t sl,
                                   uint32_t width, uint32_t betaStride)
    {
        if constexpr (MxQkv) {
            LoadProjected(p, rw, hd, mm, sl);
        }
        for (uint32_t i = MxQkv ? 3 : 0; i < 6; ++i) {
            auto tile = LocalTile(sl, static_cast<Plane>(i));
            uint64_t row0 = rw - first;
            if (i == 5) {
                AscendC::DataCopyPad(
                    tile, planeSrc[i][row0 * betaStride + hd],
                    AscendC::DataCopyExtParams{static_cast<uint16_t>(mm), 2, (betaStride - 1) * 2, 0, 0},
                    AscendC::DataCopyPadExtParams<Bf>{});
            } else {
                AscendC::DataCopyPad(
                    tile, planeSrc[i][row0 * width + hd * 128],
                    AscendC::DataCopyExtParams{static_cast<uint16_t>(mm), 256, (width - 128) * 2, 0, 0},
                    AscendC::DataCopyPadExtParams<Bf>{});
            }
        }
    }
    template <uint16_t ValueRows = 128, uint32_t SkippedPlanes = (ValueRows < 128 ? 1 : 0)>
    __aicore__ __attribute__((noinline)) void ConsumeStagedProjectionsEmpty(
        const Params &p, uint32_t first, uint32_t rows, uint32_t planeRows, GM_ADDR gated, GM_ADDR planes,
        uint32_t betaStride, uint32_t worker, uint32_t workers, uint32_t firstHead, uint32_t count,
        GM_ADDR carry, GM_ADDR historySnapshot, GM_ADDR yOut)
    {
        const uint32_t width = p.heads * kHeadDim;
        Recurrence rec;
        uint32_t activeSeqs[384];
        uint32_t dummyL = 0;
        bool dummyC = false;
        const uint32_t requests = rec.collectActive(p.recurrence, first, rows, activeSeqs, dummyL, dummyC);
        if (!requests) {
            return;
        }
        const uint32_t firstSeq = activeSeqs[0];
        const uint32_t lastSeq = activeSeqs[requests - 1];
        if (!count) {
            count = p.heads;
        }
        constexpr uint32_t shards = 128 / ValueRows;
        const uint32_t lanes = count * shards;
        uint32_t stride = lanes;
        if constexpr (ValueRows < 128) {
            if (ReusesCarry(rec, p.recurrence, first, rows, firstSeq, lastSeq)) {
                stride = (lanes + workers - 1) / workers * workers;
            }
        }
        const uint64_t tasks = uint64_t(requests) * stride;
        const bool headMajor = ValueRows == 128 && !carry && requests > 1 && tasks > workers;
        const uint64_t begin = headMajor ? tasks * worker / workers : worker;
        const uint64_t end = headMajor ? tasks * (worker + 1) / workers : tasks;
        uint32_t previousHead = UINT32_MAX;
        const uint64_t tstep = headMajor ? 1 : workers;
        for (uint64_t task = begin; task < end; task += tstep) {
            const uint32_t lane = headMajor ? task / requests : task % stride;
            if (lane >= lanes) {
                continue;
            }
            const uint32_t actIdx = headMajor ? (task % requests) : (task / stride);
            uint32_t head = firstHead + lane / shards, b = activeSeqs[actIdx];
            uint32_t start = rec.prefix(p.recurrence, b), endSeq = rec.prefix(p.recurrence, b + 1);
            const uint32_t beginRow = carry && start < first ? first : start;
            const uint32_t endRow = carry && endSeq > first + rows ? first + rows : endSeq;
            for (uint32_t row = beginRow; row < endRow; row += kSliceRows) {
                uint32_t m = endRow - row < kSliceRows ? endRow - row : kSliceRows;
                if constexpr (MxQkv) {
                    LoadProjected(p, row, head, m, 0);
                }
                for (uint32_t i = MxQkv ? 3 : 0; i < 6; ++i) {
                    AscendC::GlobalTensor<Bf> src;
                    src.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(planes) +
                                        uint64_t(i - SkippedPlanes) * planeRows * width);
                    auto tile = LocalTile(0, static_cast<Plane>(i));
                    uint64_t row0 = row - first;
                    if (i == 5) {
                        AscendC::DataCopyPad(
                            tile, src[row0 * betaStride + head],
                            AscendC::DataCopyExtParams{static_cast<uint16_t>(m), 2, (betaStride - 1) * 2, 0, 0},
                            AscendC::DataCopyPadExtParams<Bf>{});
                    } else {
                        AscendC::DataCopyPad(
                            tile, src[row0 * width + head * 128],
                            AscendC::DataCopyExtParams{static_cast<uint16_t>(m), 256, (width - 128) * 2, 0, 0},
                            AscendC::DataCopyPadExtParams<Bf>{});
                    }
                }
                rec.consume<AllowColumnMajor, MxQkv, ValueRows>(
                    resource_, p.recurrence, ValueRows == 128 ? gated : (yOut ? yOut : planes), carry, p.heads, head, row,
                    row - first, m, LocalTile(0, Plane::Q), (row == start && row + m == endSeq) ? b : UINT32_MAX,
                    (lane % shards) * ValueRows,
                    ValueRows == 128 ? nullptr : historySnapshot + uint64_t(actIdx) * 9 * width * 2,
                    previousHead == head);
                if (mem<int32_t>(p.recurrence.indices).GetValue(b) >= 0) {
                    previousHead = head;
                }
            }
        }
    }

    CATLASS_DEVICE void ConsumeTailHalfHeads(const Params &p, uint32_t first, uint32_t rows, uint32_t planeRows,
                                             GM_ADDR planes, GM_ADDR gated, uint32_t firstHead, uint32_t requests,
                                             uint32_t firstSeq, uint64_t fullTasks,
                                             uint32_t tailTasks, uint32_t worker)
    {
        if constexpr (MxQkv) {
            const auto &a = p.recurrence;
            const uint32_t width = p.heads * 128;
            Recurrence rec;
            GM_ADDR yOut = TailScratchYOutAddr(p, planeRows);
            GM_ADDR histBase = TailScratchHistAddr(p, planeRows);

            // Step B: r <= 32 workers snapshot 9x128 BF16 conv history into compact 2,304-byte slots
            if (worker < tailTasks) {
                const uint64_t task = fullTasks + worker;
                const uint32_t lane = static_cast<uint32_t>(task / requests);
                const uint32_t actIdx = static_cast<uint32_t>(task % requests);
                const uint32_t head = firstHead + lane;
                const uint32_t b = firstSeq + actIdx;
                const uint32_t start = rec.prefix(a, b);
                const int32_t rawSlot = mem<int32_t>(a.indices).GetValue(b);
                if (rawSlot >= 0) {
                    const uint32_t slot = static_cast<uint32_t>(rawSlot);
                    const uint32_t accepted = mem<int32_t>(a.accepted).GetValue(b);
                    const uint32_t hs = first > start ? first - start - 1 : (accepted ? accepted - 1 : 0);
                    const uint64_t base = uint64_t(slot) * a.convStride + uint64_t(hs) * 3 * width + head * 128;
                    auto local = resource_.ubBuf.template GetBufferByByte<Bf>(kMxUbOffset);
                    AscendC::DataCopyPad(local, mem<Bf>(a.conv, base),
                                         AscendC::DataCopyExtParams{9, 256, (width - 128u) * 2u, 0, 0},
                                         AscendC::DataCopyPadExtParams<Bf>{});
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(mem<Bf>(histBase, uint64_t(worker) * 9 * 128), local, 9 * 128);
                }
            }
            AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(4u);
            AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(4u);

            // Step C: 2r <= 64 workers execute <64> half-head recurrence in 1 single half-latency round
            if (worker < 2u * tailTasks) {
                const uint32_t tIdx = worker >> 1;
                const uint16_t valueBegin = static_cast<uint16_t>((worker & 1u) * 64u);
                const uint64_t task = fullTasks + tIdx;
                const uint32_t lane = static_cast<uint32_t>(task / requests);
                const uint32_t actIdx = static_cast<uint32_t>(task % requests);
                const uint32_t head = firstHead + lane;
                const uint32_t b = firstSeq + actIdx;
                uint32_t prevHead = UINT32_MAX;
                ConsumeSingleShardRange<64, 2, true>(p, first, planeRows, planes, histBase, yOut, tIdx, b, head,
                                                     valueBegin, first, first + rows, prevHead, 0u);
            }
            AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(5u);
            AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(5u);

            // Step D: Zero-stack-array half-sequence finishBatch on 2r <= 64 workers -> BF16 gated
            if (worker < 2u * tailTasks) {
                const uint32_t tIdx = worker >> 1;
                const uint32_t half = worker & 1u;
                const uint64_t task = fullTasks + tIdx;
                const uint32_t lane = static_cast<uint32_t>(task / requests);
                const uint32_t actIdx = static_cast<uint32_t>(task % requests);
                const uint32_t head = firstHead + lane;
                const uint32_t b = firstSeq + actIdx;
                const uint32_t s = rec.prefix(a, b);
                const uint32_t e = rec.prefix(a, b + 1);
                const uint32_t rs = s > first ? s : first;
                const uint32_t re = e < (first + rows) ? e : (first + rows);
                const uint32_t len = re > rs ? (re - rs) : 0u;
                const uint32_t mid = (len + 1u) >> 1;
                const uint32_t subBegin = (half == 0u) ? rs : (rs + mid);
                const uint32_t subEnd = (half == 0u) ? (rs + mid) : re;
                if (subBegin < subEnd) {
                    auto gamma = resource_.ubBuf.template GetBufferByByte<float>(0);
                    auto yBuf = resource_.ubBuf.template GetBufferByByte<float>(512);
                    auto gateBuf = resource_.ubBuf.template GetBufferByByte<Bf>(512 + 16 * 512);
                    auto outBuf = resource_.ubBuf.template GetBufferByByte<Bf>(512 + 16 * 768);
                    auto *pipe = GetTPipePtr();
                    AscendC::TEventID evM2V = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
                    AscendC::TEventID evVM3 = pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
                    AscendC::TEventID evM3M2 = pipe->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
                    AscendC::DataCopy(gamma, mem<float>(a.gamma), 128);
                    const uint64_t gatePlaneOff = 2ull * uint64_t(planeRows) * width;
                    for (uint32_t r0 = subBegin; r0 < subEnd; r0 += 16u) {
                        const uint16_t cnt = static_cast<uint16_t>((subEnd - r0) < 16u ? (subEnd - r0) : 16u);
                        const uint64_t elemOff = uint64_t(r0 - first) * width + head * 128u;
                        if (r0 > subBegin) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evM3M2);
                        }
                        AscendC::DataCopyPad(
                            yBuf, mem<float>(yOut, elemOff),
                            AscendC::DataCopyExtParams{cnt, 512, static_cast<uint32_t>((width - 128) * 4), 0, 0},
                            AscendC::DataCopyPadExtParams<float>{});
                        AscendC::DataCopyPad(
                            gateBuf, mem<Bf>(planes, gatePlaneOff + elemOff),
                            AscendC::DataCopyExtParams{cnt, 256, static_cast<uint32_t>((width - 128) * 2), 0, 0},
                            AscendC::DataCopyPadExtParams<Bf>{});
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evM2V);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evM2V);
                        vec::finishBatch((__ubuf__ float *)yBuf.GetPhyAddr(),
                                         (__ubuf__ Bf *)gateBuf.GetPhyAddr(),
                                         (__ubuf__ float *)gamma.GetPhyAddr(), a.eps,
                                         (__ubuf__ Bf *)outBuf.GetPhyAddr(), cnt);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVM3);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVM3);
                        AscendC::DataCopyPad(
                            mem<Bf>(gated, elemOff), outBuf,
                            AscendC::DataCopyExtParams{cnt, 256, 0, static_cast<uint32_t>((width - 128) * 2), 0});
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evM3M2);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evM3M2);
                    pipe->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(evM3M2);
                    pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(evVM3);
                    pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(evM2V);
                }
            }
        }
    }

    template <uint16_t ValueRows = 128, uint32_t SkippedPlanes = (ValueRows < 128 ? 1 : 0)>
    CATLASS_DEVICE void ConsumeStagedProjections(const Params &p, uint32_t first, uint32_t rows, uint32_t worker,
                                                 uint32_t workers, uint32_t firstHead = 0, uint32_t count = 0,
                                                 bool reuseQ = false, GM_ADDR framePlanes = nullptr,
                                                 GM_ADDR carry = nullptr, GM_ADDR historySnapshot = nullptr,
                                                 GM_ADDR yOut = nullptr)
    {
        uint32_t width = p.heads * kHeadDim;
        uint32_t span = p.recurrence.staged == 3 ? 128 : 64;
        uint32_t slot = p.recurrence.staged >= 2 ? (first / span) % 2 : 0;
        uint32_t betaStride = p.recurrence.staged >= 2 ? (p.heads + 15) / 16 * 16 : p.heads;
        GM_ADDR gatedBase = p.decayRing + (p.recurrence.staged >= 2 ? 16384 : 32768);
        uint32_t planeRows = 64, totalGatedRows = 128;
        if (reuseQ) {
            slot = 0;
            planeRows = (rows + 15) / 16 * 16;
            gatedBase = p.decayRing + planeRows * 256;
        } else if (p.recurrence.staged == 3) {
            auto shape = PlanWaves(p.rows);
            slot = first ? (1 + (first - shape.firstRows) / shape.span) % 2 : 0;
            span = shape.firstCapacity;
            totalGatedRows = shape.storageRows;
            planeRows = slot ? shape.storageRows - span : span;
            gatedBase = p.decayRing + shape.decayRows * 256;
        }
        GM_ADDR gated = gatedBase + uint64_t(slot) * span * width * 2;
        GM_ADDR planes = gatedBase + uint64_t(totalGatedRows) * width * 2 +
                         uint64_t(slot) * span * (5 * uint64_t(width) + betaStride) * 2;
        if (!SpansTile && MxQkv && SkippedPlanes == 2 && framePlanes) {
            slot = 0;
            planeRows = (rows + 15) / 16 * 16;
            gated = framePlanes;
            planes = framePlanes;
        } else if (SpansTile && framePlanes) {
            planes = framePlanes;
        } else if (reuseQ) {
            planes = gatedBase;
        }
        if (__builtin_expect(p.hasEmptySeq, 0)) {
            ConsumeStagedProjectionsEmpty<ValueRows, SkippedPlanes>(
                p, first, rows, planeRows, gated, planes, betaStride, worker, workers, firstHead, count, carry,
                historySnapshot, yOut);
            return;
        }
        Recurrence rec;
        const uint32_t firstSeq = rec.owner(p.recurrence, first);
        const uint32_t lastSeq = rec.owner(p.recurrence, first + rows - 1);
        const uint32_t requests = lastSeq - firstSeq + 1;
        if (!count) {
            count = p.heads;
        }
        constexpr uint32_t shards = 128 / ValueRows;
        const uint32_t lanes = count * shards;
        uint32_t stride = lanes;
        if constexpr (ValueRows < 128) {
            // Keep each carry stripe on its reader until a different request may overwrite it in this frame.
            if (ReusesCarry(rec, p.recurrence, first, rows, firstSeq, lastSeq)) {
                stride = (lanes + workers - 1) / workers * workers;
            }
        }
        const uint64_t rawTasks = uint64_t(requests) * stride;
        bool useTailHalfSplit = false;
        uint32_t tailTasks = 0;
        uint64_t tasks = rawTasks;
        if constexpr (MxQkv && ValueRows == 128 && SkippedPlanes == 2) {
            const uint32_t rem = static_cast<uint32_t>(rawTasks % workers);
            const bool isFinalWave = (p.heads <= 6u) || (firstHead > 0u);
            if (isFinalWave && !p.hasEmptySeq && !carry && framePlanes != nullptr && p.hasT01Workspace &&
                p.heads <= 12u && requests > 1u && rawTasks > workers && rem >= 1u && rem <= 16u &&
                rows >= requests * 4u) {
                useTailHalfSplit = true;
                tailTasks = rem;
                tasks = rawTasks - rem;
            }
        }
        const bool headMajor = ValueRows == 128 && !carry && requests > 1 && rawTasks > workers;
        const uint64_t begin = headMajor ? tasks * worker / workers : worker;
        const uint64_t end = headMajor ? tasks * (worker + 1) / workers : tasks;
        uint32_t previousHead = UINT32_MAX;
        const uint64_t tstep = headMajor ? 1 : workers;
        const bool multiSliceSeq = uint64_t(rows) > uint64_t(requests) * kSliceRows;
        const bool pipelined =
            MxQkv && (end > begin) && (ValueRows < 128 || multiSliceSeq || (end - begin + tstep - 1) / tstep >= 4);
        if (!pipelined) {
            for (uint64_t task = begin; task < end; task += tstep) {
                const uint32_t lane = headMajor ? task / requests : task % stride;
                if (lane >= lanes) {
                    continue;
                }
                const uint32_t actIdx = headMajor ? (task % requests) : (task / stride);
                uint32_t head = firstHead + lane / shards, b = firstSeq + actIdx;
                uint32_t start = rec.prefix(p.recurrence, b), endSeq = rec.prefix(p.recurrence, b + 1);
                const uint32_t beginRow = carry && start < first ? first : start;
                const uint32_t endRow = carry && endSeq > first + rows ? first + rows : endSeq;
                for (uint32_t row = beginRow; row < endRow; row += kSliceRows) {
                    uint32_t m = endRow - row < kSliceRows ? endRow - row : kSliceRows;
                    const bool skipNegStage =
                        MxQkv && (row == start && row + m == endSeq) &&
                        (mem<int32_t>(p.recurrence.indices).GetValue(b) < 0);
                    if (!skipNegStage) {
                        if constexpr (MxQkv) {
                            LoadProjected(p, row, head, m, 0);
                        }
                        for (uint32_t i = MxQkv ? 3 : 0; i < 6; ++i) {
                            AscendC::GlobalTensor<Bf> src;
                            src.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(planes) +
                                                uint64_t(i - SkippedPlanes) * planeRows * width);
                            auto tile = LocalTile(0, static_cast<Plane>(i));
                            uint64_t row0 = row - first;
                            if (i == 5) {
                                AscendC::DataCopyPad(
                                    tile, src[row0 * betaStride + head],
                                    AscendC::DataCopyExtParams{static_cast<uint16_t>(m), 2, (betaStride - 1) * 2, 0, 0},
                                    AscendC::DataCopyPadExtParams<Bf>{});
                            } else {
                                AscendC::DataCopyPad(
                                    tile, src[row0 * width + head * 128],
                                    AscendC::DataCopyExtParams{static_cast<uint16_t>(m), 256, (width - 128) * 2, 0, 0},
                                    AscendC::DataCopyPadExtParams<Bf>{});
                            }
                        }
                    }
                    rec.consume<AllowColumnMajor, MxQkv, ValueRows>(
                        resource_, p.recurrence, ValueRows == 128 ? gated : (yOut ? yOut : planes), carry, p.heads, head, row,
                        row - first, m, LocalTile(0, Plane::Q), (row == start && row + m == endSeq) ? b : UINT32_MAX,
                        (lane % shards) * ValueRows,
                        ValueRows == 128 ? nullptr : historySnapshot + uint64_t(actIdx) * 9 * width * 2,
                        previousHead == head);
                    if (mem<int32_t>(p.recurrence.indices).GetValue(b) >= 0) {
                        previousHead = head;
                    }
                }
            }
            if constexpr (MxQkv && ValueRows == 128 && SkippedPlanes == 2) {
                if (useTailHalfSplit) {
                    ConsumeTailHalfHeads(p, first, rows, planeRows, planes, gated, firstHead, requests, firstSeq,
                                         tasks, tailTasks, worker);
                }
            }
            return;
        }
        AscendC::GlobalTensor<Bf> planeSrc[6];
        for (uint32_t i = SkippedPlanes; i < 6; ++i) {
            planeSrc[i].SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(planes) +
                                        uint64_t(i - SkippedPlanes) * planeRows * width);
        }
        auto *pipe = GetTPipePtr();
        RecurrenceSync sync;
        sync.m2v = pipe->AllocEventID<AscendC::HardEvent::MTE2_V>();
        sync.m2m3 = pipe->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
        sync.vm3 = pipe->AllocEventID<AscendC::HardEvent::V_MTE3>();
        sync.m3v = pipe->AllocEventID<AscendC::HardEvent::MTE3_V>();
        sync.vm2 = pipe->AllocEventID<AscendC::HardEvent::V_MTE2>();
        sync.histM3M2 = pipe->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
        sync.slotM3M2[0] = pipe->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
        sync.slotM3M2[1] = pipe->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();

        uint32_t ph = 0;
        bool primed = false;
        for (uint64_t task = begin; task < end; task += tstep) {
            const uint32_t lane = headMajor ? task / requests : task % stride;
            if (lane >= lanes) {
                continue;
            }
            const uint32_t actIdx = headMajor ? (task % requests) : (task / stride);
            uint32_t head = firstHead + lane / shards, b = firstSeq + actIdx;
            uint32_t start = rec.prefix(p.recurrence, b), endSeq = rec.prefix(p.recurrence, b + 1);
            const uint32_t beginRow = carry && start < first ? first : start;
            const uint32_t endRow = carry && endSeq > first + rows ? first + rows : endSeq;
            for (uint32_t row = beginRow; row < endRow; row += kSliceRows) {
                uint32_t m = endRow - row < kSliceRows ? endRow - row : kSliceRows;
                if (!primed) {
                    const bool skipInitStage =
                        (row == start && row + m == endSeq) &&
                        (mem<int32_t>(p.recurrence.indices).GetValue(b) < 0);
                    if (!skipInitStage) {
                        StageSlice(p, planeSrc, first, head, row, m, ph, width, betaStride);
                    }
                    primed = true;
                }
                const uint16_t valueBegin = static_cast<uint16_t>((lane % shards) * ValueRows);
                GM_ADDR histSnap =
                    ValueRows == 128 ? nullptr : historySnapshot + uint64_t(actIdx) * 9 * width * 2;
                RecurrencePreload prep = rec.preload<AllowColumnMajor, MxQkv, ValueRows>(
                    resource_, p.recurrence, carry, p.heads, head, row, m,
                    (row == start && row + m == endSeq) ? b : UINT32_MAX, valueBegin, histSnap,
                    previousHead == head, ph, sync);

                uint32_t nh = 0, nr = 0, nm = 0, nb = 0, ns = 0, ne = 0;
                bool more = false;
                if (row + kSliceRows < endRow) {
                    nh = head;
                    nr = row + kSliceRows;
                    nm = endRow - nr < kSliceRows ? endRow - nr : kSliceRows;
                    nb = b;
                    ns = start;
                    ne = endSeq;
                    more = true;
                } else {
                    for (uint64_t t2 = task + tstep; t2 < end; t2 += tstep) {
                        uint32_t l2 = headMajor ? t2 / requests : t2 % stride;
                        if (l2 >= lanes) {
                            continue;
                        }
                        uint32_t h2 = firstHead + l2 / shards;
                        uint32_t b2 = firstSeq + (headMajor ? (t2 % requests) : (t2 / stride));
                        uint32_t s2 = rec.prefix(p.recurrence, b2), e2 = rec.prefix(p.recurrence, b2 + 1);
                        uint32_t br2 = carry && s2 < first ? first : s2;
                        uint32_t er2 = carry && e2 > first + rows ? first + rows : e2;
                        if (br2 >= er2) {
                            continue;
                        }
                        nh = h2;
                        nr = br2;
                        nm = er2 - br2 < kSliceRows ? er2 - br2 : kSliceRows;
                        nb = b2;
                        ns = s2;
                        ne = e2;
                        more = true;
                        break;
                    }
                }
                if (more && nm) {
                    const uint32_t nextPh = ph ^ 1u;
                    const bool skipNextStage =
                        (nr == ns && nr + nm == ne) &&
                        (mem<int32_t>(p.recurrence.indices).GetValue(nb) < 0);
                    if (!skipNextStage) {
                        if (sync.pendSlotM3M2[nextPh]) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(sync.slotM3M2[nextPh]);
                            sync.pendSlotM3M2[nextPh] = false;
                        } else {
                            AscendC::PipeBarrier<PIPE_MTE2>();
                        }
                        StageSlice(p, planeSrc, first, nh, nr, nm, nextPh, width, betaStride);
                    }
                }
                rec.executePreloaded<AllowColumnMajor, MxQkv, ValueRows>(
                    resource_, p.recurrence, ValueRows == 128 ? gated : (yOut ? yOut : planes), carry, p.heads, head,
                    row, row - first, m, LocalTile(ph, Plane::Q), valueBegin, histSnap, ph, prep, sync);
                if (!prep.inactive) {
                    previousHead = head;
                }
                ph ^= 1u;
            }
        }
        if (sync.pendVM2) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(sync.vm2);
        }
        if (sync.pendM3V) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(sync.m3v);
        }
        if (sync.pendHistM3M2) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(sync.histM3M2);
        }
        for (uint32_t s = 0; s < 2; ++s) {
            if (sync.pendSlotM3M2[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(sync.slotM3M2[s]);
            }
            pipe->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(sync.slotM3M2[s]);
        }
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(sync.histM3M2);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(sync.vm2);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(sync.m3v);
        pipe->ReleaseEventID<AscendC::HardEvent::V_MTE3>(sync.vm3);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(sync.m2m3);
        pipe->ReleaseEventID<AscendC::HardEvent::MTE2_V>(sync.m2v);
        if constexpr (MxQkv && ValueRows == 128 && SkippedPlanes == 2) {
            if (useTailHalfSplit) {
                ConsumeTailHalfHeads(p, first, rows, planeRows, planes, gated, firstHead, requests, firstSeq,
                                     tasks, tailTasks, worker);
            }
        }
    }
    CATLASS_DEVICE void ProjectSharedDecay(const Params &p, uint32_t first, uint32_t rows, uint32_t group,
                                           uint32_t groups, uint32_t &phase)
    {
        for (uint32_t start = group * kSliceRows; start < rows; start += groups * kSliceRows) {
            uint32_t valid = rows - start < kSliceRows ? rows - start : kSliceRows;
            auto local = LocalTile(phase, Plane::Q);
            if ASCEND_IS_AIC {
                WaitFree(phase);
            }
            if ASCEND_IS_AIC {
                Matmul(p.hiddenStates, p.decayAWeight, first + start, 0, valid, 128, p.hidden, local);
            }
            if ASCEND_IS_AIC {
                NotifyReady(phase);
            }
            if ASCEND_IS_AIV {
                WaitReady(phase);
                StoreTile(p.decayRing, start, 0, kHeadDim, valid, kHeadDim, local);
                NotifyFree(phase);
            }
            phase ^= 1;
        }
    }
    CATLASS_DEVICE void ProjectOutputTiles(const Params &p, GM_ADDR gated, uint32_t first, uint32_t rows,
                                           uint32_t group, uint32_t groups, uint32_t &phase)
    {
        const uint32_t cols = OutputPanels(p.hidden, kHeadDim);
        constexpr uint32_t outputRows = 64;
        uint32_t slices = (rows + outputRows - 1) / outputRows;
        for (uint32_t task = group; task < slices * cols; task += groups) {
            uint32_t r = task / cols * outputRows, col = task % cols * kHeadDim;
            uint32_t valid = rows - r < outputRows ? rows - r : outputRows;
            auto tile = LocalTile(phase, Plane::Q);
            if ASCEND_IS_AIC {
                WaitFree(phase);
                Matmul<64>(gated, p.recurrence.outWeight, r, col, valid, PanelWidth(p.hidden, col, kHeadDim), p.heads * kHeadDim, tile);
                NotifyReady(phase);
            }
            if ASCEND_IS_AIV {
                WaitReady(phase);
                StoreTile(p.recurrence.output, first + r, col, p.hidden, valid, PanelWidth(p.hidden, col, kHeadDim), tile);
                NotifyFree(phase);
            }
            phase ^= 1;
        }
    }
    template <int TileM, int TileN, int L1K, int L0K>
    __aicore__ __attribute__((noinline)) void StreamOutputReuseOp(const Params &p, GM_ADDR gated, uint32_t id,
                                                                  uint32_t groups)
    {
        const uint32_t panels = OutputPanels(p.hidden, TileN);
        const uint32_t width = p.heads * kHeadDim;
        if (id >= panels) {
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(HeadGroupReady::kGatedReady);
            return;
        }
        AscendC::GlobalTensor<Bf> a, w, c;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(gated));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(p.recurrence.outWeight));
        c.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(p.recurrence.output));
        if constexpr (MxQkv) {
            if (width > 6 * kHeadDim && p.rows <= TileM) {
                w.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
        } else {
            w.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        auto x = tla::MakeTensor(a, tla::MakeLayout<Bf, Row>(p.rows, width), Catlass::Arch::PositionGM{});
        auto wFull = tla::MakeTensor(w, tla::MakeLayout<Bf, Col>(width, p.hidden), Catlass::Arch::PositionGM{});
        auto base = tla::MakeTensor(c, tla::MakeLayout<Bf, Row>(p.rows, p.hidden), Catlass::Arch::PositionGM{});
        using Mmad = Catlass::Gemm::Tile::TileMmadTla<Arch, Bf, typename OutputCopy::LayoutTagL1A>;
        using Op =
            Catlass::Gemm::Block::BlockMmadTla<Policy, tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<L1K>>,
                                               tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<L0K>>, Bf, Bf, Bf,
                                               void, OutputCopy, Mmad>;
        Op op(resource_);
        // Overlap BlockMmadTla / layout setup with AIV recurrence, then wait once before the panel loop.
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(HeadGroupReady::kGatedReady);
        for (uint32_t j = id; j < panels; j += groups) {
            const uint32_t col = j * TileN;
            const uint32_t n = PanelWidth(p.hidden, col, TileN);
            auto wt = GetTile(wFull, tla::MakeCoord(0, col), tla::MakeShape(width, n));
            auto result = GetTile(base, tla::MakeCoord(0, col), tla::MakeShape(p.rows, n));
            op(x, wt, result, Catlass::GemmCoord(p.rows, n, width));
        }
    }
    template <int TileM, int TileN, int L0K, int32_t HeadDelta = 0, bool Grouped = false,
              uint32_t StreamGroupHeads = 0, int MxL1K = 128>
    CATLASS_DEVICE void StreamOutput(const Params &p, GM_ADDR gated, uint32_t id, uint32_t groups)
    {
        const uint32_t panels = OutputPanels(p.hidden, TileN);
        const uint32_t width = p.heads * kHeadDim;
        if (!MxQkv && p.rows <= kSliceRows && width >= 512 &&
            SpreadOutputColumns(p.hidden, TileN, groups)) {
            const uint32_t blocks = p.hidden / 32;
            const uint32_t first = blocks * id / groups * 32;
            const uint32_t end = blocks * (id + 1) / groups * 32;
            MatmulToGm<TileN, 256, L0K, TileM, true, HeadDelta, Grouped, StreamGroupHeads>(
                gated, p.recurrence.outWeight, p.recurrence.output, 0, first, 0, first,
                p.hidden, p.rows, width, end - first);
            return;
        }
        if (id < panels) {
            if (!MxQkv && p.rows <= 16 && width >= 512) {
                MatmulToGm<TileN, 256, L0K, TileM, true, HeadDelta, Grouped, StreamGroupHeads>(
                    gated, p.recurrence.outWeight, p.recurrence.output, 0, id * TileN, 0, id * TileN,
                    p.hidden, p.rows, width, PanelWidth(p.hidden, id * TileN, TileN));
            } else {
                MatmulToGm<TileN, MxL1K, L0K, TileM, true, HeadDelta, Grouped, StreamGroupHeads>(
                    gated, p.recurrence.outWeight, p.recurrence.output, 0, id * TileN, 0, id * TileN,
                    p.hidden, p.rows, width, PanelWidth(p.hidden, id * TileN, TileN));
            }
        } else if constexpr (!Grouped && StreamGroupHeads == 0) {
            AscendC::SyncAll<false>();
        }
        for (uint32_t j = id + groups; j < panels; j += groups) {
            constexpr int tailL1K = (MxQkv && TileM <= 64) ? MxL1K : 256;
            const bool tailOneUse = (MxQkv && TileM <= 64 && width > 6 * kHeadDim);
            MatmulToGm<TileN, tailL1K, L0K, TileM>(gated, p.recurrence.outWeight, p.recurrence.output, 0, j * TileN, 0,
                                                   j * TileN, p.hidden, p.rows, width,
                                                   PanelWidth(p.hidden, j * TileN, TileN), tailOneUse);
        }
    }
    // Each worker produces and consumes the same row range, so decay-B need not wait for Q/K/V.
    CATLASS_DEVICE void ProjectDecayRows(const Params &p, GM_ADDR output, uint32_t worker, uint32_t workers)
    {
        const uint32_t blocks = (p.rows + 15) / 16;
        const uint32_t first = 16 * (blocks * worker / workers);
        const uint32_t boundary = 16 * (blocks * (worker + 1) / workers);
        const uint32_t end = boundary < p.rows ? boundary : p.rows;
        if (first >= end) {
            return;
        }
        const uint32_t width = p.heads * kHeadDim;
        MatmulToGm<128, 384, 64, 80>(p.hiddenStates, p.decayAWeight, p.decayRing, first, 0, first, 0, 128, end - first,
                                     p.hidden);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t col = 0; col < width; col += 256) {
            const uint32_t count = width - col < 256 ? width - col : 256;
            MatmulToGm<256, 128, 64, 80>(p.decayRing, p.decayBWeight, output, first, col, first, col, width,
                                         end - first, 128, count);
        }
    }
    CATLASS_DEVICE uint32_t FirstWaveHeads(const Params &p, uint32_t groups)
    {
        const uint32_t half = p.heads / 2;
        if (!MxQkv || !p.firstWaveReady || p.rows > T01FrameCapacity(p.heads) || half + 1 >= p.heads) {
            return half;
        }
        const uint64_t workers = uint64_t(groups) * 2;
        uint64_t requests = p.activeBatch ? uint64_t(p.activeBatch) : uint64_t(p.recurrence.batch);
        if (!p.activeBatch && p.rows > 0 && !p.recurrence.sequence) {
            Recurrence rec;
            uint32_t dl = 0;
            bool dc = false;
            const uint32_t cnt = rec.collectActive(p.recurrence, 0, p.rows, nullptr, dl, dc);
            if (cnt) {
                requests = cnt;
            }
        }
        if (MxQkv && (p.heads == 6 || p.heads == 12) && p.rows > 16 && p.rows <= 384) {
            const uint64_t req = requests;
            const uint64_t r33 = (req * half + workers - 1) / workers + (req * (p.heads - half) + workers - 1) / workers;
            const uint64_t s42 = (req * (half + 1) + workers - 1) / workers +
                                 (req * (p.heads - half - 1) + workers - 1) / workers;
            return r33 < s42 ? half : (half + 1);
        }
        const uint64_t left = requests * half, right = requests * (p.heads - half);
        const uint64_t rounds = (left + workers - 1) / workers + (right + workers - 1) / workers;
        if (p.heads >= 64 && half > 16 && (left % workers) != 0 && uint64_t(p.rows) >= requests * 16u) {
            const uint64_t rMinus16 = (requests * (half - 16) + workers - 1) / workers +
                                      (requests * (p.heads - half + 16) + workers - 1) / workers;
            if (rMinus16 <= rounds && uint64_t(half - 16) * 12 >= groups) {
                return half - 16;
            }
        }
        const uint64_t shifted =
            (left + requests + workers - 1) / workers + (right - requests + workers - 1) / workers;
        if (p.heads <= 16) {
            return half + 1;
        }
        if (MxQkv && p.heads >= 64) {
            return half;
        }
        return shifted < rounds ? half + 1 : half;
    }
    template <uint32_t SkippedPlanes = 0, bool Grouped = false>
    CATLASS_DEVICE void ProjectHeadWave(const Params &p, GM_ADDR planes, uint32_t planeRows, uint32_t tick,
                                        uint32_t waves, uint32_t id, uint32_t groups, bool decayAReady, bool reuseQ,
                                        int32_t previousRelay = -1, bool skipDecayB = false)
    {
        const uint32_t width = p.heads * 128, betaStride = (p.heads + 15) / 16 * 16;
        constexpr uint32_t firstKind = MxQkv ? 3 : 0;  // Q/K/V already reside in projectedQkv.
        constexpr uint32_t wideProjections = 4 - firstKind;
        uint32_t split = waves == 2 ? FirstWaveHeads(p, groups) : p.heads;
        uint32_t firstHead = tick ? split : 0;
        uint32_t count = tick ? p.heads - split : split;
        uint64_t part = uint64_t(count) * 128, betaBase = wideProjections * part + 128;
        uint64_t total = tick ? wideProjections * part : betaBase + p.heads, blocks = (total + 15) / 16;
        // Each MX worker owns one 16-row decay tile, ready for its dependent decay-B projection.
        const uint32_t mGroups =
            (MxQkv && !Grouped && p.hidden == 7168 && groups == 32 && p.heads <= 12 &&
             (p.heads <= 6 ? (p.rows > 192u) : (p.rows >= 256u)))
                ? (p.heads <= 6 ? 4u : 2u)
                : 1u;
        const uint32_t nGroups = groups / mGroups;
        const uint32_t mIdx = id / nGroups;
        const uint32_t nId = id % nGroups;
        const uint32_t rowBlocks = (p.rows + 15) / 16;
        const uint32_t mRow0 = mGroups > 1 ? 16u * (rowBlocks * mIdx / mGroups) : 0u;
        uint32_t mRowEnd = mGroups > 1 ? 16u * (rowBlocks * (mIdx + 1) / mGroups) : p.rows;
        if (mRowEnd > p.rows) {
            mRowEnd = p.rows;
        }
        const uint32_t activeRows = mRowEnd > mRow0 ? (mRowEnd - mRow0) : 0u;

        const uint32_t workers = MxQkv ? (p.rows + kSliceRows - 1) / kSliceRows : 4;
        const bool localDecay = (mGroups == 1) && !tick && !SpansTile && !reuseQ && !decayAReady &&
                                p.rows >= (MxQkv ? 164u : 64u) &&
                                p.rows <= (MxQkv ? 256u : 160u) && groups >= workers + 6 &&
                                count <= 2 * ((groups - workers - 1) / wideProjections);
        const uint32_t team = localDecay ? nGroups - workers : nGroups;
        uint64_t cursor = (blocks * nId / nGroups) * 16, stop = (blocks * (nId + 1) / nGroups) * 16;
        if (stop > total) {
            stop = total;
        }
        if (localDecay && nId >= team) {
            cursor = stop;
            ProjectDecayRows(p, planes + uint64_t(3 - SkippedPlanes) * planeRows * width * 2, nId - team, workers);
        }
        const uint32_t kinds = tick ? 4 : 6;
        if (nId < team && team >= kinds - firstKind) {
            uint32_t groupStart = 0;
            uint64_t columnStart = 0;
            for (uint32_t kind = firstKind; kind < kinds; ++kind) {
                const uint64_t columns = kind < 4 ? part : (kind == 4 ? 128 : p.heads);
                const uint64_t end = columnStart + columns;
                if (localDecay && kind == 4) {
                    columnStart = end;
                    continue;
                }
                const uint64_t grouped = localDecay ? total - 128 : total;
                const uint64_t at = localDecay && kind == 5 ? end - 128 : end;
                uint32_t groupEnd = static_cast<uint32_t>((at * team + grouped / 2) / grouped);
                const uint32_t limit = team - (kinds - kind - 1) + (localDecay && kind < 4 ? 1 : 0);
                if (groupEnd > limit) {
                    groupEnd = limit;
                }
                if (groupEnd <= groupStart) {
                    groupEnd = groupStart + 1;
                }
                if (nId < groupEnd) {
                    const uint32_t rank = nId - groupStart, subTeam = groupEnd - groupStart;
                    const uint64_t units = (columns + 15) / 16;
                    cursor = columnStart + 16 * (units * rank / subTeam);
                    stop = columnStart + 16 * (units * (rank + 1) / subTeam);
                    if (stop > end) {
                        stop = end;
                    }
                    break;
                }
                groupStart = groupEnd;
                columnStart = end;
            }
        }
        if (!activeRows) {
            cursor = stop;
        }
        // Only cores writing the decay-A panel must finish their projection before signalling.
        const bool earlyArrival = !MxQkv && !SpansTile && !reuseQ && !tick && !decayAReady && p.rows <= 16 &&
                                  (stop <= wideProjections * part || cursor >= betaBase);
        if (earlyArrival) {
            AscendC::CrossCoreSetFlag<0, PIPE_FIX>(Catlass::Arch::AIC_INTER_BLOCK_BARRIER);
        }
        HeadGroupReady ready(split);
        ready.heads = count;  // Both waves keep the same workers and flag IDs.
        uint32_t unsent = 0, pendingDecay = 0, perHead = 0;
        uint64_t origin = 0;
        if constexpr (Grouped) {
            // The grouped path assigns each core a contiguous slice of exactly one projection.
            unsent = (1u << ready.count) - 1;
            if (cursor < 4 * part) {
                origin = cursor / part * part;
                perHead = 128;
            } else if (cursor >= betaBase) {
                origin = betaBase;
                perHead = 1;
            }
            for (uint32_t h = id; !tick && h < count; h += groups) {
                pendingDecay |= 1u << ready.Group(h);
            }
            ready.Publish(unsent, pendingDecay | (perHead ? ready.Columns(cursor - origin, stop - origin, perHead) : 0), previousRelay);
        }
        while (cursor < stop) {
            uint32_t kind = cursor < wideProjections * part ? firstKind + cursor / part : (cursor < betaBase ? 4 : 5);
            uint64_t start = kind < 4 ? uint64_t(kind - firstKind) * part : (kind == 4 ? wideProjections * part : betaBase);
            uint32_t stride = kind < 4 ? width : (kind == 4 ? 128 : betaStride);
            uint32_t local = cursor - start, extent = kind < 4 ? part : (kind == 4 ? 128 : p.heads);
            uint32_t col = local + (kind < 4 ? firstHead * 128 : 0);
            uint64_t n = stop - cursor;
            if (n > extent - local) {
                n = extent - local;
            }
            const uint32_t panel = !MxQkv && p.rows <= 16 ? 256 : 128;
            if (n > panel) {
                n = panel;
            }
            if (kind == 4 && decayAReady) {
                cursor += n;
                continue;
            }
            GM_ADDR weight = kind < 3 ?
                                 p.qkvWeight :
                                 (kind == 3 ? p.gateWeight : (kind == 4 ? p.decayAWeight : p.betaWeight));
            uint32_t weightCol = kind < 3 ? kind * width + col : col;
            GM_ADDR dest = kind == 4 ?
                               p.decayRing :
                               planes + uint64_t((kind == 3 ? 4 : kind) - SkippedPlanes) * planeRows * width * 2;
            const bool oneUse = (mGroups == 1) && MxQkv && p.mxFirstHeads && kind == 3;
            if (!MxQkv && activeRows <= 16 && n > 128) {
                MatmulToGm<256, 384, 64, 16>(p.hiddenStates, weight, dest, mRow0, weightCol, mRow0, col, stride,
                                             activeRows, p.hidden, n);
            } else if (MxQkv && activeRows <= 16 && n <= 128) {
                MatmulPlainToGm<128, 768, 128, 16>(p.hiddenStates, weight, dest, mRow0, weightCol, mRow0, col, stride,
                                                   activeRows, p.hidden, n, oneUse);
            } else if (activeRows > 256 && activeRows <= 304) {
                MatmulToGm<128, 256, 32, 304>(p.hiddenStates, weight, dest, mRow0, weightCol, mRow0, col, stride,
                                              activeRows, p.hidden, n);
            } else if (activeRows > 304 && activeRows <= 384) {
                MatmulToGm<128, 256, 32, 384>(p.hiddenStates, weight, dest, mRow0, weightCol, mRow0, col, stride,
                                              activeRows, p.hidden, n);
            } else if (MxQkv && (p.heads <= 6 ? (activeRows <= 128) : (p.heads <= 12 && activeRows <= 32))) {
                MatmulToGm<128, 512, 128, 128>(p.hiddenStates, weight, dest, mRow0, weightCol, mRow0, col, stride,
                                               activeRows, p.hidden, n, oneUse);
            } else if (activeRows <= 160 && n <= 96) {
                MatmulToGm<96, 384, 96, 160>(p.hiddenStates, weight, dest, mRow0, weightCol, mRow0, col, stride,
                                             activeRows, p.hidden, n, oneUse);
            } else if (activeRows <= 256 && n <= 96) {
                MatmulToGm<96, 320, 64, 256>(p.hiddenStates, weight, dest, mRow0, weightCol, mRow0, col, stride,
                                             activeRows, p.hidden, n, oneUse);
            } else {
                MatmulToGm<128, 256, 64>(p.hiddenStates, weight, dest, mRow0, weightCol, mRow0, col, stride,
                                         activeRows, p.hidden, n, oneUse);
            }
            cursor += n;
            if constexpr (Grouped) {
                if (perHead) {
                    ready.Publish(unsent, pendingDecay | ready.Columns(cursor - origin, stop - origin, perHead), previousRelay);
                }
            }
        }
        if (!tick && !localDecay && !skipDecayB) {
            if (!earlyArrival) {
                AscendC::CrossCoreSetFlag<0, PIPE_FIX>(Catlass::Arch::AIC_INTER_BLOCK_BARRIER);
            }
            AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(Catlass::Arch::AIC_INTER_BLOCK_BARRIER);
            if (activeRows > 0) {
                for (uint32_t h = nId; h < p.heads; h += nGroups) {
                    if (activeRows > 256 && activeRows <= 304) {
                        MatmulToGm<128, 128, 32, 304>(p.decayRing, p.decayBWeight,
                                                      planes + uint64_t(3 - SkippedPlanes) * planeRows * width * 2,
                                                      mRow0, h * 128, mRow0, h * 128, width, activeRows, 128);
                    } else if (activeRows > 304 && activeRows <= 384) {
                        MatmulToGm<128, 128, 32, 384>(p.decayRing, p.decayBWeight,
                                                      planes + uint64_t(3 - SkippedPlanes) * planeRows * width * 2,
                                                      mRow0, h * 128, mRow0, h * 128, width, activeRows, 128);
                    } else {
                        MatmulToGm(p.decayRing, p.decayBWeight,
                                   planes + uint64_t(3 - SkippedPlanes) * planeRows * width * 2, mRow0, h * 128, mRow0,
                                   h * 128, width, activeRows, 128);
                    }
                    if constexpr (Grouped) {
                        if (h < count && h + nGroups >= ready.End(ready.Group(h))) {
                            pendingDecay &= ~(1u << ready.Group(h));
                            ready.Publish(unsent, pendingDecay);
                        }
                    }
                }
            }
        }
    }
    template <uint32_t SkippedPlanes = 0>
    CATLASS_DEVICE void RunHeadPipeline(const Params &p, const Waves &shape, uint32_t id, uint32_t groups,
                                        bool decayAReady, uint32_t globalBase = 0, bool reuseQ = false,
                                        GM_ADDR framePlanes = nullptr)
    {
        const uint32_t width = p.heads * 128, planeRows = shape.firstCapacity;
        const bool compactFrame = MxQkv && !SpansTile && SkippedPlanes == 2 && framePlanes != nullptr;
        const bool singleWaveAll = compactFrame && (p.coScheduleWaves != 2u);
        GM_ADDR gated = compactFrame ? framePlanes : (p.decayRing + shape.decayRows * 256);
        GM_ADDR planes = compactFrame ? framePlanes : (reuseQ ? gated : gated + uint64_t(shape.storageRows) * width * 2);
        if (SpansTile && framePlanes) {
            planes = framePlanes;
        }
        constexpr uint32_t waveLimit = 2;
        const uint32_t waves = singleWaveAll ? 1u : (p.heads < waveLimit ? p.heads : waveLimit);
        bool overlap = p.rows <= 384 && (waves == 2 || (singleWaveAll && (p.heads == 6 || p.heads == 12) && p.hidden == 7168 && (groups == 32 || groups == 28)));
        // Short waves with at least one head per Cube can amortize the group notifications.
        const bool grouped = !MxQkv && !SpansTile && !reuseQ && !decayAReady && p.rows <= kSliceRows / 2 &&
                             groups >= HeadGroupReady::kPairReady && p.heads / 2 >= groups;
        uint32_t frameActiveReqs = p.activeBatch ? p.activeBatch : p.recurrence.batch;
        if (p.rows > 0 && (globalBase > 0 || (!p.activeBatch && !p.recurrence.sequence))) {
            Recurrence rec;
            if (!p.hasEmptySeq) {
                frameActiveReqs = rec.owner(p.recurrence, globalBase + p.rows - 1) - rec.owner(p.recurrence, globalBase) + 1;
            } else {
                uint32_t dl = 0;
                bool dc = false;
                const uint32_t cnt = rec.collectActive(p.recurrence, globalBase, p.rows, nullptr, dl, dc);
                frameActiveReqs = cnt ? cnt : 1u;
            }
        }
        const HeadGroupReady ready(p.heads / 2);
        if (grouped) {
            if ASCEND_IS_AIC {
                int32_t previousRelay = -1;
                for (uint32_t wave = 0; wave < 2; ++wave) {
                    HeadGroupReady part = ready;
                    part.heads = wave ? p.heads - ready.heads : ready.heads;
                    ProjectHeadWave<SkippedPlanes, true>(p, planes, planeRows, wave, waves, id, groups, false, false,
                                                         previousRelay);
                    previousRelay = part.Relay(id, part.LiveReaders(id, frameActiveReqs));
                }
                StreamOutput<256, 256, 64, 0, true>(p, gated, id, groups);
                ready.Drain(previousRelay);
            }
            if ASCEND_IS_AIV {
                const uint32_t pair = id / 2, g = pair % ready.count;
                const bool relayOutput = !(id & 1) && (pair < OutputPanels(p.hidden, 256) ||
                                                       SpreadOutputColumns(p.hidden, 256, groups));
                const uint32_t first = g * ready.groupWidth;
                const uint32_t worker = 2 * (pair / ready.count) + id % 2;
                const uint32_t workers = 2 * ((groups - 1 - g) / ready.count + 1);
                for (uint32_t wave = 0; wave < 2; ++wave) {
                    HeadGroupReady part = ready;
                    const uint32_t offset = wave * ready.heads;
                    if (wave) {
                        part.heads = p.heads - offset;
                    }
                    part.ArriveOtherGatedGroups(g);
                    const uint32_t readers = part.LiveReaders(pair, frameActiveReqs);
                    if ((id & 1) < readers) {
                        if (readers == 1) {
                            AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(HeadGroupReady::kPairReady);
                        } else {
                            AscendC::CrossCoreWaitFlag<2, PIPE_MTE2>(HeadGroupReady::kPairReady);
                        }
                        ConsumeStagedProjections<128, SkippedPlanes>(p, globalBase, p.rows, worker, workers,
                                                                     offset + first, part.End(g) - first, false);
                    }
                    part.RelayGatedGroups(g, relayOutput);
                }
            }
            // This single frame owns its storage through kernel completion.
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
        const bool singleFrame = !SpansTile && (compactFrame || !reuseQ || p.rows <= T01FrameCapacity(p.heads));
        const uint32_t splitHeads = waves == 2 ? (p.coScheduleWaves == 2u ? 6u : FirstWaveHeads(p, groups)) : p.heads;
        const uint32_t wave1Heads = singleWaveAll ? p.heads : (p.heads - splitHeads);
        const int32_t headDelta = singleWaveAll ? -int32_t(p.heads / 2) : (int32_t(splitHeads) - int32_t(p.heads / 2));
        const uint64_t aivWorkers = 2ull * groups;
        const uint64_t reqs = uint64_t(frameActiveReqs);
        const uint64_t fullRounds = (reqs * wave1Heads + aivWorkers - 1) / aivWorkers;
        const uint64_t r16 = uint64_t(wave1Heads / 16u) * ((reqs * 16u + aivWorkers - 1) / aivWorkers) +
                             ((wave1Heads % 16u) ? ((reqs * (wave1Heads % 16u) + aivWorkers - 1) / aivWorkers) : 0ull);
        const bool ok16 = (wave1Heads > 16u) && ((wave1Heads + 15u) / 16u <= 12u) &&
                          ((r16 == fullRounds && reqs * 16u >= aivWorkers) ||
                           (uint64_t(p.rows) <= reqs * 4u && r16 <= fullRounds + 2u));
        uint32_t streamStep =
            (MxQkv && !singleWaveAll && singleFrame && overlap && p.hidden == 7168 && groups == 32 && p.heads >= 32 &&
             (headDelta == 0 || headDelta == -16) && ok16)
                ? 16u
                : 0u;
        if (singleWaveAll && overlap) {
            if (p.heads == 12u) {
                // Single-wave N=12 (activeBatch <= 5, <= 60 AIV tasks <= 64 workers): 1 round, single-signal handoff.
                streamStep = 12u;
            } else {
                // Zero-round-inflation sub-wave streaming handoff for N=6 (waves=1, HeadDelta=-3 => firstWaveK=0):
                // Keep S=1 Decode (rows < reqs * 2) on uniform single-signal streamStep=6 to eliminate B=48->49 sub-wave step.
                const uint64_t r2 = (reqs * 2u + aivWorkers - 1) / aivWorkers;
                const uint64_t r3 = (reqs * 3u + aivWorkers - 1) / aivWorkers;
                const uint64_t r4 = (reqs * 4u + aivWorkers - 1) / aivWorkers;
                if (uint64_t(p.rows) < reqs * 2u) {
                    streamStep = 6u;
                } else if (3ull * r2 == fullRounds) {
                    streamStep = 2u;
                } else if (2ull * r3 == fullRounds) {
                    streamStep = 3u;
                } else if (r4 + r2 == fullRounds) {
                    streamStep = 4u;
                } else {
                    streamStep = 6u;
                }
            }
        }
        const bool use224 = MxQkv && p.hidden == 7168 && groups == 32 &&
                            (p.heads >= 32 || (p.heads >= 12 && (p.rows > 32 || p.coScheduleWaves == 2u)));
        if constexpr (MxQkv && SkippedPlanes == 2) {
            if (p.coScheduleWaves == 2u && overlap && p.rows <= 192) {
                const uint64_t r2 = (reqs * 2u + aivWorkers - 1) / aivWorkers;
                const uint64_t r3 = (reqs * 3u + aivWorkers - 1) / aivWorkers;
                const uint64_t r4 = (reqs * 4u + aivWorkers - 1) / aivWorkers;
                if (uint64_t(p.rows) < reqs * 2u) {
                    streamStep = 6u;
                } else {
                    streamStep = (3ull * r2 == fullRounds) ? 2u
                                                           : ((2ull * r3 == fullRounds) ? 3u
                                                                                        : ((r4 + r2 == fullRounds) ? 4u : 6u));
                }
            }
        }
        const uint32_t endTick = (streamStep > 0) ? (waves + 1) : (waves + 2);
        for (uint32_t tick = (MxQkv && p.firstWaveReady) ? 1 : 0; tick < endTick; ++tick) {
            if ASCEND_IS_AIC {
                if (tick < waves) {
                    if constexpr (MxQkv && SkippedPlanes == 2) {
                        if (p.coScheduleWaves == 2u && tick == 1) {
                            ProjectCoScheduledWave1(p, p.recurrence.output);
                        } else {
                            if (tick == 1 && p.mxFirstHeads) {
                                ProjectMxHeads(resource_, p.recurrence.output, p.qkvWeight, p.mxWeightScale,
                                               p.projectedQkv, p.rows, p.heads, p.hidden, p.mxFirstHeads,
                                               p.heads - p.mxFirstHeads);
                            }
                            ProjectHeadWave<SkippedPlanes>(p, planes, planeRows, tick, waves, id, groups, decayAReady, reuseQ);
                        }
                    } else {
                        if constexpr (MxQkv) {
                            if (tick == 1 && p.mxFirstHeads) {
                                ProjectMxHeads(resource_, p.recurrence.output, p.qkvWeight, p.mxWeightScale,
                                               p.projectedQkv, p.rows, p.heads, p.hidden, p.mxFirstHeads,
                                               p.heads - p.mxFirstHeads);
                            }
                        }
                        ProjectHeadWave<SkippedPlanes>(p, planes, planeRows, tick, waves, id, groups, decayAReady, reuseQ);
                    }
                } else if (overlap && tick == waves) {
                    bool handledCoSchedOut = false;
                    if constexpr (MxQkv && SkippedPlanes == 2) {
                        if (p.coScheduleWaves == 2u && streamStep > 0 && p.rows <= 192) {
                            if (p.rows <= 16) {
                                if (streamStep == 2u)      StreamOutput<16, 224, 64, 0, false, 2, 512>(p, gated, id, groups);
                                else if (streamStep == 3u) StreamOutput<16, 224, 64, 0, false, 3, 512>(p, gated, id, groups);
                                else if (streamStep == 4u) StreamOutput<16, 224, 64, 0, false, 4, 512>(p, gated, id, groups);
                                else                       StreamOutput<16, 224, 64, 0, false, 6, 512>(p, gated, id, groups);
                            } else if (p.rows <= 32) {
                                if (streamStep == 2u)      StreamOutput<32, 224, 64, 0, false, 2, 384>(p, gated, id, groups);
                                else if (streamStep == 3u) StreamOutput<32, 224, 64, 0, false, 3, 384>(p, gated, id, groups);
                                else if (streamStep == 4u) StreamOutput<32, 224, 64, 0, false, 4, 384>(p, gated, id, groups);
                                else                       StreamOutput<32, 224, 64, 0, false, 6, 384>(p, gated, id, groups);
                            } else {
                                if (streamStep == 2u)      StreamOutput<256, 224, 64, 0, false, 2>(p, gated, id, groups);
                                else if (streamStep == 3u) StreamOutput<256, 224, 64, 0, false, 3>(p, gated, id, groups);
                                else if (streamStep == 4u) StreamOutput<256, 224, 64, 0, false, 4>(p, gated, id, groups);
                                else                       StreamOutput<256, 224, 64, 0, false, 6>(p, gated, id, groups);
                            }
                            handledCoSchedOut = true;
                        }
                    }
                    if (handledCoSchedOut) {
                        // Co-scheduled N=12 streamed Out completed
                    } else if (singleWaveAll && p.heads == 12u && streamStep == 12u) {
                        // Reuse one BlockMmadTla instance across panels + single wait before loop (eliminates ST_XD_XN_IMM bubble)
                        if (groups == 32u) {
                            StreamOutputReuseOp<16, 224, 512, 64>(p, gated, id, groups);
                        } else {
                            StreamOutputReuseOp<16, 128, 768, 128>(p, gated, id, groups);
                        }
                    } else if (singleWaveAll && p.heads == 6u && streamStep == 6u && p.rows <= 64) {
                        if (groups == 32u) {
                            if (p.rows <= 16)      StreamOutputReuseOp<16, 224, 384, 64>(p, gated, id, groups);
                            else if (p.rows <= 32) StreamOutputReuseOp<32, 224, 384, 64>(p, gated, id, groups);
                            else                   StreamOutput<256, 224, 64, -3, false, 6>(p, gated, id, groups);
                        } else {
                            if (p.rows <= 16)      StreamOutputReuseOp<16, 128, 384, 128>(p, gated, id, groups);
                            else if (p.rows <= 32) StreamOutputReuseOp<32, 128, 384, 128>(p, gated, id, groups);
                            else                   StreamOutputReuseOp<64, 128, 384, 128>(p, gated, id, groups);
                        }
                    } else if (singleWaveAll && streamStep == 2) {
                        if (groups == 28u) {
                            if (p.rows <= 16)       StreamOutput<16, 128, 128, -3, false, 2, 384>(p, gated, id, groups);
                            else if (p.rows <= 32)  StreamOutput<32, 128, 128, -3, false, 2, 384>(p, gated, id, groups);
                            else if (p.rows <= 64)  StreamOutput<64, 128, 128, -3, false, 2, 384>(p, gated, id, groups);
                            else if (p.rows <= 192) StreamOutput<192, 128, 64, -3, false, 2, 256>(p, gated, id, groups);
                            else if (p.rows <= 256) StreamOutput<256, 128, 64, -3, false, 2>(p, gated, id, groups);
                            else if (p.rows <= 304) StreamOutput<304, 128, 32, -3, false, 2>(p, gated, id, groups);
                            else                    StreamOutput<384, 128, 32, -3, false, 2>(p, gated, id, groups);
                        } else {
                            if (p.rows <= 16)       StreamOutput<16, 224, 64, -3, false, 2, 384>(p, gated, id, groups);
                            else if (p.rows <= 32)  StreamOutput<32, 224, 64, -3, false, 2, 384>(p, gated, id, groups);
                            else if (p.rows <= 256) StreamOutput<256, 224, 64, -3, false, 2>(p, gated, id, groups);
                            else if (p.rows <= 304) StreamOutput<304, 112, 32, -3, false, 2>(p, gated, id, groups);
                            else                    StreamOutput<384, 112, 32, -3, false, 2>(p, gated, id, groups);
                        }
                    } else if (singleWaveAll && streamStep == 3) {
                        if (groups == 28u) {
                            if (p.rows <= 16)       StreamOutput<16, 128, 128, -3, false, 3, 384>(p, gated, id, groups);
                            else if (p.rows <= 32)  StreamOutput<32, 128, 128, -3, false, 3, 384>(p, gated, id, groups);
                            else if (p.rows <= 64)  StreamOutput<64, 128, 128, -3, false, 3, 384>(p, gated, id, groups);
                            else if (p.rows <= 192) StreamOutput<192, 128, 64, -3, false, 3, 256>(p, gated, id, groups);
                            else if (p.rows <= 256) StreamOutput<256, 128, 64, -3, false, 3>(p, gated, id, groups);
                            else if (p.rows <= 304) StreamOutput<304, 128, 32, -3, false, 3>(p, gated, id, groups);
                            else                    StreamOutput<384, 128, 32, -3, false, 3>(p, gated, id, groups);
                        } else {
                            if (p.rows <= 16)       StreamOutput<16, 224, 64, -3, false, 3, 384>(p, gated, id, groups);
                            else if (p.rows <= 32)  StreamOutput<32, 224, 64, -3, false, 3, 384>(p, gated, id, groups);
                            else if (p.rows <= 256) StreamOutput<256, 224, 64, -3, false, 3>(p, gated, id, groups);
                            else if (p.rows <= 304) StreamOutput<304, 112, 32, -3, false, 3>(p, gated, id, groups);
                            else                    StreamOutput<384, 112, 32, -3, false, 3>(p, gated, id, groups);
                        }
                    } else if (singleWaveAll && streamStep == 4) {
                        if (groups == 28u) {
                            if (p.rows <= 16)       StreamOutput<16, 128, 128, -3, false, 4, 384>(p, gated, id, groups);
                            else if (p.rows <= 32)  StreamOutput<32, 128, 128, -3, false, 4, 384>(p, gated, id, groups);
                            else if (p.rows <= 64)  StreamOutput<64, 128, 128, -3, false, 4, 384>(p, gated, id, groups);
                            else if (p.rows <= 192) StreamOutput<192, 128, 64, -3, false, 4, 256>(p, gated, id, groups);
                            else if (p.rows <= 256) StreamOutput<256, 128, 64, -3, false, 4>(p, gated, id, groups);
                            else if (p.rows <= 304) StreamOutput<304, 128, 32, -3, false, 4>(p, gated, id, groups);
                            else                    StreamOutput<384, 128, 32, -3, false, 4>(p, gated, id, groups);
                        } else {
                            if (p.rows <= 16)       StreamOutput<16, 224, 64, -3, false, 4, 384>(p, gated, id, groups);
                            else if (p.rows <= 32)  StreamOutput<32, 224, 64, -3, false, 4, 384>(p, gated, id, groups);
                            else if (p.rows <= 256) StreamOutput<256, 224, 64, -3, false, 4>(p, gated, id, groups);
                            else if (p.rows <= 304) StreamOutput<304, 112, 32, -3, false, 4>(p, gated, id, groups);
                            else                    StreamOutput<384, 112, 32, -3, false, 4>(p, gated, id, groups);
                        }
                    } else if (singleWaveAll && streamStep == 6) {
                        if (groups == 28u) {
                            if (p.rows <= 192)      StreamOutput<192, 128, 64, -3, false, 6, 256>(p, gated, id, groups);
                            else if (p.rows <= 256) StreamOutput<256, 128, 64, -3, false, 6>(p, gated, id, groups);
                            else if (p.rows <= 304) StreamOutput<304, 128, 32, -3, false, 6>(p, gated, id, groups);
                            else                    StreamOutput<384, 128, 32, -3, false, 6>(p, gated, id, groups);
                        } else {
                            if (p.rows <= 256)      StreamOutput<256, 224, 64, -3, false, 6>(p, gated, id, groups);
                            else if (p.rows <= 304) StreamOutput<304, 112, 32, -3, false, 6>(p, gated, id, groups);
                            else                    StreamOutput<384, 112, 32, -3, false, 6>(p, gated, id, groups);
                        }
                    } else if (streamStep == 16) {
                        if (headDelta == -16) {
                            if (p.rows <= 16)       StreamOutput<16, 224, 64, -16, false, 16, 512>(p, gated, id, groups);
                            else if (p.rows <= 256) StreamOutput<256, 224, 64, -16, false, 16>(p, gated, id, groups);
                            else                    StreamOutput<384, 112, 32, -16, false, 16>(p, gated, id, groups);
                        } else {
                            if (p.rows <= 16)       StreamOutput<16, 224, 64, 0, false, 16, 512>(p, gated, id, groups);
                            else if (p.rows <= 256) StreamOutput<256, 224, 64, 0, false, 16>(p, gated, id, groups);
                            else                    StreamOutput<384, 112, 32, 0, false, 16>(p, gated, id, groups);
                        }
                    } else if (MxQkv && headDelta == -16) {
                        if (p.rows <= 256) {
                            StreamOutput<256, 224, 64, -16>(p, gated, id, groups);
                        } else {
                            StreamOutput<384, 112, 32, -16>(p, gated, id, groups);
                        }
                    } else if (MxQkv && headDelta == 1) {
                        if (p.rows <= 256 && use224) {
                            StreamOutput<256, 224, 64, 1>(p, gated, id, groups);
                        } else if (p.rows <= 256) {
                            StreamOutput<256, 256, 64, 1>(p, gated, id, groups);
                        } else if (p.rows <= 304) {
                            StreamOutput<304, 128, 32, 1>(p, gated, id, groups);
                        } else {
                            StreamOutput<384, 128, 32, 1>(p, gated, id, groups);
                        }
                    } else if (p.rows <= 256) {
                        if (use224) {
                            StreamOutput<256, 224, 64>(p, gated, id, groups);
                        } else {
                            StreamOutput<256, 256, 64>(p, gated, id, groups);
                        }
                    } else if (p.rows <= 304) {
                        if (MxQkv && p.hidden == 7168 && groups == 32 && p.heads >= 32) {
                            StreamOutput<304, 112, 32>(p, gated, id, groups);
                        } else {
                            StreamOutput<304, 128, 32>(p, gated, id, groups);
                        }
                    } else if (MxQkv && p.hidden == 7168 && groups == 32 && p.heads >= 32) {
                        StreamOutput<384, 112, 32>(p, gated, id, groups);
                    } else {
                        StreamOutput<384, 128, 32>(p, gated, id, groups);
                    }
                } else if (!overlap && tick == waves + 1) {
                    if (p.rows > 304 && p.rows <= 384) {
                        for (uint32_t j = id; j < OutputPanels(p.hidden, 128); j += groups) {
                            MatmulToGm<128, 256, 32, 384>(gated, p.recurrence.outWeight, p.recurrence.output, 0,
                                                          j * 128, 0, j * 128, p.hidden, p.rows, width, PanelWidth(p.hidden, j * 128, 128));
                        }
                    } else if (p.rows > 256 && p.rows <= 304) {
                        for (uint32_t j = id; j < OutputPanels(p.hidden, 128); j += groups) {
                            MatmulToGm<128, 256, 32, 304>(gated, p.recurrence.outWeight, p.recurrence.output, 0,
                                                          j * 128, 0, j * 128, p.hidden, p.rows, width, PanelWidth(p.hidden, j * 128, 128));
                        }
                    } else {
                        for (uint32_t panel = id; panel < OutputPanels(p.hidden, 256); panel += groups) {
                            MatmulToGm<256, 256, 64>(gated, p.recurrence.outWeight, p.recurrence.output, 0, panel * 256,
                                                     0, panel * 256, p.hidden, p.rows, width, PanelWidth(p.hidden, panel * 256, 256));
                        }
                    }
                }
            }
            if ASCEND_IS_AIV {
                if (tick >= 1 && tick <= waves) {
                    uint32_t left = tick == 1 ? 0 : splitHeads;
                    uint32_t count = tick == 1 ? splitHeads : wave1Heads;
                    if (streamStep > 0 && tick == waves) {
                        uint32_t flagSlot = 0;
                        for (uint32_t subOff = 0; subOff < count; subOff += streamStep, ++flagSlot) {
                            uint32_t subCnt = count - subOff < streamStep ? count - subOff : streamStep;
                            ConsumeStagedProjections<128, SkippedPlanes>(
                                p, globalBase, p.rows, id, 2 * groups, left + subOff, subCnt, reuseQ, framePlanes);
                            AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(flagSlot & 1u);
                            AscendC::CrossCoreWaitFlag<0, PIPE_MTE3>(flagSlot & 1u);
                            if (!(id & 1)) {
                                AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(HeadGroupReady::kGatedReady);
                            }
                        }
                    } else {
                        ConsumeStagedProjections<128, SkippedPlanes>(
                            p, globalBase, p.rows, id, 2 * groups, left, count, reuseQ, framePlanes);
                    }
                }
            }
            if (!(streamStep > 0 && tick == waves)) {
                if constexpr (MxQkv) {
                    if (overlap && tick == waves) {
                        if ASCEND_IS_AIV {
                            AscendC::SyncAll<false>();
                        }
                    } else {
                        // Symmetric hardware FFTS+ all-AIC <-> all-AIV barrier (zero GM atomic SyncAll)
                        if ASCEND_IS_AIC {
                            AscendC::CrossCoreSetFlag<0, PIPE_FIX>(13u);
                            AscendC::CrossCoreWaitFlag<0, PIPE_FIX>(13u);
                            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(14u);
                            AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(11u);
                        }
                        if ASCEND_IS_AIV {
                            AscendC::CrossCoreSetFlag<0, PIPE_MTE3>(10u);
                            AscendC::CrossCoreWaitFlag<0, PIPE_MTE3>(10u);
                            if (!(id & 1u)) {
                                AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(11u);
                            }
                            AscendC::CrossCoreWaitFlag<2, PIPE_MTE2>(14u);
                        }
                    }
                } else {
                    if ASCEND_IS_AIV {
                        AscendC::SyncAll<false>();
                    }
                    if ASCEND_IS_AIC {
                        if (!overlap || tick != waves) {
                            AscendC::SyncAll<false>();
                        }
                    }
                }
            }
        }
    }
    CATLASS_DEVICE uint32_t T01FrameCapacity(uint32_t heads)
    {
        const uint64_t width = uint64_t(heads) * kHeadDim, beta = (uint64_t(heads) + 15) / 16 * 16;
        const uint64_t bytes = 32768 + 656 * (6 * width + beta);
        return bytes / (2 * (128 + 5 * width + beta)) / 16 * 16;
    }
    CATLASS_DEVICE bool TryRunSequenceFrames(const Params &p, uint32_t id, uint32_t groups)
    {
        const uint64_t width = uint64_t(p.heads) * kHeadDim;
        const uint64_t betaStride = (uint64_t(p.heads) + 15) / 16 * 16;
        // A complete frame reuses Q for its gated result after each sequence/head reads Q.
        // Include BF16 decay-A, the five projection planes, and the padded beta columns.
        const uint64_t bytes = 32768 + uint64_t(p.heads) * 98304;
        const uint64_t planeColumns = 5 * width + betaStride;
        const uint32_t workspaceRows = SpansTile ? bytes / (2 * (128 + planeColumns)) / 16 * 16 :
                                                  T01FrameCapacity(p.heads);
        uint32_t capacity = workspaceRows;
        bool borrowOutput = false, compact = false;
        const auto &a = p.recurrence;
        Recurrence rec;
        if constexpr (SpansTile) {
            uint32_t longest = a.sequence;
            if (a.plan) {
                longest = reinterpret_cast<__gm__ const int32_t *>(a.plan)[1];
            } else if (!a.sequence) {
                for (uint32_t b = 0; b < a.batch; ++b) {
                    const uint32_t length = rec.prefix(a, b + 1) - rec.prefix(a, b);
                    longest = length > longest ? length : longest;
                }
            }
            if constexpr (MxQkv) {
                // QKV lives outside this frame. Use three planes for gated, decay and gate.
                const uint32_t packedRows = bytes / (2 * (128 + 3 * width + betaStride)) / 16 * 16;
                // Repeated frames must offer at least one independent request/head task per Cube group in each wave.
                const bool enoughWork = longest && uint64_t(packedRows / longest) * (p.heads / 2) >= groups;
                compact = p.rows > workspaceRows && uint64_t(longest) * 2 <= p.rows &&
                          (p.rows <= packedRows || enoughWork);
                if (compact) {
                    capacity = packedRows;
                }
            }
            if (!compact && longest > workspaceRows / 4) {
                // A frame keeps gated and decay-A in workspace. Its future output can hold the six projection planes.
                // Account for 16-row projection padding. A shorter tail can always use the original workspace.
                if (a.output == p.hiddenStates ||
                    planeColumns * (workspaceRows + 15) > p.hidden * uint64_t(workspaceRows)) {
                    return false;
                }
                const uint32_t available = bytes / (2 * (128 + width)) / 16 * 16;
                capacity = available < 256 ? available : 256;
                // Each Vector task owns one sequence and one head in the current projection wave.
                const uint32_t sequencesPerFrame = capacity / longest;
                if (capacity <= workspaceRows || sequencesPerFrame < 4 || sequencesPerFrame * (p.heads / 2) < groups) {
                    return false;
                }
                borrowOutput = true;
            }
        }
        for (uint32_t first = 0; first < p.rows;) {
            uint32_t rows = p.rows - first;
            if (rows > capacity) {
                if constexpr (SpansTile) {
                    rows = rec.prefix(a, rec.owner(a, first + capacity)) - first;
                } else {
                    rows = capacity / kGlobalRows * kGlobalRows;
                }
            }
            const uint32_t padded = (rows + 15) / 16 * 16;
            Params frame = p;
            frame.hiddenStates = p.hiddenStates + uint64_t(first) * p.hidden * sizeof(Bf);
            frame.recurrence.output = a.output + uint64_t(first) * p.hidden * sizeof(Bf);
            frame.rows = rows;
            frame.recurrence.staged = 3;
            frame.firstWaveReady = first == 0 && p.firstWaveReady;
            Waves single{rows, padded, padded, 1, padded, padded};
            const bool planesFit = uint64_t(padded) * planeColumns <= uint64_t(rows) * p.hidden;
            if constexpr (MxQkv && SpansTile) {
                if (compact) {
                    RunHeadPipeline<2>(frame, single, id, groups, false, first, true);
                    first += rows;
                    continue;
                }
            }
            RunHeadPipeline(frame, single, id, groups, false, first, true,
                            borrowOutput && planesFit ? frame.recurrence.output : nullptr);
            first += rows;
        }
        return true;
    }
    CATLASS_DEVICE void RunDoubleBuffered(const Params &p)
    {
        uint32_t id = AscendC::GetBlockIdx(), groups = AscendC::GetBlockNum();
        constexpr uint32_t firstKind = MxQkv ? 3 : 0;
        uint32_t span = p.recurrence.staged == 3 ? 128 : 64;
        auto shape = PlanWaves(p.rows);
        if (MxQkv && p.coScheduleWaves > 0) {
            const uint32_t padded = (p.rows + 15) / 16 * 16;
            Waves single{p.rows, padded, padded, 1, padded, 0};
            RunHeadPipeline<2>(p, single, id, groups, false, 0, true, p.decayRing);
            return;
        }
        if (useDecayGemv(p.rows, p.hidden) && !(MxQkv && p.firstWaveReady)) {
            if ASCEND_IS_AIV {
                shortDecayA(resource_, p.hiddenStates, p.decayAWeight, p.decayRing, p.rows, id, 2 * groups, p.hidden);
            }
            AscendC::SyncAll<false>();
        }
        if (MxQkv && p.firstWaveReady && p.recurrence.staged == 3 && p.heads >= 2 && p.heads <= 6 &&
            p.rows >= kSliceRows && p.rows <= 384) {
            const uint32_t padded = (p.rows + 15) / 16 * 16;
            Waves single{p.rows, padded, padded, 1, padded, 0};
            RunHeadPipeline<2>(p, single, id, groups, false, 0, true, p.decayRing);
            return;
        }
        const uint32_t effBatch = p.activeBatch ? p.activeBatch : p.recurrence.batch;
        if (p.recurrence.staged == 3 && p.heads >= 2 && p.rows > 256 &&
            (MxQkv ? (p.rows <= T01FrameCapacity(p.heads)) :
                     (uint64_t(p.rows) <= uint64_t(effBatch) * 4))) {
            TryRunSequenceFrames(p, id, groups);
            return;
        }
        if (p.recurrence.staged == 3 && shape.count == 1 && p.heads >= 2) {
            RunHeadPipeline(p, shape, id, groups, useDecayGemv(p.rows, p.hidden));
            return;
        }
        if constexpr (!MxQkv) {
        uint32_t tiles = span == 128 ? shape.count : (p.rows - 1) / span + 1, width = p.heads * 128,
                 betaStride = (p.heads + 15) / 16 * 16;
        uint32_t storageRows = span == 128 ? shape.storageRows : 128;
        uint32_t firstCap = span == 128 ? shape.firstCapacity : 64;
        GM_ADDR gated = p.decayRing + (span == 128 ? shape.decayRows : span) * 256;
        GM_ADDR scratch = gated + uint64_t(storageRows) * width * 2;
        uint64_t slotBytes = uint64_t(firstCap) * 2 * (5 * uint64_t(width) + betaStride);
        // The two projection slabs and the two gated slabs have independent consumers.
        for (uint32_t tick = 0; tick < tiles + 2; ++tick) {
            if ASCEND_IS_AIC {
                if (tick < tiles) {
                    uint32_t first = span == 128 ? shape.offset(tick) : span * tick;
                    uint32_t limit = span == 128 && !tick ? shape.firstRows : span,
                             m = p.rows - first < limit ? p.rows - first : limit;
                    uint32_t planeRows = tick % 2 ? storageRows - firstCap : firstCap;
                    GM_ADDR planes = scratch + (tick % 2) * slotBytes;
                    // Shared decay-A and the independent input projections share one dispatch.
                    // Assign equal numbers of aligned output columns to resident Cube cores.
                    const uint64_t wideColumns = uint64_t(4 - firstKind) * width;
                    const uint64_t betaBase = wideColumns + 128;
                    const uint64_t total = betaBase + p.heads, blocks = (total + 15) / 16;
                    uint64_t cursor = (blocks * id / groups) * 16, stop = (blocks * (id + 1) / groups) * 16;
                    if (stop > total) {
                        stop = total;
                    }
                    while (cursor < stop) {
                        uint32_t kind = cursor < wideColumns ? firstKind + cursor / width : (cursor < betaBase ? 4 : 5);
                        uint64_t start =
                            kind < 4 ? uint64_t(kind - firstKind) * width : (kind == 4 ? wideColumns : betaBase);
                        uint32_t stride = kind < 4 ? width : (kind == 4 ? 128 : betaStride);
                        uint32_t physical = kind == 5 ? p.heads : stride;
                        uint32_t col = cursor - start;
                        uint64_t n = stop - cursor;
                        if (n > physical - col) {
                            n = physical - col;
                        }
                        if (n > 160) {
                            n = 160;
                        }
                        if (kind == 4 && useDecayGemv(p.rows, p.hidden)) {
                            cursor += n;
                            continue;
                        }
                        GM_ADDR weight = kind < 3 ?
                                             p.qkvWeight :
                                             (kind == 3 ? p.gateWeight : (kind == 4 ? p.decayAWeight : p.betaWeight));
                        uint32_t weightCol = kind < 3 ? kind * width + col : col;
                        GM_ADDR dest =
                            kind == 4 ? p.decayRing : planes + uint64_t(kind == 3 ? 4 : kind) * planeRows * width * 2;
                        MatmulToGm<160, 256, 64>(p.hiddenStates, weight, dest, first, weightCol, 0, col, stride, m,
                                                 p.hidden, n);
                        cursor += n;
                    }
                    // Only Cube workers consume decay-A. The following loads are issued by MTE2.
                    AscendC::CrossCoreSetFlag<0, PIPE_FIX>(Catlass::Arch::AIC_INTER_BLOCK_BARRIER);
                    AscendC::CrossCoreWaitFlag<0, PIPE_MTE2>(Catlass::Arch::AIC_INTER_BLOCK_BARRIER);
                    for (uint32_t h = id; h < p.heads; h += groups) {
                        MatmulToGm(p.decayRing, p.decayBWeight, planes + uint64_t(3) * planeRows * width * 2, 0,
                                   h * 128, 0, h * 128, width, m, 128);
                    }
                }
                if (tick >= 2) {
                    uint32_t tile = tick - 2, first = span == 128 ? shape.offset(tile) : tile * span;
                    uint32_t limit = span == 128 && !tile ? shape.firstRows : span,
                             m = p.rows - first < limit ? p.rows - first : limit;
                    GM_ADDR ready = gated + uint64_t(tile % 2) * firstCap * width * 2;
                    for (uint32_t panel = id; panel < OutputPanels(p.hidden, 256); panel += groups) {
                        MatmulToGm<256, 256, 64>(ready, p.recurrence.outWeight, p.recurrence.output, 0, panel * 256,
                                                 first, panel * 256, p.hidden, m, width, PanelWidth(p.hidden, panel * 256, 256));
                    }
                }
            }
            if ASCEND_IS_AIV {
                if (tick >= 1 && tick <= tiles) {
                    uint32_t tile = tick - 1, first = span == 128 ? shape.offset(tile) : tile * span;
                    uint32_t limit = span == 128 && !tile ? shape.firstRows : span,
                             m = p.rows - first < limit ? p.rows - first : limit;
                    ConsumeStagedProjections(p, first, m, id, 2 * groups);
                }
            }
            AscendC::SyncAll<false>();
        }
        }
    }
    template <int TileN, int L1K, int L0K, int TileM>
    __aicore__ __attribute__((noinline)) void MatmulPlainToGm(GM_ADDR input, GM_ADDR weight, GM_ADDR out,
                                                              uint32_t xRow, uint32_t wCol, uint32_t outRow,
                                                              uint32_t outCol, uint32_t stride, uint32_t m,
                                                              uint32_t k, uint32_t n, bool oneUseWeight)
    {
        AscendC::GlobalTensor<Bf> a, w, c;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(input) + uint64_t(xRow) * k);
        w.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(weight) + uint64_t(wCol) * k);
        c.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(out) + uint64_t(outRow) * stride);
        if constexpr (MxQkv) {
            const bool largeHeadWeight = stride > 6 * kHeadDim;
            if (oneUseWeight && largeHeadWeight && m <= TileM) {
                w.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
        } else {
            w.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        auto x = tla::MakeTensor(a, tla::MakeLayout<Bf, Row>(m, k), Catlass::Arch::PositionGM{});
        auto wt = tla::MakeTensor(w, tla::MakeLayout<Bf, Col>(k, n), Catlass::Arch::PositionGM{});
        auto base = tla::MakeTensor(c, tla::MakeLayout<Bf, Row>(m, stride), Catlass::Arch::PositionGM{});
        using Mmad = Catlass::Gemm::Tile::TileMmadTla<Arch, Bf, typename OutputCopy::LayoutTagL1A>;
        using Op =
            Catlass::Gemm::Block::BlockMmadTla<Policy, tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<L1K>>,
                                               tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<L0K>>, Bf, Bf, Bf,
                                               void, OutputCopy, Mmad>;
        Op op(resource_);
        for (uint32_t first = 0; first < m; first += TileM) {
            uint32_t active = m - first < TileM ? m - first : TileM;
            auto slab = GetTile(x, tla::MakeCoord(first, 0), tla::MakeShape(active, k));
            auto result = GetTile(base, tla::MakeCoord(first, outCol), tla::MakeShape(active, n));
            op(slab, wt, result, Catlass::GemmCoord(active, n, k));
        }
    }

    template <int TileN = 128, int L1K = 256, int L0K = 64, int TileM = 256, bool Stream = false,
              int32_t HeadDelta = 0, bool Grouped = false, uint32_t StreamGroupHeads = 0>
    CATLASS_DEVICE void MatmulToGm(GM_ADDR input, GM_ADDR weight, GM_ADDR out, uint32_t xRow, uint32_t wCol,
                                   uint32_t outRow, uint32_t outCol, uint32_t stride, uint32_t m, uint32_t k,
                                   uint32_t n = 128, bool oneUseWeight = false)
    {
        constexpr bool keepInlineForMx =
            MxQkv && ((TileN == 128 && L1K == 256 && L0K == 64 && TileM == 256) ||
                      (TileN == 128 && L1K == 256 && L0K == 32 && TileM == 384) ||
                      (TileN == 128 && L1K == 128 && L0K == 32 && TileM == 384) ||
                      (TileN == 128 && L1K == 512 && L0K == 128 && TileM == 128) ||
                      (TileN == 96 && L1K == 384 && L0K == 96 && TileM == 160));
        if constexpr (!Stream && !keepInlineForMx) {
            MatmulPlainToGm<TileN, L1K, L0K, TileM>(input, weight, out, xRow, wCol, outRow, outCol, stride, m, k, n,
                                                    oneUseWeight);
            return;
        }
        AscendC::GlobalTensor<Bf> a, w, c;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(input) + uint64_t(xRow) * k);
        w.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(weight) + uint64_t(wCol) * k);
        c.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(out) + uint64_t(outRow) * stride);
        if constexpr (MxQkv) {
            // Conditional L2 Cache Hint: keep CACHE_MODE_NORMAL for N <= 6 and whenever mGroups > 1 (oneUseWeight == false);
            // keep CACHE_MODE_DISABLE for one-use weights with N > 6 (including N = 96 untouched).
            const bool largeHeadWeight = Stream ? (k > 6 * kHeadDim) : (stride > 6 * kHeadDim);
            if ((Stream || oneUseWeight) && largeHeadWeight && m <= TileM) {
                w.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
        } else {
            // Each core reads its own weight columns once: streaming data must not evict the
            // reused hidden_states tile from L2.
            w.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        auto x = tla::MakeTensor(a, tla::MakeLayout<Bf, Row>(m, k), Catlass::Arch::PositionGM{});
        auto wt = tla::MakeTensor(w, tla::MakeLayout<Bf, Col>(k, n), Catlass::Arch::PositionGM{});
        auto base = tla::MakeTensor(c, tla::MakeLayout<Bf, Row>(m, stride), Catlass::Arch::PositionGM{});
        using GmCopy = std::conditional_t<Stream, StreamingOutputCopy<HeadDelta, L1K, Grouped, StreamGroupHeads>, OutputCopy>;
        using Mmad = Catlass::Gemm::Tile::TileMmadTla<Arch, Bf, typename GmCopy::LayoutTagL1A>;
        using Op =
            Catlass::Gemm::Block::BlockMmadTla<Policy, tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<L1K>>,
                                               tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<L0K>>, Bf, Bf, Bf,
                                               void, GmCopy, Mmad>;
        Op op(resource_);
        for (uint32_t first = 0; first < m; first += TileM) {
            uint32_t active = m - first < TileM ? m - first : TileM;
            auto slab = GetTile(x, tla::MakeCoord(first, 0), tla::MakeShape(active, k));
            auto result = GetTile(base, tla::MakeCoord(first, outCol), tla::MakeShape(active, n));
            op(slab, wt, result, Catlass::GemmCoord(active, n, k));
        }
    }
    CATLASS_DEVICE uint32_t FindSequenceCut(Params const &p, uint32_t first, uint32_t tileEnd, uint32_t cut)
    {
        if (cut >= tileEnd) {
            return tileEnd;
        }
        const auto &a = p.recurrence;
        uint32_t target = first + cut;
        if (a.sequence) {
            uint64_t boundary = (uint64_t(target) + a.sequence - 1) / a.sequence * a.sequence;
            return boundary - first < tileEnd ? boundary - first : tileEnd;
        }
        Recurrence rec;
        const uint32_t seq = rec.owner(a, target);
        const uint32_t start = rec.prefix(a, seq);
        const uint32_t boundary = start == target ? start : rec.prefix(a, seq + 1);
        return boundary - first < tileEnd ? boundary - first : tileEnd;
    }
    CATLASS_DEVICE void StoreTile(GM_ADDR output, uint32_t row, uint32_t col, uint32_t stride, uint32_t m, uint32_t n,
                                  AscendC::LocalTensor<Bf> buffer)
    {
        AscendC::GlobalTensor<Bf> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Bf *>(output) + uint64_t(row) * stride);
        auto full = tla::MakeTensor(gm, tla::MakeLayout<Bf, Row>(m, stride), Catlass::Arch::PositionGM{});
        auto dest = GetTile(full, tla::MakeCoord(0, col), tla::MakeShape(m, n));
        auto ub = tla::MakeTensor(buffer, tla::MakeLayout<Bf, Row>(m, (n + 15) / 16 * 16), Catlass::Arch::PositionUB{});
        ObserveProjection observe;
        observe(dest, ub);
    }
    CATLASS_DEVICE void NotifyFree(uint32_t i)
    {
        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(kFreeSlotFlagBase + i);
    }
    CATLASS_DEVICE void WaitFree(uint32_t i)
    {
        AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(kFreeSlotFlagBase + i);
    }
    CATLASS_DEVICE void NotifyReady(uint32_t i)
    {
        AscendC::CrossCoreSetFlag<4, PIPE_FIX>(kReadySlotFlagBase + i);
    }
    CATLASS_DEVICE void WaitReady(uint32_t i)
    {
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(kReadySlotFlagBase + i);
    }
    CATLASS_DEVICE void PublishFreeSlots()
    {
        NotifyFree(0);
        NotifyFree(1);
    }
    CATLASS_DEVICE void SyncCores()
    {
        if ASCEND_IS_AIC {
            WaitFree(0);
            WaitFree(1);
            // Every resident Cube participates after its paired AIV completed its GM writes.
            Catlass::Arch::CrossCoreBarrier<0, PIPE_FIX>();
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(6);
        }
        if ASCEND_IS_AIV {
            // A new tile reads its predecessor's conv history and carry through MTE2.
            // Delay both these reads and the MTE3 free credit until the grid handoff.
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE2>(6);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            PublishFreeSlots();
        }
    }
};
} // namespace kda
