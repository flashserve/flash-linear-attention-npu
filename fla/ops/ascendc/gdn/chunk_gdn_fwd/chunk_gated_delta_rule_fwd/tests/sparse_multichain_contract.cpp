#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_host/op_tiling/arch35/chunk_64_sparse/chunk_gated_delta_rule_fwd_sparse_tiling.h"

#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/arch35/chunk_64_sparse/sparse_fused_tiling.h"
#ifndef __aicore__
#define __aicore__
#endif
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/arch35/chunk_64_sparse/sparse_state_layout.h"

#include <cassert>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace {

void CheckDeferredExportSchedules(uint32_t chunks)
{
    bool gateArmed[3]{false, false, false};
    auto issueGate = [&](uint32_t chunk) {
        const uint32_t slot = chunk % 3;
        // IssueGateInputs consumes a pending release before reuse.
        gateArmed[slot] = false;
    };
    auto exportGate = [&](uint32_t chunk) {
        const uint32_t slot = chunk % 3;
        // ArmGateExportRelease never permits consecutive sets.
        assert(!gateArmed[slot]);
        gateArmed[slot] = true;
    };
    if (chunks > 0) {
        issueGate(0);
        if (chunks > 1) {
            issueGate(1);
        }
        exportGate(0);
    }
    bool hArmed = false;
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) {
            exportGate(chunk + 1);
            if (chunk + 2 < chunks) {
                issueGate(chunk + 2);
            }
        }
        for (uint32_t half = 0; half < 2; ++half) {
            // The next conversion waits the previous h generation first.
            if (hArmed) {
                hArmed = false;
            }
            hArmed = true;
        }
    }
    assert(hArmed == (chunks > 0));
    for (bool armed : gateArmed) {
        assert(!armed || chunks > 0);
    }
    // EndChain drains every gate slot and the h staging release.
    for (bool &armed : gateArmed) {
        armed = false;
    }
    hArmed = false;
    for (const bool armed : gateArmed) {
        assert(!armed);
    }
    assert(!hArmed);
}

enum class TailPublishMode {
    kMissing,
    kPrepare,
    kAfterWu,
};

bool CheckTailTReadySchedule(uint32_t chunks, uint32_t tailRows, TailPublishMode mode)
{
    assert(chunks > 0 && tailRows > 0 && tailRows <= 64);
    if (tailRows == 64) {
        return true;
    }
    const uint32_t tail = chunks - 1;
    uint32_t publishedHalves = 0;
    bool aicConsumed = false;
    auto publishBothAivs = [&]() { publishedHalves = 2; };

    // Chunk zero is prepared by the prologue. Later tails must be published by
    // the preceding chunk's RunAivPrepare, before either side enters AfterWu.
    if (tail == 0 && mode != TailPublishMode::kMissing) {
        publishBothAivs();
    }
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        if (mode == TailPublishMode::kPrepare && chunk + 1 == tail) {
            publishBothAivs();
        }
        if ((chunk & 1U) == 0U) {
            for (uint32_t lane = 0; lane < 2 && chunk + lane < chunks; ++lane) {
                if (chunk + lane != tail) {
                    continue;
                }
                // RunCubePrepare needs both halves before the paired LoadT.
                // A missing publication blocks forever. Publishing an odd tail
                // in AfterWu is also too late: current P/D/O are produced only
                // after this wait, while the AIV publishes after consuming them.
                if (publishedHalves != 2 || aicConsumed) {
                    return false;
                }
                aicConsumed = true;
            }
        }
        if (mode == TailPublishMode::kAfterWu && chunk + 1 == tail) {
            publishBothAivs();
        }
    }
    return aicConsumed;
}

void CheckChainAssignment(uint32_t chains, uint32_t launchGroups)
{
    const uint32_t pairs = launchGroups / 2;
    std::vector<uint32_t> visits(chains, 0);
    uint32_t idlePairs = 0;
    for (uint32_t base = 0; base < chains; base += pairs) {
        for (uint32_t slot = 0; slot < pairs; ++slot) {
            const uint32_t chain = base + slot;
            if (chain < chains) {
                ++visits[chain];
            } else {
                ++idlePairs;
            }
        }
    }
    for (const uint32_t count : visits) {
        assert(count == 1);
    }
    const uint32_t passes = (chains + pairs - 1) / pairs;
    assert(idlePairs == passes * pairs - chains);
}

void CheckStateVFirstLoadContract()
{
    using GdnChunk64Sparse::MakeStateVFirstLoadParams;
    constexpr uint32_t rows = 128;
    constexpr uint32_t cols = 128;
    constexpr uint32_t validRows = 64;
    constexpr uint32_t fractalRows = 16;

    for (uint32_t half = 0; half < 2; ++half) {
        const auto params = MakeStateVFirstLoadParams(half * validRows, rows, validRows, cols);
        assert(params.mStartPosition == half * 4);
        assert(params.kStartPosition == 0);
        assert(params.mStep == 4);
        assert(params.kStep == 8);
        assert(params.srcStride == 8);
        assert(params.dstStride == 4);
        assert(!params.ifTranspose);

        // Reproduce the documented NZ start-fractal calculation. Each selected
        // 16x16 fractal must belong to this V-row half and cover every K panel
        // exactly once; the old K-panel-offset mapping cannot satisfy this.
        uint32_t covered[rows * cols]{};
        for (uint32_t m = params.mStartPosition; m < params.mStartPosition + params.mStep; ++m) {
            for (uint32_t k = params.kStartPosition; k < params.kStartPosition + params.kStep; ++k) {
                const uint32_t fractal = k * params.srcStride + m;
                assert(fractal < (rows / fractalRows) * (cols / fractalRows));
                const uint32_t rowBegin = (fractal % (rows / fractalRows)) * fractalRows;
                const uint32_t colBegin = (fractal / (rows / fractalRows)) * fractalRows;
                assert(rowBegin >= half * validRows && rowBegin < (half + 1) * validRows);
                for (uint32_t row = rowBegin; row < rowBegin + fractalRows; ++row) {
                    for (uint32_t col = colBegin; col < colBegin + fractalRows; ++col) {
                        ++covered[row * cols + col];
                    }
                }
            }
        }
        for (uint32_t row = half * validRows; row < (half + 1) * validRows; ++row) {
            for (uint32_t col = 0; col < cols; ++col) {
                assert(covered[row * cols + col] == 1);
            }
        }
    }
}

} // namespace

int main()
{
    using namespace optiling;
    static_assert(std::is_standard_layout<GdnChunk64Sparse::FusedTilingData>::value);
    static_assert(std::is_trivially_copyable<GdnChunk64Sparse::FusedTilingData>::value);
    static_assert(sizeof(GdnChunk64Sparse::FusedTilingData) % sizeof(uint64_t) == 0);
    CheckStateVFirstLoadContract();

    ChunkGatedDeltaRuleFwdPipelinePlan exact{};
    assert(BuildChunkGatedDeltaRuleFwdPipelinePlan(2, 4, 130, 2, 6, false, 16, 512, &exact));
    assert(exact.chainCount == 8 && exact.launchGroups == 16 && exact.maxChunks == 3);

    ChunkGatedDeltaRuleFwdPipelinePlan narrow{};
    assert(BuildChunkGatedDeltaRuleFwdPipelinePlan(1, 4, 130, 1, 6, false, 16, 512, &narrow));
    assert(narrow.chainCount == 4 && narrow.launchGroups == 8);

    ChunkGatedDeltaRuleFwdPipelinePlan single{};
    assert(BuildChunkGatedDeltaRuleFwdPipelinePlan(1, 1, 8192, 1, 128, false, 16, 512, &single));
    assert(single.chainCount == 1 && single.launchGroups == 2 && single.maxChunks == 128);

    ChunkGatedDeltaRuleFwdPipelinePlan tiled{};
    assert(BuildChunkGatedDeltaRuleFwdPipelinePlan(3, 4, 130, 3, 6, false, 16, 512, &tiled));
    assert(tiled.chainCount == 12 && tiled.launchGroups == 16);

    ChunkGatedDeltaRuleFwdPipelinePlan over{};
    assert(BuildChunkGatedDeltaRuleFwdPipelinePlan(5, 4, 130, 5, 6, false, 16, 512, &over));
    assert(over.chainCount == 20 && over.launchGroups == 16);

    ChunkGatedDeltaRuleFwdPipelinePlan oddCores{};
    assert(BuildChunkGatedDeltaRuleFwdPipelinePlan(3, 4, 130, 3, 6, false, 15, 512, &oddCores));
    assert(oddCores.chainCount == 12 && oddCores.launchGroups == 14);

    ChunkGatedDeltaRuleFwdPipelinePlan varlen{};
    assert(BuildChunkGatedDeltaRuleFwdPipelinePlan(1, 4, 0, 3, 5, true, 16, 512, &varlen));
    assert(varlen.chainCount == 12 && varlen.launchGroups == 16 && varlen.maxChunks == 5);

    ChunkGatedDeltaRuleFwdPipelinePlan rejected{};
    assert(!BuildChunkGatedDeltaRuleFwdPipelinePlan(3, 4, 130, 3, 6, false, 1, 512, &rejected));
    assert(!BuildChunkGatedDeltaRuleFwdPipelinePlan(2, 4, 130, 2, 6, false, 16, 0, &rejected));
    assert(!BuildChunkGatedDeltaRuleFwdPipelinePlan(2, 4, 130, 2, 6, false, 16, 512, nullptr));
    assert(!BuildChunkGatedDeltaRuleFwdPipelinePlan(0, 4, 130, 0, 6, false, 16, 512, &rejected));
    assert(!BuildChunkGatedDeltaRuleFwdPipelinePlan(2, 0, 130, 2, 6, false, 16, 512, &rejected));
    assert(!BuildChunkGatedDeltaRuleFwdPipelinePlan(1, 4, 0, 3, 0, true, 16, 512, &rejected));

    for (uint32_t chains = 1; chains <= 65; ++chains) {
        const uint32_t launchChains = chains < 8 ? chains : 8;
        CheckChainAssignment(chains, 2 * launchChains);
    }
    for (uint32_t chunks = 0; chunks <= 64; ++chunks) {
        CheckDeferredExportSchedules(chunks);
    }
    for (uint32_t chunks = 1; chunks <= 64; ++chunks) {
        for (uint32_t tailRows : {1U, 31U, 32U, 33U, 63U, 64U}) {
            assert(CheckTailTReadySchedule(chunks, tailRows, TailPublishMode::kPrepare));
            if (chunks > 1 && tailRows < 64) {
                // The historical prologue-only implementation loses every
                // later tail, regardless of its parity.
                assert(!CheckTailTReadySchedule(chunks, tailRows, TailPublishMode::kMissing));
                const uint32_t tail = chunks - 1;
                if ((tail & 1U) != 0U) {
                    // An odd tail published in AfterWu deadlocks with the
                    // paired AIC load in the same iteration.
                    assert(!CheckTailTReadySchedule(chunks, tailRows, TailPublishMode::kAfterWu));
                } else {
                    // An even tail may legally be published by the preceding
                    // odd iteration's AfterWu; it is not the deadlock case.
                    assert(CheckTailTReadySchedule(chunks, tailRows, TailPublishMode::kAfterWu));
                }
            }
        }
    }
    return 0;
}
