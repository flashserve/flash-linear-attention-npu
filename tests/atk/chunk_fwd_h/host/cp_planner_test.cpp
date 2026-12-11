#include <cassert>
#include <iostream>
#include "chunk_fwd_h_cp_planner.h"

int main()
{
    using namespace chunk_fwd_h_t01;
    uint32_t checks = 0;
    for (uint32_t aic : {8, 14, 20, 24, 28, 32}) {
        for (uint32_t heads = 1; heads <= 8; ++heads) {
            for (uint64_t chunks : {1, 7, 8, 15, 16, 17, 31, 32, 63, 64, 79, 80, 127, 128, 176, 257}) {
                const auto plan = PlanWave(7, 7 + chunks * 64 - 1, 3, 0, heads, aic);
                assert(plan.boundary[0] == 0 && plan.boundary[plan.segments] == chunks);
                assert(plan.workspace.total <= 200000000);
                for (uint32_t segment = 0; segment < plan.segments; ++segment) {
                    assert(plan.boundary[segment + 1] > plan.boundary[segment]);
                }
                if (plan.segments > 1) {
                    const uint32_t groups = plan.segments - 1;
                    for (uint32_t group = 0; group < groups; ++group) {
                        const uint32_t segment = group + 1;
                        const uint32_t summaryGroup = segment == groups ? 0 : segment;
                        assert(GDN::FwdHCpGroupCores(group, groups, heads, plan.replayBlocks, true) ==
                               GDN::FwdHCpGroupCores(summaryGroup, groups, heads, plan.scanBlocks, false));
                    }
                    for (bool replay : {false, true}) {
                        uint32_t cores = 0;
                        for (uint32_t group = 0; group < groups; ++group) {
                            const uint32_t groupCores = GDN::FwdHCpGroupCores(
                                group, groups, heads, plan.scanBlocks, replay);
                            assert(groupCores > 0 && groupCores <= heads);
                            assert(2 * groupCores >= heads);
                            cores += groupCores;
                        }
                        assert(cores == plan.scanBlocks && plan.scanBlocks <= aic);
                    }
                }
                ++checks;
            }
        }
    }
    assert(UseCp(1, 14, 28) && !UseCp(1, 15, 28));
    assert(UseCp(2, 7, 28) && !UseCp(3, 5, 28));
    for (uint32_t aic : {28, 32}) {
        const auto plan = PlanWave(0, 11264, 0, 0, 8, aic);
        std::cout << "model AIC=" << aic << " S=" << plan.segments << " boundary=";
        for (uint32_t segment = 0; segment <= plan.segments; ++segment) {
            std::cout << plan.boundary[segment] << ',';
        }
        std::cout << " bytes=" << plan.workspace.total << '\n';
    }
    std::cout << "PASS " << checks << " plans\n";
}
