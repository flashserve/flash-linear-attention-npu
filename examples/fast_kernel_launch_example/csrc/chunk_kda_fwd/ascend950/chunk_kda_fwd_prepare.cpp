#include "../chunk_kda_fwd_launch.h"

namespace ascend_ops::ChunkKdaFwdDirect {

void LaunchPrepare(const LaunchPlan &plan, aclrtStream stream)
{
    using Launcher = void (*)(const LaunchPlan &, aclrtStream);
    static constexpr Launcher variants[2][3][2] = {
        {{LaunchPrepareVariant<0, 0, false>, LaunchPrepareVariant<0, 0, true>},
         {LaunchPrepareVariant<0, 1, false>, LaunchPrepareVariant<0, 1, true>},
         {LaunchPrepareVariant<0, 2, false>, LaunchPrepareVariant<0, 2, true>}},
        {{LaunchPrepareVariant<1, 0, false>, LaunchPrepareVariant<1, 0, true>},
         {LaunchPrepareVariant<1, 1, false>, LaunchPrepareVariant<1, 1, true>},
         {LaunchPrepareVariant<1, 2, false>, LaunchPrepareVariant<1, 2, true>}},
    };
    const auto &t = plan.prepare.tiling;
    variants[t.normMode][t.betaMode][t.useExp2](plan, stream);
}

} // namespace ascend_ops::ChunkKdaFwdDirect
