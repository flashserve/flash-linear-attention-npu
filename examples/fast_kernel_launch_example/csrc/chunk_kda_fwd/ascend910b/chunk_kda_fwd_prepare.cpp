#define KDA_DIRECT_ARCH22
#include "../chunk_kda_fwd_prepare.cpp"

namespace ascend_ops::ChunkKdaFwdDirect {

void LaunchPrepare(const LaunchPlan &plan, aclrtStream stream)
{
    // A2 takes beta mode, exponent domain and output mode from runtime tiling.
    if (plan.prepare.tiling.normMode == CHUNK_KDA_FWD_PREPARE_NORM_L2) {
        return LaunchPrepareVariant<1, 0, true>(plan, stream);
    }
    LaunchPrepareVariant<0, 0, true>(plan, stream);
}

} // namespace ascend_ops::ChunkKdaFwdDirect
