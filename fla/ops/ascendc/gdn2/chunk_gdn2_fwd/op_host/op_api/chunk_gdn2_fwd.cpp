// SPDX-License-Identifier: BSD-3-Clause
#include "op_common/log/log.h"
#include "chunk_gdn2_fwd.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
using namespace op;
namespace l0op {
OP_TYPE_REGISTER(ChunkGdn2Fwd);
aclnnStatus ChunkGdn2Fwd(const Gdn2Args &x, aclOpExecutor *executor)
{
    L0_DFX(ChunkGdn2Fwd, x.q, x.k, x.v, x.g, x.b, x.w, x.initial, x.alpha, x.bias, x.cu, x.flags, x.chunk, x.scale,
           x.lower, x.out, x.final, x.history, x.cache);
    return ADD_TO_LAUNCHER_LIST_AICORE(
        ChunkGdn2Fwd, OP_INPUT(x.q, x.k, x.v, x.g, x.b, x.w, x.initial, x.alpha, x.bias, x.cu),
        OP_OUTPUT(x.out, x.final, x.history, x.cache), OP_ATTR(x.flags, x.chunk, x.scale, x.lower));
}
} // namespace l0op
