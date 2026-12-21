// SPDX-License-Identifier: BSD-3-Clause
#include "op_common/log/log.h"
#include "aclnn_chunk_gdn2_fwd.h"
#include "chunk_gdn2_fwd.h"
#include "../../op_kernel/chunk_gdn2_fwd_tiling_data.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include <cmath>
#include <cstring>
#include <vector>
using namespace op;
namespace {
bool Matches(const aclTensor *x, DataType dt, std::initializer_list<int64_t> dims)
{
    if (!x || x->GetDataType() != dt || x->GetViewShape().GetDimNum() != dims.size())
        return false;
    size_t i = 0;
    for (auto d : dims)
        if (x->GetViewShape().GetDim(i++) != d)
            return false;
    return true;
}
bool Boundaries(const aclTensor *cu, const aclIntArray *cpu, int64_t limit, int64_t chunk, int64_t &n, int64_t &count)
{
    if (!cu)
        return !cpu;
    if (!IsContiguous(cu) || cu->GetDataType() != DataType::DT_INT64 || cu->GetViewShape().GetDimNum() != 1)
        return false;
    auto size = cu->GetViewShape().GetDim(0);
    if (size < 2 || size > UINT32_MAX || (cpu && cpu->Size() != static_cast<size_t>(size)) || !cu->GetStorageAddr())
        return false;
    n = size - 1;
    count = 0;
    // Validate the actual device mirror as well as the optional host copy.
    const auto *data = static_cast<const int64_t *>(cu->GetStorageAddr()) + cu->GetViewOffset();
    int64_t prev = 0, buf[1024];
    for (int64_t start = 0; start < size; start += 1024) {
        int64_t len = std::min<int64_t>(1024, size - start);
        if (aclrtMemcpy(buf, sizeof(buf), data + start, len * sizeof(int64_t), ACL_MEMCPY_DEVICE_TO_HOST) !=
            ACL_SUCCESS)
            return false;
        for (int64_t j = 0; j < len; ++j) {
            auto idx = start + j, x = buf[j];
            if ((idx == 0 && x != 0) || x < prev || x > limit || (cpu && (*cpu)[idx] != x))
                return false;
            count += (x - prev + chunk - 1) / chunk;
            prev = x;
        }
    }
    return true;
}
} // namespace
extern "C" aclnnStatus aclnnChunkGdn2FwdWithCacheGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g, const aclTensor *bGate,
    const aclTensor *wGate, const aclTensor *metadataOptional, const aclTensor *initialStateOptional,
    const aclTensor *aLogOptional, const aclTensor *dtBiasOptional, const aclTensor *cuSeqlensOptional,
    const aclIntArray *cuSeqlensCpuOptional, const aclTensor *sequsedOptional, double scale, bool useQkL2normInKernel,
    bool useGateInKernel, bool useBwSigmoidInKernel, bool allowNegEigval, bool hasLowerBound, double lowerBound,
    const char *layout, int64_t chunkSize, bool safeGate, bool stateVFirst, const aclTensor *out,
    const aclTensor *finalStateOutOptional, const aclTensor *chunkStatesOutOptional, const aclTensor *cacheOptional,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    using namespace Gdn2Forward;
    if (!workspaceSize || !executor || !q || !k || !v || !g || !bGate || !wGate || !out || !layout)
        return ACLNN_ERR_PARAM_NULLPTR;
    if (metadataOptional || sequsedOptional || std::strcmp(layout, "BSND") || (chunkSize != 32 && chunkSize != 64) ||
        !std::isfinite(static_cast<float>(scale)) || q->GetViewShape().GetDimNum() != 4 ||
        v->GetViewShape().GetDimNum() != 4)
        return ACLNN_ERR_PARAM_INVALID;
    auto shape = q->GetViewShape();
    int64_t B = shape.GetDim(0), S = shape.GetDim(1), H = shape.GetDim(2), K = shape.GetDim(3),
            V = v->GetViewShape().GetDim(3);
    auto D = q->GetDataType();
    if (B < 1 || S < 1 || S > UINT32_MAX || H < 1 || H > UINT32_MAX || K < 1 || K > 256 || V < 1 || V > UINT32_MAX ||
        (D != DataType::DT_FLOAT && D != DataType::DT_FLOAT16 && D != DataType::DT_BF16) ||
        !Matches(k, D, {B, S, H, K}) || !Matches(bGate, D, {B, S, H, K}) || !Matches(v, D, {B, S, H, V}) ||
        !Matches(wGate, D, {B, S, H, V}) || !Matches(out, D, {B, S, H, V}) ||
        !(Matches(g, D, {B, S, H, K}) || Matches(g, DataType::DT_FLOAT, {B, S, H, K})))
        return ACLNN_ERR_PARAM_INVALID;
    if ((!useGateInKernel && (aLogOptional || dtBiasOptional)) ||
        (useGateInKernel && !hasLowerBound && (!aLogOptional || safeGate)) ||
        (hasLowerBound && (!std::isfinite(static_cast<float>(lowerBound)) ||
                           (safeGate && useGateInKernel && !(lowerBound >= -5. && lowerBound < 0.)))) ||
        (aLogOptional && !Matches(aLogOptional, DataType::DT_FLOAT, {H})) ||
        (dtBiasOptional && !Matches(dtBiasOptional, DataType::DT_FLOAT, {H * K})))
        return ACLNN_ERR_PARAM_INVALID;
    int64_t n = B, count = (S + chunkSize - 1) / chunkSize;
    if ((cuSeqlensOptional && B != 1) || !Boundaries(cuSeqlensOptional, cuSeqlensCpuOptional, S, chunkSize, n, count))
        return ACLNN_ERR_PARAM_INVALID;
    int64_t rows = stateVFirst ? V : K, cols = stateVFirst ? K : V;
    for (auto state : {initialStateOptional, finalStateOutOptional})
        if (state && !Matches(state, DataType::DT_FLOAT, {n, H, rows, cols}))
            return ACLNN_ERR_PARAM_INVALID;
    if (chunkStatesOutOptional && !Matches(chunkStatesOutOptional, D, {B, count, H, rows, cols}))
        return ACLNN_ERR_PARAM_INVALID;
    if (cacheOptional &&
        (chunkStatesOutOptional || !Matches(cacheOptional, DataType::DT_FLOAT, {B, count, H, rows, cols})))
        return ACLNN_ERR_PARAM_INVALID;
    for (auto output : {out, finalStateOutOptional, chunkStatesOutOptional, cacheOptional})
        if (output && !IsContiguous(output))
            return ACLNN_ERR_PARAM_INVALID;
    // Validate packed offsets on every invocation, even on executor cache hits.
    L2_DFX_PHASE_1(aclnnChunkGdn2FwdWithCache,
                   DFX_IN(q, k, v, g, bGate, wGate, metadataOptional, initialStateOptional, aLogOptional,
                          dtBiasOptional, cuSeqlensOptional, cuSeqlensCpuOptional, sequsedOptional, scale,
                          useQkL2normInKernel, useGateInKernel, useBwSigmoidInKernel, allowNegEigval, hasLowerBound,
                          lowerBound, layout, chunkSize, safeGate, stateVFirst),
                   DFX_OUT(out, finalStateOutOptional, chunkStatesOutOptional, cacheOptional));
    auto holder = CREATE_EXECUTOR();
    CHECK_RET(holder.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto exec = holder.get();
    for (auto ptr : {&q, &k, &v, &g, &bGate, &wGate, &initialStateOptional, &aLogOptional, &dtBiasOptional}) {
        if (!*ptr)
            continue;
        *ptr = l0op::Contiguous(*ptr, exec);
        CHECK_RET(*ptr != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    int64_t flags = (cuSeqlensOptional ? Packed : 0u) | (useQkL2normInKernel ? Normalize : 0u) |
                    (useGateInKernel ? RawGate : 0u) | (hasLowerBound ? BoundedGate : 0u) |
                    (useBwSigmoidInKernel ? BWSigmoid : 0u) | (allowNegEigval ? NegativeEigenvalue : 0u) |
                    (aLogOptional ? HasALog : 0u) | (dtBiasOptional ? HasDtBias : 0u) |
                    (initialStateOptional ? HasInitialState : 0u) | (finalStateOutOptional ? FinalState : 0u) |
                    (chunkStatesOutOptional && count ? ChunkStates : 0u) | (stateVFirst ? StateVFirst : 0u) |
                    (cacheOptional && count ? TrainingCache : 0u);
    op::Shape placeholder;
    placeholder.AppendDim(1);
    if (!finalStateOutOptional)
        finalStateOutOptional = exec->AllocTensor(placeholder, DataType::DT_FLOAT, Format::FORMAT_ND);
    if (!chunkStatesOutOptional || !count)
        chunkStatesOutOptional = exec->AllocTensor(placeholder, D, Format::FORMAT_ND);
    if (!cacheOptional || !count)
        cacheOptional = exec->AllocTensor(placeholder, DataType::DT_FLOAT, Format::FORMAT_ND);
    CHECK_RET(finalStateOutOptional && chunkStatesOutOptional && cacheOptional, ACLNN_ERR_INNER_NULLPTR);
    auto ret = l0op::ChunkGdn2Fwd({q, k, v, g, bGate, wGate, initialStateOptional, aLogOptional, dtBiasOptional,
                                   cuSeqlensOptional, out, finalStateOutOptional, chunkStatesOutOptional, cacheOptional,
                                   flags, chunkSize, static_cast<float>(scale), static_cast<float>(lowerBound)},
                                  exec);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    *workspaceSize = holder->GetWorkspaceSize();
    holder.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
extern "C" aclnnStatus aclnnChunkGdn2FwdWithCache(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                                  aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnChunkGdn2FwdWithCache);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
extern "C" aclnnStatus aclnnChunkGdn2FwdGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g, const aclTensor *bGate,
    const aclTensor *wGate, const aclTensor *metadataOptional, const aclTensor *initialStateOptional,
    const aclTensor *aLogOptional, const aclTensor *dtBiasOptional, const aclTensor *cuSeqlensOptional,
    const aclIntArray *cuSeqlensCpuOptional, const aclTensor *sequsedOptional, double scale, bool useQkL2normInKernel,
    bool useGateInKernel, bool useBwSigmoidInKernel, bool allowNegEigval, bool hasLowerBound, double lowerBound,
    const char *layout, int64_t chunkSize, bool safeGate, bool stateVFirst, const aclTensor *out,
    const aclTensor *finalStateOutOptional, const aclTensor *chunkStatesOutOptional, uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    return aclnnChunkGdn2FwdWithCacheGetWorkspaceSize(
        q, k, v, g, bGate, wGate, metadataOptional, initialStateOptional, aLogOptional, dtBiasOptional,
        cuSeqlensOptional, cuSeqlensCpuOptional, sequsedOptional, scale, useQkL2normInKernel, useGateInKernel,
        useBwSigmoidInKernel, allowNegEigval, hasLowerBound, lowerBound, layout, chunkSize, safeGate, stateVFirst, out,
        finalStateOutOptional, chunkStatesOutOptional, nullptr, workspaceSize, executor);
}
extern "C" aclnnStatus aclnnChunkGdn2Fwd(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                         aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnChunkGdn2Fwd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
