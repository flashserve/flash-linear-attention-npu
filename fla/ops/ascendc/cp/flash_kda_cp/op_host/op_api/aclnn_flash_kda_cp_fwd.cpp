// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "aclnn_flash_kda_cp_fwd.h"
#include "forward.h"
#include "plan.h"
#include "opdev/direct_invoke_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transpose.h"
#include <cmath>
#include <cstring>

namespace {
using namespace FlashKdaCp::Host;
using DT = op::DataType;
OP_TYPE_REGISTER(FlashKdaCpFwd);

bool Shape(const aclTensor *x, DT type, std::initializer_list<int64_t> dims)
{
    if (!x || x->GetDataType() != type || x->GetViewShape().GetDimNum() != dims.size()) return false;
    size_t i = 0;
    for (auto d : dims) if (x->GetViewShape().GetDim(i++) != d) return false;
    return true;
}

bool Vector(const aclTensor *x, DT type, int limit)
{
    if (!x || x->GetDataType() != type || x->GetViewShape().GetDimNum() != 1 || !op::IsContiguous(x)) return false;
    const auto n = x->GetViewShape().GetDim(0);
    return n >= 2 && n <= limit;
}

aclnnStatus Prepare(const op::OpArgContext*, op::DirectInvokeWorkspaceRequest*, void**) noexcept
{
    return ACLNN_SUCCESS;
}

void Destroy(void*) noexcept {}

aclnnStatus Launch(void*, const op::OpArgContext* args, aclrtStream stream) noexcept
{
    const auto *inputs = args->GetOpArg(op::OP_INPUT_ARG)->args;
    const auto *attrs = args->GetOpArg(op::OP_ATTR_ARG)->args;
    auto input = [inputs](int i) {
        const auto *x = static_cast<const aclTensor*>(inputs[i].value.data.pointer);
        return x ? x->GetData() : nullptr;
    };
    auto attr = [attrs](int i) { return static_cast<int>(attrs[i].value.data.ivalue); };
    auto *out = static_cast<aclTensor*>(args->GetOpArg(op::OP_OUTPUT_ARG)->args[0].value.data.pointer);
    auto *initial = static_cast<const uint8_t*>(input(9));
    if (initial) initial += uint64_t(attr(13)) * attr(1) * 128 * 128 * sizeof(float);
    auto *final = (attr(7) & WithFinal)
        ? static_cast<aclTensor*>(args->GetOpArg(op::OP_OUTPUT_ARG)->args[1].value.data.pointer) : nullptr;
    ForwardArgs x{input(0), input(1), input(2), input(3), input(4), input(5), input(6), input(7), out->GetData(),
                  attr(0), attr(1), attr(2), attr(3), attr(4), attr(5), attr(6), attr(7),
                  attrs[8].value.data.fvalue, attrs[9].value.data.fvalue, attr(10), attr(11), attr(12), input(8), initial,
                  final ? final->GetData() : nullptr};
    if (!x.q || !x.k || !x.v || !x.g || !x.beta || !x.local || !x.global || !x.out ||
        ((x.mode & HasAlpha) && !x.alpha) || ((x.mode & WithBias) && !x.bias) ||
        ((x.mode & WithSeed) && !x.initial) || ((x.mode & WithFinal) && !x.final)) return ACLNN_ERR_PARAM_NULLPTR;
    return RunForward(stream, x) == 0 ? ACLNN_SUCCESS : ACLNN_ERR_INNER;
}
} // namespace

aclnnStatus aclnnFlashKdaCpFwdGetWorkspaceSize(
    const aclTensor* q, const aclTensor* k, const aclTensor* v, const aclTensor* gate,
    const aclTensor* beta, const aclTensor* aLog, const aclTensor* bias, const aclTensor* localCuSeqlens,
    const aclIntArray* preNumRanksByPart, const aclIntArray* postNumRanksByPart, const aclTensor* commContext,
    const aclTensor* initialState, int64_t globalSeqStart,
    int64_t partitionLayout, int64_t frontNumSeqs, int64_t exchangeMode, int64_t epoch,
    const char* layout, double scale, double lowerBound, bool stateVFirst,
    bool safeGate, bool useGateInKernel, bool useQkL2NormInKernel, bool useBetaSigmoidInKernel,
    bool disableRecompute,
    aclTensor* out, aclTensor* finalState, aclTensor* H0, aclTensor* aqk, aclTensor* akk,
    aclTensor* gk, aclTensor* w, aclTensor* qg, aclTensor* kg, aclTensor* vNew, aclTensor* h,
    aclTensor* qHat, aclTensor* kHat, aclTensor* qRstd, aclTensor* kRstd, aclTensor* betaEff,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (!q || !k || !v || !gate || !beta || !localCuSeqlens || !commContext || !preNumRanksByPart ||
        !postNumRanksByPart || !layout || !out || !workspaceSize || !executor) return ACLNN_ERR_PARAM_NULLPTR;
    *executor = nullptr;
    *workspaceSize = 0;
    if (H0 || aqk || akk || gk || w || qg || kg || vNew || h ||
        qHat || kHat || qRstd || kRstd || betaEff || disableRecompute || globalSeqStart < 0 || globalSeqStart > INT32_MAX ||
        ((!initialState || partitionLayout) && globalSeqStart) ||
        (partitionLayout != 0 && partitionLayout != 1) ||
        (partitionLayout ? (frontNumSeqs <= 0 || frontNumSeqs >= MaxSegments) : frontNumSeqs != 0) || epoch < 1 || epoch > INT32_MAX ||
        (exchangeMode != 0 && exchangeMode != 2 && exchangeMode != 5 && exchangeMode != 6) ||
        !std::isfinite(static_cast<float>(scale))) return ACLNN_ERR_PARAM_INVALID;
    const float bound = useGateInKernel ? static_cast<float>(lowerBound) : 0.f;
    if (useGateInKernel && (!(lowerBound >= -5 && lowerBound <= 0) ||
        (bound == 0 && (safeGate || !aLog || lowerBound != 0)))) return ACLNN_ERR_PARAM_INVALID;
    const bool packed = !std::strcmp(layout, "TND") || !std::strcmp(layout, "NTD");
    const bool seq = !std::strcmp(layout, "BSND") || !std::strcmp(layout, "TND");
    if (!packed && !seq && std::strcmp(layout, "BNSD")) return ACLNN_ERR_PARAM_INVALID;
    const unsigned dims = packed ? 3 : 4;
    if (q->GetViewShape().GetDimNum() != dims || v->GetViewShape().GetDimNum() != dims)
        return ACLNN_ERR_PARAM_INVALID;
    const auto heads = q->GetViewShape().GetDim(dims - (seq ? 2 : 3));
    const auto hv = v->GetViewShape().GetDim(dims - (seq ? 2 : 3));
    const auto t = v->GetViewShape().GetDim(dims - (seq ? 3 : 2));
    if (hv < 1 || hv > 128 || heads < 1 || heads > hv || hv % heads || t < 1 || t > INT32_MAX - 64)
        return ACLNN_ERR_PARAM_INVALID;
    auto valid = [&](const aclTensor *x, int64_t n, DT type = DT::DT_BF16) {
        const auto i = seq ? t : n, j = seq ? n : t;
        return packed ? Shape(x, type, {i, j, 128}) : Shape(x, type, {1, i, j, 128});
    };
    const auto i = seq ? t : hv, j = seq ? hv : t;
    if (!useGateInKernel) bias = nullptr;
    if (bias && (!Shape(bias, DT::DT_FLOAT, {hv,128}) || !op::IsContiguous(bias)))
        return ACLNN_ERR_PARAM_INVALID;
    const auto gt = gate->GetDataType(), bt = beta->GetDataType();
    if ((gt != DT::DT_BF16 && gt != DT::DT_FLOAT) || (bt != DT::DT_BF16 && bt != DT::DT_FLOAT))
        return ACLNN_ERR_PARAM_INVALID;
    if (!valid(q, heads) || !valid(k, heads) || !valid(v, hv) || !valid(gate, hv, gt) ||
        !(packed ? Shape(beta, bt, {i,j}) : Shape(beta, bt, {1,i,j})) ||
        !(packed ? Shape(out, DT::DT_BF16, {t,hv,128}) : Shape(out, DT::DT_BF16, {1,t,hv,128})) ||
        !op::IsContiguous(out) || (aLog && (!Shape(aLog, DT::DT_FLOAT, {hv}) || !op::IsContiguous(aLog))) ||
        !Vector(localCuSeqlens, DT::DT_INT32, MaxSegments + 1) ||
        !Vector(commContext, DT::DT_INT64, MaxRanks * MaxSegments + 1) ||
        preNumRanksByPart->Size() != 1 + partitionLayout || postNumRanksByPart->Size() != 1 + partitionLayout ||
        (partitionLayout && (t % 2 || frontNumSeqs + 1 >= localCuSeqlens->GetViewShape().GetDim(0)))) return ACLNN_ERR_PARAM_INVALID;
    if (finalState && (!Shape(finalState, DT::DT_FLOAT,
            {localCuSeqlens->GetViewShape().GetDim(0)-1, hv, 128, 128}) || !op::IsContiguous(finalState) ||
            (initialState && initialState->GetData() == finalState->GetData()))) return ACLNN_ERR_PARAM_INVALID;
    if (initialState) {
        const auto &s = initialState->GetViewShape();
        const auto segments = localCuSeqlens->GetViewShape().GetDim(0) - 1;
        if (s.GetDimNum() != 4 || s.GetDim(0) < segments + globalSeqStart ||
            !Shape(initialState, DT::DT_FLOAT, {s.GetDim(0), hv, 128, 128}) || !op::IsContiguous(initialState))
            return ACLNN_ERR_PARAM_INVALID;
    }
    const auto pre = preNumRanksByPart->GetData()[0], post = postNumRanksByPart->GetData()[0];
    const auto preBack = partitionLayout ? preNumRanksByPart->GetData()[1] : 0;
    const auto postBack = partitionLayout ? postNumRanksByPart->GetData()[1] : 0;
    const int limit = partitionLayout ? 2 * MaxRanks : MaxRanks;
    if (pre < 0 || pre >= limit || post < 0 || post >= limit ||
        preBack < 0 || preBack >= limit || postBack < 0 || postBack >= limit) return ACLNN_ERR_PARAM_INVALID;

    auto e = CREATE_EXECUTOR();
    if (!e.get()) return ACLNN_ERR_INNER;
    const int64_t perm[] = {0, 2, 1, 3}, permPacked[] = {1, 0, 2};
    auto normalize = [&](const aclTensor *x) -> const aclTensor* {
        const auto *data = l0op::Contiguous(x, e.get());
        if (!data || !seq) return data;
        auto *order = e->AllocIntArray(packed ? permPacked : perm, x->GetViewShape().GetDimNum());
        return order ? l0op::Transpose(data, order, e.get()) : nullptr;
    };
    q = normalize(q);
    k = normalize(k);
    v = normalize(v);
    gate = normalize(gate);
    beta = normalize(beta);
    if (!q || !k || !v || !gate || !beta) return ACLNN_ERR_INNER;
    const int64_t mode = (useQkL2NormInKernel ? Norm : 0) | (useBetaSigmoidInKernel ? Sigmoid : 0) |
        (useGateInKernel ? RawGate : 0) | (aLog ? HasAlpha : 0) |
        (gt == DT::DT_FLOAT ? GateFloat : 0) | (bt == DT::DT_FLOAT ? BetaFloat : 0) | (bias ? WithBias : 0) |
        (initialState ? WithSeed : 0) | (finalState ? WithFinal : 0) |
        (stateVFirst && (initialState || finalState) ? StateVK : 0);
    const auto length = localCuSeqlens->GetViewShape().GetDim(0), count = commContext->GetViewShape().GetDim(0);
    const float factor = static_cast<float>(scale);
    // DirectInvoke rejects a null output descriptor. Preserve the single
    // output registration for calls that do not request the final state.
    auto *args = finalState ? op::GetOpArgContext(OP_INPUT(q,k,v,gate,beta,aLog,localCuSeqlens,commContext,bias,initialState),
        OP_OUTPUT(out,finalState), OP_ATTR(heads,hv,t,length,count,pre,post,mode,factor,bound,frontNumSeqs,preBack,postBack,globalSeqStart)) :
        op::GetOpArgContext(OP_INPUT(q,k,v,gate,beta,aLog,localCuSeqlens,commContext,bias,initialState),
        OP_OUTPUT(out), OP_ATTR(heads,hv,t,length,count,pre,post,mode,factor,bound,frontNumSeqs,preBack,postBack,globalSeqStart));
    if (!args) return ACLNN_ERR_INNER;
    const auto rc = op::AddDirectInvokeTask("FlashKdaCpFwd", FlashKdaCpFwdOpTypeId(), Prepare, Launch, Destroy,
                                            e.get(), args);
    if (rc) return rc;
    *workspaceSize = e->GetWorkspaceSize();
    e.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFlashKdaCpFwd(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    if (!stream || !executor || (workspaceSize && !workspace)) return ACLNN_ERR_PARAM_NULLPTR;
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
