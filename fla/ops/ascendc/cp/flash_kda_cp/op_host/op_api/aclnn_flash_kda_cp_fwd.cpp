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
#include <algorithm>
#include <utility>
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

// Drop null outputs, retaining their ABI order via the presence mask.
// DirectInvoke cannot register a null output descriptor.
template<size_t N, class Register, size_t... I>
op::OpArgContext *RegisterN(Register &reg, aclTensor **items, std::index_sequence<I...>)
{
    return reg(items[I]...);
}

template<size_t N = 15, class Register>
op::OpArgContext *RegisterOutputs(Register &reg, aclTensor **items, size_t count)
{
    if (count == N) return RegisterN<N>(reg, items, std::make_index_sequence<N>{});
    if constexpr (N > 0) return RegisterOutputs<N-1>(reg, items, count);
    return nullptr;
}

bool Strides(const aclTensor *x, bool seq, bool scalar, uint64_t *dst)
{
    const auto &s = x->GetViewStrides();
    const auto &shape = x->GetViewShape();
    const int base = shape.GetDimNum() - (scalar ? 2 : 3);
    int axis[] = {base + int(seq), base + int(!seq), base + 2};
    const int n = scalar ? 2 : 3;
    for (int i = 0; i < n; ++i) {
        auto step = s[axis[i]];
        if (step < 0 || (!step && shape.GetDim(axis[i]) > 1)) return false;
        dst[i] = step;
    }
    // A singleton axis cannot overlap, regardless of its stored stride.
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (s[axis[i]] > s[axis[j]]) std::swap(axis[i], axis[j]);
    uint64_t span = 1;
    for (int i = 0; i < n; ++i) {
        const uint64_t size = shape.GetDim(axis[i]), step = s[axis[i]];
        if (size > 1) {
            if (step < span || step > (INT64_MAX/4 - span)/(size-1)) return false;
            span += step*(size-1);
        }
    }
    return true;
}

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
    if (x.mode & FlashKdaCp::Contract::WithIO) {
        auto &io = x.io;
        io.segmented = x.front || x.initial;
        uint64_t *target[] = {&io.h0,&io.aqk,&io.akk,&io.gk,&io.w,&io.qg,&io.kg,&io.corrected,
                              &io.h,&io.qHat,&io.kHat,&io.qRstd,&io.kRstd,&io.betaEff};
        int j = 1 + int(final != nullptr);
        for (int i = 0; i < 14; ++i) if (attr(14) & (1 << i)) {
            auto ptr = args->GetOpArg(op::OP_OUTPUT_ARG)->args[j++].value.data.pointer;
            auto *tensor = static_cast<aclTensor*>(ptr);
            if (!tensor || !tensor->GetData()) return ACLNN_ERR_PARAM_NULLPTR;
            *target[i] = reinterpret_cast<uintptr_t>(tensor->GetData());
            if (i == 8) x.chunks = tensor->GetViewShape().GetDim(0);
        }
        // Resolve from the validated output set, independently of protocol.
        using FlashKdaCp::Contract::Saves;
        if (io.gk) x.saves = Saves::Full;
        else if (io.h0) x.saves = io.h ? Saves::RecomputeH : Saves::Recompute;
        else if (io.h) x.saves = Saves::Intermediate;
        if ((x.saves != Saves::None) != bool(x.mode & FlashKdaCp::Contract::WithCheckpoints))
            return ACLNN_ERR_PARAM_INVALID;
        for (int i = 0; i < 5; ++i) {
            auto *tensor = static_cast<const aclTensor*>(inputs[i].value.data.pointer);
            if (!Strides(tensor, attr(15), i == 4, io.stride[i])) return ACLNN_ERR_PARAM_INVALID;
        }
    }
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
    if (globalSeqStart < 0 || globalSeqStart > INT32_MAX ||
        ((!initialState || partitionLayout) && globalSeqStart) ||
        (partitionLayout != 0 && partitionLayout != 1) ||
        (partitionLayout ? (frontNumSeqs <= 0 || frontNumSeqs >= INT32_MAX) : frontNumSeqs != 0) || epoch < 1 || epoch > INT32_MAX ||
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
        !Vector(localCuSeqlens, DT::DT_INT32, t + 1) ||
        !Vector(commContext, DT::DT_INT64, std::min<int64_t>(INT32_MAX, MaxRanks * t + 1)) ||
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
    const auto segments = localCuSeqlens->GetViewShape().GetDim(0) - 1;
    const bool training = H0 != nullptr;
    const bool full = training && disableRecompute;
    if (disableRecompute && !training) return ACLNN_ERR_PARAM_INVALID;
    auto check = [](aclTensor *x, bool required, DT dt, std::initializer_list<int64_t> dims) {
        return required ? Shape(x,dt,dims) && op::IsContiguous(x) : !x;
    };
    if (!check(H0,training,DT::DT_FLOAT,{initialState || partitionLayout ? segments : 1,hv,128,128}) ||
        !check(betaEff,training && useBetaSigmoidInKernel,DT::DT_FLOAT,{1,hv,t}) ||
        !check(gk,full,DT::DT_FLOAT,{1,hv,t,128}) || (full && !h)) return ACLNN_ERR_PARAM_INVALID;
    for (auto *x : {aqk,akk})
        if (!check(x,training,DT::DT_BF16,{1,hv,t,64})) return ACLNN_ERR_PARAM_INVALID;
    for (auto *x : {w,qg,kg,vNew})
        if (!check(x,full,DT::DT_BF16,{1,hv,t,128})) return ACLNN_ERR_PARAM_INVALID;
    for (auto *x : {qHat,kHat})
        if (!check(x,training && useQkL2NormInKernel,DT::DT_BF16,{1,heads,t,128})) return ACLNN_ERR_PARAM_INVALID;
    for (auto *x : {qRstd,kRstd})
        if (!check(x,training && useQkL2NormInKernel,DT::DT_FLOAT,{1,heads,t})) return ACLNN_ERR_PARAM_INVALID;
    if (h) {
        if (h->GetViewShape().GetDimNum() != 4) return ACLNN_ERR_PARAM_INVALID;
        const auto chunks = h->GetViewShape().GetDim(0);
        if (chunks < (t+63)/64 || chunks > std::min(t,(t+63)/64+segments-1) ||
            !check(h,true,DT::DT_BF16,{chunks,hv,128,128})) return ACLNN_ERR_PARAM_INVALID;
    }
    bool direct = seq || training || h;
    const aclTensor *views[] = {q,k,v,gate,beta};
    for (int idx = 0; idx < 5; ++idx) {
        uint64_t strides[3]{};
        if (!Strides(views[idx],seq,idx==4,strides)) return ACLNN_ERR_PARAM_INVALID;
        direct |= !op::IsContiguous(views[idx]);
    }
    aclTensor *compact[15]{};
    int64_t present = 0;
    size_t nout = 0;
    if (finalState) compact[nout++] = finalState;
    aclTensor *caches[] = {H0,aqk,akk,gk,w,qg,kg,vNew,h,qHat,kHat,qRstd,kRstd,betaEff};
    for (int idx = 0; idx < 14; ++idx) if (caches[idx]) {
        present |= 1LL << idx;
        compact[nout++] = caches[idx];
    }
    const int64_t mode = (useQkL2NormInKernel ? Norm : 0) | (useBetaSigmoidInKernel ? Sigmoid : 0) |
        (useGateInKernel ? RawGate : 0) | (aLog ? HasAlpha : 0) |
        (gt == DT::DT_FLOAT ? GateFloat : 0) | (bt == DT::DT_FLOAT ? BetaFloat : 0) | (bias ? WithBias : 0) |
        (initialState ? WithSeed : 0) | (finalState ? WithFinal : 0) |
        (stateVFirst && (initialState || finalState || training || h) ? StateVK : 0) |
        (direct ? FlashKdaCp::Contract::WithIO : 0) |
        (training || h ? FlashKdaCp::Contract::WithCheckpoints : 0);
    const auto length = localCuSeqlens->GetViewShape().GetDim(0), count = commContext->GetViewShape().GetDim(0);
    const float factor = static_cast<float>(scale);
    const int64_t sequenceMajor = seq;
    auto reg = [&](auto... outputs) {
        return op::GetOpArgContext(OP_INPUT(q,k,v,gate,beta,aLog,localCuSeqlens,commContext,bias,initialState),
            OP_OUTPUT(out,outputs...), OP_ATTR(heads,hv,t,length,count,pre,post,mode,factor,bound,frontNumSeqs,
                                               preBack,postBack,globalSeqStart,present,sequenceMajor));
    };
    auto *args = RegisterOutputs(reg,compact,nout);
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
