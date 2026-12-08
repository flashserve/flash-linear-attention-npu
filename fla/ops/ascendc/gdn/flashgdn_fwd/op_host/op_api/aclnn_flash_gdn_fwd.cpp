// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#include "op_common/log/log.h"
#include "aclnn_flash_gdn_fwd.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"
#include <cmath>
#include <limits>

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(FlashGdnFwd);
static aclnnStatus Launch(const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g,
                          const aclTensor *beta, const aclTensor *cu, const aclTensor *h0, float scale,
                          aclTensor *o, aclTensor *ht, aclOpExecutor *executor)
{
    return ADD_TO_LAUNCHER_LIST_AICORE(FlashGdnFwd, OP_INPUT(q,k,v,g,beta,cu,h0),
                                        OP_OUTPUT(o,ht), OP_ATTR(scale));
}
}
namespace {
aclnnStatus Invalid(const char *name, const char *why)
{
    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("aclnnFlashGdnFwd", name, why);
    return ACLNN_ERR_PARAM_INVALID;
}
bool IsState(const aclTensor *s, int64_t n, int64_t hv)
{
    const auto &v = s->GetViewShape();
    return s->GetDataType() == DataType::DT_FLOAT && v.GetDimNum() == 4 &&
        v.GetDim(0) == n && v.GetDim(1) == hv && v.GetDim(2) == 128 && v.GetDim(3) == 128;
}

aclTensor *DenseView(const aclTensor *tensor, aclOpExecutor *executor)
{
    if (!tensor || !IsContiguous(tensor) || IsPrivateFormat(tensor->GetStorageFormat()) ||
        IsPrivateFormat(tensor->GetViewFormat())) return nullptr;
    auto elements=[](const op::Shape &shape, uint64_t &count) {
        count=1;
        if (!shape.GetDimNum()) return false;
        for (size_t axis=0; axis<shape.GetDimNum(); ++axis) {
            const int64_t dim=shape.GetDim(axis);
            if (dim<=0 || count>static_cast<uint64_t>(INT64_MAX)/static_cast<uint64_t>(dim)) return false;
            count*=static_cast<uint64_t>(dim);
        }
        return true;
    };
    uint64_t count=0, storage=0;
    const int64_t offset=tensor->GetViewOffset();
    if (!elements(tensor->GetViewShape(),count) || !elements(tensor->GetStorageShape(),storage) ||
        offset<0 || static_cast<uint64_t>(offset)>storage || count>storage-static_cast<uint64_t>(offset))
        return nullptr;
    // Use executor-owned metadata, preserving the caller's descriptor and backing allocation.
    auto *view=executor->CreateView(tensor,tensor->GetViewShape(),offset);
    if (view) {
        view->SetStorageShape(tensor->GetViewShape());
        view->SetOriginalShape(tensor->GetViewShape());
        view->SetStorageFormat(Format::FORMAT_ND);
        view->SetViewFormat(Format::FORMAT_ND);
        view->SetOriginalFormat(Format::FORMAT_ND);
    }
    return view;
}
}
aclnnStatus aclnnFlashGdnFwdGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g, const aclTensor *beta,
    const aclIntArray *cu, const aclTensor *h0, double scale, aclTensor *o, aclTensor *ht,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (!q || !k || !v || !g || !beta || !o || !ht || !workspaceSize || !executor)
        return Invalid("inputs/outputs", "missing required tensor or executor output");
    if (GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_2201)
        return Invalid("platform", "requires arch22");
    const auto &qs=q->GetViewShape(), &vs=v->GetViewShape(), &gs=g->GetViewShape();
    const auto rank=qs.GetDimNum();
    if (rank != (cu ? 3U : 4U) || k->GetViewShape()!=qs || vs.GetDimNum()!=rank ||
        gs.GetDimNum()!=rank-1 || beta->GetViewShape()!=gs)
        return Invalid("shapes", "expected BSND or packed TND tensors with matching q/k and gates");
    for (size_t d=0; d<rank-2; ++d) {
        if (qs.GetDim(d)<=0 || qs.GetDim(d)!=vs.GetDim(d) || vs.GetDim(d)!=gs.GetDim(d))
            return Invalid("token axes", "q, v, gates must have identical positive token axes");
    }
    const int64_t hk=qs.GetDim(rank-2), hv=vs.GetDim(rank-2), tokens=vs.GetDim(rank-3);
    if (qs.GetDim(rank-1)!=128 || vs.GetDim(rank-1)!=128 || hk<=0 || hv<=0 || hv%hk || gs.GetDim(rank-2)!=hv)
        return Invalid("heads", "requires K=V=128 and Hv a positive multiple of Hk");
    if (q->GetDataType()!=DataType::DT_BF16 || k->GetDataType()!=DataType::DT_BF16 ||
        v->GetDataType()!=DataType::DT_BF16 || o->GetDataType()!=DataType::DT_BF16 ||
        g->GetDataType()!=DataType::DT_FLOAT || beta->GetDataType()!=DataType::DT_FLOAT)
        return Invalid("dtype","expected BF16 q/k/v/o and FP32 g/beta");
    if (cu && (cu->Size()<2 || (*cu)[0]!=0 || (*cu)[cu->Size()-1]!=tokens))
        return Invalid("cu_seqlens","expected boundaries from zero to T");
    if (cu) for (size_t i=1;i<cu->Size();++i)
        if ((*cu)[i]<(*cu)[i-1]) return Invalid("cu_seqlens","boundaries must be nondecreasing");
    if (o->GetViewShape()!=vs) return Invalid("o","output shape must match v");
    const int64_t n=cu ? static_cast<int64_t>(cu->Size()-1) : qs.GetDim(0);
    if (!IsState(ht,n,hv) || (h0 && !IsState(h0,n,hv)) || !IsContiguous(o) || !IsContiguous(ht))
        return Invalid("state/output","expected FP32 [N,Hv,128,128] state and contiguous destinations");
    if (!std::isfinite(scale) || std::abs(scale)>std::numeric_limits<float>::max())
        return Invalid("scale","must be representable as finite FP32");
    auto owner=CREATE_EXECUTOR();
    if (owner.get() == nullptr) return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    auto *ex=owner.get();
    const aclTensor *inputs[]={q,k,v,g,beta,h0};
    for (auto &x:inputs) {
        if (!x) continue;
        x=l0op::Contiguous(x,ex);
        if (!x) return ACLNN_ERR_INNER_NULLPTR;
        x=DenseView(x,ex);
        if (!x) return Invalid("input storage","requires a contiguous logical view within declared storage");
    }
    const aclTensor *c=cu ? ex->ConvertToTensor(cu,DataType::DT_INT64) : nullptr;
    if (cu && !c) return ACLNN_ERR_INNER_NULLPTR;
    auto *oView=DenseView(o,ex), *htView=DenseView(ht,ex);
    if (!oView || !htView) return Invalid("output storage","requires a contiguous logical view within declared storage");
    auto rc=l0op::Launch(inputs[0],inputs[1],inputs[2],inputs[3],inputs[4],c,inputs[5],
                         static_cast<float>(scale),oView,htView,ex);
    if (rc!=ACLNN_SUCCESS) return rc;
    *workspaceSize=ex->GetWorkspaceSize();
    owner.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
aclnnStatus aclnnFlashGdnFwd(void *workspace,uint64_t workspaceSize,aclOpExecutor *executor,aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
