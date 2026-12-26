// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#include "op_common/log/log.h"
#include "aclnn_flash_gdn_fwd.h"
#include "../../op_kernel/flashgdn_fwd_chunk_size.h"
#include "aclnn_kernels/contiguous.h"


#include <vector>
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
                          const aclTensor *beta, const aclTensor *cu, const aclTensor *h0, const aclTensor *indices,
                          float scale, const aclIntArray *counts, int64_t tokenMajorMask, int64_t layout,
                          const aclTensor *o, const aclTensor *ht,
                          aclOpExecutor *executor)
{
    return ADD_TO_LAUNCHER_LIST_AICORE(FlashGdnFwd, OP_INPUT(q,k,v,g,beta,cu,h0,indices),
                                        OP_OUTPUT(o,ht), OP_ATTR(scale,counts,tokenMajorMask,layout));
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

const aclTensor *BatchView(const aclTensor *tensor, bool packed, aclOpExecutor *ex)
{
    if (!packed) return tensor;
    op::Shape shape;
    shape.AppendDim(1);
    const auto &old = tensor->GetViewShape();
    for (size_t i = 0; i < old.GetDimNum(); ++i) shape.AppendDim(old.GetDim(i));
    auto *view = ex->CreateView(tensor, shape, tensor->GetViewOffset());
    if (view) {
        view->SetStorageShape(shape);
        view->SetOriginalShape(shape);
    }
    return view;
}

// Describe the physical storage to the fused kernel. Contiguous BSND/TND and
// token-major views backed by contiguous head-major storage never need a separate transpose.
const aclTensor *InputStorage(const aclTensor *input, bool packed, bool matrix,
                              int64_t bit, int64_t &mask, aclOpExecutor *ex)
{
    if (IsPrivateFormat(input->GetStorageFormat()) || IsPrivateFormat(input->GetViewFormat())) return nullptr;
    const auto &dims = input->GetViewShape();
    size_t tAxis = packed ? 0 : 1;
    const int64_t b = packed ? 1 : dims.GetDim(0);
    const int64_t t = dims.GetDim(tAxis), h = dims.GetDim(tAxis + 1), d = matrix ? 128 : 1;
    if (t > INT64_MAX / d || h > INT64_MAX / (t * d) || b > INT64_MAX / (t * h * d)) return nullptr;
    const auto &strides = input->GetViewStrides();
    const bool headMajor = strides.size() == dims.GetDimNum() &&
        (packed || b == 1 || strides[0] == t*h*d) && (t == 1 || strides[tAxis] == d) &&
        (h == 1 || strides[tAxis+1] == t*d) && (!matrix || strides[tAxis+2] == 1);
    const auto *storage = input;
    if (!headMajor && !IsContiguous(input)) {
        storage = l0op::Contiguous(input, ex);
        if (!storage) return nullptr;
    }
    if (!headMajor) mask |= bit;
    op::Shape native;
    native.AppendDim(b); native.AppendDim(h); native.AppendDim(t);
    if (matrix) native.AppendDim(d);
    // Both supported physical orders occupy the same dense storage span. The mask specifies its order.
    int64_t elements = 1;
    const auto &physical = storage->GetStorageShape();
    for (size_t i=0; i<physical.GetDimNum(); ++i) {
        const auto n=physical.GetDim(i);
        if (n<=0 || elements>INT64_MAX/n) return nullptr;
        elements *= n;
    }
    const auto offset=storage->GetViewOffset();
    if (offset<0 || offset>elements || b*t*h*d>elements-offset) return nullptr;
    auto *view = ex->CreateView(storage, native, offset);
    if (view) {
        view->SetOriginalShape(native);
        view->SetStorageShape(native);
        view->SetViewFormat(Format::FORMAT_ND);
        view->SetOriginalFormat(Format::FORMAT_ND);
        view->SetStorageFormat(Format::FORMAT_ND);
    }
    return view;
}
const aclTensor *ChunkIndices(const aclIntArray *cu, std::vector<int64_t> &counts, aclOpExecutor *ex)
{
    std::vector<int64_t> pairs;
    for (size_t i = 1; i < cu->Size(); ++i) {
        const int64_t len = (*cu)[i] - (*cu)[i - 1];
        const int64_t chunks = len / FlashGdn::kChunkSize + (len % FlashGdn::kChunkSize != 0);
        counts.push_back(chunks);
        if (static_cast<uint64_t>(chunks) > (pairs.max_size() - pairs.size()) / 2) return nullptr;
        for (int64_t chunk = 0; chunk < chunks; ++chunk) {
            pairs.push_back(static_cast<int64_t>(i - 1));
            pairs.push_back(chunk);
        }
    }
    const auto *array = ex->AllocIntArray(pairs.data(), pairs.size());
    return array ? ex->ConvertToTensor(array, DataType::DT_INT64) : nullptr;
}
}
aclnnStatus aclnnFlashGdnFwdGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g, const aclTensor *beta,
    const aclIntArray *cu, const aclTensor *h0, double scale, int64_t layout, aclTensor *o, aclTensor *ht,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (!q || !k || !v || !g || !beta || !o || !ht || !workspaceSize || !executor)
        return Invalid("inputs/outputs", "missing required tensor or executor output");
    if (GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_2201)
        return Invalid("platform", "requires arch22");
    if (layout < -1 || layout > 3)
        return Invalid("layout", "must be -1, BSND=0, BNSD=1, TND=2 or NTD=3");
    const auto &qs=q->GetViewShape(), &vs=v->GetViewShape(), &gs=g->GetViewShape();
    const auto rank=qs.GetDimNum();
    const bool packedLayout = layout == 2 || layout == 3;
    if (layout >= 0 && packedLayout != (cu != nullptr))
        return Invalid("layout/cu_seqlens", "TND/NTD require cu_seqlens and BSND/BNSD require dense input");
    if (layout >= 0 && rank != (packedLayout ? 3U : 4U))
        return Invalid("layout/rank", "layout rank does not match q/k/v");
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
    int64_t mask = 0;
    for (size_t i=0; i<5; ++i) {
        inputs[i] = InputStorage(inputs[i], cu != nullptr, i < 3, int64_t{1} << i, mask, ex);
        if (!inputs[i]) return Invalid("input storage","invalid logical or physical input span");
    }
    if (h0) {
        const auto *state = l0op::Contiguous(h0, ex);
        inputs[5] = state ? DenseView(state, ex) : nullptr;
        if (!inputs[5]) return ACLNN_ERR_INNER_NULLPTR;
    }
    std::vector<int64_t> counts;
    const auto *indices = cu ? ChunkIndices(cu, counts, ex) : nullptr;
    if (cu && !indices) return ACLNN_ERR_INNER_NULLPTR;
    const int64_t empty = 0;
    const auto *countsAttr = ex->AllocIntArray(counts.empty() ? &empty : counts.data(), counts.size());
    if (!countsAttr) return ACLNN_ERR_INNER_NULLPTR;
    const aclTensor *c=cu ? ex->ConvertToTensor(cu,DataType::DT_INT64) : nullptr;
    if (cu && !c) return ACLNN_ERR_INNER_NULLPTR;
    auto *oView=DenseView(o,ex), *htView=DenseView(ht,ex);
    if (!oView || !htView) return Invalid("output storage","requires a contiguous logical view within declared storage");
    const auto *oBatch = BatchView(oView, cu != nullptr, ex);
    if (!oBatch) return ACLNN_ERR_INNER_NULLPTR;
    auto rc=l0op::Launch(inputs[0],inputs[1],inputs[2],inputs[3],inputs[4],c,inputs[5],indices,
                         static_cast<float>(scale),countsAttr,mask,layout,oBatch,htView,ex);
    if (rc!=ACLNN_SUCCESS) return rc;
    *workspaceSize=ex->GetWorkspaceSize();
    owner.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
aclnnStatus aclnnFlashGdnFwd(void *workspace,uint64_t workspaceSize,aclOpExecutor *executor,aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
