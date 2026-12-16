/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "op_common/log/log.h"
#include "graph/utils/type_utils.h"
#include "aclnn_chunk_gated_delta_rule_bwd.h"

#include "../../../chunk_gdn_bwd_intra/op_host/op_api/chunk_gdn_bwd_intra.h"
#include "../../../chunk_gated_delta_rule_bwd_dhu/op_host/op_api/chunk_gated_delta_rule_bwd_dhu.h"
#include "../../../chunk_gated_delta_rule_bwd_finalize/op_host/op_api/chunk_gated_delta_rule_bwd_finalize.h"
#include "../../../chunk_gated_delta_rule_bwd_finalize/op_host/arch22/aclnn_chunk_gated_delta_rule_bwd_finalize_output_arch22.h"
#include "../../../../chunk_gdn_fwd/chunk_fwd_h/op_host/op_api/chunk_fwd_h.h"
#include "../../../../chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_host/op_api/chunk_gated_delta_rule_fwd_h.h"

#include "aclnn_kernels/cast.h"
#include "level0/fill.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/transpose.h"
#include "opdev/common_types.h"
#include "opdev/platform.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/shape_utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>

#include "external/aclnn_kernels/aclnn_platform.h"


// CANN exports these level-0 helpers in libopapi_math. The opapi headers shipped
// with the transformer toolkit do not expose their level-0 declarations.
namespace l0op {
const aclTensor *Abs(const aclTensor *, aclOpExecutor *);
const aclTensor *Add(const aclTensor *, const aclTensor *, aclOpExecutor *);
const aclTensor *Div(const aclTensor *, const aclTensor *, aclOpExecutor *);
const aclTensor *Exp(const aclTensor *, aclOpExecutor *);
const aclTensor *Log1p(const aclTensor *, aclOpExecutor *);
const aclTensor *Maximum(const aclTensor *, const aclTensor *, aclOpExecutor *);
const aclTensor *Minimum(const aclTensor *, const aclTensor *, aclOpExecutor *);
const aclTensor *Mul(const aclTensor *, const aclTensor *, aclOpExecutor *);
const aclTensor *Neg(const aclTensor *, aclOpExecutor *);
const aclTensor *ReduceSumOp(const aclTensor *, const aclIntArray *, bool, aclOpExecutor *);
}

using namespace op;

static constexpr const char *OP_NAME = "aclnnChunkGatedDeltaRuleBwd";

// 本地实现：避免新增公共头（PR 范围约束）；如后续抽公共 helper 再合并。
static std::string NpuArchName()
{
    switch (op::GetCurrentPlatformInfo().GetCurNpuArch()) {
        case NpuArch::DAV_2201:
            return "DAV_2201";
        case NpuArch::DAV_3510:
            return "DAV_3510";
        default:
            return std::to_string(
                static_cast<int32_t>(op::GetCurrentPlatformInfo().GetCurNpuArch()));
    }
}

namespace {

constexpr int64_t kA5PublishedMaxG = 16;

constexpr int64_t DIM_128 = 128;
constexpr int64_t CHUNK_64 = 64;
constexpr int64_t CHUNK_32 = 32;

enum class Layout { BNSD, BSND };

struct ShapeInfo {
    Layout layout = Layout::BNSD;
    bool sequenceMajor = false;
    int64_t batch = 0;
    int64_t hk = 0;
    int64_t hv = 0;
    int64_t tokens = 0;
    int64_t keyDim = 0;
    int64_t valueDim = 0;
};

struct Params {
    const aclTensor *q;
    const aclTensor *k;
    const aclTensor *v;
    const aclTensor *g;
    const aclTensor *beta;
    const aclTensor *a;
    const aclTensor *dO;
    const aclTensor *initialState;
    const aclTensor *dht;
    const aclTensor *qRstd;
    const aclTensor *kRstd;
    const aclTensor *betaRaw;
    const aclTensor *aLog;
    const aclTensor *dtBias;
    const aclIntArray *cuSeqlens;
    const aclIntArray *chunkIndices;
    const char *layout;
    double scale;
    int64_t chunkSize;
    bool useExp2;
    bool useGateInKernel;
    bool useQkL2normInKernel;
    bool useBetaSigmoidInKernel;
    bool stateVFirst;
    const aclTensor *dqOut;
    const aclTensor *dkOut;
    const aclTensor *dvOut;
    const aclTensor *dBetaOut;
    const aclTensor *dGOut;
    const aclTensor *dh0Out;
    const aclTensor *dALogOut;
    const aclTensor *dDtBiasOut;
    const aclTensor *gRaw = nullptr;
};

op::Shape MakeShape(std::initializer_list<int64_t> dims)
{
    op::Shape shape;
    for (int64_t dim : dims) {
        shape.AppendDim(dim);
    }
    return shape;
}

bool HasShape(const aclTensor *tensor, std::initializer_list<int64_t> dims)
{
    if (tensor == nullptr || tensor->GetViewShape().GetDimNum() != dims.size()) {
        return false;
    }
    size_t index = 0;
    for (int64_t dim : dims) {
        if (tensor->GetViewShape().GetDim(index++) != dim) {
            return false;
        }
    }
    return true;
}

// Null-safe shape description for error messages.
static std::string ShapeText(const aclTensor *tensor)
{
    return tensor == nullptr ? std::string("<missing>")
                             : std::string(op::ToString(tensor->GetViewShape()).GetString());
}

bool SameShape(const aclTensor *lhs, const aclTensor *rhs)
{
    if (lhs == nullptr || rhs == nullptr) {
        return false;
    }
    const auto &lhsShape = lhs->GetViewShape();
    const auto &rhsShape = rhs->GetViewShape();
    if (lhsShape.GetDimNum() != rhsShape.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhsShape.GetDimNum(); ++i) {
        if (lhsShape.GetDim(i) != rhsShape.GetDim(i)) {
            return false;
        }
    }
    return true;
}

bool IsAscend950()
{
    return GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510;
}

bool IsDav2201Device()
{
    return GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_2201;
}

const aclIntArray *MakePerm(std::initializer_list<int64_t> dims, aclOpExecutor *executor)
{
    return executor->AllocIntArray(dims.begin(), dims.size());
}

const aclTensor *TransposeContiguous(
    const aclTensor *tensor, std::initializer_list<int64_t> dims, aclOpExecutor *executor)
{
    if (tensor == nullptr) {
        return nullptr;
    }
    const aclIntArray *perm = MakePerm(dims, executor);
    if (perm == nullptr) {
        return nullptr;
    }
    const aclTensor *transposed = l0op::Transpose(tensor, perm, executor);
    if (transposed == nullptr) {
        return nullptr;
    }
    const aclTensor *contiguous = l0op::Contiguous(transposed, executor);
    if (contiguous == nullptr) {
        return nullptr;
    }
    const aclTensor *reshaped = l0op::Reshape(contiguous, transposed->GetViewShape(), executor);
    if (reshaped != nullptr) {
        reshaped->SetStorageShape(reshaped->GetViewShape());
        reshaped->SetOriginalShape(reshaped->GetViewShape());
        auto *mutableTensor = const_cast<aclTensor *>(reshaped);
        mutableTensor->SetStorageFormat(Format::FORMAT_ND);
        mutableTensor->SetViewFormat(Format::FORMAT_ND);
        mutableTensor->SetOriginalFormat(Format::FORMAT_ND);
    }
    return reshaped;
}

aclnnStatus MakeContiguous(const aclTensor *&tensor, aclOpExecutor *executor)
{
    if (tensor == nullptr || IsContiguous(tensor)) {
        return ACLNN_SUCCESS;
    }
    tensor = l0op::Contiguous(tensor, executor);
    if (!(tensor != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: Contiguous failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckRequiredInputs(const Params &params)
{
    const std::array<const aclTensor *, 12> required = {
        params.q, params.k, params.v, params.g, params.beta, params.a,
        params.dO, params.dqOut, params.dkOut, params.dvOut,
        params.dBetaOut, params.dGOut};
    const std::array<const char *, 12> names = {
        "q", "k", "v", "g", "beta", "A", "dO", "dq", "dk", "dv", "dBeta", "dG"};
    for (size_t i = 0; i < required.size(); ++i) {
        if (required[i] == nullptr) {
            OP_LOGE_WITH_INVALID_INPUT(OP_NAME, names[i]);
            return ACLNN_ERR_PARAM_NULLPTR;
        }
    }
    // 配对/按开关的判空放在 CheckZeroShape 之后（见 CheckParams 开头），
    // 以保持“空输入零 shape 短路不校验可选参数配对”的既有语义。
    return ACLNN_SUCCESS;
}

aclnnStatus CheckZeroShape(const Params &params, uint64_t *workspaceSize)
{
    // 空输入是合法的零 shape 短路：调用方在 CheckZeroShape 返回后直接
    // return ACLNN_SUCCESS（workspace=0），这里不能报错，否则会对合法路径打错误日志。
    if (params.q->IsEmpty() || params.k->IsEmpty() || params.v->IsEmpty() ||
        params.g->IsEmpty() || params.beta->IsEmpty() || params.a->IsEmpty() ||
        params.dO->IsEmpty()) {
        *workspaceSize = 0UL;
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus ViewCopy(const aclTensor *src, const aclTensor *dst, aclOpExecutor *executor)
{
    if (!(src != nullptr && dst != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ViewCopy source and destination must not be nullptr.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(l0op::ViewCopy(src, dst, executor) != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ViewCopy failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

int64_t ChunkCount(const Params &params, int64_t tokens);
int64_t SequenceCount(const Params &params, int64_t batch);

int64_t ChunkCount(const Params &params, int64_t tokens)
{
    if (params.chunkIndices != nullptr) {
        return static_cast<int64_t>(params.chunkIndices->Size() / 2);
    }
    return (tokens + params.chunkSize - 1) / params.chunkSize;
}

int64_t SequenceCount(const Params &params, int64_t batch)
{
    return params.cuSeqlens == nullptr
               ? batch
               : static_cast<int64_t>(params.cuSeqlens->Size() - 1);
}

aclnnStatus CheckMetadata(const Params &params, int64_t tokens)
{
    const bool varied = params.cuSeqlens != nullptr;
    // 配对检查已前移到 CheckParams 开头（161001 + EZ0004）；此处只做形状/计数，
    // 避免同一约束同时存在 161001 与 161002 两种口径。
    if (!varied) {
        return ACLNN_SUCCESS;
    }
    if (!(params.cuSeqlens->Size() >= 2 && (*params.cuSeqlens)[0] == 0)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            OP_NAME, "cu_seqlens[0]", std::to_string(params.cuSeqlens->Size()) + " entries, first=" +
                std::to_string(params.cuSeqlens->Size() > 0 ? (*params.cuSeqlens)[0] : 0),
            "cu_seqlens must have at least 2 entries and start at zero");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if ((*params.cuSeqlens)[params.cuSeqlens->Size() - 1] != tokens) {
        OP_LOGE_FOR_INVALID_VALUE(
            OP_NAME, "cu_seqlens[last]",
            std::to_string((*params.cuSeqlens)[params.cuSeqlens->Size() - 1]),
            std::to_string(tokens));
        return ACLNN_ERR_PARAM_INVALID;
    }
    size_t offset = 0;
    for (size_t seq = 0; seq + 1 < params.cuSeqlens->Size(); ++seq) {
        const int64_t begin = (*params.cuSeqlens)[seq];
        const int64_t end = (*params.cuSeqlens)[seq + 1];
        if (end < begin) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                OP_NAME, "cu_seqlens[seq],cu_seqlens[seq+1]",
                std::to_string(begin) + "," + std::to_string(end),
                "cu_seqlens must be nondecreasing");
            return ACLNN_ERR_PARAM_INVALID;
        }
        const int64_t chunks = (end - begin + params.chunkSize - 1) / params.chunkSize;
        for (int64_t chunk = 0; chunk < chunks; ++chunk) {
            if (offset + 1 >= params.chunkIndices->Size()) {
                OP_LOGE_FOR_INVALID_LISTSIZE(
                    OP_NAME, "chunk_indices", std::to_string(params.chunkIndices->Size()),
                    "at least " + std::to_string(offset + 2) + " entries for a complete (sequence,chunk) pair");
                return ACLNN_ERR_PARAM_INVALID;
            }
            if (!((*params.chunkIndices)[offset] == static_cast<int64_t>(seq) &&
                  (*params.chunkIndices)[offset + 1] == chunk)) {
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "chunk_indices[offset],chunk_indices[offset+1]",
                    std::to_string((*params.chunkIndices)[offset]) + "," +
                        std::to_string((*params.chunkIndices)[offset + 1]),
                    "chunk_indices must use canonical sequence-major order");
                return ACLNN_ERR_PARAM_INVALID;
            }
            offset += 2;
        }
    }
    if (offset != params.chunkIndices->Size()) {
        OP_LOGE_FOR_INVALID_LISTSIZE(
            OP_NAME, "chunk_indices", std::to_string(params.chunkIndices->Size()),
            std::to_string(offset));
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus ResolveShapeInfo(const Params &params, ShapeInfo &info)
{
    if (params.layout == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "layout");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (std::strcmp(params.layout, "BNSD") == 0 || std::strcmp(params.layout, "NTD") == 0) {
        info.layout = Layout::BNSD;
    } else if (std::strcmp(params.layout, "BSND") == 0 || std::strcmp(params.layout, "TND") == 0) {
        info.layout = Layout::BSND;
    } else {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            OP_NAME, "layout", params.layout, "layout must be BNSD, BSND, NTD or TND");
        return ACLNN_ERR_PARAM_INVALID;
    }
    info.sequenceMajor = info.layout == Layout::BSND;
    if (!(params.q->GetViewShape().GetDimNum() == 4 && params.v->GetViewShape().GetDimNum() == 4)) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            OP_NAME, "q,v",
            std::to_string(params.q->GetViewShape().GetDimNum()) + "," +
                std::to_string(params.v->GetViewShape().GetDimNum()),
            "q and v must be rank 4");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (info.sequenceMajor) {
        info.batch = params.q->GetViewShape().GetDim(0);
        info.tokens = params.q->GetViewShape().GetDim(1);
        info.hk = params.q->GetViewShape().GetDim(2);
        info.keyDim = params.q->GetViewShape().GetDim(3);
        info.hv = params.v->GetViewShape().GetDim(2);
        info.valueDim = params.v->GetViewShape().GetDim(3);
    } else {
        info.batch = params.q->GetViewShape().GetDim(0);
        info.hk = params.q->GetViewShape().GetDim(1);
        info.tokens = params.q->GetViewShape().GetDim(2);
        info.keyDim = params.q->GetViewShape().GetDim(3);
        info.hv = params.v->GetViewShape().GetDim(1);
        info.valueDim = params.v->GetViewShape().GetDim(3);
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckLayoutShapes(const Params &params, const ShapeInfo &info)
{
    if (!(SameShape(params.q, params.k) && SameShape(params.q, params.dqOut) &&
          SameShape(params.k, params.dkOut) && SameShape(params.v, params.dvOut))) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            OP_NAME, "q,k,dq,dk,v,dv", "shape mismatch",
            "dq/dk/dv must match q/k/v respectively");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const bool validVShape = info.sequenceMajor
                                 ? HasShape(params.v, {info.batch, info.tokens, info.hv, info.valueDim})
                                 : HasShape(params.v, {info.batch, info.hv, info.tokens, info.valueDim});
    if (!validVShape) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            OP_NAME, "v", ShapeText(params.v),
            "v shape must follow layout (BNSD/NTD or BSND/TND)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!(HasShape(params.g, {info.batch, info.tokens, info.hv}) &&
          HasShape(params.beta, {info.batch, info.tokens, info.hv}))) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            OP_NAME, "g,beta",
            "g=" + ShapeText(params.g) +
                ",beta=" + ShapeText(params.beta),
            "g and beta must be BSN [B,T,HV]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!HasShape(params.dO, {info.batch, info.tokens, info.hv, info.valueDim})) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            OP_NAME, "dO", ShapeText(params.dO),
            "d_o must be BSND [B,T,HV,V]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!HasShape(params.a, {info.batch, info.hv, info.tokens, params.chunkSize})) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            OP_NAME, "A", ShapeText(params.a),
            "[B,HV,T,chunkSize]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!(HasShape(params.dBetaOut, {info.batch, info.tokens, info.hv}) &&
          HasShape(params.dGOut, {info.batch, info.tokens, info.hv}))) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            OP_NAME, "dBeta,dG",
            "dBeta=" + ShapeText(params.dBetaOut) +
                ",dG=" + ShapeText(params.dGOut),
            "dBeta and dG must be [B,T,HV]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.qRstd != nullptr || params.kRstd != nullptr) {
        if (!(HasShape(params.qRstd, {info.batch, info.hk, info.tokens}) &&
              HasShape(params.kRstd, {info.batch, info.hk, info.tokens}))) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                OP_NAME, "qRstd,kRstd",
                "qRstd=" + ShapeText(params.qRstd) +
                    ",kRstd=" + ShapeText(params.kRstd),
                "q_rstd and k_rstd must both be present with BNS [B,HK,T]");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (params.betaRaw != nullptr) {
        if (!HasShape(params.betaRaw, {info.batch, info.tokens, info.hv})) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                OP_NAME, "betaRaw", ShapeText(params.betaRaw),
                "beta_raw must be BSN [B,T,HV]");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    const int64_t sequences = SequenceCount(params, info.batch);
    const int64_t stateDim0 = params.stateVFirst ? info.valueDim : info.keyDim;
    const int64_t stateDim1 = params.stateVFirst ? info.keyDim : info.valueDim;
    if (params.initialState != nullptr) {
        if (!(HasShape(params.initialState, {sequences, info.hv, stateDim0, stateDim1}) &&
              HasShape(params.dh0Out, {sequences, info.hv, stateDim0, stateDim1}))) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                OP_NAME, "initialState,dh0",
                "initialState=" + ShapeText(params.initialState) +
                    ",dh0=" + ShapeText(params.dh0Out),
                "initial_state and dh0 shapes must match state_v_first");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (params.dht != nullptr) {
        if (!HasShape(params.dht, {sequences, info.hv, stateDim0, stateDim1})) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                OP_NAME, "dht", ShapeText(params.dht),
                "dht shape must match state_v_first");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckParams(const Params &params, ShapeInfo &info)
{
    // 可选参数一旦“成对/按开关”要求存在，缺失同样属于必填为空（161001），
    // 必须放在形状校验之前，否则形状分支会把缺参报成 161002。
    if ((params.qRstd == nullptr) != (params.kRstd == nullptr) ||
        (params.useQkL2normInKernel && params.qRstd == nullptr)) {
        OP_LOGE_WITH_INVALID_INPUT(
            OP_NAME, params.qRstd == nullptr ? "q_rstd" : "k_rstd");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if ((params.initialState == nullptr) != (params.dh0Out == nullptr)) {
        OP_LOGE_WITH_INVALID_INPUT(
            OP_NAME, params.initialState == nullptr ? "initial_state" : "dh0");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if ((params.cuSeqlens == nullptr) != (params.chunkIndices == nullptr)) {
        OP_LOGE_WITH_INVALID_INPUT(
            OP_NAME, params.cuSeqlens == nullptr ? "cu_seqlens" : "chunk_indices");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (params.useBetaSigmoidInKernel && params.betaRaw == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "beta_raw");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (!IsAscend950() && !IsDav2201Device()) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            OP_NAME, "soc", "unsupported",
            "ChunkGatedDeltaRuleBwd requires NpuArch::DAV_2201 or DAV_3510");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.useGateInKernel && (params.gRaw == nullptr || params.aLog == nullptr)) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, params.gRaw == nullptr ? "gRaw" : "aLog");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (!params.useGateInKernel && params.gRaw != nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "gRaw", "requires useGateInKernel=true");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!params.useGateInKernel && (params.dALogOut != nullptr || params.dDtBiasOut != nullptr)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "gate gradients", "require raw gate");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.useGateInKernel && (!IsDav2201Device() || params.useExp2)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "raw gate", "requires DAV_2201 and natural exponential");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const bool c32 = params.chunkSize == 16 || params.chunkSize == CHUNK_32;
    if (c32 && (!IsDav2201Device() || params.q->GetDataType() != DataType::DT_FLOAT ||
                params.beta->GetDataType() != DataType::DT_FLOAT || params.g->GetDataType() != DataType::DT_FLOAT ||
                params.useGateInKernel || params.useBetaSigmoidInKernel || params.useQkL2normInKernel ||
                params.cuSeqlens || params.useExp2 || params.stateVFirst)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "chunkSize=16/32",
            std::string("chunkSize=") + std::to_string(params.chunkSize) +
                ", q=" + ge::TypeUtils::DataTypeToSerialString(params.q->GetDataType()) +
                ", g=" + ge::TypeUtils::DataTypeToSerialString(params.g->GetDataType()) +
                ", beta=" + ge::TypeUtils::DataTypeToSerialString(params.beta->GetDataType()) +
                ", useExp2=" + std::to_string(params.useExp2) + ", stateVFirst=" + std::to_string(params.stateVFirst) +
                "; requires DAV_2201 fixed FP32 K-first with external activations and natural exp");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!c32 && params.chunkSize != CHUNK_64) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            OP_NAME, "chunkSize", std::to_string(params.chunkSize), "chunkSize must be 16, 32 or 64");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!std::isfinite(params.scale)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            OP_NAME, "scale", std::to_string(params.scale), "scale must be finite");
        return ACLNN_ERR_PARAM_INVALID;
    }
    {
        const aclnnStatus checkRet = ResolveShapeInfo(params, info);
        if (checkRet != ACLNN_SUCCESS) {
            return checkRet;
        }
    }
    if (!(info.batch > 0 && info.hk > 0 && info.hv > 0 && (info.tokens > 0 || (c32 && info.tokens == 0)))) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            OP_NAME, "B/HK/HV/T",
            std::to_string(info.batch) + "," + std::to_string(info.hk) + "," +
                std::to_string(info.hv) + "," + std::to_string(info.tokens),
            "B/HK/HV must be positive; T must be positive except for empty C16/C32 sequences");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t width = c32 ? 32 : DIM_128;
    if (info.keyDim != width || info.valueDim != width) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            OP_NAME, "K/V", std::to_string(info.keyDim) + "," + std::to_string(info.valueDim),
            "K and V must both be " + std::to_string(width));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (info.hv % info.hk != 0 || info.hv / info.hk > kA5PublishedMaxG) {
        const std::string actual = "HK=" + std::to_string(info.hk) + ", HV=" + std::to_string(info.hv);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "HV/HK", actual, "integer in [1, 16]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    {
        const aclnnStatus checkStatus = CheckLayoutShapes(params, info);
        if (checkStatus != ACLNN_SUCCESS) {
            return checkStatus;
        }
    };
    {
        const aclnnStatus checkStatus = CheckMetadata(params, info.tokens);
        if (checkStatus != ACLNN_SUCCESS) {
            return checkStatus;
        }
    };
    if (params.cuSeqlens != nullptr && info.batch != 1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            OP_NAME, "B", std::to_string(info.batch), "varlen rank-4 input requires B=1");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (info.sequenceMajor && info.tokens > 0) {
        // DataCopyExtParams expresses the GM row gap in bytes. The same
        // bound protects public input gathers and gradient output scatters.
        const uint64_t rowBytes = DIM_128 * (params.q->GetDataType() == DataType::DT_FLOAT ?
                                             sizeof(float) : sizeof(uint16_t));
        const uint64_t maxHeads = std::numeric_limits<uint32_t>::max() / rowBytes + 1;
        const std::string expectedHeads = "<= " + std::to_string(maxHeads) +
            " for the uint32_t GM row gap in layout=" + params.layout;
        if (static_cast<uint64_t>(info.hk) > maxHeads) {
            OP_LOGE_FOR_INVALID_VALUE("aclnnChunkGatedDeltaRuleBwd", "q/k/dq/dk.HK",
                                      std::to_string(info.hk), expectedHeads);
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (static_cast<uint64_t>(info.hv) > maxHeads) {
            OP_LOGE_FOR_INVALID_VALUE("aclnnChunkGatedDeltaRuleBwd", "v/dv.HV",
                                      std::to_string(info.hv), expectedHeads);
            return ACLNN_ERR_PARAM_INVALID;
        }
        uint64_t remaining = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        for (uint64_t factor : {static_cast<uint64_t>(info.batch),
                                static_cast<uint64_t>(info.tokens),
                                static_cast<uint64_t>(info.hv), rowBytes}) {
            if (factor > remaining) {
                const std::string actual = "B=" + std::to_string(info.batch) +
                    ", T=" + std::to_string(info.tokens) + ", HV=" + std::to_string(info.hv);
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON("aclnnChunkGatedDeltaRuleBwd",
                    "v/dv byte address", actual,
                    "layout=" + std::string(params.layout) + " requires B*T*HV*rowBytes <= INT64_MAX");
                return ACLNN_ERR_PARAM_INVALID;
            }
            remaining /= factor;
        }
    }
    const DataType dtype = params.q->GetDataType();
    const bool fp16 = dtype == DataType::DT_FLOAT16 && IsDav2201Device();
    const bool fp32 = dtype == DataType::DT_FLOAT && IsDav2201Device();
    if (dtype != DataType::DT_BF16 && !fp16 && !fp32) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            OP_NAME, "q", ge::TypeUtils::DataTypeToSerialString(dtype),
            "expected BF16 or FP16/FP32 on DAV_2201");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!(params.k->GetDataType() == dtype && params.v->GetDataType() == dtype &&
          params.a->GetDataType() == dtype && params.dO->GetDataType() == dtype &&
          params.dqOut->GetDataType() == dtype && params.dkOut->GetDataType() == dtype &&
          params.dvOut->GetDataType() == dtype)) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            OP_NAME, "q,k,v,A,dO,dq,dk,dv",
            ge::TypeUtils::DataTypeToSerialString(dtype),
            "main tensors must all match q dtype");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if ((fp16 || fp32) && (params.useExp2 || params.stateVFirst)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            OP_NAME, "FP16/FP32 flags", "enabled",
            "FP16/FP32 requires natural exponential and K-first state");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const bool validGType = params.g->GetDataType() == DataType::DT_BF16 ||
                            params.g->GetDataType() == DataType::DT_FLOAT ||
                            (fp16 && params.g->GetDataType() == DataType::DT_FLOAT16);
    const bool validBetaType = params.beta->GetDataType() == DataType::DT_BF16 ||
                               params.beta->GetDataType() == DataType::DT_FLOAT ||
                               (fp16 && params.beta->GetDataType() == DataType::DT_FLOAT16);
    const auto betaGradType = params.useBetaSigmoidInKernel
        ? params.betaRaw->GetDataType() : params.beta->GetDataType();
    if (!(validGType && validBetaType &&
          params.dGOut->GetDataType() ==
              (params.useGateInKernel ? params.gRaw->GetDataType() : params.g->GetDataType()) &&
          params.dBetaOut->GetDataType() == betaGradType)) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            OP_NAME, "g,beta,dG,dBeta",
            std::string("g=") + ge::TypeUtils::DataTypeToSerialString(params.g->GetDataType()) +
                ",beta=" + ge::TypeUtils::DataTypeToSerialString(params.beta->GetDataType()),
            "g/beta must use BF16, FP32, or FP16 on the FP16 path. Each gradient must match its input dtype");
        return ACLNN_ERR_PARAM_INVALID;
    }
    // 重复的空值检查已前移到 CheckRequiredInputs（形状校验之前）。
    if (!params.useQkL2normInKernel && (params.qRstd != nullptr || params.kRstd != nullptr)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            OP_NAME, "qRstd,kRstd", "present",
            "q_rstd and k_rstd require Q/K L2Norm backward");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!params.useBetaSigmoidInKernel && params.betaRaw != nullptr) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            OP_NAME, "betaRaw", "present", "beta_raw requires beta sigmoid backward");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (params.qRstd != nullptr) {
        if (!(params.qRstd->GetDataType() == DataType::DT_FLOAT &&
              params.kRstd->GetDataType() == DataType::DT_FLOAT)) {
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                OP_NAME, "qRstd,kRstd",
                std::string("qRstd=") + ge::TypeUtils::DataTypeToSerialString(params.qRstd->GetDataType()) +
                    ",kRstd=" + ge::TypeUtils::DataTypeToSerialString(params.kRstd->GetDataType()),
                "q_rstd and k_rstd must use FP32");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (params.betaRaw != nullptr) {
        const auto rawType = params.betaRaw->GetDataType();
        const auto cacheType = params.beta->GetDataType();
        const bool mixedBeta = IsDav2201Device() && params.chunkSize == 64 &&
            cacheType == DataType::DT_FLOAT && rawType == dtype;
        if (rawType != cacheType && !mixedBeta) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                OP_NAME, "betaRaw", ge::TypeUtils::DataTypeToSerialString(params.betaRaw->GetDataType()),
                "beta_raw must match beta, or match q with a FP32 beta cache on DAV_2201 C64");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    const bool allowFp32State = fp16 || (dtype == DataType::DT_BF16 && IsDav2201Device() &&
        params.chunkSize == 64 && !params.stateVFirst);
    const auto validStateType = [dtype, allowFp32State](DataType stateType) {
        return stateType == dtype || (allowFp32State && stateType == DataType::DT_FLOAT);
    };
    if (params.initialState != nullptr) {
        const auto stateType = params.initialState->GetDataType();
        if (!validStateType(stateType) || params.dh0Out->GetDataType() != stateType) {
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                OP_NAME, "initialState,dh0",
                ge::TypeUtils::DataTypeToSerialString(params.initialState->GetDataType()),
                "dh0 must match initial_state, which can also be FP32 on supported DAV_2201 paths");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        if (params.dh0Out != nullptr) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                OP_NAME, "dh0Out", "present", "dh0 output requires initial_state");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (params.dht != nullptr) {
        if (!validStateType(params.dht->GetDataType())) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                OP_NAME, "dht", ge::TypeUtils::DataTypeToSerialString(params.dht->GetDataType()),
                "dht must use the main dtype or FP32 on supported DAV_2201 paths");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus MakeOutputContiguousArch22(const aclTensor *&tensor, aclOpExecutor *executor)
{
    if (tensor != nullptr && !IsContiguous(tensor)) {
        tensor = executor->AllocTensor(tensor->GetViewShape(), tensor->GetDataType(), Format::FORMAT_ND);
        if (!(tensor != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: allocating A2/A3 contiguous output failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CopyOutputArch22(const aclTensor *src, const aclTensor *dst, aclOpExecutor *executor)
{
    if (dst != nullptr && src != dst) {
        return ViewCopy(src, dst, executor);
    }
    return ACLNN_SUCCESS;
}

const aclTensor *GateInputFp32(const aclTensor *value, aclOpExecutor *executor)
{
    if (MakeContiguous(value, executor) != ACLNN_SUCCESS || value == nullptr) {
        return nullptr;
    }
    return value->GetDataType() == DataType::DT_FLOAT ? value : l0op::Cast(value, DataType::DT_FLOAT, executor);
}

aclnnStatus CopyGateReduction(const aclTensor *values, const aclTensor *output, aclOpExecutor *executor)
{
    const std::array<int64_t, 2> reduceDims = {0, 1};
    const aclIntArray *axes = executor->AllocIntArray(reduceDims.begin(), reduceDims.size());
    const aclTensor *sum = axes == nullptr ? nullptr : l0op::ReduceSumOp(values, axes, false, executor);
    if (sum != nullptr && output->GetDataType() != DataType::DT_FLOAT) {
        sum = l0op::Cast(sum, output->GetDataType(), executor);
    }
    return ViewCopy(sum, output, executor);
}

// Finalize has already applied the reverse chunk scan. This is the
// pointwise chain rule for g_act = -exp(A_log) * softplus(g_raw + dt_bias).
const aclTensor *RawGateGradient(const Params &params, const aclTensor *dActivated, aclOpExecutor *executor)
{
    const aclTensor *raw = GateInputFp32(params.gRaw, executor);
    const aclTensor *aLog = GateInputFp32(params.aLog, executor);
    const aclTensor *bias = GateInputFp32(params.dtBias, executor);
    if (dActivated == nullptr || raw == nullptr || aLog == nullptr ||
        (params.dtBias != nullptr && bias == nullptr)) {
        return nullptr;
    }
    const aclTensor *x = bias == nullptr ? raw : l0op::Add(raw, bias, executor);
    const aclScalar *zeroScalar = executor->AllocScalar(0.0f);
    const aclScalar *oneScalar = executor->AllocScalar(1.0f);
    if (x == nullptr || zeroScalar == nullptr || oneScalar == nullptr) {
        return nullptr;
    }
    const aclTensor *zero = executor->ConvertToTensor(zeroScalar, DataType::DT_FLOAT);
    const aclTensor *one = executor->ConvertToTensor(oneScalar, DataType::DT_FLOAT);
    if (zero == nullptr || one == nullptr) {
        return nullptr;
    }
    const aclTensor *aExp = l0op::Exp(aLog, executor);
    const aclTensor *negativeA = aExp == nullptr ? nullptr : l0op::Neg(aExp, executor);
    const aclTensor *scaled = negativeA == nullptr ? nullptr : l0op::Mul(dActivated, negativeA, executor);
    const aclTensor *absX = l0op::Abs(x, executor);
    const aclTensor *negAbsX = absX == nullptr ? nullptr : l0op::Neg(absX, executor);
    const aclTensor *expNegAbsX = negAbsX == nullptr ? nullptr : l0op::Exp(negAbsX, executor);
    const aclTensor *minX = l0op::Minimum(x, zero, executor);
    const aclTensor *numerator = minX == nullptr ? nullptr : l0op::Exp(minX, executor);
    const aclTensor *denominator = expNegAbsX == nullptr ? nullptr : l0op::Add(expNegAbsX, one, executor);
    if (scaled == nullptr || numerator == nullptr || denominator == nullptr) {
        return nullptr;
    }
    const aclTensor *sigmoid = l0op::Div(numerator, denominator, executor);
    const aclTensor *dRaw = sigmoid == nullptr ? nullptr : l0op::Mul(scaled, sigmoid, executor);
    if (dRaw == nullptr) {
        return nullptr;
    }
    if (params.dALogOut != nullptr) {
        const aclTensor *logTerm = l0op::Log1p(expNegAbsX, executor);
        const aclTensor *positiveX = l0op::Maximum(x, zero, executor);
        const aclTensor *softplus = logTerm == nullptr || positiveX == nullptr ? nullptr :
            l0op::Add(logTerm, positiveX, executor);
        const aclTensor *contribution = softplus == nullptr ? nullptr : l0op::Mul(scaled, softplus, executor);
        if (contribution == nullptr || CopyGateReduction(contribution, params.dALogOut, executor) != ACLNN_SUCCESS) {
            return nullptr;
        }
    }
    if (params.dDtBiasOut != nullptr && CopyGateReduction(dRaw, params.dDtBiasOut, executor) != ACLNN_SUCCESS) {
        return nullptr;
    }
    return dRaw;
}

OP_TYPE_REGISTER(ChunkGdnBwdC32);

constexpr uint64_t DH0_ALIAS = uint64_t{1} << 5;

uint64_t BackwardOutputAliasMask(const Params &p)
{
    const std::array<const aclTensor *, 16> inputs = {
        p.q, p.k, p.v, p.g, p.beta, p.a, p.dO, p.initialState, p.dht, p.qRstd, p.kRstd,
        p.betaRaw, p.aLog, p.dtBias, p.gRaw, nullptr};
    const std::array<const aclTensor *, 5> outputs = {p.dqOut, p.dkOut, p.dvOut, p.dBetaOut, p.dGOut};
    const auto mask = GDN::FinalizeHostArch22::GetOutputAliasMask(inputs, outputs);
    if ((p.chunkSize == 16 || p.chunkSize == CHUNK_32) && p.dh0Out != nullptr) {
        // Include dh0 in the executor cache key before inputs are transformed.
        const auto overlaps = [&](const aclTensor *x) {
            return GDN::FinalizeHostArch22::TensorViewsMayOverlap(p.dh0Out, x);
        };
        if (std::any_of(inputs.begin(), inputs.end(), overlaps) ||
            std::any_of(outputs.begin(), outputs.end(), overlaps)) {
            return mask | DH0_ALIAS;
        }
    }
    return mask;
}

aclnnStatus LaunchC32(const Params &p, const ShapeInfo &info, const aclTensor *dO,
                      const aclTensor *g, const aclTensor *beta, uint64_t outputAliasMask,
                      aclOpExecutor *executor)
{
    const auto alloc = [executor](const op::Shape &shape) {
        return executor->AllocTensor(shape, DataType::DT_FLOAT, Format::FORMAT_ND);
    };
    const auto head = [&](const aclTensor *x) {
        return info.sequenceMajor ? TransposeContiguous(x, {0, 2, 1, 3}, executor) : x;
    };
    const auto *q = head(p.q);
    const auto *k = head(p.k);
    const auto *v = head(p.v);
    if (!q || !k || !v) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "C16/C32 q/k/v", "failed to prepare contiguous BNSD inputs");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    const auto *h0 = p.initialState ? p.initialState : alloc(MakeShape({1}));
    const auto *dht = p.dht ? p.dht : alloc(MakeShape({1}));
    // The finalize mask covers dq, dk, dv, dBeta and dG. Scalar gradients
    // already have private head-major buffers. Check the optional dh0 separately.
    const auto gradient = [&](const aclTensor *output, const aclTensor *input, size_t index) -> const aclTensor * {
        if (info.sequenceMajor || !IsContiguous(output) || (outputAliasMask & (uint64_t{1} << index))) {
            return alloc(input->GetViewShape());
        }
        return output;
    };
    const auto *dq = gradient(p.dqOut, q, 0);
    const auto *dk = gradient(p.dkOut, k, 1);
    const auto *dv = gradient(p.dvOut, v, 2);
    const aclTensor *dh0 = p.dh0Out;
    if (dh0 == nullptr) {
        dh0 = alloc(MakeShape({1}));
    } else if (!IsContiguous(dh0) || (outputAliasMask & DH0_ALIAS)) {
        dh0 = alloc(dh0->GetViewShape());
    }
    const auto *db = alloc(beta->GetViewShape());
    const auto *dg = alloc(g->GetViewShape());
    if (!h0 || !dht || !dh0 || !dq || !dk || !dv || !db || !dg) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "C16/C32 workspace", "failed to allocate state or gradient buffers");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ChunkGdnBwdC32,
        OP_INPUT(q, k, v, g, beta, p.a, dO, h0, dht), OP_OUTPUT(dq, dk, dv, db, dg, dh0), OP_ATTR(p.scale));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "ADD_TO_LAUNCHER_LIST_AICORE ChunkGdnBwdC32",
            std::string("status=") + std::to_string(ret) + ", expected ACLNN_SUCCESS for FP32 C16/C32 backward");
        return ret;
    }
    // ViewCopy can rebind a contiguous destination to the kernel output.
    // Use a real copy for aliases, in the public last-writer order.
    const auto restore = [&](const aclTensor *src, const aclTensor *dst, size_t index) {
        if (src && dst && IsContiguous(dst) && (outputAliasMask & (uint64_t{1} << index))) {
            return op::CopyNpuToNpu(src, dst, executor);
        }
        return CopyOutputArch22(src, dst, executor);
    };
    if (restore(head(dq), p.dqOut, 0) != ACLNN_SUCCESS ||
        restore(head(dk), p.dkOut, 1) != ACLNN_SUCCESS ||
        restore(head(dv), p.dvOut, 2) != ACLNN_SUCCESS ||
        restore(TransposeContiguous(db, {0, 2, 1}, executor), p.dBetaOut, 3) != ACLNN_SUCCESS ||
        restore(TransposeContiguous(dg, {0, 2, 1}, executor), p.dGOut, 4) != ACLNN_SUCCESS ||
        restore(dh0, p.dh0Out, 5) != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "C16/C32 outputs", "failed to restore the public gradient layout or storage");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

// With no tokens the state transition is the identity. Only dh0 has data.
static aclnnStatus EmptyChunkGradient(const Params &params, aclOpExecutor *executor)
{
    ShapeInfo info;
    const auto status = CheckParams(params, info);
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    const aclTensor *src = params.dht;
    if (src == nullptr) {
        const int64_t sizes[] = {info.batch, info.hv, info.keyDim, info.valueDim};
        const auto *dims = executor->AllocIntArray(sizes, 4);
        const auto *zero = executor->AllocScalar(0.0f);
        const auto *shape = dims ? executor->ConvertToTensor(dims, DataType::DT_INT32) : nullptr;
        const auto *value = zero ? executor->ConvertToTensor(zero, DataType::DT_FLOAT) : nullptr;
        if (shape && value) {
            src = l0op::Fill(shape, value, dims, executor);
        }
    }
    if (src == nullptr || l0op::ViewCopy(src, params.dh0Out, executor) == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "dh0", "failed to initialize the state gradient for zero-token C16/C32");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

namespace gdn_bwd {

aclnnStatus aclnnChunkGatedDeltaRuleBwdGetWorkspaceSize(
    Params params, uint64_t finalizeOutputTemporaryMask, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (workspaceSize == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "workspaceSize");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    const aclTensor *dh0OutOptional = params.dh0Out;
    const aclnnStatus requiredStatus = CheckRequiredInputs(params);
    if (requiredStatus != ACLNN_SUCCESS) {
        return requiredStatus;
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME,
                           "%s: CREATE_EXECUTOR returned nullptr; propagate the resource first error.", __func__);
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    aclOpExecutor *executorPtr = uniqueExecutor.get();
    if (CheckZeroShape(params, workspaceSize) != ACLNN_SUCCESS) {
        if (params.useGateInKernel) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "raw gate", "requires nonempty input");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if ((params.chunkSize == 16 || params.chunkSize == CHUNK_32) && IsDav2201Device() &&
            params.dh0Out != nullptr && !params.dh0Out->IsEmpty() &&
            params.g->GetViewShape().GetDimNum() == 3 && params.g->GetViewShape().GetDim(1) == 0) {
            const auto status = EmptyChunkGradient(params, executorPtr);
            if (status != ACLNN_SUCCESS) {
                return status;
            }
            *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        }
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    ShapeInfo info;
    {
        const aclnnStatus checkStatus = CheckParams(params, info);
        if (checkStatus != ACLNN_SUCCESS) {
            return checkStatus;
        }
    };
    if (params.useGateInKernel) {
        const auto floating = [](const aclTensor *tensor) {
            const auto dtype = tensor->GetDataType();
            return dtype == DataType::DT_FLOAT || dtype == DataType::DT_FLOAT16 || dtype == DataType::DT_BF16;
        };
        const auto validVector = [&info, &floating](const aclTensor *tensor) {
            return tensor == nullptr || (HasShape(tensor, {info.hv}) && floating(tensor));
        };
        if (params.g->GetDataType() != DataType::DT_FLOAT ||
            !HasShape(params.gRaw, {info.batch, info.tokens, info.hv}) || !floating(params.gRaw) ||
            !validVector(params.aLog) || !validVector(params.dtBias) ||
            (params.dALogOut != nullptr && (!validVector(params.dALogOut) ||
                params.dALogOut->GetDataType() != params.aLog->GetDataType())) ||
            (params.dDtBiasOut != nullptr && (params.dtBias == nullptr || !validVector(params.dDtBiasOut) ||
                params.dDtBiasOut->GetDataType() != params.dtBias->GetDataType()))) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "raw gate",
                "requires FP32 cumulative gate, [B,T,HV] floating logits and matching [HV] parameters/gradients");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    const char *qkvLayout = info.sequenceMajor ? "BSND" : "BNSD";

    // 保持内部错误原码：Contiguous 失败是执行器/l0op 内部失败（561103），
    // 不能改写成“参数非法”（161002），否则调用方会把内部失败误判为入参问题。
    const aclnnStatus qContiguous = MakeContiguous(params.q, executorPtr);
    if (qContiguous != ACLNN_SUCCESS) {
        return qContiguous;
    }
    const aclnnStatus kContiguous = MakeContiguous(params.k, executorPtr);
    if (kContiguous != ACLNN_SUCCESS) {
        return kContiguous;
    }
    const aclnnStatus vContiguous = MakeContiguous(params.v, executorPtr);
    if (vContiguous != ACLNN_SUCCESS) {
        return vContiguous;
    }
    const aclnnStatus gContiguous = MakeContiguous(params.g, executorPtr);
    if (gContiguous != ACLNN_SUCCESS) {
        return gContiguous;
    }
    const aclnnStatus betaContiguous = MakeContiguous(params.beta, executorPtr);
    if (betaContiguous != ACLNN_SUCCESS) {
        return betaContiguous;
    }
    const aclnnStatus aContiguous = MakeContiguous(params.a, executorPtr);
    if (aContiguous != ACLNN_SUCCESS) {
        return aContiguous;
    }
    const aclnnStatus dOContiguous = MakeContiguous(params.dO, executorPtr);
    if (dOContiguous != ACLNN_SUCCESS) {
        return dOContiguous;
    }
    const aclnnStatus initialStateContiguous = MakeContiguous(params.initialState, executorPtr);
    if (initialStateContiguous != ACLNN_SUCCESS) {
        return initialStateContiguous;
    }
    const aclnnStatus dhtContiguous = MakeContiguous(params.dht, executorPtr);
    if (dhtContiguous != ACLNN_SUCCESS) {
        return dhtContiguous;
    }
    const aclnnStatus qRstdContiguous = MakeContiguous(params.qRstd, executorPtr);
    if (qRstdContiguous != ACLNN_SUCCESS) {
        return qRstdContiguous;
    }
    const aclnnStatus kRstdContiguous = MakeContiguous(params.kRstd, executorPtr);
    if (kRstdContiguous != ACLNN_SUCCESS) {
        return kRstdContiguous;
    }
    const aclnnStatus betaRawContiguous = MakeContiguous(params.betaRaw, executorPtr);
    if (betaRawContiguous != ACLNN_SUCCESS) {
        return betaRawContiguous;
    }

    if (params.chunkSize == 16 || params.chunkSize == CHUNK_32) {
        // Tiling and Transpose inspect the storage shape. A contiguous slice
        // may still refer to a larger allocation, even when its offset is zero.
        for (auto *slot : {&params.q, &params.k, &params.v, &params.g, &params.beta,
                           &params.a, &params.dO, &params.initialState, &params.dht}) {
            const auto *input = *slot;
            if (!input || input->GetStorageShape() == input->GetViewShape()) {
                continue;
            }
            auto *view = executorPtr->CreateView(input, input->GetViewShape(), input->GetViewOffset());
            if (!view) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "C16/C32 inputs", "failed to create a logical view of a contiguous input");
                return ACLNN_ERR_INNER_NULLPTR;
            }
            view->SetStorageShape(input->GetViewShape());
            view->SetOriginalShape(input->GetViewShape());
            *slot = view;
        }
    }

    const aclTensor *qHead = params.q;
    const aclTensor *kHead = params.k;
    const aclTensor *vHead = params.v;
    const bool usePreloadState = qHead->GetDataType() != DataType::DT_BF16;
    const bool fp32State =
        (params.initialState != nullptr && params.initialState->GetDataType() == DataType::DT_FLOAT) ||
        (params.dht != nullptr && params.dht->GetDataType() == DataType::DT_FLOAT);
    const bool useFp32Gate = usePreloadState || fp32State || params.g->GetDataType() == DataType::DT_FLOAT ||
                             params.beta->GetDataType() == DataType::DT_FLOAT;
    const DataType gateType = useFp32Gate ? DataType::DT_FLOAT : DataType::DT_BF16;
    const aclTensor *initialStateKv = params.initialState;
    const aclTensor *dOHead = TransposeContiguous(params.dO, {0, 2, 1, 3}, executorPtr);
    // Scalar inputs enter as BSN. Compute all gate paths at their common higher precision in BNS.
    const aclTensor *gCompute = params.g->GetDataType() == gateType
                                    ? params.g
                                    : l0op::Cast(params.g, gateType, executorPtr);
    const aclTensor *betaCompute = params.beta->GetDataType() == gateType
                                       ? params.beta
                                       : l0op::Cast(params.beta, gateType, executorPtr);
    const aclTensor *betaRawCompute = params.betaRaw;
    if (betaRawCompute != nullptr && betaRawCompute->GetDataType() != gateType) {
        betaRawCompute = l0op::Cast(betaRawCompute, gateType, executorPtr);
    }

    const aclTensor *gHead = TransposeContiguous(gCompute, {0, 2, 1}, executorPtr);
    const aclTensor *betaHead = TransposeContiguous(betaCompute, {0, 2, 1}, executorPtr);
    const aclTensor *betaRawHead = TransposeContiguous(betaRawCompute, {0, 2, 1}, executorPtr);

    if (!(qHead != nullptr && kHead != nullptr && vHead != nullptr && dOHead != nullptr &&
                   gHead != nullptr && betaHead != nullptr &&
                   (!params.useBetaSigmoidInKernel || betaRawHead != nullptr))) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "inputs", "failed to convert the input layout");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (params.chunkSize == 16 || params.chunkSize == CHUNK_32) {
        const auto status = LaunchC32(params, info, dOHead, gHead, betaHead, finalizeOutputTemporaryMask, executorPtr);
        if (status != ACLNN_SUCCESS) {
            return status;
        }
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    if (params.stateVFirst) {
        initialStateKv = TransposeContiguous(params.initialState, {0, 1, 3, 2}, executorPtr);
        if (!(params.initialState == nullptr || initialStateKv != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: state layout conversion failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    }
    const int64_t chunks = ChunkCount(params, info.tokens);
    const DataType dtype = qHead->GetDataType();
    const op::Shape vShape = MakeShape({info.batch, info.hv, info.tokens, info.valueDim});
    const op::Shape gateShape = MakeShape({info.batch, info.hv, info.tokens});
    const op::Shape wShape = MakeShape({info.batch, info.hv, info.tokens, info.keyDim});
    const op::Shape hShape = MakeShape({info.batch, chunks, info.hv, info.keyDim, info.valueDim});
    const op::Shape hChunkShape = MakeShape({info.batch, chunks, info.hv, info.keyDim, info.valueDim});

    const aclTensor *w = executorPtr->AllocTensor(wShape, dtype, Format::FORMAT_ND);
    const aclTensor *u = executorPtr->AllocTensor(vShape, dtype, Format::FORMAT_ND);
    const aclTensor *dvLocal = executorPtr->AllocTensor(vShape, dtype, Format::FORMAT_ND);
    const aclTensor *h = executorPtr->AllocTensor(hChunkShape, dtype, Format::FORMAT_ND);
    const aclTensor *vNew = executorPtr->AllocTensor(vShape, dtype, Format::FORMAT_ND);
    const aclTensor *dh = executorPtr->AllocTensor(hShape, dtype, Format::FORMAT_ND);
    const aclTensor *dv2 = executorPtr->AllocTensor(vShape, dtype, Format::FORMAT_ND);

    const aclTensor *dqHead = params.dqOut;
    const aclTensor *dkHead = params.dkOut;
    const aclTensor *dvHead = params.dvOut;
    const aclTensor *dBetaHead = executorPtr->AllocTensor(gateShape, gateType, Format::FORMAT_ND);
    const aclTensor *dGHead = executorPtr->AllocTensor(gateShape, gateType, Format::FORMAT_ND);
    if (!(w != nullptr && u != nullptr && dvLocal != nullptr && h != nullptr &&
                   vNew != nullptr && dh != nullptr && dv2 != nullptr && dqHead != nullptr &&
                   dkHead != nullptr && dvHead != nullptr && dBetaHead != nullptr && dGHead != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: allocating composite intermediate tensors failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    if (IsDav2201Device()) {
        if (!(MakeOutputContiguousArch22(dqHead, executorPtr) == ACLNN_SUCCESS)) {
            OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: MakeOutputContiguousArch22(dqHead, executorPtr) == ACLNN_SUCCESS failed", __func__);
            return ACLNN_ERR_INNER_NULLPTR;
        }
        if (!(MakeOutputContiguousArch22(dkHead, executorPtr) == ACLNN_SUCCESS)) {
            OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: MakeOutputContiguousArch22(dkHead, executorPtr) == ACLNN_SUCCESS failed", __func__);
            return ACLNN_ERR_INNER_NULLPTR;
        }
        if (!(MakeOutputContiguousArch22(dvHead, executorPtr) == ACLNN_SUCCESS)) {
            OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: MakeOutputContiguousArch22(dvHead, executorPtr) == ACLNN_SUCCESS failed", __func__);
            return ACLNN_ERR_INNER_NULLPTR;
        }
        // params 是本次调用的私有副本；仅 A2/A3 用连续 dh0 暂存。
        if (!(MakeOutputContiguousArch22(params.dh0Out, executorPtr) == ACLNN_SUCCESS)) {
            OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: MakeOutputContiguousArch22(params.dh0Out, executorPtr) == ACLNN_SUCCESS failed", __func__);
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    // A2/A3 直接复用融合算子 ChunkGdnBwdIntra：BF16/FP32 gate、use_exp2 与
    // varlen（空序列无 chunk 记录，天然跳过）均由内核原生处理。
    const auto intraResult = l0op::ChunkGdnBwdIntra(
        qHead, kHead, vHead, gHead, betaHead, params.a, dOHead,
        params.cuSeqlens, params.chunkIndices, params.scale, params.chunkSize,
        params.useExp2, w, u, dvLocal, executorPtr, qkvLayout);
    if (!(intraResult[0] != nullptr && intraResult[1] != nullptr &&
                   intraResult[2] != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ChunkGdnBwdIntra composition failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    std::array<const aclTensor *, 3> fwdHResult{};
    if (usePreloadState) {
        // FP16/FP32 state recompute takes head-major K and preserves FP32 initial state.
        const aclTensor *kForState = info.sequenceMajor
            ? TransposeContiguous(kHead, {0, 2, 1, 3}, executorPtr) : kHead;
        const int64_t seqCount = params.cuSeqlens == nullptr
            ? info.batch : static_cast<int64_t>(params.cuSeqlens->Size()) - 1;
        const auto stateType = initialStateKv == nullptr ? DataType::DT_FLOAT : initialStateKv->GetDataType();
        const aclTensor *unusedFinalState = executorPtr->AllocTensor(
            MakeShape({seqCount, info.hv, info.keyDim, info.valueDim}), stateType, Format::FORMAT_ND);
        if (kForState == nullptr || unusedFinalState == nullptr) {
            OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: state recompute setup failed.", __func__);
            return ACLNN_ERR_INNER_NULLPTR;
        }
        fwdHResult = l0op::ChunkGatedDeltaRuleFwdH(
            kForState, w, u, gHead, nullptr, initialStateKv, params.cuSeqlens,
            params.chunkIndices, false, params.chunkSize, h, vNew, unusedFinalState, executorPtr);
    } else {
        fwdHResult = l0op::ChunkFwdH(
            kHead, w, u, gHead, nullptr, initialStateKv,
            params.cuSeqlens, params.chunkIndices, false, params.chunkSize, true,
            params.useExp2, false, h, vNew, nullptr, executorPtr, qkvLayout);
    }
    if (!(fwdHResult[0] != nullptr && fwdHResult[1] != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ChunkFwdH composition failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    const auto dhuResult = l0op::ChunkGatedDeltaRuleBwdDhu(
        qHead, kHead, w, dOHead, dvLocal, gHead, nullptr,
        params.initialState, params.dht, params.cuSeqlens, params.chunkIndices,
        params.scale, params.chunkSize, params.useExp2, params.stateVFirst, dh, params.dh0Out,
        dv2, executorPtr, qkvLayout);
    if (!(dhuResult[0] != nullptr && dhuResult[1] != nullptr &&
                   dhuResult[2] != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ChunkGatedDeltaRuleBwdDhu composition failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    const std::array<const aclTensor *, 5> finalizeOutputs = {dqHead, dkHead, dvHead, dBetaHead, dGHead};
    auto kernelOutputs = finalizeOutputs;
    if (IsDav2201Device()) {
        const aclnnStatus status = GDN::FinalizeHostArch22::PrepareOutputs(
            finalizeOutputs, finalizeOutputTemporaryMask, executorPtr, kernelOutputs);
        if (status != ACLNN_SUCCESS) {
            return status;
        }
    }

    const auto finalizeResult = l0op::ChunkGatedDeltaRuleBwdFinalize(
        qHead, kHead, vHead, vNew, dOHead, dv2, gHead, betaHead, h, dh,
        params.a, params.qRstd, params.kRstd, betaRawHead, params.cuSeqlens,
        params.chunkIndices, params.scale, params.chunkSize,
        params.useQkL2normInKernel, params.useBetaSigmoidInKernel,
        false, false, params.useExp2,
        kernelOutputs[0], kernelOutputs[1], kernelOutputs[2], kernelOutputs[3], kernelOutputs[4], executorPtr, qkvLayout);
    for (const aclTensor *tensor : finalizeResult) {
        if (!(tensor != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ChunkGatedDeltaRuleBwdFinalize composition failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    }

    if (IsDav2201Device()) {
        const aclnnStatus status = GDN::FinalizeHostArch22::CopyOutputs(
            finalizeResult, finalizeOutputs, executorPtr);
        if (status != ACLNN_SUCCESS) {
            return status;
        }
    }

    if (IsDav2201Device()) {
            if (!(CopyOutputArch22(dqHead, params.dqOut, executorPtr) == ACLNN_SUCCESS)) {
                OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: CopyOutputArch22(dqHead, params.dqOut, executorPtr) == ACLNN_SUCCESS failed", __func__);
                return ACLNN_ERR_INNER_NULLPTR;
            }
            if (!(CopyOutputArch22(dkHead, params.dkOut, executorPtr) == ACLNN_SUCCESS)) {
                OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: CopyOutputArch22(dkHead, params.dkOut, executorPtr) == ACLNN_SUCCESS failed", __func__);
                return ACLNN_ERR_INNER_NULLPTR;
            }
            if (!(CopyOutputArch22(dvHead, params.dvOut, executorPtr) == ACLNN_SUCCESS)) {
                OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: CopyOutputArch22(dvHead, params.dvOut, executorPtr) == ACLNN_SUCCESS failed", __func__);
                return ACLNN_ERR_INNER_NULLPTR;
            }
        if (!(CopyOutputArch22(params.dh0Out, dh0OutOptional, executorPtr) == ACLNN_SUCCESS)) {
            OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: CopyOutputArch22(params.dh0Out, dh0OutOptional, executorPtr) == ACLNN_SUCCESS failed", __func__);
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    const aclTensor *dBetaSequence = TransposeContiguous(dBetaHead, {0, 2, 1}, executorPtr);
    const aclTensor *dGSequence = TransposeContiguous(dGHead, {0, 2, 1}, executorPtr);
    if (dBetaSequence != nullptr && dBetaSequence->GetDataType() != params.dBetaOut->GetDataType()) {
        dBetaSequence = l0op::Cast(dBetaSequence, params.dBetaOut->GetDataType(), executorPtr);
    }
    if (params.useGateInKernel) {
        dGSequence = RawGateGradient(params, dGSequence, executorPtr);
    }
    if (dGSequence != nullptr && dGSequence->GetDataType() != params.dGOut->GetDataType()) {
        dGSequence = l0op::Cast(dGSequence, params.dGOut->GetDataType(), executorPtr);
    }
    if (!(ViewCopy(dBetaSequence, params.dBetaOut, executorPtr) == ACLNN_SUCCESS)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ViewCopy(dBetaSequence, params.dBetaOut, executorPtr) == ACLNN_SUCCESS failed", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(ViewCopy(dGSequence, params.dGOut, executorPtr) == ACLNN_SUCCESS)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ViewCopy(dGSequence, params.dGOut, executorPtr) == ACLNN_SUCCESS failed", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

} // namespace gdn_bwd

} // namespace

extern "C" aclnnStatus aclnnChunkGatedDeltaRuleBwdGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *g, const aclTensor *beta, const aclTensor *a,
    const aclTensor *dO, const aclTensor *initialStateOptional,
    const aclTensor *dhtOptional, const aclTensor *qRstdOptional,
    const aclTensor *kRstdOptional, const aclTensor *betaRawOptional,
    const aclTensor *aLogOptional, const aclTensor *dtBiasOptional,
    const aclIntArray *cuSeqlensOptional, const aclIntArray *chunkIndicesOptional,
    const char *layout, double scale, int64_t chunkSize, bool useExp2,
    bool useGateInKernel, bool useQkL2normInKernel,
    bool useBetaSigmoidInKernel, bool stateVFirst,
    const aclTensor *dqOut, const aclTensor *dkOut, const aclTensor *dvOut,
    const aclTensor *dBetaOut, const aclTensor *dGOut,
    const aclTensor *dh0OutOptional, const aclTensor *dALogOutOptional,
    const aclTensor *dDtBiasOutOptional, uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    Params params{q, k, v, g, beta, a, dO, initialStateOptional, dhtOptional,
                  qRstdOptional, kRstdOptional, betaRawOptional,
                  aLogOptional, dtBiasOptional,
                  cuSeqlensOptional, chunkIndicesOptional, layout, scale,
                  chunkSize, useExp2, useGateInKernel,
                  useQkL2normInKernel, useBetaSigmoidInKernel, stateVFirst,
                  dqOut, dkOut, dvOut, dBetaOut, dGOut, dh0OutOptional,
                  dALogOutOptional, dDtBiasOutOptional};
    if (IsDav2201Device()) {
        const uint64_t finalizeOutputTemporaryMask = BackwardOutputAliasMask(params);
        L2_DFX_PHASE_1(
            aclnnChunkGatedDeltaRuleBwd,
            DFX_IN(q, k, v, g, beta, a, dO, initialStateOptional, dhtOptional,
                   qRstdOptional, kRstdOptional, betaRawOptional, aLogOptional,
                   dtBiasOptional, cuSeqlensOptional, chunkIndicesOptional,
                   layout, scale, chunkSize, useExp2,
                   useGateInKernel, useQkL2normInKernel,
                   useBetaSigmoidInKernel, stateVFirst, finalizeOutputTemporaryMask),
            DFX_OUT(dqOut, dkOut, dvOut, dBetaOut, dGOut, dh0OutOptional,
                    dALogOutOptional, dDtBiasOutOptional));
        return gdn_bwd::aclnnChunkGatedDeltaRuleBwdGetWorkspaceSize(
            params, finalizeOutputTemporaryMask, workspaceSize, executor);
    }
    L2_DFX_PHASE_1(
        aclnnChunkGatedDeltaRuleBwd,
        DFX_IN(q, k, v, g, beta, a, dO, initialStateOptional, dhtOptional,
               qRstdOptional, kRstdOptional, betaRawOptional, aLogOptional,
               dtBiasOptional, cuSeqlensOptional, chunkIndicesOptional,
               layout, scale, chunkSize, useExp2,
               useGateInKernel, useQkL2normInKernel,
               useBetaSigmoidInKernel, stateVFirst),
        DFX_OUT(dqOut, dkOut, dvOut, dBetaOut, dGOut, dh0OutOptional,
                dALogOutOptional, dDtBiasOutOptional));
    return gdn_bwd::aclnnChunkGatedDeltaRuleBwdGetWorkspaceSize(params, 0, workspaceSize, executor);
}

extern "C" aclnnStatus aclnnChunkGatedDeltaRuleBwd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnChunkGatedDeltaRuleBwd);
    const aclnnStatus runRet = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    if (runRet != ACLNN_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: operator launch failed, rc=%d", __func__,
                               static_cast<int>(runRet));
        return runRet;
    }
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnChunkGatedDeltaRuleBwdRawGateGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *g, const aclTensor *beta, const aclTensor *a,
    const aclTensor *dO, const aclTensor *initialStateOptional,
    const aclTensor *dhtOptional, const aclTensor *qRstdOptional,
    const aclTensor *kRstdOptional, const aclTensor *betaRawOptional,
    const aclTensor *aLogOptional, const aclTensor *dtBiasOptional,
    const aclIntArray *cuSeqlensOptional, const aclIntArray *chunkIndicesOptional,
    const char *layout, double scale, int64_t chunkSize, bool useExp2,
    bool useGateInKernel, bool useQkL2normInKernel,
    bool useBetaSigmoidInKernel, bool stateVFirst,
    const aclTensor *dqOut, const aclTensor *dkOut, const aclTensor *dvOut,
    const aclTensor *dBetaOut, const aclTensor *dGOut,
    const aclTensor *dh0OutOptional, const aclTensor *dALogOutOptional,
    const aclTensor *dDtBiasOutOptional, const aclTensor *gRaw, uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    Params params{q, k, v, g, beta, a, dO, initialStateOptional, dhtOptional,
                  qRstdOptional, kRstdOptional, betaRawOptional, aLogOptional, dtBiasOptional,
                  cuSeqlensOptional, chunkIndicesOptional, layout, scale, chunkSize,
                  useExp2, useGateInKernel, useQkL2normInKernel, useBetaSigmoidInKernel,
                  stateVFirst, dqOut, dkOut, dvOut, dBetaOut, dGOut, dh0OutOptional,
                  dALogOutOptional, dDtBiasOutOptional, gRaw};
    const uint64_t finalizeOutputTemporaryMask = BackwardOutputAliasMask(params);
    L2_DFX_PHASE_1(
        aclnnChunkGatedDeltaRuleBwdRawGate,
        DFX_IN(q, k, v, g, beta, a, dO, initialStateOptional, dhtOptional, qRstdOptional,
               kRstdOptional, betaRawOptional, aLogOptional, dtBiasOptional, cuSeqlensOptional,
               chunkIndicesOptional, layout, scale, chunkSize, useExp2, useGateInKernel,
               useQkL2normInKernel, useBetaSigmoidInKernel, stateVFirst, finalizeOutputTemporaryMask, gRaw),
        DFX_OUT(dqOut, dkOut, dvOut, dBetaOut, dGOut, dh0OutOptional, dALogOutOptional, dDtBiasOutOptional));
    return gdn_bwd::aclnnChunkGatedDeltaRuleBwdGetWorkspaceSize(
        params, finalizeOutputTemporaryMask, workspaceSize, executor);
}

extern "C" aclnnStatus aclnnChunkGatedDeltaRuleBwdRawGate(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnChunkGatedDeltaRuleBwdRawGate);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
