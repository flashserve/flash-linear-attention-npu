/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#include "chunk_kda_fwd_v2.h"

#include "../../../chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_output_mask.h"
#include "../../../chunk_kda_fwd_prepare/op_host/op_api/chunk_kda_fwd_prepare.h"
// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include <cstring>
#include "opdev/platform.h"
#include "opdev/op_executor.h"
namespace l0op {
// Shared metadata eligibility. No NPU-value read or public dtype admission.
inline bool KdaPrivateBf128Inputs(const aclTensor *q,const aclTensor *v,
    const char *layout,int64_t chunkSize,bool norm,bool gate) {
    (void)norm;(void)gate; // Internal FP32 computation accepts either normalization or gate mode.
    if(q==nullptr || v==nullptr || layout==nullptr || (chunkSize!=64 && chunkSize!=32) ||
       op::GetCurrentPlatformInfo().GetCurNpuArch()!=NpuArch::DAV_2201 ||
       q->GetDataType()!=op::DataType::DT_BF16 || v->GetDataType()!=op::DataType::DT_BF16)
        return false;
    const auto &qs=q->GetViewShape();const auto &vs=v->GetViewShape();
    const auto rank=qs.GetDimNum();
    if((rank!=3 && rank!=4) || vs.GetDimNum()!=rank ||
       qs.GetDim(rank-1)!=128 || vs.GetDim(rank-1)!=128)return false;
    size_t head;
    if(rank==3 && std::strcmp(layout,"TND")==0)head=1;
    else if(rank==3 && std::strcmp(layout,"NTD")==0)head=0;
    else if(rank==4 && std::strcmp(layout,"BSND")==0)head=2;
    else if(rank==4 && std::strcmp(layout,"BNSD")==0)head=1;
    else return false;
    const auto hk=qs.GetDim(head),hv=vs.GetDim(head);
    return hk>0 && hv>=hk && hv%hk==0;
}
}
#include "../../../chunk_kda_fwd_finalize/op_host/op_api/chunk_kda_fwd_finalize.h"
#include "../../../../gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/op_api/chunk_fwd_h.h"

#include <initializer_list>
#include <utility>
#include <vector>

#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/transpose.h"
#include "level0/fill.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"
#include "op_common/log/log.h"

static constexpr const char *OP_NAME = "ChunkKdaFwdV2";

using namespace op;

namespace l0op {

namespace {

constexpr int64_t KDA_FWD_V2_AQK_COLUMNS = 64;

op::Shape MakeShape(std::initializer_list<int64_t> dims)
{
    op::Shape shape;
    for (int64_t dim : dims) {
        shape.AppendDim(dim);
    }
    return shape;
}

size_t Rank(const aclTensor *tensor)
{
    return tensor->GetViewShape().GetDimNum();
}

// 组合调用里所有中间张量都由 executor 分配，必须显式把 storage/original shape 与
// view shape 对齐，否则后续子算子的 tiling 会按退化的一维 storage shape 校验失败。
void NormalizeTensorMeta(const aclTensor *tensor)
{
    if (tensor == nullptr || tensor->GetViewOffset() != 0) {
        return;
    }
    auto *mutableTensor = const_cast<aclTensor *>(tensor);
    mutableTensor->SetStorageShape(tensor->GetViewShape());
    mutableTensor->SetOriginalShape(tensor->GetViewShape());
    mutableTensor->SetStorageFormat(Format::FORMAT_ND);
    mutableTensor->SetViewFormat(Format::FORMAT_ND);
    mutableTensor->SetOriginalFormat(Format::FORMAT_ND);
}

const aclTensor *AllocTensor(aclOpExecutor *executor, const op::Shape &shape, DataType dtype)
{
    const aclTensor *tensor = executor->AllocTensor(shape, dtype, Format::FORMAT_ND);
    NormalizeTensorMeta(tensor);
    return tensor;
}

// Metadata only. Preserve the backing extent/offset and never mutate a caller's
// descriptor. ViewCopy can then scatter a contiguous K-first source directly
// into a V-first public destination without an intermediate V-first buffer.
const aclTensor *TransposeStateView(const aclTensor *tensor, aclOpExecutor *executor)
{
    auto shape = tensor->GetViewShape();
    auto strides = tensor->GetViewStrides();
    const size_t rank = shape.GetDimNum();
    if (rank < 2) return nullptr;
    const int64_t last = shape.GetDim(rank - 1);
    shape.SetDim(rank - 1, shape.GetDim(rank - 2));
    shape.SetDim(rank - 2, last);
    std::swap(strides[rank - 1], strides[rank - 2]);
    return executor->CreateView(tensor, shape, tensor->GetStorageShape(), strides,
                                tensor->GetViewOffset());
}

// 名字与 l0op::ViewCopy 区分，避免在 namespace l0op 内产生重载歧义。
aclnnStatus CopyToOutput(const aclTensor *src, const aclTensor *dst, aclOpExecutor *executor)
{
    // Exports retain the public descriptor dtype.
    if (src->GetDataType() != dst->GetDataType()) {
        src = l0op::Cast(src, dst->GetDataType(), executor);
        if (src == nullptr) return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!(l0op::ViewCopy(src, dst, executor) != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ChunkKdaFwdV2: ViewCopy failed.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

// 公开输出与子算子期望的 head-major shape/dtype 完全一致时直接复用，
// 避免额外整张拷贝。
const aclTensor *ReuseOrAlloc(const aclTensor *publicOut, const op::Shape &shape, DataType dtype,
                              aclOpExecutor *executor)
{
    if (publicOut != nullptr && IsContiguous(publicOut) && publicOut->GetViewOffset() == 0 &&
        publicOut->GetViewShape() == shape && publicOut->GetDataType() == dtype) {
        NormalizeTensorMeta(publicOut);
        return publicOut;
    }
    return AllocTensor(executor, shape, dtype);
}

// ChunkFwdH 只接受 rank-4 BNSD 输入；rank-3 head-major 张量在这里补一维。
const aclTensor *MaybeReshapeToHeadMajor4(const aclTensor *tensor, bool packed, int64_t heads,
                                          int64_t seqLen, int64_t columns, const char *name,
                                          aclOpExecutor *executor)
{
    if (tensor == nullptr || !packed) {
        return tensor;
    }
    const aclTensor *reshaped =
        l0op::Reshape(tensor, MakeShape({1, heads, seqLen, columns}), executor);
    if (reshaped == nullptr) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "ChunkKdaFwdV2: failed to reshape %s to rank-4 BNSD.", name);
    }
    return reshaped;
}


} // namespace

int64_t KdaFwdV2OutputMode(const KdaFwdV2Args &args)
{
    const bool wantSavedIntermediates = args.wOut != nullptr || args.uOut != nullptr ||
                                        args.qgOut != nullptr || args.kgOut != nullptr ||
                                        args.vNewOut != nullptr ||
                                        args.qHatOut != nullptr || args.kHatOut != nullptr ||
                                        args.qRstdOut != nullptr || args.kRstdOut != nullptr ||
                                        args.betaEffOut != nullptr;
    if (wantSavedIntermediates) {
        return optiling::PREPARE_OUTPUT_MODE_SAVE;
    }
    if (args.akkOut != nullptr) {
        // Aqk/Akk 是公开必选输出，但 qHat/kHat/qRstd/kRstd/betaEff 只服务反向
        // 重计算，前向链不需要，因此走只多搬 Akk 的 forward 档。
        return optiling::PREPARE_OUTPUT_MODE_FORWARD;
    }
    return optiling::PREPARE_OUTPUT_MODE_NONE;
}

aclnnStatus KdaFwdV2(const KdaFwdV2Args &args, aclOpExecutor *executor)
{
    // 组合入口的输入/输出张量都可能来自 pyTorch ctypes 描述符，其 storage shape
    // 默认是展平的一维 numel；三个子算子的 tiling 按 storage shape 校验维度，
    // 因此这里统一把连续张量的 storage/original shape 对齐到 view shape。
    const aclTensor *contiguousTensors[] = {
        args.q,         args.k,        args.v,        args.g,      args.beta,
        args.aLog,      args.dtBias,   args.initialState,
        args.attnOut,   args.finalStateOut, args.gkOut,  args.aqkOut,
        args.akkOut,    args.wOut,     args.uOut,     args.qgOut,
        args.kgOut,     args.vNewOut,  args.hOut,     args.qHatOut,
        args.kHatOut,   args.qRstdOut, args.kRstdOut, args.betaEffOut};
    for (const aclTensor *tensor : contiguousTensors) {
        NormalizeTensorMeta(tensor);
    }

    // Only the validated arch22 C64 packed API may reach seqLen=0. Stable
    // already allocated all public empty caches with their normal contract.
    if (args.seqLen == 0) {
        if (args.finalStateOut == nullptr) {
            return ACLNN_SUCCESS;
        }
        if (args.initialState != nullptr) {
            return CopyToOutput(args.initialState, args.finalStateOut, executor);
        }
        std::vector<int64_t> dims;
        const auto &shape = args.finalStateOut->GetViewShape();
        for (size_t index = 0; index < shape.GetDimNum(); ++index) {
            dims.push_back(shape.GetDim(index));
        }
        const auto *dimsTensor = executor->ConvertToTensor(dims.data(), dims.size(), DataType::DT_INT64);
        const auto *zero = executor->AllocScalar(0.0F);
        const auto *valueTensor = zero ? executor->ConvertToTensor(zero, DataType::DT_FLOAT) : nullptr;
        const auto *outShape = executor->AllocIntArray(dims.data(), dims.size());
        if (dimsTensor == nullptr || valueTensor == nullptr || outShape == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "empty state Fill metadata",
                "expected allocated dims/value/shape descriptors; allocation returned nullptr");
            return ACLNN_ERR_INNER_NULLPTR;
        }
        const auto *zeros = l0op::Fill(dimsTensor, valueTensor, outShape, executor);
        if (zeros == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "empty state Fill",
                "expected FP32 zero state tensor; Fill returned nullptr");
            return ACLNN_ERR_INNER_NULLPTR;
        }
        return CopyToOutput(zeros, args.finalStateOut, executor);
    }

    const bool kv256 = args.kDim==256 && args.vDim==256 &&
        (args.chunkSize==64 || args.chunkSize==32) &&
        GetCurrentPlatformInfo().GetCurNpuArch()==NpuArch::DAV_2201;
    const bool privateFp32 = KdaPrivateBf128Inputs(args.q,args.v,args.layout,
        args.chunkSize,args.useQkL2normInKernel,args.useGateInKernel);
    const DataType cacheType = (args.chunkSize == 32 || privateFp32 || args.q->GetDataType() == DataType::DT_FLOAT16 ||
        args.q->GetDataType() == DataType::DT_FLOAT || args.kDim != 128 || args.vDim != 128 ||
        (GetCurrentPlatformInfo().GetCurNpuArch()==NpuArch::DAV_2201 && args.aqkOut && args.aqkOut->GetDataType()==DataType::DT_FLOAT))
        ? DataType::DT_FLOAT : DataType::DT_BF16;
    const int64_t chunkSize = args.chunkSize;
    const int64_t valueHeads = args.valueHeads;
    const bool packed = args.packed;
    // Prepare 的 outputMask 必须恰好等于三档之一：none 只写前向链必需量，
    // recompute 追加 qHat/kHat/qRstd/kRstd/betaEff，save 再追加 qg。
    const int64_t outputMode = KdaFwdV2OutputMode(args);
    const bool needAkk = outputMode != optiling::PREPARE_OUTPUT_MODE_NONE;
    const bool needBackwardAux =
        outputMode == optiling::PREPARE_OUTPUT_MODE_RECOMPUTE ||
        outputMode == optiling::PREPARE_OUTPUT_MODE_SAVE;
    const bool needSavedQ = outputMode == optiling::PREPARE_OUTPUT_MODE_SAVE;

    const auto valueMatrix = [&](int64_t columns) {
        return packed ? MakeShape({valueHeads, args.seqLen, columns})
                      : MakeShape({args.batch, valueHeads, args.seqLen, columns});
    };
    const auto valueScalar = [&]() {
        return packed ? MakeShape({valueHeads, args.seqLen})
                      : MakeShape({args.batch, valueHeads, args.seqLen});
    };
    const auto qkMatrix = [&]() {
        return packed ? MakeShape({args.qkHeads, args.seqLen, args.kDim})
                      : MakeShape({args.batch, args.qkHeads, args.seqLen, args.kDim});
    };
    const auto qkScalar = [&]() {
        return packed ? MakeShape({args.qkHeads, args.seqLen})
                      : MakeShape({args.batch, args.qkHeads, args.seqLen});
    };

    // ---- Stage 1: ChunkKdaFwdPrepare -------------------------------------
    const aclTensor *gkCompute =
        ReuseOrAlloc(args.gkOut, valueMatrix(args.kDim), DataType::DT_FLOAT, executor);
    const aclTensor *aqkCompute = ReuseOrAlloc(args.aqkOut, valueMatrix(chunkSize),
                                               cacheType, executor);
    const aclTensor *akkCompute = needAkk
        ? ReuseOrAlloc(args.akkOut, valueMatrix(chunkSize), cacheType,
                       executor)
        : nullptr;
    const aclTensor *wCompute =
        ReuseOrAlloc(args.wOut, valueMatrix(args.kDim), cacheType, executor);
    const aclTensor *uCompute =
        ReuseOrAlloc(args.uOut, valueMatrix(args.vDim), cacheType, executor);
    const aclTensor *qgCompute =
        needSavedQ ? ReuseOrAlloc(args.qgOut, valueMatrix(args.kDim), cacheType, executor)
                   : nullptr;
    const aclTensor *kgCompute =
        ReuseOrAlloc(args.kgOut, valueMatrix(args.kDim), cacheType, executor);
    const aclTensor *qgScaledCompute = AllocTensor(executor, valueMatrix(args.kDim), cacheType);
    const bool generalPrep = kv256 || privateFp32 || cacheType == DataType::DT_FLOAT;
    const bool allocAux = needBackwardAux && !generalPrep;
    const aclTensor *qHatCompute =
        (allocAux || (generalPrep && args.qHatOut != nullptr))
            ? ReuseOrAlloc(args.qHatOut, qkMatrix(), cacheType, executor)
            : nullptr;
    const aclTensor *kHatCompute =
        (allocAux || (generalPrep && args.kHatOut != nullptr))
            ? ReuseOrAlloc(args.kHatOut, qkMatrix(), cacheType, executor)
            : nullptr;
    const aclTensor *qRstdCompute =
        (allocAux || (generalPrep && args.qRstdOut != nullptr))
            ? ReuseOrAlloc(args.qRstdOut, qkScalar(), DataType::DT_FLOAT, executor)
            : nullptr;
    const aclTensor *kRstdCompute =
        (allocAux || (generalPrep && args.kRstdOut != nullptr))
            ? ReuseOrAlloc(args.kRstdOut, qkScalar(), DataType::DT_FLOAT, executor)
            : nullptr;
    const aclTensor *betaEffCompute =
        (allocAux || (generalPrep && args.betaEffOut != nullptr))
            ? ReuseOrAlloc(args.betaEffOut, valueScalar(), DataType::DT_FLOAT, executor)
            : nullptr;
    if (!(gkCompute != nullptr && aqkCompute != nullptr && wCompute != nullptr &&
                   uCompute != nullptr && kgCompute != nullptr && qgScaledCompute != nullptr &&
                   (!needAkk || akkCompute != nullptr) &&
                   (!allocAux || (qHatCompute != nullptr && kHatCompute != nullptr &&
                                  qRstdCompute != nullptr && kRstdCompute != nullptr &&
                                  betaEffCompute != nullptr)) &&
                   (!(generalPrep && args.qHatOut != nullptr) || qHatCompute != nullptr) &&
                   (!(generalPrep && args.kHatOut != nullptr) || kHatCompute != nullptr) &&
                   (!(generalPrep && args.qRstdOut != nullptr) || qRstdCompute != nullptr) &&
                   (!(generalPrep && args.kRstdOut != nullptr) || kRstdCompute != nullptr) &&
                   (!(generalPrep && args.betaEffOut != nullptr) || betaEffCompute != nullptr) &&
                   (!needSavedQ || qgCompute != nullptr))) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ChunkKdaFwdV2: failed to allocate Prepare output tensors.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    const auto prepareResult = l0op::ChunkKdaFwdPrepare(
        args.q, args.k, args.v, args.g, args.beta, args.aLog, args.dtBias, args.cuSeqlens,
        args.chunkIndices, args.layout, args.scale, chunkSize, args.epsilon,
        args.useQkL2normInKernel, args.useGateInKernel, args.useBetaSigmoidInKernel,
        args.allowNegEigval, args.safeGate, args.lowerBound, args.useExp2, gkCompute,
        aqkCompute, akkCompute,
        wCompute, uCompute, qgCompute, kgCompute, qgScaledCompute, qHatCompute, kHatCompute,
        qRstdCompute, kRstdCompute, betaEffCompute, outputMode, executor);
    if (!(prepareResult[0] != nullptr && prepareResult[1] != nullptr &&
                   prepareResult[3] != nullptr && prepareResult[4] != nullptr &&
                   prepareResult[6] != nullptr && prepareResult[7] != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ChunkKdaFwdV2: failed to launch ChunkKdaFwdPrepare.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    const aclTensor *wHead = MaybeReshapeToHeadMajor4(wCompute, packed, valueHeads, args.seqLen,
                                                      args.kDim, "w", executor);
    const aclTensor *uHead = MaybeReshapeToHeadMajor4(uCompute, packed, valueHeads, args.seqLen,
                                                      args.vDim, "u", executor);
    const aclTensor *kgHead = MaybeReshapeToHeadMajor4(kgCompute, packed, valueHeads, args.seqLen,
                                                       args.kDim, "kg", executor);
    const aclTensor *gkHead = MaybeReshapeToHeadMajor4(gkCompute, packed, valueHeads, args.seqLen,
                                                       args.kDim, "gk", executor);
    if (!(wHead != nullptr && uHead != nullptr && kgHead != nullptr && gkHead != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ChunkKdaFwdV2: failed to reorder to head-major.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    // ---- Stage 2: ChunkFwdH ----------------------------------------------
    // Only this full C64 composition adapts V-first to the already qualified
    // K-first Cube consumers. Shared FwdH/Finalize kernels and GDN stay intact.
    const bool statePair = (args.kDim == args.vDim &&
        (args.kDim == 60 || args.kDim == 64 || args.kDim == 100 ||
         args.kDim == 128 || args.kDim == 256)) ||
        (args.kDim == 64 && args.vDim == 32);
    const bool adaptState = args.stateVFirst && (chunkSize == 64 || chunkSize == 32) && statePair &&
        GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_2201;
    const bool computeStateVFirst = args.stateVFirst && !adaptState;
    const bool outputFinalState = args.finalStateOut != nullptr;
    const aclTensor *initialStateCompute = args.initialState;
    if (adaptState && initialStateCompute != nullptr) {
        if (initialStateCompute->GetViewOffset() != 0) {
            // The public ContiguousInputs already produced a logical descriptor.
            // Use a physical transpose instead of CreateView on an offset source.
            const aclTensor *source = initialStateCompute;
            const size_t rank = source->GetViewShape().GetDimNum();
            std::vector<int64_t> perm(rank);
            for (size_t index = 0; index < rank; ++index) perm[index] = index;
            std::swap(perm[rank - 2], perm[rank - 1]);
            const aclIntArray *axes = executor->AllocIntArray(perm.data(), perm.size());
            if (axes == nullptr) return ACLNN_ERR_INNER_NULLPTR;
            const aclTensor *transposed = l0op::Transpose(source, axes, executor);
            initialStateCompute = transposed == nullptr ? nullptr : l0op::Contiguous(transposed, executor);
        } else {
            const aclTensor *stateView = TransposeStateView(initialStateCompute, executor);
            initialStateCompute = stateView == nullptr ? nullptr : l0op::Contiguous(stateView, executor);
        }
        if (initialStateCompute == nullptr) return ACLNN_ERR_INNER_NULLPTR;
        NormalizeTensorMeta(initialStateCompute);
    }
    // Square K==V still needs a distinct private ht: equal dimensions do not
    // make K-first and V-first logical storage interchangeable.
    const aclTensor *finalStateCompute = args.finalStateOut;
    if (adaptState && outputFinalState) {
        finalStateCompute = AllocTensor(executor,
            MakeShape({args.finalStateOut->GetViewShape().GetDim(0), valueHeads,
                       args.kDim, args.vDim}), DataType::DT_FLOAT);
        if (finalStateCompute == nullptr) return ACLNN_ERR_INNER_NULLPTR;
    }
    const auto hShape = MakeShape({args.batch, args.totalChunks, valueHeads,
        computeStateVFirst ? args.vDim : args.kDim,
        computeStateVFirst ? args.kDim : args.vDim});
    const aclTensor *hCompute = nullptr;
    bool hReusedPublic = false;
    if (generalPrep && !adaptState && args.hOut != nullptr && IsContiguous(args.hOut) &&
        args.hOut->GetViewOffset() == 0 && args.hOut->GetDataType() == cacheType) {
        if (args.hOut->GetViewShape() == hShape) {
            NormalizeTensorMeta(args.hOut);
            hCompute = args.hOut;
            hReusedPublic = true;
        } else if (packed && Rank(args.hOut) == 4 &&
                   args.hOut->GetViewShape() == MakeShape({args.totalChunks, valueHeads,
                       computeStateVFirst ? args.vDim : args.kDim,
                       computeStateVFirst ? args.kDim : args.vDim})) {
            hCompute = l0op::Reshape(args.hOut, hShape, executor);
            if (hCompute != nullptr) {
                NormalizeTensorMeta(hCompute);
                hReusedPublic = true;
            }
        }
    }
    if (hCompute == nullptr) {
        hCompute = AllocTensor(executor, hShape, cacheType);
    }
    const aclTensor *vNewCompute =
        ReuseOrAlloc(args.vNewOut,
                     MakeShape({args.batch, valueHeads, args.seqLen, args.vDim}), cacheType,
                     executor);
    if (!(hCompute != nullptr && vNewCompute != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ChunkKdaFwdV2: failed to allocate FwdH output tensors.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    const auto fwdHResult = l0op::ChunkFwdH(
        kgHead, wHead, uHead, nullptr, gkHead, initialStateCompute, args.cuSeqlens, args.chunkIndices,
        outputFinalState, chunkSize, true, args.useExp2, computeStateVFirst, hCompute,
        vNewCompute, outputFinalState ? finalStateCompute : nullptr, executor);
    if (!(fwdHResult[0] != nullptr && fwdHResult[1] != nullptr &&
                   (!outputFinalState || fwdHResult[2] != nullptr))) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ChunkKdaFwdV2: failed to launch ChunkFwdH.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    // ---- Stage 3: ChunkKdaFwdFinalize ------------------------------------
    // Finalize 自己完成 attnOut 的布局落盘，rank-3 输入同样原生支持。
    const aclTensor *finalizeResult = l0op::ChunkKdaFwdFinalize(
        qgScaledCompute, aqkCompute, vNewCompute, hCompute, args.cuSeqlens, args.chunkIndices,
        args.attnLayout, computeStateVFirst, args.attnOut, executor);
    if (!(finalizeResult != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ChunkKdaFwdV2: failed to launch ChunkKdaFwdFinalize.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    // ---- 回写：只处理无法直接复用的公开输出（dtype 转换或非零 view offset） ----
    {
        const std::pair<const aclTensor *, const aclTensor *> exports[] = {
            {gkCompute, args.gkOut}, {aqkCompute, args.aqkOut},
            {akkCompute, args.akkOut}, {wCompute, args.wOut},
            {uCompute, args.uOut}, {qgCompute, args.qgOut},
            {kgCompute, args.kgOut}, {qHatCompute, args.qHatOut},
            {kHatCompute, args.kHatOut}, {qRstdCompute, args.qRstdOut},
            {kRstdCompute, args.kRstdOut}, {betaEffCompute, args.betaEffOut}};
        for (const auto &entry : exports) {
            if (entry.second != nullptr && entry.first != nullptr && entry.first != entry.second &&
                CopyToOutput(entry.first, entry.second, executor) != ACLNN_SUCCESS)
                return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    if (adaptState && outputFinalState) {
        const aclTensor *finalDst = TransposeStateView(args.finalStateOut, executor);
        if (finalDst == nullptr || CopyToOutput(finalStateCompute, finalDst, executor) != ACLNN_SUCCESS)
            return ACLNN_ERR_INNER_NULLPTR;
    }
    if (args.vNewOut != nullptr && vNewCompute != args.vNewOut) {
        const aclTensor *vNewDst = args.vNewOut;
        if (packed && Rank(vNewDst) == 3) {
            vNewDst = l0op::Reshape(
                vNewDst, MakeShape({1, valueHeads, args.seqLen, args.vDim}), executor);
            if (!(vNewDst != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ChunkKdaFwdV2: failed to reorder v_new.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
        }
        if (!(CopyToOutput(vNewCompute, vNewDst, executor) == ACLNN_SUCCESS)) {
            OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: CopyToOutput(vNewCompute, vNewDst, executor) == ACLNN_SUCCESS failed", __func__);
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    if (args.hOut != nullptr && !hReusedPublic) {
        const aclTensor *hSrc = hCompute;
        const aclTensor *hDst = args.hOut;
        if (Rank(hDst) == 4) {
            hDst = l0op::Reshape(
                hDst, MakeShape({args.batch, args.totalChunks, valueHeads, args.stateVFirst ? args.vDim : args.kDim, args.stateVFirst ? args.kDim : args.vDim}),
                executor);
            if (!(hDst != nullptr)) {
        OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: ChunkKdaFwdV2: failed to reorder hOut.", __func__);
        return ACLNN_ERR_INNER_NULLPTR;
    }
        }
        if (adaptState) {
            hDst = TransposeStateView(hDst, executor);
            if (hDst == nullptr) return ACLNN_ERR_INNER_NULLPTR;
        }
        if (!(CopyToOutput(hSrc, hDst, executor) == ACLNN_SUCCESS)) {
            OP_LOGE_WITHOUT_REPORT(OP_NAME, "%s: CopyToOutput(hSrc, hDst, executor) == ACLNN_SUCCESS failed", __func__);
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    return ACLNN_SUCCESS;
}

} // namespace l0op
