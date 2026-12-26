/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include "err/ops_err.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {

constexpr size_t IN_Q = 0;
constexpr size_t IN_K = 1;
constexpr size_t IN_V = 2;
constexpr size_t IN_G = 3;
constexpr size_t IN_BETA = 4;
constexpr size_t IN_CU = 5;
constexpr size_t IN_INITIAL = 6;
constexpr size_t IN_INDICES = 7;
constexpr size_t OUT_O = 0;
constexpr size_t OUT_HT = 1;
constexpr int64_t HEAD_DIM = 128;

bool KnownEqual(int64_t left, int64_t right)
{
    return left < 0 || right < 0 || left == right;
}

bool SameShape(const gert::Shape &left, const gert::Shape &right)
{
    if (left.GetDimNum() != right.GetDimNum()) {
        return false;
    }
    for (size_t dim = 0; dim < left.GetDimNum(); ++dim) {
        if (!KnownEqual(left.GetDim(dim), right.GetDim(dim))) {
            return false;
        }
    }
    return true;
}

ge::graphStatus InferShapeFlashGdnFwd(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("FlashGdnFwd", "context", "must not be nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto *q = context->GetInputShape(IN_Q);
    const auto *k = context->GetInputShape(IN_K);
    const auto *v = context->GetInputShape(IN_V);
    const auto *g = context->GetInputShape(IN_G);
    const auto *beta = context->GetInputShape(IN_BETA);
    auto *o = context->GetOutputShape(OUT_O);
    auto *ht = context->GetOutputShape(OUT_HT);
    if (q == nullptr || k == nullptr || v == nullptr || g == nullptr || beta == nullptr ||
        o == nullptr || ht == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "q/k/v/g/beta/o/ht",
                                               "required shape must not be nullptr");
        return ge::GRAPH_FAILED;
    }
    const bool packed = context->GetOptionalInputShape(IN_CU) != nullptr;
    const size_t expectedRank = packed ? 3U : 4U;
    if (q->GetDimNum() != expectedRank || !SameShape(*q, *k) || v->GetDimNum() != expectedRank ||
        g->GetDimNum() != expectedRank - 1U || !SameShape(*g, *beta)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "q/k/v/g/beta",
                                               packed ?
                                               "packed input requires q/k/v [T,H,128], g/beta [T,Hv]"
                                               :
                                               "dense input requires q/k/v [B,H,T,128], g/beta [B,Hv,T]");
        return ge::GRAPH_FAILED;
    }
    const std::initializer_list<size_t> tokenDims = packed
        ? std::initializer_list<size_t>{size_t{0}}
        : std::initializer_list<size_t>{size_t{0}, size_t{2}};
    for (size_t dim : tokenDims) {
        if (!KnownEqual(q->GetDim(dim), v->GetDim(dim)) ||
            !KnownEqual(q->GetDim(dim), g->GetDim(dim)) ||
            q->GetDim(dim) == 0 || v->GetDim(dim) == 0 || g->GetDim(dim) == 0) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "q/v/g",
                                                   "batch and token dimensions must match and be positive");
            return ge::GRAPH_FAILED;
        }
    }
    const int64_t hk = q->GetDim(expectedRank - 2U);
    const int64_t hv = v->GetDim(expectedRank - 2U);
    if (!KnownEqual(q->GetDim(expectedRank - 1U), HEAD_DIM) ||
        !KnownEqual(v->GetDim(expectedRank - 1U), HEAD_DIM) ||
        !KnownEqual(g->GetDim(expectedRank - 2U), hv) || hk == 0 || hv == 0 ||
        g->GetDim(expectedRank - 2U) == 0 ||
        (hk > 0 && hv > 0 && hv % hk != 0)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "q/v/g",
                                               "requires K=V=128, positive heads and Hv divisible by Hk");
        return ge::GRAPH_FAILED;
    }

    const auto *cu = context->GetOptionalInputShape(IN_CU);
    const auto *indices = context->GetOptionalInputShape(IN_INDICES);
    if ((cu != nullptr) != (indices != nullptr)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "cu_seqlens/chunk_indices",
                                               "packed input requires both metadata tensors");
        return ge::GRAPH_FAILED;
    }
    int64_t sequences = packed ? -1 : q->GetDim(0);
    if (cu != nullptr) {
        if (cu->GetDimNum() != 1 || (cu->GetDim(0) >= 0 && cu->GetDim(0) < 2) ||
            !KnownEqual(q->GetDim(0), 1) || indices->GetDimNum() != 1 ||
            (indices->GetDim(0) >= 0 && (indices->GetDim(0) == 0 || indices->GetDim(0) % 2 != 0))) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "cu_seqlens",
                                                   "requires cu[N+1], flat chunk_indices[2*NT] and physical B=1");
            return ge::GRAPH_FAILED;
        }
        sequences = cu->GetDim(0) < 0 ? -1 : cu->GetDim(0) - 1;
    }
    const auto *initial = context->GetOptionalInputShape(IN_INITIAL);
    if (initial != nullptr &&
        (initial->GetDimNum() != 4 || !KnownEqual(initial->GetDim(0), sequences) ||
         !KnownEqual(initial->GetDim(1), hv) || !KnownEqual(initial->GetDim(2), HEAD_DIM) ||
         !KnownEqual(initial->GetDim(3), HEAD_DIM))) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "initial_state",
                                               "requires [sequence_count,Hv,128,128] in K,V order");
        return ge::GRAPH_FAILED;
    }

    o->SetDimNum(packed ? 3 : 4);
    if (packed) {
        o->SetDim(0, v->GetDim(0));
        o->SetDim(1, hv);
        o->SetDim(2, HEAD_DIM);
    } else {
        o->SetDim(0, v->GetDim(0));
        o->SetDim(1, v->GetDim(2));
        o->SetDim(2, hv);
        o->SetDim(3, HEAD_DIM);
    }
    ht->SetDimNum(4);
    ht->SetDim(0, sequences);
    ht->SetDim(1, hv);
    ht->SetDim(2, HEAD_DIM);
    ht->SetDim(3, HEAD_DIM);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeFlashGdnFwd(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("FlashGdnFwd", "context", "must not be nullptr");
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(OUT_O, ge::DT_BF16);
    context->SetOutputDataType(OUT_HT, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

} // namespace

IMPL_OP_INFERSHAPE(FlashGdnFwd)
    .InferShape(InferShapeFlashGdnFwd)
    .InferDataType(InferDataTypeFlashGdnFwd);

} // namespace ops
