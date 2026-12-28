/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>

#include "err/ops_err.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/flashgdn_feature_flags.h"
#include "../op_kernel/flashgdn_fwd_chunk_size.h"

namespace ops {
namespace {
namespace Flags = FlashGdn::Features;
constexpr int64_t HEAD_DIM = 128;
constexpr int64_t STREAM_CHUNK = FlashGdn::kChunkSize;
enum InputIndex : size_t { IN_Q, IN_K, IN_V, IN_G, IN_BETA, IN_CU, IN_INITIAL, IN_INDICES, IN_A_LOG, IN_DT_BIAS };
enum OutputIndex : size_t {
    OUT_O, OUT_HT, OUT_G_CUMSUM, OUT_A, OUT_BETA_EFF, OUT_H, OUT_Q_HAT, OUT_K_HAT, OUT_Q_RSTD, OUT_K_RSTD, OUT_COUNT
};
enum AttrIndex : size_t { ATTR_SCALE, ATTR_COUNTS, ATTR_MASK, ATTR_LAYOUT, ATTR_CHUNK_SIZE, ATTR_FEATURES };

bool KnownEqual(int64_t left, int64_t right)
{
    return left < 0 || right < 0 || left == right;
}

bool Matches(const gert::Shape *shape, std::initializer_list<int64_t> dims)
{
    if (!shape || shape->GetDimNum() != dims.size()) {
        return false;
    }
    size_t axis = 0;
    for (int64_t expected : dims) {
        const auto dim = shape->GetDim(axis++);
        if (dim == 0 || !KnownEqual(dim, expected)) {
            return false;
        }
    }
    return true;
}

const gert::Shape *OptionalShape(gert::InferShapeContext *context, size_t index)
{
    const auto *shape = context->GetOptionalInputShape(index);
    if (!shape || !shape->GetDimNum() || (shape->GetDimNum() == 1 && shape->GetDim(0) == 0)) {
        return nullptr;
    }
    return shape;
}

int64_t ChunkCount(int64_t length, int64_t size)
{
    return length < 0 ? -1 : length / size + (length % size != 0);
}

bool InferChunks(gert::InferShapeContext *context, int64_t batch, int64_t tokens, int64_t chunkSize, bool history,
                 int64_t &sequences, int64_t &chunks)
{
    const auto *cu = OptionalShape(context, IN_CU);
    const auto *indices = OptionalShape(context, IN_INDICES);
    const auto *attrs = context->GetAttrs();
    const auto *counts = attrs ? attrs->GetListInt(ATTR_COUNTS) : nullptr;
    const size_t count = counts ? counts->GetSize() : 0;
    if (!cu) {
        sequences = batch;
        chunks = ChunkCount(tokens, chunkSize);
        return !indices && count == 0;
    }
    if (!KnownEqual(batch, 1) || cu->GetDimNum() != 1 || !indices || indices->GetDimNum() != 1 ||
        !count || count > UINT32_MAX || !KnownEqual(cu->GetDim(0), static_cast<int64_t>(count) + 1)) {
        return false;
    }
    sequences = static_cast<int64_t>(count);
    const int64_t prefixSize = history ? sequences : 0;
    const int64_t maxChunks = (INT64_MAX - prefixSize) / 2;
    int64_t streamChunks = 0;
    chunks = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto blocks = counts->GetData()[i];
        if (blocks < 0 || blocks > maxChunks - streamChunks) {
            return false;
        }
        streamChunks += blocks;
        // ceil(ceil(length/32)/(chunkSize/32)) is exact, including repeated cu boundaries.
        chunks += ChunkCount(blocks, chunkSize / STREAM_CHUNK);
    }
    return streamChunks > 0 && KnownEqual(indices->GetDim(0), 2 * streamChunks + prefixSize) &&
           (tokens < 0 || (streamChunks >= ChunkCount(tokens, STREAM_CHUNK) && streamChunks <= tokens));
}

void SetOutput(gert::InferShapeContext *context, size_t slot, bool enabled, std::initializer_list<int64_t> dims)
{
    auto *shape = context->GetOutputShape(slot);
    if (!enabled) {
        shape->SetDimNum(1);
        shape->SetDim(0, 1);
        return;
    }
    shape->SetDimNum(dims.size());
    size_t index = 0;
    for (int64_t dim : dims) {
        shape->SetDim(index++, dim);
    }
}

ge::graphStatus InferShapeFlashGdnFwd(gert::InferShapeContext *context)
{
    if (!context) {
        OP_LOGE_WITH_INVALID_INPUT("FlashGdnFwd", "context");
        return ge::GRAPH_FAILED;
    }
    const auto *name = context->GetNodeName();
    const auto *q = context->GetInputShape(IN_Q);
    const auto *v = context->GetInputShape(IN_V);
    if (!q || !v || q->GetDimNum() != 4 || v->GetDimNum() != 4) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(name, "q/v", "expected normalized rank-4 [B,H,T,128] L0 inputs");
        return ge::GRAPH_FAILED;
    }
    // L2 inserts B=1 for packed inputs. layout and token_major_mask describe storage, not these axes.
    const int64_t b = q->GetDim(0), hk = q->GetDim(1), t = q->GetDim(2), hv = v->GetDim(1);
    if (!Matches(q, {b, hk, t, HEAD_DIM}) || !Matches(context->GetInputShape(IN_K), {b, hk, t, HEAD_DIM}) ||
        !Matches(v, {b, hv, t, HEAD_DIM}) || !Matches(context->GetInputShape(IN_G), {b, hv, t}) ||
        !Matches(context->GetInputShape(IN_BETA), {b, hv, t}) || (hk > 0 && hv > 0 && hv % hk != 0)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(name, "q/k/v/g/beta",
                                               "expected positive B,Hk,Hv,T, Hv divisible by Hk, K=V=128 and BHT gates");
        return ge::GRAPH_FAILED;
    }
    const auto *attrs = context->GetAttrs();
    const auto *chunkAttr = attrs ? attrs->GetAttrPointer<int64_t>(ATTR_CHUNK_SIZE) : nullptr;
    const auto *flagsAttr = attrs ? attrs->GetAttrPointer<int64_t>(ATTR_FEATURES) : nullptr;
    const int64_t chunk = chunkAttr ? *chunkAttr : STREAM_CHUNK;
    const uint64_t flags = flagsAttr ? static_cast<uint64_t>(*flagsAttr) : 0;
    if ((chunk != STREAM_CHUNK && chunk != 64 && chunk != 128) || (flags & ~Flags::kAll) ||
        ((flags & Flags::kAllowNeg) && !(flags & Flags::kSigmoid))) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(name, "chunk_size,features",
                                               std::to_string(chunk) + "," + std::to_string(flags),
                                               "expected 32/64/128 and known features; allow_neg_eigval needs sigmoid");
        return ge::GRAPH_FAILED;
    }
    int64_t n = 0, nt = 0;
    const bool history = (flags & Flags::kHistory) != 0;
    if (!InferChunks(context, b, t, chunk, history, n, nt)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(name, "cu_seqlens/chunk_indices/seq_chunk_counts",
                                               "packed requires B=1, cu[N+1], N counts and 2*NT32 indices plus N bases for h");
        return ge::GRAPH_FAILED;
    }
    const auto *initial = OptionalShape(context, IN_INITIAL);
    if ((initial && !Matches(initial, {n, hv, HEAD_DIM, HEAD_DIM})) || (!initial && (flags & Flags::kBf16State))) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(name, "initial_state",
                                               "expected [N,Hv,128,128]; BF16 state requires an initial state");
        return ge::GRAPH_FAILED;
    }
    const auto *aLog = OptionalShape(context, IN_A_LOG);
    const auto *dtBias = OptionalShape(context, IN_DT_BIAS);
    const bool gate = (flags & Flags::kGate) != 0;
    const bool bias = (flags & Flags::kBias) != 0;
    if (gate != (aLog != nullptr) || bias != (dtBias != nullptr) || (bias && !gate) ||
        (aLog && !Matches(aLog, {hv})) || (dtBias && !Matches(dtBias, {hv}))) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(name, "a_log/dt_bias",
                                               "gate requires [Hv] a_log and accepts optional [Hv] dt_bias");
        return ge::GRAPH_FAILED;
    }
    for (size_t slot = 0; slot < OUT_COUNT; ++slot) {
        if (!context->GetOutputShape(slot)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(name, "output shape", std::to_string(slot), "missing L0 output slot");
            return ge::GRAPH_FAILED;
        }
    }
    const bool keep = (flags & Flags::kKeep) != 0;
    const bool norm = keep && (flags & Flags::kNorm);
    SetOutput(context, OUT_O, true, {b, t, hv, HEAD_DIM});
    SetOutput(context, OUT_HT, !(flags & Flags::kNoFinal), {n, hv, HEAD_DIM, HEAD_DIM});
    SetOutput(context, OUT_G_CUMSUM, keep, {b, t, hv});
    SetOutput(context, OUT_A, keep, {b, hv, t, chunk});
    SetOutput(context, OUT_BETA_EFF, flags & Flags::kSigmoid, {b, t, hv});
    SetOutput(context, OUT_H, history, {b, nt, hv, HEAD_DIM, HEAD_DIM});
    SetOutput(context, OUT_Q_HAT, norm, {b, t, hk, HEAD_DIM});
    SetOutput(context, OUT_K_HAT, norm, {b, t, hk, HEAD_DIM});
    SetOutput(context, OUT_Q_RSTD, norm, {b, hk, t});
    SetOutput(context, OUT_K_RSTD, norm, {b, hk, t});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeFlashGdnFwd(gert::InferDataTypeContext *context)
{
    if (!context) {
        OP_LOGE_WITH_INVALID_INPUT("FlashGdnFwd", "context");
        return ge::GRAPH_FAILED;
    }
    const auto initial = context->GetOptionalInputDataType(IN_INITIAL);
    const auto state = initial == ge::DT_UNDEFINED ? ge::DT_FLOAT : initial;
    if (state != ge::DT_FLOAT && state != ge::DT_BF16) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "initial_state", std::to_string(state),
                                              "expected FP32 or BF16");
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(OUT_HT, state);
    for (auto slot : {OUT_O, OUT_A, OUT_H, OUT_Q_HAT, OUT_K_HAT}) {
        context->SetOutputDataType(slot, ge::DT_BF16);
    }
    for (auto slot : {OUT_G_CUMSUM, OUT_BETA_EFF, OUT_Q_RSTD, OUT_K_RSTD}) {
        context->SetOutputDataType(slot, ge::DT_FLOAT);
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(FlashGdnFwd)
    .InferShape(InferShapeFlashGdnFwd)
    .InferDataType(InferDataTypeFlashGdnFwd);

} // namespace ops
