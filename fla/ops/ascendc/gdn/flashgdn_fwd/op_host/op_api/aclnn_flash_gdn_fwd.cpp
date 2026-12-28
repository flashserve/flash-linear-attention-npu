// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#include "op_common/log/log.h"
#include "aclnn_flash_gdn_fwd.h"
#include "../../op_kernel/flashgdn_feature_flags.h"
#include "../../op_kernel/flashgdn_fwd_chunk_size.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(FlashGdnFwd);

static aclnnStatus FlashGdnFwd(const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g,
                          const aclTensor *beta, const aclTensor *cu, const aclTensor *h0, const aclTensor *indices,
                          const aclTensor *aLog, const aclTensor *dtBias, float scale, const aclIntArray *counts,
                          int64_t tokenMajorMask, int64_t layout, int64_t chunkSize, int64_t features,
                          const aclTensor *o, const aclTensor *ht, const aclTensor *gCumsum, const aclTensor *a,
                          const aclTensor *betaEff, const aclTensor *h, const aclTensor *qHat, const aclTensor *kHat,
                          const aclTensor *qRstd, const aclTensor *kRstd, aclOpExecutor *executor)
{
    L0_DFX(FlashGdnFwd, q, k, v, g, beta, cu, h0, indices, aLog, dtBias, scale, counts, tokenMajorMask, layout,
           chunkSize, features, o, ht, gCumsum, a, betaEff, h, qHat, kHat, qRstd, kRstd);
    const auto status = ADD_TO_LAUNCHER_LIST_AICORE(
        FlashGdnFwd, OP_INPUT(q, k, v, g, beta, cu, h0, indices, aLog, dtBias),
        OP_OUTPUT(o, ht, gCumsum, a, betaEff, h, qHat, kHat, qRstd, kRstd),
        OP_ATTR(scale, counts, tokenMajorMask, layout, chunkSize, features));
    if (status != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "FlashGdnFwd", "ADD_TO_LAUNCHER_LIST_AICORE",
            "actual status=" + std::to_string(status) + "; expected ACLNN_SUCCESS for layout=" +
                std::to_string(layout) + ", token_major_mask=" + std::to_string(tokenMajorMask) +
                ", chunk_size=" + std::to_string(chunkSize) + ", features=" + std::to_string(features));
    }
    return status;
}
} // namespace l0op

namespace {
namespace Flags = FlashGdn::Features;
constexpr int64_t HEAD_DIM = 128;
constexpr int64_t STREAM_CHUNK = FlashGdn::kChunkSize;

// These indices follow the fixed L0 ABI. L2 constructs CU and INDICES from the host array.
enum Input : size_t { Q, K, V, G, BETA, CU, INITIAL_STATE, INDICES, A_LOG, DT_BIAS, INPUT_COUNT };
enum Output : size_t { O, HT, G_CUMSUM, A, BETA_EFF, H, Q_HAT, K_HAT, Q_RSTD, K_RSTD, OUTPUT_COUNT };
constexpr const char *INPUT_NAMES[] = {"q", "k", "v", "g", "beta", "cu_seqlens", "initial_state", "chunk_indices",
                                       "a_log", "dt_bias"};
constexpr const char *OUTPUT_NAMES[] = {"o", "ht", "g_cumsum", "a", "beta_eff", "h", "q_hat", "k_hat", "q_rstd",
                                        "k_rstd"};

struct Params {
    bool v2;
    const aclTensor *in[INPUT_COUNT];
    const aclTensor *out[OUTPUT_COUNT];
    const aclIntArray *cu;
    double scale;
    int64_t layout;
    int64_t chunkSize = STREAM_CHUNK;
    bool useExp2 = false;
    uint64_t features = 0;

    const char *Name() const
    {
        return v2 ? "aclnnFlashGdnFwdV2" : "aclnnFlashGdnFwd";
    }
};

struct Dimensions {
    int64_t batch;
    int64_t tokens;
    int64_t hk;
    int64_t hv;
    int64_t sequences;
    int64_t chunks;
    int64_t streamChunks;
};

op::Shape ShapeOf(std::initializer_list<int64_t> dims)
{
    op::Shape shape;
    for (int64_t dim : dims) {
        shape.AppendDim(dim);
    }
    return shape;
}

int64_t ChunkCount(int64_t length, int64_t size)
{
    return length / size + (length % size != 0);
}

bool CheckAttributes(const Params &p)
{
    const auto arch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (arch != NpuArch::DAV_2201) {
        OP_LOGE_FOR_INVALID_VALUE(p.Name(), "platform", std::to_string(static_cast<int>(arch)), "DAV_2201 (arch22)");
        return false;
    }
    if (p.layout < -1 || p.layout > 3 || (p.layout >= 0 && (p.layout >= 2) != (p.cu != nullptr))) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            p.Name(), "layout,cu_seqlens", std::to_string(p.layout) + (p.cu ? ",present" : ",absent"),
            "expected -1 (automatic), BSND=0/BNSD=1 without cu_seqlens or TND=2/NTD=3 with cu_seqlens");
        return false;
    }
    if (!std::isfinite(p.scale) || std::abs(p.scale) > std::numeric_limits<float>::max()) {
        OP_LOGE_FOR_INVALID_VALUE(p.Name(), "scale", std::to_string(p.scale), "finite FP32");
        return false;
    }
    if (p.chunkSize != STREAM_CHUNK && p.chunkSize != 64 && p.chunkSize != 128) {
        OP_LOGE_FOR_INVALID_VALUE(p.Name(), "chunk_size", std::to_string(p.chunkSize), "32, 64 or 128");
        return false;
    }
    if (p.useExp2) {
        OP_LOGE_FOR_INVALID_VALUE(p.Name(), "use_exp2", "true", "false");
        return false;
    }
    if ((p.features & Flags::kAllowNeg) && !(p.features & Flags::kSigmoid)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(p.Name(), "allow_neg_eigval,use_beta_sigmoid_in_kernel", "true,false",
                                               "allow_neg_eigval requires use_beta_sigmoid_in_kernel=true");
        return false;
    }
    const bool gate = (p.features & Flags::kGate) != 0;
    if (gate != (p.in[A_LOG] != nullptr) || (!gate && p.in[DT_BIAS])) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            p.Name(), "use_gate_in_kernel,a_log,dt_bias",
            std::string(gate ? "true" : "false") + (p.in[A_LOG] ? ",present" : ",absent") +
                (p.in[DT_BIAS] ? ",present" : ",absent"),
            "use_gate_in_kernel=true requires a_log with optional dt_bias; omit both when false");
        return false;
    }
    return true;
}

bool CheckOutputs(const Params &p)
{
    const bool keep = (p.features & Flags::kKeep) != 0;
    const bool savedNorm = keep && (p.features & Flags::kNorm);
    const bool enabled[OUTPUT_COUNT] = {true, true, keep, keep, (p.features & Flags::kSigmoid) != 0,
                                        (p.features & Flags::kHistory) != 0, savedNorm, savedNorm, savedNorm, savedNorm};
    for (size_t i = G_CUMSUM; i < OUTPUT_COUNT; ++i) {
        if ((p.out[i] != nullptr) != enabled[i]) {
            const char *condition = i <= A ? "disable_recompute" : i == BETA_EFF ? "use_beta_sigmoid_in_kernel" :
                                    i == H ? "return_intermediate_states" : "disable_recompute && use_qk_l2norm_in_kernel";
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(p.Name(), OUTPUT_NAMES[i], p.out[i] ? "present" : "nullptr",
                                                  std::string(condition) + (enabled[i] ? " is true; output required" :
                                                                                         " is false; expected nullptr"));
            return false;
        }
    }
    return true;
}

DataType OutputType(size_t index, uint64_t features)
{
    if (index == HT) {
        return (features & Flags::kBf16State) ? DataType::DT_BF16 : DataType::DT_FLOAT;
    }
    return (index == G_CUMSUM || index == BETA_EFF || index == Q_RSTD || index == K_RSTD) ? DataType::DT_FLOAT :
                                                                                           DataType::DT_BF16;
}

bool CheckDtypes(Params &p)
{
    for (size_t i = 0; i < INPUT_COUNT; ++i) {
        if (!p.in[i]) {
            continue;
        }
        const auto type = p.in[i]->GetDataType();
        const bool valid = i <= V ? type == DataType::DT_BF16 :
                           type == DataType::DT_FLOAT || (p.v2 && type == DataType::DT_BF16) ||
                               (i >= A_LOG && type == DataType::DT_FLOAT16);
        if (!valid) {
            const char *expected = i <= V ? "BF16" : !p.v2 ? "FP32" : i >= A_LOG ? "FP32/BF16/FP16" : "FP32/BF16";
            OP_LOGE_FOR_INVALID_DTYPE(p.Name(), INPUT_NAMES[i], op::ToString(type).GetString(), expected);
            return false;
        }
    }
    if (p.in[INITIAL_STATE] && p.in[INITIAL_STATE]->GetDataType() == DataType::DT_BF16) {
        p.features |= Flags::kBf16State;
    }
    for (size_t i = 0; i < OUTPUT_COUNT; ++i) {
        const auto expected = OutputType(i, p.features);
        if (p.out[i] && p.out[i]->GetDataType() != expected) {
            OP_LOGE_FOR_INVALID_DTYPE(p.Name(), OUTPUT_NAMES[i], op::ToString(p.out[i]->GetDataType()).GetString(),
                                      op::ToString(expected).GetString());
            return false;
        }
    }
    return true;
}

bool CheckMetadata(const Params &p, Dimensions &d)
{
    if (!p.cu) {
        d.sequences = d.batch;
        d.chunks = ChunkCount(d.tokens, p.chunkSize);
        d.streamChunks = ChunkCount(d.tokens, STREAM_CHUNK);
        return true;
    }
    const size_t size = p.cu->Size();
    if (size < 2 || size - 1 > UINT32_MAX) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(p.Name(), "cu_seqlens.size", std::to_string(size),
                                              "expected N+1 boundaries with a positive uint32 sequence count");
        return false;
    }
    const auto &cu = *p.cu;
    if (cu[0] != 0 || cu[size - 1] != d.tokens) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(p.Name(), "cu_seqlens[0],cu_seqlens[-1]",
                                               std::to_string(cu[0]) + "," + std::to_string(cu[size - 1]),
                                               "expected 0 and T=" + std::to_string(d.tokens));
        return false;
    }
    d.sequences = static_cast<int64_t>(size - 1);
    d.chunks = 0;
    d.streamChunks = 0;
    for (size_t i = 1; i < size; ++i) {
        if (cu[i] < cu[i - 1] || cu[i] > d.tokens) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(p.Name(), "cu_seqlens", std::to_string(cu[i]),
                                                  "boundary " + std::to_string(i) + " must be in [" +
                                                      std::to_string(cu[i - 1]) + "," + std::to_string(d.tokens) + "]");
            return false;
        }
        const int64_t length = cu[i] - cu[i - 1];
        d.chunks += ChunkCount(length, p.chunkSize);
        d.streamChunks += ChunkCount(length, STREAM_CHUNK);
    }
    return true;
}

bool CheckShape(const char *api, const char *name, const aclTensor *tensor, const op::Shape &expected)
{
    if (tensor && tensor->GetViewShape() != expected) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(api, name, op::ToString(tensor->GetViewShape()).GetString(),
                                              std::string("expected ") + op::ToString(expected).GetString());
        return false;
    }
    return true;
}

bool CheckShapes(const Params &p, Dimensions &d)
{
    const bool packed = p.cu != nullptr;
    const size_t rank = packed ? 3 : 4;
    const auto &q = p.in[Q]->GetViewShape();
    const auto &v = p.in[V]->GetViewShape();
    if (q.GetDimNum() != rank || v.GetDimNum() != rank) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            p.Name(), "q,v", std::to_string(q.GetDimNum()) + "," + std::to_string(v.GetDimNum()),
            packed ? "packed layout expects rank-3 [T,H,128] views" : "dense layout expects rank-4 [B,T,H,128] views");
        return false;
    }
    d.batch = packed ? 1 : q.GetDim(0);
    d.tokens = q.GetDim(rank - 3);
    d.hk = q.GetDim(rank - 2);
    d.hv = v.GetDim(rank - 2);
    if (d.batch <= 0 || d.tokens <= 0 || d.hk <= 0 || d.hv <= 0 || d.hv % d.hk != 0 ||
        d.tokens > UINT32_MAX - (STREAM_CHUNK - 1)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            p.Name(), "B,T,Hk,Hv", std::to_string(d.batch) + "," + std::to_string(d.tokens) + "," +
                                         std::to_string(d.hk) + "," + std::to_string(d.hv),
            "expected positive dimensions, Hv divisible by Hk and T+31 representable in uint32");
        return false;
    }
    if (!CheckMetadata(p, d)) {
        return false;
    }
    const auto qkv = [packed, &d](int64_t heads) {
        return packed ? ShapeOf({d.tokens, heads, HEAD_DIM}) : ShapeOf({d.batch, d.tokens, heads, HEAD_DIM});
    };
    const auto gate = ShapeOf({d.batch, d.tokens, d.hv});
    const auto state = ShapeOf({d.sequences, d.hv, HEAD_DIM, HEAD_DIM});
    const auto hat = ShapeOf({d.batch, d.tokens, d.hk, HEAD_DIM});
    const auto rstd = ShapeOf({d.batch, d.hk, d.tokens});
    const auto inGate = packed ? ShapeOf({d.tokens, d.hv}) : gate;
    const op::Shape inputs[INPUT_COUNT] = {qkv(d.hk), qkv(d.hk), qkv(d.hv), inGate, inGate, {}, state, {},
                                           ShapeOf({d.hv}), ShapeOf({d.hv})};
    const op::Shape outputs[OUTPUT_COUNT] = {qkv(d.hv), state, gate, ShapeOf({d.batch, d.hv, d.tokens, p.chunkSize}),
                                             gate, ShapeOf({d.batch, d.chunks, d.hv, HEAD_DIM, HEAD_DIM}),
                                             hat, hat, rstd, rstd};
    for (size_t i = 0; i < INPUT_COUNT; ++i) {
        if (!CheckShape(p.Name(), INPUT_NAMES[i], p.in[i], inputs[i])) {
            return false;
        }
    }
    for (size_t i = 0; i < OUTPUT_COUNT; ++i) {
        if (!CheckShape(p.Name(), OUTPUT_NAMES[i], p.out[i], outputs[i])) {
            return false;
        }
    }
    return true;
}

// Check the entire caller view before a Contiguous or Cast task can access it. Also bound the logical
// materialization size: a zero-stride input may have fewer backing elements than its dense copy.
bool ViewInBounds(const aclTensor *tensor)
{
    const auto &shape = tensor->GetViewShape();
    const auto &strides = tensor->GetViewStrides();
    const auto &storage = tensor->GetStorageShape();
    const int64_t limit = INT64_MAX / (tensor->GetDataType() == DataType::DT_FLOAT ? 4 : 2);
    if (!storage.GetDimNum() || strides.size() != shape.GetDimNum()) {
        return false;
    }
    int64_t elements = 1;
    for (size_t i = 0; i < storage.GetDimNum(); ++i) {
        const auto n = storage.GetDim(i);
        if (n <= 0 || n > limit / elements) {
            return false;
        }
        elements *= n;
    }
    int64_t last = tensor->GetViewOffset();
    if (last < 0 || last >= elements) {
        return false;
    }
    int64_t count = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t n = shape.GetDim(i);
        const int64_t stride = strides[i];
        if (n <= 0 || n > limit / count || stride < 0 || (n > 1 && stride > (elements - 1 - last) / (n - 1))) {
            return false;
        }
        last += (n - 1) * stride;
        count *= n;
    }
    return true;
}

bool CheckStorage(const Params &p)
{
    for (size_t i = 0; i < INPUT_COUNT + OUTPUT_COUNT; ++i) {
        const bool output = i >= INPUT_COUNT;
        const auto *tensor = output ? p.out[i - INPUT_COUNT] : p.in[i];
        if (!tensor) {
            continue;
        }
        const auto *name = output ? OUTPUT_NAMES[i - INPUT_COUNT] : INPUT_NAMES[i];
        if (IsPrivateFormat(tensor->GetStorageFormat()) || IsPrivateFormat(tensor->GetViewFormat())) {
            OP_LOGE_FOR_INVALID_FORMAT(p.Name(), name, "private format", "dense ND-compatible format");
            return false;
        }
        if (!ViewInBounds(tensor)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                p.Name(), name, std::string("invalid strides, span or size: view=") +
                                    op::ToString(tensor->GetViewShape()).GetString() + ", offset=" +
                                    std::to_string(tensor->GetViewOffset()) + ", storage=" +
                                    op::ToString(tensor->GetStorageShape()).GetString());
            return false;
        }
        if (output && !IsContiguous(tensor)) {
            OP_LOGE_FOR_INVALID_STRIDE(p.Name(), name, "non-contiguous", "contiguous destination");
            return false;
        }
    }
    return true;
}

bool CheckParams(Params &p, Dimensions &d, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    for (size_t i = Q; i <= BETA; ++i) {
        if (!p.in[i]) {
            OP_LOGE_WITH_INVALID_INPUT(p.Name(), INPUT_NAMES[i]);
            return false;
        }
    }
    if (!p.out[O] || (!p.v2 && !p.out[HT]) || !workspaceSize || !executor) {
        const char *name = !p.out[O] ? "o" : (!p.v2 && !p.out[HT]) ? "ht" : !workspaceSize ? "workspaceSize" : "executor";
        OP_LOGE_WITH_INVALID_INPUT(p.Name(), name);
        return false;
    }
    return CheckAttributes(p) && CheckOutputs(p) && CheckDtypes(p) && CheckShapes(p, d) && CheckStorage(p);
}

void SetNd(aclTensor *tensor)
{
    tensor->SetStorageFormat(Format::FORMAT_ND);
    tensor->SetViewFormat(Format::FORMAT_ND);
    tensor->SetOriginalFormat(Format::FORMAT_ND);
}

const aclTensor *DenseView(const aclTensor *tensor, const op::Shape &shape, aclOpExecutor *executor)
{
    // Stable may describe the backing allocation as a flat span. Only change executor-owned metadata.
    auto *view = executor->CreateView(tensor, shape, tensor->GetViewOffset());
    if (view) {
        view->SetStorageShape(shape);
        view->SetOriginalShape(shape);
        SetNd(view);
    }
    return view;
}

const aclTensor *InputStorage(const aclTensor *input, size_t index, const Dimensions &d, bool packed,
                              int64_t &tokenMajorMask, aclOpExecutor *executor)
{
    bool headMajor = false;
    op::Shape native = input->GetViewShape();
    if (index <= BETA) {
        const bool matrix = index <= V;
        const int64_t heads = index <= K ? d.hk : d.hv;
        const int64_t width = matrix ? HEAD_DIM : 1;
        const auto &stride = input->GetViewStrides();
        const size_t token = packed ? 0 : 1;
        headMajor = (d.batch == 1 || stride[0] == d.tokens * heads * width) &&
                    (d.tokens == 1 || stride[token] == width) && (heads == 1 || stride[token + 1] == d.tokens * width) &&
                    (!matrix || stride[token + 2] == 1);
        if (!headMajor) {
            tokenMajorMask |= int64_t{1} << index;
        }
        native = ShapeOf({d.batch, heads, d.tokens});
        if (matrix) {
            native.AppendDim(HEAD_DIM);
        }
    }
    const auto *storage = headMajor || IsContiguous(input) ? input : l0op::Contiguous(input, executor);
    const auto *view = storage ? DenseView(storage, native, executor) : nullptr;
    // Cast the physical span, not the caller's possibly transposed view. The mask still describes that span.
    const bool fp32 = index == G || index == BETA || index == A_LOG || index == DT_BIAS;
    return view && fp32 && view->GetDataType() != DataType::DT_FLOAT ? l0op::Cast(view, DataType::DT_FLOAT, executor) :
                                                                      view;
}

const aclTensor *MetadataTensor(const aclIntArray *array, aclOpExecutor *executor)
{
    const auto *tensor = array ? executor->ConvertToTensor(array, DataType::DT_INT64) : nullptr;
    if (tensor) {
        SetNd(const_cast<aclTensor *>(tensor));
    }
    return tensor;
}

const aclIntArray *PrepareMetadata(Params &p, const Dimensions &d, aclOpExecutor *executor)
{
    if (!p.cu) {
        const int64_t empty = 0;
        return executor->AllocIntArray(&empty, 0);
    }
    std::vector<int64_t> counts;
    std::vector<int64_t> indices;
    const bool history = (p.features & Flags::kHistory) != 0;
    counts.reserve(d.sequences);
    indices.reserve(2 * d.streamChunks + (history ? d.sequences : 0));
    for (size_t i = 1; i < p.cu->Size(); ++i) {
        const int64_t count = ChunkCount((*p.cu)[i] - (*p.cu)[i - 1], STREAM_CHUNK);
        counts.push_back(count);
        for (int64_t chunk = 0; chunk < count; ++chunk) {
            indices.push_back(static_cast<int64_t>(i - 1));
            indices.push_back(chunk);
        }
    }
    if (history) {
        // Preserve the Stream32 pairs, then give each sequence a constant-time offset into public h.
        int64_t prefix = 0;
        for (int64_t count : counts) {
            indices.push_back(prefix);
            prefix += ChunkCount(count, p.chunkSize / STREAM_CHUNK);
        }
    }
    p.in[CU] = MetadataTensor(p.cu, executor);
    p.in[INDICES] = MetadataTensor(executor->AllocIntArray(indices.data(), indices.size()), executor);
    if (!p.in[CU] || !p.in[INDICES]) {
        return nullptr;
    }
    return executor->AllocIntArray(counts.data(), counts.size());
}

aclnnStatus BuildExecutor(Params &p, const Dimensions &d, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    auto owner = CREATE_EXECUTOR();
    auto *ex = owner.get();
    if (!ex) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(p.Name(), "executor", "CREATE_EXECUTOR returned nullptr");
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    const auto *counts = PrepareMetadata(p, d, ex);
    if (!counts) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(p.Name(), "cu_seqlens", "failed to allocate Stream32 metadata");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    int64_t tokenMajorMask = 0;
    for (size_t i = 0; i < INPUT_COUNT; ++i) {
        const bool metadata = i == CU || i == INDICES;
        if (!p.in[i]) {
            // Keep holes in the optional argument list (e.g. dense with initial_state) from shifting later slots.
            const auto type = metadata ? DataType::DT_INT64 : DataType::DT_FLOAT;
            p.in[i] = ex->AllocTensor(ShapeOf({0}), type, Format::FORMAT_ND);
        } else if (!metadata) {
            p.in[i] = InputStorage(p.in[i], i, d, p.cu != nullptr, tokenMajorMask, ex);
        }
        if (!p.in[i]) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(p.Name(), INPUT_NAMES[i], "failed to construct L0 input or cast");
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    for (size_t i = 0; i < OUTPUT_COUNT; ++i) {
        if (p.out[i]) {
            const auto shape = i == O ? ShapeOf({d.batch, d.tokens, d.hv, HEAD_DIM}) : p.out[i]->GetViewShape();
            p.out[i] = DenseView(p.out[i], shape, ex);
        } else {
            p.out[i] = ex->AllocTensor(ShapeOf({1}), OutputType(i, p.features), Format::FORMAT_ND);
        }
        if (!p.out[i]) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(p.Name(), OUTPUT_NAMES[i], "failed to construct L0 output");
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    const auto status = l0op::FlashGdnFwd(
        p.in[Q], p.in[K], p.in[V], p.in[G], p.in[BETA], p.in[CU], p.in[INITIAL_STATE], p.in[INDICES], p.in[A_LOG],
        p.in[DT_BIAS], static_cast<float>(p.scale), counts, tokenMajorMask, p.layout, p.chunkSize,
        static_cast<int64_t>(p.features), p.out[O], p.out[HT], p.out[G_CUMSUM], p.out[A], p.out[BETA_EFF], p.out[H],
        p.out[Q_HAT], p.out[K_HAT], p.out[Q_RSTD], p.out[K_RSTD], ex);
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    *workspaceSize = ex->GetWorkspaceSize();
    owner.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus Run(const char *api, void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    const auto status = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    if (status != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(api, "executor", "CommonOpExecutorRun status=" +
                                                                    std::to_string(status) + "; expected ACLNN_SUCCESS");
    }
    return status;
}
} // namespace

aclnnStatus aclnnFlashGdnFwdGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g, const aclTensor *beta,
    const aclIntArray *cu, const aclTensor *h0, double scale, int64_t layout, aclTensor *o, aclTensor *ht,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    Params p{false, {q, k, v, g, beta, nullptr, h0}, {o, ht}, cu, scale, layout};
    Dimensions dims{};
    if (!CheckParams(p, dims, workspaceSize, executor)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    L2_DFX_PHASE_1_WITHOUT_CACHE(aclnnFlashGdnFwd, DFX_IN(q, k, v, g, beta, cu, h0, scale, layout), DFX_OUT(o, ht));
    return BuildExecutor(p, dims, workspaceSize, executor);
}

aclnnStatus aclnnFlashGdnFwd(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFlashGdnFwd);
    return Run("aclnnFlashGdnFwd", workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnFlashGdnFwdV2GetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g, const aclTensor *beta,
    const aclIntArray *cu, const aclTensor *initialState, const aclTensor *aLog, const aclTensor *dtBias,
    double scale, int64_t layout, int64_t chunkSize, bool useExp2, bool useQkL2norm, bool useGate,
    bool useBetaSigmoid, bool allowNegEigval, bool disableRecompute, bool returnIntermediateStates, bool stateVFirst,
    aclTensor *o, aclTensor *ht, aclTensor *gCumsum, aclTensor *a, aclTensor *betaEff, aclTensor *h, aclTensor *qHat,
    aclTensor *kHat, aclTensor *qRstd, aclTensor *kRstd, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    const uint64_t features = (useQkL2norm ? Flags::kNorm : 0) | (useGate ? Flags::kGate : 0) |
                              (useBetaSigmoid ? Flags::kSigmoid : 0) | (allowNegEigval ? Flags::kAllowNeg : 0) |
                              (disableRecompute ? Flags::kKeep : 0) | (returnIntermediateStates ? Flags::kHistory : 0) |
                              (stateVFirst ? Flags::kVFirst : 0) | (dtBias ? Flags::kBias : 0) |
                              (ht ? 0 : Flags::kNoFinal);
    Params p{true, {q, k, v, g, beta, nullptr, initialState, nullptr, aLog, dtBias},
             {o, ht, gCumsum, a, betaEff, h, qHat, kHat, qRstd, kRstd}, cu, scale, layout, chunkSize, useExp2, features};
    Dimensions dims{};
    if (!CheckParams(p, dims, workspaceSize, executor)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    // Packed metadata are derived from actual host boundary values on every call, not just the array length.
    L2_DFX_PHASE_1_WITHOUT_CACHE(
        aclnnFlashGdnFwdV2, DFX_IN(q, k, v, g, beta, cu, initialState, aLog, dtBias, scale, layout, chunkSize, useExp2,
                                   useQkL2norm, useGate, useBetaSigmoid, allowNegEigval, disableRecompute,
                                   returnIntermediateStates, stateVFirst),
        DFX_OUT(o, ht, gCumsum, a, betaEff, h, qHat, kHat, qRstd, kRstd));
    return BuildExecutor(p, dims, workspaceSize, executor);
}

aclnnStatus aclnnFlashGdnFwdV2(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFlashGdnFwdV2);
    return Run("aclnnFlashGdnFwdV2", workspace, workspaceSize, executor, stream);
}
