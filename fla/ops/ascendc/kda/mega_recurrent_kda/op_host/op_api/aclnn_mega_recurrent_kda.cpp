#include "aclnn_mega_recurrent_kda.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/platform.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "op_common/log/log.h"
#include "opdev/tensor_view_utils.h"
#include <string>
#include <cmath>
#include <algorithm>
#include <vector>
#include "../kda_workspace.h"
#include "../kda_metadata.h"
#include <initializer_list>
#include <iterator>
#include <limits>

using namespace op;
namespace {
namespace state = kda::geometry;

struct TensorRequirement {
    const aclTensor *tensor;
    op::DataType dtype;
    bool allowsSlotStride = false;
};

// All supported views are contiguous inside a physical slot. Check an output
// interval against the first slot it can intersect, including strided pools.
bool IsDisjointFromOutput(const aclTensor *input, uintptr_t outBegin, uintptr_t outEnd)
{
    const auto &shape = input->GetViewShape();
    if (!shape.GetDimNum() || shape.GetDim(0) <= 0 || input->Numel() <= 0) {
        return false;
    }
    const uint64_t slots = shape.GetDim(0);
    const uint64_t bytesPerElement = op::TypeSize(input->GetDataType());
    const uint64_t inner = static_cast<uint64_t>(input->Numel()) / slots;
    const auto &strides = input->GetViewStrides();
    if (!bytesPerElement || strides.size() != shape.GetDimNum() || strides[0] < 0 ||
        inner > UINTPTR_MAX / bytesPerElement || uint64_t(strides[0]) > UINTPTR_MAX / bytesPerElement) {
        return false;
    }
    const uintptr_t begin = reinterpret_cast<uintptr_t>(input->GetData());
    const uint64_t width = inner * bytesPerElement, step = uint64_t(strides[0]) * bytesPerElement;
    if (!begin || !width || width > UINTPTR_MAX - begin) {
        return false;
    }
    if (outEnd <= begin) {
        return true;
    }
    uint64_t slot = 0;
    if (outBegin >= begin + width) {
        if (slots == 1) {
            return true;
        }
        if (!step) {
            return false;
        }
        slot = (outBegin - begin - width) / step + 1;
    }
    return slot >= slots ||
           (slot <= (UINTPTR_MAX - begin) / std::max<uint64_t>(step, 1) && begin + slot * step >= outEnd);
}
bool ReadSlotStride(const aclTensor *tensor, std::initializer_list<int64_t> dims, int64_t &stride)
{
    const auto &view = tensor->GetViewShape();
    const auto &strides = tensor->GetViewStrides();
    if (view.GetDimNum() != dims.size() || strides.size() != dims.size()) {
        return false;
    }
    int64_t packed = 1;
    for (size_t j = dims.size(); j-- > 0;) {
        int64_t n = dims.begin()[j];
        if (n != view.GetDim(j) || n <= 0) {
            return false;
        }
        if (j) {
            if (strides[j] != packed) {
                return false;
            }
            if (packed > INT64_MAX / n) {
                return false;
            }
            packed *= n;
        }
    }
    stride = strides[0];
    return stride >= packed;
}

bool HasExactShape(const aclTensor *tensor, std::initializer_list<int64_t> dims)
{
    const auto &view = tensor->GetViewShape();
    if (view.GetDimNum() != dims.size()) {
        return false;
    }
    size_t i = 0;
    for (int64_t d : dims) {
        if (view.GetDim(i++) != d) {
            return false;
        }
    }
    return true;
}

aclnnStatus ReadStateGeometry(const aclTensor *conv_state, const aclTensor *checkpoint_state, const aclTensor *replay_u,
                              const aclTensor *replay_k, const aclTensor *replay_decay, state::Values &geometry)
{
    if (conv_state->GetViewShape().GetDimNum() != 3 || checkpoint_state->GetViewShape().GetDimNum() != 4 ||
        replay_u->GetViewShape().GetDimNum() != 4) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("aclnnMegaRecurrentKda", "state_tensors",
            "conv_state must be 3D and checkpoint_state/replay_u must be 4D");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t dv = checkpoint_state->GetViewShape().GetDim(2);
    const int64_t dk = checkpoint_state->GetViewShape().GetDim(3);
    if (dk != 128 || dv != 128 || replay_u->GetViewShape().GetDim(3) != 128) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "head_k_dim/head_v_dim",
            "head_k_dim=" + std::to_string(dk) + ", head_v_dim=" + std::to_string(dv) +
            " unsupported; allowed value is 128");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t slots = conv_state->GetViewShape().GetDim(0), length = conv_state->GetViewShape().GetDim(1);
    const int64_t heads = replay_u->GetViewShape().GetDim(1), capacity = replay_u->GetViewShape().GetDim(2);
    if (!(heads == 6 || heads == 12 || heads == 96)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "num_heads",
            "num_heads=" + std::to_string(heads) + " unsupported; allowed values are {6, 12, 96}");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (slots <= 0 || length < 3 || capacity <= 0) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("aclnnMegaRecurrentKda", "state_pool",
            "invalid state pool slots, conv_state length (<3) or replay capacity");
        return ACLNN_ERR_PARAM_INVALID;
    }
    geometry[state::PoolSlots] = slots;
    geometry[state::Heads] = heads;
    geometry[state::ConvLength] = length;
    geometry[state::ReplayCapacity] = capacity;
    if (!ReadSlotStride(conv_state, {slots, length, 3 * heads * 128}, geometry[state::ConvStride]) ||
        !ReadSlotStride(checkpoint_state, {slots, heads, 128, 128}, geometry[state::CheckpointStride]) ||
        !ReadSlotStride(replay_u, {slots, heads, capacity, 128}, geometry[state::UStride]) ||
        !ReadSlotStride(replay_k, {slots, heads, capacity, 128}, geometry[state::KStride]) ||
        !ReadSlotStride(replay_decay, {slots, heads, capacity, 128}, geometry[state::DecayStride])) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("aclnnMegaRecurrentKda", "state_strides",
            "state tensor shapes or inner slot strides do not match num_heads in {6, 12, 96} and head_dim == 128");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus BuildSequencePlan(const aclTensor *hidden_states, const aclIntArray *state_indices,
                              const aclIntArray *conv_num_accepted_tokens, const aclIntArray *cu_seqlens,
                              state::Values &geometry, std::vector<int32_t> &indices, std::vector<int32_t> &accepted)
{
    const auto &hidden = hidden_states->GetViewShape();
    const int64_t rank = hidden.GetDimNum();
    if ((rank != 2 && rank != 3) || hidden.GetDim(rank - 1) <= 0 || !state_indices || !conv_num_accepted_tokens) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto batch = state_indices->Size();
    if (!batch || batch > UINT32_MAX || conv_num_accepted_tokens->Size() != batch ||
        (rank == 3 && (hidden.GetDim(0) != static_cast<int64_t>(batch) || cu_seqlens)) ||
        (rank == 2 && (!cu_seqlens || cu_seqlens->Size() != batch + 1))) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    indices.resize(batch);
    accepted.resize(batch);
    for (size_t i = 0; i < batch; ++i) {
        const int64_t id = (*state_indices)[i], count = (*conv_num_accepted_tokens)[i];
        if (id < 0 || id > INT32_MAX || count < 0 || count > INT32_MAX) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        indices[i] = static_cast<int32_t>(id);
        accepted[i] = static_cast<int32_t>(count);
    }
    const int64_t sequence = rank == 3 ? hidden.GetDim(1) : 0;
    try {
        const uint64_t tokens = rank == 3 ? kda::checkedProduct(batch, sequence) : hidden.GetDim(0);
        if (tokens < 1 || tokens > 384) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                "aclnnMegaRecurrentKda", "tokens",
                "tokens=" + std::to_string(tokens) + " is out of supported range [1, 384]");
            return ACLNN_ERR_PARAM_INVALID;
        }
        std::vector<int64_t> prefix;
        if (cu_seqlens) {
            prefix.reserve(batch + 1);
            for (size_t i = 0; i <= batch; ++i) {
                prefix.push_back((*cu_seqlens)[i]);
            }
        }
        kda::Shape shape{static_cast<int64_t>(batch),    sequence,
                         static_cast<int64_t>(tokens),   geometry[state::Heads],
                         geometry[state::PoolSlots],     geometry[state::ConvLength],
                         geometry[state::ReplayCapacity]};
        auto plan =
            kda::makeTiling(shape, prefix.empty() ? nullptr : prefix.data(), indices.data(), accepted.data(), 3);
        if (plan.bytes > INT64_MAX) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        geometry[state::WorkspaceBytes] = static_cast<int64_t>(plan.bytes);
        geometry[state::CrossesTile] = plan.kernel == kda::TemplateId::T02;
    } catch (const std::exception &e) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("aclnnMegaRecurrentKda", "workspace_plan", e.what());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}
bool IsVector(const aclTensor *tensor, op::DataType dtype, int64_t length)
{
    return tensor && tensor->GetDataType() == dtype && tensor->GetViewShape().GetDimNum() == 1 &&
           tensor->Numel() == length && tensor->GetViewStrides()[0] == 1;
}

aclnnStatus BuildDevicePlan(const aclTensor *hidden, const aclTensor *ids, const aclTensor *counts,
                            const aclTensor *prefix, const aclTensor *plan, state::Values &geometry)
{
    const auto arch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (arch != NpuArch::DAV_3510 && arch != NpuArch::DAV_2201) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "soc", "unsupported NPU architecture for MegaRecurrentKda");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto &dims = hidden->GetViewShape();
    const auto rank = dims.GetDimNum();
    if ((rank != 2 && rank != 3) || dims.GetDim(rank - 1) <= 0 || !ids) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t batch = ids->Numel();
    const bool packed = rank == 2;
    const int64_t seq = packed ? 0 : dims.GetDim(1);
    if (batch <= 0 || batch > INT32_MAX || !IsVector(ids, DataType::DT_INT32, batch) ||
        !IsVector(counts, DataType::DT_INT32, batch) ||
        (!packed && (dims.GetDim(0) != batch || seq <= 0 || seq > INT32_MAX / batch || prefix || plan))) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t tokens = packed ? dims.GetDim(0) : batch * seq;
    if (tokens < 1 || tokens > 384) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "tokens",
            "tokens=" + std::to_string(tokens) + " is out of supported range [1, 384]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!packed && (geometry[state::ConvLength] < seq + 2 || geometry[state::ReplayCapacity] < seq)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "conv_state/replay",
            "BSH requires conv_state.shape[1] >= seq + 2 (got " + std::to_string(geometry[state::ConvLength]) +
                ") and replay capacity >= seq (got " + std::to_string(geometry[state::ReplayCapacity]) +
                ") for seq=" + std::to_string(seq));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if ((!packed && tokens < batch) || geometry[state::PoolSlots] < batch ||
        geometry[state::ConvLength] < 3 || geometry[state::ReplayCapacity] < 1 ||
        (packed &&
         ((!IsVector(prefix, DataType::DT_INT32, batch + 1) && !IsVector(prefix, DataType::DT_INT64, batch + 1)) ||
          !IsVector(plan, DataType::DT_INT32, 2 + (tokens + 15) / 16)))) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "cu_seqlens/metadata/slots",
            "invalid batch/slot count or cu_seqlens/metadata length");
        return ACLNN_ERR_PARAM_INVALID;
    }
    kda::Shape shape{batch,
                     seq,
                     tokens,
                     geometry[state::Heads],
                     geometry[state::PoolSlots],
                     geometry[state::ConvLength],
                     geometry[state::ReplayCapacity]};
    try {
        const bool crosses = !packed && tokens > 64 && 64 % seq != 0;
        auto bytes = kda::workspaceFor(shape, false, 3).bytes;
        if ((packed && tokens > 64) || crosses) {
            bytes = std::max(bytes, kda::workspaceFor(shape, true, 3).bytes);
        }
        if (bytes > INT64_MAX) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        geometry[state::WorkspaceBytes] = bytes;
        geometry[state::CrossesTile] = packed ? 2 : crosses;
    } catch (const std::exception &e) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("aclnnMegaRecurrentKda", "workspace_plan", e.what());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}
} // namespace

namespace l0op {
OP_TYPE_REGISTER(MegaRecurrentKda);

template <typename IndexInput>
aclnnStatus LaunchMegaRecurrentKda(const aclTensor *hidden_states, const aclTensor *qkv_projection_weight,
                                   const aclTensor *decay_projection_a_weight,
                                   const aclTensor *decay_projection_b_weight, const aclTensor *beta_projection_weight,
                                   const aclTensor *output_gate_projection_weight, const aclTensor *output_norm_weight,
                                   const aclTensor *output_projection_weight, const aclTensor *conv1d_weight,
                                   aclTensor *conv_state, const aclTensor *checkpoint_state, aclTensor *replay_u,
                                   aclTensor *replay_k, aclTensor *replay_decay, const IndexInput *state_indices,
                                   const IndexInput *conv_num_accepted_tokens, const aclTensor *a_log,
                                   const aclTensor *dt_bias, const IndexInput *cu_seqlens, const aclTensor *plan,
                                   float scale, float lower_bound, float rms_norm_eps, const aclTensor *out,
                                   aclOpExecutor *executor, const aclTensor *weightScale, int64_t mxAlg)
{
    state::Values geometry{};
    auto status = ReadStateGeometry(conv_state, checkpoint_state, replay_u, replay_k, replay_decay, geometry);
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    const aclTensor *ids = nullptr, *counts = nullptr, *prefixTensor = nullptr;
    std::vector<int32_t> indices, accepted;
    if constexpr (std::is_same_v<IndexInput, aclIntArray>) {
        status = BuildSequencePlan(hidden_states, state_indices, conv_num_accepted_tokens, cu_seqlens, geometry,
                                   indices, accepted);
        if (status != ACLNN_SUCCESS) {
            return status;
        }
        ids = executor->ConvertToTensor(indices.data(), indices.size(), op::DataType::DT_INT32);
        counts = executor->ConvertToTensor(accepted.data(), accepted.size(), op::DataType::DT_INT32);
        prefixTensor = cu_seqlens ? executor->ConvertToTensor(cu_seqlens, op::DataType::DT_INT64) : nullptr;
        if (!ids || !counts || (cu_seqlens && !prefixTensor)) {
            return ACLNN_ERR_INNER_NULLPTR;
        }
    } else {
        ids = state_indices;
        counts = conv_num_accepted_tokens;
        prefixTensor = cu_seqlens;
        status = BuildDevicePlan(hidden_states, ids, counts, prefixTensor, plan, geometry);
        if (status != ACLNN_SUCCESS) {
            return status;
        }
    }
    const aclIntArray *stateInfo = executor->AllocIntArray(geometry.data(), geometry.size());
    if (!stateInfo) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ADD_TO_LAUNCHER_LIST_AICORE(
        MegaRecurrentKda,
        OP_INPUT(hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight,
                 beta_projection_weight, output_gate_projection_weight, output_norm_weight, output_projection_weight,
                 conv1d_weight, conv_state, checkpoint_state, replay_u, replay_k, replay_decay, ids, counts, a_log,
                 dt_bias, prefixTensor, plan, weightScale),
        OP_OUTPUT(out, conv_state, replay_u, replay_k, replay_decay),
        OP_ATTR(scale, lower_bound, rms_norm_eps, stateInfo, mxAlg));
}
} // namespace l0op

template <typename IndexInput>
static aclnnStatus
GetWorkspaceSize(const aclTensor *hidden_states, const aclTensor *qkv_projection_weight,
                 const aclTensor *decay_projection_a_weight, const aclTensor *decay_projection_b_weight,
                 const aclTensor *beta_projection_weight, const aclTensor *output_gate_projection_weight,
                 const aclTensor *output_norm_weight, const aclTensor *output_projection_weight,
                 const aclTensor *conv1d_weight, aclTensor *conv_state, const aclTensor *checkpoint_state,
                 aclTensor *replay_u, aclTensor *replay_k, aclTensor *replay_decay, const IndexInput *state_indices,
                 const IndexInput *conv_num_accepted_tokens, const aclTensor *a_log, const aclTensor *dt_bias,
                 const IndexInput *cu_seqlens, const aclTensor *plan, double scale, double lower_bound,
                 double rms_norm_eps, const aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor,
                 const aclTensor *weightScale = nullptr, int64_t mxAlg = 0, bool int8Qkv = false)
{
    if (!workspaceSize || !executor || !out) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const TensorRequirement required[] = {
        {hidden_states, op::DataType::DT_BF16},
        {qkv_projection_weight, int8Qkv ? op::DataType::DT_INT8 :
                                (weightScale ? op::DataType::DT_FLOAT8_E4M3FN : op::DataType::DT_BF16)},
        {decay_projection_a_weight, op::DataType::DT_BF16},
        {decay_projection_b_weight, op::DataType::DT_BF16},
        {beta_projection_weight, op::DataType::DT_BF16},
        {output_gate_projection_weight, op::DataType::DT_BF16},
        {output_norm_weight, op::DataType::DT_FLOAT},
        {output_projection_weight, op::DataType::DT_BF16},
        {conv1d_weight, op::DataType::DT_BF16},
        {conv_state, op::DataType::DT_BF16, true},
        {checkpoint_state, op::DataType::DT_FLOAT, true},
        {replay_u, op::DataType::DT_FLOAT, true},
        {replay_k, op::DataType::DT_FLOAT16, true},
        {replay_decay, op::DataType::DT_FLOAT, true},
        {a_log, op::DataType::DT_FLOAT},
        {dt_bias, op::DataType::DT_FLOAT},
        {out, op::DataType::DT_BF16},
    };
    for (const auto &requirement : required) {
        if (!requirement.tensor) {
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if (requirement.tensor->GetDataType() != requirement.dtype ||
            (!requirement.allowsSlotStride && !IsContiguous(requirement.tensor))) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    const auto &wlInShape = hidden_states->GetViewShape();
    const auto wlRank = wlInShape.GetDimNum();
    if (wlRank != 2 && wlRank != 3) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("aclnnMegaRecurrentKda", "hidden_states", "expected 2D (TH) or 3D (BSH)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t wlHidden = wlInShape.GetDim(wlRank - 1);
    if (wlHidden != 7168) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "hidden_size",
            "hidden_size=" + std::to_string(wlHidden) + " unsupported; allowed value is 7168");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t totalTokens = wlRank == 2 ? wlInShape.GetDim(0) :
        (wlInShape.GetDim(0) > 0 && wlInShape.GetDim(1) > 0 && wlInShape.GetDim(0) <= 384 ?
            wlInShape.GetDim(0) * wlInShape.GetDim(1) :
            (wlInShape.GetDim(0) == 0 || wlInShape.GetDim(1) == 0 ? 0 : -1));
    if (totalTokens < 1 || totalTokens > 384) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "tokens",
            "tokens=" + std::to_string(wlRank == 2 ? wlInShape.GetDim(0) : totalTokens) +
            " is out of supported range [1, 384]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (checkpoint_state->GetViewShape().GetDimNum() != 4 || replay_u->GetViewShape().GetDimNum() != 4) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("aclnnMegaRecurrentKda", "checkpoint_state/replay_u", "must be 4D");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t wlDv = checkpoint_state->GetViewShape().GetDim(2);
    const int64_t wlDk = checkpoint_state->GetViewShape().GetDim(3);
    if (wlDk != 128 || wlDv != 128 || !HasExactShape(output_norm_weight, {128})) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "head_k_dim/head_v_dim",
            "head_k_dim=" + std::to_string(wlDk) + ", head_v_dim=" + std::to_string(wlDv) +
            " unsupported; allowed value is 128");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t wlHeads = replay_u->GetViewShape().GetDim(1);
    if (!(wlHeads == 6 || wlHeads == 12 || wlHeads == 96)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "num_heads",
            "num_heads=" + std::to_string(wlHeads) + " unsupported; allowed values are {6, 12, 96}");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t wlWidth = wlHeads * 128;
    if (!HasExactShape(decay_projection_a_weight, {128, 7168}) ||
        !HasExactShape(decay_projection_b_weight, {wlWidth, 128}) ||
        !HasExactShape(beta_projection_weight, {wlHeads, 7168}) ||
        !HasExactShape(output_gate_projection_weight, {wlWidth, 7168}) ||
        !HasExactShape(output_projection_weight, {7168, wlWidth}) ||
        !HasExactShape(a_log, {wlHeads}) ||
        !HasExactShape(dt_bias, {wlHeads, 128}) ||
        (!weightScale && !int8Qkv && !HasExactShape(qkv_projection_weight, {3 * wlWidth, 7168})) ||
        (weightScale && !int8Qkv && !HasExactShape(qkv_projection_weight, {1, 7168, 3 * wlWidth}))) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "num_qk_heads/num_v_heads",
            "QKV/Gate/Beta/Decay/Out projection shapes must all match N in {6, 12, 96}, D=128, H=7168");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!HasExactShape(conv1d_weight, {4, 3 * wlWidth}) &&
        !HasExactShape(conv1d_weight, {3, wlHeads, 4, 128}) &&
        !HasExactShape(conv1d_weight, {3, 4, 128})) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "conv1d_weight",
            "conv_kernel_width must be 4 (expected [4, 3*N*128], [3, N, 4, 128], or [3, 4, 128])");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (out->GetViewShape() != hidden_states->GetViewShape()) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "out", "out shape must match hidden_states");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!std::isfinite(scale)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "scale",
            "scale=" + std::to_string(scale) + " must be finite");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!std::isfinite(lower_bound) || lower_bound < -5 || lower_bound > 0) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "lower_bound",
            "lower_bound=" + std::to_string(lower_bound) + " must be finite and in [-5, 0]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!std::isfinite(rms_norm_eps) || rms_norm_eps < std::numeric_limits<float>::min()) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "rms_norm_eps",
            "rms_norm_eps=" + std::to_string(rms_norm_eps) + " must be finite and >= FLT_MIN");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const uintptr_t outBegin = reinterpret_cast<uintptr_t>(out->GetData());
    const int64_t elements = out->Numel();
    if (!outBegin || elements <= 0 || uint64_t(elements) > (UINTPTR_MAX - outBegin) / sizeof(uint16_t)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const uintptr_t outEnd = outBegin + uint64_t(elements) * sizeof(uint16_t);
    for (size_t i = 0; i + 1 < std::size(required); ++i) {
        if (!IsDisjointFromOutput(required[i].tensor, outBegin, outEnd)) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if constexpr (std::is_same_v<IndexInput, aclTensor>) {
        for (const auto *tensor : {state_indices, conv_num_accepted_tokens, cu_seqlens, plan}) {
            if (tensor && !IsDisjointFromOutput(tensor, outBegin, outEnd)) return ACLNN_ERR_PARAM_INVALID;
        }
    }
    const auto &inputShape = hidden_states->GetViewShape();
    const auto rank = inputShape.GetDimNum();
    if (rank != 2 && rank != 3) return ACLNN_ERR_PARAM_INVALID;
    const int64_t hidden = inputShape.GetDim(rank - 1);
    if (hidden <= 0 || hidden > INT32_MAX || (int8Qkv && hidden % 32) || (weightScale && !int8Qkv && hidden % 64)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (int8Qkv) {
        const auto arch = GetCurrentPlatformInfo().GetCurNpuArch();
        const auto &view = qkv_projection_weight->GetViewShape();
        const auto &storage = qkv_projection_weight->GetStorageShape();
        const auto &replay = replay_u->GetViewShape();
        if (arch != NpuArch::DAV_2201 ||
            replay.GetDimNum() != 4 || replay.GetDim(1) <= 0 || replay.GetDim(1) > INT32_MAX / 384) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        const int64_t cols = replay.GetDim(1) * 384;
        if (view.GetDimNum() != 2 || view.GetDim(0) != hidden || view.GetDim(1) != cols ||
            storage.GetDimNum() != 4 || storage.GetDim(0) != cols / 32 || storage.GetDim(1) != hidden / 16 ||
            storage.GetDim(2) != 16 || storage.GetDim(3) != 32 ||
            qkv_projection_weight->GetStorageFormat() != op::Format::FORMAT_FRACTAL_NZ ||
            !IsVector(weightScale, DataType::DT_BF16, cols) || weightScale->GetStorageFormat() != op::Format::FORMAT_ND ||
            !IsDisjointFromOutput(weightScale, outBegin, outEnd)) return ACLNN_ERR_PARAM_INVALID;
    } else if (weightScale) {
        const auto &view = qkv_projection_weight->GetViewShape();
        if (GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_3510 || (mxAlg != 0 && mxAlg != 1) ||
            view.GetDimNum() != 3 || view.GetDim(0) != 1 || view.GetDim(1) != hidden ||
            replay_u->GetViewShape().GetDimNum() != 4 ||
            view.GetDim(2) / 384 != replay_u->GetViewShape().GetDim(1) || view.GetDim(2) % 384 ||
            qkv_projection_weight->GetStorageFormat() != op::Format::FORMAT_FRACTAL_NZ ||
            weightScale->GetDataType() != op::DataType::DT_FLOAT8_E8M0 ||
            weightScale->GetStorageFormat() != op::Format::FORMAT_ND || !IsContiguous(weightScale) ||
            !IsDisjointFromOutput(weightScale, outBegin, outEnd)) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        const auto &storage = qkv_projection_weight->GetStorageShape();
        const auto &groups = weightScale->GetViewShape();
        const int64_t cols = view.GetDim(2);
        if (storage.GetDimNum() != 5 || storage.GetDim(0) != 1 || storage.GetDim(1) != cols / 32 ||
            storage.GetDim(2) != hidden / 16 || storage.GetDim(3) != 16 || storage.GetDim(4) != 32 ||
            groups.GetDimNum() != 4 || groups.GetDim(0) != 1 || groups.GetDim(1) != hidden / 64 ||
            groups.GetDim(2) != cols || groups.GetDim(3) != 2) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else if (qkv_projection_weight->GetStorageFormat() != op::Format::FORMAT_ND) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnMegaRecurrentKda", "qkv_projection_weight",
            "BF16 qkv_projection_weight requires FORMAT_ND");
        return ACLNN_ERR_PARAM_INVALID;
    }
    auto holder = CREATE_EXECUTOR();
    if (!holder.get()) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    auto status = l0op::LaunchMegaRecurrentKda(
        hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight,
        beta_projection_weight, output_gate_projection_weight, output_norm_weight, output_projection_weight,
        conv1d_weight, conv_state, checkpoint_state, replay_u, replay_k, replay_decay, state_indices,
        conv_num_accepted_tokens, a_log, dt_bias, cu_seqlens, plan, static_cast<float>(scale),
        static_cast<float>(lower_bound), static_cast<float>(rms_norm_eps), out, holder.get(), weightScale, mxAlg);
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    *workspaceSize = holder->GetWorkspaceSize();
    holder.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
extern "C" aclnnStatus aclnnMegaRecurrentKda(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                             aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMegaRecurrentKda);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

extern "C" aclnnStatus aclnnMegaRecurrentKdaGetWorkspaceSize(
    const aclTensor *hidden_states, const aclTensor *qkv_projection_weight, const aclTensor *decay_projection_a_weight,
    const aclTensor *decay_projection_b_weight, const aclTensor *beta_projection_weight,
    const aclTensor *output_gate_projection_weight, const aclTensor *output_norm_weight,
    const aclTensor *output_projection_weight, const aclTensor *conv1d_weight, aclTensor *conv_state,
    const aclTensor *checkpoint_state, aclTensor *replay_u, aclTensor *replay_k, aclTensor *replay_decay,
    const aclIntArray *state_indices, const aclIntArray *conv_num_accepted_tokens, const aclTensor *a_log,
    const aclTensor *dt_bias, const aclIntArray *cu_seqlens, double scale, double lower_bound, double rms_norm_eps,
    const aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnMegaRecurrentKda,
                   DFX_IN(hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight,
                          beta_projection_weight, output_gate_projection_weight, output_norm_weight,
                          output_projection_weight, conv1d_weight, conv_state, checkpoint_state, replay_u, replay_k,
                          replay_decay, state_indices, conv_num_accepted_tokens, a_log, dt_bias, cu_seqlens, scale,
                          lower_bound, rms_norm_eps),
                   DFX_OUT(out, conv_state, replay_u, replay_k, replay_decay));
    return GetWorkspaceSize(hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight,
                            beta_projection_weight, output_gate_projection_weight, output_norm_weight,
                            output_projection_weight, conv1d_weight, conv_state, checkpoint_state, replay_u, replay_k,
                            replay_decay, state_indices, conv_num_accepted_tokens, a_log, dt_bias, cu_seqlens, nullptr,
                            scale, lower_bound, rms_norm_eps, out, workspaceSize, executor);
}

extern "C" aclnnStatus aclnnMegaRecurrentKdaV2GetWorkspaceSize(
    const aclTensor *hidden_states, const aclTensor *qkv_projection_weight, const aclTensor *decay_projection_a_weight,
    const aclTensor *decay_projection_b_weight, const aclTensor *beta_projection_weight,
    const aclTensor *output_gate_projection_weight, const aclTensor *output_norm_weight,
    const aclTensor *output_projection_weight, const aclTensor *conv1d_weight, aclTensor *conv_state,
    const aclTensor *checkpoint_state, aclTensor *replay_u, aclTensor *replay_k, aclTensor *replay_decay,
    const aclTensor *state_indices, const aclTensor *conv_num_accepted_tokens, const aclTensor *a_log,
    const aclTensor *dt_bias, const aclTensor *cu_seqlens, const aclTensor *plan, double scale, double lower_bound,
    double rms_norm_eps, const aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnMegaRecurrentKdaV2,
                   DFX_IN(hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight,
                          beta_projection_weight, output_gate_projection_weight, output_norm_weight,
                          output_projection_weight, conv1d_weight, conv_state, checkpoint_state, replay_u, replay_k,
                          replay_decay, state_indices, conv_num_accepted_tokens, a_log, dt_bias, cu_seqlens, plan,
                          scale, lower_bound, rms_norm_eps),
                   DFX_OUT(out, conv_state, replay_u, replay_k, replay_decay));
    return GetWorkspaceSize(hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight,
                            beta_projection_weight, output_gate_projection_weight, output_norm_weight,
                            output_projection_weight, conv1d_weight, conv_state, checkpoint_state, replay_u, replay_k,
                            replay_decay, state_indices, conv_num_accepted_tokens, a_log, dt_bias, cu_seqlens, plan,
                            scale, lower_bound, rms_norm_eps, out, workspaceSize, executor);
}

extern "C" aclnnStatus aclnnMegaRecurrentKdaV2(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                               aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

extern "C" aclnnStatus aclnnMegaRecurrentKdaMxGetWorkspaceSize(
    const aclTensor *hidden_states, const aclTensor *qkv_projection_weight, const aclTensor *decay_projection_a_weight,
    const aclTensor *decay_projection_b_weight, const aclTensor *beta_projection_weight,
    const aclTensor *output_gate_projection_weight, const aclTensor *output_norm_weight,
    const aclTensor *output_projection_weight, const aclTensor *conv1d_weight, aclTensor *conv_state,
    const aclTensor *checkpoint_state, aclTensor *replay_u, aclTensor *replay_k, aclTensor *replay_decay,
    const aclTensor *state_indices, const aclTensor *conv_num_accepted_tokens, const aclTensor *a_log,
    const aclTensor *dt_bias, const aclTensor *cu_seqlens, const aclTensor *plan, const aclTensor *weightScale,
    int64_t mxAlg, double scale, double lower_bound,
    double rms_norm_eps, const aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (!weightScale) return ACLNN_ERR_PARAM_NULLPTR;
    L2_DFX_PHASE_1(aclnnMegaRecurrentKdaMx,
                   DFX_IN(hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight,
                          beta_projection_weight, output_gate_projection_weight, output_norm_weight,
                          output_projection_weight, conv1d_weight, conv_state, checkpoint_state, replay_u, replay_k,
                          replay_decay, state_indices, conv_num_accepted_tokens, a_log, dt_bias, cu_seqlens, plan, weightScale, mxAlg,
                          scale, lower_bound, rms_norm_eps),
                   DFX_OUT(out, conv_state, replay_u, replay_k, replay_decay));
    return GetWorkspaceSize(hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight,
                            beta_projection_weight, output_gate_projection_weight, output_norm_weight,
                            output_projection_weight, conv1d_weight, conv_state, checkpoint_state, replay_u, replay_k,
                            replay_decay, state_indices, conv_num_accepted_tokens, a_log, dt_bias, cu_seqlens, plan,
                            scale, lower_bound, rms_norm_eps, out, workspaceSize, executor, weightScale, mxAlg);
}

extern "C" aclnnStatus aclnnMegaRecurrentKdaMx(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                               aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
extern "C" aclnnStatus aclnnMegaRecurrentKdaInt8GetWorkspaceSize(
    const aclTensor *hidden_states, const aclTensor *qkv_projection_weight, const aclTensor *decay_projection_a_weight,
    const aclTensor *decay_projection_b_weight, const aclTensor *beta_projection_weight,
    const aclTensor *output_gate_projection_weight, const aclTensor *output_norm_weight,
    const aclTensor *output_projection_weight, const aclTensor *conv1d_weight, aclTensor *conv_state,
    const aclTensor *checkpoint_state, aclTensor *replay_u, aclTensor *replay_k, aclTensor *replay_decay,
    const aclTensor *state_indices, const aclTensor *conv_num_accepted_tokens, const aclTensor *a_log,
    const aclTensor *dt_bias, const aclTensor *cu_seqlens, const aclTensor *plan, const aclTensor *weightScale,
    double scale, double lower_bound, double rms_norm_eps, const aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (!weightScale) return ACLNN_ERR_PARAM_NULLPTR;
    L2_DFX_PHASE_1(aclnnMegaRecurrentKdaInt8,
                   DFX_IN(hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight,
                          beta_projection_weight, output_gate_projection_weight, output_norm_weight,
                          output_projection_weight, conv1d_weight, conv_state, checkpoint_state, replay_u, replay_k,
                          replay_decay, state_indices, conv_num_accepted_tokens, a_log, dt_bias, cu_seqlens, plan, weightScale,
                          scale, lower_bound, rms_norm_eps),
                   DFX_OUT(out, conv_state, replay_u, replay_k, replay_decay));
    return GetWorkspaceSize(hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight,
                            beta_projection_weight, output_gate_projection_weight, output_norm_weight,
                            output_projection_weight, conv1d_weight, conv_state, checkpoint_state, replay_u, replay_k,
                            replay_decay, state_indices, conv_num_accepted_tokens, a_log, dt_bias, cu_seqlens, plan,
                            scale, lower_bound, rms_norm_eps, out, workspaceSize, executor, weightScale, 0, true);
}

extern "C" aclnnStatus aclnnMegaRecurrentKdaInt8(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                               aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
