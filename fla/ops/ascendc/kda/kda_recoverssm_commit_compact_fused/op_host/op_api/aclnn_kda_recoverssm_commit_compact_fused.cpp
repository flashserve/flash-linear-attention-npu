#include "../../op_kernel/kda_recoverssm_commit_compact_fused_tiling.h"
#include "../kda_layer_tables.h"
#include <string>
#include <initializer_list>
#include "op_common/log/log.h"
#include "aclnn_kda_recoverssm_commit_compact_fused.h"
#include "kda_recoverssm_commit_compact_fused.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace
{
constexpr const char *OP_NAME = "aclnnKdaRecoverssmCommitCompactFused";

constexpr const char *TensorNames[] = {"initial_state",
                                       "conv_state",
                                       "correction",
                                       "k",
                                       "g",
                                       "state_indices",
                                       "commit_lens",
                                       "final_state_indices",
                                       "boundary_state_indices",
                                       "boundary_recovery_lens"};

aclnnStatus Invalid(const std::string &name, const std::string &reason)
{
    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, name.c_str(), reason);
    return ACLNN_ERR_PARAM_INVALID;
}

template <typename Dims> std::string ShapeText(const Dims &dims)
{
    std::string text = "[";
    for (int64_t dim : dims) {
        if (text.size() > 1) {
            text += ",";
        }
        text += std::to_string(dim);
    }
    return text + "]";
}

std::string ShapeText(const aclTensor *tensor)
{
    const auto &shape = tensor->GetViewShape();
    std::string text = "[";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (i) {
            text += ",";
        }
        text += std::to_string(shape.GetDim(i));
    }
    return text + "]";
}

aclnnStatus CheckTensor(const char *name, const aclTensor *tensor, std::initializer_list<int64_t> dims, bool request)
{
    const auto dtype = tensor->GetDataType();
    if (request ? dtype != DataType::DT_INT32 : (dtype != DataType::DT_FLOAT && dtype != DataType::DT_BF16)) {
        return Invalid(name, std::string("Expected ") + (request ? "INT32" : "FP32 or BF16") + ", got " +
                                 op::ToString(dtype).GetString());
    }
    const auto &shape = tensor->GetViewShape();
    size_t i = 0;
    bool matches = shape.GetDimNum() == dims.size();
    for (int64_t dim : dims) {
        matches = matches && shape.GetDim(i++) == dim;
    }
    return matches ? ACLNN_SUCCESS : Invalid(name, "Expected " + ShapeText(dims) + ", got " + ShapeText(tensor));
}

bool IsStrideFormat(Format format)
{
    return format == Format::FORMAT_NCHW || format == Format::FORMAT_ND || format == Format::FORMAT_NCDHW ||
           format == Format::FORMAT_NCL;
}

bool SameWritableView(const aclTensor *input, const aclTensor *output)
{
    return input->GetStorageAddr() == output->GetStorageAddr() && input->GetViewOffset() == output->GetViewOffset() &&
           input->GetDataType() == output->GetDataType() && input->GetViewShape() == output->GetViewShape() &&
           input->GetViewStrides() == output->GetViewStrides();
}

}

namespace
{
// Header: three list lengths. Each record represents all layers with identical
// device, dtype, shape and writable gradient flag. Its first index identifies the argument in diagnostics.
constexpr int64_t FirstGradRole = sizeof(TensorNames) / sizeof(TensorNames[0]);
constexpr size_t HeaderFields = 3;
constexpr size_t DescLayer = 1;
constexpr size_t DescDevice = 2;
constexpr size_t DescDtype = 3;
constexpr size_t DescRank = 4;
constexpr int64_t BoundaryIndicesRole = 8;
constexpr int64_t BoundaryLensRole = 9;
constexpr int64_t OmittedBoundaryRank = -2;
constexpr size_t DescDims = 5;
constexpr size_t DescFields = 10; // role, first index, device, ACL dtype, rank, dims[5]

std::string DescriptorShape(const aclIntArray &data, size_t pos)
{
    std::string value = "[";
    for (int64_t i = 0; i < data[pos + DescRank] && i < 5; ++i) {
        if (i) {
            value += ",";
        }
        value += std::to_string(data[pos + DescDims + i]);
    }
    return value + "]";
}

std::string DtypeName(int64_t code)
{
    switch (code) {
    case ACL_FLOAT:
        return "FP32";
    case ACL_FLOAT16:
        return "FLOAT16";
    case ACL_BF16:
        return "BF16";
    case ACL_INT32:
        return "INT32";
    case ACL_INT64:
        return "INT64";
    case ACL_DOUBLE:
        return "FLOAT64";
    default:
        return "ACL dtype " + std::to_string(code);
    }
}

aclnnStatus CheckLayerDescriptors(const aclIntArray *descriptors, int64_t layers, const aclTensor *const (&inputs)[10])
{
    if (!descriptors || descriptors->Size() < HeaderFields + DescFields ||
        (descriptors->Size() - HeaderFields) % DescFields != 0) {
        return Invalid("layerDescriptors", "Expected three list lengths and complete tensor descriptors.");
    }
    const auto &data = *descriptors;
    for (size_t role = 0; role < 3; ++role) {
        if (data[role] <= 0 || data[role] != layers) {
            return Invalid(TensorNames[role],
                           "Expected a non-empty list of D=" + std::to_string(layers) + " layers, got " +
                               (data[role] < 0 ? std::string("a non-list") : std::to_string(data[role])));
        }
    }
    size_t first[10]{};
    const int64_t device = data[HeaderFields + DescDevice];
    for (size_t pos = HeaderFields; pos < data.Size(); pos += DescFields) {
        const int64_t encodedRole = data[pos];
        // An extended record carries the observed storage format in the first dimension slot.
        constexpr int64_t FormatRoleBase = 2 * FirstGradRole;
        if (encodedRole >= FormatRoleBase && encodedRole < FormatRoleBase + FirstGradRole) {
            const auto arg = encodedRole - FormatRoleBase;
            const auto name =
                std::string(TensorNames[arg]) + (arg < 3 ? "[" + std::to_string(data[pos + DescLayer]) + "]" : "");
            return Invalid(name, "Expected a stride-addressable base format (NCHW/ND/NCDHW/NCL), got format " +
                                     std::to_string(data[pos + DescDims]));
        }
        const bool writableGrad = encodedRole == FirstGradRole || encodedRole == FirstGradRole + 1;
        const int64_t role = writableGrad ? encodedRole - FirstGradRole : encodedRole;
        const int64_t index = data[pos + DescLayer], rank = data[pos + DescRank], dtype = data[pos + DescDtype];
        if (role < 0 || role >= 10 || index < 0 || index >= (role < 3 ? layers : 1)) {
            return Invalid("layerDescriptors",
                           "Invalid role/index " + std::to_string(role) + "/" + std::to_string(index));
        }
        const auto name = std::string(TensorNames[role]) + (role < 3 ? "[" + std::to_string(index) + "]" : "");
        if ((role == BoundaryIndicesRole || role == BoundaryLensRole) && rank == OmittedBoundaryRank) {
            return Invalid(name, "boundary_state_indices and boundary_recovery_lens must be provided together "
                                 "or both omitted. Got " + name + "=None.");
        }
        if (rank < 0) {
            return Invalid(name, "Expected a tensor, got a non-tensor.");
        }
        if (device < 0 || data[pos + DescDevice] != device) {
            return Invalid(name, "Expected the same NPU device as initial_state[0] (" + std::to_string(device) +
                                     "), got device " + std::to_string(data[pos + DescDevice]) + " (-1 means CPU).");
        }
        const bool request = role >= 5;
        if (request ? dtype != ACL_INT32 : (dtype != ACL_FLOAT && dtype != ACL_BF16)) {
            return Invalid(name, std::string("Expected ") + (request ? "INT32" : "FP32 or BF16") + ", got " +
                                     DtypeName(dtype));
        }
        const int64_t expectedRank = request ? 1 : (role >= 3 ? 5 : (role == 1 ? 3 : 4));
        if (rank != expectedRank) {
            return Invalid(name, "Expected rank " + std::to_string(expectedRank) + ", got " + std::to_string(rank));
        }
        if (writableGrad) {
            return Invalid(name, "Expected requires_grad=False for writable state, got requires_grad=True.");
        }
        if (index == 0 && !first[role]) {
            first[role] = pos;
        } else if (!first[role] || role >= 3 || index == 0) {
            return Invalid(name, "Invalid representative layer index.");
        }
        if (index == 0) {
            const auto *input = inputs[role];
            if (input == nullptr) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, name.c_str(),
                                                         "Expected a tensor descriptor, got null.");
                return ACLNN_ERR_PARAM_NULLPTR;
            }
            if (static_cast<int64_t>(input->GetDataType()) != dtype) {
                return Invalid(name, std::string("Expected actual tensor dtype ") +
                                         op::ToString(input->GetDataType()).GetString() + ", got descriptor " +
                                         DtypeName(dtype));
            }
            const auto &shape = input->GetViewShape();
            bool matches = shape.GetDimNum() == static_cast<size_t>(rank);
            for (int64_t axis = 0; matches && axis < rank; ++axis) {
                matches = shape.GetDim(axis) == data[pos + DescDims + axis];
            }
            if (!matches) {
                return Invalid(name, "Expected actual tensor shape " + ShapeText(input) + ", got descriptor " +
                                         DescriptorShape(data, pos));
            }
        }
        const size_t ref = first[role];
        if (dtype != data[ref + DescDtype]) {
            return Invalid(name, "Expected layer 0 dtype " + DtypeName(data[ref + DescDtype]) + ", got " + DtypeName(dtype));
        }
        for (int64_t axis = 0; axis < rank; ++axis) {
            if (data[pos + DescDims + axis] != data[ref + DescDims + axis]) {
                return Invalid(name, "Expected layer 0 shape " + DescriptorShape(data, ref) + ", got " +
                                         DescriptorShape(data, pos));
            }
        }
    }
    for (size_t role = 0; role < 10; ++role) {
        if (!first[role]) {
            return Invalid(TensorNames[role], "Missing tensor descriptor.");
        }
    }
    return ACLNN_SUCCESS;
}
} // namespace

extern "C" aclnnStatus aclnnKdaRecoverssmCommitCompactFusedGetWorkspaceSize(
    const aclTensor *stateBases, const aclTensor *correctionBases, const aclTensor *correctionBlockStrides,
    const aclTensor *convBases, const aclTensor *convBlockStrides, const aclTensor *convChannelStrides,
    const aclTensor *convTokenStrides, const aclTensor *initialStateRef, const aclTensor *correctionRef,
    const aclTensor *convStateRef, const aclTensor *k, const aclTensor *g, const aclTensor *stateIndices,
    const aclTensor *commitLens, const aclTensor *finalStateIndices, const aclTensor *boundaryStateIndices,
    const aclTensor *boundaryRecoveryLens, int64_t layers, int64_t blocks, int64_t heads, int64_t channels,
    int64_t history, int64_t cacheTokens, int64_t convLayout, const aclIntArray *layerDescriptors,
    const aclTensor *initialStateOut, const aclTensor *convStateOut, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (workspaceSize == nullptr || executor == nullptr) {
        const char *missing = workspaceSize == nullptr ? "workspaceSize" : "executor";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, missing,
                                                 "Received null, expected a writable output pointer.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const aclTensor *required[] = {stateBases,
                                   correctionBases,
                                   correctionBlockStrides,
                                   convBases,
                                   convBlockStrides,
                                   convChannelStrides,
                                   convTokenStrides,
                                   initialStateRef,
                                   correctionRef,
                                   convStateRef,
                                   k,
                                   g,
                                   stateIndices,
                                   commitLens,
                                   finalStateIndices,
                                   boundaryStateIndices,
                                   boundaryRecoveryLens,
                                   initialStateOut,
                                   convStateOut};
    const char *names[] = {"stateBases",
                           "correctionBases",
                           "correctionBlockStrides",
                           "convBases",
                           "convBlockStrides",
                           "convChannelStrides",
                           "convTokenStrides",
                           "initialStateRef",
                           "correctionRef",
                           "convStateRef",
                           "k",
                           "g",
                           "stateIndices",
                           "commitLens",
                           "finalStateIndices",
                           "boundaryStateIndices",
                           "boundaryRecoveryLens",
                           "initialStateOut",
                           "convStateOut"};
    if ((boundaryStateIndices == nullptr) != (boundaryRecoveryLens == nullptr)) {
        const char *missing = boundaryStateIndices == nullptr ? "boundary_state_indices" : "boundary_recovery_lens";
        return Invalid(missing, std::string("Received null for ") + missing +
                                    "; expected both boundary tensors. Use (-1, 0) for requests without snapshots.");
    }
    for (size_t i = 0; i < sizeof(required) / sizeof(*required); ++i) {
        const aclTensor *tensor = required[i];
        if (tensor == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, names[i], "Received null, expected a tensor descriptor.");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if (!IsStrideFormat(tensor->GetStorageFormat()) || !IsStrideFormat(tensor->GetViewFormat())) {
            return Invalid(names[i], "Expected a base storage/view format, got " +
                                         std::to_string(static_cast<int64_t>(tensor->GetStorageFormat())) + "/" +
                                         std::to_string(static_cast<int64_t>(tensor->GetViewFormat())));
        }
    }
    const aclTensor *actual[] = {
        initialStateRef,   convStateRef,         correctionRef,       k, g, stateIndices, commitLens,
        finalStateIndices, boundaryStateIndices, boundaryRecoveryLens};
    const auto descriptorStatus = CheckLayerDescriptors(layerDescriptors, layers, actual);
    if (descriptorStatus != ACLNN_SUCCESS) {
        return descriptorStatus;
    }
    if (convLayout != 0 && convLayout != 1) {
        const auto reason = std::string("Expected 0 (PCW) or 1 (PWC), got ") + std::to_string(convLayout);
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "conv_state_layout", reason);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!KdaRecoverssm::ValidConvExtent(channels)) {
        return Invalid("channels", KdaRecoverssm::ConvExtentError(channels));
    }
    if (!KdaRecoverssm::ValidConvExtent(history)) {
        return Invalid("history", KdaRecoverssm::ConvExtentError(history));
    }
    if (layers <= 0 || blocks <= 0 || heads <= 0 || cacheTokens < 0 || cacheTokens > history) {
        const auto reason = std::string("Expected positive D/P/H/C/W and 0 <= S <= W; got ") + std::to_string(layers) +
                            "/" + std::to_string(blocks) + "/" + std::to_string(heads) + "/" +
                            std::to_string(channels) + "/" + std::to_string(history) + "/" +
                            std::to_string(cacheTokens);
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "dimensions", reason);
        return ACLNN_ERR_PARAM_INVALID;
    }
    for (size_t i = 0; i < sizeof(KdaRecoverssm::LayerTables) / sizeof(KdaRecoverssm::LayerTables[0]); ++i) {
        const auto &table = KdaRecoverssm::LayerTables[i];
        const auto *tensor = required[i];
        if (tensor->GetDataType() != DataType::DT_INT64 ||
            !KdaRecoverssm::MatchesLayerTable(tensor->GetViewShape(), layers, table)) {
            return Invalid(table.name, "Expected INT64 " + KdaRecoverssm::LayerTableShape(layers, table) + ", got " +
                                           op::ToString(tensor->GetDataType()).GetString() + " " + ShapeText(tensor));
        }
    }
    const auto &keyShape = k->GetViewShape();
    if (keyShape.GetDimNum() != 5) {
        return Invalid("k", "Expected [D,P,HK,S,128], got " + ShapeText(k));
    }
    const int64_t keyHeads = keyShape.GetDim(2);
    if (keyHeads <= 0 || heads % keyHeads != 0) {
        return Invalid("k", "Expected HV to be a positive multiple of HK with HK > 0, got HV=" + std::to_string(heads) +
                                ", HK=" + std::to_string(keyHeads));
    }
    struct FloatInput {
        const char *name;
        const aclTensor *tensor;
        std::initializer_list<int64_t> dims;
    };
    const FloatInput inputs[] = {
        {"initial_state", initialStateRef, {blocks, heads, KdaRecoverssm::KeyDim, KdaRecoverssm::KeyDim}},
        {"correction", correctionRef, {blocks, heads, cacheTokens, KdaRecoverssm::KeyDim}},
        {"conv_state", convStateRef, {blocks, convLayout ? history : channels, convLayout ? channels : history}},
        {"k", k, {layers, blocks, keyHeads, cacheTokens, KdaRecoverssm::KeyDim}},
        {"g", g, {layers, blocks, keyHeads, cacheTokens, KdaRecoverssm::KeyDim}}};
    for (const auto &input : inputs) {
        const auto status = CheckTensor(input.name, input.tensor, input.dims, false);
        if (status != ACLNN_SUCCESS) {
            return status;
        }
    }
    if (k->GetDataType() != g->GetDataType()) {
        return Invalid("g", std::string("Expected k dtype ") + op::ToString(k->GetDataType()).GetString() + ", got " +
                                op::ToString(g->GetDataType()).GetString());
    }
    const auto &batchShape = stateIndices->GetViewShape();
    if (batchShape.GetDimNum() != 1 || batchShape.GetDim(0) < 1) {
        return Invalid("state_indices", "Expected [B] with B>=1, got " + ShapeText(stateIndices));
    }
    const aclTensor *requests[] = {stateIndices, commitLens, finalStateIndices, boundaryStateIndices,
                                   boundaryRecoveryLens};
    for (size_t i = 0; i < 5; ++i) {
        const auto status = CheckTensor(TensorNames[5 + i], requests[i], {batchShape.GetDim(0)}, true);
        if (status != ACLNN_SUCCESS) {
            return status;
        }
    }
    if (!SameWritableView(initialStateRef, initialStateOut) || !SameWritableView(convStateRef, convStateOut)) {
        const char *name = SameWritableView(initialStateRef, initialStateOut) ? "convStateOut" : "initialStateOut";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, name,
            "Output and input differ in storage, offset, dtype, shape or stride; expected the same writable view.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (cacheTokens > 0 &&
        (k->GetStorageAddr() == nullptr || k->GetStorageAddr() != g->GetStorageAddr() ||
         g->GetViewOffset() < k->GetViewOffset() || g->GetViewOffset() - k->GetViewOffset() != KdaRecoverssm::KeyDim)) {
        const auto reason = std::string("Expected shared packed storage with g offset 128 elements after k; shared=") +
                            (k->GetStorageAddr() == g->GetStorageAddr() ? "true" : "false") +
                            ", k offset=" + std::to_string(k->GetViewOffset()) +
                            ", g offset=" + std::to_string(g->GetViewOffset());
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "k/g", reason);
        return ACLNN_ERR_PARAM_INVALID;
    }
    L2_DFX_PHASE_1(aclnnKdaRecoverssmCommitCompactFused,
                   DFX_IN(stateBases, correctionBases, correctionBlockStrides, convBases, convBlockStrides,
                          convChannelStrides, convTokenStrides, initialStateRef, correctionRef, convStateRef, k, g,
                          stateIndices, commitLens, finalStateIndices, boundaryStateIndices, boundaryRecoveryLens),
                   DFX_OUT(initialStateOut, convStateOut));
    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "executor",
                                                 "CREATE_EXECUTOR returned null, expected a valid executor.");
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    const auto status = l0op::KdaRecoverssmCommitCompactFused(
        stateBases, correctionBases, correctionBlockStrides, convBases, convBlockStrides, convChannelStrides,
        convTokenStrides, initialStateRef, correctionRef, convStateRef, k, g, stateIndices, commitLens,
        finalStateIndices, boundaryStateIndices, boundaryRecoveryLens, initialStateOut, convStateOut, layers, blocks,
        heads, channels, history, cacheTokens, convLayout, uniqueExecutor.get());
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnKdaRecoverssmCommitCompactFused(void *workspace, uint64_t workspaceSize,
                                                            aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnKdaRecoverssmCommitCompactFused);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
