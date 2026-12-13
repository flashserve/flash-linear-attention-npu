// 校验可写视图和请求描述符，再构造并运行 ACLNN 执行器。

#include "../../op_kernel/kda_recoverssm_commit_compact_fused_tiling.h"
#include "acl/acl_rt.h"
#include <algorithm>
#include <array>
#include <limits>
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

// 若存在一组非零且在形状范围内的索引差，使按步长计算的偏移差为零，则视图内部重叠。
// 常见的规则步长通常在按步长排序并比较各轴跨度后即可判定。
struct WriteAxis {
    int64_t stride;
    int64_t limit;
};

constexpr size_t MaxPageRank = 4;
using WriteAxes = std::array<WriteAxis, MaxPageRank>;
using WideOffset = __int128_t;

// 求步长的最大公约数，用于排除不可能命中目标的偏移差。
inline int64_t StrideGcd(int64_t left, int64_t right)
{
    while (right != 0) {
        const int64_t remainder = left % right;
        left = right;
        right = remainder;
    }
    return left;
}

// 在除数为正时，对有符号偏移量的商向上取整。
inline WideOffset CeilDiv(WideOffset a, int64_t positive)
{
    return a / positive + (a % positive > 0);
}

// 当正整数 a、m 互质时求 a 模 m 的逆元，并处理 m 等于 1 的情况。
inline WideOffset InverseMod(int64_t a, int64_t m)
{
    WideOffset x = 1;
    WideOffset y = 0;
    while (m != 0) {
        const int64_t q = a / m;
        const int64_t r = a % m;
        a = m;
        m = r;
        const WideOffset next = x - q * y;
        x = y;
        y = next;
    }
    return x;
}

// 查找能产生目标偏移且至少有一轴非零的有界索引差。
inline bool HasOffsetDifference(const WriteAxes &axes, size_t rank, WideOffset target, bool nonzero)
{
    const WriteAxis axis = axes[rank - 1];
    if (rank == 1) {
        return target % axis.stride == 0 && target >= -WideOffset(axis.limit) * axis.stride &&
               target <= WideOffset(axis.limit) * axis.stride && (nonzero || target != 0);
    }
    WideOffset span = 0;
    int64_t pitchGcd = 0;
    for (size_t i = 0; i + 1 < rank; ++i) {
        span += WideOffset(axes[i].limit) * axes[i].stride;
        pitchGcd = StrideGcd(pitchGcd, axes[i].stride);
    }
    const int64_t divisor = StrideGcd(axis.stride, pitchGcd);
    if (target % divisor != 0) {
        return false;
    }
    // 仅遍历使剩余偏移落在其他轴可达范围内、
    // 且为这些轴步长最大公约数倍数的索引差。二维时可直接求解。
    const int64_t period = pitchGcd / divisor;
    const WideOffset low = std::max(-WideOffset(axis.limit), CeilDiv(target - span, axis.stride));
    const WideOffset high = std::min(WideOffset(axis.limit), -CeilDiv(-target - span, axis.stride));
    const WideOffset residue = (target / divisor % period) * InverseMod(axis.stride / divisor, period) % period;
    for (WideOffset d = residue + CeilDiv(low - residue, period) * period; d <= high; d += period) {
        if (HasOffsetDifference(axes, rank - 1, target - d * axis.stride, nonzero || d != 0)) {
            return true;
        }
    }
    return false;
}

// 在步长维数和符号已校验后，检查可写视图内是否有不同元素指向同一地址。
template <typename Shape, typename Strides>
bool HasWriteOverlap(const Shape &shape, const Strides &strides)
{
    WriteAxes axes{};
    size_t rank = 0;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) > 1) {
            if (strides[i] == 0) {
                return true;
            }
            axes[rank++] = {strides[i], shape.GetDim(i) - 1};
        }
    }
    std::sort(axes.begin(), axes.begin() + rank, [](WriteAxis a, WriteAxis b) {
        return a.stride < b.stride;
    });
    WideOffset span = 0;
    size_t ambiguous = 0;
    for (size_t i = 0; i < rank; ++i) {
        if (axes[i].stride <= span) {
            ambiguous = i + 1;
        }
        span += WideOffset(axes[i].limit) * axes[i].stride;
    }
    return ambiguous != 0 && HasOffsetDifference(axes, ambiguous, 0, false);
}

// 上报出错参数及原因，再返回 ACLNN 参数错误码。
aclnnStatus Invalid(const std::string &name, const std::string &reason)
{
    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, name.c_str(), reason);
    return ACLNN_ERR_PARAM_INVALID;
}

// 将期望维度格式化为形状不匹配时的诊断信息。
std::string ShapeText(std::initializer_list<int64_t> dims)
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

// 从实际张量描述符取得并格式化逻辑视图形状。
std::string ShapeText(const aclTensor *tensor)
{
    return KdaRecoverssm::ActualShape(tensor->GetViewShape());
}

// 按该参数的约束校验数据类型和逻辑维度。
aclnnStatus CheckTensor(const char *name, const aclTensor *tensor, std::initializer_list<int64_t> dims, const KdaRecoverssm::InputTypeRule &rule)
{
    const auto dtype = tensor->GetDataType();
    if (!CheckType(dtype, rule.types)) {
        return Invalid(name, std::string("Expected ") + rule.description + ", got " + op::ToString(dtype).GetString());
    }
    const auto &shape = tensor->GetViewShape();
    size_t i = 0;
    bool matches = shape.GetDimNum() == dims.size();
    for (int64_t dim : dims) {
        matches = matches && shape.GetDim(i++) == dim;
    }
    return matches ? ACLNN_SUCCESS : Invalid(name, "Expected " + ShapeText(dims) + ", got " + ShapeText(tensor));
}

// 存储描述符的形状用于计算底层内存可容纳的元素总数。
// 在计算逻辑设备地址前，检查带步长的视图是否完全落在有效存储内。
aclnnStatus CheckStorage(const char *name, const aclTensor *tensor, int32_t device, uint64_t bytes)
{
    if (tensor->GetStorageFormat() != Format::FORMAT_ND) {
        return Invalid(name, "Expected ND storage format.");
    }
    const auto &shape = tensor->GetViewShape();
    const auto &strides = tensor->GetViewStrides();
    const auto offset = tensor->GetViewOffset();
    if (offset < 0 || shape.GetDimNum() != strides.size()) {
        return Invalid(name, "Invalid offset or stride rank.");
    }
    bool empty = false;
    for (size_t axis = 0; axis < strides.size(); ++axis) {
        const auto extent = shape.GetDim(axis);
        if (extent < 0 || strides[axis] < 0) {
            return Invalid(name, "Negative extent or stride.");
        }
        empty = empty || extent == 0;
    }
    const auto address = reinterpret_cast<uintptr_t>(tensor->GetStorageAddr());
    if (empty && !address) {
        return ACLNN_SUCCESS;
    }
    if (!empty) {
        uint64_t last = offset;
        for (size_t axis = 0; axis < strides.size(); ++axis) {
            const auto extent = shape.GetDim(axis);
            if (extent > 1 && static_cast<uint64_t>(strides[axis]) > (UINT64_MAX - last) / (extent - 1)) {
                return Invalid(name, "Element index overflows on axis " + std::to_string(axis));
            }
            if (extent > 1) {
                last += static_cast<uint64_t>(extent - 1) * strides[axis];
            }
        }
        const auto count = tensor->GetStorageShape().GetShapeSize();
        if (!address || count <= 0 || last >= static_cast<uint64_t>(count) || last > (UINTPTR_MAX - address) / bytes) {
            return Invalid(name, "Strided view exceeds its storage.");
        }
    }
    aclrtPtrAttributes attributes{};
    const auto pointerStatus = aclrtPointerGetAttributes(tensor->GetStorageAddr(), &attributes);
    if (pointerStatus == ACL_ERROR_INVALID_PARAM) {
        return Invalid(name, "Storage has no valid runtime pointer attributes.");
    }
    if (pointerStatus != ACL_SUCCESS) {
        const std::string reason = "aclrtPointerGetAttributes failed with code " + std::to_string(pointerStatus);
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, name, reason.c_str());
        return ACLNN_ERR_RUNTIME_ERROR;
    }
    if (attributes.location.type != ACL_MEM_LOCATION_TYPE_DEVICE || attributes.location.id != static_cast<uint32_t>(device)) {
        return Invalid(name, "Expected device " + std::to_string(device) + " with NPU memory, got location type " +
                             std::to_string(attributes.location.type) + ", device " + std::to_string(attributes.location.id));
    }
    return ACLNN_SUCCESS;
}
} // 命名空间

// 校验所有层的张量及请求向量，并准备原地执行。
extern "C" aclnnStatus aclnnKdaRecoverssmCommitCompactFusedGetWorkspaceSize(
    const aclTensorList *conv, const aclTensorList *state, const aclTensorList *correction,
    const aclTensorList *normalizedKey, const aclTensorList *decay, const aclTensor *stateIndices,
    const aclTensor *commitLens, const aclTensor *finalStateIndices, const aclTensor *stateCommitLensOptional,
    const aclTensor *boundaryCommitLensOptional, const aclTensor *boundaryStateIndicesOptional,
    const aclTensor *boundaryRecoveryLensOptional, bool alignMode, int64_t nullBlockId,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    using namespace KdaRecoverssm;
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    const aclTensorList *lists[] = {state, correction, conv, normalizedKey, decay};
    const char *names[] = {"state", "correction", "conv", "normalizedKey", "decay"};
    const size_t ranks[] = {4, 4, 3, 4, 4};
    OP_CHECK_NULL(state, return ACLNN_ERR_PARAM_NULLPTR);
    if (!state->Size() || state->Size() > UINT32_MAX) {
        return Invalid("state", "Expected a nonempty list with at most UINT32_MAX layers.");
    }
    const size_t layers = state->Size();
    for (size_t group = 0; group < 5; ++group) {
        if (!lists[group]) {
            OP_LOGE_WITH_INVALID_INPUT(OP_NAME, names[group]);
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if (lists[group]->Size() != layers) {
            return Invalid(names[group], "Expected " + std::to_string(layers) + " layers, got " +
                                         std::to_string(lists[group]->Size()));
        }
        if (!(*lists[group])[0]) {
            OP_LOGE_WITH_INVALID_INPUT(OP_NAME, names[group]);
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if ((*lists[group])[0]->GetViewShape().GetDimNum() != ranks[group]) {
            return Invalid(names[group], "Expected rank " + std::to_string(ranks[group]) + " at layer 0, got shape " +
                                         ShapeText((*lists[group])[0]));
        }
    }
    const auto &ss = (*state)[0]->GetViewShape();
    const auto &cs = (*conv)[0]->GetViewShape();
    const auto &ks = (*normalizedKey)[0]->GetViewShape();
    const auto blocks = ss.GetDim(0);
    const auto heads = ss.GetDim(1);
    const auto slots = ks.GetDim(2);
    const auto records = ks.GetDim(0);
    const auto hk = ks.GetDim(1);
    OP_CHECK_NULL(stateIndices, return ACLNN_ERR_PARAM_NULLPTR);
    if (stateIndices->GetViewShape().GetDimNum() != 1) {
        return Invalid("stateIndices", "Expected INT32[B].");
    }
    const auto batch = stateIndices->GetViewShape().GetDim(0);
    if (records < batch || batch <= 0 || blocks <= 0 || heads <= 0 || hk <= 0 || heads % hk ||
        slots < 0 || slots > cs.GetDim(2) || cs.GetDim(2) <= 0 || cs.GetDim(2) > INT32_MAX ||
        cs.GetDim(1) <= 0 || cs.GetDim(1) > INT32_MAX) {
        return Invalid("dimensions", "Expected R>=B>0, positive P,HK,HV with HK dividing HV, "
            "1<=C,W<=INT32_MAX and 0<=S<=W; got state=" + ShapeText((*state)[0]) +
            ", conv=" + ShapeText((*conv)[0]) + ", normalizedKey=" + ShapeText((*normalizedKey)[0]) +
            ", stateIndices=" + ShapeText(stateIndices));
    }
    const std::initializer_list<int64_t> shapes[] = {{blocks, heads, ValueDim, KeyDim}, {records, heads, slots, ValueDim},
        {blocks, cs.GetDim(1), cs.GetDim(2)}, {records, hk, slots, KeyDim}, {records, hk, slots, KeyDim}};
    int32_t device = -1;
    const auto deviceStatus = aclrtGetDevice(&device);
    if (deviceStatus != ACL_SUCCESS) {
        const std::string reason = "aclrtGetDevice failed with code " + std::to_string(deviceStatus);
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "aclrtGetDevice", reason.c_str());
        return ACLNN_ERR_RUNTIME_ERROR;
    }
    for (size_t layer = 0; layer < layers; ++layer) {
        for (size_t group = 0; group < 5; ++group) {
            const auto *page = (*lists[group])[layer];
            if (!page) {
                OP_LOGE_WITH_INVALID_INPUT(OP_NAME, names[group]);
                return ACLNN_ERR_PARAM_NULLPTR;
            }
            if (page->GetDataType() != (*lists[group])[0]->GetDataType()) {
                return Invalid(names[group], "Layer " + std::to_string(layer) + ": expected " +
                    op::ToString((*lists[group])[0]->GetDataType()).GetString() + ", got " +
                    op::ToString(page->GetDataType()).GetString());
            }
            const auto status = CheckTensor(names[group], page, shapes[group], PageTypes[group]);
            if (status != ACLNN_SUCCESS) {
                return status;
            }
            const uint64_t bytes = ge::GetSizeByDataType(page->GetDataType());
            const auto storage = CheckStorage(names[group], page, device, bytes);
            if (storage != ACLNN_SUCCESS) {
                return storage;
            }
            const auto &strides = page->GetViewStrides();
            if (group != ConvRefInput && strides[ColumnAxis] != 1) {
                return Invalid(names[group], "Layer " + std::to_string(layer) +
                    ": expected last-axis stride 1, got " + std::to_string(strides[ColumnAxis]));
            }
            if ((lists[group] == state || lists[group] == conv) &&
                HasWriteOverlap(page->GetViewShape(), page->GetViewStrides())) {
                return Invalid(names[group], "Overlapping writable elements at layer " + std::to_string(layer));
            }
            const auto &firstStrides = (*lists[group])[0]->GetViewStrides();
            for (size_t axis = 0; axis < strides.size(); ++axis) {
                if (strides[axis] != firstStrides[axis]) {
                    return Invalid(names[group], "Layer " + std::to_string(layer) + ", axis " + std::to_string(axis) +
                        ": expected layer 0 stride " + std::to_string(firstStrides[axis]) +
                        ", got " + std::to_string(strides[axis]));
                }
            }
        }
    }
    const aclTensor *requests[] = {stateIndices, commitLens, finalStateIndices, stateCommitLensOptional,
                                   boundaryCommitLensOptional, boundaryStateIndicesOptional, boundaryRecoveryLensOptional};
    const char *requestNames[] = {"stateIndices", "commitLens", "finalStateIndices", "stateCommitLens",
                                  "boundaryCommitLens", "boundaryStateIndices", "boundaryRecoveryLens"};
    for (size_t i = 0; i < PlanVectors; ++i) {
        if (i >= 3 && !alignMode && !requests[i]) {
            requests[i] = stateIndices;
        }
        if (!requests[i]) {
            OP_LOGE_WITH_INVALID_INPUT(OP_NAME, requestNames[i]);
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        const auto status = CheckTensor(requestNames[i], requests[i], {batch}, RequestType);
        if (status != ACLNN_SUCCESS) {
            return status;
        }
        const auto storage = CheckStorage(requestNames[i], requests[i], device, sizeof(int32_t));
        if (storage != ACLNN_SUCCESS) {
            return storage;
        }
    }
    // 即使张量形状相同，属性仍可能改变请求解码方式和 tiling 结果。
    L2_DFX_PHASE_1(aclnnKdaRecoverssmCommitCompactFused,
                   DFX_IN(conv, state, correction, normalizedKey, decay, stateIndices, commitLens, finalStateIndices,
                          requests[3], requests[4], requests[5], requests[6], alignMode, nullBlockId),
                   DFX_OUT(conv, state));
    auto owner = CREATE_EXECUTOR();
    if (!owner.get()) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    // Verify 缓存槽数为 0 时，所有合法请求都为空。
    // CANN 无法从零容量存储创建带偏移的视图，即使视图也没有元素。
    if (slots == 0) {
        *workspaceSize = 0;
        owner.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    const auto status = l0op::KdaRecoverssmCommitCompactFused(state, correction, conv, normalizedKey, decay,
        requests, alignMode, nullBlockId, owner.get());
    if (status != ACLNN_SUCCESS) {
        return status;
    }
    *workspaceSize = owner->GetWorkspaceSize();
    if (*workspaceSize > WorkspaceLimit) {
        return Invalid("workspaceSize", "Executor requires more than 200 MiB.");
    }
    owner.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

// 使用调用方提供的 workspace 和设备流运行已准备好的算子。
extern "C" aclnnStatus aclnnKdaRecoverssmCommitCompactFused(void *workspace, uint64_t workspaceSize,
                                                            aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnKdaRecoverssmCommitCompactFused);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
