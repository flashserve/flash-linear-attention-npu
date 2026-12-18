#include "op_common/log/log.h"
#include "aclnn_chunk_gdn2_bwd.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_def.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"
#include <cmath>
#include <limits>
#include <vector>

namespace l0op {
OP_TYPE_REGISTER(ChunkGdn2Bwd);

aclnnStatus Launch(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *b, const aclTensor *wg, const aclTensor *g,
    const aclTensor *d_o, const aclTensor *akk, const aclTensor *aqk,
    const aclTensor *h0, const aclTensor *dht, const aclTensor *q_rstd,
    const aclTensor *k_rstd, const aclTensor *a_log, const aclTensor *dt_bias,
    const aclTensor *w_wy, const aclTensor *v_new, const aclTensor *h,
    const aclTensor *metadata, float scale, int64_t gateMode, float lowerBound, int64_t chunkSize,
    const aclTensor *dq, const aclTensor *dk, const aclTensor *dv,
    const aclTensor *db, const aclTensor *dw, const aclTensor *dg,
    const aclTensor *dh0, const aclTensor *d_a_log, const aclTensor *d_dt_bias,
    aclOpExecutor *executor)
{
    // The default CANN name splitter inserts an underscore before the digit in GDN2.
    static const bool registered = [] {
        op::BinConfigJsonDict::UpdateConfigJsonPath(ChunkGdn2BwdOpTypeId(), "chunk_gdn2_bwd.json");
        return true;
    }();
    (void)registered;
    return ADD_TO_LAUNCHER_LIST_AICORE(ChunkGdn2Bwd,
        OP_INPUT(q, k, v, b, wg, g, d_o, akk, aqk, h0, dht, q_rstd, k_rstd,
                 a_log, dt_bias, w_wy, v_new, h, metadata),
        OP_OUTPUT(dq, dk, dv, db, dw, dg, dh0, d_a_log, d_dt_bias),
        OP_ATTR(scale, gateMode, lowerBound, chunkSize));
}
} // namespace l0op

namespace {
bool Matches(const aclTensor *t, std::initializer_list<int64_t> dims, op::DataType dtype)
{
    if (!t || !op::IsContiguous(t) || t->GetDataType() != dtype) return false;
    const auto shape = t->GetViewShape();
    if (shape.GetDimNum() != dims.size()) return false;
    size_t i = 0;
    for (const auto d : dims) {
        if (shape.GetDim(i++) != d) return false;
    }
    return true;
}
} // namespace

extern "C" aclnnStatus aclnnChunkGdn2BwdGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *b, const aclTensor *wg, const aclTensor *g,
    const aclTensor *d_o, const aclTensor *akk, const aclTensor *aqk,
    const aclTensor *h0, const aclTensor *dht, const aclTensor *q_rstd,
    const aclTensor *k_rstd, const aclTensor *a_log, const aclTensor *dt_bias,
    const aclTensor *w_wy, const aclTensor *v_new, const aclTensor *h,
    const aclIntArray *lengths, double scale, int64_t gateMode, double lowerBound, int64_t chunkSize,
    const aclTensor *dq, const aclTensor *dk, const aclTensor *dv,
    const aclTensor *db, const aclTensor *dw, const aclTensor *dg,
    const aclTensor *dh0, const aclTensor *d_a_log, const aclTensor *d_dt_bias,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (!q || !v || !lengths || !workspaceSize || !executor) return ACLNN_ERR_PARAM_NULLPTR;
    const auto qs = q->GetViewShape(), vs = v->GetViewShape();
    const auto dtype = q->GetDataType(), fp32 = op::DataType::DT_FLOAT;
    if (qs.GetDimNum() != 3 || vs.GetDimNum() != 3 ||
        (dtype != fp32 && dtype != op::DataType::DT_BF16 && dtype != op::DataType::DT_FLOAT16))
        return ACLNN_ERR_PARAM_INVALID;
    const int64_t t = qs.GetDim(0), heads = qs.GetDim(1), key = qs.GetDim(2), value = vs.GetDim(2);
    if (t <= 0 || heads <= 0 || heads > UINT32_MAX || lengths->Size() == 0 ||
        lengths->Size() > UINT32_MAX || key <= 0 || key > 256 || value <= 0 || value > 256 ||
        (chunkSize != 32 && chunkSize != 64) ||
        !std::isfinite(scale) || gateMode < 0 || gateMode > 4 ||
        (gateMode >= 3 && (!std::isfinite(lowerBound) || lowerBound >= 0)) ||
        (gateMode == 4 && lowerBound < -5)) return ACLNN_ERR_PARAM_INVALID;
    const auto sequences = static_cast<int64_t>(lengths->Size());
    // Only this A3 dtype row consumes the original dense training layout.
    // The FP32 row retains the existing compact, variable-length ABI.
    const bool native = b && b->GetDataType() == op::DataType::DT_BF16;
    if (native && (op::GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_2201 ||
                   dtype != op::DataType::DT_BF16 || key != 128 || value != 128 ||
                   heads > UINT32_MAX / (128 * 4) || chunkSize != 64 || gateMode != 4 ||
                   q_rstd || k_rstd || t % sequences != 0))
        return ACLNN_ERR_PARAM_INVALID;
    const auto cacheType = native ? dtype : fp32;
    std::vector<int64_t> meta;
    meta.reserve(lengths->Size() * 4);
    int64_t tokens = 0, works = 0;
    for (size_t i = 0; i < lengths->Size(); ++i) {
        const int64_t n = (*lengths)[i];
        if (n < 0 || n > t - tokens || (native && n != t / sequences)) return ACLNN_ERR_PARAM_INVALID;
        const int64_t chunks = n / chunkSize + (n % chunkSize != 0);
        if (chunks > UINT32_MAX || chunks > (INT64_MAX - works) / heads)
            return ACLNN_ERR_PARAM_INVALID;
        meta.insert(meta.end(), {tokens, n, works, chunks});
        works += chunks * heads;
        tokens += n;
    }
    if (tokens != t) return ACLNN_ERR_PARAM_INVALID;
    for (const auto *tensor : {q, k, dq, dk})
        if (!Matches(tensor, {t, heads, key}, dtype)) return ACLNN_ERR_PARAM_INVALID;
    for (const auto *tensor : {v, d_o, dv})
        if (!Matches(tensor, {t, heads, value}, dtype)) return ACLNN_ERR_PARAM_INVALID;
    for (const auto *tensor : {g, dg})
        if (!Matches(tensor, {t, heads, key}, cacheType)) return ACLNN_ERR_PARAM_INVALID;
    for (const auto *tensor : {b, db})
        if (!Matches(tensor, {t, heads, key}, cacheType)) return ACLNN_ERR_PARAM_INVALID;
    for (const auto *tensor : {wg, dw})
        if (!Matches(tensor, {t, heads, value}, cacheType)) return ACLNN_ERR_PARAM_INVALID;
    for (const auto *tensor : {akk, aqk}) {
        const bool valid = native ? Matches(tensor, {sequences * heads, t / sequences, chunkSize}, cacheType) :
                                    Matches(tensor, {works, chunkSize, chunkSize}, cacheType);
        if (!valid) return ACLNN_ERR_PARAM_INVALID;
    }
    if (!Matches(dh0, {sequences, heads, key, value}, fp32)) return ACLNN_ERR_PARAM_INVALID;
    for (const auto *tensor : {h0, dht})
        if (tensor && !Matches(tensor, {sequences, heads, key, value}, fp32)) return ACLNN_ERR_PARAM_INVALID;
    for (const auto *tensor : {q_rstd, k_rstd})
        if (tensor && !Matches(tensor, {t, heads, 1}, fp32)) return ACLNN_ERR_PARAM_INVALID;
    if (bool(q_rstd) != bool(k_rstd) || bool(a_log) != bool(d_a_log) ||
        bool(dt_bias) != bool(d_dt_bias) || (gateMode < 2 && (a_log || dt_bias)) ||
        (gateMode == 2 && !a_log) || bool(w_wy) != bool(v_new) || bool(w_wy) != bool(h))
        return ACLNN_ERR_PARAM_INVALID;
    for (const auto *tensor : {a_log, d_a_log})
        if (tensor && !Matches(tensor, {heads}, fp32)) return ACLNN_ERR_PARAM_INVALID;
    for (const auto *tensor : {dt_bias, d_dt_bias})
        if (tensor && !Matches(tensor, {heads * key}, fp32)) return ACLNN_ERR_PARAM_INVALID;
    if (native && w_wy) {
        if (!Matches(w_wy, {sequences, heads, t / sequences, key}, cacheType) ||
            !Matches(v_new, {sequences, heads, t / sequences, value}, cacheType) ||
            !Matches(h, {works / heads, heads, key, value}, cacheType)) return ACLNN_ERR_PARAM_INVALID;
    } else if (w_wy && (!Matches(w_wy, {t, heads, key}, fp32) ||
                        !Matches(v_new, {t, heads, value}, fp32) ||
                        !Matches(h, {works, key, value}, fp32))) return ACLNN_ERR_PARAM_INVALID;
    auto owner = CREATE_EXECUTOR();
    CHECK_RET(owner.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto *indices = owner->AllocIntArray(meta.data(), meta.size());
    CHECK_RET(indices != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto *metadata = owner->ConvertToTensor(indices, op::DataType::DT_INT64);
    CHECK_RET(metadata != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto *nd = const_cast<aclTensor *>(metadata);
    nd->SetStorageFormat(op::Format::FORMAT_ND);
    nd->SetOriginalFormat(op::Format::FORMAT_ND);
    nd->SetViewFormat(op::Format::FORMAT_ND);
    // ACLNN omits null outputs from the launch argument list. Keep the
    // kernel's positional workspace/tiling arguments stable in every mode.
    op::Shape placeholder;
    placeholder.AppendDim(1);
    if (!d_a_log) d_a_log = owner->AllocTensor(placeholder, fp32, op::Format::FORMAT_ND);
    if (!d_dt_bias) d_dt_bias = owner->AllocTensor(placeholder, fp32, op::Format::FORMAT_ND);
    CHECK_RET(d_a_log && d_dt_bias, ACLNN_ERR_INNER_NULLPTR);
    const auto status = l0op::Launch(q, k, v, b, wg, g, d_o, akk, aqk, h0, dht, q_rstd, k_rstd,
        a_log, dt_bias, w_wy, v_new, h, metadata, static_cast<float>(scale), gateMode,
        static_cast<float>(lowerBound), chunkSize, dq, dk, dv, db, dw, dg, dh0, d_a_log, d_dt_bias, owner.get());
    if (status != ACLNN_SUCCESS) return status;
    *workspaceSize = owner->GetWorkspaceSize();
    owner.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnChunkGdn2Bwd(void *workspace, uint64_t workspaceSize,
                                        aclOpExecutor *executor, aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
