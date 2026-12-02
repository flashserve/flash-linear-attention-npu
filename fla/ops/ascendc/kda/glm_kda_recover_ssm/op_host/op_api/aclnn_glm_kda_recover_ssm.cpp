#include "aclnn_glm_kda_recover_ssm.h"
#include "dsl_launch.h"
#include "glm_kda_policy.h"
#include "glm_kda_resource_routes.h"
#include "opdev/direct_invoke_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"
#include "opdev/op_arg_def.h"
#include <cmath>
#include <limits>
#include <new>

namespace glm_kda {
using op::DataType;
OP_TYPE_REGISTER(GlmKdaRecoverSsm);
OP_TYPE_REGISTER(GlmKdaRecoverSsmPrepared);
enum Input {
    X,
    Wi,
    Wf,
    Wg,
    Cw,
    Alpha,
    Bias,
    Gamma,
    Wo,
    ConvState,
    State,
    U,
    Kg,
    Starts,
    Pages,
    Accepted,
    Rows,
    Pending,
    DecayCache,
    NormalizedKeyCache,
    InputCount
};
enum Temp {
    Merged,
    Fa,
    Ga,
    Raw,
    Gate,
    Filter,
    Gated,
    TempCount
};
using T = const aclTensor *;
int64_t Dim(T t, size_t i)
{
    return t->GetViewShape().GetDim(i);
}
int64_t Stride(T t, size_t i)
{
    return t->GetViewStrides()[i];
}
bool Rank(T t, size_t n)
{
    return t && t->GetViewShape().GetDimNum() == n;
}
bool Shape(T t, DataType dtype, std::initializer_list<int64_t> shape)
{
    if (!Rank(t, shape.size()) || t->GetDataType() != dtype)
        return false;
    size_t i = 0;
    for (auto n : shape)
        if (Dim(t, i++) != n)
            return false;
    return true;
}
bool Dense(T t, size_t first = 0)
{
    int64_t stride = 1;
    for (size_t i = t->GetViewShape().GetDimNum(); i-- > first;) {
        if (Dim(t, i) > 1 && Stride(t, i) != stride)
            return false;
        if (Dim(t, i) <= 0 || Dim(t, i) > INT64_MAX / stride)
            return false;
        stride *= Dim(t, i);
    }
    return true;
}
bool Pitched(T t)
{
    return Dense(t, 1) && Stride(t, 0) >= Dim(t, 1) * Dim(t, 2) * Dim(t, 3);
}
bool Addressable(T t)
{
    if (!t)
        return false;
    const auto format = t->GetStorageFormat();
    if (format != op::Format::FORMAT_ND && format != op::Format::FORMAT_NCHW && format != op::Format::FORMAT_NHWC)
        return false;
    int64_t span = 1;
    for (size_t i = 0; i < t->GetViewShape().GetDimNum(); ++i) {
        const auto n = Dim(t, i), s = Stride(t, i);
        if (n <= 0 || s < 0 || (n > 1 && s > (INT64_MAX - span) / (n - 1)))
            return false;
        span += (n - 1) * s;
    }
    return true;
}
T Tensor(const op::OpArgContext *ctx, op::OpArgDef group, size_t idx)
{
    return static_cast<T>(ctx->GetOpArg(group)->args[idx].value.data.pointer);
}
struct Plan {
    int64_t t, h, n, b, q, p;
    uint32_t blocks;
    bool prepared = false;
    uint64_t bytes[TempCount]{};
};
bool WeightShape(T tensor, DataType dtype, int64_t k, int64_t n, bool prepared)
{
    if (!prepared)
        return Shape(tensor, dtype, {n, k});
    if (!Rank(tensor, 4))
        return false;
    const int64_t dims[] = {Dim(tensor, 0), Dim(tensor, 1), Dim(tensor, 2), Dim(tensor, 3)};
    const int64_t strides[] = {Stride(tensor, 0), Stride(tensor, 1), Stride(tensor, 2), Stride(tensor, 3)};
    return policy::PreparedWeight(k, n, 4, dims, strides, tensor->GetDataType() == dtype,
        tensor->GetStorageFormat() == op::Format::FORMAT_ND,
        reinterpret_cast<uintptr_t>(tensor->GetData()));
}
bool Valid(const op::OpArgContext *ctx, Plan &z)
{
    T in[InputCount];
    for (size_t i = 0; i < std::size(in); ++i) {
        in[i] = Tensor(ctx, op::OP_INPUT_ARG, i);
        if (!Addressable(in[i]))
            return false;
    }
    if (!Addressable(Tensor(ctx, op::OP_OUTPUT_ARG, 0)))
        return false;
    const auto bf = DataType::DT_BF16, fp = DataType::DT_FLOAT, ix = DataType::DT_INT32;
    if (!Rank(in[X], 2) || !Rank(in[State], 4) || !Rank(in[U], 4) || !Rank(in[Pages], 1) || !Rank(in[ConvState], 3))
        return false;
    z.t = Dim(in[X], 0);
    z.h = Dim(in[X], 1);
    z.n = Dim(in[State], 1);
    z.b = Dim(in[Pages], 0);
    z.q = Dim(in[U], 2);
    int64_t m = Dim(in[State], 0), r = Dim(in[U], 0), l = Dim(in[ConvState], 2);
    if (z.t <= 0 || z.h <= 0 || z.n <= 0 || z.b <= 0 || z.q <= 0 || m <= 0 || r <= 0 || z.t > INT32_MAX / 3 ||
        z.h > INT32_MAX - 64 || z.n > (INT32_MAX - 256) / 16384 || z.b > INT32_MAX / (3 * z.n) ||
        z.q > (INT32_MAX - 2) / (z.n * 256))
        return false;
    z.p = z.n * 128;
    const auto maxColumns = std::max(385 * z.n + 256, z.h);
    if (((z.t + 15) / 16) * ((maxColumns + 63) / 64) > INT32_MAX - 32)
        return false;
    const auto attrs = ctx->GetOpArg(op::OP_ATTR_ARG);
    bool deferred = attrs->args[0].value.data.ivalue != 0, mapped = attrs->args[1].value.data.ivalue != 0;
    const auto lower = attrs->args[2].value.data.fvalue, eps = attrs->args[3].value.data.fvalue;
    if (!std::isfinite(lower) || lower >= 0 || !std::isfinite(eps) || eps <= 0 || l < z.q + 2 ||
        (deferred && (!mapped || z.q < 2 || z.q > 8 || z.t != z.b * z.q || in[State]->GetDataType() != fp)) ||
        (!mapped && r < z.b))
        return false;
    const auto cacheMode = attrs->args[4].value.data.ivalue;
    auto validCache = [&](Input input) { return Shape(in[input], bf, {r, z.n, z.q, 128}) && Dense(in[input]); };
    if ((cacheMode > 0 && !validCache(DecayCache)) || (cacheMode == 2 && !validCache(NormalizedKeyCache)))
        return false;
    if (!Shape(in[X], bf, {z.t, z.h}) || !Shape(Tensor(ctx, op::OP_OUTPUT_ARG, 0), bf, {z.t, z.h}) ||
        !WeightShape(in[Wi], bf, z.h, 385 * z.n + 256, z.prepared) || !Shape(in[Wf], bf, {z.p, 128}) ||
        !Shape(in[Wg], bf, {z.p, 128}) || !Shape(in[Cw], fp, {3 * z.p, 1, 4}) || !Shape(in[Alpha], fp, {z.n}) ||
        !Shape(in[Bias], fp, {z.p}) || !(Shape(in[Gamma], bf, {128}) || Shape(in[Gamma], fp, {128})) ||
        !WeightShape(in[Wo], bf, z.p, z.h, z.prepared) || !Shape(in[ConvState], bf, {m, 3 * z.p, l}) ||
        !(Shape(in[State], fp, {m, z.n, 128, 128}) || Shape(in[State], bf, {m, z.n, 128, 128})) ||
        !Shape(in[U], fp, {r, z.n, z.q, 128}) || !Shape(in[Kg], bf, {r, z.n, z.q, 256}) ||
        !Shape(in[Starts], ix, {z.b + 1}) || !Shape(in[Pages], ix, {z.b}) ||
        (!deferred && !Shape(in[Accepted], ix, {z.b})) || (mapped && !Shape(in[Rows], ix, {z.b})) ||
        (deferred && !Shape(in[Pending], ix, {r})))
        return false;
    for (size_t i = 0; i <= Wo; ++i)
        if (!Dense(in[i]))
            return false;
    if (!Dense(Tensor(ctx, op::OP_OUTPUT_ARG, 0)) || !Dense(in[Starts]) || !Dense(in[Accepted]) || !Dense(in[Rows]) ||
        !Dense(in[Pending]) || !Pitched(in[State]) || !Pitched(in[U]) || !Pitched(in[Kg]) ||
        Stride(in[Pages], 0) <= 0 || Stride(in[Pages], 0) > INT32_MAX / z.b)
        return false;
    const auto cs = Stride(in[ConvState], 1), ts = Stride(in[ConvState], 2);
    if (!((ts == 1 && cs >= l) || (cs == 1 && ts >= 3 * z.p)))
        return false;
    if (Stride(in[ConvState], 0) < (3 * z.p - 1) * cs + (l - 1) * ts + 1)
        return false;
    const int64_t widths[] = {385 * z.n + 256, 128, 128, z.p, z.p, 3 * z.p, z.p};
    for (size_t i = 0; i < TempCount; ++i)
        z.bytes[i] = 2ULL * z.t * widths[i];
    return true;
}
int64_t MainCaseBatch(const op::OpArgContext *ctx, const Plan &z)
{
    const auto attrs = ctx->GetOpArg(op::OP_ATTR_ARG);
    const policy::MainCase c{z.t, z.h, z.n, z.b, z.q, z.blocks,
        Tensor(ctx, op::OP_INPUT_ARG, State)->GetDataType() == DataType::DT_FLOAT,
        Tensor(ctx, op::OP_INPUT_ARG, Gamma)->GetDataType() == DataType::DT_FLOAT,
        attrs->args[0].value.data.ivalue, attrs->args[1].value.data.ivalue,
        attrs->args[4].value.data.ivalue, attrs->args[5].value.data.ivalue};
    return policy::SelectedBatch(c, z.prepared);
}
aclnnStatus PrepareLayout(const op::OpArgContext *ctx, op::DirectInvokeWorkspaceRequest *req, void **state, bool prepared) noexcept
{
    if (op::GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_3510)
        return ACLNN_ERR_PARAM_INVALID;
    auto *p = new (std::nothrow) Plan{};
    if (!p)
        return ACLNN_ERR_INNER_NULLPTR;
    *state = p;
    p->prepared = prepared;
    if (!Valid(ctx, *p))
        return ACLNN_ERR_PARAM_INVALID;
    // All participants in a device-wide barrier must be simultaneously resident.
    const auto &platform = op::GetCurrentPlatformInfo();
    p->blocks = std::min(platform.GetCubeCoreNum(), platform.GetVectorCoreNum() / 2);
    if (!p->blocks || (prepared && MainCaseBatch(ctx, *p) == 0))
        return ACLNN_ERR_PARAM_INVALID;
    *req = {p->bytes, TempCount, 0};
    return ACLNN_SUCCESS;
}
aclnnStatus Prepare(const op::OpArgContext *ctx, op::DirectInvokeWorkspaceRequest *req, void **state) noexcept
{
    return PrepareLayout(ctx, req, state, false);
}
aclnnStatus PreparePrepared(const op::OpArgContext *ctx, op::DirectInvokeWorkspaceRequest *req, void **state) noexcept
{
    return PrepareLayout(ctx, req, state, true);
}
aclnnStatus Launch(void *prepared, const op::OpArgContext *ctx, aclrtStream stream) noexcept
{
    const auto &z = *static_cast<Plan *>(prepared);
    auto in = [&](Input i) { return Tensor(ctx, op::OP_INPUT_ARG, i); };
    auto addr = [&](Input i) { return in(i)->GetData(); };
    auto flat = [&](Input i) {
        auto t = in(i);
        int64_t extent = 1;
        for (size_t j = 0; j < t->GetViewShape().GetDimNum(); ++j)
            extent += (Dim(t, j) - 1) * Stride(t, j);
        return Arg::tensor(t->GetData(), extent);
    };
    auto ws = ctx->GetOpArg(op::OP_WORKSPACE_ARG);
    if (!ws || ws->count != 1 || ws->args[0].type != op::OpArgType::OPARG_ACLTENSOR_LIST)
        return ACLNN_ERR_INNER_NULLPTR;
    const auto *buffers = static_cast<const aclTensorList *>(ws->args[0].value.data.pointer);
    if (!buffers || buffers->Size() != TempCount)
        return ACLNN_ERR_INNER_NULLPTR;
    auto temp = [&](Temp i, int64_t w) { return Arg::tensor((*buffers)[i]->GetData(), z.t, w); };
    auto weight = [&](Input w, int64_t k, int64_t n) {
        return z.prepared && (w == Wi || w == Wo) ? Arg::preparedNz(addr(w), k, n) :
                                                  Arg::tensor(addr(w), k, n, true);
    };
    const int64_t mergedWidth = 385 * z.n + 256;
    auto lowRank = [&](Temp i, int64_t col) {
        if (z.n % 16 != 0)
            return temp(i, 128);
        auto *merged = static_cast<uint16_t *>((*buffers)[Merged]->GetData());
        auto view = Arg::tensor(merged + col, z.t, 128);
        view.v[7] = mergedWidth;
        return view;
    };
    auto s = Arg::scalar;
    bool fpState = in(State)->GetDataType() == DataType::DT_FLOAT;
    bool fpGamma = in(Gamma)->GetDataType() == DataType::DT_FLOAT;
    auto attrs = ctx->GetOpArg(op::OP_ATTR_ARG);
    const bool singlePass = attrs->args[0].value.data.ivalue == 0 && z.n % 16 == 0;
    const Kernel *const legacy[2][2] = {{&VerifyBfloatBfloat, &VerifyBfloatFloat},
                                        {&VerifyFloatBfloat, &VerifyFloatFloat}};
    const Kernel *const alignedVerify[2][2] = {{&VerifyBfloatBfloatSinglePass, &VerifyBfloatFloatSinglePass},
                                               {&VerifyFloatBfloatSinglePass, &VerifyFloatFloatSinglePass}};
    const Kernel *const shortVerify[2][2] = {{&VerifyBfloatBfloatShortWeights, &VerifyBfloatFloatShortWeights},
                                             {&VerifyFloatBfloatShortWeights, &VerifyFloatFloatShortWeights}};
    const bool shortWeights = singlePass && z.t <= 8 && z.n % 64 == 0 && z.h > (1LL << 26) / mergedWidth;
    const Kernel *const earlyVerify[2][2] = {{&VerifyBfloatBfloatEarlyHeads, &VerifyBfloatFloatEarlyHeads},
                                             {&VerifyFloatBfloatEarlyHeads, &VerifyFloatFloatEarlyHeads}};
    constexpr int64_t earlyHeads = 8;
    const int64_t auxPanels = (z.n + 319) / 64;
    const int64_t blocks = z.blocks;
    const int64_t readyRound = (auxPanels + 6 * earlyHeads + blocks - 1) / blocks;
    // Every Cube must issue the early signal, and each active head must own its Vector core.
    const bool early = shortWeights && z.b == 1 && z.n / 2 <= 2 * blocks && z.n / 2 > earlyHeads &&
                       (z.h + 63) / 64 <= 3 * blocks && readyRound * blocks < auxPanels + 3 * z.n - 1;
    auto selectedKernel = (early ? earlyVerify : shortWeights ? shortVerify : singlePass ? alignedVerify : legacy)[fpState][fpGamma];
    // Reuse weight columns across token-row tiles on the 32-Cube main-case path.
    if (z.blocks == 32 && z.h == 4096 && z.n == 64 && z.q == 6 && z.b >= 3 && z.b <= 50 &&
        z.t == 6 * z.b && fpState && fpGamma && singlePass && !shortWeights && !early &&
        attrs->args[1].value.data.ivalue == 0 && attrs->args[4].value.data.ivalue == 2 &&
        attrs->args[5].value.data.ivalue == 0)
        selectedKernel = &VerifyFloatFloatSinglePassBatchWeights;
    const auto batch = MainCaseBatch(ctx, z);
    if (batch != 0)
        selectedKernel = MainCaseKernel(batch, z.prepared);
    if (z.prepared && (batch == 0 || !selectedKernel))
        return ACLNN_ERR_PARAM_INVALID;
    const auto &kernel = *selectedKernel;
    return Dispatch(kernel, {Arg::tensor(addr(X), z.t, z.h), weight(Wi, z.h, mergedWidth),
                             weight(Wf, 128, z.p), weight(Wg, 128, z.p), weight(Wo, z.p, z.h),
                             Arg::tensor(addr(Cw), 3 * z.p, 4), flat(Alpha), flat(Bias), flat(Gamma),
                             flat(ConvState), flat(State), flat(U), flat(Kg), flat(DecayCache), flat(NormalizedKeyCache), flat(Starts), flat(Pages),
                             flat(Accepted), flat(Rows), flat(Pending),
                             Arg::tensor(Tensor(ctx, op::OP_OUTPUT_ARG, 0)->GetData(), z.t, z.h),
                             temp(Merged, mergedWidth), lowRank(Fa, 385 * z.n), lowRank(Ga, 385 * z.n + 128), temp(Raw, z.p),
                             temp(Gate, z.p), temp(Filter, 3 * z.p), temp(Gated, z.p),
                             s(Stride(in(ConvState), 0)), s(Stride(in(ConvState), 1)), s(Stride(in(ConvState), 2)),
                             s(Stride(in(State), 0)), s(Stride(in(U), 0)), s(Stride(in(Kg), 0)),
                             s(Stride(in(Pages), 0)), s(z.n), s(z.q), s(z.b),
                             s(attrs->args[0].value.data.ivalue), s(attrs->args[1].value.data.ivalue),
                             s(attrs->args[4].value.data.ivalue), s(attrs->args[5].value.data.ivalue),
                             Arg::real(attrs->args[2].value.data.fvalue), Arg::real(attrs->args[3].value.data.fvalue)},
                    z.blocks, stream);
}
} // namespace glm_kda

aclnnStatus aclnnGlmKdaRecoverSsmV2GetWorkspaceSize(const aclTensor *x, const aclTensor *wi, const aclTensor *wf,
                                                  const aclTensor *wg, const aclTensor *cw, const aclTensor *a,
                                                  const aclTensor *bias, const aclTensor *gamma, const aclTensor *wo,
                                                  aclTensor *conv, aclTensor *st, aclTensor *u, aclTensor *kg,
                                                  const aclTensor *starts, const aclTensor *pages,
                                                  const aclTensor *accepted, const aclTensor *rows,
                                                  const aclTensor *pending, double lower, double eps,
                                                  aclTensor *decay, aclTensor *normalizedKey, bool storeRawGate, aclTensor *y,
                                                  uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (!workspaceSize || !executor || !x || !wi || !wf || !wg || !cw || !a || !bias || !gamma || !wo || !conv || !st ||
        !u || !kg || !starts || !pages || !y || (!pending && !accepted))
        return ACLNN_ERR_PARAM_NULLPTR;
    if (normalizedKey && !decay)
        return ACLNN_ERR_PARAM_INVALID;
    L2_DFX_PHASE_1(aclnnGlmKdaRecoverSsmV2,
                   DFX_IN(x, wi, wf, wg, cw, a, bias, gamma, wo, conv, st, u, kg, starts, pages, accepted, rows,
                          pending, lower, eps, decay, normalizedKey, storeRawGate),
                   DFX_OUT(y, conv, st, u, kg, decay, normalizedKey));
    auto exec = CREATE_EXECUTOR();
    if (!exec.get())
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    auto makeArgs = [&](const auto &outputs) {
        return op::GetOpArgContext(OP_INPUT(x, wi, wf, wg, cw, a, bias, gamma, wo, conv, st, u, kg, starts, pages,
                                     accepted ? accepted : starts, rows ? rows : starts, pending ? pending : starts,
                                     decay ? decay : kg, normalizedKey ? normalizedKey : kg),
                            outputs,
                            OP_ATTR(int32_t(pending != nullptr), int32_t(rows != nullptr), static_cast<float>(lower),
                                    static_cast<float>(eps), int32_t(normalizedKey ? 2 : (decay ? 1 : 0)),
                                    int32_t(storeRawGate || !decay)));
    };
    auto args = normalizedKey ? makeArgs(OP_OUTPUT(y, conv, st, u, kg, decay, normalizedKey)) :
                decay ? makeArgs(OP_OUTPUT(y, conv, st, u, kg, decay)) : makeArgs(OP_OUTPUT(y, conv, st, u, kg));
    auto rc = op::AddDirectInvokeTask(
        "GlmKdaRecoverSsm", glm_kda::GlmKdaRecoverSsmOpTypeId(), glm_kda::Prepare, glm_kda::Launch,
        [](void *p) noexcept { delete static_cast<glm_kda::Plan *>(p); }, exec.get(), args);
    if (rc != ACLNN_SUCCESS)
        return rc;
    *workspaceSize = exec->GetWorkspaceSize();
    exec.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
aclnnStatus aclnnGlmKdaRecoverSsmGetWorkspaceSize(const aclTensor *x, const aclTensor *wi, const aclTensor *wf,
                                                  const aclTensor *wg, const aclTensor *cw, const aclTensor *a,
                                                  const aclTensor *bias, const aclTensor *gamma, const aclTensor *wo,
                                                  aclTensor *conv, aclTensor *st, aclTensor *u, aclTensor *kg,
                                                  const aclTensor *starts, const aclTensor *pages,
                                                  const aclTensor *accepted, const aclTensor *rows,
                                                  const aclTensor *pending, double lower, double eps, aclTensor *y,
                                                  uint64_t *workspaceSize, aclOpExecutor **executor)
{
    return aclnnGlmKdaRecoverSsmV2GetWorkspaceSize(x, wi, wf, wg, cw, a, bias, gamma, wo, conv, st, u, kg,
                                                  starts, pages, accepted, rows, pending, lower, eps, nullptr, nullptr,
                                                  true, y, workspaceSize, executor);
}
aclnnStatus aclnnGlmKdaRecoverSsmV2(void *ws, uint64_t size, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGlmKdaRecoverSsmV2);
    return CommonOpExecutorRun(ws, size, executor, stream);
}
aclnnStatus aclnnGlmKdaRecoverSsm(void *ws, uint64_t size, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGlmKdaRecoverSsm);
    return CommonOpExecutorRun(ws, size, executor, stream);
}

aclnnStatus aclnnGlmKdaRecoverSsmPreparedV2GetWorkspaceSize(const aclTensor *x, const aclTensor *wi, const aclTensor *wf,
                                                  const aclTensor *wg, const aclTensor *cw, const aclTensor *a,
                                                  const aclTensor *bias, const aclTensor *gamma, const aclTensor *wo,
                                                  aclTensor *conv, aclTensor *st, aclTensor *u, aclTensor *kg,
                                                  const aclTensor *starts, const aclTensor *pages,
                                                  const aclTensor *accepted, const aclTensor *rows,
                                                  const aclTensor *pending, double lower, double eps,
                                                  aclTensor *decay, aclTensor *normalizedKey, bool storeRawGate, aclTensor *y,
                                                  uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (!workspaceSize || !executor || !x || !wi || !wf || !wg || !cw || !a || !bias || !gamma || !wo || !conv || !st ||
        !u || !kg || !starts || !pages || !y || (!pending && !accepted))
        return ACLNN_ERR_PARAM_NULLPTR;
    if (pending || rows || !accepted || !decay || !normalizedKey || storeRawGate)
        return ACLNN_ERR_PARAM_INVALID;
    if (normalizedKey && !decay)
        return ACLNN_ERR_PARAM_INVALID;
    L2_DFX_PHASE_1(aclnnGlmKdaRecoverSsmPreparedV2,
                   DFX_IN(x, wi, wf, wg, cw, a, bias, gamma, wo, conv, st, u, kg, starts, pages, accepted, rows,
                          pending, lower, eps, decay, normalizedKey, storeRawGate),
                   DFX_OUT(y, conv, st, u, kg, decay, normalizedKey));
    auto exec = CREATE_EXECUTOR();
    if (!exec.get())
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    auto makeArgs = [&](const auto &outputs) {
        return op::GetOpArgContext(OP_INPUT(x, wi, wf, wg, cw, a, bias, gamma, wo, conv, st, u, kg, starts, pages,
                                     accepted ? accepted : starts, rows ? rows : starts, pending ? pending : starts,
                                     decay ? decay : kg, normalizedKey ? normalizedKey : kg),
                            outputs,
                            OP_ATTR(int32_t(pending != nullptr), int32_t(rows != nullptr), static_cast<float>(lower),
                                    static_cast<float>(eps), int32_t(normalizedKey ? 2 : (decay ? 1 : 0)),
                                    int32_t(storeRawGate || !decay)));
    };
    auto args = normalizedKey ? makeArgs(OP_OUTPUT(y, conv, st, u, kg, decay, normalizedKey)) :
                decay ? makeArgs(OP_OUTPUT(y, conv, st, u, kg, decay)) : makeArgs(OP_OUTPUT(y, conv, st, u, kg));
    auto rc = op::AddDirectInvokeTask(
        "GlmKdaRecoverSsmPrepared", glm_kda::GlmKdaRecoverSsmPreparedOpTypeId(), glm_kda::PreparePrepared, glm_kda::Launch,
        [](void *p) noexcept { delete static_cast<glm_kda::Plan *>(p); }, exec.get(), args);
    if (rc != ACLNN_SUCCESS)
        return rc;
    *workspaceSize = exec->GetWorkspaceSize();
    exec.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
aclnnStatus aclnnGlmKdaRecoverSsmPreparedV2(void *ws, uint64_t size, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGlmKdaRecoverSsmPreparedV2);
    return CommonOpExecutorRun(ws, size, executor, stream);
}

namespace { __attribute__((used)) const glm_kda::Kernel* const retained_legacy_batch_weights = &glm_kda::VerifyFloatFloatSinglePassBatchWeights; }
