#include "aclnn_glm_kda_pd_verify.h"
#include "dsl_launch.h"
#include "opdev/direct_invoke_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_arg_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"
#include "tiling/platform/platform_ascendc.h"
#include <cmath>
#include <limits>
#include <new>

namespace glm_pd {
using T = const aclTensor *;
using op::DataType;
OP_TYPE_REGISTER(GlmKdaPdVerify);
enum Input { Qkv, G, Beta, Gate, Taps, History, ALog, Bias, Gamma, State, Starts, Pages, Accepted,
             Correction, KeyGate, Decay, Key, InputCount };
struct RecordStrides {
    int64_t row{}, head{}, step{};
};
struct Plan {
    int64_t capacity{}, batch{}, slots{}, hp{}, hr{}, sp{}, sh{}, sv{128};
    std::array<RecordStrides, 4> records{};
    std::array<int64_t, InputCount> spans{};
    uint32_t blocks{};
    uint64_t bytes{};
    bool fp32{};
};
int64_t Dim(T t, size_t i) { return t->GetViewShape().GetDim(i); }
bool Rank(T t, size_t n) { return t && t->GetViewShape().GetDimNum() == n; }
bool Dense(T t)
{
    int64_t product = 1;
    for (size_t i = t->GetViewShape().GetDimNum(); i-- > 0;) {
        const int64_t n = Dim(t, i);
        if (n < 0 || (n > 1 && t->GetViewStrides()[i] != product)) return false;
        if (n != 0 && product > INT64_MAX / n) return false;
        product *= n;
    }
    return product <= INT64_MAX / 4;
}
bool Shape(T t, DataType type, std::initializer_list<int64_t> dims)
{
    if (!Rank(t, dims.size()) || t->GetDataType() != type || !Dense(t)) return false;
    size_t i = 0;
    for (auto n : dims) if (Dim(t, i++) != n) return false;
    return true;
}
// The DirectInvoke path preserves the descriptor. No l0op::Contiguous or
// graph-engine layout conversion is allowed for these state/record views.
bool Strided(T t, DataType type, std::initializer_list<int64_t> dims,
             size_t rowAxis, int64_t &span)
{
    std::array<std::pair<int64_t, int64_t>, 4> axes{};
    uint64_t storage = 1, last{}, extent = 1;
    size_t axis = 0, count = 0;
    const uint64_t bytes = type == DataType::DT_FLOAT ? 4 : 2;
    const uint64_t limit = INT64_MAX / bytes;
    if (!Rank(t, dims.size()) || t->GetDataType() != type || dims.size() > axes.size()) return false;
    const auto &strides = t->GetViewStrides();
    const auto &storageShape = t->GetStorageShape();
    const auto offset = t->GetViewOffset();
    if (strides.size() != dims.size() || strides[dims.size() - 1] != 1 || offset < 0) return false;
    for (size_t i = 0; i < storageShape.GetDimNum(); ++i) {
        const auto n = storageShape.GetDim(i);
        if (n < 1 || static_cast<uint64_t>(n) > limit / storage) return false;
        storage *= static_cast<uint64_t>(n);
    }
    if (static_cast<uint64_t>(offset) >= storage) return false;
    last = static_cast<uint64_t>(offset);
    for (auto n : dims) {
        const auto stride = strides[axis];
        if (n < 1 || Dim(t, axis) != n || stride <= 0) return false;
        if (n > 1 && static_cast<uint64_t>(stride) > (storage - 1 - last) / static_cast<uint64_t>(n - 1)) return false;
        last += static_cast<uint64_t>(n - 1) * static_cast<uint64_t>(stride);
        if (n > 1) axes[count++] = {stride, n};
        ++axis;
    }
    std::sort(axes.begin(), axes.begin() + count);
    for (size_t i = 0; i < count; ++i) {
        if (static_cast<uint64_t>(axes[i].first) < extent) return false;
        extent += static_cast<uint64_t>(axes[i].second - 1) * static_cast<uint64_t>(axes[i].first);
    }
    if (strides[rowAxis] < 128 || static_cast<uint64_t>(strides[rowAxis] - 128) > UINT32_MAX / bytes) return false;
    const auto base = reinterpret_cast<uintptr_t>(t->GetStorageAddr());
    if (!base || last + 1 > (UINTPTR_MAX - base) / bytes) return false;
    span = static_cast<int64_t>(last - static_cast<uint64_t>(offset) + 1);
    return true;
}
T Tensor(const op::OpArgContext *ctx, op::OpArgDef group, size_t i)
{
    return static_cast<T>(ctx->GetOpArg(group)->args[i].value.data.pointer);
}
bool Span(int64_t pages, int64_t pageStride, int64_t innerCount, int64_t innerStride,
          int64_t width, int64_t &span)
{
    if (pages < 1 || innerStride < width || innerStride % 16 || pageStride % 16) return false;
    const auto maximum = INT64_MAX / 4;
    if (innerStride > (maximum - width) / innerCount) return false;
    const auto page = innerCount * innerStride + width;
    if (pageStride < page || (pages > 1 && pageStride > (maximum - page) / (pages - 1))) return false;
    span = (pages - 1) * pageStride + page;
    return true;
}
bool Valid(const op::OpArgContext *ctx, Plan &p)
{
    T in[InputCount];
    for (size_t i = 0; i < InputCount; ++i) {
        in[i] = Tensor(ctx, op::OP_INPUT_ARG, i);
        if (!in[i]) return false;
        const auto format = in[i]->GetStorageFormat();
        if (format != op::Format::FORMAT_ND && format != op::Format::FORMAT_NCHW && format != op::Format::FORMAT_NHWC) return false;
    }
    if (!Rank(in[Qkv], 2) || !Rank(in[Pages], 1) || !Rank(in[Correction], 4)) return false;
    p.capacity = Dim(in[Qkv], 0);
    p.batch = Dim(in[Pages], 0);
    const auto r = Dim(in[Correction], 0);
    if (p.capacity < 0 || p.capacity > INT32_MAX / 192 || p.batch < 1 || p.batch > 16 || r < p.batch) return false;
    const auto attrs = ctx->GetOpArg(op::OP_ATTR_ARG);
    p.slots = attrs->args[0].value.data.ivalue;
    p.hp = attrs->args[1].value.data.ivalue;
    p.hr = attrs->args[2].value.data.ivalue;
    p.sp = attrs->args[3].value.data.ivalue;
    p.sh = attrs->args[4].value.data.ivalue;
    const auto lower = attrs->args[5].value.data.fvalue, eps = attrs->args[6].value.data.fvalue;
    if (!std::isfinite(lower) || lower < -5 || lower >= 0 || !std::isfinite(eps) || eps <= 0) return false;
    const auto bf = DataType::DT_BF16, fp = DataType::DT_FLOAT, ix = DataType::DT_INT32;
    p.fp32 = in[State]->GetDataType() == fp;
    // Accept the original flat ACLNN views as well as genuine logical views.
    if (Rank(in[History], 1)) {
        if (!Span(p.slots, p.hp, 7, p.hr, 36864, p.spans[History]) ||
            !Shape(in[History], bf, {p.spans[History]})) return false;
    } else {
        if (!Strided(in[History], bf, {p.slots,8,36864}, 1, p.spans[History]) ||
            in[History]->GetViewStrides()[0] != p.hp || in[History]->GetViewStrides()[1] != p.hr) return false;
    }
    if (Rank(in[State], 1)) {
        if (!Span(p.slots, p.sp, 95, p.sh, 16384, p.spans[State]) ||
            !Shape(in[State], p.fp32 ? fp : bf, {p.spans[State]})) return false;
    } else {
        if (!Strided(in[State], p.fp32 ? fp : bf, {p.slots,96,128,128}, 2, p.spans[State]) ||
            in[State]->GetViewStrides()[0] != p.sp || in[State]->GetViewStrides()[1] != p.sh) return false;
        p.sv = in[State]->GetViewStrides()[2];
    }
    for (size_t i = 0; i < p.records.size(); ++i) {
        const auto index = static_cast<Input>(Correction + i);
        T t = in[index];
        if (!Strided(t, i == 0 ? fp : bf, {r,96,6,i == 1 ? 256 : 128}, 2, p.spans[index])) return false;
        p.records[i] = {t->GetViewStrides()[0],t->GetViewStrides()[1],t->GetViewStrides()[2]};
    }
    return Shape(in[Qkv], bf, {p.capacity,36864}) && Shape(in[G], bf, {p.capacity,96,128}) &&
        Shape(in[Beta], bf, {p.capacity,96}) && Shape(in[Gate], bf, {p.capacity,96,128}) &&
        Shape(in[Taps], bf, {4,36864}) &&
        Shape(in[ALog], fp, {96}) && Shape(in[Bias], fp, {12288}) && Shape(in[Gamma], fp, {128}) &&
        Shape(in[Starts], ix, {p.batch+1}) &&
        Shape(in[Pages], ix, {p.batch}) && Shape(in[Accepted], ix, {p.batch}) &&
        Shape(Tensor(ctx,op::OP_OUTPUT_ARG,0),bf,{p.capacity,96,128});
}
aclnnStatus Prepare(const op::OpArgContext *ctx, op::DirectInvokeWorkspaceRequest *request, void **state) noexcept
{
    auto *p = new (std::nothrow) Plan{};
    if (!p) return ACLNN_ERR_INNER_NULLPTR;
    *state = p;
    if (!Valid(ctx,*p)) return ACLNN_ERR_PARAM_INVALID;
    const auto &platform = op::GetCurrentPlatformInfo();
    if (platform.GetCurNpuArch() != NpuArch::DAV_3510 || !platform.GetPlatformInfos()) return ACLNN_ERR_PARAM_INVALID;
    const auto caps = platform_ascendc::PlatformAscendC(platform.GetPlatformInfos());
    uint64_t ub{},l1{},l0a{},l0b{},l0c{};
    caps.GetCoreMemSize(platform_ascendc::CoreMemType::UB,ub);
    caps.GetCoreMemSize(platform_ascendc::CoreMemType::L1,l1);
    caps.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A,l0a);
    caps.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B,l0b);
    caps.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C,l0c);
    if (ub < (p->fp32 ? 124u : 140u)*1024 || l1 < (p->fp32 ? 416u : 224u)*1024 ||
        l0a < 8192 || l0b < (p->fp32 ? 65536u : 32768u) || l0c < (p->fp32 ? 32768u : 65536u)) return ACLNN_ERR_PARAM_INVALID;
    if (p->capacity) {
        const uint32_t available = std::min({32u,platform.GetCubeCoreNum(),platform.GetVectorCoreNum()/2});
        if (!available) return ACLNN_ERR_PARAM_INVALID;
        const auto work = p->batch*48;
        const auto rounds = (work+available-1)/available;
        p->blocks = (work+rounds-1)/rounds;
        p->bytes = uint64_t(p->blocks)*2*17408;
    }
    *request = {&p->bytes,p->bytes ? 1u : 0u,0};
    return ACLNN_SUCCESS;
}
aclnnStatus Launch(void *prepared, const op::OpArgContext *ctx, aclrtStream stream) noexcept
{
    const auto &p = *static_cast<Plan *>(prepared);
    T output = Tensor(ctx,op::OP_OUTPUT_ARG,0);
    if (!p.capacity) return ACLNN_SUCCESS;
    const auto ws = ctx->GetOpArg(op::OP_WORKSPACE_ARG);
    if (!ws || ws->count != 1 || ws->args[0].type != op::OpArgType::OPARG_ACLTENSOR_LIST) return ACLNN_ERR_INNER_NULLPTR;
    const auto *buffers = static_cast<const aclTensorList *>(ws->args[0].value.data.pointer);
    if (!buffers || buffers->Size()!=1) return ACLNN_ERR_INNER_NULLPTR;
    const auto input = [&](Input i) {
        T t = Tensor(ctx,op::OP_INPUT_ARG,i);
        int64_t length=1;
        for (size_t axis=0;axis<t->GetViewShape().GetDimNum();++axis) length*=Dim(t,axis);
        return Arg::vector(t->GetData(),p.spans[i] ? p.spans[i] : length);
    };
    const auto attrs = ctx->GetOpArg(op::OP_ATTR_ARG);
    return Dispatch(p.fp32 ? VerifyFloat : VerifyBfloat,
        {input(Qkv),input(G),input(Beta),input(Gate),input(Taps),input(History),input(ALog),input(Bias),input(Gamma),
         input(State),input(Starts),input(Pages),input(Accepted),input(Correction),input(KeyGate),input(Decay),input(Key),
         Arg::vector(output->GetData(),p.capacity*12288),Arg::vector((*buffers)[0]->GetData(),p.bytes),
         Arg::scalar(p.batch),Arg::scalar(p.capacity),Arg::scalar(p.hp),Arg::scalar(p.hr),Arg::scalar(p.sp),
         Arg::scalar(p.sh),Arg::scalar(p.sv),Arg::scalar(1),
         Arg::scalar(p.records[0].row),Arg::scalar(p.records[0].head),Arg::scalar(p.records[0].step),
         Arg::scalar(p.records[1].row),Arg::scalar(p.records[1].head),Arg::scalar(p.records[1].step),
         Arg::scalar(p.records[2].row),Arg::scalar(p.records[2].head),Arg::scalar(p.records[2].step),
         Arg::scalar(p.records[3].row),Arg::scalar(p.records[3].head),Arg::scalar(p.records[3].step),
         Arg::real(attrs->args[5].value.data.fvalue),Arg::real(attrs->args[6].value.data.fvalue)},
        p.blocks,stream);
}
} // namespace glm_pd

aclnnStatus aclnnGlmKdaPdVerifyGetWorkspaceSize(
    const aclTensor *qkv, const aclTensor *g, const aclTensor *beta, const aclTensor *gate,
    const aclTensor *taps, aclTensor *history, const aclTensor *a, const aclTensor *bias,
    const aclTensor *gamma, const aclTensor *state, const aclTensor *starts, const aclTensor *pages,
    const aclTensor *accepted, aclTensor *correction, aclTensor *kg, aclTensor *decay, aclTensor *key,
    int64_t slots, int64_t hp, int64_t hr, int64_t sp, int64_t sh, double lower, double eps,
    aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (!workspaceSize || !executor || !qkv || !g || !beta || !gate || !taps || !history || !a || !bias ||
        !gamma || !state || !starts || !pages || !accepted || !correction || !kg || !decay || !key || !out) return ACLNN_ERR_PARAM_NULLPTR;
    if (!std::isfinite(lower) || lower < -5 || lower >= 0 || !std::isfinite(eps) || eps <= 0 ||
        !std::isfinite(static_cast<float>(eps)) || static_cast<float>(eps) <= 0) return ACLNN_ERR_PARAM_INVALID;
    L2_DFX_PHASE_1(aclnnGlmKdaPdVerify,DFX_IN(qkv,g,beta,gate,taps,history,a,bias,gamma,state,starts,pages,accepted,
        correction,kg,decay,key,slots,hp,hr,sp,sh,lower,eps),DFX_OUT(out,history,correction,kg,decay,key));
    auto exec=CREATE_EXECUTOR();
    if (!exec.get()) return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    auto args=op::GetOpArgContext(OP_INPUT(qkv,g,beta,gate,taps,history,a,bias,gamma,state,starts,pages,accepted,correction,kg,decay,key),
        OP_OUTPUT(out,history,correction,kg,decay,key),OP_ATTR(slots,hp,hr,sp,sh,static_cast<float>(lower),static_cast<float>(eps)));
    const auto status=op::AddDirectInvokeTask("GlmKdaPdVerify",glm_pd::GlmKdaPdVerifyOpTypeId(),glm_pd::Prepare,glm_pd::Launch,
        [](void *p) noexcept { delete static_cast<glm_pd::Plan *>(p); },exec.get(),args);
    if (status!=ACLNN_SUCCESS) return status;
    *workspaceSize=exec->GetWorkspaceSize();
    exec.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
aclnnStatus aclnnGlmKdaPdVerify(void *workspace,uint64_t size,aclOpExecutor *executor,aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGlmKdaPdVerify);
    return CommonOpExecutorRun(workspace,size,executor,stream);
}
