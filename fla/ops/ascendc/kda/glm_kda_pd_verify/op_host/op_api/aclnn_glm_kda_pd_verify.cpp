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
struct Plan {
    int64_t capacity{}, batch{}, slots{}, hp{}, hr{}, sp{}, sh{};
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
    if (p.capacity < 0 || p.capacity > INT32_MAX / 128 || p.batch < 0 || p.batch > INT32_MAX / 32 || r < p.batch) return false;
    const auto attrs = ctx->GetOpArg(op::OP_ATTR_ARG);
    p.slots = attrs->args[0].value.data.ivalue;
    p.hp = attrs->args[1].value.data.ivalue;
    p.hr = attrs->args[2].value.data.ivalue;
    p.sp = attrs->args[3].value.data.ivalue;
    p.sh = attrs->args[4].value.data.ivalue;
    const auto lower = attrs->args[5].value.data.fvalue, eps = attrs->args[6].value.data.fvalue;
    if (!std::isfinite(lower) || lower < -5 || lower >= 0 || !std::isfinite(eps) || eps <= 0) return false;
    int64_t historySpan{}, stateSpan{};
    if (!Span(p.slots, p.hp, 7, p.hr, 24576, historySpan) || !Span(p.slots, p.sp, 63, p.sh, 16384, stateSpan)) return false;
    const auto bf = DataType::DT_BF16, fp = DataType::DT_FLOAT, ix = DataType::DT_INT32;
    p.fp32 = in[State]->GetDataType() == fp;
    return Shape(in[Qkv], bf, {p.capacity,24576}) && Shape(in[G], bf, {p.capacity,64,128}) &&
        Shape(in[Beta], bf, {p.capacity,64}) && Shape(in[Gate], bf, {p.capacity,64,128}) &&
        Shape(in[Taps], bf, {4,24576}) && Shape(in[History], bf, {historySpan}) &&
        Shape(in[ALog], fp, {64}) && Shape(in[Bias], fp, {8192}) && Shape(in[Gamma], fp, {128}) &&
        Shape(in[State], p.fp32 ? fp : bf, {stateSpan}) && Shape(in[Starts], ix, {p.batch+1}) &&
        Shape(in[Pages], ix, {p.batch}) && Shape(in[Accepted], ix, {p.batch}) &&
        Shape(in[Correction], fp, {r,64,6,128}) && Shape(in[KeyGate], bf, {r,64,6,256}) &&
        Shape(in[Decay], bf, {r,64,6,128}) && Shape(in[Key], bf, {r,64,6,128}) &&
        Shape(Tensor(ctx,op::OP_OUTPUT_ARG,0),bf,{p.capacity,64,128});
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
    if (p->capacity && p->batch) {
        const uint32_t available = std::min({32u,platform.GetCubeCoreNum(),platform.GetVectorCoreNum()/2});
        if (!available) return ACLNN_ERR_PARAM_INVALID;
        const auto work = p->batch*32;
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
    if (!p.batch) return aclrtMemsetAsync(output->GetData(),p.capacity*8192*2,0,p.capacity*8192*2,stream);
    const auto ws = ctx->GetOpArg(op::OP_WORKSPACE_ARG);
    if (!ws || ws->count != 1 || ws->args[0].type != op::OpArgType::OPARG_ACLTENSOR_LIST) return ACLNN_ERR_INNER_NULLPTR;
    const auto *buffers = static_cast<const aclTensorList *>(ws->args[0].value.data.pointer);
    if (!buffers || buffers->Size()!=1) return ACLNN_ERR_INNER_NULLPTR;
    const auto input = [&](Input i) {
        T t = Tensor(ctx,op::OP_INPUT_ARG,i);
        int64_t length=1;
        for (size_t axis=0;axis<t->GetViewShape().GetDimNum();++axis) length*=Dim(t,axis);
        return Arg::vector(t->GetData(),length);
    };
    const auto attrs = ctx->GetOpArg(op::OP_ATTR_ARG);
    return Dispatch(p.fp32 ? VerifyFloat : VerifyBfloat,
        {input(Qkv),input(G),input(Beta),input(Gate),input(Taps),input(History),input(ALog),input(Bias),input(Gamma),
         input(State),input(Starts),input(Pages),input(Accepted),input(Correction),input(KeyGate),input(Decay),input(Key),
         Arg::vector(output->GetData(),p.capacity*8192),Arg::vector((*buffers)[0]->GetData(),p.bytes),
         Arg::scalar(p.batch),Arg::scalar(p.capacity),Arg::scalar(p.hp),Arg::scalar(p.hr),Arg::scalar(p.sp),
         Arg::scalar(p.sh),Arg::scalar(1),Arg::real(attrs->args[5].value.data.fvalue),Arg::real(attrs->args[6].value.data.fvalue)},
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
