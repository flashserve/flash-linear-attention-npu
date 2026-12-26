/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "chunk_gated_delta_rule_fwd_direct.h"
#include "acl/acl.h"
#include "tiling/context/context_builder.h"
#include "platform/platform_ascendc.h"
#include "graph/utils/type_utils.h"
#include <stdexcept>

#include "../../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/op_host/chunk_gated_delta_rule_fwd_prepare_tiling.cpp"
#include "register/op_impl_registry.h"
struct GdnDirectNoopOpTiling {
    template <typename T> GdnDirectNoopOpTiling &Tiling(T) { return *this; }
    template <typename T, typename U> GdnDirectNoopOpTiling &TilingParse(U) { return *this; }
};
#define IMPL_OP_OPTILING(x) static GdnDirectNoopOpTiling gdn_fwd_h_noop_optiling = GdnDirectNoopOpTiling()
#include "../../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/chunk_fwd_h_tiling.cpp"
#undef IMPL_OP_OPTILING
#undef GdnDirectNoopOpTiling
#define OP_NAME GDN_FWD_O_OP_NAME
#define g_tilingDeclareParams g_fwd_o_tilingDeclareParams
#define IMPL_OP_OPTILING(x) static GdnDirectNoopOpTiling gdn_fwd_o_noop_optiling = GdnDirectNoopOpTiling()
#include "../../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_o/op_host/chunk_fwd_o_tiling.cpp"
#undef IMPL_OP_OPTILING
#undef g_tilingDeclareParams
#undef OP_NAME

namespace optiling {
ge::graphStatus Tiling4ChunkFwdH(gert::TilingContext *);
ge::graphStatus Tiling4ChunkFwdO(gert::TilingContext *);
}
namespace ascend_ops::gdn {
int64_t CurrentArch()
{
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (!platform) throw std::runtime_error("Ascend platform is unavailable");
    return static_cast<int64_t>(platform->GetCurNpuArch());
}
namespace {
ge::DataType DataType(const TensorMetadata &tensor)
{
    switch (tensor.dtype) {
        case TensorType::Bf16: return ge::DT_BF16;
        case TensorType::Float: return ge::DT_FLOAT;
        case TensorType::Int64: return ge::DT_INT64;
        case TensorType::Int32: return ge::DT_INT32;
        default: throw std::runtime_error("unsupported direct-launch dtype");
    }
}
gert::StorageShape Shape(const TensorMetadata &tensor)
{
    gert::StorageShape result;
    for (int64_t dim : tensor.shape) {
        result.MutableOriginShape().AppendDim(dim);
        result.MutableStorageShape().AppendDim(dim);
    }
    return result;
}
} // namespace

// Isolate SDK graph headers from the GE headers bundled with torch_npu.
RawPlan TileHost(Stage stage, const Metadata &inputs, const Metadata &outputs,
                 const std::vector<Attribute> &attributes, size_t capacity)
{
    const char *name = nullptr;
    ge::graphStatus (*function)(gert::TilingContext *) = nullptr;
    switch (stage) {
        case Stage::FwdH: name = "ChunkFwdH"; function = optiling::Tiling4ChunkFwdH; break;
        case Stage::FwdO: name = "ChunkFwdO"; function = optiling::Tiling4ChunkFwdO; break;
        case Stage::GdnPrepare: name = "ChunkGatedDeltaRuleFwdPrepare"; function = optiling::Tiling4ChunkGatedDeltaRuleFwdPrepare; break;
        default: break;
    }
    if (!function) throw std::runtime_error("unsupported direct-launch stage");
    context_ascendc::ContextBuilder builder;
    std::vector<uint32_t> instances;
    size_t physical = 0;
    for (const auto &tensor : inputs) {
        instances.push_back(tensor.defined ? 1 : 0);
        physical += tensor.defined;
    }
    builder.SetOpNameType(name, name).NodeIoNum(physical, outputs.size()).IrInstanceNum(instances);
    physical = 0;
    for (const auto &tensor : inputs) {
        if (!tensor.defined) continue;
        if (tensor.cpu) {
            builder.AddInputTd(physical++, DataType(tensor), ge::FORMAT_ND,
                ge::FORMAT_ND, Shape(tensor), tensor.data);
        } else {
            builder.AddInputTd(physical++, DataType(tensor), ge::FORMAT_ND, ge::FORMAT_ND, Shape(tensor));
        }
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        builder.AddOutputTd(i, DataType(outputs[i]), ge::FORMAT_ND, ge::FORMAT_ND, Shape(outputs[i]));
    }
    for (const auto &attribute : attributes) {
        const auto &attrName = attribute.first;
        const auto &value = attribute.second;
        std::visit([&](const auto &entry) {
            if constexpr (std::is_same_v<std::decay_t<decltype(entry)>, double>) {
                // ContextBuilder has no double overload; preserve the bytes
                // consumed by production GetAttrPointer<double>.
                int64_t bits;
                std::memcpy(&bits, &entry, sizeof(bits));
                builder.AddAttr(attrName, bits);
            } else if constexpr (std::is_same_v<std::decay_t<decltype(entry)>, const char *>) {
                builder.AddAttr(attrName, std::string(entry));
            } else {
                builder.AddAttr(attrName, entry);
            }
        }, value);
    }
    builder.AddPlatformInfo(aclrtGetSocName());
    auto bytes = gert::TilingData::CreateCap(capacity);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    builder.TilingData(bytes.get()).Workspace(reinterpret_cast<gert::ContinuousVector *>(workspace.get()));
    auto holder = builder.BuildTilingContext();
    if (!holder) throw std::runtime_error(std::string(name) + ": cannot construct Host tiling context");
    // CANN 9.2 ContextBuilder does not populate every output dtype field.
    for (size_t i = 0; i < outputs.size(); ++i) {
        holder->MutableComputeNodeInfo()->MutableOutputTdInfo(i)->SetDataType(DataType(outputs[i]));
    }
    auto *context = holder->GetContext<gert::TilingContext>();
    if (function(context) != ge::GRAPH_SUCCESS) {
        throw std::runtime_error(std::string(name) + ": production Host tiling rejected inputs");
    }
    const auto *raw = context->GetRawTilingData();
    const auto *begin = static_cast<const uint8_t *>(raw->GetData());
    return {{begin, begin + raw->GetDataSize()}, context->GetBlockDim(), context->GetTilingKey(),
            context->GetWorkspaceSizes(1)[0]};
}
} // namespace ascend_ops::gdn


#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace c10::detail {
[[noreturn]] void torchCheckFail(const char *file, const char *function, unsigned line,
                                 const std::string &message)
{
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + " " + function + ": " + message);
}
[[noreturn]] void torchCheckFail(const char *file, const char *function, unsigned line,
                                 const char *message)
{
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + " " + function + ": " + message);
}
[[noreturn]] void torchInternalAssertFail(const char *func, const char *file, uint32_t line,
                                          const char *condMsg, const std::string &userMsg)
{
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + " " + func + ": " + condMsg + " " + userMsg);
}
[[noreturn]] void torchInternalAssertFail(const char *func, const char *file, uint32_t line,
                                          const char *condMsg, const char *userMsg)
{
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + " " + func + ": " + condMsg + " " + userMsg);
}
}

namespace ascend_ops::gdn {

using Tensor = at::Tensor;
using OptionalTensor = c10::optional<Tensor>;
using OptionalInts = c10::OptionalIntArrayRef;
using OptionalTensors = c10::List<OptionalTensor>;
using Tensors = std::vector<Tensor>;
using LaunchFunction = void (*)(const LaunchArguments &);

namespace {
Tensor EmptyLike(const Tensor &like, at::IntArrayRef shape, at::ScalarType dtype)
{
    return at::empty(shape, like.options().dtype(dtype));
}
Tensor EmptyLike(const Tensor &like, at::IntArrayRef shape)
{
    return at::empty(shape, like.options());
}
Tensor DeviceMetadata(const Tensor &like, const Tensor &host)
{
    TORCH_CHECK(host.device().is_cpu(), "cu_seqlens and chunk_indices must be CPU tensors");
    return host.to(like.device(), at::kLong, true, true);
}

struct PreparedPlan {
    RawPlan raw;
    Tensor hostTiling;
    Tensor deviceTiling;
};
struct PlanCache {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<PreparedPlan>> plans;
};
PlanCache &Cache()
{
    static PlanCache cache;
    return cache;
}
void ClearCache()
{
    auto &cache = Cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.plans.clear();
}

uint8_t *TensorPtr(const Tensor &tensor)
{
    return tensor.defined() && tensor.numel() ? static_cast<uint8_t *>(tensor.data_ptr()) : nullptr;
}

TensorType TypeOf(const Tensor &tensor)
{
    if (tensor.scalar_type() == at::kBFloat16) return TensorType::Bf16;
    if (tensor.scalar_type() == at::kFloat) return TensorType::Float;
    if (tensor.scalar_type() == at::kLong) return TensorType::Int64;
    TORCH_CHECK(false, "unsupported direct GDN dtype");
}
Metadata Describe(const Tensors &tensors)
{
    Metadata result;
    for (const auto &tensor : tensors) {
        if (!tensor.defined()) {
            result.push_back({false, false, TensorType::Bf16, {}, nullptr});
            continue;
        }
        TORCH_CHECK(tensor.is_contiguous(), "direct GDN tensors must be contiguous");
        result.push_back({true, tensor.device().is_cpu(), TypeOf(tensor), tensor.sizes().vec(), TensorPtr(tensor)});
    }
    return result;
}

std::shared_ptr<PreparedPlan> Plan(Stage stage, const Tensor &like,
                                   const Tensors &inputs, const Tensors &outputs,
                                   const std::vector<Attribute> &attrs)
{
    std::string key;
    auto add = [&](const auto &value) { key.append(reinterpret_cast<const char *>(&value), sizeof(value)); };
    add(stage); add(like.device().index());
    for (const auto *list : {&inputs, &outputs}) {
        add(list->size());
        for (const auto &tensor : *list) {
            add(tensor.defined());
            if (!tensor.defined()) continue;
            add(tensor.device().is_cpu()); add(tensor.scalar_type()); add(tensor.dim());
            for (auto dim : tensor.sizes()) add(dim);
            if (tensor.device().is_cpu() && tensor.numel()) {
                key.append(static_cast<const char *>(tensor.data_ptr()), tensor.nbytes());
            }
        }
    }
    for (const auto &attr : attrs) {
        key.append(attr.first, std::strlen(attr.first));
        std::visit([&](const auto &value) {
            using Value = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<Value, const char *>) key.append(value, std::strlen(value));
            else if constexpr (std::is_same_v<Value, std::vector<int64_t>>) for (auto v : value) add(v);
            else add(value);
        }, attr.second);
    }
    auto &cache = Cache();
    std::lock_guard<std::mutex> guard(cache.mutex);
    auto found = cache.plans.find(key);
    if (found != cache.plans.end()) return found->second;
    auto result = std::make_shared<PreparedPlan>();
    result->raw = TileHost(stage, Describe(inputs), Describe(outputs), attrs, 65536);
    const auto padded = (result->raw.data.size() + 31) / 32 * 32;
    result->hostTiling = at::empty({static_cast<int64_t>(padded)}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    std::memcpy(result->hostTiling.data_ptr(), result->raw.data.data(), result->raw.data.size());
    result->deviceTiling = result->hostTiling.to(like.device(), at::kByte, true, true);
    if (cache.plans.size() >= 128) cache.plans.clear();
    cache.plans.emplace(std::move(key), result);
    return result;
}

void Run(Stage stage, const Tensor &like, const Tensors &inputs, const Tensors &outputs,
         const std::vector<Attribute> &attrs, LaunchFunction launch)
{
    auto prepared = Plan(stage, like, inputs, outputs, attrs);
    auto workspace = at::empty({static_cast<int64_t>(prepared->raw.workspaceBytes)}, like.options().dtype(at::kByte));
    LaunchArguments args{prepared->raw.blocks, prepared->raw.key,
                         c10_npu::getCurrentNPUStream().stream(false)};
    size_t position = 0;
    TORCH_CHECK(inputs.size() + outputs.size() + 2 <= 32, "too many direct GDN launch arguments");
    for (const auto &input : inputs) args.pointers[position++] = TensorPtr(input);
    for (const auto &output : outputs) args.pointers[position++] = TensorPtr(output);
    args.pointers[position++] = TensorPtr(workspace);
    args.pointers[position] = TensorPtr(prepared->deviceTiling);
    auto call = [args, launch, inputs, outputs, workspace, prepared]() -> int {
        launch(args);
        return 0;
    };
    call();
}

void Check(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g, const Tensor &beta,
           int64_t chunk, const std::string &layout)
{
    TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1, "inputs must be NPU tensors");
    TORCH_CHECK(layout == "BSND" || layout == "BNSD" || layout == "TND" || layout == "NTD",
                "layout must be BSND, BNSD, TND or NTD");
    const bool packed = layout == "TND" || layout == "NTD";
    TORCH_CHECK(q.dim() == (packed ? 3 : 4) && k.dim() == (packed ? 3 : 4) &&
                v.dim() == (packed ? 3 : 4) && g.dim() == (packed ? 2 : 3) &&
                beta.dim() == (packed ? 2 : 3),
                "batched layouts require rank-4 Q/K/V and rank-3 g/beta, "
                "packed layouts require rank-3 Q/K/V and rank-2 g/beta");
    for (const auto *item : {&q, &k, &v, &g, &beta}) {
        TORCH_CHECK(item->is_contiguous(), "direct GDN inputs must be contiguous");
        TORCH_CHECK(item->device() == q.device(), "all inputs must be on the same NPU");
    }
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
                v.scalar_type() == at::kBFloat16, "Q/K/V only support bfloat16");
    TORCH_CHECK((g.scalar_type() == at::kBFloat16 || g.scalar_type() == at::kFloat) &&
                (beta.scalar_type() == at::kBFloat16 || beta.scalar_type() == at::kFloat),
                "g/beta only support bfloat16 or float32");
    const bool seqMajor = layout == "BSND" || layout == "TND";
    const int64_t b = (layout == "TND" || layout == "NTD") ? 1 : q.size(0);
    const int64_t t = layout == "TND" ? q.size(0) :
        (layout == "NTD" ? q.size(1) : (seqMajor ? q.size(1) : q.size(2)));
    const int64_t hk = layout == "TND" ? q.size(1) :
        (layout == "NTD" ? q.size(0) : (seqMajor ? q.size(2) : q.size(1)));
    const int64_t hv = layout == "TND" ? v.size(1) :
        (layout == "NTD" ? v.size(0) : (seqMajor ? v.size(2) : v.size(1)));
    TORCH_CHECK(k.sizes() == q.sizes(), "q/k shape mismatch");
    TORCH_CHECK(q.size(q.dim() - 1) == 128 && v.size(v.dim() - 1) == 128, "K/V must be 128");
    TORCH_CHECK(hk > 0 && hv >= hk && hv <= 16 * hk && hv % hk == 0, "HV/HK must be an integer in [1,16]");
    TORCH_CHECK((layout == "TND" || layout == "NTD") ?
                (g.size(0) == t && g.size(1) == hv && beta.sizes() == g.sizes()) :
                (g.size(0) == b && g.size(1) == t && g.size(2) == hv && beta.sizes() == g.sizes()),
                "g/beta shape does not match layout");
    TORCH_CHECK(chunk == 64, "only chunk_size=64 is supported");
}

Tensor HeadMajor(const Tensor &x, const std::string &layout)
{
    if (layout == "BSND") return x.transpose(1, 2).contiguous();
    if (layout == "TND") return x.transpose(0, 1).unsqueeze(0).contiguous();
    if (layout == "NTD") return x.unsqueeze(0).contiguous();
    return x.contiguous();
}
Tensor TokenMajorOutput(const Tensor &x, const std::string &layout)
{
    if (layout == "BSND") return x.transpose(1, 2).contiguous();
    if (layout == "TND") return x.squeeze(0).transpose(0, 1).contiguous();
    if (layout == "NTD") return x.squeeze(0).contiguous();
    return x.contiguous();
}

std::tuple<Tensor, OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor,
           OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor>
Direct(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g, const Tensor &beta,
       const OptionalTensor &initial, bool outputFinal, int64_t chunk, OptionalInts cu,
       OptionalInts indices, double scale, bool useExp2, bool useNorm, bool useBetaSigmoid,
       bool allowNeg, bool disableRecompute, bool returnStates, bool stateVFirst, const std::string &layout)
{
    Check(q, k, v, g, beta, chunk, layout);
    TORCH_CHECK(!useNorm && !useBetaSigmoid && !allowNeg && !useExp2 && !stateVFirst,
                "direct GDN V2 supports only the disabled normalization, sigmoid, negative-eigenvalue, "
                "exp2 and state_v_first options");
    TORCH_CHECK(!initial.has_value(), "direct GDN V2 currently requires initial_state=None");
    const bool packed = layout == "TND" || layout == "NTD";
    auto qh = HeadMajor(q, layout), kh = HeadMajor(k, layout), vh = HeadMajor(v, layout);
    // The production Prepare kernel uses one GateDtype template for both g and
    // beta.  A mixed public pair therefore uses the FP32 template and both
    // inputs are promoted before the launch.
    // A2's standalone Prepare tiling accepts FP32 gate and beta storage.  Use
    // the common FP32 path on both architectures so the direct wrapper has one
    // valid contract for mixed and BF16 public gate inputs.
    const auto gateKernelType = at::kFloat;
    auto gh = packed ? g.to(gateKernelType).transpose(0, 1).unsqueeze(0).contiguous()
                     : g.to(gateKernelType).transpose(1, 2).contiguous();
    auto bh = packed ? beta.to(gateKernelType).transpose(0, 1).unsqueeze(0).contiguous()
                     : beta.to(gateKernelType).transpose(1, 2).contiguous();
    Tensor cuTensor, indexTensor;
    std::vector<int64_t> generatedIndices;
    if (cu.has_value()) {
        const int64_t tokenCount = qh.size(2);
        TORCH_CHECK(cu->size() >= 2 && cu->front() == 0 && cu->back() == tokenCount,
                    "cu_seqlens must start at 0 and end at the token count");
        for (size_t i = 1; i < cu->size(); ++i) {
            TORCH_CHECK((*cu)[i - 1] <= (*cu)[i], "cu_seqlens must be non-decreasing");
        }
        if (!indices.has_value()) {
            for (size_t seq = 0; seq + 1 < cu->size(); ++seq) {
                const int64_t length = (*cu)[seq + 1] - (*cu)[seq];
                for (int64_t local = 0; local < (length + chunk - 1) / chunk; ++local) {
                    generatedIndices.push_back(static_cast<int64_t>(seq));
                    generatedIndices.push_back(local);
                }
            }
            indices = c10::make_optional<c10::ArrayRef<int64_t>>(generatedIndices);
        }
        auto cuHost = at::tensor(std::vector<int64_t>(cu->begin(), cu->end()), at::TensorOptions().dtype(at::kLong).device(at::kCPU));
        auto indexHost = at::tensor(std::vector<int64_t>(indices->begin(), indices->end()), at::TensorOptions().dtype(at::kLong).device(at::kCPU));
        cuTensor = DeviceMetadata(q, cuHost);
        indexTensor = DeviceMetadata(q, indexHost);
    } else {
        TORCH_CHECK(!indices.has_value(), "chunk_indices requires cu_seqlens");
    }
    const int64_t b = qh.size(0), hk = qh.size(1), t = qh.size(2), hv = vh.size(1);
    const int64_t chunks = cu.has_value() ? static_cast<int64_t>(indices->size() / 2) : (t + chunk - 1) / chunk * b;
    auto gc = EmptyLike(q, {b, hv, t}, at::kFloat);
    auto w = EmptyLike(q, {b, hv, t, 128});
    auto u = EmptyLike(v, {b, hv, t, 128});
    auto a = EmptyLike(q, {b, hv, t, chunk});
    auto qhat = EmptyLike(qh, qh.sizes());
    auto khat = EmptyLike(kh, kh.sizes());
    auto qrstd = EmptyLike(q, {b, hk, t}, at::kFloat);
    auto krstd = EmptyLike(q, {b, hk, t}, at::kFloat);
    auto betaEff = EmptyLike(q, {b, hv, t}, at::kFloat);
    Tensors prepIn{qh, kh, vh, gh, bh, Tensor{}, Tensor{}, cuTensor, indexTensor};
    Tensors prepOut{gc, w, u, a, qhat, khat, qrstd, krstd, betaEff};
    Run(Stage::GdnPrepare, q, prepIn, prepOut,
        {{"chunk_size", chunk}, {"allow_neg_eigval", false}, {"use_exp2", false},
         {"use_qk_l2norm", false}, {"use_gate_in_kernel", false},
         {"use_beta_sigmoid", false}, {"output_a", disableRecompute}},
        gateKernelType == at::kBFloat16 ? LaunchGdnPrepareBf16 : LaunchGdnPrepareFp32);
    const int64_t seqCount = cu.has_value() ? static_cast<int64_t>(cu->size() - 1) : b;
    auto h = EmptyLike(q, {b, chunks, hv, 128, 128});
    auto vnew = EmptyLike(vh, vh.sizes());
    auto finalState = EmptyLike(q, {seqCount, hv, 128, 128}, at::kFloat);
    Tensors hIn{kh, w, u, gc, Tensor{}, Tensor{}, cuTensor, indexTensor};
    Tensors hOut{h, vnew, finalState};
    std::vector<int64_t> counts;
    if (cu.has_value()) for (size_t i = 1; i < cu->size(); ++i) counts.push_back(((*cu)[i] - (*cu)[i-1] + chunk - 1) / chunk);
    Run(Stage::FwdH, q, hIn, hOut,
        {{"output_final_state", outputFinal}, {"chunk_size", chunk}, {"save_new_value", true},
         {"use_exp2", false}, {"state_v_first", false}, {"logical_batch", b},
         {"logical_seqlen", t}, {"logical_k_heads", hk}, {"logical_v_heads", hv},
         {"logical_k_dim", 128}, {"logical_v_dim", 128}, {"seq_chunk_counts", counts}, {"layout", "BNSD"}},
        LaunchFwdH);
    auto outHead = EmptyLike(vh, vh.sizes());
    Tensors oIn{qh, kh, vnew, h, gc, cuTensor, indexTensor};
    Tensors oOut{outHead};
    Run(Stage::FwdO, q, oIn, oOut,
        {{"scale", scale}, {"chunk_size", chunk}, {"use_exp2", false},
         {"state_v_first", false}, {"output_layout", "BNSD"}}, LaunchFwdO);
    OptionalTensor final = outputFinal ? OptionalTensor(finalState) : c10::nullopt;
    OptionalTensor gcOut = disableRecompute ? OptionalTensor(gc.transpose(1, 2).contiguous()) : c10::nullopt;
    OptionalTensor aOut = disableRecompute ? OptionalTensor(a) : c10::nullopt;
    OptionalTensor hOutPublic = returnStates ? OptionalTensor(h) : c10::nullopt;
    OptionalTensor qOut = disableRecompute ? OptionalTensor(q) : c10::nullopt;
    OptionalTensor kOut = disableRecompute ? OptionalTensor(k) : c10::nullopt;
    return {TokenMajorOutput(outHead, layout), final, gcOut, aOut, c10::nullopt, hOutPublic,
            qOut, kOut, c10::nullopt, c10::nullopt};
}
} // namespace

extern "C" void gdn_direct_clear_cache_bridge()
{
    ClearCache();
}

extern "C" void gdn_forward_direct_bridge(
    const Tensor *q, const Tensor *k, const Tensor *v, const Tensor *g,
    const Tensor *beta, const Tensor *initial, bool outputFinal, int64_t chunk,
    const int64_t *cuData, size_t cuSize, const int64_t *indexData, size_t indexSize,
    double scale, bool useExp2, bool useNorm, bool useBetaSigmoid, bool allowNeg,
    bool disableRecompute, bool returnStates, bool stateVFirst, const char *layout,
    Tensor *outputs, bool *defined)
{
    OptionalInts cu = cuSize ? OptionalInts(c10::ArrayRef<int64_t>(cuData, cuSize)) : c10::nullopt;
    OptionalInts indices = indexSize ? OptionalInts(c10::ArrayRef<int64_t>(indexData, indexSize)) : c10::nullopt;
    OptionalTensor initialTensor = initial ? OptionalTensor(*initial) : c10::nullopt;
    auto result = Direct(*q, *k, *v, *g, *beta, initialTensor, outputFinal, chunk,
                         cu, indices, scale, useExp2, useNorm, useBetaSigmoid, allowNeg,
                         disableRecompute, returnStates, stateVFirst, std::string(layout));
    size_t slot = 0;
    outputs[slot] = std::get<0>(result); defined[slot++] = true;
    auto store = [&](const OptionalTensor &value) {
        defined[slot] = value.has_value();
        if (value) outputs[slot] = *value;
        ++slot;
    };
    store(std::get<1>(result));
    store(std::get<2>(result));
    store(std::get<3>(result));
    store(std::get<4>(result));
    store(std::get<5>(result));
    store(std::get<6>(result));
    store(std::get<7>(result));
    store(std::get<8>(result));
    store(std::get<9>(result));
}
} // namespace ascend_ops::gdn
