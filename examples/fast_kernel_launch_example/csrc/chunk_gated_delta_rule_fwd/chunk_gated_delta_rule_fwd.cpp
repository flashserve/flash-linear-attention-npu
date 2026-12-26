// Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License.
#include "chunk_gated_delta_rule_fwd_direct.h"
#include "acl/acl.h"
#include "tiling/context/context_builder.h"
#include "platform/platform_ascendc.h"
#include "graph/utils/type_utils.h"
#include "securec.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "../../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/op_host/chunk_gated_delta_rule_fwd_prepare_tiling.cpp"
#include "register/op_impl_registry.h"

struct GdnDirectNoopOpTiling {
    template <typename T>
    GdnDirectNoopOpTiling &Tiling(T)
    {
        return *this;
    }

    template <typename T, typename U>
    GdnDirectNoopOpTiling &TilingParse(U)
    {
        return *this;
    }
};

#define IMPL_OP_OPTILING(x) static GdnDirectNoopOpTiling g_gdnFwdHNoopOptiling = GdnDirectNoopOpTiling()
#include "../../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/chunk_fwd_h_tiling.cpp"
#undef IMPL_OP_OPTILING
#define OP_NAME GDN_FWD_O_OP_NAME
#define g_tilingDeclareParams g_fwd_o_tilingDeclareParams
#define IMPL_OP_OPTILING(x) static GdnDirectNoopOpTiling g_gdnFwdONoopOptiling = GdnDirectNoopOpTiling()
#include "../../../../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_o/op_host/chunk_fwd_o_tiling.cpp"
#undef IMPL_OP_OPTILING
#undef g_tilingDeclareParams
#undef OP_NAME

namespace optiling {
ge::graphStatus Tiling4ChunkFwdH(gert::TilingContext *);
ge::graphStatus Tiling4ChunkFwdO(gert::TilingContext *);
} // namespace optiling

namespace ascend_ops::gdn {
namespace {

ge::DataType DataType(const TensorMetadata &tensor)
{
    switch (tensor.dtype) {
        case TensorType::BF16:
            return ge::DT_BF16;
        case TensorType::FLOAT:
            return ge::DT_FLOAT;
        case TensorType::INT64:
            return ge::DT_INT64;
        case TensorType::INT32:
            return ge::DT_INT32;
        default:
            throw std::runtime_error("unsupported direct-launch dtype");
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
        case Stage::FWD_H:
            name = "ChunkFwdH";
            function = optiling::Tiling4ChunkFwdH;
            break;
        case Stage::FWD_O:
            name = "ChunkFwdO";
            function = optiling::Tiling4ChunkFwdO;
            break;
        case Stage::GDN_PREPARE:
            name = "ChunkGatedDeltaRuleFwdPrepare";
            function = optiling::Tiling4ChunkGatedDeltaRuleFwdPrepare;
            break;
        default:
            break;
    }
    if (function == nullptr) {
        throw std::runtime_error("unsupported direct-launch stage");
    }

    context_ascendc::ContextBuilder builder;
    std::vector<uint32_t> instances;
    size_t physical = 0;
    for (const auto &tensor : inputs) {
        instances.push_back(tensor.defined ? 1U : 0U);
        physical += tensor.defined ? 1U : 0U;
    }
    builder.SetOpNameType(name, name).NodeIoNum(physical, outputs.size()).IrInstanceNum(instances);
    physical = 0;
    for (const auto &tensor : inputs) {
        if (!tensor.defined) {
            continue;
        }
        if (tensor.cpu) {
            builder.AddInputTd(physical++, DataType(tensor), ge::FORMAT_ND,
                               ge::FORMAT_ND, Shape(tensor), tensor.data);
        } else {
            builder.AddInputTd(physical++, DataType(tensor), ge::FORMAT_ND,
                               ge::FORMAT_ND, Shape(tensor));
        }
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        builder.AddOutputTd(i, DataType(outputs[i]), ge::FORMAT_ND,
                            ge::FORMAT_ND, Shape(outputs[i]));
    }
    for (const auto &attribute : attributes) {
        const auto &attrName = attribute.first;
        const auto &value = attribute.second;
        std::visit([&](const auto &entry) {
            if constexpr (std::is_same_v<std::decay_t<decltype(entry)>, double>) {
                // ContextBuilder has no double overload; preserve the bytes
                // consumed by production GetAttrPointer<double>.
                int64_t bits = 0;
                const errno_t copyRc = memcpy_s(&bits, sizeof(bits), &entry, sizeof(entry));
                if (copyRc != EOK) {
                    throw std::runtime_error("memcpy_s failed while encoding double attribute");
                }
                builder.AddAttr(attrName, bits);
            } else if constexpr (std::is_same_v<std::decay_t<decltype(entry)>, const char *>) {
                builder.AddAttr(attrName, entry != nullptr ? std::string(entry) : std::string());
            } else {
                builder.AddAttr(attrName, entry);
            }
        }, value);
    }

    const char *socName = aclrtGetSocName();
    if (socName == nullptr) {
        throw std::runtime_error(std::string(name) + ": aclrtGetSocName returned null");
    }
    builder.AddPlatformInfo(socName);

    auto bytes = gert::TilingData::CreateCap(capacity);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    if (!bytes || !workspace) {
        throw std::runtime_error(std::string(name) + ": failed to allocate tiling or workspace holder");
    }
    builder.TilingData(bytes.get()).Workspace(reinterpret_cast<gert::ContinuousVector *>(workspace.get()));

    auto holder = builder.BuildTilingContext();
    if (!holder) {
        throw std::runtime_error(std::string(name) + ": cannot construct Host tiling context");
    }
    auto *nodeInfo = holder->MutableComputeNodeInfo();
    if (nodeInfo == nullptr) {
        throw std::runtime_error(std::string(name) + ": compute node info is null");
    }
    // CANN 9.2 ContextBuilder does not populate every output dtype field.
    for (size_t i = 0; i < outputs.size(); ++i) {
        auto *tdInfo = nodeInfo->MutableOutputTdInfo(i);
        if (tdInfo == nullptr) {
            throw std::runtime_error(std::string(name) + ": output tensor desc is null at index " +
                                     std::to_string(i));
        }
        tdInfo->SetDataType(DataType(outputs[i]));
    }

    auto *context = holder->GetContext<gert::TilingContext>();
    if (context == nullptr) {
        throw std::runtime_error(std::string(name) + ": tiling context is null");
    }
    const ge::graphStatus status = function(context);
    if (status != ge::GRAPH_SUCCESS) {
        throw std::runtime_error(std::string(name) + ": production Host tiling rejected inputs (status=" +
                                 std::to_string(static_cast<int>(status)) + ")");
    }
    const auto *raw = context->GetRawTilingData();
    if (raw == nullptr) {
        throw std::runtime_error(std::string(name) + ": raw tiling data is null");
    }
    const size_t dataSize = raw->GetDataSize();
    const auto *begin = static_cast<const uint8_t *>(raw->GetData());
    if (dataSize > 0 && begin == nullptr) {
        throw std::runtime_error(std::string(name) + ": raw tiling data pointer is null");
    }
    const auto *wsSizes = context->GetWorkspaceSizes(1);
    if (wsSizes == nullptr) {
        throw std::runtime_error(std::string(name) + ": workspace sizes pointer is null");
    }
    std::vector<uint8_t> tilingBytes;
    if (dataSize > 0) {
        tilingBytes.assign(begin, begin + dataSize);
    }
    return {std::move(tilingBytes), context->GetBlockDim(), context->GetTilingKey(), wsSizes[0]};
}

} // namespace ascend_ops::gdn

#include "chunk_gated_delta_rule_fwd_bridge.h"
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace c10::detail {
namespace {
std::string SafeCstr(const char *str)
{
    return str != nullptr ? std::string(str) : std::string("<null>");
}
} // namespace

[[noreturn]] void torchCheckFail(const char *file, const char *function, unsigned line,
                                 const std::string &message)
{
    throw std::runtime_error(SafeCstr(file) + ":" + std::to_string(line) + " " +
                             SafeCstr(function) + ": " + message);
}

[[noreturn]] void torchCheckFail(const char *file, const char *function, unsigned line,
                                 const char *message)
{
    throw std::runtime_error(SafeCstr(file) + ":" + std::to_string(line) + " " +
                             SafeCstr(function) + ": " + SafeCstr(message));
}

[[noreturn]] void torchInternalAssertFail(const char *func, const char *file, uint32_t line,
                                          const char *condMsg, const std::string &userMsg)
{
    throw std::runtime_error(SafeCstr(file) + ":" + std::to_string(line) + " " +
                             SafeCstr(func) + ": " + SafeCstr(condMsg) + " " + userMsg);
}

[[noreturn]] void torchInternalAssertFail(const char *func, const char *file, uint32_t line,
                                          const char *condMsg, const char *userMsg)
{
    throw std::runtime_error(SafeCstr(file) + ":" + std::to_string(line) + " " +
                             SafeCstr(func) + ": " + SafeCstr(condMsg) + " " + SafeCstr(userMsg));
}
} // namespace c10::detail

namespace ascend_ops::gdn {

using Tensor = at::Tensor;
using OptionalTensor = c10::optional<Tensor>;
using OptionalInts = c10::OptionalIntArrayRef;
using Tensors = std::vector<Tensor>;
using LaunchFunction = void (*)(const LaunchArguments &);

namespace {

constexpr size_t TILING_BUFFER_CAPACITY = 65536;
constexpr size_t TILING_ALIGN_BYTES = 32;
constexpr size_t MAX_CACHED_PLANS = 128;
constexpr int64_t GDN_HEAD_DIM = 128;
constexpr int64_t GDN_CHUNK_SIZE = 64;
constexpr int64_t MAX_GVA_RATIO = 16;

Tensor EmptyLike(const Tensor &like, at::IntArrayRef shape, at::ScalarType dtype)
{
    return at::empty(shape, like.options().dtype(dtype));
}

Tensor EmptyLike(const Tensor &like, at::IntArrayRef shape)
{
    return at::empty(shape, like.options());
}

Tensor DeviceMetadata(const Tensor &like, const std::vector<int64_t> &values)
{
    auto host = at::empty({static_cast<int64_t>(values.size())},
                          at::TensorOptions().dtype(at::kLong).device(at::kCPU));
    std::copy(values.begin(), values.end(), host.data_ptr<int64_t>());
    return host.to(like.device(), at::kLong, /*non_blocking=*/false);
}

// Host-only tiling cache: holds pure CPU RawPlan bytes so no NPU memory or
// device destructors live in global state. Device buffers are allocated per
// launch via PyTorch's stream-ordered NPUCachingAllocator.
struct PlanCache {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<const RawPlan>> plans;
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
    return (tensor.defined() && tensor.numel() > 0) ? static_cast<uint8_t *>(tensor.data_ptr()) : nullptr;
}

TensorType TypeOf(const Tensor &tensor)
{
    if (tensor.scalar_type() == at::kBFloat16) {
        return TensorType::BF16;
    }
    if (tensor.scalar_type() == at::kFloat) {
        return TensorType::FLOAT;
    }
    if (tensor.scalar_type() == at::kLong) {
        return TensorType::INT64;
    }
    TORCH_CHECK(false, "unsupported direct GDN dtype");
}

Metadata Describe(const Tensors &tensors)
{
    Metadata result;
    for (const auto &tensor : tensors) {
        if (!tensor.defined()) {
            result.push_back({false, false, TensorType::BF16, {}, nullptr});
            continue;
        }
        TORCH_CHECK(tensor.is_contiguous(), "direct GDN tensors must be contiguous");
        result.push_back({true, tensor.device().is_cpu(), TypeOf(tensor), tensor.sizes().vec(), TensorPtr(tensor)});
    }
    return result;
}

std::shared_ptr<const RawPlan> Plan(Stage stage, const Tensor &like,
                                    const Tensors &inputs, const Tensors &outputs,
                                    const std::vector<Attribute> &attrs)
{
    std::string key;
    auto add = [&](const auto &value) {
        key.append(reinterpret_cast<const char *>(&value), sizeof(value));
    };
    add(stage);
    add(like.device().index());
    for (const auto *list : {&inputs, &outputs}) {
        add(list->size());
        for (const auto &tensor : *list) {
            add(tensor.defined());
            if (!tensor.defined()) {
                continue;
            }
            add(tensor.device().is_cpu());
            add(tensor.scalar_type());
            add(tensor.dim());
            for (auto dim : tensor.sizes()) {
                add(dim);
            }
            if (tensor.device().is_cpu() && tensor.numel() > 0) {
                key.append(static_cast<const char *>(tensor.data_ptr()), tensor.nbytes());
            }
        }
    }
    for (const auto &attr : attrs) {
        key.append(attr.first, std::strlen(attr.first));
        std::visit([&](const auto &value) {
            using Value = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<Value, const char *>) {
                if (value != nullptr) {
                    key.append(value, std::strlen(value));
                }
            } else if constexpr (std::is_same_v<Value, std::vector<int64_t>>) {
                for (auto v : value) {
                    add(v);
                }
            } else {
                add(value);
            }
        }, attr.second);
    }

    auto &cache = Cache();
    {
        std::lock_guard<std::mutex> guard(cache.mutex);
        auto found = cache.plans.find(key);
        if (found != cache.plans.end()) {
            return found->second;
        }
    }

    auto result = std::make_shared<RawPlan>(
        TileHost(stage, Describe(inputs), Describe(outputs), attrs, TILING_BUFFER_CAPACITY));
    {
        std::lock_guard<std::mutex> guard(cache.mutex);
        if (cache.plans.size() >= MAX_CACHED_PLANS) {
            cache.plans.clear();
        }
        cache.plans.emplace(std::move(key), result);
    }
    return result;
}

void Run(Stage stage, const Tensor &like, const Tensors &inputs, const Tensors &outputs,
         const std::vector<Attribute> &attrs, LaunchFunction launch)
{
    auto prepared = Plan(stage, like, inputs, outputs, attrs);
    TORCH_CHECK(prepared->blocks > 0, "direct GDN tiling produced zero blockDim");

    const size_t dataSize = prepared->data.size();
    const size_t padded = std::max<size_t>(
        TILING_ALIGN_BYTES,
        ((dataSize + TILING_ALIGN_BYTES - 1) / TILING_ALIGN_BYTES) * TILING_ALIGN_BYTES);
    auto cpuTiling = at::empty(
        {static_cast<int64_t>(padded)},
        at::TensorOptions().dtype(at::kByte).device(at::kCPU).pinned_memory(true));
    if (dataSize > 0) {
        const errno_t copyRc = memcpy_s(cpuTiling.data_ptr<uint8_t>(), padded,
                                        prepared->data.data(), dataSize);
        TORCH_CHECK(copyRc == EOK, "memcpy_s failed while staging tiling bytes (rc=", copyRc, ")");
    }
    auto devTiling = cpuTiling.to(like.device(), /*non_blocking=*/true);
    auto workspace = at::empty({static_cast<int64_t>(prepared->workspaceBytes)},
                               like.options().dtype(at::kByte));

    // Drain torch_npu's host task queue so prior ATen ops and devTiling H2D are ordered on stream.
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    LaunchArguments args{prepared->blocks, prepared->key, stream};
    size_t position = 0;
    TORCH_CHECK(inputs.size() + outputs.size() + 2 <= MAX_LAUNCH_ARGS,
                "too many direct GDN launch arguments");
    for (const auto &input : inputs) {
        args.pointers[position++] = TensorPtr(input);
    }
    for (const auto &output : outputs) {
        args.pointers[position++] = TensorPtr(output);
    }
    args.pointers[position++] = TensorPtr(workspace);
    args.pointers[position] = TensorPtr(devTiling);
    launch(args);
}

void Check(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g, const Tensor &beta,
           int64_t chunk, const std::string &layout)
{
    TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1, "inputs must be NPU tensors");
    TORCH_CHECK(layout == "BSND" || layout == "BNSD" || layout == "TND" || layout == "NTD",
                "layout must be BSND, BNSD, TND or NTD");
    const bool packedLayout = (layout == "TND" || layout == "NTD");
    const bool rank3 = packedLayout && q.dim() == 3;
    const int64_t expectedQkvRank = rank3 ? 3 : 4;
    const int64_t expectedGbRank = rank3 ? 2 : 3;
    TORCH_CHECK(q.dim() == expectedQkvRank && k.dim() == expectedQkvRank &&
                v.dim() == expectedQkvRank && g.dim() == expectedGbRank &&
                beta.dim() == expectedGbRank,
                "invalid tensor ranks for layout ", layout);
    for (const auto *item : {&q, &k, &v, &g, &beta}) {
        TORCH_CHECK(item->is_contiguous(), "direct GDN inputs must be contiguous");
        TORCH_CHECK(item->device() == q.device(), "all inputs must be on the same NPU");
    }
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
                v.scalar_type() == at::kBFloat16, "Q/K/V only support bfloat16");
    TORCH_CHECK((g.scalar_type() == at::kBFloat16 || g.scalar_type() == at::kFloat) &&
                (beta.scalar_type() == at::kBFloat16 || beta.scalar_type() == at::kFloat),
                "g/beta only support bfloat16 or float32");
    const bool seqMajor = (layout == "BSND" || layout == "TND");
    const int64_t b = rank3 ? 1 : q.size(0);
    if (packedLayout && !rank3) {
        TORCH_CHECK(b == 1, "rank-4 TND/NTD requires B=1");
    }
    const int64_t t = rank3 ? (seqMajor ? q.size(0) : q.size(1)) : (seqMajor ? q.size(1) : q.size(2));
    const int64_t hk = rank3 ? (seqMajor ? q.size(1) : q.size(0)) : (seqMajor ? q.size(2) : q.size(1));
    const int64_t hv = rank3 ? (seqMajor ? v.size(1) : v.size(0)) : (seqMajor ? v.size(2) : v.size(1));
    TORCH_CHECK(b > 0 && t > 0, "B and T must be positive");
    TORCH_CHECK(k.sizes() == q.sizes(), "q/k shape mismatch");
    TORCH_CHECK(q.size(q.dim() - 1) == GDN_HEAD_DIM && v.size(v.dim() - 1) == GDN_HEAD_DIM,
                "K/V must be 128");
    const bool vShapeMatches = rank3
        ? (seqMajor ? v.sizes().equals({t, hv, GDN_HEAD_DIM})
                    : v.sizes().equals({hv, t, GDN_HEAD_DIM}))
        : (seqMajor ? v.sizes().equals({b, t, hv, GDN_HEAD_DIM})
                    : v.sizes().equals({b, hv, t, GDN_HEAD_DIM}));
    TORCH_CHECK(vShapeMatches, "v shape does not match layout ", layout);
    TORCH_CHECK(hk > 0 && hv >= hk && hv <= MAX_GVA_RATIO * hk && hv % hk == 0,
                "HV/HK must be an integer in [1,16]");
    TORCH_CHECK(rank3
                ? (g.size(0) == t && g.size(1) == hv && beta.sizes() == g.sizes())
                : (g.size(0) == b && g.size(1) == t && g.size(2) == hv && beta.sizes() == g.sizes()),
                "g/beta shape does not match layout");
    TORCH_CHECK(chunk == GDN_CHUNK_SIZE, "only chunk_size=64 is supported");
}

Tensor HeadMajor(const Tensor &x, const std::string &layout)
{
    const bool seqMajor = (layout == "BSND" || layout == "TND");
    if (x.dim() == 3) {
        return seqMajor ? x.transpose(0, 1).unsqueeze(0).contiguous() : x.unsqueeze(0);
    }
    return seqMajor ? x.transpose(1, 2).contiguous() : x;
}

std::tuple<Tensor, OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor,
           OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor>
Direct(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g, const Tensor &beta,
       const OptionalTensor &initial, bool outputFinal, int64_t chunk, OptionalInts cu,
       OptionalInts indices, double scale, bool useExp2, bool useNorm, bool useBetaSigmoid,
       bool allowNeg, bool disableRecompute, bool returnStates, bool stateVFirst, const std::string &layout)
{
    const c10::OptionalDeviceGuard guard(q.device());
    Check(q, k, v, g, beta, chunk, layout);
    TORCH_CHECK(std::isfinite(scale) && std::isfinite(static_cast<float>(scale)),
                "scale must be finite");
    TORCH_CHECK(!useNorm && !useBetaSigmoid && !allowNeg && !useExp2 && !stateVFirst,
                "direct GDN V2 supports only the disabled normalization, sigmoid, negative-eigenvalue, "
                "exp2 and state_v_first options");
    TORCH_CHECK(!initial.has_value(), "direct GDN V2 currently requires initial_state=None");
    const bool rank3 = (q.dim() == 3);
    const bool seqMajor = (layout == "BSND" || layout == "TND");
    auto qh = HeadMajor(q, layout);
    auto kh = HeadMajor(k, layout);
    auto vh = HeadMajor(v, layout);
    // A2's standalone Prepare tiling accepts FP32 gate and beta storage.
    const auto gateKernelType = at::kFloat;
    auto gh = rank3 ? g.to(gateKernelType).transpose(0, 1).unsqueeze(0).contiguous()
                    : g.to(gateKernelType).transpose(1, 2).contiguous();
    auto bh = rank3 ? beta.to(gateKernelType).transpose(0, 1).unsqueeze(0).contiguous()
                    : beta.to(gateKernelType).transpose(1, 2).contiguous();

    const int64_t b = qh.size(0);
    const int64_t hk = qh.size(1);
    const int64_t t = qh.size(2);
    const int64_t hv = vh.size(1);

    Tensor cuTensor;
    Tensor indexTensor;
    std::vector<int64_t> generatedIndices;
    if (cu.has_value()) {
        TORCH_CHECK(b == 1, "varlen requires B=1");
        TORCH_CHECK(cu->size() >= 2 && cu->front() == 0 && cu->back() == t,
                    "cu_seqlens must start at 0 and end at the token count");
        for (size_t i = 1; i < cu->size(); ++i) {
            TORCH_CHECK((*cu)[i - 1] <= (*cu)[i], "cu_seqlens must be non-decreasing");
        }
        for (size_t seq = 0; seq + 1 < cu->size(); ++seq) {
            const int64_t length = (*cu)[seq + 1] - (*cu)[seq];
            for (int64_t local = 0; local < (length + chunk - 1) / chunk; ++local) {
                generatedIndices.push_back(static_cast<int64_t>(seq));
                generatedIndices.push_back(local);
            }
        }
        if (indices.has_value()) {
            TORCH_CHECK(!indices->empty(), "chunk_indices cannot be empty");
            TORCH_CHECK(indices->size() == generatedIndices.size(),
                        "chunk_indices length mismatch");
            TORCH_CHECK(std::equal(indices->begin(), indices->end(), generatedIndices.begin()),
                        "chunk_indices must match canonical sequence-major chunk pairs");
        } else {
            indices = c10::make_optional<c10::ArrayRef<int64_t>>(generatedIndices);
        }
        cuTensor = DeviceMetadata(q, std::vector<int64_t>(cu->begin(), cu->end()));
        indexTensor = DeviceMetadata(q, std::vector<int64_t>(indices->begin(), indices->end()));
    } else {
        TORCH_CHECK(!indices.has_value(), "chunk_indices requires cu_seqlens");
    }

    const int64_t chunks = cu.has_value()
        ? static_cast<int64_t>(indices->size() / 2)
        : (t + chunk - 1) / chunk;
    auto gc = EmptyLike(q, {b, hv, t}, at::kFloat);
    auto w = EmptyLike(q, {b, hv, t, GDN_HEAD_DIM});
    auto u = EmptyLike(v, {b, hv, t, GDN_HEAD_DIM});
    auto a = disableRecompute ? EmptyLike(q, {b, hv, t, chunk}) : EmptyLike(q, {1});
    // Unused optional outputs receive 1-element placeholders (Prepare skips writing them when flags are false).
    auto dummyBf16 = EmptyLike(q, {1});
    auto dummyFp32 = EmptyLike(q, {1}, at::kFloat);

    Tensors prepIn{qh, kh, vh, gh, bh, Tensor{}, Tensor{}, cuTensor, indexTensor};
    Tensors prepOut{gc, w, u, a, dummyBf16, dummyBf16, dummyFp32, dummyFp32, dummyFp32};
    Run(Stage::GDN_PREPARE, q, prepIn, prepOut,
        {{"chunk_size", chunk}, {"allow_neg_eigval", false}, {"use_exp2", false},
         {"use_qk_l2norm", false}, {"use_gate_in_kernel", false},
         {"use_beta_sigmoid", false}, {"output_a", disableRecompute}},
        LaunchGdnPrepareFp32);
    // Release dead Stage-1 inputs back to the same-stream allocator before Stage-2 allocates h and vNew.
    prepIn.clear();
    prepOut.clear();
    gh.reset();
    bh.reset();
    if (seqMajor) {
        vh.reset();
    }

    const int64_t seqCount = cu.has_value() ? static_cast<int64_t>(cu->size() - 1) : b;
    auto h = EmptyLike(q, {b, chunks, hv, GDN_HEAD_DIM, GDN_HEAD_DIM});
    auto vNew = EmptyLike(q, {b, hv, t, GDN_HEAD_DIM});
    auto finalState = outputFinal
        ? EmptyLike(q, {seqCount, hv, GDN_HEAD_DIM, GDN_HEAD_DIM}, at::kFloat)
        : dummyFp32;
    Tensors hIn{kh, w, u, gc, Tensor{}, Tensor{}, cuTensor, indexTensor};
    Tensors hOut{h, vNew, finalState};
    std::vector<int64_t> counts;
    if (cu.has_value()) {
        for (size_t i = 1; i < cu->size(); ++i) {
            counts.push_back(((*cu)[i] - (*cu)[i - 1] + chunk - 1) / chunk);
        }
    }
    Run(Stage::FWD_H, q, hIn, hOut,
        {{"output_final_state", outputFinal}, {"chunk_size", chunk}, {"save_new_value", true},
         {"use_exp2", false}, {"state_v_first", false}, {"logical_batch", b},
         {"logical_seqlen", t}, {"logical_k_heads", hk}, {"logical_v_heads", hv},
         {"logical_k_dim", GDN_HEAD_DIM}, {"logical_v_dim", GDN_HEAD_DIM},
         {"seq_chunk_counts", counts}, {"layout", "BNSD"}},
        LaunchFwdH);
    // Release dead w and u before allocating oOut so oOut reuses their HBM blocks.
    hIn.clear();
    hOut.clear();
    w.reset();
    u.reset();

    // ChunkFwdO writes BSND [B, T, HV, 128] directly on-chip (matching fla_npu public output contract).
    auto oOut = EmptyLike(q, {b, t, hv, GDN_HEAD_DIM});
    Tensors oIn{qh, kh, vNew, h, gc, cuTensor, indexTensor};
    Tensors oOutVec{oOut};
    Run(Stage::FWD_O, q, oIn, oOutVec,
        {{"scale", scale}, {"chunk_size", chunk}, {"use_exp2", false},
         {"state_v_first", false}, {"output_layout", "BSND_A2_FUSED"}},
        LaunchFwdO);
    oIn.clear();
    oOutVec.clear();
    vNew.reset();
    if (!returnStates) {
        h.reset();
    }
    if (seqMajor) {
        qh.reset();
        kh.reset();
    }

    Tensor oPublic = rank3 ? oOut.squeeze(0) : oOut;
    OptionalTensor final = outputFinal ? OptionalTensor(finalState) : c10::nullopt;
    OptionalTensor gcOut = disableRecompute
        ? OptionalTensor(rank3 ? gc.transpose(1, 2).contiguous().squeeze(0) : gc.transpose(1, 2).contiguous())
        : c10::nullopt;
    OptionalTensor aOut = disableRecompute ? OptionalTensor(rank3 ? a.squeeze(0) : a) : c10::nullopt;
    OptionalTensor hOutPublic = returnStates ? OptionalTensor(h) : c10::nullopt;
    OptionalTensor qOut = disableRecompute ? OptionalTensor(q) : c10::nullopt;
    OptionalTensor kOut = disableRecompute ? OptionalTensor(k) : c10::nullopt;
    return {oPublic, final, gcOut, aOut, c10::nullopt, hOutPublic,
            qOut, kOut, c10::nullopt, c10::nullopt};
}

} // namespace

extern "C" void GdnDirectClearCacheBridge()
{
    ClearCache();
}

extern "C" void GdnForwardDirectBridge(
    const Tensor *q, const Tensor *k, const Tensor *v, const Tensor *g,
    const Tensor *beta, const Tensor *initial, bool outputFinal, int64_t chunk,
    bool hasCu, const int64_t *cuData, size_t cuSize,
    bool hasIndices, const int64_t *indexData, size_t indexSize,
    double scale, bool useExp2, bool useNorm, bool useBetaSigmoid, bool allowNeg,
    bool disableRecompute, bool returnStates, bool stateVFirst, const char *layout,
    Tensor *outputs, bool *defined)
{
    TORCH_CHECK(q != nullptr && k != nullptr && v != nullptr && g != nullptr &&
                beta != nullptr && layout != nullptr && outputs != nullptr && defined != nullptr,
                "GdnForwardDirectBridge received null pointer argument");
    TORCH_CHECK(cuSize == 0 || cuData != nullptr,
                "GdnForwardDirectBridge: cuData is null for non-zero cuSize");
    TORCH_CHECK(indexSize == 0 || indexData != nullptr,
                "GdnForwardDirectBridge: indexData is null for non-zero indexSize");
    TORCH_CHECK(!hasCu || cuSize > 0, "cu_seqlens cannot be empty");
    TORCH_CHECK(!hasIndices || indexSize > 0, "chunk_indices cannot be empty");

    OptionalInts cu = hasCu ? OptionalInts(c10::ArrayRef<int64_t>(cuData, cuSize)) : c10::nullopt;
    OptionalInts indices = hasIndices ? OptionalInts(c10::ArrayRef<int64_t>(indexData, indexSize)) : c10::nullopt;
    OptionalTensor initialTensor = (initial != nullptr) ? OptionalTensor(*initial) : c10::nullopt;
    auto result = Direct(*q, *k, *v, *g, *beta, initialTensor, outputFinal, chunk,
                         cu, indices, scale, useExp2, useNorm, useBetaSigmoid, allowNeg,
                         disableRecompute, returnStates, stateVFirst, std::string(layout));
    size_t slot = 0;
    outputs[slot] = std::get<0>(result);
    defined[slot] = true;
    ++slot;
    auto store = [&](const OptionalTensor &value) {
        defined[slot] = value.has_value();
        if (value) {
            outputs[slot] = *value;
        }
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
