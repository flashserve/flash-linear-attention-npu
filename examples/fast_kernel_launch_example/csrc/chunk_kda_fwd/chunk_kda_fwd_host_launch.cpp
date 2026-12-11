/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "chunk_kda_fwd_host_launch.h"

#if defined(DIRECT_HOST_TILING)
#include "acl/acl.h"
#include "tiling/context/context_builder.h"
#include "platform/platform_ascendc.h"
#include <stdexcept>

namespace optiling {
ge::graphStatus Tiling4ChunkKdaFwd(gert::TilingContext *);
ge::graphStatus Tiling4ChunkKdaFwdPrepare(gert::TilingContext *);
ge::graphStatus Tiling4ChunkKdaFwdFinalize(gert::TilingContext *);
ge::graphStatus Tiling4ChunkFwdH(gert::TilingContext *);
}

namespace ascend_ops::NativeLaunch {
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
RawPlan TileHost(const char *name,
                 const Metadata &inputs, const Metadata &outputs,
                 const std::vector<Attribute> &attributes, size_t capacity)
{
    // Reuse the original tilers, including their validation and workspace rules.
    uint32_t (*function)(gert::TilingContext *) = nullptr;
    if (std::strcmp(name, "ChunkKdaFwd") == 0) function = optiling::Tiling4ChunkKdaFwd;
    else if (std::strcmp(name, "ChunkKdaFwdPrepare") == 0) function = optiling::Tiling4ChunkKdaFwdPrepare;
    else if (std::strcmp(name, "ChunkKdaFwdFinalize") == 0) function = optiling::Tiling4ChunkKdaFwdFinalize;
    else if (std::strcmp(name, "ChunkFwdH") == 0) function = optiling::Tiling4ChunkFwdH;
    else throw std::runtime_error("unknown KDA forward dependency");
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
} // namespace ascend_ops::NativeLaunch
#else

namespace ascend_ops::NativeLaunch::detail {
template <int Gate>
void LaunchKdaFwdInstance(const LaunchArguments &);
}

// The same source is compiled for registration and private dtype instances.
#if defined(DIRECT_KERNEL_INSTANCE)
#undef TORCH_MODE
#include "chunk_kda_fwd_kernel_entry.h"
#include <cstdint>
struct alignas(8) ChunkKdaFwdTilingData {
#define TILING_DATA_FIELD_DEF(Type, name) Type name
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_host/chunk_kda_fwd_tiling_fields.def"
#undef TILING_DATA_FIELD_DEF
};
#define DTYPE_Q bfloat16_t
#define DTYPE_BETA DIRECT_GATE_TYPE
#define DTYPE_G DIRECT_GATE_TYPE
#define DTYPE_A_LOG DIRECT_GATE_TYPE
#undef TILING_KEY_VAR
#define TILING_KEY_VAR 2UL
#undef TILING_KEY_IS
#define TILING_KEY_IS(key) ((key) == 2)
#if defined(__NPU_ARCH__)
#define chunk_kda_fwd __mix__(1, 2) __schedmode__(1) DIRECT_KERNEL_NAME
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd.cpp"
#undef chunk_kda_fwd
#else
extern "C" __global__ __mix__(1, 2) __schedmode__(1) __aicore__ void DIRECT_KERNEL_NAME(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR initial_state,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR attn_out,
    GM_ADDR final_state, GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk,
    GM_ADDR w, GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR v_new, GM_ADDR h,
    GM_ADDR qg_scaled, GM_ADDR u_seed, GM_ADDR workspace, GM_ADDR tiling) {}
#endif
#undef GetUserWorkspace

namespace ascend_ops::NativeLaunch::detail {
template <>
void LaunchKdaFwdInstance<DIRECT_GATE_CODE>(const LaunchArguments &a)
{
    if (a.key == 2) {
        DIRECT_KERNEL_NAME<<<a.blocks, nullptr, a.stream>>>(
        a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3], a.pointers[4],
        a.pointers[5], a.pointers[6], a.pointers[7], a.pointers[8], a.pointers[9],
        a.pointers[10], a.pointers[11], a.pointers[12], a.pointers[13], a.pointers[14],
        a.pointers[15], a.pointers[16], a.pointers[17], a.pointers[18], a.pointers[19],
        a.pointers[20], a.pointers[21], a.pointers[22], a.pointers[23], a.pointers[24]);
        return;
    }
    throw std::runtime_error("KdaFwd: unsupported production TilingKey");
}
}
#else
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <unordered_map>
#include <memory>
#include <mutex>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace ascend_ops::NativeLaunch {
using Tensors = std::vector<at::Tensor>;

void ValidateKdaForward(const OptionalTensors &inputs, const std::string &layout, int64_t chunkSize)
{
    TORCH_CHECK(inputs.size() >= 5, "chunk_kda_fwd: expected q, k, v, g, beta");
    auto tensor = [&](size_t index) {
        c10::optional<at::Tensor> value = inputs[index];
        TORCH_CHECK(value.has_value(), "chunk_kda_fwd: required input[", index, "] is absent");
        return *value;
    };
    const auto q = tensor(0), k = tensor(1), v = tensor(2);
    TORCH_CHECK(chunkSize == 64, "chunk_kda_fwd: chunk_size must be 64, got ", chunkSize);
    const bool packed = layout == "TND" || layout == "NTD";
    const int64_t rank = packed ? 3 : 4;
    TORCH_CHECK(q.dim() == rank && k.dim() == rank && v.dim() == rank,
                "chunk_kda_fwd: q/k/v rank must be ", rank, " for layout ", layout);
    for (const auto &value : {q, k, v}) {
        TORCH_CHECK(value.scalar_type() == at::kBFloat16,
                    "chunk_kda_fwd: q/k/v must be BF16, got ", value.scalar_type());
        TORCH_CHECK(value.size(-1) == 128,
                    "chunk_kda_fwd: K/V must be 128, got ", value.size(-1));
    }
    const int64_t axis = packed ? (layout == "TND" ? 1 : 0) : (layout == "BSND" ? 2 : 1);
    const auto hk = q.size(axis), hv = v.size(axis);
    TORCH_CHECK(hk > 0 && hv >= hk && hv % hk == 0 && hv / hk <= 16,
                "chunk_kda_fwd: HV/HK must be an integer in [1,16], got HK=", hk, ", HV=", hv);
    for (size_t index : {3UL, 4UL}) {
        const auto type = tensor(index).scalar_type();
        TORCH_CHECK(type == at::kBFloat16 || type == at::kFloat,
                    "chunk_kda_fwd: g/beta must be BF16 or FP32, got ", type);
    }
}

Metadata Describe(const Tensors &tensors)
{
    Metadata result;
    for (const auto &tensor : tensors) {
        if (!tensor.defined()) {
            result.push_back({false, false, TensorType::Bf16, {}, nullptr});
            continue;
        }
        TORCH_CHECK(tensor.is_contiguous(), "direct-launch tensors must be contiguous");
        TensorType dtype;
        switch (tensor.scalar_type()) {
            case at::kBFloat16: dtype = TensorType::Bf16; break;
            case at::kFloat: dtype = TensorType::Float; break;
            case at::kLong: dtype = TensorType::Int64; break;
            case at::kInt: dtype = TensorType::Int32; break;
            default: TORCH_CHECK(false, "unsupported direct-launch dtype");
        }
        result.push_back({true, tensor.device().is_cpu(), dtype, tensor.sizes().vec(), tensor.data_ptr()});
    }
    return result;
}

uint8_t *Pointer(const at::Tensor &tensor)
{
    return tensor.defined() && tensor.numel() ? static_cast<uint8_t *>(tensor.data_ptr()) : nullptr;
}

struct PreparedPlan {
    RawPlan raw;
    at::Tensor hostTiling, deviceTiling;
    Tensors hostMetadata, deviceMetadata;
};

struct PlanCache {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<PreparedPlan>> plans;
};
PlanCache &GetPlanCache()
{
    static PlanCache cache;
    return cache;
}
void ClearPlanCache()
{
    auto &cache = GetPlanCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.plans.clear();
}

std::shared_ptr<PreparedPlan> CachedPlan(const char *name, const at::Tensor &like, void *stream,
                   const Tensors &inputTensors, const Metadata &inputs, const Metadata &outputs,
                   const std::vector<Attribute> &attributes)
{
    // Cache immutable tiling and metadata snapshots, never caller device storage.
    // Include CPU metadata contents: equal shapes can describe different sequences.
    std::string key;
    auto append = [&](const auto &value) {
        key.append(reinterpret_cast<const char *>(&value), sizeof(value));
    };
    auto text = [&](const char *value) {
        const size_t size = std::strlen(value);
        append(size);
        key.append(value, size);
    };
    text(name);
    append(like.device().index());
    append(stream);
    for (const auto *list : {&inputs, &outputs}) {
        append(list->size());
        for (const auto &tensor : *list) {
            append(tensor.defined);
            if (!tensor.defined) continue;
            append(tensor.cpu);
            append(tensor.dtype);
            append(tensor.shape.size());
            size_t elements = 1;
            for (auto dim : tensor.shape) { append(dim); elements *= dim; }
            if (tensor.cpu) {
                const size_t width = tensor.dtype == TensorType::Int64 ? 8 :
                    tensor.dtype == TensorType::Bf16 ? 2 : 4;
                if (elements) key.append(static_cast<const char *>(tensor.data), elements * width);
            }
        }
    }
    append(attributes.size());
    for (const auto &attribute : attributes) {
        text(attribute.first);
        append(attribute.second.index());
        std::visit([&](const auto &value) {
            using Value = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<Value, const char *>) {
                text(value);
            } else if constexpr (std::is_same_v<Value, std::vector<int64_t>>) {
                append(value.size());
                for (auto item : value) append(item);
            } else {
                append(value);
            }
        }, attribute.second);
    }
    auto &cache = GetPlanCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto &plans = cache.plans;
    auto found = plans.find(key);
    if (found != plans.end()) return found->second;
    auto plan = std::make_shared<PreparedPlan>();
    plan->raw = TileHost(name, inputs, outputs, attributes, 65536);
    plan->hostTiling = at::empty({static_cast<int64_t>((plan->raw.data.size() + 31) / 32 * 32)},
        at::TensorOptions().dtype(at::kByte).device(at::kCPU).pinned_memory(true));
    std::memcpy(plan->hostTiling.data_ptr(), plan->raw.data.data(), plan->raw.data.size());
    plan->deviceTiling = plan->hostTiling.to(like.device(), at::kByte, true, true);
    plan->hostMetadata.resize(inputs.size());
    plan->deviceMetadata.resize(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (!inputs[i].defined || !inputs[i].cpu) continue;
        // Snapshot metadata values; callers may mutate the original CPU Tensor.
        plan->hostMetadata[i] = inputTensors[i].to(at::kLong).clone().pin_memory();
        plan->deviceMetadata[i] = plan->hostMetadata[i].to(like.device(), at::kLong, true, true);
    }
    if (plans.size() >= 128) plans.clear();
    plans.emplace(std::move(key), plan);
    return plan;
}

void Run(const char *name, const OptionalTensors &inputList, at::TensorList outputList,
         const std::vector<Attribute> &attributes, LaunchFunction launch)
{
    Tensors inputs, outputs(outputList.begin(), outputList.end());
    for (const auto &entry : inputList) {
        c10::optional<at::Tensor> input = entry;
        inputs.push_back(input.value_or(at::Tensor{}));
    }
    TORCH_CHECK(!inputs.empty() && inputs[0].defined() && inputs[0].scalar_type() == at::kBFloat16,
                "direct launch requires a BF16 primary input");
    const auto &like = inputs[0];
    c10::OptionalDeviceGuard guard(like.device());
    for (const auto &input : inputs) {
        TORCH_CHECK(!input.defined() || input.device().is_cpu() || input.device() == like.device(),
                    "direct-launch inputs must use one NPU device");
    }
    for (const auto &output : outputs) {
        TORCH_CHECK(output.device() == like.device() && output.is_contiguous(),
                    "direct-launch outputs must be contiguous on the input NPU device");
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto prepared = CachedPlan(name, like, stream, inputs, Describe(inputs), Describe(outputs), attributes);
    const auto &plan = prepared->raw;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (prepared->deviceMetadata[i].defined()) inputs[i] = prepared->deviceMetadata[i];
    }
    auto workspace = at::empty({static_cast<int64_t>(plan.workspaceBytes)}, like.options().dtype(at::kByte));
    const auto &tiling = prepared->deviceTiling;
    LaunchArguments args{plan.blocks, plan.key, stream};
    size_t position = 0;
    TORCH_CHECK(inputs.size() + outputs.size() + 2 <= 32, "too many launch arguments");
    for (const auto &input : inputs) {
        args.pointers[position] = Pointer(input);
        args.inputTypes[position] = !input.defined() ? LaunchType::Unknown :
            input.scalar_type() == at::kBFloat16 ? LaunchType::Bf16 :
            input.scalar_type() == at::kFloat ? LaunchType::Fp32 : LaunchType::Unknown;
        ++position;
    }
    for (const auto &output : outputs) args.pointers[position++] = Pointer(output);
    args.pointers[position++] = Pointer(workspace);
    args.pointers[position] = Pointer(tiling);
    // Capture every owner explicitly: RunOpApi may execute on the torch_npu
    // dispatch queue after this binding has returned to Python.
    auto call = [args, launch, inputs, outputs, workspace, prepared]() -> int {
        launch(args);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi(name, call);
}

}

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("_chunk_kda_fwd_clear_cache() -> ()", ascend_ops::NativeLaunch::ClearPlanCache);
    m.def("_chunk_kda_fwd_arch(Tensor like) -> int");
}
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("_chunk_kda_fwd_arch", [](const at::Tensor &) { return ascend_ops::NativeLaunch::CurrentArch(); });
}

namespace ascend_ops::NativeLaunch {
void LaunchKdaFwd(const LaunchArguments &a)
{
    DispatchType(a.inputTypes[4], [&](auto B) {
        detail::LaunchKdaFwdInstance<decltype(B)::value>(a);
    });
}

}

namespace ascend_ops::NativeLaunch {
void KdaFwd(const OptionalTensors &inputs, at::TensorList outputs, const std::string & layout, double scale, int64_t chunk_size, bool safe_gate, double lower_bound, bool use_gate_in_kernel, bool state_v_first, int64_t stage)
{
    ValidateKdaForward(inputs, layout, chunk_size);
    Run("ChunkKdaFwd", inputs, outputs,
        {{"layout", layout.c_str()}, {"scale", scale}, {"chunk_size", chunk_size}, {"safe_gate", safe_gate}, {"lower_bound", static_cast<float>(lower_bound)}, {"use_gate_in_kernel", use_gate_in_kernel}, {"state_v_first", state_v_first}, {"stage", stage}},
        LaunchKdaFwd);
}

}
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("_chunk_kda_fwd_direct(Tensor?[] inputs, Tensor(a!)[] outputs, str layout, float scale, int chunk_size, bool safe_gate, float lower_bound, bool use_gate_in_kernel, bool state_v_first, int stage) -> ()");
}
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("_chunk_kda_fwd_direct", ascend_ops::NativeLaunch::KdaFwd);
}
#endif
#endif
