/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace ascend_ops {
namespace ChunkKdaFwdFinalize {
// Private metadata boundary: no Torch/GE objects or std::string cross the
// distinct C++ ABIs used by PyTorch and the CANN SDK.
enum class TensorType { Bf16, Float, Int64, Int32 };
struct TensorMetadata {
    bool defined;
    bool cpu;
    TensorType dtype;
    std::vector<int64_t> shape;
    void *data;
};
using Metadata = std::vector<TensorMetadata>;
using Attribute = std::pair<const char *,
    std::variant<int64_t, bool, double, float, const char *, std::vector<int64_t>>>;
struct TilingResult {
    std::vector<uint8_t> data;
    uint32_t blocks;
    uint64_t key;
    size_t workspaceBytes;
};
TilingResult CalcTilingParams(const char *name, const Metadata &inputs, const Metadata &outputs,
                 const std::vector<Attribute> &attributes, size_t capacity);
}
} // namespace ascend_ops

#if defined(DIRECT_HOST_TILING)
#include "acl/acl.h"
#include "tiling/context/context_builder.h"
#include "platform/platform_ascendc.h"

namespace optiling {
ge::graphStatus Tiling4ChunkKdaFwdFinalize(gert::TilingContext *);
}

namespace ascend_ops {
namespace ChunkKdaFwdFinalize {
static ge::DataType ToGeDataType(const TensorMetadata &tensor)
{
    switch (tensor.dtype) {
        case TensorType::Bf16: return ge::DT_BF16;
        case TensorType::Float: return ge::DT_FLOAT;
        case TensorType::Int64: return ge::DT_INT64;
        case TensorType::Int32: return ge::DT_INT32;
        default: throw std::runtime_error("unsupported direct-launch dtype");
    }
}
static gert::StorageShape ToStorageShape(const TensorMetadata &tensor)
{
    gert::StorageShape result;
    for (int64_t dim : tensor.shape) {
        result.MutableOriginShape().AppendDim(dim);
        result.MutableStorageShape().AppendDim(dim);
    }
    return result;
}
// Isolate SDK graph headers from the GE headers bundled with torch_npu.
TilingResult CalcTilingParams(const char *name,
                 const Metadata &inputs, const Metadata &outputs,
                 const std::vector<Attribute> &attributes, size_t capacity)
{
    // Reuse the original tilers, including their validation and workspace rules.
    auto function = optiling::Tiling4ChunkKdaFwdFinalize;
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
            builder.AddInputTd(physical++, ToGeDataType(tensor), ge::FORMAT_ND,
                ge::FORMAT_ND, ToStorageShape(tensor), tensor.data);
        } else {
            builder.AddInputTd(physical++, ToGeDataType(tensor), ge::FORMAT_ND, ge::FORMAT_ND, ToStorageShape(tensor));
        }
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        builder.AddOutputTd(i, ToGeDataType(outputs[i]), ge::FORMAT_ND, ge::FORMAT_ND, ToStorageShape(outputs[i]));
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
        holder->MutableComputeNodeInfo()->MutableOutputTdInfo(i)->SetDataType(ToGeDataType(outputs[i]));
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
}
} // namespace ascend_ops
#else
#include <Python.h>
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#include "ascendc/host_api/tiling/template_argument.h"
#include "kernel_operator.h"

#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_tiling_key.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_struct.h"
#if defined(__NPU_ARCH__)
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_kernel.h"
#endif

using namespace KdaFinalize;

namespace ascend_ops {
namespace ChunkKdaFwdFinalize {

#if !defined(DIRECT_KERNEL_INSTANCE)
using OptionalTensors = c10::List<c10::optional<at::Tensor>>;
using Tensors = std::vector<at::Tensor>;
using LaunchFunction = void (*)(uint32_t, uint64_t, void *, uint8_t *const *, const void *, size_t, const uint8_t *);
void RegisterCacheCleanup();

Metadata GetTensorMetadata(const Tensors &tensors)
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

uint8_t *GetTensorPointer(const at::Tensor &tensor)
{
    return tensor.defined() && tensor.numel() ? static_cast<uint8_t *>(tensor.data_ptr()) : nullptr;
}

struct CachedTiling {
    TilingResult raw;
    at::Tensor hostTiling, deviceTiling;
    Tensors hostMetadata, deviceMetadata;
};

struct TilingCache {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<CachedTiling>> plans;
};
TilingCache &GetTilingCache()
{
    static TilingCache cache;
    return cache;
}
void ClearTilingCache()
{
    auto &cache = GetTilingCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.plans.clear();
}

std::shared_ptr<CachedTiling> GetCachedTiling(const char *name, const at::Tensor &like, void *stream,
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
    auto &cache = GetTilingCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto &plans = cache.plans;
    auto found = plans.find(key);
    if (found != plans.end()) return found->second;
    auto plan = std::make_shared<CachedTiling>();
    plan->raw = CalcTilingParams(name, inputs, outputs, attributes, 65536);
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

void RunKernel(const char *name, const OptionalTensors &inputList, at::TensorList outputList,
         const std::vector<Attribute> &attributes, LaunchFunction launch)
{
    RegisterCacheCleanup();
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
    auto prepared = GetCachedTiling(name, like, stream, inputs, GetTensorMetadata(inputs), GetTensorMetadata(outputs), attributes);
    const auto &plan = prepared->raw;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (prepared->deviceMetadata[i].defined()) inputs[i] = prepared->deviceMetadata[i];
    }
    auto workspace = at::empty({static_cast<int64_t>(plan.workspaceBytes)}, like.options().dtype(at::kByte));
    const auto &tiling = prepared->deviceTiling;
    std::array<uint8_t *, 32> pointers{};
    std::array<uint8_t, 32> inputTypes{};
    size_t position = 0;
    TORCH_CHECK(inputs.size() + outputs.size() + 2 <= 32, "too many launch arguments");
    for (const auto &input : inputs) {
        pointers[position] = GetTensorPointer(input);
        inputTypes[position] = !input.defined() ? 0 :
            input.scalar_type() == at::kBFloat16 ? 10 :
            input.scalar_type() == at::kFloat ? 30 : 0;
        ++position;
    }
    for (const auto &output : outputs) pointers[position++] = GetTensorPointer(output);
    pointers[position++] = GetTensorPointer(workspace);
    pointers[position] = GetTensorPointer(tiling);
    // Own all buffers until the torch_npu dispatch queue has submitted the launch.
    auto call = [blocks = plan.blocks, key = plan.key, stream, launch, pointers, inputTypes,
                 inputs, outputs, workspace, prepared]() -> int {
        launch(blocks, key, stream, pointers.data(), prepared->raw.data.data(),
               prepared->raw.data.size(), inputTypes.data());
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi(name, call);
}


// Keep the original Python atexit ordering without adding a package wrapper.
// Register on the first NPU call, after torch_npu has installed its exit hooks.
void RegisterCacheCleanup()
{
    static std::atomic<bool> installed{false};
    if (installed.load(std::memory_order_acquire)) return;
    const auto gil = PyGILState_Ensure();
    if (installed.load(std::memory_order_relaxed)) {
        PyGILState_Release(gil);
        return;
    }
    static PyMethodDef method = {"_clear_chunk_kda_fwd_finalize_cache", [](PyObject *, PyObject *) -> PyObject * {
        try {
            ClearTilingCache();
        } catch (const std::exception &error) {
            PyErr_SetString(PyExc_RuntimeError, error.what());
            return nullptr;
        }
        Py_RETURN_NONE;
    }, METH_NOARGS, nullptr};
    auto *module = PyImport_ImportModule("atexit");
    auto *callback = PyCFunction_NewEx(&method, nullptr, nullptr);
    auto *registered = module && callback ? PyObject_CallMethod(module, "register", "O", callback) : nullptr;
    const bool success = registered != nullptr;
    Py_XDECREF(registered);
    Py_XDECREF(callback);
    Py_XDECREF(module);
    if (success) installed.store(true, std::memory_order_release);
    if (!success) PyErr_Clear();
    PyGILState_Release(gil);
    TORCH_CHECK(success, "chunk_kda_fwd_finalize: cannot register cache cleanup before NPU shutdown");
}
#endif

template <int First, int... Rest, class Function>
bool SelectTilingKey(Function &&function)
{
    if (function(std::integral_constant<int, First>{})) return true;
    if constexpr (sizeof...(Rest)) return SelectTilingKey<Rest...>(function);
    return false;
}

template <bool USE_AIV_INPUT_MOVER>
__global__ __mix__(1, USE_AIV_INPUT_MOVER ? 2 : 0) __schedmode__(1) __aicore__ void chunk_kda_fwd_finalize_kernel(
    GM_ADDR qg_scaled, GM_ADDR aqk, GM_ADDR v_new, GM_ADDR h,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR attn_out,
    GM_ADDR workspace, const KdaFinalize::ChunkKdaFwdFinalizeTilingData tilingData)
{
#if defined(__NPU_ARCH__)
    KdaFinalize::FinalizeArgs args{};
    args.qgScaled = qg_scaled;
    args.aqk = aqk;
    args.vNew = v_new;
    args.h = h;
    args.cuSeqlens = cu_seqlens;
    args.chunkIndices = chunk_indices;
    args.attnOut = attn_out;
    (void)workspace;
    args.tiling.batch = static_cast<uint32_t>(tilingData.batch);
    args.tiling.seqNum = static_cast<uint32_t>(tilingData.seqNum);
    args.tiling.seqLen = static_cast<uint32_t>(tilingData.seqLen);
    args.tiling.valueHeadNum = static_cast<uint32_t>(tilingData.valueHeadNum);
    args.tiling.totalChunks = static_cast<uint32_t>(tilingData.totalChunks);
    args.tiling.usedCoreNum = static_cast<uint32_t>(tilingData.usedCoreNum);
    args.tiling.headsPerPartition = static_cast<uint32_t>(tilingData.headsPerPartition);
    args.tiling.isVarLen = tilingData.isVarLen;
    args.tiling.outputSequenceMajor = tilingData.outputSequenceMajor;
    args.tiling.stateVFirst = tilingData.stateVFirst;

    constexpr bool kUseAivInputMover =
#if __NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201
        USE_AIV_INPUT_MOVER;
#else
        false;
#endif
    KdaFinalize::DispatchFinalize<kUseAivInputMover>(args);
#endif
}

void LaunchChunkKdaFwdFinalize(uint32_t blocks, uint64_t key, void *stream, uint8_t *const *pointers,
    const void *tiling, size_t tilingBytes, const uint8_t *)
{
    using namespace KdaFinalize;
    KdaFinalize::ChunkKdaFwdFinalizeTilingData tilingData;
    if (tilingBytes < sizeof(tilingData)) throw std::runtime_error("invalid Host tiling size");
    std::memcpy(&tilingData, tiling, sizeof(tilingData));
    bool launched = SelectTilingKey<0, 1>([&](auto MOVER) {
        if (key != GET_TPL_TILING_KEY(decltype(MOVER)::value)) return false;
        chunk_kda_fwd_finalize_kernel<decltype(MOVER)::value><<<blocks, nullptr, stream>>>(
        pointers[0], pointers[1], pointers[2], pointers[3], pointers[4],
        pointers[5], pointers[6], pointers[7], tilingData);
        return true;
    });
    if (launched) return;
    throw std::runtime_error("KdaFwdFinalize: unsupported production TilingKey");
}
void RunChunkKdaFwdFinalizeKernel(const c10::List<c10::optional<at::Tensor>> &inputs, at::TensorList outputs, const std::string & output_layout, bool state_v_first)
{
    RunKernel("ChunkKdaFwdFinalize", inputs, outputs,
        {{"output_layout", output_layout.c_str()}, {"state_v_first", state_v_first}},
        LaunchChunkKdaFwdFinalize);
}

} // namespace ChunkKdaFwdFinalize
} // namespace ascend_ops

#endif // DIRECT_HOST_TILING
