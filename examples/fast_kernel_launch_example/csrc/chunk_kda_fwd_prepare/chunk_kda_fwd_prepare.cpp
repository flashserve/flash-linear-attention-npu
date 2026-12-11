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
namespace ChunkKdaFwdPrepare {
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
ge::graphStatus Tiling4ChunkKdaFwdPrepare(gert::TilingContext *);
}

namespace ascend_ops {
namespace ChunkKdaFwdPrepare {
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
    auto function = optiling::Tiling4ChunkKdaFwdPrepare;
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
#if !defined(DIRECT_KERNEL_INSTANCE)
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
#else
#include "ascendc/host_api/tiling/template_argument.h"
#include "kernel_operator.h"
#endif

#if defined(DIRECT_KERNEL_INSTANCE)
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_struct.h"
#if defined(CHUNK_KDA_PREPARE_RUNTIME_KEYS)
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_runtime_key.h"
#if defined(__NPU_ARCH__)
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_vector.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/arch22/chunk_kda_fwd_prepare_cube.h"
#endif
#else
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_tiling_key.h"
#if defined(__NPU_ARCH__)
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_kernel.h"
#endif
#endif

using namespace KdaPrepare;
#endif

namespace ascend_ops {
namespace ChunkKdaFwdPrepare {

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
    static PyMethodDef method = {"_clear_chunk_kda_fwd_prepare_cache", [](PyObject *, PyObject *) -> PyObject * {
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
    TORCH_CHECK(success, "chunk_kda_fwd_prepare: cannot register cache cleanup before NPU shutdown");
}
#endif

template <int First, int... Rest, class Function>
bool SelectTilingKey(Function &&function)
{
    if (function(std::integral_constant<int, First>{})) return true;
    if constexpr (sizeof...(Rest)) return SelectTilingKey<Rest...>(function);
    return false;
}

template <int Gate, int Beta>
void LaunchChunkKdaFwdPrepare(uint32_t blocks, uint64_t key, void *stream, uint8_t *const *pointers,
    const void *tiling, size_t tilingBytes);

#if defined(DIRECT_KERNEL_INSTANCE)
#if defined(CHUNK_KDA_PREPARE_RUNTIME_KEYS)
template <typename GateT, typename BetaT, uint32_t NORM_MODE, uint32_t GATE_MODE>
#else
template <int D_T_GATE, int D_T_BETA, uint32_t NORM_MODE,
          uint32_t BETA_MODE, uint32_t GATE_MODE,
          bool USE_EXP2, bool SAFE_GATE, uint32_t OUTPUT_MODE>
#endif
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_kda_fwd_prepare_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk, GM_ADDR w, GM_ADDR u, GM_ADDR qg,
    GM_ADDR kg, GM_ADDR qg_scaled, GM_ADDR q_hat, GM_ADDR k_hat,
    GM_ADDR q_rstd, GM_ADDR k_rstd, GM_ADDR beta_eff, GM_ADDR workspace,
    const KdaPrepare::ChunkKdaFwdPrepareTilingData tilingData)
{
#if defined(__NPU_ARCH__)
    AscendC::SetSysWorkspaceForce(workspace);
#if __NPU_ARCH__ == 9201
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif

    KdaPrepare::PrepareKernelArgs args{};
    args.q = q;
    args.k = k;
    args.v = v;
    args.rawGate = g;
    args.beta = beta;
    args.aLog = a_log;
    args.dtBias = dt_bias;
    args.cuSeqlens = cu_seqlens;
    args.chunkIndices = chunk_indices;
    args.gk = gk;
    args.aqk = aqk;
    args.akk = akk;
    args.w = w;
    args.u = u;
    args.qg = qg;
    args.kg = kg;
    args.qgScaled = qg_scaled;
    args.qHat = q_hat;
    args.kHat = k_hat;
    args.qRstd = q_rstd;
    args.kRstd = k_rstd;
    args.betaEff = beta_eff;
    args.workspace = AscendC::GetUserWorkspace(workspace);
    if (args.workspace == nullptr) {
        return;
    }
    args.tiling.batch = static_cast<uint32_t>(tilingData.batch);
    args.tiling.seqNum = static_cast<uint32_t>(tilingData.seqNum);
    args.tiling.seqLen = static_cast<uint32_t>(tilingData.seqLen);
    args.tiling.qkHeadNum = static_cast<uint32_t>(tilingData.qkHeadNum);
    args.tiling.valueHeadNum =
        static_cast<uint32_t>(tilingData.valueHeadNum);
    args.tiling.totalChunks = static_cast<uint32_t>(tilingData.totalChunks);
    args.tiling.usedCoreNum = static_cast<uint32_t>(tilingData.usedCoreNum);
    args.tiling.headsPerPartition =
        static_cast<uint32_t>(tilingData.headsPerPartition);
    args.tiling.epsilon = tilingData.epsilon;
    args.tiling.lowerBound = tilingData.lowerBound;
    args.tiling.scale = tilingData.scale;
    args.tiling.isVarLen = tilingData.isVarLen;
    args.tiling.inputSequenceMajor = tilingData.inputSequenceMajor;
    args.tiling.hasDtBias = tilingData.hasDtBias;
    args.tiling.normMode = tilingData.normMode;
    args.tiling.betaMode = tilingData.betaMode;
    args.tiling.gateMode = tilingData.gateMode;
    args.tiling.outputMode = tilingData.outputMode;
    args.tiling.pipelineVariant = tilingData.pipelineVariant;
    args.tiling.useExp2 = tilingData.useExp2;

#if defined(CHUNK_KDA_PREPARE_RUNTIME_KEYS)
    static_assert(NORM_MODE <= 1 && GATE_MODE <= 2);
    KdaPrepare::Arch22::Run<NORM_MODE, GATE_MODE, GateT, BetaT>(args);
#else
    using Policy = KdaPrepare::PrepareCompilePolicy<
        static_cast<KdaPrepare::QkNormMode>(NORM_MODE),
        static_cast<KdaPrepare::BetaMode>(BETA_MODE),
        static_cast<KdaPrepare::GateMode>(GATE_MODE), USE_EXP2, SAFE_GATE,
        static_cast<KdaPrepare::OutputMode>(OUTPUT_MODE)>;
    using GateT = typename KdaPrepare::PrepareStorageType<D_T_GATE>::type;
    using BetaT = typename KdaPrepare::PrepareStorageType<D_T_BETA>::type;
    KdaPrepare::RunPrepare<GateT, BetaT, Policy>(args);
#endif
#endif
}

#if !defined(CHUNK_KDA_PREPARE_RUNTIME_KEYS)
template <>
void LaunchChunkKdaFwdPrepare<DIRECT_GATE_CODE, DIRECT_BETA_CODE>(uint32_t blocks, uint64_t key, void *stream, uint8_t *const *pointers,
    const void *tiling, size_t tilingBytes)
{
    using namespace KdaPrepare;
    KdaPrepare::ChunkKdaFwdPrepareTilingData tilingData;
    if (tilingBytes < sizeof(tilingData)) throw std::runtime_error("invalid Host tiling size");
    std::memcpy(&tilingData, tiling, sizeof(tilingData));
    bool launched = SelectTilingKey<0, 1, 2>([&](auto GATE) {
        return SelectTilingKey<0, 1>([&](auto SAFE) {
            return SelectTilingKey<2, 3>([&](auto OUTPUT) {
                if (key != GET_TPL_TILING_KEY(DIRECT_GATE_CODE, DIRECT_BETA_CODE, 0, 0, decltype(GATE)::value, true, decltype(SAFE)::value, decltype(OUTPUT)::value)) return false;
                chunk_kda_fwd_prepare_kernel<DIRECT_GATE_CODE, DIRECT_BETA_CODE, 0, 0, decltype(GATE)::value, true, decltype(SAFE)::value, decltype(OUTPUT)::value><<<blocks, nullptr, stream>>>(
                    pointers[0], pointers[1], pointers[2], pointers[3],
                    pointers[4], pointers[5], pointers[6], pointers[7],
                    pointers[8], pointers[9], pointers[10], pointers[11],
                    pointers[12], pointers[13], pointers[14], pointers[15],
                    pointers[16], pointers[17], pointers[18], pointers[19],
                    pointers[20], pointers[21], pointers[22], tilingData);
                return true;
            });
        });
    });
    if (launched) return;
    throw std::runtime_error("KdaFwdPrepare: unsupported production TilingKey");
}
#else
template <>
void LaunchChunkKdaFwdPrepare<DIRECT_GATE_CODE, DIRECT_BETA_CODE>(uint32_t blocks, uint64_t key, void *stream, uint8_t *const *pointers,
    const void *tiling, size_t tilingBytes)
{
    using namespace KdaPrepare::RuntimeKey;
    KdaPrepare::ChunkKdaFwdPrepareTilingData tilingData;
    if (tilingBytes < sizeof(tilingData)) throw std::runtime_error("invalid Host tiling size");
    std::memcpy(&tilingData, tiling, sizeof(tilingData));
    bool launched = SelectTilingKey<0, 1, 2>([&](auto GATE) {
        if (key != GET_TPL_TILING_KEY(0, decltype(GATE)::value)) return false;
        chunk_kda_fwd_prepare_kernel<DIRECT_GATE_TYPE, DIRECT_BETA_TYPE, 0, decltype(GATE)::value><<<blocks, nullptr, stream>>>(
            pointers[0], pointers[1], pointers[2], pointers[3],
            pointers[4], pointers[5], pointers[6], pointers[7],
            pointers[8], pointers[9], pointers[10], pointers[11],
            pointers[12], pointers[13], pointers[14], pointers[15],
            pointers[16], pointers[17], pointers[18], pointers[19],
            pointers[20], pointers[21], pointers[22], tilingData);
        return true;
    });
    if (launched) return;
    throw std::runtime_error("KdaFwdPrepare: unsupported production TilingKey");
}
#endif
#else
void LaunchChunkKdaFwdPrepare(uint32_t blocks, uint64_t key, void *stream, uint8_t *const *pointers,
    const void *tiling, size_t tilingBytes, const uint8_t *inputTypes)
{
    if (inputTypes[3] == 10 && inputTypes[4] == 10) {
        LaunchChunkKdaFwdPrepare<10, 10>(blocks, key, stream, pointers, tiling, tilingBytes);
        return;
    }
    if (inputTypes[3] == 10 && inputTypes[4] == 30) {
        LaunchChunkKdaFwdPrepare<10, 30>(blocks, key, stream, pointers, tiling, tilingBytes);
        return;
    }
    if (inputTypes[3] == 30 && inputTypes[4] == 10) {
        LaunchChunkKdaFwdPrepare<30, 10>(blocks, key, stream, pointers, tiling, tilingBytes);
        return;
    }
    if (inputTypes[3] == 30 && inputTypes[4] == 30) {
        LaunchChunkKdaFwdPrepare<30, 30>(blocks, key, stream, pointers, tiling, tilingBytes);
        return;
    }
    throw std::runtime_error("Prepare requires BF16 or FP32 gate/beta");
}

void RunChunkKdaFwdPrepareKernel(const c10::List<c10::optional<at::Tensor>> &inputs, at::TensorList outputs, const std::string & layout, double scale, int64_t chunk_size, double epsilon, bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel, bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, bool safe_gate, double lower_bound, bool use_exp2, int64_t output_mode)
{
    RunKernel("ChunkKdaFwdPrepare", inputs, outputs,
        {{"layout", layout.c_str()}, {"scale", static_cast<float>(scale)}, {"chunk_size", chunk_size}, {"epsilon", static_cast<float>(epsilon)}, {"use_qk_l2norm_in_kernel", use_qk_l2norm_in_kernel}, {"use_gate_in_kernel", use_gate_in_kernel}, {"use_beta_sigmoid_in_kernel", use_beta_sigmoid_in_kernel}, {"allow_neg_eigval", allow_neg_eigval}, {"safe_gate", safe_gate}, {"lower_bound", static_cast<float>(lower_bound)}, {"use_exp2", use_exp2}, {"output_mode", output_mode}},
        LaunchChunkKdaFwdPrepare);
}

#endif
} // namespace ChunkKdaFwdPrepare
} // namespace ascend_ops

#endif // DIRECT_HOST_TILING
