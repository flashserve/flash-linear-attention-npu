/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "direct_launch.h"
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
