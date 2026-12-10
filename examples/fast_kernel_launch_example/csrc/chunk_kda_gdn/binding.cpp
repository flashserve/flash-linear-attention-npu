/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "tiling.h"
#include "launch.h"
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <unordered_map>
#include <memory>
#include <mutex>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace ascend_ops::KdaGdn {
using OptionalTensors = c10::List<c10::optional<at::Tensor>>;
using Tensors = std::vector<at::Tensor>;
using LaunchFunction = void (*)(const LaunchArguments &);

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

std::shared_ptr<PreparedPlan> CachedPlan(Stage stage, const at::Tensor &like, void *stream,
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
    append(stage);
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
    plan->raw = TileHost(stage, inputs, outputs, attributes, 65536);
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

void Run(Stage stage, const OptionalTensors &inputList, at::TensorList outputList,
         const std::vector<Attribute> &attributes, LaunchFunction launch)
{
    Tensors inputs, outputs(outputList.begin(), outputList.end());
    for (const auto &entry : inputList) {
        c10::optional<at::Tensor> input = entry;
        inputs.push_back(input.value_or(at::Tensor{}));
    }
    TORCH_CHECK(!inputs.empty() && inputs[0].defined() && inputs[0].scalar_type() == at::kBFloat16,
                "direct KDA/GDN launch requires a BF16 primary input");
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
    auto prepared = CachedPlan(stage, like, stream, inputs, Describe(inputs), Describe(outputs), attributes);
    const auto &plan = prepared->raw;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (prepared->deviceMetadata[i].defined()) inputs[i] = prepared->deviceMetadata[i];
    }
    auto workspace = at::empty({static_cast<int64_t>(plan.workspaceBytes)}, like.options().dtype(at::kByte));
    const auto &tiling = prepared->deviceTiling;
    LaunchArguments args{plan.blocks, plan.key, stream};
    size_t position = 0;
    TORCH_CHECK(inputs.size() + outputs.size() + 2 <= 32, "too many launch arguments");
    for (const auto &input : inputs) args.pointers[position++] = Pointer(input);
    for (const auto &output : outputs) args.pointers[position++] = Pointer(output);
    args.pointers[position++] = Pointer(workspace);
    args.pointers[position] = Pointer(tiling);
    // Capture every owner explicitly: RunOpApi may execute on the torch_npu
    // dispatch queue after this binding has returned to Python.
    auto call = [args, launch, inputs, outputs, workspace, prepared]() -> int {
        launch(args);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("KdaGdnDirect", call);
}

void Intra(const OptionalTensors &inputs, at::TensorList outputs, double scale, int64_t chunk_size, bool use_exp2, const std::string & layout)
{
    Run(Stage::Intra, inputs, outputs,
        {{"scale", scale}, {"chunk_size", chunk_size}, {"use_exp2", use_exp2}, {"layout", layout.c_str()}},
        LaunchIntra);
}

void FwdH(const OptionalTensors &inputs, at::TensorList outputs, bool output_final_state, int64_t chunk_size, bool save_new_value, bool use_exp2, bool state_v_first, int64_t logical_batch, int64_t logical_seqlen, int64_t logical_k_heads, int64_t logical_v_heads, int64_t logical_k_dim, int64_t logical_v_dim, at::IntArrayRef seq_chunk_counts, const std::string & layout)
{
    Run(Stage::FwdH, inputs, outputs,
        {{"output_final_state", output_final_state}, {"chunk_size", chunk_size}, {"save_new_value", save_new_value}, {"use_exp2", use_exp2}, {"state_v_first", state_v_first}, {"logical_batch", logical_batch}, {"logical_seqlen", logical_seqlen}, {"logical_k_heads", logical_k_heads}, {"logical_v_heads", logical_v_heads}, {"logical_k_dim", logical_k_dim}, {"logical_v_dim", logical_v_dim}, {"seq_chunk_counts", std::vector<int64_t>(seq_chunk_counts.begin(), seq_chunk_counts.end())}, {"layout", layout.c_str()}},
        LaunchFwdH);
}

void Dhu(const OptionalTensors &inputs, at::TensorList outputs, double scale, int64_t chunk_size, bool use_exp2, bool state_v_first, const std::string & layout)
{
    Run(Stage::Dhu, inputs, outputs,
        {{"scale", scale}, {"chunk_size", chunk_size}, {"use_exp2", use_exp2}, {"state_v_first", state_v_first}, {"layout", layout.c_str()}},
        LaunchDhu);
}

void FwdO(const OptionalTensors &inputs, at::TensorList outputs, double scale, int64_t chunk_size, bool use_exp2, bool state_v_first, const std::string & output_layout)
{
    Run(Stage::FwdO, inputs, outputs,
        {{"scale", scale}, {"chunk_size", chunk_size}, {"use_exp2", use_exp2}, {"state_v_first", state_v_first}, {"output_layout", output_layout.c_str()}},
        LaunchFwdO);
}

void KdaFwd(const OptionalTensors &inputs, at::TensorList outputs, const std::string & layout, double scale, int64_t chunk_size, bool safe_gate, double lower_bound, bool use_gate_in_kernel, bool state_v_first, int64_t stage)
{
    Run(Stage::KdaFwd, inputs, outputs,
        {{"layout", layout.c_str()}, {"scale", scale}, {"chunk_size", chunk_size}, {"safe_gate", safe_gate}, {"lower_bound", static_cast<float>(lower_bound)}, {"use_gate_in_kernel", use_gate_in_kernel}, {"state_v_first", state_v_first}, {"stage", stage}},
        inputs.get(4)->scalar_type() == at::kBFloat16 ? LaunchKdaFwdBf16 : LaunchKdaFwdFp32);
}

void KdaFwdPrepare(const OptionalTensors &inputs, at::TensorList outputs, const std::string & layout, double scale, int64_t chunk_size, double epsilon, bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel, bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, bool safe_gate, double lower_bound, bool use_exp2, int64_t output_mode)
{
    Run(Stage::KdaFwdPrepare, inputs, outputs,
        {{"layout", layout.c_str()}, {"scale", static_cast<float>(scale)}, {"chunk_size", chunk_size}, {"epsilon", static_cast<float>(epsilon)}, {"use_qk_l2norm_in_kernel", use_qk_l2norm_in_kernel}, {"use_gate_in_kernel", use_gate_in_kernel}, {"use_beta_sigmoid_in_kernel", use_beta_sigmoid_in_kernel}, {"allow_neg_eigval", allow_neg_eigval}, {"safe_gate", safe_gate}, {"lower_bound", static_cast<float>(lower_bound)}, {"use_exp2", use_exp2}, {"output_mode", output_mode}},
        inputs.get(3)->scalar_type() == at::kBFloat16 ?
            (inputs.get(4)->scalar_type() == at::kBFloat16 ? LaunchKdaFwdPrepareBf16Bf16 : LaunchKdaFwdPrepareBf16Fp32) :
            (inputs.get(4)->scalar_type() == at::kBFloat16 ? LaunchKdaFwdPrepareFp32Bf16 : LaunchKdaFwdPrepareFp32Fp32));
}

void KdaFwdFinalize(const OptionalTensors &inputs, at::TensorList outputs, const std::string & output_layout, bool state_v_first)
{
    Run(Stage::KdaFwdFinalize, inputs, outputs,
        {{"output_layout", output_layout.c_str()}, {"state_v_first", state_v_first}},
        LaunchKdaFwdFinalize);
}

void KdaBwdPrepare(const OptionalTensors &inputs, at::TensorList outputs, double scale, int64_t chunk_size, bool state_v_first, const std::string & layout)
{
    Run(Stage::KdaBwdPrepare, inputs, outputs,
        {{"scale", static_cast<float>(scale)}, {"chunk_size", chunk_size}, {"state_v_first", state_v_first}, {"layout", layout.c_str()}},
        LaunchKdaBwdPrepare);
}

void KdaBwdFinalize(const OptionalTensors &inputs, at::TensorList outputs, double scale, double lower_bound, int64_t chunk_size, bool safe_gate, bool use_gate_in_kernel, bool use_exp2, bool state_v_first, bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, const std::string & output_layout, const std::string & model_layout)
{
    Run(Stage::KdaBwdFinalize, inputs, outputs,
        {{"scale", scale}, {"lower_bound", lower_bound}, {"chunk_size", chunk_size}, {"safe_gate", safe_gate}, {"use_gate_in_kernel", use_gate_in_kernel}, {"use_exp2", use_exp2}, {"state_v_first", state_v_first}, {"use_beta_sigmoid_in_kernel", use_beta_sigmoid_in_kernel}, {"allow_neg_eigval", allow_neg_eigval}, {"output_layout", output_layout.c_str()}, {"model_layout", model_layout.c_str()}},
        inputs.get(4)->scalar_type() == at::kBFloat16 ?
            (inputs.get(5)->scalar_type() == at::kBFloat16 ? LaunchKdaBwdFinalizeBf16Bf16 : LaunchKdaBwdFinalizeBf16Fp32) :
            (inputs.get(5)->scalar_type() == at::kBFloat16 ? LaunchKdaBwdFinalizeFp32Bf16 : LaunchKdaBwdFinalizeFp32Fp32));
}

void GdnPrepare(const OptionalTensors &inputs, at::TensorList outputs, int64_t chunk_size, bool allow_neg_eigval, bool use_exp2, bool use_qk_l2norm, bool use_gate_in_kernel, bool use_beta_sigmoid, bool output_a)
{
    Run(Stage::GdnPrepare, inputs, outputs,
        {{"chunk_size", chunk_size}, {"allow_neg_eigval", allow_neg_eigval}, {"use_exp2", use_exp2}, {"use_qk_l2norm", use_qk_l2norm}, {"use_gate_in_kernel", use_gate_in_kernel}, {"use_beta_sigmoid", use_beta_sigmoid}, {"output_a", output_a}},
        inputs.get(3)->scalar_type() == at::kBFloat16 ? LaunchGdnPrepareBf16 : LaunchGdnPrepareFp32);
}

void GdnFinalize(const OptionalTensors &inputs, at::TensorList outputs, double scale, int64_t chunk_size, bool use_qk_l2norm_in_kernel, bool use_beta_sigmoid_in_kernel, bool use_gate_in_kernel, bool state_v_first, bool use_exp2, const std::string & layout)
{
    Run(Stage::GdnFinalize, inputs, outputs,
        {{"scale", scale}, {"chunk_size", chunk_size}, {"use_qk_l2norm_in_kernel", use_qk_l2norm_in_kernel}, {"use_beta_sigmoid_in_kernel", use_beta_sigmoid_in_kernel}, {"use_gate_in_kernel", use_gate_in_kernel}, {"state_v_first", state_v_first}, {"use_exp2", use_exp2}, {"layout", layout.c_str()}},
        LaunchGdnFinalize);
}

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("_chunk_clear_direct_cache() -> ()", ClearPlanCache);
    m.def("_chunk_direct_arch(Tensor like) -> int");
    m.def("_chunk_intra_direct(Tensor?[] inputs, Tensor(a!)[] outputs, float scale, int chunk_size, bool use_exp2, str layout) -> ()");
    m.def("_chunk_fwd_h_direct(Tensor?[] inputs, Tensor(a!)[] outputs, bool output_final_state, int chunk_size, bool save_new_value, bool use_exp2, bool state_v_first, int logical_batch, int logical_seqlen, int logical_k_heads, int logical_v_heads, int logical_k_dim, int logical_v_dim, int[] seq_chunk_counts, str layout) -> ()");
    m.def("_chunk_dhu_direct(Tensor?[] inputs, Tensor(a!)[] outputs, float scale, int chunk_size, bool use_exp2, bool state_v_first, str layout) -> ()");
    m.def("_chunk_fwd_o_direct(Tensor?[] inputs, Tensor(a!)[] outputs, float scale, int chunk_size, bool use_exp2, bool state_v_first, str output_layout) -> ()");
    m.def("_chunk_kda_fwd_direct(Tensor?[] inputs, Tensor(a!)[] outputs, str layout, float scale, int chunk_size, bool safe_gate, float lower_bound, bool use_gate_in_kernel, bool state_v_first, int stage) -> ()");
    m.def("_chunk_kda_fwd_prepare_direct(Tensor?[] inputs, Tensor(a!)[] outputs, str layout, float scale, int chunk_size, float epsilon, bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel, bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, bool safe_gate, float lower_bound, bool use_exp2, int output_mode) -> ()");
    m.def("_chunk_kda_fwd_finalize_direct(Tensor?[] inputs, Tensor(a!)[] outputs, str output_layout, bool state_v_first) -> ()");
    m.def("_chunk_kda_bwd_prepare_direct(Tensor?[] inputs, Tensor(a!)[] outputs, float scale, int chunk_size, bool state_v_first, str layout) -> ()");
    m.def("_chunk_kda_bwd_finalize_direct(Tensor?[] inputs, Tensor(a!)[] outputs, float scale, float lower_bound, int chunk_size, bool safe_gate, bool use_gate_in_kernel, bool use_exp2, bool state_v_first, bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, str output_layout, str model_layout) -> ()");
    m.def("_chunk_gdn_prepare_direct(Tensor?[] inputs, Tensor(a!)[] outputs, int chunk_size, bool allow_neg_eigval, bool use_exp2, bool use_qk_l2norm, bool use_gate_in_kernel, bool use_beta_sigmoid, bool output_a) -> ()");
    m.def("_chunk_gdn_finalize_direct(Tensor?[] inputs, Tensor(a!)[] outputs, float scale, int chunk_size, bool use_qk_l2norm_in_kernel, bool use_beta_sigmoid_in_kernel, bool use_gate_in_kernel, bool state_v_first, bool use_exp2, str layout) -> ()");
}
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("_chunk_direct_arch", [](const at::Tensor &) { return CurrentArch(); });
    m.impl("_chunk_intra_direct", Intra);
    m.impl("_chunk_fwd_h_direct", FwdH);
    m.impl("_chunk_dhu_direct", Dhu);
    m.impl("_chunk_fwd_o_direct", FwdO);
    m.impl("_chunk_kda_fwd_direct", KdaFwd);
    m.impl("_chunk_kda_fwd_prepare_direct", KdaFwdPrepare);
    m.impl("_chunk_kda_fwd_finalize_direct", KdaFwdFinalize);
    m.impl("_chunk_kda_bwd_prepare_direct", KdaBwdPrepare);
    m.impl("_chunk_kda_bwd_finalize_direct", KdaBwdFinalize);
    m.impl("_chunk_gdn_prepare_direct", GdnPrepare);
    m.impl("_chunk_gdn_finalize_direct", GdnFinalize);
}
}
