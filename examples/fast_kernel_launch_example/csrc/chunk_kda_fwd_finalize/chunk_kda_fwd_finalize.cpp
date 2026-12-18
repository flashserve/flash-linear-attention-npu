/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ascend_ops {
namespace ChunkKdaFwdFinalize {
struct TilingResult {
    std::vector<uint8_t> data;
    uint32_t blocks;
    uint64_t key;
    size_t workspaceBytes;
};

}
} // namespace ascend_ops

#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>
#include "platform/platform_ascendc.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_finalize/op_host/chunk_kda_fwd_finalize_tiling_processor.h"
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

using OptionalTensors = c10::List<c10::optional<at::Tensor>>;
using Tensors = std::vector<at::Tensor>;
using LaunchFunction = void (*)(uint32_t, uint64_t, void *, uint8_t *const *, const void *, size_t, const uint8_t *);

uint8_t *GetTensorPointer(const at::Tensor &tensor)
{
    return tensor.defined() && tensor.numel() ? static_cast<uint8_t *>(tensor.data_ptr()) : nullptr;
}

void RunKernel(const char *name, const OptionalTensors &inputList, at::TensorList outputList,
         TilingResult plan, LaunchFunction launch)
{
    Tensors inputs, outputs(outputList.begin(), outputList.end());
    inputs.reserve(inputList.size());
    for (const auto &entry : inputList) {
        c10::optional<at::Tensor> input = entry;
        inputs.push_back(input.value_or(at::Tensor{}));
    }
    TORCH_CHECK(!inputs.empty() && inputs[0].defined() && inputs[0].scalar_type() == at::kBFloat16,
                "direct launch requires a BF16 primary input");
    const auto &like = inputs[0];
    c10::OptionalDeviceGuard guard(like.device());
    for (const auto &input : inputs) {
        TORCH_CHECK(!input.defined() || (input.is_contiguous() &&
                    (input.device().is_cpu() || input.device() == like.device())),
                    "direct-launch inputs must use one NPU device");
    }
    for (const auto &output : outputs) {
        TORCH_CHECK(output.device() == like.device() && output.is_contiguous(),
                    "direct-launch outputs must be contiguous on the input NPU device");
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    Tensors hostMetadata;
    for (auto &input : inputs) {
        if (!input.defined() || !input.device().is_cpu()) continue;
        // Own a snapshot until the asynchronous metadata copy is submitted.
        hostMetadata.push_back(input.to(at::kLong).clone().pin_memory());
        input = hostMetadata.back().to(like.device(), at::kLong, true, true);
    }
    auto workspace = at::empty({static_cast<int64_t>(plan.workspaceBytes)}, like.options().dtype(at::kByte));
    uint8_t *pointers[32]{};
    uint8_t inputTypes[32]{};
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
    // Own all buffers until the torch_npu dispatch queue has submitted the launch.
    auto call = [blocks = plan.blocks, key = plan.key, stream, launch, pointers, inputTypes,
                 inputs = std::move(inputs), outputs = std::move(outputs), workspace,
                 hostMetadata = std::move(hostMetadata), plan = std::move(plan)]() -> int {
        launch(blocks, key, stream, pointers, plan.data.data(),
               plan.data.size(), inputTypes);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi(name, std::move(call));
}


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
TilingResult CalcTilingParams(const c10::List<c10::optional<at::Tensor>> &inputs, at::TensorList outputs, const std::string & output_layout, bool state_v_first)
{
    auto tensor = [&](size_t i) {
        c10::optional<at::Tensor> value = inputs[i];
        return value.value_or(at::Tensor{});
    };
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform, "Ascend platform is unavailable");
    const auto qg = tensor(0);
    const auto batch = qg.dim() == 3 ? 1 : qg.size(0);
    const auto seqlen = qg.size(-2);
    const auto heads = qg.size(-3);
    const auto cu = tensor(4);
    const bool isVarLen = cu.defined();
    const auto seqNum = isVarLen ? cu.numel() - 1 : batch;
    const auto totalChunks = tensor(3).size(1);
    const auto arch = platform->GetCurNpuArch();
    const bool isNonArch22 = arch == NpuArch::DAV_3510 || arch == NpuArch::DAV_9201;
    optiling::ChunkKdaFwdFinalizeScheduleContext ctx;
    ctx.batch = batch;
    ctx.valueHeadNum = heads;
    ctx.chunksPerSequence = totalChunks;
    ctx.totalVarLenChunks = totalChunks;
    ctx.aicCoreNum = platform->GetCoreNumAic();
    ctx.libApiWorkspaceBytes = platform->GetLibApiWorkSpaceSize();
    ctx.headGroupSize = isNonArch22 ? 0 : 1;
    ctx.isVarLen = isVarLen;
    optiling::ChunkKdaFwdFinalizeSchedule schedule;
    TORCH_CHECK(optiling::ChunkKdaFwdFinalizeTilingProcessor(ctx).Process(schedule),
        "KDA Finalize tiling failed");
    KdaFinalize::ChunkKdaFwdFinalizeTilingData tiling{};
    tiling.batch = batch;
    tiling.seqNum = seqNum;
    tiling.seqLen = seqlen;
    tiling.valueHeadNum = heads;
    tiling.totalChunks = totalChunks;
    tiling.usedCoreNum = schedule.usedCoreNum;
    tiling.headsPerPartition = schedule.headsPerPartition;
    tiling.isVarLen = isVarLen;
    tiling.outputSequenceMajor = output_layout == "BSND" || output_layout == "TND";
    tiling.stateVFirst = state_v_first;
    const bool useAivInputMover = isNonArch22 && schedule.headsPerPartition == heads &&
        schedule.chunkWorkItems / schedule.usedCoreNum >= (isVarLen ? 8 : 4);
    using namespace KdaFinalize;
    TilingResult plan{};
    plan.blocks = schedule.usedCoreNum;
    plan.workspaceBytes = schedule.workspaceBytes;
    plan.key = GET_TPL_TILING_KEY(static_cast<uint64_t>(useAivInputMover));
    plan.data.resize(sizeof(tiling));
    std::memcpy(plan.data.data(), &tiling, sizeof(tiling));
    return plan;
}

void RunChunkKdaFwdFinalizeKernel(const c10::List<c10::optional<at::Tensor>> &inputs, at::TensorList outputs, const std::string & output_layout, bool state_v_first)
{
    RunKernel("ChunkKdaFwdFinalize", inputs, outputs,
        CalcTilingParams(inputs, outputs, output_layout, state_v_first), LaunchChunkKdaFwdFinalize);
}

} // namespace ChunkKdaFwdFinalize
} // namespace ascend_ops
