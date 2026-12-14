/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ascend_ops {
namespace ChunkFwdH {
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
#include "acl/acl.h"
#include "platform/platform_ascendc.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/chunk_fwd_h_tiling_processor.h"
#include "torch_npu/csrc/core/npu/CachingHostAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#include "ascendc/host_api/tiling/template_argument.h"
#include "kernel_operator.h"

#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h_tiling_key.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h_struct.h"

using namespace GDN;
using ChunkFwdHTilingData = ChunkFwdHPlainTilingData;

#if defined(__NPU_ARCH__)
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h.cpp"
#endif

namespace ascend_ops {
namespace ChunkFwdH {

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
    auto npuStream = c10_npu::getCurrentNPUStream();
    auto stream = npuStream.stream(false);
    Tensors hostMetadata;
    for (auto &input : inputs) {
        if (!input.defined() || !input.device().is_cpu()) continue;
        // Own a snapshot until the asynchronous metadata copy is submitted.
        hostMetadata.push_back(input.to(at::kLong).clone().pin_memory());
        input = hostMetadata.back().to(like.device(), at::kLong, true, true);
    }
    auto workspace = at::empty({static_cast<int64_t>(plan.workspaceBytes)}, like.options().dtype(at::kByte));
    auto hostTiling = at::empty({static_cast<int64_t>((plan.data.size() + 31) / 32 * 32)},
        at::TensorOptions().dtype(at::kByte).device(at::kCPU).pinned_memory(true));
    std::memcpy(hostTiling.data_ptr(), plan.data.data(), plan.data.size());
    auto tiling = at::empty(hostTiling.sizes(), like.options().dtype(at::kByte));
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
    pointers[position] = GetTensorPointer(tiling);
    // Own all buffers until the torch_npu dispatch queue has submitted the launch.
    auto call = [blocks = plan.blocks, key = plan.key, stream, npuStream, launch, pointers, inputTypes,
                 inputs = std::move(inputs), outputs = std::move(outputs), workspace,
                 hostMetadata = std::move(hostMetadata), plan = std::move(plan), hostTiling, tiling]() -> int {
        TORCH_CHECK(aclrtMemcpyAsync(tiling.data_ptr(), tiling.nbytes(), hostTiling.const_data_ptr(),
            hostTiling.nbytes(), ACL_MEMCPY_HOST_TO_DEVICE, stream) == ACL_SUCCESS,
            "ChunkFwdH: failed to copy tiling to the launch stream");
        // Prevent the pinned allocation from being reused before the copy completes.
        TORCH_CHECK(at_npu::native::CachingHostAllocator_recordEvent(hostTiling.data_ptr(),
            hostTiling.storage().data_ptr().get_context(), npuStream),
            "ChunkFwdH: failed to retain pinned tiling until the copy completes");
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

template <int D_T_G, int V_DIM, bool USE_GK, bool USE_EXP2, bool STATE_FP32,
          bool STATE_V_FIRST, bool STORE_FINAL, bool DENSE_T16>
__global__ __mix__(1, 2) __schedmode__(0) __aicore__ void chunk_fwd_h_kernel(
    GM_ADDR k, GM_ADDR w, GM_ADDR u, GM_ADDR g, GM_ADDR gk, GM_ADDR initial_state,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR h, GM_ADDR v_new,
    GM_ADDR final_state, GM_ADDR workspace, GM_ADDR tiling)
{
#if defined(__NPU_ARCH__)
    AscendC::SetSysWorkspaceForce(workspace);
#if __NPU_ARCH__ == 9201
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
    GDN::FwdHKernelArgs args{};
    args.k = k;
    args.w = w;
    args.u = u;
    args.g = g;
    args.gk = gk;
    args.initialState = initial_state;
    args.cuSeqlens = cu_seqlens;
    args.chunkIndices = chunk_indices;
    args.h = h;
    args.vNew = v_new;
    args.finalState = final_state;
    args.workspace = AscendC::GetUserWorkspace(workspace);
    __gm__ const ChunkFwdHTilingData *tilingData =
        reinterpret_cast<__gm__ const ChunkFwdHTilingData *>(tiling);
    args.tiling.batch = static_cast<uint32_t>(tilingData->batch);
    args.tiling.seqlen = static_cast<uint32_t>(tilingData->seqlen);
    args.tiling.kNumHead = static_cast<uint32_t>(tilingData->kNumHead);
    args.tiling.vNumHead = static_cast<uint32_t>(tilingData->vNumHead);
    args.tiling.kHeadDim = static_cast<uint32_t>(tilingData->kHeadDim);
    args.tiling.vHeadDim = static_cast<uint32_t>(tilingData->vHeadDim);
    args.tiling.chunkSize = static_cast<uint32_t>(tilingData->chunkSize);
    args.tiling.useInitialState = tilingData->useInitialState;
    args.tiling.storeFinalState = tilingData->storeFinalState;
    args.tiling.isVariedLen = tilingData->isVariedLen;
    args.tiling.layout = tilingData->layout;
    args.tiling.shapeBatch = static_cast<uint32_t>(tilingData->shapeBatch);
    args.tiling.tokenBatch = static_cast<uint32_t>(tilingData->tokenBatch);
    args.tiling.vWorkspaceOffset = static_cast<uint64_t>(tilingData->vWorkspaceOffset);
    args.tiling.vUpdateWorkspaceOffset = static_cast<uint64_t>(tilingData->vUpdateWorkspaceOffset);
    args.tiling.kDecayWorkspaceOffset = static_cast<uint64_t>(tilingData->kDecayWorkspaceOffset);
    args.tiling.hWorkspaceOffset = static_cast<uint64_t>(tilingData->hWorkspaceOffset);
    args.tiling.coreBoundCount = static_cast<uint32_t>(tilingData->coreBoundCount);
    if (args.tiling.coreBoundCount > GDN::FWD_H_MAX_CORE_BOUNDS) {
        args.tiling.coreBoundCount = 0; // malformed table: use uniform partitioning
    }
    args.tiling.coreBoundsGm = tilingData->coreTaskBounds;
    args.tiling.gatedEngine = static_cast<uint32_t>(tilingData->gatedEngine);
    using Traits = GDN::FwdHKernelTraits<
        D_T_G, V_DIM, USE_GK, USE_EXP2, STATE_FP32, STATE_V_FIRST, STORE_FINAL, DENSE_T16>;
    GDN::RunFwdHTyped<typename Traits::GateT, typename Traits::CompilePolicy,
                      Traits::STATE_V_FIRST_VALUE>(args);
#endif
}

void LaunchChunkFwdH(uint32_t blocks, uint64_t key, void *stream, uint8_t *const *pointers,
    const void *, size_t, const uint8_t *)
{
    using namespace GDN;
    bool launched = SelectTilingKey<0, 1>([&](auto SVF) {
        return SelectTilingKey<0, 1>([&](auto FINAL) {
            return SelectTilingKey<0, 1>([&](auto DENSE) {
                if (key != GET_TPL_TILING_KEY(30, 128, true, true, true, decltype(SVF)::value, decltype(FINAL)::value, decltype(DENSE)::value)) return false;
                chunk_fwd_h_kernel<30, 128, true, true, true, decltype(SVF)::value, decltype(FINAL)::value, decltype(DENSE)::value><<<blocks, nullptr, stream>>>(
                    pointers[0], pointers[1], pointers[2], pointers[3],
                    pointers[4], pointers[5], pointers[6], pointers[7],
                    pointers[8], pointers[9], pointers[10], pointers[11],
                    pointers[12]);
                return true;
            });
        });
    });
    if (launched) return;
    throw std::runtime_error("FwdH: unsupported production TilingKey");
}
TilingResult CalcTilingParams(const c10::List<c10::optional<at::Tensor>> &inputs, at::TensorList outputs, bool output_final_state, int64_t chunk_size, bool save_new_value, bool use_exp2, bool state_v_first, int64_t logical_batch, int64_t logical_seqlen, int64_t logical_k_heads, int64_t logical_v_heads, int64_t logical_k_dim, int64_t logical_v_dim, at::IntArrayRef seq_chunk_counts, const std::string & layout)
{
    auto tensor = [&](size_t i) {
        c10::optional<at::Tensor> value = inputs[i];
        return value.value_or(at::Tensor{});
    };
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform, "Ascend platform is unavailable");
    const auto arch = platform->GetCurNpuArch();
    const auto cu = tensor(6);
    optiling::ChunkFwdHTilingContext ctx{};
    ctx.seqlen = logical_seqlen;
    ctx.kNumHead = logical_k_heads;
    ctx.kHeadDim = logical_k_dim;
    ctx.vNumHead = logical_v_heads;
    ctx.vHeadDim = logical_v_dim;
    ctx.shapeBatchDim = logical_batch;
    ctx.hasCuSeqlens = cu.defined();
    ctx.cuSeqlensDim0 = cu.defined() ? cu.numel() : 0;
    ctx.useInitialState = tensor(5).defined();
    ctx.storeFinalState = output_final_state;
    ctx.layout = layout == "BSND" || layout == "TND" ? GDN::FwdHLayout::BSND : GDN::FwdHLayout::BNSD;
    ctx.chunkSize = chunk_size;
    ctx.seqChunkCounts = arch == NpuArch::DAV_2201 ? seq_chunk_counts.data() : nullptr;
    ctx.seqCount = arch == NpuArch::DAV_2201 ? seq_chunk_counts.size() : 0;
    ctx.aicCoreNum = platform->GetCoreNumAic();
    ctx.libApiWorkSpaceSize = platform->GetLibApiWorkSpaceSize();
    ctx.gatedEligible = tensor(3).defined() && arch == NpuArch::DAV_2201;
    ctx.spreadChainsAllowed = arch == NpuArch::DAV_2201;
    TORCH_CHECK(ctx.aicCoreNum > 0 && save_new_value, "invalid FwdH tiling input");
    ChunkFwdHPlainTilingData tiling{};
    TilingResult plan{};
    optiling::ChunkFwdHTilingProcessor(ctx).Process(tiling, plan.blocks, plan.workspaceBytes);
    const bool denseT16 = !tiling.isVariedLen && tiling.batch * tiling.vNumHead <= 2 * plan.blocks &&
        tiling.seqlen > 0 && arch == NpuArch::DAV_2201;
    using namespace GDN;
    plan.key = GET_TPL_TILING_KEY(30, static_cast<uint64_t>(logical_v_dim), true, use_exp2, true,
        state_v_first, output_final_state, denseT16);
    plan.data.resize(sizeof(tiling));
    std::memcpy(plan.data.data(), &tiling, sizeof(tiling));
    return plan;
}

void RunChunkFwdHKernel(const c10::List<c10::optional<at::Tensor>> &inputs, at::TensorList outputs, bool output_final_state, int64_t chunk_size, bool save_new_value, bool use_exp2, bool state_v_first, int64_t logical_batch, int64_t logical_seqlen, int64_t logical_k_heads, int64_t logical_v_heads, int64_t logical_k_dim, int64_t logical_v_dim, at::IntArrayRef seq_chunk_counts, const std::string & layout)
{
    RunKernel("ChunkFwdH", inputs, outputs,
        CalcTilingParams(inputs, outputs, output_final_state, chunk_size, save_new_value, use_exp2, state_v_first, logical_batch, logical_seqlen, logical_k_heads, logical_v_heads, logical_k_dim, logical_v_dim, seq_chunk_counts, layout), LaunchChunkFwdH);
}

} // namespace ChunkFwdH
} // namespace ascend_ops
