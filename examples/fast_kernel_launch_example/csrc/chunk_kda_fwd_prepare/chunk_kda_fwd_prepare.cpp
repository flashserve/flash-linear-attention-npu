/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ascend_ops {
namespace ChunkKdaFwdPrepare {
struct TilingResult {
    std::vector<uint8_t> data;
    uint32_t blocks;
    uint64_t key;
    size_t workspaceBytes;
};

}
} // namespace ascend_ops

#if !defined(DIRECT_KERNEL_INSTANCE)
#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>
#include "platform/platform_ascendc.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_host/chunk_kda_fwd_prepare_tiling_processor.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_tiling_fields.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_tiling_key.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_runtime_key.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#endif

#if defined(DIRECT_KERNEL_INSTANCE)
#include "ascendc/host_api/tiling/template_argument.h"
#include "kernel_operator.h"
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
        TORCH_CHECK(!output.defined() || (output.device() == like.device() && output.is_contiguous()),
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

TilingResult CalcTilingParams(const c10::List<c10::optional<at::Tensor>> &inputs, at::TensorList outputs, const std::string & layout, double scale, int64_t chunk_size, double epsilon, bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel, bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, bool safe_gate, double lower_bound, bool use_exp2, int64_t output_mode)
{
    auto tensor = [&](size_t i) {
        c10::optional<at::Tensor> value = inputs[i];
        return value.value_or(at::Tensor{});
    };
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform, "Ascend platform is unavailable");
    const auto q = tensor(0), v = tensor(2);
    const bool packed = q.dim() == 3;
    const bool sequenceMajor = layout == "BSND" || layout == "TND";
    const auto batch = packed ? 1 : q.size(0);
    const auto headAxis = packed ? (sequenceMajor ? 1 : 0) : (sequenceMajor ? 2 : 1);
    const auto tokenAxis = packed ? (sequenceMajor ? 0 : 1) : (sequenceMajor ? 1 : 2);
    const auto seqlen = q.size(tokenAxis);
    const auto cu = tensor(7);
    const bool isVarLen = cu.defined();
    const auto seqNum = isVarLen ? cu.numel() - 1 : batch;
    int64_t totalChunks = (seqlen + chunk_size - 1) / chunk_size;
    if (isVarLen) {
        totalChunks = 0;
        const auto *boundaries = cu.const_data_ptr<int64_t>();
        for (int64_t i = 0; i < seqNum; ++i) {
            totalChunks += (boundaries[i + 1] - boundaries[i] + chunk_size - 1) / chunk_size;
        }
    }
    const auto arch = platform->GetCurNpuArch();
    const bool isNonArch22 = arch == NpuArch::DAV_3510 || arch == NpuArch::DAV_9201;
    optiling::ChunkKdaFwdPrepareScheduleContext ctx;
    ctx.batch = batch;
    ctx.qkHeadNum = q.size(headAxis);
    ctx.valueHeadNum = v.size(headAxis);
    ctx.chunksPerSequence = totalChunks;
    ctx.totalVarLenChunks = totalChunks;
    ctx.aicCoreNum = platform->GetCoreNumAic();
    ctx.libApiWorkspaceBytes = platform->GetLibApiWorkSpaceSize();
    ctx.isVarLen = isVarLen;
    ctx.isArch22 = !isNonArch22;
    ctx.isArch92 = arch == NpuArch::DAV_9201;
    optiling::ChunkKdaFwdPrepareSchedule schedule;
    TORCH_CHECK(optiling::ChunkKdaFwdPrepareTilingProcessor(ctx).Process(schedule),
        "KDA Prepare tiling failed");
    using namespace KdaPrepare;
    PrepareTilingWire tiling{};
    tiling.batch = batch;
    tiling.seqNum = seqNum;
    tiling.seqLen = seqlen;
    tiling.qkHeadNum = ctx.qkHeadNum;
    tiling.valueHeadNum = ctx.valueHeadNum;
    tiling.totalChunks = totalChunks;
    tiling.usedCoreNum = schedule.usedCoreNum;
    tiling.headsPerPartition = schedule.headsPerPartition;
    tiling.epsilon = static_cast<float>(epsilon);
    tiling.lowerBound = static_cast<float>(lower_bound);
    tiling.scale = static_cast<float>(scale);
    tiling.isVarLen = isVarLen;
    tiling.inputSequenceMajor = sequenceMajor;
    tiling.hasDtBias = tensor(6).defined();
    tiling.normMode = use_qk_l2norm_in_kernel ? CHUNK_KDA_FWD_PREPARE_NORM_L2
        : CHUNK_KDA_FWD_PREPARE_NORM_IDENTITY;
    tiling.betaMode = !use_beta_sigmoid_in_kernel ? CHUNK_KDA_FWD_PREPARE_BETA_RAW
        : (allow_neg_eigval ? CHUNK_KDA_FWD_PREPARE_BETA_TWO_SIGMOID : CHUNK_KDA_FWD_PREPARE_BETA_SIGMOID);
    tiling.gateMode = !use_gate_in_kernel ? CHUNK_KDA_FWD_PREPARE_GATE_PRECOMPUTED_STEP
        : (safe_gate ? CHUNK_KDA_FWD_PREPARE_GATE_SAFE_SIGMOID : CHUNK_KDA_FWD_PREPARE_GATE_SOFTPLUS);
    tiling.outputMode = output_mode;
    tiling.pipelineVariant = 0;
    tiling.useExp2 = use_exp2;
    const uint64_t gateToken = tensor(3).scalar_type() == at::kFloat ? 30 : 10;
    const uint64_t betaToken = tensor(4).scalar_type() == at::kFloat ? 30 : 10;
    TilingResult plan{};
    plan.blocks = schedule.usedCoreNum;
    plan.workspaceBytes = schedule.workspaceBytes;
    plan.key = isNonArch22 ? GET_TPL_TILING_KEY(gateToken, betaToken, tiling.normMode,
        tiling.betaMode, tiling.gateMode, use_exp2, safe_gate, static_cast<uint64_t>(output_mode))
        : RuntimeKey::Encode(tiling.normMode, tiling.gateMode);
    plan.data.resize(sizeof(tiling));
    std::memcpy(plan.data.data(), &tiling, sizeof(tiling));
    return plan;
}

void RunChunkKdaFwdPrepareKernel(const c10::List<c10::optional<at::Tensor>> &inputs, at::TensorList outputs, const std::string & layout, double scale, int64_t chunk_size, double epsilon, bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel, bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, bool safe_gate, double lower_bound, bool use_exp2, int64_t output_mode)
{
    RunKernel("ChunkKdaFwdPrepare", inputs, outputs,
        CalcTilingParams(inputs, outputs, layout, scale, chunk_size, epsilon, use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel, allow_neg_eigval, safe_gate, lower_bound, use_exp2, output_mode), LaunchChunkKdaFwdPrepare);
}

#endif
} // namespace ChunkKdaFwdPrepare
} // namespace ascend_ops
