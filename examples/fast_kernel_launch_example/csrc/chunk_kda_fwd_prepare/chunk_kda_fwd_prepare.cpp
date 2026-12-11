/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "chunk_kda_fwd.h"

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

template <int Gate, int Beta>
void LaunchChunkKdaFwdPrepare(const ChunkKdaFwdDirect::LaunchArguments &);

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
void LaunchChunkKdaFwdPrepare<DIRECT_GATE_CODE, DIRECT_BETA_CODE>(const ChunkKdaFwdDirect::LaunchArguments &a)
{
    using namespace KdaPrepare;
    KdaPrepare::ChunkKdaFwdPrepareTilingData tilingData;
    if (a.tilingBytes < sizeof(tilingData)) throw std::runtime_error("invalid Host tiling size");
    std::memcpy(&tilingData, a.tilingData, sizeof(tilingData));
    bool launched = ChunkKdaFwdDirect::SelectTilingKey<0, 1, 2>([&](auto GATE) {
        return ChunkKdaFwdDirect::SelectTilingKey<0, 1>([&](auto SAFE) {
            return ChunkKdaFwdDirect::SelectTilingKey<2, 3>([&](auto OUTPUT) {
                if (a.key != GET_TPL_TILING_KEY(DIRECT_GATE_CODE, DIRECT_BETA_CODE, 0, 0, decltype(GATE)::value, true, decltype(SAFE)::value, decltype(OUTPUT)::value)) return false;
                chunk_kda_fwd_prepare_kernel<DIRECT_GATE_CODE, DIRECT_BETA_CODE, 0, 0, decltype(GATE)::value, true, decltype(SAFE)::value, decltype(OUTPUT)::value><<<a.blocks, nullptr, a.stream>>>(
                    a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3],
                    a.pointers[4], a.pointers[5], a.pointers[6], a.pointers[7],
                    a.pointers[8], a.pointers[9], a.pointers[10], a.pointers[11],
                    a.pointers[12], a.pointers[13], a.pointers[14], a.pointers[15],
                    a.pointers[16], a.pointers[17], a.pointers[18], a.pointers[19],
                    a.pointers[20], a.pointers[21], a.pointers[22], tilingData);
                return true;
            });
        });
    });
    if (launched) return;
    throw std::runtime_error("KdaFwdPrepare: unsupported production TilingKey");
}
#else
template <>
void LaunchChunkKdaFwdPrepare<DIRECT_GATE_CODE, DIRECT_BETA_CODE>(const ChunkKdaFwdDirect::LaunchArguments &a)
{
    using namespace KdaPrepare::RuntimeKey;
    KdaPrepare::ChunkKdaFwdPrepareTilingData tilingData;
    if (a.tilingBytes < sizeof(tilingData)) throw std::runtime_error("invalid Host tiling size");
    std::memcpy(&tilingData, a.tilingData, sizeof(tilingData));
    bool launched = ChunkKdaFwdDirect::SelectTilingKey<0, 1, 2>([&](auto GATE) {
        if (a.key != GET_TPL_TILING_KEY(0, decltype(GATE)::value)) return false;
        chunk_kda_fwd_prepare_kernel<DIRECT_GATE_TYPE, DIRECT_BETA_TYPE, 0, decltype(GATE)::value><<<a.blocks, nullptr, a.stream>>>(
            a.pointers[0], a.pointers[1], a.pointers[2], a.pointers[3],
            a.pointers[4], a.pointers[5], a.pointers[6], a.pointers[7],
            a.pointers[8], a.pointers[9], a.pointers[10], a.pointers[11],
            a.pointers[12], a.pointers[13], a.pointers[14], a.pointers[15],
            a.pointers[16], a.pointers[17], a.pointers[18], a.pointers[19],
            a.pointers[20], a.pointers[21], a.pointers[22], tilingData);
        return true;
    });
    if (launched) return;
    throw std::runtime_error("KdaFwdPrepare: unsupported production TilingKey");
}
#endif
#else
void LaunchChunkKdaFwdPrepare(const ChunkKdaFwdDirect::LaunchArguments &a)
{
    ChunkKdaFwdDirect::DispatchDtype(a.inputTypes[3], [&](auto G) {
        ChunkKdaFwdDirect::DispatchDtype(a.inputTypes[4], [&](auto B) {
            LaunchChunkKdaFwdPrepare<decltype(G)::value, decltype(B)::value>(a);
        });
    });
}

void RunChunkKdaFwdPrepareKernel(const ChunkKdaFwdDirect::OptionalTensors &inputs, at::TensorList outputs, const std::string & layout, double scale, int64_t chunk_size, double epsilon, bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel, bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, bool safe_gate, double lower_bound, bool use_exp2, int64_t output_mode)
{
    ChunkKdaFwdDirect::ValidateKdaForward(inputs, layout, chunk_size);
    ChunkKdaFwdDirect::RunKdaKernel("ChunkKdaFwdPrepare", inputs, outputs,
        {{"layout", layout.c_str()}, {"scale", static_cast<float>(scale)}, {"chunk_size", chunk_size}, {"epsilon", static_cast<float>(epsilon)}, {"use_qk_l2norm_in_kernel", use_qk_l2norm_in_kernel}, {"use_gate_in_kernel", use_gate_in_kernel}, {"use_beta_sigmoid_in_kernel", use_beta_sigmoid_in_kernel}, {"allow_neg_eigval", allow_neg_eigval}, {"safe_gate", safe_gate}, {"lower_bound", static_cast<float>(lower_bound)}, {"use_exp2", use_exp2}, {"output_mode", output_mode}},
        LaunchChunkKdaFwdPrepare);
}

#endif
} // namespace ChunkKdaFwdPrepare
} // namespace ascend_ops
