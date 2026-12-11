#if defined(DIRECT_HOST_TILING) || defined(DIRECT_KERNEL_INSTANCE) || defined(DIRECT_TORCH_BINDING)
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
namespace ChunkKdaFwdDirect {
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
int64_t GetCurrentNpuArch();

}
} // namespace ascend_ops

// Torch and the SDK Host context use different C++ ABIs. Kernel instances also
// need only the launch arguments, not Torch's headers or registration code.
#if !defined(DIRECT_HOST_TILING) && !defined(DIRECT_KERNEL_INSTANCE)
#include <ATen/ATen.h>
#include <torch/library.h>
namespace ascend_ops {
namespace ChunkKdaFwdDirect {
using OptionalTensors = c10::List<c10::optional<at::Tensor>>;
using LaunchFunction = void (*)(uint32_t, uint64_t, void *, uint8_t *const *, const void *, size_t, const uint8_t *);
void RunKdaKernel(const char *name, const OptionalTensors &inputs,
         at::TensorList outputs, const std::vector<Attribute> &attributes, LaunchFunction launch);
void RunChunkKdaFwdKernel(const OptionalTensors &, at::TensorList, const std::string &, double, int64_t,
    bool, double, bool, bool, int64_t);
void ValidateKdaForward(const OptionalTensors &, const std::string &layout, int64_t chunkSize);
}
} // namespace ascend_ops

namespace ascend_ops {
namespace ChunkKdaFwdPrepare {
void RunChunkKdaFwdPrepareKernel(const c10::List<c10::optional<at::Tensor>> &, at::TensorList, const std::string &, double, int64_t,
    double, bool, bool, bool, bool, bool, double, bool, int64_t);
}
} // namespace ascend_ops

namespace ascend_ops {
namespace ChunkFwdH {
void RunChunkFwdHKernel(const c10::List<c10::optional<at::Tensor>> &, at::TensorList, bool, int64_t, bool, bool, bool,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, at::IntArrayRef, const std::string &);
}
} // namespace ascend_ops

namespace ascend_ops {
namespace ChunkKdaFwdFinalize {
void RunChunkKdaFwdFinalizeKernel(const c10::List<c10::optional<at::Tensor>> &, at::TensorList, const std::string &, bool);
}
} // namespace ascend_ops
#endif

#if defined(DIRECT_KERNEL_INSTANCE)
#include "ascendc/host_api/tiling/template_argument.h"
#include "kernel_operator.h"
#endif


#if defined(DIRECT_HOST_TILING)
#include "acl/acl.h"
#include "tiling/context/context_builder.h"
#include "platform/platform_ascendc.h"
#include <stdexcept>

namespace optiling {
ge::graphStatus Tiling4ChunkKdaFwd(gert::TilingContext *);
}

namespace ascend_ops {
namespace ChunkKdaFwdDirect {
int64_t GetCurrentNpuArch()
{
    auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (!platform) throw std::runtime_error("Ascend platform is unavailable");
    return static_cast<int64_t>(platform->GetCurNpuArch());
}
namespace {
ge::DataType ToGeDataType(const TensorMetadata &tensor)
{
    switch (tensor.dtype) {
        case TensorType::Bf16: return ge::DT_BF16;
        case TensorType::Float: return ge::DT_FLOAT;
        case TensorType::Int64: return ge::DT_INT64;
        case TensorType::Int32: return ge::DT_INT32;
        default: throw std::runtime_error("unsupported direct-launch dtype");
    }
}
gert::StorageShape ToStorageShape(const TensorMetadata &tensor)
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
TilingResult CalcTilingParams(const char *name,
                 const Metadata &inputs, const Metadata &outputs,
                 const std::vector<Attribute> &attributes, size_t capacity)
{
    // Reuse the original tilers, including their validation and workspace rules.
    auto function = optiling::Tiling4ChunkKdaFwd;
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

namespace ascend_ops {
namespace ChunkKdaFwdDirect {
template <int Gate>
void LaunchChunkKdaFwd(uint32_t blocks, uint64_t key, void *stream, uint8_t *const *pointers,
    const void *tiling, size_t tilingBytes);
}
} // namespace ascend_ops

// The same source is compiled for registration and private dtype instances.
#if defined(DIRECT_KERNEL_INSTANCE)
struct alignas(8) ChunkKdaFwdTilingData {
#define TILING_DATA_FIELD_DEF(Type, name) Type name
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_host/chunk_kda_fwd_tiling_fields.def"
#undef TILING_DATA_FIELD_DEF
};
#if defined(__NPU_ARCH__)
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_common.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35/chunk_kda_fwd_impl.h"
#endif

namespace KdaForward {

constexpr int64_t KDA_STAGE_FULL = -1;
constexpr int64_t KDA_STAGE_GATE_PREPARE = 0;
constexpr int64_t KDA_STAGE_POST_WU = 1;
constexpr int64_t KDA_STAGE_FWD_H = 2;
constexpr int64_t KDA_STAGE_FINALIZE = 3;

template <bool SAFE_GATE, typename T, typename BETA_T, typename TilingData,
          uint32_t COMPILE_BT, uint32_t COMPILE_K, uint32_t COMPILE_V>
__aicore__ inline void DispatchStage(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR initialState,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR attnOut,
    GM_ADDR finalState, GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk,
    GM_ADDR w, GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR vNew, GM_ADDR h,
    GM_ADDR qgScaled, GM_ADDR uSeed, GM_ADDR userWorkspace,
    const TilingData &tiling)
{
    auto addresses = ResolveAddresses(
        finalState, gk, w, u, qg, kg, vNew, h, userWorkspace, tiling);
    addresses.qgScaled = qgScaled;
    if (tiling.stage == KDA_STAGE_GATE_PREPARE) {
        RunGateCumsum(g, aLog, dtBias, cuSeqlens, addresses.gk, tiling);
        if (!tiling.computeGateInPrepare) {
            SyncAll<false>();
        }
        TPipe pipe;
        KdaPrepare::RunChunkKdaPrepare<SAFE_GATE, T, float, BETA_T,
            TilingData,
            COMPILE_BT, COMPILE_K, COMPILE_V>(
            q, k, v, addresses.gk, g, aLog, dtBias, beta, initialState,
            cuSeqlens, chunkIndices, aqk, akk, addresses.qg,
            addresses.qgScaled, addresses.w, uSeed, addresses.kg,
            userWorkspace, tiling, pipe, tiling.storeQG);
    } else if (tiling.stage == KDA_STAGE_POST_WU) {
        TPipe pipe;
        KdaPostWu::RunChunkKdaPostWu<T, float, BETA_T>(
            q, k, v, addresses.gk, beta, initialState, cuSeqlens,
            chunkIndices, addresses.w, akk, uSeed, addresses.w,
            addresses.u, addresses.kg, addresses.vNew, userWorkspace,
            tiling, pipe);
    } else if (tiling.stage == KDA_STAGE_FWD_H) {
        if (tiling.vHeadDim > 128) {
            RunFwdH<T, Catlass::Gemm::Kernel::GDNFwdHTileShapes256>(
                initialState, cuSeqlens, chunkIndices, addresses,
                userWorkspace, tiling);
        } else {
            RunFwdH<T, Catlass::Gemm::Kernel::GDNFwdHTileShapes128>(
                initialState, cuSeqlens, chunkIndices, addresses,
                userWorkspace, tiling);
        }
    } else if (tiling.stage == KDA_STAGE_FINALIZE) {
        TPipe pipe;
        KdaFinalize::RunChunkKdaOutput<T, float, BETA_T>(
            q, k, v, addresses.gk, beta, initialState, cuSeqlens,
            chunkIndices, addresses.qgScaled, aqk, addresses.vNew,
            addresses.h, attnOut, userWorkspace, tiling, pipe);
    }
}

template <typename T, typename BETA_T, typename TilingData,
          uint32_t COMPILE_BT, uint32_t COMPILE_K, uint32_t COMPILE_V>
__aicore__ inline void DispatchStageSafeGate(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR initialState,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR attnOut,
    GM_ADDR finalState, GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk,
    GM_ADDR w, GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR vNew, GM_ADDR h,
    GM_ADDR qgScaled, GM_ADDR uSeed, GM_ADDR userWorkspace,
    const TilingData &tiling)
{
    if (tiling.safeGate) {
        DispatchStage<true, T, BETA_T, TilingData,
            COMPILE_BT, COMPILE_K, COMPILE_V>(
            q, k, v, g, beta, aLog, dtBias, initialState, cuSeqlens,
            chunkIndices, attnOut, finalState, gk, aqk, akk, w, u, qg,
            kg, vNew, h, qgScaled, uSeed, userWorkspace, tiling);
    } else {
        DispatchStage<false, T, BETA_T, TilingData,
            COMPILE_BT, COMPILE_K, COMPILE_V>(
            q, k, v, g, beta, aLog, dtBias, initialState, cuSeqlens,
            chunkIndices, attnOut, finalState, gk, aqk, akk, w, u, qg,
            kg, vNew, h, qgScaled, uSeed, userWorkspace, tiling);
    }
}

template <bool SAFE_GATE, typename T, typename BETA_T, typename TilingData,
          uint32_t COMPILE_BT, uint32_t COMPILE_K, uint32_t COMPILE_V>
__aicore__ inline void DispatchGeneric(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR initialState,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR attnOut,
    GM_ADDR finalState, GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk,
    GM_ADDR w, GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR vNew, GM_ADDR h,
    GM_ADDR userWorkspace, const TilingData &tiling)
{
    RunGeneric<SAFE_GATE, T, BETA_T, TilingData,
        COMPILE_BT, COMPILE_K, COMPILE_V>(
        q, k, v, g, beta, aLog, dtBias, initialState, cuSeqlens,
        chunkIndices, attnOut, finalState, gk, aqk, akk, w, u, qg, kg,
        vNew, h, userWorkspace, tiling);
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
template <typename T, typename BETA_T, typename TilingData,
          uint32_t COMPILE_BT, uint32_t COMPILE_K, uint32_t COMPILE_V>
__aicore__ inline void DispatchArch35SafeGate(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR initialState,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR attnOut,
    GM_ADDR finalState, GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk,
    GM_ADDR w, GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR vNew, GM_ADDR h,
    GM_ADDR userWorkspace, const TilingData &tiling)
{
    AscendC::TPipe pipe;
    if (tiling.safeGate) {
        arch35::Run<true, T, BETA_T, TilingData,
            COMPILE_BT, COMPILE_K, COMPILE_V>(
            q, k, v, g, beta, aLog, dtBias, initialState, cuSeqlens,
            chunkIndices, attnOut, finalState, gk, aqk, akk, w, u, qg,
            kg, vNew, h, userWorkspace, tiling, pipe);
    } else {
        arch35::Run<false, T, BETA_T, TilingData,
            COMPILE_BT, COMPILE_K, COMPILE_V>(
            q, k, v, g, beta, aLog, dtBias, initialState, cuSeqlens,
            chunkIndices, attnOut, finalState, gk, aqk, akk, w, u, qg,
            kg, vNew, h, userWorkspace, tiling, pipe);
    }
}

#endif

template <typename T, typename BETA_T, typename TilingData,
          uint32_t COMPILE_BT, uint32_t COMPILE_K, uint32_t COMPILE_V>
__aicore__ inline void DispatchGenericSafeGate(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR initialState,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR attnOut,
    GM_ADDR finalState, GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk,
    GM_ADDR w, GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR vNew, GM_ADDR h,
    GM_ADDR userWorkspace, const TilingData &tiling)
{
    if (tiling.safeGate) {
        DispatchGeneric<true, T, BETA_T, TilingData,
            COMPILE_BT, COMPILE_K, COMPILE_V>(
            q, k, v, g, beta, aLog, dtBias, initialState, cuSeqlens,
            chunkIndices, attnOut, finalState, gk, aqk, akk, w, u, qg,
            kg, vNew, h, userWorkspace, tiling);
    } else {
        DispatchGeneric<false, T, BETA_T, TilingData,
            COMPILE_BT, COMPILE_K, COMPILE_V>(
            q, k, v, g, beta, aLog, dtBias, initialState, cuSeqlens,
            chunkIndices, attnOut, finalState, gk, aqk, akk, w, u, qg,
            kg, vNew, h, userWorkspace, tiling);
    }
}

} // namespace KdaForward

#endif

namespace ascend_ops {
namespace ChunkKdaFwdDirect {

template <typename BetaT>
__global__ __mix__(1, 2) __schedmode__(1) __aicore__ void chunk_kda_fwd_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a_log, GM_ADDR dt_bias, GM_ADDR initial_state,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR attn_out,
    GM_ADDR final_state, GM_ADDR gk, GM_ADDR aqk, GM_ADDR akk,
    GM_ADDR w, GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR v_new, GM_ADDR h,
    GM_ADDR qg_scaled, GM_ADDR u_seed, GM_ADDR workspace, const ChunkKdaFwdTilingData tilingData)
{
#if defined(__NPU_ARCH__)
    AscendC::SetSysWorkspaceForce(workspace);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (tilingData.stage != KdaForward::KDA_STAGE_FULL) {
        KdaForward::DispatchStageSafeGate<bfloat16_t, BetaT,
            ChunkKdaFwdTilingData, 64, 128, 128>(
            q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens,
            chunk_indices, attn_out, final_state, gk, aqk, akk, w, u,
            qg, kg, v_new, h, qg_scaled, u_seed, userWorkspace,
            tilingData);
        return;
    }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    KdaForward::DispatchArch35SafeGate<bfloat16_t, BetaT,
        ChunkKdaFwdTilingData, 64, 128, 128>(
#else
    KdaForward::DispatchGenericSafeGate<bfloat16_t, BetaT,
        ChunkKdaFwdTilingData, 64, 128, 128>(
#endif
        q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens,
        chunk_indices, attn_out, final_state, gk, aqk, akk, w, u, qg,
        kg, v_new, h, userWorkspace, tilingData);
#endif

}


template <>
void LaunchChunkKdaFwd<DIRECT_GATE_CODE>(uint32_t blocks, uint64_t key, void *stream, uint8_t *const *pointers,
    const void *tiling, size_t tilingBytes)
{
    ChunkKdaFwdTilingData tilingData;
    if (tilingBytes < sizeof(tilingData)) throw std::runtime_error("invalid Host tiling size");
    std::memcpy(&tilingData, tiling, sizeof(tilingData));
    if (key == 2) {
        chunk_kda_fwd_kernel<DIRECT_GATE_TYPE><<<blocks, nullptr, stream>>>(
        pointers[0], pointers[1], pointers[2], pointers[3], pointers[4],
        pointers[5], pointers[6], pointers[7], pointers[8], pointers[9],
        pointers[10], pointers[11], pointers[12], pointers[13], pointers[14],
        pointers[15], pointers[16], pointers[17], pointers[18], pointers[19],
        pointers[20], pointers[21], pointers[22], pointers[23], tilingData);
        return;
    }
    throw std::runtime_error("KdaFwd: unsupported production TilingKey");
}
}
} // namespace ascend_ops
#else
#include <Python.h>
#include <ATen/ATen.h>
#include <atomic>
#include <array>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <unordered_map>
#include <memory>
#include <mutex>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace ascend_ops {
namespace ChunkKdaFwdDirect {
using Tensors = std::vector<at::Tensor>;

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("chunk_kda_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, float scale, "
        "int chunk_size=64, *, str layout='BSND', Tensor(a)? initial_state=None, "
        "bool output_final_state=False, Any? cu_seqlens=None, Any? chunk_indices=None, "
        "bool safe_gate=False, float? lower_bound=-5., bool use_gate_in_kernel=False, "
        "Tensor? A_log=None, Tensor? dt_bias=None, bool disable_recompute=False, "
        "bool return_intermediate_states=False, bool state_v_first=False) -> "
        "(Tensor, Tensor?, Tensor?, Tensor, Tensor, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor(a)?)");
}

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

void RunKdaKernel(const char *name, const OptionalTensors &inputList, at::TensorList outputList,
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

void LaunchChunkKdaFwd(uint32_t blocks, uint64_t key, void *stream, uint8_t *const *pointers,
    const void *tiling, size_t tilingBytes, const uint8_t *inputTypes)
{
    if (inputTypes[4] == 10) {
        LaunchChunkKdaFwd<10>(blocks, key, stream, pointers, tiling, tilingBytes);
        return;
    }
    if (inputTypes[4] == 30) {
        LaunchChunkKdaFwd<30>(blocks, key, stream, pointers, tiling, tilingBytes);
        return;
    }
    throw std::runtime_error("KDA forward requires BF16 or FP32 beta");
}

void RunChunkKdaFwdKernel(const OptionalTensors &inputs, at::TensorList outputs, const std::string & layout, double scale, int64_t chunk_size, bool safe_gate, double lower_bound, bool use_gate_in_kernel, bool state_v_first, int64_t stage)
{
    ValidateKdaForward(inputs, layout, chunk_size);
    RunKdaKernel("ChunkKdaFwd", inputs, outputs,
        {{"layout", layout.c_str()}, {"scale", scale}, {"chunk_size", chunk_size}, {"safe_gate", safe_gate}, {"lower_bound", static_cast<float>(lower_bound)}, {"use_gate_in_kernel", use_gate_in_kernel}, {"state_v_first", state_v_first}, {"stage", stage}},
        LaunchChunkKdaFwd);
}

namespace {
using OptionalTensor = c10::optional<at::Tensor>;
using ForwardResult = std::tuple<at::Tensor, OptionalTensor, OptionalTensor, at::Tensor, at::Tensor,
    OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor, OptionalTensor>;

OptionalTensors MakeInputList(std::initializer_list<at::Tensor> values)
{
    OptionalTensors result;
    for (const auto &value : values) result.push_back(value.defined() ? OptionalTensor(value) : c10::nullopt);
    return result;
}

at::Tensor GetHostMetadata(const c10::optional<c10::IValue> &metadata)
{
    if (!metadata || metadata->isNone()) return {};
    const auto &value = *metadata;
    if (value.isTensor()) {
        const auto tensor = value.toTensor();
        TORCH_CHECK_VALUE(tensor.device().is_cpu(), "chunk_kda_fwd: sequence metadata must be on CPU");
        return tensor.to(at::kLong).flatten().contiguous();
    }
    std::vector<int64_t> values;
    if (value.isTuple()) {
        for (const auto &item : value.toTupleRef().elements()) values.push_back(item.toInt());
    } else {
        TORCH_CHECK(value.isIntList(), "chunk_kda_fwd: sequence metadata must be a CPU Tensor or integer sequence");
        values = value.toIntVector();
    }
    return at::tensor(values, at::TensorOptions().dtype(at::kLong));
}

at::Tensor ToHeadMajor(const at::Tensor &value, bool packed, bool sequenceMajor)
{
    if (packed) return (sequenceMajor ? value.transpose(0, 1) : value).unsqueeze(0).contiguous();
    return (sequenceMajor ? value.transpose(1, 2) : value).contiguous();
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
    static PyMethodDef method = {"_clear_kda_cache", [](PyObject *, PyObject *) -> PyObject * {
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
    TORCH_CHECK(success, "chunk_kda_fwd: cannot register cache cleanup before NPU shutdown");
}
} // namespace

ForwardResult chunk_kda_fwd_npu(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    const at::Tensor &g, const at::Tensor &beta, double scale, int64_t chunk,
    const std::string &layout, const OptionalTensor &initialState, bool finalRequested,
    const c10::optional<c10::IValue> &cuSeqlens, const c10::optional<c10::IValue> &chunkIndices, bool safe,
    c10::optional<double> lowerBound, bool gate, const OptionalTensor &aLog,
    const OptionalTensor &dtBias, bool save, bool statesRequested, bool stateVFirst)
{
    TORCH_CHECK_VALUE(layout == "BSND" || layout == "BNSD" || layout == "TND" || layout == "NTD",
                "chunk_kda_fwd: unsupported layout ", layout);
    ValidateKdaForward(MakeInputList({q, k, v, g, beta}), layout, chunk);
    RegisterCacheCleanup();
    c10::OptionalDeviceGuard guard(q.device());
    const bool packed = q.dim() == 3;
    const bool sequenceMajor = layout == "BSND" || layout == "TND";
    const int64_t headAxis = packed ? (sequenceMajor ? 1 : 0) : (sequenceMajor ? 2 : 1);
    const int64_t tokenAxis = packed ? (sequenceMajor ? 0 : 1) : (sequenceMajor ? 1 : 2);
    const auto b = packed ? 1 : v.size(0), t = v.size(tokenAxis);
    const auto hk = q.size(headAxis), hv = v.size(headAxis), kd = q.size(-1), vd = v.size(-1);
    const auto initial = initialState.value_or(at::Tensor{});
    const auto alog = aLog.value_or(at::Tensor{}), bias = dtBias.value_or(at::Tensor{});
    auto cu = GetHostMetadata(cuSeqlens), ci = GetHostMetadata(chunkIndices);
    std::vector<int64_t> counts, indices;
    bool strictlyIncreasing = true;
    int64_t nc = (t + chunk - 1) / chunk;
    if (cu.defined()) {
        nc = 0;
        const auto *boundaries = cu.const_data_ptr<int64_t>();
        for (int64_t seq = 0; seq + 1 < cu.numel(); ++seq) {
            const auto length = boundaries[seq + 1] - boundaries[seq];
            strictlyIncreasing &= length > 0;
            const auto count = (length + chunk - 1) / chunk;
            counts.push_back(count);
            nc += count;
            if (!ci.defined()) for (int64_t index = 0; index < count; ++index) {
                indices.push_back(seq);
                indices.push_back(index);
            }
        }
        if (!ci.defined()) ci = at::tensor(indices, at::TensorOptions().dtype(at::kLong));
    }
    const auto sequences = cu.defined() ? cu.numel() - 1 : b;
    const bool composed = strictlyIncreasing && hv * nc >= 4096;
    const double lower = lowerBound.value_or(-5.0);
    auto empty = [&](std::vector<int64_t> shape, at::ScalarType type = at::kBFloat16) {
        return at::empty(shape, v.options().dtype(type));
    };
    auto out = empty(packed ? std::vector<int64_t>{t, hv, vd} : std::vector<int64_t>{b, t, hv, vd});
    auto final = finalRequested ? empty({sequences, hv, kd, vd}, at::kFloat) : at::Tensor{};
    auto gk = empty({b, hv, t, kd}, at::kFloat);
    auto aqk = empty({b, hv, t, chunk}), akk = empty({b, hv, t, chunk});
    auto w = empty({b, hv, t, kd}), u = empty({b, hv, t, vd});
    auto qg = empty(composed && !save ? std::vector<int64_t>{1} : std::vector<int64_t>{b, hv, t, kd});
    auto kg = empty({b, hv, t, kd}), vn = empty({b, hv, t, vd});
    auto h = empty({b, nc, hv, kd, vd});
    if (!composed) {
        const auto bh = ToHeadMajor(beta, packed, sequenceMajor);
        const auto stateIn = stateVFirst && initial.defined() ? initial.transpose(-1, -2).contiguous() : initial;
        const bool split = GetCurrentNpuArch() == 3510 && nc > 1 && (cu.defined() || t % chunk);
        auto stateOut = empty(finalRequested || split ? std::vector<int64_t>{sequences, hv, kd, vd} :
            std::vector<int64_t>{1}, at::kFloat);
        auto qgs = empty(split ? std::vector<int64_t>{b, hv, t, vd} : std::vector<int64_t>{1});
        auto seed = empty(qgs.sizes().vec());
        if (!save && !split) {
            w = empty({1}); u = empty({1}); qg = empty({1}); kg = empty({1}); vn = empty({1});
            if (gate) gk = empty({1}, at::kFloat);
            if (!statesRequested) h = empty({1});
        }
        const auto inputs = MakeInputList({packed ? ToHeadMajor(q, true, sequenceMajor) : q,
            packed ? ToHeadMajor(k, true, sequenceMajor) : k, packed ? ToHeadMajor(v, true, sequenceMajor) : v,
            packed ? ToHeadMajor(g, true, sequenceMajor) : g, bh, alog, bias, stateIn, cu, ci});
        const Tensors outputs{packed ? out.unsqueeze(0) : out, stateOut, gk, aqk, akk,
            w, u, qg, kg, vn, h, qgs, seed};
        for (int64_t stage = split ? 0 : -1; stage < (split ? 4 : 0); ++stage) {
            RunChunkKdaFwdKernel(inputs, outputs, !packed && sequenceMajor ? "BSND" : "BNSD",
                scale, chunk, safe, lower, gate, false, stage);
        }
        if (final.defined()) final.copy_(stateVFirst ? stateOut.transpose(-1, -2) : stateOut);
        if (stateVFirst && (save || statesRequested)) h = h.transpose(-1, -2).contiguous();
    } else {
        auto squeeze = [&](const at::Tensor &value) { return packed ? value.squeeze(0) : value; };
        const int64_t mode = save ? 2 : 3;
        auto qgs = empty(w.sizes().vec());
        const auto headShape = packed ? std::vector<int64_t>{hk, t, kd} : std::vector<int64_t>{b, hk, t, kd};
        const auto normShape = packed ? std::vector<int64_t>{hk, t} : std::vector<int64_t>{b, hk, t};
        const auto betaShape = packed ? std::vector<int64_t>{hv, t} : std::vector<int64_t>{b, hv, t};
        auto qhat = empty(save ? headShape : std::vector<int64_t>{1});
        auto khat = empty(qhat.sizes().vec());
        auto qr = empty(save ? normShape : std::vector<int64_t>{1}, at::kFloat);
        auto kr = empty(qr.sizes().vec(), at::kFloat);
        auto be = empty(save ? betaShape : std::vector<int64_t>{1}, at::kFloat);
        const Tensors outputs{squeeze(gk), squeeze(aqk), squeeze(akk), squeeze(w), squeeze(u),
            save ? squeeze(qg) : empty({1}), squeeze(kg), squeeze(qgs), qhat, khat, qr, kr, be};
        ChunkKdaFwdPrepare::RunChunkKdaFwdPrepareKernel(MakeInputList({q, k, v, g, beta, alog, bias, cu, ci}), outputs,
            layout, scale, chunk, 1e-6, false, gate, false, false, safe, lower, true, mode);
        ChunkFwdH::RunChunkFwdHKernel(MakeInputList({kg, w, u, {}, gk, initial, cu, ci}),
            Tensors{h, vn, final.defined() ? final : empty({1}, at::kFloat)}, finalRequested,
            chunk, true, true, stateVFirst, b, t, hv, hv, kd, vd, counts, "BNSD");
        ChunkKdaFwdFinalize::RunChunkKdaFwdFinalizeKernel(MakeInputList({squeeze(qgs), squeeze(aqk), vn, h, cu, ci}),
            Tensors{out}, packed ? "TND" : "BSND", stateVFirst);
    }
    auto result = [&](const at::Tensor &value, bool present = true) -> OptionalTensor {
        return present ? OptionalTensor(packed ? value.squeeze(0) : value) : c10::nullopt;
    };
    return {out, final.defined() ? OptionalTensor(final) : c10::nullopt, result(gk, !gate || save),
        packed ? aqk.squeeze(0) : aqk, packed ? akk.squeeze(0) : akk, result(w, save), result(u, save),
        result(qg, save), result(kg, save), result(vn, save), result(h, save || statesRequested), initialState};
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_kda_fwd", chunk_kda_fwd_npu);
}

}
} // namespace ascend_ops

#endif
#endif

#else
/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <type_traits>

#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>
#include "acl/acl.h"
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_host/chunk_gated_delta_rule_fwd_h_tiling_processor.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_kernel/arch35/gemm/kernel/gdn_fwd_h_kernel.hpp"
#else
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_kernel/gemm/kernel/gdn_fwd_h_kernel.hpp"
#endif

#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_post_wu.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_prepare.h"
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd_finalize.h"

namespace ascend_ops::ChunkKdaFwdDirect {
namespace {

constexpr uint64_t WORKSPACE_ALIGN = 512;
constexpr uint64_t SOLVE_SCRATCH_SLOTS = 5;
constexpr uint64_t SOLVE_PIPELINE_DEPTH = 4;
constexpr uint64_t SCORE_QUEUE_SLOTS = 4;
constexpr uint64_t SCORE_SCRATCH_PLANES = 3;

struct DirectKdaTilingData {
    int64_t batch;
    int64_t seqNum;
    int64_t qHeadNum;
    int64_t vHeadNum;
    int64_t seqlen;
    int64_t kHeadDim;
    int64_t vHeadDim;
    int64_t chunkSize;
    int64_t totalChunks;
    float scale;
    bool hasInitialState;
    bool outputFinalState;
    bool isVarLen;
    bool safeGate;
    bool inputSequenceMajor;
    bool fusePostWu;
    bool skipPostWu;
    int64_t prepareUsedCoreNum;
    int64_t prepareQgScaledOffset;
    int64_t prepareWSeedOffset;
    int64_t prepareUSeedOffset;
    int64_t prepareAqkFp32Offset;
    int64_t prepareAkkFp32Offset;
    int64_t prepareScratchOffset;
    int64_t postWuUsedCoreNum;
    int64_t postWuQgScaledOffset;
    int64_t postWuWSeedOffset;
    int64_t postWuUSeedOffset;
    int64_t postWuScratchOffset;
    int64_t fwdHBatch;
    int64_t fwdHSeqlen;
    int64_t fwdHKNumHead;
    int64_t fwdHVNumHead;
    int64_t fwdHKHeadDim;
    int64_t fwdHVHeadDim;
    int64_t fwdHChunkSize;
    bool fwdHUseInitialState;
    bool fwdHStoreFinalState;
    int64_t fwdHIsVariedLen;
    int64_t fwdHShapeBatch;
    int64_t fwdHTokenBatch;
    int64_t fwdHVWorkspaceOffset;
    int64_t fwdHVUpdateWorkspaceOffset;
    int64_t fwdHKDecayWorkspaceOffset;
    int64_t fwdHHWorkspaceOffset;
    int64_t fwdHNumSeqWorkspaceOffset;
    int64_t fwdHNumChunksWorkspaceOffset;
    int64_t fwdHWorkspaceBaseOffset;
    int64_t outputUsedCoreNum;
    int64_t outputQgScaledOffset;
    int64_t outputScratchOffset;
};

struct DirectOutputs {
    at::Tensor attnOut;
    at::Tensor finalState;
    at::Tensor aqk;
    at::Tensor akk;
    at::Tensor w;
    at::Tensor u;
    at::Tensor qg;
    at::Tensor kg;
    at::Tensor vNew;
    at::Tensor h;
};

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t size) : size_(size)
    {
        if (size_ == 0) {
            return;
        }
        auto ret = aclrtMalloc(&ptr_, size_, ACL_MEM_MALLOC_HUGE_FIRST);
        TORCH_CHECK(ret == ACL_SUCCESS, "chunk_kda_fwd_direct: device allocation failed: ", ret);
    }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    ~DeviceBuffer()
    {
        if (ptr_ != nullptr) {
            aclrtFree(ptr_);
        }
    }

    void *Get() const
    {
        return ptr_;
    }

    size_t Size() const
    {
        return size_;
    }

private:
    void *ptr_ = nullptr;
    size_t size_ = 0;
};

uint64_t AlignUp(uint64_t value)
{
    return (value + WORKSPACE_ALIGN - 1) / WORKSPACE_ALIGN * WORKSPACE_ALIGN;
}

template <bool SAFE_GATE, typename T>
__global__ __aicore__ void ChunkKdaPrepareDirectKernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk, GM_ADDR beta, GM_ADDR initialState,
    GM_ADDR aqk, GM_ADDR akk, GM_ADDR qg, GM_ADDR kg,
    GM_ADDR workspace, DirectKdaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
    AscendC::TPipe pipe;
    KdaPrepare::RunChunkKdaPrepare<SAFE_GATE, T, float, float>(
        q, k, v, gk, beta, nullptr, nullptr, nullptr, aqk, akk, qg,
        userWorkspace + tiling.prepareQgScaledOffset,
        userWorkspace + tiling.prepareWSeedOffset,
        userWorkspace + tiling.prepareUSeedOffset,
        kg, userWorkspace, tiling, pipe);
}

template <typename T>
__global__ __aicore__ void ChunkKdaPostWuDirectKernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk, GM_ADDR beta, GM_ADDR initialState,
    GM_ADDR akk, GM_ADDR w, GM_ADDR u, GM_ADDR kg, GM_ADDR vNew,
    GM_ADDR workspace, DirectKdaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
    AscendC::TPipe pipe;
    KdaPostWu::RunChunkKdaPostWu<T, float, float>(
        q, k, v, gk, beta, initialState, nullptr, nullptr,
        userWorkspace + tiling.postWuWSeedOffset, akk,
        userWorkspace + tiling.postWuUSeedOffset,
        w, u, kg, vNew, userWorkspace, tiling, pipe);
}

template <typename T, typename TileShapes>
__aicore__ inline void RunChunkKdaFwdHDirect(
    GM_ADDR kg, GM_ADDR w, GM_ADDR u, GM_ADDR gk, GM_ADDR initialState,
    GM_ADDR h, GM_ADDR vNew, GM_ADDR finalState, GM_ADDR userWorkspace,
    const DirectKdaTilingData &tiling)
{
    ChunkGatedDeltaRuleFwdHTilingData stateTiling{};
    stateTiling.batch = tiling.fwdHBatch;
    stateTiling.seqlen = tiling.fwdHSeqlen;
    stateTiling.kNumHead = tiling.fwdHKNumHead;
    stateTiling.vNumHead = tiling.fwdHVNumHead;
    stateTiling.kHeadDim = tiling.fwdHKHeadDim;
    stateTiling.vHeadDim = tiling.fwdHVHeadDim;
    stateTiling.chunkSize = tiling.fwdHChunkSize;
    stateTiling.useInitialState = tiling.fwdHUseInitialState;
    stateTiling.storeFinalState = tiling.fwdHStoreFinalState;
    stateTiling.isVariedLen = tiling.fwdHIsVariedLen;
    stateTiling.shapeBatch = tiling.fwdHShapeBatch;
    stateTiling.tokenBatch = tiling.fwdHTokenBatch;
    stateTiling.vWorkspaceOffset = tiling.fwdHVWorkspaceOffset;
    stateTiling.vUpdateWorkspaceOffset = tiling.fwdHVUpdateWorkspaceOffset;
    stateTiling.kDecayWorkspaceOffset = tiling.fwdHKDecayWorkspaceOffset;
    stateTiling.hWorkspaceOffset = tiling.fwdHHWorkspaceOffset;
    stateTiling.numSeqWorkspaceOffset = tiling.fwdHNumSeqWorkspaceOffset;
    stateTiling.numChunksWorkspaceOffset = tiling.fwdHNumChunksWorkspaceOffset;
    stateTiling.useG = false;
    stateTiling.useGk = true;

    using FwdHKernel = Catlass::Gemm::Kernel::GDNFwdHKernel<
        T, float, float, float, TileShapes, true, false, true>;
    FwdHKernel stateOp;
    stateOp.InitFromData(kg, w, u, gk, gk, initialState, nullptr, nullptr,
                         h, vNew, finalState, stateTiling,
                         userWorkspace + tiling.fwdHWorkspaceBaseOffset);
    stateOp.Process();
}

template <typename T>
__global__ __aicore__ void ChunkKdaFwdHDirectKernel(
    GM_ADDR kg, GM_ADDR w, GM_ADDR u, GM_ADDR gk, GM_ADDR initialState,
    GM_ADDR h, GM_ADDR vNew, GM_ADDR finalState, GM_ADDR workspace,
    DirectKdaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
    if (tiling.vHeadDim > 128) {
        RunChunkKdaFwdHDirect<T, Catlass::Gemm::Kernel::GDNFwdHTileShapes256>(
            kg, w, u, gk, initialState, h, vNew, finalState, userWorkspace, tiling);
    } else {
        RunChunkKdaFwdHDirect<T, Catlass::Gemm::Kernel::GDNFwdHTileShapes128>(
            kg, w, u, gk, initialState, h, vNew, finalState, userWorkspace, tiling);
    }
}

template <typename T>
__global__ __aicore__ void ChunkKdaOutputDirectKernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gk, GM_ADDR beta, GM_ADDR initialState,
    GM_ADDR aqk, GM_ADDR vNew, GM_ADDR h, GM_ADDR attnOut, GM_ADDR workspace,
    DirectKdaTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
    AscendC::TPipe pipe;
    KdaFinalize::RunChunkKdaOutput<T, float, float>(
        q, k, v, gk, beta, initialState, nullptr, nullptr,
        userWorkspace + tiling.outputQgScaledOffset, aqk, vNew, h, attnOut,
        userWorkspace, tiling, pipe);
}

template <bool SAFE_GATE, typename T>
void LaunchStages(
    uint32_t blockDim, aclrtStream stream, const DirectKdaTilingData &tiling,
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &gk,
    const at::Tensor &beta, const c10::optional<at::Tensor> &initialState,
    DirectOutputs &outputs, const DeviceBuffer &workspace)
{
    auto ptr = [](const at::Tensor &tensor) -> GM_ADDR {
        return tensor.defined() ? (GM_ADDR)tensor.data_ptr() : nullptr;
    };
    GM_ADDR initialPtr = initialState.has_value() ?
        (GM_ADDR)initialState.value().data_ptr() : nullptr;
    ChunkKdaPrepareDirectKernel<SAFE_GATE, T><<<blockDim, nullptr, stream>>>(
        ptr(q), ptr(k), ptr(v), ptr(gk), ptr(beta), initialPtr,
        ptr(outputs.aqk), ptr(outputs.akk), ptr(outputs.qg), ptr(outputs.kg),
        (GM_ADDR)workspace.Get(), tiling);
    ChunkKdaPostWuDirectKernel<T><<<blockDim, nullptr, stream>>>(
        ptr(q), ptr(k), ptr(v), ptr(gk), ptr(beta), initialPtr,
        ptr(outputs.akk), ptr(outputs.w), ptr(outputs.u), ptr(outputs.kg),
        ptr(outputs.vNew), (GM_ADDR)workspace.Get(), tiling);
    ChunkKdaFwdHDirectKernel<T><<<blockDim, nullptr, stream>>>(
        ptr(outputs.kg), ptr(outputs.w), ptr(outputs.u), ptr(gk), initialPtr,
        ptr(outputs.h), ptr(outputs.vNew), ptr(outputs.finalState),
        (GM_ADDR)workspace.Get(), tiling);
    ChunkKdaOutputDirectKernel<T><<<blockDim, nullptr, stream>>>(
        ptr(q), ptr(k), ptr(v), ptr(gk), ptr(beta), initialPtr,
        ptr(outputs.aqk), ptr(outputs.vNew), ptr(outputs.h), ptr(outputs.attnOut),
        (GM_ADDR)workspace.Get(), tiling);
}

DirectOutputs MakeOutputs(
    const at::Tensor &q, const at::Tensor &v, int64_t chunkSize, bool outputFinalState)
{
    int64_t batch = q.size(0);
    int64_t hv = v.size(1);
    int64_t seqlen = q.size(2);
    int64_t kdim = q.size(3);
    int64_t vdim = v.size(3);
    int64_t totalChunks = (seqlen + chunkSize - 1) / chunkSize;
    auto fp32 = q.options().dtype(at::kFloat);
    return {
        at::empty({batch, seqlen, hv, vdim}, q.options()),
        outputFinalState ? at::empty({batch, hv, kdim, vdim}, fp32) : at::empty({1}, fp32),
        at::empty({batch, hv, seqlen, chunkSize}, q.options()),
        at::empty({batch, hv, seqlen, chunkSize}, q.options()),
        at::empty({batch, hv, seqlen, kdim}, q.options()),
        at::empty({batch, hv, seqlen, vdim}, q.options()),
        at::empty({batch, hv, seqlen, kdim}, q.options()),
        at::empty({batch, hv, seqlen, kdim}, q.options()),
        at::empty({batch, hv, seqlen, vdim}, q.options()),
        at::empty({batch, totalChunks, hv, kdim, vdim}, q.options()),
    };
}

void CheckInputs(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &gk,
    const at::Tensor &beta, const c10::optional<at::Tensor> &initialState, int64_t chunkSize)
{
    TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1,
                "chunk_kda_fwd_direct: inputs must be NPU tensors");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                    gk.is_contiguous() && beta.is_contiguous(),
                "chunk_kda_fwd_direct: BNSD inputs must be contiguous");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && gk.dim() == 4 && beta.dim() == 3,
                "chunk_kda_fwd_direct: only dense BNSD rank-4 inputs are supported by this route");
    TORCH_CHECK(q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16,
                "chunk_kda_fwd_direct: q/k/v must be float16 or bfloat16");
    TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(),
                "chunk_kda_fwd_direct: q/k/v dtype must match");
    TORCH_CHECK(gk.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat,
                "chunk_kda_fwd_direct: the direct route currently requires FP32 gk/beta");
    TORCH_CHECK(q.sizes() == k.sizes(), "chunk_kda_fwd_direct: q and k shapes must match");
    TORCH_CHECK(chunkSize == 64 || chunkSize == 128,
                "chunk_kda_fwd_direct: chunk_size must be 64 or 128");
    TORCH_CHECK(q.size(3) == 128 && (v.size(3) == 128 || v.size(3) == 256),
                "chunk_kda_fwd_direct: K must be 128 and V must be 128 or 256");
    TORCH_CHECK(v.size(0) == q.size(0) && v.size(2) == q.size(2) &&
                    gk.size(0) == q.size(0) && gk.size(1) == v.size(1) &&
                    gk.size(2) == q.size(2) && gk.size(3) == q.size(3) &&
                    beta.size(0) == q.size(0) && beta.size(1) == v.size(1) &&
                    beta.size(2) == q.size(2),
                "chunk_kda_fwd_direct: v/gk/beta shape mismatch");
    TORCH_CHECK(v.size(1) >= q.size(1) && v.size(1) % q.size(1) == 0,
                "chunk_kda_fwd_direct: H_v must be divisible by H_k");
    if (initialState.has_value()) {
        TORCH_CHECK(initialState.value().scalar_type() == at::kFloat && initialState.value().is_contiguous(),
                    "chunk_kda_fwd_direct: initial_state must be contiguous FP32");
        TORCH_CHECK(initialState.value().sizes() ==
                        at::IntArrayRef({q.size(0), v.size(1), q.size(3), v.size(3)}),
                    "chunk_kda_fwd_direct: initial_state shape mismatch");
    }
}

using DirectReturn = std::tuple<
    at::Tensor, c10::optional<at::Tensor>, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>>;

DirectReturn
ChunkKdaFwdDirectMeta(
    const at::Tensor &q, const at::Tensor &, const at::Tensor &v, const at::Tensor &gk,
    const at::Tensor &, double, int64_t chunkSize,
    const c10::optional<at::Tensor> &initialState, bool outputFinalState, bool safeGate)
{
    (void)safeGate;
    auto outputs = MakeOutputs(q, v, chunkSize, outputFinalState);
    c10::optional<at::Tensor> finalState = outputFinalState ?
        c10::optional<at::Tensor>(outputs.finalState) : c10::nullopt;
    return {outputs.attnOut, finalState, gk, outputs.aqk, outputs.akk, outputs.w,
            outputs.u, outputs.qg, outputs.kg, outputs.vNew, outputs.h, initialState};
}


DirectReturn
ChunkKdaFwdDirectNpu(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &gk,
    const at::Tensor &beta, double scale, int64_t chunkSize,
    const c10::optional<at::Tensor> &initialState, bool outputFinalState, bool safeGate)
{
    const c10::OptionalDeviceGuard guard(q.device());
    CheckInputs(q, k, v, gk, beta, initialState, chunkSize);
    DirectOutputs outputs = MakeOutputs(q, v, chunkSize, outputFinalState);

    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, "chunk_kda_fwd_direct: PlatformAscendCManager is null");
    uint32_t blockDim = static_cast<uint32_t>(platform->GetCoreNumAic());
    size_t sysWorkspace = static_cast<size_t>(platform->GetLibApiWorkSpaceSize());
    int64_t totalChunks = (q.size(2) + chunkSize - 1) / chunkSize;
    const uint64_t dataBytes = q.element_size();
    const uint64_t tokenHeadCount =
        static_cast<uint64_t>(q.size(0)) * v.size(1) * q.size(2);
    const uint64_t qgScaledOffset = 0;
    const uint64_t qgScaledBytes = tokenHeadCount * q.size(3) * dataBytes;
    const uint64_t phaseBaseOffset = AlignUp(qgScaledBytes);
    const uint64_t wSeedOffset = phaseBaseOffset;
    const uint64_t uSeedOffset = AlignUp(wSeedOffset + qgScaledBytes);
    const uint64_t uSeedBytes = tokenHeadCount * v.size(3) * dataBytes;
    const uint64_t aqkFp32Offset = AlignUp(uSeedOffset + uSeedBytes);
    const uint64_t matrixFp32Bytes = tokenHeadCount * chunkSize * sizeof(float);
    const uint64_t akkFp32Offset = AlignUp(aqkFp32Offset + matrixFp32Bytes);
    const uint64_t prepareScratchOffset = AlignUp(akkFp32Offset + matrixFp32Bytes);
    const uint64_t solvePipelineDepth = safeGate ? SOLVE_PIPELINE_DEPTH : 1;
    const uint64_t solveScratch = static_cast<uint64_t>(blockDim) * solvePipelineDepth *
                                  SOLVE_SCRATCH_SLOTS * chunkSize * chunkSize * sizeof(float);
    const uint64_t scoreScratch = static_cast<uint64_t>(blockDim) * SCORE_QUEUE_SLOTS *
                                  SCORE_SCRATCH_PLANES * chunkSize * q.size(3) * dataBytes;
    const uint64_t prepareEnd = prepareScratchOffset + AlignUp(solveScratch) + scoreScratch;
    const uint64_t postScratchOffset = AlignUp(uSeedOffset + uSeedBytes);
    const uint64_t postScratchBytes = static_cast<uint64_t>(q.size(0)) * v.size(1) *
                                      totalChunks * chunkSize * q.size(3) * sizeof(float);
    const uint64_t postEnd = postScratchOffset + postScratchBytes;

    optiling::ChunkGatedDeltaRuleFwdHTilingContext stateContext{};
    stateContext.seqlen = q.size(2);
    stateContext.kNumHead = v.size(1);
    stateContext.kHeadDim = q.size(3);
    stateContext.vNumHead = v.size(1);
    stateContext.vHeadDim = v.size(3);
    stateContext.shapeBatchDim = q.size(0);
    stateContext.hasCuSeqlens = false;
    stateContext.cuSeqlensDim0 = 0;
    stateContext.dataType = q.scalar_type() == at::kBFloat16 ?
        optiling::GDN_FWD_H_DTYPE_BF16 : optiling::GDN_FWD_H_DTYPE_FP16;
    stateContext.gDataType = optiling::GDN_FWD_H_DTYPE_FP32;
    stateContext.useInitialState = initialState.has_value();
    stateContext.stateDataType = optiling::GDN_FWD_H_DTYPE_FP32;
    stateContext.useG = false;
    stateContext.useGk = true;
    stateContext.storeFinalState = outputFinalState;
    stateContext.chunkSize = chunkSize;
    stateContext.aicCoreNum = blockDim;
    stateContext.libApiWorkSpaceSize = 0;
    ChunkGatedDeltaRuleFwdHTilingData stateTilingHost{};
    size_t stateWorkspaceSize = 0;
    uint32_t stateBlockDim = 0;
    optiling::ChunkGatedDeltaRuleFwdHTilingProcessor(stateContext).Process(
        stateTilingHost, stateBlockDim, stateWorkspaceSize);
    TORCH_CHECK(stateBlockDim == blockDim, "chunk_kda_fwd_direct: inconsistent state block dim");

    const uint64_t stateEnd = phaseBaseOffset + stateWorkspaceSize;
    const uint64_t outputScratchOffset = phaseBaseOffset;
    const uint64_t outputElements = tokenHeadCount * v.size(3);
    const uint64_t outputEnd = outputScratchOffset + 2 * outputElements * sizeof(float);
    const uint64_t userWorkspaceBytes = AlignUp(std::max({prepareEnd, postEnd, stateEnd, outputEnd}));
    DeviceBuffer workspace(sysWorkspace + userWorkspaceBytes);

    DirectKdaTilingData tiling{};
    tiling.batch = q.size(0);
    tiling.seqNum = q.size(0);
    tiling.qHeadNum = q.size(1);
    tiling.vHeadNum = v.size(1);
    tiling.seqlen = q.size(2);
    tiling.kHeadDim = q.size(3);
    tiling.vHeadDim = v.size(3);
    tiling.chunkSize = chunkSize;
    tiling.totalChunks = totalChunks;
    tiling.scale = static_cast<float>(scale);
    tiling.hasInitialState = false;
    tiling.outputFinalState = outputFinalState;
    tiling.isVarLen = false;
    tiling.safeGate = safeGate;
    tiling.inputSequenceMajor = false;
    tiling.fusePostWu = false;
    tiling.skipPostWu = false;
    tiling.prepareUsedCoreNum = static_cast<int64_t>(blockDim);
    tiling.prepareQgScaledOffset = static_cast<int64_t>(qgScaledOffset);
    tiling.prepareWSeedOffset = static_cast<int64_t>(wSeedOffset);
    tiling.prepareUSeedOffset = static_cast<int64_t>(uSeedOffset);
    tiling.prepareAqkFp32Offset = static_cast<int64_t>(aqkFp32Offset);
    tiling.prepareAkkFp32Offset = static_cast<int64_t>(akkFp32Offset);
    tiling.prepareScratchOffset = static_cast<int64_t>(prepareScratchOffset);
    tiling.postWuUsedCoreNum = static_cast<int64_t>(blockDim);
    tiling.postWuQgScaledOffset = static_cast<int64_t>(qgScaledOffset);
    tiling.postWuWSeedOffset = static_cast<int64_t>(wSeedOffset);
    tiling.postWuUSeedOffset = static_cast<int64_t>(uSeedOffset);
    tiling.postWuScratchOffset = static_cast<int64_t>(postScratchOffset);
    tiling.fwdHBatch = stateTilingHost.batch;
    tiling.fwdHSeqlen = stateTilingHost.seqlen;
    tiling.fwdHKNumHead = stateTilingHost.kNumHead;
    tiling.fwdHVNumHead = stateTilingHost.vNumHead;
    tiling.fwdHKHeadDim = stateTilingHost.kHeadDim;
    tiling.fwdHVHeadDim = stateTilingHost.vHeadDim;
    tiling.fwdHChunkSize = stateTilingHost.chunkSize;
    tiling.fwdHUseInitialState = stateTilingHost.useInitialState;
    tiling.fwdHStoreFinalState = stateTilingHost.storeFinalState;
    tiling.fwdHIsVariedLen = stateTilingHost.isVariedLen;
    tiling.fwdHShapeBatch = stateTilingHost.shapeBatch;
    tiling.fwdHTokenBatch = stateTilingHost.tokenBatch;
    tiling.fwdHVWorkspaceOffset = stateTilingHost.vWorkspaceOffset;
    tiling.fwdHVUpdateWorkspaceOffset = stateTilingHost.vUpdateWorkspaceOffset;
    tiling.fwdHKDecayWorkspaceOffset = stateTilingHost.kDecayWorkspaceOffset;
    tiling.fwdHHWorkspaceOffset = stateTilingHost.hWorkspaceOffset;
    tiling.fwdHNumSeqWorkspaceOffset = stateTilingHost.numSeqWorkspaceOffset;
    tiling.fwdHNumChunksWorkspaceOffset = stateTilingHost.numChunksWorkspaceOffset;
    tiling.fwdHWorkspaceBaseOffset = static_cast<int64_t>(phaseBaseOffset);
    tiling.outputUsedCoreNum = static_cast<int64_t>(blockDim);
    tiling.outputQgScaledOffset = static_cast<int64_t>(qgScaledOffset);
    tiling.outputScratchOffset = static_cast<int64_t>(outputScratchOffset);

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto ret = aclrtMemsetAsync(workspace.Get(), workspace.Size(), 0, workspace.Size(), stream);
    TORCH_CHECK(ret == ACL_SUCCESS, "chunk_kda_fwd_direct: workspace memset failed: ", ret);

    auto launch = [&]() -> int {
        if (q.scalar_type() == at::kBFloat16) {
            if (safeGate) {
                LaunchStages<true, bfloat16_t>(
                    blockDim, stream, tiling, q, k, v, gk, beta, initialState, outputs, workspace);
            } else {
                LaunchStages<false, bfloat16_t>(
                    blockDim, stream, tiling, q, k, v, gk, beta, initialState, outputs, workspace);
            }
        } else if (safeGate) {
            LaunchStages<true, half>(
                blockDim, stream, tiling, q, k, v, gk, beta, initialState, outputs, workspace);
        } else {
            LaunchStages<false, half>(
                blockDim, stream, tiling, q, k, v, gk, beta, initialState, outputs, workspace);
        }
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("ChunkKdaFwdDirect", launch);
    c10_npu::getCurrentNPUStream().synchronize();

    c10::optional<at::Tensor> finalState = outputFinalState ?
        c10::optional<at::Tensor>(outputs.finalState) : c10::nullopt;
    return {outputs.attnOut, finalState, gk, outputs.aqk, outputs.akk, outputs.w, outputs.u,
            outputs.qg, outputs.kg, outputs.vNew, outputs.h, initialState};
}

} // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("chunk_kda_fwd_direct(Tensor q, Tensor k, Tensor v, Tensor gk, Tensor beta, "
          "float scale, int chunk_size, *, Tensor? initial_state=None, bool output_final_state=True, "
          "bool safe_gate=False) "
          "-> (Tensor, Tensor?, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("chunk_kda_fwd_direct", ChunkKdaFwdDirectMeta);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_kda_fwd_direct", ChunkKdaFwdDirectNpu);
}

} // namespace ascend_ops::ChunkKdaFwdDirect

#endif
