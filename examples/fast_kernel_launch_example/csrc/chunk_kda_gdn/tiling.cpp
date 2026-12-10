/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "tiling.h"
#include "acl/acl.h"
#include "tiling/context/context_builder.h"
#include "platform/platform_ascendc.h"
#include <stdexcept>

namespace optiling {
ge::graphStatus Tiling4ChunkGdnBwdIntra(gert::TilingContext *);
ge::graphStatus Tiling4ChunkFwdH(gert::TilingContext *);
ge::graphStatus Tiling4ChunkGatedDeltaRuleBwdDhu(gert::TilingContext *);
ge::graphStatus Tiling4ChunkFwdO(gert::TilingContext *);
ge::graphStatus Tiling4ChunkKdaFwd(gert::TilingContext *);
ge::graphStatus Tiling4ChunkKdaFwdPrepare(gert::TilingContext *);
ge::graphStatus Tiling4ChunkKdaFwdFinalize(gert::TilingContext *);
ge::graphStatus Tiling4ChunkKdaBwdPrepare(gert::TilingContext *);
ge::graphStatus Tiling4ChunkKdaBwdFinalize(gert::TilingContext *);
ge::graphStatus Tiling4ChunkGatedDeltaRuleFwdPrepare(gert::TilingContext *);
ge::graphStatus Tiling4ChunkGatedDeltaRuleBwdFinalize(gert::TilingContext *);
}
namespace ascend_ops::KdaGdn {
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
RawPlan TileHost(Stage stage, const Metadata &inputs, const Metadata &outputs,
                 const std::vector<Attribute> &attributes, size_t capacity)
{
    const char *name = nullptr;
    ge::graphStatus (*function)(gert::TilingContext *) = nullptr;
    switch (stage) {
        case Stage::Intra: name = "ChunkGdnBwdIntra"; function = optiling::Tiling4ChunkGdnBwdIntra; break;
        case Stage::FwdH: name = "ChunkFwdH"; function = optiling::Tiling4ChunkFwdH; break;
        case Stage::Dhu: name = "ChunkGatedDeltaRuleBwdDhu"; function = optiling::Tiling4ChunkGatedDeltaRuleBwdDhu; break;
        case Stage::FwdO: name = "ChunkFwdO"; function = optiling::Tiling4ChunkFwdO; break;
        case Stage::KdaFwd: name = "ChunkKdaFwd"; function = optiling::Tiling4ChunkKdaFwd; break;
        case Stage::KdaFwdPrepare: name = "ChunkKdaFwdPrepare"; function = optiling::Tiling4ChunkKdaFwdPrepare; break;
        case Stage::KdaFwdFinalize: name = "ChunkKdaFwdFinalize"; function = optiling::Tiling4ChunkKdaFwdFinalize; break;
        case Stage::KdaBwdPrepare: name = "ChunkKdaBwdPrepare"; function = optiling::Tiling4ChunkKdaBwdPrepare; break;
        case Stage::KdaBwdFinalize: name = "ChunkKdaBwdFinalize"; function = optiling::Tiling4ChunkKdaBwdFinalize; break;
        case Stage::GdnPrepare: name = "ChunkGatedDeltaRuleFwdPrepare"; function = optiling::Tiling4ChunkGatedDeltaRuleFwdPrepare; break;
        case Stage::GdnFinalize: name = "ChunkGatedDeltaRuleBwdFinalize"; function = optiling::Tiling4ChunkGatedDeltaRuleBwdFinalize; break;
    }
    if (!function) throw std::runtime_error("unsupported direct-launch stage");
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
} // namespace ascend_ops::KdaGdn
