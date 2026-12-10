/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "direct_launch.h"
#include "acl/acl.h"
#include "tiling/context/context_builder.h"
#include "platform/platform_ascendc.h"
#include <stdexcept>

namespace optiling {
ge::graphStatus Tiling4ChunkKdaFwd(gert::TilingContext *);
ge::graphStatus Tiling4ChunkKdaFwdPrepare(gert::TilingContext *);
ge::graphStatus Tiling4ChunkKdaFwdFinalize(gert::TilingContext *);
ge::graphStatus Tiling4ChunkFwdH(gert::TilingContext *);
}

namespace ascend_ops::NativeLaunch {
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
RawPlan TileHost(const char *name,
                 const Metadata &inputs, const Metadata &outputs,
                 const std::vector<Attribute> &attributes, size_t capacity)
{
    // Reuse the original tilers, including their validation and workspace rules.
    uint32_t (*function)(gert::TilingContext *) = nullptr;
    if (std::strcmp(name, "ChunkKdaFwd") == 0) function = optiling::Tiling4ChunkKdaFwd;
    else if (std::strcmp(name, "ChunkKdaFwdPrepare") == 0) function = optiling::Tiling4ChunkKdaFwdPrepare;
    else if (std::strcmp(name, "ChunkKdaFwdFinalize") == 0) function = optiling::Tiling4ChunkKdaFwdFinalize;
    else if (std::strcmp(name, "ChunkFwdH") == 0) function = optiling::Tiling4ChunkFwdH;
    else throw std::runtime_error("unknown KDA forward dependency");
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
} // namespace ascend_ops::NativeLaunch
