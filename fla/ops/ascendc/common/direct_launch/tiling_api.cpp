#include "tiling_api.h"
#include "acl/acl_rt.h"
#include "tiling/context/context_builder.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstring>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
thread_local std::string lastError;
std::mutex registryMutex;
context_ascendc::OpTilingRegistry registry;
std::set<std::string> loadedLibraries;

gert::StorageShape Shape(const FlaDirectTensorDesc &desc)
{
    if (desc.rank > 8 || desc.reserved != 0) throw std::runtime_error("invalid tensor descriptor");
    gert::StorageShape result;
    for (uint32_t i = 0; i < desc.rank; ++i) {
        if (desc.shape[i] < 0) throw std::runtime_error("negative tensor dimension");
        result.MutableOriginShape().AppendDim(desc.shape[i]);
        result.MutableStorageShape().AppendDim(desc.shape[i]);
    }
    return result;
}
}

extern "C" const char *FlaDirectTilingLastError() { return lastError.c_str(); }

extern "C" uint32_t FlaDirectCurrentArch()
{
    const auto *platform = platform_ascendc::PlatformAscendCManager::GetInstance(aclrtGetSocName());
    if (!platform) return 0;
    if (platform->GetCurNpuArch() == NpuArch::DAV_2201) return 2201;
    if (platform->GetCurNpuArch() == NpuArch::DAV_3510) return 3510;
    return 0;
}

extern "C" int FlaDirectTile(const char *library, const char *op,
    const FlaDirectTensorDesc *inputs, uint32_t inputCount,
    const FlaDirectTensorDesc *outputs, uint32_t outputCount,
    const FlaDirectAttr *attrs, uint32_t attrCount,
    void *tiling, uint64_t capacity, FlaDirectTilingInfo *info)
{
    try {
        lastError.clear();
        if (!library || !op || !inputs || !outputs || (attrCount && !attrs) ||
            !tiling || !info || !capacity || capacity > 1024 * 1024 ||
            inputCount > 64 || outputCount > 64 || attrCount > 64) {
            throw std::runtime_error("invalid tiling envelope");
        }
        // These direct bundles are instantiated for the four issues' BF16,
        // chunk64 contract. Numeric-key stages do not encode QKV dtype, so
        // reject other dtypes here before they can select a BF16 binary.
        if (!inputCount || !inputs[0].present || inputs[0].dtype != ge::DT_BF16) {
            throw std::runtime_error("direct bundle requires a BF16 primary input");
        }
        for (uint32_t i = 0; i < attrCount; ++i) {
            if (attrs[i].name && std::strcmp(attrs[i].name, "chunk_size") == 0 &&
                (attrs[i].kind != 0 || attrs[i].integer != 64)) {
                throw std::runtime_error("direct bundle requires chunk_size=64");
            }
        }
        // Registry loading and CANN ContextBuilder share process state. Serialize
        // Host planning; the device launches remain asynchronous and independent.
        std::lock_guard<std::mutex> guard(registryMutex);
        if (!loadedLibraries.count(library)) {
            if (!registry.LoadTilingLibrary(library)) throw std::runtime_error("cannot load production tiling library");
            loadedLibraries.insert(library);
        }
        const auto tile = registry.GetTilingFunc(op);
        if (!tile) throw std::runtime_error(std::string("production tiler not found: ") + op);
        std::vector<uint32_t> instances;
        uint32_t physicalInputs = 0;
        for (uint32_t i = 0; i < inputCount; ++i) {
            if (inputs[i].present > 1) throw std::runtime_error("invalid optional input presence");
            instances.push_back(inputs[i].present);
            physicalInputs += inputs[i].present;
        }
        context_ascendc::ContextBuilder builder;
        builder.SetOpNameType(op, op).NodeIoNum(physicalInputs, outputCount).IrInstanceNum(instances);
        uint32_t physical = 0;
        for (uint32_t i = 0; i < inputCount; ++i) {
            const auto &desc = inputs[i];
            if (!desc.present) continue;
            const auto shape = Shape(desc);
            if (desc.host_values) {
                builder.AddInputTd(physical++, static_cast<ge::DataType>(desc.dtype),
                    ge::FORMAT_ND, ge::FORMAT_ND, shape, const_cast<void *>(desc.host_values));
            } else {
                builder.AddInputTd(physical++, static_cast<ge::DataType>(desc.dtype),
                    ge::FORMAT_ND, ge::FORMAT_ND, shape);
            }
        }
        for (uint32_t i = 0; i < outputCount; ++i) {
            if (!outputs[i].present) throw std::runtime_error("output descriptors must include tiler placeholders");
            builder.AddOutputTd(i, static_cast<ge::DataType>(outputs[i].dtype),
                ge::FORMAT_ND, ge::FORMAT_ND, Shape(outputs[i]));
        }
        for (uint32_t i = 0; i < attrCount; ++i) {
            const auto &attr = attrs[i];
            if (!attr.name) throw std::runtime_error("missing attribute name");
            switch (attr.kind) {
                case 0: builder.AddAttr(attr.name, attr.integer); break;
                case 1: builder.AddAttr(attr.name, bool(attr.integer)); break;
                case 2: builder.AddAttr(attr.name, float(attr.real)); break;
                case 3: {
                    // ContextBuilder 9.2 has no double overload. The production
                    // tilers read these eight bytes with GetAttrPointer<double>.
                    int64_t bits;
                    std::memcpy(&bits, &attr.real, sizeof(bits));
                    builder.AddAttr(attr.name, bits);
                    break;
                }
                case 4:
                    if (!attr.data) throw std::runtime_error("missing string attribute");
                    builder.AddAttr(attr.name, std::string(static_cast<const char *>(attr.data)));
                    break;
                case 5: {
                    if (attr.count && !attr.data) throw std::runtime_error("missing list attribute");
                    std::vector<int64_t> values;
                    if (attr.count) {
                        const auto *first = static_cast<const int64_t *>(attr.data);
                        values.assign(first, first + attr.count);
                    }
                    builder.AddAttr(attr.name, values);
                    break;
                }
                default: throw std::runtime_error("invalid attribute kind");
            }
        }
        const char *soc = aclrtGetSocName();
        if (!soc) throw std::runtime_error("cannot query current platform");
        builder.AddPlatformInfo(soc);
        auto data = gert::TilingData::CreateCap(capacity);
        auto workspace = gert::ContinuousVector::Create<size_t>(16);
        if (!data || !workspace) throw std::runtime_error("cannot allocate Host tiling buffers");
        builder.TilingData(data.get()).Workspace(reinterpret_cast<gert::ContinuousVector *>(workspace.get()));
        auto holder = builder.BuildTilingContext();
        if (!holder) throw std::runtime_error("cannot build production tiling context");
        // ContextBuilder 9.2 may leave non-leading output dtype fields at
        // DT_UNDEFINED. Forward the caller's metadata explicitly, including
        // optional output slots, before running production validation.
        auto *node = holder->MutableComputeNodeInfo();
        if (!node) throw std::runtime_error("missing production node metadata");
        for (uint32_t i = 0; i < outputCount; ++i) {
            auto *desc = node->MutableOutputTdInfo(i);
            if (!desc) throw std::runtime_error("missing output metadata");
            desc->SetDataType(static_cast<ge::DataType>(outputs[i].dtype));
        }
        auto *context = holder->GetContext<gert::TilingContext>();
        const auto status = tile(context);
        if (status != ge::GRAPH_SUCCESS) {
            throw std::runtime_error(std::string(op) + " production tiling failed: " + std::to_string(status));
        }
        const auto *raw = context->GetRawTilingData();
        if (!raw || raw->GetDataSize() > capacity) throw std::runtime_error("tiling exceeds caller capacity");
        const platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        if (platform.GetCurNpuArch() == NpuArch::DAV_2201) info->npu_arch = 2201;
        else if (platform.GetCurNpuArch() == NpuArch::DAV_3510) info->npu_arch = 3510;
        else throw std::runtime_error("direct launch requires DAV_2201 or DAV_3510");
        info->block_dim = context->GetBlockDim();
        info->tiling_key = context->GetTilingKey();
        info->workspace_bytes = context->GetWorkspaceSizes(1)[0];
        info->tiling_bytes = raw->GetDataSize();
        std::memcpy(tiling, raw->GetData(), raw->GetDataSize());
        return 0;
    } catch (const std::exception &error) {
        lastError = error.what();
        return 1;
    } catch (...) {
        lastError = "unknown Host tiling failure";
        return 1;
    }
}
