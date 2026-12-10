/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#pragma once
#include <cstdint>
#include <cstring>
#include <variant>
#include <vector>

namespace gert { class TilingContext; }

namespace ascend_ops::NativeLaunch {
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
struct RawPlan {
    std::vector<uint8_t> data;
    uint32_t blocks;
    uint64_t key;
    size_t workspaceBytes;
};
using TileFunction = RawPlan (*)(const Metadata &, const Metadata &, const std::vector<Attribute> &, size_t);
RawPlan TileHost(const char *name, uint32_t (*function)(gert::TilingContext *), const Metadata &inputs, const Metadata &outputs,
                 const std::vector<Attribute> &attributes, size_t capacity);
int64_t CurrentArch();
} // namespace ascend_ops::NativeLaunch
