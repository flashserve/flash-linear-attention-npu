/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#pragma once
#include <cstdint>
#include <cstring>
#include <variant>
#include <vector>

namespace ascend_ops::gdn {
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
enum class Stage { FwdH, FwdO, GdnPrepare };
struct RawPlan {
    std::vector<uint8_t> data;
    uint32_t blocks;
    uint64_t key;
    size_t workspaceBytes;
};
RawPlan TileHost(Stage stage, const Metadata &inputs, const Metadata &outputs,
                 const std::vector<Attribute> &attributes, size_t capacity);
int64_t CurrentArch();
} // namespace ascend_ops::gdn

/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#pragma once
#include <cstdint>
#include <stdexcept>
#include <type_traits>
namespace ascend_ops::gdn {
template <int First, int... Rest, class Function>
bool Select(Function &&function)
{
    if (function(std::integral_constant<int, First>{})) return true;
    if constexpr (sizeof...(Rest)) return Select<Rest...>(function);
    return false;
}
struct LaunchArguments {
    uint32_t blocks;
    uint64_t key;
    void *stream;
    uint8_t *pointers[32]{};
};
void LaunchFwdH(const LaunchArguments &);
void LaunchFwdO(const LaunchArguments &);
void LaunchGdnPrepareBf16(const LaunchArguments &);
void LaunchGdnPrepareFp32(const LaunchArguments &);
}
