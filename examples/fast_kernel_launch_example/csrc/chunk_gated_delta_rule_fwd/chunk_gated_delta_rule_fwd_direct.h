// Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License.
#pragma once

#include <acl/acl.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace ascend_ops::gdn {

constexpr size_t MAX_LAUNCH_ARGS = 32;

// Private metadata boundary: no Torch/GE objects or std::string cross the
// distinct C++ ABIs used by PyTorch and the CANN SDK.
enum class TensorType {
    BF16,
    FLOAT,
    INT64,
    INT32,
};

struct TensorMetadata {
    bool defined;
    bool cpu;
    TensorType dtype;
    std::vector<int64_t> shape;
    uint8_t *data;
};

using Metadata = std::vector<TensorMetadata>;
using Attribute = std::pair<
    const char *,
    std::variant<int64_t, bool, double, float, const char *, std::vector<int64_t>>>;

enum class Stage {
    FWD_H,
    FWD_O,
    GDN_PREPARE,
};

struct RawPlan {
    std::vector<uint8_t> data;
    uint32_t blocks;
    uint64_t key;
    size_t workspaceBytes;
};

RawPlan TileHost(Stage stage, const Metadata &inputs, const Metadata &outputs,
                 const std::vector<Attribute> &attributes, size_t capacity);

template <int First, int... Rest, class Function>
bool Select(Function &&function)
{
    if (function(std::integral_constant<int, First>{})) {
        return true;
    }
    if constexpr (sizeof...(Rest) > 0) {
        return Select<Rest...>(function);
    }
    return false;
}

struct LaunchArguments {
    uint32_t blocks;
    uint64_t key;
    aclrtStream stream;
    uint8_t *pointers[MAX_LAUNCH_ARGS]{};
};

void LaunchFwdH(const LaunchArguments &args);
void LaunchFwdO(const LaunchArguments &args);
void LaunchGdnPrepareFp32(const LaunchArguments &args);

} // namespace ascend_ops::gdn
