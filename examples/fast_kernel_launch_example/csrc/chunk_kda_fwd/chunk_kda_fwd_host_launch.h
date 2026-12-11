/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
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
RawPlan TileHost(const char *name, const Metadata &inputs, const Metadata &outputs,
                 const std::vector<Attribute> &attributes, size_t capacity);
int64_t CurrentArch();
} // namespace ascend_ops::NativeLaunch

namespace ascend_ops::NativeLaunch {
template <int First, int... Rest, class Function>
bool Select(Function &&function)
{
    if (function(std::integral_constant<int, First>{})) return true;
    if constexpr (sizeof...(Rest)) return Select<Rest...>(function);
    return false;
}
enum class LaunchType : uint8_t { Unknown, Bf16, Fp32 };
struct LaunchArguments {
    uint32_t blocks;
    uint64_t key;
    void *stream;
    uint8_t *pointers[32]{};
    LaunchType inputTypes[32]{};
};

template <class Function>
void DispatchType(LaunchType type, Function function)
{
    switch (type) {
        case LaunchType::Bf16: function(std::integral_constant<int, 10>{}); return;
        case LaunchType::Fp32: function(std::integral_constant<int, 30>{}); return;
        default: throw std::runtime_error("native launch requires BF16 or FP32 gate/beta");
    }
}
}

// Torch and the SDK Host context use different C++ ABIs. Kernel instances also
// need only the launch arguments, not Torch's headers or registration code.
#if !defined(DIRECT_HOST_TILING) && !defined(DIRECT_KERNEL_INSTANCE)
#include <ATen/ATen.h>
#include <torch/library.h>
namespace ascend_ops::NativeLaunch {
using OptionalTensors = c10::List<c10::optional<at::Tensor>>;
using LaunchFunction = void (*)(const LaunchArguments &);
void Run(const char *name, const OptionalTensors &inputs,
         at::TensorList outputs, const std::vector<Attribute> &attributes, LaunchFunction launch);
void ValidateKdaForward(const OptionalTensors &, const std::string &layout, int64_t chunkSize);
}
#endif
