/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#pragma once
#include <cstdint>
#include <stdexcept>
#include <type_traits>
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
