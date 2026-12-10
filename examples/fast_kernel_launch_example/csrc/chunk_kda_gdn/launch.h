/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#pragma once
#include <cstdint>
#include <stdexcept>
#include <type_traits>
namespace ascend_ops::KdaGdn {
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
void LaunchDhu(const LaunchArguments &);
void LaunchFwdH(const LaunchArguments &);
void LaunchFwdO(const LaunchArguments &);
void LaunchGdnFinalize(const LaunchArguments &);
void LaunchGdnPrepareBf16(const LaunchArguments &);
void LaunchGdnPrepareFp32(const LaunchArguments &);
void LaunchIntra(const LaunchArguments &);
void LaunchKdaBwdFinalizeBf16Bf16(const LaunchArguments &);
void LaunchKdaBwdFinalizeBf16Fp32(const LaunchArguments &);
void LaunchKdaBwdFinalizeFp32Bf16(const LaunchArguments &);
void LaunchKdaBwdFinalizeFp32Fp32(const LaunchArguments &);
void LaunchKdaBwdPrepare(const LaunchArguments &);
void LaunchKdaFwdBf16(const LaunchArguments &);
void LaunchKdaFwdFinalize(const LaunchArguments &);
void LaunchKdaFwdFp32(const LaunchArguments &);
void LaunchKdaFwdPrepareBf16Bf16(const LaunchArguments &);
void LaunchKdaFwdPrepareBf16Fp32(const LaunchArguments &);
void LaunchKdaFwdPrepareFp32Bf16(const LaunchArguments &);
void LaunchKdaFwdPrepareFp32Fp32(const LaunchArguments &);
}
