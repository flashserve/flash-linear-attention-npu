/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#pragma once
#include "native_binding.h"

namespace ascend_ops::NativeLaunch {
inline void ValidateKdaForward(const OptionalTensors &inputs, const std::string &layout, int64_t chunkSize)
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
}
