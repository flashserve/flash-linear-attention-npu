// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>
#include "../op_kernel/gdn_recoverssm_commit_compact_fused_tiling.h"

// Shared metadata checks for the ACLNN workspace query and Host Tiling.
// Each adapter reads its native descriptors without accessing device memory.
namespace gdn {
constexpr const char *INPUT_NAMES[] = {
    "convstates", "state", "correction", "normalized_key", "decay",
    "state_indices", "final_state_indices", "state_commit_lens",
    "boundary_state_indices", "boundary_recovery_lens", "boundary_commit_lens"
};

struct Tensor {
    std::vector<int64_t> dims;
    ge::DataType dtype{};
    ge::Format originFormat{};
    ge::Format storageFormat{};
};

struct Error {
    std::string name, actual, expected;
    bool dtype = false;

    bool Invalid(const char *field, const std::string &value, const std::string &requirement, bool type = false)
    {
        name = field;
        actual = value;
        expected = requirement;
        dtype = type;
        return false;
    }
};

inline bool CheckTensor(const Tensor &tensor, size_t group, size_t layer, ge::DataType type,
                        std::initializer_list<int64_t> dims, Error &error)
{
    const auto *name = INPUT_NAMES[group];
    if (tensor.originFormat != ge::FORMAT_ND || tensor.storageFormat != ge::FORMAT_ND) {
        return error.Invalid(name, "layer " + std::to_string(layer) + " origin=" +
                             std::to_string(static_cast<int>(tensor.originFormat)) + " storage=" +
                             std::to_string(static_cast<int>(tensor.storageFormat)),
                             "ND (" + std::to_string(static_cast<int>(ge::FORMAT_ND)) +
                             ") for both origin and storage formats");
    }
    if (tensor.dtype != type) {
        return error.Invalid(name, "layer " + std::to_string(layer) + " dtype " + std::to_string(tensor.dtype),
                             "dtype " + std::to_string(type), true);
    }
    const auto &s = tensor.dims;
    if (s.size() != dims.size()) {
        return error.Invalid(name, "rank " + std::to_string(s.size()), "rank " + std::to_string(dims.size()));
    }
    constexpr int64_t maxElements = INT64_MAX / 4;
    int64_t size = 1;
    size_t axis = 0;
    for (auto d : dims) {
        if (d != s[axis] || d < 0 || (d == 0 && group < 5)) {
            return error.Invalid(name, "layer " + std::to_string(layer) + " axis " + std::to_string(axis) +
                                 " = " + std::to_string(s[axis]), "extent " + std::to_string(d));
        }
        if (d != 0 && size > maxElements / d) {
            return error.Invalid(name, "layer " + std::to_string(layer) + " element count overflow",
                                 "element count <= " + std::to_string(maxElements));
        }
        size *= d;
        ++axis;
    }
    return true;
}

template<class Inputs>
bool ReadPages(const Inputs &in, GdnCommitTiling &p, Error &error)
{
    const uint32_t ranks[] = {3, 4, 4, 4, 3};
    Tensor pages[5];
    for (size_t g = 0; g < 5; ++g) {
        size_t count = in.Count(g);
        if (!count || count > 128) {
            return error.Invalid(INPUT_NAMES[g], std::to_string(count), "1..128 layers");
        }
        if (g == 0) p.layers = count;
        if (count != p.layers) {
            return error.Invalid(INPUT_NAMES[g], std::to_string(count), "same layer count as convstates");
        }
        if (!in.Get(g, 0, pages[g])) return error.Invalid(INPUT_NAMES[g], "absent", "tensor metadata");
        if (pages[g].dims.size() != ranks[g]) {
            return error.Invalid(INPUT_NAMES[g], "rank " + std::to_string(pages[g].dims.size()),
                                 "rank " + std::to_string(ranks[g]));
        }
    }
    const auto &conv = pages[0].dims;
    const auto &state = pages[1].dims;
    // Validate the original signed dimensions before packing the uint32_t tiling data.
    for (size_t axis = 0; axis < 3; ++axis) {
        if (conv[axis] < 1 || conv[axis] > UINT32_MAX) {
            return error.Invalid("convstates", "axis " + std::to_string(axis) + " = " + std::to_string(conv[axis]),
                                 "positive uint32 dimension");
        }
    }
    const int64_t hv = state[1];
    const int64_t hk = pages[3].dims[1];
    const int64_t tokens = pages[2].dims[2];
    if (hv < 1 || hv > 128) return error.Invalid("state", "HV=" + std::to_string(hv), "1 <= HV <= 128");
    if (hk < 1 || hv % hk != 0) {
        return error.Invalid("normalized_key", "HK=" + std::to_string(hk),
                             "positive divisor of HV=" + std::to_string(hv));
    }
    if (tokens < 1 || tokens > 16) return error.Invalid("correction", "S=" + std::to_string(tokens), "1 <= S <= 16");
    if (conv[2] < tokens) return error.Invalid("convstates", "W=" + std::to_string(conv[2]), "W >= S");
    p.blocks = conv[0];
    p.channels = conv[1];
    p.width = conv[2];
    p.heads = hv;
    p.keyHeads = hk;
    p.tokens = tokens;
    auto ct = pages[0].dtype;
    auto st = pages[1].dtype;
    if (ct != ge::DT_FLOAT16 && ct != ge::DT_BF16) {
        return error.Invalid("convstates", std::to_string(ct), "FP16 or BF16", true);
    }
    if (st != ge::DT_FLOAT && st != ge::DT_BF16) {
        return error.Invalid("state", std::to_string(st), "FP32 or BF16", true);
    }
    p.bf16 = st == ge::DT_BF16;
    for (size_t l = 0; l < p.layers; ++l) {
        // Reuse the descriptor storage across layers.
        if (l != 0) {
            for (size_t g = 0; g < 5; ++g) {
                if (!in.Get(g, l, pages[g])) {
                    return error.Invalid(INPUT_NAMES[g], "missing metadata",
                                         "shape and dtype at layer " + std::to_string(l));
                }
            }
        }
        if (!CheckTensor(pages[0], 0, l, ct, {p.blocks, p.channels, p.width}, error) ||
            !CheckTensor(pages[1], 1, l, st, {p.blocks, p.heads, 128, 128}, error) ||
            !CheckTensor(pages[2], 2, l, ge::DT_FLOAT, {p.blocks, p.heads, p.tokens, 128}, error) ||
            !CheckTensor(pages[3], 3, l, ge::DT_BF16, {p.blocks, p.keyHeads, p.tokens, 128}, error) ||
            !CheckTensor(pages[4], 4, l, ge::DT_BF16, {p.blocks, p.heads, p.tokens}, error)) return false;
    }
    return true;
}

template<class Inputs>
bool ReadPlan(const Inputs &in, GdnCommitTiling &p, Error &error)
{
    const auto id = in.NullId();
    if (id < INT32_MIN || id > INT32_MAX) return error.Invalid("null_block_id", std::to_string(id), "signed int32");
    p.nullId = id;
    p.align = in.Align();
    Tensor plan;
    if (!in.Count(5) || !in.Get(5, 0, plan) || plan.dims.size() != 1) {
        return error.Invalid("state_indices", "missing or invalid rank", "one-dimensional tensor");
    }
    const int64_t batch = plan.dims[0];
    if (batch < 0 || batch > 32) return error.Invalid("state_indices", "B=" + std::to_string(batch), "0 <= B <= 32");
    p.batch = batch;
    for (size_t g = 5; g < 11; ++g) {
        if (!in.Count(g)) {
            if (g < 8 || (p.align && g < 10)) return error.Invalid(INPUT_NAMES[g], "absent", "required int32 [B]");
            continue;
        }
        if (g != 5 && !in.Get(g, 0, plan)) {
            return error.Invalid(INPUT_NAMES[g], "missing metadata", "shape and dtype at layer 0");
        }
        if (!CheckTensor(plan, g, 0, ge::DT_INT32, {p.batch}, error)) return false;
        if (g == 10) p.hasBoundaryLength = 1;
    }
    return true;
}

template<class Inputs>
bool Validate(const Inputs &in, GdnCommitTiling &p, Error &error)
{
    return ReadPages(in, p, error) && ReadPlan(in, p, error);
}
} // namespace gdn
