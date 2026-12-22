/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <tuple>
#include <type_traits>
#include <vector>

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include "acl/acl.h"
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace ascend_ops::gdn {
using at::Tensor;
using OptionalTensor = c10::optional<Tensor>;
using Ints = at::OptionalIntArrayRef;

inline uint8_t *Ptr(const Tensor &t)
{
    return t.defined() ? static_cast<uint8_t *>(t.data_ptr()) : nullptr;
}

inline void CheckFormat(const Tensor &x, const char *name)
{
    if (x.is_meta()) {
        return;
    }
    const auto format = at_npu::native::get_npu_format(x);
    TORCH_CHECK(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW || format == ACL_FORMAT_NHWC ||
                format == ACL_FORMAT_NCDHW || format == ACL_FORMAT_NDHWC, name, " must use a base NPU format");
}

inline void Check(const Tensor &x, const Tensor &base, at::IntArrayRef dims, at::ScalarType dtype, const char *name)
{
    TORCH_CHECK(x.device() == base.device() && x.scalar_type() == dtype && x.sizes().equals(dims),
                name, " must be ", dtype, " ", dims, " on ", base.device());
    CheckFormat(x, name);
}

inline bool GateType(const Tensor &tensor, const Tensor &base)
{
    return tensor.scalar_type() == at::kFloat || tensor.scalar_type() == base.scalar_type();
}

enum class Chunks { Ordered, Padded, Permuted, Subset };

struct Shape {
    int64_t b, hk, hv, t, v, chunk, sequences, chunks;
    bool tokenMajor;
    std::vector<int64_t> counts;
    std::vector<int64_t> metadata;

    Shape(const Tensor &k, const Tensor &value, int64_t chunkSize, Ints cu, Ints indices, bool tm = false,
          Chunks mode = Chunks::Ordered)
        : chunk(chunkSize), tokenMajor(tm)
    {
        TORCH_CHECK(chunk == 64 || chunk == 128, "invalid chunk_size");
        TORCH_CHECK(k.dim() == 4 && value.dim() == 4, "expected rank-4 key and value");
        CheckFormat(k, "q/k");
        if (mode != Chunks::Ordered) {
            TORCH_CHECK((cu && !cu->empty()) == (indices && !indices->empty()),
                        "cu_seqlens and chunk_indices must be provided together");
        }
        b = k.size(0);
        hk = k.size(tm ? 2 : 1);
        hv = value.size(tm ? 2 : 1);
        t = k.size(tm ? 1 : 2);
        v = value.size(3);
        TORCH_CHECK(k.size(3) == 128 && v > 0 && b > 0 && hk > 0 && hv > 0 && t > 0 && hv % hk == 0,
                    "expected positive B, HK, HV, T, K=128 and HV divisible by HK");
        TORCH_CHECK(value.size(0) == b && value.size(tm ? 1 : 2) == t, "value shape mismatch");
        sequences = b;
        chunks = (t + chunk - 1) / chunk;
        if (!cu || cu->empty()) {
            TORCH_CHECK(!indices || indices->empty(), "chunk_indices requires cu_seqlens");
            return;
        }
        TORCH_CHECK(b == 1 && cu->size() >= 2 && cu->front() == 0 &&
                    (mode == Chunks::Padded ? cu->back() <= t : cu->back() == t),
                    "varlen expects B=1 and cu_seqlens from 0 to T, got B=", b,
                    ", cu_size=", cu->size(), ", first=", cu->front(), ", last=", cu->back(), ", T=", t);
        sequences = cu->size() - 1;
        metadata.reserve(cu->size() + (indices ? indices->size() : 2 * chunks));
        metadata.assign(cu->begin(), cu->end());
        counts.reserve(sequences);
        for (int64_t i = 0; i < sequences; ++i) {
            TORCH_CHECK((*cu)[i + 1] >= (*cu)[i] && (*cu)[i + 1] <= t, "invalid cu_seqlens");
            counts.push_back(((*cu)[i + 1] - (*cu)[i] + chunk - 1) / chunk);
            for (int64_t j = 0; j < counts.back(); ++j) {
                metadata.push_back(i);
                metadata.push_back(j);
            }
        }
        chunks = (metadata.size() - cu->size()) / 2;
        if (!indices || indices->empty()) {
            return;
        }
        const auto first = metadata.begin() + cu->size();
        if (indices->size() == 2 * chunks && std::equal(indices->begin(), indices->end(), first)) {
            return;
        }
        TORCH_CHECK(mode == Chunks::Permuted || mode == Chunks::Subset,
                    "chunk_indices must be in sequence-major order");
        // Intra and Finalize index independent chunks. Preserve the caller's order for h and dh.
        TORCH_CHECK(indices->size() % 2 == 0 && (mode == Chunks::Subset || indices->size() == 2 * chunks),
                    "invalid chunk_indices length");
        std::vector<int64_t> offsets(sequences + 1);
        for (int64_t i = 0; i < sequences; ++i) {
            offsets[i + 1] = offsets[i] + counts[i];
        }
        std::vector<bool> seen(chunks);
        for (size_t i = 0; i < indices->size(); i += 2) {
            const int64_t seq = (*indices)[i], local = (*indices)[i + 1];
            TORCH_CHECK(seq >= 0 && seq < sequences && local >= 0 && local < counts[seq], "invalid chunk index");
            const auto id = offsets[seq] + local;
            TORCH_CHECK(!seen[id], "duplicate chunk index");
            seen[id] = true;
        }
        metadata.erase(first, metadata.end());
        metadata.insert(metadata.end(), indices->begin(), indices->end());
        chunks = indices->size() / 2;
    }
};

struct Platform {
    uint32_t cores;
    uint32_t vectorCores;
    size_t systemBytes;
    uint64_t ubBytes = 0;
    bool arch22;

    Platform()
    {
        auto *p = platform_ascendc::PlatformAscendCManager::GetInstance();
        TORCH_CHECK(p && p->GetCoreNumAic() && p->GetCoreNumAiv(), "cannot query NPU platform");
        arch22 = p->GetCurNpuArch() == NpuArch::DAV_2201;
        TORCH_CHECK(arch22 || p->GetCurNpuArch() == NpuArch::DAV_3510, "GDN requires A2, A3 or A5");
        cores = p->GetCoreNumAic();
        vectorCores = p->GetCoreNumAiv();
        systemBytes = p->GetLibApiWorkSpaceSize();
        p->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    }
};

// All launches share the sequence descriptors and run on the caller's stream.
struct Buffers {
    aclrtStream stream;
    uint8_t *workspace;
    uint8_t *cu;
    uint8_t *indices;
    int64_t *bounds;
};

struct Stage {
    size_t bytes;
    std::function<void(const Buffers &)> launch;
};

inline void Run(const char *name, const Tensor &base, const Shape &s, std::vector<Stage> stages)
{
    size_t bytes = 0;
    for (const auto &stage : stages) {
        bytes = std::max(bytes, stage.bytes);
    }
    auto workspace = at::empty({static_cast<int64_t>(bytes)}, base.options().dtype(at::kByte));
    Tensor metadata;
    if (!s.metadata.empty()) {
        auto cpu = at::empty({static_cast<int64_t>(s.metadata.size())},
                             at::TensorOptions().dtype(at::kLong).pinned_memory(true));
        std::copy(s.metadata.begin(), s.metadata.end(), cpu.data_ptr<int64_t>());
        metadata = cpu.to(base.device(), true);
    }
    Buffers buffers{c10_npu::getCurrentNPUStream().stream(false), Ptr(workspace), nullptr, nullptr, nullptr};
    if (!s.counts.empty()) {
        buffers.cu = Ptr(metadata);
        buffers.indices = buffers.cu + (s.sequences + 1) * sizeof(int64_t);
        if (s.metadata.size() > s.sequences + 1 + 2 * s.chunks) {
            buffers.bounds = metadata.data_ptr<int64_t>() + s.sequences + 1 + 2 * s.chunks;
        }
    }
    // Enqueue addresses only. All temporaries use the current stream and can be
    // reused by later work on that stream as soon as these launches are queued.
    at_npu::native::OpCommand::RunOpApi(name, [stages = std::move(stages), buffers]() {
        for (const auto &stage : stages) {
            stage.launch(buffers);
        }
        return 0;
    });
}

template<class F>
inline void Dispatch(bool flag, F f)
{
    if (flag) {
        f(std::true_type{});
    } else {
        f(std::false_type{});
    }
}

Stage Intra(const Shape &s, const Platform &p, const Tensor &q, const Tensor &k, const Tensor &v,
            const Tensor &g, const Tensor &beta, const Tensor &a, const Tensor &dO,
            const Tensor &w, const Tensor &u, const Tensor &dvLocal, float scale, bool useExp2);

Stage FwdH(Shape &s, const Platform &platform, const Tensor &k, const Tensor &w, const Tensor &u,
           const Tensor &gate, const Tensor &initial, const Tensor &h, const Tensor &vNew,
           const Tensor &final, bool useExp2, bool stateVFirst);

Stage Dhu(const Shape &s, const Platform &platform, const Tensor &q, const Tensor &k, const Tensor &w,
          const Tensor &dO, const Tensor &dv, const Tensor &gate, const Tensor &dht,
          const Tensor &dh, const Tensor &dh0, const Tensor &dv2, float scale, bool useExp2, bool stateVFirst);

struct FinalizeInputs {
    Tensor q, k, v, vNew, dO, du, g, beta, h, dh, a;
    Tensor qRstd, kRstd, betaRaw;
};

struct Gradients {
    Tensor dq, dk, dv, dBeta, dG;
};

Stage Finalize(const Shape &s, const Platform &p, const FinalizeInputs &in, const Gradients &out,
               float scale, bool norm, bool sigmoid, bool stateVFirst, bool useExp2);

} // namespace ascend_ops::gdn
