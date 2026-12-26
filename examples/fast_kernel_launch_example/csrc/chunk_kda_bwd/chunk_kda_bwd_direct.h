/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#pragma once

#include "exe_graph/runtime/storage_shape.h"
#include "../chunk_gated_delta_rule_bwd/chunk_gated_delta_rule_bwd_direct.h"

namespace ascend_ops::kda {
using gdn::Buffers;
using gdn::Check;
using gdn::Dispatch;
using gdn::GateType;
using gdn::Ints;
using gdn::OptionalTensor;
using gdn::Platform;
using gdn::Ptr;
using gdn::Shape;
using gdn::Stage;
using gdn::Tensor;

inline void Require(const Tensor &x, const Tensor &base, at::IntArrayRef dims, at::ScalarType dtype,
                    const char *name)
{
    Check(x, base, dims, dtype, name);
    TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
}

inline void CheckOptions(double scale, double lowerBound, int64_t chunk, bool safeGate, bool useGate,
                         bool useExp2, bool stateVFirst, bool sigmoid, bool allowNeg,
                         const OptionalTensor &qRstd, const OptionalTensor &kRstd)
{
    TORCH_CHECK(chunk == 64 && safeGate && useGate && useExp2 && !stateVFirst,
                "KDA backward requires chunk_size=64, safe_gate, use_gate_in_kernel, use_exp2 and K-first state");
    TORCH_CHECK(std::isfinite(static_cast<float>(scale)) && lowerBound >= -5.0 && static_cast<float>(lowerBound) < 0,
                "expected finite scale and lower_bound in [-5, 0)");
    TORCH_CHECK(!allowNeg || sigmoid, "allow_neg_eigval requires use_beta_sigmoid_in_kernel");
    TORCH_CHECK(qRstd.has_value() == kRstd.has_value(), "q_rstd and k_rstd must be supplied together");
}

inline gert::StorageShape Storage(const Tensor &x)
{
    gert::StorageShape shape;
    for (int64_t dim : x.sizes()) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

struct Metadata {
    gert::StorageShape cuShape;
    gert::StorageShape indexShape;
    const gert::StorageShape *cu;
    const gert::StorageShape *indices;

    explicit Metadata(const Shape &s)
        : cuShape({s.sequences + 1}, {s.sequences + 1}), indexShape({2 * s.chunks}, {2 * s.chunks}),
          cu(s.counts.empty() ? nullptr : &cuShape), indices(s.counts.empty() ? nullptr : &indexShape) {}
};

// The fused API keeps raw_g token-major even for head-major model inputs.
// With L2Norm, q/k come from the head-major normalization cache.
struct Layout {
    bool mixed = false;
    bool tokenMajor = false;
    bool qkHead = false;
    bool rawTokenMajor = false;
};

struct Recomputed {
    Tensor gk;
    Tensor w;
    Tensor u;
    Tensor qg;
    Tensor kg;
};

Stage Recompute(const Shape &shape, const Platform &platform, const Tensor &q, const Tensor &k, const Tensor &v,
                const Tensor &g, const Tensor &beta, const Tensor &a, const Tensor &aLog, const Tensor &dtBias,
                const Recomputed &out, float lowerBound, bool useGate, bool useExp2, Layout layout);

struct Prepared {
    Tensor dAqk;
    Tensor dv;
    Tensor dqRaw;
};

Stage Prepare(const Shape &shape, const Platform &platform, const Tensor &aqk, const Tensor &vNew, const Tensor &dO,
              const Tensor &h, const Prepared &out, float scale, const char *layout, bool stateVFirst);

struct FinalizeInputs {
    Tensor q;
    Tensor k;
    Tensor v;
    Tensor gk;
    Tensor rawG;
    Tensor beta;
    Tensor aLog;
    Tensor dtBias;
    Tensor akk;
    Tensor vNew;
    Tensor h;
    Tensor dh;
    Tensor dvScan;
    Tensor dAqk;
    Tensor dqRaw;
    Tensor qRstd;
    Tensor kRstd;
};

struct Gradients {
    Tensor dq;
    Tensor dk;
    Tensor dv;
    Tensor dBeta;
    Tensor dG;
    Tensor dA;
    Tensor dBias;
};

Stage Finalize(const Shape &shape, const Platform &platform, const FinalizeInputs &in, const Gradients &out,
               float scale, float lowerBound, bool sigmoid, bool allowNeg, Layout layout, bool outputTokenMajor);
} // namespace ascend_ops::kda
