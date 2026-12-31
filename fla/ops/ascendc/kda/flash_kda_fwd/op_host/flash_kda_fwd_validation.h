/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#pragma once
#include <cstring>
#include <limits>
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "../op_kernel/flash_kda_fwd_struct.h"

namespace FlashKdaFwdArch22 {
enum Input : size_t {
    Q,
    K,
    V,
    GATE,
    BETA,
    INITIAL,
    A_LOG,
    DT_BIAS,
    CU_SEQLENS,
    SEQUSED
};
enum Attr : size_t {
    SCALE,
    EPSILON,
    NORMALIZE,
    USE_GATE,
    SIGMOID,
    NEGATIVE,
    BOUNDED,
    LOWER_BOUND,
    V_FIRST,
    LAYOUT
};
enum Output : size_t {
    ATTN,
    FINAL,
    STATES,
    AQK,
    AKK,
    W,
    U,
    QG,
    KG,
    V_NEW,
    G_CUMSUM,
    Q_NORM,
    Q_RSTD,
    K_NORM,
    K_RSTD,
    BETA_ACT,
    OUTPUT_COUNT
};

inline ge::graphStatus Invalid(const char *param, const char *reason)
{
    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("FlashKdaFwd", param, reason);
    return ge::GRAPH_FAILED;
}

inline bool Present(const gert::Shape *shape)
{
    return shape && shape->GetDimNum() != 0;
}

inline bool Real(ge::DataType type)
{
    return type == ge::DT_BF16 || type == ge::DT_FLOAT;
}

inline ge::DataType OutputType(size_t index, ge::DataType finalType)
{
    if (index == FINAL) {
        return finalType;
    }
    return index == G_CUMSUM || index == Q_RSTD || index == K_RSTD || index == BETA_ACT ? ge::DT_FLOAT : ge::DT_BF16;
}

struct Dimensions {
    uint32_t layout;
    int64_t batch;
    int64_t length;
    int64_t hk;
    int64_t hv;
    int64_t sequences;

    bool Packed() const
    {
        return layout >= kLayoutTND;
    }
    size_t TokenAxis() const
    {
        return (Packed() ? 0 : 1) + (layout & 1U);
    }
    size_t HeadAxis() const
    {
        return (Packed() ? 1 : 2) - (layout & 1U);
    }

    bool Parse(const char *name, const gert::Shape *q, const gert::Shape *v, const gert::Shape *cu)
    {
        if (!name || !q || !v) {
            return false;
        }
        if (std::strcmp(name, "BSND") == 0) {
            layout = kLayoutBSND;
        } else if (std::strcmp(name, "BNSD") == 0) {
            layout = kLayoutBNSD;
        } else if (std::strcmp(name, "TND") == 0) {
            layout = kLayoutTND;
        } else if (std::strcmp(name, "NTD") == 0) {
            layout = kLayoutNTD;
        } else {
            return false;
        }
        const size_t rank = Packed() ? 3 : 4;
        if (q->GetDimNum() != rank || v->GetDimNum() != rank || q->GetDim(rank - 1) != kHeadDim ||
            Packed() != Present(cu) || (Packed() && (cu->GetDimNum() != 1 || cu->GetDim(0) < 2))) {
            return false;
        }
        batch = Packed() ? 1 : q->GetDim(0);
        sequences = Packed() ? cu->GetDim(0) - 1 : batch;
        length = q->GetDim(TokenAxis());
        hk = q->GetDim(HeadAxis());
        hv = v->GetDim(HeadAxis());
        auto expected = *q;
        expected.SetDim(HeadAxis(), hv);
        constexpr int64_t limit = std::numeric_limits<uint32_t>::max() - kChunk;
        return expected == *v && batch > 0 && length > 0 && length <= limit / batch && hk > 0 && hv > 0 &&
               hv % hk == 0 && hv <= 2 * kMaxTasks / sequences;
    }

    gert::Shape Tokens(int64_t heads, bool headFirst) const
    {
        gert::Shape shape;
        if (!Packed()) {
            shape.AppendDim(batch);
        }
        shape.AppendDim(headFirst ? heads : length);
        shape.AppendDim(headFirst ? length : heads);
        return shape;
    }

    gert::Shape ShapeFor(size_t index, const gert::Shape &q) const
    {
        if (index == FINAL) {
            return {sequences, hv, kHeadDim, kHeadDim};
        }
        if (index == STATES) {
            const auto chunks = (length + kChunk - 1) / kChunk;
            return Packed() ? gert::Shape{chunks + sequences, hv, kHeadDim, kHeadDim} :
                              gert::Shape{batch, chunks, hv, kHeadDim, kHeadDim};
        }
        if (index == Q_NORM || index == K_NORM) {
            return q;
        }
        const bool rstd = index == Q_RSTD || index == K_RSTD;
        auto shape = Tokens(rstd ? hk : hv, index != ATTN);
        if (!rstd && index != BETA_ACT) {
            shape.AppendDim(index == AQK || index == AKK ? kChunk : kHeadDim);
        }
        return shape;
    }
};
} // namespace FlashKdaFwdArch22
