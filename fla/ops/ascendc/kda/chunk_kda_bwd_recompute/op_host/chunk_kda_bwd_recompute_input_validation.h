/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */

#ifndef CHUNK_KDA_BWD_RECOMPUTE_INPUT_VALIDATION_H
#define CHUNK_KDA_BWD_RECOMPUTE_INPUT_VALIDATION_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include "exe_graph/runtime/storage_shape.h"
#include "graph/utils/type_utils.h"
#include "op_common/log/log.h"

#include "../op_kernel/chunk_kda_bwd_recompute_struct.h"

namespace optiling
{

struct ChunkKdaBwdRecomputeInputContext {
    const char *nodeName;
    const gert::StorageShape *qShape;
    const gert::StorageShape *kShape;
    const gert::StorageShape *vShape;
    const gert::StorageShape *gShape;
    const gert::StorageShape *betaShape;
    const gert::StorageShape *aShape;
    const gert::StorageShape *aLogShape;
    const gert::StorageShape *dtBiasShape;
    const gert::StorageShape *cuSeqlensShape;
    const gert::StorageShape *chunkIndicesShape;
    const int64_t *cuSeqlensData;
    const int64_t *chunkIndicesData;
    ge::DataType gateDtype;
    ge::DataType betaDtype;
    int64_t chunkSize;
    bool useGateInKernel;
    bool useExp2;
    float lowerBound;
};

class ChunkKdaBwdRecomputeInputValidator
{
public:
    ChunkKdaBwdRecomputeInputValidator(const ChunkKdaBwdRecomputeInputContext &ctx,
                                       KDA::ChunkKdaBwdRecomputeTilingData &shapeInfo)
        : ctx_(ctx), tiling_(shapeInfo)
    {
    }

    bool ValidateInputs()
    {
        if (!CheckSpec()) {
            return false;
        }
        return ComputeChunkNum();
    }

private:
    static std::string ShapeText(const gert::StorageShape *shape)
    {
        if (shape == nullptr) {
            return "nullptr";
        }
        const auto &dims = shape->GetStorageShape();
        std::string text = "[";
        for (size_t i = 0; i < dims.GetDimNum(); ++i) {
            if (i != 0) {
                text += ",";
            }
            text += std::to_string(dims.GetDim(i));
        }
        return text + "]";
    }
    bool CheckSpec()
    {
        if (ctx_.chunkSize != 64) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ctx_.nodeName, "chunkSize", std::to_string(ctx_.chunkSize),
                                                  "chunkSize must be 64");
            return false;
        }
        const gert::StorageShape *shapes[] = {ctx_.qShape, ctx_.kShape, ctx_.vShape,
                                              ctx_.gShape, ctx_.aShape, ctx_.betaShape};
        const char *names[] = {"q", "k", "v", "g", "A", "beta"};
        for (size_t i = 0; i < 6; ++i) {
            const auto *shape = shapes[i];
            if (shape == nullptr || shape->GetStorageShape().GetDimNum() != (i == 5 ? 3 : 4)) {
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ctx_.nodeName, names[i], ShapeText(shape),
                                                      i == 5 ? "Expected rank 3 [B,HV,T]"
                                                             : "Expected rank 4 head-major tensor");
                return false;
            }
        }
        const gert::Shape q = ctx_.qShape->GetStorageShape();
        const gert::Shape k = ctx_.kShape->GetStorageShape();
        const gert::Shape v = ctx_.vShape->GetStorageShape();
        const gert::Shape g = ctx_.gShape->GetStorageShape();
        const gert::Shape beta = ctx_.betaShape->GetStorageShape();
        const gert::Shape a = ctx_.aShape->GetStorageShape();
        if (q.GetDim(3) != 128 || k.GetDim(3) != 128 || v.GetDim(3) != 128) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(ctx_.nodeName, "K/V",
                                                   std::to_string(q.GetDim(3)) + "," + std::to_string(v.GetDim(3)),
                                                   "K and V must be 128");
            return false;
        }
        if (g.GetDim(3) != 128) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(ctx_.nodeName, "g", std::to_string(g.GetDim(3)),
                                                     "g head dim must be 128");
            return false;
        }
        if (ctx_.gateDtype != ge::DT_BF16 && ctx_.gateDtype != ge::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(ctx_.nodeName, "g",
                                                  ge::TypeUtils::DataTypeToSerialString(ctx_.gateDtype),
                                                  "g dtype must be BF16 or FP32");
            return false;
        }
        if (ctx_.betaDtype != ge::DT_BF16 && ctx_.betaDtype != ge::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(ctx_.nodeName, "beta",
                                                  ge::TypeUtils::DataTypeToSerialString(ctx_.betaDtype),
                                                  "beta dtype must be BF16 or FP32");
            return false;
        }
        if (q != k || q.GetDim(0) < 1 || q.GetDim(2) < 0 || a.GetDim(0) != v.GetDim(0) || a.GetDim(2) != v.GetDim(2) ||
            a.GetDim(3) != 64 || beta.GetDim(0) != v.GetDim(0) || beta.GetDim(1) != v.GetDim(1) ||
            beta.GetDim(2) != v.GetDim(2)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                ctx_.nodeName, "q/k/A/beta",
                "q=" + ShapeText(ctx_.qShape) + ",k=" + ShapeText(ctx_.kShape) + ",v=" + ShapeText(ctx_.vShape) +
                    ",A=" + ShapeText(ctx_.aShape) + ",beta=" + ShapeText(ctx_.betaShape),
                "Expected q=k=[B,HK,T,128], B>=1, T>=0, A=[B,HV,T,64], beta=[B,HV,T]");
            return false;
        }
        tiling_.B = q.GetDim(0);
        tiling_.Hk = k.GetDim(1);
        tiling_.Hv = v.GetDim(1);
        if (tiling_.Hv <= 0 || tiling_.Hk <= 0 || tiling_.Hv % tiling_.Hk != 0) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(ctx_.nodeName, "Hv/Hk",
                                                   std::to_string(tiling_.Hv) + "/" + std::to_string(tiling_.Hk),
                                                   "Hv must be positive and divisible by Hk");
            return false;
        }
        if (ctx_.useGateInKernel && (!ctx_.aLogShape || !std::isfinite(ctx_.lowerBound) || ctx_.lowerBound < -5.0f ||
                                     ctx_.lowerBound >= 0.0f)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ctx_.nodeName, "A_log/lower_bound",
                                                  std::string(ctx_.aLogShape ? "present/" : "nullptr/") +
                                                      std::to_string(ctx_.lowerBound),
                                                  "Gate requires A_log and finite lower_bound in [-5,0).");
            return false;
        }
        if (ctx_.aLogShape && (ctx_.aLogShape->GetStorageShape().GetDimNum() != 1 ||
                               ctx_.aLogShape->GetStorageShape().GetDim(0) != tiling_.Hv)) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ctx_.nodeName, "A_log", ShapeText(ctx_.aLogShape),
                                                  "Expected [HV] with HV=" + std::to_string(tiling_.Hv));
            return false;
        }
        if (ctx_.dtBiasShape) {
            const auto &bias = ctx_.dtBiasShape->GetStorageShape();
            const bool flat = bias.GetDimNum() == 1 && bias.GetDim(0) == tiling_.Hv * 128;
            const bool matrix = bias.GetDimNum() == 2 && bias.GetDim(0) == tiling_.Hv && bias.GetDim(1) == 128;
            if (!flat && !matrix) {
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ctx_.nodeName, "dt_bias", ShapeText(ctx_.dtBiasShape),
                                                      "Expected [HV,128] or [HV*128], HV=" +
                                                          std::to_string(tiling_.Hv));
                return false;
            }
        }
        tiling_.hvPerHk = tiling_.Hv / tiling_.Hk;
        tiling_.headGroup = tiling_.hvPerHk == 3 ? 3 : std::min<int64_t>(4, tiling_.Hv);
        tiling_.reservedV2 = 0;
        tiling_.T = q.GetDim(2);
        tiling_.K = 128;
        tiling_.V = 128;
        tiling_.chunkSize = ctx_.chunkSize;
        tiling_.useGateInKernel = ctx_.useGateInKernel ? 1 : 0;
        tiling_.useExp2 = ctx_.useExp2 ? 1 : 0;
        tiling_.hasALog = ctx_.aLogShape != nullptr ? 1 : 0;
        tiling_.hasDtBias = ctx_.dtBiasShape != nullptr ? 1 : 0;
        uint32_t lowerBoundBits = 0;
        float lowerBound = ctx_.lowerBound;
        memcpy(&lowerBoundBits, &lowerBound, sizeof(lowerBoundBits));
        tiling_.lowerBoundBits = static_cast<int64_t>(lowerBoundBits);
        tiling_.isVariable = ctx_.cuSeqlensShape != nullptr ? 1 : 0;
        if (v.GetDim(0) != q.GetDim(0) || v.GetDim(2) != q.GetDim(2)) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ctx_.nodeName, "v",
                                                  std::to_string(v.GetDim(0)) + "," + std::to_string(v.GetDim(2)) +
                                                      "," + std::to_string(q.GetDim(0)) + "," +
                                                      std::to_string(q.GetDim(2)),
                                                  "q/k/v batch and T must match");
            return false;
        }
        if (g.GetDim(0) != v.GetDim(0) || g.GetDim(1) != v.GetDim(1) || g.GetDim(2) != v.GetDim(2)) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ctx_.nodeName, "g",
                                                  std::to_string(g.GetDim(0)) + "," + std::to_string(g.GetDim(1)) +
                                                      "," + std::to_string(g.GetDim(2)) + "," +
                                                      std::to_string(v.GetDim(0)) + "," + std::to_string(v.GetDim(1)) +
                                                      "," + std::to_string(v.GetDim(2)),
                                                  "g shape must match v on B/H/T");
            return false;
        }
        if (a.GetDim(1) != tiling_.Hv) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(ctx_.nodeName, "A", std::to_string(a.GetDim(1)),
                                                     "A head dim must equal Hv=" + std::to_string(tiling_.Hv));
            return false;
        }
        return true;
    }

    bool ComputeChunkNum()
    {
        // Stable ABI represents an empty int array as nullptr. A packed empty task
        // has no chunk descriptors to access, so validate only its zero boundaries.
        if (tiling_.T == 0 && ctx_.cuSeqlensShape != nullptr && ctx_.chunkIndicesShape == nullptr) {
            const auto &shape = ctx_.cuSeqlensShape->GetStorageShape();
            if (shape.GetDimNum() != 1 || shape.GetDim(0) < 2 || !ctx_.cuSeqlensData || tiling_.B != 1) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ctx_.nodeName, "cu_seqlens",
                                                      "B=" + std::to_string(tiling_.B) +
                                                          ",shape=" + ShapeText(ctx_.cuSeqlensShape) +
                                                          ",data=" + (ctx_.cuSeqlensData ? "present" : "nullptr"),
                                                      "Empty packed input requires B=1 and rank-1 host boundaries.");
                return false;
            }
            for (int64_t i = 0; i < shape.GetDim(0); ++i) {
                if (ctx_.cuSeqlensData[i] != 0) {
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ctx_.nodeName, "cu_seqlens",
                                                          std::to_string(ctx_.cuSeqlensData[i]),
                                                          "All boundaries must be zero for T=0.");
                    return false;
                }
            }
            tiling_.chunkNum = 0;
            return true;
        }
        if ((ctx_.cuSeqlensShape != nullptr) != (ctx_.chunkIndicesShape != nullptr)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ctx_.nodeName, "metadata",
                                                  "cu_seqlens=" + ShapeText(ctx_.cuSeqlensShape) +
                                                      ",chunk_indices=" + ShapeText(ctx_.chunkIndicesShape),
                                                  "cu_seqlens and chunk_indices must be paired");
            return false;
        }
        if (ctx_.cuSeqlensShape != nullptr) {
            const auto &cuShape = ctx_.cuSeqlensShape->GetStorageShape();
            const auto &ciShape = ctx_.chunkIndicesShape->GetStorageShape();
            if (tiling_.B != 1 || cuShape.GetDimNum() != 1 || ciShape.GetDimNum() != 1 || cuShape.GetDim(0) < 2 ||
                ciShape.GetDim(0) % 2 || !ctx_.cuSeqlensData || (ciShape.GetDim(0) != 0 && !ctx_.chunkIndicesData)) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    ctx_.nodeName, "metadata",
                    "B=" + std::to_string(tiling_.B) + ",cu=" + ShapeText(ctx_.cuSeqlensShape) + ",indices=" +
                        ShapeText(ctx_.chunkIndicesShape) + ",cu_data=" + (ctx_.cuSeqlensData ? "present" : "nullptr") +
                        ",indices_data=" + (ctx_.chunkIndicesData ? "present" : "nullptr"),
                    "Expected B=1, rank-1 host metadata, >=2 boundaries and complete index pairs");
                return false;
            }
            const auto *cu = ctx_.cuSeqlensData, *ci = ctx_.chunkIndicesData;
            const int64_t n = cuShape.GetDim(0), pairs = ciShape.GetDim(0) / 2;
            if (cu[0] != 0 || cu[n - 1] != tiling_.T) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ctx_.nodeName, "cu_seqlens",
                                                      std::to_string(cu[0]) + "/" + std::to_string(cu[n - 1]) +
                                                          "/T=" + std::to_string(tiling_.T),
                                                      "First boundary must be 0 and final boundary must equal T.");
                return false;
            }
            int64_t index = 0;
            for (int64_t seq = 0; seq < n - 1; ++seq) {
                if (cu[seq] < 0 || cu[seq + 1] < cu[seq]) {
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ctx_.nodeName, "cu_seqlens",
                                                          std::to_string(cu[seq]) + "/" + std::to_string(cu[seq + 1]),
                                                          "Boundaries must be nonnegative and nondecreasing.");
                    return false;
                }
                const int64_t length = cu[seq + 1] - cu[seq];
                const int64_t count = length / 64 + (length % 64 != 0);
                for (int64_t chunk = 0; chunk < count; ++chunk, ++index) {
                    if (index >= pairs || ci[2 * index] != seq || ci[2 * index + 1] != chunk) {
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            ctx_.nodeName, "chunk_indices",
                            "index=" + std::to_string(index) + ",pairs=" + std::to_string(pairs) + ",actual=" +
                                (index >= pairs
                                     ? std::string("missing")
                                     : std::to_string(ci[2 * index]) + "/" + std::to_string(ci[2 * index + 1])),
                            "Expected sequence/chunk=" + std::to_string(seq) + "/" + std::to_string(chunk) +
                                " exactly once in sequence-major order");
                        return false;
                    }
                }
            }
            if (index != pairs) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ctx_.nodeName, "chunk_indices",
                                                      std::to_string(pairs) + "/expected=" + std::to_string(index),
                                                      "Chunk descriptor count must exactly match sequence boundaries.");
                return false;
            }
            tiling_.chunkNum = pairs;
            return true;
        }
        const int64_t chunksPerSeq = tiling_.T / tiling_.chunkSize + (tiling_.T % tiling_.chunkSize != 0);
        tiling_.chunkNum = tiling_.B * chunksPerSeq;
        return true;
    }

    const ChunkKdaBwdRecomputeInputContext &ctx_;
    KDA::ChunkKdaBwdRecomputeTilingData &tiling_;
};

} // namespace optiling

#endif // CHUNK_KDA_BWD_RECOMPUTE_INPUT_VALIDATION_H
