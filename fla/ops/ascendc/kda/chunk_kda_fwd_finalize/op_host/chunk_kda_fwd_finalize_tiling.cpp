#include "chunk_kda_fwd_finalize_tiling.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "chunk_kda_fwd_finalize_tiling_processor.h"
#include "../op_kernel/chunk_kda_fwd_finalize_tiling_key.h"
#include "platform/soc_spec.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"
#include "graph/utils/type_utils.h"
#include <string>

namespace optiling {
namespace {

constexpr uint32_t FINALIZE_MIX_BATCH_MODE = 1;
constexpr uint64_t FINALIZE_AIV_MOVER_DENSE_MIN_CHUNKS_PER_CORE = 4;
constexpr uint64_t FINALIZE_AIV_MOVER_VARLEN_MIN_CHUNKS_PER_CORE = 8;
constexpr uint64_t FINALIZE_A2A3_HEAD_GROUP_SIZE = 1;

struct FinalizeShape {
    uint64_t batch = 0;
    uint64_t heads = 0;
    uint64_t seqLen = 0;
    int64_t keyDim = 0;
    int64_t valueDim = 0;
    int64_t chunkSize = 64;
    bool packed = false;
    bool sequenceMajor = false;
};

bool HasShape(const gert::Shape &shape, std::initializer_list<int64_t> dims)
{
    if (shape.GetDimNum() != dims.size()) {
        return false;
    }
    size_t index = 0;
    for (int64_t dim : dims) {
        if (shape.GetDim(index++) != dim) {
            return false;
        }
    }
    return true;
}

// 形状不匹配时把实际输入/输出形状写进日志，便于直接定位调用方 shape 问题。
void FormatShape(const gert::Shape &shape, char *buffer, size_t bufferSize)
{
    size_t offset = 0;
    const size_t dimNum = shape.GetDimNum();
    offset += static_cast<size_t>(snprintf(buffer + offset, bufferSize - offset,
                                          "rank%zu[", dimNum));
    for (size_t index = 0; index < dimNum && offset < bufferSize; ++index) {
        offset += static_cast<size_t>(snprintf(buffer + offset, bufferSize - offset, "%s%ld",
                                              index == 0 ? "" : ",", shape.GetDim(index)));
    }
    (void)snprintf(buffer + (offset < bufferSize ? offset : bufferSize - 2),
                   bufferSize - (offset < bufferSize ? offset : bufferSize - 2), "]");
}

void FormatInputShape(gert::TilingContext *context, size_t index, char *buffer,
                      size_t bufferSize)
{
    const auto *shape = context->GetInputShape(index);
    if (shape == nullptr) {
        (void)snprintf(buffer, bufferSize, "null");
        return;
    }
    FormatShape(shape->GetStorageShape(), buffer, bufferSize);
}

void FormatOutputShape(gert::TilingContext *context, size_t index, char *buffer,
                       size_t bufferSize)
{
    const auto *shape = context->GetOutputShape(index);
    if (shape == nullptr) {
        (void)snprintf(buffer, bufferSize, "null");
        return;
    }
    FormatShape(shape->GetStorageShape(), buffer, bufferSize);
}

bool ReadLayout(const char *layout, FinalizeShape &shape)
{
    if (layout == nullptr) {
        return false;
    }
    shape.packed = std::strcmp(layout, "NTD") == 0 ||
                   std::strcmp(layout, "TND") == 0;
    shape.sequenceMajor = std::strcmp(layout, "BSND") == 0 ||
                          std::strcmp(layout, "TND") == 0;
    return shape.packed || shape.sequenceMajor ||
           std::strcmp(layout, "BNSD") == 0;
}

bool ResolveInputs(gert::TilingContext *context, FinalizeShape &info)
{
    const auto *q = context->GetInputShape(FINALIZE_INPUT_QG_SCALED);
    const auto *aqk = context->GetInputShape(FINALIZE_INPUT_AQK);
    const auto *vNew = context->GetInputShape(FINALIZE_INPUT_V_NEW);
    const auto *h = context->GetInputShape(FINALIZE_INPUT_H);
    const auto *out = context->GetOutputShape(0);
    if (q == nullptr || aqk == nullptr || vNew == nullptr ||
        h == nullptr || out == nullptr) {
        return false;
    }
    const gert::Shape &qShape = q->GetOriginShape();
    const gert::Shape &aShape = aqk->GetOriginShape();
    const gert::Shape &vShape = vNew->GetOriginShape();
    const gert::Shape &hShape = h->GetOriginShape();
    const gert::Shape &oShape = out->GetOriginShape();
    if (qShape.GetDimNum() == 0 || vShape.GetDimNum() == 0 || aShape.GetDimNum() == 0) return false;
    info.keyDim = qShape.GetDim(qShape.GetDimNum()-1);
    info.valueDim = vShape.GetDim(vShape.GetDimNum()-1);
    info.chunkSize = aShape.GetDim(aShape.GetDimNum()-1);
    const bool general = context->GetInputDesc(FINALIZE_INPUT_QG_SCALED)->GetDataType() == ge::DT_FLOAT;
    if (info.chunkSize != 64 && !(general && info.chunkSize == 32)) return false;
    const bool equalPair = info.keyDim == info.valueDim &&
        (info.keyDim == 60 || info.keyDim == 64 || info.keyDim == 100 || info.keyDim == 128 || info.keyDim == 256);
    if ((!general && (info.keyDim != 128 || info.valueDim != 128)) ||
        (general && !equalPair && !(info.keyDim == 64 && info.valueDim == 32))) return false;
    if (info.packed) {
        if (qShape.GetDimNum() != 3) {
            return false;
        }
        info.batch = 1;
        info.heads = static_cast<uint64_t>(qShape.GetDim(0));
        info.seqLen = static_cast<uint64_t>(qShape.GetDim(1));
        const bool vShapeValid =
            HasShape(vShape, {static_cast<int64_t>(info.heads),
                              static_cast<int64_t>(info.seqLen), info.valueDim}) ||
            HasShape(vShape, {1, static_cast<int64_t>(info.heads),
                              static_cast<int64_t>(info.seqLen), info.valueDim});
        if (!HasShape(aShape, {static_cast<int64_t>(info.heads),
                               static_cast<int64_t>(info.seqLen), info.chunkSize}) ||
            !vShapeValid) {
            return false;
        }
        return info.sequenceMajor
            ? HasShape(oShape, {static_cast<int64_t>(info.seqLen),
                                static_cast<int64_t>(info.heads), info.valueDim})
            : HasShape(oShape, {static_cast<int64_t>(info.heads),
                                static_cast<int64_t>(info.seqLen), info.valueDim});
    }
    if (qShape.GetDimNum() != 4) {
        return false;
    }
    info.batch = static_cast<uint64_t>(qShape.GetDim(0));
    info.heads = static_cast<uint64_t>(qShape.GetDim(1));
    info.seqLen = static_cast<uint64_t>(qShape.GetDim(2));
    if (!HasShape(aShape, {static_cast<int64_t>(info.batch),
                           static_cast<int64_t>(info.heads),
                           static_cast<int64_t>(info.seqLen), info.chunkSize}) ||
        !HasShape(vShape, {static_cast<int64_t>(info.batch),
                           static_cast<int64_t>(info.heads),
                           static_cast<int64_t>(info.seqLen), info.valueDim})) {
        return false;
    }
    return info.sequenceMajor
        ? HasShape(oShape, {static_cast<int64_t>(info.batch),
                            static_cast<int64_t>(info.seqLen),
                            static_cast<int64_t>(info.heads), info.valueDim})
        : HasShape(oShape, {static_cast<int64_t>(info.batch),
                            static_cast<int64_t>(info.heads),
                            static_cast<int64_t>(info.seqLen), info.valueDim});
}

bool ResolveSequenceInfo(gert::TilingContext *context,
                         const FinalizeShape &info, uint64_t &seqNum,
                         uint64_t &totalChunks, bool &isVarLen)
{
    const auto *cu = context->GetOptionalInputTensor(
        FINALIZE_INPUT_CU_SEQLENS);
    const auto *indices = context->GetOptionalInputTensor(
        FINALIZE_INPUT_CHUNK_INDICES);
    const auto *cuDesc = context->GetOptionalInputDesc(
        FINALIZE_INPUT_CU_SEQLENS);
    const auto *indexDesc = context->GetOptionalInputDesc(
        FINALIZE_INPUT_CHUNK_INDICES);
    const auto *cuShape = context->GetOptionalInputShape(
        FINALIZE_INPUT_CU_SEQLENS);
    const auto *indexShape = context->GetOptionalInputShape(
        FINALIZE_INPUT_CHUNK_INDICES);
    if ((cu != nullptr) != (cuDesc != nullptr) ||
        (cu != nullptr) != (cuShape != nullptr) ||
        (indices != nullptr) != (indexDesc != nullptr) ||
        (indices != nullptr) != (indexShape != nullptr)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "cu_seqlens,chunk_indices",
            std::string("cu=") + (cu != nullptr ? "present" : "absent") + ",index=" +
                (indices != nullptr ? "present" : "absent") + ",cuDesc=" +
                (cuDesc != nullptr ? "present" : "absent") + ",indexDesc=" +
                (indexDesc != nullptr ? "present" : "absent"),
            "可选 metadata 的 descriptor、shape 与常量值必须同时存在");

        return false;
    }
    isVarLen = cu != nullptr;
    if (!isVarLen) {
        if (indices != nullptr) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "cu_seqlens",
                "chunk_indices=present,cu_seqlens=absent",
                "chunk_indices 必须和 cu_seqlens 一起传入");

            return false;
        }
        seqNum = info.batch;
        const uint64_t chunkRows = static_cast<uint64_t>(info.chunkSize);
        totalChunks = (info.seqLen - 1) / chunkRows + 1;
        return true;
    }
    if (info.batch != 1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "B", std::to_string(info.batch), "varlen input requires B=1");
        return false;
    }
    const gert::Shape &cuStorageShape = cu->GetStorageShape();
    if (cuStorageShape.GetDimNum() != 1 || cuStorageShape.GetDim(0) < 2) {
        return false;
    }
    const int64_t *lengths = cu->GetData<int64_t>();
    if (lengths == nullptr) {
        return false;
    }
    seqNum = static_cast<uint64_t>(cuStorageShape.GetDim(0) - 1);
    if (lengths[0] != 0 ||
        lengths[seqNum] != static_cast<int64_t>(info.seqLen)) {
        return false;
    }
    totalChunks = 0;
    const bool allowEmpty=platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetCurNpuArch()==NpuArch::DAV_2201;
    for (uint64_t seq = 0; seq < seqNum; ++seq) {
        if (lengths[seq + 1] < lengths[seq] ||
            (lengths[seq + 1] == lengths[seq] && !allowEmpty) ||
            lengths[seq + 1] > static_cast<int64_t>(info.seqLen)) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context->GetNodeName(), "cu_seqlens", std::to_string(seq),
            "cu_seqlens 必须从 0 到 T 严格递增");
            return false;
        }
        const uint64_t length = static_cast<uint64_t>(
            lengths[seq + 1] - lengths[seq]);
        const uint64_t chunkRows = static_cast<uint64_t>(info.chunkSize);
        totalChunks += (length + chunkRows - 1) / chunkRows;
        if (totalChunks > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
    }
    if (indices == nullptr) {
        return true;
    }
    const gert::Shape &indexStorageShape = indices->GetStorageShape();
    if (indexStorageShape.GetDimNum() != 1 ||
        indexStorageShape.GetDim(0) != static_cast<int64_t>(2 * totalChunks)) {
        return false;
    }
    const int64_t *pairs = indices->GetData<int64_t>();
    if (pairs == nullptr) {
        return false;
    }
    uint64_t offset = 0;
    for (uint64_t seq = 0; seq < seqNum; ++seq) {
        const uint64_t length = static_cast<uint64_t>(
            lengths[seq + 1] - lengths[seq]);
        const uint64_t chunkRows = static_cast<uint64_t>(info.chunkSize);
        const uint64_t chunks = (length + chunkRows - 1) / chunkRows;
        for (uint64_t chunk = 0; chunk < chunks; ++chunk) {
            if (pairs[offset] != static_cast<int64_t>(seq) ||
                pairs[offset + 1] != static_cast<int64_t>(chunk)) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "chunk_indices",
                    std::to_string(pairs[offset]) + "," + std::to_string(pairs[offset + 1]) + " vs " +
                        std::to_string(seq) + "," + std::to_string(chunk),
                    "chunk_indices 必须是规范的 sequence-major (seq,chunk) 序列");

                return false;
            }
            offset += 2;
        }
    }
    return true;
}

} // namespace

ge::graphStatus Tiling4ChunkKdaFwdFinalize(gert::TilingContext *context)
{
    const auto *attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const char *layout = attrs->GetStr(FINALIZE_ATTR_OUTPUT_LAYOUT);
    const bool *stateVFirst = attrs->GetAttrPointer<bool>(
        FINALIZE_ATTR_STATE_V_FIRST);
    FinalizeShape info;
    if (stateVFirst == nullptr || !ReadLayout(layout, info)) {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(context->GetNodeName(), "output_layout",
            std::string(layout == nullptr ? "<null>" : layout) + ",state_v_first=" +
                (stateVFirst != nullptr ? "present" : "absent"),
            "output_layout 只支持 BNSD/BSND/NTD/TND，且 state_v_first 必须提供");

        return ge::GRAPH_FAILED;
    }
    const auto *qDesc = context->GetInputDesc(FINALIZE_INPUT_QG_SCALED);
    const bool general = qDesc != nullptr && qDesc->GetDataType() == ge::DT_FLOAT;
    const char *dtypeInputNames[] = {"qg_scaled", "Aqk", "v_new", "h"};
    for (size_t index = 0; index <= FINALIZE_INPUT_H; ++index) {
        const auto *desc = context->GetInputDesc(index);
        if (desc == nullptr || desc->GetDataType() != (general ? ge::DT_FLOAT : ge::DT_BF16)) {
            const std::string actual = desc == nullptr
                ? std::string("nullptr")
                : ge::TypeUtils::DataTypeToSerialString(desc->GetDataType());
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                context->GetNodeName(), dtypeInputNames[index], actual,
                "qg_scaled/Aqk/v_new/h 均必须为 BF16");
            return ge::GRAPH_FAILED;
        }
    }
    const auto *outputDesc = context->GetOutputDesc(0);
    if (outputDesc == nullptr || (outputDesc->GetDataType() != ge::DT_BF16 &&
        !(general && (outputDesc->GetDataType() == ge::DT_FLOAT16 ||
                      outputDesc->GetDataType() == ge::DT_FLOAT))) ||
        !ResolveInputs(context, info) || info.batch == 0 || info.heads == 0 ||
        info.seqLen == 0 ||
        info.batch > std::numeric_limits<uint32_t>::max() ||
        info.heads > std::numeric_limits<uint32_t>::max() ||
        info.seqLen > std::numeric_limits<uint32_t>::max()) {
        char qgBuffer[96] = {0};
        char aqkBuffer[96] = {0};
        char vNewBuffer[96] = {0};
        char hBuffer[96] = {0};
        char outBuffer[96] = {0};
        FormatInputShape(context, FINALIZE_INPUT_QG_SCALED, qgBuffer, sizeof(qgBuffer));
        FormatInputShape(context, FINALIZE_INPUT_AQK, aqkBuffer, sizeof(aqkBuffer));
        FormatInputShape(context, FINALIZE_INPUT_V_NEW, vNewBuffer, sizeof(vNewBuffer));
        FormatInputShape(context, FINALIZE_INPUT_H, hBuffer, sizeof(hBuffer));
        FormatOutputShape(context, 0, outBuffer, sizeof(outBuffer));
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(),
            "qg_scaled,Aqk,v_new,h,out",
            std::string("qg_scaled=") + qgBuffer + ",Aqk=" + aqkBuffer + ",v_new=" + vNewBuffer +
                ",h=" + hBuffer + ",out=" + outBuffer,
            "输入/输出必须匹配 head-major BF16、K=V=128、Aqk 末维 64 与 output_layout");

        return ge::GRAPH_FAILED;
    }
    if (outputDesc->GetDataType() == ge::DT_FLOAT &&
        !((info.keyDim == 256 && info.valueDim == 256) ||
          (!*stateVFirst &&
           ((info.keyDim == info.valueDim &&
             (info.keyDim == 60 || info.keyDim == 64 ||
              info.keyDim == 100 || info.keyDim == 128)) ||
            (info.keyDim == 64 && info.valueDim == 32))))) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "out",
            "FP32 output requires the KV256 route or a small-KV K-first P32 route");
        return ge::GRAPH_FAILED;
    }
    const auto *cuDesc = context->GetOptionalInputDesc(
        FINALIZE_INPUT_CU_SEQLENS);
    const auto *indexDesc = context->GetOptionalInputDesc(
        FINALIZE_INPUT_CHUNK_INDICES);
    if ((cuDesc != nullptr && cuDesc->GetDataType() != ge::DT_INT64) ||
        (indexDesc != nullptr && indexDesc->GetDataType() != ge::DT_INT64)) {
        const std::string actual =
            std::string("cu_seqlens=") +
            (cuDesc == nullptr ? "absent"
                               : ge::TypeUtils::DataTypeToSerialString(cuDesc->GetDataType())) +
            ",chunk_indices=" +
            (indexDesc == nullptr ? "absent"
                                  : ge::TypeUtils::DataTypeToSerialString(indexDesc->GetDataType()));
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context->GetNodeName(), "cu_seqlens,chunk_indices", actual,
            "cu_seqlens/chunk_indices 仅支持 INT64 host 元数据");
        return ge::GRAPH_FAILED;
    }

    uint64_t seqNum = 0;
    uint64_t totalChunks = 0;
    bool isVarLen = false;
    if (!ResolveSequenceInfo(context, info, seqNum, totalChunks, isVarLen) ||
        seqNum > std::numeric_limits<uint32_t>::max() ||
        totalChunks > std::numeric_limits<uint32_t>::max()) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context->GetNodeName(), "seq_num,totalChunks",
            std::to_string(seqNum) + "," + std::to_string(totalChunks),
            "变长 metadata 无效或 chunk 数超限");

        return ge::GRAPH_FAILED;
    }
    const auto &h = context->GetInputShape(FINALIZE_INPUT_H)->GetOriginShape();
    const int64_t hBatch = static_cast<int64_t>(info.batch);
    if (!HasShape(h, {hBatch, static_cast<int64_t>(totalChunks),
                      static_cast<int64_t>(info.heads), *stateVFirst ? info.valueDim : info.keyDim, *stateVFirst ? info.keyDim : info.valueDim})) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context->GetNodeName(), "h", "C=" + std::to_string(totalChunks),
            "h 必须为 [B,C,HV,128,128]");
        return ge::GRAPH_FAILED;
    }

    const auto platform = platform_ascendc::PlatformAscendC(
        context->GetPlatformInfo());
    if (general && platform.GetCurNpuArch() != NpuArch::DAV_2201) return ge::GRAPH_FAILED;
    const bool isNonArch22 =
        platform.GetCurNpuArch() == NpuArch::DAV_3510 ||
        platform.GetCurNpuArch() == NpuArch::DAV_9201;
    ChunkKdaFwdFinalizeScheduleContext scheduleContext;
    scheduleContext.batch = info.batch;
    scheduleContext.valueHeadNum = info.heads;
    scheduleContext.chunksPerSequence = totalChunks;
    scheduleContext.totalVarLenChunks = totalChunks;
    scheduleContext.aicCoreNum = platform.GetCoreNumAic();
    scheduleContext.libApiWorkspaceBytes = platform.GetLibApiWorkSpaceSize();
    scheduleContext.headGroupSize = isNonArch22 ? 0 : FINALIZE_A2A3_HEAD_GROUP_SIZE;
    scheduleContext.isVarLen = isVarLen;
    ChunkKdaFwdFinalizeSchedule schedule;
    uint64_t p32WorkspaceOffset = 0;
    bool p32Path = false;
    bool p32HeadOnly = false;
    const bool kv256 = general && info.keyDim == 256 && info.valueDim == 256 &&
                       info.chunkSize == 64;
    constexpr bool p32PairFallback = false;
    if (general) {
        // P32 fast path qualification: FP32 caches on A2/A3. Device-validated
        // domain (A3, CANN 9.3.0.P009): dense or packed, K-first, the ACLNN
        // dimension pairs (K=V in {60,64,100,128,256} or K=64/V=32). V-first
        // keeps the AIV-only fallback. Packed K=V=256 uses the sequence-metadata
        // mapping in the P32 body. The five small-KV packed pairs are isolated
        // qualification candidates and require real-cache o/ht and task checks.
        // The output row stride is heads*V elements; the AIV store instruction
        // takes a uint32 byte stride, so keep that representable as well.
        const bool supportedPair =
            (info.keyDim == info.valueDim &&
             (info.keyDim == 60 || info.keyDim == 64 || info.keyDim == 100 ||
              info.keyDim == 128 || info.keyDim == 256)) ||
            (info.keyDim == 64 && info.valueDim == 32);
        const bool packedP32Qualified = !isVarLen ||
            (info.keyDim == 256 && info.valueDim == 256) || supportedPair;
        p32Path = packedP32Qualified &&
                  !*stateVFirst && supportedPair &&
                  info.heads * info.valueDim <=
                      std::numeric_limits<uint32_t>::max() / 2;
        if (outputDesc->GetDataType() == ge::DT_FLOAT &&
            info.keyDim != 256 && !p32Path) return ge::GRAPH_FAILED;
        if (p32Path) {
            const uint64_t tiles = (info.valueDim + 63) / 64;
            const uint64_t limit = std::numeric_limits<uint32_t>::max();
            if (info.heads > limit / tiles || info.batch > limit / (info.heads * tiles) ||
                totalChunks == 0 || totalChunks > limit / (info.batch * info.heads * tiles) ||
                platform.GetCoreNumAic() == 0) return ge::GRAPH_FAILED;
            const uint64_t work = info.batch * totalChunks * info.heads * tiles;
            schedule.usedCoreNum = static_cast<uint32_t>(
                std::min(work, static_cast<uint64_t>(platform.GetCoreNumAic())));
            schedule.headsPerPartition = 1;
            schedule.chunkWorkItems = work;
            // Mapping freeze (Phase 3 device pairing): head-only resident wins
            // when chunk-head works are plentiful; V-split wins on low-work
            // shapes (its extra V parallelism).
            const uint64_t headOnlyWorks = info.batch * totalChunks * info.heads;
            p32HeadOnly = !p32PairFallback && headOnlyWorks >=
                (platform.GetCoreNumAic() / 2 < 8 ? 8 : platform.GetCoreNumAic() / 2);
            // Two 16 KiB FP32 result slots per core, selected by generation%2.
            const uint64_t perCore = (p32PairFallback ? 4ULL : (kv256 ? 0ULL : 2ULL)) * 64U * 64U * sizeof(float);
            const uint64_t systemBytes = platform.GetLibApiWorkSpaceSize();
            if (schedule.usedCoreNum == 0 ||
                perCore > std::numeric_limits<uint64_t>::max() / schedule.usedCoreNum ||
                systemBytes >
                    std::numeric_limits<uint64_t>::max() -
                        static_cast<uint64_t>(schedule.usedCoreNum) * perCore)
                return ge::GRAPH_FAILED;
            schedule.workspaceBytes =
                systemBytes + static_cast<uint64_t>(schedule.usedCoreNum) * perCore;
            // asc_opc passes usrWorkspace to the kernel: the parameter already
            // skips the system prefix (same verified convention as FwdH c8).
            // The kernel must add this offset to the raw parameter, never to
            // GetUserWorkspace(...) again.
            p32WorkspaceOffset = 0;
        } else {
            const uint64_t tiles = (info.valueDim + 31) / 32;
            const uint64_t limit = std::numeric_limits<uint32_t>::max();
            const uint64_t batches = isVarLen ? 1 : info.batch;
            if (info.heads > limit / tiles || batches > limit / (info.heads * tiles) ||
                totalChunks == 0 || totalChunks > limit / (batches * info.heads * tiles) ||
                platform.GetCoreNumAiv() == 0) return ge::GRAPH_FAILED;
            const uint64_t work = batches * totalChunks * info.heads * tiles;
            schedule.usedCoreNum = static_cast<uint32_t>(std::min(work, static_cast<uint64_t>(platform.GetCoreNumAiv())));
            schedule.headsPerPartition = 1;
            schedule.chunkWorkItems = work;
            schedule.workspaceBytes = platform.GetLibApiWorkSpaceSize();
        }
    } else if (!ChunkKdaFwdFinalizeTilingProcessor(scheduleContext).Process(schedule)) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
            "%s: chunk-first/head 分核或 workspace 规划失败。", __func__);

        return ge::GRAPH_FAILED;
    }

    ChunkKdaFwdFinalizeTilingData tiling;
    tiling.set_batch(static_cast<uint32_t>(info.batch));
    tiling.set_seqNum(static_cast<uint32_t>(seqNum));
    tiling.set_seqLen(static_cast<uint32_t>(info.seqLen));
    tiling.set_valueHeadNum(static_cast<uint32_t>(info.heads));
    tiling.set_totalChunks(static_cast<uint32_t>(totalChunks));
    tiling.set_usedCoreNum(schedule.usedCoreNum);
    tiling.set_headsPerPartition(schedule.headsPerPartition);
    tiling.set_isVarLen(isVarLen);
    tiling.set_outputSequenceMajor(info.sequenceMajor);
    tiling.set_stateVFirst(*stateVFirst);
    tiling.set_keyDim(info.keyDim);
    tiling.set_valueDim(info.valueDim);
    tiling.set_p32WorkspaceOffset(p32WorkspaceOffset);
    // Same-L0C accumulation is the production default. The pair fallback
    // (C0=QH/C1=AV, two products per GM slot, AIV add) stays selectable via
    // this tiling flag if the frozen precision policy ever requires it; the
    // workspace must then double per core (see Finalize P32 design).
    tiling.set_p32PairFallback(p32PairFallback);
    tiling.set_p32HeadOnly(p32HeadOnly);
    tiling.set_chunkSize(static_cast<uint32_t>(info.chunkSize));
    const uint64_t minimumChunksPerCore =
        schedule.chunkWorkItems / schedule.usedCoreNum;
    const uint64_t moverMinimumChunksPerCore = isVarLen
        ? FINALIZE_AIV_MOVER_VARLEN_MIN_CHUNKS_PER_CORE
        : FINALIZE_AIV_MOVER_DENSE_MIN_CHUNKS_PER_CORE;
    const bool useAivInputMover =
        isNonArch22 && schedule.headsPerPartition == info.heads &&
        minimumChunksPerCore >= moverMinimumChunksPerCore;
    using namespace KdaFinalize;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(
        static_cast<uint64_t>(useAivInputMover ? 1 : 0), static_cast<uint64_t>(p32Path),
        static_cast<uint64_t>(general && !(kv256 && p32Path)));
    context->SetTilingKey(tilingKey);
    OP_LOGD(context->GetNodeName(), "tilingKey: %lu, useAivInputMover: %d, p32Path: %d",
            static_cast<unsigned long>(tilingKey), useAivInputMover, p32Path);
    context->SetBlockDim(schedule.usedCoreNum);
    if (useAivInputMover &&
        context->SetScheduleMode(FINALIZE_MIX_BATCH_MODE) != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "%s: 设置 A5/A6 MIX AIC/AIV batch 调度模式失败",
                               __func__);

        return ge::GRAPH_FAILED;
    }
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr ||
        schedule.workspaceBytes > std::numeric_limits<size_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = static_cast<size_t>(schedule.workspaceBytes);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForChunkKdaFwdFinalize(
    gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkKdaFwdFinalize)
    .Tiling(Tiling4ChunkKdaFwdFinalize)
    .TilingParse<ChunkKdaFwdFinalizeCompileInfo>(
        TilingPrepareForChunkKdaFwdFinalize);

} // namespace optiling
