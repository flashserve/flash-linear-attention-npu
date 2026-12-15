/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file chunk_fwd_h_tiling.cpp
 * \brief
 */

#include "../op_kernel/chunk_fwd_h_struct.h"
#include "graph/utils/type_utils.h"
#include <cstring>

#include "chunk_fwd_h_tiling.h"
#include <limits>
#include <algorithm>
#include <register/op_impl_registry.h>
#include "tiling_base/data_copy_transpose_tiling.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/chunk_fwd_h_tiling_key.h"
#include "chunk_fwd_h_tiling_processor.h"
#include <cstdint>
#include <limits>

namespace optiling {
// Qualification only. Public validity remains owned by existing ACLNN/Host checks.
struct FwdHP32Qualification {
    bool arch22=false, keyGateOnly=false, fp32Caches=false, ndCaches=false;
    bool denseBnsd=false, noSequenceMetadata=false, varlenHeadMajor=false, fp32State=false;
    bool stateVFirst=false, saveNewValue=false;
    int64_t batch=0, headsK=0, headsV=0, tokens=0, chunk=0, k=0, v=0;
};
inline bool UseFwdHP32K256(const FwdHP32Qualification &q) {
    // Leave room for the final task += blocks, and for ceil(tokens / 64).
    constexpr int64_t maxTasks = std::numeric_limits<uint32_t>::max() -
        std::numeric_limits<uint16_t>::max();
    return q.arch22 && q.keyGateOnly && q.fp32Caches && q.ndCaches &&
        ((q.denseBnsd && q.noSequenceMetadata) || q.varlenHeadMajor) &&
        q.fp32State && !q.stateVFirst &&
        q.saveNewValue && q.batch>0 && q.headsK>0 &&
        q.headsK<=maxTasks/8 && q.batch<=maxTasks/(q.headsK*8) &&
        q.headsK==q.headsV && q.tokens>=1 &&
        q.tokens<=std::numeric_limits<uint32_t>::max()-63 &&
        (q.chunk==64 || q.chunk==32) && q.k==256 && q.v==256;
}
}
// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
// FP32 state and key-wise gate on A2/A3. Zero delegates to the existing path.
#include <cstdint>

namespace optiling {

inline int UseFwdHP32Gen(bool arch22, bool keyGateOnly, bool fp32Caches, bool ndCaches,
                         bool denseBnsd, bool noSequenceMetadata,
                         bool varlenHeadMajor, bool validVarlen, bool fp32State,
                         bool stateVFirst, bool saveNewValue, int64_t batch,
                         int64_t headsK, int64_t headsV, int64_t tokens, int64_t chunk,
                         int64_t k, int64_t v)
{
    if (!arch22 || !keyGateOnly || !fp32Caches || !ndCaches ||
        !fp32State || stateVFirst || !saveNewValue) {
        return 0;
    }
    if (batch <= 0 || headsK <= 0 || headsK != headsV || tokens <= 0 ||
        (chunk != 64 && chunk != 32)) {
        return 0;
    }
    // The first packed Cube qualification reuses the proven aligned K64/N64
    // body with sequence-local token and global chunk addressing. The host
    // supplies nonnegative chunk counts. Empty tasks use a state-only AIV
    // copy and both sides skip the nonempty cross-core transaction.
    if (varlenHeadMajor && validVarlen && k == 64 && v == 64) {
        return 9;
    }
    if (varlenHeadMajor && validVarlen && k == 60 && v == 60) return 12;
    if (varlenHeadMajor && validVarlen && k == 100 && v == 100) return 13;
    if (varlenHeadMajor && validVarlen && k == 64 && v == 32) return 14;
    if (varlenHeadMajor && validVarlen && k == 128 && v == 128) return 15;
    if (!denseBnsd || !noSequenceMetadata) return 0;
    if (k == 64 && v == 64) {
        return 1; // K64/N64
    }
    if (k == 128 && v == 128) {
        return 2; // K128/N64
    }
    if (k == 64 && v == 32) return 3;
    if (k == 60 && v == 60) {
        return 10; // K60/N64 public W/kg/H direct-load qualification
    }
    if (k == 100 && v == 100) {
        return 11; // K100/N64 public W/kg/H direct-load qualification
    }
    return 0;
}

// Per-core P + right + D + control. Match arch22/chunk_fwd_h_p32_gen.h.
inline int64_t FwdHP32GenRecordBytes(int mode)
{
    switch (mode) {
        case 1: return 49408;  // Q64/N64
        case 2: return 65792;  // Q128/N64
        case 3: return 24832;  // Q64/N32
        case 9: return 49408;  // Q64/N64 packed, direct public caches
        case 10: return 49408; // K60/N64 dense direct public caches
        case 11: return 65792; // K100/N64 dense direct public caches
        case 12: return 49408; // K60/N64 packed direct public caches
        case 13: return 65792; // K100/N64 packed direct public caches
        case 14: return 24832; // K64/V32 packed N32 direct public caches
        case 15: return 65792; // K128/V128 packed direct public caches
        default: return 0;
    }
}

} // namespace optiling

namespace optiling {

static bool ChunkFwdHDtypeToTemplateToken(ge::DataType dtype, uint64_t &token)
{
    using namespace GDN;
    if (dtype == ge::DT_BF16) {
        token = CHUNK_FWD_H_TPL_BF16;
        return true;
    }
    if (dtype == ge::DT_FLOAT) {
        token = CHUNK_FWD_H_TPL_FP32;
        return true;
    }
    return false;
}

static constexpr size_t INPUT_K_IDX = 0;
static constexpr size_t INPUT_W_IDX = 1;
static constexpr size_t INPUT_U_IDX = 2;
static constexpr size_t INPUT_G_IDX = 3;
static constexpr size_t INPUT_GK_IDX = 4;
static constexpr size_t INPUT_INITIAL_STATE_IDX = 5;
static constexpr size_t INPUT_SEQLENS_IDX = 6;
static constexpr size_t INPUT_CHUNK_INDICES_IDX = 7;
static constexpr size_t OUTPUT_FINAL_STATE_IDX = 2;

static constexpr size_t ATTR_STORE_FINAL_STATE_IDX = 0;
static constexpr size_t ATTR_CHUNK_SIZE_IDX = 1;
static constexpr size_t ATTR_SAVE_NEW_VALUE_IDX = 2;
static constexpr size_t ATTR_USE_EXP2_IDX = 3;
static constexpr size_t ATTR_STATE_V_FIRST_IDX = 4;
static constexpr size_t ATTR_LOGICAL_BATCH_IDX = 5;
static constexpr size_t ATTR_LOGICAL_SEQLEN_IDX = 6;
static constexpr size_t ATTR_LOGICAL_K_HEADS_IDX = 7;
static constexpr size_t ATTR_LOGICAL_V_HEADS_IDX = 8;
static constexpr size_t ATTR_LOGICAL_K_DIM_IDX = 9;
static constexpr size_t ATTR_LOGICAL_V_DIM_IDX = 10;
static constexpr size_t ATTR_SEQ_CHUNK_COUNTS_IDX = 11;
static constexpr size_t ATTR_LAYOUT_IDX = 12;

static constexpr int64_t V_DIM_128 = 128;
static constexpr int64_t K_DIM_128 = 128;
static constexpr int64_t CHUNK_SIZE_64 = 64;

static void ChunkFwdHTilingDataPrint(gert::TilingContext *context, ChunkFwdHTilingData &tiling)
{
    auto nodeName = context->GetNodeName();
    OP_LOGD(nodeName, ">>>>>>>>>>>>>>> Start to print ChunkFwdH tiling data <<<<<<<<<<<<<<<<");
    OP_LOGD(nodeName, "=== batch: %ld", tiling.get_batch());
    OP_LOGD(nodeName, "=== seqlen: %ld", tiling.get_seqlen());
    OP_LOGD(nodeName, "=== kNumHead: %ld", tiling.get_kNumHead());
    OP_LOGD(nodeName, "=== vNumHead: %ld", tiling.get_vNumHead());
    OP_LOGD(nodeName, "=== kHeadDim: %ld", tiling.get_kHeadDim());
    OP_LOGD(nodeName, "=== vHeadDim: %ld", tiling.get_vHeadDim());
    OP_LOGD(nodeName, "=== chunkSize: %ld", tiling.get_chunkSize());
    OP_LOGD(nodeName, "=== useInitialState: %ld", tiling.get_useInitialState());
    OP_LOGD(nodeName, "=== storeFinalState: %ld", tiling.get_storeFinalState());
    OP_LOGD(nodeName, "=== isVariedLen: %ld", tiling.get_isVariedLen());
    OP_LOGD(nodeName, "=== shapeBatch: %ld", tiling.get_shapeBatch());
    OP_LOGD(nodeName, "=== tokenBatch: %ld", tiling.get_tokenBatch());
    OP_LOGD(nodeName, ">>>>>>>>>>>>>>> Print ChunkFwdH tiling data end <<<<<<<<<<<<<<<<");
}

ge::graphStatus Tiling4ChunkFwdH(gert::TilingContext *context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4ChunkFwdH start.");
    ChunkFwdHTilingData tiling;

    auto cuSeqlensTensor = context->GetOptionalInputTensor(INPUT_SEQLENS_IDX);
    auto initialStateTensor = context->GetOptionalInputTensor(INPUT_INITIAL_STATE_IDX);
    bool useInitialState = initialStateTensor != nullptr;
    auto gTensor = context->GetOptionalInputTensor(INPUT_G_IDX);
    auto gkTensor = context->GetOptionalInputTensor(INPUT_GK_IDX);
    bool useG = gTensor != nullptr;
    bool useGk = gkTensor != nullptr;
    OP_CHECK_IF(useG == useGk,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    context->GetNodeName(), "g,gk",
                    std::string("g=") + (useG ? "present" : "absent") +
                        ",gk=" + (useGk ? "present" : "absent"),
                    "exactly one of g and gk must be provided"),
                return ge::GRAPH_FAILED);
    auto gateTensor = useGk ? gkTensor : gTensor;

    uint64_t gateDtypeToken = 0;
    // g/gk 仅支持 BF16/FP32，本处是唯一 dtype 校验门；
    // 扩展 dtype 时需同步评估 gated 复用支持面。
    OP_CHECK_IF(!ChunkFwdHDtypeToTemplateToken(gateTensor->GetDataType(), gateDtypeToken),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context->GetNodeName(), useGk ? "gk" : "g",
                    ge::TypeUtils::DataTypeToSerialString(gateTensor->GetDataType()),
                    "BF16 or FP32"),
                return ge::GRAPH_FAILED);

    auto attrPtr = context->GetAttrs();
    bool storeFinalState = *(attrPtr->GetAttrPointer<bool>(ATTR_STORE_FINAL_STATE_IDX));
    int64_t chunkSize = *(attrPtr->GetAttrPointer<int64_t>(ATTR_CHUNK_SIZE_IDX));
    bool saveNewValue = *(attrPtr->GetAttrPointer<bool>(ATTR_SAVE_NEW_VALUE_IDX));
    bool useExp2 = *(attrPtr->GetAttrPointer<bool>(ATTR_USE_EXP2_IDX));
    bool stateVFirst = *(attrPtr->GetAttrPointer<bool>(ATTR_STATE_V_FIRST_IDX));
    const char *qkvLayout = attrPtr->GetStr(ATTR_LAYOUT_IDX);
    if (qkvLayout == nullptr) {
        qkvLayout = "BNSD";
    }
    OP_CHECK_IF(std::strcmp(qkvLayout, "BNSD") != 0 && std::strcmp(qkvLayout, "BSND") != 0 &&
                    std::strcmp(qkvLayout, "NTD") != 0 && std::strcmp(qkvLayout, "TND") != 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "layout", qkvLayout,
                                                      "one of BNSD, BSND, NTD or TND"),
                return ge::GRAPH_FAILED);
    const int64_t layoutValue =
        (std::strcmp(qkvLayout, "BSND") == 0 || std::strcmp(qkvLayout, "TND") == 0)
            ? GDN::FwdHLayout::BSND : GDN::FwdHLayout::BNSD;
    int64_t logicalBatch = *(attrPtr->GetAttrPointer<int64_t>(ATTR_LOGICAL_BATCH_IDX));
    int64_t logicalSeqlen = *(attrPtr->GetAttrPointer<int64_t>(ATTR_LOGICAL_SEQLEN_IDX));
    int64_t logicalKHeads = *(attrPtr->GetAttrPointer<int64_t>(ATTR_LOGICAL_K_HEADS_IDX));
    int64_t logicalVHeads = *(attrPtr->GetAttrPointer<int64_t>(ATTR_LOGICAL_V_HEADS_IDX));
    int64_t logicalKDim = *(attrPtr->GetAttrPointer<int64_t>(ATTR_LOGICAL_K_DIM_IDX));
    int64_t logicalVDim = *(attrPtr->GetAttrPointer<int64_t>(ATTR_LOGICAL_V_DIM_IDX));

    ge::DataType resolvedStateDataType = ge::DT_FLOAT;
    if (useInitialState) {
        resolvedStateDataType = initialStateTensor->GetDataType();
    } else if (storeFinalState) {
        auto finalStateDesc = context->GetOutputDesc(OUTPUT_FINAL_STATE_IDX);
        OP_CHECK_IF(finalStateDesc == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "final_state"),
                    return ge::GRAPH_FAILED);
        resolvedStateDataType = finalStateDesc->GetDataType();
    }
    uint64_t stateDtypeToken = 0;
    OP_CHECK_IF(!ChunkFwdHDtypeToTemplateToken(resolvedStateDataType, stateDtypeToken),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context->GetNodeName(), "state",
                    ge::TypeUtils::DataTypeToSerialString(resolvedStateDataType),
                    "BF16 or FP32"),
                return ge::GRAPH_FAILED);

    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    if (ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9201 &&
        layoutValue == GDN::FwdHLayout::BSND) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "layout", qkvLayout,
                                              "BNSD or NTD on DAV_9201");
        return ge::GRAPH_FAILED;
    }

    ChunkFwdHTilingContext tilingCtx{};
    tilingCtx.seqlen = logicalSeqlen;
    tilingCtx.kNumHead = logicalKHeads;
    tilingCtx.kHeadDim = logicalKDim;
    tilingCtx.vNumHead = logicalVHeads;
    tilingCtx.vHeadDim = logicalVDim;
    tilingCtx.shapeBatchDim = logicalBatch;
    tilingCtx.hasCuSeqlens = cuSeqlensTensor != nullptr;
    tilingCtx.cuSeqlensDim0 =
        cuSeqlensTensor != nullptr ? cuSeqlensTensor->GetStorageShape().GetDim(0) : 0;
    tilingCtx.useInitialState = useInitialState;
    tilingCtx.storeFinalState = storeFinalState;
    tilingCtx.layout = layoutValue;
    tilingCtx.chunkSize = chunkSize;
    tilingCtx.aicCoreNum = ascendcPlatform.GetCoreNumAic();
    // gated 复用 eligible（与 kernel 谓词 FwdHGatedReusable 同条件）；仅 DAV_2201
    // ——其余芯片 kernel 无 gated 分支，置 eligible 反致 blockDim/workspace 偏差。
    tilingCtx.gatedEligible = useG &&
        ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_2201;
    tilingCtx.libApiWorkSpaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    // P1: per-sequence chunk counts (ListInt attr #11, built by l0op from the
    // host-readable cu_seqlens). Empty/absent list keeps the uniform partition.
    // 均衡分区仅 DAV_2201 启用（白名单式，新芯片默认不进）。
    tilingCtx.seqChunkCounts = nullptr;
    tilingCtx.seqCount = 0;
    const bool socSupportsBalanced =
        ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_2201;
    if (socSupportsBalanced) {
        const auto *seqChunkList = attrPtr->GetListInt(ATTR_SEQ_CHUNK_COUNTS_IDX);
        if (seqChunkList != nullptr && seqChunkList->GetSize() > 0) {
            tilingCtx.seqChunkCounts = seqChunkList->GetData();
            tilingCtx.seqCount = static_cast<int64_t>(seqChunkList->GetSize());
        }
    }
    // 链摊满仅 DAV_2201 启用（白名单式）。
    tilingCtx.spreadChainsAllowed =
        ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_2201;

    if (tilingCtx.aicCoreNum == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "aicNum", "0",
            "platform must report at least one AIC core");
        return ge::GRAPH_FAILED;
    }

    if (logicalBatch <= 0 || logicalSeqlen <= 0 || logicalKHeads <= 0 || logicalVHeads <= 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context->GetNodeName(), "B,T,HK,HV",
            std::to_string(logicalBatch) + "," + std::to_string(logicalSeqlen) + "," +
                std::to_string(logicalKHeads) + "," + std::to_string(logicalVHeads),
            "batch, sequence length and head counts must be positive");
        return ge::GRAPH_FAILED;
    }
    const bool general = context->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT;
    const bool pair = (logicalKDim == logicalVDim && (logicalKDim == 60 || logicalKDim == 64 ||
        logicalKDim == 100 || logicalKDim == 128 || logicalKDim == 256)) || (logicalKDim == 64 && logicalVDim == 32);
    if ((chunkSize != CHUNK_SIZE_64 && !(general && chunkSize == 32)) ||
        (!general && (logicalKDim != K_DIM_128 || logicalVDim != V_DIM_128)) ||
        (general && (!pair || !useGk || gateTensor->GetDataType() != ge::DT_FLOAT ||
        ascendcPlatform.GetCurNpuArch() != NpuArch::DAV_2201 || layoutValue != GDN::FwdHLayout::BNSD))) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context->GetNodeName(), "K,V,chunk_size",
            std::to_string(logicalKDim) + "," + std::to_string(logicalVDim) + "," +
                std::to_string(chunkSize),
            "requires K=128, V=128 and chunk_size=64");
        return ge::GRAPH_FAILED;
    }
    if (!saveNewValue) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "save_new_value", "false", "must be true");
        return ge::GRAPH_FAILED;
    }
    if ((useG && logicalVHeads % logicalKHeads != 0) || (useGk && logicalKHeads != logicalVHeads)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context->GetNodeName(), "HK,HV",
            std::string("use_g=") + (useG ? "true" : "false") +
                ",use_gk=" + (useGk ? "true" : "false") +
                ",HK=" + std::to_string(logicalKHeads) + ",HV=" + std::to_string(logicalVHeads),
            "g-only requires HV divisible by HK; gk-only requires HK equal to HV");
        return ge::GRAPH_FAILED;
    }

    ::ChunkFwdHPlainTilingData plainTiling{};
    FwdHP32Qualification qualification{};
    qualification.arch22=ascendcPlatform.GetCurNpuArch()==NpuArch::DAV_2201;
    qualification.keyGateOnly=!useG && useGk;
    qualification.fp32Caches=true;qualification.ndCaches=true;
    for (size_t index : {INPUT_K_IDX,INPUT_W_IDX,INPUT_U_IDX,INPUT_GK_IDX}) {
        const auto *desc=index==INPUT_GK_IDX ? context->GetOptionalInputDesc(index)
                                           : context->GetRequiredInputDesc(index);
        qualification.fp32Caches=qualification.fp32Caches && desc!=nullptr && desc->GetDataType()==ge::DT_FLOAT;
        qualification.ndCaches=qualification.ndCaches && desc!=nullptr && desc->GetStorageFormat()==ge::FORMAT_ND;
    }
    for (size_t index : {size_t(0),size_t(1)}) {
        const auto *desc=context->GetOutputDesc(index);
        qualification.fp32Caches=qualification.fp32Caches && desc!=nullptr && desc->GetDataType()==ge::DT_FLOAT;
        qualification.ndCaches=qualification.ndCaches && desc!=nullptr && desc->GetStorageFormat()==ge::FORMAT_ND;
    }
    qualification.denseBnsd=std::strcmp(qkvLayout,"BNSD")==0;
    qualification.noSequenceMetadata=cuSeqlensTensor==nullptr &&
        context->GetOptionalInputTensor(INPUT_CHUNK_INDICES_IDX)==nullptr;
    qualification.varlenHeadMajor=cuSeqlensTensor!=nullptr &&
        (std::strcmp(qkvLayout,"NTD")==0 || std::strcmp(qkvLayout,"BNSD")==0) &&
        logicalBatch==1;
    qualification.fp32State=(!useInitialState || initialStateTensor->GetDataType()==ge::DT_FLOAT) &&
        (!storeFinalState || context->GetOutputDesc(OUTPUT_FINAL_STATE_IDX)->GetDataType()==ge::DT_FLOAT);
    qualification.stateVFirst=stateVFirst;qualification.saveNewValue=saveNewValue;
    qualification.batch=qualification.varlenHeadMajor ? tilingCtx.cuSeqlensDim0-1 : logicalBatch;
    qualification.headsK=logicalKHeads;qualification.headsV=logicalVHeads;
    qualification.tokens=logicalSeqlen;qualification.chunk=chunkSize;
    qualification.k=logicalKDim;qualification.v=logicalVDim;
    bool validVarlen = qualification.varlenHeadMajor &&
        tilingCtx.seqChunkCounts != nullptr && tilingCtx.seqCount == qualification.batch;
    if (validVarlen) {
        for (int64_t seq = 0; seq < tilingCtx.seqCount; ++seq) {
            if (tilingCtx.seqChunkCounts[seq] < 0) {
                validVarlen = false;
                break;
            }
        }
    }
    const bool p32K256=UseFwdHP32K256(qualification);
    if (logicalKDim == 256 && !p32K256) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "KV256",
            "requires the A2/A3 FP32 K-first key-gate path");
        return ge::GRAPH_FAILED;
    }
    const int p32GenMode=UseFwdHP32Gen(
        qualification.arch22,qualification.keyGateOnly,qualification.fp32Caches,
        qualification.ndCaches,qualification.denseBnsd,qualification.noSequenceMetadata,
        qualification.varlenHeadMajor,validVarlen,
        qualification.fp32State,qualification.stateVFirst,qualification.saveNewValue,
        qualification.batch,qualification.headsK,qualification.headsV,
        qualification.tokens,qualification.chunk,qualification.k,qualification.v);
    // 泛化模式的内部分片宽（N32 或 N64）决定任务数：B*H*ceil(V/Ntile)。
    const int64_t genTileWidth = (p32GenMode == 3 || p32GenMode == 14) ? 32 : 64;
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    ChunkFwdHTilingProcessor processor(tilingCtx);
    if (general) {
        const uint64_t sequences = cuSeqlensTensor == nullptr ? logicalBatch : tilingCtx.cuSeqlensDim0-1;
        const uint64_t tiles = (logicalVDim+31)/32;
        const uint64_t limit = std::numeric_limits<uint32_t>::max();
        if (sequences == 0 || logicalVHeads > limit/tiles || sequences > limit/(logicalVHeads*tiles) ||
            ascendcPlatform.GetCoreNumAiv() == 0 || logicalSeqlen > limit) return ge::GRAPH_FAILED;
        blockDim = static_cast<uint32_t>(std::min(sequences*logicalVHeads*tiles, static_cast<uint64_t>(ascendcPlatform.GetCoreNumAiv())));
        workspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
        plainTiling.batch=sequences;plainTiling.seqlen=logicalSeqlen;
        plainTiling.kNumHead=logicalKHeads;plainTiling.vNumHead=logicalVHeads;
        plainTiling.kHeadDim=logicalKDim;plainTiling.vHeadDim=logicalVDim;plainTiling.chunkSize=chunkSize;
        plainTiling.useInitialState=useInitialState;plainTiling.storeFinalState=storeFinalState;
        plainTiling.isVariedLen=cuSeqlensTensor!=nullptr;plainTiling.shapeBatch=logicalBatch;
        plainTiling.tokenBatch=logicalBatch;plainTiling.layout=layoutValue;
        if (p32K256) {
            if (ascendcPlatform.GetCoreNumAic() == 0) return ge::GRAPH_FAILED;
            const uint64_t aicCores = ascendcPlatform.GetCoreNumAic();
            const uint64_t headChains = sequences * static_cast<uint64_t>(logicalVHeads);
            // Choose V-splits per head chain:
            //   1 -> 256 cols/AIC (2 pairSlots x 2 AIV x 64 cols, 4x W/kg reuse + overlap)
            //   2 -> 128 cols/AIC (2 pairSlots x 2 AIV x 32 cols, merged N=64 Cube + overlap)
            //   4 ->  64 cols/AIC (2 pairSlots x 2 AIV x 16 cols, merged N=32 Cube + overlap)
            //   8 ->  32 cols/AIC (1 pairSlot  x 2 AIV x 16 cols, merged N=32 Cube on 16 AICs for H=2)
            uint32_t vSplits = 1U;
            if (headChains >= aicCores) {
                vSplits = 1U;
            } else if (headChains * 2ULL >= aicCores) {
                vSplits = 2U;
            } else if (headChains * 4ULL >= aicCores) {
                vSplits = 4U;
            } else if (headChains * 8ULL <= aicCores) {
                vSplits = 8U;
            } else {
                vSplits = 4U;
            }
            blockDim=static_cast<uint32_t>(std::min<uint64_t>(headChains*vSplits, aicCores));
            // The private route reuses existing fields; no tiling-ABI expansion.
            plainTiling.coreBoundCount=blockDim;
            plainTiling.vUpdateWorkspaceOffset=vSplits;
            // asc_opc passes usrWorkspace to the user kernel: its parameter
            // already skips CANN's reserved prefix. Keep this offset user-relative.
            plainTiling.vWorkspaceOffset=0;
            // Per AIC core: up to 4 (pairSlot, lane) slots x (64 + 256) * vTile * 4B <= 320 KiB.
            const uint32_t pairSlots = vSplits == 8U ? 1U : 2U;
            const uint32_t vTile = 256U / (vSplits * pairSlots * 2U);
            const size_t slotBytes = static_cast<size_t>(pairSlots) * 2U * 320U * vTile * sizeof(float);
            workspaceSize+=static_cast<size_t>(blockDim)*slotBytes;

        } else if (p32GenMode != 0) {
            const uint64_t genVtiles = (static_cast<uint64_t>(logicalVDim) +
                                        static_cast<uint64_t>(genTileWidth) - 1) / genTileWidth;
            if (logicalVHeads > limit/genVtiles || sequences > limit/(logicalVHeads*genVtiles)) {
                return ge::GRAPH_FAILED;
            }
            blockDim=static_cast<uint32_t>(std::min<uint64_t>(
                sequences*logicalVHeads*genVtiles, ascendcPlatform.GetCoreNumAic()));
            plainTiling.coreBoundCount=blockDim;
            plainTiling.vWorkspaceOffset=0;
            const int64_t recordBytes=FwdHP32GenRecordBytes(p32GenMode);
            const uint64_t maxRecords = std::numeric_limits<size_t>::max()/
                (static_cast<uint64_t>(ascendcPlatform.GetLibApiWorkSpaceSize())+
                 static_cast<uint64_t>(recordBytes));
            if (blockDim > maxRecords) return ge::GRAPH_FAILED;
            workspaceSize+=static_cast<size_t>(blockDim)*static_cast<size_t>(recordBytes);
        }
    } else {
        processor.Process(plainTiling, blockDim, workspaceSize);
    }

    // T16：dense 且总 head 任务数（batch × vNumHead）≤ 2×blockDim 时选 1（每
    // AIV 单 head 链，单 slot 大缓冲布局）；超限则 slot1 链缓冲与大缓冲重叠，走 T8。
    const bool denseT16Eligible = !general && !plainTiling.isVariedLen &&
        plainTiling.batch * plainTiling.vNumHead <= 2 * static_cast<int64_t>(blockDim) &&
        plainTiling.seqlen > 0 &&
        ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_2201;

    using namespace GDN;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(
        gateDtypeToken,
        static_cast<uint64_t>(128),
        static_cast<uint64_t>(useGk ? 1 : 0),
        static_cast<uint64_t>(useExp2 ? 1 : 0),
        static_cast<uint64_t>(stateDtypeToken == CHUNK_FWD_H_TPL_FP32 ? 1 : 0),
        static_cast<uint64_t>(stateVFirst ? 1 : 0),
        static_cast<uint64_t>(storeFinalState ? 1 : 0),
        static_cast<uint64_t>(denseT16Eligible ? 1 : 0),
        // GENERAL_PATH 只属于未命中任何 Cube 路由的 general 组合；
        // P32 泛化 key 的 SEL 条目该位为 0，host 必须保持一致。
        static_cast<uint64_t>(p32K256),
        static_cast<uint64_t>(general && !p32K256 && p32GenMode == 0), static_cast<uint64_t>(p32GenMode));
    context->SetTilingKey(tilingKey);
    OP_LOGD(context->GetNodeName(), "tilingKey: %lu", static_cast<unsigned long>(tilingKey));
    OP_LOGD(context->GetNodeName(), "FwdH route p32K256=%d p32Gen=%d general=%d key=%lu block=%u B=%ld H=%ld T=%ld exp2=%d initial=%d final=%d",
        p32K256,p32GenMode,general && !p32K256,static_cast<unsigned long>(tilingKey),blockDim,
        logicalBatch,logicalVHeads,logicalSeqlen,useExp2,useInitialState,storeFinalState);

    context->SetBlockDim(blockDim);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = workspaceSize;
    OP_LOGD(context->GetNodeName(),"workspace = [%zu]", currentWorkspace[0]);

    tiling.set_batch(plainTiling.batch);
    tiling.set_seqlen(plainTiling.seqlen);
    tiling.set_kNumHead(plainTiling.kNumHead);
    tiling.set_vNumHead(plainTiling.vNumHead);
    tiling.set_kHeadDim(plainTiling.kHeadDim);
    tiling.set_vHeadDim(plainTiling.vHeadDim);
    tiling.set_chunkSize(plainTiling.chunkSize);
    tiling.set_useInitialState(plainTiling.useInitialState);
    tiling.set_storeFinalState(plainTiling.storeFinalState);
    tiling.set_isVariedLen(plainTiling.isVariedLen);
    tiling.set_shapeBatch(plainTiling.shapeBatch);
    tiling.set_tokenBatch(plainTiling.tokenBatch);
    tiling.set_layout(plainTiling.layout);
    tiling.set_vWorkspaceOffset(plainTiling.vWorkspaceOffset);
    tiling.set_vUpdateWorkspaceOffset(plainTiling.vUpdateWorkspaceOffset);
    tiling.set_kDecayWorkspaceOffset(plainTiling.kDecayWorkspaceOffset);
    tiling.set_hWorkspaceOffset(plainTiling.hWorkspaceOffset);
    tiling.set_coreBoundCount(plainTiling.coreBoundCount);
    tiling.set_coreTaskBounds(plainTiling.coreTaskBounds);
    tiling.set_gatedEngine(plainTiling.gatedEngine);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    ChunkFwdHTilingDataPrint(context, tiling);
    OP_LOGD(context->GetNodeName(), "Tiling4ChunkFwdH end.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForChunkFwdH(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkFwdH)
    .Tiling(Tiling4ChunkFwdH)
    .TilingParse<ChunkFwdHCompileInfo>(TilingPrepareForChunkFwdH);

} // namespace optiling
