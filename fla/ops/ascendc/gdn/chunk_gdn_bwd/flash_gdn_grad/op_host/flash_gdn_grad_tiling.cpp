/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "flash_gdn_grad_tiling.h"
#include "flash_gdn_grad_tiling_processor.h"
#include "../op_kernel/flash_gdn_grad_tiling_key.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

#include <register/op_impl_registry.h>
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr size_t kInQ = 0;
constexpr size_t kInK = 1;
constexpr size_t kInV = 2;
constexpr size_t kInG = 3;
constexpr size_t kInBeta = 4;
constexpr size_t kInDO = 5;
constexpr size_t kInCuSeqlens = 20;
constexpr size_t kInQkvStrides = 21;

constexpr size_t kAttrScale = 0;
constexpr size_t kAttrFlags = 1;
constexpr size_t kAttrLayoutCode = 2;

uint64_t FloatToBits(float v)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<uint64_t>(bits);
}

} // namespace

ge::graphStatus Tiling4FlashGdnGrad(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    if (platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND910B &&
        platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND910_93) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "soc",
            "FlashGdnGrad only supports Ascend 910B (A2) and Ascend 910_93 (A3)");
        return ge::GRAPH_FAILED;
    }

    const auto qDesc = context->GetInputDesc(kInQ);
    const auto gDesc = context->GetInputDesc(kInG);
    const auto betaDesc = context->GetInputDesc(kInBeta);
    const auto attrs = context->GetAttrs();
    const auto stridesTensor = context->GetOptionalInputTensor(kInQkvStrides);
    if (qDesc == nullptr || gDesc == nullptr || betaDesc == nullptr ||
        attrs == nullptr || stridesTensor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "required inputs/attrs");
        return ge::GRAPH_FAILED;
    }

    const float scale = *attrs->GetAttrPointer<float>(kAttrScale);
    const uint64_t flags = static_cast<uint64_t>(*attrs->GetAttrPointer<int64_t>(kAttrFlags));
    const uint64_t layoutCode = static_cast<uint64_t>(*attrs->GetAttrPointer<int64_t>(kAttrLayoutCode));

    // Use dq/dv output shapes (always contiguous, exact view rank/dims) so non-contiguous
    // q/k/v views (whose GE storage origin shape may be 1D) are handled with zero copy.
    const auto dqShapePtr = context->GetOutputShape(0);
    const auto dvShapePtr = context->GetOutputShape(2);
    if (dqShapePtr == nullptr || dvShapePtr == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "dq/dv output shape");
        return ge::GRAPH_FAILED;
    }
    const auto qShape = dqShapePtr->GetOriginShape();
    const auto vShape = dvShapePtr->GetOriginShape();

    uint64_t B = 1;
    uint64_t T = 0;
    uint64_t HK = 0;
    uint64_t HV = 0;
    uint64_t K = 0;
    uint64_t V = 0;
    if (layoutCode == flash_gdn_grad::kLayoutTND) {
        if (qShape.GetDimNum() != 3 || vShape.GetDimNum() != 3) {
            OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "q/v rank", "non-3D", "3D for TND");
            return ge::GRAPH_FAILED;
        }
        T = static_cast<uint64_t>(qShape.GetDim(0));
        HK = static_cast<uint64_t>(qShape.GetDim(1));
        K = static_cast<uint64_t>(qShape.GetDim(2));
        HV = static_cast<uint64_t>(vShape.GetDim(1));
        V = static_cast<uint64_t>(vShape.GetDim(2));
    } else if (layoutCode == flash_gdn_grad::kLayoutBSND) {
        if (qShape.GetDimNum() != 4 || vShape.GetDimNum() != 4) {
            OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "q/v rank", "non-4D", "4D for BSND");
            return ge::GRAPH_FAILED;
        }
        B = static_cast<uint64_t>(qShape.GetDim(0));
        T = static_cast<uint64_t>(qShape.GetDim(1));
        HK = static_cast<uint64_t>(qShape.GetDim(2));
        K = static_cast<uint64_t>(qShape.GetDim(3));
        HV = static_cast<uint64_t>(vShape.GetDim(2));
        V = static_cast<uint64_t>(vShape.GetDim(3));
    } else if (layoutCode == flash_gdn_grad::kLayoutBNSD) {
        if (qShape.GetDimNum() != 4 || vShape.GetDimNum() != 4) {
            OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "q/v rank", "non-4D", "4D for BNSD");
            return ge::GRAPH_FAILED;
        }
        B = static_cast<uint64_t>(qShape.GetDim(0));
        HK = static_cast<uint64_t>(qShape.GetDim(1));
        T = static_cast<uint64_t>(qShape.GetDim(2));
        K = static_cast<uint64_t>(qShape.GetDim(3));
        HV = static_cast<uint64_t>(vShape.GetDim(1));
        V = static_cast<uint64_t>(vShape.GetDim(3));
    } else {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "layout_code", std::to_string(layoutCode), "0/1/2");
        return ge::GRAPH_FAILED;
    }

    if (K == 0 || K > flash_gdn_grad::kMaxDim || (K % flash_gdn_grad::kDimAlign) != 0 ||
        V == 0 || V > flash_gdn_grad::kMaxDim || (V % flash_gdn_grad::kDimAlign) != 0) {
        OP_LOGE_FOR_INVALID_VALUE(
            context->GetNodeName(), "K/V",
            std::to_string(K) + "/" + std::to_string(V),
            "multiples of 16 in [16, 128]");
        return ge::GRAPH_FAILED;
    }
    if (HK == 0 || HV < HK || (HV % HK) != 0) {
        OP_LOGE_FOR_INVALID_VALUE(
            context->GetNodeName(), "HK/HV",
            std::to_string(HK) + "/" + std::to_string(HV),
            "HK > 0 and HV a positive multiple of HK");
        return ge::GRAPH_FAILED;
    }

    uint64_t numSeqs = B;
    uint64_t maxSeqLen = T;
    const bool isVarlen = (flags & flash_gdn_grad::kFlagIsVarlen) != 0;
    if (isVarlen) {
        const auto cuTensor = context->GetOptionalInputTensor(kInCuSeqlens);
        if (cuTensor == nullptr || cuTensor->GetOriginShape().GetDimNum() != 1 ||
            cuTensor->GetOriginShape().GetDim(0) < 2) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context->GetNodeName(), "cu_seqlens",
                "varlen mode requires 1D cu_seqlens with length >= 2");
            return ge::GRAPH_FAILED;
        }
        numSeqs = static_cast<uint64_t>(cuTensor->GetOriginShape().GetDim(0) - 1);
        const auto placement = cuTensor->GetPlacement();
        if (placement == gert::kOnHost || placement == gert::kFollowing) {
            const int64_t *cu = cuTensor->GetData<int64_t>();
            if (cu != nullptr) {
                if (cu[0] != 0 || static_cast<uint64_t>(cu[numSeqs]) != T) {
                    OP_LOGE_FOR_INVALID_VALUE(
                        context->GetNodeName(), "cu_seqlens",
                        "cu[0]=" + std::to_string(cu[0]) + ", cu[N]=" + std::to_string(cu[numSeqs]),
                        "cu[0]=0 and cu[N]=T=" + std::to_string(T));
                    return ge::GRAPH_FAILED;
                }
                maxSeqLen = 0;
                for (uint64_t i = 0; i < numSeqs; ++i) {
                    if (cu[i + 1] < cu[i]) {
                        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                            context->GetNodeName(), "cu_seqlens",
                            "cu_seqlens must be non-decreasing");
                        return ge::GRAPH_FAILED;
                    }
                    maxSeqLen = std::max<uint64_t>(maxSeqLen, static_cast<uint64_t>(cu[i + 1] - cu[i]));
                }
            }
        }
    }

    const int64_t *stData = stridesTensor->GetData<int64_t>();
    if (stData == nullptr || stridesTensor->GetOriginShape().GetShapeSize() < 15) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "qkv_strides",
            "missing 15-element qkv stride metadata");
        return ge::GRAPH_FAILED;
    }

    const uint64_t workCount = numSeqs * HK;
    const uint64_t numAic = static_cast<uint64_t>(platform.GetCoreNumAic());
    const uint64_t sysWs = static_cast<uint64_t>(platform.GetLibApiWorkSpaceSize());
    const bool disableRecompute = (flags & flash_gdn_grad::kFlagDisableRecompute) != 0;

    const uint64_t dOStride = (layoutCode == flash_gdn_grad::kLayoutBNSD) ? V : (HV * V);
    const bool canUseBt64 =
        !disableRecompute &&
        ((flags & (flash_gdn_grad::kFlagHasAkk | flash_gdn_grad::kFlagHasAqk |
                   flash_gdn_grad::kFlagUseQkL2norm | flash_gdn_grad::kFlagAllowNegEigval)) == 0ULL) &&
        (K == 128ULL && V == 128ULL) &&
        (stData[4] == 1 && stData[9] == 1 && stData[14] == 1) &&
        (static_cast<uint64_t>(stData[2]) <= 32768ULL) &&
        (static_cast<uint64_t>(stData[7]) <= 32768ULL) &&
        (static_cast<uint64_t>(stData[12]) <= 32768ULL) &&
        (dOStride <= 32768ULL);

    uint64_t effFlags = flags;
    flash_gdn_grad::WorkspacePlan wsPlan{};
    if (canUseBt64) {
        const uint64_t maxSeqChunks64 = (maxSeqLen + 63ULL) / 64ULL;
        const bool canCacheWinA4K =
            ((flags & (flash_gdn_grad::kFlagUseGate | flash_gdn_grad::kFlagUseBetaSigmoid |
                       flash_gdn_grad::kFlagOutDALog)) == 0ULL);
        wsPlan = flash_gdn_grad::ComputeWorkspacePlanBt64(
            numAic, workCount, HV, HV / HK, maxSeqChunks64, isVarlen, sysWs, canCacheWinA4K);
        if (wsPlan.valid) {
            effFlags |= flash_gdn_grad::kFlagUseBt64;
            if (wsPlan.coop20) {
                effFlags |= flash_gdn_grad::kFlagCoop20;
            }
            if (wsPlan.cacheWinA4K) {
                effFlags |= flash_gdn_grad::kFlagCacheWinA4K;
            }
        }
    }
    if (!wsPlan.valid) {
        const uint64_t maxSeqChunks =
            (maxSeqLen + flash_gdn_grad::kChunkSize - 1ULL) / flash_gdn_grad::kChunkSize;
        wsPlan = flash_gdn_grad::ComputeWorkspacePlan(
            numAic, workCount, HV, HV / HK, K, V, maxSeqChunks, disableRecompute, sysWs);
    }
    if (!wsPlan.valid) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "workspace",
            "required workspace exceeds 200MB limit");
        return ge::GRAPH_FAILED;
    }

    FlashGdnGradTilingData tiling{};
    tiling.set_batchSize(B);
    tiling.set_seqLen(T);
    tiling.set_numSeqs(numSeqs);
    tiling.set_hk(HK);
    tiling.set_hv(HV);
    tiling.set_groupSize(HV / HK);
    tiling.set_dimK(K);
    tiling.set_dimV(V);
    tiling.set_layoutCode(layoutCode);
    tiling.set_flags(effFlags);
    tiling.set_scaleBits(FloatToBits(scale));
    tiling.set_blockDim(wsPlan.blockDim);
    tiling.set_workCount(workCount);
    tiling.set_segChunks(wsPlan.segChunks);
    tiling.set_maxCkpt(wsPlan.maxCkpt);
    tiling.set_coreStrideBytes(wsPlan.coreStrideBytes);
    tiling.set_globalRedOffset(wsPlan.globalRedOffset);
    tiling.set_ckptBytes(wsPlan.ckptBytes);
    tiling.set_winSBytes(wsPlan.winSBytes);
    tiling.set_winRBytes(wsPlan.winRBytes);
    tiling.set_winABytes(wsPlan.winABytes);
    tiling.set_winMetaBytes(wsPlan.winMetaBytes);

    tiling.set_qOffset(static_cast<uint64_t>(stData[0]));
    tiling.set_qBatchStride(static_cast<uint64_t>(stData[1]));
    tiling.set_qTokenStride(static_cast<uint64_t>(stData[2]));
    tiling.set_qHeadStride(static_cast<uint64_t>(stData[3]));
    tiling.set_qDimStride(static_cast<uint64_t>(stData[4]));

    tiling.set_kOffset(static_cast<uint64_t>(stData[5]));
    tiling.set_kBatchStride(static_cast<uint64_t>(stData[6]));
    tiling.set_kTokenStride(static_cast<uint64_t>(stData[7]));
    tiling.set_kHeadStride(static_cast<uint64_t>(stData[8]));
    tiling.set_kDimStride(static_cast<uint64_t>(stData[9]));

    tiling.set_vOffset(static_cast<uint64_t>(stData[10]));
    tiling.set_vBatchStride(static_cast<uint64_t>(stData[11]));
    tiling.set_vTokenStride(static_cast<uint64_t>(stData[12]));
    tiling.set_vHeadStride(static_cast<uint64_t>(stData[13]));
    tiling.set_vDimStride(static_cast<uint64_t>(stData[14]));

    const uint32_t gateKey =
        (gDesc->GetDataType() == ge::DT_FLOAT) ? FLASH_GDN_GRAD_FP32 : FLASH_GDN_GRAD_BF16;
    const uint32_t betaKey =
        (betaDesc->GetDataType() == ge::DT_FLOAT) ? FLASH_GDN_GRAD_FP32 : FLASH_GDN_GRAD_BF16;
    const uint32_t btKey =
        ((effFlags & flash_gdn_grad::kFlagUseBt64) != 0ULL) ? FLASH_GDN_GRAD_BT64 : FLASH_GDN_GRAD_BT32;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(gateKey, betaKey, btKey);

    context->SetBlockDim(static_cast<uint32_t>(wsPlan.blockDim));
    context->SetTilingKey(tilingKey);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(wsPlan.totalWorkspaceBytes);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4FlashGdnGrad(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FlashGdnGrad)
    .Tiling(Tiling4FlashGdnGrad)
    .TilingParse<FlashGdnGradCompileInfo>(TilingPrepare4FlashGdnGrad);

} // namespace optiling
