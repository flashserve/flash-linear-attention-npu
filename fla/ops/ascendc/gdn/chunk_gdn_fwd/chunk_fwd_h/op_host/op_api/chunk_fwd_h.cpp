/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "op_common/log/log.h"

#include <cstring>
#include "../../op_kernel/chunk_fwd_h_cp_plan.h"
#include "../chunk_fwd_h_cp_planner.h"
#include "opdev/platform.h"
#include "platform/soc_spec.h"

#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "chunk_fwd_h.h"

#include <initializer_list>
#include <vector>

#include "aclnn/acl_meta.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ChunkFwdH);

namespace {

op::Shape MakeShape(std::initializer_list<int64_t> dims)
{
    op::Shape shape;
    for (int64_t dim : dims) {
        shape.AppendDim(dim);
    }
    return shape;
}

} // namespace

const std::array<const aclTensor *, 3> ChunkFwdH(
    const aclTensor *k,
    const aclTensor *w,
    const aclTensor *u,
    const aclTensor *g,
    const aclTensor *gkOptional,
    const aclTensor *initialStateOptional,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    bool outputFinalState,
    int64_t chunkSize,
    bool saveNewValue,
    bool useExp2,
    bool stateVFirst,
    const aclTensor *hOut,
    const aclTensor *vNewOut,
    const aclTensor *finalStateOut,
    aclOpExecutor *executor,
    const char *layout)
{
    if (layout == nullptr ||
        (std::strcmp(layout, "BNSD") != 0 && std::strcmp(layout, "BSND") != 0 &&
         std::strcmp(layout, "NTD") != 0 && std::strcmp(layout, "TND") != 0)) {
        OP_LOGE_WITH_INVALID_ATTR("ChunkFwdH", "layout", layout == nullptr ? "nullptr" : layout,
                                  "BNSD, BSND, NTD or TND");
        return {nullptr, nullptr, nullptr};
    }
    L0_DFX(ChunkFwdH, k, w, u, g, gkOptional, initialStateOptional, cuSeqlensOptional,
           chunkIndicesOptional, outputFinalState, chunkSize, saveNewValue, useExp2, stateVFirst,
           hOut, vNewOut, finalStateOut, layout);

    const aclTensor *actualCuSeqlens = nullptr;
    if (cuSeqlensOptional) {
        actualCuSeqlens = executor->ConvertToTensor(cuSeqlensOptional, DataType::DT_INT64);
        if (actualCuSeqlens == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                "ChunkFwdH", "Convert cuSeqlens to tensor",
                "internal stage execution failed");
                return {nullptr, nullptr, nullptr};
        }
        const_cast<aclTensor *>(actualCuSeqlens)->SetStorageFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualCuSeqlens)->SetViewFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualCuSeqlens)->SetOriginalFormat(Format::FORMAT_ND);
    } else {
        actualCuSeqlens = nullptr;
    }

    const aclTensor *actualChunkIndices = nullptr;
    if (chunkIndicesOptional) {
        actualChunkIndices = executor->ConvertToTensor(chunkIndicesOptional, DataType::DT_INT64);
        if (actualChunkIndices == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                "ChunkFwdH", "Convert chunkIndices to tensor",
                "internal stage execution failed");
                return {nullptr, nullptr, nullptr};
        }
        const_cast<aclTensor *>(actualChunkIndices)->SetStorageFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualChunkIndices)->SetViewFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualChunkIndices)->SetOriginalFormat(Format::FORMAT_ND);
    } else {
        actualChunkIndices = nullptr;
    }

    const auto &kShape = k->GetViewShape();
    const auto &uShape = u->GetViewShape();
    const size_t headDim = (std::strcmp(layout, "BSND") == 0 || std::strcmp(layout, "TND") == 0) ? 2 : 1;
    const size_t sequenceDim = (std::strcmp(layout, "BSND") == 0 || std::strcmp(layout, "TND") == 0) ? 1 : 2;
    const int64_t logicalBatch = kShape.GetDim(0);
    const int64_t logicalKHeads = kShape.GetDim(headDim);
    const int64_t logicalSeqlen = kShape.GetDim(sequenceDim);
    const int64_t logicalKDim = kShape.GetDim(3);
    // u is an internal head-major [B,HV,T,V] tensor even when the public
    // q/k/v tensors are sequence-major; only k follows layout here.
    const int64_t logicalVHeads = uShape.GetDim(1);
    const int64_t logicalVDim = uShape.GetDim(3);
    const aclTensor *finalStateOutKernel = finalStateOut;
    if (finalStateOutKernel == nullptr) {
        const DataType stateType = initialStateOptional == nullptr
                                       ? DataType::DT_FLOAT
                                       : initialStateOptional->GetDataType();
        finalStateOutKernel = executor->AllocTensor(MakeShape({0}), stateType, Format::FORMAT_ND);
        if (finalStateOutKernel == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                "ChunkFwdH", "finalStateOut",
                "tensor allocation failed");
            return {nullptr, nullptr, nullptr};
        }
    }
    // P1 varlen balanced partition: cu_seqlens is host-readable here, so the
    // per-sequence chunk counts travel to the tiling function as a ListInt
    // attr (attr #11). Dense calls pass an empty list and the tiling keeps the
    // uniform head partition. The attr array is executor-owned (AllocIntArray)
    // and freed with the executor.
    std::vector<int64_t> seqChunkCounts;
    if (cuSeqlensOptional != nullptr) {
        seqChunkCounts.reserve(cuSeqlensOptional->Size());
        for (size_t seq = 0; seq + 1 < cuSeqlensOptional->Size(); ++seq) {
            const int64_t length = (*cuSeqlensOptional)[seq + 1] - (*cuSeqlensOptional)[seq];
            seqChunkCounts.push_back((length + chunkSize - 1) / chunkSize);
        }
    }
    int64_t emptySeqChunkCounts = 0;
    const aclIntArray *seqChunkCountsAttr = seqChunkCounts.empty()
        ? executor->AllocIntArray(&emptySeqChunkCounts, 0)
        : executor->AllocIntArray(seqChunkCounts.data(), seqChunkCounts.size());

    try {
    auto launch = [&](const aclTensor *scratch, const aclTensor *scratchOut, const aclIntArray *plan) {
        const auto status = ADD_TO_LAUNCHER_LIST_AICORE(ChunkFwdH,
            OP_INPUT(k, w, u, g, gkOptional, initialStateOptional, actualCuSeqlens, actualChunkIndices, scratch),
            OP_OUTPUT(hOut, vNewOut, finalStateOutKernel, scratchOut),
            OP_ATTR(outputFinalState, chunkSize, saveNewValue, useExp2, stateVFirst,
                    logicalBatch, logicalSeqlen, logicalKHeads, logicalVHeads, logicalKDim,
                    logicalVDim, seqChunkCountsAttr, layout, plan));
        if (status != ACLNN_SUCCESS) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("ChunkFwdH", "ADD_TO_LAUNCHER_LIST_AICORE",
                std::string("launch preparation returned status=") + std::to_string(status) +
                "; expected ACLNN_SUCCESS; stage=" + std::to_string(plan && plan->Size() ? (*plan)[0] : 0) +
                "; sequence=" + std::to_string(plan && plan->Size() ? (*plan)[1] : 0) +
                "; headBegin=" + std::to_string(plan && plan->Size() ? (*plan)[5] : 0));
        }
        return status;
    };
    int64_t empty = 0;
    auto *emptyPlan = executor->AllocIntArray(&empty, 0);
    // Optional output slots must still be present in the launcher ABI. Passing
    // nullptr drops the slot and shifts workspace/tiling kernel arguments.
    const aclTensor *emptyScratchOut=executor->AllocTensor(MakeShape({0}),DataType::DT_UINT8,Format::FORMAT_ND);
    if (!emptyScratchOut || !emptyPlan || !seqChunkCountsAttr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("ChunkFwdH", "CP metadata allocation", "received nullptr; expected executor-owned plan/counts/output placeholder");
        return {nullptr,nullptr,nullptr};
    }
    const bool cpStateFp32=(initialStateOptional ? initialStateOptional->GetDataType() :
        finalStateOut ? finalStateOut->GetDataType() : DataType::DT_FLOAT)==DataType::DT_FLOAT;
    // The tiling function independently checks this against its own platform.
    const auto *platform = &op::GetCurrentPlatformInfo();
    const uint64_t sequences = cuSeqlensOptional ? cuSeqlensOptional->Size()-1 : logicalBatch;
    const bool hasEmpty=std::any_of(seqChunkCounts.begin(),seqChunkCounts.end(),[](int64_t c) { return c==0; });
    const bool domain = !hasEmpty && logicalKHeads>0 && platform->Valid() && platform->GetCurNpuArch() == NpuArch::DAV_3510 &&
        std::strcmp(layout,"BNSD")==0 && (gkOptional || logicalVHeads/logicalKHeads<=16);
    if (domain && chunk_fwd_h_t01::UseCp(sequences,logicalVHeads,platform->GetCubeCoreNum())) {
        using namespace chunk_fwd_h_t01;
        const uint32_t aic = platform->GetCubeCoreNum();
        // Find the maximum live wave footprint; no per-sequence device table.
        uint64_t bytes=0;
        for (uint64_t n=0;n<sequences;++n) {
            const uint64_t bos=cuSeqlensOptional ? (*cuSeqlensOptional)[n] : 0;
            const uint64_t eos=cuSeqlensOptional ? (*cuSeqlensOptional)[n+1] : logicalSeqlen;
            for (uint64_t h=0;h<static_cast<uint64_t>(logicalVHeads);h+=8) {
                auto wave=PlanWave(bos,eos,0,h,logicalVHeads,aic,0,cpStateFp32);
                bytes=std::max(bytes,wave.workspace.total);
            }
        }
        if (Mul(aic,4*64*128*2+4*128*128*4)>16*1024*1024) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("ChunkFwdH", "CP guard",
                std::string("required bytes=")+std::to_string(Mul(aic,4*64*128*2+4*128*128*4))+"; maximum=16777216");
            return {nullptr,nullptr,nullptr};
        }
        const aclTensor *scratch=executor->AllocTensor(MakeShape({static_cast<int64_t>(bytes)}),
                                                       DataType::DT_UINT8,Format::FORMAT_ND);
        if (!scratch) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("ChunkFwdH", "CP scratch allocation",
                std::string("received nullptr; requested bytes=")+std::to_string(bytes)+"; maximum=200000000");
            return {nullptr,nullptr,nullptr};
        }
        uint64_t chunkOffset=0;
        for (uint64_t n=0;n<sequences;++n) {
            const uint64_t bos=cuSeqlensOptional ? (*cuSeqlensOptional)[n] : 0;
            const uint64_t eos=cuSeqlensOptional ? (*cuSeqlensOptional)[n+1] : logicalSeqlen;
            for (uint64_t h=0;h<static_cast<uint64_t>(logicalVHeads);h+=8) {
                const auto wave=PlanWave(bos,eos,chunkOffset,h,logicalVHeads,aic,0,cpStateFp32);
                GDN::FwdHCpPlan plan{};
                plan.sequence=n; plan.bos=bos; plan.eos=eos; plan.chunkOffset=chunkOffset;
                plan.headBegin=h; plan.heads=wave.heads; plan.segments=wave.segments; plan.aic=aic;
                plan.gateFp32=(g ? g : gkOptional)->GetDataType()==DataType::DT_FLOAT;
                plan.stateFp32=(initialStateOptional ? initialStateOptional->GetDataType() :
                    finalStateOut ? finalStateOut->GetDataType() : DataType::DT_FLOAT)==DataType::DT_FLOAT;
                plan.useGk=gkOptional!=nullptr; plan.useExp2=useExp2; plan.stateVFirst=stateVFirst;
                plan.hasInitial=initialStateOptional!=nullptr; plan.storeFinal=outputFinalState;
                plan.initOffset=wave.workspace.initial; plan.rightOffset=wave.workspace.right;
                plan.guardOffset=wave.workspace.guard;
                plan.physicalBatch=cuSeqlensOptional ? 0 : n;
                plan.chunks=wave.chunks; plan.bytes=bytes; plan.sequences=sequences;
                for (uint32_t segment=0;segment<=wave.segments;++segment)
                    plan.boundary[segment]=wave.boundary[segment];
                for (int64_t stage=(wave.segments>1 ? 1 : 3);stage<=3;++stage) {
                    plan.stage=stage;
                    const aclIntArray *attr=executor->AllocIntArray(reinterpret_cast<const int64_t *>(&plan),GDN::FWD_H_CP_PLAN_WORDS);
                    const aclTensor *scratchIn = wave.segments>1 && stage>1 ? scratch : nullptr;
                    if (!attr) {
                        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("ChunkFwdH", "CP plan allocation",
                            std::string("received nullptr; stage=")+std::to_string(stage)+"; sequence="+std::to_string(n)+"; headBegin="+std::to_string(h));
                        return {nullptr,nullptr,nullptr};
                    }
                    if (launch(scratchIn,scratch,attr)!=ACLNN_SUCCESS) return {nullptr,nullptr,nullptr};
                }
            }
            chunkOffset=Add(chunkOffset,CeilDiv(eos-bos,64));
        }
    } else if (launch(nullptr,emptyScratchOut,emptyPlan)!=ACLNN_SUCCESS) {
        return {nullptr,nullptr,nullptr};
    }
    } catch (const std::exception &error) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("ChunkFwdH", "CP planner", std::string("planning failed: ")+error.what());
        return {nullptr,nullptr,nullptr};
    }
    return {hOut, vNewOut, finalStateOut};
}

} // namespace l0op
