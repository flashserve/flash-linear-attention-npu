/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "chunk_gdn2_fwd.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_def.h"
namespace l0op {
OP_TYPE_REGISTER(ChunkGdn2Fwd);
ChunkGdn2FwdOutputs ChunkGdn2Fwd(
    const aclTensor * q,
    const aclTensor * k,
    const aclTensor * v,
    const aclTensor * g,
    const aclTensor * bGate,
    const aclTensor * wGate,
    const aclTensor * aLogOptional,
    const aclTensor * dtBiasOptional,
    const aclIntArray * cuSeqlensOptional,
    const aclIntArray * chunkIndicesOptional,
    const aclTensor * initialState,
    const char * layout,
    double scale,
    int64_t chunkSize,
    double epsilon,
    bool useQkL2normInKernel,
    bool useGateInKernel,
    bool safeGate,
    double lowerBound,
    bool useExp2,
    const aclTensor * gkOut,
    const aclTensor * aqkOut,
    const aclTensor * akkOut,
    const aclTensor * wOut,
    const aclTensor * uOut,
    const aclTensor * qgOut,
    const aclTensor * kgOut,
    const aclTensor * qgScaledOut,
    const aclTensor * qHatOut,
    const aclTensor * kHatOut,
    const aclTensor * qRstdOut,
    const aclTensor * kRstdOut,
    const aclTensor * attnOut, const aclTensor * finalState,
    const aclTensor * vNew, const aclTensor * h, int64_t stopStage, aclOpExecutor *executor, bool useBoundedGate, bool stateVFirst) {
 // CANN 9.0's digit/acronym conversion tries gdn_2_fwd and gdn2fwd.
 // Register the actual opFile emitted by this operator's build metadata.
 static const bool registered = [] {
  op::BinConfigJsonDict::UpdateConfigJsonPath(ChunkGdn2FwdOpTypeId(),
      "chunk_gdn2_fwd.json");
  return true;
 }();
 (void)registered;
 L0_DFX(ChunkGdn2Fwd,q,k,v,g,bGate,wGate,layout,stopStage);
 const auto *cu=cuSeqlensOptional?executor->ConvertToTensor(cuSeqlensOptional,op::DataType::DT_INT64):nullptr;
 const auto *ci=chunkIndicesOptional?executor->ConvertToTensor(chunkIndicesOptional,op::DataType::DT_INT64):nullptr;
 if((cuSeqlensOptional&&!cu)||(chunkIndicesOptional&&!ci)) return {};
 for(auto *t:{cu,ci}) if(t) {
  auto *m=const_cast<aclTensor *>(t);
  m->SetStorageFormat(op::Format::FORMAT_ND);m->SetViewFormat(op::Format::FORMAT_ND);m->SetOriginalFormat(op::Format::FORMAT_ND);
 }
 const float scaleAttr=scale,epsilonAttr=epsilon,lowerBoundAttr=lowerBound;
 // Preserve the L0 attr list. Mode 2 is KV (also the generic contract),
 // mode 4 selects physical VK in the in-kernel state/output stages.
 const int64_t outputMode=stateVFirst?4:2;
 auto ret=ADD_TO_LAUNCHER_LIST_AICORE(ChunkGdn2Fwd,
  OP_INPUT(q,k,v,g,bGate,wGate,aLogOptional,dtBiasOptional,cu,ci,initialState),
  OP_OUTPUT(gkOut, aqkOut, akkOut, wOut, uOut, qgOut, kgOut, qgScaledOut, qHatOut, kHatOut, qRstdOut, kRstdOut, attnOut, finalState, vNew, h),
  OP_ATTR(layout,scaleAttr,chunkSize,epsilonAttr,useQkL2normInKernel,useGateInKernel,safeGate,lowerBoundAttr,useExp2,outputMode,stopStage,useBoundedGate));
 if(ret!=ACLNN_SUCCESS) return {};
 return {gkOut, aqkOut, akkOut, wOut, uOut, qgOut, kgOut, qgScaledOut, qHatOut, kHatOut, qRstdOut, kRstdOut};
}
}
