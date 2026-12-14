// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstring>
#include "opdev/platform.h"
#include "opdev/op_executor.h"
namespace l0op {
// Shared metadata eligibility. No NPU-value read or public dtype admission.
inline bool KdaPrivateBf128Inputs(const aclTensor *q,const aclTensor *v,
    const char *layout,int64_t chunkSize,bool norm,bool gate) {
    (void)norm;(void)gate; // Internal FP32 computation accepts either normalization or gate mode.
    if(q==nullptr || v==nullptr || layout==nullptr || chunkSize!=64 ||
       op::GetCurrentPlatformInfo().GetCurNpuArch()!=NpuArch::DAV_2201 ||
       q->GetDataType()!=op::DataType::DT_BF16 || v->GetDataType()!=op::DataType::DT_BF16)
        return false;
    const auto &qs=q->GetViewShape();const auto &vs=v->GetViewShape();
    const auto rank=qs.GetDimNum();
    if((rank!=3 && rank!=4) || vs.GetDimNum()!=rank ||
       qs.GetDim(rank-1)!=128 || vs.GetDim(rank-1)!=128)return false;
    size_t head;
    if(rank==3 && std::strcmp(layout,"TND")==0)head=1;
    else if(rank==3 && std::strcmp(layout,"NTD")==0)head=0;
    else if(rank==4 && std::strcmp(layout,"BSND")==0)head=2;
    else if(rank==4 && std::strcmp(layout,"BNSD")==0)head=1;
    else return false;
    const auto hk=qs.GetDim(head),hv=vs.GetDim(head);
    return hk>0 && hv>=hk && hv%hk==0;
}
}
