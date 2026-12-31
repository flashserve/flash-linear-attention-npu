// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "flash_kda_fwd_c32_contract.h"
#include "op_common/log/log.h"
#include <cstring>

namespace FlashKdaC32Host {
inline constexpr const char* Names[]={"q","k","v","g","beta","a_log","dt_bias","attn_out","initial_state","final_state"};
template<class Context> bool Attributes(Context* context) {
    const auto* attrs=context->GetAttrs();
    if(attrs==nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(),"attributes");return false;
    }
    const auto* policy=attrs->template GetAttrPointer<int64_t>(11);
    if(policy==nullptr || *policy!=FlashKdaC32Contract::PolicyIdentity) {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(),"execution_policy","missing/unsupported","reserved compiled policy identity276");return false;
    }
    const char* layout=attrs->GetStr(0);
    const float* scale=attrs->template GetAttrPointer<float>(1);
    const bool* safe=attrs->template GetAttrPointer<bool>(2);
    const float* lower=attrs->template GetAttrPointer<float>(3);
    const bool* gate=attrs->template GetAttrPointer<bool>(4);
    const bool* state=attrs->template GetAttrPointer<bool>(5);
    const float* epsilon=attrs->template GetAttrPointer<float>(6);
    const bool* norm=attrs->template GetAttrPointer<bool>(7);
    const bool* beta=attrs->template GetAttrPointer<bool>(8);
    const bool* negative=attrs->template GetAttrPointer<bool>(9);
    const bool* exp2=attrs->template GetAttrPointer<bool>(10);
    if(layout==nullptr || std::strcmp(layout,"BSND")!=0 || scale==nullptr || safe==nullptr ||
        lower==nullptr || gate==nullptr || state==nullptr || epsilon==nullptr || norm==nullptr ||
        beta==nullptr || negative==nullptr || exp2==nullptr ||
        !FlashKdaC32Contract::PackedScalars(*scale,*lower,*epsilon) ||
        !FlashKdaC32Contract::Flags(*safe,*gate,*state,*norm,*beta,*negative,*exp2)) {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(),"attributes","unsupported/missing",
            "BSND; scale=128**-0.5,lower in [-5,0),epsilon=1e-6; safe/gate/norm/beta/exp2=true,state_v_first=KV/VK,negative=false");
        return false;
    }
    return true;
}
} // namespace FlashKdaC32Host
