// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "opdev/op_executor.h"
namespace l0op {
aclnnStatus FlashKdaFwdC32(const aclTensor* q,const aclTensor* k,const aclTensor* v,
    const aclTensor* g,const aclTensor* beta,const aclTensor* aLog,const aclTensor* dt,const aclTensor* initial,
    const aclIntArray* cu,const aclIntArray* indices,const aclTensor* output,const aclTensor* final,bool stateVFirst,bool outputFinalState,float lower,aclOpExecutor* executor);
}
