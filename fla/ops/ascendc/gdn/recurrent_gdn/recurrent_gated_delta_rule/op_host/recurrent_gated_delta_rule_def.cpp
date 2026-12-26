/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file recurrent_gated_delta_rule_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"
#include <initializer_list>
#include <vector>

namespace ops {
class RecurrentGatedDeltaRule : public OpDef {
public:
    explicit RecurrentGatedDeltaRule(const char *name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> bf16 = {
            ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
            ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16};
        const std::initializer_list<ge::DataType> fp32 = {
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
        const std::initializer_list<ge::DataType> int32 = {
            ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
            ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};
        const std::initializer_list<ge::DataType> stateTypes = {
            ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
        const std::initializer_list<ge::DataType> betaTypes = {
            ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT,
            ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT};
        const std::initializer_list<ge::DataType> gateTypes = {
            ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT,
            ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT};
        const std::initializer_list<ge::Format> nd = {
            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
        this->Input("query")
            .ParamType(REQUIRED)
            .DataType(bf16)
            .Format(nd)
            .UnknownShapeFormat(nd)
            .IgnoreContiguous();
        this->Input("key")
            .ParamType(REQUIRED)
            .DataType(bf16)
            .Format(nd)
            .UnknownShapeFormat(nd)
            .IgnoreContiguous();
        this->Input("value")
            .ParamType(REQUIRED)
            .DataType(bf16)
            .Format(nd)
            .UnknownShapeFormat(nd)
            .IgnoreContiguous();
        this->Input("beta")
            .ParamType(REQUIRED)
            .DataType(betaTypes)
            .Format(nd)
            .UnknownShapeFormat(nd);
        this->Input("state")
            .ParamType(REQUIRED)
            .DataType(stateTypes)
            .Format(nd)
            .UnknownShapeFormat(nd)
            .IgnoreContiguous();
        this->Input("actual_seq_lengths")
            .ParamType(REQUIRED)
            .DataType(int32)
            .Format(nd)
            .UnknownShapeFormat(nd);
        this->Input("ssm_state_indices")
            .ParamType(REQUIRED)
            .DataType(int32)
            .Format(nd)
            .UnknownShapeFormat(nd);
        this->Input("g")
            .ParamType(OPTIONAL)
            .DataType(gateTypes)
            .Format(nd)
            .UnknownShapeFormat(nd);
        this->Input("gk")
            .ParamType(OPTIONAL)
            .DataType(fp32)
            .Format(nd)
            .UnknownShapeFormat(nd)
            .IgnoreContiguous();
        this->Input("num_accepted_tokens")
            .ParamType(OPTIONAL)
            .DataType(int32)
            .Format(nd)
            .UnknownShapeFormat(nd);
        this->Input("A_log")
            .ParamType(OPTIONAL).DataType(fp32)
            .Format(nd)
            .UnknownShapeFormat(nd);
        this->Input("dt_bias")
            .ParamType(OPTIONAL).DataType(fp32)
            .Format(nd)
            .UnknownShapeFormat(nd);
        this->Input("gv")
            .ParamType(OPTIONAL)
            .DataType(fp32)
            .Format(nd)
            .UnknownShapeFormat(nd)
            .IgnoreContiguous();
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType(bf16)
            .Format(nd)
            .UnknownShapeFormat(nd);
        this->Output("state")
            .ParamType(REQUIRED)
            .DataType(stateTypes)
            .Format(nd)
            .UnknownShapeFormat(nd)
            .IgnoreContiguous();
        this->Attr("scale_value").AttrType(OPTIONAL).Float(1.0);
        this->Attr("use_qk_l2norm_in_kernel").AttrType(OPTIONAL).Bool(false);
        this->Attr("use_gate_in_kernel").AttrType(OPTIONAL).Bool(false);
        this->Attr("use_beta_sigmoid_in_kernel").AttrType(OPTIONAL).Bool(false);
        this->Attr("allow_neg_eigval").AttrType(OPTIONAL).Bool(false);
        this->Attr("state_v_first").AttrType(OPTIONAL).Bool(true);

        OpAICoreConfig aicConfig;
        aicConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("softsync.flag", "true");
        this->AICore().AddConfig("ascend950", aicConfig);
        this->AICore().AddConfig("ascend960dt", aicConfig);

        // A2/A3 (Arch22) generalize Q/K/V/out, state, beta, g, gk, gv to BF16/FP16/FP32
        // while keeping A5/A6 registrations unchanged.
        std::vector<ge::DataType> qkvVec;
        std::vector<ge::DataType> stateVec;
        std::vector<ge::DataType> betaVec;
        std::vector<ge::DataType> gVec;
        std::vector<ge::DataType> gkvVec;
        std::vector<ge::DataType> int32Vec;
        std::vector<ge::DataType> fp32Vec;
        std::vector<ge::Format> ndVec;
        const std::initializer_list<ge::DataType> floatTypes = {
            ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT};
        for (auto qkvDt : floatTypes) {
            for (auto stateDt : floatTypes) {
                for (auto betaDt : floatTypes) {
                    for (auto gDt : floatTypes) {
                        for (auto gkvDt : floatTypes) {
                            qkvVec.push_back(qkvDt);
                            stateVec.push_back(stateDt);
                            betaVec.push_back(betaDt);
                            gVec.push_back(gDt);
                            gkvVec.push_back(gkvDt);
                            int32Vec.push_back(ge::DT_INT32);
                            fp32Vec.push_back(ge::DT_FLOAT);
                            ndVec.push_back(ge::FORMAT_ND);
                        }
                    }
                }
            }
        }
        OpAICoreConfig aicConfigA2A3 = aicConfig;
        aicConfigA2A3.Input("query").ParamType(REQUIRED).DataType(qkvVec).Format(ndVec).UnknownShapeFormat(ndVec).IgnoreContiguous();
        aicConfigA2A3.Input("key").ParamType(REQUIRED).DataType(qkvVec).Format(ndVec).UnknownShapeFormat(ndVec).IgnoreContiguous();
        aicConfigA2A3.Input("value").ParamType(REQUIRED).DataType(qkvVec).Format(ndVec).UnknownShapeFormat(ndVec).IgnoreContiguous();
        aicConfigA2A3.Input("beta").ParamType(REQUIRED).DataType(betaVec).Format(ndVec).UnknownShapeFormat(ndVec);
        aicConfigA2A3.Input("state").ParamType(REQUIRED).DataType(stateVec).Format(ndVec).UnknownShapeFormat(ndVec).IgnoreContiguous();
        aicConfigA2A3.Input("actual_seq_lengths").ParamType(REQUIRED).DataType(int32Vec).Format(ndVec).UnknownShapeFormat(ndVec);
        aicConfigA2A3.Input("ssm_state_indices").ParamType(REQUIRED).DataType(int32Vec).Format(ndVec).UnknownShapeFormat(ndVec);
        aicConfigA2A3.Input("g").ParamType(OPTIONAL).DataType(gVec).Format(ndVec).UnknownShapeFormat(ndVec);
        aicConfigA2A3.Input("gk").ParamType(OPTIONAL).DataType(gkvVec).Format(ndVec).UnknownShapeFormat(ndVec).IgnoreContiguous();
        aicConfigA2A3.Input("num_accepted_tokens").ParamType(OPTIONAL).DataType(int32Vec).Format(ndVec).UnknownShapeFormat(ndVec);
        aicConfigA2A3.Input("A_log").ParamType(OPTIONAL).DataType(fp32Vec).Format(ndVec).UnknownShapeFormat(ndVec);
        aicConfigA2A3.Input("dt_bias").ParamType(OPTIONAL).DataType(fp32Vec).Format(ndVec).UnknownShapeFormat(ndVec);
        aicConfigA2A3.Input("gv").ParamType(OPTIONAL).DataType(gkvVec).Format(ndVec).UnknownShapeFormat(ndVec).IgnoreContiguous();
        aicConfigA2A3.Output("out").ParamType(REQUIRED).DataType(qkvVec).Format(ndVec).UnknownShapeFormat(ndVec);
        aicConfigA2A3.Output("state").ParamType(REQUIRED).DataType(stateVec).Format(ndVec).UnknownShapeFormat(ndVec).IgnoreContiguous();
        this->AICore().AddConfig("ascend910b", aicConfigA2A3);
        this->AICore().AddConfig("ascend910_93", aicConfigA2A3);
    }
};

OP_ADD(RecurrentGatedDeltaRule);

} // namespace ops
