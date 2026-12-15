/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file recurrent_kda_def.cpp
 * \brief Recurrent KDA operator definition.
 */
#include "register/op_def_registry.h"
#include <vector>

namespace ops {
class RecurrentKda : public OpDef {
public:
    explicit RecurrentKda(const char *name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> qkvTypes = {ge::DT_BF16};
        const std::initializer_list<ge::DataType> floatTypes = {ge::DT_FLOAT};
        const std::initializer_list<ge::DataType> stateTypes = {ge::DT_BF16, ge::DT_FLOAT};
        const std::initializer_list<ge::Format> formats = {ge::FORMAT_ND};

        this->Input("query").ParamType(REQUIRED).DataTypeList(qkvTypes).FormatList(formats)
            .IgnoreContiguous();
        this->Input("key").ParamType(REQUIRED).DataTypeList(qkvTypes).FormatList(formats)
            .IgnoreContiguous();
        this->Input("value").ParamType(REQUIRED).DataTypeList(qkvTypes).FormatList(formats)
            .IgnoreContiguous();
        this->Input("gate").ParamType(REQUIRED)
            .DataTypeList({ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16}).FormatList({ge::FORMAT_ND});
        this->Input("beta").ParamType(REQUIRED)
            .DataTypeList({ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16}).FormatList({ge::FORMAT_ND});
        this->Input("initial_state")
            .ParamType(REQUIRED)
            .DataTypeList(stateTypes)
            .FormatList(formats)
            .IgnoreContiguous();
        this->Input("cu_seqlens")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_INT32, ge::DT_INT64})
            .FormatList({ge::FORMAT_ND});
        this->Input("ssm_state_indices")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_INT32, ge::DT_INT64})
            .FormatList({ge::FORMAT_ND});
        this->Input("A_log").ParamType(OPTIONAL).DataTypeList(floatTypes).FormatList(formats);
        this->Input("dt_bias").ParamType(OPTIONAL).DataTypeList(floatTypes).FormatList(formats);
        this->Input("num_accepted_tokens")
            .ParamType(OPTIONAL)
            .DataTypeList({ge::DT_INT32, ge::DT_INT64})
            .FormatList({ge::FORMAT_ND});
        this->Output("attn_out").ParamType(REQUIRED).DataTypeList(qkvTypes).FormatList(formats);
        this->Output("initial_state")
            .ParamType(REQUIRED)
            .DataTypeList(stateTypes)
            .FormatList(formats)
            .IgnoreContiguous();
        this->Output("final_state")
            .ParamType(REQUIRED)
            .DataTypeList(stateTypes)
            .FormatList(formats)
            .IgnoreContiguous();

        this->Attr("layout").AttrType(OPTIONAL).String("BSND");
        this->Attr("scale").AttrType(OPTIONAL).Float(1.0);
        this->Attr("output_final_state").AttrType(OPTIONAL).Bool(false);
        this->Attr("inplace_final_state").AttrType(OPTIONAL).Bool(true);
        this->Attr("use_qk_l2norm_in_kernel").AttrType(OPTIONAL).Bool(false);
        this->Attr("use_gate_in_kernel").AttrType(OPTIONAL).Bool(false);
        this->Attr("use_beta_sigmoid_in_kernel").AttrType(OPTIONAL).Bool(false);
        this->Attr("allow_neg_eigval").AttrType(OPTIONAL).Bool(false);
        this->Attr("safe_gate").AttrType(OPTIONAL).Bool(false);
        this->Attr("lower_bound").AttrType(OPTIONAL).Float(-5.0);
        this->Attr("state_v_first").AttrType(OPTIONAL).Bool(false);

        OpAICoreConfig aicConfig;
        aicConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("softsync.flag", "true");
        this->AICore().AddConfig("ascend950", aicConfig);
        this->AICore().AddConfig("ascend960dt", aicConfig);

        // A2/A3 (Arch22) generalize Q/K/V/attn_out to BF16/FP16/FP32 with matched
        // Q/K/V/attn_out and matched state dtypes, producing 54 unique kernel bins
        // (fewer than baseline's 72) while leaving A5/A6 registrations unchanged.
        std::vector<ge::DataType> qkvVec;
        std::vector<ge::DataType> gateVec;
        std::vector<ge::DataType> betaVec;
        std::vector<ge::DataType> stateVec;
        std::vector<ge::DataType> cuVec;
        std::vector<ge::DataType> idxVec;
        std::vector<ge::DataType> accVec;
        std::vector<ge::DataType> fp32Vec;
        std::vector<ge::Format> ndVec;
        const std::initializer_list<ge::DataType> a2a3QkvTypes = {
            ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT};
        const std::initializer_list<ge::DataType> gateBetaTypes = {
            ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16};
        const std::initializer_list<ge::DataType> intTypes = {
            ge::DT_INT32, ge::DT_INT64};
        for (auto qkvDt : a2a3QkvTypes) {
            for (auto gateDt : gateBetaTypes) {
                for (auto betaDt : gateBetaTypes) {
                    for (auto stateDt : stateTypes) {
                        for (auto cuDt : intTypes) {
                            for (auto idxDt : intTypes) {
                                for (auto accDt : intTypes) {
                                    qkvVec.push_back(qkvDt);
                                    gateVec.push_back(gateDt);
                                    betaVec.push_back(betaDt);
                                    stateVec.push_back(stateDt);
                                    cuVec.push_back(cuDt);
                                    idxVec.push_back(idxDt);
                                    accVec.push_back(accDt);
                                    fp32Vec.push_back(ge::DT_FLOAT);
                                    ndVec.push_back(ge::FORMAT_ND);
                                }
                            }
                        }
                    }
                }
            }
        }
        OpAICoreConfig aicConfigA2A3 = aicConfig;
        aicConfigA2A3.Input("query").ParamType(REQUIRED).DataType(qkvVec).Format(ndVec).IgnoreContiguous();
        aicConfigA2A3.Input("key").ParamType(REQUIRED).DataType(qkvVec).Format(ndVec).IgnoreContiguous();
        aicConfigA2A3.Input("value").ParamType(REQUIRED).DataType(qkvVec).Format(ndVec).IgnoreContiguous();
        aicConfigA2A3.Input("gate").ParamType(REQUIRED).DataType(gateVec).Format(ndVec);
        aicConfigA2A3.Input("beta").ParamType(REQUIRED).DataType(betaVec).Format(ndVec);
        aicConfigA2A3.Input("initial_state").ParamType(REQUIRED).DataType(stateVec).Format(ndVec).IgnoreContiguous();
        aicConfigA2A3.Input("cu_seqlens").ParamType(OPTIONAL).DataType(cuVec).Format(ndVec);
        aicConfigA2A3.Input("ssm_state_indices").ParamType(OPTIONAL).DataType(idxVec).Format(ndVec);
        aicConfigA2A3.Input("A_log").ParamType(OPTIONAL).DataType(fp32Vec).Format(ndVec);
        aicConfigA2A3.Input("dt_bias").ParamType(OPTIONAL).DataType(fp32Vec).Format(ndVec);
        aicConfigA2A3.Input("num_accepted_tokens").ParamType(OPTIONAL).DataType(accVec).Format(ndVec);
        aicConfigA2A3.Output("attn_out").ParamType(REQUIRED).DataType(qkvVec).Format(ndVec);
        aicConfigA2A3.Output("initial_state").ParamType(REQUIRED).DataType(stateVec).Format(ndVec).IgnoreContiguous();
        aicConfigA2A3.Output("final_state").ParamType(REQUIRED).DataType(stateVec).Format(ndVec).IgnoreContiguous();
        this->AICore().AddConfig("ascend910b", aicConfigA2A3);
        this->AICore().AddConfig("ascend910_93", aicConfigA2A3);
    }
};

OP_ADD(RecurrentKda);

} // namespace ops
