/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file recurrent_gdn2_def.cpp
 * \brief Recurrent GDN-2 operator definition.
 */
#include "register/op_def_registry.h"
#include <initializer_list>

namespace ops {
class RecurrentGdn2 : public OpDef {
public:
    explicit RecurrentGdn2(const char *name) : OpDef(name)
    {
        // Required arithmetic inputs cover the 4 (g, b/w) dtype combinations;
        // initial_state / initial_state_out / final_state are OPTIONAL (nullptr -> zero init / no writeback).
        const std::initializer_list<ge::DataType> bf16 = {
            ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16};
        const std::initializer_list<ge::DataType> gateTypes = {
            ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT};
        const std::initializer_list<ge::DataType> bwTypes = {
            ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT};
        const std::initializer_list<ge::DataType> indexTypes = {ge::DT_INT32, ge::DT_INT64};
        const std::initializer_list<ge::DataType> fp32 = {ge::DT_FLOAT};
        const std::initializer_list<ge::DataType> bf16OrFp32 = {ge::DT_BF16, ge::DT_FLOAT};
        const std::initializer_list<ge::Format> formats = {
            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
        const std::initializer_list<ge::Format> formatNd = {ge::FORMAT_ND};

        this->Input("query").ParamType(REQUIRED).DataType(bf16).Format(formats).IgnoreContiguous();
        this->Input("key").ParamType(REQUIRED).DataType(bf16).Format(formats).IgnoreContiguous();
        this->Input("value").ParamType(REQUIRED).DataType(bf16).Format(formats).IgnoreContiguous();
        this->Input("g").ParamType(REQUIRED).DataType(gateTypes).Format(formats).IgnoreContiguous();
        this->Input("b").ParamType(REQUIRED).DataType(bwTypes).Format(formats).IgnoreContiguous();
        this->Input("w").ParamType(REQUIRED).DataType(bwTypes).Format(formats).IgnoreContiguous();
        this->Input("initial_state")
            .ParamType(OPTIONAL)
            .DataTypeList(bf16OrFp32)
            .FormatList(formatNd)
            .IgnoreContiguous();
        this->Input("cu_seqlens")
            .ParamType(OPTIONAL)
            .DataTypeList(indexTypes)
            .FormatList(formatNd);
        this->Input("ssm_state_indices")
            .ParamType(OPTIONAL)
            .DataTypeList(indexTypes)
            .FormatList(formatNd);
        this->Input("A_log").ParamType(OPTIONAL).DataTypeList(fp32).FormatList(formatNd);
        this->Input("dt_bias").ParamType(OPTIONAL).DataTypeList(bf16OrFp32).FormatList(formatNd);
        this->Input("num_accepted_tokens")
            .ParamType(OPTIONAL)
            .DataTypeList(indexTypes)
            .FormatList(formatNd);
        this->Output("attn_out").ParamType(REQUIRED).DataType(bf16).Format(formats);
        this->Output("initial_state_out")
            .ParamType(OPTIONAL)
            .DataTypeList(bf16OrFp32)
            .FormatList(formatNd)
            .IgnoreContiguous();
        this->Output("final_state")
            .ParamType(OPTIONAL)
            .DataTypeList(bf16OrFp32)
            .FormatList(formatNd)
            .IgnoreContiguous();

        this->Attr("scale").AttrType(OPTIONAL).Float(0.08838834764831845f);
        this->Attr("output_final_state").AttrType(OPTIONAL).Bool(false);
        this->Attr("inplace_final_state").AttrType(OPTIONAL).Bool(false);
        this->Attr("use_qk_l2norm_in_kernel").AttrType(OPTIONAL).Bool(false);
        this->Attr("use_gate_in_kernel").AttrType(OPTIONAL).Bool(false);
        this->Attr("use_bw_sigmoid_in_kernel").AttrType(OPTIONAL).Bool(false);
        this->Attr("allow_neg_eigval").AttrType(OPTIONAL).Bool(false);
        this->Attr("lower_bound").AttrType(OPTIONAL).Float(0.0);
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
    }
};

OP_ADD(RecurrentGdn2);

} // namespace ops
