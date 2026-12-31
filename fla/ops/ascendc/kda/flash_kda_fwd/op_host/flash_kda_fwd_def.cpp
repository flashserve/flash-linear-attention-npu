/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include "register/op_def_registry.h"

namespace ops {
class FlashKdaFwd : public OpDef {
public:
    explicit FlashKdaFwd(const char *name) : OpDef(name)
    {
        const std::vector<ge::DataType> bf16 = {ge::DT_BF16};
        const std::vector<ge::DataType> fp32 = {ge::DT_FLOAT};
        const std::vector<ge::DataType> real = {ge::DT_FLOAT, ge::DT_BF16};
        const std::vector<ge::DataType> int64 = {ge::DT_INT64};
        const std::vector<ge::Format> nd = {ge::FORMAT_ND};

        this->Input("q").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd).IgnoreContiguous();
        this->Input("k").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd).IgnoreContiguous();
        this->Input("v").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd).IgnoreContiguous();
        this->Input("g").ParamType(REQUIRED).DataTypeList(real).Format(nd).UnknownShapeFormat(nd);
        this->Input("beta").ParamType(REQUIRED).DataTypeList(real).Format(nd).UnknownShapeFormat(nd);
        this->Input("initial_state").ParamType(OPTIONAL).DataTypeList(real).Format(nd).UnknownShapeFormat(nd);
        this->Input("a_log").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Input("dt_bias").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Input("cu_seqlens")
            .ParamType(OPTIONAL)
            .DataType(int64)
            .Format(nd)
            .UnknownShapeFormat(nd)
            .ValueDepend(OPTIONAL);
        this->Input("seqused").ParamType(OPTIONAL).DataType(int64).Format(nd).UnknownShapeFormat(nd).ValueDepend(
            OPTIONAL);

        this->Output("attn").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Output("final_state").ParamType(OPTIONAL).DataTypeList(real).Format(nd).UnknownShapeFormat(nd);
        this->Output("chunk_states").ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Output("aqk").ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Output("akk").ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Output("w").ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Output("u").ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Output("qg").ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Output("kg").ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Output("v_new").ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Output("g_cumsum").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Output("q_norm").ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Output("q_rstd").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Output("k_norm").ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Output("k_rstd").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Output("beta_activated").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);

        this->Attr("scale").AttrType(REQUIRED).Float();
        this->Attr("epsilon").AttrType(REQUIRED).Float();
        this->Attr("use_qk_l2norm_in_kernel").AttrType(REQUIRED).Bool();
        this->Attr("use_gate_in_kernel").AttrType(REQUIRED).Bool();
        this->Attr("use_beta_sigmoid_in_kernel").AttrType(REQUIRED).Bool();
        this->Attr("allow_neg_eigval").AttrType(REQUIRED).Bool();
        this->Attr("has_lower_bound").AttrType(REQUIRED).Bool();
        this->Attr("lower_bound").AttrType(REQUIRED).Float();
        this->Attr("state_v_first").AttrType(REQUIRED).Bool();
        this->Attr("layout").AttrType(REQUIRED).String();

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("opFile.value", "flash_kda_fwd")
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend910_93", config);
    }
};

OP_ADD(FlashKdaFwd);
} // namespace ops
