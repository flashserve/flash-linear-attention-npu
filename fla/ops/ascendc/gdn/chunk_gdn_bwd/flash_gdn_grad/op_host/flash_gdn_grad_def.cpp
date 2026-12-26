/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "register/op_def_registry.h"

#include <initializer_list>

namespace ops {

class FlashGdnGrad : public OpDef {
public:
    explicit FlashGdnGrad(const char *name) : OpDef(name)
    {
        // 4 combinations of (g_dtype, beta_dtype) in {BF16, FP32} x {BF16, FP32}
        const std::initializer_list<ge::DataType> bf16Types = {
            ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16
        };
        const std::initializer_list<ge::DataType> fp32Types = {
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT
        };
        const std::initializer_list<ge::DataType> gateTypes = {
            ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT
        };
        const std::initializer_list<ge::DataType> betaTypes = {
            ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT
        };
        const std::initializer_list<ge::DataType> int64Types = {
            ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64
        };
        const std::initializer_list<ge::Format> nd = {
            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
        };

        this->Input("q").ParamType(REQUIRED).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("k").ParamType(REQUIRED).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("v").ParamType(REQUIRED).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("g").ParamType(REQUIRED).DataType(gateTypes).Format(nd).UnknownShapeFormat(nd);
        this->Input("beta").ParamType(REQUIRED).DataType(betaTypes).Format(nd).UnknownShapeFormat(nd);
        this->Input("d_o").ParamType(REQUIRED).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("dht").ParamType(REQUIRED).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("akk").ParamType(REQUIRED).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("aqk").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("initial_state").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("chunk_states").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("v_new").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("qg").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("kg").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("g_cumsum").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("q_rstd").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("k_rstd").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("beta_sigmoid").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("a_log").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("dt_bias").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("seq_meta").ParamType(OPTIONAL).ValueDepend(OPTIONAL)
            .DataType(int64Types).Format(nd).UnknownShapeFormat(nd);

        // Outputs in exact flash_gdn_grad order: (dq, dk, dv, dh0, dg, dbeta, dA_log, ddt_bias)
        this->Output("dq").ParamType(REQUIRED).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Output("dk").ParamType(REQUIRED).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Output("dv").ParamType(REQUIRED).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Output("dh0").ParamType(REQUIRED).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Output("dg").ParamType(REQUIRED).DataType(gateTypes).Format(nd).UnknownShapeFormat(nd);
        this->Output("dbeta").ParamType(REQUIRED).DataType(betaTypes).Format(nd).UnknownShapeFormat(nd);
        this->Output("da_log").ParamType(REQUIRED).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Output("ddt_bias").ParamType(REQUIRED).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);

        this->Attr("scale").AttrType(REQUIRED).Float(1.0);
        this->Attr("use_qk_l2norm_in_kernel").AttrType(OPTIONAL).Bool(true);
        this->Attr("use_gate_in_kernel").AttrType(OPTIONAL).Bool(true);
        this->Attr("use_beta_sigmoid_in_kernel").AttrType(OPTIONAL).Bool(true);
        this->Attr("allow_neg_eigval").AttrType(OPTIONAL).Bool(false);
        this->Attr("disable_recompute").AttrType(OPTIONAL).Bool(false);
        this->Attr("layout").AttrType(OPTIONAL).String("TND");

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("opFile.value", "flash_gdn_grad")
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        this->AICore().AddConfig("ascend950", config);
    }
};

OP_ADD(FlashGdnGrad);

}  // namespace ops
