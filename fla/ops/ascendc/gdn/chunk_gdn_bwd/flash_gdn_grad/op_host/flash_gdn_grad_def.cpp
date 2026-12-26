/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "register/op_def_registry.h"

#include <initializer_list>

namespace ops {

class FlashGdnGrad : public OpDef {
public:
    explicit FlashGdnGrad(const char *name) : OpDef(name)
    {
        // 4 combinations: (g=BF16/FP32) x (beta=BF16/FP32); main q/k/v/do/dq/dk/dv are BF16.
        const std::initializer_list<ge::DataType> bf16Types = {
            ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16
        };
        const std::initializer_list<ge::DataType> gateTypes = {
            ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT
        };
        const std::initializer_list<ge::DataType> betaTypes = {
            ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT
        };
        const std::initializer_list<ge::DataType> fp32Types = {
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT
        };
        const std::initializer_list<ge::DataType> int64Types = {
            ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64
        };
        const std::initializer_list<ge::Format> nd = {
            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
        };

        // Required inputs (0..5)
        this->Input("q").ParamType(REQUIRED).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("k").ParamType(REQUIRED).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("v").ParamType(REQUIRED).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("g").ParamType(REQUIRED).DataType(gateTypes).Format(nd).UnknownShapeFormat(nd);
        this->Input("beta").ParamType(REQUIRED).DataType(betaTypes).Format(nd).UnknownShapeFormat(nd);
        this->Input("d_o").ParamType(REQUIRED).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);

        // Optional inputs (6..20)
        this->Input("dht").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("aqk").ParamType(OPTIONAL).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("akk").ParamType(OPTIONAL).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("initial_state").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("chunk_states").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("v_new").ParamType(OPTIONAL).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("qg").ParamType(OPTIONAL).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("kg").ParamType(OPTIONAL).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("g_cumsum").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("q_rstd").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("k_rstd").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("beta_sigmoid").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("a_log").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("dt_bias").ParamType(OPTIONAL).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Input("cu_seqlens").ParamType(OPTIONAL).ValueDepend(OPTIONAL)
            .DataType(int64Types).Format(nd).UnknownShapeFormat(nd);

        // All L0 outputs are REQUIRED per engineering-structure.md §3.2; L2 supplies 1-elem placeholders when omitted.
        this->Output("dq").ParamType(REQUIRED).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Output("dk").ParamType(REQUIRED).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Output("dv").ParamType(REQUIRED).DataType(bf16Types).Format(nd).UnknownShapeFormat(nd);
        this->Output("dh0").ParamType(REQUIRED).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Output("dg").ParamType(REQUIRED).DataType(gateTypes).Format(nd).UnknownShapeFormat(nd);
        this->Output("dbeta").ParamType(REQUIRED).DataType(betaTypes).Format(nd).UnknownShapeFormat(nd);
        this->Output("d_a_log").ParamType(REQUIRED).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);
        this->Output("d_bias").ParamType(REQUIRED).DataType(fp32Types).Format(nd).UnknownShapeFormat(nd);

        this->Attr("scale").AttrType(REQUIRED).Float(1.0);
        this->Attr("flags").AttrType(REQUIRED).Int(0);
        this->Attr("layout_code").AttrType(REQUIRED).Int(0);
        // Stride & view-offset metadata for q/k/v: 15 int64 values (5 each for q,k,v) passed as host ListInt attr
        // to avoid ConvertToTensor H2D staging overhead on every launch.
        this->Attr("qkv_strides").AttrType(OPTIONAL).ListInt({});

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
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend910_93", config);
    }
};

OP_ADD(FlashGdnGrad);

} // namespace ops
