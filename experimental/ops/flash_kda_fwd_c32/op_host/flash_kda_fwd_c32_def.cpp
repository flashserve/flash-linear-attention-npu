// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "register/op_def_registry.h"

namespace ops {
class FlashKdaFwdC32 : public OpDef {
public:
    explicit FlashKdaFwdC32(const char* name) : OpDef(name)
    {
        for(const char* input : {"q","k","v"})
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        for(const char* input : {"g","beta","a_log","dt_bias"})
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("initial_state").ParamType(OPTIONAL).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        for(const char* input : {"cu_seqlens","chunk_indices"})
            this->Input(input).ParamType(OPTIONAL).ValueDepend(OPTIONAL).DataType({ge::DT_INT64})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("attn_out").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("final_state").ParamType(OPTIONAL).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        // Keep this order identical to the public contract and shared Host validator.
        this->Attr("layout").AttrType(OPTIONAL).String("BSND");
        this->Attr("scale").AttrType(OPTIONAL).Float(0.08838834764831845F);
        this->Attr("safe_gate").AttrType(OPTIONAL).Bool(true);
        this->Attr("lower_bound").AttrType(OPTIONAL).Float(-5.0F);
        this->Attr("use_gate_in_kernel").AttrType(OPTIONAL).Bool(true);
        this->Attr("state_v_first").AttrType(OPTIONAL).Bool(false);
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6F);
        this->Attr("use_qk_l2norm_in_kernel").AttrType(OPTIONAL).Bool(true);
        this->Attr("use_beta_sigmoid_in_kernel").AttrType(OPTIONAL).Bool(true);
        this->Attr("allow_neg_eigval").AttrType(OPTIONAL).Bool(false);
        this->Attr("use_exp2").AttrType(OPTIONAL).Bool(true);
        // Reserved internal cache identity, not a customer core-count control.
        this->Attr("execution_policy").AttrType(OPTIONAL).Int(276);
        this->Attr("output_final_state").AttrType(OPTIONAL).Bool(false);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true).DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false).PrecisionReduceFlag(true)
            .ExtendCfgInfo("prebuildPattern.value","Opaque").ExtendCfgInfo("coreType.value","AiCore")
            .ExtendCfgInfo("aclnnSupport.value","support_aclnn");
        this->AICore().AddConfig("ascend910b",config);
        this->AICore().AddConfig("ascend910_93",config);
    }
};
OP_ADD(FlashKdaFwdC32);
} // namespace ops
