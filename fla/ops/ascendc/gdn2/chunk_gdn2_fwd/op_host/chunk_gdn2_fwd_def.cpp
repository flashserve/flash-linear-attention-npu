/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "register/op_def_registry.h"
namespace ops {
class ChunkGdn2Fwd : public OpDef {
public:
 explicit ChunkGdn2Fwd(const char *name) : OpDef(name) {
  this->Input("q").ParamType(REQUIRED).DataType({ge::DT_BF16,ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).AutoContiguous();
  this->Input("k").ParamType(REQUIRED).DataType({ge::DT_BF16,ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).AutoContiguous();
  this->Input("v").ParamType(REQUIRED).DataType({ge::DT_BF16,ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).AutoContiguous();
  this->Input("g").ParamType(REQUIRED).DataType({ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).AutoContiguous();
  this->Input("b_gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).AutoContiguous();
  this->Input("w_gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).AutoContiguous();
  this->Input("a_log").ParamType(OPTIONAL).DataType({ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).AutoContiguous();
  this->Input("dt_bias").ParamType(OPTIONAL).DataType({ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).AutoContiguous();
  this->Input("cu_seqlens").ParamType(OPTIONAL).ValueDepend(OPTIONAL).DataType({ge::DT_INT64,ge::DT_INT64,ge::DT_INT64}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).AutoContiguous();
  this->Input("chunk_indices").ParamType(OPTIONAL).ValueDepend(OPTIONAL).DataType({ge::DT_INT64,ge::DT_INT64,ge::DT_INT64}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).AutoContiguous();
  this->Input("initial_state").ParamType(OPTIONAL).DataType({ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).AutoContiguous();
  this->Output("gk").ParamType(REQUIRED).DataType({ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Output("aqk").ParamType(REQUIRED).DataType({ge::DT_BF16,ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Output("akk").ParamType(REQUIRED).DataType({ge::DT_BF16,ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Output("w").ParamType(REQUIRED).DataType({ge::DT_BF16,ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Output("u").ParamType(REQUIRED).DataType({ge::DT_BF16,ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Output("qg").ParamType(REQUIRED).DataType({ge::DT_BF16,ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Output("kg").ParamType(REQUIRED).DataType({ge::DT_BF16,ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Output("qg_scaled").ParamType(REQUIRED).DataType({ge::DT_BF16,ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Output("q_hat").ParamType(REQUIRED).DataType({ge::DT_BF16,ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Output("k_hat").ParamType(REQUIRED).DataType({ge::DT_BF16,ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Output("q_rstd").ParamType(REQUIRED).DataType({ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Output("k_rstd").ParamType(REQUIRED).DataType({ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Output("attn_out").ParamType(REQUIRED).DataType({ge::DT_BF16,ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Output("final_state").ParamType(REQUIRED).DataType({ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Output("v_new").ParamType(REQUIRED).DataType({ge::DT_BF16,ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Output("h").ParamType(REQUIRED).DataType({ge::DT_BF16,ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
  this->Attr("layout").AttrType(OPTIONAL).String("BNSD");
  this->Attr("scale").AttrType(OPTIONAL).Float(1.0F);
  this->Attr("chunk_size").AttrType(OPTIONAL).Int(64);
  this->Attr("epsilon").AttrType(OPTIONAL).Float(1.0e-6F);
  this->Attr("use_qk_l2norm_in_kernel").AttrType(OPTIONAL).Bool(false);
  this->Attr("use_gate_in_kernel").AttrType(OPTIONAL).Bool(false);
  this->Attr("safe_gate").AttrType(OPTIONAL).Bool(false);
  this->Attr("lower_bound").AttrType(OPTIONAL).Float(-5.0F);
  this->Attr("use_exp2").AttrType(OPTIONAL).Bool(false);
  this->Attr("output_mode").AttrType(OPTIONAL).Int(2);
  this->Attr("stop_stage").AttrType(OPTIONAL).Int(11);
  this->Attr("use_bounded_gate").AttrType(OPTIONAL).Bool(false);
  OpAICoreConfig config;
  config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true)
   .DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true)
   .NeedCheckSupportFlag(false).PrecisionReduceFlag(true)
   .ExtendCfgInfo("prebuildPattern.value", "Opaque")
   .ExtendCfgInfo("coreType.value", "AiCore")
   .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
  this->AICore().AddConfig("ascend910b", config);
  this->AICore().AddConfig("ascend910_93", config);
  this->AICore().AddConfig("ascend950", config);
 }
};
OP_ADD(ChunkGdn2Fwd);
} // namespace ops
