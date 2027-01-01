// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "register/op_def_registry.h"
namespace ops {
class KdaParamGrad : public OpDef {
public:
    explicit KdaParamGrad(const char *name) : OpDef(name)
    {
        for (const char *input : {"q", "k", "v", "d_o"}) {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        }
        for (const char *input : {"beta", "g", "a_log", "bias", "db", "dg", "da", "dbias"}) {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        }
        this->Input("cu").ParamType(OPTIONAL).DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        for (const char *output : {"db_out", "dg_out", "da_out", "dbias_out"}) {
            this->Output(output).ParamType(REQUIRED).DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        }
        this->Attr("scale").AttrType(REQUIRED).Float();
        this->Attr("lower").AttrType(REQUIRED).Float();
        this->Attr("qk_token_major").AttrType(REQUIRED).Bool();
        this->Attr("v_token_major").AttrType(REQUIRED).Bool();
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true).DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque").ExtendCfgInfo("coreType.value", "AiCore");
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(KdaParamGrad);
} // namespace ops
