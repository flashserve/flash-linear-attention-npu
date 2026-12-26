// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "register/op_def_registry.h"

namespace ops {
class KdaStateScan : public OpDef {
public:
    explicit KdaStateScan(const char *name) : OpDef(name)
    {
        for (const char *input : {"k", "v"}) {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_BF16, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        }
        for (const char *input : {"gk", "beta"}) {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        }
        this->Input("initial").ParamType(OPTIONAL).DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("cu").ParamType(OPTIONAL).DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("state").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("chunk_size").AttrType(REQUIRED).Int();
        this->Attr("token_major").AttrType(REQUIRED).Bool();
        this->Attr("use_exp2").AttrType(REQUIRED).Bool();
        this->Attr("normalize").AttrType(REQUIRED).Bool();
        this->Attr("epsilon").AttrType(REQUIRED).Float();
        this->Attr("sigmoid_scale").AttrType(REQUIRED).Float();
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true).DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque").ExtendCfgInfo("coreType.value", "AiCore");
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(KdaStateScan);
} // namespace ops
