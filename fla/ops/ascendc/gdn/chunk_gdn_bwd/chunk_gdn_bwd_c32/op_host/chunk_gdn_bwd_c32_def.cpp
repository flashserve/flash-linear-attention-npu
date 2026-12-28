// Copyright (c) 2026 Tianjin University, Ltd.
// Licensed under the BSD 3-Clause License.
#include "register/op_def_registry.h"

namespace ops {
class ChunkGdnBwdC32 : public OpDef {
public:
    explicit ChunkGdnBwdC32(const char *name) : OpDef(name)
    {
        for (const char *input : {"q", "k", "v", "g", "beta", "a", "d_o", "h0", "dht"}) {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        }
        for (const char *output : {"dq", "dk", "dv", "dbeta", "dg", "dh0"}) {
            this->Output(output).ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        }
        this->Attr("scale").AttrType(REQUIRED).Float(1.0);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true).DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false).PrecisionReduceFlag(false)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque").ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("jitCompile.flag", "static_false,dynamic_false");
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend910_93", config);
    }
};
OP_ADD(ChunkGdnBwdC32);
}
