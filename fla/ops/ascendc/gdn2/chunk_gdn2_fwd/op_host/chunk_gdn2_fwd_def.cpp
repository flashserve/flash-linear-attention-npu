// SPDX-License-Identifier: BSD-3-Clause
#include "register/op_def_registry.h"
namespace ops {
class ChunkGdn2Fwd : public OpDef {
public:
    explicit ChunkGdn2Fwd(const char *name) : OpDef(name)
    {
        using namespace ge;
        const std::initializer_list<ge::DataType> main = {DT_BF16, DT_FLOAT16, DT_FLOAT, DT_BF16, DT_FLOAT16};
        const std::initializer_list<ge::DataType> gate = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_BF16, DT_FLOAT16};
        const std::initializer_list<ge::DataType> fp = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
        const std::initializer_list<ge::DataType> idx = {DT_INT64, DT_INT64, DT_INT64, DT_INT64, DT_INT64};
        const std::initializer_list<ge::Format> nd = {FORMAT_ND, FORMAT_ND, FORMAT_ND, FORMAT_ND, FORMAT_ND};
        for (auto key : {"q", "k", "v"})
            Input(key).ParamType(REQUIRED).DataType(main).Format(nd).UnknownShapeFormat(nd);
        Input("g").ParamType(REQUIRED).DataType(gate).Format(nd).UnknownShapeFormat(nd);
        for (auto key : {"b_gate", "w_gate"})
            Input(key).ParamType(REQUIRED).DataType(main).Format(nd).UnknownShapeFormat(nd);
        for (auto key : {"initial_state", "a_log", "dt_bias"})
            Input(key).ParamType(OPTIONAL).DataType(fp).Format(nd).UnknownShapeFormat(nd);
        Input("cu_seqlens").ParamType(OPTIONAL).DataType(idx).Format(nd).UnknownShapeFormat(nd);
        Output("out").ParamType(REQUIRED).DataType(main).Format(nd).UnknownShapeFormat(nd);
        Output("final_state").ParamType(REQUIRED).DataType(fp).Format(nd).UnknownShapeFormat(nd);
        Output("chunk_states").ParamType(REQUIRED).DataType(main).Format(nd).UnknownShapeFormat(nd);
        Output("training_cache").ParamType(REQUIRED).DataType(fp).Format(nd).UnknownShapeFormat(nd);
        Attr("flags").AttrType(REQUIRED).Int(0);
        Attr("chunk_size").AttrType(REQUIRED).Int(64);
        Attr("scale").AttrType(REQUIRED).Float(1.0);
        Attr("lower_bound").AttrType(REQUIRED).Float(0.0);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        AICore().AddConfig("ascend910_93", config);
        AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(ChunkGdn2Fwd);
} // namespace ops
