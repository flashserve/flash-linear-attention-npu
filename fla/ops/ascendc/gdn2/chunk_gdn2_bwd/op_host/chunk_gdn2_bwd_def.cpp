#include "register/op_def_registry.h"

namespace ops {
class ChunkGdn2Bwd : public OpDef {
public:
    explicit ChunkGdn2Bwd(const char *name) : OpDef(name) {
#ifdef GDN2_BWD_NATIVE_BF16_A3
        // The fourth row keeps the independent gates and training caches
        // at their original precision. Activation and prefix sums use FP32.
        const std::initializer_list<ge::DataType> token = {ge::DT_FLOAT,ge::DT_BF16,ge::DT_FLOAT16,ge::DT_BF16};
        const std::initializer_list<ge::DataType> fp32 = {ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_FLOAT};
        const std::initializer_list<ge::DataType> cache = {ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_BF16};
        const std::initializer_list<ge::DataType> i64 = {ge::DT_INT64,ge::DT_INT64,ge::DT_INT64,ge::DT_INT64};
        const std::initializer_list<ge::Format> nd = {ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND};
#else
        const std::initializer_list<ge::DataType> token = {ge::DT_FLOAT,ge::DT_BF16,ge::DT_FLOAT16};
        const std::initializer_list<ge::DataType> fp32 = {ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_FLOAT};
        const auto cache = fp32;
        const std::initializer_list<ge::DataType> i64 = {ge::DT_INT64,ge::DT_INT64,ge::DT_INT64};
        const std::initializer_list<ge::Format> nd = {ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND};
#endif
        this->Input("q").ParamType(REQUIRED).DataType(token).Format(nd).UnknownShapeFormat(nd);
        this->Input("k").ParamType(REQUIRED).DataType(token).Format(nd).UnknownShapeFormat(nd);
        this->Input("v").ParamType(REQUIRED).DataType(token).Format(nd).UnknownShapeFormat(nd);
        this->Input("b").ParamType(REQUIRED).DataType(cache).Format(nd).UnknownShapeFormat(nd);
        this->Input("wg").ParamType(REQUIRED).DataType(cache).Format(nd).UnknownShapeFormat(nd);
        this->Input("g").ParamType(REQUIRED).DataType(cache).Format(nd).UnknownShapeFormat(nd);
        this->Input("d_o").ParamType(REQUIRED).DataType(token).Format(nd).UnknownShapeFormat(nd);
        this->Input("akk").ParamType(REQUIRED).DataType(cache).Format(nd).UnknownShapeFormat(nd);
        this->Input("aqk").ParamType(REQUIRED).DataType(cache).Format(nd).UnknownShapeFormat(nd);
        this->Input("h0").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Input("dht").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Input("q_rstd").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Input("k_rstd").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Input("a_log").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Input("dt_bias").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Input("w_wy").ParamType(OPTIONAL).DataType(cache).Format(nd).UnknownShapeFormat(nd);
        this->Input("v_new").ParamType(OPTIONAL).DataType(cache).Format(nd).UnknownShapeFormat(nd);
        this->Input("h").ParamType(OPTIONAL).DataType(cache).Format(nd).UnknownShapeFormat(nd);
        this->Input("sequence_meta").ParamType(REQUIRED).DataType(i64).Format(nd).UnknownShapeFormat(nd);
        this->Output("dq").ParamType(REQUIRED).DataType(token).Format(nd).UnknownShapeFormat(nd);
        this->Output("dk").ParamType(REQUIRED).DataType(token).Format(nd).UnknownShapeFormat(nd);
        this->Output("dv").ParamType(REQUIRED).DataType(token).Format(nd).UnknownShapeFormat(nd);
        this->Output("db").ParamType(REQUIRED).DataType(cache).Format(nd).UnknownShapeFormat(nd);
        this->Output("dw").ParamType(REQUIRED).DataType(cache).Format(nd).UnknownShapeFormat(nd);
        this->Output("dg").ParamType(REQUIRED).DataType(cache).Format(nd).UnknownShapeFormat(nd);
        this->Output("dh0").ParamType(REQUIRED).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Output("d_a_log").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Output("d_dt_bias").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Attr("scale").AttrType(REQUIRED).Float();
        this->Attr("gate_mode").AttrType(REQUIRED).Int();
        this->Attr("lower_bound").AttrType(REQUIRED).Float();
        this->Attr("chunk_size").AttrType(OPTIONAL).Int(32);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true).DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false).PrecisionReduceFlag(false)
            .ExtendCfgInfo("opFile.value","chunk_gdn2_bwd").ExtendCfgInfo("coreType.value","AiCore");
        this->AICore().AddConfig("ascend910_93",config);
#ifndef GDN2_BWD_NATIVE_BF16_A3
        this->AICore().AddConfig("ascend950",config);
#endif
    }
};
OP_ADD(ChunkGdn2Bwd);
} // namespace ops
