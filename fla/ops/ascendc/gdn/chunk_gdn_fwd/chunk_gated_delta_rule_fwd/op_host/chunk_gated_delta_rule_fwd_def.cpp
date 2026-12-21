/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "register/op_def_registry.h"

namespace ops {

class ChunkGatedDeltaRuleFwd : public OpDef {
public:
    explicit ChunkGatedDeltaRuleFwd(const char *name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> inputTypes = {
            ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16,
            ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16};
        const std::initializer_list<ge::DataType> gateTypes = {
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
        const std::initializer_list<ge::DataType> stateTypes = {
            ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT,
            ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT};
        const std::initializer_list<ge::DataType> indexTypes = {
            ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
            ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64};
        const std::initializer_list<ge::Format> formats = {
            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

        const std::initializer_list<ge::DataType> rawGateTypes = {
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16};
        const std::initializer_list<ge::DataType> betaTypes = {
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
            ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT};
        this->Input("q").ParamType(REQUIRED).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        this->Input("k").ParamType(REQUIRED).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        this->Input("v").ParamType(REQUIRED).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        this->Input("beta").ParamType(REQUIRED).DataType(betaTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        this->Input("a_storage").ParamType(REQUIRED).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        this->Input("raw_g").ParamType(REQUIRED).DataType(rawGateTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        this->Input("gk").ParamType(OPTIONAL).DataType(gateTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        this->Input("initial_state").ParamType(OPTIONAL).DataType(stateTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        this->Input("cu_seqlens").ParamType(OPTIONAL).ValueDepend(OPTIONAL).DataType(indexTypes)
            .Format(formats).UnknownShapeFormat(formats).AutoContiguous();
        this->Input("chunk_indices").ParamType(OPTIONAL).ValueDepend(OPTIONAL).DataType(indexTypes)
            .Format(formats).UnknownShapeFormat(formats).AutoContiguous();

        this->Output("o").ParamType(REQUIRED).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("final_state").ParamType(REQUIRED).DataType(stateTypes).Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("g_cumsum_bth").ParamType(REQUIRED).DataType(gateTypes).Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("A").ParamType(REQUIRED).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("q_hat").ParamType(OPTIONAL).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("k_hat").ParamType(OPTIONAL).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("q_rstd").ParamType(OPTIONAL).DataType(gateTypes).Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("k_rstd").ParamType(OPTIONAL).DataType(gateTypes).Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("h").ParamType(OPTIONAL).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats);
        this->Output("beta_eff").ParamType(OPTIONAL).DataType(gateTypes).Format(formats)
            .UnknownShapeFormat(formats);

        this->Attr("output_final_state").AttrType(REQUIRED).Bool(false);
        this->Attr("chunk_size").AttrType(REQUIRED).Int(64);
        this->Attr("scale").AttrType(REQUIRED).Float(1.0);
        this->Attr("output_g_cumsum").AttrType(OPTIONAL).Bool(true);
        // Internal layout contract for raw_g: 0 keeps the historical BHT
        // low-level input, while 1 is the explicit BTH candidate route.
        // Optional preserves existing low-level callers and defaults to BHT.
        this->Attr("raw_g_layout").AttrType(OPTIONAL).Int(0);
        this->Attr("qkv_layout").AttrType(OPTIONAL).Int(0);
        this->Attr("o_layout").AttrType(OPTIONAL).Int(0);
        this->Attr("state_v_first").AttrType(OPTIONAL).Bool(false);
        this->Attr("allow_neg_eigval").AttrType(OPTIONAL).Bool(false);
        // Optional preserves the original graph contract. Chunk32 and fixed
        // key64 consume the export switch; legacy Phase6 leaves it false.
        this->Attr("is_out_l2norm").AttrType(OPTIONAL).Bool(false);
        this->Attr("output_h").AttrType(OPTIONAL).Bool(false);
        this->Attr("output_beta_eff").AttrType(OPTIONAL).Bool(false);
        this->Attr("fused_prepare").AttrType(OPTIONAL).Bool(false);
        this->Attr("output_a").AttrType(OPTIONAL).Bool(false);
        this->Attr("use_qk_l2norm").AttrType(OPTIONAL).Bool(true);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("jitCompile.flag", "static_false,dynamic_false");
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend910_93", config);
        this->AICore().AddConfig("ascend950", config);
    }
};

OP_ADD(ChunkGatedDeltaRuleFwd);

} // namespace ops
