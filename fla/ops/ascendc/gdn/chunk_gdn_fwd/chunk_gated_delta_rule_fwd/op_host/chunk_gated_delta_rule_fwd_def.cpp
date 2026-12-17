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
            ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16};
        const std::initializer_list<ge::DataType> gateTypes = {
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
        const std::initializer_list<ge::DataType> stateTypes = {
            ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT};
        const std::initializer_list<ge::DataType> indexTypes = {
            ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64};
        const std::initializer_list<ge::Format> formats = {
            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

        DefineIO(*this, inputTypes, gateTypes, stateTypes, indexTypes, formats);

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
        // Omitted stays false, matching graphs built before this attribute.
        // The public wrappers default the argument to true and always pass it.
        // Chunk 64/128 aclnn passes false here and does not read the attribute;
        // only chunk 32 tiling consumes it. Those wrappers reject false for
        // chunk 64 and 128 before launch.
        this->Attr("is_out_l2norm").AttrType(OPTIONAL).Bool(false);
        this->Attr("output_h").AttrType(OPTIONAL).Bool(false);
        this->Attr("output_beta_eff").AttrType(OPTIONAL).Bool(false);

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
        this->AICore().AddConfig("ascend950", config);
        // Only DAV_2201 implements the FP32 C32 training signature.
        OpAICoreConfig arch22(config);
        DefineIO(arch22,
            {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT},
            {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
            {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
            {ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64},
            {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->AICore().AddConfig("ascend910b", arch22);
        this->AICore().AddConfig("ascend910_93", arch22);
    }

private:
    using Types = std::initializer_list<ge::DataType>;
    template<class Target>
    static void DefineIO(Target &target, Types inputTypes, Types gateTypes, Types stateTypes,
                         Types indexTypes, std::initializer_list<ge::Format> formats)
    {
        target.Input("q").ParamType(REQUIRED).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        target.Input("k").ParamType(REQUIRED).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        target.Input("v").ParamType(REQUIRED).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        target.Input("beta").ParamType(REQUIRED).DataType(gateTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        target.Input("a_storage").ParamType(REQUIRED).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        target.Input("raw_g").ParamType(REQUIRED).DataType(gateTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        target.Input("gk").ParamType(OPTIONAL).DataType(gateTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        target.Input("initial_state").ParamType(OPTIONAL).DataType(stateTypes).Format(formats)
            .UnknownShapeFormat(formats).AutoContiguous();
        target.Input("cu_seqlens").ParamType(OPTIONAL).ValueDepend(OPTIONAL).DataType(indexTypes)
            .Format(formats).UnknownShapeFormat(formats).AutoContiguous();
        target.Input("chunk_indices").ParamType(OPTIONAL).ValueDepend(OPTIONAL).DataType(indexTypes)
            .Format(formats).UnknownShapeFormat(formats).AutoContiguous();

        target.Output("o").ParamType(REQUIRED).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats);
        target.Output("final_state").ParamType(REQUIRED).DataType(stateTypes).Format(formats)
            .UnknownShapeFormat(formats);
        target.Output("g_cumsum_bth").ParamType(REQUIRED).DataType(gateTypes).Format(formats)
            .UnknownShapeFormat(formats);
        target.Output("A").ParamType(REQUIRED).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats);
        target.Output("q_hat").ParamType(OPTIONAL).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats);
        target.Output("k_hat").ParamType(OPTIONAL).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats);
        target.Output("q_rstd").ParamType(OPTIONAL).DataType(gateTypes).Format(formats)
            .UnknownShapeFormat(formats);
        target.Output("k_rstd").ParamType(OPTIONAL).DataType(gateTypes).Format(formats)
            .UnknownShapeFormat(formats);
        target.Output("h").ParamType(OPTIONAL).DataType(inputTypes).Format(formats)
            .UnknownShapeFormat(formats);
        target.Output("beta_eff").ParamType(OPTIONAL).DataType(gateTypes).Format(formats)
            .UnknownShapeFormat(formats);
    }
};

OP_ADD(ChunkGatedDeltaRuleFwd);

} // namespace ops
