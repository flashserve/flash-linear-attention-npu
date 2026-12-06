#include "register/op_def_registry.h"

#include <initializer_list>

namespace ops {
class KdaRecoverssmCommitCompactFused : public OpDef {
public:
    explicit KdaRecoverssmCommitCompactFused(const char *name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> int64Types = {
            ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
            ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
            ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
            ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64};
        const std::initializer_list<ge::DataType> int32Types = {
            ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
            ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
            ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
            ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};
        const std::initializer_list<ge::DataType> stateTypes = {
            ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16,
            ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16,
            ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16,
            ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16};
        const std::initializer_list<ge::DataType> correctionTypes = {
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16,
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16,
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16,
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16};
        const std::initializer_list<ge::DataType> convTypes = {
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
            ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
            ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16};
        const std::initializer_list<ge::DataType> kgTypes = {
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
            ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
            ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
            ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16};
        const std::initializer_list<ge::Format> nd = {
            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

        this->Input("initial_state_bases").ParamType(REQUIRED).DataType(int64Types).Format(nd).IgnoreContiguous();
        this->Input("correction_bases").ParamType(REQUIRED).DataType(int64Types).Format(nd).IgnoreContiguous();
        this->Input("correction_block_strides").ParamType(REQUIRED).DataType(int64Types).Format(nd).IgnoreContiguous();
        this->Input("conv_state_bases").ParamType(REQUIRED).DataType(int64Types).Format(nd).IgnoreContiguous();
        this->Input("conv_block_strides").ParamType(REQUIRED).DataType(int64Types).Format(nd).IgnoreContiguous();
        this->Input("conv_channel_strides").ParamType(REQUIRED).DataType(int64Types).Format(nd).IgnoreContiguous();
        this->Input("conv_token_strides").ParamType(REQUIRED).DataType(int64Types).Format(nd).IgnoreContiguous();
        this->Input("initial_state_ref").ParamType(REQUIRED).DataType(stateTypes).Format(nd).UnknownShapeFormat(nd).IgnoreContiguous();
        this->Input("correction_ref").ParamType(REQUIRED).DataType(correctionTypes).Format(nd).UnknownShapeFormat(nd).IgnoreContiguous();
        this->Input("conv_state_ref").ParamType(REQUIRED).DataType(convTypes).Format(nd).UnknownShapeFormat(nd).IgnoreContiguous();
        this->Input("k").ParamType(REQUIRED).DataType(kgTypes).Format(nd).UnknownShapeFormat(nd).IgnoreContiguous();
        this->Input("g").ParamType(REQUIRED).DataType(kgTypes).Format(nd).UnknownShapeFormat(nd).IgnoreContiguous();
        this->Input("state_indices").ParamType(REQUIRED).DataType(int32Types).Format(nd).IgnoreContiguous();
        this->Input("commit_lens").ParamType(REQUIRED).DataType(int32Types).Format(nd).IgnoreContiguous();
        this->Input("final_state_indices").ParamType(REQUIRED).DataType(int32Types).Format(nd).IgnoreContiguous();
        this->Input("boundary_state_indices").ParamType(REQUIRED).DataType(int32Types).Format(nd).IgnoreContiguous();
        this->Input("boundary_recovery_lens").ParamType(REQUIRED).DataType(int32Types).Format(nd).IgnoreContiguous();
        this->Output("initial_state_out").ParamType(REQUIRED).DataType(stateTypes).Format(nd).UnknownShapeFormat(nd).IgnoreContiguous();
        this->Output("conv_state_out").ParamType(REQUIRED).DataType(convTypes).Format(nd).UnknownShapeFormat(nd).IgnoreContiguous();

        this->Attr("D").AttrType(REQUIRED).Int();
        this->Attr("P").AttrType(REQUIRED).Int();
        this->Attr("H").AttrType(REQUIRED).Int();
        this->Attr("C").AttrType(REQUIRED).Int();
        this->Attr("W").AttrType(REQUIRED).Int();
        this->Attr("S").AttrType(REQUIRED).Int();
        this->Attr("conv_state_layout").AttrType(REQUIRED).Int();

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("opFile.value", "recoverssm")
            .ExtendCfgInfo("opInterface.value", "kda_recoverssm_commit_compact_fused")
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend910_93", config);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(KdaRecoverssmCommitCompactFused);
} // namespace ops
