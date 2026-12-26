/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include <initializer_list>

#include "register/op_def_registry.h"

namespace ops {

class FlashGdnFwd : public OpDef {
public:
    explicit FlashGdnFwd(const char *name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> bf16 = {ge::DT_BF16};
        const std::initializer_list<ge::DataType> fp32 = {ge::DT_FLOAT};
        const std::initializer_list<ge::DataType> indices = {ge::DT_INT64};
        const std::initializer_list<ge::Format> nd = {ge::FORMAT_ND};

        this->Input("q").ParamType(REQUIRED).DataType(bf16).Format(nd)
            .UnknownShapeFormat(nd).AutoContiguous();
        this->Input("k").ParamType(REQUIRED).DataType(bf16).Format(nd)
            .UnknownShapeFormat(nd).AutoContiguous();
        this->Input("v").ParamType(REQUIRED).DataType(bf16).Format(nd)
            .UnknownShapeFormat(nd).AutoContiguous();
        this->Input("g").ParamType(REQUIRED).DataType(fp32).Format(nd)
            .UnknownShapeFormat(nd).AutoContiguous();
        this->Input("beta").ParamType(REQUIRED).DataType(fp32).Format(nd)
            .UnknownShapeFormat(nd).AutoContiguous();
        this->Input("cu_seqlens").ParamType(OPTIONAL).ValueDepend(OPTIONAL)
            .DataType(indices).Format(nd).UnknownShapeFormat(nd).AutoContiguous();
        this->Input("initial_state").ParamType(OPTIONAL).DataType(fp32).Format(nd)
            .UnknownShapeFormat(nd).AutoContiguous();
        this->Input("chunk_indices").ParamType(OPTIONAL).ValueDepend(OPTIONAL)
            .DataType(indices).Format(nd).UnknownShapeFormat(nd).AutoContiguous();

        this->Output("o").ParamType(REQUIRED).DataType(bf16).Format(nd)
            .UnknownShapeFormat(nd);
        this->Output("ht").ParamType(REQUIRED).DataType(fp32).Format(nd)
            .UnknownShapeFormat(nd);
        this->Attr("scale").AttrType(REQUIRED).Float(1.0);
        // ACLNN 由真实 host cu_seqlens 构造；与 chunk_indices 的 NT 交叉核验。
        this->Attr("seq_chunk_counts").AttrType(OPTIONAL).ListInt({});
        this->Attr("token_major_mask").AttrType(OPTIONAL).Int(0);
        this->Attr("layout").AttrType(OPTIONAL).Int(-1);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("opFile.value", "flashgdn_fwd")
            .ExtendCfgInfo("opInterface.value", "flashgdn_fwd")
            .ExtendCfgInfo("jitCompile.flag", "static_false,dynamic_false");
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend910_93", config);
    }
};

OP_ADD(FlashGdnFwd);

} // namespace ops
