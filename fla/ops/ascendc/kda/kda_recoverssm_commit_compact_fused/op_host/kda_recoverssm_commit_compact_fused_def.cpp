// 注册 GE 输入列表、请求向量、原地输出和支持的 SoC。

#include "register/op_def_registry.h"

namespace ops
{
class KdaRecoverssmCommitCompactFused : public OpDef
{
public:
    // 按 GE 和 kernel 约定的顺序声明动态输入和输出。
    explicit KdaRecoverssmCommitCompactFused(const char *name) : OpDef(name)
    {
        const std::initializer_list<ge::Format> nd = {ge::FORMAT_ND};

        this->Input("state").ParamType(DYNAMIC).DataTypeList({ge::DT_FLOAT, ge::DT_BF16}).FormatList(nd).IgnoreContiguous();
        this->Input("correction").ParamType(DYNAMIC).DataTypeList({ge::DT_FLOAT}).FormatList(nd).IgnoreContiguous();
        this->Input("conv").ParamType(DYNAMIC).DataTypeList({ge::DT_FLOAT16, ge::DT_BF16}).FormatList(nd).IgnoreContiguous();
        this->Input("normalized_key").ParamType(DYNAMIC).DataTypeList({ge::DT_BF16}).FormatList(nd).IgnoreContiguous();
        this->Input("decay").ParamType(DYNAMIC).DataTypeList({ge::DT_BF16}).FormatList(nd).IgnoreContiguous();
        this->Input("state_indices").ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList(nd).IgnoreContiguous();
        this->Input("state_commit_lens").ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList(nd).IgnoreContiguous();
        this->Input("final_state_indices").ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList(nd).IgnoreContiguous();
        this->Input("boundary_commit_lens").ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList(nd).IgnoreContiguous();
        this->Input("boundary_state_indices").ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList(nd).IgnoreContiguous();
        this->Input("boundary_recovery_lens").ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList(nd).IgnoreContiguous();
        this->Output("initial_state_out")
            .ParamType(DYNAMIC)
            .DataTypeList({ge::DT_FLOAT, ge::DT_BF16})
            .FormatList(nd)
            .IgnoreContiguous();
        this->Output("conv_state_out").ParamType(DYNAMIC).DataTypeList({ge::DT_FLOAT16, ge::DT_BF16}).FormatList(nd).IgnoreContiguous();

        this->Attr("align_mode").AttrType(REQUIRED).Bool();
        this->Attr("null_block_id").AttrType(REQUIRED).Int();

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("opFile.value", "kda_recoverssm_commit_compact_fused")
            .ExtendCfgInfo("opInterface.value", "kda_recoverssm_commit_compact_fused")
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend910_93", config);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(KdaRecoverssmCommitCompactFused);
} // 命名空间 ops
