// SPDX-License-Identifier: BSD-3-Clause
#include "register/op_def_registry.h"

namespace ops {
class InplaceGdnRecoverssmCommitCompactFused : public OpDef {
public:
    explicit InplaceGdnRecoverssmCommitCompactFused(const char *name) : OpDef(name)
    {
        const std::initializer_list<ge::Format> nd = {ge::FORMAT_ND};
        const std::initializer_list<ge::DataType> conv = {ge::DT_FLOAT16, ge::DT_BF16};
        const std::initializer_list<ge::DataType> state = {ge::DT_FLOAT, ge::DT_BF16};
        this->Input("convstates").ParamType(DYNAMIC).DataTypeList(conv).FormatList(nd);
        this->Input("state").ParamType(DYNAMIC).DataTypeList(state).FormatList(nd);
        this->Input("correction").ParamType(DYNAMIC).DataTypeList({ge::DT_FLOAT}).FormatList(nd);
        this->Input("normalized_key").ParamType(DYNAMIC).DataTypeList({ge::DT_BF16}).FormatList(nd);
        this->Input("decay").ParamType(DYNAMIC).DataTypeList({ge::DT_BF16}).FormatList(nd);
        for (const auto *arg : {"state_indices", "final_state_indices", "state_commit_lens"}) {
            this->Input(arg).ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList(nd);
        }
        for (const auto *arg : {"boundary_state_indices", "boundary_recovery_lens", "boundary_commit_lens"}) {
            this->Input(arg).ParamType(OPTIONAL).DataTypeList({ge::DT_INT32}).FormatList(nd);
        }
        this->Attr("null_block_id").AttrType(REQUIRED).Int();
        this->Attr("align_mode").AttrType(REQUIRED).Bool();
        // Each in-place output must use its corresponding input's dtype.
        this->Output("convstates").ParamType(DYNAMIC).Follow("convstates", FollowType::DTYPE).FormatList(nd);
        this->Output("state").ParamType(DYNAMIC).Follow("state", FollowType::DTYPE).FormatList(nd);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true).DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false).PrecisionReduceFlag(false)
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("opFile.value", "inplace_gdn_recoverssm_commit_compact_fused")
            .ExtendCfgInfo("opInterface.value", "inplace_gdn_recoverssm_commit_compact_fused");
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(InplaceGdnRecoverssmCommitCompactFused);
} // namespace ops
