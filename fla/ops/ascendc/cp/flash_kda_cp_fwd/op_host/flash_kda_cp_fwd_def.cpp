// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "register/op_def_registry.h"
#include <initializer_list>

namespace ops {
class FlashKdaCpFwd : public OpDef {
public:
    explicit FlashKdaCpFwd(const char* name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> math{ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16};
        const std::initializer_list<ge::DataType> fp32{ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
        const std::initializer_list<ge::DataType> boundaries{ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};
        const std::initializer_list<ge::DataType> session{ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64};
        const std::initializer_list<ge::DataType> gateTypes{ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16};
        const std::initializer_list<ge::DataType> betaTypes{ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16};
        const std::initializer_list<ge::Format> nd{ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

        this->Input("comm_context").ParamType(REQUIRED).DataType(session).Format(nd);
        this->Input("q").ParamType(REQUIRED).DataType(math).Format(nd).IgnoreContiguous();
        this->Input("k").ParamType(REQUIRED).DataType(math).Format(nd).IgnoreContiguous();
        this->Input("v").ParamType(REQUIRED).DataType(math).Format(nd).IgnoreContiguous();
        this->Input("gate").ParamType(REQUIRED).DataType(gateTypes).Format(nd).IgnoreContiguous();
        this->Input("beta").ParamType(REQUIRED).DataType(betaTypes).Format(nd).IgnoreContiguous();
        this->Input("a_log").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Input("bias").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Input("local_cu_seqlens").ParamType(REQUIRED).DataType(boundaries).Format(nd);
        this->Output("output").ParamType(REQUIRED).DataType(math).Format(nd);
        this->Output("final_state").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Output("h0").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Output("aqk").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Output("akk").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Output("gk").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Output("w").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Output("qg").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Output("kg").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Output("v_new").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Output("h").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Output("q_hat").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Output("k_hat").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Output("q_rstd").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Output("k_rstd").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Output("beta_eff").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Attr("save_final").AttrType(REQUIRED).Bool(false);
        this->Attr("epoch").AttrType(REQUIRED).Int();
        this->Attr("query_scale").AttrType(REQUIRED).Float(0.08838834764831845f);
        this->Attr("gate_lower_bound").AttrType(REQUIRED).Float(0.0f);
        this->Attr("input_layout").AttrType(REQUIRED).Int(0);
        this->Attr("pre_num_ranks").AttrType(REQUIRED).Int(0);
        this->Attr("post_num_ranks").AttrType(REQUIRED).Int(0);
        this->Attr("exchange_mode").AttrType(REQUIRED).Int(0);
        this->Attr("save_training").AttrType(REQUIRED).Bool(false);
        this->Attr("disable_recompute").AttrType(REQUIRED).Bool(false);
        this->Attr("saved_chunks").AttrType(REQUIRED).Int(0);
        this->Attr("state_v_first").AttrType(REQUIRED).Bool(false);
        this->Attr("safe_gate").AttrType(REQUIRED).Bool(false);
        this->Attr("use_gate_in_kernel").AttrType(REQUIRED).Bool(false);
        this->Attr("use_qk_l2norm_in_kernel").AttrType(REQUIRED).Bool(false);
        this->Attr("use_beta_sigmoid_in_kernel").AttrType(REQUIRED).Bool(false);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend950");
    }
};
OP_ADD(FlashKdaCpFwd);
} // namespace ops
