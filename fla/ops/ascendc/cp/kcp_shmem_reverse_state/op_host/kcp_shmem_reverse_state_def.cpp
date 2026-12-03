// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "register/op_def_registry.h"

namespace ops {
class KcpShmemReverseState : public OpDef {
public:
    explicit KcpShmemReverseState(const char* name) : OpDef(name)
    {
        const std::vector<ge::Format> nd(4, ge::FORMAT_ND);
        const std::vector<ge::DataType> math(4, ge::DT_BF16);
        const std::vector<ge::DataType> fp32(4, ge::DT_FLOAT);
        const std::vector<ge::DataType> gate{ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT};
        const std::vector<ge::DataType> beta{ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT};
        this->Input("comm_context").ParamType(REQUIRED).DataType(std::vector<ge::DataType>(4, ge::DT_INT64)).Format(nd);
        this->Input("aqk").ParamType(REQUIRED).DataType(math).Format(nd);
        for (const auto* input : {"qg", "kg", "w"}) {
            this->Input(input).ParamType(OPTIONAL).DataType(math).Format(nd);
        }
        this->Input("d_output").ParamType(REQUIRED).DataType(math).Format(nd);
        this->Input("akk").ParamType(REQUIRED).DataType(math).Format(nd);
        this->Input("gk").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Input("beta_eff").ParamType(REQUIRED).DataType(fp32).Format(nd);
        this->Input("local_cu_seqlens").ParamType(REQUIRED).DataType(std::vector<ge::DataType>(4, ge::DT_INT32)).Format(nd);
        this->Input("value").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Input("gate").ParamType(OPTIONAL).DataType(gate).Format(nd);
        this->Input("beta").ParamType(OPTIONAL).DataType(beta).Format(nd);
        this->Input("q_hat").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Input("k_hat").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Input("q_rstd").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Input("k_rstd").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Input("a_log").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Input("bias").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Input("h").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Input("v_new").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Input("h0").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Output("d_entry").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Output("d_value").ParamType(REQUIRED).DataType(math).Format(nd);
        this->Output("d_query").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Output("d_key").ParamType(OPTIONAL).DataType(math).Format(nd);
        this->Output("d_gate").ParamType(OPTIONAL).DataType(gate).Format(nd);
        this->Output("d_beta").ParamType(OPTIONAL).DataType(beta).Format(nd);
        this->Output("d_alpha").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Output("d_bias").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Attr("pre_num_ranks").AttrType(REQUIRED).Int(0);
        this->Attr("post_num_ranks").AttrType(REQUIRED).Int(0);
        this->Attr("exchange").AttrType(REQUIRED).Bool(false);
        this->Attr("epoch").AttrType(REQUIRED).Int(0);
        this->Attr("scale").AttrType(REQUIRED).Float(0.0f);
        this->Attr("lower_bound").AttrType(REQUIRED).Float(-5.0f);
        this->AICore().AddConfig("ascend950");
    }
};
OP_ADD(KcpShmemReverseState);
} // namespace ops
