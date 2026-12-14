#include "register/op_def_registry.h"

namespace ops {
class GlmKdaVerifyFused : public OpDef {
public:
    explicit GlmKdaVerifyFused(const char *name) : OpDef(name)
    {
        for (auto field : {"qkv", "raw_gate", "output_gate", "merged"}) {
            this->Input(field).ParamType(REQUIRED).DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND});
        }
        for (auto field : {"a_log", "bias", "gamma"}) {
            this->Input(field).ParamType(REQUIRED).DataTypeList({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND});
        }
        this->Input("checkpoint").ParamType(REQUIRED).DataTypeList({ge::DT_BF16, ge::DT_FLOAT}).FormatList({ge::FORMAT_ND});
        for (auto field : {"starts", "pages"}) {
            this->Input(field).ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});
        }
        this->Input("correction").ParamType(REQUIRED).DataTypeList({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND}).IgnoreContiguous();
        for (auto field : {"key_gate", "decay_cache", "normalized_key"}) {
            this->Input(field).ParamType(REQUIRED).DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND}).IgnoreContiguous();
        }
        this->Attr("lower_bound").AttrType(REQUIRED).Float();
        this->Attr("norm_eps").AttrType(REQUIRED).Float();
        this->Output("gated").ParamType(REQUIRED).DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND});
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};
OP_ADD(GlmKdaVerifyFused);
}
