#include "register/op_def_registry.h"

namespace ops {
class GlmKdaPdVerify : public OpDef {
public:
    explicit GlmKdaPdVerify(const char *name) : OpDef(name)
    {
        for (const char *field : {"qkv", "raw_g", "raw_beta", "output_gate", "conv_taps", "history"}) {
            Input(field).ParamType(REQUIRED).DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND});
        }
        for (const char *field : {"a_log", "dt_bias", "gamma"}) {
            Input(field).ParamType(REQUIRED).DataTypeList({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND});
        }
        Input("checkpoint").ParamType(REQUIRED).DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND});
        for (const char *field : {"starts", "pages", "accepted"}) {
            Input(field).ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});
        }
        Input("correction").ParamType(REQUIRED).DataTypeList({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND});
        for (const char *field : {"key_gate", "decay_cache", "normalized_key"}) {
            Input(field).ParamType(REQUIRED).DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND});
        }
        for (const char *field :
             {"slots", "history_page_stride", "history_row_stride", "state_page_stride", "state_head_stride"}) {
            Attr(field).AttrType(REQUIRED).Int();
        }
        Attr("lower_bound").AttrType(REQUIRED).Float();
        Attr("norm_eps").AttrType(REQUIRED).Float();
        Output("gated").ParamType(REQUIRED).DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND});
        AICore().AddConfig("ascend910b");
        AICore().AddConfig("ascend910_93");
    }
};
OP_ADD(GlmKdaPdVerify);
} // namespace ops
