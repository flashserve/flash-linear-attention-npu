#include "register/op_def_registry.h"

namespace ops {
class MegaKdaVerifyCore : public OpDef {
public:
    explicit MegaKdaVerifyCore(const char *name) : OpDef(name)
    {
        for (auto field : {"q", "k", "decay", "beta"}) {
            this->Input(field).ParamType(REQUIRED).DataTypeList({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND});
        }
        this->Input("v").ParamType(REQUIRED).DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND});
        this->Input("state").ParamType(REQUIRED).DataTypeList({ge::DT_BF16, ge::DT_FLOAT}).FormatList({ge::FORMAT_ND});
        for (auto field : {"starts", "pages"}) {
            this->Input(field).ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});
        }
        this->Output("correction").ParamType(REQUIRED).DataTypeList({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND});
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};
OP_ADD(MegaKdaVerifyCore);
}
