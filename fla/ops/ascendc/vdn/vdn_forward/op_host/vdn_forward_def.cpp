// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <vector>
#include "register/op_def_registry.h"

namespace ops {
class VdnForward : public OpDef {
public:
    explicit VdnForward(const char *name) : OpDef(name)
    {
        // Each projection input independently accepts BF16 or FP32. Tiling records
        // the actual dtypes. ACLNN selects a signature for each combination.
        constexpr const char *projectionInputs[] = {"frame_mean", "down_weight", "up_weight", "dt_bias", "a_log"};
        constexpr size_t inputCount = sizeof(projectionInputs) / sizeof(projectionInputs[0]);
        constexpr size_t combinations = size_t{1} << inputCount;
        const std::vector<ge::DataType> bf16(combinations, ge::DT_BF16);
        const std::vector<ge::DataType> int64Types(combinations, ge::DT_INT64);
        const std::vector<ge::Format> nd(combinations, ge::FORMAT_ND);

        for (const char *input : {"q", "k", "v"}) {
            this->Input(input).ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd).IgnoreContiguous();
        }
        this->Input("beta").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Input("bounds").ParamType(REQUIRED).DataType(int64Types).Format(nd).UnknownShapeFormat(nd);
        for (size_t i = 0; i < inputCount; ++i) {
            auto types = bf16;
            for (size_t mask = 0; mask < combinations; ++mask) {
                if ((mask & (size_t{1} << i)) != 0) {
                    types[mask] = ge::DT_FLOAT;
                }
            }
            this->Input(projectionInputs[i]).ParamType(REQUIRED).DataType(types).Format(nd).UnknownShapeFormat(nd);
        }
        for (const char *input : {"text_k", "text_v", "text_beta"}) {
            this->Input(input).ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd).IgnoreContiguous();
        }
        for (const char *input : {"k_spatial", "k_temporal", "v_spatial", "v_temporal"}) {
            this->Input(input).ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        }
        this->Output("out").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Attr("grid_h").AttrType(OPTIONAL).Int(0);
        this->Attr("grid_w").AttrType(OPTIONAL).Int(0);
        this->Attr("frame_tile").AttrType(OPTIONAL).Int(0);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("softsync.flag", "true");
        this->AICore().AddConfig("ascend910b", config);
    }
};

OP_ADD(VdnForward);
} // namespace ops
