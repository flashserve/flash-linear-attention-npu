// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <vector>
#include "register/op_def_registry.h"

namespace ops {

class VdnForward : public OpDef {
public:
    explicit VdnForward(const char *name) : OpDef(name)
    {
        // 五个投影输入的类型彼此独立。每一列对应一个完整的 ACLNN 类型组合。
        constexpr size_t SIGNATURE_COUNT = 32;
        constexpr auto BF16 = ge::DT_BF16;
        constexpr auto FP32 = ge::DT_FLOAT;
        const std::vector<ge::DataType> bf16Types(SIGNATURE_COUNT, BF16);
        const std::vector<ge::DataType> int64Types(SIGNATURE_COUNT, ge::DT_INT64);
        const std::vector<ge::Format> formats(SIGNATURE_COUNT, ge::FORMAT_ND);
        const std::vector<ge::DataType> frameMeanTypes = {
            BF16, FP32, BF16, FP32, BF16, FP32, BF16, FP32, BF16, FP32, BF16, FP32, BF16, FP32, BF16, FP32,
            BF16, FP32, BF16, FP32, BF16, FP32, BF16, FP32, BF16, FP32, BF16, FP32, BF16, FP32, BF16, FP32,
        };
        const std::vector<ge::DataType> downWeightTypes = {
            BF16, BF16, FP32, FP32, BF16, BF16, FP32, FP32, BF16, BF16, FP32, FP32, BF16, BF16, FP32, FP32,
            BF16, BF16, FP32, FP32, BF16, BF16, FP32, FP32, BF16, BF16, FP32, FP32, BF16, BF16, FP32, FP32,
        };
        const std::vector<ge::DataType> upWeightTypes = {
            BF16, BF16, BF16, BF16, FP32, FP32, FP32, FP32, BF16, BF16, BF16, BF16, FP32, FP32, FP32, FP32,
            BF16, BF16, BF16, BF16, FP32, FP32, FP32, FP32, BF16, BF16, BF16, BF16, FP32, FP32, FP32, FP32,
        };
        const std::vector<ge::DataType> dtBiasTypes = {
            BF16, BF16, BF16, BF16, BF16, BF16, BF16, BF16, FP32, FP32, FP32, FP32, FP32, FP32, FP32, FP32,
            BF16, BF16, BF16, BF16, BF16, BF16, BF16, BF16, FP32, FP32, FP32, FP32, FP32, FP32, FP32, FP32,
        };
        const std::vector<ge::DataType> aLogTypes = {
            BF16, BF16, BF16, BF16, BF16, BF16, BF16, BF16, BF16, BF16, BF16, BF16, BF16, BF16, BF16, BF16,
            FP32, FP32, FP32, FP32, FP32, FP32, FP32, FP32, FP32, FP32, FP32, FP32, FP32, FP32, FP32, FP32,
        };

        this->Input("q")
            .ParamType(REQUIRED).DataType(bf16Types).Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("k")
            .ParamType(REQUIRED).DataType(bf16Types).Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("v")
            .ParamType(REQUIRED).DataType(bf16Types).Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("beta")
            .ParamType(REQUIRED).DataType(bf16Types).Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("bounds")
            .ParamType(REQUIRED).DataType(int64Types).Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("frame_mean")
            .ParamType(REQUIRED).DataType(frameMeanTypes).Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("down_weight")
            .ParamType(REQUIRED).DataType(downWeightTypes).Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("up_weight")
            .ParamType(REQUIRED).DataType(upWeightTypes).Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("dt_bias")
            .ParamType(REQUIRED).DataType(dtBiasTypes).Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("a_log")
            .ParamType(REQUIRED).DataType(aLogTypes).Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("text_k")
            .ParamType(OPTIONAL).DataType(bf16Types).Format(formats)
            .UnknownShapeFormat(formats).IgnoreContiguous();
        this->Input("text_v")
            .ParamType(OPTIONAL).DataType(bf16Types).Format(formats)
            .UnknownShapeFormat(formats).IgnoreContiguous();
        this->Input("text_beta")
            .ParamType(OPTIONAL).DataType(bf16Types).Format(formats)
            .UnknownShapeFormat(formats).IgnoreContiguous();
        this->Input("k_spatial")
            .ParamType(OPTIONAL).DataType(bf16Types).Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("k_temporal")
            .ParamType(OPTIONAL).DataType(bf16Types).Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("v_spatial")
            .ParamType(OPTIONAL).DataType(bf16Types).Format(formats)
            .UnknownShapeFormat(formats);
        this->Input("v_temporal")
            .ParamType(OPTIONAL).DataType(bf16Types).Format(formats)
            .UnknownShapeFormat(formats);

        this->Output("out")
            .ParamType(REQUIRED).DataType(bf16Types).Format(formats)
            .UnknownShapeFormat(formats);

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
        this->AICore().AddConfig("ascend910_93", config);
    }
};

OP_ADD(VdnForward);

} // namespace ops
