// 集中定义算子注册、tiling 和 ACLNN 校验共用的 GE 输入顺序和数据类型约束。

#pragma once

#include <cstddef>
#include <initializer_list>
#include <string>

#include "aclnn/aclnn_base.h"
#include "graph/types.h"

namespace KdaRecoverssm
{
enum InputIndex : size_t {
    StateRefInput,
    CorrectionRefInput,
    ConvRefInput,
    KeyInput,
    DecayInput,
    StateIndicesInput,
    CommitLensInput,
    FinalIndicesInput,
    StateLensInput,
    BoundaryCommitInput,
    BoundaryIndicesInput,
    BoundaryLensInput,
    InputCount
};

struct InputTypeRule {
    std::initializer_list<ge::DataType> types;
    const char *description;
};

// 规则按 GE 输入顺序排列，ACLNN 将公开参数重排后复用同一套规则。
inline const InputTypeRule PageTypes[] = {
    {{ge::DT_FLOAT, ge::DT_BF16}, "FP32 or BF16"},
    {{ge::DT_FLOAT}, "FP32"},
    {{ge::DT_FLOAT16, ge::DT_BF16}, "FP16 or BF16"},
    {{ge::DT_BF16}, "BF16"},
    {{ge::DT_BF16}, "BF16"},
};
static_assert(sizeof(PageTypes) / sizeof(PageTypes[0]) == StateIndicesInput);
inline const InputTypeRule RequestType{{ge::DT_INT32}, "INT32"};

// 将 GE 或 ACLNN 的张量形状格式化为结构化报错所需的文本。
template <typename Shape> std::string ActualShape(const Shape &shape)
{
    std::string result = "[";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (i) {
            result += ",";
        }
        result += std::to_string(shape.GetDim(i));
    }
    return result + "]";
}
} // 命名空间 KdaRecoverssm

namespace l0op
{
// 声明内部下发入口，按 GE 顺序接收已经校验的请求向量。
aclnnStatus KdaRecoverssmCommitCompactFused(
    const aclTensorList *state, const aclTensorList *correction, const aclTensorList *conv,
    const aclTensorList *key, const aclTensorList *decay, const aclTensor *const *requests, bool alignMode,
    int64_t nullBlockId, aclOpExecutor *executor);
} // 命名空间 l0op
