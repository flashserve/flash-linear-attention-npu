// GE input order and type constraints shared by registration, shape inference and tiling.

#pragma once

#include <cstddef>
#include <initializer_list>
#include <string>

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

inline const InputTypeRule PageTypes[] = {
    {{ge::DT_FLOAT, ge::DT_BF16}, "FP32 or BF16"},
    {{ge::DT_FLOAT}, "FP32"},
    {{ge::DT_FLOAT16, ge::DT_BF16}, "FP16 or BF16"},
    {{ge::DT_BF16}, "BF16"},
    {{ge::DT_BF16}, "BF16"},
};
static_assert(sizeof(PageTypes) / sizeof(PageTypes[0]) == StateIndicesInput);
inline const InputTypeRule RequestType{{ge::DT_INT32}, "INT32"};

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
