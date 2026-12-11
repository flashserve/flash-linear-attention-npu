#pragma once

#include <initializer_list>
#include "graph/types.h"
#include "kda_layer_tables.h"

namespace KdaRecoverssm
{
struct InputTypeRule {
    std::initializer_list<ge::DataType> types;
    const char *description;
};

// Ordered like the GE inputs. ACLNN uses the same roles after reordering its public arguments.
inline const InputTypeRule PageTypes[] = {
    {{ge::DT_FLOAT, ge::DT_BF16}, "FP32 or BF16"},
    {{ge::DT_FLOAT}, "FP32"},
    {{ge::DT_FLOAT16, ge::DT_BF16}, "FP16 or BF16"},
    {{ge::DT_BF16}, "BF16"},
    {{ge::DT_BF16}, "BF16"},
};
static_assert(sizeof(PageTypes) / sizeof(PageTypes[0]) == StateIndicesInput);
inline const InputTypeRule RequestType{{ge::DT_INT32}, "INT32"};
} // namespace KdaRecoverssm
