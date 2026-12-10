/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#include "plan.h"
#include "exe_graph/runtime/tiling_context.h"
namespace optiling { ge::graphStatus Tiling4ChunkKdaFwdPrepare(gert::TilingContext *); }
namespace ascend_ops::NativeLaunch {
RawPlan TileKdaFwdPrepare(const Metadata &inputs, const Metadata &outputs,
                      const std::vector<Attribute> &attributes, size_t capacity)
{
    return TileHost("ChunkKdaFwdPrepare", optiling::Tiling4ChunkKdaFwdPrepare, inputs, outputs, attributes, capacity);
}
}
