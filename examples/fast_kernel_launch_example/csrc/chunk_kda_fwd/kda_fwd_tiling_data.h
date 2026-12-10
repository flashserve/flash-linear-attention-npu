/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#pragma once
#include <cstdint>
struct alignas(8) ChunkKdaFwdTilingData {
#define TILING_DATA_FIELD_DEF(Type, name) Type name
#include "fla/ops/ascendc/kda/chunk_kda_fwd/op_host/chunk_kda_fwd_tiling_fields.def"
#undef TILING_DATA_FIELD_DEF
};
