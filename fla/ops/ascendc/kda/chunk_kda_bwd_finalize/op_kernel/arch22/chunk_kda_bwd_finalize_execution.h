#ifndef CHUNK_KDA_BWD_FINALIZE_EXECUTION_H
#define CHUNK_KDA_BWD_FINALIZE_EXECUTION_H
#include "kernel_operator.h"
#include "chunk_kda_bwd_finalize_common.h"
namespace KDA::Arch22 {
__aicore__ inline const GvaExecution *GetGvaExecution(const FinalizeTilingData &) { return nullptr; }
__aicore__ inline const GvaExecution *GetGvaExecution(const GvaTaskTilingData &t) { return &t.execution; }
}
#endif
