// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#ifndef FLA_NPU_DIRECT_STAGE_API_H
#define FLA_NPU_DIRECT_STAGE_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Internal CANN-only boundary. The envelope and arguments array are host memory
// borrowed for this call. Array elements, workspace and tiling are borrowed
// device addresses; workspace includes the CANN system prefix from the tiler.
// All device storage must remain alive until the supplied stream completes.
// No allocation, host/device copy, synchronization or tensor conversion occurs.
typedef struct FlaDirectStage {
    uint32_t struct_size;
    uint32_t block_dim;
    uint64_t tiling_key;
    uint32_t argument_count;
    uint32_t reserved;
    void* const* arguments;
    void* workspace;
    void* tiling;
    void* stream;
} FlaDirectStage;

enum FlaDirectStageStatus {
    FLA_DIRECT_STAGE_SUCCESS = 0,
    FLA_DIRECT_STAGE_INVALID_ARGUMENT = 1,
    FLA_DIRECT_STAGE_UNSUPPORTED = 2
};

// One shared object per stage/key/template/dtype specialization exports this
// same symbol. Its filename identifies the complete specialization; no global
// device, stream or argument pointers are retained by the library.
int FlaDirectLaunchStage(const FlaDirectStage* stage);

#ifdef __cplusplus
}
#endif
#endif
