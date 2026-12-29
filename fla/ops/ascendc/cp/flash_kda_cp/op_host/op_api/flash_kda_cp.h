// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#ifndef FLA_FLASH_KDA_CP_API_H
#define FLA_FLASH_KDA_CP_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Exactly one session per process. All members use the same topology,
// boundaries and call order. Pointers to topology and boundaries are on host.
typedef struct {
    int32_t world;
    int32_t rank;                 // logical rank
    const int32_t *rankToPe;      // permutation of [0, world)
    const int32_t *hostByPe;      // physical host index of each PE
} FlashKdaCpTopology;

typedef struct {
    int32_t heads;
    int32_t tokens;               // positive local length; compute world * tokens in int64
    int32_t boundaryCount;
    const int64_t *cuSeqlens;     // global, strictly increasing from zero
} FlashKdaCpShape;

typedef enum {
    FLASH_KDA_CP_SCAN = 1,
    FLASH_KDA_CP_DIRECT = 3,
    FLASH_KDA_CP_PAIRED = 4,
    // Value 5 is retired. Keep the remaining route IDs stable.
    FLASH_KDA_CP_COLUMNS = 6,
    FLASH_KDA_CP_ZIGZAG = 7,
    FLASH_KDA_CP_ZIGZAG_C1 = 8,
    FLASH_KDA_CP_SLICE = 9
} FlashKdaCpRoute;

typedef struct {
    int32_t route;
    int32_t localFirst;
    int32_t groups;
    int32_t helpers;              // active auxiliary workspaces on this PE
    uint64_t localBytes;
    uint64_t symmetricBytes;
} FlashKdaCpInfo;

// stream is the current aclrtStream. Bind the device before opening.
// Prepare on shape changes, then reuse for asynchronous forward calls.
// Output belongs to the caller. Close drains the bound stream.
int FlashKdaCpOpen(const FlashKdaCpTopology *topology, const char *endpoint, void *stream);
int FlashKdaCpPrepare(const FlashKdaCpShape *shape, FlashKdaCpInfo *info);
// Contiguous device tensors, batch 1. BF16 Q/K/V/G [1,H,T,128], beta
// [1,H,T], FP32 aLog [H], BF16 output [1,T,H,128]. Safe Gate, QK norm.
int FlashKdaCpForward(const void *q, const void *k, const void *v, const void *g,
                      const void *beta, const void *aLog, void *output);
// Poll completed submissions. After synchronizing the bound stream, check
// before using any outputs. A nonzero asynchronous error requires Close.
int FlashKdaCpCheck(void);

// Optional per-session tensor API policy. Configure before the first bind.
// The cache budget covers optional extra banks only (0 means automatic).
enum FlashKdaCpProtocol {
    FLASH_KDA_CP_AUTO, FLASH_KDA_CP_RELAY, FLASH_KDA_CP_DOUBLING, FLASH_KDA_CP_HIERARCHICAL
};
int FlashKdaCpConfigure(int protocol, int maxCacheMiB);
int FlashKdaCpCapabilities(void);
int FlashKdaCpClose(void);

#ifdef __cplusplus
}
#endif
#endif
