// Internal bridge to the production Host tilers; no PyTorch C++ ABI.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t present;
    int32_t dtype;
    uint32_t rank;
    uint32_t reserved;
    int64_t shape[8];
    const void *host_values; // Only Host sequence metadata, never a device pointer.
} FlaDirectTensorDesc;

typedef struct {
    const char *name;
    uint32_t kind; // 0: int64, 1: bool, 2: float, 3: double, 4: string, 5: int64[].
    uint32_t count;
    int64_t integer;
    double real;
    const void *data;
} FlaDirectAttr;

typedef struct {
    uint32_t block_dim;
    uint32_t npu_arch;
    uint64_t tiling_key;
    uint64_t workspace_bytes;
    uint64_t tiling_bytes;
} FlaDirectTilingInfo;

// Copies the serialized tiling into caller-owned Host memory. Does not enqueue
// device work. All input pointers are borrowed only for the duration of the call.
int FlaDirectTile(const char *library, const char *op,
                  const FlaDirectTensorDesc *inputs, uint32_t input_count,
                  const FlaDirectTensorDesc *outputs, uint32_t output_count,
                  const FlaDirectAttr *attrs, uint32_t attr_count,
                  void *tiling, uint64_t capacity, FlaDirectTilingInfo *info);
const char *FlaDirectTilingLastError(void);
uint32_t FlaDirectCurrentArch(void);

#ifdef __cplusplus
}
#endif
