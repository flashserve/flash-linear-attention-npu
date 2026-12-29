/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#pragma once

#include <cstdint>
#include <register/tilingdata_base.h>

namespace optiling {

// Must stay field-for-field identical to op_kernel/arch22/flash_gdn_grad_struct.h.
BEGIN_TILING_DATA_DEF(FlashGdnGradTilingData)
TILING_DATA_FIELD_DEF(uint64_t, batchSize);
TILING_DATA_FIELD_DEF(uint64_t, seqLen);
TILING_DATA_FIELD_DEF(uint64_t, numSeqs);
TILING_DATA_FIELD_DEF(uint64_t, hk);
TILING_DATA_FIELD_DEF(uint64_t, hv);
TILING_DATA_FIELD_DEF(uint64_t, groupSize);
TILING_DATA_FIELD_DEF(uint64_t, dimK);
TILING_DATA_FIELD_DEF(uint64_t, dimV);
TILING_DATA_FIELD_DEF(uint64_t, layoutCode);      // 0=TND, 1=BSND, 2=BNSD
TILING_DATA_FIELD_DEF(uint64_t, flags);           // bitmask of runtime switches & optional inputs
TILING_DATA_FIELD_DEF(uint64_t, scaleBits);       // float bits
TILING_DATA_FIELD_DEF(uint64_t, blockDim);
TILING_DATA_FIELD_DEF(uint64_t, workCount);       // numSeqs * hk
TILING_DATA_FIELD_DEF(uint64_t, segChunks);       // active window chunks per segment (<= 64)
TILING_DATA_FIELD_DEF(uint64_t, maxCkpt);         // max checkpoints per core
TILING_DATA_FIELD_DEF(uint64_t, coreStrideBytes); // per-core GM workspace bytes
TILING_DATA_FIELD_DEF(uint64_t, globalRedOffset); // byte offset to deterministic dA_log/dBias reduce buffer
TILING_DATA_FIELD_DEF(uint64_t, ckptBytes);       // byte size of ws_ckpt_S per core
TILING_DATA_FIELD_DEF(uint64_t, winSBytes);       // byte size of ws_win_S per core
TILING_DATA_FIELD_DEF(uint64_t, winRBytes);       // byte size of ws_win_R per core
TILING_DATA_FIELD_DEF(uint64_t, winABytes);       // byte size of ws_win_A per core
TILING_DATA_FIELD_DEF(uint64_t, winMetaBytes);    // byte size of ws_win_meta per core
// Non-contiguous view metadata for q, k, v: (offset, batchStride, tokenStride, headStride, dimStride)
TILING_DATA_FIELD_DEF(uint64_t, qOffset);
TILING_DATA_FIELD_DEF(uint64_t, qBatchStride);
TILING_DATA_FIELD_DEF(uint64_t, qTokenStride);
TILING_DATA_FIELD_DEF(uint64_t, qHeadStride);
TILING_DATA_FIELD_DEF(uint64_t, qDimStride);
TILING_DATA_FIELD_DEF(uint64_t, kOffset);
TILING_DATA_FIELD_DEF(uint64_t, kBatchStride);
TILING_DATA_FIELD_DEF(uint64_t, kTokenStride);
TILING_DATA_FIELD_DEF(uint64_t, kHeadStride);
TILING_DATA_FIELD_DEF(uint64_t, kDimStride);
TILING_DATA_FIELD_DEF(uint64_t, vOffset);
TILING_DATA_FIELD_DEF(uint64_t, vBatchStride);
TILING_DATA_FIELD_DEF(uint64_t, vTokenStride);
TILING_DATA_FIELD_DEF(uint64_t, vHeadStride);
TILING_DATA_FIELD_DEF(uint64_t, vDimStride);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FlashGdnGrad, FlashGdnGradTilingData)

struct FlashGdnGradCompileInfo {};

} // namespace optiling
