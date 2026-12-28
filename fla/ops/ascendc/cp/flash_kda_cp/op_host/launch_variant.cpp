// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Compile each device specialization independently, then link a single session library.
#include "acl/acl.h"
#include "../op_kernel/c3.h"
#ifdef FLA_CP_ZIGZAG
#include "../op_kernel/zigzag.h"
#endif
#ifdef FLA_CP_SLICE
#include "../op_kernel/slice.h"
#endif
#include "launch_variant.h"

namespace FlashKdaCp {
template void LaunchVariant<FLASH_KDA_CP_VARIANT, FLASH_KDA_CP_ASSISTED,
                            FLASH_KDA_CP_MULTI_ROOT, FLASH_KDA_CP_RAGGED>(
    const ForwardArgs &);
} // namespace FlashKdaCp
