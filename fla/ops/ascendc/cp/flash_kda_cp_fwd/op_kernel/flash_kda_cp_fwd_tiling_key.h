// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

namespace KcpShmem {

ASCENDC_TPL_ARGS_DECL(FlashKdaCpFwd, ASCENDC_TPL_BOOL_DECL(CONTIGUOUS_HEAD_MAJOR, 0, 1));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(CONTIGUOUS_HEAD_MAJOR, 0, 1)));

#if !defined(ASCENDC_TPL_KERNEL) && !defined(ASCENDC_TPL_PRE)
inline uint64_t EncodeForwardTilingKey(bool contiguousHeadMajor)
{
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(contiguousHeadMajor));
}
#endif

} // namespace KcpShmem
