/** Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause */
#pragma once
// GDN2 vector math and GM relay contract are shared across generations.
// On DAV_C310, CANN basic vector APIs lower to MicroAPI VF implementations.
#include "../arch22/chunk_gdn2_fwd_prepare_vec.h"
namespace Gdn2Prepare::Arch35 {
template <typename GateT, typename BetaT, typename CompilePolicy>
using ChunkGdn2FwdPrepareVec = Arch22::ChunkGdn2FwdPrepareVec<GateT, BetaT, CompilePolicy>;
}
