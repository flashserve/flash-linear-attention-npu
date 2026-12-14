// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_common.h"
namespace KdaPrepare::Arch22::Prefix::MaskWords {
// Valid comparison words only. The mask dies after Cast's PIPE_V retirement.
__aicore__ inline bool All(LocalTensor<float> factor,LocalTensor<float> small,
                           uint32_t words,TEventID vs) {
    auto numeric=small;
    Cast(numeric,factor.ReinterpretCast<int32_t>(),RoundMode::CAST_RINT,words);
    PipeBarrier<PIPE_V>();
    Adds(numeric,numeric,1.0F,words);PipeBarrier<PIPE_V>();
    Abs(numeric,numeric,words);PipeBarrier<PIPE_V>();
    ReduceMax(small[128],numeric,factor,words);
    SetFlag<HardEvent::V_S>(vs);WaitFlag<HardEvent::V_S>(vs);
    return small.GetValue(128)==0.0F;
}
}
