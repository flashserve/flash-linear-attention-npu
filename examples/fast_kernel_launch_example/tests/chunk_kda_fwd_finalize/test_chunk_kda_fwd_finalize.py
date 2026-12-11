#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Tianjin University, Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ascend_ops  # noqa: F401
import pytest
import torch
import torch_npu  # noqa: F401

from fla_npu.ops import ascendc


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("state_v_first", [False, True])
def test_chunk_kda_fwd_finalize(packed, state_v_first):
    # HV * number_of_chunks = 4096 selects the composed KDA call path.
    torch.manual_seed(42)
    q, k = [(torch.randn(1, 8192, 2, 128) * 0.08).bfloat16().npu() for _ in range(2)]
    v = (torch.randn(1, 8192, 32, 128) * 0.08).bfloat16().npu()
    g = -(torch.rand(v.shape) * 0.01).npu()
    beta = torch.rand(1, 8192, 32).npu()
    if packed:
        q, k, v, g, beta = [value.squeeze(0) for value in (q, k, v, g, beta)]
    kwargs = dict(layout="TND" if packed else "BSND",
                  cu_seqlens=list(range(0, 8193, 1024)) if packed else None,
                  disable_recompute=True, state_v_first=state_v_first)
    args = q, k, v, g, beta, 128 ** -0.5
    expected = ascendc.npu_chunk_kda_fwd(*args, **kwargs)[0]
    actual = torch.ops.ascend_ops.chunk_kda_fwd(*args, **kwargs)[0]
    torch.npu.synchronize()
    assert torch.isfinite(actual).all().item()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
