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


@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("beta_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("packed", [False, True])
def test_chunk_kda_fwd_prepare(gate_dtype, beta_dtype, packed):
    # HV * number_of_chunks = 32 * 128 selects Prepare -> H -> Finalize.
    torch.manual_seed(42)
    q, k = [(torch.randn(1, 8192, 2, 128) * 0.08).bfloat16().npu() for _ in range(2)]
    v = (torch.randn(1, 8192, 32, 128) * 0.08).bfloat16().npu()
    g = torch.randn(v.shape).to(gate_dtype).npu()
    beta = torch.rand(1, 8192, 32).to(beta_dtype).npu()
    a_log = torch.linspace(-6.0, -2.0, 32).npu()
    bias = (torch.randn(32 * 128) * 0.08).npu()
    kwargs = dict(layout="BSND", cu_seqlens=list(range(0, 8193, 1024)) if packed else None,
                  safe_gate=True, use_gate_in_kernel=True, A_log=a_log, dt_bias=bias,
                  disable_recompute=True)
    args = q, k, v, g, beta, 128 ** -0.5
    expected = ascendc.npu_chunk_kda_fwd(*args, **kwargs)
    actual = torch.ops.ascend_ops.chunk_kda_fwd(*args, **kwargs)
    torch.npu.synchronize()
    # gk, Aqk, Akk, w, u, qg and kg are the exposed Prepare outputs.
    for index in range(2, 9):
        assert torch.isfinite(actual[index]).all().item()
        torch.testing.assert_close(actual[index], expected[index], rtol=0, atol=0)
