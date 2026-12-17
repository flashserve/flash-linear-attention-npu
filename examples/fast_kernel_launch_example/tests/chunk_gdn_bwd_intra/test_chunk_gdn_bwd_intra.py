# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.

import pytest
import torch


@pytest.mark.parametrize("ratio", [1, 3, 4, 5, 16])
@pytest.mark.parametrize("gate_dtype,beta_dtype", [
    (torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16),
])
def test_chunk_gdn_bwd_intra(gdn_inputs, ratio, gate_dtype, beta_dtype):
    rand, compare = gdn_inputs
    heads = 2 * ratio
    compare("chunk_gdn_bwd_intra", rand(1, 2, 129, 128), rand(1, 2, 129, 128),
            rand(1, heads, 129, 128), rand(1, heads, 129, dtype=gate_dtype),
            rand(1, heads, 129, dtype=beta_dtype), rand(1, heads, 129, 64),
            rand(1, heads, 129, 128), 128 ** -0.5, 64, cu_seqlens=[0, 64, 64, 129],
            chunk_indices=[0, 0, 2, 0, 2, 1], use_exp2=ratio % 2 == 1)
