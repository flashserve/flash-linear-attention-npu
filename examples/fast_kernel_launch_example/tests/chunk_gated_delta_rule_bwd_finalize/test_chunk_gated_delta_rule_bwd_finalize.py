# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.

import pytest
import torch


@pytest.mark.parametrize("ratio", [1, 2, 5, 16])
@pytest.mark.parametrize("norm,sigmoid", [(False, True), (True, False)])
def test_chunk_gated_delta_rule_bwd_finalize(gdn_inputs, ratio, norm, sigmoid):
    rand, compare = gdn_inputs
    gate_dtype = torch.bfloat16 if sigmoid else torch.float32
    q, k = (rand(1, 1, 129, 128) for _ in range(2))
    v, v_new, d_o, du = (rand(1, ratio, 129, 128) for _ in range(4))
    g, beta = (rand(1, ratio, 129, dtype=gate_dtype) for _ in range(2))
    h, dh = (rand(1, 3, ratio, 128, 128) for _ in range(2))
    compare("chunk_gated_delta_rule_bwd_finalize", q, k, v, v_new, d_o, du, g, beta, h, dh,
            rand(1, ratio, 129, 64), cu_seqlens=[0, 64, 129], chunk_indices=[1, 1, 0, 0, 1, 0],
            q_rstd=rand(1, 1, 129, dtype=torch.float32) if norm else None,
            k_rstd=rand(1, 1, 129, dtype=torch.float32) if norm else None,
            beta_raw=rand(*beta.shape, dtype=gate_dtype) if sigmoid else None,
            use_qk_l2_norm_in_kernel=norm, use_beta_sigmoid_in_kernel=sigmoid,
            state_v_first=norm, use_exp2=sigmoid)
