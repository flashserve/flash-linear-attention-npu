# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.

import pytest
import torch


@pytest.mark.parametrize("key_gate", [False, True])
@pytest.mark.parametrize("exp2", [False, True])
@pytest.mark.parametrize("state_dtype", [None, torch.bfloat16, torch.float32])
def test_chunk_fwd_h(gdn_inputs, key_gate, exp2, state_dtype):
    rand, compare = gdn_inputs
    k = rand(1, 4 if key_gate else 2, 131, 128)
    w, u = rand(1, 4, 131, 128), rand(1, 4, 131, 128)
    gate_dtype = torch.bfloat16 if exp2 else torch.float32
    gate = ({"gk": rand(*w.shape, dtype=gate_dtype)} if key_gate
            else {"g": rand(1, 4, 131, dtype=gate_dtype)})
    initial = rand(3, 4, 128, 128, dtype=state_dtype) if state_dtype else None
    compare("chunk_fwd_h", k, w, u, **gate, initial_state=initial,
            output_final_state=exp2, use_exp2=exp2, state_v_first=key_gate,
            cu_seqlens=[0, 1, 66, 131])


def test_chunk_fwd_h_one_token_many_heads(gdn_inputs):
    rand, compare = gdn_inputs
    compare("chunk_fwd_h", rand(1, 8, 1, 128), rand(1, 56, 1, 128), rand(1, 56, 1, 128),
            g=rand(1, 56, 1), initial_state=rand(1, 56, 128, 128, dtype=torch.float32),
            output_final_state=True, use_exp2=True, state_v_first=True)
