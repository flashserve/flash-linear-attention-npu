# SPDX-License-Identifier: BSD-3-Clause
"""Regression for replay with INF/NaN mode enabled."""

import unittest

import numpy as np


def replay_case(sign):
    """Return one layer with in-place commits to blocks 1..4."""
    conv = np.zeros((5, 2, 4), dtype=np.float16)
    state = np.ones((5, 1, 128, 128), dtype=np.float32)
    correction = np.ones((5, 1, 2, 128), dtype=np.float32)
    key = np.ones_like(correction)
    decay = np.ones((5, 1, 2), dtype=np.float32)
    inf = sign * np.inf

    # Inject infinity through each operand, then replay a second, finite step.
    state[1, 0, 0, 0] = inf
    state[1, 0, 0, 1] = np.nan
    correction[2, 0, 0, 64] = inf
    state[2, 0, 64, 0] = -inf
    key[3, 0, 0, 127] = inf
    correction[3, 0, 0, 0] = 0
    decay[4, 0, 0] = inf
    state[4, 0, 0, 0] = 0
    correction[:, 0, 1, :] = sign

    expected = np.full_like(state, 2 + sign)
    expected[0] = 1  # Null block.
    expected[1, 0, 0, 0] = inf
    expected[1, 0, 0, 1] = np.nan
    expected[2, 0, 64, :] = inf
    expected[2, 0, 64, 0] = np.nan  # Opposite infinities.
    expected[3, 0, 0, :] = 1 + sign
    expected[3, 0, :, 127] = inf
    expected[3, 0, 0, 127] = np.nan  # Zero correction times infinite key.
    expected[4] = inf
    expected[4, 0, 0, 0] = np.nan  # Zero state times infinite decay.
    return (conv, state, correction, key, decay), expected


class NonfiniteTest(unittest.TestCase):
    def test_replay(self):
        try:
            import torch
            import torch_npu
        except ModuleNotFoundError as exc:
            if exc.name not in ("torch", "torch_npu"):
                raise
            self.skipTest("requires torch and torch_npu")
        if not torch_npu.npu.is_available():
            self.skipTest("requires NPU")
        from fla_npu.ops.ascendc import gdn_recoverssm_commit_compact_fused as commit

        device = torch.device("npu", torch_npu.npu.current_device())
        ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
        lengths = torch.full_like(ids, 2)
        for state_type in (torch.float32, torch.bfloat16):
            types = (torch.float16, state_type, torch.float32, torch.bfloat16, torch.bfloat16)
            for sign in (1, -1):
                with self.subTest(state=state_type, sign=sign):
                    inputs, expected = replay_case(sign)
                    groups = [[torch.from_numpy(x).to(device=device, dtype=t)] for x, t in zip(inputs, types)]
                    commit(*groups, ids, ids, lengths, None, None, None, 0, False)
                    np.testing.assert_array_equal(groups[1][0].cpu().float().numpy(), expected)


if __name__ == "__main__":
    unittest.main()
