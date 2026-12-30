"""Installed wheel + OPP regression. Run in an environment with torch_npu."""
import unittest

import numpy as np
import torch
import torch_npu

from fla_npu.ops.ascendc import gdn_recoverssm_commit_compact_fused as commit
from reference import metrics, reference, unpack


def storage(tensor):
    data = tensor.detach().cpu()
    if data.dtype in (torch.float16, torch.bfloat16):
        return data.view(torch.uint16).numpy()
    return data.numpy()


class InstalledTest(unittest.TestCase):
    def test_commit(self):
        for state_type in (torch.float32, torch.bfloat16):
            for conv_type in (torch.float16, torch.bfloat16):
                for align in (False, True):
                    with self.subTest(state=state_type, conv=conv_type, align=align):
                        self.check_case(state_type, conv_type, align)

    def check_case(self, state_type, conv_type, align):
        device = torch.device("npu", torch_npu.npu.current_device())
        torch.manual_seed(0)
        layers = 2 if align else 1
        heads = 3 if align else 48
        specs = [((10, 8, 6), conv_type), ((10, heads, 128, 128), state_type),
                 ((10, heads, 4, 128), torch.float32), ((10, heads, 4, 128), torch.bfloat16),
                 ((10, heads, 4), torch.bfloat16)]
        groups = [[torch.randn(shape).to(device=device, dtype=dtype) for _ in range(layers)]
                  for shape, dtype in specs]
        pages = [np.stack([storage(x) for x in group]) for group in groups]
        plan = ([2, 5, 7], [3, 5, 8] if align else [2, 5, 7], [4, 4, 3],
                [2, 5, 0] if align else None, [2, 4, 0] if align else None,
                [2, 4, 0] if align else None)
        vectors = [None if v is None else torch.tensor(v, device=device, dtype=torch.int32) for v in plan]
        versions = [x._version for group in groups[:2] for x in group]
        # A rejected state descriptor must leave the in-place inputs usable for a valid retry.
        bad_state = groups[1].copy()
        bad_state[-1] = bad_state[-1][:, :, :127, :].contiguous()
        before = storage(bad_state[-1]).copy()
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "(?s)561002.*state.*127.*128"):
                commit(groups[0], bad_state, *groups[2:], *vectors, 0, align)
        np.testing.assert_array_equal(storage(bad_state[-1]), before)
        for group, initial in zip(groups[:2], pages[:2]):
            np.testing.assert_array_equal(np.stack([storage(x) for x in group]), initial)
        self.assertEqual([x._version for group in groups[:2] for x in group], versions)
        self.assertIsNone(commit(*groups, *vectors, 0, align))
        self.assertEqual([x._version for group in groups[:2] for x in group], [v + 1 for v in versions])
        expected, same = reference(pages, plan, 0, align)
        _, golden = reference(pages, plan, 0, align, high=True)
        actual = unpack(np.stack([storage(x) for x in groups[1]]))
        np.testing.assert_array_equal(np.stack([storage(x) for x in groups[0]]), expected)
        active = sorted(set(plan[1]) | ({2} if align else set()))
        idle = sorted(set(range(10)) - set(active))
        np.testing.assert_array_equal(actual[:, idle], unpack(pages[1])[:, idle])
        ratios = metrics(actual[:, active], golden[:, active], same[:, active], state_type == torch.bfloat16)
        self.assertTrue(np.all(ratios <= [10, 2, 2, 2]), ratios)
        # Both invalid plans must be rejected by the native call before mutation.
        versions = [x._version for group in groups[:2] for x in group]
        with self.assertRaisesRegex(ValueError, "161002"):
            commit(*groups, vectors[0].long(), *vectors[1:], 0, align)
        # Repeating the same failed query must not hit a cached executor.
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "(?s)561002.*null_block_id"):
                commit(*groups, *vectors, 2**31, align)
        empty = [x[:0] if x is not None else None for x in vectors]
        self.assertIsNone(commit(*groups, *empty, 0, align))
        with self.assertRaisesRegex(ValueError, "161002"):
            commit(*groups, empty[0].long(), *empty[1:], 0, align)
        self.assertEqual([x._version for group in groups[:2] for x in group], versions)


if __name__ == "__main__":
    unittest.main()
