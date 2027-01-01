# SPDX-License-Identifier: BSD-3-Clause
"""Check the A3 session estimator without allocating an NPU session."""
import unittest

from fla_npu.cp import estimate_flash_kda_cp_memory_bytes


class TestSessionStorage(unittest.TestCase):
    def test_checkpoint_estimate(self):
        kw = dict(world_size=4, num_heads=4, qk_heads=2, max_tokens_per_rank=130,
                  num_segments=2, num_chunks=4, partition_layout="zigzag")
        estimate = estimate_flash_kda_cp_memory_bytes
        h = 4*4*128*128*2
        self.assertEqual(estimate(**kw, return_intermediate_states=True)["cache_bytes"], h)
        core = 2*4*128*128*4 + 2*4*130*64*2 + 2*2*130*(128*2+4) + 4*130*4
        self.assertEqual(estimate(**kw, enable_training=True)["cache_bytes"], core)
        full = core + h + 4*130*128*(4 + 4*2)
        self.assertEqual(estimate(**kw, enable_training=True, disable_recompute=True)["cache_bytes"], full)
        with self.assertRaises(ValueError):
            estimate(**kw, disable_recompute=True)
        for bad in (63, 8193, True):
            with self.assertRaises(ValueError):
                estimate(**kw, max_cache_mb=bad)
        capped = estimate(world_size=2, num_heads=4, max_cache_mb=64)
        self.assertEqual(capped["workspace_growth_peak_bytes"], 247660544)

    def test_stripe_reservation(self):
        for world in (2, 7, 8, 9, 15, 16, 17, 31, 33, 48, 63, 65, 127, 128):
            with self.subTest(world=world):
                estimate = estimate_flash_kda_cp_memory_bytes(world_size=world, num_heads=64)
                self.assertEqual(estimate["multiroot"], world >= 8)

    def test_session_masks(self):
        # Bytes from the native A3 symmetric layout and fixed local banks.
        for world, local, window, fixed in (
            (8, 8, 39714816, 247660544),
            (16, 16, 42872832, 247660544),
            (16, 8, 42872832, 247660544),
            (32, 16, 46030848, 247660544),
            (64, 16, 46030848, 246087680),
            (128, 16, 49188864, 246087680),
        ):
            with self.subTest(world=world, local=local):
                estimate = estimate_flash_kda_cp_memory_bytes(
                    world_size=world, num_heads=24, local_world_size=local, max_tokens_per_rank=10240)
                window += 24 * 4 * (1 + (world - 2).bit_length()) * (32768 + 128)
                window += 24 * (4096 + 5 * 65536 + 22 * (32768 + 128))
                self.assertEqual(estimate["shmem_window_bytes"], window)
                self.assertEqual(estimate["workspace_bytes_est"], fixed)
                self.assertEqual(estimate["workspace_growth_peak_bytes"], fixed)
                self.assertEqual(estimate["shmem_heap_bytes"], ((window + (2 << 20) - 1) // (2 << 20)) * (2 << 20))

    def test_two_hosts_and_growth(self):
        for world, local in ((9, 8), (15, 8), (17, 16), (31, 16), (32, 16)):
            with self.subTest(world=world, local=local):
                sizes = [
                    estimate_flash_kda_cp_memory_bytes(
                        world_size=world, num_heads=128, local_world_size=local, max_tokens_per_rank=n)
                    for n in (10240, 10241, 16384, 16385, 32768, 32769)
                ]
                self.assertEqual(sizes[0]["workspace_bytes_est"], 247660544)
                self.assertEqual(sizes[1]["workspace_bytes_est"], 380963840)
                # Workspace is tiered. Caller output scales with actual T.
                for item in sizes:
                    self.assertEqual(item["total_with_outputs_bytes"],
                                     item["total_growth_peak_bytes"] + item["out_bytes"])
                    self.assertEqual(item["cache_bytes"], 0)
                for item in sizes:
                    item.pop("out_bytes")
                    item.pop("total_with_outputs_bytes")
                self.assertEqual(sizes[1], sizes[2])
                self.assertEqual(sizes[3]["workspace_bytes_est"], 736431104)
                self.assertEqual(sizes[3]["workspace_growth_peak_bytes"], 869734400)
                self.assertEqual(sizes[3], sizes[4])
                self.assertEqual(sizes[4], sizes[5])
                self.assertEqual(sizes[3]["total_growth_peak_bytes"], sizes[3]["shmem_heap_bytes"] + 869734400)


class TopologyCheck(unittest.TestCase):
    def test_host_and_device_order(self):
        from fla_npu.cp.session import _group_topology
        self.assertEqual(_group_topology([(1, 3), (2, 6), (1, 2), (2, 6)]),
                         ((1, 2, 0, 3), (0, 0, 1, 1), 2))


if __name__ == "__main__":
    unittest.main()
