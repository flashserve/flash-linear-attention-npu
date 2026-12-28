# SPDX-License-Identifier: BSD-3-Clause
"""Check the A3 session estimator without allocating an NPU session."""
import unittest

from fla_npu.cp import estimate_flash_kda_cp_memory_bytes


class TestSessionStorage(unittest.TestCase):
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
                self.assertEqual(sizes[1], sizes[2])
                self.assertEqual(sizes[3]["workspace_bytes_est"], 736431104)
                self.assertEqual(sizes[3]["workspace_growth_peak_bytes"], 869734400)
                self.assertEqual(sizes[3], sizes[4])
                self.assertEqual(sizes[4], sizes[5])
                self.assertEqual(sizes[3]["total_growth_peak_bytes"], sizes[3]["shmem_heap_bytes"] + 869734400)


if __name__ == "__main__":
    unittest.main()
