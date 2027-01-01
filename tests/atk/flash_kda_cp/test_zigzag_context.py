# SPDX-License-Identifier: BSD-3-Clause
"""Independent checks of global-to-local sequence metadata. No device required."""
import unittest
import bisect
from fla_npu.cp.context import build_contiguous_metadata, build_zigzag_metadata


class ZigzagMetadata(unittest.TestCase):
    def test_chunk_count_per_segment(self):
        for length in (31, 32, 33, 63, 64, 65):
            for rank in range(2):
                m = build_contiguous_metadata([0, length * 2], rank=rank, world_size=2)
                self.assertEqual(m.num_chunks, 1 if length <= 64 else 2)
                self.assertEqual((m.pre_num_ranks, m.post_num_ranks), (rank, 1 - rank))
        for edges, expected in (([0, 130], 2), ([0, 33, 66, 132], 2), ([0, 33, 64, 128], 2)):
            m = build_contiguous_metadata(edges, rank=0, world_size=2)
            self.assertEqual(m.num_chunks, expected)
        for rank in range(2):
            m = build_zigzag_metadata([0, 260], rank=rank, world_size=2)
            self.assertEqual((m.cu_seqlens, m.num_chunks), ((0, 65, 130), 4))
            self.assertEqual(m.local_seg_seq_ids, (0, 0))

    def test_four_ranks(self):
        edges = [0, 7, 8, 12, 20, 32]
        m = build_zigzag_metadata(edges, rank=1, world_size=4)
        self.assertEqual(m.cu_seqlens, (0, 3, 4, 8))
        self.assertEqual(m.local_seg_seq_ids, (0, 1, 4))
        self.assertEqual(m.part_pre, (1, 1))
        self.assertEqual(m.part_post, (0, 1))
        self.assertEqual(m.local_seg_is_final, (True, True, False))

    def test_all_positions(self):
        for p in (2, 4, 8, 16, 32, 64, 128):
            for w in (1, 31, 32, 33, 63, 64, 65):
                mid = p * w
                n = 2 * mid
                for edges in ([0, n], [0, mid, n], sorted({0, 1, mid-1, mid+1, n-1, n})):
                    seen = []
                    for r in range(p):
                        m = build_zigzag_metadata(edges, rank=r, world_size=p)
                        self.assertEqual(m.cu_seqlens[m.front_count], w)
                        self.assertEqual(m.num_tokens, 2*w)
                        chunks = sum(len(range(a, b, 64)) for a, b in zip(m.cu_seqlens, m.cu_seqlens[1:]))
                        self.assertEqual(m.num_chunks, chunks)
                        for j, (a, b) in enumerate(zip(m.cu_seqlens, m.cu_seqlens[1:])):
                            lo = r*w + a if a < w else n - (r+1)*w + a - w
                            hi = lo + b-a
                            k = bisect.bisect_right(edges, lo)-1
                            self.assertEqual(m.local_seg_seq_ids[j], k)
                            self.assertLessEqual(hi, edges[k+1])
                            self.assertEqual(m.local_seg_is_final[j], hi == edges[k+1])
                            seen.append((lo, hi))
                    seen.sort()
                    self.assertEqual([a for a, _ in seen]+[n], [0]+[b for _, b in seen])

    def test_invalid(self):
        for edges in ([0, 7], [0, 9], [0, 1, 1, 8], [0, 5, 2, 8], [0, 0], [0, 2**40]):
            with self.assertRaises((ValueError, OverflowError)):
                build_zigzag_metadata(edges, rank=0, world_size=4)
        dense = build_zigzag_metadata(list(range(257)), rank=0, world_size=2)
        self.assertEqual((dense.num_segments, dense.front_count, dense.num_chunks), (128, 64, 128))
        with self.assertRaises(ValueError):
            build_zigzag_metadata([0, 8], rank=4, world_size=4)
        with self.assertRaises(NotImplementedError):
            build_contiguous_metadata([0, 8], rank=0, world_size=4, partition_layout="bad")


if __name__ == "__main__":
    unittest.main()
