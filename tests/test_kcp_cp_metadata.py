"""Regression coverage for session-independent packed CP metadata."""

import importlib.util
from pathlib import Path
import sys
import unittest


_MODULE = "kcp_cp_metadata_under_test"
_ROOT = Path(__file__).resolve().parents[1]
_FILE = _ROOT / "torch_custom/fla_npu/fla_npu/cp/context.py"
_SPEC = importlib.util.spec_from_file_location(_MODULE, _FILE)
metadata = importlib.util.module_from_spec(_SPEC)
sys.modules[_MODULE] = metadata
_SPEC.loader.exec_module(metadata)


def active_edges(cuts, size):
    contexts = [metadata.build_contiguous_metadata(cuts, rank=rank, world_size=size) for rank in range(size)]
    sent = [(rank, rank + 1) for rank, context in enumerate(contexts) if context.post_num_ranks]
    received = [(rank - 1, rank) for rank, context in enumerate(contexts) if context.pre_num_ranks]
    assert sent == received, (sent, received)
    return sent


class KcpMetadataTests(unittest.TestCase):
    def test_skip_and_switch_edges_without_changing_session(self):
        yes = [0, 8, 12]
        cases = (yes, [0, 4, 8, 12], yes, [0, 4, 12], yes)
        expected = ([(0, 1)], [], [(0, 1)], [(1, 2)], [(0, 1)])
        self.assertEqual(tuple(active_edges(cuts, 3) for cuts in cases), expected)
        cp2 = ([0, 8], [0, 4, 8], [0, 8])
        self.assertEqual([active_edges(cuts, 2) for cuts in cp2], [[(0, 1)], [], [(0, 1)]])

    def test_context_records_the_real_local_boundaries(self):
        result = metadata.build_contiguous_metadata([0, 6, 8], rank=1, world_size=2)
        self.assertEqual(result.cu_seqlens, (0, 2, 4))
        self.assertEqual(result.global_cu_seqlens, (0, 6, 8))
        self.assertEqual((result.rank, result.pre_num_ranks, result.post_num_ranks), (1, 1, 0))
        self.assertEqual(result.exchange_mode, metadata.KCP_EXCHANGE_ALL_GATHER)
        self.assertEqual(result.num_chunks, 2)
        self.assertFalse(result.is_first_rank)
        self.assertTrue(result.is_last_rank)

    def test_rank_count_is_from_the_group(self):
        for size in (1, 2, 3, 4, 6, 8, 9):
            for rank in range(size):
                result = metadata.build_contiguous_metadata([0, 33 * size], rank=rank, world_size=size)
                self.assertEqual(result.num_chunks, 2)
                self.assertEqual(result.pre_num_ranks, rank)
                self.assertEqual(result.post_num_ranks, size - rank - 1)

    def test_exchange_requirement_is_global_for_both_window_modes(self):
        for size in (2, 3, 4, 8):
            for cuts, expected in (
                ([0, 65 * size], metadata.KCP_EXCHANGE_ALL_GATHER),
                ([0, 19, 65 * size], metadata.KCP_EXCHANGE_ALL_GATHER),
                (list(range(0, 65 * (size + 1), 65)), metadata.KCP_EXCHANGE_NONE),
            ):
                for rank in range(size):
                    with self.subTest(size=size, cuts=cuts, rank=rank):
                        result = metadata.build_contiguous_metadata(cuts, rank=rank, world_size=size)
                        self.assertEqual(result.exchange_mode, expected)
                        self.assertEqual(result.num_tokens, 65)

    def test_exchange_mode_agrees_even_when_a_rank_has_no_deps(self):
        cases = (
            ([0, 8, 12], (1, 0, 0)),
            ([0, 4, 8, 12], (0, 0, 0)),
            ([0, 8, 12], (1, 0, 0)),
            ([0, 4, 12], (0, 1, 0)),
            ([0, 12], (1, 1, 0)),
        )
        for cuts, sources in cases:
            for rank in range(3):
                with self.subTest(cuts=cuts, rank=rank):
                    context = metadata.build_contiguous_metadata(cuts, rank=rank, world_size=3)
                    expected = metadata.KCP_EXCHANGE_ALL_GATHER if any(sources) else metadata.KCP_EXCHANGE_NONE
                    self.assertEqual(context.exchange_mode, expected)
                    self.assertEqual(sources[rank], int(context.post_num_ranks > 0))
                    for source in range(rank - context.pre_num_ranks, rank):
                        self.assertEqual(sources[source], 1)

    def test_direct_send_and_receive_ranges_match_every_packed_sequence_edge(self):
        tokens_per_rank = 2
        for world in (2, 3, 4, 5):
            total = world * tokens_per_rank
            for mask in range(1 << (total - 1)):
                cuts = [0, *(i for i in range(1, total) if mask & (1 << (i - 1))), total]
                parts = [metadata.build_contiguous_metadata(cuts, rank=r, world_size=world)
                         for r in range(world)]
                sent = {(rank, peer) for rank, part in enumerate(parts)
                        for peer in range(rank + 1, rank + part.post_num_ranks + 1)}
                received = {(source, rank) for rank, part in enumerate(parts)
                            for source in range(rank - part.pre_num_ranks, rank)}
                expected = set()
                for left, right in zip(cuts, cuts[1:]):
                    first = left // tokens_per_rank
                    last = (right - 1) // tokens_per_rank
                    expected.update((source, peer) for source in range(first, last)
                                    for peer in range(source + 1, last + 1))
                self.assertEqual((sent, received), (expected, expected), (world, cuts))

    def test_local_three_segment_boundary_and_dependencies(self):
        cuts = [0, 320, 384, 1024]
        context = metadata.build_contiguous_metadata(cuts, rank=1, world_size=4)
        self.assertEqual(context.cu_seqlens, (0, 64, 128, 256))
        self.assertEqual(context.pre_num_ranks, 1)
        self.assertEqual(context.post_num_ranks, 2)
        self.assertEqual(context.exchange_mode, metadata.KCP_EXCHANGE_ALL_GATHER)

    def test_packed_scan_rounds_cover_disjoint_same_sequence_sources(self):
        for world in (2, 3, 4, 6, 8):
            tokens = 8 * world
            for cuts in ((0, tokens), (0, 5, 10, 13, tokens), tuple(range(0, tokens + 1, 8))):
                with self.subTest(world=world, cuts=cuts):
                    parts = [metadata.build_contiguous_metadata(cuts, rank=r, world_size=world)
                             for r in range(world)]
                    suffixes = [[r] for r in range(world)]
                    received = [[] for _ in parts]
                    distance = 1
                    while distance < world:
                        earlier = [row[:] for row in suffixes]
                        for rank, part in enumerate(parts):
                            if part.pre_num_ranks < distance:
                                continue
                            source = rank - distance
                            self.assertGreaterEqual(parts[source].post_num_ranks, distance)
                            received[rank].append(earlier[source])
                            if part.num_segments == 1 and part.post_num_ranks >= 2 * distance:
                                suffixes[rank] = earlier[source] + suffixes[rank]
                        distance *= 2
                    for rank, slices in enumerate(received):
                        prefix = [source for chunk in reversed(slices) for source in chunk]
                        self.assertEqual(prefix, list(range(rank - parts[rank].pre_num_ranks, rank)))

    def test_reservations_and_invalid_layouts_are_rejected(self):
        with self.assertRaises(NotImplementedError):
            metadata.build_contiguous_metadata([0, 8], rank=0, world_size=2, partition_layout="zigzag")
        for cuts in ([0, 0], [0, 7], [1, 8], [0, 6.5, 8], [0, True, 8]):
            with self.subTest(cuts=cuts), self.assertRaises(ValueError):
                metadata.build_contiguous_metadata(cuts, rank=0, world_size=2)

if __name__ == "__main__":
    unittest.main()
