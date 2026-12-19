"""CPU golden round-trip, isolation by actual input and recovery from truncated writes."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpu_reference_cache import ReferenceCacheMiss, input_digest, reference


class ReferenceCacheTests(unittest.TestCase):
    def test_require_never_computes_and_readonly_misses_do_not_write(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            main = Path(tmp) / "main"
            with patch.dict(os.environ, CI_CPU_REFERENCE_BASE="", CI_CPU_REFERENCE_DIR=str(main)):
                reference("present", lambda: (torch.tensor(1.),))
            with patch.dict(os.environ, CI_CPU_REFERENCE_BASE=str(main), CI_CPU_REFERENCE_DIR=""):
                self.assertTrue(reference("present", lambda: self.fail("cache hit recomputed"), required=True)[1])
                for key in ("missing", "present"):
                    if key == "present":
                        next(main.rglob("*.zip")).write_bytes(b"broken")
                    with self.assertRaises(ReferenceCacheMiss):
                        reference(key, lambda: self.fail("require computed a reference"), required=True)
                self.assertFalse(reference("readonly-miss", lambda: (torch.tensor(2.),))[1])
            self.assertEqual(len(list(main.rglob("*.zip"))), 1)

    @unittest.skipUnless(os.name == "posix", "Linux cache writer lock")
    def test_concurrent_writers_compute_one_reference(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        import time
        import torch
        calls = []
        barrier = threading.Barrier(2)
        def compute():
            calls.append(1)
            time.sleep(0.05)
            return (torch.tensor(3.),)
        def writer():
            barrier.wait()
            return reference("same", compute)[1]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, CI_CPU_REFERENCE_DIR=tmp, CI_CPU_REFERENCE_BASE=""):
            with ThreadPoolExecutor(max_workers=2) as pool:
                hits = list(pool.map(lambda _: writer(), range(2)))
            self.assertEqual(sorted(hits), [False, True])
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(list(Path(tmp).rglob("*.zip"))), 1)

    def test_numpy_attributes_keep_dtype_and_value_in_the_cache_key(self):
        import numpy as np
        import torch

        def key(value):
            return input_digest({"marker": torch.zeros(1), "attrs": [{"lower_bound": value}]})

        values = [np.float32(-5), np.float32(-6), np.float16(-5), np.float64(-5),
                  np.int32(-5), np.int64(-5), np.bool_(True), np.str_("x"), np.bytes_("x")]
        keys = [key(v) for v in values]
        self.assertEqual(len(set(keys)), len(values))
        self.assertEqual(keys, [key(v.copy()) for v in values])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, CI_CPU_REFERENCE_BASE="", CI_CPU_REFERENCE_DIR=tmp):
            def compute():
                return (torch.tensor(1.),)
            self.assertFalse(reference(keys[0], compute)[1])
            self.assertTrue(reference(key(np.float32(-5)), lambda: self.fail("unexpected CPU recompute"))[1])
            self.assertFalse(reference(keys[1], compute)[1])

    def test_shared_cpu_dispatch_and_private_miss(self):
        import torch
        smoke = Path(__file__).resolve().parents[2] / "tests/atk/smoke"
        with patch.object(sys, "path", [str(smoke), *sys.path]):
            from cpu_dispatch import cpu_outputs

        def compute():
            return cpu_outputs("probe", None, None, torch.tensor(0.5), False,
                               lambda value, with_output: (value + 1, None))

        with tempfile.TemporaryDirectory() as tmp:
            main = Path(tmp) / "main"
            private = Path(tmp) / "pr-1"
            with patch.dict(os.environ, CI_CPU_REFERENCE_BASE="", CI_CPU_REFERENCE_DIR=str(main)):
                self.assertFalse(reference("old", compute)[1])
            with patch.dict(os.environ, CI_CPU_REFERENCE_BASE=str(main), CI_CPU_REFERENCE_DIR=str(private)):
                outputs, hit = reference("old", lambda: self.fail("shared hit called CPU"))
                self.assertTrue(hit)
                self.assertEqual([t.item() for t in outputs], [1.5])
                self.assertFalse(reference("new", compute)[1])
                self.assertTrue(reference("new", lambda: self.fail("private hit called CPU"))[1])
            self.assertEqual(len(list(main.rglob("*.zip"))), 1)
            self.assertEqual(len(list(private.rglob("*.zip"))), 1)

    def test_roles_input_change_and_corruption(self):
        import torch
        value = torch.arange(6).reshape(2, 3).bfloat16().T
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, CI_CPU_REFERENCE_DIR=d, CI_CPU_REFERENCE_BASE=""):
            calls = []
            def compute():
                calls.append(1)
                return value, torch.empty(0), torch.tensor(7.)
            key = ["low", input_digest({"q": value})]
            fresh, hit = reference(key, compute)
            self.assertFalse(hit)
            saved = next(Path(d).rglob("*.zip"))
            warmed, hit = reference(key, compute)
            self.assertTrue(hit)
            self.assertTrue(all(torch.equal(a, b) and a.dtype == b.dtype for a, b in zip(fresh, warmed, strict=True)))
            self.assertFalse(reference(["high", key[1]], compute)[1])
            self.assertFalse(reference(["low", input_digest({"q": value + 1})], compute)[1])
            saved.write_bytes(b"truncated")
            self.assertFalse(reference(key, compute)[1])
            self.assertEqual(len(calls), 4)
