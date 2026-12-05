"""CPU golden round-trip, isolation by actual input and recovery from truncated writes."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpu_reference_cache import input_digest, reference


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class ReferenceCacheTests(unittest.TestCase):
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
