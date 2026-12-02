"""CPU tests for successful, serialized frontend compilation."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import Mock


def new_cache():
    path = Path(__file__).resolve().parents[1] / "torch_custom/fla_npu/fla_npu/ops/catlass_dsl/runtime.py"
    spec = importlib.util.spec_from_file_location("fla_test_catlass_runtime", path)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    return runtime.ExecutorCache()


class ExecutorCacheTests(unittest.TestCase):
    def test_concurrent_first_use_compiles_once(self):
        cache = new_cache()
        compile_fn = Mock(return_value=object())
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: cache.get_or_compile(("a5", "fp32"), compile_fn), range(24)))
        compile_fn.assert_called_once_with()
        self.assertTrue(all(result is compile_fn.return_value for result in results))

    def test_failed_compile_can_retry(self):
        cache = new_cache()
        compiled = object()
        compile_fn = Mock(side_effect=[RuntimeError("compile failed"), compiled])
        with self.assertRaisesRegex(RuntimeError, "compile failed"):
            cache.get_or_compile("fp16", compile_fn)
        self.assertIs(cache.get_or_compile("fp16", compile_fn), compiled)
        self.assertIs(cache.get_or_compile("fp16", compile_fn), compiled)
        self.assertEqual(compile_fn.call_count, 2)
