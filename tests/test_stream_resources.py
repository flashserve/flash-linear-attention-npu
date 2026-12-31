"""Exercise the actual Stable ABI resource helper and A5 plan without a device."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CXX = shutil.which(os.environ.get("CXX", "c++"))


@unittest.skipUnless(CXX, "C++17 compiler required")
class StreamResourceTest(unittest.TestCase):
    def test_host_contract(self):
        tiling = ROOT / "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_host/op_tiling/arch35"
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "test_stream_resources"
            subprocess.run(
                [
                    CXX, "-std=c++17", "-pthread",
                    "-I", ROOT / "torch_custom/fla_npu/csrc/include",
                    "-I", tiling,
                    ROOT / "tests/stable_abi/stream_resources_test.cpp",
                    "-o", binary,
                ],
                check=True,
            )
            subprocess.run([binary], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
