"""Exercise standalone operator selection and its real script/pytest entry points."""
from pathlib import Path
import sys
import tempfile
import unittest

CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI))
from run_operator_checks import CONTRACT, LAYOUT, SOLVE, TORCH_TEST_DIR, command, selected_files
from smoke_changes import torch_test_target


class OperatorChecksTest(unittest.TestCase):
    def test_api_tiling_and_layout_on_the_tested_tree(self):
        a2 = TORCH_TEST_DIR + "test_npu_solve_tri_ascend910b.py"
        a5 = TORCH_TEST_DIR + "test_npu_solve_tri_ascend950.py"
        paths = {SOLVE + "op_host/op_api/aclnn_solve_tri.cpp", SOLVE + "op_host/solve_tri_tiling.cpp",
                 a5, CONTRACT, LAYOUT}
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            for name in (a2, a5, CONTRACT, LAYOUT):
                (repo / name).parent.mkdir(parents=True, exist_ok=True)
                (repo / name).touch()
            self.assertCountEqual(selected_files(paths, "a5", repo), [a5, LAYOUT])
            self.assertCountEqual(selected_files(paths, "a2", repo), [a2, CONTRACT, LAYOUT])
            self.assertEqual(selected_files({a5}, "a2", repo), [])
            self.assertEqual(selected_files({a5}, "a5", repo), [a5])
            (repo / a5).unlink()
            self.assertEqual(selected_files({a5}, "a5", repo), [])

    def test_legacy_names_and_real_entry_points(self):
        def path(name):
            return TORCH_TEST_DIR + name + ".py"
        staging = path("test_npu_chunk_kda_a5_staging")
        self.assertEqual(torch_test_target(staging), ("chunk_kda_fwd", "a5"))
        self.assertEqual(torch_test_target(path("test_npu_causal_conv1d_bwd")), ("causal_conv1d_bwd", None))
        self.assertIsNone(torch_test_target(path("test_stable_parity")))
        self.assertEqual(command(staging, 0)[1:3], ["-m", "pytest"])
        self.assertEqual(command(path("test_npu_solve_tri_ascend950"), 0)[1:], ["test_npu_solve_tri_ascend950.py"])
        self.assertEqual(command(path("test_fwd_o"), 0), ["bash", "run_gdn_fwd_o.sh"])
        self.assertEqual(command(LAYOUT, 0)[1:], [LAYOUT, "--device", "0"])
