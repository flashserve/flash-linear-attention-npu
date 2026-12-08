"""Run the changed standalone operator checks on their matching device."""
import argparse
import ast
import os
from pathlib import Path
import shlex
import subprocess
import sys

from smoke_changes import TORCH_TEST_DIR, changed_paths, torch_test_target


ROOT = Path(__file__).resolve().parents[1]
SOLVE = "fla/ops/ascendc/gdn/chunk_gdn_fwd/solve_tri/"
CONTRACT = "tests/atk/solve_tri/scripts/check_aclnn_contract.py"
LAYOUT = "tests/atk/solve_tri/scripts/check_layout_metadata.py"


def selected_files(paths, platform, repo=ROOT):
    selected = set()
    for path in paths:
        target = torch_test_target(path)
        if target and target[1] in (None, platform):
            selected.add(path)
    # The public API and host tiler are shared. Exercise each platform's
    # registered layouts against the freshly built operator, also on source-only PRs.
    host_changed = any(p.startswith(SOLVE + "op_host/") for p in paths)
    if host_changed:
        soc = {"a2": "ascend910b", "a5": "ascend950"}[platform]
        selected.add(f"{TORCH_TEST_DIR}test_npu_solve_tri_{soc}.py")
    if platform == "a2" and (host_changed or CONTRACT in paths):
        selected.add(CONTRACT)
    if host_changed or LAYOUT in paths:
        selected.add(LAYOUT)
    # A deleted test has no executable in the tested tree. Older trees also
    # predate the standalone layout/metadata probe.
    return sorted(p for p in selected if (repo / p).is_file())


def command(path, device, repo=ROOT):
    if path in (CONTRACT, LAYOUT):
        return [sys.executable, path, "--device", str(device)]
    name = Path(path).stem
    if name in ("run_gdn_fwd_h", "run_gdn_fwd_o"):
        return ["bash", Path(path).name]
    if name in ("test_fwd_h", "test_fwd_o"):
        return ["bash", f"run_gdn_{name.removeprefix('test_')}.sh"]
    if name in ("test_bwd_dhu", "run_bwd_dhu_gva_cases"):  # use the CI runtime for the device test
        return [sys.executable, "test_npu_bwd_dhu_gva.py"]
    # Old device scripts have a standalone main (and some pytest-incompatible
    # helper names). New test modules without a main need pytest collection.
    module = ast.parse((repo / path).read_bytes())
    for node in module.body:
        if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'":
            return [sys.executable, Path(path).name]
    return [sys.executable, "-m", "pytest", "-q", Path(path).name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-range", nargs=2, required=True, metavar=("BASE", "HEAD"))
    parser.add_argument("--platform", choices=("a2", "a5"), required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    files = selected_files(changed_paths(ROOT, *args.git_range), args.platform)
    env = dict(os.environ, TEST_DEVICE_ID="0", FLA_NPU_TEST_NPU="1", FLA_NPU_RUN_CHUNK_KDA_BWD_INTRA="1")
    # Some legacy scripts explicitly select logical device 0. Preserve the
    # runner's existing visibility mapping when isolating a different device.
    if args.device:
        visible = env.get("ASCEND_RT_VISIBLE_DEVICES")
        env["ASCEND_RT_VISIBLE_DEVICES"] = visible.split(",")[args.device] if visible else str(args.device)
    launched = set()
    for path in files:
        if args.list:
            print(path)
            continue
        argv = command(path, 0)
        cwd = ROOT / TORCH_TEST_DIR if path.startswith(TORCH_TEST_DIR) else ROOT
        key = (cwd, *argv)
        if key in launched:
            continue
        launched.add(key)
        print(f"[CI][OP] {args.platform.upper()} {path}: {shlex.join(argv)}", flush=True)
        subprocess.run(argv, cwd=cwd, env=env, check=True)


if __name__ == "__main__":
    main()
