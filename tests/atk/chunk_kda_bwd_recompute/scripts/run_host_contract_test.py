#!/usr/bin/env python3
"""Build and run host/tiling_contract_test.cpp (CPU-only; no NPU runtime required)."""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ascend-home", default=os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.2.1"))
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    parser.add_argument("--work-dir", default="", help="optional directory to keep the built binary in")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[4]
    cann = Path(args.ascend_home)
    arch_inc = cann / "aarch64-linux/include"
    arch_lib = cann / "aarch64-linux/lib64"
    src = Path(__file__).resolve().parents[1] / "host/tiling_contract_test.cpp"
    lib_dirs = [d for d in (arch_lib, cann / "lib64") if d.is_dir()]

    def build_and_run(build_dir: Path) -> int:
        exe = build_dir / "chunk_kda_bwd_recompute_tiling_contract_test"
        cmd = [
            args.cxx, "-std=c++17", "-O0", "-D_GLIBCXX_USE_CXX11_ABI=0", "-Wno-pragma-messages",
            f"-I{repo}", f"-I{repo / 'common/include'}",
            f"-I{arch_inc}", f"-I{cann / 'include'}", f"-I{cann / 'include/op_common'}",
            str(src), "-o", str(exe),
            *[f"-L{d}" for d in lib_dirs],
            "-lgraph", "-lgraph_base", "-lexe_graph", "-lregister",
            "-lplatform", "-lc_sec", "-lerror_manager", "-lunified_dlog",
        ]
        subprocess.run(cmd, check=True)
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = ":".join(str(d) for d in lib_dirs) + ":" + env.get("LD_LIBRARY_PATH", "")
        subprocess.run([str(exe)], check=True, env=env)
        return 0

    if args.work_dir:
        work = Path(args.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        return build_and_run(work)
    with tempfile.TemporaryDirectory(prefix="kda_rc32_host_contract_") as tmp:
        return build_and_run(Path(tmp))


if __name__ == "__main__":
    raise SystemExit(main())
