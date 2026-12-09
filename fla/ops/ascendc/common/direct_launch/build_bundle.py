"""Build an explicit set of direct specializations and its Host tiling bridge."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from generate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soc", choices=("ascend910b", "ascend950"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tiling-library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    here = Path(__file__).resolve().parent
    bridge = args.out / "libfla_direct_tiling.so"
    with tempfile.TemporaryDirectory(prefix=".fla-direct-host-", dir=args.out) as temporary:
        built_bridge = Path(temporary) / bridge.name
        subprocess.run(["g++", "-std=c++17", "-O2", "-shared", "-fPIC",
            "-D_GLIBCXX_USE_CXX11_ABI=0", "-I" + str(cann / "include"),
            str(here / "tiling_api.cpp"), "-L" + str(cann / "lib64"),
            "-ltiling_api", "-lregister", "-lplatform", "-lgraph", "-lgraph_base",
            "-lge_common", "-lopp_registry", "-lunified_dlog", "-lc_sec", "-lmetadef",
            "-lascendcl", "-o", str(built_bridge)], check=True)
        os.replace(built_bridge, bridge)
    manifest = {"schema": 1, "tiling_library": str(args.tiling_library.resolve()),
                "stages": {}, "artifacts": {}}
    arch = 2201 if args.soc == "ascend910b" else 3510
    configs = json.loads(args.config.read_text())["stages"]
    for index, config in enumerate(configs):
        name = config["stage"]
        beta, raw = config.get("beta", "fp32"), config.get("raw_g", "fp32")
        out = args.out / f"{index:04d}_{name}_{beta}_{raw}.so"
        command = [sys.executable, str(here / "build.py"), "--stage", name,
                   "--soc", args.soc, "--beta", beta, "--raw-g", raw, "--out", str(out)]
        if "key" in config:
            command += ["--key", str(config["key"])]
        for parameter, value in config.get("parameters", {}).items():
            command += ["--param", f"{parameter}={value}"]
        subprocess.run(command, cwd=ROOT, check=True)
        key = int(re.search(r"#define TILING_KEY_VAR (\d+)UL", out.with_suffix(".cpp").read_text())[1])
        identity = f"{name}:{arch}:{key}:{beta}:{raw}"
        if identity in manifest["stages"]:
            raise ValueError(f"duplicate specialization: {identity}")
        manifest["stages"][identity] = out.name
        manifest["artifacts"][out.name] = {
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "config": config}
    manifest["artifacts"][bridge.name] = {"sha256": hashlib.sha256(bridge.read_bytes()).hexdigest()}
    # Publish the manifest only after every requested specialization built.
    temporary = args.out / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(args.out / "manifest.json")


if __name__ == "__main__":
    main()
