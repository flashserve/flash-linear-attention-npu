"""Build an optional CANN-only direct stage library (no PyTorch C++ ABI)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from generate import ENTRIES, ROOT, generate, parse_parameters, select_key
from check_tiling_abi import check_tiling_abi
from encode_key import encode_key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=ENTRIES, required=True)
    parser.add_argument("--soc", choices=("ascend910b", "ascend950"), required=True)
    parser.add_argument("--beta", choices=("bf16", "fp32"), default="fp32")
    parser.add_argument("--raw-g", choices=("bf16", "fp32"), default="fp32")
    parser.add_argument("--key", type=int)
    parser.add_argument("--param", action="append", default=[], metavar="NAME=INTEGER")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    entry = ENTRIES[args.stage]
    if entry.soc and args.soc != entry.soc:
        parser.error(f"{args.stage} requires --soc={entry.soc}")
    parameters = parse_parameters(args.param)
    cann_home = os.environ.get("ASCEND_HOME_PATH")
    if not cann_home:
        parser.error("Source CANN set_env.sh first: ASCEND_HOME_PATH is not set")
    if args.out.suffix != ".so":
        parser.error("--out must name a .so library, separate from generated source")
    cann = Path(cann_home)
    compiler = shutil.which("bisheng")
    if compiler is None:
        parser.error("Source CANN set_env.sh first: bisheng is not on PATH")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if entry.parameters:
        key = encode_key(args.stage, parameters, args.out.parent)
        if args.key is not None and args.key != key:
            parser.error(f"--key={args.key} differs from the CANN template encoder: {key}")
    else:
        key = select_key(args.stage, args.key)
    content = generate(args.stage, args.beta, key=key, parameters=parameters, raw_g=args.raw_g)
    print(f"stage={args.stage} key={key} parameters={parameters}", flush=True)
    check_tiling_abi(args.stage, args.out.parent)
    source = args.out.with_suffix(".cpp")
    source.write_text(content, encoding="utf-8")
    include = [ROOT, ROOT / "common/include", ROOT / "fla/ops/ascendc/common",
               ROOT / "third_party/catlass/include", cann / "include",
               cann / "include/ascendc", cann / "pkg_inc",
               cann / "pkg_inc/op_common", cann / "pkg_inc/op_common/op_host",
               *[ROOT / "fla/ops/ascendc" / path for path in entry.include_dirs]]
    # A failed compile must not replace a previously working shared object.
    with tempfile.TemporaryDirectory(prefix=".fla-direct-", dir=args.out.parent) as tmp:
        library = Path(tmp) / args.out.name
        command = [compiler, "-xasc", "-std=c++17", "-O3", "-fPIC", "-shared",
                   "--cce-auto-sync=off",
                   "--npu-arch=" + ("dav-3510" if args.soc == "ascend950" else "dav-2201"),
                   *["-I" + str(path) for path in include], str(source),
                   "-L" + str(cann / "lib64"), "-lascendcl", "-lruntime",
                   "-o", str(library)]
        subprocess.run(command, check=True)
        os.replace(library, args.out)


if __name__ == "__main__":
    main()
