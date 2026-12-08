"""Use the installed CANN template encoder; never duplicate its bit layout."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

from generate import ENTRIES, ROOT, parameter_values, select_key


def encode_key(stage: str, parameters: dict[str, int], directory: Path) -> int:
    entry = ENTRIES[stage]
    values = parameter_values(stage, parameters)
    if not entry.parameters:
        return select_key(stage)
    source = directory / (stage + "_encode_key.cpp")
    executable = directory / (stage + "_encode_key")
    namespace = f"using namespace {entry.key_namespace};" if entry.key_namespace else ""
    source.write_text(f'''#include <cstdint>
#include <cstdio>
#include "fla/ops/ascendc/{entry.key_header}"
int main() {{
    {namespace}
    const uint64_t key = GET_TPL_TILING_KEY({", ".join(str(value) + "ULL" for value in values.values())});
    std::printf("%llu\\n", static_cast<unsigned long long>(key));
}}
''', encoding="utf-8")
    compiler = shutil.which("g++")
    if not compiler:
        raise RuntimeError("g++ is required for the CANN template key encoder")
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    subprocess.run([compiler, "-std=c++17", "-D_GLIBCXX_USE_CXX11_ABI=0",
                    "-I" + str(ROOT), "-I" + str(cann / "include"), str(source),
                    "-o", str(executable)], check=True)
    result = subprocess.run([str(executable.resolve())], capture_output=True,
                            text=True, check=True)
    key = int(result.stdout.strip())
    return select_key(stage, key)
