"""Check generated device wire fields against the installed CANN serializer."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

from generate import ENTRIES, ROOT, plain_tiling


def check_tiling_abi(stage: str, directory: Path) -> None:
    entry = ENTRIES[stage]
    if not entry.tiling_header:
        return
    header_path = Path("fla/ops/ascendc") / entry.tiling_header
    header = (ROOT / header_path).read_text(encoding="utf-8")
    name = re.search(r"BEGIN_TILING_DATA_DEF\((\w+)\)", header).group(1)
    if entry.wire_header:
        wire = (f'#include "fla/ops/ascendc/{entry.wire_header}"\n'
                f'using FlaWireRecord = {entry.wire_type};\n')
    else:
        wire = plain_tiling(header).replace(name, "FlaWireRecord")
    fields = re.findall(r"TILING_DATA_FIELD_DEF\((\w+),\s*(\w+)\)", header)
    assignments = []
    comparisons = []
    arrays = re.findall(r"TILING_DATA_FIELD_DEF_ARR\((\w+),\s*(\d+),\s*(\w+)\)", header)
    if "TILING_DATA_FIELD_DEF_STRUCT" in header:
        raise ValueError("Nested tiling requires an explicit field ABI checker")
    if header.count("TILING_DATA_FIELD_DEF_ARR(") != len(arrays):
        raise ValueError("Array tiling requires a literal length for the field ABI checker")
    for index, (dtype, field) in enumerate(fields, 1):
        value = (f"bool({index} % 2)" if dtype == "bool" else
                 f"{index}.25f" if dtype == "float" else
                 f"static_cast<{dtype}>({index} * 0x10203LL)")
        assignments.append(f"host.set_{field}({value});")
        comparisons.append(f'''if (record.{field} != host.get_{field}()) {{
            std::fprintf(stderr, "Tiling ABI mismatch: {field}\\n"); return 2;
        }}''')
    if entry.wire_header:
        for dtype, length, field in arrays:
            assignments.append(f'''{dtype} {field}[{length}];
                for (int i = 0; i < {length}; ++i) {field}[i] = 0x10203LL * (i + 1);
                host.set_{field}({field});''')
            comparisons.append(f'''for (int i = 0; i < {length}; ++i) {{
                if (record.{field}[i] != host.get_{field}()[i]) {{
                    std::fprintf(stderr, "Tiling ABI mismatch: {field}[%d]\\n", i); return 2;
                }}
            }}''')
    source = directory / (stage + "_tiling_abi.cpp")
    executable = directory / (stage + "_tiling_abi")
    source.write_text(f'''#include <cstdint>
#include <cstdio>
#include <cstring>
#include "{header_path.as_posix()}"
{wire}
int main() {{
    optiling::{name} host;
    {''.join(assignments)}
    if (host.GetDataSize() != sizeof(FlaWireRecord)) {{
        std::fprintf(stderr, "Tiling ABI size mismatch: CANN=%zu device=%zu\\n",
                     host.GetDataSize(), sizeof(FlaWireRecord)); return 1;
    }}
    uint8_t bytes[sizeof(FlaWireRecord)]{{}};
    host.SaveToBuffer(bytes, sizeof(bytes));
    FlaWireRecord record{{}};
    std::memcpy(&record, bytes, sizeof(record));
    {''.join(comparisons)}
    return 0;
}}
''', encoding="utf-8")
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    compiler = shutil.which("g++")
    if not compiler:
        raise RuntimeError("g++ is required for the CANN tiling wire ABI check")
    subprocess.run([compiler, "-std=c++17", "-D_GLIBCXX_USE_CXX11_ABI=0",
                    "-I" + str(ROOT), "-I" + str(cann / "include"), str(source),
                    "-L" + str(cann / "lib64"), "-lregister", "-lmetadef",
                    "-lgraph", "-lunified_dlog", "-lc_sec", "-o", str(executable)],
                   check=True)
    subprocess.run([str(executable.resolve())], check=True)
