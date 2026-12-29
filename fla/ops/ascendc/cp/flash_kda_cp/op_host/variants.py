# SPDX-License-Identifier: BSD-3-Clause
"""Validate the CANN declaration against the ordered build/dispatch manifest."""
import itertools
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def variants():
    routes = dict(re.findall(r"FLASH_KDA_CP_(\w+)\s*=\s*(\d+)",
                             (HERE / "op_api/flash_kda_cp.h").read_text()))
    rows = []
    for raw in (HERE / "variants.def").read_text().splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"KDA_(BASE|EXT|IO|SEG)\((\w+), ([01]), ([01]), ([01])\)", line)
        if not match:
            raise ValueError(line)
        kind, name, aux, mr, ragged = match.groups()
        row = tuple(map(int, (routes[name], aux, mr, ragged, ("BASE", "EXT", "IO", "SEG").index(kind))))
        rows.append((row, name))
    keys = {r for r, _ in rows}
    if len(keys) != len(rows) or [sum(r[-1] == i for r in keys) for i in range(4)] != [18, 4, 4, 1]:
        raise ValueError("expected exactly 18 original, 4 extended, 4 strided/cache and 1 dynamic specializations")

    # The Ascend C frontend must see literal DECL/SEL calls in its input.
    path = HERE.parent / "op_kernel/flash_kda_cp_tiling_key.h"
    body = path.read_text().split("#ifdef FLA_CP_MIX", 1)[1].split("#else", 1)[0]
    dims = ("Scan", "Assisted", "MultiRootScan", "Ragged", "Extended")
    selected = []
    for block in body.split("ASCENDC_TPL_ARGS_SEL(")[1:]:
        entries = re.findall(r"ASCENDC_TPL_UINT_SEL\((\w+),\s*ASCENDC_TPL_UI_LIST,([,\s0-9]+)\)", block)
        if tuple(name for name, _ in entries) != dims:
            raise ValueError("wrong TPL_SEL columns")
        selected.extend(itertools.product(*(map(int, s.split(",")) for _, s in entries)))
    if len(selected) != len(keys) or set(selected) != keys:
        raise ValueError("CANN selection and variants.def disagree")
    definitions = re.findall(r"ASCENDC_TPL_UINT_DECL\((\w+),\s*\d+,\s*ASCENDC_TPL_UI_LIST,([,\s0-9]+)\)", body)
    if tuple(name for name, _ in definitions) != dims:
        raise ValueError("wrong TPL_ARGS_DECL columns")
    for i, (_, values) in enumerate(definitions):
        if set(map(int, values.split(","))) != {key[i] for key in keys}:
            raise ValueError(dims[i])
    return rows


if __name__ == "__main__":
    rows = variants()
    if sys.argv[1:] == ["--check"]:
        print("27 variants match the CANN declaration")
    else:
        for (_, aux, mr, ragged, ext), name in rows:
            if not ext:
                print(aux, name, "multi" if mr else "ragged" if ragged else "normal")
