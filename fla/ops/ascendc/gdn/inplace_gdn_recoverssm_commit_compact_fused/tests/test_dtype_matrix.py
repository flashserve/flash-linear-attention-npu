# SPDX-License-Identifier: BSD-3-Clause
"""Run with CANN loaded, or check existing op_build INI files and bin_cmd directories."""
import configparser
import json
import os
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path


OP = "InplaceGdnRecoverssmCommitCompactFused"
INPUTS = ("convstates", "state", "correction", "normalized_key", "decay",
          "state_indices", "final_state_indices", "state_commit_lens",
          "boundary_state_indices", "boundary_recovery_lens", "boundary_commit_lens")
KINDS = ("dynamic",) * 5 + ("required",) * 3 + ("optional",) * 3
PAIRS = tuple(product(("float16", "bfloat16"), ("float32", "bfloat16")))
FIXED = ("float32", "bfloat16", "bfloat16") + ("int32",) * 6


def ini_rows(path):
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read_string(path.read_text(encoding="utf-8"))
    op = cfg[OP]
    ports = [f"input{i}" for i in range(len(INPUTS))] + ["output0", "output1"]
    if {key for key in op if key.startswith(("input", "output")) and key.endswith(".name")} != {
        f"{port}.name" for port in ports
    }:
        raise AssertionError(f"{path}: unexpected input or output count")
    columns = []
    for port, name, kind in zip(ports, INPUTS + INPUTS[:2], KINDS + KINDS[:2]):
        if (op[f"{port}.name"], op[f"{port}.paramType"]) != (name, kind):
            raise AssertionError(f"{path}: expected {kind} {name} for {port}")
        column = op[f"{port}.dtype"].split(",")
        if op[f"{port}.format"].split(",") != ["ND"] * len(column):
            raise AssertionError(f"{path}: expected one ND format per dtype for {port}")
        columns.append(column)
    if len({len(column) for column in columns}) != 1:
        raise AssertionError(f"{path}: unequal dtype column lengths")
    return list(zip(*columns))


def command_rows(directory):
    rows = []
    for path in directory.glob(f"{OP}_*.json"):
        command = json.loads(path.read_bytes())
        if command["op_type"] != OP:
            raise AssertionError(f"{path}: wrong op_type")
        for item in command["op_list"]:
            row = []
            for side, count in (("inputs", len(INPUTS)), ("outputs", 2)):
                if len(item[side]) != count:
                    raise AssertionError(f"{path}: expected {count} {side}")
                for i, port in enumerate(item[side]):
                    if KINDS[i] == "dynamic":
                        (port,) = port
                    if (port["name"], port["paramType"], port["format"]) != (INPUTS[i], KINDS[i], "ND"):
                        raise AssertionError(f"{path}: unexpected {side}[{i}] {port}")
                    row.append(port["dtype"])
            rows.append(tuple(row))
    return rows


def check(rows):
    # Keep multiplicity: a set comparison would miss duplicate binaries.
    expected = [pair + FIXED + pair for pair in PAIRS]
    if sorted(rows) != sorted(expected):
        mismatch = sum(row[:2] != row[-2:] for row in rows)
        raise AssertionError(f"expected four in-place signatures, found {len(rows)} rows, "
                             f"{mismatch} with mismatched output types")


class DtypeMatrixTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("ASCEND_HOME_PATH"), "requires the CANN environment")
    def test_op_build(self):
        cann = Path(os.environ["ASCEND_HOME_PATH"])
        source = Path(__file__).resolve().parents[1] / "op_host" / "inplace_gdn_recoverssm_commit_compact_fused_def.cpp"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            lib = root / "op_def.so"
            subprocess.run([
                "g++", "-std=c++17", "-shared", "-fPIC", f"-I{cann}/include", f"-I{cann}/include/tiling",
                str(source), "-o", str(lib), f"-L{cann}/lib64", "-lregister", "-lplatform", "-lgraph", "-lunified_dlog",
            ], cwd=root, check=True)
            for soc in ("ascend910b", "ascend950"):
                with self.subTest(soc=soc):
                    output = root / soc
                    output.mkdir()
                    env = dict(os.environ, OPS_PROJECT_NAME="aclnn", OPS_PROTO_SEPARATE="1",
                               OPS_ACLNN_GEN="1", OPS_PRODUCT_NAME=soc)
                    subprocess.run([cann / "tools/opbuild/op_build", lib, output], env=env, cwd=root, check=True)
                    check(ini_rows(output / f"aic-{soc}-ops-info.ini"))

    def test_inplace(self):
        rows = [pair + FIXED + pair for pair in PAIRS]
        check(rows)
        wrong_fixed = rows[0][:2] + ("float16",) + rows[0][3:]
        cartesian = [p + FIXED + q for p in PAIRS for q in PAIRS]
        for invalid in (rows[:-1], rows + rows[:1], [wrong_fixed] + rows[1:], cartesian):
            with self.assertRaises(AssertionError):
                check(invalid)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        unittest.main()
    for arg in sys.argv[1:]:
        source = Path(arg)
        check(command_rows(source) if source.is_dir() else ini_rows(source))
        print(source, "PASS (4 in-place signatures)")
