"""Run directly with Python or pass this file to ATK coverage_delta.py --rules."""

import json
import subprocess
import sys
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path

OP = "chunk_gated_delta_rule_fwd_prepare"
SMOKE = Path(__file__).resolve().parent
FOLDER = SMOKE / "cases" / OP
# Every observed prefix-sum failure plus A failures across gate, beta and exp2
# modes, mixed dtype and unit scheduling. Case 891 exhibited both errors.
REGRESSION = {57, 83, 111, 197, 220, 329, 448, 478, 514, 885, 891, 1007, 1683,
              1838, 1945, 1961, 2213, 2403, 2451, 2479, 2501}


def spec(row):
    raw = next(x["range_values"] for x in row["inputs"] if x["name"] == "case_spec")
    return json.loads(raw)


def is_supported(row):
    """A5 Prepare on 26.11.0, evaluated on the actual serialized input."""
    s = spec(row)
    hk, hv = s["HK"], s["HV"]
    return hk > 0 and hv % hk == 0 and 1 <= hv // hk <= 4


def full_profiles():
    """Add the smoke sign policy to a private copy of the upstream reference matrix."""
    rows = json.loads((SMOKE.parent / OP / f"atk_{OP}.json").read_bytes())
    for row in rows:
        field = next(x for x in row["inputs"] if x["name"] == "case_spec")
        s = json.loads(field["range_values"])
        s["g_distribution"] = "normal" if s["use_gate_in_kernel"] else "negative_half_normal"
        field["range_values"] = json.dumps(s, ensure_ascii=False, separators=(",", ":"))
    return rows


FULL = full_profiles()


def scenarios(s):
    shape = (s["B"], s["HK"], s["HV"], s["T"], s["K"], s["V"], s["chunk_size"], tuple(s.get("seqlens", ())))
    flags = tuple(s[k] for k in ("use_qk_l2norm_in_kernel", "use_gate_in_kernel", "use_beta_sigmoid_in_kernel",
                                 "allow_neg_eigval", "use_exp2", "output_a"))
    l2, gate, sigmoid, neg, exp2, a = flags
    dtype = (s["dtype"], s.get("g_dtype", "fp32"), s.get("beta_dtype", "fp32"),
             s.get("a_log_dtype", "fp32") if gate else None, s.get("dt_bias_dtype", "fp32") if gate else None)
    g = s["HV"] // s["HK"]
    yield f"gate_input | gate={gate} {dtype[1]} {s.get('g_distribution')}"
    packed = bool(s.get("seqlens"))
    lengths = s.get("seqlens") or [s["T"]]
    chunk = s["chunk_size"]
    tail = any(length % chunk for length in lengths)
    # All historical A failures used external L2. Require the three switches
    # and the shape property on the same input, including the G=5 unit path.
    if a and not l2:
        features = {"B=2": s["B"] == 2, "B=4": s["B"] == 4, "odd_HK": s["HK"] % 2 == 1,
                    "packed_tail": packed and tail, "G=5": g == 5}
        for name, present in features.items():
            if present:
                yield f"external_L2_A | gate={gate} {name}"
    if dtype[1] == "bf16":
        yield f"mixed | {shape} {flags} {dtype}"
        return
    if g > 4:
        yield f"unit | {shape} A={a} {dtype[:3]}"
        yield f"unit_flags | l2={l2} gate={gate} exp2={exp2}"
        return
    tasks = s["B"] * s["HV"] * sum((length + chunk - 1) // chunk for length in lengths)
    partial = tasks % (3 if g == 3 else 4) != 0
    yield f"shape | {shape} {dtype[:3]}"
    yield f"flag | {flags}"
    yield f"G-V-A | {g} {s['V']} {a}"
    yield f"packed-tail-A | {packed} {tail} {a}"
    yield f"V-tail-A | {s['V']} {tail} {a}"
    fields = {"group": g, "V": s["V"], "multi_batch": s["B"] > 1, "packed": packed, "tail": tail,
              "partial_pack": partial, "odd_key_heads": s["HK"] % 2 == 1}
    attrs = {"L2": l2, "gate": gate, "sigmoid_neg": (sigmoid, neg), "exp2": exp2, "A": a}
    for field, v in fields.items():
        for name, val in attrs.items():
            yield f"interaction | {field}={v} {name}={val}"


def signature(s):
    return json.dumps(s, sort_keys=True, separators=(",", ":"))


def valid_gate_input(row):
    s = spec(row)
    return s.get("g_distribution") == ("normal" if s["use_gate_in_kernel"] else "negative_half_normal")


# Match the current input profile and seed for each historical ID.
pins = {signature(spec(c)): c["id"] for c in FULL if c["id"] in REGRESSION}


@lru_cache(maxsize=3000)
def classify(raw):
    s = json.loads(raw)
    keys = set(scenarios(s))
    witness = pins.get(signature(s))
    if witness is not None:
        keys.add(f"history | {witness}")
    return keys


def categories(row):
    raw = next(x["range_values"] for x in row["inputs"] if x["name"] == "case_spec")
    return classify(raw)


targets = set().union(*(categories(c) for c in FULL if is_supported(c)))
SCENARIOS = {label: (lambda c, key=label: key in categories(c)) for label in sorted(targets)}


class PrepareSmokeTest(unittest.TestCase):
    def test_coverage(self):
        group, = json.loads((FOLDER / "arch35/cases.json").read_bytes())
        rows = group["cases"]
        self.assertEqual(len(rows), 72)
        self.assertTrue(all(is_supported(row) for row in rows))
        self.assertTrue(all(valid_gate_input(row) for row in rows))
        self.assertEqual(len(targets), 352)
        self.assertEqual({key for key in targets if key.startswith("gate_input |")}, {
            f"gate_input | gate={gate} {dtype} {distribution}" for dtype in ("bf16", "fp32")
            for gate, distribution in ((False, "negative_half_normal"), (True, "normal"))
        })
        self.assertEqual({key for key in targets if key.startswith("external_L2_A |")}, {
            f"external_L2_A | gate={gate} {feature}" for gate in (False, True)
            for feature in ("B=2", "B=4", "odd_HK", "packed_tail")
        })
        hits = [categories(row) for row in rows]
        self.assertEqual(set().union(*hits), targets)
        # Every selected input carries at least one unique witness.
        for i, row in enumerate(rows):
            with self.subTest(case=row["id"]):
                self.assertTrue(hits[i] - set().union(*hits[:i], *hits[i + 1:]))

    def test_replay(self):
        by_id = {c["id"]: c for c in FULL}
        with tempfile.TemporaryDirectory() as tmp:
            for name, count in (("smoke", 72), ("regression", 308), ("full", 2608)):
                out = Path(tmp) / f"{name}.json"
                subprocess.run([sys.executable, str(FOLDER / f"gen_{OP}.py"), "--smoke-arch", "arch35",
                                "--subset", name, "--output", str(out)], check=True)
                group, = json.loads(out.read_bytes())
                rows = group["cases"]
                self.assertEqual(group["count"], count)
                self.assertTrue(group["require_fp64_golden"])
                self.assertEqual(len(rows), count)
                self.assertEqual(len({c["id"] for c in rows}), count)
                if name == "smoke":
                    self.assertTrue(group == json.loads((FOLDER / "arch35/cases.json").read_bytes())[0])
                if name == "regression":
                    self.assertTrue(REGRESSION <= {c["id"] for c in rows})
                for c in rows:
                    original = by_id[c["id"]]
                    self.assertEqual(c["inputs"], original["inputs"])
                    self.assertEqual(c["default_seed"], original["default_seed"])
                    self.assertEqual(c["standard"]["acc"], {"cv_fused_double_benchmark": {
                        "max_re_ratio": 5, "avg_re_ratio": 1.5, "root_mean_squared_ratio": 1.5,
                    }})


if __name__ == "__main__":
    unittest.main()
