"""Build the arch35 state-update, short-sequence, and joint-contract smoke groups."""

import itertools
import json
import random

OP = "chunk_gated_delta_rule_fwd_h"
GATE_GROUP = f"{OP}-A5-gate-state"
JOINT_GROUP = f"{OP}-A5-joint-contract"
REFERENCE = "executor_gdn_fwd_h_state.py"

# Reviewed BSND designs, ordered by original design ID. Each expands to bf16
# and fp16 (consecutive IDs) and a range of sequence lengths; seeds follow IDs.
# Each tuple is (first ID, design label, B, HK, HV, V, chunk size).
_SHORT_SEQUENCE_DESIGNS = (
    (0, "noGVA_V128_13_T512", 1, 4, 4, 128, 64),
    (2, "noGVA_V128_13_cs128_T512", 1, 4, 4, 128, 128),
    (8, "GVA_V256_28_T2048", 1, 16, 32, 256, 64),
    (10, "GVA_V256_28_cs128_T2048", 1, 16, 32, 256, 128),
    (12, "GVA_V128_26_T3584", 1, 4, 32, 128, 128),
    (14, "GVA_V128_26_cs64_T3584", 1, 4, 32, 128, 64),
    (20, "GVA_V256_33_T4480", 1, 16, 48, 256, 128),
    (22, "GVA_V256_33_cs64_T4480", 1, 16, 48, 256, 64),
    (28, "noGVA_V128_14_T640", 4, 8, 8, 128, 64),
    (30, "noGVA_V128_15_T640", 4, 16, 16, 128, 64),
    (32, "noGVA_V128_16_T640", 4, 32, 32, 128, 64),
    (34, "noGVA_V128_14_cs128_T640", 4, 8, 8, 128, 128),
    (36, "noGVA_V128_15_cs128_T640", 4, 16, 16, 128, 128),
    (38, "noGVA_V128_16_cs128_T640", 4, 32, 32, 128, 128),
    (44, "GVA_V256_23_cs128_T4096", 1, 21, 63, 256, 128),
    (50, "GVA_V256_23_T4160", 1, 21, 63, 256, 64),
    (52, "GVA_V128_30_cs64_T64", 4, 4, 32, 128, 64),
    (60, "noGVA_V128_05_T512", 4, 4, 4, 128, 64),
    (68, "noGVA_V128_05_cs128_T512", 4, 4, 4, 128, 128),
    (84, "noGVA_V128_19_T8192", 1, 32, 32, 128, 64),
    (86, "GVA_V128_25_T8192", 1, 16, 32, 128, 64),
    (88, "GVA_V256_27_T4096", 1, 2, 64, 256, 64),
    (90, "noGVA_V128_19_cs128_T8192", 1, 32, 32, 128, 128),
    (92, "GVA_V128_25_cs128_T8192", 1, 16, 32, 128, 128),
    (94, "GVA_V256_27_cs128_T4096", 1, 2, 64, 256, 128),
    (96, "noGVA_V128_17_T16384", 1, 16, 16, 128, 64),
    (100, "GVA_V256_24_T8192", 1, 8, 32, 256, 128),
    (102, "noGVA_V128_17_cs128_T16384", 1, 16, 16, 128, 128),
    (106, "GVA_V256_24_cs64_T8192", 1, 8, 32, 256, 64),
    (108, "noGVA_V128_18_T32768", 1, 8, 8, 128, 64),
    (110, "noGVA_V128_18_cs128_T32768", 1, 8, 8, 128, 128),
    (144, "GVA_V128_30_scaled", 4, 4, 32, 128, 128),
)
# Preserve original numbering for the cases retired from CI after precision runs.
_GATE_EXCLUSIONS = {54, 57, 60, 63, 66, 69}
_JOINT_EXCLUSIONS = {
    15, 18, 23, 33, 46, 47, 50, 58, 63, 68, 75, 79, 80,
    87, 91, 95, 96, 100, 107, 109, 121, 144, 158, 167, 177, 179,
}


def _base_spec(design, dtype, length):
    first_id, label, batch, hk, hv, width, chunk = design
    case_id = first_id + int(dtype == "fp16")
    return dict(name=f"BSND_{label}_scaled", dtype=dtype, B=batch, HK=hk, HV=hv,
                T=length, K=128, V=width, chunk_size=chunk, op=OP, case_id=case_id,
                seed=20260817 + case_id, route="ascendc", soc="ascend950")


def _gate_specs():
    for mode, state, final, trans, meta, length in itertools.product(
        ("g", "gk"), ("none", "fp32"), (False, True), (False, True),
        ("dense", "auto", "explicit"), (31, 64, 65),
    ):
        spec = _base_spec(_SHORT_SEQUENCE_DESIGNS[0], "bf16", length)
        spec.update(B=1, HK=1, HV=1, mode=mode, state_dtype=state, output_final_state=final,
                    state_v_first=trans, seqlens=None if meta == "dense" else [length // 2, length - length // 2],
                    explicit_chunk_indices=meta == "explicit")
        yield spec


def _short_sequence_specs():
    lengths = (1, 2, 3, 7, 8, 15, 16, 17, 31)
    specs = [_base_spec(design, dtype, length)
             for length, design, dtype in itertools.product(lengths, _SHORT_SEQUENCE_DESIGNS, ("bf16", "fp16"))]
    # Historical selection takes the smallest 200 shapes, alternating dtype for
    # each design. A stable sort keeps the original length/design order on ties.
    specs.sort(key=lambda s: s["B"] * s["T"] * s["HV"])
    for spec in specs[:200]:
        spec.update(output_final_state=False, state_v_first=False)
        yield spec


def _joint_specs():
    combinations = list(itertools.product(
        ("g", "gk", "both"), (64, 128), (128, 256), ("bf16", "fp16"),
        ("bf16", "fp16", "fp32"), ("bf16", "fp16", "fp32"),
        (False, True), (False, True), (False, True), (0, 1, 2), (-1, 0, 1),
    ))
    random.Random(243).shuffle(combinations)
    base = next(_gate_specs())
    del base["seqlens"]
    for mode, chunk, width, dtype, gate, state, initial, final, trans, meta, tail in combinations:
        if gate not in (dtype, "fp32") or state not in ((dtype, "fp32") if initial else ("fp32",)):
            continue
        yield dict(base, mode=mode, chunk_size=chunk, V=width, T=chunk + tail, dtype=dtype,
                   gate_dtype=gate, state_dtype=state, with_initial=initial,
                   output_final_state=final, state_v_first=trans, packed=meta > 0,
                   explicit_chunk_indices=meta == 2)


def _case(case_id, name, spec, standard):
    from smoke_manifest import atk_case, atk_input

    inputs = [
        atk_input("low_precision_marker", spec["dtype"], [0, 0], marker=True, backward=True),
        atk_input("fp32_marker", "fp32", [0, 0], marker=True, backward=True),
        atk_input("case_spec", "non_param", json.dumps(spec, separators=(",", ":"))),
    ]
    for field in ("dtype", "B", "HK", "HV", "T", "K", "V", "chunk_size",
                  "case_id", "seed", "soc", "route"):
        inputs.append(atk_input(field, "string" if isinstance(spec[field], str) else "int", spec[field]))
    return atk_case(case_id, name, spec["seed"], inputs, standard)


def build_smoke_groups(standard, *, retired_only=False):
    from smoke_manifest import make_group

    gates = [_case(i, f"{GATE_GROUP}-{i:03}", spec, standard) for i, spec in enumerate(_gate_specs())]
    selected_gates = [case for case in gates if (case["id"] in _GATE_EXCLUSIONS) == retired_only]
    joint = [
        _case(i, f"{JOINT_GROUP}-{i:03}", spec, standard)
        for i, spec in enumerate(itertools.islice(_joint_specs(), 192))
        if (i in _JOINT_EXCLUSIONS) == retired_only
    ]
    gate_group = make_group(GATE_GROUP, REFERENCE, "native", selected_gates)
    joint_group = make_group(JOINT_GROUP, REFERENCE, "native", joint)
    if retired_only:
        return [gate_group, joint_group]

    short = [_case(i, f"{OP}_increment_a5_{i:04}", spec, standard)
             for i, spec in enumerate(_short_sequence_specs())]
    return [
        gate_group,
        make_group(f"{OP}-A5-generated", REFERENCE, "native", short),
        joint_group,
        make_group("pr50-gate-A5-0", REFERENCE, "native", [gates[20], gates[119]]),
    ]
