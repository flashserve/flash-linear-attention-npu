"""Generate public-call migration cases, without changing the ATK matrix."""
import argparse
import json
from pathlib import Path


def cases():
    result = []
    def add(name, op, **kw):
        spec = dict(id=f"{op}_{name}", operator=op, final_state=False)
        spec.update(kw)
        result.append(spec)

    for op in ("gdn_fwd", "gdn_bwd", "kda_fwd", "kda_bwd"):
        for ratio in range(1, 17):
            add(f"gva_r{ratio}", op, hk=3, hv=3 * ratio)
    for op in ("gdn_fwd", "gdn_bwd", "kda_fwd", "kda_bwd"):
        add("dense", op)
        add("bsnd_tail", op, layout="BSND", batch=2, tokens=131)
        add("bf16_gates", op, beta_dtype="bfloat16", gate_dtype="bfloat16")
        add("mixed_beta", op, beta_dtype="bfloat16")
        add("norm_sigmoid", op, norm=True, sigmoid=True)
        add("recompute", op, save=False, states=False)
        add("ntd_varlen", op, layout="NTD", tokens=131, cu_seqlens=[0, 1, 66, 131])
        add("tnd_varlen", op, layout="TND", tokens=131, cu_seqlens=[0, 1, 66, 131])
        add("exp_toggle", op, use_exp2=op.startswith("gdn"))
    for op in ("gdn_fwd", "kda_fwd"):
        add("state", op, initial_state=True, **{"final_state": True})
        add("state_v_first", op, initial_state=True, state_v_first=True,
            **{"final_state": True})
    for op in ("kda_fwd", "kda_bwd"):
        add("gate_no_bias", op, gate=True, bias=False)
        add("unsafe_gate", op, gate=True, safe_gate=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-shapes", action="store_true", help="Generate the eight F1/V1 issue cases instead")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    matrix = cases()
    if args.model_shapes:
        matrix = []
        for op in ("gdn_fwd", "gdn_bwd", "kda_fwd", "kda_bwd"):
            for shape in ("F1", "V1"):
                spec = dict(id=f"{op}_{shape}", operator=op, final_state=False,
                            hk=16, hv=32, tokens=11264 if shape == "F1" else 65536)
                if shape == "V1":
                    spec.update(layout="TND", cu_seqlens=list(range(0, 65537, 1024)))
                matrix.append(spec)
    for spec in matrix:
        (args.out / (spec["id"] + ".json")).write_text(json.dumps(spec, indent=2) + "\n")
    (args.out / "index.json").write_text(json.dumps([s["id"] for s in matrix], indent=2) + "\n")


if __name__ == "__main__":
    main()
