# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Minimal coverage of the KDA forward composition's reachable template keys."""
SEEDS = [20260812, 31415, 271828]


def composition_specs(seed):
    index = 0
    for gate in ("bf16", "fp32"):
        for beta in ("bf16", "fp32"):
            # The original Prepare tiler rejects safe_gate=True without kernel gate.
            for safe, in_kernel in [(False, False), (False, True), (True, True)]:
                for save in (False, True):
                    # Each Prepare dtype/gate/output key occurs once. Orthogonal
                    # bits cover the H dense/varlen, final-state and V-first keys.
                    packed = bool(index & 2)
                    yield dict(seed=seed, tokens=8192, hk=2, ratio=16, layout="BSND",
                               cu=list(range(0, 8193, 1024)) if packed else None,
                               gate_dtype=gate, beta_dtype=beta,
                               options=dict(safe_gate=safe, use_gate_in_kernel=in_kernel,
                                            disable_recompute=save, output_final_state=bool(index & 4),
                                            state_v_first=bool(index & 8), return_intermediate_states=save))
                    index += 1
