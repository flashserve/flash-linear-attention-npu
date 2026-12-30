# SPDX-License-Identifier: BSD-3-Clause
"""Align ATK accuracy candidates with the public FlashGdnFwd constraints."""

from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY


def _align_metadata(inputs, tokens, compact):
    # Keep repeated boundaries: empty sequences still occupy initial/terminal state rows.
    cu = inputs["cu_seqlens"]
    middle = sorted(min(item.range_values, tokens) for item in cu[1:-1])
    boundaries = [0, *middle, tokens]
    for item, value in zip(cu, boundaries):
        item.range_values = value

    # Exercise both implicit chunk enumeration and explicit, sequence-local indices.
    if compact:
        del inputs["chunk_indices"]
    else:
        chunk = inputs["chunk_size"].range_values
        element = inputs["chunk_indices"][0]
        inputs["chunk_indices"] = [
            element.model_copy(update={"range_values": value})
            for seq, (start, end) in enumerate(zip(boundaries, boundaries[1:]))
            for block in range((end - start + chunk - 1) // chunk)
            for value in (seq, block)
        ]
    return len(boundaries) - 1


@GENERATOR_REGISTRY.register("generator_flashgdn_fwd")
class FlashGdnFwdGenerator(CaseGenerator):
    def after_case_config(self, case_config):
        inputs = {(item[0] if isinstance(item, list) else item).name: item for item in case_config.inputs}
        design = {item.name: item for item in self.config.inputs}
        layout = inputs["layout"].range_values
        q = inputs["q"]
        batch, hk, tokens = q.shape[:3]
        hv = inputs["v"].shape[1]
        if hv % hk:
            hv = hk

        # Rank 3 implies packed input. BSND/BNSD always retain a physical batch axis.
        packed = len(q.shape) == 3 or layout in ("TND", "NTD")
        compact = len(q.shape) == 3 and layout not in ("BSND", "BNSD")
        if packed:
            batch = 1
            sequences = _align_metadata(inputs, tokens, compact)
        else:
            sequences = batch
            del inputs["cu_seqlens"], inputs["chunk_indices"]
        prefix = [] if compact else [batch]
        for name, heads in (("q", hk), ("k", hk), ("v", hv)):
            axes = [heads, tokens] if layout in ("BNSD", "NTD") else [tokens, heads]
            inputs[name].shape = [*prefix, *axes, 128]
        for name in ("g", "beta"):
            inputs[name].shape = [*prefix, tokens, hv]
        inputs["initial_state"].shape = [sequences, hv, 128, 128]

        norm = inputs["use_qk_l2norm_in_kernel"].range_values
        gate = inputs["use_gate_in_kernel"].range_values
        sigmoid = inputs["use_beta_sigmoid_in_kernel"].range_values
        for name, enabled in (("q", norm), ("k", norm), ("g", gate), ("beta", sigmoid)):
            inputs[name].range_values = design[name].ranges.valid.values[int(enabled)]
        if not sigmoid:
            inputs["allow_neg_eigval"].range_values = False
        for name in ("a_log", "dt_bias"):
            if gate:
                inputs[name].shape = [hv]
            else:
                del inputs[name]
        for name in ("initial_state", "dt_bias"):
            if name in inputs and inputs[name].range_values == "default":
                del inputs[name]
        case_config.inputs = list(inputs.values())
        return case_config
