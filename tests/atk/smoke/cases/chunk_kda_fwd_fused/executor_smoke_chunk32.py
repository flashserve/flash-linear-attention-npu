"""Keep the PR53 FP64 result before its ATK publication cast to FP32.

The vendored executor is unchanged. Inputs, CPU formulas, DUT invocation and
visible output selection come from that executor; only the golden output dtype
differs, as required by the smoke runner's require_fp64_golden contract.
"""

import torch

import executor_chunk_kda_fwd_chunk32 as upstream


class ChunkKdaFwdApi(upstream.ChunkKdaFwdApi):
    def __call__(self, input_data, with_output=False):
        if not self.high_precision:
            return super().__call__(input_data, with_output)
        outputs = upstream._torch_fp64_golden(self.inputs, self.spec)
        selected = upstream._selected_output_names()
        visible = tuple(
            output
            for name, output in zip(upstream._OUTPUT_NAMES, outputs)
            if torch.is_tensor(output) and (selected is None or name in selected)
        )
        if not visible or any(not torch.isfinite(output).all().item() for output in visible):
            raise RuntimeError("PR53 golden returned empty or nonfinite outputs")
        return visible
