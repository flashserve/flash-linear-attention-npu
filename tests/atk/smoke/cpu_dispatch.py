"""Dispatch CPU references before their raw outputs are cached."""

import importlib.util
import json
import sys

import torch


def load_reference(root, suite):
    from atk.tasks.api_execute.base_api import BaseApi

    op = suite["op"]
    directory = root / op
    sys.path[:0] = [str(directory), str(root / "common"), str(root)]
    spec = importlib.util.spec_from_file_location("verified_smoke_reference", directory / suite["reference"])
    reference = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reference
    spec.loader.exec_module(reference)
    if op == "chunk_kda_fwd":
        return reference, reference.PublicForwardApi
    if op == "chunk_kda_fwd_fused":
        return reference, reference.ChunkKdaFwdApi
    return reference, getattr(reference, "StateApi", None) or getattr(reference, "FunctionApi", BaseApi)


def tensors(outputs):
    if torch.is_tensor(outputs):
        return (outputs,)
    return tuple(t for t in outputs if torch.is_tensor(t))


def recurrent_spec(case):
    return json.loads(case.get_input_data_config(name="case_spec").range_values)


def finalize_inputs(reference, input_data):
    inputs = reference._prepare(input_data.kwargs)
    reference._clear_aqk_upper_(inputs)
    return inputs


def cpu_outputs(op, reference, case, input_data, high, default_call):
    if op == "recurrent_gated_delta_rule":
        outputs = reference.run_cpu(recurrent_spec(case), high)
    elif op == "chunk_kda_fwd_finalize":
        outputs = reference.run_cpu(finalize_inputs(reference, input_data), high_precision=high)
    else:
        outputs = default_call(input_data, True)
    return tensors(outputs)
