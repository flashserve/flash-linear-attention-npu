"""Run the public in-place operator and the independent per-layer CPU reference."""

import ctypes
import os
import sys
from pathlib import Path

import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reference import replay_layer
from stride_cases import make_view


REQUESTS = ("state_indices", "commit_lens", "final_state_indices",
            "boundary_state_indices", "boundary_recovery_lens")
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def pack_cache(k, g, strided, device):
    if not strided:
        return torch.stack((k, g), dim=-2).to(device).unbind(-2)
    layers, blocks, heads, tokens, width = k.shape
    token_pitch = 576  # k/g start 128 apart; stride 3 puts them in disjoint lanes.
    head_pitch = max(1, tokens) * token_pitch
    block_pitch = heads * head_pitch
    pitch = (blocks * block_pitch, block_pitch, head_pitch, token_pitch, 3)
    gate_pitch = (block_pitch, layers * block_pitch, *pitch[2:])
    backing = torch.full((layers * pitch[0] + width + 9,), 71, dtype=k.dtype)
    backing.as_strided(k.shape, pitch, 2).copy_(k)
    backing.as_strided(g.shape, gate_pitch, 2 + width).copy_(g)
    backing = backing.to(device)
    return backing.as_strided(k.shape, pitch, 2), backing.as_strided(g.shape, gate_pitch, 2 + width)


def prepare_strided(data, configs, view_name, device, reference, memcheck):
    def strided(name):
        return view_name in ("all", name)

    states, convs, corrections, backing, originals = [], [], [], [], []
    layout = data["conv_state_layout"]
    for layer, (state, conv, corr) in enumerate(zip(data["initial_state"], data["conv_state"], data["correction"])):
        for name, tensor, descriptors, steps, offset, group in (
            ("initial_state", state, configs[0], (2, 1, 1, layer + 1), 1, states),
            ("conv_state", conv, configs[1], (2, 2, layer + 2), 3, convs),
            ("correction", corr, configs[2], (2, 1, 2, layer + 2), 2, corrections),
        ):
            # ATK may promote CPU benchmark tensors; replay the declared storage dtype.
            value = tensor.to(device="cpu", dtype=DTYPES[descriptors[layer].dtype])
            axes = steps if strided(name) else (1,) * tensor.ndim
            transposed = name == "initial_state" and layer == 1 and strided(name)
            view, cpu_store, dev_store = make_view(value, axes, offset, device, transposed)
            group.append(view)
            if name != "correction":
                backing.append(dev_store)
                if not reference:
                    originals.append(cpu_store.to(device))
    dtype = DTYPES[configs[3].dtype]
    key, gate = pack_cache(data["k"].to("cpu", dtype), data["g"].to("cpu", dtype), strided("kg"), device)
    batch = data["state_indices"].numel()
    # ATK 26.9 generates each INT32 vector from a scalar value or interval.
    # Give request b its own pair of blocks, preserving -1 for absent boundaries.
    base = 2 * torch.arange(batch, dtype=torch.int32)
    requests = []
    for index, name in enumerate(REQUESTS):
        value = data[name].to(device="cpu", dtype=torch.int32)
        if name in ("state_indices", "final_state_indices", "boundary_state_indices"):
            value = torch.where(value >= 0, value + base, value)
        steps = (index + 2,) if strided(name) else (1,)
        requests.append(make_view(value, steps, index + 1, device)[0])

    if reference:
        return cpu_result(states, convs, corrections, key, gate, requests, layout, backing)

    return make_launch(states, convs, corrections, key, gate, requests, layout, backing, originals, memcheck)


def cpu_result(states, convs, corrections, key, gate, requests, layout, backing):
    plan = list(zip(*(x.tolist() for x in requests)))
    target_soc = os.environ.get("FLA_ATK_SOC", "ascend910b")
    if target_soc not in ("ascend910b", "ascend910_93", "ascend950"):
        raise ValueError(f"FLA_ATK_SOC expected ascend910b, ascend910_93 or ascend950, got {target_soc!r}")
    fused_fp32 = target_soc == "ascend950"
    for layer, (state, conv, corr) in enumerate(zip(states, convs, corrections)):
        cache = torch.stack((key[layer], gate[layer]), dim=-2)
        result, history = replay_layer(state, conv, corr, cache, plan, layout.lower(), fused_fp32=fused_fp32)
        state.copy_(result)
        conv.copy_(history)
    return lambda: tuple(backing)


def track_indirect_storage(launch, states, convs, corrections):
    # ACLNN receives descriptors for layer zero. Later layers are accessed via GM address tables.
    # Report the actual PyTorch allocations to the scanner, once per shared backing storage.
    groups = (states, convs, corrections)
    direct = {group[0].untyped_storage().data_ptr() for group in groups}
    allocations = {}
    for group in groups:
        for tensor in group[1:]:
            storage = tensor.untyped_storage()
            if storage.nbytes() and storage.data_ptr() not in direct:
                allocations[storage.data_ptr()] = storage.nbytes()

    api = ctypes.CDLL(None)
    report_malloc = api.__sanitizer_report_malloc
    report_malloc.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    report_malloc.restype = None
    report_free = api.__sanitizer_report_free
    report_free.argtypes = [ctypes.c_void_p]
    report_free.restype = None

    def checked_launch():
        for address, size in allocations.items():
            report_malloc(address, size)
        try:
            return launch()
        finally:
            try:
                torch.npu.current_stream(states[0].device).synchronize()
            finally:
                for address in allocations:
                    report_free(address)

    return checked_launch


def make_launch(states, convs, corrections, key, gate, requests, layout, backing, originals, memcheck):
    from fla_npu.ops.ascendc import kda_recoverssm_commit_compact_fused

    used = False

    def launch():
        nonlocal used
        if used:
            for out, initial in zip(backing, originals):
                out.copy_(initial)
        used = True
        kda_recoverssm_commit_compact_fused(states, convs, corrections, key, gate, *requests,
                                            conv_state_layout=layout)
        return tuple(backing)
    return track_indirect_storage(launch, states, convs, corrections) if memcheck else launch


def prepare_model(data, reference, memcheck):
    sys.path.insert(0, str(HERE / "scripts"))
    from typical_case import INPUT_DIR, MODEL_HASH, input_digest, load_inputs

    layout = data["conv_state_layout"]
    fixture = load_inputs(INPUT_DIR, layout.lower())
    states, convs, corrections = (data[key] for key in ("initial_state", "conv_state", "correction"))
    if not len(states) == len(convs) == len(corrections) == 128:
        raise ValueError("Expected all 128 frozen model layers")
    device = states[0].device

    def fill(target, source):
        if target.shape != source.shape or target.dtype != source.dtype:
            raise ValueError("ATK descriptor differs from the frozen model input")
        target.copy_(source)

    for layer, (state, conv, corr) in enumerate(zip(states, convs, corrections)):
        fill(state, fixture["base"] + layer / 1024)
        fill(conv, fixture["conv"])
        fill(corr, fixture["correction"])
    requests = [data[name] for name in REQUESTS]
    for target, name in zip(requests, ("state_indices", "commit_lens", "final_indices",
                                       "boundary_indices", "boundary_lens")):
        fill(target, fixture[name])
    cache = fixture["kg"].to(device).repeat(len(states), 1, 1, 1, 1, 1)
    key, gate = cache.unbind(-2)
    for tensor, view in ((data["k"], key), (data["g"], gate)):
        if tensor.shape != view.shape or tensor.dtype != view.dtype:
            raise ValueError("ATK k/g descriptor differs from the shared model cache")
    data["k"], data["g"] = key, gate
    if input_digest(requests, states, corrections, cache, convs) != MODEL_HASH[layout.lower()]:
        raise ValueError(f"{layout}: materialized ATK inputs differ from the frozen A2 model")
    backing = [*states, *convs]
    if reference:
        return cpu_result(states, convs, corrections, key, gate, requests, layout, backing)
    return make_launch(states, convs, corrections, key, gate, requests, layout, backing,
                       [tensor.clone() for tensor in backing], memcheck)


@register("executor_kda_recoverssm_commit_compact_fused")
class FunctionApi(BaseApi):
    @torch.inference_mode()
    def init_by_input_data(self, input_data):
        case = self.task_result.case_config
        data = input_data.kwargs
        if case.name in ("model_pcw", "model_pwc"):
            self.run = prepare_model(data, self.device == "cpu", self.task_result.mssanitizer)
        else:
            view_name = case.name.split("_stride_", 1)[-1]
            self.run = prepare_strided(data, case.inputs, view_name, data["k"].device, self.device == "cpu",
                                       self.task_result.mssanitizer)

    @torch.inference_mode()
    def __call__(self, input_data, with_output=False):
        if not hasattr(self, "run"):
            self.init_by_input_data(input_data)
        return self.run()
