"""ATK harness for the public RecoverSSM TensorList operator."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "scripts"))
from tensor_list_fixtures import empty_nd, freeze_case, restore, verify_case_outputs
from gen_kda_recoverssm_commit_compact_fused import PROFILES
from reference import golden

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
LAYERS = 128
FIXTURES = {
    "ordinary": ("pcw", "fdff3b11a5c84955ed3058d29523fb20ad0d36bda0c2f360a8f28025b4bb3354",
                 "a3574af42d73e79d101427851c735af93ee887e68a13f74e7df6d56a7e78040e"),
    "boundary": ("pwc", "2444d097cf3fca581eeda8844282a3b173e7c751772814094b70bb44d05b2791",
                 "17be76a1ff662b704c1d29cbd15ae480c697df9322afa7169136be3c8fa03061"),
}


def model_inputs(kind, state_dtype, conv_dtype, device):
    stem, input_hash, decay_hash = FIXTURES[kind]
    archive = HERE / "benchmark_inputs" / f"{stem}.npz"
    decay_file = archive.with_name(f"{stem}-decay.npy")
    for path, digest in ((archive, input_hash), (decay_file, decay_hash)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen input hash mismatch: {path}")
    with np.load(archive, allow_pickle=False) as data:
        values = {name: torch.from_numpy(data[name]) for name in data.files}
    conv = values["conv"].to(conv_dtype)
    if kind == "boundary":
        conv = conv.transpose(1, 2).contiguous()
    rows = values["state_indices"].long()
    corr = values["correction"][rows].contiguous()
    key = values["kg"][rows, :, :, 0, :].bfloat16().contiguous()
    decay = torch.from_numpy(np.load(decay_file, allow_pickle=False)).bfloat16().contiguous()
    lengths = values["commit_lens"]
    plan = [values["state_indices"], lengths, values["final_indices"]]
    if kind == "boundary":
        boundary = values["boundary_indices"]
        crosses = boundary >= 0
        plan.extend((lengths * ~crosses, lengths * crosses, boundary, values["boundary_lens"]))

    def replicate(page):
        pool = empty_nd((LAYERS, *page.shape), page.dtype, device)
        pool.view(LAYERS, -1).copy_(page.flatten().to(device))
        return pool

    conv_pool = replicate(conv)
    state_pool = empty_nd((LAYERS, *values["base"].shape), state_dtype, device)
    for layer in range(LAYERS):
        state_pool[layer].view(-1).copy_((values["base"] + layer / 1024).flatten().to(state_dtype))
    pages = tuple(pool.unbind() for pool in (conv_pool, state_pool, replicate(corr), replicate(key), replicate(decay)))
    return pages, (conv_pool, state_pool), tuple(v.to(device, dtype=torch.int32) for v in plan)


def check_rejected(kind, operator, pages, plan, options):
    pages = [list(group) for group in pages]
    plan = list(plan)
    options = dict(options)
    state = pages[1][0]
    status = 161002
    if kind == "empty-list":
        pages[1].clear()
        status, reason = 161001, ""
    elif kind == "layer-count":
        pages[0].pop()
        reason = "layers"
    elif kind == "shape":
        pages[1][1] = pages[1][1][..., :-1]
        reason = "Expected"
    elif kind == "stride":
        dense = empty_nd(state.shape, state.dtype, state.device)
        dense.view(-1).copy_(state.flatten())
        pages[1][1] = dense
        reason = "layer 0 stride"
    elif kind.startswith("tail-"):
        group = {"tail-state": 1, "tail-correction": 2, "tail-key": 3, "tail-decay": 4}[kind]
        if kind in ("tail-key", "tail-decay"):
            pages[group] = [page[..., :1].expand_as(page) for page in pages[group]]
        else:
            pages[group] = [page.as_strided(page.shape, (*page.stride()[:-1], 2)) for page in pages[group]]
        reason = "expected last-axis stride 1"
    elif kind == "mixed-dtype":
        pages[1][1] = state.flatten().bfloat16().view(state.shape)
        reason = "Layer 1"
    elif kind == "key-dtype":
        pages[3] = [page.flatten().float().view(page.shape) for page in pages[3]]
        reason = "BF16"
    elif kind == "correction-dtype":
        pages[2] = [page.flatten().bfloat16().view(page.shape) for page in pages[2]]
        reason = "FP32"
    elif kind == "nd-format":
        import torch_npu

        pages[1][0] = torch_npu.npu_format_cast(state.contiguous(), 0)
        assert torch_npu.get_npu_format(pages[1][0]) == 0
        reason = "Expected ND storage format"
    elif kind == "overlap":
        pitch = (*state.stride()[:-2], 0, state.stride(-1))
        pages[1] = [page.as_strided(page.shape, pitch) for page in pages[1]]
        reason = "Overlapping writable elements"
    elif kind == "head-ratio":
        pages[1] = [page[:, :3] for page in pages[1]]
        reason = "HK dividing HV"
    elif kind == "missing-boundary":
        options["align_mode"] = True
        status, reason = 161001, ""
    elif kind == "vector-rank":
        plan[0] = plan[0].unsqueeze(0)
        reason = "Expected INT32"
    elif kind == "vector-dtype":
        plan[1] = plan[1].long()
        reason = "INT32"
    elif kind == "record-count":
        pages[3] = [page[:4] for page in pages[3]]
        reason = "R>=B"
    elif kind == "history":
        pages[0] = [page[..., :2] for page in pages[0]]
        reason = "0<=S<=W"
    else:
        raise ValueError(f"Unknown negative fixture: {kind}")
    try:
        operator(*pages, *plan, **options)
    except RuntimeError as exc:
        if f"GetWorkspaceSize failed: {status}" not in str(exc) or reason not in str(exc):
            raise AssertionError(f"{kind}: unexpected ACLNN rejection") from exc
    else:
        raise AssertionError(f"{kind}: ACLNN accepted invalid input")


@register("executor_kda_recoverssm_commit_compact_fused")
class FunctionApi(BaseApi):
    def init_by_input_data(self, input_data):
        device = input_data.kwargs["state_indices"].device
        fixture, layout, *fields = self.task_result.case_config.name.split("_")
        if fixture in ("accuracy", "negative"):
            state, conv, seed = fields
        else:
            kind, state, conv = fields
        self.accuracy_case = None
        self.negative = None
        dtype, conv_dtype = DTYPES[state], DTYPES[conv]
        self.reference = device.type == "cpu"
        if fixture in ("accuracy", "negative"):
            profile = dict(PROFILES[layout]) if fixture == "accuracy" else dict(slots=3, layout="PCW")
            slots = profile.pop("slots")
            aligned = profile.pop("aligned", False)
            self.accuracy_case = freeze_case(dtype, slots, aligned, conv_dtype, seed=int(seed), **profile)
            self.negative = layout if fixture == "negative" else None
            self.pages, self.page_owners, self.plan = restore(self.accuracy_case, device)
            self.owners = (*self.page_owners[0], *self.page_owners[1])
            self.options = dict(align_mode=self.accuracy_case["aligned"], null_block_id=0)
            self.conv_count = len(self.pages[0])
        elif fixture == "model":
            self.pages, self.owners, self.plan = model_inputs(kind, dtype, conv_dtype, device)
            self.options = dict(align_mode=kind == "boundary", null_block_id=-1)
            self.conv_count = 1
        else:
            slots = {"ordinary": 3, "boundary": 17, "empty": 0}[kind]
            case = freeze_case(dtype, slots, kind != "ordinary", conv_dtype, layout=layout.upper())
            self.pages, owners, self.plan = restore(case, device)
            self.owners = (*owners[0], *owners[1])
            self.options = dict(align_mode=kind != "ordinary", null_block_id=0)
            self.conv_count = len(self.pages[0])
        self.initial = tuple(t.view(-1).clone() for t in self.owners)
        self.used = False
        if not self.reference:
            from fla_npu.ops.ascendc import kda_recoverssm_commit_compact_fused
            self.operator = kda_recoverssm_commit_compact_fused

    @torch.inference_mode()
    def __call__(self, input_data, with_output=False):
        if not hasattr(self, "used"):
            self.init_by_input_data(input_data)
        if self.used:
            for out, initial in zip(self.owners, self.initial):
                out.view(-1).copy_(initial)
        self.used = True
        if self.negative:
            if not self.reference:
                check_rejected(self.negative, self.operator, self.pages, self.plan, self.options)
            # A successful record means the DUT returned the expected ACLNN error.
            return torch.ones(1, dtype=torch.int32, device=self.plan[0].device)
        if self.reference:
            golden(*self.pages, *self.plan, **self.options)
        else:
            self.operator(*self.pages, *self.plan, **self.options)
            if self.task_result.mssanitizer:
                # Complete the launch before ATK reads the per-case scanner log.
                torch.npu.synchronize(self.plan[0].device)
                return ()
        if self.accuracy_case and not self.reference:
            cpu, expected, plan = restore(self.accuracy_case, "cpu")
            golden(*cpu, *plan, **self.options)
            verify_case_outputs(self.accuracy_case, cpu, expected, self.page_owners)
        return tuple(t.view(torch.int16) for t in self.owners[:self.conv_count]) + self.owners[self.conv_count:]
