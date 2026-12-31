"""ATK harness for the public RecoverSSM TensorList operator."""
import math
import sys
from pathlib import Path

import numpy as np
import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gen_kda_recoverssm_commit_compact_fused import PROFILES

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
LAYERS = 128


# Python argument order for the five TensorLists.
PAGE_DTYPES = (
    (torch.float16, torch.bfloat16),
    (torch.float32, torch.bfloat16),
    (torch.float32,),
    (torch.bfloat16,),
    (torch.bfloat16,),
)


@torch.no_grad()
def golden(conv_layers, state_layers, correction_layers, normalized_key_layers,
           decay_layers, state_indices, state_commit_lens, final_state_indices,
           boundary_commit_lens=None,
           boundary_state_indices=None, boundary_recovery_lens=None,
           *, align_mode=False, null_block_id=-1, return_fp64_state=False):
    """CPU reference for the layered, strided in-place updates.

    When return_fp64_state is False, runs the FP32 benchmark reference and writes
    quantized outputs back into state_layers in-place. When return_fp64_state is
    True, evaluates the recurrence in true FP64 without quantizing intermediate
    or final states and returns the list of FP64 state tensors.
    """
    groups = (conv_layers, state_layers, correction_layers, normalized_key_layers, decay_layers)
    if not state_layers or any(len(group) != len(state_layers) for group in groups):
        raise ValueError("Expected the same positive layer count for all page types")
    for group, allowed in zip(groups, PAGE_DTYPES):
        first = group[0]
        for page in group:
            if (page.device.type != "cpu" or page.dtype not in allowed
                    or page.shape != first.shape or page.dtype != first.dtype):
                raise ValueError("Expected matching CPU pages within each layer group")
    blocks, hv, v, k = state_layers[0].shape
    records, hk, slots, key_dim = normalized_key_layers[0].shape
    batch = state_indices.numel()
    width = conv_layers[0].shape[-1] - slots + 1
    if (min(blocks, hv, hk, batch, width) <= 0 or records < batch or hv % hk
            or (v, k, key_dim) != (128, 128, 128)
            or decay_layers[0].shape != normalized_key_layers[0].shape
            or correction_layers[0].shape != (records, hv, slots, v)
            or conv_layers[0].ndim != 3 or conv_layers[0].shape[0] != blocks
            or conv_layers[0].shape[1] < 1):
        raise ValueError("Incompatible page dimensions")
    vectors = [state_indices, state_commit_lens, final_state_indices]
    if align_mode:
        vectors.extend([boundary_commit_lens,
              boundary_state_indices, boundary_recovery_lens])
    if any(x is None or x.device.type != "cpu" or x.dtype != torch.int32
           or x.shape != (batch,) for x in vectors):
        raise ValueError("Expected one CPU INT32[B] vector for each active plan field")
    plan = []
    for b in range(batch):
        src, steps, dst = (int(x[b]) for x in vectors[:3])
        if steps == 0 or min(src, dst) <= null_block_id:
            continue
        if not (0 <= src < blocks and 0 <= dst < blocks and 0 < steps <= slots):
            raise ValueError("Invalid active commit row")
        boundary, cut = None, 0
        if align_mode:
            aligned, index, length = (int(x[b]) for x in vectors[3:])
            if aligned == steps:
                if not (null_block_id < index < blocks and index >= 0 and 1 <= length <= steps
                        and (index != dst or length == steps)):
                    raise ValueError("Invalid boundary snapshot")
                boundary, cut = index, length
            elif aligned != 0:
                raise ValueError("Invalid boundary commit length")
        plan.append((b, src, steps, dst, boundary, cut))
    fp64_states = [s.double().clone() for s in state_layers] if return_fp64_state else None
    calc_dtype = torch.float64 if return_fp64_state else torch.float32
    for layer_idx, (conv, state, correction, key, decay) in enumerate(zip(*groups)):
        target_state = fp64_states[layer_idx] if return_fp64_state else state
        for b, src, steps, dst, boundary, cut in plan:
            # Capture both overlapping source windows before either destination is written.
            history = conv[src].clone()
            live = target_state[src].to(calc_dtype).clone()
            for t in range(steps):
                keys = key[b, :, t].to(calc_dtype).repeat_interleave(hv // hk, dim=0).unsqueeze(-2)
                scales = decay[b, :, t].to(calc_dtype).repeat_interleave(hv // hk, dim=0).unsqueeze(-2)
                corr = correction[b, :, t].to(calc_dtype).unsqueeze(-1)
                decayed = live * scales
                live = decayed + corr * keys
                if boundary is not None and t + 1 == cut and boundary != dst:
                    target_state[boundary].copy_(live)
                    conv[boundary, :, :width].copy_(history[:, cut - 1:cut - 1 + width])
            target_state[dst].copy_(live)
            conv[dst, :, :width].copy_(history[:, steps - 1:steps - 1 + width])
    return fp64_states


def snapshot_metrics(actual, golden):
    """Compute L1 floating-point metrics on one written state region."""
    if actual.shape != golden.shape or actual.numel() == 0:
        raise ValueError("Expected matching, nonempty state regions")
    if actual.dtype not in (torch.float32, torch.bfloat16) or not golden.is_floating_point():
        raise ValueError("Expected FP32/BF16 output and a floating-point golden")
    if golden.device.type != "cpu":
        raise ValueError("Expected CPU golden")
    a, g = actual.detach().cpu().double(), golden.detach().double()
    if not (torch.isfinite(g).all() and torch.isfinite(a).all()):
        raise ValueError("Nonfinite value in computed state region")
    delta = (a - g).abs()
    relative = delta / (g.abs() + 1e-7)
    return {"MARE": relative.max().item(),
            "MERE": relative.mean().item(),
            "RMSE": delta.square().mean().sqrt().item()}


SNAPSHOT_LIMITS = {"MARE": 5.0, "MERE": 1.5, "RMSE": 1.5}


def check_snapshot(actual, golden):
    """Return metrics and the inclusive per-snapshot CPU comparison verdict."""
    metrics = snapshot_metrics(actual, golden)
    return metrics, all(metrics[name] <= limit for name, limit in SNAPSHOT_LIMITS.items())


def make_inputs(device, dtype, slots, aligned, conv_dtype, *, seed=1729,
                layers=2, value_heads=4, key_heads=2, channels=3, history_extra=2,
                conv_layout="pcw", conv_channel_pad=0, conv_time_pad=0, boundary_l1=False):
    # All values originate on CPU with contiguous PCW or zero-copy PWC (transpose(1, 2)) layout.
    generator = torch.Generator().manual_seed(seed)
    pages = [[] for _ in range(5)]
    backing = [[] for _ in pages]

    def allocate(shape, kind):
        return torch.rand(shape, generator=generator).to(dtype=kind).to(device)

    for _ in range(layers):
        blocks, records = 8, 6
        history = slots + history_extra
        if conv_layout == "pwc":
            conv_owner = allocate((blocks, history + conv_time_pad, channels + conv_channel_pad), conv_dtype)
            conv = conv_owner[:, :history, :channels].transpose(1, 2)
        elif conv_layout == "pcw":
            conv_owner = allocate((blocks, channels + conv_channel_pad, history + conv_time_pad), conv_dtype)
            conv = conv_owner[:, :channels, :history]
        else:
            raise ValueError(f"Unsupported conv_layout: {conv_layout}")
        # Every committed window from block 6 includes three distinct 16-bit payloads.
        # One payload is NaN in both formats. A floating-point conversion could change its bits.
        boundary_time = 0 if boundary_l1 else max(0, min(9, slots) - 1)
        for channel, payload in enumerate((-32768, 1, 0x7FC1)[:channels]):
            time = max(0, slots - 1) if channel < 2 else boundary_time
            if conv_layout == "pwc":
                conv_owner[6, time, channel:channel + 1].view(torch.int16).fill_(payload)
            else:
                conv_owner[6, channel, time:time + 1].view(torch.int16).fill_(payload)
        state = allocate((blocks, value_heads, 128, 128), dtype)
        corr = allocate((records, value_heads, slots, 128), torch.float32)
        key = allocate((records, key_heads, slots, 128), torch.bfloat16)
        decay = allocate((records, key_heads, slots, 128), torch.bfloat16)
        views = (conv, state, corr, key, decay)
        owners = (conv_owner, state, corr, key, decay)
        for group, group_owners, page, owner in zip(pages, backing, views, owners):
            group.append(page)
            group_owners.append(owner)

    def vector(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    # Rows cover a boundary on the source page (L=1 when boundary_l1=True), L=T on the final page,
    # an ordinary in-place write (dst==src), an empty row and a nonnegative sentinel.
    inplace_len = min(3, slots) if boundary_l1 else min(1, slots)
    lengths = [slots, min(2, slots), inplace_len, 0, min(1, slots)]
    plan = [vector([6, 2, 4, 7, 0]), vector(lengths), vector([7, 3, 4, 2, 1])]
    if aligned:
        row0_boundary = min(1, slots) if boundary_l1 else min(9, slots)
        plan.extend((vector([lengths[0], lengths[1], 0, 0, 0]),
                     vector([6, 3, 0, 0, 0]),
                     vector([row0_boundary, lengths[1], 0, 0, 0])))
    written = set() if slots == 0 else ({3, 4, 6, 7} if aligned else {3, 4, 7})
    return pages, backing, plan, written


def bits(tensor):
    return tensor.contiguous().view(torch.uint8)


def freeze_case(dtype, slots, aligned, conv_dtype, **profile):
    pages, backing, plan, written = make_inputs("cpu", dtype, slots, aligned, conv_dtype,
                                                **profile)
    views = [[(tuple(page.shape), page.stride(), page.storage_offset()) for page in group] for group in pages]
    vectors = [(vec._base if vec._base is not None else vec, tuple(vec.shape), vec.stride(), vec.storage_offset())
               for vec in plan]
    return dict(dtype=str(dtype), conv_dtype=str(conv_dtype), slots=slots, aligned=aligned, owners=backing, views=views,
                plan=vectors, written=sorted(written))


def empty_nd(shape, dtype, device):
    # One-dimensional allocation keeps the NPU storage format ND for higher-rank views.
    return torch.empty(math.prod(shape), dtype=dtype, device=device).view(shape)


def restore(case, device):
    owners = [[page.flatten().to(device, copy=True).view(page.shape) for page in group]
              for group in case["owners"]]
    views = [[page.as_strided(*layout) for page, layout in zip(group, layouts)]
             for group, layouts in zip(owners, case["views"])]
    vectors = [base.to(device, copy=True).as_strided(shape, stride, offset)
               for base, shape, stride, offset in case["plan"]]
    return views, owners, vectors


def verify_case_outputs(case, cpu, expected, actual):
    written = case["written"]
    metrics = []
    for role, (owners, targets) in enumerate(zip(actual, expected)):
        for layer, (owner, target) in enumerate(zip(owners, targets)):
            got = owner.to(device="cpu", copy=True)
            if role == 1:
                # Compare written views separately. Every other byte, including
                # holes inside each written block, remains in the exact check.
                view = got.as_strided(*case["views"][role][layer])
                for block in sorted(written):
                    want = cpu[1][layer][block]
                    values, passed = check_snapshot(view[block], want)
                    metrics.append(dict(layer=layer, block=block, **values))
                    if not passed:
                        raise AssertionError(f"state[{layer}][{block}] {values}")
                    view[block].copy_(want)
            if not torch.equal(bits(got), bits(target)):
                raise AssertionError(f"exact storage mismatch for role {role}, layer {layer}")
    return metrics


def model_inputs(kind, state_dtype, conv_dtype, device):
    # Recreate the original PCW fixtures on CPU before copying to each layer.
    batch, heads, slots, dim = 16, 6, 8, 128
    channels, history = 4, 80
    boundary = kind == "boundary"
    blocks = 2 * batch if boundary else batch
    rng = np.random.default_rng(129)

    def sample(shape, std):
        return torch.from_numpy(rng.normal(0, std, shape).astype(np.float32))

    base = sample((blocks, heads, dim, dim), 0.03)
    corr = sample((blocks, heads, slots, dim), 0.05)[:batch]
    kg = sample((blocks, heads, slots, 2, dim), 0.05)[:batch]
    key = kg[..., 0, :].bfloat16().contiguous()
    decay = kg[..., 1, :].double().exp().float()
    if boundary:
        # Preserve the frozen FP32 input at the sole BF16 rounding tie where
        # NumPy exp differs between x86 and AArch64 for this seed.
        decay[7, 5, 0, 81] = 0.994140625
    decay = decay.bfloat16().contiguous()
    conv = torch.arange(blocks * channels * history, dtype=torch.float32).to(conv_dtype)
    if boundary:
        conv = conv.view(blocks, history, channels).transpose(1, 2).contiguous()
    else:
        conv = conv.view(blocks, channels, history)
    rows = torch.arange(batch, dtype=torch.int32)
    lengths = rows % (slots + 1)
    plan = [rows, lengths, rows.clone()]
    if boundary:
        indices = torch.where(lengths > 0, rows + batch, -1)
        plan.extend((lengths.clone(), indices, (lengths + 1) // 2))

    def replicate(page):
        pool = empty_nd((LAYERS, *page.shape), page.dtype, device)
        pool.view(LAYERS, -1).copy_(page.flatten().to(device))
        return pool

    conv_pool = replicate(conv)
    state_pool = empty_nd((LAYERS, *base.shape), state_dtype, device)
    for layer in range(LAYERS):
        state_pool[layer].view(-1).copy_((base + layer / 1024).flatten().to(state_dtype))
    pages = tuple(pool.unbind() for pool in (conv_pool, state_pool, replicate(corr), replicate(key), replicate(decay)))
    return pages, (conv_pool, state_pool), tuple(v.to(device, dtype=torch.int32) for v in plan)


def check_rejected(kind, operator, pages, plan, options):
    pages = [list(group) for group in pages]
    plan = list(plan)
    options = dict(options)
    state = pages[1][0]
    # The generated entry checks missing inputs and dtype before invoking host tiling.
    if kind in ("empty-list", "missing-boundary"):
        status = 161001
    elif kind in ("key-dtype", "correction-dtype", "conv-dtype", "vector-dtype"):
        status = 161002
    else:
        status = 561002
    if kind == "empty-list":
        pages[1].clear()
    elif kind == "layer-count":
        pages[0].pop()
    elif kind == "state-width":
        pages[1] = [page[..., :-1].contiguous() for page in pages[1]]
    elif kind == "vector-length":
        plan[1] = plan[1][:-1]
    elif kind.startswith("tail-"):
        group = {"tail-state": 1, "tail-correction": 2, "tail-key": 3, "tail-decay": 4}[kind]
        if kind in ("tail-key", "tail-decay"):
            pages[group] = [page[..., :1].expand_as(page) for page in pages[group]]
        else:
            pages[group] = [
                torch.empty((*page.shape[:-1], page.shape[-1] * 2), dtype=page.dtype, device=page.device)[..., ::2]
                for page in pages[group]
            ]
    elif kind == "mixed-dtype":
        pages[1][1] = state.flatten().bfloat16().view(state.shape)
    elif kind == "key-dtype":
        pages[3] = [page.flatten().float().view(page.shape) for page in pages[3]]
    elif kind == "correction-dtype":
        pages[2] = [page.flatten().bfloat16().view(page.shape) for page in pages[2]]
    elif kind == "conv-dtype":
        pages[0] = [page.flatten().float().view(page.shape) for page in pages[0]]
    elif kind == "state-rank":
        pages[1] = [page[0] for page in pages[1]]
    elif kind == "head-ratio":
        pages[1] = [page[:, :3].contiguous() for page in pages[1]]
    elif kind == "missing-boundary":
        options["align_mode"] = True
    elif kind == "vector-rank":
        plan[0] = plan[0].unsqueeze(0)
    elif kind == "vector-dtype":
        plan[1] = plan[1].long()
    elif kind == "record-count":
        pages[3] = [page[:4] for page in pages[3]]
    elif kind == "history":
        pages[0] = [page[..., :2].contiguous() for page in pages[0]]
    elif kind == "conv-nonunit-strides":
        pages[0] = [
            torch.empty((page.shape[0], page.shape[1] * 2, page.shape[2] * 2),
                        dtype=page.dtype, device=page.device)[:, ::2, ::2]
            for page in pages[0]
        ]
    else:
        raise ValueError(f"Unknown negative fixture: {kind}")
    try:
        operator(*pages, *plan, **options)
    except RuntimeError as exc:
        msg = str(exc)
        if f"GetWorkspaceSize failed: {status}" not in msg:
            raise AssertionError(f"{kind}: unexpected ACLNN rejection: {msg}") from exc
        if status == 561002 and "Error message:" not in msg:
            raise AssertionError(f"{kind}: missing structured DFX error message: {msg}") from exc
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
        self.fixture = fixture
        self.reference = device.type == "cpu"
        is_golden_task = bool(getattr(self.task_result, "is_benchmark_task", False))
        if device.type == "cpu":
            self.role = "golden" if is_golden_task else "benchmark"
        else:
            self.role = "dut"
        if fixture in ("accuracy", "negative"):
            profile = dict(PROFILES[layout]) if fixture == "accuracy" else dict(slots=3)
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
            case = freeze_case(dtype, slots, kind != "ordinary", conv_dtype)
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
        fp64_states = None
        if self.reference:
            fp64_states = golden(
                *self.pages, *self.plan, **self.options,
                return_fp64_state=(self.role == "golden"),
            )
        else:
            if self.task_result.mssanitizer:
                # Drain fixture copies before launching the sanitized kernel.
                torch.npu.synchronize(self.plan[0].device)
                self.operator(*self.pages, *self.plan, **self.options)
                torch.npu.synchronize(self.plan[0].device)
                return ()
            self.operator(*self.pages, *self.plan, **self.options)
        if self.accuracy_case and not self.reference:
            cpu, expected, plan = restore(self.accuracy_case, "cpu")
            golden(*cpu, *plan, **self.options)
            verify_case_outputs(self.accuracy_case, cpu, expected, self.page_owners)
        conv_outputs = tuple(t.view(torch.int16) for t in self.owners[:self.conv_count])
        if self.role == "golden":
            if self.fixture == "model":
                state_outputs = (torch.stack(fp64_states, dim=0),)
            else:
                state_outputs = tuple(fp64_states)
        else:
            state_outputs = self.owners[self.conv_count:]
        return conv_outputs + state_outputs
