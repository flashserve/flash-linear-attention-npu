"""Freeze the four test_kda Verify + Group Commit cases on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


CASES = {
    # conv_state_dim_first, use_request_indices, lower_bound, align_mode
    "baseline": (False, False, None, False),
    "all-features": (True, True, -5.0, True),
    "request-indexed": (False, True, -5.0, False),
    "aligned": (True, False, None, True),
}
ROOT = Path(__file__).resolve().parent
SEED = 20260808


def snapshot(tensor):
    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.int16).numpy().view(np.uint16)
    return tensor.numpy()


def make_plan(indexed, aligned):
    seq = torch.arange(2, dtype=torch.int32)
    rows = torch.tensor([1, 3], dtype=torch.int32) if indexed else seq
    accepted = torch.tensor([0, 2, 0, 8] if indexed else [2, 8], dtype=torch.int32)
    source = torch.tensor([5, 6] if aligned else [1, 2], dtype=torch.int32)
    lens = accepted[rows.long()]
    final = source.clone()
    boundary = torch.full_like(source, -1)
    step = torch.zeros_like(source)
    arrays = {"global_num_accepted": accepted, "query_start_loc": seq.new_tensor([0, 8, 16])}
    if indexed:
        arrays["request_indices"] = rows
    if aligned:
        table = torch.full((len(accepted), 2), -1, dtype=torch.int32)
        table[rows.long()] = seq.new_tensor([[1, 5], [2, 6]])
        computed = torch.zeros_like(accepted)
        computed[rows.long()] = 4
        done = computed[rows.long()]
        final = table[rows.long(), ((done + lens) // 8).long()]
        next_step = 8 - done % 8
        crosses = lens >= next_step
        boundary[crosses] = table[rows[crosses].long(), (done[crosses] // 8).long()]
        step[crosses] = next_step[crosses]
        arrays.update(block_table=table, num_computed_tokens=computed)
    arrays.update(state_indices=source, commit_lens=lens, final_state_indices=final,
                  boundary_state_indices=boundary, boundary_recovery_lens=step)
    return arrays


def make_case(dim_first, indexed, lower_bound, aligned):
    torch.manual_seed(SEED)
    p, h, s, k = 7 if aligned else 3, 4, 8, 128
    q, key, v, raw_g = [torch.randn(1, 16, h, k, dtype=torch.bfloat16) for _ in range(4)]
    raw_beta = torch.randn(1, 16, h, dtype=torch.bfloat16)
    data = make_plan(indexed, aligned)
    data.update(q=q, key=key, v=v, raw_g=raw_g, raw_beta=raw_beta)
    def normalize(x):
        x = x.float()
        return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + 1e-6)
    keys, queries = normalize(key)[0], normalize(q)[0] * k**-0.5
    beta = raw_beta.float().sigmoid()[0]
    layers = []
    for layer in range(2):
        a_log = 0.2 * torch.randn(h) + layer * 0.03
        bias = 0.1 * torch.randn(h, k)
        state = 0.01 * torch.randn(p, h, k, k)
        conv = torch.randn((p, 12, 10) if dim_first else (p, 10, 12), dtype=torch.bfloat16)
        gate_input = raw_g[0].float() + bias
        scale = a_log.exp()[:, None]
        gate = (-scale * F.softplus(gate_input) if lower_bound is None
                else lower_bound * torch.sigmoid(scale * gate_input))
        correction = torch.zeros(p, h, s, k)
        packed = torch.zeros(p, h, s, 2, k)
        verify_out = torch.empty_like(v)
        final_state, final_conv = state.clone(), conv.clone()
        conv_src = conv if dim_first else conv.transpose(1, 2)
        conv_dest = final_conv if dim_first else final_conv.transpose(1, 2)
        for seq, src in enumerate(data["state_indices"].tolist()):
            n = int(data["commit_lens"][seq])
            dst = int(data["final_state_indices"][seq])
            bd = int(data["boundary_state_indices"][seq])
            cut = int(data["boundary_recovery_lens"][seq])
            live = state[src]
            for t in range(s):
                pos = seq * s + t
                decayed = live * gate[pos].exp()[:, None, :]
                delta = (v[0, pos].float() - (decayed * keys[pos][:, None]).sum(-1))
                delta *= beta[pos, :, None]
                correction[src, :, t] = delta
                packed[src, :, t, 0] = keys[pos]
                packed[src, :, t, 1] = gate[pos]
                live = decayed + delta[:, :, None] * keys[pos][:, None, :]
                verify_out[0, pos] = (live * queries[pos][:, None]).sum(-1)
                if t + 1 == n:
                    final_state[dst] = live
                if bd >= 0 and t + 1 == cut:
                    final_state[bd] = live
            conv_dest[dst, :, :3] = conv_src[src, :, n - 1:n + 2]
            if bd >= 0:
                conv_dest[bd, :, :3] = conv_src[src, :, cut - 1:cut + 2]
        layers.append(dict(A_log=a_log, dt_bias=bias, initial_state=state, conv_state=conv,
                           correction=correction, kg=packed, expected_verify=verify_out,
                           expected_state=final_state, expected_conv=final_conv))
    for name in layers[0]:
        data[name] = torch.stack([layer[name] for layer in layers])
    return {name: snapshot(value) for name, value in data.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "inputs")
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    manifest = {}
    for name, flags in CASES.items():
        path = args.output_dir / (name + ".npz")
        arrays = make_case(*flags)
        np.savez_compressed(path, **arrays)
        manifest[name] = dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              conv_state_layout="PCW" if flags[0] else "PWC",
                              use_request_indices=flags[1], lower_bound=flags[2], align_mode=flags[3])
        print(name, manifest[name]["sha256"])
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
