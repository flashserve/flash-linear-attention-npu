"""Exercise independent erase/write gates and full and partial tiles on the NPU."""
import argparse

import torch

from check_training_caches import golden, make_caches, on_device


GRADIENTS = ("dq", "dk", "dv", "db", "dw", "dg", "dh0", "dA_log", "ddt_bias")


def check_case(index, dtype, size, length, activation, norm, packed, gate_dtype=None):
    """Check both cache policies against FP64 using the exact input gate precision."""
    from fla_npu.ops.ascendc import npu_chunk_gdn2_bwd

    torch.manual_seed(154600 + index)
    batch, heads, width = 1 if packed else 2, 2, 128
    shape = (batch, length, heads, width)
    q, k, v, do = [(torch.randn(shape) * 0.055).to(dtype) for _ in range(4)]
    b, w = [torch.rand(shape).to(dtype) for _ in range(2)]
    raw = activation != "log"
    safe = raw and activation != "softplus"
    g = torch.randn(shape) * 0.2
    if activation == "log":
        g = -g.abs()
        g[:, 5, :, ::3] = -1000
    elif activation == "saturated":
        g[..., ::2] = 80
        g[..., 1::2] = -80
    else:
        g -= 3.5
    if gate_dtype is not None:
        g = g.to(gate_dtype)

    data = (q, k, v, g, b, w, do)
    sequences = 4 if packed else batch
    state = torch.randn(sequences, heads, width, width) * 0.02
    terminal = torch.randn_like(state) * 0.01
    opts = dict(
        scale=None,
        chunk_size=size,
        use_qk_l2norm_in_kernel=norm,
        use_gate_in_kernel=raw,
        safe_gate=safe,
        lower_bound=-5.0 if safe else None,
        A_log=torch.randn(heads) * 0.05 if raw else None,
        dt_bias=torch.randn(heads * width) * 0.05 if raw else None,
        initial_state=state,
        state_v_first=index % 2 == 1,
    )
    if packed:
        cu = torch.tensor([0, 0, 1, 1 + size, length - 1])
        opts.update(cu_seqlens=cu, cu_seqlens_cpu=cu.clone())

    sources = (q, k, v, b, w, g, state, opts["A_log"], opts["dt_bias"])
    for saved in (False, True):
        caches, records = make_caches(data, opts, saved)
        expected = golden(data, opts, terminal, records if saved else None)
        if not packed and length % size == 0:
            # Multiplying by zero cannot remove a NaN in the unused triangle.
            for key in ("Akk", "Aqk"):
                blocks = caches[key].view(-1, size, size)
                blocks.masked_fill_(torch.ones(size, size, dtype=torch.bool).triu(1), torch.nan)
        out = npu_chunk_gdn2_bwd(
            *[t.npu() for t in data],
            dht=terminal.npu(),
            disable_recompute=saved,
            **on_device(opts),
            **on_device(caches),
        )
        assert len(out) == len(expected) == len(GRADIENTS)
        for name, actual, ref, src in zip(GRADIENTS, out, expected, sources):
            label = f"case={index} saved={saved} {name}"
            if src is None:
                assert actual is None and ref is None, label
                continue
            assert actual is not None and ref is not None, label
            assert actual.dtype == src.dtype and actual.shape == src.shape, label
            torch.testing.assert_close(
                actual.cpu().float(),
                ref.to(src.dtype).float(),
                atol=4e-4,
                rtol=0.03 if dtype == torch.bfloat16 else 0.012,
                msg=lambda message: f"{label} {message}",
            )
        mode = "saved" if saved else "recompute"
        print("PASS", index, dtype, size, activation, mode, "g", g.dtype, flush=True)


def main():
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.set_num_threads(4)
    cases = (
        (64, 128, "sigmoid", False, False),
        (32, 96, "sigmoid", False, False),
        (64, 128, "saturated", False, False),
        (64, 131, "sigmoid", False, True),
        (32, 71, "log", False, True),
        (64, 67, "softplus", True, False),
    )
    # Exercise a first ACLNN tiling call without any preceding casts.
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        for index, case in enumerate(cases):
            check_case(index, dtype, *case)


if __name__ == "__main__":
    main()
