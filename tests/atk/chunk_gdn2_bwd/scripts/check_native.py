"""Check A3 dense BF16 against FP64 and the general GDN2 backward path."""
import argparse

import torch

from check_tiled import GRADIENTS, check_case


def check_layout(index, batch, time, heads, kind):
    """Compare identical independent gates and saved tensors in both layouts."""
    from fla_npu.ops.ascendc import npu_chunk_gdn2_bwd

    torch.manual_seed(4107 + index)
    count = (time + 63) // 64
    shape = (batch, time, heads, 128)

    def draw(dims, scale=0.045):
        return (torch.randn(dims) * scale).bfloat16().npu()

    q, k, v, do = [draw(shape) for _ in range(4)]
    b, w = [torch.rand(shape).bfloat16().npu() for _ in range(2)]
    x = torch.randn(shape) * 0.12 - 3.5
    if kind == "strong":
        x[..., ::5] = 50.0
    g = x.bfloat16().npu()
    eye = torch.eye(64).repeat(batch, heads, count, 1)[:, :, :time]
    akk = (eye + torch.randn_like(eye) * 0.002).bfloat16().npu()
    aqk = draw(eye.shape, 0.001)
    opts = dict(
        chunk_size=64,
        use_gate_in_kernel=True,
        safe_gate=True,
        lower_bound=-5.0,
        initial_state=draw((batch, heads, 128, 128), 0.01).float(),
        dht=draw((batch, heads, 128, 128), 0.02).float(),
    )
    if kind != "plain":
        opts.update(
            A_log=(torch.randn(heads) * 0.04).npu(),
            dt_bias=(torch.randn(heads * 128) * 0.05).npu(),
        )
    sources = (q, k, v, b, w, g, opts["initial_state"], opts.get("A_log"), opts.get("dt_bias"))
    for saved in (False, True):
        caches = {}
        if saved:
            caches = dict(
                w_wy=draw((batch, heads, time, 128)),
                v_new=draw((batch, heads, time, 128)),
                h=draw((batch, count, heads, 128, 128)),
            )

        def run(erase):
            return npu_chunk_gdn2_bwd(
                q, k, v, g, erase, w, do, akk, aqk, disable_recompute=saved, **opts, **caches
            )

        # Widening the erase gate is exact and selects the general input layout.
        reference = run(b.float())
        actual = run(b)
        assert len(actual) == len(reference) == len(GRADIENTS)
        for name, ref, result, src in zip(GRADIENTS, reference, actual, sources):
            label = f"layout={index} saved={saved} {name}"
            if src is None:
                assert result is None and ref is None, label
                continue
            assert result is not None and ref is not None, label
            assert result.shape == src.shape and result.dtype == src.dtype, label
            torch.testing.assert_close(
                result.cpu().float(),
                ref.cpu().to(src.dtype).float(),
                atol=4e-4,
                rtol=0.03 if src.dtype == torch.bfloat16 else 0.012,
                msg=lambda message: f"{label} {message}",
            )
        for repeat in range(3):
            again = run(b)
            assert len(again) == len(actual)
            for name, first, current in zip(GRADIENTS, actual, again):
                label = f"layout={index} saved={saved} repeat={repeat} {name}"
                if first is None:
                    assert current is None, label
                else:
                    assert current is not None and torch.equal(current, first), label
        print("LAYOUT PASS", index, saved, batch, time, heads, kind, flush=True)


def main():
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.set_num_threads(3)
    device = torch.npu.get_device_name(args.device)
    if not device.startswith(("Ascend910C", "Ascend910_93")):
        raise RuntimeError(f"This regression requires an Ascend A3 device, got {device}")

    # Even case indices select KV order. All three gates, including raw g,
    # must be BF16 before producing both the FP64 reference and the caches.
    cases = (
        (1, "sigmoid"),
        (32, "sigmoid"),
        (33, "sigmoid"),
        (63, "sigmoid"),
        (64, "saturated"),
        (65, "sigmoid"),
        (129, "sigmoid"),
    )
    for i, (length, activation) in enumerate(cases):
        check_case(
            2 * i, torch.bfloat16, 64, length, activation, False, False, gate_dtype=torch.bfloat16
        )

    # Cross the 64-chunk workspace window once and twice, including a tail.
    layouts = (
        (1, 64, 1, "plain"),
        (3, 129, 2, "raw"),
        (1, 128, 8, "strong"),
        (1, 511, 32, "raw"),
        (1, 444, 24, "raw"),
        (2, 127, 33, "raw"),
        (1, 4097, 2, "raw"),
        (1, 8321, 3, "raw"),
        (1, 4099, 31, "raw"),
        (1, 4097, 8, "raw"),
        (1, 4161, 24, "raw"),
        (1, 4097, 32, "raw"),
    )
    for i, case in enumerate(layouts):
        check_layout(i, *case)


if __name__ == "__main__":
    main()
