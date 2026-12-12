"""Compare the public Ascend 950 operator with the CPU oracle, including mutable buffers."""
import argparse
import importlib.util
from pathlib import Path
import sys

import torch


def load_reference():
    root = Path(__file__).resolve().parents[1] / "atk" / "glm_kda_recover_ssm" / "scripts"
    spec = importlib.util.spec_from_file_location("glm_kda_recover_ssm", root / "glm_kda_recover_ssm.py")
    reference = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reference
    spec.loader.exec_module(reference)
    spec = importlib.util.spec_from_file_location("glm_cases", root / "test_reference.py")
    cases = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cases)
    return reference.run, cases.inputs


def compare(device, *, deferred, capacity, state_type, channels_first, hidden=128, heads=2, pad=False, batch=2):
    from fla_npu.ops.ascendc import npu_glm_kda_recover_ssm

    oracle, inputs = load_reference()
    lengths = (capacity, capacity) if deferred else (3, capacity)
    if batch == 1:
        lengths = (capacity,)
    args = inputs(lengths, capacity, state_type, channels_first, hidden, heads)
    # A nonzero offset and stride distinguish a logical index tensor from a flattened page table.
    pages = torch.tensor([-1, 3, -1, 0 if pad else 1][:2*batch], dtype=torch.int32)
    args[14] = pages[1::2]
    if deferred:
        args[15] = None
        args[17] = torch.tensor([0, 3, 0, 1], dtype=torch.int32)
    else:
        args[16] = None
    args[7] = args[7].to(torch.float32 if deferred else torch.bfloat16)
    data = [x.to(device) if isinstance(x, torch.Tensor) else x for x in args]
    data[14] = pages.to(device)[1::2]
    supplied_out = torch.empty_like(data[0])
    for step in range(2 if deferred else 1):
        want = oracle(*args)
        previous_device = [buf.cpu() for buf in data[10:13]]
        previous_conv = data[9].cpu()
        out = npu_glm_kda_recover_ssm(
            *data[:15], conv_num_accepted=data[15], record_rows=data[16], pending=data[17],
            lower_bound=data[18], norm_eps=data[19], out=supplied_out)
        assert out.data_ptr() == supplied_out.data_ptr()
        actual = (out.cpu(), *(x.cpu() for x in data[9:13]))
        for got, expected in zip(actual, want):
            torch.testing.assert_close(got, expected, rtol=0.02, atol=0.02)
        # History copied in BF16 must be bit-exact. Newly projected tokens are
        # BF16 dot products with FP32 accumulation, and use the projection tolerance.
        for b, page in enumerate(args[14].tolist()):
            if page <= 0:
                continue
            accepted = int(args[17][args[16][b]]) if deferred else int(args[15][b])
            offset = max(0, accepted - 1)
            assert torch.equal(actual[1][page, :, :2], previous_conv[page, :, offset+1:offset+3])
            end = lengths[b] + 2
            assert torch.equal(actual[1][page, :, end:], previous_conv[page, :, end:])
        for page in set(range(len(previous_conv))) - set(args[14].tolist()):
            assert torch.equal(actual[1][page], previous_conv[page])
        if not deferred:
            assert torch.equal(actual[2], args[10])
        for record, before, expected, device_before in zip(actual[2:], args[10:13], want[2:], previous_device):
            for slot in range(before.shape[0]):
                if torch.equal(before[slot], expected[slot]):
                    assert torch.equal(record[slot], device_before[slot])
        if deferred and step == 0:
            args[9:13] = want[1:]
            # Next call with the same device buffers and a different accepted prefix.
            args[17] = torch.tensor([0, capacity, 0, 0], dtype=torch.int32)
            data[17].copy_(args[17])
        print(f"deferred={deferred} Q={capacity} H={hidden} N={heads} step={step+1}: passed", flush=True)


def check_packed_projection(device, lengths=(2, 6), hidden=5120, heads=48):
    from fla_npu.ops.ascendc import npu_glm_kda_recover_ssm

    oracle, inputs = load_reference()
    args = inputs(lengths, max(lengths), torch.float32, True, hidden, heads)
    shape = (*args[12].shape[:-1], 128)
    caches = {"decay_cache": torch.zeros(shape, dtype=torch.bfloat16),
              "normalized_key_cache": torch.zeros(shape, dtype=torch.bfloat16)}
    expected = oracle(*args, **caches, store_raw_gate=False)
    data = [v.to(device) if torch.is_tensor(v) else v for v in args]
    buffers = {name: v.to(device) for name, v in caches.items()}
    first = None
    for _ in range(3):
        for index in range(9, 13):
            data[index].copy_(args[index])
        for name, buf in buffers.items():
            buf.copy_(caches[name])
        out = npu_glm_kda_recover_ssm(*data[:15], conv_num_accepted=data[15], record_rows=data[16],
                                      lower_bound=args[18], norm_eps=args[19], **buffers, store_raw_gate=False)
        actual = [v.cpu() for v in (out, *data[9:13], *buffers.values())]
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=.02, atol=.02)
        if first is None:
            first = actual
        else:
            assert all(torch.equal(a, b) for a, b in zip(actual, first, strict=True))


def check_derived_records(device, cache_key, store_gate):
    from fla_npu.ops.ascendc import npu_glm_kda_recover_ssm

    oracle, inputs = load_reference()
    args = inputs((6, 6))
    shape = (*args[12].shape[:-1], 128)
    caches = {"decay_cache": torch.full(shape, -3., dtype=torch.bfloat16)}
    if cache_key:
        caches["normalized_key_cache"] = torch.full(shape, -4., dtype=torch.bfloat16)
    data = [v.to(device) if torch.is_tensor(v) else v for v in args]
    buffers = {name: v.to(device) for name, v in caches.items()}
    for step in range(2):
        if step:
            args[14], args[16] = args[14].flip(0), args[16].flip(0)
            args[15], args[17] = None, torch.tensor([0, 3, 0, 6], dtype=torch.int32)
            for i in (14, 15, 16, 17):
                data[i] = args[i].to(device) if args[i] is not None else None
            # Poison redundant raw bytes before Commit so a stale read is visible.
            first = 0 if cache_key else 128
            args[12][..., first:] = 12.
            data[12][..., first:].fill_(12.)
        expected = oracle(*args, **caches, store_raw_gate=store_gate)
        out = npu_glm_kda_recover_ssm(*data[:15], conv_num_accepted=data[15], record_rows=data[16],
                                      pending=data[17], lower_bound=data[18], norm_eps=data[19],
                                      **buffers, store_raw_gate=store_gate)
        observed = [v.cpu() for v in (out, *data[9:13], *buffers.values())]
        for got, want in zip(observed, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=.02, atol=.02)
        if not store_gate:
            assert torch.equal(observed[4][...,128:], args[12][...,128:])
        if step == 0:
            assert torch.equal(observed[2], args[10])
        for v, before in zip(observed[5:], caches.values(), strict=True):
            assert torch.equal(v[[0,2]], before[[0,2]])
        args[9:13] = expected[1:5]
        caches = dict(zip(caches, expected[5:], strict=True))
    print(f"two rounds passed: cached_key={cache_key} store_raw_gate={store_gate}", flush=True)


def check_invalid(device):
    from fla_npu.ops.ascendc import npu_glm_kda_recover_ssm
    _, inputs = load_reference()
    for problem in ("missing_counts", "deferred_without_rows", "deferred_bf16_state", "wrong_in_projection"):
        args = inputs((6, 6))
        if problem == "missing_counts":
            args[15] = None
        elif problem == "wrong_in_projection":
            args[1] = args[1][:-1]
        else:
            args[17] = torch.zeros(4, dtype=torch.int32)
            if problem == "deferred_without_rows":
                args[16] = None
            else:
                args[10] = args[10].bfloat16()
        data = [x.to(device) if isinstance(x, torch.Tensor) else x for x in args]
        try:
            npu_glm_kda_recover_ssm(*data[:15],conv_num_accepted=data[15],record_rows=data[16],
                                    pending=data[17],lower_bound=data[18],norm_eps=data[19])
        except RuntimeError as exc:
            if "161001" not in str(exc) and "161002" not in str(exc):
                raise
        else:
            raise AssertionError(f"Invalid input accepted: {problem}")
    args = inputs((6, 6))
    data = [x.to(device) if isinstance(x, torch.Tensor) else x for x in args]
    cache = torch.empty_like(data[11], dtype=torch.bfloat16)
    for kwargs in ({"normalized_key_cache": cache}, {"decay_cache": cache.float()},
                   {"decay_cache": cache[:, :, :-1]}, {"decay_cache": cache, "normalized_key_cache": cache.float()}):
        try:
            npu_glm_kda_recover_ssm(*data[:15], conv_num_accepted=data[15], record_rows=data[16],
                                    lower_bound=data[18], norm_eps=data[19], **kwargs)
        except RuntimeError as exc:
            if "161001" not in str(exc) and "161002" not in str(exc):
                raise
        else:
            raise AssertionError(f"Invalid cache contract accepted: {tuple(kwargs)}")
    print("eight invalid input contracts rejected", flush=True)


if __name__ == "__main__":
    import torch_npu

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--model", action="store_true", help="include H=4096, N=64")
    flags = parser.parse_args()
    torch.npu.set_device(flags.device)
    dev = torch.device("npu", flags.device)
    compare(dev, deferred=False, capacity=6, state_type=torch.bfloat16, channels_first=False, pad=True)
    compare(dev, deferred=False, capacity=8, state_type=torch.float32, channels_first=True)
    compare(dev, deferred=True, capacity=6, state_type=torch.float32, channels_first=False)
    compare(dev, deferred=True, capacity=8, state_type=torch.float32, channels_first=True)
    # Cross both the 16-head panel boundary and the 16-token output tile boundary.
    for heads in (15, 16, 17):
        compare(dev, deferred=False, capacity=17, state_type=torch.float32, channels_first=True,
                hidden=160, heads=heads)
    check_invalid(dev)
    for cached_key in (False, True):
        for store_gate in (False, True):
            check_derived_records(dev, cached_key, store_gate)
    if flags.model:
        check_packed_projection(dev)
        check_packed_projection(dev, lengths=(5, 6), hidden=4096, heads=64)
        # Large input weights with a partial 1024-wide K panel and a partial 64-column panel.
        check_packed_projection(dev, lengths=(3, 5), hidden=3840, heads=48)
        check_packed_projection(dev, lengths=(8, 9), hidden=512, heads=16)
        for deferred in (False, True):
            compare(dev, deferred=deferred, capacity=6, state_type=torch.float32, channels_first=True,
                    hidden=4096, heads=64, batch=1)
