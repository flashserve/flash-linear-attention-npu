"""Compare complete NPU backing storages (including holes) against CPU replay."""

import argparse
import ctypes
import inspect
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stride_cases import make_view, run_case


def expect_parameter_error(spec, device, *details):
    try:
        run_case(spec, device, False)
    except RuntimeError as exc:
        if not all(detail in str(exc) for detail in ("161002", *details)):
            raise
    else:
        raise AssertionError(f"Expected ACLNN parameter error for {details}")


def check_descriptor_tables(device):
    from fla_npu.ops.ascendc import _stable

    dispatcher = _stable._op("npu_kda_recoverssm_commit_compact_fused")
    spec = dict(layout="pcw", strided="all")

    def invoke(*args):
        tables = [make_view(x.cpu(), (2,) * x.ndim, 3, device)[0] for x in args[:7]]
        return dispatcher(*tables, *args[7:])

    with patch.object(_stable, "_op", return_value=invoke):
        actual = run_case(spec, device, False)
    for result, expected in zip(actual, run_case(spec, "cpu", True)):
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    print("PASS strided ACLNN address and stride tables", flush=True)

    names = ("stateBases", "correctionBases", "correctionBlockStrides", "convBases",
             "convBlockStrides", "convChannelStrides", "convTokenStrides")
    for index, name in enumerate(names):
        for invalid in ("dtype", "shape"):
            def bad_table(*args):
                tables = list(args[:7])
                table = tables[index]
                tables[index] = (table.int() if invalid == "dtype" else
                                 torch.empty((2, 3), dtype=table.dtype, device=table.device))
                return dispatcher(*tables, *args[7:])

            with patch.object(_stable, "_op", return_value=bad_table):
                expect_parameter_error(spec, device, name, "INT64", "got", "INT32" if invalid == "dtype" else "[2,3]")
    print("PASS all seven ACLNN tables reject wrong dtype and shape (14 checks)", flush=True)

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
    from aclnn_error_probe import reject_workspace

    # Stable takes required tensors. Only the raw workspace query can express a missing descriptor.
    sample = torch.zeros(1, dtype=torch.int64, device=device)
    for missing, name in enumerate(names):
        def arguments(context):
            handle = context.tensor(sample, "present")
            tensors = [handle] * 17
            tensors[missing] = None
            return [*tensors, *map(ctypes.c_int64, (1, 1, 1, 1, 1, 1, 0)), None, handle, handle]

        try:
            reject_workspace("aclnnKdaRecoverssmCommitCompactFused", arguments)
        except RuntimeError as exc:
            assert "161001" in str(exc) and name in str(exc) and "null" in str(exc), str(exc)
        else:
            raise AssertionError(f"Missing {name} was accepted")
    print("PASS all seven null ACLNN tables report their names (161001)", flush=True)

    def query_only(*args):
        def raw(context):
            tensors = [context.tensor(t, str(i)) for i, t in enumerate(args[:17])]
            attrs = list(args[17:24])
            descriptors = args[24].tolist()
            if field == "dtype":
                descriptors[3 + 3] = 27  # Actual initial_state[0] is FP32.
            elif field == "HK":
                pos = next(i for i in range(3, len(descriptors), 10) if descriptors[i] == 3)
                descriptors[pos + 7] += 1
            else:
                attrs[3 if field == "channels" else 4] = 2**31
            return [*tensors, *map(ctypes.c_int64, attrs), context.int_array(descriptors), tensors[7], tensors[9]]
        reject_workspace("aclnnKdaRecoverssmCommitCompactFused", raw)

    with patch.object(_stable, "_op", return_value=query_only):
        for field, detail in (("dtype", "initial_state[0]"), ("HK", "tensor shape"),
                              ("channels", "channels"), ("history", "history")):
            expected = ("2147483647", "2147483648") if field in ("channels", "history") else ("descriptor",)
            expect_parameter_error(spec, device, detail, *expected)
    print("PASS ACLNN descriptor contradictions and INT32 convolution limits (4 workspace queries)", flush=True)

    def split_cache(*args):
        return dispatcher(*args[:11], args[11].clone(), *args[12:])

    with patch.object(_stable, "_op", return_value=split_cache):
        expect_parameter_error(spec, device, "k/g", "shared=false")
    print("PASS ACLNN rejects separate K/G storage (161002)", flush=True)


def check_layout_errors(device):
    from fla_npu.ops.ascendc import _stable

    details = ("conv_state_layout", "0 (PCW)", "1 (PWC)")
    expect_parameter_error(dict(layout="unknown", tokens=4), device, *details, "got -1")
    print("PASS public API rejects unknown layout (161002)", flush=True)

    dispatcher = _stable._op("npu_kda_recoverssm_commit_compact_fused")

    def invalid_layout_code(*args):
        return dispatcher(*args[:-3], 7, *args[-2:])

    with patch.object(_stable, "_op", return_value=invalid_layout_code):
        expect_parameter_error(dict(layout="pwc"), device, *details, "got 7")
    print("PASS ACLNN rejects layout code 7 (161002)", flush=True)

    expect_parameter_error(dict(layout="pcw", tokens=9), device, "dimensions", "0 <= S <= W")
    print("PASS ACLNN rejects cache capacity larger than history (161002)", flush=True)


def check_request_and_layer_contracts(device):
    from fla_npu.ops import ascendc
    from fla_npu.ops.ascendc import _stable
    from reference import replay_layer

    # Only the last record is valid. The first two blocks must retain their bytes.
    state = torch.arange(3, dtype=torch.float32)[:, None, None, None].expand(3, 1, 128, 128).clone()
    conv = torch.arange(3, dtype=torch.float32).reshape(3, 1, 1)
    corr = torch.zeros(3, 1, 1, 128)
    packed = torch.zeros(1, 3, 1, 1, 2, 128)
    packed[..., 0, 0] = 1
    plan = [(-1, 1, 0, -1, 0), (3, 1, 0, -1, 0), (0, -1, 1, -1, 0),
            (0, 2, 1, -1, 0), (0, 1, 3, -1, 0), (0, 1, 1, 1, 1), (0, 1, 1, -1, 1),
            (0, 1, 1, -2, 0), (0, 1, 1, 2, 0), (0, 1, 2, -1, 0)]
    wanted_state, wanted_conv = state.clone(), conv.clone()
    wanted_state[2].copy_(state[0])
    wanted_conv[2].copy_(conv[0])
    reference = replay_layer(state, conv, corr, packed[0], plan, "pcw")
    assert torch.equal(reference[0], wanted_state) and torch.equal(reference[1], wanted_conv)

    st, cv, co = [state.to(device)], [conv.to(device)], [corr.to(device)]
    k, g = packed.to(device).unbind(-2)
    requests = [torch.tensor(col, dtype=torch.int32, device=device) for col in zip(*plan)]
    call = ascendc.kda_recoverssm_commit_compact_fused
    signature = inspect.signature(_stable.npu_kda_recoverssm_commit_compact_fused)
    assert list(signature.parameters) == ["initial_state", "conv_state", "correction", "k", "g", "state_indices",
                                          "commit_lens", "final_state_indices", "boundary_state_indices",
                                          "boundary_recovery_lens", "conv_state_layout"]
    layout = signature.parameters["conv_state_layout"]
    assert layout.kind == inspect.Parameter.KEYWORD_ONLY and layout.default is inspect.Parameter.empty
    before = (st[0]._version, cv[0]._version)
    assert call(st, cv, co, k, g, *requests, conv_state_layout="PCW") is None
    assert before == (st[0]._version - 1, cv[0]._version - 1)
    assert torch.equal(st[0].cpu(), wanted_state) and torch.equal(cv[0].cpu(), wanted_conv)
    for name in ("kda_recoverssm_commit_compact_fused", "npu_kda_recoverssm_commit_compact_fused"):
        assert ascendc.MUTATED_ARGUMENTS[name] == ("initial_state", "conv_state")
    print("PASS mixed invalid/valid requests, full storages and mutation versions", flush=True)

    def rejected(fn, *details):
        try:
            fn()
        except RuntimeError as exc:
            if not all(value.lower() in str(exc).lower() for value in ("161002", *details)):
                raise
        else:
            raise AssertionError(f"Expected structured rejection: {details}")

    def invoke(s=st, c=cv, correction=co, args=requests):
        return call(s, c, correction, k, g, *args, conv_state_layout="PCW")

    wrong = [*requests]
    wrong[1] = requests[1].long()
    rejected(lambda: invoke(args=wrong), "commit_lens", "INT64", "INT32")
    sparse_cpu = requests[0].cpu().to_sparse()
    rejected(lambda: invoke(args=[sparse_cpu, *requests[1:3]]), "state_indices", "device")
    rejected(lambda: invoke(args=[requests[0].unsqueeze(0), *requests[1:3]]), "state_indices")
    rejected(lambda: invoke(args=requests[:4]), "boundary_recovery_lens")
    rejected(lambda: invoke(args=[*requests[:3], None, requests[4]]), "boundary_state_indices")
    # Bypass the public wrapper and inject the same bad descriptor into ACLNN.
    dispatcher = _stable._op("npu_kda_recoverssm_commit_compact_fused")
    def wrong_direct(*args):
        return dispatcher(*args[:13], wrong[1], *args[14:])
    with patch.object(_stable, "_op", return_value=wrong_direct):
        rejected(invoke, "commit_lens", "INT64", "INT32")
    rejected(lambda: invoke(c=[]), "conv_state", "got 0")
    rejected(lambda: invoke(s=[st[0], st[0][:, :, :, :64]], c=cv*2, correction=co*2),
             "initial_state[1]", "128", "64")
    rejected(lambda: invoke(s=st*2, c=cv*2, correction=[co[0], co[0].half()]),
             "correction[1]", "FLOAT16")
    rejected(lambda: invoke(s=[st[0].half()]), "initial_state", "FP32", "FLOAT16")
    rejected(lambda: invoke(c=[conv]), "conv_state[0]", "device", "-1")
    rejected(lambda: invoke(s=[None]), "initial_state[0]", "non-tensor")
    rejected(lambda: invoke(c=[cv[0].squeeze(-1)]), "conv_state[0]", "rank 3", "got 2")
    for role, index in (("initial_state", 1), ("conv_state", 0)):
        states, convs = list(st * 2), list(cv * 2)
        writable = states if role == "initial_state" else convs
        writable[index] = writable[index].detach().requires_grad_()
        versions = [tensor._version for tensor in states + convs]
        rejected(lambda: invoke(s=states, c=convs, correction=co * 2),
                 f"{role}[{index}]", "requires_grad=False", "requires_grad=True")
        assert versions == [tensor._version for tensor in states + convs]
    print("PASS writable gradients reach ACLNN before mutation (161002)", flush=True)
    print("PASS public and direct dtype, empty list and heterogeneous later layers", flush=True)


def check_rounding_and_formats(device):
    from fla_npu.ops.ascendc import kda_recoverssm_commit_compact_fused as commit
    from reference import replay_layer, snapshot_errors

    a5 = "950" in torch.npu.get_device_name(device)
    state = torch.zeros((1, 2, 128, 128))
    state[..., 0] = -0.6230200529098511
    corr = torch.full((1, 2, 1, 128), 0.93)
    conv = torch.zeros((1, 2, 1))
    packed = torch.zeros((2, 1, 2, 1, 2, 128))
    packed[..., 0, 0] = 0.67
    packed[..., 0, 1] = (1 - 0.67**2)**0.5
    plan = [(0, 1, 0, -1, 0)]
    expected, _ = replay_layer(state, conv, corr, packed[0], plan, "pcw", fused_fp32=a5)
    golden_col = 7.996740168891847e-05 if a5 else 7.998943328857422e-05
    assert expected[0, 0, 0, 0].item() == golden_col
    req = [torch.tensor([v], dtype=torch.int32, device=device) for v in plan[0]]
    k, g = packed.to(device).unbind(-2)
    convs = [conv.to(device) for _ in range(2)]
    corrs = [corr.to(device) for _ in range(2)]
    states = [state.to(device) for _ in range(2)]
    commit(states, convs, corrs, k, g, *req, conv_state_layout="PCW")
    for tensor in states:
        _, bad = snapshot_errors(tensor.cpu(), expected)
        assert not bad.any(), f"FP32 cancellation failures: {bad.sum().item()}"
    print("PASS FP32 cancellation against the selected rounding contract", flush=True)
    if a5:
        return  # This backend only permits base formats.
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    try:
        torch.npu.config.allow_internal_format = True
        for layer in (0, 1):
            states = [state.to(device) for _ in range(2)]
            states[layer] = torch_npu.npu_format_cast(states[layer], 29)
            backups = [x.cpu().clone() for x in states + convs]
            versions = [x._version for x in states + convs]
            try:
                commit(states, convs, corrs, k, g, *req, conv_state_layout="PCW")
            except RuntimeError as exc:
                assert all(s in str(exc) for s in ("161002", f"initial_state[{layer}]", "format 29")), str(exc)
            else:
                raise AssertionError("FRACTAL_NZ was accepted")
            for actual, saved, version in zip(states + convs, backups, versions):
                assert actual._version == version and torch.equal(actual.cpu(), saved)
        print("PASS first and second FRACTAL_NZ states rejected before mutation", flush=True)
    finally:
        torch.npu.config.allow_internal_format = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.set_num_threads(2)
    check_rounding_and_formats(f"npu:{args.device}")
    check_request_and_layer_contracts(f"npu:{args.device}")
    for layout in ("pcw", "pwc"):
        cases = [dict(strided=name) for name in ("state", "correction", "conv", "kg", "0", "1", "2", "3", "4", "all")]
        cases += [dict(strided="all", bf16=True), dict(strided="all", tokens=0), dict(strided="all", broadcast=True)]
        cases.append(dict(strided="all", omit_boundary=True))
        cases.extend([dict(strided="none", key_heads=2, value_heads=4),
                      dict(strided="all", key_heads=2, value_heads=6, tokens=17, history=20, bf16=True)])
        if layout == "pcw":
            cases.append(dict(strided="all", layers=33))  # More tasks than the 950PR AIV count.
        for case in cases:
            spec = dict(layout=layout, fused_fp32="950" in torch.npu.get_device_name(args.device), **case)
            expected = run_case(spec, "cpu", True)
            actual = run_case(spec, f"npu:{args.device}", False)
            for a, e in zip(actual, expected):
                bits = torch.int16 if e.dtype == torch.bfloat16 else torch.int32
                torch.testing.assert_close(a.cpu().view(bits), e.view(bits), rtol=0, atol=0)
            print("PASS", spec, flush=True)
    check_descriptor_tables(f"npu:{args.device}")
    check_layout_errors(f"npu:{args.device}")
    for hk, hv in ((2, 3), (0, 2), (4, 2)):
        expect_parameter_error(dict(layout="pcw", key_heads=hk, value_heads=hv), f"npu:{args.device}",
                               "multiple", f"HV={hv}", f"HK={hk}")
    print("PASS invalid head groups (161002)", flush=True)


if __name__ == "__main__":
    main()
