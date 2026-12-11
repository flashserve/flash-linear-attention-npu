"""Empty-sequence semantics at the DAV_2201 training entry."""
import os
from pathlib import Path
import runpy

import pytest
import torch


@pytest.fixture(scope="module")
def gdn():
    device_name = os.getenv("GDN_TEST_DEVICE")
    if not device_name:
        pytest.skip("set GDN_TEST_DEVICE for NPU execution")
    import torch_npu  # noqa: F401

    device = torch.device(device_name)
    if not torch.npu.get_device_name(device).startswith(("Ascend910B", "Ascend910C", "Ascend910_93")):
        pytest.skip("targets DAV_2201 FP16 C64")
    example = Path(__file__).resolve().parents[3] / "examples/flash_gated_delta_rule.py"
    parallel = os.environ.get("TRITON_ALL_BLOCKS_PARALLEL")
    entry = runpy.run_path(str(example))["flash_gated_delta_rule"]
    if parallel is None:
        os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
    else:
        os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = parallel
    return entry, device


@pytest.mark.parametrize(
    ("bounds", "width", "state_dtype", "return_state", "state_loss", "norm", "v_first"),
    [
        ((0, 15, 15, 65), 128, torch.float32, True, True, True, False),
        ((0, 0, 15, 65, 65), 60, torch.float16, True, True, True, False),
        ((0, 15, 15, 15, 81), 128, None, True, True, True, False),
        ((0, 15, 15, 65), 60, torch.float32, False, False, True, False),
        ((0, 0, 65), 128, torch.float32, True, False, True, False),
        ((0, 15, 15, 80), 128, torch.float32, True, True, False, False),
        ((0, 0, 15, 80, 80), 60, torch.float16, True, True, False, False),
        ((0, 15, 15, 80), 128, torch.float32, True, True, True, True),
        ((0, 0, 15, 80, 80), 60, torch.float16, True, True, True, True),
        ((0, 15, 15, 80), 128, torch.float32, True, True, False, True),
        ((0, 0, 15, 80, 80), 60, torch.float16, True, True, False, True),
    ],
)
def test_c64_packed_empty_sequences(gdn, bounds, width, state_dtype, return_state, state_loss, norm, v_first):
    op, device = gdn
    live = [i for i, (start, end) in enumerate(zip(bounds, bounds[1:])) if start < end]
    compact = (0, *(bounds[i + 1] for i in live))
    seqs, tokens = len(bounds) - 1, bounds[-1]
    torch.manual_seed(42)
    qkv = [torch.rand((1, 2, tokens, width), dtype=torch.float16, device=device) for _ in range(3)]
    if not norm:
        qkv = [x * 0.15 for x in qkv]
    gate = -torch.rand((1, tokens, 2), device=device)
    beta = torch.rand_like(gate).sigmoid()
    h0 = None
    if state_dtype is not None:
        h0 = torch.randn((seqs, 2, width, width), dtype=state_dtype, device=device) * 0.05
    work = [x.requires_grad_() for x in (*qkv, gate, beta)]
    do = torch.randn_like(qkv[2].transpose(1, 2).contiguous())
    dht = torch.randn((seqs, 2, width, width), device=device, dtype=state_dtype or torch.float32)
    for i in live:
        dht[i].zero_()

    def run(offsets, state, state_grad):
        args = tuple(work) + ((state.requires_grad_(),) if state is not None else ())
        o, ht = op(*work, initial_state=state, output_final_state=return_state,
                   cu_seqlens=torch.tensor(offsets, device=device), chunk_size=64,
                   use_qk_l2norm_in_kernel=norm, state_v_first=v_first)
        gradients = torch.autograd.grad((o, ht), args, (do, state_grad)) if state_loss else (
            torch.autograd.grad(o, args, do))
        return o, ht, gradients

    actual_o, actual_ht, actual_grads = run(bounds, h0, dht)
    expected_o, expected_ht, expected_grads = run(
        compact, None if h0 is None else h0.detach()[live], dht[live])
    torch.testing.assert_close(actual_o, expected_o)
    for actual, expected in zip(actual_grads[:5], expected_grads[:5]):
        torch.testing.assert_close(actual, expected)
    if return_state:
        expected = torch.zeros_like(dht) if h0 is None else h0.detach().clone()
        expected[live] = expected_ht
        torch.testing.assert_close(actual_ht, expected)
        for i in set(range(seqs)) - set(live):
            torch.testing.assert_close(actual_ht[i], expected[i], rtol=0, atol=0)
    else:
        assert actual_ht is None
    if h0 is not None:
        expected = dht.clone() if state_loss else torch.zeros_like(h0)
        expected[live] = expected_grads[-1]
        torch.testing.assert_close(actual_grads[-1], expected)
        for i in set(range(seqs)) - set(live):
            torch.testing.assert_close(actual_grads[-1][i], expected[i], rtol=0, atol=0)


def test_c64_packed_forward_reads_offsets_once(gdn, monkeypatch):
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd

    _, device = gdn
    qkv = torch.zeros((1, 1, 65, 128), dtype=torch.float16, device=device)
    gate = -torch.ones((1, 65, 1), dtype=torch.float32, device=device)
    offsets = torch.tensor([0, 65], dtype=torch.int64, device=device)
    original_cpu = torch.Tensor.cpu
    offset_copies = 0

    def count_cpu(tensor, *args, **kwargs):
        nonlocal offset_copies
        if tensor.device == offsets.device and tensor.data_ptr() == offsets.data_ptr():
            offset_copies += 1
        return original_cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", count_cpu)
    options = dict(layout="NTD", chunk_indices=(0, 0, 0, 1))
    actual = npu_chunk_gated_delta_rule_fwd(qkv, qkv, qkv, gate, -gate, cu_seqlens=offsets, **options)
    expected = npu_chunk_gated_delta_rule_fwd(qkv, qkv, qkv, gate, -gate, cu_seqlens=[0, 65], **options)
    assert offset_copies == 1
    torch.testing.assert_close(actual[0], expected[0])
