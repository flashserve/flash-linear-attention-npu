"""CPU coverage of ChunkFwdH split dispatch and state propagation."""

import importlib.util
from pathlib import Path
from unittest import mock

import pytest
import torch


_REPO = Path(__file__).resolve().parents[3]
_FLAG = "FLA_NPU_CHUNK_FWD_H_INTRA_CP"
_CHUNK = 64
_DIM = 128


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STABLE = _load_module(
    "fwd_h_stable",
    _REPO / "torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py",
)


def _inputs(tokens, gate_dtype, heads=2):
    # Sparse dyadic inputs make the hand-off check insensitive to CPU GEMM
    # summation order while still producing nonzero and distinct states.
    shape = (1, heads, tokens, _DIM)
    k = torch.zeros(shape, dtype=torch.bfloat16)
    w = torch.zeros_like(k)
    u = torch.zeros_like(k)
    k[0, ::2, :, 0] = 0.125
    k[0, 1::2, :, 1] = -0.0625
    w[0, ::2, :, 0] = 0.0625
    w[0, 1::2, :, 1] = -0.125
    u[0, ::2, :, 2] = 0.5
    u[0, 1::2, :, 3] = -0.25
    u[:, :, _CHUNK::2] *= -0.5
    gk = torch.full(shape, -1, dtype=gate_dtype)
    return k, w, u, gk


def _serial(k, w, u, gk, spans, initial_state=None, state_v_first=False):
    """Replay the native gk-only recurrence with documented BF16 operands."""
    hidden = []
    v_new = torch.empty_like(u)
    final = []
    for index, (start, end) in enumerate(spans):
        if initial_state is None:
            state = torch.zeros((u.shape[1], _DIM, _DIM), dtype=torch.float32)
        else:
            state = initial_state[index]
            if state_v_first:
                state = state.transpose(-1, -2)
        for begin in range(start, end, _CHUNK):
            stop = min(begin + _CHUNK, end)
            chunk_state = state.bfloat16()
            hidden.append(chunk_state)
            result = (
                u[0, :, begin:stop].float()
                - w[0, :, begin:stop].float() @ chunk_state.float()
            ).bfloat16()
            v_new[0, :, begin:stop] = result
            decay = torch.exp2(gk[0, :, stop - 1].float()).unsqueeze(-1)
            state = (
                decay * state
                + k[0, :, begin:stop].float().transpose(-1, -2) @ result.float()
            )
        final.append(state)
    h = torch.stack(hidden).unsqueeze(0)
    final_state = torch.stack(final)
    if state_v_first:
        h = h.transpose(-1, -2).contiguous()
        final_state = final_state.transpose(-1, -2).contiguous()
    return h, v_new, final_state


@pytest.mark.parametrize(
    "output_final_state,state_v_first,gate_dtype,tokens,heads,split",
    [
        (True, False, torch.float32, 193, 2, 128),
        (True, True, torch.bfloat16, 193, 2, 128),
        (False, False, torch.float32, 193, 2, 128),
        (True, False, torch.float32, 11264, 8, 5632),
    ],
)
def test_split_wrapper_matches_unsplit_cpu_recurrence(
    monkeypatch, output_final_state, state_v_first, gate_dtype, tokens, heads, split
):
    k, w, u, gk = _inputs(tokens, gate_dtype, heads)
    monkeypatch.setenv(_FLAG, "1")
    monkeypatch.setattr(
        STABLE, "_chunk_fwd_h_intra_cp_device_supported", lambda device: True
    )
    monkeypatch.setattr(STABLE, "_current_stream_ptr", lambda: 123)

    prefix_final = None

    def native(
        k_arg,
        w_arg,
        u_arg,
        g_arg,
        gk_arg,
        initial,
        output_final,
        size,
        save_new_value,
        cu,
        indices,
        use_exp2,
        v_first,
        stream,
    ):
        nonlocal prefix_final
        assert g_arg is None and v_first == state_v_first
        assert size == _CHUNK and save_new_value and use_exp2 and stream == 123
        if cu is None:
            assert prefix_final is None
            assert initial is indices is None
            assert output_final
            for actual, full in zip((k_arg, w_arg, u_arg, gk_arg), (k, w, u, gk)):
                assert actual.is_contiguous()
                torch.testing.assert_close(actual, full[..., :split, :], rtol=0, atol=0)
            h, val, prefix_final = _serial(
                k_arg, w_arg, u_arg, gk_arg, [(0, split)], state_v_first=state_v_first
            )
            return h, val, prefix_final

        assert k_arg is k and w_arg is w and u_arg is u and gk_arg is gk
        assert cu.tolist() == [0, split, tokens]
        expected_indices = []
        spans = [(0, split), (split, tokens)]
        for seq, (start, end) in enumerate(spans):
            for chunk in range((end - start + _CHUNK - 1) // _CHUNK):
                expected_indices.extend((seq, chunk))
        assert indices.tolist() == expected_indices
        assert initial.shape == (2, heads, _DIM, _DIM)
        assert initial.dtype == torch.float32
        assert torch.count_nonzero(initial[0]) == 0
        assert prefix_final is not None and torch.count_nonzero(prefix_final) > 0
        torch.testing.assert_close(initial[1:], prefix_final, rtol=0, atol=0)
        assert output_final == output_final_state
        h, val, final = _serial(
            k,
            w,
            u,
            gk,
            spans,
            initial,
            state_v_first,
        )
        return h, val, final if output_final else None

    launch = mock.Mock(side_effect=native)
    dispatch = mock.Mock(return_value=launch)
    monkeypatch.setattr(STABLE, "_op", dispatch)

    h, val, final = STABLE.npu_chunk_fwd_h(
        k,
        w,
        u,
        gk=gk,
        use_exp2=True,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
    )
    expected_h, expected_val, expected_final = _serial(
        k,
        w,
        u,
        gk,
        [(0, tokens)],
        state_v_first=state_v_first,
    )
    dispatch.assert_called_once_with("npu_chunk_fwd_h")
    assert launch.call_count == 2
    torch.testing.assert_close(h, expected_h, rtol=0, atol=0)
    torch.testing.assert_close(val, expected_val, rtol=0, atol=0)
    if output_final_state:
        torch.testing.assert_close(final, expected_final, rtol=0, atol=0)
    else:
        assert final is None


@pytest.mark.parametrize(
    "case", ["disabled", "unsupported-device", "varlen", "initial", "short"]
)
def test_unsupported_split_inputs_keep_single_native_dispatch(monkeypatch, case):
    k, w, u, gk = _inputs(64 if case == "short" else 193, torch.float32)
    monkeypatch.delenv(_FLAG, raising=False)
    if case != "disabled":
        monkeypatch.setenv(_FLAG, "1")
    monkeypatch.setattr(
        STABLE,
        "_chunk_fwd_h_intra_cp_device_supported",
        lambda device: case != "unsupported-device",
    )
    monkeypatch.setattr(STABLE, "_current_stream_ptr", lambda: 123)
    launch = mock.Mock(return_value=object())
    dispatch = mock.Mock(return_value=launch)
    monkeypatch.setattr(STABLE, "_op", dispatch)
    options = {"gk": gk, "use_exp2": True}
    if case == "varlen":
        options["cu_seqlens"] = [0, _CHUNK, 193]
    if case == "initial":
        options["initial_state"] = torch.zeros(1, 2, _DIM, _DIM)

    actual = STABLE.npu_chunk_fwd_h(k, w, u, **options)

    assert actual is launch.return_value
    dispatch.assert_called_once_with("npu_chunk_fwd_h")
    launch.assert_called_once()
    arguments = launch.call_args.args
    assert arguments[0] is k and arguments[1] is w and arguments[2] is u
    assert arguments[4] is gk
    assert arguments[5] is options.get("initial_state")
    if case == "varlen":
        assert arguments[9].tolist() == options["cu_seqlens"]
        assert arguments[10].tolist() == [0, 0, 1, 0, 1, 1, 1, 2]
    else:
        assert arguments[9] is arguments[10] is None
