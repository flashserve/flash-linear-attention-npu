# Copyright (c) 2026 Tianjin University, Ltd.
# Licensed under the BSD 3-Clause License.

import cpu_reference as _REF

@pytest.mark.parametrize("layout", ["BNSD", "BSND", "NTD", "TND"])
@pytest.mark.parametrize("variable", [False, True])
@pytest.mark.parametrize("state_v_first", [False, True])
@pytest.mark.parametrize("tokens,heads", [(1, 1), (64, 3), (65, 5), (129, 8)])
@pytest.mark.parametrize("auto_indices", [False, True])
def test_prepare(layout, variable, state_v_first, tokens, heads, auto_indices):
    inputs, kwargs, cpu = _REF.make_case(layout, tokens, state_v_first, batch=2, heads=heads, variable=variable)
    args = tuple(t.npu() for t in inputs)
    if auto_indices:
        kwargs["chunk_indices"] = None
    direct = torch.ops.ascend_ops.chunk_kda_bwd_prepare
    if torch.npu.get_device_name().startswith("Ascend950") and layout != ("NTD" if variable else "BNSD"):
        with pytest.raises(RuntimeError):
            direct(*args, **kwargs)
        return
    expected = ascendc.npu_chunk_kda_bwd_prepare(*args, **kwargs)
    actual = direct(*args, **kwargs)
    assert len(actual) == len(cpu) == 3
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for result, target in zip(actual, cpu):
        assert result.is_contiguous()
        torch.testing.assert_close(result.cpu(), target, atol=0, rtol=0)
