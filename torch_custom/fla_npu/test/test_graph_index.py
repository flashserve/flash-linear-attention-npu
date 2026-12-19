"""Exercise the installed Triton entry point without importing upstream FLA."""

import pytest
import torch

if not hasattr(torch, "npu") or not torch.npu.is_available():
    pytest.skip("requires an Ascend NPU", allow_module_level=True)

from fla_npu.ops.triton import prepare_chunk_indices_static


def _expected(split, chunk_size, capacity):
    indices, offsets = [], [0]
    for seq, (start, end) in enumerate(zip(split, split[1:])):
        count = (end - start + chunk_size - 1) // chunk_size
        indices.extend((seq, block) for block in range(count))
        offsets.append(len(indices))
    indices.extend([(-1, 0)] * (capacity - len(indices)))
    return indices, offsets


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("chunk_size", [32, 64])
def test_static_chunk_indices_replay(dtype, chunk_size):
    capacity = 256 // chunk_size + 3
    # Nonzero storage offset and gaps detect an accidental contiguous load.
    storage = torch.full((10,), -1, dtype=dtype, device="npu")
    cu = storage[1::2]
    cu.copy_(torch.tensor([0, 64, 128, 192, 256], dtype=dtype, device="npu"))
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        prepare_chunk_indices_static(cu, chunk_size, capacity)
    torch.npu.current_stream().wait_stream(stream)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        outputs = prepare_chunk_indices_static(cu, chunk_size, capacity)

    # Fill the entire buffer first, then shrink it to check sentinel rewrites.
    for split in ([0, 1, 2, 3, 256], [0, 0, 128, 256, 256], [0, 37, 110, 110, 110], [0] * 5):
        cu.copy_(torch.tensor(split, dtype=dtype, device="npu"))
        graph.replay()
        torch.npu.synchronize()
        for actual, expected in zip(outputs, _expected(split, chunk_size, capacity)):
            assert actual.device == cu.device and actual.dtype == dtype
            assert torch.equal(actual.cpu(), torch.tensor(expected, dtype=dtype))


def test_static_chunk_indices_invalid_metadata():
    cu = torch.zeros(3, dtype=torch.int64, device="npu")
    for malformed in (cu[:0], cu.unsqueeze(0)):
        with pytest.raises(ValueError, match="cu_seqlens"):
            prepare_chunk_indices_static(malformed, 64, 4)
    with pytest.raises(TypeError, match="dtype"):
        prepare_chunk_indices_static(cu.float(), 64, 4)
    for chunk_size, capacity in ((0, 4), (64, -1)):
        with pytest.raises(ValueError, match="chunk_size|nt_max"):
            prepare_chunk_indices_static(cu, chunk_size, capacity)
