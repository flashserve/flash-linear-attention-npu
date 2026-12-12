import pytest
import torch

from glm_kda_recover_ssm import _unit, run


def inputs(lengths=(3, 6), capacity=6, state_dtype=torch.float32, channels_first=True,
           hidden_width=128, heads=2):
    rng = torch.Generator().manual_seed(437)
    dim = 128
    width = heads * dim

    def rand(*shape, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=rng) * 0.1).to(dtype)

    starts = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    conv = rand(5, 3 * width, capacity + 2) if channels_first else rand(5, capacity + 2, 3 * width).transpose(1, 2)
    return [rand(sum(lengths), hidden_width), rand(3 * width + heads + 2 * dim, hidden_width),
            rand(width, dim), rand(width, dim), rand(3 * width, 1, 4, dtype=torch.float32),
            rand(heads, dtype=torch.float32), rand(width, dtype=torch.float32),
            torch.ones(dim), rand(hidden_width, width), conv,
            rand(5, heads, dim, dim, dtype=state_dtype),
            rand(4, heads, capacity, dim, dtype=torch.float32), rand(4, heads, capacity, 2 * dim),
            starts, torch.tensor([3, 1][:len(lengths)], dtype=torch.int32), torch.ones(len(lengths), dtype=torch.int32),
            torch.tensor([1, 3][:len(lengths)], dtype=torch.int32), None, -5., 1.e-6]


@pytest.mark.parametrize("capacity", [6, 8])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("channels_first", [True, False])
def test_verify_writes(capacity, state_dtype, channels_first):
    args = inputs((3, capacity), capacity, state_dtype, channels_first)
    out, conv, checkpoint, u, kg = run(*args)
    assert out.shape == args[0].shape and out.float().abs().sum() > 0
    assert torch.equal(checkpoint, args[10])
    for slot in (0, 2, 4):
        assert torch.equal(conv[slot], args[9][slot])
    for slot in (0, 2):
        assert torch.equal(u[slot], args[11][slot])
        assert torch.equal(kg[slot], args[12][slot])
    assert torch.equal(u[1, :, 3:], args[11][1, :, 3:])
    assert torch.equal(kg[1, :, 3:], args[12][1, :, 3:])
    assert torch.equal(conv[3, :, 5:], args[9][3, :, 5:])


@pytest.mark.parametrize("counts", [(0, 1), (3, 6), (6, 0)])
def test_deferred_equals_eager_after_reordering(counts):
    args = inputs((6, 6))
    _, conv, ckpt, u, kg = run(*args)
    next_args = list(args)
    next_args[9:13] = [conv, ckpt, u, kg]
    next_args[14] = args[14].flip(0)
    next_args[16] = args[16].flip(0)
    pending = torch.zeros(4, dtype=torch.int32)
    pending[next_args[16].long()] = torch.tensor(counts, dtype=torch.int32)
    next_args[15], next_args[17] = None, pending
    deferred = run(*next_args)
    # Fold accepted records in closed form, independently of the sequential oracle.
    eager_state = ckpt.clone()
    eager_conv = conv.clone()
    for i, count in enumerate(counts):
        if count == 0:
            continue
        page, row = int(next_args[14][i]), int(next_args[16][i])
        raw_k, raw_g = kg[row, :, :count].float().chunk(2, dim=-1)
        k = torch.nn.functional.normalize(raw_k, dim=-1) * (
            raw_k.norm(dim=-1, keepdim=True) / (raw_k.square().sum(-1, keepdim=True) + 1e-6).sqrt())
        decays = torch.exp(args[18] * torch.sigmoid(args[5].exp()[:, None, None] *
                            (raw_g + args[6].reshape(k.shape[0], 1, -1))))
        acc = ckpt[page] * decays.prod(1)[:, None, :]
        for j in range(count):
            tail = decays[:, j + 1:].prod(1)
            acc += u[row, :, j, :, None] * (k[:, j] * tail)[:, None, :]
        eager_state[page] = acc
        eager_conv[page, :, :3] = conv[page, :, count - 1:count + 2].clone()
    next_args[9:11] = eager_conv, eager_state
    next_args[15], next_args[17] = torch.ones(2, dtype=torch.int32), None
    eager = run(*next_args)
    for got, expected in zip(deferred, eager):
        torch.testing.assert_close(got, expected, atol=2e-4, rtol=2e-3)


def test_null_page_and_inactive_rows():
    args = inputs()
    args[14] = torch.tensor([0, 1], dtype=torch.int32)
    out, conv, _, u, kg = run(*args)
    assert torch.count_nonzero(out[:3]) == 0
    assert torch.equal(conv[0], args[9][0])
    assert torch.equal(u[1], args[11][1])
    assert torch.equal(kg[1], args[12][1])


def test_cached_key_normalization_matches_ascend_verify():
    # A small nonzero key still has unit norm. A zero key stays zero.
    keys = torch.tensor([[3.e-5, 4.e-5], [0., 0.]])
    torch.testing.assert_close(_unit(keys, cached=True), torch.tensor([[0.6, 0.8], [0., 0.]]))
