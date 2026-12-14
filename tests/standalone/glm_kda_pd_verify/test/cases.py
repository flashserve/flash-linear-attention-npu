"""Deterministic contract fixtures shared by CPU, model and candidate checks."""
from dataclasses import dataclass
import torch


NAMES = ('qkv', 'g1', 'beta', 'g2', 'conv_taps', 'conv_history', 'a_log',
         'dt_bias', 'norm_weight', 'checkpoint', 'query_start_loc',
         'state_indices', 'conv_num_accepted', 'correction', 'key_gate',
         'decay_cache', 'normalized_key_cache')
MUTABLE = ('conv_history', 'correction', 'key_gate', 'decay_cache', 'normalized_key_cache')
STRIDED = ('conv_history', 'checkpoint', *MUTABLE[1:])


def restride(case, layout='padded'):
    """Use disjoint outer strides and unaligned offsets, preserving logical data."""
    for index, name in enumerate(STRIDED):
        value = case.tensors[name]
        shape = tuple(value.shape)
        strides = [0] * value.ndim
        strides[-1] = 1
        order = list(range(value.ndim - 2, -1, -1))
        if layout == 'permuted':
            order = [*order[:-2], order[-1], order[-2]]
        elif layout == 'reversed':
            order.reverse()
        span = shape[-1]
        for axis in order:
            strides[axis] = span + 3 + 2 * index
            span += (shape[axis] - 1) * strides[axis]
        offset = 3 + 2 * index
        raw = torch.full((offset + span + 19,), 13.0, dtype=value.dtype)
        view = torch.as_strided(raw, shape, strides, offset)
        view.copy_(value)
        case.tensors[name], case.backing[name] = view, raw
    return case


@dataclass
class Case:
    tensors: dict
    backing: dict
    attributes: dict

    def arguments(self):
        return [self.tensors[name] for name in NAMES]

    def clone(self, device='cpu'):
        buffers, values = {}, {}
        for name in NAMES:
            tensor = self.tensors[name]
            raw = self.backing.get(name, tensor.reshape(-1)).clone().to(device)
            buffers[name] = raw
            values[name] = torch.as_strided(raw, tensor.shape, tensor.stride(), tensor.storage_offset())
        return Case(values, buffers, dict(self.attributes))


def make_case(lengths=(6,), *, state_dtype=torch.bfloat16, capacity=None,
              pages=None, padded=False, seed=5311, gamma_dtype=torch.float32,
              accepted=None, zero_qk=False, lower_bound=-5.0):
    generator = torch.Generator().manual_seed(seed)
    batch, tokens = len(lengths), sum(lengths)
    capacity = tokens if capacity is None else capacity
    assert capacity >= tokens and all(0 <= value <= 6 for value in lengths)
    pages = list(range(1, batch + 1)) if pages is None else list(pages)
    slots, rows = max(pages, default=0) + 2, max(1, batch + 1)
    values, backing = {}, {}

    def random(name, shape, dtype=torch.bfloat16, scale=0.25):
        value = (torch.randn(shape, generator=generator) * scale).to(dtype)
        values[name] = value
        backing[name] = value.reshape(-1)

    def strided(name, shape, strides, dtype, scale):
        count = 16 + sum((d - 1) * s for d, s in zip(shape, strides)) + 1
        raw = torch.full((count + 16,), 13.0, dtype=dtype)
        view = torch.as_strided(raw, shape, strides, 16)
        view.copy_((torch.randn(shape, generator=generator) * scale).to(dtype))
        values[name], backing[name] = view, raw

    random('qkv', (capacity, 36864))
    random('g1', (1, capacity, 96, 128), scale=0.5)
    random('beta', (1, capacity, 96), scale=0.5)
    random('g2', (capacity, 96, 128), scale=0.5)
    random('conv_taps', (4, 36864), scale=0.2)
    row_stride = 36864 + (16 if padded else 0)
    page_stride = 8 * row_stride + (32 if padded else 0)
    strided('conv_history', (slots, 8, 36864), (page_stride, row_stride, 1), torch.bfloat16, 0.25)
    head_stride = 16384 + (16 if padded else 0)
    state_stride = 96 * head_stride + (32 if padded else 0)
    strided('checkpoint', (slots, 96, 128, 128), (state_stride, head_stride, 128, 1), state_dtype, 0.05)
    random('a_log', (96,), torch.float32, 0.25)
    random('dt_bias', (12288,), torch.float32, 0.25)
    random('norm_weight', (128,), gamma_dtype, 0.1)
    values['norm_weight'].add_(1)
    prefix = [0]
    for length in lengths:
        prefix.append(prefix[-1] + length)
    values['query_start_loc'] = torch.tensor(prefix, dtype=torch.int32)
    page_buffer = torch.full((max(1, batch * 3),), -1, dtype=torch.int32)
    page_buffer[:batch * 3:3] = torch.tensor(pages, dtype=torch.int32)
    values['state_indices'] = page_buffer[:batch * 3:3]
    backing['state_indices'] = page_buffer
    values['conv_num_accepted'] = torch.tensor(accepted if accepted is not None else [3] * batch, dtype=torch.int32)
    for name, value in values.items():
        if name not in backing:
            backing[name] = value.reshape(-1)
    for name, dtype, width in (('correction', torch.float32, 128),
                                ('key_gate', torch.bfloat16, 256),
                                ('decay_cache', torch.bfloat16, 128),
                                ('normalized_key_cache', torch.bfloat16, 128)):
        values[name] = torch.full((rows, 96, 6, width), 7.0, dtype=dtype)
        backing[name] = values[name].reshape(-1)
    if zero_qk:
        values['qkv'][:, :24576].zero_()
        values['conv_history'][:, :, :24576].zero_()
    return Case(values, backing, dict(lower_bound=lower_bound, norm_eps=1e-6))
