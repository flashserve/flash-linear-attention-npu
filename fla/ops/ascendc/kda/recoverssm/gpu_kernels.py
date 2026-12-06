"""Load the CUDA source and bind the commit and compact Triton kernels."""

import sys
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader

import torch


def load_kernels(path):
    loader = SourceFileLoader("recover_case_kernels", str(path))
    module = module_from_spec(spec_from_loader(loader.name, loader))
    sys.modules[loader.name] = module
    loader.exec_module(module)
    return module


def cuda_pair(kernels, state, conv, correction, key, gate, metadata, layout, aligned):
    """Bind the two original Triton kernels directly, preserving each input's dtype and strides."""
    d = len(state)
    _, h, v, k = state[0].shape
    b = metadata[0].numel()
    index_stride = metadata[0].stride(0)
    logical_conv = [c if layout == "PCW" else c.transpose(1, 2) for c in conv]
    channels, width = logical_conv[0].shape[1:]
    history = width - key[0].shape[2] + 1

    def table(items):
        return torch.tensor(items, device=state[0].device, dtype=torch.int64)

    def descriptors(layers):
        return (layers[0], table([x.data_ptr() for x in layers]), table([x.stride(0) for x in layers]))

    meta = (*metadata, -1)
    args = (*descriptors(state), *descriptors(correction), *descriptors(key), *descriptors(gate),
            *meta, *state[0].stride()[1:], *correction[0].stride()[1:],
            *key[0].stride()[1:], *gate[0].stride()[1:], index_stride)
    conv_args = (*descriptors(logical_conv), table([c.stride(1) for c in logical_conv]),
                 table([c.stride(2) for c in logical_conv]), *meta, channels, history, index_stride)
    triton = kernels.triton

    def pair():
        kernels._commit_kda_state_kernel[lambda m: (triton.cdiv(v, m["BV"]), b, d*h)](
            *args, K=k, V=v, BK=triton.next_power_of_2(k), NUM_HEADS=h, BATCH=b,
            ALIGN_MODE=aligned, LAUNCH_DEPENDENT_KERNELS=False, num_stages=2)
        kernels._compact_conv_state_kernel[lambda m: (triton.cdiv(channels, m["BLOCK_D"]), b, d)](
            *conv_args, BLOCK_HISTORY=triton.next_power_of_2(history),
            BATCH=b, ALIGN_MODE=aligned, launch_pdl=False)

    return pair
