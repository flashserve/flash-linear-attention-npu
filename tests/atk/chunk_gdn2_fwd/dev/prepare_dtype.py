"""Storage contract shared by the development-only Prepare dump decoders."""
from functools import lru_cache
from pathlib import Path
import torch


@lru_cache(maxsize=None)
def storage_dtype(directory):
    data = torch.load(Path(directory) / 'inputs.pt', weights_only=True)
    dtype = data['q'].dtype
    if dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f'Unsupported Prepare storage dtype: {dtype}')
    return dtype


def storage_name(directory):
    return 'float16' if storage_dtype(directory) == torch.float16 else 'bfloat16'


def storage_tolerance(directory):
    # Frozen before the first FP16 NPU run; not formal project acceptance.
    return (1e-3, 5e-5) if storage_dtype(directory) == torch.float16 else (8e-3, 5e-4)


@lru_cache(maxsize=None)
def storage_dim(directory):
    return torch.load(Path(directory) / 'inputs.pt', weights_only=True)['q'].shape[-1]
