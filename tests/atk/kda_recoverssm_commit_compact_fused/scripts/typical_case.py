"""Load and verify frozen ATK model inputs."""
import hashlib
from pathlib import Path

import numpy as np
import torch

MODEL_HASH = {
    "pcw": "9257179a947d24ac329f1441d30e97ce26fa114e50d9e8eef351a65d971d114e",
    "pwc": "4f2785dd77c471c437263b81e2798c71f26569a1776dae3fc8cad4ef0be161ea",
}
FIXTURES = {
    "pcw": "fdff3b11a5c84955ed3058d29523fb20ad0d36bda0c2f360a8f28025b4bb3354",
    "pwc": "2444d097cf3fca581eeda8844282a3b173e7c751772814094b70bb44d05b2791",
}


INPUT_DIR = Path(__file__).resolve().parents[1] / "benchmark_inputs"
REQUESTS = ("state_indices", "commit_lens", "final_indices", "boundary_indices", "boundary_lens")


def load_inputs(folder, layout):
    path = folder / f"{layout}.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != FIXTURES[layout]:
        raise ValueError(f"{path}: SHA256 does not match the frozen A2 input")
    with np.load(path, allow_pickle=False) as arrays:
        return {name: torch.from_numpy(arrays[name]) for name in (*REQUESTS, "base", "correction", "kg", "conv")}


def storage(tensor):
    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.int16).numpy().view(np.uint16)
    return tensor.numpy()


def input_digest(metadata, states, corrections, packed, histories):
    digest = hashlib.sha256()
    for tensor in metadata:
        digest.update(storage(tensor))
    for tensors in zip(states, corrections, packed, histories):
        for tensor in tensors:
            digest.update(storage(tensor))
    return digest.hexdigest()
