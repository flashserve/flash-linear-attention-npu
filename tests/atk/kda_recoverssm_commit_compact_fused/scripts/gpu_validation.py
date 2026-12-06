"""Device and dump helpers for cross-device tests of the fused operator."""

import hashlib
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

OP = Path(__file__).resolve().parents[4] / "fla/ops/ascendc/kda/recoverssm"
sys.path.insert(0, str(OP))
from gpu_snapshots import Comparison, FIXTURES, MODEL_HASH, TypicalGolden, read_layer, untouched_blocks


def add_options(parser):
    parser.add_argument("--backend", choices=("npu", "cuda"), default="npu")
    parser.add_argument("--gpu-dir", type=Path, required=True,
                        help="CUDA 写入标杆的目录，NPU 读取同一目录")
    parser.add_argument("--device", type=int, default=0)


def setup(args):
    device = f"{args.backend}:{args.device}"
    if args.backend == "cuda":
        from gpu_kernels import cuda_pair, load_kernels
        torch.cuda.set_device(args.device)
        kernels = load_kernels(OP / "recoverssm.py2")

        def commit(states, histories, corrections, k, g, *metadata, conv_state_layout):
            aligned = bool((metadata[3] >= 0).any().item())
            cuda_pair(kernels, states, histories, corrections, k, g, metadata, conv_state_layout, aligned)()
    else:
        import torch_npu  # noqa: F401
        from fla_npu.ops.ascendc import kda_recoverssm_commit_compact_fused as commit
        torch.npu.set_device(args.device)
    return device, commit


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


def save_layer(path, layer, digest, state, conv):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        np.savez_compressed(pending, backend="cuda", layer=layer, input_sha256=digest,
                            state=storage(state), conv=storage(conv))
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
