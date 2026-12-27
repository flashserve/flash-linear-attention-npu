"""Content-addressed CPU reference tensors shared by smoke execution paths."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import zipfile

from smoke_digest import digest


def tensor_bytes(tensor):
    import torch
    if tensor.device.type != "cpu":
        raise ValueError("Only CPU tensors belong in the reference cache")
    return memoryview(tensor.detach().resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8).numpy())


def input_digest(inputs):
    """Include actual ATK inputs, including directly generated tensors and nested attributes."""
    import numpy as np
    import torch

    def describe(value):
        if isinstance(value, torch.Tensor):
            return [str(value.dtype), list(value.shape), hashlib.sha256(tensor_bytes(value)).hexdigest()]
        if isinstance(value, (np.number, np.bool_, np.str_, np.bytes_)):
            # ATK can materialize attributes such as lower_bound as NumPy scalars.
            return {"numpy_dtype": value.dtype.str, "scalar_bytes": value.tobytes().hex()}
        if isinstance(value, dict):
            return {k: describe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [describe(v) for v in value]
        return value

    return digest(describe(inputs))


def _load(path, key):
    import torch
    with zipfile.ZipFile(path) as archive:
        meta = json.loads(archive.read("manifest.json"))
        if meta["key"] != key or not meta["outputs"]:
            raise ValueError("invalid reference record")
        tensors = []
        for index, (name, shape) in enumerate(meta["outputs"]):
            dtype = getattr(torch, name)
            if not isinstance(dtype, torch.dtype):
                raise ValueError("invalid tensor dtype")
            data = bytearray(archive.read(str(index)))
            tensor = torch.frombuffer(data, dtype=dtype) if data else torch.empty(0, dtype=dtype)
            tensors.append(tensor.reshape(shape))
        return tuple(tensors)


def _save(path, key, tensors):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            with zipfile.ZipFile(stream, "w", allowZip64=True) as archive:
                descriptors = []
                for index, tensor in enumerate(tensors):
                    with archive.open(str(index), "w", force_zip64=True) as dest:
                        dest.write(tensor_bytes(tensor))
                    descriptors.append([str(tensor.dtype).removeprefix("torch."), list(tensor.shape)])
                archive.writestr("manifest.json", json.dumps(dict(key=key, outputs=descriptors)))
        tmp.chmod(0o644)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


class ReferenceCacheMiss(RuntimeError):
    """An explicitly cache-only model run cannot generate this reference."""


def reference(key, compute, *, required=False, record=None):
    # Serialize writers for the same content key; readers need no lock because
    # records are published by atomic replacement. The runners are Linux hosts.
    write_dir = os.getenv("CI_CPU_REFERENCE_DIR")
    if write_dir and not required and os.name == "posix":
        import fcntl
        lock = Path(write_dir) / ".locks" / (digest(["cpu-reference-v1", key]) + ".lock")
        try:
            lock.parent.mkdir(parents=True, exist_ok=True)
            stream = lock.open("a")
        except OSError as exc:
            print(f"[cpu-cache] cannot lock reference: {exc}", flush=True)
        else:
            with stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                return _reference(key, compute, required=required, record=record)
    return _reference(key, compute, required=required, record=record)


def _reference(key, compute, *, required=False, record=None):
    """Return (CPU tensors, hit). Computation errors always reach the caller."""
    import torch
    write_dir = os.getenv("CI_CPU_REFERENCE_DIR")
    shared = os.getenv("CI_CPU_REFERENCE_BASE")
    key = digest(["cpu-reference-v1", key])
    relative = Path(key[:2], key + ".zip")
    started = time.monotonic()
    if record is not None:
        record.update(key=key, relative_path=relative.as_posix(), status="missing")
    for root in filter(None, (shared, write_dir)):
        try:
            path = Path(root) / relative
            tensors = _load(path, key)
            if record is not None:
                record.update(status="hit", bytes=path.stat().st_size,
                              read_seconds=round(time.monotonic() - started, 4))
            return tensors, True
        except FileNotFoundError:
            continue
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, zipfile.BadZipFile) as exc:
            print(f"[cpu-cache] ignoring {key}: {exc}", flush=True)
    if required:
        raise ReferenceCacheMiss(f"CPU reference missing or invalid: {key}")
    started = time.monotonic()
    result = tuple(compute())
    if not result or any(t.device.type != "cpu" or not torch.isfinite(t).all().item() for t in result):
        raise ValueError("invalid CPU reference output")
    if record is not None:
        record.update(status="computed", compute_seconds=round(time.monotonic() - started, 4))
    if write_dir:
        try:
            _save(Path(write_dir) / relative, key, result)
            if record is not None:
                record.update(stored=True, bytes=(Path(write_dir) / relative).stat().st_size)
        except OSError as exc:
            if record is not None:
                record.update(stored=False, store_error=str(exc))
            print(f"[cpu-cache] cannot store {key}: {exc}", flush=True)
    return result, False
