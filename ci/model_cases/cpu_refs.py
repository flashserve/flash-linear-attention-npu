"""Cache model CPU tensors independently of NPU verdicts and numerical thresholds."""
from functools import lru_cache
import inspect
import os

from affected import REPO, reference_files
from cpu_reference_cache import input_digest, reference
from smoke_digest import source_digest


@lru_cache(maxsize=None)
def source(role):
    return source_digest(REPO, reference_files(role))


def outputs(role, case, inputs, settings, compute, report):
    import torch
    mode = os.getenv("CI_MODEL_CACHE_MODE", "auto")
    if mode not in ("auto", "require"):
        raise ValueError(f"Unknown model cache mode: {mode}")
    # The callback describes the CPU calculation only. A change in the calling
    # comparator, threshold or device kernel does not change this identity.
    if mode == "require" or os.getenv("CI_CPU_REFERENCE_DIR") or os.getenv("CI_CPU_REFERENCE_BASE"):
        key = ["model-v1", role, torch.__version__, case, settings, source(role.split("/")[0]),
               inspect.getsource(compute).strip(), input_digest(inputs)]
        record = report.setdefault("cpu_references", {}).setdefault(role, {})
        tensors, hit = reference(key, compute, required=mode == "require", record=record)
    else:
        tensors, hit = tuple(compute()), False
    report.setdefault("cpu_cache", {})[role] = hit
    return tensors
