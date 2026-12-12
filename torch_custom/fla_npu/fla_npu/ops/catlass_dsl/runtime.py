"""Process-local CATLASS compilation and current-stream kernel submission."""

from functools import lru_cache
from importlib import metadata
from threading import RLock


class ExecutorCache:
    """Serialize frontend compilation and publish only successful executors."""

    def __init__(self):
        self._entries = {}
        self._lock = RLock()

    def get_or_compile(self, key, compile_fn):
        with self._lock:
            if key not in self._entries:
                self._entries[key] = compile_fn()
            return self._entries[key]


executors = ExecutorCache()


@lru_cache(maxsize=1)
def require_tla():
    from packaging.version import Version

    try:
        version = metadata.version("ascend-catlass-dsl")
        if Version(version) < Version("2.1"):
            raise RuntimeError(f"CATLASS TLA requires ascend-catlass-dsl>=2.1; found {version}")
        import catlass.tla as tla
    except ImportError as exc:
        raise ImportError(
            "CATLASS TLA execution requires ascend-catlass-dsl>=2.1 for this Python version "
            "and the matching CANN environment. Install the DSL wheel and source set_env.sh."
        ) from exc
    return tla


def launch_flat(executor, tensors, scalars, *, blocks):
    """Bind this invocation's flat GM pointers and protect asynchronous use."""
    import torch
    from catlass.tla.runtime import from_dlpack

    tla = require_tla()
    stream = torch.npu.current_stream(tensors[0].device)
    bindings = []
    for tensor in tensors:
        tensor.record_stream(stream)
        flat = tensor.detach().view(-1)
        bindings.append(from_dlpack(flat, layout_tag=tla.arch.RowMajor))
    executor(*bindings, *scalars, block_num=blocks, stream=stream)
