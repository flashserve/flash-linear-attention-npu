"""Private C ABI binding for the named KCP session lifecycle."""
import ctypes as C
from functools import lru_cache
from pathlib import Path

from . import _stable


class Config(C.Structure):
    _fields_ = [
        ("device", C.c_int32),
        ("rank", C.c_uint32),
        ("world", C.c_uint32),
        ("heads", C.c_uint32),
        ("transport", C.c_uint32),
        ("exchange_mode", C.c_uint32),
        ("reserve_reverse", C.c_uint32),
        ("stream", C.c_size_t),
    ]


class HostLibrary:
    def __init__(self, path):
        self._library = C.CDLL(str(path))
        byte_ptr = C.POINTER(C.c_uint8)
        words_ptr = C.POINTER(C.c_int64)
        config_ptr = C.POINTER(Config)
        self._version = self._bind("abi_version", C.c_uint32)
        if self._version() != 1:
            raise RuntimeError(f"incompatible KCP Host ABI in {path}")
        self._error = self._bind("last_error", C.c_char_p)
        self._uid_size = self._bind("uid_size", C.c_size_t)
        self._uid = self._bind("get_uid", C.c_int, byte_ptr, C.c_size_t)
        self._preflight = self._bind("preflight", C.c_int, config_ptr, words_ptr)
        self._create = self._bind("create", C.c_int, config_ptr, words_ptr, byte_ptr, C.c_size_t, words_ptr)
        self._prepare_reverse = self._bind("prepare_reverse", C.c_int, C.c_int64)
        self._seal = self._bind("seal", C.c_int, C.c_int64)
        self._drain = self._bind("drain", C.c_int, C.c_int64, C.POINTER(C.c_int))
        self._destroy = self._bind("destroy", C.c_int, C.c_int64)
        self._read_context = self._bind("read_context", C.c_int, C.c_int64, C.c_uint32, words_ptr, C.c_size_t)

    def _bind(self, name, result, *args):
        call = getattr(self._library, "kcp_host_" + name)
        call.restype = result
        call.argtypes = args
        return call

    def _check(self, status):
        if status:
            detail = self._error().decode("utf-8", "replace")
            raise RuntimeError(f"KCP Host: {detail or status}")

    def preflight(self, config, peers):
        self._check(self._preflight(C.byref(config), peers))

    def uid(self):
        data = (C.c_uint8 * self._uid_size())()
        self._check(self._uid(data, len(data)))
        return bytes(data)

    def create(self, config, peers, uid):
        if not isinstance(uid, bytes) or len(uid) != self._uid_size():
            raise ValueError("invalid KCP SHMEM UID")
        data = (C.c_uint8 * len(uid)).from_buffer_copy(uid)
        handle = C.c_int64()
        self._check(self._create(C.byref(config), peers, data, len(data), C.byref(handle)))
        return handle.value

    def prepare_reverse(self, handle):
        self._check(self._prepare_reverse(handle))

    def seal(self, handle):
        self._check(self._seal(handle))

    def drain(self, handle):
        completion = C.c_int()
        self._check(self._drain(handle, C.byref(completion)))
        return completion.value

    def destroy(self, handle):
        self._check(self._destroy(handle))

    def read_context(self, handle, world, *, reverse=False):
        words = (C.c_int64 * (world + (8 if reverse else 5)))()
        self._check(self._read_context(handle, reverse, words, len(words)))
        return tuple(words)


@lru_cache(maxsize=None)
def _load(path):
    return HostLibrary(path)


def host_library():
    # The C++ loader resolves the same directory via dladdr on the Stable library.
    return _load(Path(_stable._lib_path()).resolve().with_name("libkcp_shmem_forward_host.so"))


def peer_array(ranks):
    return (C.c_int64 * len(ranks))(*ranks)
