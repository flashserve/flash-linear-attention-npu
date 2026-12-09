"""Internal CANN-only stage runtime, sharing the production Host tilers.

No tensor crosses a PyTorch C++ ABI. Python owns the allocations and forwards
metadata; the Host tiler selects the architecture, block dimension and key.
"""
from __future__ import annotations

import ctypes as C
from collections import deque
import json
import os
from pathlib import Path


class TensorDesc(C.Structure):
    _fields_ = [("present", C.c_uint32), ("dtype", C.c_int32),
                ("rank", C.c_uint32), ("reserved", C.c_uint32),
                ("shape", C.c_int64 * 8), ("host_values", C.c_void_p)]


class Attr(C.Structure):
    _fields_ = [("name", C.c_char_p), ("kind", C.c_uint32),
                ("count", C.c_uint32), ("integer", C.c_int64),
                ("real", C.c_double), ("data", C.c_void_p)]


class TilingInfo(C.Structure):
    _fields_ = [("block_dim", C.c_uint32), ("npu_arch", C.c_uint32),
                ("tiling_key", C.c_uint64), ("workspace_bytes", C.c_uint64),
                ("tiling_bytes", C.c_uint64)]


class Stage(C.Structure):
    _fields_ = [("struct_size", C.c_uint32), ("block_dim", C.c_uint32),
                ("tiling_key", C.c_uint64), ("argument_count", C.c_uint32),
                ("reserved", C.c_uint32), ("arguments", C.POINTER(C.c_void_p)),
                ("workspace", C.c_void_p), ("tiling", C.c_void_p), ("stream", C.c_void_p)]


def _descriptor(value):
    import torch
    if value is None:
        return TensorDesc()
    types = {torch.float32: 0, torch.float16: 1, torch.int32: 3,
             torch.int64: 9, torch.bool: 12, torch.bfloat16: 27}
    # GE owns support checks. Unknown types cross as DT_UNDEFINED.
    return TensorDesc(1, types.get(value.dtype, -1), value.ndim, 0,
                      (C.c_int64 * 8)(*value.shape),
                      value.data_ptr() if value.device.type == "cpu" else None)


def _attributes(values):
    result, keepalive = [], []
    for name, value in values:
        attr = Attr(name.encode(), 0, 0, 0, 0, None)
        if isinstance(value, bool):
            attr.kind, attr.integer = 1, value
        elif isinstance(value, int):
            attr.integer = value
        elif isinstance(value, float):
            attr.kind, attr.real = 2, value
        elif isinstance(value, str):
            data = C.create_string_buffer(value.encode())
            keepalive.append(data)
            attr.kind, attr.data = 4, C.cast(data, C.c_void_p)
        elif isinstance(value, tuple) and value[0] == "double":
            attr.kind, attr.real = 3, value[1]
        else:
            data = (C.c_int64 * len(value))(*value)
            keepalive.append(data)
            attr.kind, attr.count, attr.data = 5, len(value), C.cast(data, C.c_void_p)
        result.append(attr)
    return (Attr * len(result))(*result), keepalive


class Runtime:
    def __init__(self):
        root = os.environ.get("FLA_NPU_DIRECT_LIBRARY_PATH")
        self.root = Path(root) if root else Path(__file__).resolve().parents[2] / "direct"
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.bridge = C.CDLL(str(self.root / "libfla_direct_tiling.so"))
        self.bridge.FlaDirectTile.argtypes = [C.c_char_p, C.c_char_p,
            C.POINTER(TensorDesc), C.c_uint32, C.POINTER(TensorDesc), C.c_uint32,
            C.POINTER(Attr), C.c_uint32, C.c_void_p, C.c_uint64, C.POINTER(TilingInfo)]
        self.bridge.FlaDirectTile.restype = C.c_int
        self.bridge.FlaDirectTilingLastError.restype = C.c_char_p
        self.bridge.FlaDirectCurrentArch.restype = C.c_uint32
        self.arch = self.bridge.FlaDirectCurrentArch()
        self.tiling_library = os.environ.get("FLA_NPU_DIRECT_TILING_LIBRARY",
            self.manifest.get("tiling_library", ""))
        self.libraries = {}
        self.launches = deque(maxlen=128)

    def tile(self, op, inputs, outputs, attrs):
        ins = (TensorDesc * len(inputs))(*map(_descriptor, inputs))
        outs = (TensorDesc * len(outputs))(*map(_descriptor, outputs))
        attributes, keepalive = _attributes(attrs)
        data, info = C.create_string_buffer(65536), TilingInfo()
        status = self.bridge.FlaDirectTile(self.tiling_library.encode(), op.encode(),
            ins, len(ins), outs, len(outs), attributes, len(attributes), data, len(data), C.byref(info))
        if status:
            detail = self.bridge.FlaDirectTilingLastError().decode(errors="replace")
            raise RuntimeError(f"fla_npu(direct): {detail}")
        return info, data.raw[:info.tiling_bytes]

    def launch(self, name, op, inputs, outputs, attrs, *,
               beta="fp32", raw_g="fp32", values=None):
        import torch
        info, payload = self.tile(op, inputs, outputs, attrs)
        identity = f"{name}:{info.npu_arch}:{info.tiling_key}:{beta}:{raw_g}"
        filename = self.manifest["stages"].get(identity)
        if filename is None:
            raise RuntimeError(f"fla_npu(direct): compiled specialization missing: {identity}")
        library = self.libraries.get(filename)
        if library is None:
            library = C.CDLL(str(self.root / filename))
            library.FlaDirectLaunchStage.argtypes = [C.POINTER(Stage)]
            library.FlaDirectLaunchStage.restype = C.c_int
            self.libraries[filename] = library
        tensors = inputs + outputs if values is None else values
        device = next(t.device for t in tensors if t is not None and t.device.type != "cpu")
        with torch.npu.device(device):
            tensors = [t.to(device) if t is not None and t.device.type == "cpu" else t
                       for t in tensors]
            # The ordinary accessor drains the torch_npu submission queue. A
            # raw <<<>>> call must not overtake earlier Torch copies/transposes.
            stream = torch.npu.current_stream(device)
            raw_stream = stream.npu_stream
            tiling = torch.tensor(list(payload), dtype=torch.uint8).to(device)
            workspace = torch.empty(max(1, info.workspace_bytes), dtype=torch.uint8, device=device)
            # Tiling upload itself may join the submission queue.
            raw_stream = torch.npu.current_stream(device).npu_stream
            pointers = (C.c_void_p * len(tensors))(*[
                None if t is None else t.data_ptr() for t in tensors])
            stage = Stage(C.sizeof(Stage), info.block_dim, info.tiling_key,
                len(tensors), 0, pointers, workspace.data_ptr(), tiling.data_ptr(), raw_stream)
            status = library.FlaDirectLaunchStage(C.byref(stage))
            if status:
                raise RuntimeError(f"fla_npu(direct): {identity} launch rejected: {status}")
            # The allocator must also know about inputs originating on another
            # stream; all temporary storage survives this asynchronous launch.
            for tensor in [*tensors, tiling, workspace]:
                if tensor is not None and tensor.device.type != "cpu":
                    tensor.record_stream(stream)
        self.launches.append({"stage": name, "arch": info.npu_arch,
            "key": info.tiling_key, "block_dim": info.block_dim,
            "workspace_bytes": info.workspace_bytes})
        return info


_runtime = None


def runtime():
    global _runtime
    if _runtime is None:
        _runtime = Runtime()
    return _runtime
