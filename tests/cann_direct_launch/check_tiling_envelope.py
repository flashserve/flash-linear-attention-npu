"""CANN Host-only guards for the instantiated bundle contract; no NPU launch."""
import argparse
import ctypes as C
import importlib.util
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    source = Path(__file__).parents[2] / "torch_custom/fla_npu/fla_npu/ops/ascendc/_direct_runtime.py"
    spec = importlib.util.spec_from_file_location("direct_wire", source)
    wire = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wire)
    lib = C.CDLL(str(args.library.resolve()))
    lib.FlaDirectTilingLastError.restype = C.c_char_p
    lib.FlaDirectTile.argtypes = [C.c_char_p, C.c_char_p, C.POINTER(wire.TensorDesc), C.c_uint32,
        C.POINTER(wire.TensorDesc), C.c_uint32, C.POINTER(wire.Attr), C.c_uint32,
        C.c_void_p, C.c_uint64, C.POINTER(wire.TilingInfo)]
    assert (C.sizeof(wire.TensorDesc), C.sizeof(wire.Attr), C.sizeof(wire.TilingInfo)) == (88, 40, 32)
    for dtype, chunk, capacity, expected in (
        (1, 64, 256, "BF16"), (0, 64, 256, "BF16"),
        (27, 32, 256, "chunk_size=64"), (27, 64, 0, "envelope")):
        desc = wire.TensorDesc(1, dtype, 0, 0, (C.c_int64 * 8)(), None)
        attr = wire.Attr(b"chunk_size", 0, 0, chunk, 0., None)
        data, info = C.create_string_buffer(256), wire.TilingInfo()
        status = lib.FlaDirectTile(b"unused", b"unused", C.byref(desc), 1, C.byref(desc), 1,
            C.byref(attr), 1, data, capacity, C.byref(info))
        assert status != 0 and expected in lib.FlaDirectTilingLastError().decode()
    print("4 native Host guards and C/Python wire sizes passed")


if __name__ == "__main__":
    main()
