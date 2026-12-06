"""Read and compare frozen state and convolution snapshots (NumPy only)."""

import numpy as np


MODEL_HASH = {
    "pcw": "9257179a947d24ac329f1441d30e97ce26fa114e50d9e8eef351a65d971d114e",
    "pwc": "4f2785dd77c471c437263b81e2798c71f26569a1776dae3fc8cad4ef0be161ea",
}
FIXTURES = {
    "pcw": "fdff3b11a5c84955ed3058d29523fb20ad0d36bda0c2f360a8f28025b4bb3354",
    "pwc": "2444d097cf3fca581eeda8844282a3b173e7c751772814094b70bb44d05b2791",
}


def check_storage(actual, golden):
    if actual.shape != golden.shape or actual.dtype != golden.dtype:
        raise ValueError(f"Storage mismatch: NPU {actual.shape} {actual.dtype}, "
                         f"GPU {golden.shape} {golden.dtype}")
    if golden.dtype not in (np.float32, np.uint16):
        raise ValueError(f"Expected FP32 or BF16 stored as uint16, got {golden.dtype}")


def bits(array):
    return array.view(np.uint32) if array.dtype == np.float32 else array


def values(array):
    if array.dtype == np.uint16:
        return (array.astype(np.uint32) << 16).view(np.float32)
    return array


class Comparison:
    def __init__(self):
        self.bad = self.conv_bad = self.untouched_bad = self.elements = 0
        self.max_abs = 0.0
        self.first = None

    def layer(self, layer, actual, golden, conv, golden_conv, initial, untouched):
        check_storage(actual, golden)
        check_storage(conv, golden_conv)
        check_storage(initial, golden)
        self.conv_bad += int(np.count_nonzero(bits(conv) != bits(golden_conv)))
        self.elements += golden.size
        threshold, err = (2**-8, 2**-8 + 2**-14) if golden.dtype == np.uint16 else (2**-14, 2**-14)
        for block, (out, ref) in enumerate(zip(actual, golden)):
            if block in untouched:
                orig = bits(initial[block])
                self.untouched_bad += int(np.count_nonzero((bits(out) != orig) | (bits(ref) != orig)))
            gpu = values(ref).astype(np.float64)
            npu = values(out).astype(np.float64)
            magnitude = np.abs(gpu)
            with np.errstate(invalid="ignore"):
                diff = np.abs(npu - gpu)
            finite = np.isfinite(diff)
            self.max_abs = max(self.max_abs, float(diff.max()) if finite.all() else float("inf"))
            bad = ~finite | (diff > np.where(magnitude >= threshold, err * (magnitude + 1e-7), err))
            count = int(np.count_nonzero(bad))
            self.bad += count
            if count and self.first is None:
                idx = np.unravel_index(bad.argmax(), bad.shape)
                self.first = ((layer, block, *map(int, idx)), float(npu[idx]), float(gpu[idx]))

    def report(self, name):
        passed = not (self.bad or self.conv_bad or self.untouched_bad)
        print(f"{'PASS' if passed else 'FAIL'} {name}: expected=CUDA state_bad={self.bad}/{self.elements} "
              f"max_abs={self.max_abs:.9g} untouched_bit_mismatches={self.untouched_bad} "
              f"conv_bit_mismatches={self.conv_bad}", flush=True)
        if self.first:
            index, actual, expected = self.first
            print(f"  first (layer,block,head,v,k)={index} NPU={actual:.12g} GPU={expected:.12g}")
        return passed


def untouched_blocks(count, requests):
    written = set()
    for src, length, dst, boundary, cut in requests:
        if src >= 0 and length > 0 and dst >= 0:
            written.add(dst)
            if boundary >= 0 and 0 < cut <= length:
                written.add(boundary)
    return set(range(count)) - written


class TypicalGolden:
    def __init__(self, folder, layout, dtype, digest, layers, allow_legacy=False):
        self.digest = digest
        self.layers = layers
        self.raw = None
        self.folder = folder / dtype / layout / "serial"
        if not self.folder.is_dir() and dtype == "float32":
            self.folder = folder / layout / "serial"
        if self.folder.is_dir():
            for layer in range(layers):
                if not self.path(layer).is_file():
                    raise FileNotFoundError(f"Missing GPU layer: {self.path(layer)}")
        elif allow_legacy and dtype == "float32" and digest == MODEL_HASH[layout]:
            self.raw = tuple(np.load(folder / f"{layout}_{key}.npy", mmap_mode="r", allow_pickle=False)
                             for key in ("state", "conv_storage"))
            if any(a.shape[0] != layers or a.dtype != np.float32 for a in self.raw):
                raise ValueError("Legacy GPU dump must contain every FP32 layer")
            print(f"{layout}: legacy GPU .npy files have no embedded input SHA256", flush=True)
        else:
            raise FileNotFoundError(f"Missing CUDA golden for {dtype}/{layout} in {folder}")

    def path(self, layer):
        return self.folder / f"layer_{layer:03d}.npz"

    def read(self, layer):
        if self.raw is not None:
            return self.raw[0][layer], self.raw[1][layer]
        return read_layer(self.path(layer), layer, self.digest)


def read_layer(path, layer, digest):
    with np.load(path, allow_pickle=False) as data:
        if "backend" in data and data["backend"].item() != "cuda":
            raise ValueError(f"{path}: expected a CUDA reference")
        if data["layer"].item() != layer or data["input_sha256"].item() != digest:
            raise ValueError(f"{path}: GPU layer or input SHA256 mismatch")
        return data["state"], data["conv"]
