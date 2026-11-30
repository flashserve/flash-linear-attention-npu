"""Compile shape-dynamic CATLASS kernels and emit a self-contained C++ resource."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import catlass.tla as tla
from catlass.tla.runtime import make_fake_tensor
from glm_kda import glm_verify


FIELDS = ("allocated", "aligned", "offset", "size0", "size1", "size2", "size3",
          "stride0", "stride1", "stride2", "stride3", "originShape0", "originShape1")


def tensor(dtype, rank=1, column=False):
    shape = (128,) * rank
    stride = ((1, 128) if column else (128, 1)) if rank == 2 else (1,)
    tag = tla.arch.ColumnMajor if column else tla.arch.RowMajor
    return make_fake_tensor(dtype, shape, stride, layout_tag=tag).mark_layout_dynamic()


def variants():
    bf, fp = tla.BFloat16, tla.Float32
    b2, f2 = tensor(bf, 2), tensor(fp, 2)
    b1, f1, idx = tensor(bf), tensor(fp), tensor(tla.Int32)
    i, l, f = tla.Int32(1), tla.Int64(1), tla.Float32(1.)
    wt = tensor(bf, 2, True)
    for state_name, state_type in (("Float", f1), ("Bfloat", b1)):
        for gamma_name, gamma_type in (("Float", f1), ("Bfloat", b1)):
            args = [
                b2, wt, wt, wt, wt, f2, f1, f1, gamma_type, b1, state_type, f1, b1, b1, b1,
                idx, idx, idx, idx, idx, b2, b2, b2, b2, b2, b2, b2, b2,
                l, l, l, l, l, l, i, i, i, i, i, i, i, i, f, f,
            ]
            for suffix, single_pass, short_weights, overlap_heads in (
                ("", False, False, False), ("SinglePass", True, False, False),
                ("ShortWeights", True, True, False), ("EarlyHeads", True, True, True),
            ):
                yield "Verify" + state_name + gamma_name + suffix, glm_verify, [*args, single_pass, short_weights, overlap_heads]


def write_bundle(path):
    with path.open("w", encoding="ascii") as dst:
        dst.write("// Generated from CATLASS DSL during the build.\n#pragma once\n")
        for name, kernel, args in variants():
            artifact = tla.compile(kernel, *args, options="--npu-arch 3510")
            elf = artifact.kernel_binary_path
            manifest = json.loads(elf.with_name("manifest.json").read_text())
            runtime = manifest["runtime_metadata"]
            if runtime["kernel_mode"] != "mix" or runtime["aiv_subblock_count"] != 2:
                raise ValueError("GLM Verify requires one mixed kernel with two vector subblocks")
            abi = manifest["kernel_abi"]
            if abi["schema_version"] != 4:
                raise ValueError("unsupported CATLASS kernel argument ABI")
            dst.write(f'alignas(64) __attribute__((section(".fla_glm_kda"))) '
                      f'static const unsigned char {name}Data[] = {{\n')
            binary = elf.read_bytes()
            for offset in range(0, len(binary), 32):
                dst.write(",".join(map(str, binary[offset:offset + 32])) + ",\n")
            dst.write(f"}};\nstatic constexpr Field {name}Fields[] = {{\n")
            for arg in abi["arguments"]:
                field = FIELDS.index(arg["field"]) if arg["kind"] == "memref_field" else 0
                if arg["kind"] not in {"memref_field","pointer","scalar"}:
                    raise ValueError(arg["kind"])
                dst.write("{%d,%d,%d,%d},\n" % (arg["logical_index"],field,arg["offset"],arg["storage_size"]))
            dst.write("};\n")
            dst.write(f'static constexpr Kernel {name} = {{"{manifest["entrypoint"]}",'
                      f'{name}Data,sizeof({name}Data),{name}Fields,'
                      f'std::size({name}Fields),{abi["total_size"]}}};\n')
            print("compiled", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    with TemporaryDirectory(dir=path.parent) as staging:
        resource = Path(staging) / path.name
        write_bundle(resource)
        resource.replace(path)
