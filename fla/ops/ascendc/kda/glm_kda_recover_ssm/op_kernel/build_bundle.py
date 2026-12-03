"""Build 17 original, 50 ordinary ND, and 5 explicit dual-NZ resources from source.

CMake invocation is unchanged: python build_bundle.py OUTPUT.inc.
No historical resource include, binary blob, or experiment directory is read.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import catlass.tla as tla
from catlass.tla.runtime import make_fake_tensor


def pipeline_compatibility():
    """Resolve the two published locations of identical pipeline sentinels."""
    result = {}
    for name in ('SCALAR', 'VECTOR', 'CUBE', 'MTE1', 'MTE2', 'MTE3', 'ALL', 'FIX'):
        if not hasattr(tla.arch, name):
            value = getattr(tla.pipes, name)
            if value.name != name:
                raise ValueError('Pipeline compatibility sentinel differs')
            tla.arch._set(name, value)
            result['tla.arch.' + name] = 'tla.pipes.' + value.name
    return result


PIPELINE_COMPATIBILITY = pipeline_compatibility()
from glm_kda import glm_verify, glm_verify_checkpoint_shared_family

FIELDS = ("allocated", "aligned", "offset", "size0", "size1", "size2", "size3",
          "stride0", "stride1", "stride2", "stride3", "originShape0", "originShape1")
STATIC_FIELDS = ("allocated", "aligned", "offset", "size0", "size1", "stride0", "stride1")
SHARED_ENTRY = 'glm_verify_checkpoint_shared_family'
RUNTIME_TO_HOST = tuple(range(35)) + (42, 43)
CONFIG_KEYS = ('projection_rows', 'projection_k', 'projection_k0', 'projection_cols',
               'l1_arena_elements', 'projection_b_offset_elements', 'l0c_elements', 'resident_rows', 'wo_sub_k')


def tensor(dtype, rank=1, column=False):
    shape = (128,) * rank
    stride = ((1, 128) if column else (128, 1)) if rank == 2 else (1,)
    tag = tla.arch.ColumnMajor if column else tla.arch.RowMajor
    return make_fake_tensor(dtype, shape, stride, layout_tag=tag).mark_layout_dynamic()


def original_variants():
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
            if state_name == "Float" and gamma_name == "Float":
                batch_args = args
    yield "VerifyFloatFloatSinglePassBatchWeights", glm_verify, [*batch_args, True, False, False, True]


def configuration(batch, prepared=False):
    if type(batch) is not int or not 1 <= batch <= 50:
        raise ValueError('Shared-family B must be in 1..50')
    rows = (6 * batch + 15) // 16 * 16
    cols = 784 if rows <= 80 else 400 if rows <= 160 else 272 if rows <= 240 else 208
    panel_k = 256 if rows in (96, 112) else 128
    if prepared and batch == 1:
        panel_k = 160
    sub_k = 16 if cols == 784 else 32
    resident = min(rows, 64)
    a_bytes = max(2 * rows * panel_k * 2, 2 * rows * 256 * 2, 16384, 2 * resident * 128 * 2)
    b_bytes = max(2 * panel_k * cols * 2, 131072)
    arena_bytes = max(a_bytes + b_bytes, 425984)
    c_bytes = max(rows * cols * 4, resident * 512 * 4, 65536)
    if arena_bytes > 524288 or c_bytes > 262144:
        raise ValueError('Shared-family L1/L0C capacity exceeded')
    return dict(B=batch, projection_rows=rows, projection_k=panel_k, projection_k0=sub_k,
        projection_cols=cols, l1_arena_elements=arena_bytes // 2,
        projection_b_offset_elements=a_bytes // 2, l0c_elements=c_bytes // 4,
        resident_rows=resident, wo_sub_k=128 if rows <= 128 else 64 if rows <= 256 else 32)


def static_matrices(batch):
    tokens = 6 * batch
    return {0: (tokens, 4096, 'bf16'), 1: (4096, 24896, 'bf16'),
        2: (128, 8192, 'bf16'), 3: (128, 8192, 'bf16'), 4: (8192, 4096, 'bf16'),
        5: (24576, 4, 'f32'), 20: (tokens, 4096, 'bf16'), 21: (tokens, 24896, 'bf16'),
        22: (tokens, 128, 'bf16'), 23: (tokens, 128, 'bf16'),
        24: (tokens, 8192, 'bf16'), 25: (tokens, 8192, 'bf16'),
        26: (tokens, 24576, 'bf16'), 27: (tokens, 8192, 'bf16')}


def shared_arguments(base, batch, prepared=False):
    config = configuration(batch, prepared)
    if prepared and batch > 5:
        raise ValueError('Prepared resources are restricted to B1..5')
    args = list(base)
    args[35:42] = [64, 6, batch, 0, 0, 2, 0]
    for index, (rows, cols, dtype) in static_matrices(batch).items():
        column = index in (1, 2, 3, 4)
        stride = (1, rows) if column else (24896 if index in (22, 23) else cols, 1)
        args[index] = make_fake_tensor(tla.Float32 if dtype == 'f32' else tla.BFloat16,
            (rows, cols), stride, layout_tag=tla.arch.ColumnMajor if column else tla.arch.RowMajor)
    if prepared:
        for index, k, n in ((1, 4096, 24896), (4, 8192, 4096)):
            args[index] = make_fake_tensor(tla.BFloat16, ((16, k // 16), (16, n // 16)),
                ((1, n * 16), (16, 256)), origin_shape=(k, n),
                layout_tag=tla.arch.nZ).mark_layout_dynamic()
    wo_k = 512 if prepared and batch in (1, 2, 5) else 256
    return [*args, True, False, False, True, *(config[key] for key in CONFIG_KEYS), wo_k, prepared and batch == 2]


def variants():
    base = None
    for name, kernel, args in original_variants():
        yield name, kernel, args
        if name == 'VerifyFloatFloat':
            base = args[:44]
    if base is None:
        raise ValueError('Original FloatFloat sample is missing')
    for batch in range(1, 51):
        yield f'VerifyFloatFloatCheckpointSharedFamilyB{batch:02d}', glm_verify_checkpoint_shared_family, shared_arguments(base, batch)
    for batch in range(1, 6):
        yield f'VerifyFloatFloatCheckpointSharedPreparedB{batch:02d}', glm_verify_checkpoint_shared_family, shared_arguments(base, batch, True)


def variant_spec(name):
    for prefix, backend, limit in (('VerifyFloatFloatCheckpointSharedFamilyB', 'acl', 50),
                                   ('VerifyFloatFloatCheckpointSharedPreparedB', 'prepared_nz', 5)):
        match = re.fullmatch(prefix + r'(\d{2})', name)
        if match:
            batch = int(match.group(1))
            if not 1 <= batch <= limit:
                raise ValueError('Resource batch outside declared range')
            return dict(backend=backend, B=batch, entrypoint=SHARED_ENTRY,
                        state='f32', gamma='f32', runtime_to_host=RUNTIME_TO_HOST)
    match = re.fullmatch(r'Verify(Float|Bfloat)(Float|Bfloat)(|SinglePass|ShortWeights|EarlyHeads|SinglePassBatchWeights)', name)
    if match and (match.group(3) != 'SinglePassBatchWeights' or match.group(1, 2) == ('Float', 'Float')):
        return dict(backend='original', B=None, entrypoint='glm_verify',
            state='f32' if match.group(1) == 'Float' else 'bf16',
            gamma='f32' if match.group(2) == 'Float' else 'bf16', runtime_to_host=tuple(range(44)))
    raise ValueError('Unexpected resource name: ' + name)


def expected_abi(name):
    """Compute schema-4 fields from host logical arguments, never renumber by guess."""
    spec = variant_spec(name)
    static = static_matrices(spec['B']) if spec['B'] is not None else {}
    if spec['backend'] == 'prepared_nz':
        static = {i: value for i, value in static.items() if i not in (1, 4)}
    dtypes = {5: 'f32', 6: 'f32', 7: 'f32', 8: spec['gamma'], 10: spec['state'], 11: 'f32',
              **{i: 'i32' for i in range(15, 20)}}
    arguments, offset = [], 0
    for runtime_index, host_index in enumerate(spec['runtime_to_host']):
        if host_index < 28:
            fields, dtype = FIELDS, dtypes.get(host_index, 'bf16')
            mlir_type = f'memref<?x?x?x?x{dtype}, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<gm>>'
            if host_index in static:
                rows, cols, dtype = static[host_index]
                layout = ', strided<[24896, 1], offset: ?>' if host_index in (22, 23) else ''
                mlir_type = f'memref<{rows}x{cols}x{dtype}{layout}, #hivm.address_space<gm>>'
                fields = STATIC_FIELDS
            for field in fields:
                arguments.append(dict(alignment=4, field=field, index=len(arguments), kind='memref_field',
                    logical_index=runtime_index, mlir_type=mlir_type, offset=offset, scalar=None, storage_size=8))
                offset += 8
        else:
            bits = 64 if host_index < 34 else 32
            floating = host_index >= 42
            scalar = dict(bit_width=bits, category='float' if floating else 'integer',
                float_format='f32' if floating else None, integer_signedness=None if floating else 'signless')
            arguments.append(dict(alignment=4, field=None, index=len(arguments), kind='scalar',
                logical_index=runtime_index, mlir_type='f32' if floating else f'i{bits}',
                offset=offset, scalar=scalar, storage_size=bits // 8))
            offset += bits // 8
    return dict(entrypoint=spec['entrypoint'], schema_version=4, total_size=(offset + 7) // 8 * 8,
                arguments=arguments)


def validate_manifest(name, manifest):
    expected = expected_abi(name)
    runtime = manifest['runtime_metadata']
    if runtime.get('kernel_mode') != 'mix' or runtime.get('aiv_subblock_count') != 2:
        raise ValueError('GLM Verify requires one mixed kernel with two vector subblocks')
    if manifest.get('entrypoint') != expected['entrypoint'] or manifest.get('kernel_abi') != expected:
        raise ValueError(f'{name}: schema-4 entry, fields, shape, stride, offset, or argument size differs')
    count, size = len(expected['arguments']), expected['total_size']
    expected_counts = {'original': (380, 3000), 'acl': (289, 2304), 'prepared_nz': (301, 2400)}
    if (count, size) != expected_counts[variant_spec(name)['backend']]:
        raise ValueError('Internal ABI contract mismatch')
    return expected


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_bundle(path, compiler=None):
    compiler = tla.compile if compiler is None else compiler
    source = Path(__file__).with_name('glm_kda.py')
    provenance = dict(builder_sha256=sha256(Path(__file__).read_bytes()),
        source_sha256=sha256(source.read_bytes()), target='3510', pipeline_compatibility=PIPELINE_COMPATIBILITY)
    built = []
    with path.open('w', encoding='ascii', newline='\n') as dst:
        dst.write('// Generated from CATLASS DSL during the build.\n#pragma once\n')
        dst.write('// Build provenance: ' + json.dumps(provenance, sort_keys=True) + '\n')
        for name, kernel, args in variants():
            if name in {item['resource'] for item in built}:
                raise ValueError('Duplicate resource')
            artifact = compiler(kernel, *args, options='--npu-arch 3510')
            elf = Path(artifact.kernel_binary_path)
            manifest = json.loads(elf.with_name('manifest.json').read_text(encoding='utf-8'))
            abi = validate_manifest(name, manifest)
            binary = elf.read_bytes()
            if not binary.startswith(b'\x7fELF'):
                raise ValueError('Compiler did not produce ELF')
            spec = variant_spec(name)
            record = dict(resource=name, entrypoint=spec['entrypoint'], backend=spec['backend'], B=spec['B'],
                ELF_sha256=sha256(binary), manifest_sha256=sha256(elf.with_name('manifest.json').read_bytes()),
                ABI_fields=len(abi['arguments']), ABI_bytes=abi['total_size'],
                runtime_to_host_logical_indices=spec['runtime_to_host'])
            dst.write('// Resource provenance: ' + json.dumps(record, sort_keys=True) + '\n')
            dst.write(f'alignas(64) __attribute__((section(".fla_glm_kda"))) static const unsigned char {name}Data[] = {{\n')
            for offset in range(0, len(binary), 32):
                dst.write(','.join(map(str, binary[offset:offset + 32])) + ',\n')
            dst.write(f'}};\nstatic constexpr Field {name}Fields[] = {{\n')
            for arg in abi['arguments']:
                field = FIELDS.index(arg['field']) if arg['kind'] == 'memref_field' else 0
                host_index = spec['runtime_to_host'][arg['logical_index']]
                dst.write('{%d,%d,%d,%d},\n' % (host_index, field, arg['offset'], arg['storage_size']))
            dst.write('};\n')
            dst.write(f'static constexpr Kernel {name} = {{"{spec["entrypoint"]}",{name}Data,sizeof({name}Data),{name}Fields,std::size({name}Fields),{abi["total_size"]}}};\n')
            built.append(record)
            print('compiled', name, record['ELF_sha256'], flush=True)
        if len(built) != 72 or {item['B'] for item in built if item['backend'] == 'acl'} != set(range(1, 51)) or {item['B'] for item in built if item['backend'] == 'prepared_nz'} != set(range(1, 6)):
            raise ValueError('Incomplete 17+50+5 resource generation')
        if sha256(source.read_bytes()) != provenance['source_sha256'] or sha256(Path(__file__).read_bytes()) != provenance['builder_sha256']:
            raise ValueError('Builder or device source changed during resource generation')
    return dict(**provenance, resources=built, resource_count=len(built))


def build_atomic(path, compiler=None):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as staging:
        resource = Path(staging) / path.name
        record = write_bundle(resource, compiler)
        # The include is the only output. All hashes live inside it so one rename
        # commits the complete resource set and its provenance together.
        resource.replace(path)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    build_atomic(parser.parse_args().output)
