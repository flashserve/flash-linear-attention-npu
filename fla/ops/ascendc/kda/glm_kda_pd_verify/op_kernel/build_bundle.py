"""Compile both ordinary Verify state formats using the installed CATLASS daily."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import catlass.tla as tla
from catlass.tla.runtime import make_fake_tensor
from glm_kda_pd_verify import glm_kda_pd_verify
from glm_kda_pd_verify_legacy import glm_kda_pd_verify as legacy_verify

# Each template can retain or revert the implementation candidate independently.
CACHE_REUSE = {True: True, False: True}
COALESCE_HISTORY = {True: True, False: True}
HEAD_OWNED = {True: True, False: True}

FIELDS=('allocated','aligned','offset','size0','size1','size2','size3',
        'stride0','stride1','stride2','stride3','originShape0','originShape1')


def arguments(fp32):
    bf,fp,ix=tla.BFloat16,tla.Float32,tla.Int32
    types=(bf,bf,bf,bf,bf,bf,fp,fp,fp,fp if fp32 else bf,ix,ix,ix,fp,bf,bf,bf,bf,tla.UInt8)
    tensors=[make_fake_tensor(t,(128,),(1,),layout_tag=tla.arch.VectorLayout).mark_compact_shape_dynamic(0) for t in types]
    return tensors+[tla.Int32(1),tla.Int32(6),*[tla.Int64(1) for _ in range(5)],tla.Float32(-5.),tla.Float32(1e-6)]


def validate(manifest):
    abi=manifest['kernel_abi']
    runtime=manifest['runtime_metadata']
    if manifest['entrypoint']!='glm_kda_pd_verify' or runtime['kernel_mode']!='mix' or runtime['aiv_subblock_count']!=2:
        raise ValueError('Expected ordinary Verify C1V2 entry')
    expected=[]
    offset=0
    for logical in range(28):
        if logical<19:
            for field in FIELDS:
                expected.append((logical,field,offset,8,'memref_field'))
                offset+=8
        else:
            width=8 if 21<=logical<=25 else 4
            expected.append((logical,None,offset,width,'scalar'))
            offset+=width
    actual=[(x['logical_index'],x['field'],x['offset'],x['storage_size'],x['kind']) for x in abi['arguments']]
    if abi['schema_version']!=4 or abi['total_size']!=2032 or actual!=expected:
        raise ValueError('Compiler ABI differs from the validated 19-vector + 9-scalar schema')
    for x in abi['arguments']:
        if x['kind']=='scalar':
            wanted='f32' if x['logical_index']>=26 else ('i64' if x['storage_size']==8 else 'i32')
            if x['mlir_type']!=wanted:
                raise ValueError('Scalar type mismatch')
    return abi


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(path):
    path=Path(path)
    source=Path(__file__).with_name('glm_kda_pd_verify.py')
    provenance=dict(source_sha256=digest(source),builder_sha256=digest(__file__),target='3510',legacy_sha256=digest(Path(__file__).with_name('glm_kda_pd_verify_legacy.py')))
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary=Path(staging)/path.name
        with temporary.open('w',encoding='ascii',newline='\n') as out:
            out.write('// Generated CATLASS ordinary Verify resources.\n#pragma once\n')
            out.write('// '+json.dumps(provenance,sort_keys=True)+'\n')
            for fp32,name in ((True,'VerifyFloat'),(False,'VerifyBfloat')):
                artifact=tla.compile(glm_kda_pd_verify if HEAD_OWNED[fp32] else legacy_verify,*arguments(fp32),fp32,2,CACHE_REUSE[fp32],COALESCE_HISTORY[fp32],options='--npu-arch 3510')
                binary=Path(artifact.kernel_binary_path)
                manifest=json.loads(binary.with_name('manifest.json').read_text())
                abi=validate(manifest)
                data=binary.read_bytes()
                if data[:4]!=b'\x7fELF':
                    raise ValueError('Expected ELF kernel')
                out.write('// '+json.dumps(dict(resource=name,elf_sha256=digest(binary),manifest_sha256=digest(binary.with_name('manifest.json'))))+'\n')
                out.write(f'alignas(64) __attribute__((section(".fla_glm_pd"))) static const unsigned char {name}Data[] = {{\n')
                for start in range(0,len(data),32):
                    out.write(','.join(map(str,data[start:start+32]))+',\n')
                out.write(f'}};\nstatic constexpr Field {name}Fields[] = {{\n')
                for arg in abi['arguments']:
                    member=FIELDS.index(arg['field']) if arg['kind']=='memref_field' else 0
                    out.write('{%d,%d,%d,%d},\n'%(arg['logical_index'],member,arg['offset'],arg['storage_size']))
                out.write(f'}};\nstatic constexpr Kernel {name} = {{"glm_kda_pd_verify",{name}Data,sizeof({name}Data),{name}Fields,std::size({name}Fields),2032}};\n')
                print('compiled',name,digest(binary),flush=True)
        if digest(source)!=provenance['source_sha256'] or digest(__file__)!=provenance['builder_sha256']:
            raise ValueError('Sources changed during compilation')
        temporary.replace(path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    build(parser.parse_args().output)
