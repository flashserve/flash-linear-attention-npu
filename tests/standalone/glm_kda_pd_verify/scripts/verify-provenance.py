"""Verify every frozen model source against its GitHub commit blob identity."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
directory=ROOT/'sources/model-baseline'
path=directory/'provenance.json'
data=json.loads(path.read_text(encoding='utf-8'))
extra=[
    ('triton_utils.py','vllm_ascend/ops/triton/triton_utils.py','ac90e044c42aa1918805ffe3a9b0a1c4b743592a'),
    ('prepare_commit_plan.py','vllm_ascend/ops/triton/mamba/prepare_commit_plan.py','2b6456279ad7f3ae8603a956d784a77a5b1091aa'),
    ('compact_conv_state.py','vllm_ascend/ops/triton/mamba/compact_conv_state.py','5f56f191d0fc24b38646816e5fa64e60dca31a08'),
    ('gdn_attn_builder.py','vllm_ascend/attention/gdn_attn_builder.py','355b281283f4bf3efe383c2bc4f78378af95b4e0'),
    ('kda_input_projection_tp.py','vllm_ascend/models/glm5next/kda_input_projection_tp.py','66afff046d9a847341ce430398aaf1d25bd62846'),
]
for local,remote,blob in extra:
    if remote not in {x['path'] for x in data['files']}:
        data['files'].append(dict(path=remote,local_file=f'sources/model-baseline/{local}',blob=blob,
            url=f'https://github.com/{data["repository"]}/blob/{data["commit"]}/{remote}'))
for item in data['files']:
    item.setdefault('local_file','sources/model-baseline/kda.py')
    raw=(ROOT/item['local_file']).read_text(encoding='utf-8')
    source=(raw.rstrip('\n')+'\n').encode()
    blob=hashlib.sha1(f'blob {len(source)}\0'.encode()+source).hexdigest()
    assert blob==item['blob'],(item['path'],blob,item['blob'])
    item['normalized_lf_sha256']=hashlib.sha256(source).hexdigest()
    item['normalization']='CRLF to LF; exactly one final newline (transport added an empty final line)'
    item['verified_git_blob']=True
print(f'PASS: {len(data["files"])} original model files match the pinned commit blobs')
