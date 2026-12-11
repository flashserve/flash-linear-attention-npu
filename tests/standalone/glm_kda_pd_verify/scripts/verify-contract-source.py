"""Check frozen fixture identities, independent oracle export and exact model patch."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import tempfile

root=Path(__file__).resolve().parents[1]
repo=root.parents[2]
manifest=json.loads((root/'source-manifest.json').read_text())
for name,digest in manifest.items():
    content=(root/name).read_text(encoding='utf-8').encode()
    assert hashlib.sha256(content).hexdigest()==digest,name
assert json.loads((root/'reference/definition.json').read_text())['reference']==(root/'reference/reference.py').read_text()
patch=repo/'fla/ops/ascendc/kda/glm_kda_pd_verify/docs/vllm-ascend-a0d43a9.patch'
with tempfile.TemporaryDirectory(dir=root/'logs') as directory:
    source=Path(directory)/'vllm_ascend/models/glm5next/kda.py'
    source.parent.mkdir(parents=True)
    source.write_text((root/'sources/model-baseline/kda.py').read_text(),encoding='utf-8',newline='\n')
    env=dict(os.environ,GIT_CEILING_DIRECTORIES=str(Path(directory).resolve().parent))
    subprocess.run(['git','apply','--check',str(patch)],cwd=directory,env=env,check=True)
    subprocess.run(['git','apply',str(patch)],cwd=directory,env=env,check=True)
    assert source.read_text()==(root/'sources/model-adapted/vllm_ascend/models/glm5next/kda.py').read_text()
print(f'PASS: {len(manifest)} frozen sources, reference export and exact model patch')
