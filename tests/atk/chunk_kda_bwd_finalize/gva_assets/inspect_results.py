import argparse
import ast
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('root',type=Path)
a=p.parse_args()
summary=[]
for path in sorted(a.root.rglob('*reports*.json')):
    rows=json.loads(path.read_text())
    for row in rows:
        detail=row.get('精度详情')
        checks=[]
        if isinstance(detail,str) and detail.startswith('{'):
            try:
                parsed=ast.literal_eval(detail)
                checks=[x['result'] for outputs in parsed.values() for x in outputs]
            except (ValueError,SyntaxError): pass
        summary.append(dict(report=str(path),case_id=row.get('编号'),run=row.get('运行结果'),
            output_comparisons=len(checks),passed_outputs=sum(x is True for x in checks),
            failed_outputs=sum(x is False for x in checks),failure=str(row.get('失败原因'))[:1200],
            flags={k:v for k,v in row.items() if '通过' in k}))
print(json.dumps(summary,ensure_ascii=False,indent=2,default=str))
