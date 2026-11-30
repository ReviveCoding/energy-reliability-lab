from __future__ import annotations
import json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
seed=json.loads((HERE/'protocol.json').read_text())['final_seeds'][0]
a=HERE/'results/checkpoints'/str(seed);b=HERE/'replay_first/checkpoints'/str(seed)
rows=[]
for p in sorted(a.glob('*.csv')):
    q=b/p.name
    h=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
    rows.append(dict(file=p.name,original_sha256=h(p),replay_sha256=h(q),byte_identical=p.read_bytes()==q.read_bytes()))
assert len(rows)==8 and all(x['byte_identical'] for x in rows)
result=dict(seed=seed,independent_full_generator_replay=True,compared_numeric_csv=8,all_identical=True,files=rows,
    scope='first final seed only, all5conditions3responses4price-budgetsettings8policies; full generated observations and policy decisions rerun',
    new_statistical_units=0,external_environment=False)
(HERE/'REPLAY_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
