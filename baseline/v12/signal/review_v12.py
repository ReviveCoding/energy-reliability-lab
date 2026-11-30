"""Independent arithmetic review of stored results, never changes policies."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys
sys.dont_write_bytecode=True
import json,gzip,hashlib,datetime
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent

def read(path):
    return json.loads(gzip.decompress(path.read_bytes())) if path.suffix=='.gz' else json.loads(path.read_text())

def main():
    p=read(ROOT/'protocol.json');d=pd.read_csv(ROOT/'results/policy_rows.csv')
    cases=read(ROOT/'results/evaluation_cases.json.gz');traces=read(ROOT/'results/policy_traces.json.gz')
    by={(c['seed'],c['operator'],c['scenario']):c for c in cases}
    keys=['seed','operator','scenario','label_delay','method'];tab=d.set_index(keys)
    errors=[];violations=[];paid_paths={}
    for path in traces:
        case=by[(path['seed'],path['operator'],path['scenario'])]
        key=tuple(path[k] for k in keys);row=tab.loc[key]
        risk=sum((s['end']-s['start'])*case['states'][str(s['snapshot_budget'])]['risk'] for s in path['segments'])/1024.
        requests=[t['requested_labels'] for t in path['trace']]
        paid=sum(requests[i]-requests[i-1] for i in range(1,len(requests)))
        objective=risk+.1*paid/1024.
        errors.extend([abs(objective-row.objective),abs(risk-row.episode_average_log_loss),abs(paid-row.current_label_requests)])
        paid_paths[key]=requests
        for s in path['segments']:
            if s['snapshot_budget'] and not any(t['requested_labels']==s['snapshot_budget'] and t['elapsed']<=s['start'] for t in path['trace']):
                violations.append(key)
    supervised=d[d.method=='fixed_supervised']
    for row in supervised.itertuples():
        case=by[(row.seed,row.operator,row.scenario)]
        expected=(row.label_delay*case['baseline_risk']+(1024-row.label_delay)*case['states']['512']['supervised_risk'])/1024+.05
        errors.append(abs(expected-row.objective))
    # At n0 the prior-shift and same-events-law-shift worlds have identical
    # observations. Controllers must make the same first decision there.
    paired=[]
    paths_by={(t['seed'],t['operator'],t['scenario'],t['label_delay'],t['method']):t for t in traces}
    for seed in p['test_seeds']:
      for op in p['sentinel']['operators']:
        a=by[(seed,op,'prior_shift')]['states']['0'];b=by[(seed,op,'same_events_law_shift')]['states']['0']
        paired.append(a['features']==b['features'])
        for delay in p['delays']:
            aa=paths_by[(seed,op,'prior_shift',delay,'v12')]
            bb=paths_by[(seed,op,'same_events_law_shift',delay,'v12')]
            paired.append(aa['outer_plan']==bb['outer_plan'] and aa['trace'][0]['next_budget']==bb['trace'][0]['next_budget'])
    assert max(errors)<1e-12 and not violations and all(paired)
    result=dict(passed=True,maximum_independent_arithmetic_error=float(max(errors)),
        checked_non_supervised_paths=len(traces),checked_supervised_rows=len(supervised),
        paid_prefix_future_violations=len(violations),no_label_indistinguishability_checks=len(paired),
        exact_same_no_label_decisions=all(paired),uses_policy_runtime_functions=False,
        historical_accounting_clarification='The fixed-supervised terminal predictor needs no historical bank. Its delayed warm-start service uses the common historical baseline. Historical metadata zero denotes terminal fitting requirement only, not an end-to-end cold-start comparison.',
        external_validation=False,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (ROOT/'INDEPENDENT_REVIEW.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
