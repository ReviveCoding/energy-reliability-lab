"""Independent full policy replay from saved observable paths.

The data generator / risk auditor is not rerun. This reconstructs every stopping
decision, paid label count, service cost, risk objective, and policy trace using
saved observable states and frozen models. Evaluation truth is used only to
score the selected action after the replayed stopping decision.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import json,hashlib,gzip
from pathlib import Path
import pandas as pd,numpy as np
from signal_v10 import ROOT,LAB,score,predict,objective,dump,digest

def read(path):
    path=Path(path)
    return json.loads(path.read_text()) if path.exists() else json.loads(gzip.open(str(path)+'.gz','rt').read())

def main():
    p=read(ROOT/'protocol.json');cases=read(ROOT/'results/evaluation_cases.json')
    models={'continuation_v10':read(ROOT/'development/selected_models.json'),
        'refit_v9':read(ROOT/'development/refit_v9_models.json'),
        'v9_frozen_transfer':read(LAB/'v9/signal/phase2_cost/training/policy_models.json')}
    rows=[];traces=[]
    for case in cases:
      for cap in p['caps']:
        allowed=[n for n in p['budgets'] if n<=cap]
        for delay in p['delays']:
            actions=[]
            for method in models:
                trace=[];model=models[method]
                for i,n in enumerate(allowed):
                    state=case['states'][str(n)];f=state['features']
                    if i==len(allowed)-1:gain=None;parts={}
                    elif method=='v9_frozen_transfer':gain=predict(model[str(cap)][str(n)],f['base']);parts={}
                    else:gain,parts=score(model[str(cap)][str(delay)][str(n)],f,n,cap,delay,i,p)
                    buy=gain is not None and gain>0
                    trace.append(dict(requested_labels=n,elapsed=i*delay,selected=state['selected'],certified=state['adopted'],
                        predicted_net_gain=gain,buy_next=buy,**parts,feature_sha256=hashlib.sha256(json.dumps(f,sort_keys=True).encode()).hexdigest()))
                    if not buy:break
                actions.append((method,n,i,state['risk'],state['selected'],state['adopted'],state['forecast_sha256']))
                traces.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],cap=cap,delay=delay,
                    method=method,trace=trace,future_labels_for_decisions=0,world_features=False,truth_features=False))
            for i,n in enumerate(allowed[1:],1):
                s=case['states'][str(n)]
                if s['adopted'] or n==cap:break
            actions.append(('first_certificate',n,i,s['risk'],s['selected'],s['adopted'],s['forecast_sha256']))
            s=case['states'][str(cap)]
            actions.extend([('fixed_certified',cap,1,s['risk'],s['selected'],s['adopted'],s['forecast_sha256']),
                ('fixed_supervised',cap,1,s['supervised_risk'],'supervised_all',True,''),
                ('no_query',0,0,case['baseline_risk'],'baseline',False,case['states']['0']['forecast_sha256'])])
            for method,n,i,risk,name,adopted,fh in actions:
                obj,episode=objective(risk,case['baseline_risk'],n,i,delay,p)
                rows.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],cap=cap,label_delay=delay,method=method,
                    expected_log_loss=risk,baseline_risk=case['baseline_risk'],episode_average_log_loss=episode,current_label_requests=n,
                    paid_but_abstained_labels=n if not adopted else 0,response_batches=i,service_elapsed=i*delay,adopted=adopted,
                    selected_candidate=name,objective=obj,forecast_sha256=fh))
    a=pd.DataFrame(rows);b=pd.read_csv(ROOT/'results/policy_rows.csv');cols=[x for x in a if x!='forecast_sha256']
    pd.testing.assert_frame_equal(a[cols],b[cols],check_exact=False,rtol=0,atol=1e-12,check_dtype=False)
    mask=a.method!='fixed_supervised'
    assert (a.loc[mask,'forecast_sha256']==b.loc[mask,'forecast_sha256']).all()
    original=read(ROOT/'results/policy_traces.json')
    assert traces==original
    out=ROOT/'policy_reproduction';out.mkdir(exist_ok=False)
    a.to_csv(out/'policy_numeric_rows.csv',index=False,float_format='%.17g')
    dump(out/'policy_traces.json',traces)
    exact_trace=digest(out/'policy_traces.json')==digest(ROOT/'results/policy_traces.json')
    assert exact_trace
    dump(ROOT/'policy_replay_verification.json',dict(passed=True,rows=len(a),numeric_columns=cols,
        max_objective_error=float(abs(a.objective-b.objective).max()),identical_trace_sha256=exact_trace,
        certified_forecast_hashes_reproduced=True,supervised_forecast_hash_reconstructed=False,
        generator_replayed=False,audit_bounds_recomputed=False,mode='all policies replayed from saved observable paths in a fresh process'))
    print('Full saved-path policy replay passed',len(a),'rows; all traces byte-identical')

if __name__=='__main__':main()
