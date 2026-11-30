#!/usr/bin/env python3
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import argparse,json,time,datetime,traceback
from pathlib import Path
import numpy as np,pandas as pd
from cost_policy import ROOT,ARM,old8,normalize,decide,expected_loss,observable_features,development_case,train,run_cost_policy,dump,digest,predict
from analyze_signal import comparison,holm

def generate_development(protocol,out):
    cases=[];cfg=protocol['sentinel'];start=time.perf_counter()
    for si,seed in enumerate(protocol['development_seeds']):
        for operator in cfg['operators']:
            for scenario,truth,current,law,p0,counts,unsup in development_case(seed,operator,cfg,protocol):
                case=dict(seed=seed,training_block=si%4,operator=operator,scenario=scenario,features={},risk={})
                for n in protocol['budgets']:
                    outputs,decisions,pool=decide(law,p0,counts,current[:n],cfg,unsup)
                    case['features'][str(n)]=observable_features(n,outputs,decisions,pool)
                    case['risk'][str(n)]=expected_loss(outputs[ARM],truth)
                cases.append(case)
        print(f'cost development seed {si+1}/{len(protocol["development_seeds"])} completed',flush=True)
    dump(out/'development_cases.json',cases)
    models,rows=train(cases,protocol);dump(out/'policy_models.json',models)
    pd.DataFrame(rows).to_csv(out/'training_targets.csv',index=False,float_format='%.17g')
    dump(out/'training_summary.json',dict(case_count=len(cases),training_rows=len(rows),training_seconds=time.perf_counter()-start,
        target_uses_privileged_simulation_risk=True,features_use_world_or_truth=False,
        stages_trained_on_disjoint_seed_blocks=True,source_protocol_frozen_before_development=True))
    return models

def evaluate(protocol,models,out):
    cfg=protocol['sentinel'];rows=[];details=[];requests_check=0;indistinguishability_check=0
    for seed in protocol['test_seeds']:
      for operator in cfg['operators']:
        initial={}
        for scenario,truth,current,law,p0,counts,unsup in development_case(seed,operator,cfg,protocol):
            cache={}
            def decider(prefix):
                key=old8.forecast_hash(prefix)
                if key not in cache:cache[key]=decide(law,p0,counts,prefix,cfg,unsup)
                return cache[key]
            baseouts,based,pool=decider(current[:0]);base=expected_loss(baseouts['mature_baseline'],truth)
            initial[scenario]=observable_features(0,baseouts,based,pool)
            for cap in protocol['caps']:
                requests=[]
                def provider(n):requests.append(n);return current[:n].copy()
                n,Q,d,trace=run_cost_policy(provider,decider,protocol['budgets'],cap,models)
                assert requests==[t['requested_labels'] for t in trace]
                assert all(x<y for x,y in zip(requests,requests[1:]));requests_check+=1
                comparisons=[('cost_continuation',n,Q,d)]
                # Risk-only first certification, same four planned positive looks.
                for b in protocol['budgets']:
                    if b<=0 or b>cap:continue
                    outputs,decisions,pool=decider(current[:b])
                    if decisions[ARM]['adopted'] or b==cap:
                        comparisons.append(('first_certificate',b,outputs[ARM],decisions[ARM]));break
                outputs,decisions,pool=decider(current[:cap])
                comparisons.extend([('fixed_certified',cap,outputs[ARM],decisions[ARM]),
                    ('fixed_supervised',cap,outputs['supervised_all'],dict(selected='supervised_all',adopted=True)),
                    ('no_query',0,baseouts['mature_baseline'],dict(selected='baseline',adopted=False))])
                for method,used,Q,d in comparisons:
                    risk=expected_loss(Q,truth)
                    rows.append(dict(seed=seed,operator=operator,scenario=scenario,cap=cap,method=method,
                        expected_log_loss=risk,current_label_requests=used,paid_but_abstained_labels=used if not d['adopted'] else 0,
                        objective=risk+protocol['price']*used/protocol['horizon'],price=protocol['price'],horizon=protocol['horizon'],
                        selected_candidate=d['selected'],adopted=d['adopted'],baseline_risk=base,
                        risk_harm_vs_baseline=bool(risk>base+1e-10) if method!='fixed_supervised' else None,
                        forecast_sha256=old8.forecast_hash(Q),world_as_policy_feature=False,truth_as_policy_feature=False,
                        future_labels_for_decisions=0,total_cost_certificate=False,known_p0=True,label_delay=0,
                        historical_labels_required=0 if method=='fixed_supervised' else cfg['historical_per_class'][0]*cfg['target_bins']))
                details.append(dict(seed=seed,operator=operator,scenario=scenario,cap=cap,trace=trace,
                    further_labels_not_requested=len(current)-n))
        assert initial['prior_shift']==initial['same_events_law_shift'];indistinguishability_check+=1
      print(f'cost final seed={seed} completed',flush=True)
    data=pd.DataFrame(rows);data.to_csv(out/'policy_rows.csv',index=False,float_format='%.17g');dump(out/'policy_traces.json',details)
    data.groupby(['operator','scenario','cap','method'])[['expected_log_loss','current_label_requests','paid_but_abstained_labels','objective','adopted']].mean().reset_index().to_csv(out/'policy_summary.csv',index=False,float_format='%.17g')
    primary=[]
    for cap in protocol['caps']:
        z=data[data.cap==cap].groupby(['seed','method']).objective.mean().unstack()
        primary.append(comparison(z.cost_continuation,z.first_certificate,family='cost_continuation_primary_2',cap=cap,
            candidate='cost_continuation',reference='first_certificate',metric='objective',unit='nats_plus_normalized_label_cost',practical_margin=.01,
            aggregation='equal ten operator-world cells within seed'))
    p=pd.DataFrame(primary);p['p_holm']=holm(p.p_unadjusted);p['sign_p_holm']=holm(p.sign_p);p.to_csv(out/'primary_comparisons.csv',index=False,float_format='%.17g')
    secondary=[]
    for keys,g in data.groupby(['operator','scenario','cap']):
        z=g.pivot(index='seed',columns='method',values='objective')
        for ref in ['first_certificate','fixed_certified','fixed_supervised','no_query']:
            secondary.append(comparison(z.cost_continuation,z[ref],**dict(zip(['operator','scenario','cap'],keys)),candidate='cost_continuation',reference=ref,exploratory=True))
    pd.DataFrame(secondary).to_csv(out/'exploratory_comparisons.csv',index=False,float_format='%.17g')
    dump(out/'evaluation_checks.json',dict(prefix_request_traces=requests_check,no_label_world_indistinguishability=indistinguishability_check,
        rows=len(data),test_seeds=len(protocol['test_seeds']),risk_harm_rows=int(data.risk_harm_vs_baseline.fillna(False).sum())))
    return primary

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['train','evaluate'],required=True);p.add_argument('--output',required=True,type=Path);p.add_argument('--models',type=Path)
    args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT) or out.exists():raise ValueError('Fresh phase2 output required')
    protocol=json.loads((ROOT/'protocol.json').read_text());lock=json.loads((ROOT/'source_lock.json').read_text())
    lab=ROOT.parents[2]
    for path,h in lock['sha256'].items():
        if digest(lab/path)!=h:raise AssertionError(f'Frozen source changed: {path}')
    if args.mode=='evaluate':
        pl=json.loads((ROOT/'policy_lock.json').read_text())
        if digest(args.models)!=pl['policy_models_sha256']:raise AssertionError('Policy model changed')
        models=json.loads(args.models.read_text())
    out.mkdir(parents=True);start=time.perf_counter()
    dump(out/'RUN_START.json',dict(mode=args.mode,source_lock=lock,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),threads=1))
    try:
        if args.mode=='train':generate_development(protocol,out)
        else:evaluate(protocol,models,out)
        dump(out/'runtime.json',dict(total_seconds=time.perf_counter()-start,completed=True))
        dump(out/'result_sha256.json',{p.name:digest(p) for p in sorted(out.glob('*.csv'))})
    except BaseException as e:
        dump(out/'failure.json',dict(error=str(e),traceback=traceback.format_exc()));raise

if __name__=='__main__':main()
