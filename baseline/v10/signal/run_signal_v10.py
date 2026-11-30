#!/usr/bin/env python3
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import argparse,json,time,traceback,inspect
from pathlib import Path
import numpy as np,pandas as pd
from signal_v10 import *
from analyze_signal import comparison,holm

def check_lock():
    lock=json.loads((ROOT/'source_lock.json').read_text())
    for path,h in lock['sha256'].items():
        if digest(LAB/path)!=h:raise AssertionError('Frozen source changed: '+path)
    return lock

def development(protocol,out):
    banks={};audit=[]
    for split,seeds in [('training',protocol['development_seeds']),('selection',protocol['selection_seeds'])]:
        cases=[]
        for si,seed in enumerate(seeds):
            for op,sc,t,c,l,p,e,u in make_episodes(seed,protocol):
                case,a=build_case(seed,si%4 if split=='training' else -1,op,sc,t,c,l,p,e,u,protocol)
                cases.append(case);audit.extend(dict(split=split,**x) for x in a)
            print(f'{split} seed {si+1}/{len(seeds)}',flush=True)
        banks[split]=cases;dump(out/(split+'_cases.json'),cases)
    pd.DataFrame(audit).to_csv(out/'audit_rows.csv',index=False,float_format='%.17g')
    candidates={};scores=[];target_rows=[]
    for penalty in protocol['development_penalties']:
        name='separated_ridge_'+str(penalty)
        model,targets=train(banks['training'],protocol,penalty=penalty)
        candidates[name]=model;target_rows.extend(targets)
        scores.extend(dict(configuration=name,**r) for r in case_score(banks['selection'],model,protocol,name))
    frame=pd.DataFrame(scores)
    eligible=frame[frame.cap==512].groupby('configuration').objective.mean().sort_index()
    chosen=eligible.idxmin()
    refit,refit_targets=train(banks['training'],protocol,kind='refit_v9',penalty=10.)
    target_rows.extend(refit_targets)
    dump(out/'all_development_models.json',candidates)
    dump(out/'selected_models.json',candidates[chosen]);dump(out/'refit_v9_models.json',refit)
    pd.DataFrame(target_rows).to_csv(out/'training_targets.csv',index=False,float_format='%.17g')
    frame.to_csv(out/'selection_rows.csv',index=False,float_format='%.17g')
    dump(out/'selection.json',dict(chosen=chosen,criterion='equal validation seeds x10 cells x3 delays at cap512',
        scores=eligible.to_dict(),selection_seed_count=len(protocol['selection_seeds']),test_results_seen=False,
        fixed_candidate_learning_targets_zero=all(abs(x['learning_target'])<1e-12 for x in target_rows if x['rollout_candidate'] in FIXED or x['rollout_candidate']=='baseline')))
    print('Selected '+chosen+' '+str(eligible.to_dict()),flush=True)

def summarize(data,out,protocol):
    groups=['operator','scenario','cap','label_delay','method']
    metrics=['expected_log_loss','episode_average_log_loss','current_label_requests','paid_but_abstained_labels','objective','adopted']
    data.groupby(groups)[metrics].mean().reset_index().to_csv(out/'policy_summary.csv',index=False,float_format='%.17g')
    primary=[]
    z=data[(data.cap==512)&(data.label_delay==0)].groupby(['seed','method']).objective.mean().unstack()
    for reference in protocol['primary_family']['references']:
        primary.append(comparison(z.continuation_v10,z[reference],family=protocol['primary_family']['name'],candidate='continuation_v10',
            reference=reference,cap=512,delay=0,metric='objective',practical_margin=.01,aggregation='equal ten cells within seed'))
    p=pd.DataFrame(primary);p['p_holm']=holm(p.p_unadjusted);p['sign_p_holm']=holm(p.sign_p)
    p['practical_mean_improvement']=p.difference<=-.01
    p.to_csv(out/'primary_comparisons.csv',index=False,float_format='%.17g')
    secondary=[]
    for keys,g in data.groupby(['operator','scenario','cap','label_delay']):
        w=g.pivot(index='seed',columns='method',values='objective')
        for ref in protocol['references']:
            secondary.append(comparison(w.continuation_v10,w[ref],**dict(zip(['operator','scenario','cap','delay'],keys)),reference=ref,exploratory=True))
    pd.DataFrame(secondary).to_csv(out/'exploratory_comparisons.csv',index=False,float_format='%.17g')
    macro=[]
    for (cap,delay),g in data.groupby(['cap','label_delay']):
        z=g.groupby(['seed','method']).objective.mean().unstack()
        for ref in protocol['references']:
            macro.append(comparison(z.continuation_v10,z[ref],cap=cap,delay=delay,reference=ref,exploratory=True))
    pd.DataFrame(macro).to_csv(out/'exploratory_macro.csv',index=False,float_format='%.17g')
    reprice=[]
    for price in protocol['reprice_grid']:
        dd=data.copy();dd['reprice_objective']=dd.episode_average_log_loss+price*dd.current_label_requests/protocol['horizon']
        a=dd.groupby(['cap','label_delay','method']).reprice_objective.mean().reset_index();a['price']=price;a['policy_retrained']=False
        reprice.extend(a.to_dict('records'))
    pd.DataFrame(reprice).to_csv(out/'frozen_policy_repricing.csv',index=False,float_format='%.17g')
    return primary

def evaluate(protocol,models,refit,frozen,out,seeds):
    cfg=protocol['sentinel'];rows=[];traces=[];audit=[];cases=[];checked=0;indist=0
    for si,seed in enumerate(seeds):
        initial={}
        for op,sc,truth,current,law,p0,counts,unsup in make_episodes(seed,protocol):
            cache={}
            def decider(prefix):
                key=old8.forecast_hash(prefix)
                if key not in cache:cache[key]=decide(law,p0,counts,prefix,cfg,unsup)
                return cache[key]
            baseouts,based,pool=decider(current[:0]);base=expected_loss(baseouts['mature_baseline'],truth)
            initial[(op,sc)]=feature_state(0,baseouts,based,pool)
            case,aa=build_case(seed,-1,op,sc,truth,current,law,p0,counts,unsup,protocol);cases.append(case);audit.extend(aa)
            for cap in protocol['caps']:
              allowed=[n for n in protocol['budgets'] if n<=cap]
              for delay in protocol['delays']:
                comparisons=[]
                for method,kind,model in [('continuation_v10','separated',models),('refit_v9','refit_v9',refit),('v9_frozen_transfer','v9_frozen_transfer',frozen)]:
                    requested=[]
                    def provider(n):requested.append(n);return current[:n].copy()
                    n,batches,Q,d,trace=run_policy(provider,decider,protocol,cap,delay,model,kind)
                    assert requested==[x['requested_labels'] for x in trace]
                    assert requested==allowed[:len(requested)] and max(requested)==n
                    assert trace[-1]['buy_next']==False;checked+=1
                    comparisons.append((method,n,batches,Q,d))
                    traces.append(dict(seed=seed,operator=op,scenario=sc,cap=cap,delay=delay,method=method,trace=trace,
                        future_labels_for_decisions=0,world_features=False,truth_features=False))
                for i,n in enumerate(allowed[1:],1):
                    outputs,decisions,pool=decider(current[:n])
                    if decisions[ARM]['adopted'] or n==cap:
                        comparisons.append(('first_certificate',n,i,outputs[ARM],decisions[ARM]));break
                outputs,decisions,pool=decider(current[:cap])
                comparisons.extend([('fixed_certified',cap,1,outputs[ARM],decisions[ARM]),
                    ('fixed_supervised',cap,1,outputs['supervised_all'],dict(adopted=True,selected='supervised_all')),
                    ('no_query',0,0,baseouts['mature_baseline'],dict(adopted=False,selected='baseline'))])
                for method,n,batches,Q,d in comparisons:
                    risk=expected_loss(Q,truth);obj,episode=objective(risk,base,n,batches,delay,protocol)
                    rows.append(dict(seed=seed,operator=op,scenario=sc,cap=cap,label_delay=delay,method=method,
                        expected_log_loss=risk,baseline_risk=base,episode_average_log_loss=episode,
                        current_label_requests=n,paid_but_abstained_labels=n if not d['adopted'] else 0,
                        response_batches=batches,service_elapsed=batches*delay,adopted=d['adopted'],selected_candidate=d['selected'],
                        objective=obj,price=protocol['price'],horizon=protocol['horizon'],p0_mode='estimated_256',
                        p0_estimation_labels_required=0 if method=='fixed_supervised' else protocol['estimated_p0_labels'],
                        historical_channel_labels_required=0 if method=='fixed_supervised' else cfg['historical_per_class'][0]*cfg['target_bins'],
                        risk_harm_vs_baseline=bool(risk>base+1e-10) if method!='fixed_supervised' else False,
                        risk_certificate=method!='fixed_supervised',total_cost_certificate=False,
                        world_features=False,truth_features=False,future_labels_for_decisions=0,
                        forecast_sha256=old8.forecast_hash(Q)))
        for op in cfg['operators']:
            assert initial[(op,'prior_shift')]==initial[(op,'same_events_law_shift')];indist+=1
        print(f'evaluation seed {si+1}/{len(seeds)}',flush=True)
    data=pd.DataFrame(rows);data.to_csv(out/'policy_rows.csv',index=False,float_format='%.17g')
    pd.DataFrame(audit).to_csv(out/'audit_rows.csv',index=False,float_format='%.17g')
    dump(out/'evaluation_cases.json',cases);dump(out/'policy_traces.json',traces)
    summarize(data,out,protocol)
    dump(out/'evaluation_checks.json',dict(seed_count=len(seeds),rows=len(rows),prefix_checks=checked,
        no_label_indistinguishability=indist,audit_rows=len(audit),nonempty_bounds=sum(a['upper'] is not None for a in audit),
        bound_failures=sum(not a['covers'] for a in audit),risk_harms=int(data.risk_harm_vs_baseline.sum()),
        no_future_labels=True,no_world_features=True,no_truth_features=True))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',required=True,choices=['development','evaluate','debug'])
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT) or out.exists():raise ValueError('Fresh output inside v10/signal required')
    p=json.loads((ROOT/'protocol.json').read_text());lock=check_lock();out.mkdir(parents=True)
    dump(out/'RUN_START.json',dict(mode=args.mode,started_utc=utc(),source_lock_sha256=digest(ROOT/'source_lock.json'),threads=1))
    start=time.perf_counter()
    try:
        if args.mode=='development':development(p,out)
        else:
            pl=json.loads((ROOT/'policy_lock.json').read_text())
            for name,h in pl['model_sha256'].items():
                if digest(ROOT/'development'/name)!=h:raise AssertionError('Model changed')
            models=json.loads((ROOT/'development/selected_models.json').read_text())
            refit=json.loads((ROOT/'development/refit_v9_models.json').read_text())
            frozen=json.loads((LAB/'v9/signal/phase2_cost/training/policy_models.json').read_text())
            seeds=[p['debug_seed']] if args.mode=='debug' else p['test_seeds']
            evaluate(p,models,refit,frozen,out,seeds)
        dump(out/'runtime.json',dict(seconds=time.perf_counter()-start,completed=True))
        dump(out/'result_sha256.json',{x.name:digest(x) for x in sorted(out.glob('*.csv'))})
    except BaseException as exc:
        dump(out/'failure.json',dict(error=str(exc),traceback=traceback.format_exc(),time=utc()));raise

if __name__=='__main__':main()
