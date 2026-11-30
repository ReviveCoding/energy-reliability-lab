#!/usr/bin/env python3
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import argparse,json,time,platform,traceback
from pathlib import Path
import numpy as np,pandas as pd,scipy
from signal_v9 import ROOT,LAB,ARMS,old8,normalize,decide,fast_unsupervised,expected_loss,acquire,dump,digest
from analyze_signal import analyze

def run(out,seeds,protocol):
    cfg=protocol['sentinel'];offset=protocol['offset'];static=[];audit_rows=[];policies=[];traces=[]
    for seed in seeds:
      for oi,operator in enumerate(cfg['operators']):
        A,true_p0,worlds=old8.worlds(cfg,operator);E,B=A.shape;law_n=cfg['historical_per_class'][0]
        hist_rng=np.random.default_rng(offset+seed+oi*100000+law_n)
        law_counts=np.stack([hist_rng.multinomial(law_n,A[:,y]) for y in range(B)],axis=1)
        prng=np.random.default_rng(offset+seed+oi*100000+70000000)
        estimated_p0=normalize(prng.multinomial(protocol['estimated_p0_labels'],true_p0)+cfg['smoothing'])
        for p0_mode,p0 in [('known',true_p0),('estimated256',estimated_p0)]:
          hashes={}
          for scenario,truth in worlds.items():
            code=0 if scenario=='stable' else 1
            poolseed=offset+seed+oi*1000000+law_n*20+code*30000000
            current=old8.draw_observations(truth,max(cfg['current_label_budgets']),poolseed+111)
            test=old8.draw_observations(truth,cfg['test_samples'],poolseed+222)
            erng=np.random.default_rng(poolseed+333)
            events=erng.choice(E,size=cfg['event_budgets'][0],p=truth.sum(1)/truth.sum())
            counts=np.bincount(events,minlength=E)
            unsup=fast_unsupervised(law_counts,p0,counts,cfg)
            meta=dict(seed=seed,p0_mode=p0_mode,operator=operator,scenario=scenario,
                historical_channel_labels=law_n*B,p0_estimation_labels=0 if p0_mode=='known' else protocol['estimated_p0_labels'],
                unlabeled_events=len(events),forecast_horizon=cfg['forecast_batch_size'])
            cached={}
            for n in cfg['current_label_budgets']:
                result=decide(law_counts,p0,counts,current[:n],cfg,unsup);cached[n]=result
                outputs,decisions,pool=result
                base=expected_loss(outputs['mature_baseline'],truth)
                poolrisks={k:expected_loss(v['joint'],truth) for k,v in pool.items()}
                poolbest=min([base]+list(poolrisks.values()))
                for method,Q in outputs.items():
                    q=normalize(Q);risk=expected_loss(Q,truth);d=decisions.get(method)
                    if d:
                        certbest=min([base]+[poolrisks[k] for k in d['eligible_candidates']])
                        covered=all(float(np.sum(truth*pool[b['candidate']]['difference']))<=b['upper']+1e-10 for b in d['bounds'] if b['upper'] is not None)
                        used=n
                    else:certbest=risk;covered=True;used=n if method=='supervised_all' else (n+1)//2 if method=='supervised_fit' else 0
                    row=dict(**meta,current_label_budget=n,method=method,expected_log_loss=risk,
                        test_log_loss=-float(np.log(q[test[:,0],test[:,1]]).mean()),expected_difference=risk-base,
                        current_label_requests=used,fit_labels=(n+1)//2 if method in ARMS or method=='supervised_fit' else n if method=='supervised_all' else 0,
                        adopted=bool(d['adopted']) if d else False,selected_candidate=d['selected'] if d else method,
                        pool_best_risk=poolbest,certified_best_risk=certbest,
                        certificate_exclusion_gap=certbest-poolbest if d else 0.,selection_gap=risk-certbest if d else 0.,
                        all_bounds_cover_truth=covered,forecast_sha256=old8.forecast_hash(Q),
                        test_labels_for_decisions=0,truth_for_decisions=False,
                        historical_labels_required=(0 if method in ('supervised_all','supervised_fit') and n else (0 if p0_mode=='known' else protocol['estimated_p0_labels']) if method=='p0_only' else law_n*B+(0 if p0_mode=='known' else protocol['estimated_p0_labels'])))
                    for price in protocol['prices']:row['objective_label_price_'+str(price).replace('.','_')]=risk+price*used/cfg['forecast_batch_size']
                    static.append(row)
                    if d:
                        for bound in d['bounds']:
                            true_diff=float(np.sum(truth*pool[bound['candidate']]['difference']))
                            audit_rows.append(dict(**meta,current_label_budget=n,method=method,**bound,
                                true_difference=true_diff,bound_covers_truth=bound['upper'] is None or true_diff<=bound['upper']+1e-10,evaluation_only_truth=True))
                if n==0:hashes[scenario]=old8.forecast_hash(outputs['mature_baseline'])
            Qbase=cached[0][0]['mature_baseline'];base=expected_loss(Qbase,truth)
            # Decider recomputes from the requested prefix; it never reads cached future decisions.
            request_cache={}
            def decider(prefix):
                # Pure memoization keyed by the complete requested prefix. The
                # caller receives no cache, later prefix, or future stop result.
                # This cache starts empty after the fixed-budget evaluation.
                key=old8.forecast_hash(prefix)
                if key not in request_cache:request_cache[key]=decide(law_counts,p0,counts,prefix,cfg,unsup)
                return request_cache[key]
            for delay in protocol['label_service_delays']:
              for cap in cfg['policy_caps']:
                for arm in ARMS:
                    (last,used,now,trace)=acquire(lambda n:current[:n].copy(),decider,cfg['current_label_budgets'],cap,arm,delay,cfg['forecast_batch_size'])
                    if last is None:Q=Qbase;d=dict(adopted=False,selected='baseline')
                    else:Q,d=last
                    risk=expected_loss(Q,truth)
                    effective=base if not d['adopted'] else (min(now,cfg['forecast_batch_size'])*base+max(0,cfg['forecast_batch_size']-now)*risk)/cfg['forecast_batch_size']
                    row=dict(**meta,cap=cap,label_delay=delay,method='stop_'+arm,expected_log_loss=risk,
                        episode_average_log_loss=effective,current_label_requests=used,
                        paid_but_abstained_labels=used if not d['adopted'] else 0,
                        adopted=d['adopted'],selected_candidate=d['selected'],deployment_time=now if d['adopted'] else cfg['forecast_batch_size'],
                        forecast_sha256=old8.forecast_hash(Q),historical_labels_required=law_n*B+(0 if p0_mode=='known' else protocol['estimated_p0_labels']),
                        current_joint_fixed=True,latency_modelled=True,total_cost_certificate=False,
                        test_labels_for_decisions=0,truth_for_decisions=False,checks_performed=len(trace))
                    for price in protocol['prices']:row['objective_label_price_'+str(price).replace('.','_')]=effective+price*used/cfg['forecast_batch_size']
                    policies.append(row)
                    traces.append(dict(**meta,cap=cap,label_delay=delay,method='stop_'+arm,trace=trace,
                        further_labels_not_requested=len(current)-used,poststop_fit_forbidden=True))
                for method,Q,used in [('no_query',Qbase,0),('fixed_supervised',cached[cap][0]['supervised_all'],cap)]:
                    risk=expected_loss(Q,truth);now=delay if used else 0
                    effective=(min(now,cfg['forecast_batch_size'])*base+max(0,cfg['forecast_batch_size']-now)*risk)/cfg['forecast_batch_size']
                    row=dict(**meta,cap=cap,label_delay=delay,method=method,expected_log_loss=risk,
                        episode_average_log_loss=effective,current_label_requests=used,paid_but_abstained_labels=0,
                        adopted=bool(used),selected_candidate=method,deployment_time=now,
                        forecast_sha256=old8.forecast_hash(Q),historical_labels_required=0 if used else law_n*B+(0 if p0_mode=='known' else protocol['estimated_p0_labels']),
                        current_joint_fixed=True,latency_modelled=True,total_cost_certificate=False,
                        test_labels_for_decisions=0,truth_for_decisions=False,checks_performed=1 if used else 0)
                    for price in protocol['prices']:row['objective_label_price_'+str(price).replace('.','_')]=effective+price*used/cfg['forecast_batch_size']
                    policies.append(row)
          if hashes['prior_shift']!=hashes['same_events_law_shift']:raise AssertionError('No-label worlds distinguished')
      print(f'signal v9 seed={seed} completed',flush=True)
    for name,rows in [('static_rows',static),('audit_rows',audit_rows),('acquisition_rows',policies)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.17g')
    dump(out/'acquisition_traces.json',traces)
    primary=analyze(out)
    return dict(static_rows=len(static),audit_rows=len(audit_rows),acquisition_rows=len(policies),primary=primary)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--debug',action='store_true')
    args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT) or out.exists():raise ValueError('Fresh output under v9/signal required')
    protocol=json.loads((ROOT/'protocol.json').read_text())
    if not args.debug:
        lock=json.loads((ROOT/'protocol_lock.json').read_text())
        for name,h in lock['sha256'].items():
            if digest(LAB/name)!=h:raise AssertionError(f'Frozen dependency changed: {name}')
    seeds=[protocol['debug_seed']] if args.debug else protocol['seeds']
    out.mkdir(parents=True);t=time.perf_counter()
    dump(out/'RUN_START.json',dict(debug=args.debug,seeds=seeds,threads=1,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,command=sys.argv))
    try:
        result=run(out,seeds,protocol)
        dump(out/'summary.json',dict(completed=True,**result))
        dump(out/'runtime.json',dict(total_seconds=time.perf_counter()-t))
        dump(out/'result_sha256.json',{f.name:digest(f) for f in sorted(out.glob('*.csv'))})
    except BaseException as e:
        dump(out/'failure.json',dict(error=str(e),traceback=traceback.format_exc()));raise
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
