from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,hashlib,json,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t,ttest_1samp
from methods import original,v3,v4,run_stream

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
FILES=['protocol.json','tails.py','methods.py','run.py','test_methods.py']
DEPS=['v5/twinresolve/methods.py','v4/twinresolve/methods.py','v3/twinresolve/methods.py',
      'v2/twinresolve/methods.py','physical_twin/twin.py','data/appliances_energy.csv']


def source_hashes():
    return dict(files={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in FILES},
                dependencies={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in DEPS})


def pair_summary(frame,cfg):
    rows=[]
    for eta in cfg['mixture_etas']:
        tag=str(eta).replace('.','p')
        pairs=[(f'gradient_geometry_eta{tag}',f'gradient_{b}_eta{tag}',True) for b in ['gaussian','brier']]
        pairs +=[(f'gradient_brier_eta{tag}',f'gradient_gaussian_eta{tag}',False)]
        pairs +=[(f'gradient_{a}_eta{tag}',b,False) for a in ['geometry','brier','gaussian']
                 for b in ['fixed_support','mix_uniform',f'gradient_matured_eta{tag}',f'score_joint_eta{tag}']]
        for (track,scenario),group in frame.groupby(['track','scenario']):
            for candidate,control,primary in pairs:
                a=group[group.method==candidate].set_index('seed');b=group[group.method==control].set_index('seed')
                for metric in ['mean_interval_score','coverage','mean_width','rolling_120_coverage_min']:
                    d=(a[metric]-b[metric]).sort_index().to_numpy();n=len(d)
                    half=float(t.ppf(.975,n-1)*d.std(ddof=1)/np.sqrt(n)) if n>1 else np.nan
                    pv=float(ttest_1samp(d,0).pvalue) if n>1 and d.std()>0 else (1. if np.all(d==0) else np.nan)
                    rows.append(dict(track=track,scenario=scenario,eta=eta,candidate=candidate,control=control,metric=metric,
                        candidate_mean=float(a[metric].mean()),control_mean=float(b[metric].mean()),mean_difference=float(d.mean()),
                        relative_change_percent=float(100*d.mean()/b[metric].mean()) if b[metric].mean()!=0 else np.nan,
                        t95_lower=float(d.mean()-half),t95_upper=float(d.mean()+half),n=n,
                        lower_loss_seeds=int((d< -1e-12).sum()),ties=int((abs(d)<=1e-12).sum()),p_t=pv,
                        primary_family=bool(primary and eta==cfg['primary_eta'] and metric=='mean_interval_score')))
    out=pd.DataFrame(rows);out['p_holm_primary_30']=np.nan
    ix=out.index[out.primary_family & out.p_t.notna()].to_numpy()
    ix=ix[np.argsort(out.loc[ix,'p_t'].to_numpy(),kind='stable')]
    if len(ix):out.loc[ix,'p_holm_primary_30']=np.minimum(1,np.maximum.accumulate(out.loc[ix,'p_t'].to_numpy()*(len(ix)-np.arange(len(ix)))))
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--debug',action='store_true');p.add_argument('--lock',action='store_true')
    args=p.parse_args();cfg=json.loads((HERE/'protocol.json').read_text());hashes=source_hashes()
    if args.lock:
        path=HERE/'protocol_lock.json'
        if path.exists():raise RuntimeError('lock already exists')
        path.write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(),**hashes),indent=2)+'\n');print('Protocol locked');return
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    if not args.debug:
        lock=json.loads((HERE/'protocol_lock.json').read_text())
        assert lock['files']==hashes['files'] and lock['dependencies']==hashes['dependencies'],'locked source changed'
    else:lock=dict(status='debug excluded from final',**hashes)
    (out/'execution_lock.json').write_text(json.dumps(dict(started_utc=datetime.now(timezone.utc).isoformat(),**lock),indent=2)+'\n')
    (out/'protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
    seeds=[cfg['debug_seed']] if args.debug else cfg['seeds']
    scenarios=['independent','duplicate'] if args.debug else cfg['scenarios']
    if args.debug:cfg=cfg|dict(tail_refit_period=32,tail_minimum=20)
    uci=original.uci_track(ROOT/'data/appliances_energy.csv');uci[5].to_csv(out/'uci_fixed_base_predictions.csv',index=False)
    (out/'data_metadata.json').write_text(json.dumps(uci[4],indent=2)+'\n')
    destinations=[[],[],[],[],[],[],[]];started=time.perf_counter()
    for seed in seeds:
        tracks={'synthetic_dynamics':original.synthetic_track(seed+cfg['synthetic_seed_offset'],cfg['release_lags'][-1]),
                'synthetic_nonnegative':v3.nonnegative_track(seed+cfg['synthetic_seed_offset'],cfg),
                'uci_energy_with_simulated_releases':uci[:4]}
        for tid,(track,values) in enumerate(tracks.items()):
            cal,y,scale,centers=values
            if args.debug:y=y[:160];centers=centers[:160] if centers is not None else None
            for scenario in scenarios:
                cr,releases=v4.make_releases(cal,y,cfg['revision_rng_offset']+seed+tid*10000,cfg,scenario)
                parts=run_stream(cal,cr,y,releases,cfg,scale,centers,keep=seed==seeds[0] and scenario=='independent')
                keys=dict(seed=seed,track=track,scenario=scenario)
                for dst,records in zip(destinations,parts[:7]):dst.extend(keys|r for r in records)
        print(f'Twin v6 seed {seed} complete',flush=True)
    filenames=['per_seed.csv','hint_stage_diagnostics.csv','common_reference_tail_diagnostics.csv','issuance_first_seed.csv',
               'weights_first_seed.csv','events_first_seed.csv','fit_diagnostics.csv']
    for filename,records in zip(filenames,destinations):pd.DataFrame(records).to_csv(out/filename,index=False)
    frame=pd.DataFrame(destinations[0]);pair_summary(frame,cfg).to_csv(out/'paired_comparisons.csv',index=False)
    metrics=['mean_interval_score','coverage','mean_width','rolling_120_coverage_min','hint_tangent_mse','tail_training_rows',
             'tail_fit_calls','tail_optimizer_iterations','tail_function_evaluations','tail_max_iteration_fits']
    agg=frame.groupby(['track','scenario','method'])[metrics].agg(['mean','std']).reset_index()
    agg.columns=['_'.join(x for x in c if x) if isinstance(c,tuple) else c for c in agg.columns]
    agg.to_csv(out/'aggregate.csv',index=False)
    checks={c:float(frame[c].max()) for c in ['ledger_error','drained_ledger_error','policy_ledger_error','issued_interval_error','jensen_violation','support_violation_rate']}
    assert max(checks.values())<1e-7,checks
    fit=pd.DataFrame(destinations[6])
    summary=dict(status='debug' if args.debug else 'complete',rows=len(frame),seeds=seeds,checks=checks,
        elapsed_seconds=time.perf_counter()-started,all_releases_simulated=True,uci_reused_holdout=True,
        no_new_coverage_or_regret_guarantee=True,training_bank='gaussian reference issued decisions, common to Brier and geometry',
        primary_test_family='30 paired contrasts; eta1 geometry vs gaussian and vs brier across 15 conditions',
        tail_fit_calls=len(fit),accepted_fits=int(fit.accepted.sum()) if len(fit) else 0,
        max_iteration_fits=int((fit.status==1).sum()) if len(fit) else 0)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
