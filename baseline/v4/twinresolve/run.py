from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import t
from methods import original,v3,make_releases,run_stream,projection_pilot

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def comparisons(frame,pairs):
    rows=[]
    for (track,scenario),g in frame.groupby(['track','scenario']):
        for candidate,control in pairs:
            a=g[g.method==candidate].set_index('seed');b=g[g.method==control].set_index('seed')
            for metric in ['mean_interval_score','coverage_error_abs','mean_width','coverage']:
                d=(a[metric]-b[metric]).sort_index().to_numpy();n=len(d)
                half=t.ppf(.975,n-1)*d.std(ddof=1)/np.sqrt(n) if n>1 else np.nan
                rows.append(dict(track=track,scenario=scenario,candidate=candidate,control=control,metric=metric,
                                 mean_difference=float(d.mean()),t95_lower=float(d.mean()-half),
                                 t95_upper=float(d.mean()+half),wins=int((d< -1e-12).sum()),
                                 ties=int((abs(d)<=1e-12).sum()),n=n))
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=ROOT/'data/appliances_energy.csv')
    parser.add_argument('--debug',action='store_true')
    args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((HERE/'protocol.json').read_text())
    files=['protocol.json','methods.py','run.py','test_methods.py']
    hashes={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in files}
    if not args.debug:
        lock=json.loads((HERE/'protocol_lock.json').read_text())
        assert lock['sha256']==hashes,'source changed after protocol lock'
    else:
        lock={'status':'debug only; excluded from final results','sha256':hashes}
    (out/'execution_lock.json').write_text(json.dumps(lock|{'started_utc':datetime.now(timezone.utc).isoformat(),
        'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest()},indent=2)+'\n')
    (out/'protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
    start=time.perf_counter()
    seeds=[87121] if args.debug else cfg['seeds']
    scenarios=['independent','duplicate'] if args.debug else cfg['scenarios']
    uci=original.uci_track(args.data)
    uci[5].to_csv(out/'uci_fixed_base_predictions.csv',index=False)
    (out/'data_metadata.json').write_text(json.dumps(uci[4],indent=2)+'\n')
    all_rows,issues,weights,stages,projections=[],[],[],[],[]
    for seed in seeds:
        tracks={'synthetic_dynamics':original.synthetic_track(seed+cfg['synthetic_seed_offset'],24),
                'synthetic_nonnegative':v3.nonnegative_track(seed+cfg['synthetic_seed_offset'],cfg),
                'uci_energy_with_simulated_releases':uci[:4]}
        for tid,(track,values) in enumerate(tracks.items()):
            cal,y,scale,centers=values
            if args.debug:
                y=y[:90];centers=centers[:90] if centers is not None else None
            for scenario in scenarios:
                cr,r=make_releases(cal,y,cfg['revision_rng_offset']+seed+tid*10000,cfg,scenario)
                rows,ir,wr,sr,_=run_stream(cal,cr,y,r,cfg,scale,centers,keep=seed==seeds[0] and scenario=='independent')
                keys=dict(seed=seed,track=track,scenario=scenario)
                all_rows.extend(keys|v for v in rows);issues.extend(keys|v for v in ir)
                weights.extend(keys|v for v in wr);stages.extend(keys|v for v in sr)
        pcfg=cfg|({'projection_issues':8} if args.debug else {})
        projections.extend(projection_pilot(seed,pcfg))
        print(f'Twin v4 seed {seed} complete',flush=True)
    frame=pd.DataFrame(all_rows)
    frame.to_csv(out/'per_seed.csv',index=False)
    metrics=[c for c in frame.select_dtypes(include='number') if c!='seed']
    agg=frame.groupby(['track','scenario','method'])[metrics].agg(['mean','std']).reset_index()
    agg.columns=['_'.join(str(x) for x in c if x) if isinstance(c,tuple) else c for c in agg.columns]
    agg.to_csv(out/'aggregate.csv',index=False)
    comparisons(frame,cfg['primary_pairs']).to_csv(out/'paired_comparisons.csv',index=False)
    pd.DataFrame(issues).to_csv(out/'issuance_first_seed.csv',index=False)
    pd.DataFrame(weights).to_csv(out/'weights_first_seed.csv',index=False)
    pd.DataFrame(stages).to_csv(out/'hint_stage_diagnostics.csv',index=False)
    projection=pd.DataFrame(projections);projection.to_csv(out/'projection_per_issue.csv',index=False)
    pagg=projection.groupby(['seed','domain','hint_family']).agg(
        error_squared_before=('error_squared_before','mean'),error_squared_after=('error_squared_after','mean'),
        projection_movement_squared=('projection_movement_squared','mean'),
        max_pythagorean_residual=('pythagorean_residual','max'),max_kkt_residual=('kkt_residual','max')).reset_index()
    pagg.to_csv(out/'projection_per_seed.csv',index=False)
    checks={c:float(frame[c].max()) for c in ['loss_ledger_error','drained_loss_error','hint_ledger_error',
        'drained_hint_error','finite_identity_error','known_lower_violations','jensen_violation','support_violation_rate']}
    for key,value in checks.items(): assert value<1e-7,(key,value)
    # The exact projection inequality has numerical slack bounded by 2*KKT.
    projection_certificate_error=float((projection.pythagorean_residual-2*projection.kkt_residual).max())
    assert projection_certificate_error<1e-7
    noop=projection[(projection.domain=='global_nonnegative')&(projection.hint_family=='support_gaussian')]
    assert noop.projection_movement_squared.max()<1e-8
    dup=frame[(frame.scenario=='duplicate')&(frame.method.isin(['mix_joint_support','mix_one_support']))]
    duplicate_error=float(dup.pivot(index=['seed','track'],columns='method',values='mean_interval_score').diff(axis=1).iloc[:,-1].abs().max())
    assert duplicate_error<1e-8
    summary={'status':'debug' if args.debug else 'complete','rows':len(frame),'seeds':seeds,'checks':checks,
        'projection_rows':len(projection),'projection_max_pythagorean_residual':float(projection.pythagorean_residual.max()),
        'projection_numerical_certificate_error':projection_certificate_error,
        'projection_supported_noop_max_movement_squared':float(noop.projection_movement_squared.max()),
        'duplicate_joint_vs_single_max_score_difference':duplicate_error,
        'elapsed_seconds':time.perf_counter()-start,'uci_reused_holdout':True,'all_releases_simulated':True,
        'new_regret_or_coverage_guarantee':False,'projection_integrated_into_online_mixture':False}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
