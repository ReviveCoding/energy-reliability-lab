from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
import sys
sys.dont_write_bytecode=True
import argparse,csv,hashlib,json,platform,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t as student_t
from methods import HERE,PROJECT,study_seed,v6


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    paths=[HERE/x for x in ['methods.py','run.py','test_methods.py','lock_protocol.py']]
    paths += [PROJECT/x for x in ['v6/deviceguard/methods.py','v5/deviceguard/methods.py',
        'v4/deviceguard/methods.py','v3/deviceguard/methods.py','v2/deviceguard/reference_v1.py']]
    return {str(p.relative_to(PROJECT)):sha(p) for p in paths}


def write_csv(path,rows):
    assert rows
    keys=list(rows[0])
    for row in rows:
        for k in row:
            if k not in keys: keys.append(k)
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def paired_values(a,b,label):
    a=np.asarray(a,float);b=np.asarray(b,float);d=a-b;n=len(d)
    assert n==len(a)==len(b) and np.all(np.isfinite(d))
    if n>1:
        sd=float(d.std(ddof=1));se=sd/np.sqrt(n)
        half=float(student_t.ppf(.975,n-1)*se)
        p=float(2*student_t.sf(abs(d.mean())/se,n-1)) if se else (1. if d.mean()==0 else 0.)
    else: half=float('nan');p=float('nan')
    return {**label,'n_seeds':n,'candidate_mean':float(a.mean()),'baseline_mean':float(b.mean()),
        'mean_difference':float(d.mean()),'relative_difference_percent':float(100*d.mean()/b.mean()) if b.mean() else float('nan'),
        'ci95_low':float(d.mean()-half),'ci95_high':float(d.mean()+half),'p_two_sided':p,
        'wins':int(np.sum(d < -1e-12)),'ties':int(np.sum(np.abs(d)<=1e-12)),
        'losses':int(np.sum(d>1e-12))}


def aggregate(df,keys,metrics,path):
    out=df.groupby(keys,sort=True)[metrics].agg(['mean','std'])
    out.columns=['_'.join(x) for x in out.columns]
    out.reset_index().to_csv(path,index=False)


def summaries(result,c,out,debug):
    main=pd.DataFrame(result['per_seed']);fac=pd.DataFrame(result['factorial_per_seed'])
    cfg=c['study'];family=cfg['primary_family'];keys=['condition','response_type','budget_per_case','price']
    aggregate(main,keys+['policy'],['mse_mean','mse_worst','household_p95_worst',
        'total_objective_mse_plus_price','actual_deployment_cost','upfront_total_cost','total_actual_cost','purchases'],out/'aggregate.csv')
    aggregate(fac,['condition','response_type','budget_per_case','ranking','updater'],
        ['mse_mean','mse_worst','household_p95_worst','actual_deployment_cost','purchases'],out/'factorial_aggregate.csv')
    pairs=[]
    for group,sub in main.groupby(keys,sort=True):
        for candidate,baseline in family['contrasts']+cfg['secondary_contrasts']:
            a=sub[sub.policy==candidate].sort_values('seed');b=sub[sub.policy==baseline].sort_values('seed')
            assert list(a.seed)==list(b.seed)
            for metric in ['mse_mean','total_objective_mse_plus_price','total_actual_cost']:
                label={**dict(zip(keys,group)),'contrast':candidate+'_minus_'+baseline,'metric':metric}
                member=[candidate,baseline] in family['contrasts'] and metric==family['metric'] and all(label[k]==family[k] for k in ['budget_per_case','price'])
                row=paired_values(a[metric],b[metric],label)
                row.update({'holm_family_member':member,'holm_p':float('nan'),'holm_reject_005':False})
                pairs.append(row)
    members=[r for r in pairs if r['holm_family_member']]
    assert len(members)==family['total_tests']
    if not debug:
        adjusted=0.
        for i,row in enumerate(sorted(members,key=lambda r:r['p_two_sided'])):
            adjusted=max(adjusted,min(1.,(len(members)-i)*row['p_two_sided']))
            row['holm_p']=adjusted;row['holm_reject_005']=adjusted<=.05
    write_csv(out/'paired.csv',pairs)
    fp=[]
    for group,sub in fac.groupby(['condition','response_type','budget_per_case'],sort=True):
        arms={(r,u):v.sort_values('seed') for (r,u),v in sub.groupby(['ranking','updater'])}
        r0,r1=cfg['factorial_rankings'];u0,u1=cfg['factorial_updaters']
        for candidate,baseline,name in [((r0,u1),(r0,u0),'updater_at_fitted_rank'),
            ((r1,u1),(r1,u0),'updater_at_oracle_rank'),((r1,u0),(r0,u0),'ranking_at_fitted_update'),
            ((r1,u1),(r0,u1),'ranking_at_true_update')]:
            a,b=arms[candidate],arms[baseline]
            assert list(a.seed)==list(b.seed)
            if name.startswith('updater'): assert list(a.choice_sha256)==list(b.choice_sha256)
            fp.append(paired_values(a.mse_mean,b.mse_mean,
                {**dict(zip(['condition','response_type','budget_per_case'],group)),'contrast':name,'metric':'mse_mean'}))
        a=arms[(r1,u1)].mse_mean.to_numpy()-arms[(r1,u0)].mse_mean.to_numpy()
        b=arms[(r0,u1)].mse_mean.to_numpy()-arms[(r0,u0)].mse_mean.to_numpy()
        fp.append(paired_values(a,b,{**dict(zip(['condition','response_type','budget_per_case'],group)),
            'contrast':'updater_by_ranking_interaction','metric':'mse_mean'}))
    write_csv(out/'factorial_paired.csv',fp)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--debug',action='store_true')
    args=ap.parse_args();out=Path(args.output)
    assert out.is_absolute() and HERE in out.parents,'Output must be a new absolute subdirectory of v7/deviceguard'
    assert not out.exists(),'Never overwrite an experiment directory'
    c=json.loads((HERE/'protocol.json').read_text());sources=source_hashes()
    lock_path=HERE/'PROTOCOL_LOCK.json'
    if not args.debug:
        lock=json.loads(lock_path.read_text())
        assert lock['protocol_sha256']==sha(HERE/'protocol.json') and lock['source_sha256']==sources,'Frozen code changed'
    out.mkdir(parents=True)
    start=time.time();seeds=c['debug_seeds'] if args.debug else c['final_seeds']
    (out/'RUN_START.json').write_text(json.dumps({'started_utc':datetime.now(timezone.utc).isoformat(),
        'mode':'debug' if args.debug else 'final','seeds':seeds,'protocol_sha256':sha(HERE/'protocol.json'),
        'source_sha256':sources,'environment':{'python':platform.python_version(),'numpy':np.__version__,
        'scipy':scipy.__version__,'pandas':pd.__version__,'blas_threads':1}},indent=2)+'\n')
    (out/'protocol.json').write_text(json.dumps(c,ensure_ascii=False,indent=2)+'\n')
    result={k:[] for k in ['per_seed','factorial_per_seed','pilot_queries','pilot_costs',
        'calibration','parameters','audits','query_trace']};timings=[]
    try:
        for seed in seeds:
            t0=time.time();rows=study_seed(seed,c)
            for key,value in rows.items():result[key].extend(value)
            timings.append({'seed':seed,'seconds':time.time()-t0})
            print(f'seed {seed}: {time.time()-t0:.2f}s',flush=True)
        for name,rows in result.items():write_csv(out/(name+'.csv'),rows)
        summaries(result,c,out,args.debug)
        assert len(result['per_seed'])==len(seeds)*12*2*2*5
        assert len(result['factorial_per_seed'])==len(seeds)*12*2*2*2
        summary={'status':'passed','mode':'debug' if args.debug else 'final','independent_seeds':len(seeds),
            'main_rows':len(result['per_seed']),'factorial_rows':len(result['factorial_per_seed']),
            'pilot_query_rows':len(result['pilot_queries']),'query_trace_rows':len(result['query_trace']),
            'all_total_caps_satisfied':True,'late_purchases':0,'fixed_query_updater_masks_identical':True,
            'train_privacy':v6.train_privacy(c),'target_pilot_pipeline_is_dp':False,
            'csv_sha256':{p.name:sha(p) for p in sorted(out.glob('*.csv'))}}
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        (out/'TIMING.json').write_text(json.dumps({'seconds':time.time()-start,'per_seed':timings},indent=2)+'\n')
        print(json.dumps({k:summary[k] for k in ['status','main_rows','factorial_rows','pilot_query_rows']}),flush=True)
    except Exception:
        (out/'failure.json').write_text(json.dumps({'traceback':traceback.format_exc()},indent=2)+'\n');raise


if __name__=='__main__':main()
