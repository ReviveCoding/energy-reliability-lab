from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import sys
sys.dont_write_bytecode=True
import argparse,csv,hashlib,json,platform,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t as student_t, binomtest
from methods import HERE,PROJECT,study_seed,v6


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    paths=[HERE/x for x in ['methods.py','run.py','test_methods.py','lock_protocol.py']]
    paths += [PROJECT/x for x in ['v7/deviceguard/methods.py','v7/deviceguard/test_methods.py','v7/deviceguard/protocol.json',
        'v6/deviceguard/methods.py','v5/deviceguard/methods.py','v4/deviceguard/methods.py',
        'v3/deviceguard/methods.py','v2/deviceguard/reference_v1.py']]
    return {str(p.relative_to(PROJECT)):sha(p) for p in paths}


def write_csv(path, rows):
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
    else:half=float('nan');p=float('nan')
    wins=int(np.sum(d < -1e-12));ties=int(np.sum(np.abs(d)<=1e-12));losses=int(np.sum(d>1e-12))
    sign=float(binomtest(wins,wins+losses,.5,alternative='two-sided').pvalue) if wins+losses else 1.
    relative=float(100*d.mean()/b.mean()) if b.mean() else float('nan')
    return {**label,'n_seeds':n,'candidate_mean':float(a.mean()),'baseline_mean':float(b.mean()),
        'mean_difference':float(d.mean()),'relative_difference_percent':relative,
        'ci95_low':float(d.mean()-half),'ci95_high':float(d.mean()+half),'p_two_sided':p,
        'wins':wins,'ties':ties,'losses':losses,'sign_p_two_sided':sign,
        'practical_mean_improvement':bool(relative < -.5)}


def aggregate(df,keys,metrics,path):
    out=df.groupby(keys,sort=True)[metrics].agg(['mean','std'])
    out.columns=['_'.join(x) for x in out.columns]
    out.reset_index().to_csv(path,index=False)


def summaries(result,c,out,debug):
    main=pd.DataFrame(result['per_seed']);oracle=pd.DataFrame(result['oracle_per_seed'])
    ablation=pd.DataFrame(result['ablation_per_seed']);cfg=c['study']
    keys=['condition','response_type','budget_per_case','price']
    metrics=['mse_mean','mse_worst','household_p95_worst','total_objective_mse_plus_price',
             'actual_deployment_cost','upfront_total_cost','total_actual_cost','purchases']
    aggregate(main,keys+['policy'],metrics,out/'aggregate.csv')
    aggregate(oracle,keys+['policy'],metrics+['expected_gross_gain','expected_net_gain'],out/'oracle_aggregate.csv')
    aggregate(ablation,keys+['updater'],[x for x in metrics if x!='upfront_total_cost'],out/'ablation_aggregate.csv')
    full=pd.concat([main,oracle],ignore_index=True);pairs=[]
    contrasts=[('coherent_contraction','none'),('coherent_contraction','structured_residual'),
        ('coherent_contraction','sensitivity_optional'),('screened_coherent','coherent_contraction'),
        ('screened_coherent','none'),('oracle_optional_true_centered','none'),
        ('oracle_optional_true_response','none'),('oracle_optional_true_response','oracle_optional_true_centered')]
    for group,sub in full.groupby(keys,sort=True):
        for candidate,baseline in contrasts:
            a=sub[sub.policy==candidate].sort_values('seed');b=sub[sub.policy==baseline].sort_values('seed')
            assert list(a.seed)==list(b.seed)
            for metric in ['mse_mean','total_objective_mse_plus_price','total_actual_cost']:
                label={**dict(zip(keys,group)),'candidate':candidate,'baseline':baseline,'metric':metric}
                family=''
                for name,spec in cfg['primary_families'].items():
                    if [candidate,baseline] in spec['contrasts'] and metric==spec['metric'] and all(
                        label[k]==spec[k] for k in ['response_type','budget_per_case','price']):family=name
                row=paired_values(a[metric],b[metric],label)
                row.update(primary_family=family,holm_p=float('nan'),holm_reject_005=False,
                    sign_holm_p=float('nan'),sign_holm_reject_005=False)
                pairs.append(row)
    for name,spec in cfg['primary_families'].items():
        members=[r for r in pairs if r['primary_family']==name]
        assert len(members)==spec['total_tests']
        if not debug:
            for key,dest,reject in [('p_two_sided','holm_p','holm_reject_005'),
                                     ('sign_p_two_sided','sign_holm_p','sign_holm_reject_005')]:
                adjusted=0.
                for i,row in enumerate(sorted(members,key=lambda r:r[key])):
                    adjusted=max(adjusted,min(1.,(len(members)-i)*row[key]))
                    row[dest]=adjusted;row[reject]=adjusted<=.05
    write_csv(out/'paired.csv',pairs)
    write_csv(out/'primary_comparisons.csv',[r for r in pairs if r['primary_family']])
    apairs=[]
    for group,sub in ablation.groupby(keys,sort=True):
        for updater in cfg['ablation_updaters'][1:]:
            a=sub[sub.updater==updater].sort_values('seed');b=sub[sub.updater=='fitted'].sort_values('seed')
            assert list(a.seed)==list(b.seed) and list(a.choice_sha256)==list(b.choice_sha256)
            assert list(a.total_actual_cost)==list(b.total_actual_cost)
            apairs.append(paired_values(a.mse_mean,b.mse_mean,{**dict(zip(keys,group)),
                'candidate':updater,'baseline':'fitted','metric':'mse_mean','primary_family':''}))
    write_csv(out/'ablation_paired.csv',apairs)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--debug',action='store_true')
    args=ap.parse_args();out=Path(args.output)
    assert out.is_absolute() and HERE in out.parents,'Output must be a new absolute subdirectory of v8/deviceguard'
    assert not out.exists(),'Never overwrite an experiment directory'
    c=json.loads((HERE/'protocol.json').read_text());sources=source_hashes()
    if not args.debug:
        lock=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())
        assert lock['protocol_sha256']==sha(HERE/'protocol.json') and lock['source_sha256']==sources,'Frozen code changed'
    out.mkdir(parents=True);start=time.time();seeds=c['debug_seeds'] if args.debug else c['final_seeds']
    (out/'RUN_START.json').write_text(json.dumps({'started_utc':datetime.now(timezone.utc).isoformat(),
        'mode':'debug' if args.debug else 'final','seeds':seeds,'protocol_sha256':sha(HERE/'protocol.json'),
        'source_sha256':sources,'environment':{'python':platform.python_version(),'numpy':np.__version__,
        'scipy':scipy.__version__,'pandas':pd.__version__,'blas_threads':1}},indent=2)+'\n')
    (out/'protocol.json').write_text(json.dumps(c,ensure_ascii=False,indent=2)+'\n')
    result=None;timings=[]
    try:
        for seed in seeds:
            t0=time.time();rows=study_seed(seed,c)
            if result is None:result={k:[] for k in rows}
            for key,value in rows.items():result[key].extend(value)
            timings.append({'seed':seed,'seconds':time.time()-t0})
            (out/'PROGRESS.json').write_text(json.dumps({'completed_seeds':[x['seed'] for x in timings],
                'counts':{k:len(v) for k,v in result.items()}},indent=2)+'\n')
            print(f'seed {seed}: {time.time()-t0:.2f}s',flush=True)
        for name,rows in result.items():write_csv(out/(name+'.csv'),rows)
        summaries(result,c,out,args.debug)
        assert len(result['per_seed'])==len(seeds)*12*2*2*5
        assert len(result['oracle_per_seed'])==len(seeds)*12*2*2*2
        assert len(result['ablation_per_seed'])==len(seeds)*12*6
        summary={'status':'passed','mode':'debug' if args.debug else 'final','independent_seeds':len(seeds),
            'main_rows':len(result['per_seed']),'oracle_rows':len(result['oracle_per_seed']),
            'ablation_rows':len(result['ablation_per_seed']),'pilot_query_rows':len(result['pilot_queries']),
            'query_trace_rows':len(result['query_trace']),'all_total_caps_satisfied':True,'late_purchases':0,
            'fixed_query_updater_masks_identical':True,'nominal_train_privacy':v6.train_privacy(c),
            'target_pilot_pipeline_is_dp':False,'primary_families':{k:v['total_tests'] for k,v in c['study']['primary_families'].items()},
            'csv_sha256':{p.name:sha(p) for p in sorted(out.glob('*.csv'))}}
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        (out/'TIMING.json').write_text(json.dumps({'seconds':time.time()-start,'per_seed':timings},indent=2)+'\n')
        print(json.dumps({k:summary[k] for k in ['status','main_rows','oracle_rows','ablation_rows','pilot_query_rows']}),flush=True)
    except Exception:
        (out/'failure.json').write_text(json.dumps({'traceback':traceback.format_exc()},indent=2)+'\n');raise


if __name__=='__main__':main()
