from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import argparse,csv,hashlib,json,platform,time,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from methods import HERE,PROJECT,study_seed,train_privacy


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    files=[HERE/name for name in ['methods.py','run.py','test_methods.py','lock_protocol.py']]
    files += [PROJECT/name for name in ['v5/deviceguard/methods.py','v4/deviceguard/methods.py','v3/deviceguard/methods.py','v2/deviceguard/reference_v1.py']]
    return {str(p.relative_to(PROJECT)):sha(p) for p in sorted(files)}


def write_csv(path,rows):
    if not rows:return
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def aggregate(df,keys,path):
    nums=[x for x in df.select_dtypes(include='number').columns if x not in keys+['seed']]
    out=df.groupby(keys,sort=True)[nums].agg(['mean','std']);out.columns=['_'.join(x) for x in out.columns]
    out.reset_index().to_csv(path,index=False,float_format='%.15g')


def paired(a,b,label,metric):
    x=a.set_index('seed')[metric].sort_index();y=b.set_index('seed')[metric].sort_index()
    assert x.index.equals(y.index) and x.index.is_unique
    mask=x.notna()&y.notna();x,y=x[mask],y[mask];d=(x-y).to_numpy();n=len(d)
    half=float(student_t.ppf(.975,n-1)*d.std(ddof=1)/np.sqrt(n)) if n>1 else float('nan')
    if n<2:p=float('nan')
    elif d.std(ddof=1)==0:p=1. if d.mean()==0 else 0.
    else:p=float(2*student_t.sf(abs(d.mean())/(d.std(ddof=1)/np.sqrt(n)),n-1))
    return {**label,'metric':metric,'n_seeds':n,'candidate_mean':float(x.mean()),'control_mean':float(y.mean()),
            'difference':float(d.mean()) if n else float('nan'),'ci95_low':float(d.mean()-half) if n else float('nan'),
            'ci95_high':float(d.mean()+half) if n else float('nan'),'wins':int(np.sum(d<-1e-12)),
            'ties':int(np.sum(np.abs(d)<=1e-12)),
            'p_two_sided':p,
            'percent_change':float(100*(x.mean()/y.mean()-1)) if n and y.mean()!=0 else float('nan')}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,type=Path);parser.add_argument('--debug',action='store_true')
    args=parser.parse_args();out=args.output.resolve();assert not out.exists(),'Use absent output directory'
    cfg=json.loads((HERE/'protocol.json').read_text());sources=source_hashes();protocol_sha=sha(HERE/'protocol.json')
    if args.debug:lock={'mode':'debug_unlocked','protocol_sha256':protocol_sha,'source_sha256':sources}
    else:
        lock=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())
        assert lock['source_sha256']==sources and lock['protocol_sha256']==protocol_sha,'source/protocol changed after freeze'
    seeds=cfg['debug_seeds'] if args.debug else cfg['final_seeds'];out.mkdir(parents=True);start=time.time()
    (out/'RUN_START.json').write_text(json.dumps({'started_unix':start,'debug':args.debug,'seeds':seeds,
        'source_sha256':sources,'protocol_sha256':protocol_sha,'python':platform.python_version(),
        'numpy':np.__version__,'pandas':pd.__version__,'blas_threads':1},indent=2)+'\n')
    (out/'source_lock.json').write_text(json.dumps(lock,indent=2)+'\n');(out/'protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
    result={k:[] for k in ['per_seed','oracle_per_seed','sentinel_diagnostics','sentinel_queries','cost_ledger','audits','public_calibration']}
    timings=[]
    try:
        for seed in seeds:
            t0=time.time();rows=study_seed(seed,cfg)
            for name,values in rows.items():result[name].extend(values)
            timings.append({'seed':seed,'seconds':time.time()-t0});print(f'seed={seed} completed in {time.time()-t0:.2f}s',flush=True)
        for name,values in result.items():write_csv(out/(name+'.csv'),values)
        main=pd.DataFrame(result['per_seed']);oracle=pd.DataFrame(result['oracle_per_seed'])
        keys=['condition','response_type','sentinel_households','budget_basis','budget_per_case','price']
        aggregate(main,keys+['policy'],out/'aggregate.csv');aggregate(oracle,['condition','response_type','budget_per_case','policy'],out/'oracle_aggregate.csv')
        pairs=[]
        for group,sub in main.groupby(keys,sort=True):
            for cand,ctrl in cfg['study']['primary_contrasts']+cfg['study']['secondary_contrasts']:
                if cand not in set(sub.policy) or ctrl not in set(sub.policy):continue
                for metric in ['mse_mean','total_objective_mse_plus_price','total_actual_cost']:
                    pairs.append(paired(sub[sub.policy==cand],sub[sub.policy==ctrl],
                        {**dict(zip(keys,group)),'contrast':cand+'_minus_'+ctrl,
                         'planned_primary':([cand,ctrl] in cfg['study']['primary_contrasts'])},metric))
        family=cfg['study']['primary_family'];members=[]
        for row in pairs:
            member=row['planned_primary'] and row['metric'] in family['metrics'] and all(row[k]==family[k] for k in ['sentinel_households','budget_basis','budget_per_case','price'])
            row['holm_family_member']=member;row['holm_p']=float('nan');row['holm_reject_005']=None
            if member:members.append(row)
        assert len(members)==family['total_tests']
        valid=[r for r in members if np.isfinite(r['p_two_sided'])]
        adjusted=0.
        for i,row in enumerate(sorted(valid,key=lambda x:x['p_two_sided'])):
            adjusted=max(adjusted,min(1.,(len(valid)-i)*row['p_two_sided']))
            row['holm_p']=adjusted;row['holm_reject_005']=adjusted<=.05
        write_csv(out/'paired.csv',pairs)
        opairs=[];octrl='rank_fitted_response_fitted_channel'
        for group,sub in oracle.groupby(['condition','response_type','budget_per_case'],sort=True):
            for cand in cfg['study']['oracle_policies'][1:]:
                opairs.append(paired(sub[sub.policy==cand],sub[sub.policy==octrl],
                    {**dict(zip(['condition','response_type','budget_per_case'],group)),'contrast':cand+'_minus_'+octrl},'mse_mean'))
        write_csv(out/'oracle_paired.csv',opairs)
        expected_main=len(seeds)*12*2*2*3*(8+6);expected_oracle=len(seeds)*12*2*5
        assert len(main)==expected_main and len(oracle)==expected_oracle
        assert main[main.feasible].late_purchases.max()==0 and oracle.late_purchases.max()==0
        cap=main[(main.budget_basis=='total_cap')&main.feasible]
        assert np.all(cap.total_actual_cost<=cap.common_cap+1e-9)
        assert main[main.policy=='none'].actual_deployment_cost.max()==0
        assert all(x['split_ids_disjoint'] and x['test_generated_after_policy_freeze'] for x in result['audits'])
        summary={'status':'passed','mode':'debug' if args.debug else 'final','independent_seeds':len(seeds),
          'main_rows':len(main),'oracle_rows':len(oracle),'sentinel_query_rows':len(result['sentinel_queries']),
          'infeasible_policy_rows':int((~main.feasible).sum()),'late_purchases':0,'total_budget_caps_satisfied':True,
          'training_privacy':train_privacy(cfg),'target_sentinel_pipeline_is_dp':False,
          'csv_sha256':{p.name:sha(p) for p in sorted(out.glob('*.csv'))}}
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        (out/'TIMING.json').write_text(json.dumps({'seconds':time.time()-start,'per_seed':timings},indent=2)+'\n')
        print(json.dumps({k:summary[k] for k in ['status','mode','main_rows','oracle_rows','infeasible_policy_rows']}),flush=True)
    except Exception:
        (out/'failure.json').write_text(json.dumps({'traceback':traceback.format_exc()},indent=2)+'\n');raise


if __name__=='__main__':main()
