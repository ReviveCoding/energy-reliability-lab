from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
import sys
sys.dont_write_bytecode=True
import argparse,csv,hashlib,json,platform,time,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from methods import run_seed,privacy
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]

def hash_file(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def source_hashes():
    paths=list(HERE.glob('*.py'))+[PROJECT/'v3/deviceguard/methods.py',PROJECT/'v2/deviceguard/reference_v1.py']
    return {str(p.relative_to(PROJECT)):hash_file(p) for p in sorted(paths)}

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def paired(a,b,labels,metric='mse_mean'):
    aa=a.set_index('seed')[metric].sort_index();bb=b.set_index('seed')[metric].sort_index()
    assert aa.index.equals(bb.index) and aa.index.is_unique
    d=(aa-bb).to_numpy();n=len(d);half=float(student_t.ppf(.975,n-1)*np.std(d,ddof=1)/np.sqrt(n)) if n>1 else None
    return {**labels,'metric':metric,'n_seeds':n,'candidate_mean':float(aa.mean()),'control_mean':float(bb.mean()),
       'difference':float(d.mean()),'ci95_low':float(d.mean()-half) if half is not None else None,
       'ci95_high':float(d.mean()+half) if half is not None else None,'wins':int(np.sum(d<-1e-12)),
       'ties':int(np.sum(np.abs(d)<=1e-12)),'percent_change':float(100*(aa.mean()/bb.mean()-1))}

def aggregate(df,keys,path):
    nums=[x for x in df.select_dtypes('number').columns if x not in keys and x!='seed']
    out=df.groupby(keys,sort=True)[nums].agg(['mean','std']);out.columns=['_'.join(x) for x in out.columns]
    out.reset_index().to_csv(path,index=False,float_format='%.15g')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--debug',action='store_true');args=parser.parse_args()
    out=Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a fresh empty output directory')
    c=json.loads((HERE/'protocol.json').read_text());sources=source_hashes();digest=hash_file(HERE/'protocol.json')
    if not args.debug:
        lock=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())
        assert lock['protocol_sha256']==digest and lock['source_sha256']==sources,'Protocol/source differs from frozen version'
    else:lock={'mode':'debug_unlocked','protocol_sha256':digest,'source_sha256':sources}
    seeds=c['debug_seeds'] if args.debug else c['final_seeds'];out.mkdir(parents=True,exist_ok=True)
    (out/'protocol.json').write_text(json.dumps(c,indent=2)+'\n');(out/'source_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    start=time.time();timings=[];pbudget=privacy(c)
    (out/'RUN_START.json').write_text(json.dumps({'mode':'debug' if args.debug else 'final','started_unix':start,
      'protocol_sha256':digest,'source_sha256':sources,'command':sys.argv,'python':platform.python_version(),
      'numpy':np.__version__,'pandas':pd.__version__,'seeds':seeds,'blas_threads':1},indent=2)+'\n')
    keys=('rows','households','channel_diagnostics','fitted_channels','public_audit','acquisition','query_examples','selection','probe')
    allrows={k:[] for k in keys};audits=[]
    try:
        for seed in seeds:
            before=time.time();r=run_seed(seed,c,pbudget)
            for k in keys:allrows[k].extend(r[k])
            audits.append(r['audit']);timings.append({'seed':seed,'seconds':time.time()-before})
            print(f'seed={seed} main_rows={len(r["rows"])} probe_rows={len(r["probe"])} query_rows={len(r["acquisition"])} complete',flush=True)
        names={'rows':'per_seed.csv','households':'household_metrics.csv','channel_diagnostics':'channel_diagnostics.csv',
          'fitted_channels':'fitted_channels.csv','public_audit':'public_audit.csv','acquisition':'acquisition_per_seed.csv',
          'query_examples':'query_event_examples.csv','selection':'shrink_selection.csv','probe':'probe_per_seed.csv'}
        for k,name in names.items():write_csv(out/name,allrows[k])
        df=pd.DataFrame(allrows['rows']);acq=pd.DataFrame(allrows['acquisition']);probes=pd.DataFrame(allrows['probe'])
        aggregate(df,['condition','predictor','method'],out/'aggregate.csv')
        aggregate(pd.DataFrame(allrows['channel_diagnostics']),['condition','predictor','split','state'],out/'channel_aggregate.csv')
        aggregate(acq,['condition','budget_per_case','policy'],out/'acquisition_aggregate.csv')
        aggregate(probes,['condition','predictor','method'],out/'probe_aggregate.csv')
        contrasts=[]
        for condition in c['conditions']:
            sub=df[df.condition==condition]
            for pred in c['predictors'][1:]:
                for metric in ('mse_mean','mse_stale','mse_worst'):
                    contrasts.append(paired(sub[(sub.predictor==pred)&(sub.method=='dp_full')],sub[(sub.predictor=='ar1')&(sub.method=='dp_full')],
                       {'condition':condition,'predictor':pred,'contrast':'channel_vs_ar1_full','primary':metric=='mse_mean'},metric))
            for pred in c['predictors']:
                s=sub[sub.predictor==pred]
                for candidate,control,primary in [('dp_residual2','dp_full',True),('dp_residual2','dp_intercept_random1',True),
                   ('shrink_public_selected','dp_full',True),('shrink_test_oracle','shrink_public_selected',False),
                   ('dp_full','frozen',False),('nonprivate_residual2','nonprivate_full',False)]:
                    for metric in ('mse_mean','mse_stale','mse_worst'):
                        contrasts.append(paired(s[s.method==candidate],s[s.method==control],{'condition':condition,'predictor':pred,
                           'contrast':candidate+'_minus_'+control,'primary':primary and metric=='mse_mean'},metric))
        write_csv(out/'paired.csv',contrasts)
        acpairs=[]
        for condition in c['acquisition']['conditions']:
            for budget in c['acquisition']['budget_units_per_case']:
                s=acq[(acq.condition==condition)&(acq.budget_per_case==budget)]
                for cand,ctrl in [('periodic','none'),('age','none'),('variance','none'),('expected_gain','none'),('expected_gain','variance'),
                    ('expected_gain','age'),('expected_gain','periodic'),('oracle_covariance_greedy','expected_gain'),('placebo','none')]:
                    acpairs.append(paired(s[s.policy==cand],s[s.policy==ctrl],{'condition':condition,'budget_per_case':budget,'contrast':cand+'_minus_'+ctrl}))
        write_csv(out/'acquisition_paired.csv',acpairs)
        pp=[]
        for condition in c['probe']['conditions']:
            s=probes[probes.condition==condition]
            for ctrl in ('dp_full','dp_residual2'):
                b=df[(df.condition==condition)&(df.predictor==c['probe']['predictor'])&(df.method==ctrl)]
                pp.append(paired(s,b,{'condition':condition,'contrast':'probe_minus_'+ctrl}))
        write_csv(out/'probe_paired.csv',pp)
        sample_costs=[];wh=c['windows_per_household']*c['cases_per_window'];hist=c['windows_per_household']*(c['cases_per_window']+c['maximum_covariance_lag'])
        for cohort in ('public_fit','public_channel','public_calibration','public_selection','public_audit','private_train','private_test'):
            n=c['households'][cohort];copies=3 if cohort.startswith('public') else len(c['conditions'])
            sample_costs.append({'cohort':cohort,'households_per_family_or_condition':n,'families_or_conditions_per_seed':copies,
              'unique_households_all_seeds':n*copies*len(seeds),
              'outcome_values_used_for_model_fit_or_selection_per_copy':n*wh if cohort in ('public_fit','public_channel','public_selection','private_train') else 0,
              'outcome_values_used_for_assessment_per_copy':n*wh if cohort in ('public_audit','private_test') else 0,
              'latent_weather_values_used_for_channel_per_copy':n*hist if cohort=='public_channel' else 0,
              'latent_weather_values_used_for_calibration_per_copy':n*wh if cohort=='public_calibration' else 0,
              'latent_weather_values_used_for_assessment_per_copy':n*wh if cohort in ('public_audit','private_test') else 0,
              'sensitive_training_households_per_copy':n if cohort=='private_train' else 0})
        write_csv(out/'sample_costs.csv',sample_costs)
        expected=len(seeds)*len(c['conditions'])*len(c['predictors'])*len(c['methods']);assert len(df)==expected
        assert all(a['all_split_ids_disjoint'] for a in audits)
        assert np.all(np.isfinite(df[['mse_mean','mse_normal','mse_stale','mse_missing','mse_worst']]))
        assert acq.late_purchases.max()==0 and acq.duplicate_case_purchases.max()==0
        assert (acq[acq.policy!='none'].actual_cost==acq[acq.policy!='none'].budget).all()
        assert acq[acq.policy=='placebo'].mse_change_from_none.abs().max()==0
        sub=df[df.method.isin(['dp_residual2','dp_intercept_random1'])];assert sub.frozen_complement_max.max()<1e-12
        summary={'status':'passed','mode':'debug' if args.debug else 'final','protocol_sha256':digest,'source_sha256':sources,
          'main_rows':len(df),'household_rows':len(allrows['households']),'probe_rows':len(probes),'acquisition_rows':len(acq),
          'independent_seeds':len(seeds),'split_audits':audits,'privacy':pbudget,
          'late_purchases':int(acq.late_purchases.sum()),'duplicate_purchases':int(acq.duplicate_case_purchases.sum()),
          'placebo_max_absolute_change':float(acq[acq.policy=='placebo'].mse_change_from_none.abs().max()),
          'restricted_complement_error_max':float(sub.frozen_complement_max.max()),
          'files_sha256':{p.name:hash_file(p) for p in sorted(out.glob('*.csv'))}}
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        (out/'TIMING.json').write_text(json.dumps({'total_seconds':time.time()-start,'per_seed':timings},indent=2)+'\n')
        print(json.dumps({k:summary[k] for k in ('status','mode','main_rows','probe_rows','acquisition_rows')}),flush=True)
    except Exception:
        (out/'failure.json').write_text(json.dumps({'traceback':traceback.format_exc(),'protocol_sha256':digest},indent=2)+'\n');raise

if __name__=='__main__':main()
