from __future__ import annotations
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_k]='1'
import sys
sys.dont_write_bytecode=True
import argparse,csv,hashlib,json,platform,time,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from methods import selection_seed,acquisition_seed,privacy,PROJECT
HERE=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    sources=list(HERE.glob('*.py'))+[PROJECT/'v4/deviceguard/methods.py',PROJECT/'v3/deviceguard/methods.py',PROJECT/'v2/deviceguard/reference_v1.py']
    return {str(p.relative_to(PROJECT)):sha(p) for p in sorted(sources)}


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def aggregate(df,keys,path):
    values=[x for x in df.select_dtypes('number').columns if x not in keys and x!='seed']
    out=df.groupby(keys,sort=True)[values].agg(['mean','std']);out.columns=['_'.join(x) for x in out.columns]
    out.reset_index().to_csv(path,index=False,float_format='%.15g')


def paired(a,b,label,metric):
    aa=a.set_index('seed')[metric].sort_index();bb=b.set_index('seed')[metric].sort_index()
    assert aa.index.equals(bb.index) and aa.index.is_unique
    d=(aa-bb).to_numpy();n=len(d);half=float(student_t.ppf(.975,n-1)*d.std(ddof=1)/np.sqrt(n)) if n>1 else float('nan')
    return {**label,'metric':metric,'n_seeds':n,'candidate_mean':float(aa.mean()),'control_mean':float(bb.mean()),
            'difference':float(d.mean()),'ci95_low':float(d.mean()-half),'ci95_high':float(d.mean()+half),
            'wins':int(np.sum(d<-1e-12)),'ties':int(np.sum(abs(d)<=1e-12)),
            'percent_change':float(100*(aa.mean()/bb.mean()-1)) if bb.mean()!=0 else float('nan')}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--debug',action='store_true')
    args=ap.parse_args();out=args.output.resolve();assert not out.exists(),'Use an absent output directory'
    cfg=json.loads((HERE/'protocol.json').read_text());sources=source_hashes();digest=sha(HERE/'protocol.json')
    if args.debug:lock={'mode':'debug_unlocked','protocol_sha256':digest,'source_sha256':sources}
    else:
        lock=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())
        assert lock['protocol_sha256']==digest and lock['source_sha256']==sources,'Protocol/source lock mismatch'
    seeds=cfg['debug_seeds'] if args.debug else cfg['final_seeds'];out.mkdir(parents=True)
    start=time.time();budget=privacy(cfg)
    (out/'protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
    (out/'source_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    (out/'RUN_START.json').write_text(json.dumps({'started_unix':start,'seeds':seeds,'debug':args.debug,'source_sha256':sources,
        'protocol_sha256':digest,'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'blas_threads':1},indent=2)+'\n')
    allrows={k:[] for k in ['selection','selection_diagnostics','households','audits','acquisition','utility_calibration','query_examples','acquisition_audits']};timings=[]
    try:
        for seed in seeds:
            now=time.time()
            for result in [selection_seed(seed,cfg,budget),acquisition_seed(seed,cfg,budget)]:
                for k,v in result.items():allrows[k].extend(v)
            timings.append({'seed':seed,'seconds':time.time()-now})
            print(f'seed={seed} completed in {time.time()-now:.2f}s',flush=True)
        names={'selection':'selection_per_seed.csv','selection_diagnostics':'selection_diagnostics.csv','households':'household_metrics.csv',
               'audits':'split_audits.csv','acquisition':'acquisition_per_seed.csv','utility_calibration':'utility_calibration.csv',
               'query_examples':'query_event_examples.csv','acquisition_audits':'acquisition_audits.csv'}
        for key,name in names.items():write_csv(out/name,allrows[key])
        df=pd.DataFrame(allrows['selection']);acq=pd.DataFrame(allrows['acquisition'])
        aggregate(df,['condition','state_weights','method'],out/'selection_aggregate.csv')
        aggregate(acq,['condition','response_type','budget_per_case','price','policy'],out/'acquisition_aggregate.csv')
        pairs=[]
        contrasts=[('residual_total_384','full_total_384'),('full_split_256','full_total_384'),
                   ('private_exponential','full_split_256'),('private_exponential','full_total_384'),
                   ('private_exponential','public_selected'),('private_gaussian_argmin','private_exponential'),
                   ('private_gaussian_certified','full_split_256'),('private_gaussian_certified','full_total_384'),
                   ('validation_nonprivate','private_exponential'),('public_selected','full_split_256')]
        for (condition,weights),sub in df.groupby(['condition','state_weights']):
            for cand,ctrl in contrasts:
                for metric in ['mse_mean','bounded_mse_mean']:
                    pairs.append(paired(sub[sub.method==cand],sub[sub.method==ctrl],
                         {'condition':condition,'state_weights':weights,'contrast':cand+'_minus_'+ctrl},metric))
        write_csv(out/'selection_paired.csv',pairs)
        wp=[]
        for (condition,method),sub in df.groupby(['condition','method']):
            for metric in ['mse_mean','deployment_weighted_mse','bounded_mse_mean']:
                wp.append(paired(sub[sub.state_weights=='aligned_equal'],sub[sub.state_weights=='original_60_20_20'],
                     {'condition':condition,'method':method,'contrast':'aligned_minus_original'},metric))
        write_csv(out/'weight_paired.csv',wp)
        apairs=[]
        keys=['condition','response_type','budget_per_case','price']
        for group,sub in acq.groupby(keys):
            for cand,ctrl in [('sensitivity_forced','variance_forced'),('signed_forced','sensitivity_forced'),
                              ('sensitivity_optional','none'),('signed_optional','none'),('lcb_optional','none'),
                              ('signed_optional','sensitivity_optional'),('lcb_optional','signed_optional'),
                              ('lcb_optional','sensitivity_forced'),('placebo','none')]:
                for metric in ['mse_mean','objective_mse_plus_price','actual_cost']:
                    apairs.append(paired(sub[sub.policy==cand],sub[sub.policy==ctrl],
                        {**dict(zip(keys,group)),'contrast':cand+'_minus_'+ctrl},metric))
        write_csv(out/'acquisition_paired.csv',apairs)
        assert len(df)==len(seeds)*4*2*10 and len(acq)==len(seeds)*3*2*2*4*8
        assert acq.late_purchases.max()==0
        assert np.all(acq.actual_cost<=acq.budget)
        assert np.all(acq[acq.policy.str.endswith('_forced')].actual_cost==acq[acq.policy.str.endswith('_forced')].budget)
        assert acq[acq.policy=='placebo'].mse_change_from_none.abs().max()==0
        assert all(x['split_ids_disjoint'] for x in allrows['audits']+allrows['acquisition_audits'])
        summary={'status':'passed','mode':'debug' if args.debug else 'final','independent_seeds':len(seeds),
                 'selection_rows':len(df),'acquisition_rows':len(acq),'household_rows':len(allrows['households']),
                 'private_certificate_adoptions':int(df.certified_adoption.sum()),'privacy':budget,
                 'late_purchases':0,'all_budget_caps_satisfied':True,'placebo_max_abs_change':0.,
                 'csv_sha256':{p.name:sha(p) for p in sorted(out.glob('*.csv'))}}
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        (out/'TIMING.json').write_text(json.dumps({'total_seconds':time.time()-start,'per_seed':timings},indent=2)+'\n')
        print(json.dumps({k:summary[k] for k in ['status','mode','selection_rows','acquisition_rows','private_certificate_adoptions']}),flush=True)
    except Exception:
        (out/'failure.json').write_text(json.dumps({'traceback':traceback.format_exc(),'protocol_sha256':digest},indent=2)+'\n');raise


if __name__=='__main__':main()
