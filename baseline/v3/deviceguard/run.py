from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import traceback
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from methods import run_seed, ref

HERE=Path(__file__).resolve().parent


def write_csv(path,rows):
    if not rows:
        return
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def paired(df,candidate,control,kind,condition,metric):
    a=df
    for k,v in candidate.items():a=a[a[k]==v]
    b=df
    for k,v in control.items():b=b[b[k]==v]
    aa=a.set_index('seed')[metric].sort_index();bb=b.set_index('seed')[metric].sort_index()
    assert list(aa.index)==list(bb.index)
    d=(aa-bb).to_numpy();n=len(d);half=float(student_t.ppf(.975,n-1)*np.std(d,ddof=1)/np.sqrt(n))
    return {'condition':condition,'contrast':kind,'metric':metric,'n_seeds':n,
            'mean_difference':float(d.mean()),'ci95_low':float(d.mean()-half),'ci95_high':float(d.mean()+half),
            'wins':int(np.sum(d < -1e-12)),'ties':int(np.sum(np.abs(d)<=1e-12)),
            'candidate_mean':float(aa.mean()),'control_mean':float(bb.mean()),
            'ratio_of_means_percent_change':float(100*(aa.mean()/bb.mean()-1))}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    args=parser.parse_args();out=Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a fresh empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    config=json.loads((HERE/'protocol.json').read_text());lock=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())
    digest=hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest();assert digest==lock['sha256']
    start=time.time()
    (out/'RUN_START.json').write_text(json.dumps({'protocol_sha256':digest,'time_unix':start,
        'command':sys.argv,'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}},indent=2))
    all_results={k:[] for k in ('rows','households','channels','channel_diagnostics','public_audit','acquisition','audits')}
    try:
        for seed in config['seeds']:
            r=run_seed(seed,config)
            for k in all_results:
                if k=='audits':all_results[k].append(r['audit'])
                else:all_results[k].extend(r[k])
            print(f'seed={seed} model_rows={len(r["rows"])} completed',flush=True)
        names={'rows':'per_seed.csv','households':'household_metrics.csv','channels':'fitted_channels.csv',
               'channel_diagnostics':'channel_diagnostics.csv','public_audit':'public_audit.csv','acquisition':'acquisition_per_seed.csv'}
        for k,name in names.items():write_csv(out/name,all_results[k])
        df=pd.DataFrame(all_results['rows']);numeric=[c for c in df.select_dtypes('number') if c!='seed']
        agg=df.groupby(['condition','representation','method'])[numeric].agg(['mean','std'])
        agg.columns=['_'.join(c) for c in agg.columns];agg.reset_index().to_csv(out/'aggregate.csv',index=False)
        contrasts=[]
        arm_pairs=[('channel_full',('posterior','dp_full'),('binary','dp_full')),
                   ('restriction',('posterior','dp_residual2'),('posterior','dp_full')),
                   ('meaningful_vs_random_span',('posterior','dp_residual2'),('posterior','dp_random2')),
                   ('channel_restricted',('posterior','dp_residual2'),('binary','dp_residual2')),
                   ('continuous_raw_control',('posterior','dp_full'),('raw_age','dp_full')),
                   ('oracle_gap',('posterior','dp_full'),('oracle_posterior','dp_full')),
                   ('private_adaptation',('posterior','dp_full'),('posterior','frozen'))]
        metrics=['mse_mean','mse_worst','mse_normal','mse_stale','mse_missing','household_p95_worst']
        for condition in config['conditions']:
            sub=df[df.condition==condition]
            for name,a,b in arm_pairs:
                for metric in metrics:
                    contrasts.append(paired(sub,dict(zip(('representation','method'),a)),
                         dict(zip(('representation','method'),b)),name,condition,metric))
        write_csv(out/'paired.csv',contrasts)
        acq=pd.DataFrame(all_results['acquisition']);aqnumeric=[c for c in acq.select_dtypes('number') if c!='seed']
        ag=acq.groupby('policy')[aqnumeric].agg(['mean','std']);ag.columns=['_'.join(c) for c in ag.columns]
        ag.reset_index().to_csv(out/'acquisition_aggregate.csv',index=False)
        ac_pairs=[]
        for policy in config['acquisition']['policies']:
            if policy!='none':
                ac_pairs.append(paired(acq,{'policy':policy},{'policy':'none'},policy+'_minus_none','lag_unseen_age','mse_mean'))
        write_csv(out/'acquisition_paired.csv',ac_pairs)
        pc=config['private_mechanism']
        privacy=ref.privacy_bound(pc['poisson_probability'],pc['noise_multiplier'],pc['steps'],pc['delta'])
        expected=len(config['seeds'])*len(config['conditions'])*sum(map(len,config['adaptation'].values()))
        assert len(df)==expected
        assert all(a['all_split_ids_disjoint'] for a in all_results['audits'])
        assert np.all(np.isfinite(df.select_dtypes('number')))
        assert float(df[df.method.isin(['dp_residual2','dp_random2'])].frozen_complement_max.max())<1e-12
        digest_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')}
        result={'status':'passed','protocol_sha256':digest,'runtime_seconds':time.time()-start,'model_rows':len(df),
             'household_metric_rows':len(all_results['households']),'acquisition_rows':len(acq),
             'independent_seeds':len(config['seeds']),'privacy_per_randomized_recipe':privacy,
             'split_audits':all_results['audits'],'max_frozen_complement_error':float(df.frozen_complement_max.max()),
             'acquisition_variance_equals_voi':bool(acq[acq.policy=='voi'].same_selection_as_variance.all()),
             'acquisition_placebo_change_max':float(acq[acq.policy=='placebo'].mse_change_from_none.abs().max()),
             'files_sha256':digest_files,
             'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}}
        (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:result[k] for k in ('status','runtime_seconds','model_rows','household_metric_rows','independent_seeds')}),flush=True)
    except Exception:
        (out/'failure.json').write_text(json.dumps({'traceback':traceback.format_exc(),'protocol_sha256':digest},indent=2))
        raise


if __name__=='__main__':main()
