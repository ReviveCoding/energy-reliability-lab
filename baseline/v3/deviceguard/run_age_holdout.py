from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
import pandas as pd
from run import write_csv,paired
import methods as m

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    out=Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use fresh empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    config=json.loads((HERE/'protocol.json').read_text());cfg=json.loads((HERE/'age_holdout_protocol.json').read_text())
    lock=json.loads((HERE/'AGE_HOLDOUT_LOCK.json').read_text())
    assert hashlib.sha256((HERE/'age_holdout_protocol.json').read_bytes()).hexdigest()==lock['sha256']
    assert hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest()==cfg['base_protocol_sha256']
    t0=time.time();rows=[];audits=[];hhrows=[]
    weights=np.asarray(config['train_state_weights']);sizes=config['households_per_family']
    (out/'RUN_START.json').write_text(json.dumps({'protocol_sha256':lock['sha256'],'time_unix':t0,
       'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}},indent=2))
    for seed in cfg['seeds']:
        pub={k:m.generate(seed,120+i,sizes[k],'lag','public',False,config) for i,k in enumerate(('public_fit','public_channel'))}
        train=m.generate(seed,600,sizes['private_train'],'lag',cfg['training_condition'],True,config)
        test=m.generate(seed,601,sizes['private_test'],'lag',cfg['test_condition'],True,config)
        channel=m.fit_channel(pub['public_channel'],config);truth=m.oracle_channel('lag','lag_unseen_age',config)
        masks,noise=m.dp_draws(seed,0,len(train.ids),config)
        allids=[x for d in pub.values() for x in d.ids]+train.ids+test.ids
        assert len(allids)==len(set(allids))
        assert set(train.age[1].ravel())=={1,2,3};assert set(test.age[1].ravel())=={6,9,12}
        for rep in config['representations']:
            ch=truth if rep=='oracle_posterior' else channel
            xx=np.concatenate([m.features(d,rep,ch) for d in pub.values()],axis=1)
            yy=np.concatenate([d.y for d in pub.values()],axis=0)
            tr=m.standardize(xx,yy);xx,yy=m.transform(xx,yy,tr)
            H,b=m.statistics(xx,yy,weights);start=m.fit_ridge(H,b,config['public_ridge_penalty'])
            tx,ty=m.transform(m.features(train,rep,ch),train.y,tr);ex,ey=m.transform(m.features(test,rep,ch),test.y,tr)
            H,b=m.statistics(tx,ty,weights)
            for method in config['adaptation'][rep]:
                if method=='frozen':fit=start.copy();diag={'adapted_parameters':0,'clipping_rate':0.,'frozen_complement_max':0.}
                else:fit,diag=m.adapt(H,b,start,m.basis(len(start),method,seed,config),masks,noise,config,method=='nonprivate_full')
                metrics,hh,_=m.losses(fit,ex,ey)
                key={'seed':seed,'condition':'strict_training_age_holdout','representation':rep,'method':method}
                rows.append({**key,**metrics,**diag})
                for hi,hid in enumerate(test.ids):hhrows.append({**key,'household_id':hid,**{f'mse_{s}':float(hh[si,hi]) for si,s in enumerate(m.STATES)}})
        audits.append({'seed':seed,'train_ages':[1,2,3],'test_ages':[6,9,12],'all_split_ids_disjoint':True})
        print(f'seed={seed} strict age holdout complete',flush=True)
    write_csv(out/'per_seed.csv',rows);write_csv(out/'household_metrics.csv',hhrows)
    df=pd.DataFrame(rows);num=[c for c in df.select_dtypes('number') if c!='seed']
    ag=df.groupby(['condition','representation','method'])[num].agg(['mean','std']);ag.columns=['_'.join(c) for c in ag.columns]
    ag.reset_index().to_csv(out/'aggregate.csv',index=False)
    pairs=[]
    for name,a,b in [('channel_full',('posterior','dp_full'),('binary','dp_full')),
                     ('channel_restricted',('posterior','dp_residual2'),('binary','dp_residual2')),
                     ('restriction',('posterior','dp_residual2'),('posterior','dp_full')),
                     ('continuous_raw_control',('posterior','dp_full'),('raw_age','dp_full'))]:
        for metric in ['mse_mean','mse_stale','mse_missing','mse_worst']:
            pairs.append(paired(df,dict(zip(('representation','method'),a)),dict(zip(('representation','method'),b)),name,'strict_training_age_holdout',metric))
    write_csv(out/'paired.csv',pairs)
    summary={'status':'passed','rows':len(rows),'household_rows':len(hhrows),'runtime_seconds':time.time()-t0,
         'protocol_sha256':lock['sha256'],'audits':audits,'files_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')}}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ('status','rows','runtime_seconds')}))


if __name__=='__main__':main()
