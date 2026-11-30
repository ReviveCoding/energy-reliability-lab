from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
import sys
sys.dont_write_bytecode=True
import hashlib, importlib.util, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT=Path(__file__).resolve().parent
LAB=ROOT.parents[1]

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

old=load_module('market_signal_v1_readonly_v5',LAB/'market_signal/run.py')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check_lock():
    expected=json.loads((ROOT/'protocol_lock.json').read_text())['sha256']
    actual={name:digest(LAB/name) for name in expected}
    if expected!=actual:
        raise ValueError('Frozen protocol/config changed')
    return actual

def json_default(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,Path): return str(x)
    raise TypeError(type(x).__name__)

def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=json_default,allow_nan=False)+'\n')

def aggregates(rows,groups,metrics):
    out=[]
    for key,frame in pd.DataFrame(rows).groupby(groups,sort=True):
        key=key if isinstance(key,tuple) else (key,)
        row=dict(zip(groups,key)); row['n_seeds']=len(frame)
        for metric in metrics:
            vals=frame[metric].dropna().to_numpy(float) if metric in frame else np.array([])
            if len(vals):
                row[metric+'_mean']=float(vals.mean())
                row[metric+'_sd']=float(vals.std(ddof=1)) if len(vals)>1 else 0.
        out.append(row)
    return out

def paired(rows,groups,references,metrics):
    out=[]
    for key,frame in pd.DataFrame(rows).groupby(groups,sort=True):
        key=key if isinstance(key,tuple) else (key,)
        for reference in references:
            base=frame[frame.method==reference].set_index('seed')
            if not len(base): continue
            for method,part in frame.groupby('method'):
                if method==reference: continue
                part=part.set_index('seed'); ids=part.index.intersection(base.index)
                row=dict(zip(groups,key)); row.update(method=method,reference=reference,n_pairs=len(ids))
                for metric in metrics:
                    if metric not in frame: continue
                    a=part.loc[ids,metric].to_numpy(float); b=base.loc[ids,metric].to_numpy(float)
                    good=np.isfinite(a)&np.isfinite(b); a,b=a[good],b[good]; d=a-b
                    if not len(d): continue
                    half=float(student_t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))) if len(d)>1 else 0.
                    row.update({metric+'_difference':float(d.mean()),metric+'_relative_percent':float(100*d.mean()/b.mean()) if b.mean()!=0 else None,
                        metric+'_descriptive_low':float(d.mean()-half),metric+'_descriptive_high':float(d.mean()+half),
                        metric+'_wins':int((d < -1e-12).sum()),metric+'_ties':int((np.abs(d)<=1e-12).sum())})
                out.append(row)
    return out

def write_tables(directory,prefix,result):
    directory=Path(directory)
    for key in ('rows','aggregate','paired'):
        pd.DataFrame(result[key]).to_csv(directory/f'{prefix}_{key}.csv',index=False,float_format='%.17g')

def normalize(x):
    x=np.asarray(x,float)
    return x/x.sum(axis=-1,keepdims=True)

def packaged(rows,groups,references,metrics,**extra):
    return dict(rows=rows,aggregate=aggregates(rows,groups+['method'],metrics),
                paired=paired(rows,groups,references,metrics),**extra)

def simplex(v):
    v=np.asarray(v,float);u=np.sort(v)[::-1];cs=np.cumsum(u)-1
    k=np.flatnonzero(u-cs/(np.arange(len(v))+1)>0)[-1]
    return np.maximum(v-cs[k]/(k+1),0.)

def linear_fit(X,y,penalty=1.):
    X=np.column_stack((X,np.ones(len(X))))
    return np.linalg.solve(X.T@X+penalty*np.eye(X.shape[1]),X.T@y)

def linear_predict(X,beta):
    return np.column_stack((X,np.ones(len(X))))@beta

market3=load_module('market_v3_readonly_v5',LAB/'v3/market_signal/market.py')
offline3=load_module('offline_v3_readonly_v5',LAB/'v3/market_signal/signal_offline.py')
