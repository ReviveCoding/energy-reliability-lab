#!/usr/bin/env python3
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,json,time,traceback
from pathlib import Path
import numpy as np
from common import ROOT,old,digest,dump,aggregates,paired,write_tables

def check_addendum():
    expected=json.loads((ROOT/'addendum_lock.json').read_text())
    if expected!={k:digest(ROOT/k) for k in expected}:raise ValueError('Addendum protocol changed')
    return expected

def linear_fit(X,y,penalty):
    design=np.column_stack((X,np.ones(len(X))))
    return np.linalg.solve(design.T@design+penalty*np.eye(design.shape[1]),design.T@y)

def linear_predict(X,beta):
    return np.column_stack((X,np.ones(len(X))))@beta

def problem(cfg,seed,condition):
    n=sum(cfg[k] for k in ('base_fit','recalibration_fit','residual_fit','gamma_calibration','test_observations'))
    rng=np.random.default_rng(cfg['fresh_seed_base']+seed)
    X=rng.normal(size=(n,6));G=X[:,:2];U=X[:,2:4];V=X[:,4:6]
    y=G@np.array([2.,-1.])+U@np.array([1.2,-.9])+rng.normal(scale=cfg['primary_noise_sd'],size=n)
    Z=G@np.array([[3.,-1.],[0.,3.]])+rng.normal(scale=cfg['auxiliary_noise_sd'],size=(n,2))
    if condition=='additional':Z+=U@np.array([[1.,-.5],[.5,1.]])
    elif condition=='unrelated':Z+=V@np.array([[1.,-.5],[.5,1.]])
    elif condition!='redundant':raise ValueError(condition)
    a=cfg['base_fit'];b=a+cfg['recalibration_fit'];c=b+cfg['residual_fit'];d=c+cfg['gamma_calibration']
    ix=dict(base=np.arange(a),recal=np.arange(a,b),nuisance=np.arange(b),fit=np.arange(b,c),gamma=np.arange(c,d),test=np.arange(d,n))
    beta=linear_fit(G[ix['base']],y[ix['base']],cfg['ridge_penalty']);base=linear_predict(G,beta)
    recal=linear_fit(G[ix['recal']],y[ix['recal']]-base[ix['recal']],cfg['ridge_penalty'])
    anchor=base+linear_predict(G,recal)
    mG=linear_fit(G[ix['nuisance']],Z[ix['nuisance']],cfg['ridge_penalty']);muG=linear_predict(G,mG)
    mX=linear_fit(X[ix['nuisance']],Z[ix['nuisance']],cfg['ridge_penalty']);muX=linear_predict(X,mX)
    features=(X-X[ix['base']].mean(0))/X[ix['base']].std(0)
    return features,y,Z,anchor,muG,muX,ix

def residual_targets(Z,mu,fit):
    target=Z-mu
    scale=np.maximum(target[fit].std(0),1e-6)
    return target/scale,scale

def execute(cfg,seeds):
    rows=[];checks=[]
    for condition in ('additional','redundant','unrelated'):
        for seed in seeds:
            X,y,Z,anchor,muG,muX,ix=problem(cfg,seed,condition)
            residual=y-anchor;yscale=max(residual[ix['fit']].std(),1e-6)
            resG,scaleG=residual_targets(Z,muG,ix['fit'])
            resX,scaleX=residual_targets(Z,muX,ix['fit'])
            raw,scaleRaw=residual_targets(Z,np.zeros_like(Z),ix['fit'])
            shuffled=resG.copy();perm=np.random.default_rng(cfg['fresh_seed_base']+2000+seed).permutation(ix['fit'])
            shuffled[ix['fit']]=resG[perm]
            # Explicit frozen skip uses the algebraically equivalent target (Z-muG)/scaleG.
            skip=(Z-muG)/scaleG
            targetmap=dict(no_aux=raw,raw_aux=raw,residual_aux=resG,shuffled_residual_aux=shuffled,
                           raw_aux_with_frozen_skip=skip,full_X_residual_aux=resX)
            predictions={}
            for method,aux in targetmap.items():
                Y=np.column_stack((residual/yscale,aux))
                model=old.TinySharedNetwork(X.shape[1],cfg['hidden_units'],cfg['fresh_seed_base']+1000+seed)
                rng=np.random.default_rng(cfg['fresh_seed_base']+3000+seed)
                weights=np.array([1.,0.,0.]) if method=='no_aux' else np.array([1.,cfg['auxiliary_loss_weight'],cfg['auxiliary_loss_weight']])
                for _ in range(cfg['updates']):
                    sample=rng.choice(ix['fit'],cfg['batch_size'],replace=True)
                    model.step(X[sample],Y[sample],weights,cfg['learning_rate'],cfg['weight_decay'])
                correction=model.predict(X)[:,0]*yscale
                a=np.mean(residual[ix['gamma']]*correction[ix['gamma']]);b=np.mean(correction[ix['gamma']]**2)
                gamma=float(np.clip(a/max(b,1e-15),0,1))
                pred=anchor+gamma*correction;predictions[method]=pred
                test=ix['test']; mse=float(np.mean((pred[test]-y[test])**2));base=float(np.mean((anchor[test]-y[test])**2))
                rows.append(dict(condition=condition,seed=seed,method=method,mse=mse,
                    unshrunk_mse=float(np.mean((anchor[test]+correction[test]-y[test])**2)),anchor_mse=base,
                    relative_to_anchor_percent=100*(mse/base-1),gamma=gamma,candidate_count=1,gradient_updates=cfg['updates'],
                    residual_fit_labels=len(ix['fit']),common_base_labels=len(ix['nuisance']),gamma_labels=len(ix['gamma']),
                    auxiliary_nuisance_labels=0 if method in ('no_aux','raw_aux') else len(ix['nuisance']),
                    auxiliary_network_labels=0 if method=='no_aux' else len(ix['fit']),
                    auxiliary_target_variance_sum=0. if method=='no_aux' else float(np.var(aux[ix['fit']],axis=0).sum())))
            error=float(np.max(np.abs(predictions['residual_aux']-predictions['raw_aux_with_frozen_skip'])))
            assert error==0.
            checks.append(dict(condition=condition,seed=seed,residual_skip_prediction_max_difference=error))
            print(f'residual addendum {condition} seed={seed} complete',flush=True)
    metrics=['mse','unshrunk_mse','gamma','relative_to_anchor_percent']
    return dict(rows=rows,aggregate=aggregates(rows,['condition','method'],metrics),
        paired=paired(rows,['condition'],['no_aux','raw_aux','shuffled_residual_aux','raw_aux_with_frozen_skip'],metrics),checks=checks)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'addendum_results');parser.add_argument('--seeds')
    args=parser.parse_args();lock=check_addendum();cfg=json.loads((ROOT/'addendum_config.json').read_text())
    seeds=[int(s) for s in args.seeds.split(',')] if args.seeds else cfg['seeds']
    if any(s not in cfg['seeds'] for s in seeds):raise ValueError('Unregistered seed')
    out=args.output.resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Fresh output directory required')
    out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();dump(out/'RUN_START.json',dict(protocol=lock,seeds=seeds,source_sha256=digest(__file__)))
    try:
        result=execute(cfg,seeds);write_tables(out,'residual_aux',result)
        dump(out/'summary.json',dict(protocol=lock,seeds=seeds,rows=len(result['rows']),checks=result['checks'],runtime_seconds=time.perf_counter()-start))
        dump(out/'result_sha256.json',{p.name:digest(p) for p in sorted(out.glob('*.csv'))})
    except BaseException as error:
        dump(out/'failure.json',dict(error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc()))
        raise

if __name__=='__main__':main()
