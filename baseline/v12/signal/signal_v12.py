"""Honest complete-policy cost prediction with immutable certified snapshots.

The controller accepts a paid-prefix provider, never a simulation case. Offline
training and evaluation have separate functions that are allowed to read risk.
All imported forecast/certificate implementations remain frozen.
"""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,copy,json,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
LAB=ROOT.parents[1]
sys.path.insert(0,str(LAB/'v11/signal'))
import signal_v11 as v11
import numpy as np
v10=v11.v10
dump=v11.dump
digest=v11.digest
utc=v11.utc
load_json=v11.load_json
dump_gzip=v11.dump_gzip
PrefixProvider=v11.PrefixProvider
observable_state=v11.observable_state
evaluate_path=v11.evaluate_path
INNER=('stop','jump128','jump512')
OUTER=('stop','jump128','jump512','probe32')

def features(observed):
    # Fixed compact observable feature family, no scenario/operator/truth key.
    out=dict(observed['features']['base'])
    cf=observed['features']['certificate']
    for candidate in ('p0_only','spectral','supervised_fit','current_prior_fit','current_marginal_fit'):
        for suffix in ('rank','upper','certified','support'):
            out[candidate+'_'+suffix]=float(cf[candidate+'_'+suffix])
    return out

def _step(observed,elapsed,next_n,**extra):
    return dict(requested_labels=observed['n'],elapsed=elapsed,selected=observed['selected'],
                certified=observed['adopted'],forecast_sha256=observed['forecast_sha256'],
                next_budget=next_n,probe=False,**extra)

def _finish(trace,segments,n,delay):
    return dict(labels=n,batches=len(trace)-1,final_budget=n,delay=delay,trace=trace,segments=segments)

def _anchor_continue(provider,observed,frozen,p,delay,valuation_delay,elapsed,trace,segments):
    allowed=p['active_budgets']
    while True:
        n=observed['n'];i=allowed.index(n);gain=None
        if n!=allowed[-1]:
            gain,_=v10.score(frozen['512'][str(valuation_delay)][str(n)],observed['features'],
                              n,512,valuation_delay,i,p)
        nxt=allowed[i+1] if gain is not None and gain>0 and elapsed+delay<p['horizon'] else None
        trace.append(_step(observed,elapsed,nxt,predicted_legacy_gain=gain))
        if nxt is None:
            segments.append(dict(start=elapsed,end=p['horizon'],snapshot_budget=n))
            return _finish(trace,segments,n,delay)
        segments.append(dict(start=elapsed,end=elapsed+delay,snapshot_budget=n))
        elapsed+=delay;observed=provider(nxt)

def _terminal_continue(provider,observed,next_n,p,delay,elapsed,trace,segments):
    n=observed['n'];trace.append(_step(observed,elapsed,next_n))
    if next_n is not None:
        if elapsed+delay>=p['horizon']:raise AssertionError('Undeliverable purchase')
        segments.append(dict(start=elapsed,end=elapsed+delay,snapshot_budget=n))
        elapsed+=delay;observed=provider(next_n);n=next_n
        trace.append(_step(observed,elapsed,None))
    segments.append(dict(start=elapsed,end=p['horizon'],snapshot_budget=n))
    return _finish(trace,segments,n,delay)

def decide_plan(observed,models,kappa,allowed):
    vals=[];x=features(observed)
    for name in allowed:
        if name=='anchor':continue
        model=models[name];raw=v10.predict(model['ridge'],x)
        calibrated=raw+model.get('residual_mean',0.)
        penalty=kappa*model.get('residual_rmse',0.)
        vals.append(dict(plan=name,predicted_raw_difference=raw,
            predicted_calibrated_difference=calibrated,uncertainty_penalty=penalty,
            penalized_difference=calibrated+penalty))
    best=min(vals,key=lambda z:(z['penalized_difference'],z['plan']))
    chosen=best['plan'] if best['penalized_difference']<0 else 'anchor'
    return chosen,vals

def run_plan(provider,plan,frozen,p,delay,inner=None,kappa=0.,valuation_delay=None,initial=None):
    vd=delay if valuation_delay is None else valuation_delay
    obs=provider(0) if initial is None else initial
    if plan=='anchor':
        path=_anchor_continue(provider,obs,frozen,p,delay,vd,0,[],[])
    elif plan in ('stop','jump128','jump512'):
        nxt=None if plan=='stop' else int(plan[4:])
        path=_terminal_continue(provider,obs,nxt,p,delay,0,[],[])
    elif plan in ('probe32','forced32_anchor','forced32_stop','forced32_jump128','forced32_jump512'):
        trace=[_step(obs,0,32)];segments=[dict(start=0,end=delay,snapshot_budget=0)]
        obs=provider(32)
        if plan=='probe32':
            choice,vals=decide_plan(obs,inner,kappa,('anchor',)+INNER)
        else:choice=plan[len('forced32_'):];vals=[]
        if choice=='anchor':
            path=_anchor_continue(provider,obs,frozen,p,delay,vd,delay,trace,segments)
        else:
            nxt=None if choice=='stop' else int(choice[4:])
            path=_terminal_continue(provider,obs,nxt,p,delay,delay,trace,segments)
        path['inner_plan']=choice
        path['trace'][1]['inner_decision_values']=vals
    else:raise ValueError('Unknown plan '+plan)
    path['outer_plan']=plan
    return path

def run_controller(provider,bundle,selection,frozen,p,delay,valuation_delay=None,
                   force_kappa=None,allow_probe=True):
    vd=delay if valuation_delay is None else valuation_delay
    selected=selection[str(vd)]
    kappa=selected['kappa'] if force_kappa is None else force_kappa
    config=bundle[str(vd)][format(kappa,'g')]
    obs=provider(0)
    allowed=('anchor',)+tuple(x for x in OUTER if allow_probe or x!='probe32')
    if not selected['enabled'] and force_kappa is None:
        choice='anchor';vals=[]
    else:choice,vals=decide_plan(obs,config['outer'],kappa,allowed)
    path=run_plan(provider,choice,frozen,p,delay,config['inner'],kappa,vd,obs)
    path['trace'][0]['outer_decision_values']=vals
    path['guard_kappa']=kappa;path['valuation_delay']=vd
    path['selection_enabled']=bool(selected['enabled'])
    return path

def no_early_service(path):
    changed=copy.deepcopy(path)
    for seg in changed['segments'][:-1]:seg['snapshot_budget']=0
    return changed

def case_path(case,plan,frozen,p,delay,inner=None,kappa=0.):
    return run_plan(PrefixProvider(case['states'],p['active_budgets']),plan,frozen,p,delay,inner,kappa)

def policy_target(case,plan,anchor,frozen,p,delay,inner=None,kappa=0.):
    a=case_path(case,anchor,frozen,p,delay,inner,kappa)
    b=case_path(case,plan,frozen,p,delay,inner,kappa)
    am=evaluate_path(case,a,p);bm=evaluate_path(case,b,p)
    return bm['objective']-am['objective'],am,bm

def fit_head(cases,n,plan,anchor,frozen,p,delay,inner=None,kappa=0.):
    xs=[];ys=[];rows=[]
    for case in cases:
        y,a,b=policy_target(case,plan,anchor,frozen,p,delay,inner,kappa)
        xs.append(features(observable_state(case['states'][str(n)],n)));ys.append(y)
        rows.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],
            delay=delay,n=n,plan=plan,anchor=anchor,kappa=kappa,target_difference=y,
            anchor_J=a['objective'],plan_J=b['objective'],anchor_labels=a['current_label_requests'],
            plan_labels=b['current_label_requests'],truth_target_only=True))
    model=dict(ridge=v11.weighted_ridge(xs,ys,p['ridge_penalty'],np.ones(len(ys))),
               residual_mean=0.,residual_rmse=0.,training_seed_count=len({c['seed'] for c in cases}))
    return model,rows

def calibrate_head(model,cases,n,plan,anchor,frozen,p,delay,inner=None,kappa=0.):
    model=copy.deepcopy(model);rows=[];res=[]
    for case in cases:
        y,_,_=policy_target(case,plan,anchor,frozen,p,delay,inner,kappa)
        pred=v10.predict(model['ridge'],features(observable_state(case['states'][str(n)],n)))
        res.append(y-pred)
        rows.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],
            delay=delay,n=n,plan=plan,kappa=kappa,target_difference=y,predicted_raw=pred,residual=y-pred))
    bias=float(np.mean(res));scale=float(np.sqrt(np.mean((np.asarray(res)-bias)**2)))
    model.update(residual_mean=bias,residual_rmse=scale,
                 calibration_seed_count=len({c['seed'] for c in cases}))
    return model,rows

def partition_reused(sources):
    inner=[];outer=[]
    for cases in sources:
        seeds=sorted({c['seed'] for c in cases});a=set(seeds[::2]);b=set(seeds[1::2])
        inner.extend(c for c in cases if c['seed'] in a)
        outer.extend(c for c in cases if c['seed'] in b)
    return inner,outer

def train_bundle(reused_sources,calibration,p,frozen):
    inner_fit,outer_fit=partition_reused(reused_sources)
    inner_seeds=set(p['calibration_seeds'][:16]);outer_seeds=set(p['calibration_seeds'][16:])
    inner_cal=[c for c in calibration if c['seed'] in inner_seeds]
    outer_cal=[c for c in calibration if c['seed'] in outer_seeds]
    all_models={};targets=[];calrows=[]
    for delay in p['delays']:
        inside={}
        for choice in INNER:
            name='forced32_'+choice
            model,t=fit_head(inner_fit,32,name,'forced32_anchor',frozen,p,delay)
            model,cr=calibrate_head(model,inner_cal,32,name,'forced32_anchor',frozen,p,delay)
            inside[choice]=model;targets.extend(t);calrows.extend(cr)
        byk={}
        for kappa in p['uncertainty_multipliers']:
            outside={}
            for choice in OUTER:
                model,t=fit_head(outer_fit,0,choice,'anchor',frozen,p,delay,inside,kappa)
                model,cr=calibrate_head(model,outer_cal,0,choice,'anchor',frozen,p,delay,inside,kappa)
                outside[choice]=model;targets.extend(t);calrows.extend(cr)
            byk[format(kappa,'g')]=dict(inner=inside,outer=outside)
        all_models[str(delay)]=byk
    return all_models,targets,calrows

def diagnostic_rows(case,bundle,selection,frozen,p,delay):
    chosen=selection[str(delay)];k=chosen['kappa'];config=bundle[str(delay)][format(k,'g')];rows=[]
    for stage,n,options,anchor in [('inner',32,INNER,'forced32_anchor'),('outer',0,OUTER,'anchor')]:
        for choice in options:
            plan='forced32_'+choice if stage=='inner' else choice
            target,_,_=policy_target(case,plan,anchor,frozen,p,delay,config['inner'],k)
            model=config[stage][choice]
            pred=v10.predict(model['ridge'],features(observable_state(case['states'][str(n)],n)))
            rows.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],
                delay=delay,stage=stage,n=n,plan=choice,target_difference=target,predicted_raw=pred,
                predicted_calibrated=pred+model['residual_mean'],residual_scale=model['residual_rmse'],
                kappa=k,truth_evaluation_only=True,common_state_diagnostic=True))
    return rows
