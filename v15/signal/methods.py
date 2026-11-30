"""Candidate-aware empirical Bellman rollouts with a paid-prefix boundary."""
from __future__ import annotations
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import copy, importlib.util, json, sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'baseline'
sys.path.insert(0,str(BASE/'v12/signal'))
import signal_v12 as v12
import numpy as np

OPTIONS0=('stop','jump128','jump512','probe32')
OPTIONS32=('stop','jump128','jump512')
MODES=('split_mean','split_guard')


def observed_features(obs):
    """Only the inherited paid-prefix whitelist; no case or world identifier."""
    x=v12.v11.feature_record(obs,'rich','total')
    x['label_count_scaled']=obs['n']/512.
    x['current_is_baseline']=float(obs['selected']=='baseline')
    x['current_is_fixed']=float(obs['selected'] in v12.v10.FIXED)
    x['current_is_fitted']=float(obs['selected']!='baseline' and obs['selected'] not in v12.v10.FIXED)
    return x


def baseline_assets():
    return (v12.load_json(BASE/'v12/signal/development/all_models.json'),
            v12.load_json(BASE/'v12/signal/development/selection.json'),
            v12.load_json(BASE/'v10/signal/development/selected_models.json'))


def inner_reference(obs,bundle,selection,delay):
    chosen=selection[str(delay)]
    if not chosen['enabled']:
        return 'anchor'
    cfg=bundle[str(delay)][format(chosen['kappa'],'g')]
    return v12.decide_plan(obs,cfg['inner'],chosen['kappa'],('anchor',)+OPTIONS32)[0]


def reference_path(case,p,delay,stage,bundle,selection,frozen):
    provider=v12.PrefixProvider(case['states'],p['active_budgets'])
    if stage==0:
        return v12.run_controller(provider,bundle,selection,frozen,p,delay)
    obs=v12.observable_state(case['states']['32'],32)
    option=inner_reference(obs,bundle,selection,delay)
    return v12.run_plan(provider,'forced32_'+option,frozen,p,delay)


def weighted_tail(values,weights,alpha=.8):
    """Exact upper-tail CVaR of the weighted finite trajectory distribution."""
    order=np.argsort(values,kind='stable')[::-1]
    remaining=1.-alpha
    total=0.
    for j in order:
        take=min(remaining,float(weights[j]))
        total+=take*float(values[j]); remaining-=take
        if remaining<=1e-15:
            break
    return total/(1.-alpha)


def belief(obs,model,exclude_seed=None):
    stage=str(obs['n']); part=model['features'][stage]
    feature=observed_features(obs)
    x=np.array([feature[k] for k in part['names']],float)
    cache=model.setdefault('_cache',{})
    if 'feature_'+stage not in cache:
        cache['feature_'+stage]=(np.asarray(part['mean']),np.asarray(part['scale']),np.asarray(part['z']))
    mean,scale,bank=cache['feature_'+stage]
    z=np.clip((x-mean)/scale,-10.,10.)
    distance=np.mean((bank-z)**2,axis=1)
    seeds=np.asarray(model['seeds'])
    if exclude_seed is not None:
        distance=np.where(seeds==exclude_seed,np.inf,distance)
    ix=np.argsort(distance,kind='stable')[:model['neighbors']]
    ix=ix[np.isfinite(distance[ix])]
    if not len(ix):
        return ix,np.array([]),{'supported':False,'distinct_seeds':0,'distance':None}
    d=distance[ix]
    bandwidth=max(float(d[-1]),1e-8)
    w=np.exp(-.5*d/bandwidth); w/=w.sum()
    count=int(len(np.unique(seeds[ix])))
    md=float(np.dot(w,d))
    limit=model.get('distance_limits',{}).get(stage,float('inf'))
    supported=count>=model['minimum_distinct_seeds'] and md<=limit
    return ix,w,{'supported':bool(supported),'distinct_seeds':count,
                 'distance':md,'distance_limit':float(limit) if np.isfinite(limit) else None,
                 'effective_trajectories':float(1./np.sum(w*w))}


def head_features(obs,head):
    record=v12.v11.feature_record(obs,'rich',head)
    record['label_count_scaled']=obs['n']/512.
    record['current_is_baseline']=float(obs['selected']=='baseline')
    record['current_is_fixed']=float(obs['selected'] in v12.v10.FIXED)
    record['current_is_fitted']=float(obs['selected']!='baseline' and obs['selected'] not in v12.v10.FIXED)
    return record


def component_belief(obs,model,head,exclude_seed=None):
    n=str(obs['n']);part=model['head_features'][head][n]
    feature=head_features(obs,head)
    x=np.array([feature[k] for k in part['names']],float)
    cache=model.setdefault('_cache',{})
    key='head_'+head+'_'+n
    if key not in cache:
        cache[key]=(np.asarray(part['mean']),np.asarray(part['scale']),np.asarray(part['z']))
    mean,scale,bank=cache[key]
    z=np.clip((x-mean)/scale,-10.,10.)
    distance=np.mean((bank-z)**2,axis=1)
    seeds=np.asarray(model['seeds'])
    if exclude_seed is not None:distance=np.where(seeds==exclude_seed,np.inf,distance)
    ix=np.argsort(distance,kind='stable')[:model['neighbors']]
    ix=ix[np.isfinite(distance[ix])]
    if not len(ix):return ix,np.array([]),dict(supported=False,distinct_seeds=0,distance=None)
    d=distance[ix];w=np.exp(-.5*d/max(float(d[-1]),1e-8));w/=w.sum()
    count=int(len(np.unique(seeds[ix])));md=float(w@d)
    limit=model.get('head_distance_limits',{}).get(head,{}).get(n,float('inf'))
    return ix,w,dict(supported=bool(count>=model['minimum_distinct_seeds'] and md<=limit),
                     distinct_seeds=count,distance=md,distance_limit=limit if np.isfinite(limit) else None)


def cluster_standard_error(values,weights,seeds):
    groups=np.unique(seeds);mass=[];means=[]
    for seed in groups:
        mask=seeds==seed;weight=float(weights[mask].sum())
        mass.append(weight);means.append(float(weights[mask]@values[mask]/weight))
    mass=np.asarray(mass);means=np.asarray(means)
    if len(groups)<2:return 0.
    mean=float(mass@means);den=1.-float(mass@mass)
    variance=float(mass@((means-mean)**2))/max(den,1e-15)
    return float(np.sqrt(max(variance,0.)*float(mass@mass)))


def choose(obs,model,p,delay,mode,exclude_seed=None):
    n=obs['n']
    if n not in (0,32):raise ValueError('Unregistered decision prefix')
    if mode not in MODES:raise ValueError(mode)
    beliefs={head:component_belief(obs,model,head,exclude_seed) for head in ('information','learning','total')}
    support=dict(supported=all(v[2]['supported'] for v in beliefs.values()),
                 heads={h:v[2] for h,v in beliefs.items()},
                 distinct_seeds=min(v[2]['distinct_seeds'] for v in beliefs.values()))
    if not support['supported']:return 'reference',[],support
    options=OPTIONS0 if n==0 else OPTIONS32
    cache=model.setdefault('_cache',{});key=f'components_{delay}_{n}_{mode}'
    if key not in cache:cache[key]=np.asarray(model['components'][str(delay)][str(n)][mode])
    table=cache[key];seeds=np.asarray(model['seeds']);values=[]
    names=('information','fitting','waiting','label_cost')
    heads=('information','learning','total','total')
    for oi,option in enumerate(options):
        means=[];errors=[]
        for j,head in enumerate(heads):
            ix,w,_=beliefs[head];v=table[ix,oi,j]
            means.append(float(w@v));errors.append(cluster_standard_error(v,w,seeds[ix]))
        mean=sum(means);penalty=(1.645 if mode=='split_guard' else 0.)*sum(errors)
        values.append(dict(plan=option,predicted_difference=mean+penalty,mean_difference=mean,
                           uncertainty_penalty=penalty,component_mean=dict(zip(names,means)),
                           component_seed_standard_error=dict(zip(names,errors))))
    best=min(values,key=lambda r:(r['predicted_difference'],r['plan']))
    return (best['plan'] if best['predicted_difference'] < -1e-12 else 'reference'),values,support


def path_components(case,path,n,p):
    now=case['states'][str(n)];terminal=case['states'][str(path['final_budget'])]
    name=terminal['selected'];replacement=now['candidate_risks'][name]
    information=now['risk']-replacement;fitting=replacement-terminal['risk']
    if name in v12.v10.FIXED or name=='baseline':
        if abs(fitting)>1e-12:raise AssertionError('Fixed candidate fitted gain is nonzero')
    metric=v12.evaluate_path(case,path,p)
    waiting=metric['episode_average_log_loss']-terminal['risk']
    label_cost=p['price']*path['labels']/p['horizon']
    return np.array([-information,-fitting,waiting,label_cost],float)


def train_model(cases,development,p,bundle,selection,frozen):
    model=dict(schema_version=2,seeds=[int(c['seed']) for c in cases],neighbors=32,
               minimum_distinct_seeds=8,cvar_alpha=.8,head_features={},head_distance_limits={},
               components={},features={},distance_limits={},
               training_provenance='Historical v10/v11 development plus v15 development only',
               runtime_case_access=False,topology='two-stage complete policy with component-specific observable neighbors')
    for head in ('information','learning','total'):
        model['head_features'][head]={};model['head_distance_limits'][head]={}
        for n in (0,32):
            rows=[head_features(v12.observable_state(c['states'][str(n)],n),head) for c in cases]
            names=sorted(rows[0]);X=np.array([[row[k] for k in names] for row in rows])
            mean=X.mean(0);scale=X.std(0);scale=np.where(scale>1e-9,scale,1.)
            model['head_features'][head][str(n)]=dict(names=names,mean=mean.tolist(),scale=scale.tolist(),
                                                     z=np.clip((X-mean)/scale,-10.,10.).tolist())
    # Legacy distance helper retained for explicit test/review compatibility.
    model['features']=copy.deepcopy(model['head_features']['total'])
    for head in ('information','learning','total'):
        for n in (0,32):
            distances=[component_belief(v12.observable_state(c['states'][str(n)],n),model,head,c['seed'])[2]['distance'] for c in development]
            model['head_distance_limits'][head][str(n)]=float(np.quantile(distances,.95))
    model['distance_limits']=copy.deepcopy(model['head_distance_limits']['total'])
    for delay in p['delays']:
        model['components'][str(delay)]={}
        for n,options in [(32,OPTIONS32),(0,OPTIONS0[:-1])]:
            values=[]
            for case in cases:
                ref=reference_path(case,p,delay,n,bundle,selection,frozen)
                ref_components=path_components(case,ref,n,p);refJ=v12.evaluate_path(case,ref,p)['objective']
                row=[]
                for option in options:
                    path=v12.case_path(case,option if n==0 else 'forced32_'+option,frozen,p,delay)
                    difference=path_components(case,path,n,p)-ref_components
                    if abs(float(difference.sum())-(v12.evaluate_path(case,path,p)['objective']-refJ))>1e-12:
                        raise AssertionError('Path component decomposition does not telescope')
                    row.append(difference.tolist())
                values.append(row)
            model['components'][str(delay)][str(n)]={mode:copy.deepcopy(values) for mode in MODES}
        for mode in MODES:
            for i,case in enumerate(cases):
                obs=v12.observable_state(case['states']['32'],32)
                option,_,_=choose(obs,model,p,delay,mode,exclude_seed=case['seed'])
                path=reference_path(case,p,delay,32,bundle,selection,frozen) if option=='reference' else v12.case_path(case,'forced32_'+option,frozen,p,delay)
                ref=reference_path(case,p,delay,0,bundle,selection,frozen)
                difference=path_components(case,path,0,p)-path_components(case,ref,0,p)
                if abs(float(difference.sum())-(v12.evaluate_path(case,path,p)['objective']-v12.evaluate_path(case,ref,p)['objective']))>1e-12:
                    raise AssertionError('Probe component decomposition does not telescope')
                model['components'][str(delay)]['0'][mode][i].append(difference.tolist())
    model.pop('_cache',None)
    return model


_frozen_spec=importlib.util.spec_from_file_location('signal_frozen_v14_methods',ROOT/'v14/signal/methods.py')
frozen_v14=importlib.util.module_from_spec(_frozen_spec)
_frozen_spec.loader.exec_module(frozen_v14)


def frozen_v14_assets():
    here=Path(__file__).resolve().parent/'frozen_v14'
    return v12.load_json(here/'model.json.gz'),v12.load_json(here/'selection.json')


def run_frozen_v14(provider,p,delay,bundle,selection,frozen,assets=None):
    model,chosen=assets if assets is not None else frozen_v14_assets()
    cfg=chosen[str(delay)]
    return frozen_v14.run_controller(provider,model,p,delay,cfg['mode'],bundle,selection,frozen,cfg['enabled'])


class CachedInitialProvider:
    def __init__(self,provider,obs):
        self.provider=provider; self.obs=obs; self.used=False
    def __call__(self,n):
        if n==0 and not self.used:
            self.used=True
            return self.obs
        return self.provider(n)


def run_controller(provider,model,p,delay,mode,bundle,selection,frozen,enabled=True):
    """Online controller: observations are available only after paid requests."""
    if not enabled:
        path=v12.run_controller(provider,bundle,selection,frozen,p,delay)
        path['v14_diagnostics']=[{'enabled':False,'fallback':'exact_v12'}]
        return path
    obs=provider(0)
    choice,values,support=choose(obs,model,p,delay,mode)
    diagnostics=[{'n':0,'choice':choice,'values':values,'support':support,
                  'current_candidate':obs['selected'],'label_count':0,'remaining_horizon':p['horizon'],
                  'delay':delay,'price':p['price']}]
    if choice=='reference':
        path=v12.run_controller(CachedInitialProvider(provider,obs),bundle,selection,frozen,p,delay)
    elif choice!='probe32':
        path=v12.run_plan(provider,choice,frozen,p,delay,initial=obs)
    else:
        trace=[v12._step(obs,0,32)]
        segments=[{'start':0,'end':delay,'snapshot_budget':0}]
        obs=provider(32)
        inner,values,support=choose(obs,model,p,delay,mode)
        diagnostics.append({'n':32,'choice':inner,'values':values,'support':support,
                            'current_candidate':obs['selected'],'label_count':32,
                            'remaining_horizon':p['horizon']-delay,'delay':delay,'price':p['price']})
        if inner=='reference':
            inner=inner_reference(obs,bundle,selection,delay)
        if inner=='anchor':
            path=v12._anchor_continue(provider,obs,frozen,p,delay,delay,delay,trace,segments)
        else:
            next_n=None if inner=='stop' else int(inner[4:])
            path=v12._terminal_continue(provider,obs,next_n,p,delay,delay,trace,segments)
        path['outer_plan']='probe32'; path['inner_plan']=inner
    path['v14_diagnostics']=diagnostics; path['delay']=delay
    return path


def candidate_decomposition(cases):
    rows=[]
    for case in cases:
        for n,m in ((0,32),(0,128),(0,512),(32,128),(32,512)):
            now=case['states'][str(n)]; later=case['states'][str(m)]
            candidate=later['selected']
            information_gain=now['risk']-now['candidate_risks'][candidate]
            certified_now=(candidate=='baseline' or bool(now['features']['certificate'][candidate+'_certified']))
            # Operational attribution: already-certified switching versus a switch
            # unlocked by new certification. This is not a causal identification claim.
            selection_gain=information_gain if certified_now else 0.
            certification_gain=0. if certified_now else information_gain
            fitting_gain=now['candidate_risks'][candidate]-later['risk']
            fixed=candidate in v12.v10.FIXED or candidate=='baseline'
            if fixed and abs(fitting_gain)>1e-12:
                raise AssertionError('A fixed candidate acquired fitting value')
            rows.append({'seed':case['seed'],'operator':case['operator'],'scenario':case['scenario'],
                         'n':n,'m':m,'candidate':candidate,'fixed_candidate':fixed,
                         'selection_gain':selection_gain,'certification_gain':certification_gain,
                         'selection_certification_gain':information_gain,'fitting_gain':fitting_gain,
                         'total_risk_gain':now['risk']-later['risk'],'training_response_only':True})
    return rows
