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
MODES=('expected','cvar')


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


def choose(obs,model,p,delay,mode,exclude_seed=None):
    n=obs['n']
    if n not in (0,32):
        raise ValueError('The locked complete-plan topology has decisions only at 0 and 32')
    if mode not in MODES:
        raise ValueError(mode)
    ix,w,support=belief(obs,model,exclude_seed)
    if not support['supported']:
        return 'reference',[],support
    options=OPTIONS0 if n==0 else OPTIONS32
    cache=model.setdefault('_cache',{})
    key=f'cost_{delay}_{n}_{mode}'
    if key not in cache:
        cache[key]=(np.asarray(model['costs'][str(delay)][str(n)][mode]),
                    np.asarray(model['reference'][str(delay)][str(n)]))
    table,reference=cache[key]
    values=[]
    for oi,option in enumerate(options):
        difference=table[ix,oi]-reference[ix]
        value=float(w@difference) if mode=='expected' else float(weighted_tail(difference,w,model['cvar_alpha']))
        values.append({'plan':option,'predicted_difference':value,
                       'mean_difference':float(w@difference),
                       'empirical_upper_tail_difference':float(weighted_tail(difference,w,model['cvar_alpha']))})
    best=min(values,key=lambda r:(r['predicted_difference'],r['plan']))
    return (best['plan'] if best['predicted_difference'] < -1e-12 else 'reference'),values,support


def train_model(cases,development,p,bundle,selection,frozen):
    """Risk is an offline simulator response, never an online input."""
    model={'schema_version':1,'seeds':[int(c['seed']) for c in cases],
           'neighbors':32,'minimum_distinct_seeds':8,'cvar_alpha':.8,
           'features':{},'costs':{},'reference':{},'distance_limits':{},
           'training_provenance':'Historical development trajectories plus registered v14 development only',
           'runtime_case_access':False,'topology':'two-stage complete policy'}
    for n in (0,32):
        rows=[observed_features(v12.observable_state(c['states'][str(n)],n)) for c in cases]
        names=sorted(rows[0]); X=np.array([[x[k] for k in names] for x in rows])
        mean=X.mean(0); scale=X.std(0); scale=np.where(scale>1e-9,scale,1.)
        model['features'][str(n)]={'names':names,'mean':mean.tolist(),'scale':scale.tolist(),
                                  'z':np.clip((X-mean)/scale,-10.,10.).tolist()}
    for n in (0,32):
        distances=[]
        for c in development:
            obs=v12.observable_state(c['states'][str(n)],n)
            _,_,support=belief(obs,model,exclude_seed=c['seed'])
            distances.append(support['distance'])
        model['distance_limits'][str(n)]=float(np.quantile(distances,.95))
    for delay in p['delays']:
        model['reference'][str(delay)]={}; model['costs'][str(delay)]={}
        for n,opts in [(32,OPTIONS32),(0,OPTIONS0[:-1])]:
            ref=[]; values=[]
            for case in cases:
                path=reference_path(case,p,delay,n,bundle,selection,frozen)
                ref.append(v12.evaluate_path(case,path,p)['objective'])
                row=[]
                for option in opts:
                    name=option if n==0 else 'forced32_'+option
                    path=v12.case_path(case,name,frozen,p,delay)
                    row.append(v12.evaluate_path(case,path,p)['objective'])
                values.append(row)
            model['reference'][str(delay)][str(n)]=ref
            model['costs'][str(delay)][str(n)]={mode:copy.deepcopy(values) for mode in MODES}
        for mode in MODES:
            for i,case in enumerate(cases):
                obs=v12.observable_state(case['states']['32'],32)
                plan,_,_=choose(obs,model,p,delay,mode,exclude_seed=case['seed'])
                if plan=='reference':
                    path=reference_path(case,p,delay,32,bundle,selection,frozen)
                else:
                    path=v12.case_path(case,'forced32_'+plan,frozen,p,delay)
                value=v12.evaluate_path(case,path,p)['objective']
                model['costs'][str(delay)]['0'][mode][i].append(value)
    model.pop('_cache',None)
    return model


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
