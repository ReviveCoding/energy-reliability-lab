"""Finite-grid batch acquisition and immutable certified service snapshots.

All v1-v10 files are read-only dependencies. A policy can obtain only the
observable representation of a prefix it has paid for. Simulation truth is
kept in the training/evaluation harness, never passed to a deployed controller.
"""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,json,gzip,copy,hashlib,datetime
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
LAB=ROOT.parents[1]
sys.path.insert(0,str(LAB/'v10/signal'))
import signal_v10 as v10
import numpy as np

ARM=v10.ARM
FIXED=v10.FIXED
CANDIDATES=v10.CANDIDATES
dump=v10.dump
digest=v10.digest
utc=v10.utc

def load_json(path):
    path=Path(path)
    if path.suffix=='.gz':
        with gzip.open(path,'rt') as handle:return json.load(handle)
    return json.loads(path.read_text())

def dump_gzip(path,value):
    # Deterministic gzip headers permit byte-level scientific replay.
    raw=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    Path(path).write_bytes(gzip.compress(raw,mtime=0))

def observable_state(state,n):
    """Whitelist: no risk, truth, world, future state, or supervised score."""
    return dict(n=int(n),features=copy.deepcopy(state['features']),
                selected=state['selected'],adopted=bool(state['adopted']),
                forecast_sha256=state['forecast_sha256'])

class PrefixProvider:
    def __init__(self,states,allowed):
        self.__states=states
        self.allowed=tuple(allowed)
        self.requests=[]
    def __call__(self,n):
        if n not in self.allowed:raise AssertionError('Unregistered look')
        if self.requests and n<=self.requests[-1]:raise AssertionError('Nonmonotone request')
        if not self.requests and n!=0:raise AssertionError('Initial state must be zero')
        self.requests.append(n)
        return observable_state(self.__states[str(n)],n)

def feature_record(observed,feature_mode,head='total'):
    f=observed['features']
    if feature_mode=='base':return dict(f['base'])
    if head=='information':out=dict(f['certificate'])
    elif head=='learning':out=dict(f['learning'])
    else:out=dict(f['cost'])
    # Observable signs and uncertainty are useful when an empirically good
    # fixed candidate has not yet crossed its risk certificate.
    cert=f['certificate']
    for name in sorted(FIXED):
        out[name+'_promising_uncertified']=float(cert[name+'_rank']<0 and cert[name+'_certified']==0)
        out[name+'_negative_rank']=max(0.,-cert[name+'_rank'])
        out[name+'_positive_upper']=max(0.,cert[name+'_upper'])
    out['prior_history_labels']=256./1024.
    out['at_first_paid_look']=float(observed['n']==32)
    return out

def weighted_ridge(records,targets,penalty,weights):
    names=sorted(records[0]);X=np.array([[r[k] for k in names] for r in records],float)
    y=np.asarray(targets,float);w=np.asarray(weights,float);w=w/w.mean()
    mean=X.mean(0);scale=X.std(0);scale=np.where(scale>1e-10,scale,1.)
    Z=np.column_stack((np.ones(len(X)),(X-mean)/scale));Zw=Z*np.sqrt(w[:,None])
    reg=np.diag([0.]+[penalty]*X.shape[1])
    coef=np.linalg.solve(Zw.T@Zw+reg,Zw.T@(y*np.sqrt(w)))
    prediction=Z@coef
    return dict(feature_names=names,mean=mean.tolist(),scale=scale.tolist(),coef=coef.tolist(),
                penalty=penalty,training_rows=len(y),target_mean=float(y.mean()),
                target_sd=float(y.std(ddof=1)),rmse=float(np.sqrt(np.mean((prediction-y)**2))),
                weight_min=float(w.min()),weight_max=float(w.max()))

def configuration_name(feature_mode,decomposition,penalty,regret_weight):
    return f'{feature_mode}_{decomposition}_p{penalty:g}_w{regret_weight:g}'

def train_action_model(cases,protocol,feature_mode='rich',decomposition='split',penalty=100.,regret_weight=1.):
    """One-step lookahead to every later registered prefix, then replan.

    Targets are exact telescoping information/choice and same-candidate fitting
    changes. Fixed candidates have fitting target exactly zero. Weighting is a
    cost-sensitive regression surrogate, not a theorem about optimal stopping.
    """
    allowed=protocol['active_budgets'];models={};records=[]
    for ni,n in enumerate(allowed[:-1]):
        nm={}
        for m in allowed[ni+1:]:
            features=[];info=[];learning=[];total=[];current_benefit=[];weights=[]
            for case in cases:
                now=case['states'][str(n)];later=case['states'][str(m)]
                name=later['selected'];rn=now['risk'];rm=later['risk']
                replacement=now['candidate_risks'][name]
                ig=rn-replacement;lg=replacement-rm
                if name in FIXED or name=='baseline':
                    if abs(lg)>1e-12:raise AssertionError('Fixed candidate learned')
                g=rn-rm;net=g-protocol['price']*(m-n)/protocol['horizon']
                # Wrong action signs with large realized stakes receive more
                # weight. The 0.01 scale is the pre-existing practical margin.
                w=1+regret_weight*min(10.,abs(net)/protocol['practical_margin'])
                features.append(observable_state(now,n));info.append(ig);learning.append(lg)
                total.append(g);current_benefit.append(case['baseline_risk']-rn);weights.append(w)
                records.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],
                    n=n,m=m,information_target=ig,learning_target=lg,total_target=g,net_target_delay0=net,
                    rollout_candidate=name,regret_weight=w,truth_target_only=True,truth_feature=False))
            heads={}
            pairs=[('information',info),('learning',learning)] if decomposition=='split' else [('total',total)]
            for head,target in pairs:
                heads[head]=weighted_ridge([feature_record(f,feature_mode,head) for f in features],target,penalty,weights)
            heads['current_benefit']=weighted_ridge([feature_record(f,feature_mode) for f in features],current_benefit,penalty,weights)
            nm[str(m)]=heads
        models[str(n)]=nm
    return dict(feature_mode=feature_mode,decomposition=decomposition,penalty=penalty,
                regret_weight=regret_weight,models=models),records

def action_values(observed,model,protocol,delay,elapsed,early_service,sequential=False,probe_margin=0.):
    n=observed['n'];allowed=protocol['active_budgets'];later=[m for m in allowed if m>n]
    if sequential:later=later[:1]
    if elapsed+delay>=protocol['horizon']:later=[]
    values=[]
    for m in later:
        heads=model['models'][str(n)][str(m)];mode=model['feature_mode']
        if model['decomposition']=='split':
            information=v10.predict(heads['information'],feature_record(observed,mode,'information'))
            learning=v10.predict(heads['learning'],feature_record(observed,mode,'learning'))
            gain=information+learning
        else:
            gain=v10.predict(heads['total'],feature_record(observed,mode));information=None;learning=None
        benefit=max(0.,v10.predict(heads['current_benefit'],feature_record(observed,mode)))
        remaining=max(0.,(protocol['horizon']-elapsed-delay)/protocol['horizon'])
        label_cost=protocol['price']*(m-n)/protocol['horizon']
        waiting=0. if early_service else delay*benefit/protocol['horizon']
        net=remaining*gain-label_cost-waiting
        values.append(dict(next_budget=m,net=net,predicted_information_gain=information,
                           predicted_learning_gain=learning,predicted_total_gain=gain,
                           predicted_waiting_loss=waiting,incremental_label_cost=label_cost))
    if not values:return None,values,False
    best=max(values,key=lambda x:(x['net'],-x['next_budget']))
    if best['net']>0:return best['next_budget'],values,False
    # Bounded, development-selected uncertainty probe. No deployment is allowed
    # without the original certificate. This is not a probabilistic cost bound.
    promising=any(observed['features']['certificate'][k+'_rank']<0 and
                  observed['features']['certificate'][k+'_certified']==0 for k in FIXED)
    if n==32 and probe_margin>0 and promising and best['net']>=-probe_margin:
        return min(x['next_budget'] for x in values),values,True
    return None,values,False

def run_action_policy(provider,model,protocol,delay,early_service,probe_margin=0.,sequential=False):
    n=0;elapsed=0;trace=[];segments=[]
    while True:
        observed=provider(n)
        next_n,values,probe=action_values(observed,model,protocol,delay,elapsed,early_service,sequential,probe_margin)
        trace.append(dict(requested_labels=n,elapsed=elapsed,selected=observed['selected'],
            certified=observed['adopted'],forecast_sha256=observed['forecast_sha256'],
            next_budget=next_n,probe=probe,action_values=values))
        if next_n is None:
            segments.append(dict(start=elapsed,end=protocol['horizon'],snapshot_budget=n))
            return dict(labels=n,batches=len(trace)-1,trace=trace,segments=segments,final_budget=n)
        segments.append(dict(start=elapsed,end=elapsed+delay,snapshot_budget=n if early_service else 0))
        elapsed+=delay;n=next_n

def run_legacy_policy(provider,models,protocol,delay,kind,early_service=False):
    allowed=protocol['active_budgets'];trace=[];segments=[]
    for i,n in enumerate(allowed):
        obs=provider(n);gain=None
        if i<len(allowed)-1:
            gain,_=v10.score(models['512'][str(delay)][str(n)],obs['features'],n,512,delay,i,protocol)
        buy=gain is not None and gain>0 and (i+1)*delay<protocol['horizon']
        trace.append(dict(requested_labels=n,elapsed=i*delay,selected=obs['selected'],certified=obs['adopted'],
            forecast_sha256=obs['forecast_sha256'],predicted_net_gain=gain,next_budget=allowed[i+1] if buy else None,probe=False))
        if not buy:
            segments.append(dict(start=i*delay,end=protocol['horizon'],snapshot_budget=n))
            return dict(labels=n,batches=i,trace=trace,segments=segments,final_budget=n)
        segments.append(dict(start=i*delay,end=(i+1)*delay,snapshot_budget=n if early_service else 0))
    raise AssertionError('Missing stop')

def evaluate_path(case,path,protocol):
    """Truth enters only this post-decision evaluation function."""
    H=protocol['horizon'];episode=0.;service_harm=0;first_deploy=None
    for seg in path['segments']:
        state=case['states'][str(seg['snapshot_budget'])]
        duration=seg['end']-seg['start']
        episode+=duration*state['risk']/H
        if duration>0 and state['adopted'] and first_deploy is None:first_deploy=seg['start']
        service_harm+=int(duration>0 and state['risk']>case['baseline_risk']+1e-10)
    final=case['states'][str(path['final_budget'])]
    return dict(objective=episode+protocol['price']*path['labels']/H,
                episode_average_log_loss=episode,expected_log_loss=final['risk'],
                current_label_requests=path['labels'],response_batches=path['batches'],
                service_elapsed=path['batches']*path.get('delay',0),
                adopted=final['adopted'],selected_candidate=final['selected'],
                paid_but_abstained_labels=path['labels'] if not final['adopted'] else 0,
                forecast_sha256=final['forecast_sha256'],
                risk_harm_vs_baseline=final['risk']>case['baseline_risk']+1e-10,
                service_harm_segments=service_harm,first_deploy_time=first_deploy,
                probe_count=sum(bool(t.get('probe')) for t in path['trace']))

def evaluate_model_cases(cases,model,protocol,probe_margin=0.):
    rows=[]
    for case in cases:
        for delay in protocol['delays']:
            provider=PrefixProvider(case['states'],protocol['active_budgets'])
            path=run_action_policy(provider,model,protocol,delay,True,probe_margin);path['delay']=delay
            metrics=evaluate_path(case,path,protocol)
            rows.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],delay=delay,**metrics))
    return rows
