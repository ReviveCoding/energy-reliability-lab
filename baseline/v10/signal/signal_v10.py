"""Certificate/learning value decomposition over the frozen v9 risk procedure.

All imported v1-v9 dependencies are read-only. Training truth is used only in
responses, never in features or deployed decisions. Runtime policy receives a
requested-prefix provider, not the latent distribution or full label pool.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import sys,json,hashlib,datetime
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
LAB=ROOT.parents[1]
sys.path.insert(0,str(LAB/'v9/signal/phase2_cost'))
from cost_policy import (old8,normalize,decide,fast_unsupervised,expected_loss,
                         observable_features,fit_ridge,predict,ARM,CANDIDATES)
import numpy as np

FIXED=frozenset(('spectral','p0_only'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):
    def enc(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,Path):return str(x)
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=enc,allow_nan=False)+'\n')
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def feature_state(n,outputs,decisions,pool,previous=None):
    """Only observable current-prefix statistics; identity-free world context."""
    base=observable_features(n,outputs,decisions,pool)
    d=decisions[ARM];by={b['candidate']:b for b in d['bounds']}
    selected=by.get(d['selected']);selected_rank=selected['ranking_empirical_difference'] if selected else 0.
    ctx={k:v for k,v in base.items() if k in ('log_labels','eligible_fraction',
         'selected_upper','selected_rank','min_rank','second_rank','rank_gap',
         'baseline_conditional_entropy','baseline_conditional_variation','event_entropy')
         or k.startswith('selected_')}
    ctx['has_current_labels']=float(n>0)
    ctx['selected_is_fixed']=float(d['selected'] in FIXED)
    ctx['selected_is_fitted']=float(d['selected'] not in FIXED and d['selected']!='baseline')
    cert=dict(ctx);learn=dict(ctx)
    raw_rank={}
    for name in sorted(pool):
        b=by[name];rank=b['ranking_empirical_difference'];raw_rank[name]=rank
        upper=b['upper'] if b['upper'] is not None else 0.
        values=dict(rank=rank,rank_advantage=selected_rank-rank,
                    upper=upper,certificate_slack=upper-rank,
                    certified=float(name in d['eligible_candidates']),
                    support=b['full_range'],audit_fraction=b['audit_labels']/max(1,n),
                    optimistic_advantage=max(0.,selected_rank-rank))
        # Certificate head sees all candidate audit states. The learning head
        # sees fitted candidates only: fixed assets have no fitted-learning
        # target. Distinct feature spaces prevent an algebraically redundant
        # pair of otherwise identical ridge regressions.
        for key,val in values.items():cert[name+'_'+key]=float(val)
        if name not in FIXED:
            for key in ('rank','rank_advantage','support','optimistic_advantage'):
                learn[name+'_'+key]=float(values[key])
            learn[name+'_rank_change']=float(rank-previous['ranks'][name]) if previous else 0.
    cert['best_fixed_rank']=min(raw_rank[k] for k in FIXED)
    cert['best_fitted_rank']=min(v for k,v in raw_rank.items() if k not in FIXED)
    learn['best_fixed_advantage']=max(0.,selected_rank-min(raw_rank[k] for k in FIXED))
    learn['best_fitted_advantage']=max(0.,selected_rank-min(v for k,v in raw_rank.items() if k not in FIXED))
    cost={**cert,**{'learn_'+k:v for k,v in learn.items() if k not in ctx}}
    for f in (base,cert,learn,cost):
        if not all(np.isfinite(v) for v in f.values()):raise AssertionError('Nonfinite feature')
    return dict(base=base,certificate=cert,learning=learn,cost=cost,ranks=raw_rank)

def make_episodes(seed,protocol):
    """Independent 256-label historical p0 bank. Truth returned to harness only."""
    cfg=protocol['sentinel'];offset=protocol['offset']
    for oi,operator in enumerate(cfg['operators']):
        A,p0_truth,worlds=old8.worlds(cfg,operator);E,B=A.shape;law_n=cfg['historical_per_class'][0]
        rng=np.random.default_rng(offset+seed+oi*100000+law_n)
        law=np.stack([rng.multinomial(law_n,A[:,y]) for y in range(B)],axis=1)
        prng=np.random.default_rng(offset+seed+oi*100000+910003)
        p0=normalize(prng.multinomial(protocol['estimated_p0_labels'],p0_truth)+cfg['smoothing'])
        for scenario,truth in worlds.items():
            code=0 if scenario=='stable' else 1
            poolseed=offset+seed+oi*1000000+law_n*20+code*30000000
            current=old8.draw_observations(truth,max(protocol['budgets']),poolseed+111)
            erng=np.random.default_rng(poolseed+333)
            events=erng.choice(E,size=cfg['event_budgets'][0],p=truth.sum(1)/truth.sum())
            counts=np.bincount(events,minlength=E);unsup=fast_unsupervised(law,p0,counts,cfg)
            yield operator,scenario,truth,current,law,p0,counts,unsup

def trace_features(n,result,previous=None):
    outputs,decisions,pool=result
    return feature_state(n,outputs,decisions,pool,previous)

def build_case(seed,block,operator,scenario,truth,current,law,p0,counts,unsup,protocol):
    states={};previous=None;audits=[];cfg=protocol['sentinel']
    for n in protocol['budgets']:
        outputs,decisions,pool=decide(law,p0,counts,current[:n],cfg,unsup)
        feature=feature_state(n,outputs,decisions,pool,previous);previous=feature
        risks={name:expected_loss(item['joint'],truth) for name,item in pool.items()}
        risks['baseline']=expected_loss(outputs['mature_baseline'],truth)
        d=decisions[ARM]
        states[str(n)]=dict(features=feature,selected=d['selected'],adopted=d['adopted'],
            risk=expected_loss(outputs[ARM],truth),candidate_risks=risks,
            supervised_risk=expected_loss(outputs['supervised_all'],truth),
            forecast_sha256=old8.forecast_hash(outputs[ARM]))
        for b in d['bounds']:
            true_diff=float(np.sum(truth*pool[b['candidate']]['difference']))
            audits.append(dict(seed=seed,operator=operator,scenario=scenario,budget=n,
                candidate=b['candidate'],upper=b['upper'],true_difference=true_diff,
                covers=b['upper'] is None or true_diff<=b['upper']+1e-10,
                audit_labels=b['audit_labels'],fit_labels=b['fit_labels'],audit_scope=b['audit_scope'],
                per_candidate_delta=b['per_candidate_delta']))
    case=dict(seed=seed,training_block=block,operator=operator,scenario=scenario,states=states,
              baseline_risk=states['0']['candidate_risks']['baseline'])
    return case,audits

def score(model,features,n,cap,delay,stage,protocol):
    if model['kind']=='refit_v9':
        return predict(model['net'],features['base']),dict()
    cert=predict(model['certificate'],features['certificate'])
    learning=predict(model['learning'],features['learning'])
    extra=float(np.clip(predict(model['labels'],features['cost']),
            protocol['budgets'][stage+1]-n,cap-n))
    # The service target is extra_batches * (baseline risk - terminal risk).
    # Multiply by delay only here; current elapsed time is known and exact.
    service=predict(model['service'],features['cost'])
    remaining=max(0.,1-stage*delay/protocol['horizon'])
    net=remaining*(cert+learning)-delay*service/protocol['horizon']-protocol['price']*extra/protocol['horizon']
    return net,dict(predicted_certificate_gain=cert,predicted_learning_gain=learning,
        predicted_extra_labels=extra,predicted_service_regret=service)

def stop_index(case,allowed,start,models,delay,protocol):
    i=start
    while i<len(allowed)-1:
        n=allowed[i];gain,_=score(models[str(n)],case['states'][str(n)]['features'],n,allowed[-1],delay,i,protocol)
        if gain<=0:break
        i+=1
    return i

def train(cases,protocol,kind='separated',penalty=50.):
    models={};rows=[]
    for cap in protocol['caps']:
      allowed=[n for n in protocol['budgets'] if n<=cap];cm={}
      for delay in protocol['delays']:
        dm={}
        for stage in reversed(range(len(allowed)-1)):
            n=allowed[stage];features=[];targets={k:[] for k in ('certificate','learning','labels','service','net')}
            for case in cases:
                if case['training_block']!=stage:continue
                j=stop_index(case,allowed,stage+1,dm,delay,protocol);m=allowed[j]
                now=case['states'][str(n)];later=case['states'][str(m)];name=later['selected']
                cert=now['risk']-now['candidate_risks'][name]
                learning=now['candidate_risks'][name]-later['risk']
                if name in FIXED or name=='baseline':
                    if abs(learning)>1e-12:raise AssertionError('Fixed asset changed across look')
                service=(j-stage)*(case['baseline_risk']-later['risk'])
                net=(1-stage*delay/protocol['horizon'])*(cert+learning)-delay*service/protocol['horizon']-protocol['price']*(m-n)/protocol['horizon']
                features.append(now['features'])
                for k,v in dict(certificate=cert,learning=learning,labels=m-n,service=service,net=net).items():targets[k].append(v)
                rows.append(dict(kind=kind,penalty=penalty,seed=case['seed'],operator=case['operator'],scenario=case['scenario'],
                    training_block=stage,cap=cap,delay=delay,current_budget=n,rollout_budget=m,rollout_candidate=name,
                    certificate_target=cert,learning_target=learning,extra_labels=m-n,service_target=service,net_target=net,
                    privileged_truth_targets=True,truth_features=False))
            if kind=='refit_v9':
                dm[str(n)]=dict(kind=kind,net=fit_ridge([f['base'] for f in features],targets['net'],penalty))
            else:
                dm[str(n)]=dict(kind=kind,certificate=fit_ridge([f['certificate'] for f in features],targets['certificate'],penalty),
                    learning=fit_ridge([f['learning'] for f in features],targets['learning'],penalty),
                    labels=fit_ridge([f['cost'] for f in features],targets['labels'],penalty),
                    service=fit_ridge([f['cost'] for f in features],targets['service'],penalty))
        cm[str(delay)]=dm
      models[str(cap)]=cm
    return models,rows

def run_policy(provider,decider,protocol,cap,delay,models,kind='separated'):
    allowed=[n for n in protocol['budgets'] if n<=cap];previous=None;trace=[]
    for i,n in enumerate(allowed):
        prefix=provider(n);outputs,decisions,pool=decider(prefix)
        features=feature_state(n,outputs,decisions,pool,previous);previous=features
        if i==len(allowed)-1:gain=None;parts={}
        elif kind=='v9_frozen_transfer':
            gain=predict(models[str(cap)][str(n)],features['base']);parts={}
        else:gain,parts=score(models[str(cap)][str(delay)][str(n)],features,n,cap,delay,i,protocol)
        buy=gain is not None and gain>0
        trace.append(dict(requested_labels=n,elapsed=i*delay,selected=decisions[ARM]['selected'],
            certified=decisions[ARM]['adopted'],predicted_net_gain=gain,buy_next=buy,**parts,
            feature_sha256=hashlib.sha256(json.dumps(features,sort_keys=True).encode()).hexdigest()))
        if not buy:return n,i,outputs[ARM],decisions[ARM],trace
    raise AssertionError('Missing terminal action')

def objective(risk,base,n,batches,delay,protocol):
    wait=min(protocol['horizon'],batches*delay)
    episode=(wait*base+(protocol['horizon']-wait)*risk)/protocol['horizon']
    return episode+protocol['price']*n/protocol['horizon'],episode

def case_score(cases,models,protocol,kind):
    rows=[]
    for case in cases:
      for cap in protocol['caps']:
        allowed=[n for n in protocol['budgets'] if n<=cap]
        for delay in protocol['delays']:
            j=stop_index(case,allowed,0,models[str(cap)][str(delay)],delay,protocol);n=allowed[j]
            state=case['states'][str(n)]
            cost,episode=objective(state['risk'],case['baseline_risk'],n,j,delay,protocol)
            rows.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],cap=cap,delay=delay,
                kind=kind,objective=cost,risk=state['risk'],labels=n,selected=state['selected']))
    return rows
