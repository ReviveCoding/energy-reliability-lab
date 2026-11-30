from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from signal_v9 import old8,normalize,decide,fast_unsupervised,expected_loss,dump,digest
import numpy as np

ARM='independent_betting'
CANDIDATES=('baseline','spectral','supervised_fit','current_shrink_0.25','current_shrink_0.5',
    'current_shrink_0.75','current_prior_fit','p0_only','current_marginal_fit')

def observable_features(n,outputs,decisions,pool):
    """No truth, world identity, future prefix, or oracle loss is accepted."""
    d=decisions[ARM];by={b['candidate']:b for b in d['bounds']}
    rank=np.array([b['ranking_empirical_difference'] for b in d['bounds']])
    upper=np.array([b['upper'] if b['upper'] is not None else 0. for b in d['bounds']])
    ranks=np.sort(rank);q0=normalize(outputs['mature_baseline']);r=outputs['mature_baseline'].sum(1)
    selected=by.get(d['selected'])
    f={'log_labels':float(np.log1p(n)/np.log(2049)),
       'eligible_fraction':len(d['eligible_candidates'])/8.,
       'selected_upper':float(d['upper']),
       'selected_rank':float(selected['ranking_empirical_difference']) if selected else 0.,
       'min_rank':float(ranks[0]),'second_rank':float(ranks[1]),'rank_gap':float(ranks[1]-ranks[0]),
       'min_upper':float(upper.min()),'mean_support_range':float(np.mean([b['full_range'] for b in d['bounds']])),
       'baseline_conditional_entropy':-float(np.sum(r[:,None]*q0*np.log(q0))),
       'event_entropy':-float(np.sum(r*np.log(r))),
       'baseline_conditional_variation':float(np.mean(np.var(q0,axis=0)))}
    for name in ('p0_only','spectral','supervised_fit'):
        f[name+'_upper']=float(by[name]['upper']) if by[name]['upper'] is not None else 0.
        f[name+'_rank']=float(by[name]['ranking_empirical_difference'])
    for name in CANDIDATES:f['selected_'+name]=float(d['selected']==name)
    if not all(np.isfinite(x) for x in f.values()):raise AssertionError('Nonfinite observable feature')
    return f

def fit_ridge(records,targets,penalty):
    names=sorted(records[0]);X=np.array([[r[k] for k in names] for r in records]);y=np.asarray(targets,float)
    mean=X.mean(0);scale=X.std(0);scale=np.where(scale>1e-10,scale,1.)
    Z=np.column_stack((np.ones(len(X)),(X-mean)/scale))
    regularizer=np.diag([0.]+[penalty]*X.shape[1])
    coef=np.linalg.solve(Z.T@Z+regularizer,Z.T@y)
    return dict(feature_names=names,mean=mean.tolist(),scale=scale.tolist(),coef=coef.tolist(),
                penalty=penalty,training_rows=len(y),target_mean=float(y.mean()),target_sd=float(y.std(ddof=1)))

def predict(model,features):
    x=np.array([features[k] for k in model['feature_names']])
    return float(np.r_[1.,(x-np.asarray(model['mean']))/np.asarray(model['scale'])]@np.asarray(model['coef']))

def development_case(seed,operator,cfg,protocol):
    oi=cfg['operators'].index(operator);offset=protocol['offset'];A,p0,worlds=old8.worlds(cfg,operator);E,B=A.shape
    law_n=cfg['historical_per_class'][0];rng=np.random.default_rng(offset+seed+oi*100000+law_n)
    law=np.stack([rng.multinomial(law_n,A[:,y]) for y in range(B)],axis=1)
    for scenario,truth in worlds.items():
        code=0 if scenario=='stable' else 1;poolseed=offset+seed+oi*1000000+law_n*20+code*30000000
        current=old8.draw_observations(truth,max(cfg['current_label_budgets']),poolseed+111)
        event_rng=np.random.default_rng(poolseed+333);events=event_rng.choice(E,size=cfg['event_budgets'][0],p=truth.sum(1)/truth.sum())
        counts=np.bincount(events,minlength=E);unsup=fast_unsupervised(law,p0,counts,cfg)
        yield scenario,truth,current,law,p0,counts,unsup

def train(dev_cases,protocol):
    """Backward policy fitting with seed-disjoint training blocks by stage.

    At stage i, force acquisition of the next batch, then roll out the already
    fixed later-stage policy on independent cases. Simulation truth supplies the
    regression response only. It never enters a feature or deployed decision.
    """
    budgets=protocol['budgets'];models={};training_rows=[]
    for cap in protocol['caps']:
        allowed=[n for n in budgets if n<=cap];capmodels={}
        for stage in reversed(range(len(allowed)-1)):
            n=allowed[stage];records=[];targets=[]
            for case in dev_cases:
                if case['training_block']!=stage:continue
                j=stage+1
                while j<len(allowed)-1 and predict(capmodels[str(allowed[j])],case['features'][str(allowed[j])])>0:
                    j+=1
                stopn=allowed[j]
                target=case['risk'][str(n)]-case['risk'][str(stopn)]-protocol['price']*(stopn-n)/protocol['horizon']
                records.append(case['features'][str(n)]);targets.append(target)
                training_rows.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],
                    training_block=case['training_block'],cap=cap,current_budget=n,forced_next_budget=allowed[stage+1],
                    rollout_stop_budget=stopn,privileged_simulation_target=target,
                    target_uses_simulation_truth=True,features_use_truth=False))
            capmodels[str(n)]=fit_ridge(records,targets,protocol['ridge_penalty'])
        models[str(cap)]=capmodels
    return models,training_rows

def run_cost_policy(provider,decider,budgets,cap,models):
    allowed=[n for n in budgets if n<=cap];trace=[]
    for i,n in enumerate(allowed):
        prefix=provider(n);outputs,decisions,pool=decider(prefix)
        f=observable_features(n,outputs,decisions,pool)
        gain=None if i==len(allowed)-1 else predict(models[str(cap)][str(n)],f)
        buy_next=gain is not None and gain>0
        trace.append(dict(requested_labels=n,selected_candidate=decisions[ARM]['selected'],
            certified=decisions[ARM]['adopted'],predicted_net_continuation_gain=gain,buy_next=buy_next,
            feature_values=f))
        if not buy_next:return n,outputs[ARM].copy(),decisions[ARM],trace
    raise AssertionError('No terminal budget')
