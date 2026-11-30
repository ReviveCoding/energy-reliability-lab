"""Chronologically held-out median residuals and an input-dependent mixture.

The original full-development legacy is retained. A separately frozen early
legacy supplies honest residuals; it is not silently replaced by the later fit.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys, importlib.util, time
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
ROOT=Path(__file__).resolve().parents[2]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m
v10=load('market_v10_frozen_for_v11',ROOT/'v10/market/methods.py')
v9,legacy=v10.v9,v10.legacy

def split_stage(data,bank,cfg):
    ix=bank['gate'];p=cfg['horizon_purge'];a=int(.45*len(ix));b=int(.75*len(ix))
    result={'residual':ix[:a-p],'router':ix[a:b-p],'final_gate':ix[b:]}
    previous=bank['select']
    for current in result.values():
        assert len(current)>p
        assert data['origins'][previous[-1]]+p<data['origins'][current[0]]
        previous=current
    assert data['origins'][previous[-1]]+p<data['origins'][bank['test'][0]]
    return result

def weekly_features(data):
    origins=data['origins'];want=origins-1008
    loc=np.searchsorted(origins,want);valid=(loc<len(origins))
    valid &= origins[np.minimum(loc,len(origins)-1)]==want
    z=data['X'][0,:,0];week=np.where(valid,z[np.minimum(loc,len(z)-1)],data['X'][0,:,2])
    # Every value is an old load feature, not an unavailable auxiliary sensor.
    return np.column_stack((week,week-data['X'][0,:,2],valid.astype(float)))

def design(data,early,rr,direction,state,weekly):
    parts=[data['X'],early[:,:,None],rr[:,:,None],direction[:,:,None]]
    if weekly:parts.append(np.broadcast_to(weekly_features(data),(4,len(data['origins']),3)))
    return np.concatenate(parts,axis=2)

def hgb(leaf,iterations,minleaf=128):
    return HistGradientBoostingRegressor(loss='quantile',quantile=.5,learning_rate=.05,max_iter=iterations,
        max_leaf_nodes=leaf,max_depth=3 if leaf>2 else 1,min_samples_leaf=minleaf,l2_regularization=1.,
        max_bins=127,early_stopping=False,random_state=11)

def flatten(x,index):return x[:,index].reshape(-1,x.shape[-1])

def weighted_risk(pred,y,index,w):return float(np.sum(np.asarray(w)[:,None]*abs(pred[:,index]-y[index]))/len(index))

def choose_constant(base,delta,y,index,weights,grid):
    risks=[weighted_risk(base+g*delta,y,index,weights) for g in grid]
    return float(grid[int(np.argmin(risks))])

def gate_scale(base,proposal,y,index,cfg):
    w=np.asarray(cfg['path_probabilities'])[:,None];rows=[]
    for g in [0.,.25,.5,.75,1.]:
        delta=np.sum(w*(abs(base[:,index]+g*(proposal[:,index]-base[:,index])-y[index])-abs(base[:,index]-y[index])),axis=0)
        block=np.array([delta[i:i+48].mean() for i in range(0,len(delta),48)])
        se=float(block.std(ddof=1)/np.sqrt(len(block))) if len(block)>1 else 0.
        rows.append(dict(scale=g,mean_difference=float(delta.mean()),block_se=se,score=float(delta.mean()+1.28*se)))
    selected=min(rows,key=lambda r:(r['score'],r['scale']))
    return selected['scale'],rows

def study(data,cfg,seed,offset,variant,bank=None):
    start=time.perf_counter()
    bank=v9.fit_bank(data,cfg,seed,offset) if bank is None else bank
    bank_seconds=time.perf_counter()-start
    rr,y,pool,j,selection=v9.direction_bank(data,bank,cfg,'Wh_mae');d=pool[j]['direction'];state=bank['state']
    # Full old gate: unchanged strong comparison, using all original gate rows.
    gg=legacy.fit_gamma(rr,d,state,y,bank['gate'],cfg,'Wh_mae')
    full=legacy.clipped(rr+gg[state]*d,'Wh_mae')
    # Frozen before every residual target, avoiding a later fitted predictor.
    ge=legacy.fit_gamma(rr,d,state,y,bank['select'],cfg,'Wh_mae')
    early=legacy.clipped(rr+ge[state]*d,'Wh_mae')
    stages=split_stage(data,bank,cfg);fit,route,gate=[stages[k] for k in ['residual','router','final_gate']]
    z=design(data,early,rr,d,state,variant['weekly']);weights=np.asarray(cfg['path_probabilities'])
    fitter=hgb(variant['leaves'],variant['iterations'])
    target=(y[fit]-early[:,fit]).reshape(-1)
    sw=np.repeat(weights,len(fit));fitter.fit(flatten(z,fit),target,sample_weight=sw)
    residual=fitter.predict(z.reshape(-1,z.shape[-1])).reshape(4,-1)
    endpoint=np.maximum(0.,early+residual);delta=endpoint-early
    constant=choose_constant(early,delta,y,route,weights,cfg['gamma_grid'])
    state_g=np.zeros(3)
    for s in range(3):
        risks=[]
        for g in cfg['gamma_grid']:
            loss=abs(early[:,route]+g*delta[:,route]-y[route]);mask=state[:,route]==s
            risks.append(float(np.sum(weights[:,None]*mask*loss)))
        state_g[s]=cfg['gamma_grid'][int(np.argmin(risks))]
    # |delta| weighted median regression for alpha in [0,1] equals the mixture
    # MAE up to an alpha-independent constant. No test label enters this fit.
    rz=np.concatenate((data['X'][:,:,:9],early[:,:,None],abs(delta)[:,:,None],np.eye(3)[state]),axis=2)
    route_delta=delta[:,route];nz=abs(route_delta)>1e-10
    alpha_target=np.zeros_like(route_delta)
    alpha_target[nz]=np.clip((np.broadcast_to(y[route],route_delta.shape)[nz]-early[:,route][nz])/route_delta[nz],0.,1.)
    rw=(weights[:,None]*abs(route_delta)).reshape(-1)
    router=hgb(2,64,256)
    if rw.sum()>1e-10:
        router.fit(flatten(rz,route),alpha_target.reshape(-1),sample_weight=rw)
        alpha=np.clip(router.predict(rz.reshape(-1,rz.shape[-1])).reshape(4,-1),0.,1.)
    else:alpha=np.zeros_like(early)
    proposals={'global':early+constant*delta,'state':early+state_g[state]*delta,'input':early+alpha*delta}
    methods={'legacy_full':full,'legacy_early':early,'residual_full':endpoint};gatelogs=[]
    for name,proposal in proposals.items():
        scale,logs=gate_scale(early,proposal,y,gate,cfg)
        methods['residual_'+name]=early+scale*(proposal-early)
        gatelogs.extend(dict(arm=name,selected_scale=scale,**r) for r in logs)
    for pred in methods.values():
        assert np.isfinite(pred).all() and np.min(pred)>=0
    # Diagnostics here use only the residual-fit partition, before routing.
    week=weekly_features(data)[:,1];er=(y[fit]-early[:,fit]);cc=[]
    for path in range(4):
        cc.append(float(np.corrcoef(er[path],week[fit])[0,1]))
    metadata=dict(selection=selection,legacy_full_gamma=gg.tolist(),early_gamma=ge.tolist(),
      stage_sizes={k:len(v) for k,v in stages.items()},stage_origin_ranges={k:[int(data['origins'][v[0]]),int(data['origins'][v[-1]])] for k,v in stages.items()},
      residual_weekly_difference_correlations=cc,constant_alpha=constant,state_alpha=state_g.tolist(),
      input_alpha_mean_by_path=alpha[:,bank['test']].mean(axis=1).tolist(),bank_seconds=bank_seconds,
      additional_candidate_seconds=time.perf_counter()-start-bank_seconds,
      residual_fit_predictions_from_frozen_earlier_model=True,rolling_refit_oof=False,test_labels_for_tuning=0,
      original_full_gate_baseline_preserved=True,source_feature_availability_preserved=True)
    return methods,bank,y,state,metadata,gatelogs,dict(residual=fitter,router=router)
