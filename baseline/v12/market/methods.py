"""Chronological residual-data reallocation and capacity-matched target control."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys, importlib.util, hashlib, time
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('market_v11_frozen_v12',ROOT/'v11/market/methods.py')
old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
v9,v10,legacy=old.v9,old.v10,old.legacy
weighted_risk=old.weighted_risk
STRATEGIES=('endpoint','global','recent_guard')

def digest(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str((a.shape,str(a.dtype))).encode()+a.tobytes()).hexdigest()

def conservative_scale(base,endpoint,y,index,cfg,recent=False):
    """Outcome differences on a held-out final gate; no confidence guarantee."""
    w=np.asarray(cfg['path_probabilities'])[:,None];rows=[]
    for scale in (0.,.25,.5,.75,1.):
        difference=np.sum(w*(abs(base[:,index]+scale*(endpoint[:,index]-base[:,index])-y[index])-abs(base[:,index]-y[index])),axis=0)
        scores=[]
        for part in ([difference,difference[len(difference)//2:]] if recent else [difference]):
            blocks=np.array([part[j:j+48].mean() for j in range(0,len(part),48)])
            se=float(blocks.std(ddof=1)/np.sqrt(len(blocks))) if len(blocks)>1 else 0.
            scores.append(float(part.mean()+1.28*se))
        rows.append(dict(scale=scale,mean_difference=float(difference.mean()),whole_score=scores[0],recent_score=scores[-1],score=max(scores)))
    chosen=min(rows,key=lambda r:(r['score'],r['scale']))['scale']
    return chosen,rows

def study(data,cfg,seed,offset,bank=None):
    start=time.perf_counter()
    original,bank,y,state,meta,oldlogs,oldmodels=old.study(data,cfg,seed,offset,dict(leaves=3,iterations=64,weekly=False),bank)
    old_seconds=time.perf_counter()-start
    rr,yy,pool,j,selection=v9.direction_bank(data,bank,cfg,'Wh_mae')
    np.testing.assert_array_equal(y,yy)
    direction=pool[j]['direction'];early=original['legacy_early']
    stages=old.split_stage(data,bank,cfg)
    fit=np.concatenate([stages['residual'],stages['router']]);gate=stages['final_gate']
    assert data['origins'][fit[-1]]+cfg['horizon_purge']<data['origins'][gate[0]]
    z=old.design(data,early,rr,direction,state,False)
    x=old.flatten(z,fit);sw=np.repeat(np.asarray(cfg['path_probabilities']),len(fit))
    raw=np.broadcast_to(y[fit],(4,len(fit))).reshape(-1)
    residual_target=raw-early[:,fit].reshape(-1)
    np.testing.assert_allclose(residual_target+early[:,fit].reshape(-1),raw,atol=1e-10)
    predictions={'legacy_full':original['legacy_full'],'legacy_early':early,
                 'v11_endpoint':original['residual_full'],'v11_input':original['residual_input']}
    models={};timing={};logs=[];same_info={}
    for representation,target in [('residual',residual_target),('direct',raw)]:
        model=old.hgb(3,64);t=time.perf_counter();model.fit(x,target,sample_weight=sw)
        timing[representation+'_fit_seconds']=time.perf_counter()-t
        t=time.perf_counter();prediction=model.predict(z.reshape(-1,z.shape[-1])).reshape(4,-1)
        endpoint=np.maximum(0.,prediction+(early if representation=='residual' else 0.))
        timing[representation+'_prediction_seconds']=time.perf_counter()-t
        models[representation]=model
        same_info[representation]=dict(feature_sha256=digest(x),fit_index_sha256=digest(fit),sample_weight_sha256=digest(sw),target_sha256=digest(target),rows=len(x),origins=len(fit),features=x.shape[1],parameters=model.get_params())
        predictions[representation+'_endpoint']=endpoint
        for strategy in ('global','recent_guard'):
            scale,records=conservative_scale(early,endpoint,y,gate,cfg,strategy=='recent_guard')
            predictions[representation+'_'+strategy]=early+scale*(endpoint-early)
            logs.extend(dict(representation=representation,strategy=strategy,selected_scale=scale,**r) for r in records)
    metadata=dict(original_v11=meta,original_v11_study_seconds=old_seconds,new_model_timing=timing,
        expanded_fit_origins=len(fit),v11_residual_fit_origins=len(stages['residual']),final_gate_origins=len(gate),
        expanded_fit_origin_range=[int(data['origins'][fit[0]]),int(data['origins'][fit[-1]])],
        final_gate_origin_range=[int(data['origins'][gate[0]]),int(data['origins'][gate[-1]])],
        matched_information=same_info,raw_target_identity_verified=True,
        frozen_upstream_unchanged=True,full_legacy_preserved=True,test_labels_for_tuning=0,
        deployed_additional_models=1,deployed_residual_trees=64,v11_additional_models=2,
        scope='same upstream features, labels, time partitions, weights and HGB hyperparameters; target offset is the intended difference',
        study_seconds=time.perf_counter()-start)
    return predictions,bank,y,state,metadata,logs,dict(new=models,v11=oldmodels)
