"""Same frozen candidate forecasts, different temporal selection rules."""
from __future__ import annotations
import numpy as np
from common import old,market3,packaged,load_module,LAB
market4=load_module('market_v4_readonly_v5',LAB/'v4/market_signal/market.py')
native,risk,mixture,fit_gamma=market4.native,market4.risk,market4.mixture,market4.fit_gamma


def oof_splits(select,cfg):
    select=np.asarray(select,int);cuts=[int(len(select)*f) for f in cfg['oof_fraction_cuts']];purge=cfg['horizon_purge']
    folds=[]
    for a,b in zip(cuts[:-1],cuts[1:]):
        fit=select[:a-purge];validation=select[a:b]
        if len(fit)<2 or not len(validation):raise ValueError('Insufficient temporal selection observations')
        if fit[-1]+purge>=validation[0]:raise AssertionError('Overlapping response horizons')
        folds.append((fit,validation))
    return folds


def clipped(pred,objective):
    return np.maximum(0,pred) if objective=='Wh_mae' else pred


def choose_direction(B,directions,state,y,select,base,cfg,objective,rule):
    """Only candidate-selection labels are read; the final gate is not an input."""
    folds=oof_splits(select,cfg);w=cfg['path_probabilities'];hold=np.concatenate([b for _,b in folds]);scores=[];inner=[]
    residual_scale=np.sqrt(float(np.asarray(w)@np.square(y[base]-B[:,base]).mean(1)))
    for d in directions:
        if rule=='full_step_all':score=risk(clipped(B[:,select]+d[:,select],objective),y[select],w,objective);logs=[]
        elif rule=='full_step_oof':score=risk(clipped(B[:,hold]+d[:,hold],objective),y[hold],w,objective);logs=[]
        elif rule=='normalized_oof':
            scale=np.sqrt(float(np.asarray(w)@np.square(d[:,hold]).mean(1)))
            factor=residual_scale/max(scale,1e-15) if scale>1e-15 else 0.
            score=risk(clipped(B[:,hold]+factor*d[:,hold],objective),y[hold],w,objective);logs=[dict(ranking_scale=factor)]
        elif rule=='shrink_profile_oof':
            losses=[];logs=[]
            for fit,val in folds:
                gamma=fit_gamma(B,d,state,y,fit,cfg,objective)
                p=clipped(B[:,val]+gamma[state[:,val]]*d[:,val],objective)
                losses.append((len(val),risk(p,y[val],w,objective)))
                logs.append(dict(fit_count=len(fit),fit_max=int(fit[-1]),validation_min=int(val[0]),validation_count=len(val),gamma=gamma.tolist()))
            score=sum(n*x for n,x in losses)/sum(n for n,_ in losses)
        else:raise ValueError(rule)
        scores.append(score);inner.append(logs)
    j=int(np.argmin(scores))
    return j,dict(scores=scores,selected=j,inner=inner,evaluation_origins=len(select) if rule=='full_step_all' else len(hold),available_selection_origins=len(select))


def run_market(cfg,seeds,offset,csv_path):
    rows=[];details=[];costs=[];real=old.empirical_market(csv_path,cfg) if csv_path else None
    for dataset in (['synthetic','uci_appliances'] if real is not None else ['synthetic']):
      for seed in seeds:
        data=old.synthetic_market(offset+seed,cfg) if dataset=='synthetic' else real
        tr,dev,te=[data[k] for k in ('train','dev','test')];cut1=int(.3*len(dev));cut2=int(.65*len(dev));purge=cfg['horizon_purge']
        base,select,gate=dev[:cut1-purge],dev[cut1:cut2-purge],dev[cut2:]
        assert data['origins'][base[-1]]+purge<data['origins'][select[0]]
        assert data['origins'][select[-1]]+purge<data['origins'][gate[0]]
        X,Y=data['X'],data['Y'];state=market3.state_of(X);w=cfg['path_probabilities']
        net=old.TinySharedNetwork(X.shape[-1],cfg['hidden_units'],offset+10000+seed)
        rng=np.random.default_rng(offset+20000+seed);checkpoints={};preds={}
        for step in range(1,max(cfg['warmup_checkpoints'])+1):
            ix=rng.choice(tr,cfg['batch_size'],replace=True);paths=rng.choice(4,len(ix),p=w)
            net.step(X[paths,ix],Y[ix],old.ARMS['none'],cfg['learning_rate'],cfg['weight_decay'])
            if step in cfg['warmup_checkpoints']:checkpoints[step]=net.copy();preds[step]=market3.predict(net,data)
        design=np.concatenate([np.column_stack((v[tr],np.ones(len(tr))))*np.sqrt(p) for v,p in zip(X,w)])
        target=np.concatenate([Y[tr,0]*np.sqrt(p) for p in w]);ridges={}
        for penalty in cfg['ridge_penalties']:
            beta=np.linalg.solve(design.T@design+penalty*np.eye(design.shape[1]),design.T@target)
            ridges[penalty]=np.stack([np.column_stack((v,np.ones(len(v))))@beta for v in X])
        for objective in (['mse','Wh_mae'] if data['native'] is not None else ['mse']):
            trans=(lambda p:native(p,data)) if objective=='Wh_mae' else (lambda p:p)
            yy=data['native'] if objective=='Wh_mae' else Y[:,0]
            choices={s:risk(trans(p)[:,base],yy[base],w,objective) for s,p in preds.items()};step=min(choices,key=choices.get)
            oldstep=min([s for s in choices if s<=12800],key=choices.get)
            penalty=min(ridges,key=lambda a:risk(trans(ridges[a])[:,base],yy[base],w,objective));rr=trans(ridges[penalty]);nn=trans(preds[step])
            B,alpha=mixture(nn,rr,yy,base,w,objective);Bprev,_=mixture(trans(preds[oldstep]),rr,yy,base,w,objective)
            profiles={s:mixture(trans(p),rr,yy,base,w,objective) for s,p in preds.items()}
            aligned_step=min(profiles,key=lambda s:risk(profiles[s][0][:,base],yy[base],w,objective))
            B_aligned,aligned_alpha=profiles[aligned_step]
            shuffled={**data,'Y':Y.copy()};perm=np.random.default_rng(offset+30000+seed).permutation(tr);shuffled['Y'][tr,1:]=Y[perm,1:]
            families={'noaux':[],'aux':[],'shuffled':[]};H=np.column_stack((np.tanh(X[0,tr]@checkpoints[step].W+checkpoints[step].b),np.ones(len(tr))))
            starts={}
            for family in families:
                fitdata=shuffled if family=='shuffled' else data;start=checkpoints[step].copy()
                beta=np.linalg.solve(H.T@H+.1*np.eye(H.shape[1]),H.T@fitdata['Y'][tr,1:])
                start.V[:,1:],start.c[1:]=beta[:-1],beta[-1];starts[family]=start
            for j,arm in enumerate(('A','B','AB')):
                stream=offset+40000+100*seed+j
                for family in families:
                    weights=old.ARMS['none' if family=='noaux' else arm].copy();weights[1:]*=cfg['auxiliary_loss_weight']
                    trained=market4.train_pair(starts[family],shuffled if family=='shuffled' else data,cfg,stream,weights)
                    families[family].append(trans(market3.predict(trained,data)))
            directions={'paired_aux':[a-b for a,b in zip(families['aux'],families['noaux'])],
                        'paired_shuffled':[a-b for a,b in zip(families['shuffled'],families['noaux'])],
                        'absolute_aux':[a-B for a in families['aux']],
                        'absolute_noaux':[a-B for a in families['noaux']],
                        'absolute_shuffled':[a-B for a in families['shuffled']]}
            methods={'full_X_ridge':(rr,{},1),'global_mixture_cap12800':(Bprev,{},2),'global_mixture_cap51200':(B,{},2),
                     'profile_aligned_anchor':(B_aligned,{},2)};selection={}
            for family,ds in directions.items():
                for rule in ('full_step_all','full_step_oof','normalized_oof','shrink_profile_oof'):
                    j,log=choose_direction(B,ds,state,yy,select,base,cfg,objective,rule);d=ds[j]
                    gamma=fit_gamma(B,d,state,yy,gate,cfg,objective);prediction=clipped(B+gamma[state]*d,objective)
                    name=family+'__'+rule;methods[name]=(prediction,dict(gamma=gamma.tolist(),candidate=j,family=family,selector=rule),4 if family.startswith('paired') else 3)
                    selection[name]=dict(**log,final_gamma=gamma.tolist(),gate_count=len(gate),gate_min=int(gate[0]))
            basepath=((B[:,te]-yy[te])**2 if objective=='mse' else abs(B[:,te]-yy[te])).mean(1)
            for method,(pred,info,nmodels) in methods.items():
                if objective=='Wh_mae':wh=pred;standard=(np.log1p(pred)-data['target_mean'][0])/data['target_scale'][0]
                else:standard=pred;wh=native(pred,data) if data['native'] is not None else None
                loss=((pred[:,te]-yy[te])**2 if objective=='mse' else abs(pred[:,te]-yy[te])).mean(1);gamma=np.asarray(info.get('gamma',[0.,0.,0.]));corrected='family' in info
                family=info.get('family','baseline');rule=info.get('selector','baseline')
                rows.append(dict(dataset=dataset,objective=objective,seed=seed,method=method,family=family,selector=rule,
                    primary_loss=float(np.asarray(w)@loss),weighted_mse=float(np.asarray(w)@np.square(standard[:,te]-Y[te,0]).mean(1)),
                    weighted_mae_Wh=float(np.asarray(w)@abs(wh[:,te]-data['native'][te]).mean(1)) if wh is not None else None,
                    worst_relative_regression=float(np.max(loss/basepath-1)),any_path_regression_over_1pct=int(np.any(loss>1.01*basepath)),
                    activation_rate=float(np.asarray(w)@(gamma[state[:,te]]>0).mean(1)) if corrected else None,
                    gamma_fresh=float(gamma[0]) if corrected else None,gamma_delayed=float(gamma[1]) if corrected else None,gamma_unavailable=float(gamma[2]) if corrected else None,
                    selected_candidate=info.get('candidate',-1),selected_updates=oldstep if method=='global_mixture_cap12800' else aligned_step if method=='profile_aligned_anchor' else step,
                    inference_models=nmodels,candidate_count=3 if corrected else 0,logical_continuation_updates=(6 if family.startswith('paired') else 3)*cfg['candidate_steps'] if corrected else 0,
                    warmup_pool_updates=max(cfg['warmup_checkpoints']),primary_training_labels=len(tr),auxiliary_labels=len(tr) if corrected and family not in ('absolute_noaux',) else 0,
                    base_selection_labels=len(base),candidate_selection_labels=len(select) if corrected else 0,gamma_labels=len(gate) if corrected else 0,
                    inner_gamma_fits=6 if rule=='shrink_profile_oof' else 0,final_gate_candidate_count=1 if corrected else 0))
            details.append(dict(dataset=dataset,objective=objective,seed=seed,curve=choices,selected_updates=step,aligned_selected_updates=aligned_step,
                ridge_penalty=penalty,mixture_alpha=alpha,aligned_alpha=aligned_alpha,selection=selection,
                shuffled_initializer='permuted auxiliary targets, independently from informative initialization',
                holdout='fresh synthetic seed' if dataset=='synthetic' else 'reused UCI one-house holdout exploratory'))
            costs.append(dict(dataset=dataset,objective=objective,seed=seed,executed_shared_warmup_updates=max(cfg['warmup_checkpoints']) if objective=='mse' else 0,
                executed_continuation_updates=9*cfg['candidate_steps'],ridge_solves=len(cfg['ridge_penalties']),auxiliary_initializer_solves=3,
                source_families=3,candidates_per_family=3,selector_forecast_refits=0,final_test_selection_reads=0))
        print(f'market v5 {dataset} seed={seed} done',flush=True)
    refs=['global_mixture_cap12800','global_mixture_cap51200']+[f+'__full_step_oof' for f in ('absolute_aux','absolute_noaux','absolute_shuffled','paired_aux','paired_shuffled')]+['absolute_noaux__shrink_profile_oof','paired_shuffled__shrink_profile_oof']
    return packaged(rows,['dataset','objective'],refs,['primary_loss','weighted_mse','weighted_mae_Wh','worst_relative_regression','activation_rate'],decisions=details,costs=costs)
