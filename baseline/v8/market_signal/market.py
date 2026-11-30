"""Preserved v6 candidates plus an actual ridge anchor and explicit null choice."""
from __future__ import annotations
import hashlib
import numpy as np
from common import old,market3,packaged,load_module,LAB
v5=load_module('market_v5_readonly_v8',LAB/'v5/market_signal/market.py')
native,risk,mixture,fit_gamma=v5.native,v5.risk,v5.mixture,v5.fit_gamma
choose_direction,clipped=v5.choose_direction,v5.clipped


def mae_gamma_exact(b,d,y,w):
    """Global minimizer on [0,1], including the zero-clipping breakpoints."""
    b,d,y,w=[np.asarray(x,float).reshape(-1) for x in (b,d,y,w)]
    if np.any(b<0) or np.any(y<0):raise ValueError('Native nonnegative response required')
    active=d!=0;b,d,y,w=[x[active] for x in (b,d,y,w)]
    if not len(d):return 0.
    roots=np.concatenate(((y-b)/d,-b/d));jumps=np.concatenate((2*w*abs(d),-w*abs(d)))
    valid=(roots>0)&(roots<1);roots,jumps=roots[valid],jumps[valid]
    points=np.unique(np.r_[0.,roots,1.]);increments=np.zeros(len(points));np.add.at(increments,np.searchsorted(points,roots),jumps)
    deriv=np.where(b>0,np.where(b==y,abs(d),d*np.sign(b-y)),np.where(y>0,-np.maximum(d,0),np.maximum(d,0)))
    initial=float(w@deriv);slopes=initial+np.cumsum(increments)[:-1]
    values=np.r_[float(w@abs(b-y)),float(w@abs(b-y))+np.cumsum(slopes*np.diff(points))]
    return float(points[np.argmin(values)])


def evaluation_oracle(B,d,state,y,test,weights,objective):
    """Uses held-out targets only after deployment decisions are frozen. Never a learner."""
    test=np.asarray(test,int);b=B[:,test];dd=d[:,test];ss=state[:,test];yy=np.broadcast_to(y[test],b.shape)
    ww=np.broadcast_to(np.asarray(weights)[:,None],b.shape);gammas=np.zeros(3)
    for s in range(3):
        hit=ss==s
        if not np.any(hit):continue
        if objective=='mse':
            den=float(np.sum(ww[hit]*dd[hit]**2));num=float(np.sum(ww[hit]*dd[hit]*(yy[hit]-b[hit])))
            gammas[s]=np.clip(num/den,0,1) if den>0 else 0.
        else:gammas[s]=mae_gamma_exact(b[hit],dd[hit],yy[hit],ww[hit])
    pred=clipped(b+gammas[ss]*dd,objective)
    return risk(pred,y[test],weights,objective),gammas


def ridge_candidate_pools(rr,checkpoint_predictions,anchor_predictions,all_directions):
    """No labels enter pool construction. Null remains the first tie-break candidate."""
    base=[dict(name='ridge_null',direction=np.zeros_like(rr),inference_models=1)]
    for step,pred in sorted(checkpoint_predictions.items()):
        base.append(dict(name=f'nn_checkpoint_{step}',direction=pred-rr,inference_models=2))
    for anchor,pred in anchor_predictions.items():
        base.append(dict(name=anchor+'_mixture',direction=pred-rr,inference_models=2))
    additions={name:[] for name in ('absolute_noaux','absolute_aux','paired_aux','absolute_shuffled','paired_shuffled')}
    for anchor,(B,directions) in all_directions.items():
        for family,ds in directions.items():
            for j,d in enumerate(ds):
                target=d if family.startswith('paired') else B+d-rr
                additions[family].append(dict(name=f'{anchor}_{family}_{j}',direction=target,
                    inference_models=3 if family.startswith('paired') else 2))
    noaux=base+additions['absolute_noaux']
    return {'ridge_base_pool':base,'ridge_noaux_pool':noaux,
        'ridge_aux_pool':noaux+additions['absolute_aux']+additions['paired_aux'],
        'ridge_shuffled_pool':noaux+additions['absolute_shuffled']+additions['paired_shuffled']}


def select_ridge_pool(rr,pool,state,y,select,base,gate,cfg,objective):
    ds=[item['direction'] for item in pool]
    j,log=choose_direction(rr,ds,state,y,select,base,cfg,objective,'shrink_profile_oof')
    gamma=fit_gamma(rr,ds[j],state,y,gate,cfg,objective)
    pred=clipped(rr+gamma[state]*ds[j],objective)
    models=pool[j]['inference_models'] if np.any(gamma>0) else 1
    return pred,j,gamma,models,dict(**log,candidate_names=[x['name'] for x in pool],
        final_gamma=gamma.tolist(),actual_fallback_is_ridge=True)


def objective_gamma(B,d,state,y,index,weights,objective,prior=None,prior_origins=0.):
    """One fixed direction, objective-aligned gamma and optional temporal prior.

    The prior is estimated on the earlier selection segment. Neither test targets
    nor final-gate labels are used to choose its strength. This is regularization,
    not a confidence bound. In native units the penalty has units Wh (MAE), or
    squared standardized response (MSE), matching the empirical loss.
    """
    index=np.asarray(index,int);b=B[:,index];dd=d[:,index];ss=state[:,index]
    yy=np.broadcast_to(y[index],b.shape);ww=np.broadcast_to(np.asarray(weights)[:,None],b.shape)
    prior=np.zeros(3) if prior is None else np.asarray(prior,float)
    gamma=np.zeros(3);logs=[]
    for s in range(3):
        hit=ss==s;bs,ds,ys,ws=[v[hit] for v in (b,dd,yy,ww)];mass=float(ws.sum())
        if mass<=0 or np.max(abs(ds),initial=0.)<=1e-15:
            logs.append(dict(state=s,effective_origins=mass,prior_gamma=float(prior[s]),penalty_coefficient=0.));continue
        scale=float(ws@(ds**2 if objective=='mse' else abs(ds))/mass)
        penalty=float(prior_origins*scale/mass)
        if objective=='mse':
            numerator=float(ws@(ds*(ys-bs))/mass)+penalty*prior[s]
            denominator=float(ws@(ds**2)/mass)+penalty
            g=float(np.clip(numerator/max(denominator,1e-30),0,1))
        elif penalty==0:
            g=mae_gamma_exact(bs,ds,ys,ws)
        else:
            # Every base-pool direction joins nonnegative native endpoints, so
            # clipping is inactive on [0,1] and the objective is convex.
            if min(bs.min(),(bs+ds).min()) < -1e-9:raise ValueError('MAE regularizer requires nonnegative segment endpoints')
            derivative=lambda x:float(ws@(ds*np.sign(bs+x*ds-ys))/mass+2*penalty*(x-prior[s]))
            if derivative(0.)>=0:g=0.
            elif derivative(1.)<=0:g=1.
            else:
                lo,hi=0.,1.
                for _ in range(70):
                    mid=(lo+hi)/2
                    if derivative(mid)<0:lo=mid
                    else:hi=mid
                g=(lo+hi)/2
        gamma[s]=g
        logs.append(dict(state=s,effective_origins=mass,prior_gamma=float(prior[s]),penalty_coefficient=penalty))
    return gamma,logs


def regularized_ridge_gate(rr,pool,selected,state,y,select,gate,cfg,objective,shrink):
    """Use the unchanged v7 selected direction; change only its final gamma fit."""
    d=pool[selected]['direction'];w=cfg['path_probabilities']
    prior,_=objective_gamma(rr,d,state,y,select,w,objective)
    gamma,log=objective_gamma(rr,d,state,y,gate,w,objective,prior,cfg['gate_prior_origins'] if shrink else 0.)
    pred=clipped(rr+gamma[state]*d,objective)
    models=pool[selected]['inference_models'] if np.any(gamma>0) else 1
    return pred,gamma,models,dict(selected=selected,prior_gamma=prior.tolist(),final_gamma=gamma.tolist(),
        prior_origins=cfg['gate_prior_origins'] if shrink else 0.,state_details=log,
        candidate_selection_unchanged=True,gate_has_no_test_access=True)


def run_market(cfg,seeds,offset,csv_path):
    rows=[];details=[];costs=[];diagnostics=[];factorial=[]
    real=old.empirical_market(csv_path,cfg) if csv_path else None
    families_order=('absolute_aux','absolute_noaux','absolute_shuffled','paired_aux','paired_shuffled')
    selectors=('full_step_oof','shrink_profile_oof')
    for dataset in (['synthetic','uci_appliances'] if real is not None else ['synthetic']):
      for seed in seeds:
        data=old.synthetic_market(offset+seed,cfg) if dataset=='synthetic' else real
        tr,dev,te=[data[k] for k in ('train','dev','test')];cut1=int(.3*len(dev));cut2=int(.65*len(dev));purge=cfg['horizon_purge']
        base,select,gate=dev[:cut1-purge],dev[cut1:cut2-purge],dev[cut2:]
        if data['origins'][base[-1]]+purge>=data['origins'][select[0]]:raise AssertionError('Base/select horizon overlap')
        if data['origins'][select[-1]]+purge>=data['origins'][gate[0]]:raise AssertionError('Select/gate horizon overlap')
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
            choices={s:risk(trans(p)[:,base],yy[base],w,objective) for s,p in preds.items()};oldstep=min(choices,key=choices.get)
            prevstep=min([s for s in choices if s<=12800],key=choices.get)
            penalty=min(ridges,key=lambda a:risk(trans(ridges[a])[:,base],yy[base],w,objective));rr=trans(ridges[penalty])
            profiles={s:mixture(trans(p),rr,yy,base,w,objective) for s,p in preds.items()}
            alignedstep=min(profiles,key=lambda s:risk(profiles[s][0][:,base],yy[base],w,objective))
            Bprev,_=mixture(trans(preds[prevstep]),rr,yy,base,w,objective)
            methods={'ridge':(rr,dict(anchor='shared'),1),'cap12800':(Bprev,dict(anchor='shared'),2)}
            shuffled={**data,'Y':Y.copy()};perm=np.random.default_rng(offset+30000+seed).permutation(tr);shuffled['Y'][tr,1:]=Y[perm,1:]
            selection={};anchor_info={};all_directions={}
            for anchor,step in [('old',oldstep),('aligned',alignedstep)]:
                B,alpha=profiles[step];methods[anchor+'_base']=(B,dict(anchor=anchor),2);anchor_info[anchor]=dict(step=step,mixture_alpha=alpha)
                families={'noaux':[],'aux':[],'shuffled':[]};H=np.column_stack((np.tanh(X[0,tr]@checkpoints[step].W+checkpoints[step].b),np.ones(len(tr))))
                starts={}
                for family in families:
                    fitdata=shuffled if family=='shuffled' else data;start=checkpoints[step].copy()
                    beta=np.linalg.solve(H.T@H+.1*np.eye(H.shape[1]),H.T@fitdata['Y'][tr,1:]);start.V[:,1:],start.c[1:]=beta[:-1],beta[-1];starts[family]=start
                for j,arm in enumerate(('A','B','AB')):
                    stream=offset+40000+100*seed+j
                    for family in families:
                        weights=old.ARMS['none' if family=='noaux' else arm].copy();weights[1:]*=cfg['auxiliary_loss_weight']
                        trained=v5.market4.train_pair(starts[family],shuffled if family=='shuffled' else data,cfg,stream,weights)
                        families[family].append(trans(market3.predict(trained,data)))
                directions={'paired_aux':[a-b for a,b in zip(families['aux'],families['noaux'])],
                    'paired_shuffled':[a-b for a,b in zip(families['shuffled'],families['noaux'])],
                    'absolute_aux':[a-B for a in families['aux']],'absolute_noaux':[a-B for a in families['noaux']],
                    'absolute_shuffled':[a-B for a in families['shuffled']]}
                all_directions[anchor]=(B,directions)
                for family in families_order:
                    for rule in selectors:
                        j,log=choose_direction(B,directions[family],state,yy,select,base,cfg,objective,rule);d=directions[family][j]
                        gamma=fit_gamma(B,d,state,yy,gate,cfg,objective);pred=clipped(B+gamma[state]*d,objective)
                        name=anchor+'__'+family+'__'+rule;methods[name]=(pred,dict(anchor=anchor,family=family,selector=rule,candidate=j,gamma=gamma),4 if family.startswith('paired') else 3)
                        selection[name]=dict(**log,final_gamma=gamma.tolist())
            # New methods use the same frozen NN/branch fits, with ridge as the
            # actual anchor. No final-gate fitted v6 forecast is reused as a selector input.
            ridge_pools=ridge_candidate_pools(rr,{s:trans(p) for s,p in preds.items()},
                {a:all_directions[a][0] for a in all_directions},all_directions)
            for name,pool in ridge_pools.items():
                pred,j,gamma,nmodels,log=select_ridge_pool(rr,pool,state,yy,select,base,gate,cfg,objective)
                methods[name]=(pred,dict(anchor='ridge',family='ridge_pool',selector='shrink_profile_oof',
                    candidate=j,candidate_name=pool[j]['name'],candidate_count=len(pool),gamma=gamma),nmodels)
                selection[name]=log
            for suffix,shrink in [('objective_erm',False),('temporal_shrink',True)]:
                name='ridge_base_'+suffix;pool=ridge_pools['ridge_base_pool'];j=selection['ridge_base_pool']['selected']
                pred,gamma,nmodels,log=regularized_ridge_gate(rr,pool,j,state,yy,select,gate,cfg,objective,shrink)
                methods[name]=(pred,dict(anchor='ridge',family='ridge_pool',selector='fixed_v7_direction_new_gamma',
                    source_pool='ridge_base_pool',candidate=j,candidate_name=pool[j]['name'],candidate_count=len(pool),gamma=gamma),nmodels)
                selection[name]=log
            # All deployable predictions and choices above are complete before test diagnostics.
            before={name:hashlib.sha256(np.ascontiguousarray(v[0]).tobytes()).hexdigest() for name,v in methods.items()}
            native_losses={}
            for name,(pred,info,nmodels) in methods.items():
                loss=risk(pred[:,te],yy[te],w,objective);native_losses[name]=loss;gamma=np.asarray(info.get('gamma',[0.,0.,0.]));corrected='family' in info
                pool_name=name if name in ridge_pools else info.get('source_pool')
                rows.append(dict(dataset=dataset,objective=objective,seed=seed,method=name,**{k:v for k,v in info.items() if k!='gamma'},
                    primary_loss=loss,inference_models=nmodels,activation_rate=float(np.asarray(w)@(gamma[state[:,te]]>0).mean(1)) if corrected else None,
                    gamma_fresh=float(gamma[0]) if corrected else None,gamma_delayed=float(gamma[1]) if corrected else None,gamma_unavailable=float(gamma[2]) if corrected else None,
                    primary_training_labels=len(tr),initializer_label_access=len(tr) if corrected and pool_name!='ridge_base_pool' else 0,
                    initializer_solves=({'ridge_base_pool':0,'ridge_noaux_pool':2,'ridge_aux_pool':4,'ridge_shuffled_pool':4}[pool_name] if pool_name else 3 if corrected else 0),
                    continuation_auxiliary_labels=len(tr) if corrected and info['family']!='absolute_noaux' and pool_name not in ('ridge_base_pool','ridge_noaux_pool') else 0,
                    logical_continuation_updates=({'ridge_base_pool':0,'ridge_noaux_pool':6,'ridge_aux_pool':12,'ridge_shuffled_pool':12}[pool_name] if pool_name else 6 if info.get('family','').startswith('paired') else 3 if corrected else 0)*cfg['candidate_steps'],
                    base_labels=len(base),candidate_labels=len(select) if corrected else 0,gate_labels=len(gate) if corrected else 0,
                    test_labels_for_decisions=0,evaluation_oracle=False))
            for anchor,(B,directions) in all_directions.items():
                base_loss=native_losses[anchor+'_base']
                for family in families_order:
                    oracle=[evaluation_oracle(B,d,state,yy,te,w,objective) for d in directions[family]]
                    best=int(np.argmin([q[0] for q in oracle]));best_loss=oracle[best][0]
                    for selector in selectors:
                        name=anchor+'__'+family+'__'+selector;j=selection[name]['selected'];selected_loss=oracle[j][0];deployed=native_losses[name]
                        gate_gap=deployed-selected_loss;selector_gap=selected_loss-best_loss
                        if min(gate_gap,selector_gap,base_loss-best_loss)<-1e-8:raise AssertionError('Oracle decomposition violated')
                        diagnostics.append(dict(dataset=dataset,objective=objective,seed=seed,anchor=anchor,family=family,selector=selector,
                            method=name,baseline_loss=base_loss,deployed_loss=deployed,selected_candidate=j,oracle_candidate=best,
                            oracle_selected_direction_loss=selected_loss,oracle_all_candidates_loss=best_loss,
                            candidate_headroom=base_loss-best_loss,selector_gap=selector_gap,gate_gap=gate_gap,
                            decomposition_error=abs(deployed-best_loss-gate_gap-selector_gap),evaluation_only=True,
                            oracle_gamma=oracle[best][1].tolist()))
                    full=lambda a:native_losses[a+'__'+family+'__full_step_oof'];prof=lambda a:native_losses[a+'__'+family+'__shrink_profile_oof']
                    if anchor=='old':factorial.append(dict(dataset=dataset,objective=objective,seed=seed,family=family,
                        aligned_minus_old_full=full('aligned')-full('old'),aligned_minus_old_profile=prof('aligned')-prof('old'),
                        profile_minus_full_old=prof('old')-full('old'),profile_minus_full_aligned=prof('aligned')-full('aligned'),
                        interaction=(prof('aligned')-full('aligned'))-(prof('old')-full('old'))))
            for name,pool in ridge_pools.items():
                oracle=[evaluation_oracle(rr,item['direction'],state,yy,te,w,objective) for item in pool]
                best=int(np.argmin([x[0] for x in oracle]));j=selection[name]['selected'];best_loss=oracle[best][0]
                selected_loss=oracle[j][0];deployed=native_losses[name];headroom=native_losses['ridge']-best_loss
                gate_gap=deployed-selected_loss;selector_gap=selected_loss-best_loss
                if min(headroom,gate_gap,selector_gap)<-1e-8:raise AssertionError('Ridge oracle/fallback class invalid')
                diagnostics.append(dict(dataset=dataset,objective=objective,seed=seed,anchor='ridge',family=name,
                    selector='shrink_profile_oof',method=name,baseline_loss=native_losses['ridge'],deployed_loss=deployed,
                    selected_candidate=j,oracle_candidate=best,oracle_selected_direction_loss=selected_loss,
                    oracle_all_candidates_loss=best_loss,candidate_headroom=headroom,selector_gap=selector_gap,
                    gate_gap=gate_gap,decomposition_error=abs(deployed-best_loss-gate_gap-selector_gap),evaluation_only=True,
                    oracle_gamma=oracle[best][1].tolist(),oracle_candidate_name=pool[best]['name'],
                    explicit_ridge_member=True,candidate_count=len(pool)))
            for name in ('ridge_base_objective_erm','ridge_base_temporal_shrink'):
                base_diag=next(x for x in reversed(diagnostics) if x['method']=='ridge_base_pool')
                d=dict(base_diag,method=name,selector='fixed_v7_direction_new_gamma',deployed_loss=native_losses[name])
                d['gate_gap']=d['deployed_loss']-d['oracle_selected_direction_loss']
                d['decomposition_error']=abs(d['deployed_loss']-d['oracle_all_candidates_loss']-d['gate_gap']-d['selector_gap'])
                if d['gate_gap'] < -1e-8:raise AssertionError('Regularized gamma left oracle class')
                diagnostics.append(d)
            after={name:hashlib.sha256(np.ascontiguousarray(v[0]).tobytes()).hexdigest() for name,v in methods.items()}
            if before!=after:raise AssertionError('Evaluation oracle mutated predictions')
            details.append(dict(dataset=dataset,objective=objective,seed=seed,anchors=anchor_info,selection=selection,
                oracle_ran_only_after_all_decisions=True,predictions_immutable_under_oracle=True,
                reused_uci_holdout=dataset=='uci_appliances',ridge_candidates_share_v6_network_fits=True,
                native_objective_applies_to_selection_and_gate_only=True,
                training_objective='standardized_log_MSE' if dataset=='uci_appliances' else 'standardized_load_MSE'))
            costs.append(dict(dataset=dataset,objective=objective,seed=seed,shared_warmup_updates=max(cfg['warmup_checkpoints']) if objective=='mse' else 0,
                continuation_updates=18*cfg['candidate_steps'],anchor_arms=2,source_families=3,candidates_per_family=3,
                auxiliary_initializer_solves=6,initializer_label_access_per_solve=len(tr),ridge_solves=len(cfg['ridge_penalties']),
                ridge_pool_additional_training_updates=0,ridge_pool_profile_candidates=sum(len(p) for p in ridge_pools.values()),
                new_gate_additional_neural_updates=0,new_gate_methods=2,new_gate_prior_origins=cfg['gate_prior_origins'],
                hindsight_diagnostics_train_updates=0,test_labels_for_decisions=0))
        print(f'market v8 {dataset} seed={seed} done',flush=True)
    refs=['ridge','cap12800','old_base','aligned_base','old__paired_aux__shrink_profile_oof','ridge_noaux_pool','ridge_base_pool','ridge_base_objective_erm','ridge_shuffled_pool']
    return packaged(rows,['dataset','objective'],refs,['primary_loss','activation_rate'],decisions=details,costs=costs,diagnostics=diagnostics,factorial=factorial)
