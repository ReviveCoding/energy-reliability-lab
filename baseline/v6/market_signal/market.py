"""Matched anchor factorial and evaluation-only correction headroom decomposition."""
from __future__ import annotations
import hashlib
import numpy as np
from common import old,market3,packaged,load_module,LAB
v5=load_module('market_v5_readonly_v6',LAB/'v5/market_signal/market.py')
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
            # All deployable predictions and choices above are complete before test diagnostics.
            before={name:hashlib.sha256(np.ascontiguousarray(v[0]).tobytes()).hexdigest() for name,v in methods.items()}
            native_losses={}
            for name,(pred,info,nmodels) in methods.items():
                loss=risk(pred[:,te],yy[te],w,objective);native_losses[name]=loss;gamma=np.asarray(info.get('gamma',[0.,0.,0.]));corrected='family' in info
                rows.append(dict(dataset=dataset,objective=objective,seed=seed,method=name,**{k:v for k,v in info.items() if k!='gamma'},
                    primary_loss=loss,inference_models=nmodels,activation_rate=float(np.asarray(w)@(gamma[state[:,te]]>0).mean(1)) if corrected else None,
                    gamma_fresh=float(gamma[0]) if corrected else None,gamma_delayed=float(gamma[1]) if corrected else None,gamma_unavailable=float(gamma[2]) if corrected else None,
                    primary_training_labels=len(tr),initializer_label_access=len(tr),initializer_solves=3 if corrected else 0,
                    continuation_auxiliary_labels=len(tr) if corrected and info['family']!='absolute_noaux' else 0,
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
            after={name:hashlib.sha256(np.ascontiguousarray(v[0]).tobytes()).hexdigest() for name,v in methods.items()}
            if before!=after:raise AssertionError('Evaluation oracle mutated predictions')
            details.append(dict(dataset=dataset,objective=objective,seed=seed,anchors=anchor_info,selection=selection,
                oracle_ran_only_after_all_decisions=True,predictions_immutable_under_oracle=True,
                reused_uci_holdout=dataset=='uci_appliances'))
            costs.append(dict(dataset=dataset,objective=objective,seed=seed,shared_warmup_updates=max(cfg['warmup_checkpoints']) if objective=='mse' else 0,
                continuation_updates=18*cfg['candidate_steps'],anchor_arms=2,source_families=3,candidates_per_family=3,
                auxiliary_initializer_solves=6,initializer_label_access_per_solve=len(tr),ridge_solves=len(cfg['ridge_penalties']),
                hindsight_diagnostics_train_updates=0,test_labels_for_decisions=0))
        print(f'market v6 {dataset} seed={seed} done',flush=True)
    refs=['ridge','cap12800','old_base','aligned_base']+[a+'__'+f+'__full_step_oof' for a in ('old','aligned') for f in ('absolute_aux','paired_aux')]+['old__paired_aux__shrink_profile_oof','old__absolute_aux__shrink_profile_oof','aligned__paired_shuffled__shrink_profile_oof','aligned__absolute_noaux__shrink_profile_oof']
    return packaged(rows,['dataset','objective'],refs,['primary_loss','activation_rate'],decisions=details,costs=costs,diagnostics=diagnostics,factorial=factorial)
