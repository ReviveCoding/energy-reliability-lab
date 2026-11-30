from __future__ import annotations
import numpy as np
from common import old,market3,packaged

def native(pred,data):
    return np.maximum(0,np.expm1(np.clip(pred*data['target_scale'][0]+data['target_mean'][0],0,20)))

def risk(pred,y,weights,objective):
    loss=(pred-y)**2 if objective=='mse' else abs(pred-y)
    return float(np.asarray(weights)@loss.mean(1))

def mixture(nn,ridge,y,ix,weights,objective):
    if objective=='mse':
        d=ridge[:,ix]-nn[:,ix];r=y[ix]-nn[:,ix]
        a=float(np.asarray(weights)@(r*d).mean(1));b=float(np.asarray(weights)@(d*d).mean(1))
        alpha=float(np.clip(a/max(b,1e-15),0,1))
    else:
        alpha=min(np.linspace(0,1,101),key=lambda a:risk(nn[:,ix]+a*(ridge[:,ix]-nn[:,ix]),y[ix],weights,objective))
    return nn+alpha*(ridge-nn),float(alpha)

def fit_gamma(B,d,state,y,ix,cfg,objective):
    if objective=='mse':
        return market3.moment_gamma(B[:,ix],(B+d)[:,ix],state[:,ix],y[ix],cfg)[0]
    gamma=[];w=np.asarray(cfg['path_probabilities'])[:,None]
    for s in range(3):
        mask=state[:,ix]==s;den=(w*mask).sum(0)
        if den.sum()==0:gamma.append(0.);continue
        options=[]
        for value in cfg['gamma_grid']:
            trial=np.maximum(0,B[:,ix]+value*d[:,ix]);base=np.maximum(0,B[:,ix])
            diff=abs(trial-y[ix])-abs(base-y[ix]);num=(w*mask*diff).sum(0)
            mean=float(num.sum()/den.sum());infl=(num-mean*den)/max(den.mean(),1e-15)
            blocks=np.array([infl[i:i+cfg['moment_block_size']].mean() for i in range(0,len(infl),cfg['moment_block_size'])])
            se=float(blocks.std(ddof=1)/np.sqrt(len(blocks))) if len(blocks)>1 else 0.
            options.append((mean+cfg['moment_se_multiplier']*se,value))
        gamma.append(min(options)[1])
    return np.array(gamma)

def train_pair(start,data,cfg,stream,weights):
    return old.train_steps(start.copy(),data,weights,cfg,stream,cfg['candidate_steps'])[0]

def run_market(cfg,seeds,offset,csv_path):
    rows=[];details=[];costs=[]
    real=old.empirical_market(csv_path,cfg) if csv_path else None
    for dataset in (['synthetic','uci_appliances'] if real is not None else ['synthetic']):
      for seed in seeds:
        data=old.synthetic_market(offset+seed,cfg) if dataset=='synthetic' else real
        tr,dev,te=[data[k] for k in ('train','dev','test')];cut1=int(.3*len(dev));cut2=int(.65*len(dev))
        base,select,gate=dev[:cut1-5],dev[cut1:cut2-5],dev[cut2:]
        assert data['origins'][base[-1]]+5<data['origins'][select[0]]
        assert data['origins'][select[-1]]+5<data['origins'][gate[0]]
        X,Y=data['X'],data['Y'];state=market3.state_of(X);w=cfg['path_probabilities']
        net=old.TinySharedNetwork(X.shape[-1],cfg['hidden_units'],offset+10000+seed)
        rng=np.random.default_rng(offset+20000+seed);checkpoints={};preds={}
        for step in range(1,max(cfg['warmup_checkpoints'])+1):
            ix=rng.choice(tr,cfg['batch_size'],replace=True);paths=rng.choice(4,len(ix),p=w)
            net.step(X[paths,ix],Y[ix],old.ARMS['none'],cfg['learning_rate'],cfg['weight_decay'])
            if step in cfg['warmup_checkpoints']:
                checkpoints[step]=net.copy();preds[step]=market3.predict(net,data)
        design=np.concatenate([np.column_stack((v[tr],np.ones(len(tr))))*np.sqrt(p) for v,p in zip(X,w)])
        target=np.concatenate([Y[tr,0]*np.sqrt(p) for p in w]);ridges={}
        for penalty in cfg['ridge_penalties']:
            beta=np.linalg.solve(design.T@design+penalty*np.eye(design.shape[1]),design.T@target)
            ridges[penalty]=np.stack([np.column_stack((v,np.ones(len(v))))@beta for v in X])
        for objective in (['mse','Wh_mae'] if data['native'] is not None else ['mse']):
            trans=(lambda p:native(p,data)) if objective=='Wh_mae' else (lambda p:p)
            yy=data['native'] if objective=='Wh_mae' else Y[:,0]
            choices={s:risk(trans(p)[:,base],yy[base],w,objective) for s,p in preds.items()}
            step=min(choices,key=choices.get);oldstep=min([s for s in choices if s<=12800],key=choices.get)
            midstep=min([s for s in choices if s<=25600],key=choices.get)
            penalty=min(ridges,key=lambda a:risk(trans(ridges[a])[:,base],yy[base],w,objective))
            nn,rr=trans(preds[step]),trans(ridges[penalty]);B,alpha=mixture(nn,rr,yy,base,w,objective)
            Bprev,aprev=mixture(trans(preds[oldstep]),rr,yy,base,w,objective)
            Bmid,amid=mixture(trans(preds[midstep]),rr,yy,base,w,objective)
            start=checkpoints[step].copy()
            H=np.column_stack((np.tanh(X[0,tr]@start.W+start.b),np.ones(len(tr))))
            beta=np.linalg.solve(H.T@H+.1*np.eye(H.shape[1]),H.T@Y[tr,1:])
            start.V[:,1:],start.c[1:]=beta[:-1],beta[-1]
            shuffled={**data,'Y':Y.copy()};perm=np.random.default_rng(offset+30000+seed).permutation(tr)
            shuffled['Y'][tr,1:]=Y[perm,1:]
            families={'noaux':[],'aux':[],'shuffled':[]}
            for j,arm in enumerate(('A','B','AB')):
                stream=offset+40000+100*seed+j
                for family in families:
                    weights=old.ARMS['none' if family=='noaux' else arm].copy();weights[1:]*=cfg['auxiliary_loss_weight']
                    trained=train_pair(start,shuffled if family=='shuffled' else data,cfg,stream,weights)
                    families[family].append(trans(market3.predict(trained,data)))
            directions={'paired_aux':[a-b for a,b in zip(families['aux'],families['noaux'])],
                        'paired_shuffled':[a-b for a,b in zip(families['shuffled'],families['noaux'])],
                        'absolute_aux':[a-B for a in families['aux']],
                        'absolute_noaux':[a-B for a in families['noaux']]}
            methods={'full_X_ridge':(rr,{},1),'global_mixture_cap12800':(Bprev,{},2),
                     'global_mixture_cap25600':(Bmid,{},2),'global_mixture_cap51200':(B,{},2),'network_cap51200':(nn,{},1)}
            selection={}
            for name,ds in directions.items():
                scores=[risk(np.maximum(0,B[:,select]+d[:,select]) if objective=='Wh_mae' else B[:,select]+d[:,select],yy[select],w,objective) for d in ds]
                j=int(np.argmin(scores));d=ds[j];gamma=fit_gamma(B,d,state,yy,gate,cfg,objective)
                prediction=B+gamma[state]*d
                if objective=='Wh_mae':prediction=np.maximum(0,prediction)
                methods[name]=(prediction,dict(gamma=gamma.tolist(),candidate=j),4 if name.startswith('paired') else 3)
                selection[name]=dict(candidate_scores=scores,chosen=j,gamma=gamma.tolist())
            basepath=((B[:,te]-yy[te])**2 if objective=='mse' else abs(B[:,te]-yy[te])).mean(1)
            for method,(pred,info,nmodels) in methods.items():
                if objective=='Wh_mae':wh=pred;standard=(np.log1p(pred)-data['target_mean'][0])/data['target_scale'][0]
                else:standard=pred;wh=native(pred,data) if data['native'] is not None else None
                loss=((pred[:,te]-yy[te])**2 if objective=='mse' else abs(pred[:,te]-yy[te])).mean(1)
                gamma=np.asarray(info.get('gamma',[0.,0.,0.]));ispaired=method.startswith('paired');iscorrect=method in directions
                rows.append(dict(dataset=dataset,objective=objective,seed=seed,method=method,
                    primary_loss=float(np.asarray(w)@loss),weighted_mse=float(np.asarray(w)@np.square(standard[:,te]-Y[te,0]).mean(1)),
                    weighted_mae_Wh=float(np.asarray(w)@abs(wh[:,te]-data['native'][te]).mean(1)) if wh is not None else None,
                    worst_relative_regression=float(np.max(loss/basepath-1)),any_path_regression_over_1pct=int(np.any(loss>1.01*basepath)),
                    selected_updates=oldstep if method=='global_mixture_cap12800' else midstep if method=='global_mixture_cap25600' else step,
                    selected_at_boundary=int(step==max(cfg['warmup_checkpoints'])),
                    activation_rate=float(np.asarray(w)@(gamma[state[:,te]]>0).mean(1)) if iscorrect else None,
                    gamma_fresh=float(gamma[0]) if iscorrect else None,gamma_delayed=float(gamma[1]) if iscorrect else None,gamma_unavailable=float(gamma[2]) if iscorrect else None,
                    inference_models=nmodels,candidate_count=3 if iscorrect else 0,logical_continuation_updates=(6 if ispaired else 3)*cfg['candidate_steps'] if iscorrect else 0,
                    warmup_pool_updates=max(cfg['warmup_checkpoints']),logical_warmup_cap=12800 if method=='global_mixture_cap12800' else 25600 if method=='global_mixture_cap25600' else max(cfg['warmup_checkpoints']),primary_training_labels=len(tr),auxiliary_initializer_labels=len(tr) if iscorrect else 0,
                    auxiliary_loss_labels=len(tr) if iscorrect and method!='absolute_noaux' else 0,base_selection_labels=len(base),candidate_selection_labels=len(select) if iscorrect else 0,gamma_labels=len(gate) if iscorrect else 0))
            details.append(dict(dataset=dataset,objective=objective,seed=seed,curve=choices,selected_updates=step,previous_selected_updates=oldstep,
                ridge_penalty=penalty,mixture_alpha=alpha,previous_alpha=aprev,intermediate_alpha=amid,intermediate_selected_updates=midstep,selection=selection,
                holdout='fresh synthetic' if dataset=='synthetic' else 'reused UCI retrospective holdout exploratory'))
            costs.append(dict(dataset=dataset,objective=objective,seed=seed,executed_shared_warmup_updates=max(cfg['warmup_checkpoints']) if objective=='mse' else 0,executed_continuation_updates=9*cfg['candidate_steps'],
                warmup_reused_across_objectives=dataset=='uci_appliances',ridge_solves=len(cfg['ridge_penalties']),candidates_per_family=3))
        print(f'market v4 {dataset} seed={seed} done',flush=True)
    metrics=['primary_loss','weighted_mse','weighted_mae_Wh','worst_relative_regression','any_path_regression_over_1pct','activation_rate']
    return packaged(rows,['dataset','objective'],['global_mixture_cap12800','global_mixture_cap25600','global_mixture_cap51200','absolute_noaux','paired_shuffled'],metrics,decisions=details,costs=costs)
