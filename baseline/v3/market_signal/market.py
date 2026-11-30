from __future__ import annotations
import numpy as np
from common import old,aggregates,paired

def state_of(X):
    X=np.asarray(X)
    return np.where(X[...,-2]<.5,2,np.where(X[...,-1]>.5,1,0)).astype(int)

def correction(anchor,candidate,state,gamma):
    gamma=np.asarray(gamma,float)
    if gamma.shape!=(3,) or np.any(gamma<0) or np.any(gamma>1):
        raise ValueError('Three gamma values in [0,1] required')
    return anchor+gamma[state]*(candidate-anchor)

def fit_anchor(nn,ridge,state,y,weights,pooling):
    d=ridge-nn; r=y-nn
    w=np.asarray(weights)[:,None]
    all_a=float(np.sum(w*d*r)/len(y)); all_b=float(np.sum(w*d*d)/len(y))
    center=float(np.clip(all_a/max(all_b,1e-15),0,1))
    coefficients=[]
    for s in range(3):
        mask=state==s
        a=float(np.sum(w*mask*d*r)/len(y)); b=float(np.sum(w*mask*d*d)/len(y))
        coefficients.append(float(np.clip((a+pooling*center)/max(b+pooling,1e-15),0,1)) if b+pooling>0 else center)
    return np.array(coefficients),center

def ratio_moment(values,mask,weights,block_size):
    w=np.asarray(weights)[:,None]*mask
    numerator=np.sum(w*values,axis=0); denominator=w.sum(axis=0)
    if denominator.sum()<=0:
        return 0.,0.,0.
    mean=float(numerator.sum()/denominator.sum())
    influence=(numerator-mean*denominator)/denominator.mean()
    blocks=np.array([influence[i:i+block_size].mean() for i in range(0,len(influence),block_size)])
    se=float(blocks.std(ddof=1)/np.sqrt(len(blocks))) if len(blocks)>1 else 0.
    effective=float(denominator.sum()**2/np.square(denominator).sum())
    return mean,se,effective

def moment_gamma(anchor,candidate,state,y,cfg,by_state=True,conservative=True):
    r=y-anchor; d=candidate-anchor
    weights=cfg['path_probabilities']; block=cfg['moment_block_size']
    whole=np.ones_like(state,dtype=bool)
    ca,csa,cn=ratio_moment(r*d,whole,weights,block)
    cb,csb,_=ratio_moment(d*d,whole,weights,block)
    gamma=[]; diagnostics=[]
    for s in range(3):
        if by_state:
            a,sa,n=ratio_moment(r*d,state==s,weights,block)
            b,sb,_=ratio_moment(d*d,state==s,weights,block)
            blend=n/(n+cfg['moment_prior_origins'])
            a=blend*a+(1-blend)*ca; b=blend*b+(1-blend)*cb
            sa=blend*sa+(1-blend)*csa; sb=blend*sb+(1-blend)*csb
        else:
            a,b,sa,sb,n,blend=ca,cb,csa,csb,cn,0.
        mult=cfg['moment_se_multiplier'] if conservative else 0.
        lower=a-mult*sa; upper=b+mult*sb
        value=float(np.clip(lower/max(upper,1e-15),0,1)) if upper>0 else 0.
        gamma.append(value)
        diagnostics.append(dict(state=s,a=a,b=b,se_a=sa,se_b=sb,effective_origins=n,pooling_weight=blend,
                                heuristic_a_lower=lower,heuristic_b_upper=upper))
    return np.array(gamma),diagnostics

def predict(model,data):
    return np.stack([model.predict(x)[:,0] for x in data['X']])

def weighted_risk(pred,y,weights):
    return float(np.asarray(weights)@np.square(pred-y).mean(axis=1))

def ridge_predictions(data,select,cfg):
    tr=data['train']; weights=cfg['path_probabilities']
    X=np.concatenate([np.column_stack((view[tr],np.ones(len(tr))))*np.sqrt(w) for view,w in zip(data['X'],weights)])
    y=np.concatenate([data['Y'][tr,0]*np.sqrt(w) for w in weights])
    choices=[]
    for penalty in cfg['ridge_penalties']:
        beta=np.linalg.solve(X.T@X+penalty*np.eye(X.shape[1]),X.T@y)
        pred=np.stack([np.column_stack((v,np.ones(len(v))))@beta for v in data['X']])
        choices.append((weighted_risk(pred[:,select],data['Y'][select,0],weights),penalty,pred))
    return min(choices,key=lambda t:t[0])

def run_market(cfg,seeds,fresh_base,csv_path):
    rows=[]; decisions=[]; metadata={}
    real=old.empirical_market(csv_path,cfg) if csv_path else None
    for dataset in (['synthetic','uci_appliances'] if real is not None else ['synthetic']):
        for seed in seeds:
            data=old.synthetic_market(fresh_base+seed,cfg) if dataset=='synthetic' else real
            metadata[dataset]={**data['metadata'],'holdout_status':'fresh synthetic population' if dataset=='synthetic' else 'reused retrospective one-house UCI holdout; exploratory'}
            dev=data['dev']; cut1=int(.30*len(dev)); cut2=int(.65*len(dev))
            base_ix=dev[:cut1-5]; choice_ix=dev[cut1:cut2-5]; gate_ix=dev[cut2:]
            assert data['origins'][base_ix[-1]]+5<data['origins'][choice_ix[0]]
            assert data['origins'][choice_ix[-1]]+5<data['origins'][gate_ix[0]]
            tr=data['train']; test=data['test']; y=data['Y'][:,0]; state=state_of(data['X'])
            net=old.TinySharedNetwork(data['X'].shape[2],cfg['hidden_units'],fresh_base+10000+seed)
            rng=np.random.default_rng(fresh_base+20000+seed); checkpoints={}; curve=[]
            for step in range(1,max(cfg['warmup_checkpoints'])+1):
                ix=rng.choice(tr,cfg['batch_size'],replace=True)
                paths=rng.choice(4,len(ix),p=cfg['path_probabilities'])
                net.step(data['X'][paths,ix],data['Y'][ix],old.ARMS['none'],cfg['learning_rate'],cfg['weight_decay'])
                if step in cfg['warmup_checkpoints']:
                    checkpoints[step]=net.copy(); pp=predict(net,data)
                    curve.append(dict(updates=step,mse=weighted_risk(pp[:,base_ix],y[base_ix],cfg['path_probabilities'])))
            chosen=min(curve,key=lambda x:x['mse'])['updates']; net=checkpoints[chosen]
            nn=predict(net,data); _,ridge_penalty,ridge=ridge_predictions(data,base_ix,cfg)
            pooled,center=fit_anchor(nn[:,base_ix],ridge[:,base_ix],state[:,base_ix],y[base_ix],cfg['path_probabilities'],cfg['anchor_pooling_penalty'])
            unpooled,_=fit_anchor(nn[:,base_ix],ridge[:,base_ix],state[:,base_ix],y[base_ix],cfg['path_probabilities'],0.)
            anchor=nn+pooled[state]*(ridge-nn)
            global_selected=ridge if weighted_risk(ridge[:,base_ix],y[base_ix],cfg['path_probabilities'])<weighted_risk(nn[:,base_ix],y[base_ix],cfg['path_probabilities']) else nn
            methods={'ridge':(ridge,{}),'network_selected':(nn,{}),'global_selected':(global_selected,{}),
                     'global_mixture':(nn+center*(ridge-nn),{}),'state_unpooled':(nn+unpooled[state]*(ridge-nn),{}),
                     'state_pooled':(anchor,{})}
            chosen_candidates={}; family_logs={}
            H=np.column_stack((np.tanh(data['X'][0,tr]@net.W+net.b),np.ones(len(tr))))
            for family in ('aux','noaux','null_aux'):
                fitdata=data
                if family=='null_aux':
                    fitdata={**data,'Y':data['Y'].copy()}
                    perm=np.random.default_rng(fresh_base+30000+seed).permutation(tr)
                    fitdata['Y'][tr,1:]=data['Y'][perm,1:]
                fork=net.copy(); beta=np.linalg.solve(H.T@H+.1*np.eye(H.shape[1]),H.T@fitdata['Y'][tr,1:])
                fork.V[:,1:],fork.c[1:]=beta[:-1],beta[-1]
                candidates=[]; candidate_log=[]
                for j,arm in enumerate(('A','B','AB')):
                    use='none' if family=='noaux' else arm
                    taskweights=old.ARMS[use].copy(); taskweights[1:]*=cfg['auxiliary_loss_weight']
                    model,_=old.train_steps(fork.copy(),fitdata,taskweights,cfg,fresh_base+40000+100*seed+j,cfg['candidate_steps'])
                    pred=predict(model,data); risk=weighted_risk(pred[:,choice_ix],y[choice_ix],cfg['path_probabilities'])
                    candidates.append(pred); candidate_log.append(dict(candidate=j,task=use,selection_mse=risk))
                best=min(range(3),key=lambda j:candidate_log[j]['selection_mse']); candidate=candidates[best]
                chosen_candidates[family]=best
                methods[family+'_unshrunk']=(candidate,dict(family=family,candidate=best))
                selection={}
                for suffix,by_state,conservative in [('state_mean',True,False),('state_moment',True,True),('common_moment',False,True)]:
                    gamma,diag=moment_gamma(anchor[:,gate_ix],candidate[:,gate_ix],state[:,gate_ix],y[gate_ix],cfg,by_state,conservative)
                    name=family+'_'+suffix
                    methods[name]=(correction(anchor,candidate,state,gamma),dict(family=family,candidate=best,gamma=gamma.tolist()))
                    selection[suffix]=dict(gamma=gamma.tolist(),moments=diag)
                family_logs[family]=dict(candidates=candidate_log,selected=best,correction=selection)
            base_path=np.square(anchor[:,test]-y[test]).mean(1)
            for method,(pred,info) in methods.items():
                risk=np.square(pred[:,test]-y[test]).mean(1)
                gamma=np.asarray(info.get('gamma',[0.,0.,0.]))
                family=info.get('family','baseline')
                row=dict(dataset=dataset,seed=seed,method=method,weighted_mse=float(np.asarray(cfg['path_probabilities'])@risk),
                    worst_path_mse=float(risk.max()),worst_relative_regression=float(np.max(risk/base_path-1)),
                    any_path_regression_over_1pct=int(np.any(risk>1.01*base_path)),
                    gamma_fresh=float(gamma[0]),gamma_delayed=float(gamma[1]),gamma_unavailable=float(gamma[2]),
                    activation_rate=float(np.asarray(cfg['path_probabilities'])@(gamma[state[:,test]]>0).mean(1)),
                    selected_updates=chosen,selected_at_boundary=int(chosen==max(cfg['warmup_checkpoints'])),
                    shared_warmup_search_updates=max(cfg['warmup_checkpoints']),candidate_count=3 if family!='baseline' else 0,
                    candidate_updates=3*cfg['candidate_steps'] if family!='baseline' else 0,
                    inference_models_upper_bound=3 if 'gamma' in info else 1 if family!='baseline' or method in ('ridge','network_selected','global_selected') else 2)
                row.update({path+'_mse':float(value) for path,value in zip(old.PATHS,risk)})
                if data['native'] is not None:
                    wh=np.maximum(0,np.expm1(np.clip(pred[:,test]*data['target_scale'][0]+data['target_mean'][0],0,20)))
                    row['weighted_mae_Wh']=float(np.asarray(cfg['path_probabilities'])@np.abs(wh-data['native'][test]).mean(1))
                rows.append(row)
            decisions.append(dict(dataset=dataset,seed=seed,curve=curve,selected_updates=chosen,ridge_penalty=ridge_penalty,
                anchor_weights=pooled.tolist(),unpooled_weights=unpooled.tolist(),global_weight=center,
                development_sizes=[len(base_ix),len(choice_ix),len(gate_ix)],families=family_logs))
            print(f'market v3 {dataset} seed={seed} updates={chosen} complete',flush=True)
    metrics=['weighted_mse','worst_path_mse','worst_relative_regression','any_path_regression_over_1pct','activation_rate','weighted_mae_Wh']+[p+'_mse' for p in old.PATHS]
    return dict(rows=rows,aggregate=aggregates(rows,['dataset','method'],metrics),
        paired=paired(rows,['dataset'],['global_selected','global_mixture','state_pooled','noaux_state_moment','aux_state_mean'],metrics),
        decisions=decisions,metadata=metadata)
