"""Fixed-direction gate factorial with independent Tetouan time holdout.

The seven-member bank matches the v8 base bank. Auxiliary continuation models
that never enter this bank are deliberately not trained.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import importlib.util,hashlib
from pathlib import Path
import numpy as np,pandas as pd

HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


legacy_common=load('common',LAB/'v8/market_signal/common.py')
legacy=load('market_v8_readonly_v9_gate',LAB/'v8/market_signal/market.py')
old,market3=legacy_common.old,legacy_common.market3
GRID_ARMS={'grid_se0_prior0':(False,False),'grid_se1_prior0':(True,False),
           'grid_se0_prior1':(False,True),'grid_se1_prior1':(True,True)}
STATE_NAMES=['fresh','delayed','unavailable']


def digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        a=np.ascontiguousarray(a);h.update(str(a.shape).encode());h.update(a.dtype.str.encode());h.update(a.tobytes())
    return h.hexdigest()


def tetouan_data(path,zone,cfg):
    """Only past load and past weather enter predictors, no revised archive claim."""
    df=pd.read_csv(path);dates=pd.to_datetime(df['DateTime']);n=len(df)
    assert n==52416 and dates.is_monotonic_increasing and not df.isna().any().any()
    assert (dates.diff().dropna()==pd.Timedelta(minutes=10)).all()
    cols=['Zone 1 Power Consumption','Zone 2  Power Consumption','Zone 3  Power Consumption']
    loadv=df[cols[zone-1]].to_numpy(float)
    weather=df[['Temperature','Humidity','Wind Speed','general diffuse flows','diffuse flows']].to_numpy(float)
    assert np.all(loadv>=0)
    h=cfg['horizon_steps'];origins=np.arange(144,n-h+1)
    def past_average(v,k):
        cs=np.r_[0.,np.cumsum(v)]
        return (cs[origins]-cs[origins-k])/k
    def future_average(v):
        cs=np.r_[0.,np.cumsum(v)]
        return (cs[origins+h]-cs[origins])/h
    phase=2*np.pi*(dates.dt.hour.to_numpy()+dates.dt.minute.to_numpy()/60)/24
    features=np.column_stack([np.log1p(loadv[origins-1]),np.log1p(loadv[origins-6]),np.log1p(loadv[origins-144]),
        np.log1p(past_average(loadv,6)),np.log1p(past_average(loadv,24)),
        np.sin(phase[origins]),np.cos(phase[origins]),(dates.dt.dayofweek.to_numpy()[origins]>=5).astype(float),
        weather[origins-1]])
    delayed=features.copy();delayed[:,-5:]=weather[origins-7]
    native=future_average(loadv)
    targets=np.column_stack([np.log1p(native),future_average(weather[:,0]),future_average(weather[:,1])])
    data=old.construct_market_data(features,delayed,list(range(8,13)),targets,origins,int(.6*n),int(.8*n),cfg,
        native=native,persistence=past_average(loadv,6),dates=dates)
    data['metadata'].update(source='UCI Power Consumption of Tetouan City, dataset 849',zone=zone,
        measurement_rows=n,target='mean of next six 10-minute source power observations',
        target_units='standardized_log1p_next_hour_mean_source_power',physical_units='source_power_units_unspecified',
        data_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),publication_archive_available=False,
        external_to_v1_v8=True,timezone='unspecified in source; no conversion',
        independent_buildings_claimed=False,target_is_energy_Wh=False)
    return data


def grid_gamma(B,d,state,y,index,cfg,objective,use_se,use_prior,prior):
    index=np.asarray(index,int);b=B[:,index];dd=d[:,index];ss=state[:,index]
    ww=np.asarray(cfg['path_probabilities'])[:,None]
    yy=y[index];gammas=np.zeros(3);details=[]
    for s in range(3):
        mask=ss==s;den=(ww*mask).sum(0);mass=float(den.sum())
        if mass<=0:
            details.append(dict(state=s,state_name=STATE_NAMES[s],weighted_origin_mass=0.,gamma=0.,prior_gamma=float(prior[s]),
                selected_loss_difference=0.,selected_block_se=0.,prior_penalty_coefficient=0.));continue
        scale=float((ww*mask*(dd*dd if objective=='mse' else abs(dd))).sum()/mass)
        penalty=cfg['gate_prior_origins']*scale/mass if use_prior else 0.
        options=[]
        for value in cfg['gamma_grid']:
            trial=legacy.clipped(b+value*dd,objective);reference=legacy.clipped(b,objective)
            delta=(trial-yy)**2-(reference-yy)**2 if objective=='mse' else abs(trial-yy)-abs(reference-yy)
            num=(ww*mask*delta).sum(0);mean=float(num.sum()/mass)
            infl=(num-mean*den)/max(float(den.mean()),1e-15)
            blocks=np.array([infl[i:i+cfg['moment_block_size']].mean() for i in range(0,len(infl),cfg['moment_block_size'])])
            se=float(blocks.std(ddof=1)/np.sqrt(len(blocks))) if len(blocks)>1 else 0.
            score=mean+(cfg['moment_se_multiplier']*se if use_se else 0.)+penalty*(value-prior[s])**2
            options.append((score,value,mean,se))
        _,value,mean,se=min(options)
        gammas[s]=value
        details.append(dict(state=s,state_name=STATE_NAMES[s],weighted_origin_mass=mass,gamma=value,prior_gamma=float(prior[s]),
            selected_loss_difference=mean,selected_block_se=se,prior_penalty_coefficient=penalty,
            effective_sample_size_claimed=False))
    return gammas,details


def fit_bank(data,cfg,seed,offset):
    tr,dev,te=[data[k] for k in ('train','dev','test')]
    cut1=int(.3*len(dev));cut2=int(.65*len(dev));purge=cfg['horizon_purge']
    base,select,gate=dev[:cut1-purge],dev[cut1:cut2-purge],dev[cut2:]
    assert data['origins'][base[-1]]+purge<data['origins'][select[0]]
    assert data['origins'][select[-1]]+purge<data['origins'][gate[0]]
    assert data['origins'][gate[-1]]+purge<data['origins'][te[0]]
    X,Y=data['X'],data['Y'];w=cfg['path_probabilities']
    net=old.TinySharedNetwork(X.shape[-1],cfg['hidden_units'],offset+10000+seed)
    rng=np.random.default_rng(offset+20000+seed);preds={}
    for step in range(1,max(cfg['warmup_checkpoints'])+1):
        ix=rng.choice(tr,cfg['batch_size'],replace=True);paths=rng.choice(4,len(ix),p=w)
        net.step(X[paths,ix],Y[ix],old.ARMS['none'],cfg['learning_rate'],cfg['weight_decay'])
        if step in cfg['warmup_checkpoints']:preds[step]=market3.predict(net,data)
    design=np.concatenate([np.column_stack((v[tr],np.ones(len(tr))))*np.sqrt(p) for v,p in zip(X,w)])
    target=np.concatenate([Y[tr,0]*np.sqrt(p) for p in w]);ridges={}
    for penalty in cfg['ridge_penalties']:
        beta=np.linalg.solve(design.T@design+penalty*np.eye(design.shape[1]),design.T@target)
        ridges[penalty]=np.stack([np.column_stack((v,np.ones(len(v))))@beta for v in X])
    return dict(preds=preds,ridges=ridges,base=base,select=select,gate=gate,train=tr,test=te,state=market3.state_of(X))


def direction_bank(data,bank,cfg,objective):
    transform=(lambda x:legacy.native(x,data)) if objective!='mse' else (lambda x:x)
    y=data['native'] if objective!='mse' else data['Y'][:,0]
    base=bank['base'];w=cfg['path_probabilities'];preds={s:transform(p) for s,p in bank['preds'].items()}
    choices={s:legacy.risk(p[:,base],y[base],w,objective) for s,p in preds.items()}
    oldstep=min(choices,key=choices.get)
    penalties={p:legacy.risk(transform(r)[:,base],y[base],w,objective) for p,r in bank['ridges'].items()}
    penalty=min(penalties,key=penalties.get);rr=transform(bank['ridges'][penalty])
    profiles={s:legacy.mixture(p,rr,y,base,w,objective) for s,p in preds.items()}
    aligned=min(profiles,key=lambda s:legacy.risk(profiles[s][0][:,base],y[base],w,objective))
    anchors={'old':profiles[oldstep][0],'aligned':profiles[aligned][0]}
    dummy={a:(b,{}) for a,b in anchors.items()}
    pool=legacy.ridge_candidate_pools(rr,preds,anchors,dummy)['ridge_base_pool']
    assert len(pool)==len(preds)+3
    j,selection=legacy.choose_direction(rr,[x['direction'] for x in pool],bank['state'],y,bank['select'],base,cfg,objective,'shrink_profile_oof')
    return rr,y,pool,j,dict(selected_candidate=j,candidate_name=pool[j]['name'],old_step=oldstep,
        aligned_step=aligned,ridge_penalty=penalty,candidate_count=len(pool),selection=selection)


def decide_gates(rr,y,pool,j,state,select,gate,cfg,objective):
    d=pool[j]['direction'];w=cfg['path_probabilities']
    prior,_=legacy.objective_gamma(rr,d,state,y,select,w,objective)
    methods={};logs=[]
    legacy_g=legacy.fit_gamma(rr,d,state,y,gate,cfg,objective)
    methods['legacy_gate']=(legacy.clipped(rr+legacy_g[state]*d,objective),legacy_g)
    methods['ridge']=(rr.copy(),np.zeros(3))
    for name,(se,po) in GRID_ARMS.items():
        gamma,detail=grid_gamma(rr,d,state,y,gate,cfg,objective,se,po,prior)
        methods[name]=(legacy.clipped(rr+gamma[state]*d,objective),gamma)
        logs.extend(dict(method=name,use_se=se,use_prior=po,grid_optimizer=True,**r) for r in detail)
    for name,po in [('continuous_prior0',False),('continuous_prior1',True)]:
        gamma,detail=legacy.objective_gamma(rr,d,state,y,gate,w,objective,prior,cfg['gate_prior_origins'] if po else 0.)
        methods[name]=(legacy.clipped(rr+gamma[state]*d,objective),gamma)
        for s,r in enumerate(detail):
            logs.append(dict(method=name,use_se=False,use_prior=po,grid_optimizer=False,state=s,state_name=STATE_NAMES[s],
                gamma=float(gamma[s]),prior_gamma=float(prior[s]),weighted_origin_mass=r['effective_origins'],
                prior_penalty_coefficient=r['penalty_coefficient'],effective_sample_size_claimed=False))
    if objective!='mse':
        np.testing.assert_array_equal(methods['legacy_gate'][1],methods['grid_se1_prior0'][1])
        np.testing.assert_array_equal(methods['legacy_gate'][0],methods['grid_se1_prior0'][0])
    return methods,logs


def evaluate(data,bank,methods,y,cfg,objective,label):
    te=bank['test'];state=bank['state'][:,te];weights=np.asarray(cfg['path_probabilities'])[:,None]
    rows=[];states=[]
    for name,(pred,gamma) in methods.items():
        losses=(pred[:,te]-y[te])**2 if objective=='mse' else abs(pred[:,te]-y[te])
        risk=float(np.sum(weights*losses)/len(te))
        rows.append(label|dict(method=name,primary_loss=risk,gamma_fresh=gamma[0],gamma_delayed=gamma[1],gamma_unavailable=gamma[2],
            test_origins=len(te),train_origins=len(bank['train']),gate_origins=len(bank['gate']),select_origins=len(bank['select']),
            prediction_sha256=digest(pred),test_labels_for_decisions=0,
            native_unit=data['metadata'].get('physical_units','standardized_synthetic_squared') if objective!='mse' else 'standardized_log_squared' if data['native'] is not None else 'standardized_synthetic_squared',
            score_se_is_confidence_bound=False))
        contributions=[]
        for s in range(3):
            mask=state==s;mass=float(np.sum(weights*mask));total=float(np.sum(weights*mask*losses))
            contribution=total/len(te);contributions.append(contribution)
            states.append(label|dict(method=name,state=s,state_name=STATE_NAMES[s],conditional_loss=total/mass if mass else 0.,
                weighted_origin_mass=mass,state_probability=mass/len(te),total_loss_contribution=contribution,gamma=gamma[s]))
        assert abs(sum(contributions)-risk)<1e-8
    return rows,states


def study_dataset(data,cfg,seed,offset,dataset,zone=0):
    bank=fit_bank(data,cfg,seed,offset)
    result={key:[] for key in ['rows','state_rows','gate_rows','diagnostics','costs','decisions','audits']}
    for objective in (['mse','Wh_mae'] if data['native'] is not None else ['mse']):
        rr,y,pool,j,selection=direction_bank(data,bank,cfg,objective)
        state=bank['state'];select=bank['select'];gate=bank['gate']
        methods,logs=decide_gates(rr,y,pool,j,state,select,gate,cfg,objective)
        public_objective='native_mae' if objective!='mse' else 'mse'
        label=dict(dataset=dataset,zone=zone,seed=seed,objective=public_objective)
        before={name:digest(p) for name,(p,_) in methods.items()}
        rows,states=evaluate(data,bank,methods,y,cfg,objective,label)
        result['rows'].extend(rows);result['state_rows'].extend(states);result['gate_rows'].extend(label|r for r in logs)
        # The oracle remains downstream of every deployable decision.
        oracle=[legacy.evaluation_oracle(rr,p['direction'],state,y,bank['test'],cfg['path_probabilities'],objective)[0] for p in pool]
        best=float(min(oracle));fixed=float(oracle[j])
        for row in rows:
            if row['method']=='ridge':continue
            gap=float(row['primary_loss']-fixed)
            assert gap>=-1e-7
            result['diagnostics'].append(label|dict(method=row['method'],pool_oracle=best,selected_direction_oracle=fixed,
                selector_gap=fixed-best,gate_gap=gap,evaluation_only=True))
        assert before=={name:digest(p) for name,(p,_) in methods.items()}
        result['decisions'].append(label|selection|dict(gammas={n:g.tolist() for n,(_,g) in methods.items()},
            bank_sha256=digest(rr,*[x['direction'] for x in pool]),fixed_direction_across_gate_arms=True,
            original_gate_equal_grid_se1_prior0=objective!='mse',
            mse_grid_is_separate_loss_based_diagnostic=objective=='mse',
            metadata=data['metadata']))
        result['audits'].append(label|dict(all_choices_before_test=True,predictions_immutable_after_oracle=True,
            original_native_gate_identity=objective!='mse',fixed_direction=True,state_contributions_reconcile=True,
            horizon_purge_satisfied=True,external_to_v8=dataset=='tetouan',reused_uci_holdout=dataset=='uci_appliances'))
    result['costs'].append(dict(dataset=dataset,zone=zone,seed=seed,warmup_updates=max(cfg['warmup_checkpoints']),
        candidate_count=len(cfg['warmup_checkpoints'])+3,ridge_solves=len(cfg['ridge_penalties']),
        continuation_updates=0,auxiliary_training_labels=0,new_gate_additional_neural_updates=0,
        shared_across_objectives=True,test_labels_for_decisions=0))
    return result
