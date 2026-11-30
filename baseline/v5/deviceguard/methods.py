"""DeviceGuard v5: independent-household private selection and optional sensing.

Earlier implementations are read-only dependencies. Public-seeded synthetic
experiments are not an actual differentially private release.
"""
from __future__ import annotations
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_k]='1'
import sys
sys.dont_write_bytecode=True
import copy
import importlib.util
from pathlib import Path
import numpy as np
from scipy.stats import norm, t as student_t

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('deviceguard_v4_readonly',PROJECT/'v4/deviceguard/methods.py')
v4=importlib.util.module_from_spec(spec);sys.modules[spec.name]=v4;spec.loader.exec_module(v4)
STATES=v4.STATES
random,moments,features,transform,losses=(v4.random,v4.moments,v4.features,v4.transform,v4.losses)


def generate(seed,tag,n,family,condition,private,test,c,interaction=0.):
    data=v4.generate(seed,tag,n,family,condition,private,test,c)
    data.ids=[x.replace('v4_','v5_') for x in data.ids]
    if interaction:
        data.y=data.y+interaction*data.base[...,3]*data.weather
    return data


def public_model(seed,tag,family,c,interaction=0.):
    fit=generate(seed,tag,128,family,'public',False,False,c,interaction)
    channel=generate(seed,tag+1,128,family,'public',False,False,c,interaction)
    val=generate(seed,tag+2,128,family,'public',False,True,c,interaction)
    ch=v4.fit_channels(channel,c)['empirical_covariance']
    xx=np.concatenate([features(x,moments(x.observed,x.age,ch)[0]) for x in (fit,channel)],axis=1)
    yy=np.concatenate([x.y for x in (fit,channel)],axis=0)
    trans=v4.standardize(xx,yy);xx,yy=transform(xx,yy,trans)
    H,b=v4.statistics(xx,yy,np.array(c['train_state_weights']))
    start=v4.fit_ridge(H,b,c['ridge_penalty'])
    return ch,trans,start,val,fit.ids+channel.ids+val.ids


def transformed(data,ch,trans):
    return transform(features(data,moments(data.observed,data.age,ch)[0]),data.y,trans)


def fit_dp(seed,tag,x,y,start,kind,weights,c,nominal_households):
    cfg=copy.deepcopy(c);n=x.shape[1]
    # A public recipe constant, never recomputed from the sensitive cohort size.
    cfg['private_mechanism']['fixed_public_normalizer']=nominal_households*cfg['private_mechanism']['poisson_probability']
    H,b=v4.statistics(x,y,np.asarray(weights))
    B=v4.basis(len(start),kind,seed,tag+800,c)
    mask,noise=v4.draws(seed,tag,n,len(start),c)
    return v4.adapt(H,b,start,B,mask,noise,cfg)


def privacy(c):
    pc=c['private_mechanism'];orders=np.arange(2,129)
    base=pc['steps']*v4.accountant.poisson_gaussian_rdp(pc['poisson_probability'],pc['noise_multiplier'],orders)
    conversion=np.log(1/pc['delta'])/(orders-1)
    target=float(np.min(base+conversion))
    low,high=.1,20.
    for _ in range(70):
        mid=(low+high)/2
        eps=float(np.min(orders/(2*mid*mid)+conversion))
        if eps>target:low=mid
        else:high=mid
    gauss=orders/(2*high*high)
    # Conservative release-all comparison accounting: 4 training fits for each
    # of two state-weight arms, plus two Gaussian releases and two pure-DP
    # exponential selections on the overlapping validation subset.
    joint=8*base+2*gauss+2*target
    return {'epsilon_per_train_recipe':target,'delta':pc['delta'],
            'gaussian_validation_sigma':high,
            'gaussian_validation_epsilon':float(np.min(gauss+conversion)),
            'exponential_validation_epsilon':target,
            'split_pipeline_parallel_epsilon':target,
            'all_nominal_training_and_private_selector_arms_conservative_epsilon':float(np.min(joint+conversion)),
            'accounting_orders':orders.tolist(),
            'note':'Alternative split pipelines use disjoint train/validation households and max epsilon. Releasing all distinct training arms/selectors composes; raw diagnostics and public randomness are not protected releases.'}


def bounded_losses(pred,y,cap):
    """One mean per household, equally weighted states/windows/cases."""
    return np.minimum((pred-y[None])**2,cap).mean(axis=(0,2,3))


def metrics(w,x,y,cap):
    met,hh,pred=losses(w,x,y)
    met['bounded_mse_mean']=float(bounded_losses(pred,y,cap).mean())
    met['deployment_weighted_mse']=float(np.array([.6,.2,.2])@np.array([met['mse_'+s] for s in STATES]))
    return met,hh


def private_grid_select(loss_by_alpha,cfg,pbudget,rng_exp,rng_gauss):
    """One full-DP model is fixed before these independent validation labels.

    The confidence certificate concerns expected capped square loss. It uses
    bounded iid household means and Gaussian release tails, not a DP-noise-only
    error bar. The raw validation arrays are synthetic audit outputs only.
    """
    grid=np.asarray(cfg['alpha_grid']);n=cfg['validation_households'];cap=cfg['bounded_loss_cap']
    assert loss_by_alpha.shape[0]==len(grid)
    assert np.all((loss_by_alpha>=0)&(loss_by_alpha<=cap))
    # Fixed denominator also on adjacent add/remove datasets. The stated iid
    # sampling bound is evaluated at the planned cohort of n present households.
    risk=loss_by_alpha.sum(axis=1)/n
    # Add/remove adjacency, fixed public denominator. EM logits have sensitivity
    # epsilon/2; normalize by sum ensures the conservative epsilon guarantee.
    scale=2*cap/(n*pbudget['exponential_validation_epsilon'])
    exp_idx=int(np.argmin(risk-scale*rng_exp.gumbel(size=len(grid))))
    active=np.flatnonzero(grid!=1.);k=len(active)
    contrast=loss_by_alpha[active]-loss_by_alpha[-1]
    sensitivity=cap*np.sqrt(k)/n
    sd=sensitivity*pbudget['gaussian_validation_sigma']
    released=contrast.sum(axis=1)/n+sd*rng_gauss.normal(size=k)
    delta=cfg['confidence_failure_probability'];sampling=cap*np.sqrt(2*np.log(k/(delta/2))/n)
    noise=norm.ppf(1-(delta/2)/k)*sd
    ucb=released+sampling+noise
    argmin_idx=int(np.argmin(np.r_[released,0.]))
    best=int(np.argmin(ucb));admit=bool(ucb[best]<-cfg['practical_margin'])
    cert_idx=int(active[best]) if admit else len(grid)-1
    diagnostics=[]
    for j,idx in enumerate(active):
        diagnostics.append({'alpha':float(grid[idx]),'nonprivate_validation_contrast':float(contrast[j].sum()/n),
            'released_contrast':float(released[j]),'sampling_radius':float(sampling),'dp_noise_radius':float(noise),
            'ucb':float(ucb[j]),'gaussian_sd':float(sd),'l2_add_remove_sensitivity':float(sensitivity)})
    return {'private_exponential':exp_idx,'private_gaussian_argmin':argmin_idx,
            'private_gaussian_certified':cert_idx,'validation_nonprivate':int(np.argmin(risk))},diagnostics


def selection_seed(seed,c,pbudget):
    cfg=c['private_selection'];rows=[];diag=[];households=[];audits=[]
    cap=cfg['bounded_loss_cap'];grid=cfg['alpha_grid']
    for ci,condition in enumerate(cfg['conditions']):
        family='seasonal' if condition=='seasonal' else 'ar1'
        target_family='ar2' if condition=='regime_shift' else family
        ch,trans,start,pub,pubids=public_model(seed,1000+50*ci,family,c)
        train=generate(seed,10000+10*ci,256,target_family,condition,True,False,c)
        valid=generate(seed,10001+10*ci,128,target_family,condition,True,True,c)
        test=generate(seed,10002+10*ci,128,target_family,condition,True,True,c)
        ids=pubids+train.ids+valid.ids+test.ids
        assert len(ids)==len(set(ids))
        tx,ty=transformed(train,ch,trans);vx,vy=transformed(valid,ch,trans);ex,ey=transformed(test,ch,trans);px,py=transformed(pub,ch,trans)
        ax=np.concatenate([tx,vx],axis=1);ay=np.concatenate([ty,vy],axis=0)
        B=v4.basis(len(start),'residual2',seed,0,c)
        for wi,(weight_name,weights) in enumerate([('original_60_20_20',[.6,.2,.2]),('aligned_equal',[1/3]*3)]):
            tag=20000+1000*ci+100*wi
            fs,fd=fit_dp(seed,tag,tx,ty,start,'full',weights,c,256)
            rs,rd=fit_dp(seed,tag+1,tx,ty,start,'residual2',weights,c,256)
            ft,ftd=fit_dp(seed,tag+2,ax,ay,start,'full',weights,c,384)
            rt,rtd=fit_dp(seed,tag+3,ax,ay,start,'residual2',weights,c,384)
            variants=[v4.shrink(fs,start,B,a) for a in grid]
            vloss=np.stack([bounded_losses(np.einsum('shwtd,d->shwt',vx,w),vy,cap) for w in variants])
            picks,dd=private_grid_select(vloss,cfg,pbudget,random(seed,tag+40,c),random(seed,tag+41,c))
            public_risk=[metrics(w,px,py,cap)[0]['bounded_mse_mean'] for w in variants]
            test_risk=[metrics(w,ex,ey,cap)[0]['bounded_mse_mean'] for w in variants]
            picks.update(public_selected=int(np.argmin(public_risk)),test_oracle_diagnostic=int(np.argmin(test_risk)))
            fits={'full_split_256':(fs,fd,None),'residual_split_256':(rs,rd,None),
                  'full_total_384':(ft,ftd,None),'residual_total_384':(rt,rtd,None)}
            for name,ix in picks.items():fits[name]=(variants[ix],fd,float(grid[ix]))
            base_risk=test_risk[-1]
            for name in cfg['methods']:
                w,ad,alpha=fits[name];met,hh=metrics(w,ex,ey,cap)
                no_dp=name in ('validation_nonprivate','test_oracle_diagnostic')
                fit_n=384 if name.endswith('total_384') else 256
                valid_n=128 if name.startswith('private_') or name=='validation_nonprivate' else 0
                key={'seed':seed,'condition':condition,'state_weights':weight_name,'method':name}
                rows.append({**key,**met,'selected_alpha':alpha,'fit_households':fit_n,
                    'private_validation_households':valid_n,'total_protected_household_budget':384,
                    'nominal_epsilon':None if no_dp else pbudget['epsilon_per_train_recipe'],
                    'validation_nominal_epsilon':pbudget['epsilon_per_train_recipe'] if name.startswith('private_') else None,
                    'privacy_status':'nonprivate_diagnostic' if no_dp else 'alternative_nominal_household_dp_recipe',
                    'certified_adoption':name=='private_gaussian_certified' and alpha!=1.,
                    'bounded_change_from_full_split':met['bounded_mse_mean']-base_risk,
                    'fixed_public_training_normalizer':fit_n*c['private_mechanism']['poisson_probability'],**ad})
                for i,hid in enumerate(test.ids):households.append({**key,'household_id':hid,**{f'mse_{s}':float(hh[j,i]) for j,s in enumerate(STATES)}})
            for d in dd:diag.append({'seed':seed,'condition':condition,'state_weights':weight_name,**d})
        audits.append({'seed':seed,'condition':condition,'split_ids_disjoint':True,'unique_households':len(ids),
             'protected_train':256,'protected_validation':128,'test':128,'public':384})
    return {'selection':rows,'selection_diagnostics':diag,'households':households,'audits':audits}


def conditional_query(observed,age,ch,noise_variance):
    S=ch['S'];lead=ch['lead'];mu=ch['mu'];m,v=moments(observed,age,ch)
    expected=np.full_like(observed,mu);cov=np.full_like(observed,S[0,lead]);den=np.full_like(observed,S[lead,lead]+noise_variance)
    for si in range(2):
        lag=(lead+age[si]).astype(int);oldvar=S[lag,lag]+ch['normal_r' if si==0 else 'stale_r']
        expected[si]=mu+S[lead,lag]/oldvar*(observed[si]-mu)
        cov[si]-=S[0,lag]*S[lead,lag]/oldvar;den[si]-=S[lead,lag]**2/oldvar
    assert np.all(den>0)
    gain=cov/den
    return m,expected,gain,cov*gain


def sensitivity(data,w,trans):
    """Exact derivative of standardized fitted prediction wrt weather mean."""
    shape=data.observed.shape
    sin=np.broadcast_to(data.base[...,3],shape)
    stale=np.zeros(shape);stale[1]=1
    sd=trans['feature_sd']
    return w[5]/sd[5]+w[8]*sin/sd[8]+w[10]*stale/sd[10]


def choose(scores,costs,eligible,budget,priority,optional=False,price=0.):
    """One query per case; optional no-query has utility zero and cost zero."""
    scores=np.asarray(scores);costs=np.asarray(costs);ns,n=scores.shape
    ratio=np.where(eligible,scores/costs[:,None],-np.inf)
    order=np.lexsort((np.broadcast_to(priority,(ns,n)).ravel(),-ratio.ravel()))
    chosen=np.full(n,-1,int);spent=0
    for pos in order:
        s,i=divmod(int(pos),n)
        if chosen[i]>=0 or not eligible[s,i] or spent+costs[s]>budget:continue
        if optional and scores[s,i]-price*costs[s]<=0:continue
        chosen[i]=s;spent+=int(costs[s])
        if spent==budget:break
    assert spent<=budget
    if not optional:assert spent==budget
    return chosen


def query_data(seed,tag,data,ch,c):
    ac=c['acquisition'];src=ac['sources'];shape=data.observed.shape;n=data.observed.size
    rng=random(seed,tag,c);remote=rng.random(n)<src[1]['remote_fraction'];priority=rng.random(n)
    delay=np.stack([np.full(n,src[0]['arrival_delay']),np.where(remote,src[1]['arrival_delay_remote'],src[1]['arrival_delay_local'])])
    cutoff=np.broadcast_to(data.cutoff,shape).ravel();target=np.broadcast_to(data.target_time,shape).ravel()
    deadline=cutoff+ac['deadline_after_cutoff'];arrival=cutoff[None]+delay;eligible=arrival<=deadline[None]
    current=np.broadcast_to(data.current,shape)
    readings=[current+s['noise_sd']*rng.normal(size=shape) for s in src]
    query=[conditional_query(data.observed,data.age,ch,s['noise_sd']**2) for s in src]
    return {'priority':priority,'eligible':eligible,'readings':readings,'query':query,
            'cutoff':cutoff,'target':target,'deadline':deadline,'arrival':arrival}


def group_index(data):
    """Metadata only: state, exact declared operational age, calendar quadrant."""
    shape=data.observed.shape;phase=np.broadcast_to(np.arange(shape[-1])//6,shape)
    age_category=np.where(data.age==6,0,np.where(data.age==9,1,np.where(data.age==12,2,0)))
    group=np.zeros(shape,int);group[0]=phase[0];group[1]=4+4*age_category[1]+phase[1];group[2]=16+phase[2]
    return group


def calibrate_utility(data,ch,w,trans,qd):
    """Public household paired gains. No test labels enter this interface."""
    mean,_=moments(data.observed,data.age,ch);x,y=transform(features(data,mean),data.y,trans)
    baseline=np.einsum('shwtd,d->shwt',x,w);base_loss=(baseline-y[None])**2
    groups=group_index(data);estimates=np.zeros((len(qd['query']),20));lower=np.zeros_like(estimates);rows=[]
    for s,q in enumerate(qd['query']):
        updated=mean+q[2]*(qd['readings'][s]-q[1]);xx,_=transform(features(data,updated),data.y,trans)
        pred=np.einsum('shwtd,d->shwt',xx,w);gains=base_loss-(pred-y[None])**2
        for g in range(20):
            mask=(groups==g)&qd['eligible'][s].reshape(groups.shape)
            count=mask.sum(axis=(0,2,3));total=(gains*mask).sum(axis=(0,2,3));valid=count>0
            h=total[valid]/count[valid];assert len(h)>1
            mu=float(h.mean());se=float(h.std(ddof=1)/np.sqrt(len(h)));low=mu-float(student_t.ppf(.95,len(h)-1))*se
            estimates[s,g]=mu;lower[s,g]=low
            rows.append({'source':s,'metadata_group':g,'households':len(h),'calibration_cases':int(count.sum()),
                         'mean_gain':mu,'standard_error':se,'pointwise_t_lower':low,'negative_mean':mu<0})
    return estimates,lower,rows


def acquisition_seed(seed,c,pbudget):
    cfg=c['acquisition_v5'];rows=[];calrows=[];ledger=[];audits=[]
    src=c['acquisition']['sources'];costs=np.array([x['cost'] for x in src])
    for fi,condition in enumerate(cfg['families']):
        family='seasonal' if condition=='seasonal' else 'ar1';target_family='ar2' if condition=='regime_shift' else family
        for ri,(response,interaction) in enumerate(cfg['response_types'].items()):
            tag=100000+fi*10000+ri*1000
            ch,trans,start,cal,pubids=public_model(seed,tag,family,c,interaction)
            train=generate(seed,tag+10,cfg['fit_households'],target_family,condition,True,False,c,interaction)
            test=generate(seed,tag+11,cfg['test_households'],target_family,condition,True,True,c,interaction)
            ids=pubids+train.ids+test.ids;assert len(ids)==len(set(ids))
            tx,ty=transformed(train,ch,trans)
            w,fitdiag=fit_dp(seed,tag+20,tx,ty,start,'full',cfg['private_state_weights'],c,cfg['fit_households'])
            qcal=query_data(seed,tag+21,cal,ch,c);qtest=query_data(seed,tag+22,test,ch,c)
            mu,lower,diagnostics=calibrate_utility(cal,ch,w,trans,qcal)
            common={'seed':seed,'condition':condition,'response_type':response}
            for d in diagnostics:calrows.append({**common,**d})
            calibration_cost=int((qcal['eligible']*costs[:,None]).sum());calibration_queries=int(qcal['eligible'].sum())
            shape=test.observed.shape;n=test.observed.size;mean,var=moments(test.observed,test.age,ch)
            derivative=sensitivity(test,w,trans)
            reduction=np.stack([x[3].ravel() for x in qtest['query']])
            scores={'variance':reduction,'sensitivity':reduction*derivative.ravel()[None]**2,
                    'signed':mu[:,group_index(test).ravel()], 'lcb':lower[:,group_index(test).ravel()]}
            ex,ey=transformed(test,ch,trans);base,_,basepred=losses(w,ex,ey)
            for frac in cfg['budget_units_per_case']:
                budget=int(np.floor(frac*n));forced={k:choose(scores[k],costs,qtest['eligible'],budget,qtest['priority']) for k in ['variance','sensitivity','signed']}
                for price in cfg['prices_per_query_unit']:
                    choices={'none':np.full(n,-1,int),**{k+'_forced':v for k,v in forced.items()}}
                    for key in ['sensitivity','signed','lcb']:
                        choices[key+'_optional']=choose(scores[key],costs,qtest['eligible'],budget,qtest['priority'],True,price)
                    choices['placebo']=forced['sensitivity'].copy()
                    for name in cfg['policies']:
                        choice=choices[name];sel=choice>=0;ix=np.flatnonzero(sel);chosen=choice[sel]
                        update=mean.copy()
                        if name not in ('none','placebo'):
                            for s,q in enumerate(qtest['query']):
                                mask=(choice==s).reshape(shape);changed=mean+q[2]*(qtest['readings'][s]-q[1]);update[mask]=changed[mask]
                        xx,yy=transform(features(test,update),test.y,trans);met,_,pred=losses(w,xx,yy)
                        actual=int(costs[chosen].sum());assert actual<=budget
                        if name=='placebo':assert np.array_equal(pred,basepred)
                        late=int(np.sum(qtest['arrival'][chosen,ix]>qtest['deadline'][ix]));assert late==0
                        assert np.all(qtest['cutoff'][ix]<qtest['target'][ix])
                        label={**common,'budget_per_case':frac,'price':price,'policy':name}
                        rows.append({**label,**met,'decision_cases':n,'budget':budget,'actual_cost':actual,'purchases':len(ix),
                            'fast_purchases':int(np.sum(chosen==0)),'slow_purchases':int(np.sum(chosen==1)),
                            'late_purchases':late,'unused_budget':budget-actual,'calibration_query_cost':calibration_cost,
                            'calibration_queries':calibration_queries,'calibration_households':len(cal.ids),
                            'private_fit_households':len(train.ids),'nominal_fit_epsilon':pbudget['epsilon_per_train_recipe'],
                            'mean_squared_fitted_sensitivity':float(np.mean(derivative**2)),
                            'sensitivity_range':float(derivative.max()-derivative.min()),
                            'same_actions_as_variance':bool(np.array_equal(choice,forced['variance'])),
                            'same_actions_as_sensitivity':bool(np.array_equal(choice,forced['sensitivity'])),
                            'objective_mse_plus_price':met['mse_mean']+price*actual/n,
                            'mse_change_from_none':met['mse_mean']-base['mse_mean'],
                            'clipping_rate':fitdiag['clipping_rate']})
                        for pos in ix[:4]:
                            s=int(choice[pos]);state,house,window,case=np.unravel_index(int(pos),shape)
                            ledger.append({**label,'example_only':True,'household_id':test.ids[house],
                               'state':STATES[state],'window':window,'case':case,'source':src[s]['name'],
                               'measurement_time':int(qtest['cutoff'][pos]),'arrival_time':float(qtest['arrival'][s,pos]),
                               'deadline':float(qtest['deadline'][pos]),'target_time':int(qtest['target'][pos]),
                               'cost':int(costs[s]),'reveals_new_information':name!='placebo'})
            audits.append({**common,'split_ids_disjoint':True,'unique_households':len(ids),'calibration_query_cost':calibration_cost,
                 'calibration_queries':calibration_queries,'calibration_source_family':family,'private_test_family':target_family})
    return {'acquisition':rows,'utility_calibration':calrows,'query_examples':ledger,'acquisition_audits':audits}
