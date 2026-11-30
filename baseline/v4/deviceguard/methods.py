"""DeviceGuard v4. Public observation models and household DP adaptation.

The v3 numerical optimizer and v2 accountant are read-only dependencies.
All inference interfaces accept observations/ages, never latent test values.
"""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
import sys
sys.dont_write_bytecode=True
import copy
import importlib.util
from dataclasses import dataclass
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
_path=HERE.parents[1]/'v3'/'deviceguard'/'methods.py'
_spec=importlib.util.spec_from_file_location('deviceguard_v3_readonly',_path)
old=importlib.util.module_from_spec(_spec);sys.modules[_spec.name]=old;_spec.loader.exec_module(old)
accountant=old.ref
STATES=('normal','stale','missing')
standardize,transform,statistics,fit_ridge,adapt,losses=(old.standardize,old.transform,old.statistics,old.fit_ridge,old.adapt,old.losses)

def random(seed,tag,c):
    return np.random.default_rng(np.random.SeedSequence([c['rng_namespace'],int(seed),int(tag)]))

@dataclass
class Data:
    ids:list[str]
    base:np.ndarray
    y:np.ndarray
    weather:np.ndarray
    history:np.ndarray
    observed:np.ndarray
    age:np.ndarray
    current:np.ndarray
    cutoff:np.ndarray
    target_time:np.ndarray
    family:str

def true_covariance(family,c):
    """Simulation/oracle-only routine. Learned channel never receives family."""
    pc=c['processes'];L=c['maximum_covariance_lag'];r=np.empty(L+1);r[0]=1.
    if family=='ar1':r=pc['ar1_rho']**np.arange(L+1)
    elif family=='ar2':
        a,b=pc['ar2_phi1'],pc['ar2_phi2'];r[1]=a/(1-b)
        for k in range(2,L+1):r[k]=a*r[k-1]+b*r[k-2]
    elif family=='seasonal':
        k=np.arange(L+1);f=pc['seasonal_variance_fraction']
        r=f*np.cos(2*np.pi*k/pc['seasonal_period'])+(1-f)*pc['seasonal_noise_rho']**k
    else:raise ValueError(family)
    ix=np.arange(L+1);return r[np.abs(ix[:,None]-ix[None,:])]

def process(rng,shape,family,c):
    pc=c['processes']
    if family=='ar1':return old.ar(rng,shape,pc['ar1_rho'])
    if family=='seasonal':
        f=pc['seasonal_variance_fraction'];phase=2*np.pi*np.arange(shape[-1])/pc['seasonal_period']
        u,v=rng.normal(size=shape[:-1]+(1,)),rng.normal(size=shape[:-1]+(1,))
        return np.sqrt(f)*(u*np.cos(phase)+v*np.sin(phase))+np.sqrt(1-f)*old.ar(rng,shape,pc['seasonal_noise_rho'])
    a,b=pc['ar2_phi1'],pc['ar2_phi2'];burn=pc['ar2_burn_in']
    r1=a/(1-b);r2=a*r1+b;innovation=1-a*r1-b*r2
    assert innovation>0
    x=np.zeros(shape[:-1]+(shape[-1]+burn,));z=np.sqrt(innovation)*rng.normal(size=x.shape)
    for k in range(2,x.shape[-1]):x[...,k]=a*x[...,k-1]+b*x[...,k-2]+z[...,k]
    return x[...,burn:]

def generate(seed,tag,n,family,condition,private,test,c):
    rng=random(seed,tag,c);w,h,L=c['windows_per_household'],c['cases_per_window'],c['maximum_covariance_lag']
    lead=c['forecast_lead'];shape=(n,w,h);pc=c['population'];oc=c['observation']
    bias=rng.normal(0,.32,(n,1,1));scale=np.exp(rng.normal(0,.14,(n,1,1)))
    si=np.broadcast_to(np.sin(2*np.pi*np.arange(h)/h),shape);co=np.broadcast_to(np.cos(2*np.pi*np.arange(h)/h),shape)
    past=.55*old.ar(rng,shape,.82)+scale*si+bias;second=.65*past+.5*rng.normal(size=shape)
    history=process(rng,(n,w,h+L),family,c);weather=history[...,L:]
    target=np.broadcast_to(L+np.arange(h),shape);cutoff=target-lead
    current=np.take_along_axis(history,cutoff,axis=-1)
    ages=c['test_ages'] if test else c['observed_training_ages'];astale=rng.choice(ages,size=shape)
    lagged=np.take_along_axis(history,cutoff-astale,axis=-1)
    sd=oc['shifted_stale_noise_sd'] if private and condition=='sensor_shift' else oc['stale_noise_sd']
    observed=np.stack([current+oc['normal_noise_sd']*rng.normal(size=shape),lagged+sd*rng.normal(size=shape),np.zeros(shape)])
    age=np.stack([np.zeros(shape),astale,np.full(shape,L+1)])
    beta=pc['private_weather_beta'] if private else pc['public_weather_beta'];intercept=pc['private_intercept'] if private else pc['public_intercept']
    bp=pc['outside_span_past_beta'] if private and condition=='response_shift' else pc['past_beta']
    y=intercept+bias+bp*past+beta*weather+.45*si+.20*co+.12*past*si+pc['outcome_noise_sd']*rng.normal(size=shape)
    base=np.stack([np.ones(shape),past,second,si,co,past*si],axis=-1)
    return Data([f'v4_{seed}_{tag}_{i}' for i in range(n)],base,y,weather,history,observed,age,current,cutoff,target,family)

def hat_basis(age,knots):
    a=np.clip(np.asarray(age).ravel(),knots[0],knots[-1]);knots=np.asarray(knots,float)
    j=np.clip(np.searchsorted(knots,a,side='right')-1,0,len(knots)-2)
    z=(a-knots[j])/(knots[j+1]-knots[j]);B=np.zeros((len(a),len(knots)))
    B[np.arange(len(a)),j]=1-z;B[np.arange(len(a)),j+1]=z
    return B

def fit_channels(public,c):
    """Identical information contract for all predictors. No family/y accessed."""
    L=c['maximum_covariance_lag'];h=c['cases_per_window'];lead=c['forecast_lead']
    mu=float(public.history.mean());p=float(np.mean((public.history-mu)**2))
    prev,nxt=public.history[...,:-1]-mu,public.history[...,1:]-mu
    rho=float(np.clip(np.sum(prev*nxt)/np.sum(prev*prev),-.995,.995))
    vectors=np.stack([public.history[...,L-k:L-k+h] for k in range(L+1)],axis=-1).reshape(-1,L+1)-mu
    S=vectors.T@vectors/len(vectors);shrink=c['channel']['covariance_shrinkage']
    S=(1-shrink)*S+shrink*np.diag(np.diag(S))
    target=L+np.arange(h)[None,None,:];current=np.take_along_axis(public.history,target+np.zeros_like(public.age[0],dtype=int)-lead,axis=-1)
    lagged=np.take_along_axis(public.history,target-lead-public.age[1].astype(int),axis=-1)
    rn=float(np.mean((public.observed[0]-current)**2));rs=float(np.mean((public.observed[1]-lagged)**2))
    common={'mu':mu,'normal_r':max(rn,1e-8),'stale_r':max(rs,1e-8),'lead':lead,'calibration':np.ones(3)}
    ix=np.arange(L+1);arS=p*rho**np.abs(ix[:,None]-ix[None,:])
    age_grid=np.arange(c['channel']['age_knots'][-1]+1);k=lead+age_grid
    B=hat_basis(age_grid,c['channel']['age_knots']);denom=S[k,k]+rs;cov=S[0,k]
    D=np.diff(np.eye(B.shape[1]),n=2,axis=0)
    coef=np.linalg.solve(B.T@(denom[:,None]*B)+c['channel']['age_curvature_penalty']*(D.T@D)+1e-9*np.eye(B.shape[1]),B.T@cov)
    return {
        'ar1':{**common,'kind':'ar1','S':arS,'rho':rho},
        'empirical_covariance':{**common,'kind':'empirical_covariance','S':S},
        'age_regression':{**common,'kind':'age_regression','S':S,'knots':np.asarray(c['channel']['age_knots']),'coef':coef}}

def moments(observed,age,ch):
    S,mu=ch['S'],ch['mu'];m=np.empty_like(observed);v=np.empty_like(observed)
    for si in range(2):
        k=(ch['lead']+age[si]).astype(int);denom=S[k,k]+ch['normal_r' if si==0 else 'stale_r'];cov=S[0,k]
        if ch['kind']=='age_regression' and si==1:
            gain=(hat_basis(age[si],ch['knots'])@ch['coef']).reshape(age[si].shape)
        else:gain=cov/denom
        m[si]=mu+gain*(observed[si]-mu)
        v[si]=S[0,0]-2*gain*cov+gain*gain*denom
    m[2]=mu;v[2]=S[0,0]
    return m,np.maximum(v,1e-6)

def calibrate(ch,public):
    m,v=moments(public.observed,public.age,ch)
    ch=copy.deepcopy(ch);ch['calibration']=np.mean((m-public.weather[None])**2,axis=(1,2,3))/v.mean(axis=(1,2,3))
    return ch

def features(data,mean):
    b=np.broadcast_to(data.base,(3,)+data.base.shape);stale=np.zeros_like(mean);stale[1]=1;missing=np.zeros_like(mean);missing[2]=1
    return np.stack([b[...,0],b[...,1],b[...,2],b[...,3],b[...,4],mean,stale,missing,mean*b[...,3],b[...,5],mean*stale],axis=-1)

def channel_audit(seed,condition,predictor,split,data,ch):
    m,v=moments(data.observed,data.age,ch);rows=[]
    for si,state in enumerate(STATES):
        error=m[si]-data.weather;cal=v[si]*ch['calibration'][si]
        rows.append({'seed':seed,'condition':condition,'predictor':predictor,'split':split,'state':state,
          'latent_mse':float(np.mean(error**2)),'latent_bias':float(error.mean()),'raw_variance':float(v[si].mean()),
          'calibrated_variance':float(cal.mean()),'calibration_factor':float(ch['calibration'][si]),
          'raw_coverage90':float(np.mean(np.abs(error)<=1.6448536269514722*np.sqrt(v[si]))),
          'calibrated_coverage90':float(np.mean(np.abs(error)<=1.6448536269514722*np.sqrt(cal)))})
    return rows

def basis(p,kind,seed,tag,c):
    if kind=='full':return np.eye(p)
    if kind=='residual2':return np.eye(p)[:,[0,5]]
    if kind=='intercept_random1':
        v=random(seed,tag,c).normal(size=p);v[0]=0;v/=np.linalg.norm(v)
        return np.stack([np.eye(p)[:,0],v],axis=1)
    raise ValueError(kind)

def draws(seed,tag,n,k,c,steps=None):
    rng=random(seed,tag,c);pc=c['private_mechanism'];steps=pc['steps'] if steps is None else steps
    return rng.random((steps,n))<pc['poisson_probability'],rng.normal(size=(steps,k))

def shrink(full,start,B,alpha):
    delta=full-start;inside=B@(B.T@delta)
    return start+inside+alpha*(delta-inside)

def privacy(c):
    pc=c['private_mechanism'];orders=np.arange(2,129);base=pc['steps']*accountant.poisson_gaussian_rdp(pc['poisson_probability'],pc['noise_multiplier'],orders)
    conv=np.log(1/pc['delta'])/(orders-1);target=float(np.min(base+conv));probe=c['probe']
    probe_rdp=orders/(2*probe['noise_multiplier']**2)
    lo,hi=pc['noise_multiplier'],10.
    for _ in range(55):
        mid=(lo+hi)/2;rdp=pc['steps']*accountant.poisson_gaussian_rdp(pc['poisson_probability'],mid,orders)+probe_rdp
        if np.min(rdp+conv)>target:lo=mid
        else:hi=mid
    probe_total=pc['steps']*accountant.poisson_gaussian_rdp(pc['poisson_probability'],hi,orders)+probe_rdp
    return {'epsilon_per_baseline_recipe':target,'delta':pc['delta'],'probe_train_sigma':hi,
       'probe_epsilon':float(np.min(probe_total+conv)),
       'epsilon_joint_nine_baseline_fits_same_condition':float(np.min(9*base+conv)),
       'epsilon_joint_nine_plus_probe_same_condition':float(np.min(9*base+probe_total+conv)),
       'order':int(orders[np.argmin(base+conv)])}

def noisy_probe(gram,cross,w,B,rng,probe,n_fixed):
    g=np.einsum('hij,j->hi',gram,w)-cross;g=g-(g@B)@B.T
    norms=np.linalg.norm(g,axis=1);g*=np.minimum(1,probe['clip_C']/np.maximum(norms,1e-20))[:,None]
    released=g.sum(axis=0)/n_fixed+probe['noise_multiplier']*probe['clip_C']/n_fixed*rng.normal(size=len(w))
    released-=B@(B.T@released);norm=float(np.linalg.norm(released))
    threshold=probe['threshold_standard_deviations']*probe['noise_multiplier']*probe['clip_C']/n_fixed*np.sqrt(len(w)-B.shape[1])
    expand=norm>threshold
    out=np.column_stack([B,released/norm]) if expand else B.copy()
    return out,{'probe_noisy_norm':norm,'probe_threshold':float(threshold),'probe_expanded':bool(expand)}

def fit_probe(seed,tag,gram,cross,start,B,c,pbudget):
    config=copy.deepcopy(c);config['private_mechanism']['noise_multiplier']=pbudget['probe_train_sigma'];p=c['probe']
    m,z=draws(seed,tag,len(gram),len(start),c,p['first_steps']);stage1,_=adapt(gram,cross,start,B,m,z,config)
    # Fixed public normalizer protects add/remove household adjacency.
    Bnew,diag=noisy_probe(gram,cross,stage1,B,random(seed,tag+1,c),p,c['households']['private_train'])
    m,z=draws(seed,tag+2,len(gram),len(start),c,p['second_steps']);out,ad=adapt(gram,cross,stage1,Bnew,m,z,config)
    return out,{**ad,**diag,'probe_epsilon':pbudget['probe_epsilon']}

def run_seed(seed,c,pbudget):
    from acquisition_v4 import acquire
    sizes=c['households'];weights=np.asarray(c['train_state_weights']);public={};all_ids=[]
    result={k:[] for k in ('rows','households','channel_diagnostics','fitted_channels','public_audit','acquisition','query_examples','selection','probe')}
    for fi,family in enumerate(('ar1','ar2','seasonal')):
        ds={k:generate(seed,100+fi*20+i,sizes[k],family,'public',False,k=='public_audit',c)
            for i,k in enumerate(('public_fit','public_channel','public_calibration','public_selection','public_audit'))}
        all_ids.extend(i for d in ds.values() for i in d.ids)
        channels={name:calibrate(ch,ds['public_calibration']) for name,ch in fit_channels(ds['public_channel'],c).items()};models={}
        for name,ch in channels.items():
            xx=np.concatenate([features(ds[k],moments(ds[k].observed,ds[k].age,ch)[0]) for k in ('public_fit','public_channel')],axis=1)
            yy=np.concatenate([ds[k].y for k in ('public_fit','public_channel')],axis=0)
            trans=standardize(xx,yy);xx,yy=transform(xx,yy,trans);H,b=statistics(xx,yy,weights);start=fit_ridge(H,b,c['ridge_penalty'])
            audit=ds['public_audit'];ax,ay=transform(features(audit,moments(audit.observed,audit.age,ch)[0]),audit.y,trans)
            met,_,_=losses(start,ax,ay);result['public_audit'].append({'seed':seed,'family':family,'predictor':name,**met})
            sel=ds['public_selection'];sx,sy=transform(features(sel,moments(sel.observed,sel.age,ch)[0]),sel.y,trans)
            models[name]=(trans,start,sx,sy)
            result['fitted_channels'].append({'seed':seed,'family':family,'predictor':name,'mu':ch['mu'],'variance':float(ch['S'][0,0]),
               'normal_r':ch['normal_r'],'stale_r':ch['stale_r'],'gain_lag6':float(ch['S'][0,6]/(ch['S'][6,6]+ch['normal_r'])),
               'gain_lag18':float(ch['S'][0,18]/(ch['S'][18,18]+ch['stale_r'])),
               'minimum_covariance_eigenvalue':float(np.linalg.eigvalsh(ch['S']).min())})
        public[family]=(ds,channels,models)
    for ci,condition in enumerate(c['conditions']):
        pf=condition if condition in ('ar2','seasonal') else 'ar1';tf='ar2' if condition=='regime_shift' else pf
        ds,channels,models=public[pf]
        train=generate(seed,400+ci*2,sizes['private_train'],tf,condition,True,False,c)
        test=generate(seed,401+ci*2,sizes['private_test'],tf,condition,True,True,c);all_ids.extend(train.ids+test.ids)
        for pi,name in enumerate(c['predictors']):
            ch=channels[name];trans,start,sx,sy=models[name]
            for split,d in [('public_audit',ds['public_audit']),('private_test',test)]:result['channel_diagnostics'].extend(channel_audit(seed,condition,name,split,d,ch))
            tx,ty=transform(features(train,moments(train.observed,train.age,ch)[0]),train.y,trans)
            ex,ey=transform(features(test,moments(test.observed,test.age,ch)[0]),test.y,trans)
            H,b=statistics(tx,ty,weights);p=len(start);B=basis(p,'residual2',seed,0,c);tag=1000+100*ci+10*pi
            fits={'frozen':(start.copy(),{'adapted_parameters':0,'clipping_rate':0.,'frozen_complement_max':0.})}
            for mi,kind in enumerate(('full','residual2','intercept_random1')):
                P=basis(p,kind,seed,700+ci,c);m,z=draws(seed,tag+mi,len(train.ids),p,c)
                fits['dp_'+kind]=adapt(H,b,start,P,m,z,c)
                if kind in ('full','residual2'):fits['nonprivate_'+kind]=adapt(H,b,start,P,m,z,c,True)
            full=fits['dp_full'][0];alphas=c['shrink_alphas'];variants=[shrink(full,start,B,a) for a in alphas]
            sel_scores=[losses(f,sx,sy)[0]['mse_mean'] for f in variants];test_scores=[losses(f,ex,ey)[0]['mse_mean'] for f in variants]
            ps,osel=int(np.argmin(sel_scores)),int(np.argmin(test_scores))
            diag={'adapted_parameters':p,'clipping_rate':fits['dp_full'][1]['clipping_rate'],'frozen_complement_max':0.}
            for a,f in zip(alphas,variants):fits[f'shrink_{round(100*a)}']=(f,diag)
            fits['shrink_public_selected']=(variants[ps],diag);fits['shrink_test_oracle']=(variants[osel],diag)
            result['selection'].append({'seed':seed,'condition':condition,'predictor':name,'public_alpha':alphas[ps],'test_oracle_alpha':alphas[osel],
                 'public_selector_mse':sel_scores[ps],'test_oracle_mse':test_scores[osel],'full_dp_fit_count':1,
                 'selection_uses_private_labels':False})
            for method in c['methods']:
                f,d=fits[method];met,hh,_=losses(f,ex,ey);key={'seed':seed,'condition':condition,'predictor':name,'method':method}
                result['rows'].append({**key,**met,**d,'parameters':p,'public_fit_outcome_households':256,'public_selector_outcome_households':128,
                    'public_channel_households':128,'public_calibration_households':128,'protected_train_households':256,
                    'privacy_status':'public_only' if method=='frozen' else 'nonprivate_diagnostic' if method.startswith('nonprivate') else 'test_selected_diagnostic' if method=='shrink_test_oracle' else 'nominal_train_household_dp',
                    'nominal_epsilon':0. if method=='frozen' else None if method.startswith('nonprivate') or method=='shrink_test_oracle' else pbudget['epsilon_per_baseline_recipe']})
                for hi,hid in enumerate(test.ids):result['households'].append({**key,'household_id':hid,**{f'mse_{s}':float(hh[si,hi]) for si,s in enumerate(STATES)}})
            if condition in c['probe']['conditions'] and name==c['probe']['predictor']:
                fit,diag=fit_probe(seed,5000+ci*10,H,b,start,B,c,pbudget);met,_,_=losses(fit,ex,ey)
                result['probe'].append({'seed':seed,'condition':condition,'predictor':name,'method':'dp_probe_expand',**met,**diag,
                    'train_sigma':pbudget['probe_train_sigma'],'full_baseline_mse':losses(full,ex,ey)[0]['mse_mean'],
                    'restricted_baseline_mse':losses(fits['dp_residual2'][0],ex,ey)[0]['mse_mean']})
            if condition in c['acquisition']['conditions'] and name==c['acquisition']['predictor']:
                ar,ledger=acquire(seed,ci,test,ch,full,trans,c);result['acquisition'].extend(ar);result['query_examples'].extend(ledger)
    assert len(all_ids)==len(set(all_ids))
    result['audit']={'seed':seed,'all_split_ids_disjoint':True,'unique_households':len(all_ids),
        'public_families':3,'public_training_and_channel_outcomes_per_family':256,'public_selection_outcomes_per_family':128,
        'public_latent_channel_and_calibration_households_per_family':256,'public_assessment_households_per_family':128}
    return result
