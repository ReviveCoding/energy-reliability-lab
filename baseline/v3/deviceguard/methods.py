"""Read-only v2 dependency; all new implementation and output live in v3."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'v2' / 'deviceguard'))
import reference_v1 as ref

STATES = ('normal', 'stale', 'missing')


def random(seed, tag, config):
    return np.random.default_rng(np.random.SeedSequence([config['rng_namespace'], seed, tag]))


@dataclass
class Data:
    ids: list[str]
    base: np.ndarray
    y: np.ndarray
    weather: np.ndarray
    history: np.ndarray
    observed: np.ndarray
    age: np.ndarray
    refresh: np.ndarray
    family: str


def ar(rng, shape, rho):
    x = rng.normal(size=shape)
    for t in range(1, shape[-1]):
        x[..., t] = rho * x[..., t - 1] + np.sqrt(1-rho*rho) * x[..., t]
    return x


def generate(seed, tag, n, family, condition, private, config):
    rng = random(seed, tag, config)
    w, h, lag = config['windows_per_household'], config['horizon'], config['maximum_lag']
    wc, pc = config['weather'], config['population']
    shape = (n, w, h)
    bias = rng.normal(0, .32, (n, 1, 1))
    scale = np.exp(rng.normal(0, .14, (n, 1, 1)))
    sin = np.broadcast_to(np.sin(2*np.pi*np.arange(h)/h), shape)
    cos = np.broadcast_to(np.cos(2*np.pi*np.arange(h)/h), shape)
    past = .55*ar(rng, shape, .82) + scale*sin + bias
    second = .65*past + .5*rng.normal(size=shape)
    history = np.sqrt(wc['stationary_variance'])*ar(rng, (n,w,h+lag), wc['rho'])
    weather = history[..., lag:]
    normal = weather + wc['normal_noise_sd']*rng.normal(size=shape)
    ages = config['unseen_ages'] if condition == 'lag_unseen_age' else config['public_seen_ages']
    age_stale = rng.choice(ages, size=shape)
    if family == 'corruption':
        stale = wc['corruption_loading']*weather + wc['corruption_noise_sd']*rng.normal(size=shape)
    else:
        lagged = np.take_along_axis(history, lag+np.arange(h)[None,None,:]-age_stale, axis=-1)
        noise_sd = wc['mismatch_lag_noise_sd'] if condition == 'lag_noise_mismatch' else wc['lag_noise_sd']
        stale = lagged + noise_sd*rng.normal(size=shape)
    observed = np.stack([normal, stale, np.zeros(shape)])
    age = np.stack([np.zeros(shape), age_stale, np.full(shape, lag+1)])
    beta = pc['private_weather_beta'] if private else pc['public_weather_beta']
    intercept = pc['private_intercept'] if private else pc['public_intercept']
    past_beta = pc['outside_span_past_beta'] if condition == 'lag_outside_residual_span' else pc['past_beta']
    y = (intercept+bias+past_beta*past+beta*weather+.45*sin+.20*cos
         +.12*past*sin+pc['outcome_noise_sd']*rng.normal(size=shape))
    base = np.stack([np.ones(shape), past, second, sin, cos, past*sin], axis=-1)
    refresh = weather[None,...]+wc['refresh_noise_sd']*rng.normal(size=observed.shape)
    ids = [f'v3_{seed}_{tag}_{i}' for i in range(n)]
    return Data(ids, base, y, weather, history, observed, age, refresh, family)


def fit_channel(public, config):
    """Only paired public observations and public latent histories enter here."""
    mu = float(public.history.mean())
    p = float(np.mean((public.history-mu)**2))
    prev, nxt = public.history[...,:-1]-mu, public.history[...,1:]-mu
    rho = float(np.clip(np.sum(prev*nxt)/np.sum(prev*prev), -.995, .995))
    normal_r = float(np.mean((public.observed[0]-public.weather)**2))
    if public.family == 'corruption':
        x, y = public.weather-mu, public.observed[1]
        a = float(np.sum(x*(y-y.mean()))/np.sum(x*x))
        offset = float(y.mean()-a*public.weather.mean())
        stale_r = float(np.mean((y-offset-a*public.weather)**2))
    else:
        h, lag = config['horizon'], config['maximum_lag']
        lagged = np.take_along_axis(public.history, lag+np.arange(h)[None,None,:]-public.age[1].astype(int), axis=-1)
        a, offset = 1., float(np.mean(public.observed[1]-lagged))
        stale_r = float(np.mean((public.observed[1]-lagged-offset)**2))
    return {'mu':mu, 'variance':max(p,1e-8), 'rho':rho, 'normal_r':max(normal_r,1e-8),
            'a':a, 'offset':offset, 'stale_r':max(stale_r,1e-8), 'family':public.family,
            'source':'public_channel', 'households':len(public.ids)}


def oracle_channel(family, condition, config):
    wc = config['weather']
    return {'mu':0., 'variance':wc['stationary_variance'], 'rho':wc['rho'],
            'normal_r':wc['normal_noise_sd']**2, 'a':wc['corruption_loading'] if family=='corruption' else 1.,
            'offset':0., 'stale_r':(wc['corruption_noise_sd'] if family=='corruption' else
               wc['mismatch_lag_noise_sd'] if condition=='lag_noise_mismatch' else wc['lag_noise_sd'])**2,
            'family':family, 'source':'known_simulation_diagnostic', 'households':0}


def moments(observed, age, channel):
    """No targets or latent weather are arguments; observation gain need not <=1."""
    p, mu = channel['variance'], channel['mu']
    gain0 = p/(p+channel['normal_r'])
    m0 = mu+gain0*(observed[0]-mu)
    v0 = np.full_like(m0,p-p*gain0)
    if channel['family']=='corruption':
        a = channel['a']
        gain = p*a/(p*a*a+channel['stale_r'])
        m1 = mu+gain*(observed[1]-channel['offset']-a*mu)
        v1 = np.full_like(m1,p-gain*a*p)
    else:
        cov = p*np.power(channel['rho'],age[1])
        gain = cov/(p+channel['stale_r'])
        m1 = mu+gain*(observed[1]-channel['offset']-mu)
        v1 = p-cov*gain
    return np.stack([m0,m1,np.full_like(m0,mu)]), np.maximum(0,np.stack([v0,v1,np.full_like(m0,p)]))


def features(data, representation, channel, posterior_override=None):
    weather = data.observed
    if representation in ('posterior','oracle_posterior'):
        weather = moments(data.observed,data.age,channel)[0] if posterior_override is None else posterior_override
    b = np.broadcast_to(data.base, (3,)+data.base.shape)
    stale = np.zeros_like(weather); stale[1]=1
    missing = np.zeros_like(weather); missing[2]=1
    x = np.stack([b[...,0],b[...,1],b[...,2],b[...,3],b[...,4],weather,stale,missing,
                  weather*b[...,3],b[...,5],weather*stale],axis=-1)
    if representation=='raw_age':
        a=np.where(missing,0,data.age)/3.
        x=np.concatenate([x,(weather*a)[...,None],(weather*a*a)[...,None]],axis=-1)
    return x


def standardize(x,y):
    mean=x.mean(axis=(0,1,2,3)); sd=x.std(axis=(0,1,2,3))
    mean[0]=0.;sd[0]=1.;sd=np.maximum(sd,.05)
    ym=float(y.mean());ys=float(y.std())
    return {'feature_mean':mean,'feature_sd':sd,'target_mean':ym,'target_sd':ys}


def transform(x,y,t):
    return (x-t['feature_mean'])/t['feature_sd'],(y-t['target_mean'])/t['target_sd']


def statistics(x,y,weights):
    s,n,w,h,p=x.shape
    xx=x.reshape(s,n,w*h,p); yy=y.reshape(n,w*h)
    gram=np.einsum('s,shni,shnj->hij',weights,xx,xx)/(w*h)
    cross=np.einsum('s,shni,hn->hi',weights,xx,yy)/(w*h)
    return gram,cross


def fit_ridge(gram,cross,penalty):
    reg=penalty*np.eye(gram.shape[-1]);reg[0,0]=0
    return np.linalg.solve(gram.mean(axis=0)+reg,cross.mean(axis=0))


def basis(p,kind,seed,config):
    if kind in ('dp_full','nonprivate_full'):
        return np.eye(p)
    if kind=='dp_residual2':
        return np.eye(p)[:,[0,5]]
    if kind=='dp_random2':
        q,_=np.linalg.qr(random(seed,770,config).normal(size=(p,2)))
        return q
    raise ValueError(kind)


def dp_draws(seed,condition_index,n,config):
    pc=config['private_mechanism'];rng=random(seed,800+condition_index,config)
    return rng.random((pc['steps'],n))<pc['poisson_probability'],rng.normal(size=(pc['steps'],13))


def adapt(gram,cross,start,projection,masks,noise,config,nonprivate=False):
    """A real k-dimensional mechanism; frozen complement never receives noise."""
    pc=config['private_mechanism']; k=projection.shape[1]
    reduced_h=np.einsum('pi,hpq,qj->hij',projection,gram,projection)
    reduced_b=(cross-np.einsum('hij,j->hi',gram,start))@projection
    theta=np.zeros(k); count=0;clipped=0
    for selected,z in zip(masks,noise):
        g=np.einsum('hij,j->hi',reduced_h[selected],theta)-reduced_b[selected]
        norms=np.linalg.norm(g,axis=-1)
        scales=np.minimum(1.,pc['clip_C']/np.maximum(norms,np.finfo(float).tiny))
        count+=len(g);clipped+=int(np.sum(scales<1))
        if nonprivate:
            update=g.sum(axis=0)
        else:
            update=(g*scales[:,None]).sum(axis=0)+pc['noise_multiplier']*pc['clip_C']*z[:k]
        theta-=pc['learning_rate']/pc['fixed_public_normalizer']*update
    result=start+projection@theta
    complement=result-start-projection@(projection.T@(result-start))
    return result,{'clipping_rate':clipped/max(count,1),'adapted_parameters':k,
                   'frozen_complement_max':float(np.max(np.abs(complement)))}


def losses(w,x,y):
    pred=np.einsum('shwtd,d->shwt',x,w)
    by_house=((pred-y[None,...])**2).mean(axis=(2,3));by_state=by_house.mean(axis=1)
    return {'mse_mean':float(by_state.mean()),'mse_worst':float(by_state.max()),
            **{f'mse_{s}':float(by_state[i]) for i,s in enumerate(STATES)},
            'household_p95_worst':float(np.quantile(by_house.max(axis=0),.95))},by_house,pred


def top_budget(score,budget,priority):
    order=np.lexsort((priority,-np.asarray(score).ravel()))
    selected=np.zeros(score.size,dtype=bool);selected[order[:budget]]=True
    return selected.reshape(score.shape)


def acquire(seed,data,channel,true_channel,w,t,config):
    ac=config['acquisition']; mean,var=moments(data.observed,data.age,channel)
    _,oracle_var=moments(data.observed,data.age,true_channel)
    n=mean.size;budget=int(np.floor(ac['budget_fraction']*n))
    priority=random(seed,910,config).random(n)
    rr=ac['refresh_noise_sd']**2
    beta=config['population']['public_weather_beta']
    voi=beta*beta*var*var/(var+rr)
    score={'age':data.age,'variance':var,'voi':voi,'oracle_channel_voi':beta*beta*oracle_var*oracle_var/(oracle_var+rr)}
    selected={k:top_budget(v,budget,priority) for k,v in score.items()}
    periodic=np.zeros(n,dtype=bool);periodic[np.floor(np.arange(budget)*n/budget).astype(int)]=True
    selected['periodic']=periodic.reshape(mean.shape)
    selected['placebo']=selected['voi'].copy();selected['none']=np.zeros_like(mean,dtype=bool)
    assert np.array_equal(selected['variance'],selected['voi'])
    before_x,before_y=transform(features(data,'posterior',channel),data.y,t)
    before_metrics,_,before_pred=losses(w,before_x,before_y)
    rows=[]
    for policy in ac['policies']:
        chosen=selected[policy]
        updated=mean.copy()
        if policy not in ('none','placebo'):
            gain=var/(var+rr)
            refreshed=mean+gain*(data.refresh-mean)
            updated[chosen]=refreshed[chosen]
        # Origin-state indicators are retained: this is posterior augmentation of
        # the same view, not an untrained change in state-intercept semantics.
        xx,yy=transform(features(data,'posterior',channel,updated),data.y,t)
        metrics,_,pred=losses(w,xx,yy)
        if policy=='placebo':
            assert np.array_equal(pred,before_pred)
        rows.append({'seed':seed,'policy':policy,'purchases':int(chosen.sum()),'decision_cases':n,
                     'budget':budget,'mse_change_from_none':metrics['mse_mean']-before_metrics['mse_mean'],
                     'same_selection_as_variance':bool(np.array_equal(chosen,selected['variance'])),**metrics})
    return rows


def run_seed(seed,config):
    sizes=config['households_per_family'];weights=np.asarray(config['train_state_weights'])
    family_models={};channel_rows=[];all_ids=[];public_models=[]
    for fi,family in enumerate(('corruption','lag')):
        public={k:generate(seed,100+fi*20+i,sizes[k],family,'public',False,config)
                for i,k in enumerate(('public_fit','public_channel','public_audit'))}
        all_ids.extend(h for d in public.values() for h in d.ids)
        channel=fit_channel(public['public_channel'],config)
        channel_rows.append({'seed':seed,'family':family,**channel})
        models={}
        for rep in config['representations']:
            pub_channel=oracle_channel(family,'public',config) if rep=='oracle_posterior' else channel
            xx=np.concatenate([features(public[k],rep,pub_channel) for k in ('public_fit','public_channel')],axis=1)
            yy=np.concatenate([public[k].y for k in ('public_fit','public_channel')],axis=0)
            t=standardize(xx,yy);xx,yy=transform(xx,yy,t)
            gram,cross=statistics(xx,yy,weights);start=fit_ridge(gram,cross,config['public_ridge_penalty'])
            audit=public['public_audit'];ax,ay=transform(features(audit,rep,pub_channel),audit.y,t)
            metrics,_,_=losses(start,ax,ay)
            public_models.append({'seed':seed,'family':family,'representation':rep,**metrics})
            models[rep]=(t,start)
        family_models[family]=(channel,models)
    rows=[];household_rows=[];acquisition=[];channel_diagnostics=[]
    for ci,condition in enumerate(config['conditions']):
        family='corruption' if condition=='corruption_matched' else 'lag'
        channel,models=family_models[family]
        train=generate(seed,400+ci*2,sizes['private_train'],family,condition,True,config)
        test=generate(seed,401+ci*2,sizes['private_test'],family,condition,True,config)
        all_ids.extend(train.ids+test.ids)
        true_channel=oracle_channel(family,condition,config)
        for channel_name,ch in [('public_fitted',channel),('oracle',true_channel)]:
            m,v=moments(test.observed,test.age,ch)
            for si,state in enumerate(STATES):
                channel_diagnostics.append({'seed':seed,'condition':condition,'channel':channel_name,'state':state,
                    'latent_mse':float(np.mean((m[si]-test.weather)**2)),
                    'predicted_variance':float(v[si].mean()),'latent_bias':float((m[si]-test.weather).mean())})
        masks,noise=dp_draws(seed,ci,len(train.ids),config)
        for rep in config['representations']:
            ch=true_channel if rep=='oracle_posterior' else channel
            t,start=models[rep]
            tx,ty=transform(features(train,rep,ch),train.y,t)
            ex,ey=transform(features(test,rep,ch),test.y,t)
            gram,cross=statistics(tx,ty,weights)
            for method in config['adaptation'][rep]:
                if method=='frozen':
                    fit=start.copy();diag={'adapted_parameters':0,'clipping_rate':0.,'frozen_complement_max':0.}
                else:
                    proj=basis(len(start),method,seed,config)
                    fit,diag=adapt(gram,cross,start,proj,masks,noise,config,method=='nonprivate_full')
                metrics,hh,_=losses(fit,ex,ey)
                key={'seed':seed,'condition':condition,'representation':rep,'method':method}
                normal_slope=fit[5]*t['target_sd']/t['feature_sd'][5]
                stale_slope=normal_slope+fit[10]*t['target_sd']/t['feature_sd'][10]
                rows.append({**key,**metrics,**diag,'parameters':len(start),'public_outcome_households':256,
                    'public_channel_households':128,'protected_train_households':256,
                    'normal_feature_slope':normal_slope,'stale_feature_slope':stale_slope,
                    'channel_source':ch['source'] if rep in ('posterior','oracle_posterior') else 'not_used'})
                for hi,hid in enumerate(test.ids):
                    household_rows.append({**key,'household_id':hid,
                       **{f'mse_{s}':float(hh[si,hi]) for si,s in enumerate(STATES)}})
                if condition==config['acquisition']['condition'] and rep=='posterior' and method=='dp_full':
                    acquisition=acquire(seed,test,ch,true_channel,fit,t,config)
    assert len(all_ids)==len(set(all_ids))
    return {'rows':rows,'households':household_rows,'channels':channel_rows,'channel_diagnostics':channel_diagnostics,
            'public_audit':public_models,'acquisition':acquisition,
            'audit':{'seed':seed,'unique_household_ids':len(all_ids),'all_split_ids_disjoint':True}}
