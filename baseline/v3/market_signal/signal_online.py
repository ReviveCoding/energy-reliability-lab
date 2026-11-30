from __future__ import annotations
import json
import numpy as np
from common import old,normalize,aggregates,paired
from signal_offline import truth_tables,project_joint

def generate_stream(seed,cfg,scenario):
    rng=np.random.default_rng(seed); nfit=cfg['fit_episodes']; nstream=cfg['stream_episodes']
    priors,laws=truth_tables(cfg)
    groups=rng.integers(cfg['contexts'],size=nfit+nstream)
    y=[]; e1=[]; e2=[]; shift=int(cfg['shift_fraction']*nstream)
    for i,g in enumerate(groups):
        after=i>=nfit+shift
        p=priors[g]
        if after and scenario in ('prior_shift','both_shift'):
            p=.2*p+.8*p[::-1]
        target=int(rng.choice(cfg['target_bins'],p=p)); y.append(target)
        events=[]
        for law in laws:
            eventlaw=law[g,target]
            if after and scenario in ('release_shift','both_shift'):
                eventlaw=.2*eventlaw+.8*np.roll(eventlaw,1)
            events.append(int(rng.choice(cfg['release_events'],p=eventlaw)))
        e1.append(events[0]);e2.append(events[1])
    data=(groups,np.asarray(y),np.asarray(e1),np.asarray(e2))
    return tuple(x[:nfit] for x in data),tuple(x[nfit:] for x in data)

class ClockModel:
    def __init__(self,data,cfg,method):
        self.cfg=cfg; self.method=method
        G,B,E=cfg['contexts'],cfg['target_bins'],cfg['release_events']
        self.cy=np.zeros((G,B)); self.ce1=np.zeros((G,E)); self.ce12=np.zeros((G,E,E)); self.joint=np.zeros((G,E,E,B))
        g,y,e1,e2=data
        np.add.at(self.cy,(g,y),1); np.add.at(self.ce1,(g,e1),1);np.add.at(self.ce12,(g,e1,e2),1);np.add.at(self.joint,(g,e1,e2,y),1)
        self.receipts=set();self.event_updates=0;self.target_updates=0;self.maximum_coherence_error=0.

    def discount(self):
        factor=self.cfg['forgetting_factor']
        if self.method in ('mature_only','two_clock'):
            for x in (self.cy,self.ce1,self.ce12,self.joint): x*=factor
        elif self.method=='event_only':
            self.ce1*=factor;self.ce12*=factor

    def root(self,g):
        a=self.cfg['pseudocount']; prior=normalize(self.cy[g]+a); release=normalize(self.ce1[g]+a)
        J,error,_=project_joint(self.joint[g].sum(1)+a,prior,release,self.cfg['projection_tolerance'])
        self.maximum_coherence_error=max(self.maximum_coherence_error,error)
        return prior,release,normalize(J)

    def second(self,g,e1,parent):
        a=self.cfg['pseudocount']; release=normalize(self.ce12[g,e1]+a)
        J,error,_=project_joint(self.joint[g,e1]+a,parent,release,self.cfg['projection_tolerance'])
        self.maximum_coherence_error=max(self.maximum_coherence_error,error)
        return release,normalize(J)

    def receive(self,kind,origin,time,g,e1=None,e2=None,y=None):
        expected={'e1':self.cfg['event1_delay'],'e2':self.cfg['event2_delay'],'y':self.cfg['target_delay']}[kind]
        if time<origin+expected: raise ValueError('Feedback has not arrived')
        key=(kind,origin)
        if key in self.receipts: raise ValueError('Duplicate feedback')
        self.receipts.add(key)
        age_weight=self.cfg['forgetting_factor']**(time-origin)
        if kind=='e1' and self.method in ('two_clock','event_only'):
            self.ce1[g,e1]+=age_weight;self.event_updates+=1
        elif kind=='e2' and self.method in ('two_clock','event_only'):
            self.ce12[g,e1,e2]+=age_weight;self.event_updates+=1
        elif kind=='y' and self.method in ('two_clock','mature_only'):
            self.cy[g,y]+=age_weight;self.joint[g,e1,e2,y]+=age_weight;self.target_updates+=1
            if self.method=='mature_only':
                self.ce1[g,e1]+=age_weight;self.ce12[g,e1,e2]+=age_weight;self.event_updates+=2

def replay(fit,stream,cfg,method,keep_trace=False):
    model=ClockModel(fit,cfg,method); g,y,e1,e2=stream;n=len(g)
    pending={}; forecasts=np.empty((n,cfg['target_bins'])); root_forecasts=np.empty_like(forecasts)
    event1_loss=np.empty(n);event2_loss=np.empty(n); trace=[]
    d1,d2,dy=cfg['event1_delay'],cfg['event2_delay'],cfg['target_delay']
    if not 0<d1<d2<dy: raise ValueError('Ordered positive feedback delays required')
    def record(time,origin,stage,prior,release,children):
        if keep_trace:
            trace.append(dict(time=time,origin=origin,stage=stage,method=method,
                event_updates=model.event_updates,target_updates=model.target_updates,
                prior=json.dumps(prior.tolist(),separators=(',',':')),
                release=json.dumps(release.tolist(),separators=(',',':')),
                children=json.dumps(children.tolist(),separators=(',',':'))))
    for time in range(n+dy):
        model.discount()
        origin=time-dy
        if 0<=origin<n:
            item=pending[origin]
            if item.get('final') is None: raise AssertionError('Target arrived before final forecast')
            model.receive('y',origin,time,int(g[origin]),int(e1[origin]),int(e2[origin]),int(y[origin]))
            del pending[origin]
        origin=time-d2
        if 0<=origin<n:
            item=pending[origin]
            forecasts[origin]=item['q2'][e2[origin]].copy();item['final']=True
            event2_loss[origin]=-np.log(item['r2'][e2[origin]])
            model.receive('e2',origin,time,int(g[origin]),int(e1[origin]),int(e2[origin]))
        origin=time-d1
        if 0<=origin<n:
            item=pending[origin]
            parent=item['q1'][e1[origin]].copy()
            r2,q2=model.second(int(g[origin]),int(e1[origin]),parent)
            item.update(r2=r2.copy(),q2=q2.copy(),issued_parent=parent.copy())
            event1_loss[origin]=-np.log(item['r1'][e1[origin]])
            record(time,origin,2,parent,r2,q2)
            model.receive('e1',origin,time,int(g[origin]),int(e1[origin]))
        if time<n:
            prior,r1,q1=model.root(int(g[time]));root_forecasts[time]=prior.copy()
            pending[time]=dict(prior=prior.copy(),r1=r1.copy(),q1=q1.copy(),final=None)
            record(time,time,1,prior,r1,q1)
    assert not pending
    shift=int(n*cfg['shift_fraction']); loss=-np.log(forecasts[np.arange(n),y])
    result=old.score_probabilities(forecasts,y)
    result.update(pre_log_score=float(loss[:shift].mean()),post_log_score=float(loss[shift:].mean()),
        early_post_log_score=float(loss[shift:shift+cfg['early_post_window']].mean()),
        late_post_log_score=float(loss[-cfg['late_post_window']:].mean()),
        event1_log_score=float(event1_loss.mean()),event2_log_score=float(event2_loss.mean()),
        post_event1_log_score=float(event1_loss[shift:].mean()),post_event2_log_score=float(event2_loss[shift:].mean()),
        prior_log_score=float(-np.log(root_forecasts[np.arange(n),y]).mean()),
        maximum_coherence_error=model.maximum_coherence_error,event_updates=model.event_updates,target_updates=model.target_updates,
        normalization_error=float(abs(forecasts.sum(1)-1).max()),minimum_probability=float(forecasts.min()))
    return result,trace,forecasts

def run_online(cfg,seeds,fresh_base):
    rows=[];trace=[]
    for seed in seeds:
        for scenario_i,scenario in enumerate(('stable','prior_shift','release_shift','both_shift')):
            fit,stream=generate_stream(fresh_base+200000+seed,cfg,scenario)
            for method in ('frozen','mature_only','event_only','two_clock'):
                scores,log,_=replay(fit,stream,cfg,method,keep_trace=seed==seeds[0])
                rows.append(dict(scenario=scenario,seed=seed,method=method,**scores))
                trace.extend(dict(seed=seed,scenario=scenario,**x) for x in log)
            print(f'signal online v3 seed={seed} scenario={scenario} complete',flush=True)
    metrics=['log_score','brier','ordered_crps','pre_log_score','post_log_score','early_post_log_score','late_post_log_score',
             'event1_log_score','event2_log_score','post_event1_log_score','post_event2_log_score','prior_log_score','maximum_coherence_error']
    return dict(rows=rows,aggregate=aggregates(rows,['scenario','method'],metrics),
        paired=paired(rows,['scenario'],['frozen','mature_only','event_only'],metrics),trace=trace)
