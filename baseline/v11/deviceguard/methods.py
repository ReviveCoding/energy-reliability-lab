"""Paid exact-gain calibration and delayed monitoring of a frozen updater.

All imported versions are read-only. Prospective acquisition decisions receive
metadata and explicitly settled purchased rows, never unpurchased outcomes.
Ridge, allocation, and monitoring are heuristics, not risk certificates.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import sys, importlib.util, hashlib, json, copy
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from scipy.special import ndtr

HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]
spec=importlib.util.spec_from_file_location('device_v10_readonly_for_v11',LAB/'v10/deviceguard/methods.py')
v10=importlib.util.module_from_spec(spec);sys.modules[spec.name]=v10;spec.loader.exec_module(v10)
v8,v6,v5=v10.v8,v10.v6,v10.v5
digest=v8.digest_arrays

def metadata(data,ch,w,trans,qd,c):
    m=v8.observable_metadata(data,ch,w,trans,qd,c)
    m['group']=v6.strata(data).ravel()
    m['cutoff']=qd['cutoff'].copy()
    return m

def design(meta):
    b=meta['base_score'][0];age=(meta['age']-9.)/3.
    old=meta['channel_x'][:,3]+meta['channel_x'][:,4]
    return np.column_stack((np.ones(len(b)),b,b*age,b*old,b*old**2,b*meta['sensitivity']))

def actual_gain(residual,delta):
    return 2*np.asarray(residual)*np.asarray(delta)-np.asarray(delta)**2

def row_receipt(rows,c):
    labels={(r['household_id'],r['window'],r['case']) for r in rows}
    query_cost=sum(r['query_cost'] for r in rows)
    label_cost=len(labels)*c['study']['target_label_cost']
    return dict(queries=len(rows),unique_labels=len(labels),query_cost=float(query_cost),
                label_cost=float(label_cost),total_upfront_cost=float(query_cost+label_cost),
                deployment_launch_clock=max((r['label_arrival_clock'] for r in rows),default=-1.)+1.,
                audit_label_latest_clock=max((r['label_arrival_clock'] for r in rows),default=-1.))

class AuditCollector:
    """Simulator boundary; buy() materializes only a specified prospective plan."""
    def __init__(self,data,ch,w,trans,qd,plan,c):
        self._data,self._qd,self._c=data,qd,c
        self._meta=metadata(data,ch,w,trans,qd,c)
        _,self._base,self._y=v6.baseline_prediction(data,ch,w,trans)
        self._x=design(self._meta)
        self.plan={(p['household_index'],p['group']):p for p in plan if p['source']==0 and p['state'] in (1,2)}
    def buy(self,households,groups,clock,stage):
        rows=[]
        for h in households:
            for group in groups:
                p=self.plan[(int(h),int(group))];pos=p['position'];idx=np.unravel_index(pos,self._meta['shape'])
                z=float(self._qd['readings'][0].ravel()[pos])
                residual=float(self._y[idx[1:]]-self._base[idx])
                delta=float(self._meta['sensitivity'][pos]*self._meta['query_gain'][0,pos]*(z-self._meta['query_mean'][0,pos]))
                local_cutoff=float(self._qd['cutoff'][pos])
                r=dict(p,phase='audit',age=float(self._meta['age'][pos]),reading=z,residual=residual,
                    fitted_delta=delta,fitted_actual_gain=float(actual_gain(residual,delta)),
                    base_score=float(self._meta['base_score'][0,pos]),query_cost=1.,
                    measurement_clock=clock+local_cutoff,arrival_time=clock+float(self._qd['arrival'][0,pos]),
                    deadline=clock+float(self._qd['deadline'][pos]),target_time=clock+float(self._qd['target'][pos]),
                    label_arrival_clock=clock+float(self._qd['target'][pos])+self._c['v10']['label_extra_delay'],
                    audit_stage=stage,stage_start_clock=clock)
                r.update({f'x{j}':float(a) for j,a in enumerate(self._x[pos])})
                assert r['measurement_clock']<r['arrival_time']<=r['deadline']<r['target_time']<r['label_arrival_clock']
                rows.append(r)
        return rows

def expected_positive(mu,sd):
    if sd<=1e-14:return max(mu,0.)
    z=mu/sd
    return float(sd*np.exp(-z*z/2)/np.sqrt(2*np.pi)+mu*ndtr(z))

def collect_adaptive(collector,c,price,n_deploy):
    """New independent household batches. No retrospective query selection."""
    a=c['v11'];groups=list(range(4,12));initial=a['adaptive_initial_households']
    rows=collector.buy(range(initial),groups,0.,0);decisions=[]
    next_h=initial;stage=1
    while next_h+a['adaptive_batch_households']<=a['audit_pool_households']:
        remaining=a['adaptive_max_queries']-len(rows)
        if remaining<a['adaptive_batch_households']:break
        candidate=[]
        for g in groups:
            values=np.array([r['fitted_actual_gain'] for r in rows if r['group']==g])
            mu=float(values.mean())-price;sd=float(values.std(ddof=1)/np.sqrt(len(values)))
            b=a['adaptive_batch_households']
            posterior_mean_sd=sd*np.sqrt(b/(len(values)+b))
            evsi=(n_deploy/12.)*(expected_positive(mu,posterior_mean_sd)-max(mu,0.))-price*3*b
            candidate.append((evsi,g,mu,sd,len(values)))
        candidate.sort(key=lambda x:(-x[0],x[1]))
        chosen=[x for x in candidate[:min(a['adaptive_groups_per_batch'],remaining//a['adaptive_batch_households'])] if x[0]>1e-12]
        decisions.extend(dict(stage=stage,group=g,mean_net_gain=mu,standard_error=sd,observed_rows=n,
            estimated_information_value=evsi,chosen=any(y[1]==g for y in chosen)) for evsi,g,mu,sd,n in candidate)
        if not chosen:break
        clock=max(r['label_arrival_clock'] for r in rows)+1.
        added=collector.buy(range(next_h,next_h+a['adaptive_batch_households']),[x[1] for x in chosen],clock,stage)
        assert max(r['label_arrival_clock'] for r in rows)<min(r['measurement_clock'] for r in added)
        rows.extend(added);next_h+=a['adaptive_batch_households'];stage+=1
    return rows,row_receipt(rows,c),decisions

def fit_gain(rows,c,kind='conditional',extra_weights=None):
    """Weighted ridge targets exact G; sandwich SE is descriptive only."""
    models={};ridge=c['v11']['selected_ridge']
    for state in (1,2):
        idx=[i for i,r in enumerate(rows) if r['state']==state]
        rr=[rows[i] for i in idx]
        if not rr:
            models[state]=None;continue
        X=np.array([[r[f'x{j}'] for j in range(6)] for r in rr])
        if kind=='state':X=X[:,:1]
        y=np.array([r['fitted_actual_gain'] for r in rr])
        use_prior=kind!='state' and c['v11'].get('gain_prior','zero')=='source_score'
        prior=np.array([r['base_score'] for r in rr]) if use_prior else np.zeros(len(rr))
        target=y-prior
        counts={g:sum(r['group']==g for r in rr) for g in range(4*state,4*state+4)}
        weights=np.array([1./counts[r['group']] for r in rr])
        if extra_weights is not None:weights*=np.asarray(extra_weights)[idx]
        weights*=len(rr)/weights.sum()
        mean=np.average(X,axis=0,weights=weights);scale=np.sqrt(np.average((X-mean)**2,axis=0,weights=weights))
        mean[0]=0.;scale[0]=1.;scale=np.maximum(scale,1e-6)
        Z=(X-mean)/scale
        penalty=np.ones(Z.shape[1])*ridge;penalty[0]=ridge*.01
        H=(Z.T*weights)@Z+len(rr)*np.diag(penalty)
        inv=np.linalg.inv(H);coef=inv@(Z.T@(weights*target))
        resid=target-Z@coef
        clusters=sorted({r['household_id'] for r in rr});meat=np.zeros_like(H)
        for h in clusters:
            m=np.array([r['household_id']==h for r in rr]);s=Z[m].T@(weights[m]*resid[m]);meat+=np.outer(s,s)
        cov=inv@meat@inv
        models[state]=dict(mean=mean,scale=scale,coef=coef,cov=cov,kind=kind,source_score_prior=use_prior,n_rows=len(rr),n_households=len(clusters))
    return models

def predict_gain(meta,models,se_multiplier=0.):
    X=design(meta);scores=np.zeros_like(meta['base_score']);scores[:]=-np.inf
    for state in (1,2):
        m=meta['state']==state;model=models[state]
        if model is None:continue
        x=X[m,:len(model['coef'])];z=(x-model['mean'])/model['scale']
        mu=z@model['coef']+(meta['base_score'][0,m] if model.get('source_score_prior',False) else 0.)
        se=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',z,model['cov'],z),0.))
        scores[0,m]=mu-se_multiplier*se
    return scores

def score_digest(models):
    return hashlib.sha256(json.dumps(models,sort_keys=True,default=lambda x:x.tolist()).encode()).hexdigest()

def allowed_fast(meta):
    ans=dict(meta,eligible=meta['eligible'].copy())
    ans['eligible'][1]=False;ans['eligible'][:,meta['state']==0]=False
    return ans

def source_screen(public_meta,c,budget,price,n,reserve):
    allowed=allowed_fast(public_meta);scores=public_meta['base_score']
    choice=v10.fast_actions(scores,allowed,int(np.floor(budget*n)),price,reserve)
    if choice is None:return False
    pos=np.flatnonzero(choice>=0)
    return bool(scores[0,pos].sum()>price*(len(pos)+reserve))

def simple_choice(meta,scores,c,budget,price,upfront):
    return v10.fast_actions(scores,allowed_fast(meta),int(np.floor(budget*len(meta['state']))),price,upfront)

class MaturedMonitor:
    """Reads query at paid request; target only at settlement after maturity."""
    def __init__(self,meta,qd,base,y,c,offset):
        self._meta,self._qd,self._base,self._y,self._c=meta,qd,base,y,c
        self._x=design(meta);self._offset=offset;self.pending=[];self.rows=[]
        self.queried=set();self.labels=set();self.query_extra=0.;self.label_cost=0.;self.logs=[]
    def request(self,positions,deployment,clock):
        for p in positions:
            p=int(p);idx=np.unravel_index(p,self._meta['shape'])
            assert self._offset+self._qd['cutoff'][p]==clock
            assert p not in self.queried
            z=float(self._qd['readings'][0].ravel()[p])
            delta=float(self._meta['sensitivity'][p]*self._meta['query_gain'][0,p]*(z-self._meta['query_mean'][0,p]))
            label=(int(idx[1]),int(idx[2]),int(idx[3]));new_label=label not in self.labels
            self.labels.add(label);self.queried.add(p)
            extra=float(deployment[p]!=0);self.query_extra+=extra
            self.label_cost+=self._c['study']['target_label_cost']*new_label
            r=dict(position=p,state=int(idx[0]),group=int(self._meta['group'][p]),household_index=int(idx[1]),
                household_id='deployment_'+str(idx[1]),window=int(idx[2]),case=int(idx[3]),source=0,
                query_cost=1.,reading=z,fitted_delta=delta,base_score=float(self._meta['base_score'][0,p]),
                measurement_clock=clock,arrival_time=self._offset+float(self._qd['arrival'][0,p]),
                deadline=self._offset+float(self._qd['deadline'][p]),target_time=self._offset+float(self._qd['target'][p]),
                label_arrival_clock=self._offset+float(self._qd['target'][p])+self._c['v10']['label_extra_delay'],
                query_extra_cost=extra,label_new=bool(new_label),label_cost=self._c['study']['target_label_cost']*new_label)
            r.update({f'x{j}':float(v) for j,v in enumerate(self._x[p])})
            assert r['measurement_clock']<r['arrival_time']<=r['deadline']<r['target_time']<r['label_arrival_clock']
            self.pending.append(r)
    def settle(self,clock):
        ready=[r for r in self.pending if r['label_arrival_clock']<clock]
        self.pending=[r for r in self.pending if r['label_arrival_clock']>=clock]
        for r in ready:
            idx=np.unravel_index(r['position'],self._meta['shape'])
            residual=float(self._y[idx[1:]]-self._base[idx])
            r.update(residual=residual,fitted_actual_gain=float(actual_gain(residual,r['fitted_delta'])),used_at_clock=clock)
            self.rows.append(r)
        return ready

def monitor_policy(meta,qd,base,y,initial_rows,receipt,c,budget,price,trigger=False):
    a=c['v11'];n=len(meta['state']);cap=int(np.floor(budget*n));choice=np.full(n,-1,int)
    ticks=np.unique(qd['cutoff']);offset=receipt['deployment_launch_clock']
    mon=MaturedMonitor(meta,qd,base,y,c,offset);models=fit_gain(initial_rows,c)
    initial_x=np.array([[r[f'x{j}'] for j in range(6)] for r in initial_rows])
    initial_groups=np.array([r['group'] for r in initial_rows]);updates=[];trace=[]
    spent_deployment=0.;maximum_monitor_queries=len(ticks)*a['monitor_queries_per_tick']
    reserved_monitor_cost=3.*maximum_monitor_queries
    for tick_no,tick in enumerate(ticks):
        clock=offset+float(tick);ready=mon.settle(clock)
        if ready and len(mon.rows)>=a['monitor_min_mature_rows']:
            fade=float(np.exp(-len(mon.rows)/a['monitor_initial_weight_decay']))
            rows=initial_rows+mon.rows
            models=fit_gain(rows,c,extra_weights=[fade]*len(initial_rows)+[1.]*len(mon.rows))
            updates.append(dict(clock=clock,mature_rows=len(mon.rows),initial_weight=fade,model_sha256=score_digest(models),latest_label=max(r['label_arrival_clock'] for r in mon.rows)))
        scores=predict_gain(meta,models,a['selected_se'])
        eligible=allowed_fast(meta);eligible['eligible'][:,qd['cutoff']<tick]=False
        # Reserve worst remaining monitoring cost, then choose among all remaining
        # observable batch metadata. Past choices cannot be changed.
        monitoring_spent=mon.query_extra+mon.label_cost
        remaining_monitor=3.*max(0,maximum_monitor_queries-len(mon.queried))
        upfront=receipt['total_upfront_cost']+spent_deployment+monitoring_spent+remaining_monitor
        remaining_choice=v10.fast_actions(scores,eligible,cap,price,upfront)
        if remaining_choice is None:remaining_choice=np.full(n,-1,int)
        now=np.flatnonzero(qd['cutoff']==tick);choice[now]=remaining_choice[now]
        spent_deployment+=int(np.sum(choice[now]==0))
        drift=0.
        if trigger:
            x=design(meta)
            for g in np.unique(meta['group'][now]):
                if g<4:continue
                old=initial_x[initial_groups==g]
                current=x[now[meta['group'][now]==g]]
                if len(old)>1 and len(current):
                    scale=np.maximum(old[:,1:].std(axis=0),.1)
                    drift=max(drift,float(np.max(np.abs(current[:,1:].mean(axis=0)-old[:,1:].mean(axis=0))/scale)))
        monitor_n=a['monitor_queries_per_tick']
        if trigger and drift<=a['metadata_trigger_threshold'] and tick_no%a['trigger_period_ticks']!=0:
            monitor_n=a['trigger_min_queries_per_tick']
        picks=[]
        for state in (1,2):
            pos=now[(meta['state'][now]==state)&meta['eligible'][0,now]]
            pos=pos[np.argsort(meta['priority'][pos],kind='stable')]
            picks.extend(pos[:monitor_n//2].tolist())
        # Explicit query receipt; no unrequested target enters subsequent model.
        mon.request(picks,choice,clock)
        assert receipt['total_upfront_cost']+spent_deployment+mon.query_extra+mon.label_cost<=cap+1e-9
        trace.append(dict(tick=float(tick),clock=clock,monitor_queries=len(picks),metadata_drift=drift,
            matured_rows_used=len(mon.rows),deployment_queries=int(np.sum(choice[now]==0)),
            cumulative_deployment_cost=spent_deployment,cumulative_monitor_extra=mon.query_extra+mon.label_cost))
    # Pending labels were paid but are never retroactively used in deployment.
    return choice,dict(monitor_extra_query_cost=mon.query_extra,monitor_label_cost=mon.label_cost,
        monitor_requested=len(mon.queried),monitor_labels=len(mon.labels),monitor_rows_used=len(mon.rows),
        monitor_pending=len(mon.pending),monitor_query_overlap=len(mon.queried)-int(mon.query_extra)),mon.rows+mon.pending,updates,trace

def study_seed(seed,c):
    cfg=c['study'];a=c['v11'];out={k:[] for k in ('per_seed','audit_queries','audit_allocations','receipts','monitor_queries','monitor_updates','stream_trace','model_audits')}
    for ci,(condition,scenario) in enumerate(c['v10']['scenarios'].items()):
      for ri,(response_name,response) in enumerate(cfg['response_types'].items()):
        tag=a['rng_tag_base']+ci*100000+ri*10000;common=dict(seed=seed,condition=condition,response_type=response_name)
        ch,trans,start,public,pubids=v5.public_model(seed,tag,scenario['source_family'],c,response['interaction'])
        train=v8.generated(seed,tag+10,cfg['fit_households'],scenario['fit_family'],True,False,c,response)
        x,y=v5.transformed(train,ch,trans)
        w,_=v5.fit_dp(seed,tag+20,x,y,start,'full',cfg['state_weights'],c,cfg['fit_households'])
        qp=v5.query_data(seed,tag+25,public,ch,c);pubmeta=metadata(public,ch,w,trans,qp,c)
        current=v8.generated(seed,tag+13,a['audit_pool_households'],scenario['audit_family'],True,True,c,response)
        qa=v5.query_data(seed,tag+23,current,ch,c);plan=v6.sentinel_plan(seed,tag+33,current,qa,c)
        collector=AuditCollector(current,ch,w,trans,qa,plan,c)
        fixed=collector.buy(range(a['fixed_audit_households']),range(4,12),0.,0)
        fixed_receipt=row_receipt(fixed,c);evidence,_=v10.audit_evidence(fixed,c)
        fixed_model=fit_gain(fixed,c);state_model=fit_gain(fixed,c,kind='state')
        n_deploy=3*cfg['test_households']*c['windows_per_household']*c['cases_per_window']
        adaptive={}
        for price in cfg['prices_per_unit']:
            rows,receipt,alloc=collect_adaptive(collector,c,price,n_deploy)
            adaptive[price]=(rows,receipt,fit_gain(rows,c))
            out['audit_allocations'].extend(common|dict(price=price)|r for r in alloc)
            out['audit_queries'].extend(common|dict(audit_kind='adaptive',price=price)|r for r in rows)
            out['receipts'].append(common|dict(audit_kind='adaptive',price=price)|receipt)
        out['audit_queries'].extend(common|dict(audit_kind='fixed',price=-1.)|r for r in fixed)
        out['receipts'].append(common|dict(audit_kind='fixed',price=-1.)|fixed_receipt)
        before_test=dict(fixed=score_digest(fixed_model),state=score_digest(state_model),
            adaptive={str(k):score_digest(v[2]) for k,v in adaptive.items()})
        # Test is generated after every initial model and audit allocation freeze.
        test=v8.generated(seed,tag+12,cfg['test_households'],scenario['test_family'],True,True,c,response)
        qt=v5.query_data(seed,tag+22,test,ch,c);meta=metadata(test,ch,w,trans,qt,c)
        _,base,target=v6.baseline_prediction(test,ch,w,trans);n=base.size
        ids=pubids+train.ids+current.ids+test.ids;assert len(ids)==len(set(ids))
        no=np.full(n,-1,int);costs=np.array([s['cost'] for s in c['acquisition']['sources']])
        for budget in cfg['budget_units_per_case']:
          for price in cfg['prices_per_unit']:
            ar,arc,arm=adaptive[price]
            for policy in a['policies']:
                label=common|dict(budget_per_case=budget,price=price,policy=policy)
                upfront=0.;screen=False;launch=0.;monitor=dict(monitor_extra_query_cost=0.,monitor_label_cost=0.,monitor_requested=0,monitor_labels=0,monitor_rows_used=0,monitor_pending=0,monitor_query_overlap=0)
                if policy=='none':choice=no
                elif policy=='sensitivity_optional':choice=v6.actions(meta['base_score'],meta,costs,int(np.floor(budget*n)),price,0.,'total_cap')
                elif policy=='audit_gate_mean':
                    screen=v10.source_screen(pubmeta,c,budget,price,n)
                    allowed=allowed_fast(meta)
                    for state in (1,2):allowed['eligible'][:,meta['state']==state]&=evidence[state][0]>0
                    upfront=fixed_receipt['total_upfront_cost'] if screen else 0.
                    choice=v10.fast_actions(meta['base_score'],allowed,int(np.floor(budget*n)),price,upfront) if screen else no
                    launch=fixed_receipt['deployment_launch_clock'] if screen else 0.
                else:
                    is_adaptive='adaptive' in policy;is_monitor='monitor' in policy
                    rows,receipt,model=(ar,arc,arm) if is_adaptive else (fixed,fixed_receipt,state_model if policy=='paired_state_fixed' else fixed_model)
                    reserve=768.+(3*len(np.unique(qt['cutoff']))*a['monitor_queries_per_tick'] if is_monitor else 0.)
                    screen=source_screen(pubmeta,c,budget,price,n,reserve)
                    upfront=receipt['total_upfront_cost'] if screen else 0.;launch=receipt['deployment_launch_clock'] if screen else 0.
                    if not screen:choice=no
                    elif is_monitor:
                        choice,monitor,mrows,updates,traces=monitor_policy(meta,qt,base,target,rows,receipt,c,budget,price,policy.endswith('trigger'))
                        if budget==a['primary_budget'] and price==a['primary_price']:
                            out['monitor_queries'].extend(label|r for r in mrows)
                            out['monitor_updates'].extend(label|r for r in updates)
                            out['stream_trace'].extend(label|r for r in traces)
                    else:choice=simple_choice(meta,predict_gain(meta,model,a['selected_se']),c,budget,price,upfront)
                assert choice is not None
                met,_=v8.evaluate(base,target,meta,qt,choice,c,'fitted')
                total=upfront+met['actual_deployment_cost']+monitor['monitor_extra_query_cost']+monitor['monitor_label_cost']
                assert total<=np.floor(budget*n)+1e-9
                out['per_seed'].append(label|met|monitor|dict(decision_cases=n,upfront_total_cost=upfront,total_actual_cost=total,
                    price_component=price*total/n,total_objective_mse_plus_price=met['mse_mean']+price*total/n,
                    screen_pass=bool(screen),deployment_launch_clock=launch,target_audit_is_dp=False,
                    updater='unchanged_fitted',initial_model_frozen_before_test=True))
        assert before_test['fixed']==score_digest(fixed_model)
        assert before_test['adaptive']=={str(k):score_digest(v[2]) for k,v in adaptive.items()}
        out['model_audits'].append(common|dict(initial_model_hashes=json.dumps(before_test,sort_keys=True),
            cohorts_disjoint=True,monitor_only_paid_mature_labels=True,future_labels_before_maturity=0,
            risk_certificate=False,privacy_full_pipeline=False))
    return out
