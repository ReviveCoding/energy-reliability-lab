"""Anchored vetoes of an unchanged updater; paid delayed batch monitoring.

All batch metadata is known by the inherited contract. Only purchased sensor
readings and strictly matured purchased labels may enter policy updates.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys, importlib.util, copy
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]
spec=importlib.util.spec_from_file_location('device_v11_frozen_for_v12',LAB/'v11/deviceguard/methods.py')
v11=importlib.util.module_from_spec(spec);sys.modules[spec.name]=v11;spec.loader.exec_module(v11)
v10,v8,v6,v5=v11.v10,v11.v8,v11.v6,v11.v5
actual_gain,expected_positive,row_receipt=v11.actual_gain,v11.expected_positive,v11.row_receipt
fit_gain,predict_gain,source_screen=v11.fit_gain,v11.predict_gain,v11.source_screen
MaturedMonitor=v11.MaturedMonitor

def learner_config(c):
    cc=copy.deepcopy(c)
    cc['v11']['selected_ridge']=c['v12']['selected_ridge']
    cc['v11']['gain_prior']=c['v12']['selected_gain_prior']
    return cc

def frozen_eligibility(meta,evidence,price):
    """The v10 gate and old positive-price threshold cannot be reopened."""
    allowed=v11.allowed_fast(meta)
    for state in (1,2):
        allowed['eligible'][:,meta['state']==state]&=evidence[state][0]>0
    allowed['eligible'][0]&=meta['base_score'][0]>price
    return allowed

def veto_choice(meta,evidence,model,c,budget,price,upfront):
    allowed=frozen_eligibility(meta,evidence,price)
    allowed['eligible'][0]&=v11.predict_gain(meta,model,0.)[0]>price
    return v10.fast_actions(meta['base_score'],allowed,int(np.floor(budget*len(meta['state']))),price,upfront)

def monitor_schedule(meta,qd,evidence,c,price,horizon):
    """Known metadata only. A closed state receives no monitoring allocation."""
    ticks=np.unique(qd['cutoff']);allowed=frozen_eligibility(meta,evidence,price)
    plans=[];max_cutoff={}
    for state in (1,2):
        pos=np.flatnonzero((meta['state']==state)&allowed['eligible'][0])
        max_cutoff[state]=float(qd['cutoff'][pos].max()) if len(pos) else -np.inf
    for tick in ticks:
        now=np.flatnonzero(qd['cutoff']==tick);picks=[]
        for state in (1,2):
            if evidence[state][0]<=0 or not np.isfinite(max_cutoff[state]):continue
            pos=now[(meta['state'][now]==state)&meta['eligible'][0,now]]
            if horizon:
                maturity=qd['target'][pos]+c['v10']['label_extra_delay']
                pos=pos[maturity<max_cutoff[state]]
            pos=pos[np.argsort(meta['priority'][pos],kind='stable')]
            picks.extend(pos[:c['v11']['monitor_queries_per_tick']//2].tolist())
        plans.append(picks)
    return ticks,plans,max_cutoff

def anchored_monitor(meta,qd,base,y,initial_rows,receipt,evidence,c,budget,price,horizon=False):
    cc=learner_config(c);a=c['v11'];n=len(meta['state']);cap=int(np.floor(budget*n))
    choice=np.full(n,-1,int);offset=receipt['deployment_launch_clock']
    ticks,plans,last_use=monitor_schedule(meta,qd,evidence,c,price,horizon)
    maximum_queries=sum(map(len,plans));remaining_queries=maximum_queries
    mon=MaturedMonitor(meta,qd,base,y,c,offset);model=v11.fit_gain(initial_rows,cc)
    updates=[];trace=[];spent=0.
    for tick,picks in zip(ticks,plans):
        clock=offset+float(tick);ready=mon.settle(clock)
        if ready and len(mon.rows)>=a['monitor_min_mature_rows']:
            fade=float(np.exp(-len(mon.rows)/a['monitor_initial_weight_decay']))
            model=v11.fit_gain(initial_rows+mon.rows,cc,
                extra_weights=[fade]*len(initial_rows)+[1.]*len(mon.rows))
            updates.append(dict(clock=clock,mature_rows=len(mon.rows),initial_weight=fade,
                model_sha256=v11.score_digest(model),latest_label=max(r['label_arrival_clock'] for r in mon.rows)))
        allowed=frozen_eligibility(meta,evidence,price)
        allowed['eligible'][0]&=v11.predict_gain(meta,model,0.)[0]>price
        allowed['eligible'][:,qd['cutoff']<tick]=False
        reserve=3.*remaining_queries
        upfront=receipt['total_upfront_cost']+spent+mon.query_extra+mon.label_cost+reserve
        remaining=v10.fast_actions(meta['base_score'],allowed,cap,price,upfront)
        if remaining is None:remaining=np.full(n,-1,int)
        now=np.flatnonzero(qd['cutoff']==tick);choice[now]=remaining[now]
        spent+=int(np.sum(choice[now]==0));mon.request(picks,choice,clock)
        remaining_queries-=len(picks)
        assert receipt['total_upfront_cost']+spent+mon.query_extra+mon.label_cost<=cap+1e-9
        trace.append(dict(tick=float(tick),clock=clock,monitor_queries=len(picks),
            matured_rows_used=len(mon.rows),deployment_queries=int(np.sum(choice[now]==0)),
            cumulative_deployment_cost=spent,cumulative_monitor_extra=mon.query_extra+mon.label_cost,
            remaining_planned_queries=remaining_queries,reserved_future_cost=3.*remaining_queries,
            horizon_filtered=bool(horizon),model_sha256=v11.score_digest(model)))
    for r in mon.rows+mon.pending:
        r['last_eligible_decision_clock']=offset+last_use[r['state']]
        r['matures_before_last_eligible_decision']=bool(r['label_arrival_clock']<r['last_eligible_decision_clock'])
    return choice,dict(monitor_extra_query_cost=mon.query_extra,monitor_label_cost=mon.label_cost,
        monitor_requested=len(mon.queried),monitor_labels=len(mon.labels),monitor_rows_used=len(mon.rows),
        monitor_pending=len(mon.pending),monitor_query_overlap=len(mon.queried)-int(mon.query_extra),
        monitor_planned=maximum_queries,monitor_useless_horizon=sum(not r['matures_before_last_eligible_decision'] for r in mon.rows+mon.pending)),mon.rows+mon.pending,updates,trace

def study_seed(seed,c):
    cfg=c['study'];a=c['v11'];b=c['v12'];cc=learner_config(c)
    out={k:[] for k in ('per_seed','audit_queries','audit_allocations','receipts','monitor_queries','monitor_updates','stream_trace','model_audits')}
    for ci,(condition,scenario) in enumerate(c['v10']['scenarios'].items()):
      for ri,(response_name,response) in enumerate(cfg['response_types'].items()):
        tag=a['rng_tag_base']+ci*100000+ri*10000;common=dict(seed=seed,condition=condition,response_type=response_name)
        ch,trans,start,public,pubids=v5.public_model(seed,tag,scenario['source_family'],c,response['interaction'])
        train=v8.generated(seed,tag+10,cfg['fit_households'],scenario['fit_family'],True,False,c,response)
        x,y=v5.transformed(train,ch,trans)
        w,_=v5.fit_dp(seed,tag+20,x,y,start,'full',cfg['state_weights'],c,cfg['fit_households'])
        qp=v5.query_data(seed,tag+25,public,ch,c);pubmeta=v11.metadata(public,ch,w,trans,qp,c)
        current=v8.generated(seed,tag+13,a['audit_pool_households'],scenario['audit_family'],True,True,c,response)
        qa=v5.query_data(seed,tag+23,current,ch,c);plan=v6.sentinel_plan(seed,tag+33,current,qa,c)
        collector=v11.AuditCollector(current,ch,w,trans,qa,plan,c)
        fixed=collector.buy(range(a['fixed_audit_households']),range(4,12),0.,0)
        receipt=row_receipt(fixed,c);evidence,_=v10.audit_evidence(fixed,c)
        candidate_model=v11.fit_gain(fixed,cc)
        n_deploy=3*cfg['test_households']*c['windows_per_household']*c['cases_per_window']
        adaptive={}
        for price in cfg['prices_per_unit']:
            rows,rc,alloc=v11.collect_adaptive(collector,c,price,n_deploy)
            adaptive[price]=(rows,rc,v11.fit_gain(rows,c))
            out['audit_allocations'].extend(common|dict(price=price)|r for r in alloc)
            out['audit_queries'].extend(common|dict(audit_kind='adaptive',price=price)|r for r in rows)
            out['receipts'].append(common|dict(audit_kind='adaptive',price=price)|rc)
        out['audit_queries'].extend(common|dict(audit_kind='fixed',price=-1.)|r for r in fixed)
        out['receipts'].append(common|dict(audit_kind='fixed',price=-1.)|receipt)
        before=dict(candidate=v11.score_digest(candidate_model),adaptive={str(k):v11.score_digest(v[2]) for k,v in adaptive.items()})
        test=v8.generated(seed,tag+12,cfg['test_households'],scenario['test_family'],True,True,c,response)
        qt=v5.query_data(seed,tag+22,test,ch,c);meta=v11.metadata(test,ch,w,trans,qt,c)
        _,base,target=v6.baseline_prediction(test,ch,w,trans);n=base.size
        ids=pubids+train.ids+current.ids+test.ids;assert len(ids)==len(set(ids))
        no=np.full(n,-1,int);costs=np.array([s['cost'] for s in c['acquisition']['sources']])
        for budget in cfg['budget_units_per_case']:
          for price in cfg['prices_per_unit']:
            ar,arc,arm=adaptive[price]
            for policy in b['policies']:
                label=common|dict(budget_per_case=budget,price=price,policy=policy)
                upfront=0.;screen=False;launch=0.;mrows=[];updates=[];traces=[]
                monitor=dict(monitor_extra_query_cost=0.,monitor_label_cost=0.,monitor_requested=0,
                    monitor_labels=0,monitor_rows_used=0,monitor_pending=0,monitor_query_overlap=0,
                    monitor_planned=0,monitor_useless_horizon=0)
                if policy=='none':choice=no
                elif policy=='sensitivity_optional':choice=v6.actions(meta['base_score'],meta,costs,int(np.floor(budget*n)),price,0.,'total_cap')
                elif policy=='conditional_adaptive_monitor':
                    reserve=768.+3*len(np.unique(qt['cutoff']))*a['monitor_queries_per_tick']
                    screen=v11.source_screen(pubmeta,c,budget,price,n,reserve)
                    upfront=arc['total_upfront_cost'] if screen else 0.;launch=arc['deployment_launch_clock'] if screen else 0.
                    if screen:
                        choice,oldmonitor,mrows,updates,traces=v11.monitor_policy(meta,qt,base,target,ar,arc,c,budget,price,False)
                        monitor.update(oldmonitor);monitor['monitor_planned']=len(np.unique(qt['cutoff']))*a['monitor_queries_per_tick']
                        monitor['monitor_useless_horizon']=monitor['monitor_pending']
                    else:choice=no
                else:
                    screen=v10.source_screen(pubmeta,c,budget,price,n)
                    upfront=receipt['total_upfront_cost'] if screen else 0.;launch=receipt['deployment_launch_clock'] if screen else 0.
                    if not screen:choice=no
                    elif policy=='audit_gate_mean':
                        choice=v10.fast_actions(meta['base_score'],frozen_eligibility(meta,evidence,price),int(np.floor(budget*n)),price,upfront)
                    elif policy=='anchor_static':choice=veto_choice(meta,evidence,candidate_model,c,budget,price,upfront)
                    else:
                        choice,monitor,mrows,updates,traces=anchored_monitor(meta,qt,base,target,fixed,receipt,evidence,c,budget,price,policy=='anchor_monitor_horizon')
                assert choice is not None
                out['monitor_queries'].extend(label|r for r in mrows)
                out['monitor_updates'].extend(label|r for r in updates)
                out['stream_trace'].extend(label|r for r in traces)
                met,_=v8.evaluate(base,target,meta,qt,choice,c,'fitted')
                total=upfront+met['actual_deployment_cost']+monitor['monitor_extra_query_cost']+monitor['monitor_label_cost']
                assert total<=np.floor(budget*n)+1e-9
                purchased=choice>=0;anchor_allowed=frozen_eligibility(meta,evidence,price)['eligible'][0]
                violations=int(np.sum(purchased&~anchor_allowed)) if policy.startswith('anchor_') else 0
                assert violations==0
                out['per_seed'].append(label|met|monitor|dict(decision_cases=n,upfront_total_cost=upfront,total_actual_cost=total,
                    price_component=price*total/n,total_objective_mse_plus_price=met['mse_mean']+price*total/n,
                    screen_pass=bool(screen),deployment_launch_clock=launch,target_audit_is_dp=False,
                    updater='unchanged_fitted',initial_model_frozen_before_test=True,anchor_forbidden_purchases=violations,
                    v10_state1_allowed=bool(evidence[1][0]>0),v10_state2_allowed=bool(evidence[2][0]>0),
                    decision_sha256=v8.digest_arrays(choice)))
        assert before['candidate']==v11.score_digest(candidate_model)
        assert before['adaptive']=={str(k):v11.score_digest(v[2]) for k,v in adaptive.items()}
        out['model_audits'].append(common|dict(initial_model_hashes=str(before),cohorts_disjoint=True,
            monitor_only_paid_mature_labels=True,future_labels_before_maturity=0,risk_certificate=False,privacy_full_pipeline=False))
    return out
