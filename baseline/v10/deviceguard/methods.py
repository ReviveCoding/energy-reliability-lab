"""A paid, matured pre-batch audit of the existing sensitivity update.

No condition label or target-test outcome is accepted by the decision routine.
The audit is a new information contract, not retroactive detection of a shift.
The t-style penalty below is a heuristic; no risk certificate is asserted.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys,importlib.util,copy,hashlib,json
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]
spec=importlib.util.spec_from_file_location('device_v9_frozen_for_v10',LAB/'v9/deviceguard/methods.py')
v9=importlib.util.module_from_spec(spec);sys.modules[spec.name]=v9;spec.loader.exec_module(v9)
v8,v6,v5=v9.v8,v9.v6,v9.v5
digest=v8.digest_arrays

def parameter_hash(ch,trans,w,coherent,evidence):
    obj=dict(channel=ch,transform=trans,weights=w,coherent=coherent,evidence=evidence)
    return hashlib.sha256(json.dumps(obj,sort_keys=True,default=lambda x:x.tolist()).encode()).hexdigest()


def audit_worst_cost(c):
    a=c['v10']; return a['audit_households']*2*4*(c['acquisition']['sources'][0]['cost']+c['study']['target_label_cost'])


def fast_actions(scores,meta,cap,price,upfront):
    """Exact vectorization of frozen greedy with only the unit-cost source0."""
    available=float(cap)-float(upfront)
    if available < -1e-9:return None
    choice=np.full(scores.shape[1],-1,int)
    positions=np.flatnonzero(meta['eligible'][0]&(scores[0]-price>0))
    order=np.lexsort((meta['priority'][positions],-scores[0,positions]))
    choice[positions[order[:int(np.floor(max(0.,available)))]]]=0
    return choice


def source_screen(meta,c,budget,price,n):
    """Economic screen before any paid audit observation; source model only."""
    allowed=dict(meta,eligible=meta['eligible'].copy());allowed['eligible'][1]=False
    upfront=audit_worst_cost(c)
    costs=np.array([x['cost'] for x in c['acquisition']['sources']])
    assert costs[0]==1
    choice=fast_actions(meta['base_score'],allowed,int(np.floor(budget*n)),price,upfront)
    if choice is None:return False
    pos=np.flatnonzero(choice>=0)
    return bool(np.sum(meta['base_score'][choice[pos],pos])-price*(np.sum(costs[choice[pos]])+upfront)>0)


def collect_current_audit(data,ch,w,trans,qd,plan,c):
    """Read only explicitly purchased fast sensor readings and matured labels."""
    ac=copy.deepcopy(c);ac['study']['pilot_fit_households']=0
    ac['study']['pilot_audit_households']=c['v10']['audit_households']
    plan=[p for p in plan if p['source']==0 and p['state'] in (1,2)]
    rows,receipt=v8.collect_pilot(data,ch,w,trans,qd,plan,ac)
    for r in rows:
        r['label_arrival_clock']=float(r['target_time']+c['v10']['label_extra_delay'])
        r['measurement_clock']=float(qd['cutoff'][r['position']])
    launch=max(r['label_arrival_clock'] for r in rows)+1.
    last_measurement=max(r['measurement_clock'] for r in rows)
    receipt.update(audit_label_latest_clock=launch-1.,deployment_launch_clock=launch,
        latest_measurement_clock=last_measurement,settlement_wait_after_last_measurement=launch-1.-last_measurement,
        launch_wait_after_last_measurement=launch-last_measurement,
        label_extra_delay=c['v10']['label_extra_delay'],audit_worst_cost=audit_worst_cost(c))
    assert receipt['total_upfront_cost']<=audit_worst_cost(c)
    assert all(r['arrival_time']<=r['deadline'] and r['label_arrival_clock']<launch for r in rows)
    return rows,receipt


def audit_evidence(rows,c):
    """Household-cluster ratios, using two states and no fitted new predictor.

    Four calendar strata per state are observed per household. The ratio assumes
    gains scale with the existing fitted score. It is an operational heuristic.
    """
    estimates={};diagnostics=[]
    for state in [1,2]:
        hs=sorted({r['household_index'] for r in rows if r['state']==state})
        values=[];scores=[];gains=[]
        for h in hs:
            rr=[r for r in rows if r['state']==state and r['household_index']==h]
            score=sum(r['base_score'] for r in rr)
            gain=sum(r['fitted_actual_gain'] for r in rr)
            scores.append(score);gains.append(gain)
            values.append(gain/score if score>1e-12 else 0.)
        values=np.asarray(values)
        estimator=c['v10'].get('evidence_estimator','household_ratio_mean')
        if estimator=='pooled_ratio_cluster':
            scores=np.asarray(scores);gains=np.asarray(gains)
            mean=float(gains.sum()/scores.sum()) if scores.sum()>1e-12 else 0.
            influence=(gains-mean*scores)/max(float(scores.mean()),1e-12)
            se=float(influence.std(ddof=1)/np.sqrt(len(influence)))
        else:
            mean=float(values.mean());se=float(values.std(ddof=1)/np.sqrt(len(values)))
        estimates[state]=(mean,se)
        diagnostics.append(dict(state=state,n_household_clusters=len(values),gain_ratio=mean,
            household_ratio_se=se,lower_heuristic=mean-c['v10']['audit_se_multiplier']*se,
            evidence_estimator=estimator,ratio_model_assumption=True,risk_certificate=False))
    return estimates,diagnostics


def decisions(meta,public_meta,evidence,receipt,coherent,old_receipt,c,budget,price):
    """Arguments contain only observable metadata and earlier purchased data."""
    n=meta['base_score'].shape[1];cap=int(np.floor(budget*n))
    costs=np.array([x['cost'] for x in c['acquisition']['sources']])
    no=np.full(n,-1,int)
    source_pass=source_screen(public_meta,c,budget,price,n)
    old_pass=v8.pilot_screen(public_meta,c,budget,price,n)['screen_pass']
    coherent_score=v8.coherent_inputs(meta,coherent)[1] if old_pass else None
    out={
        'none':(no,'fitted',0.,False,[False,False,False]),
        'sensitivity_optional':(v6.actions(meta['base_score'],meta,costs,cap,price,0.,'total_cap'),'fitted',0.,False,[True]*3),
    }
    old_cost=old_receipt['total_upfront_cost'] if old_pass else 0.
    old_choice=v6.actions(coherent_score,meta,costs,cap,price,old_cost,'total_cap') if old_pass else no
    out['v8_screened_coherent']=(old_choice,'coherent',old_cost,bool(old_pass),[bool(old_pass)]*3)
    cached={}
    for name,z,gate in [('audit_paid_no_gate',0.,False),('audit_gate_mean',0.,True),
                         ('audit_gate_se',c['v10']['audit_se_multiplier'],True)]:
        upfront=receipt['total_upfront_cost'] if source_pass else 0.
        allowed=dict(meta,eligible=meta['eligible'].copy());allowed['eligible'][1]=False
        states=([False]+[bool(evidence[s][0]-z*evidence[s][1]>0) if gate else True for s in [1,2]]) if source_pass else [False]*3
        for s in range(3):allowed['eligible'][:,meta['state']==s]&=states[s]
        cache_key=tuple(states)
        if cache_key not in cached:cached[cache_key]=fast_actions(meta['base_score'],allowed,cap,price,upfront) if source_pass else no
        choice=cached[cache_key]
        out[name]=(choice,'fitted',upfront,bool(source_pass),states)
    assert all(x[0] is not None for x in out.values())
    return out


def study_seed(seed,c):
    cfg=c['study'];a=c['v10'];out={k:[] for k in ['per_seed','audit_queries','audit_evidence','receipts','decision_audits','query_trace']}
    for ci,(condition,scenario) in enumerate(a['scenarios'].items()):
      for ri,(response_name,response) in enumerate(cfg['response_types'].items()):
        label=dict(seed=seed,condition=condition,response_type=response_name)
        tag=10000000+ci*100000+ri*10000
        ch,trans,start,public,pubids=v5.public_model(seed,tag,scenario['source_family'],c,response['interaction'])
        train=v8.generated(seed,tag+10,cfg['fit_households'],scenario['fit_family'],True,False,c,response)
        x,y=v5.transformed(train,ch,trans)
        w,fitdiag=v5.fit_dp(seed,tag+20,x,y,start,'full',cfg['state_weights'],c,cfg['fit_households'])
        qp=v5.query_data(seed,tag+25,public,ch,c);public_meta=v8.observable_metadata(public,ch,w,trans,qp,c)
        oldpilot=v8.generated(seed,tag+11,32,scenario['sentinel_family'],True,True,c,response)
        qo=v5.query_data(seed,tag+21,oldpilot,ch,c);po=v6.sentinel_plan(seed,tag+31,oldpilot,qo,c)
        oldrows,oldreceipt=v8.collect_pilot(oldpilot,ch,w,trans,qo,po,c)
        coherent,_=v8.fit_coherent(oldrows,c)
        current=v8.generated(seed,tag+13,a['audit_households'],scenario['audit_family'],True,True,c,response)
        qa=v5.query_data(seed,tag+23,current,ch,c);pa=v6.sentinel_plan(seed,tag+33,current,qa,c)
        rows,receipt=collect_current_audit(current,ch,w,trans,qa,pa,c)
        evidence,diag=audit_evidence(rows,c)
        frozen=digest(np.array([evidence[s] for s in [1,2]]),coherent['q'])
        frozen_model=parameter_hash(ch,trans,w,coherent,evidence)
        out['audit_queries'].extend(label|r for r in rows)
        out['audit_evidence'].extend(label|r for r in diag)
        out['receipts'].append(label|receipt|dict(old_pilot_cost=oldreceipt['total_upfront_cost']))
        # Every statistic above is frozen before the test cohort exists.
        test=v8.generated(seed,tag+12,cfg['test_households'],scenario['test_family'],True,True,c,response)
        qt=v5.query_data(seed,tag+22,test,ch,c);meta=v8.observable_metadata(test,ch,w,trans,qt,c)
        _,base,y=v6.baseline_prediction(test,ch,w,trans);n=base.size
        ids=pubids+train.ids+oldpilot.ids+current.ids+test.ids
        assert len(ids)==len(set(ids))
        for budget in cfg['budget_units_per_case']:
          for price in cfg['prices_per_unit']:
            choices=decisions(meta,public_meta,evidence,receipt,coherent,oldreceipt,c,budget,price)
            before={k:digest(v[0]) for k,v in choices.items()}
            for name,(choice,updater,upfront,screen,states) in choices.items():
                if name.startswith('audit_') and screen:
                    pos=np.flatnonzero(choice>=0);offset=receipt['deployment_launch_clock']
                    assert np.all(receipt['audit_label_latest_clock'] < offset+qt['cutoff'][pos])
                    assert np.all(offset+qt['cutoff'][pos] < offset+qt['arrival'][choice[pos],pos])
                    assert np.all(offset+qt['arrival'][choice[pos],pos] <= offset+qt['deadline'][pos])
                    assert np.all(offset+qt['deadline'][pos] < offset+qt['target'][pos])
                met,trace=v8.evaluate(base,y,meta,qt,choice,c,updater,coherent_model=coherent,
                    trace_count=4 if budget==.5 and price==.02 else 0)
                total=met['actual_deployment_cost']+upfront
                assert total<=np.floor(budget*n)+1e-9
                row=label|dict(budget_per_case=budget,price=price,policy=name)|met|dict(
                    decision_cases=n,total_actual_cost=total,upfront_total_cost=upfront,
                    price_component=price*total/n,total_objective_mse_plus_price=met['mse_mean']+price*total/n,
                    audit_purchased=screen,audit_labels_used=receipt['unique_labels'] if screen and name.startswith('audit_') else 0,
                    allow_stale=states[1],allow_missing=states[2],target_audit_is_dp=False,
                    deployment_launch_clock=receipt['deployment_launch_clock'] if screen and name.startswith('audit_') else 0.,
                    current_evidence_digest=frozen,model_sha256_before_test=frozen_model)
                out['per_seed'].append(row)
                offset=row['deployment_launch_clock']
                out['query_trace'].extend(label|dict(policy=name,budget_per_case=budget,price=price)|r|dict(
                    local_clock_frame='within_deployment_batch',global_arrival_clock=offset+r['arrival_time'],
                    global_deadline_clock=offset+r['deadline'],global_cutoff_clock=offset+float(qt['cutoff'][r['position']]),
                    global_target_clock=offset+float(qt['target'][r['position']])) for r in trace)
            assert before=={k:digest(v[0]) for k,v in choices.items()}
        assert frozen==digest(np.array([evidence[s] for s in [1,2]]),coherent['q'])
        assert frozen_model==parameter_hash(ch,trans,w,coherent,evidence)
        out['decision_audits'].append(label|dict(cohorts_disjoint=True,evidence_before_test=True,
            choices_before_evaluation=True,labels_matured_before_launch=True,policy_uses_condition_name=False,
            absolute_clock_checked_all_selected_positions=True,
            late_shift_identifiable=False,risk_certificate=False,target_audit_is_dp=False))
    return out
