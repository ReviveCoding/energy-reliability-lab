"""Fixed-query updater diagnosis and paid, structured residual calibration.

The v1-v6 dependency chain is read-only. Learner routines receive only explicit
observable metadata and assigned pilot observations. Oracle tensors are created
separately after candidate decisions freeze. Synthetic artifacts are not DP.
"""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
import sys
sys.dont_write_bytecode = True
import hashlib, importlib.util, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location('deviceguard_v6_readonly', PROJECT/'v6/deviceguard/methods.py')
v6 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = v6
_spec.loader.exec_module(v6)
v5, v4 = v6.v5, v6.v4


def digest_arrays(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        a = np.ascontiguousarray(x)
        h.update(str(a.shape).encode()); h.update(a.dtype.str.encode()); h.update(a.tobytes())
    return h.hexdigest()


def generated(seed, tag, n, family, private, test, c, response):
    data = v6.generated(seed, tag, n, family, private, test, c, response)
    data.ids = [x.replace('v6_', 'v7_') for x in data.ids]
    return data


def observable_metadata(data, ch, w, trans, qd, c):
    """No outcomes, history, true family or prospective query readings read."""
    shape = data.observed.shape
    n = data.observed.size
    state = np.broadcast_to(np.arange(3)[:, None, None, None], shape).ravel()
    age = data.age.ravel()
    old = data.observed.ravel() - ch['mu']
    scale_age = (age-c['study']['age_center'])/c['study']['age_scale']
    onehot = np.eye(3)[state]
    channel_x = np.column_stack((onehot, (state == 0)*old,
                                (state == 1)*old, (state == 1)*old*scale_age))
    multiplier_x = np.column_stack((onehot, (state == 1)*scale_age))
    sensitivity = v5.sensitivity(data, w, trans).ravel()
    gain = np.stack([q[2].ravel() for q in qd['query']])
    mean = np.stack([q[1].ravel() for q in qd['query']])
    variance_reduction = np.stack([q[3].ravel() for q in qd['query']])
    score = variance_reduction*sensitivity[None]**2
    assert channel_x.shape == (n, 6) and multiplier_x.shape == (n, 4)
    return {'shape':shape, 'state':state, 'age':age, 'channel_x':channel_x,
            'multiplier_x':multiplier_x, 'sensitivity':sensitivity,
            'query_gain':gain, 'query_mean':mean, 'base_score':score,
            'priority':qd['priority'], 'eligible':qd['eligible']}


def collect_pilot(data, ch, w, trans, qd, plan, c):
    """Materialize assigned readings/labels only into an explicit learner table."""
    meta = observable_metadata(data, ch, w, trans, qd, c)
    _, base, y = v6.baseline_prediction(data, ch, w, trans)
    cfg = c['study']; fit_n = cfg['pilot_fit_households']
    total_n = fit_n + cfg['pilot_audit_households']
    costs = np.array([s['cost'] for s in c['acquisition']['sources']])
    rows = []; labels = set(); query_cost = 0.
    for item in plan:
        h, s, pos = item['household_index'], item['source'], item['position']
        if h >= total_n: continue
        idx = np.unravel_index(pos, meta['shape'])
        assert qd['eligible'][s, pos]
        z = float(qd['readings'][s].ravel()[pos])
        residual = float(y[idx[1:]]-base[idx])
        fitted_delta = float(meta['sensitivity'][pos]*meta['query_gain'][s, pos]*(z-meta['query_mean'][s, pos]))
        row = {**item, 'phase':'fit' if h < fit_n else 'audit',
               'age':float(meta['age'][pos]), 'reading':z, 'residual':residual,
               'fitted_query_mean':float(meta['query_mean'][s,pos]),
               'fitted_query_gain':float(meta['query_gain'][s,pos]),
               'sensitivity':float(meta['sensitivity'][pos]),
               'base_score':float(meta['base_score'][s,pos]), 'fitted_delta':fitted_delta,
               'fitted_actual_gain':2*residual*fitted_delta-fitted_delta*fitted_delta,
               'query_cost':float(costs[s]), 'arrival_time':float(qd['arrival'][s,pos]),
               'deadline':float(qd['deadline'][pos]), 'target_time':int(qd['target'][pos])}
        row.update({f'channel_x{j}':float(x) for j,x in enumerate(meta['channel_x'][pos])})
        row.update({f'multiplier_x{j}':float(x) for j,x in enumerate(meta['multiplier_x'][pos])})
        rows.append(row); query_cost += costs[s]
        labels.add((h,item['window'],item['case']))
    receipt = {'households':total_n, 'fit_households':fit_n,
               'audit_households':cfg['pilot_audit_households'], 'queries':len(rows),
               'unique_labels':len(labels), 'query_cost':float(query_cost),
               'label_cost':float(len(labels)*cfg['target_label_cost']),
               'label_unit_cost':cfg['target_label_cost']}
    receipt['total_upfront_cost'] = receipt['query_cost'] + receipt['label_cost']
    assert all(r['arrival_time'] <= r['deadline'] for r in rows)
    assert len({r['household_id'] for r in rows if r['phase']=='fit'}) == fit_n
    assert len({r['household_id'] for r in rows if r['phase']=='audit'}) == cfg['pilot_audit_households']
    return rows, receipt


def ridge_prior(x, y, penalty, prior):
    n = len(y)
    return np.linalg.solve(x.T@x/n + penalty*np.eye(x.shape[1]),
                           x.T@y/n + penalty*np.asarray(prior))


def row_arrays(rows):
    return (np.array([[r[f'channel_x{j}'] for j in range(6)] for r in rows]),
            np.array([[r[f'multiplier_x{j}'] for j in range(4)] for r in rows]),
            np.array([r['reading']-r['fitted_query_mean'] for r in rows]),
            np.array([r['sensitivity']*r['fitted_query_gain'] for r in rows]),
            np.array([r['residual'] for r in rows]))


def fit_correction(rows, c):
    """Only selected pilot table; no data object/oracle/test cohort accepted."""
    cfg = c['study']; fit = [r for r in rows if r['phase']=='fit']
    audit = [r for r in rows if r['phase']=='audit']
    x, psi, innovation, sk, residual = row_arrays(fit)
    channel = ridge_prior(x, innovation, cfg['channel_residual_ridge'], np.zeros(6))
    h = sk*(innovation-x@channel)
    multiplier = ridge_prior(psi*h[:,None], residual, cfg['multiplier_ridge'], [1.,1.,1.,0.])
    xa, psia, ia, ska, ra = row_arrays(audit)
    mult = np.clip(psia@multiplier, -cfg['multiplier_clip'], cfg['multiplier_clip'])
    delta = ska*(ia-xa@channel)*mult
    gains = 2*ra*delta-delta*delta
    gain_scale = np.zeros((2,3)); diagnostics = []
    for source in range(2):
        for state in range(3):
            mask = np.array([r['source']==source and r['state']==state for r in audit])
            b = np.array([r['base_score'] for r in audit])[mask]; g = gains[mask]
            raw = float(b@g/(b@b+len(b)*cfg['value_ridge']))
            scale = float(np.clip(raw,-cfg['gain_scale_clip'],cfg['gain_scale_clip']))
            gain_scale[source,state] = scale
            diagnostics.append({'source':source,'state':state,'audit_households':cfg['pilot_audit_households'],
                'audit_query_count':len(b),'mean_base_score':float(b.mean()),
                'mean_actual_gain':float(g.mean()),'unclipped_gain_scale':raw,'gain_scale':scale})
    model = {'channel':channel,'multiplier':multiplier,'gain_scale':gain_scale}
    model['digest'] = digest_arrays(channel,multiplier,gain_scale)
    for r,d,g in zip(audit,delta,gains):
        r['corrected_delta'] = float(d); r['corrected_actual_gain'] = float(g)
    for r in fit:
        xv = np.array([r[f'channel_x{j}'] for j in range(6)])
        pv = np.array([r[f'multiplier_x{j}'] for j in range(4)])
        d = r['sensitivity']*r['fitted_query_gain']*(r['reading']-r['fitted_query_mean']-xv@channel)
        d *= np.clip(pv@multiplier,-cfg['multiplier_clip'],cfg['multiplier_clip'])
        r['corrected_delta']=float(d); r['corrected_actual_gain']=float(2*r['residual']*d-d*d)
    return model, diagnostics


def correction_inputs(meta, model, c):
    cfg = c['study']
    means = meta['query_mean'] + (meta['channel_x']@model['channel'])[None]
    multipliers = np.clip(meta['multiplier_x']@model['multiplier'],
                          -cfg['multiplier_clip'],cfg['multiplier_clip'])
    score = model['gain_scale'][:,meta['state']]*meta['base_score']
    return means, multipliers, score


def prediction_delta(meta, readings, source, positions, kind, c, model=None, true_queries=None):
    p = np.asarray(positions, dtype=int)
    z = readings[source].ravel()[p]
    if kind == 'fitted':
        return meta['sensitivity'][p]*meta['query_gain'][source,p]*(z-meta['query_mean'][source,p])
    if kind == 'corrected':
        means,mult,_ = correction_inputs(meta,model,c)
        return meta['sensitivity'][p]*meta['query_gain'][source,p]*(z-means[source,p])*mult[p]
    if kind == 'oracle_true_centered':
        q = true_queries[source]
        return meta['sensitivity'][p]*q[2].ravel()[p]*(z-q[1].ravel()[p])
    raise ValueError(kind)


def evaluate(base, y, meta, qd, choice, c, kind, model=None, true_queries=None, trace_count=0):
    pred = base.copy().ravel(); costs = np.array([s['cost'] for s in c['acquisition']['sources']])
    for source in range(2):
        pos = np.flatnonzero(choice==source)
        pred[pos] += prediction_delta(meta,qd['readings'],source,pos,kind,c,model,true_queries)
    sq = (pred.reshape(base.shape)-y[None])**2
    household = sq.mean(axis=(2,3)); state = household.mean(axis=1)
    positions = np.flatnonzero(choice>=0)
    actual = float(costs[choice[positions]].sum())
    late = int(np.sum(qd['arrival'][choice[positions],positions] > qd['deadline'][positions]))
    assert late == 0
    metrics = {'mse_mean':float(state.mean()),'mse_worst':float(state.max()),
               'mse_normal':float(state[0]),'mse_stale':float(state[1]),'mse_missing':float(state[2]),
               'household_p95_worst':float(np.quantile(household.max(axis=0),.95)),
               'actual_deployment_cost':actual,'purchases':len(positions),
               'fast_purchases':int(np.sum(choice==0)),'slow_purchases':int(np.sum(choice==1)),
               'late_purchases':late,'choice_sha256':digest_arrays(choice)}
    traces = []
    # Fixed, deterministic audit sample, unrelated to values/errors; no training use.
    if len(positions) and trace_count:
        selected = positions[np.linspace(0,len(positions)-1,min(trace_count,len(positions)),dtype=int)]
        for pos in selected:
            source = int(choice[pos]); idx=np.unravel_index(int(pos),base.shape)
            delta = float(pred[pos]-base.ravel()[pos]); r=float(y[idx[1:]]-base[idx])
            traces.append({'position':int(pos),'source':source,'state':idx[0],
                'household_index':idx[1],'window':idx[2],'case':idx[3],
                'baseline':float(base[idx]),'target':float(y[idx[1:]]),'delta':delta,
                'actual_gain':float(2*r*delta-delta*delta),'reading':float(qd['readings'][source].ravel()[pos]),
                'cost':float(costs[source]),'arrival_time':float(qd['arrival'][source,pos]),
                'deadline':float(qd['deadline'][pos])})
    return metrics,traces


def study_seed(seed,c):
    cfg=c['study']; out={k:[] for k in ['per_seed','factorial_per_seed','pilot_queries','pilot_costs',
        'calibration','parameters','audits','query_trace']}
    costs=np.array([s['cost'] for s in c['acquisition']['sources']])
    pilot_n=cfg['pilot_fit_households']+cfg['pilot_audit_households']
    nominal_epsilon=v6.train_privacy(c)['training_recipe_epsilon']
    for ci,(condition,scenario) in enumerate(cfg['scenarios'].items()):
        for ri,(response_name,response) in enumerate(cfg['response_types'].items()):
            common={'seed':seed,'condition':condition,'response_type':response_name}
            tag=7000000+ci*100000+ri*10000
            ch,trans,start,public,pubids=v5.public_model(seed,tag,scenario['source_family'],c,response['interaction'])
            train=generated(seed,tag+10,cfg['fit_households'],scenario['fit_family'],True,False,c,response)
            x,y=v5.transformed(train,ch,trans)
            w,fitdiag=v5.fit_dp(seed,tag+20,x,y,start,'full',cfg['state_weights'],c,cfg['fit_households'])
            pilot=generated(seed,tag+11,pilot_n,scenario['sentinel_family'],True,True,c,response)
            qp=v5.query_data(seed,tag+21,pilot,ch,c)
            plan=v6.sentinel_plan(seed,tag+31,pilot,qp,c)
            observed,receipt=collect_pilot(pilot,ch,w,trans,qp,plan,c)
            model,calibration=fit_correction(observed,c)
            frozen_digest=model['digest']
            out['pilot_queries'].extend([{**common,**r} for r in observed])
            out['pilot_costs'].append({**common,**receipt,'model_digest':frozen_digest})
            out['calibration'].extend([{**common,**r} for r in calibration])
            for component in ['channel','multiplier','gain_scale']:
                for j,value in enumerate(model[component].ravel()):
                    out['parameters'].append({**common,'component':component,'index':j,'value':float(value)})
            # No test cohort exists before the candidate's parameters are fixed.
            test=generated(seed,tag+12,cfg['test_households'],scenario['test_family'],True,True,c,response)
            qt=v5.query_data(seed,tag+22,test,ch,c)
            meta=observable_metadata(test,ch,w,trans,qt,c)
            _,base,y=v6.baseline_prediction(test,ch,w,trans)
            _,_,score=correction_inputs(meta,model,c)
            n=base.size
            for budget in cfg['budget_units_per_case']:
                cap=int(np.floor(budget*n))
                for price in cfg['prices_per_unit']:
                    paid=v6.actions(meta['base_score'],meta,costs,cap,price,receipt['total_upfront_cost'],'total_cap')
                    assert paid is not None
                    for policy in cfg['deploy_policies']:
                        upfront=receipt['total_upfront_cost'] if policy in ['structured_residual','paid_pilot_sensitivity','same_rank_residual'] else 0.
                        if policy=='none':choice=np.full(n,-1,int)
                        elif policy=='sensitivity_optional':choice=v6.actions(meta['base_score'],meta,costs,cap,price,0.,'total_cap')
                        elif policy=='structured_residual':choice=v6.actions(score,meta,costs,cap,price,upfront,'total_cap')
                        else:choice=paid
                        kind='corrected' if policy in ['structured_residual','same_rank_residual'] else 'fitted'
                        is_primary=budget==.5 and price==.02
                        met,trace=evaluate(base,y,meta,qt,choice,c,kind,model,trace_count=cfg['trace_rows_per_policy'] if is_primary else 0)
                        total=met['actual_deployment_cost']+upfront
                        assert total<=cap+1e-9
                        label={**common,'budget_per_case':budget,'price':price,'policy':policy}
                        out['per_seed'].append({**label,'policy_role':cfg['policy_roles'][policy],**met,
                            'decision_cases':n,'common_cap':cap,'upfront_query_cost':receipt['query_cost'] if upfront else 0.,
                            'upfront_label_cost':receipt['label_cost'] if upfront else 0.,'upfront_total_cost':upfront,
                            'total_actual_cost':total,'total_objective_mse_plus_price':met['mse_mean']+price*total/n,
                            'deployment_objective_mse_plus_price':met['mse_mean']+price*met['actual_deployment_cost']/n,
                            'nominal_training_epsilon':nominal_epsilon,'target_pilot_is_dp':False,
                            'model_digest':frozen_digest if upfront else '', 'update_kind':kind})
                        out['query_trace'].extend([{**label,'experiment':'deployment','updater':kind,**r} for r in trace])
            # True channel and true response are isolated below from all learner calls.
            oracle,tq=v6.oracle_scores(test,ch,w,trans,qt,v6.true_channel(scenario['test_family'],c),c,response)
            for budget in cfg['budget_units_per_case']:
                cap=int(np.floor(budget*n))
                rank_scores={'fitted_sensitivity':meta['base_score'],
                    'oracle_signed_true_innovation_value':oracle['oracle_signed_true_innovation']}
                for ranking,values in rank_scores.items():
                    choice=v5.choose(values,costs,meta['eligible'],cap,meta['priority'],False,0.)
                    choice_digest=digest_arrays(choice)
                    for updater in cfg['factorial_updaters']:
                        met,trace=evaluate(base,y,meta,qt,choice,c,updater,model,true_queries=tq,
                            trace_count=cfg['trace_rows_per_policy'] if budget==.5 else 0)
                        assert met['choice_sha256']==choice_digest and met['actual_deployment_cost']==cap
                        label={**common,'budget_per_case':budget,'ranking':ranking,'updater':updater}
                        out['factorial_per_seed'].append({**label,**met,'decision_cases':n,'common_cap':cap,
                            'oracle_information_used':ranking!='fitted_sensitivity' or updater!='fitted',
                            'forced_common_cost':True,'baseline_predictor_fixed':True})
                        out['query_trace'].extend([{**common,'budget_per_case':budget,'price':0.,'policy':ranking,
                            'experiment':'factorial','updater':updater,**r} for r in trace])
            allids=pubids+train.ids+pilot.ids+test.ids
            assert len(allids)==len(set(allids))
            assert model['digest']==frozen_digest==digest_arrays(model['channel'],model['multiplier'],model['gain_scale'])
            out['audits'].append({**common,'split_ids_disjoint':True,'pilot_fit_audit_disjoint':True,
                'test_generated_after_model_freeze':True,'model_unchanged_on_test':True,
                'train_households':len(train.ids),'pilot_fit_households':cfg['pilot_fit_households'],
                'pilot_audit_households':cfg['pilot_audit_households'],'test_households':len(test.ids),
                'source_family':scenario['source_family'],'fit_family':scenario['fit_family'],
                'pilot_family':scenario['sentinel_family'],'test_family':scenario['test_family'],
                'null_target_weather':response['null_target_weather'],'target_pilot_is_dp':False,
                'training_clipping_rate':fitdiag['clipping_rate'],'model_digest':frozen_digest})
    return out
