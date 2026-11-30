"""Paid ranking/updater factorial. All v1-v8 modules are read-only dependencies."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import sys
sys.dont_write_bytecode = True
import importlib.util
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
spec = importlib.util.spec_from_file_location('deviceguard_v8_readonly_v9',LAB/'v8/deviceguard/methods.py')
v8 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = v8
spec.loader.exec_module(v8)
v6,v5 = v8.v6,v8.v5
digest_arrays = v8.digest_arrays
ARMS = {
    'none': ('none','fitted',False),
    'sensitivity_optional': ('old','fitted',False),
    'paid_old_fitted': ('old','fitted',True),
    'paid_old_coherent': ('old','coherent',True),
    'paid_new_fitted': ('new','fitted',True),
    'paid_new_coherent': ('new','coherent',True),
    'paid_new_coherent_fast': ('new_fast','coherent',True),
    'structured_residual': ('structured','corrected',True),
}


def choose_all(meta,coherent,structured,receipt,c,budget,price):
    """Only pre-purchase metadata and frozen pilot models enter this routine."""
    n=meta['base_score'].shape[1]
    costs=np.array([s['cost'] for s in c['acquisition']['sources']])
    cap=int(np.floor(budget*n))
    _,newscore=v8.coherent_inputs(meta,coherent)
    _,_,oldstructured=v8.correction_inputs(meta,structured,c)
    out={}
    for name,(ranking,updater,paid) in ARMS.items():
        upfront=receipt['total_upfront_cost'] if paid else 0.
        if ranking=='none':choice=np.full(n,-1,int)
        else:
            score=meta['base_score'] if ranking=='old' else oldstructured if ranking=='structured' else newscore
            allowed=meta
            if ranking=='new_fast':
                allowed=dict(meta,eligible=meta['eligible'].copy())
                allowed['eligible'][1]=False
            choice=v6.actions(score,allowed,costs,cap,price,upfront,'total_cap')
        if choice is None:raise ValueError('Pilot cost exceeds total hard cap')
        out[name]=(choice,updater,upfront)
    assert np.array_equal(out['paid_old_fitted'][0],out['paid_old_coherent'][0])
    assert np.array_equal(out['paid_new_fitted'][0],out['paid_new_coherent'][0])
    assert not np.any(out['paid_new_coherent_fast'][0]==1)
    return out


def realized_selection_diagnostics(base,y,meta,qd,choice,c,updater,coherent,price):
    """Outcome-dependent evaluation only, called after every action is frozen.

    The hindsight positive-gain count is not expected gain, policy regret, or a
    purchasable oracle. Potential readings were generated for paired evaluation.
    """
    residual=np.broadcast_to(y[None],base.shape).ravel()-base.ravel()
    pos=np.arange(base.size)
    costs=np.array([s['cost'] for s in c['acquisition']['sources']])
    gains=[]
    for source in range(2):
        delta=v8.prediction_delta(meta,qd['readings'],source,pos,updater,c,coherent_model=coherent)
        gains.append(2*residual*delta-delta*delta)
    gains=np.stack(gains)
    net=gains-price*costs[:,None]
    selected=np.flatnonzero(choice>=0)
    unselected=choice<0
    best=np.max(np.where(meta['eligible'],net,-np.inf),axis=0)
    selected_net=net[choice[selected],selected]
    return dict(
        realized_gross_gain_sum=float(gains[choice[selected],selected].sum()),
        realized_net_gain_sum=float(selected_net.sum()),
        selected_realized_negative_net_count=int(np.sum(selected_net<0)),
        unselected_realized_positive_net_count=int(np.sum(unselected&(best>0))),
        selected_suboptimal_source_realized_count=int(np.sum(best[selected]>selected_net+1e-12)),
        diagnostics_use_realized_test_targets=True,
        diagnostics_have_no_deployment_access=True)


def study_seed(seed,c):
    cfg=c['study']
    out={key:[] for key in ['per_seed','pilot_costs','pilot_queries','moments','audits','selection_diagnostics','query_trace','amortization']}
    pilot_n=cfg['pilot_fit_households']+cfg['pilot_audit_households']
    for ci,(condition,scenario) in enumerate(cfg['scenarios'].items()):
      for ri,(response_name,response) in enumerate(cfg['response_types'].items()):
        common=dict(seed=seed,condition=condition,response_type=response_name)
        # Retain the v8 namespace and tag construction. Fresh seeds change draws.
        tag=8000000+ci*100000+ri*10000
        ch,trans,start,public,pubids=v5.public_model(seed,tag,scenario['source_family'],c,response['interaction'])
        train=v8.generated(seed,tag+10,cfg['fit_households'],scenario['fit_family'],True,False,c,response)
        x,y=v5.transformed(train,ch,trans)
        w,fitdiag=v5.fit_dp(seed,tag+20,x,y,start,'full',cfg['state_weights'],c,cfg['fit_households'])
        pilot=v8.generated(seed,tag+11,pilot_n,scenario['sentinel_family'],True,True,c,response)
        qp=v5.query_data(seed,tag+21,pilot,ch,c)
        plan=v6.sentinel_plan(seed,tag+31,pilot,qp,c)
        observed,receipt=v8.collect_pilot(pilot,ch,w,trans,qp,plan,c)
        structured,_=v8.fit_correction(observed,c)
        coherent,moments=v8.fit_coherent(observed,c)
        frozen=digest_arrays(coherent['q'],coherent['a'],coherent['b'])
        out['pilot_queries'].extend(common|r for r in observed)
        out['pilot_costs'].append(common|receipt|dict(coherent_digest=frozen))
        out['moments'].extend(common|r for r in moments)
        test=v8.generated(seed,tag+12,cfg['test_households'],scenario['test_family'],True,True,c,response)
        qt=v5.query_data(seed,tag+22,test,ch,c)
        meta=v8.observable_metadata(test,ch,w,trans,qt,c)
        _,base,y=v6.baseline_prediction(test,ch,w,trans)
        n=base.size
        for budget in cfg['budget_units_per_case']:
          for price in cfg['prices_per_unit']:
            choices=choose_all(meta,coherent,structured,receipt,c,budget,price)
            before={k:digest_arrays(v[0]) for k,v in choices.items()}
            case_rows={}
            for name,(choice,updater,upfront) in choices.items():
                primary=(budget==.5 and price==.02)
                met,trace=v8.evaluate(base,y,meta,qt,choice,c,updater,structured,
                    coherent_model=coherent,trace_count=8 if primary else 0)
                total=met['actual_deployment_cost']+upfront
                assert total<=np.floor(budget*n)+1e-9
                label=common|dict(budget_per_case=budget,price=price,policy=name)
                row=label|met|dict(decision_cases=n,common_cap=int(np.floor(budget*n)),
                    upfront_total_cost=upfront,total_actual_cost=total,
                    price_component=price*total/n,
                    total_objective_mse_plus_price=met['mse_mean']+price*total/n,
                    update_kind=updater,rank_kind=ARMS[name][0],pilot_purchased=bool(upfront),
                    diagnostic_matched_pilot=name.startswith('paid_'),
                    coherent_digest=frozen,target_pilot_is_dp=False)
                out['per_seed'].append(row);case_rows[name]=row
                out['query_trace'].extend(label|r for r in trace)
                if primary and name not in ('none','structured_residual'):
                    diag=realized_selection_diagnostics(base,y,meta,qt,choice,c,updater,coherent,price)
                    assert abs(diag['realized_gross_gain_sum']/n-(case_rows['none']['mse_mean']-met['mse_mean']))<1e-12
                    out['selection_diagnostics'].append(label|diag)
            # Amortization holds deployment behavior and distribution fixed; it
            # is not a new large-cohort experiment or a reoptimized policy curve.
            for name,row in case_rows.items():
                if not row['pilot_purchased']:continue
                for refname in ['none','sensitivity_optional']:
                    ref=case_rows[refname]
                    before_pilot_gain=(ref['mse_mean']-row['mse_mean'])-price*(row['actual_deployment_cost']-ref['actual_deployment_cost'])/n
                    break_even=price*row['upfront_total_cost']/before_pilot_gain if before_pilot_gain>0 else None
                    out['amortization'].append(common|dict(budget_per_case=budget,price=price,policy=name,reference=refname,
                        per_case_gain_before_pilot=before_pilot_gain,break_even_decision_cases=break_even,
                        break_even_exists=before_pilot_gain>0,evaluated_decision_cases=n,
                        descriptive_fixed_behavior=True,assumes_gain_persists=True))
            assert before=={k:digest_arrays(v[0]) for k,v in choices.items()}
        ids=pubids+train.ids+pilot.ids+test.ids
        assert len(set(ids))==len(ids)
        assert frozen==digest_arrays(coherent['q'],coherent['a'],coherent['b'])
        out['audits'].append(common|dict(split_ids_disjoint=True,coherent_fixed_before_test=True,
            choices_frozen_before_hindsight=True,old_rank_masks_equal=True,new_rank_masks_equal=True,
            pilot_queries=receipt['queries'],pilot_unique_labels=receipt['unique_labels'],
            target_pilot_is_dp=False,source_family=scenario['source_family'],pilot_family=scenario['sentinel_family'],
            test_family=scenario['test_family'],training_clipping_rate=fitdiag['clipping_rate']))
    return out
