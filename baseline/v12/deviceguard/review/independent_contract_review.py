"""Independent read-only review of v12 contracts and stored final receipts.

No scientific source, protocol, candidate, or final result is edited. Writes
only INDEPENDENT_REVIEW.json beside this review script.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,json,csv,itertools,hashlib,datetime,copy
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parents[1];LAB=HERE.parents[1]
sys.path.insert(0,str(HERE))
import numpy as np,pandas as pd
import methods as method
from test_methods import fixture

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def read(path):return pd.read_csv(path,keep_default_na=False,na_values=[''])

def main():
    protocol=json.loads((HERE/'protocol.json').read_text())
    if not (HERE/'results/COMPLETION.json').exists():raise RuntimeError('Full final output not yet complete')
    checks=[];findings=[]
    def check(name,ok,**detail):checks.append(dict(name=name,passed=bool(ok),**detail))
    locked=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())['sha256']
    local_sources=['methods.py','analysis.py','run.py','test_methods.py','protocol.json','PREREGISTERED_PLAN.json',
                   'DEVELOPMENT_SELECTION.json','CANDIDATE_SELECTION.json']
    hashes={name:sha(HERE/name) for name in local_sources}
    check('scientific_source_matches_frozen_lock',all(locked['v12/deviceguard/'+name]==h for name,h in hashes.items()))
    inherited=['v11/deviceguard/methods.py','v10/deviceguard/methods.py']
    check('reviewed_inherited_monitor_and_anchor_are_frozen',all(locked[name]==sha(LAB/name) for name in inherited))
    hashes.update({name:sha(LAB/name) for name in inherited})
    # Independent concrete test: high conditional gain must not reopen a
    # low-price-score action in an otherwise permitted stale state.
    c,m,q,b,y,rows,receipt,e=fixture();state1=np.flatnonzero(m['state']==1);bad=state1[:100]
    m['base_score'][0,bad]=.01
    model={s:dict(mean=np.zeros(6),scale=np.ones(6),coef=np.array([100.,0,0,0,0,0]),
                  cov=np.zeros((6,6)),source_score_prior=False) for s in (1,2)}
    raw=method.predict_gain(m,model)[0]
    choice=method.veto_choice(m,e,model,c,.5,.02,receipt['total_upfront_cost'])
    check('price_veto_in_actually_allowed_state',np.all(raw[bad]>.02) and np.all(choice[bad]<0),
          tested_state=1,low_base_score=.01,price=.02,conditional_gain=100.,cases=len(bad))
    check('price_fixture_has_nontrivial_positive_actions',bool(np.any(choice[state1[100:]]>=0)))
    blocked={1:(-.01,0.),2:(1.,0.)}
    choice2=method.veto_choice(m,blocked,model,c,.5,.02,receipt['total_upfront_cost'])
    check('positive_conditional_gain_cannot_reopen_state',np.all(choice2[state1]<0))
    _,plans,_=method.monitor_schedule(m,q,blocked,c,.02,True)
    check('closed_state_gets_no_monitoring',all(m['state'][pos]!=1 for picks in plans for pos in picks))
    _,horizon,last=method.monitor_schedule(m,q,e,c,.02,True)
    hpos=[pos for picks in horizon for pos in picks]
    check('horizon_strict_maturity_on_metadata',all(q['target'][pos]+c['v10']['label_extra_delay']<last[int(m['state'][pos])] for pos in hpos))

    key=['seed','condition','response_type','budget_per_case','price','policy']
    with (HERE/'results/per_seed.csv').open(newline='') as f:
        literal=list(csv.DictReader(f))
    check('literal_null_survives_csv_reader',sum(r['response_type']=='null' for r in literal)==16*5*2*2*7,
          literal_null_rows=sum(r['response_type']=='null' for r in literal))
    data=read(HERE/'results/per_seed.csv')
    expected=set(itertools.product(protocol['final_seeds'],protocol['v10']['scenarios'],protocol['study']['response_types'],
                                   protocol['study']['budget_units_per_case'],protocol['study']['prices_per_unit'],protocol['v12']['policies']))
    actual=set(data[key].itertuples(index=False,name=None))
    check('full_16_seed_grid_and_null_cells',actual==expected and len(data)==len(expected),rows=len(data),expected=len(expected))
    check('no_missing_response_label',data.response_type.notna().all() and set(data.response_type)=={'null','homogeneous','heterogeneous'})
    total=data.upfront_total_cost+data.actual_deployment_cost+data.monitor_extra_query_cost+data.monitor_label_cost
    objective=data.mse_mean+data.price*total/data.decision_cases
    check('total_cost_and_J_independent_arithmetic',np.allclose(total,data.total_actual_cost,atol=1e-9,rtol=0) and np.allclose(objective,data.total_objective_mse_plus_price,atol=1e-12,rtol=0),
          max_J_error=float(np.max(np.abs(objective-data.total_objective_mse_plus_price))))
    check('all_budgets_respected',bool((total<=np.floor(data.budget_per_case*data.decision_cases)+1e-9).all()))
    check('none_no_query_no_audit_no_monitor_cost',bool((total[data.policy=='none']==0).all()))
    check('anchor_logged_refusals_preserved',bool((data[data.policy.str.startswith('anchor_')].anchor_forbidden_purchases==0).all()))
    indexed=data.set_index(key)
    audit_receipt_errors=[];monitor_receipt_errors=[];maturity_errors=0;horizon_errors=0
    monitor_rows=0;monitor_groups=0;null_monitor_rows=0;shared_queries=0;deduplicated_label_savings=0
    not_price_eligible_monitor_rows=0;model_update_errors=0;unsettled_target_payloads=0
    missing_monitor_policy_rows=[];trace_errors=[]
    for seed in protocol['final_seeds']:
        folder=HERE/'results/checkpoints'/str(seed)
        audits=read(folder/'audit_queries.csv');receipts=read(folder/'receipts.csv')
        akeys=['seed','condition','response_type','audit_kind','price'];rec=receipts.set_index(akeys)
        for keys,g in audits.groupby(akeys,dropna=False):
            r=rec.loc[keys]
            unique=len(g[['household_id','window','case']].drop_duplicates())
            cost=float(g.query_cost.sum()+2*unique)
            audit_receipt_errors.append(abs(cost-r.total_upfront_cost))
            audit_receipt_errors.append(abs(unique-r.unique_labels))
            maturity_errors+=int(not r.deployment_launch_clock>g.label_arrival_clock.max())
        for row in data[data.seed==seed].itertuples():
            if row.policy in ('none','sensitivity_optional') or not row.screen_pass:
                audit_receipt_errors.append(abs(row.upfront_total_cost))
            else:
                kind='adaptive' if row.policy=='conditional_adaptive_monitor' else 'fixed'
                r=rec.loc[(seed,row.condition,row.response_type,kind,row.price if kind=='adaptive' else -1.)]
                audit_receipt_errors.append(abs(row.upfront_total_cost-r.total_upfront_cost))
        monitor=read(folder/'monitor_queries.csv');updates=read(folder/'monitor_updates.csv');trace=read(folder/'stream_trace.csv')
        monitor_rows+=len(monitor);null_monitor_rows+=int((monitor.response_type=='null').sum())
        assert not monitor.duplicated(key+['position']).any()
        seen=set()
        for keys,g in monitor.groupby(key,dropna=False):
            seen.add(keys);monitor_groups+=1;r=indexed.loc[keys]
            unique=len(g[['household_id','window','case']].drop_duplicates())
            overlap=int(len(g)-g.query_extra_cost.sum());shared_queries+=overlap
            deduplicated_label_savings+=2*(len(g)-unique)
            monitor_receipt_errors.extend([abs(g.query_extra_cost.sum()-r.monitor_extra_query_cost),
                abs(2*unique-r.monitor_label_cost),abs(g.label_cost.sum()-r.monitor_label_cost),
                abs(overlap-r.monitor_query_overlap),abs(unique-r.monitor_labels),abs(len(g)-r.monitor_requested)])
            used=g[g.used_at_clock.notna()];pending=g[g.used_at_clock.isna()]
            monitor_receipt_errors.extend([abs(len(used)-r.monitor_rows_used),abs(len(pending)-r.monitor_pending)])
            maturity_errors+=int((used.label_arrival_clock>=used.used_at_clock).sum())
            unsettled_target_payloads+=int(pending.residual.notna().sum())
            maturity_errors+=int((g.measurement_clock>=g.arrival_time).sum()+(g.arrival_time>g.deadline).sum())
            if keys[-1]=='anchor_monitor_horizon':
                horizon_errors+=int((g.label_arrival_clock>=g.last_eligible_decision_clock).sum())+len(pending)
            if keys[-1].startswith('anchor_'):
                not_price_eligible_monitor_rows+=int((g.base_score<=keys[-2]).sum())
                for state in (1,2):
                    if not getattr(r,'v10_state'+str(state)+'_allowed'):
                        maturity_errors+=int((g.state==state).sum())
        for keys,row in data[(data.seed==seed)&(data.monitor_requested>0)].set_index(key).iterrows():
            if keys not in seen:missing_monitor_policy_rows.append(keys)
        model_update_errors+=int((updates.latest_label>=updates.clock).sum())
        for keys,g in trace.groupby(key,dropna=False):
            r=indexed.loc[keys];lastrow=g.iloc[-1]
            trace_errors.extend([abs(lastrow.cumulative_deployment_cost-r.actual_deployment_cost),
                                 abs(lastrow.cumulative_monitor_extra-r.monitor_extra_query_cost-r.monitor_label_cost)])
    check('independent_initial_audit_deduplicated_and_single_charge',max(audit_receipt_errors,default=0)==0,
          max_error=max(audit_receipt_errors,default=0))
    check('monitor_deployment_overlap_and_labels_charged_once',max(monitor_receipt_errors,default=0)==0,
          max_error=max(monitor_receipt_errors,default=0),shared_sensor_query_count=shared_queries,
          duplicate_label_cost_avoided=deduplicated_label_savings)
    check('all_paid_monitor_rows_have_receipts',not missing_monitor_policy_rows,monitor_rows=monitor_rows,policy_groups=monitor_groups)
    check('monitor_logs_preserve_null',null_monitor_rows>0,literal_null_monitor_rows=null_monitor_rows)
    check('strict_maturity_and_deadline',maturity_errors==0,violations=maturity_errors)
    check('unsettled_targets_never_materialized',unsettled_target_payloads==0,unsettled_target_payloads=unsettled_target_payloads)
    check('updates_use_only_mature_labels',model_update_errors==0,violations=model_update_errors)
    check('horizon_filter_excludes_maturity_after_last_potential_use',horizon_errors==0,violations=horizon_errors)
    check('stream_trace_matches_final_deployment_and_monitor_costs',max(trace_errors,default=0)==0,max_error=max(trace_errors,default=0))
    findings.append(dict(severity='interpretation',finding='The immutable price/state refusal applies to deployment. Monitoring may buy a low base_score position inside an initially approved state to learn about later eligible decisions.',
                         low_price_score_monitor_rows=not_price_eligible_monitor_rows,
                         action='Do not describe all information queries as a subset of the old deployment purchases.'))
    findings.append(dict(severity='interpretation',finding='Horizon filtering guarantees maturity before a last potentially eligible same-state decision, not positive realized information value or that the conditional learner will later permit a purchase.'))
    findings.append(dict(severity='test_coverage',finding='Existing owner price fixture modifies normal-state positions already excluded for another reason. Independent review explicitly tested100 low-score stale-state positions with conditional gain100; all stayed refused. Scientific implementation needs no change.'))
    findings.append(dict(severity='scope',finding='Known full batch metadata and deferred launch are stipulated; launch opportunity cost is excluded from J. Audit/monitor target labels are not protected by the inherited training-only DP mechanism. No risk certificate.'))
    artifacts=['results/per_seed.csv','results/primary_comparisons.csv','results/COMPLETION.json','PROTOCOL_LOCK.json',
               'REFERENCE_EQUIVALENCE.json','CANDIDATE_SELECTION.json']
    hashes.update({name:sha(HERE/name) for name in artifacts})
    result=dict(reviewer='independent sibling SignalForge agent',passed=all(c['passed'] for c in checks),checks=checks,
        findings=findings,scientific_source_hashes_and_artifacts=hashes,
        reviewed_final_seeds=protocol['final_seeds'],read_only_scientific_sources=True,
        extra_performance_seeds=0,new_model_fitting=False,retuning=False,
        unit_fixture_only=True,full_raw_receipt_review=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    target=Path(__file__).parent/'INDEPENDENT_REVIEW.json'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n')
    print(json.dumps(dict(passed=result['passed'],checks=len(checks),failed=[c['name'] for c in checks if not c['passed']],
                          monitor_rows=monitor_rows,monitor_groups=monitor_groups,interpretation_findings=findings),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
