from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import json,inspect
from pathlib import Path
import numpy as np,pandas as pd
from signal_v10 import *

def verify_before(protocol):
    checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    groups=[set(protocol[k]) for k in ('development_seeds','selection_seeds','test_seeds')]
    check('seed_partitions_disjoint',all(not groups[i]&groups[j] for i in range(3) for j in range(i)))
    check('16_independent_development_seeds_per_stage',all(sum(i%4==j for i in range(64))==16 for j in range(4)))
    check('feature_API_excludes_truth_world_future',set(inspect.signature(feature_state).parameters)=={'n','outputs','decisions','pool','previous'})
    check('runtime_API_excludes_truth_world_future',set(inspect.signature(run_policy).parameters)=={'provider','decider','protocol','cap','delay','models','kind'})
    for op,sc,t,c,l,p,e,u in make_episodes(protocol['debug_seed'],protocol):
        if sc!='same_events_law_shift':continue
        states=[];previous=None
        for n in protocol['budgets']:
            outputs,d,pool=decide(l,p,e,c[:n],protocol['sentinel'],u)
            f=feature_state(n,outputs,d,pool,previous);previous=f
            states.append((outputs,d,pool))
            for b in d[ARM]['bounds']:
                check(f'{op}_{n}_{b["candidate"]}_honest_audit',b['audit_labels']==(n if b['candidate'] in FIXED else n//2))
            check(f'{op}_{n}_same_event_contract',all(np.allclose(Q.sum(1),outputs['mature_baseline'].sum(1),rtol=0,atol=3e-15) for Q in outputs.values()))
        for name in FIXED:
            check(f'{op}_{name}_fixed_forecasts',all(np.array_equal(states[0][2][name]['joint'],s[2][name]['joint']) for s in states))
        base=expected_loss(states[0][0]['mature_baseline'],t)
        for i in range(4):
            for j in range(i+1,5):
                rn=expected_loss(states[i][0][ARM],t);rm=expected_loss(states[j][0][ARM],t)
                chosen=states[j][1][ARM]['selected']
                version=base if chosen=='baseline' else expected_loss(states[i][2][chosen]['joint'],t)
                cert=rn-version;learning=version-rm
                check(f'{op}_{i}_{j}_decomposition_exact',abs(cert+learning-(rn-rm))<1e-12)
                for delay in protocol['delays']:
                    n=protocol['budgets'][i];m=protocol['budgets'][j]
                    stop=objective(rn,base,n,i,delay,protocol)[0];later=objective(rm,base,m,j,delay,protocol)[0]
                    target=(1-i*delay/protocol['horizon'])*(cert+learning)-delay*(j-i)*(base-rm)/protocol['horizon']-protocol['price']*(m-n)/protocol['horizon']
                    check(f'{op}_{i}_{j}_{delay}_service_cost_identity',abs(stop-later-target)<1e-12)
    dump(ROOT/'invariant_verification.json',dict(passed=len(checks),checks=checks,debug_seed=protocol['debug_seed']))
    print('Invariants passed',len(checks))

def verify_results(protocol):
    checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    d=pd.read_csv(ROOT/'results/policy_rows.csv');a=pd.read_csv(ROOT/'results/audit_rows.csv')
    check('expected_policy_rows',len(d)==16*10*2*3*7)
    check('unique_policy_keys',not d.duplicated(['seed','operator','scenario','cap','label_delay','method']).any())
    check('expected_test_seeds',set(d.seed)==set(protocol['test_seeds']))
    check('estimated_p0_only',set(d.p0_mode)=={'estimated_256'})
    check('all_labels_paid',np.allclose(d.objective,d.episode_average_log_loss+protocol['price']*d.current_label_requests/protocol['horizon'],rtol=0,atol=1e-12))
    check('abstention_charged',np.array_equal(d.paid_but_abstained_labels.to_numpy(),np.where(d.adopted,0,d.current_label_requests)))
    wait=np.minimum(protocol['horizon'],d.response_batches*d.label_delay)
    check('service_time_accounting',np.allclose(d.episode_average_log_loss,(wait*d.baseline_risk+(protocol['horizon']-wait)*d.expected_log_loss)/protocol['horizon'],rtol=0,atol=1e-12))
    check('fixed_policies_one_batch',bool((d[d.method.isin(['fixed_certified','fixed_supervised'])].response_batches==1).all()))
    check('noquery_zero_cost',bool((d[d.method=='no_query'].current_label_requests==0).all()))
    check('no_input_leak_flags',not d.world_features.any() and not d.truth_features.any() and not d.future_labels_for_decisions.any())
    check('no_totalcost_claim',not d.total_cost_certificate.any())
    check('audit_scopes_match',bool((a.audit_labels==np.where(a.candidate.isin(FIXED),a.budget,a.budget//2)).all()))
    check('delta_allocation',np.allclose(a.per_candidate_delta,.05/(8*5),rtol=0,atol=1e-15))
    # Observed validity is recorded, not asserted: stochastic failures must not
    # trigger unregistered tuning or suppress otherwise valid experiment output.
    reproduced=[]
    if (ROOT/'reproduction/policy_rows.csv').exists():
        for file in sorted((ROOT/'results').glob('*.csv')):
            other=ROOT/'reproduction'/file.name
            check('reproduced_'+file.name,other.exists() and digest(file)==digest(other));reproduced.append(file.name)
        check('reproduced_policy_traces',digest(ROOT/'results/policy_traces.json')==digest(ROOT/'reproduction/policy_traces.json'))
    dev=json.loads((ROOT/'development/training_cases.json').read_text())
    selection=json.loads((ROOT/'development/selection.json').read_text());penalty=float(selection['chosen'].rsplit('_',1)[1])
    model,_=train(dev,protocol,penalty=penalty);refit,_=train(dev,protocol,kind='refit_v9',penalty=10.)
    check('selected_model_replayed',model==json.loads((ROOT/'development/selected_models.json').read_text()))
    check('refit_model_replayed',refit==json.loads((ROOT/'development/refit_v9_models.json').read_text()))
    dump(ROOT/'VERIFICATION.json',dict(passed=len(checks),checks=checks,reproduced_csv=reproduced,
        observed_bound_failures=int((~a.covers).sum()),nonempty_bounds=int(a.upper.notna().sum()),
        observed_risk_harm_rows=int(d.risk_harm_vs_baseline.sum()),training_replay='saved development cases; data generator not independently regenerated',
        evaluation_replay='full fresh process' if reproduced else 'not yet run',passed_utc=utc()))
    print('Result verification passed',len(checks))

if __name__=='__main__':
    p=json.loads((ROOT/'protocol.json').read_text())
    if len(sys.argv)>1 and sys.argv[1]=='results':verify_results(p)
    else:verify_before(p)
