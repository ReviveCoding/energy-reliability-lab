from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import json,inspect
import numpy as np
from cost_policy import ROOT,ARM,decide,development_case,observable_features,fit_ridge,predict,run_cost_policy,train,dump

def main():
    p=json.loads((ROOT/'protocol.json').read_text());cfg=p['sentinel'];checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    check('development_test_seed_disjoint',not set(p['development_seeds'])&set(p['test_seeds']))
    check('eight_seeds_per_training_stage',all(sum(i%4==j for i in range(len(p['development_seeds'])))==8 for j in range(4)))
    signature=inspect.signature(observable_features)
    check('feature_api_excludes_world_truth_future',set(signature.parameters)=={'n','outputs','decisions','pool'})
    allcases=list(development_case(p['debug_seed'],'strong_control',cfg,p))
    before={}
    for scenario,truth,current,law,p0,counts,unsup in allcases:
        outputs,d,pool=decide(law,p0,counts,current[:0],cfg,unsup)
        before[scenario]=observable_features(0,outputs,d,pool)
    check('unlabeled_prior_full_features_equal',before['prior_shift']==before['same_events_law_shift'])
    scenario,truth,current,law,p0,counts,unsup=allcases[2]
    decider=lambda prefix:decide(law,p0,counts,prefix,cfg,unsup)
    features=before[scenario];names=sorted(features)
    def constant_model(v):return dict(feature_names=names,mean=[0.]*len(names),scale=[1.]*len(names),coef=[v]+[0.]*len(names))
    for cap in p['caps']:
        for value,label in [(-1,'stop'),(1,'continue')]:
            models={str(cap):{str(n):constant_model(value) for n in p['budgets'] if n<cap}}
            requests=[]
            def provider(n):requests.append(n);return current[:n].copy()
            n,Q,d,trace=run_cost_policy(provider,decider,p['budgets'],cap,models)
            check(f'{label}_reads_only_requested_prefix_cap{cap}',requests==[t['requested_labels'] for t in trace])
            check(f'{label}_terminal_budget_cap{cap}',n==(0 if value<0 else cap))
            check(f'{label}_no_future_query_cap{cap}',max(requests)==n)
            if value<0:check(f'no_query_returns_baseline_cap{cap}',np.array_equal(Q,decider(current[:0])[0]['mature_baseline']))
    toy=[dict(x=float(i),z=float(i%3)) for i in range(20)];model=fit_ridge(toy,[.2*i-.5 for i in range(20)],p['ridge_penalty'])
    check('ridge_predictions_finite',all(np.isfinite(predict(model,x)) for x in toy))
    check('ridge_pure_serialization',all(predict(model,x)==predict(json.loads(json.dumps(model)),x) for x in toy))
    # A synthetic four-block rollout checks target bookkeeping and terminal cost.
    cases=[]
    for stage in range(4):
        for j in range(3):
            cases.append(dict(seed=1000+stage*10+j,operator='test',scenario='test',training_block=stage,
                features={str(n):dict(x=float(j),z=float(n)) for n in p['budgets']},
                risk={str(n):1.-.0001*n for n in p['budgets']}))
    trained,rows=train(cases,p)
    check('cap512_trains_only_nonterminal_stages',set(trained['512'])=={'0','32','128'})
    check('cap2048_trains_only_nonterminal_stages',set(trained['2048'])=={'0','32','128','512'})
    check('target_uses_correct_stage_block',all(row['training_block']==p['budgets'].index(row['current_budget']) for row in rows))
    check('target_accounts_all_future_paid_labels',all(abs(row['privileged_simulation_target']-(.0001-p['price']/p['horizon'])*(row['rollout_stop_budget']-row['current_budget']))<1e-12 for row in rows))
    dump(ROOT/'invariant_verification.json',dict(passed=len(checks),checks=checks));print(json.dumps(dict(passed=len(checks))))

if __name__=='__main__':main()
