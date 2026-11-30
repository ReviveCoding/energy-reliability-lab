"""Independent verification of frozen outputs; no model refits or edits."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import json,hashlib,warnings
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import ttest_rel,binomtest
from run import sources,HERE


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    out=HERE/'results';rep=HERE/'reproduction'
    comparisons={p.name:sha(p)==sha(rep/p.name) for p in sorted(out.glob('*.csv'))}
    assert all(comparisons.values())
    lock=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())
    assert lock['sha256']==sources()
    df=pd.read_csv(out/'per_seed.csv',keep_default_na=False)
    keys=['seed','condition','response_type','budget_per_case','price','policy']
    assert not df.duplicated(keys).any()
    assert len(df)==6144 and df.seed.nunique()==16
    assert np.max(abs(df.total_objective_mse_plus_price-df.mse_mean-df.price*df.total_actual_cost/df.decision_cases))<3e-15
    assert (df.total_actual_cost<=df.common_cap+1e-9).all() and not df.late_purchases.any()
    assert (df[df.policy=='paid_new_coherent_fast'].slow_purchases==0).all()
    join=['seed','condition','response_type','budget_per_case','price']
    mask_checks={}
    for a,b in [('paid_old_fitted','paid_old_coherent'),('paid_new_fitted','paid_new_coherent')]:
        m=df[df.policy==a].merge(df[df.policy==b],on=join,suffixes=('_a','_b'),validate='one_to_one')
        assert (m.choice_sha256_a==m.choice_sha256_b).all()
        assert (m.total_actual_cost_a==m.total_actual_cost_b).all()
        mask_checks[a+'__'+b]=len(m)
    raw=pd.read_csv(out/'primary_comparisons.csv',keep_default_na=False);recalc=[]
    errors={k:0. for k in ['difference','p_unadjusted','sign_p','p_holm','sign_p_holm']}
    for r in raw.to_dict('records'):
        sub=df[(df.condition==r['condition'])&(df.response_type==r['response_type'])&(df.budget_per_case==r['budget_per_case'])&(df.price==r['price'])]
        a=sub[sub.policy==r['candidate']].sort_values('seed')[r['metric']].to_numpy()
        b=sub[sub.policy==r['reference']].sort_values('seed')[r['metric']].to_numpy();d=a-b
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');test=ttest_rel(a,b)
        p=float(test.pvalue) if np.isfinite(test.pvalue) else (1. if np.all(d==0) else 0.)
        wins=int(np.sum(d<-1e-12));losses=int(np.sum(d>1e-12))
        sp=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.
        assert (wins,len(d)-wins-losses,losses)==(r['wins'],r['ties'],r['losses'])
        computed=dict(r,difference=float(d.mean()),p_unadjusted=p,sign_p=sp)
        for key in ['difference','p_unadjusted','sign_p']:errors[key]=max(errors[key],abs(computed[key]-r[key]))
        recalc.append(computed)
    for family in raw.family.unique():
        ids=[i for i,r in enumerate(recalc) if r['family']==family]
        for field,dest in [('p_unadjusted','p_holm'),('sign_p','sign_p_holm')]:
            p=np.array([recalc[i][field] for i in ids]);order=np.argsort(p,kind='stable')
            adj=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(ids),0,-1)))
            for at,value in zip(order,adj):errors[dest]=max(errors[dest],abs(float(value)-recalc[ids[at]][dest]))
    assert max(errors.values())<1e-11
    result=dict(status='passed',csv_reproduction=comparisons,csv_reproduced=len(comparisons),
        frozen_source_and_protocol_preserved=True,unique_core_rows=len(df),independent_seeds=16,
        matching_mask_comparisons=mask_checks,cost_identity_verified=True,no_late_queries=True,
        primary_comparisons_recalculated=len(recalc),maximum_statistical_errors=errors,
        tests_passed=7,whole_parent_artifact_check_delegated_to_root=True)
    (HERE/'VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
