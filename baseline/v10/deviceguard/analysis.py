from __future__ import annotations
import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t,binomtest
def paired(a,b,**labels):
    a=np.asarray(a,float);b=np.asarray(b,float);d=a-b;n=len(d);se=float(d.std(ddof=1)/np.sqrt(n)) if n>1 else 0.
    half=float(t.ppf(.975,n-1)*se) if n>1 else 0.;p=float(2*t.sf(abs(d.mean())/se,n-1)) if se>0 else (1. if abs(d.mean())<1e-15 else 0.)
    wins=int((d<-1e-12).sum());losses=int((d>1e-12).sum());sign=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.
    return dict(**labels,n_pairs=n,candidate_mean=float(a.mean()),reference_mean=float(b.mean()),difference=float(d.mean()),
        relative_percent=float(100*d.mean()/b.mean()) if b.mean() else 0.,ci95_pointwise_low=float(d.mean()-half),ci95_pointwise_high=float(d.mean()+half),
        p_unadjusted=p,sign_p=sign,wins=wins,ties=n-wins-losses,losses=losses)
def holm(rows):
    for family in {r['family'] for r in rows if r['family']}:
        group=[r for r in rows if r['family']==family]
        for src,dest in [('p_unadjusted','p_holm'),('sign_p','sign_p_holm')]:
            acc=0.
            for i,r in enumerate(sorted(group,key=lambda x:x[src])):
                acc=max(acc,min(1.,(len(group)-i)*r[src]));r[dest]=acc
def summarize(out):
    candidate=json.loads((Path(__file__).resolve().parent/'protocol.json').read_text())['v10']['fixed_candidate']
    f=pd.read_csv(out/'per_seed.csv',keep_default_na=False)
    keys=['condition','response_type','budget_per_case','price','policy']
    metrics=['mse_mean','mse_worst','mse_stale','mse_missing','household_p95_worst','upfront_total_cost','total_actual_cost','total_objective_mse_plus_price']
    f.groupby(keys)[metrics].mean().to_csv(out/'aggregate.csv',float_format='%.17g')
    rows=[]
    for labels,g in f.groupby(keys[:-1],sort=True):
        for ca,re,contrast in [(candidate,'sensitivity_optional','candidate_vs_sensitivity'),(candidate,'none','candidate_vs_none'),
            ('audit_gate_mean','audit_paid_no_gate','eligibility_effect'),('audit_gate_se','audit_gate_mean','se_penalty_effect'),
            (candidate,'v8_screened_coherent','candidate_vs_old_screen')]:
            a=g[g.policy.eq(ca)].sort_values('seed');b=g[g.policy.eq(re)].sort_values('seed');assert a.seed.tolist()==b.seed.tolist()
            primary=labels[1]=='heterogeneous' and labels[2:]==(.5,.02)
            family=('device_deployment_10' if contrast.startswith('candidate_vs_') and re!='v8_screened_coherent' else 'device_mechanism_10' if contrast.endswith('_effect') else '') if primary else ''
            rows.append(paired(a.total_objective_mse_plus_price,b.total_objective_mse_plus_price,**dict(zip(keys[:-1],labels)),candidate=ca,reference=re,contrast=contrast,family=family))
    holm(rows);pd.DataFrame(rows).to_csv(out/'paired.csv',index=False,float_format='%.17g')
    pd.DataFrame([r for r in rows if r['family']]).to_csv(out/'primary_comparisons.csv',index=False,float_format='%.17g')
    p=f[f.response_type.eq('heterogeneous')&f.budget_per_case.eq(.5)&f.price.eq(.02)]
    macro=p[p.condition.ne('after_current_audit_shift')].groupby(['seed','policy']).total_objective_mse_plus_price.mean().reset_index()
    macro.to_csv(out/'macro_per_seed.csv',index=False,float_format='%.17g')
    m=macro.pivot(index='seed',columns='policy',values='total_objective_mse_plus_price')
    result=paired(m[candidate],m.sensitivity_optional,contrast='original4_macro_vs_sensitivity',family='device_macro_1',candidate=candidate)
    holm([result]);pd.DataFrame([result]).to_csv(out/'macro_comparison.csv',index=False,float_format='%.17g')
    return rows,result
