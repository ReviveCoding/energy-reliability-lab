from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import t,binomtest


def paired(a,b,**labels):
    a=np.asarray(a,float);b=np.asarray(b,float);d=a-b;n=len(d)
    se=float(d.std(ddof=1)/np.sqrt(n)) if n>1 else float('nan')
    half=float(t.ppf(.975,n-1)*se) if n>1 else float('nan')
    p=float(2*t.sf(abs(d.mean())/se,n-1)) if se>0 else (1. if d.mean()==0 else 0.)
    wins=int((d < -1e-12).sum());losses=int((d>1e-12).sum());ties=n-wins-losses
    sign=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.
    return dict(**labels,n_pairs=n,candidate_mean=float(a.mean()),reference_mean=float(b.mean()),
        difference=float(d.mean()),relative_percent=float(100*d.mean()/b.mean()) if b.mean()!=0 else np.nan,
        ci95_pointwise_low=float(d.mean()-half),ci95_pointwise_high=float(d.mean()+half),
        p_unadjusted=p,sign_p=sign,wins=wins,ties=ties,losses=losses)


def holm(rows):
    for family in sorted(set(r['family'] for r in rows if r['family'])):
        group=[r for r in rows if r['family']==family]
        for source,dest in [('p_unadjusted','p_holm'),('sign_p','sign_p_holm')]:
            acc=0.
            for i,row in enumerate(sorted(group,key=lambda r:r[source])):
                acc=max(acc,min(1.,(len(group)-i)*row[source]))
                row[dest]=acc
    return rows


CONTRASTS=[
 ('paid_old_coherent','paid_old_fitted','updater_given_old_rank'),
 ('paid_new_coherent','paid_new_fitted','updater_given_new_rank'),
 ('paid_new_fitted','paid_old_fitted','ranking_given_fitted_update'),
 ('paid_new_coherent','paid_old_coherent','ranking_given_coherent_update'),
 ('paid_new_coherent_fast','paid_new_coherent','fast_only_effect'),
 ('paid_new_coherent','sensitivity_optional','coherent_vs_strong'),
 ('paid_new_coherent_fast','sensitivity_optional','fast_coherent_vs_strong'),
 ('paid_new_coherent_fast','none','fast_coherent_vs_free'),
 ('paid_old_fitted','sensitivity_optional','pilot_cost_and_opportunity'),
]


def summarize(out,c):
    frame=pd.read_csv(out/'per_seed.csv',keep_default_na=False)
    keys=['condition','response_type','budget_per_case','price']
    metrics=['mse_mean','total_objective_mse_plus_price','price_component','total_actual_cost','actual_deployment_cost','upfront_total_cost','purchases','fast_purchases','slow_purchases']
    frame.groupby(keys+['policy'])[metrics].agg(['mean','std']).to_csv(out/'aggregate.csv',float_format='%.17g')
    pairs=[]
    for vals,part in frame.groupby(keys,sort=True):
        label=dict(zip(keys,vals))
        for candidate,reference,contrast in CONTRASTS:
            a=part[part.policy==candidate].sort_values('seed');b=part[part.policy==reference].sort_values('seed')
            assert a.seed.tolist()==b.seed.tolist()
            for metric in ['mse_mean','total_objective_mse_plus_price','total_actual_cost','price_component']:
                family=''
                if label['response_type']=='heterogeneous' and label['budget_per_case']==.5 and label['price']==.02 and metric=='total_objective_mse_plus_price':
                    if contrast in ('ranking_given_coherent_update','fast_only_effect'):family='device_identification_8'
                    if contrast=='fast_coherent_vs_strong':family='device_deployment_4'
                pairs.append(paired(a[metric],b[metric],**label,candidate=candidate,reference=reference,contrast=contrast,metric=metric,family=family))
    holm(pairs)
    pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False,float_format='%.17g')
    pd.DataFrame([r for r in pairs if r['family']]).to_csv(out/'primary_comparisons.csv',index=False,float_format='%.17g')
    factors=[]
    for vals,part in frame.groupby(keys+['seed'],sort=True):
        p=part.set_index('policy')
        for metric in ['mse_mean','price_component','total_objective_mse_plus_price']:
            a,b,c0,d=[float(p.loc[name,metric]) for name in ['paid_old_fitted','paid_old_coherent','paid_new_fitted','paid_new_coherent']]
            factors.append(dict(zip(keys+['seed'],vals))|dict(metric=metric,
                updater_old_rank=b-a,updater_new_rank=d-c0,rank_fitted=c0-a,rank_coherent=d-b,
                interaction=d-c0-b+a,fast_only=float(p.loc['paid_new_coherent_fast',metric])-d))
    pd.DataFrame(factors).to_csv(out/'factorial_per_seed.csv',index=False,float_format='%.17g')
    assert sum(r['family']=='device_identification_8' for r in pairs)==8
    assert sum(r['family']=='device_deployment_4' for r in pairs)==4
    return frame,pairs
