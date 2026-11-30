from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

def holm(values):
    p=np.asarray(values,float);order=np.argsort(p);out=np.empty(len(p));last=0.
    for rank,i in enumerate(order):last=max(last,(len(p)-rank)*p[i]);out[i]=min(1.,last)
    return out

def paired(a,b,name,family,scope):
    a=np.asarray(a,float);b=np.asarray(b,float);d=a-b;n=len(d);se=d.std(ddof=1)/np.sqrt(n) if n>1 else float('nan')
    p=(float(stats.ttest_1samp(d,0).pvalue) if se>1e-15 else (1. if np.max(np.abs(d))<1e-12 else 0.)) if n>1 else 1.
    width=float(stats.t.ppf(.975,n-1)*se) if n>1 else float('nan')
    wins=int(np.sum(d<-1e-12));losses=int(np.sum(d>1e-12));ties=n-wins-losses
    sp=float(stats.binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.
    return dict(project='DeviceGuard',comparison=name,family=family,scope=scope,n_units=n,
        candidate_mean=float(a.mean()),reference_mean=float(b.mean()),delta_mean=float(d.mean()),
        relative_percent=float(100*d.mean()/b.mean()),ci_low=float(d.mean()-width),ci_high=float(d.mean()+width),
        p_t=p,p_sign=sp,wins=wins,ties=ties,losses=losses)

def summarize(out,c):
    out=Path(out);df=pd.read_csv(out/'per_seed.csv');a=c['v11'];metric='total_objective_mse_plus_price'
    primary=df[(df.response_type==a['primary_response'])&(df.budget_per_case==a['primary_budget'])&(df.price==a['primary_price'])]
    candidate=a.get('selected_candidate') or 'conditional_adaptive_monitor'
    macro=primary.groupby(['seed','policy'],as_index=False)[metric].mean();macro.to_csv(out/'macro_per_seed.csv',index=False,float_format='%.17g')
    piv=macro.pivot(index='seed',columns='policy',values=metric);comparisons=[]
    for ref in ['sensitivity_optional','audit_gate_mean']:
        comparisons.append(paired(piv[candidate],piv[ref],candidate+'_vs_'+ref,'deployment_macro','5conditions'))
    for condition,g in primary.groupby('condition'):
        p=g.pivot(index='seed',columns='policy',values=metric)
        comparisons.append(paired(p[candidate],p['none'],candidate+'_vs_none_'+condition,'noquery_control',condition))
    for left,right in [('conditional_fixed','paired_state_fixed'),('conditional_adaptive','conditional_fixed'),('conditional_adaptive_monitor','conditional_adaptive'),('conditional_adaptive_monitor_trigger','conditional_adaptive_monitor')]:
        comparisons.append(paired(piv[left],piv[right],left+'_vs_'+right,'mechanism_macro','5conditions'))
    result=pd.DataFrame(comparisons)
    for family,idx in result.groupby('family').groups.items():
        result.loc[idx,'p_holm']=holm(result.loc[idx,'p_t']);result.loc[idx,'p_sign_holm']=holm(result.loc[idx,'p_sign'])
    result.to_csv(out/'primary_comparisons.csv',index=False,float_format='%.17g')
    aggregate=df.groupby(['condition','response_type','budget_per_case','price','policy'],as_index=False).agg(
        J=(metric,'mean'),mse=('mse_mean','mean'),cost=('total_actual_cost','mean'),audit_cost=('upfront_total_cost','mean'),
        monitoring_query_cost=('monitor_extra_query_cost','mean'),monitoring_label_cost=('monitor_label_cost','mean'),
        deployment_cost=('actual_deployment_cost','mean'),purchases=('purchases','mean'),monitor_rows_used=('monitor_rows_used','mean'),launch=('deployment_launch_clock','mean'))
    aggregate.to_csv(out/'aggregate.csv',index=False,float_format='%.17g')
    sp=primary.groupby(['condition','policy'])[metric].mean().unstack()
    harms={s:float(100*(sp.loc[s,candidate]/sp.loc[s,'sensitivity_optional']-1)) for s in ['ar1','seasonal']}
    noquery={s:float(100*(sp.loc[s,candidate]/sp.loc[s,'none']-1)) for s in ['post_sentinel_shift','after_current_audit_shift']}
    main=result[result.comparison==candidate+'_vs_sensitivity_optional'].iloc[0]
    promotion=bool(main.relative_percent<=-.5 and main.p_holm<.05 and max(harms.values())<=1. and max(noquery.values())<=.5)
    summary=dict(candidate=candidate,raw_rows=len(df),seed_count=int(df.seed.nunique()),primary_comparisons=len(result),promotion_pass=promotion,
        stable_percent_vs_sensitivity=harms,current_and_after_audit_percent_vs_none=noquery,
        selected_macro_J=float(piv[candidate].mean()),sensitivity_macro_J=float(piv.sensitivity_optional.mean()),v10_macro_J=float(piv.audit_gate_mean.mean()),
        final_tuning=False,independent_unit='RNG seed; 5 conditions averaged within seed',risk_certificate=False)
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary
