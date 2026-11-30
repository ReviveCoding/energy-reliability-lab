"""Independent integration-level statistics and cost identities for delegated projects."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t,ttest_1samp,binomtest
ROOT=Path(__file__).resolve().parents[2]
def close(a,b):np.testing.assert_allclose(a,b,rtol=2e-9,atol=3e-12,equal_nan=True)
def stats(a,b):
    a,b=a.sort_index(),b.sort_index();assert a.index.equals(b.index);x,y=a.to_numpy(),b.to_numpy();d=x-y;n=len(d)
    se=d.std(ddof=1)/np.sqrt(n);w=t.ppf(.975,n-1)*se;win=int((d<-1e-12).sum());loss=int((d>1e-12).sum())
    p=ttest_1samp(d,0).pvalue if se>1e-15 else (1. if np.max(abs(d))<1e-12 else 0.)
    return dict(candidate_mean=x.mean(),reference_mean=y.mean(),difference=d.mean(),relative=100*d.mean()/y.mean(),low=d.mean()-w,high=d.mean()+w,
      p=p,sign=binomtest(win,win+loss).pvalue if win+loss else 1.,wins=win,losses=loss,ties=n-win-loss),x,y
def check_row(row,actual,mapping):
    for raw,key in mapping.items():close(row[raw],actual[key])
    return len(mapping)
def adjusted(rows,pcol,acol):
    count=0
    for _,g in rows.groupby('family'):
        order=np.argsort(g[pcol].to_numpy(),kind='stable');p=g[pcol].to_numpy()[order]
        q=np.minimum(1,np.maximum.accumulate(p*(len(g)-np.arange(len(g)))))
        close(g[acol].to_numpy()[order],q);count+=len(g)
    return count
def physical():
    h=ROOT/'v11/physical';c=json.loads((h/'protocol.json').read_text());d=pd.read_csv(h/'results/per_seed.csv');p=pd.read_csv(h/'results/primary_comparisons.csv');count=0
    specs={s['id']:s for s in c['primary_comparisons']}
    mapping={'candidate_mean':'candidate_mean','reference_mean':'reference_mean','difference':'difference','relative_change_percent':'relative','ci95_low':'low','ci95_high':'high','p_t':'p','p_sign':'sign','wins':'wins','losses':'losses','ties':'ties'}
    for _,r in p.iterrows():
        sub=d[d.noise_mode.isin(specs[r.id]['noise_modes'])]
        a=sub[sub.method==r.candidate].groupby('seed').response_mae_kwh.mean();b=sub[sub.method==r.reference].groupby('seed').response_mae_kwh.mean()
        actual,x,y=stats(a,b);count+=check_row(r,actual,mapping);m=x-.99*y;nf=len(p[p.family==r.family]);hi=m.mean()+t.ppf(1-.05/nf,len(m)-1)*m.std(ddof=1)/np.sqrt(len(m))
        close(r.practical_simultaneous95_high,hi);assert r.practical_confirmed==bool(hi<0 and r.p_t_holm<.05);count+=2
    count+=adjusted(p,'p_t','p_t_holm')+adjusted(p,'p_sign','p_sign_holm')
    close(d.n_observed_pairs,d.n_source_fit_pairs+d.n_target_fit_pairs+d.n_target_audit_pairs)
    close(d.n_physical_rollouts,2*d.n_observed_pairs)
    return dict(passed=True,raw_rows=len(d),primary_comparisons=len(p),independent_statistic_checks=count,all_fit_audit_pairs_charged=True,comparison_scope='prespecified iid two-noise or correlated one-noise macros within seed')
def signal():
    h=ROOT/'v11/signal';c=json.loads((h/'protocol.json').read_text());d=pd.read_csv(h/'results/policy_rows.csv');p=pd.read_csv(h/'results/primary_comparisons.csv');count=0
    close(d.objective,d.episode_average_log_loss+c['price']*d.current_label_requests/c['horizon'])
    mapping={'candidate_mean':'candidate_mean','reference_mean':'reference_mean','difference':'difference','relative_percent':'relative','ci95_pointwise_low':'low','ci95_pointwise_high':'high','p_unadjusted':'p','sign_p':'sign','wins':'wins','losses':'losses','ties':'ties'}
    for _,r in p.iterrows():
        sub=d[(d.cap==r.cap)&(d.label_delay==r.delay)]
        a=sub[sub.method==r.candidate].groupby('seed')[r.metric].mean();b=sub[sub.method==r.reference].groupby('seed')[r.metric].mean()
        actual,x,y=stats(a,b);count+=check_row(r,actual,mapping);assert r.practical_mean_improvement==bool((x-y).mean()<=-r.practical_margin);count+=1
    count+=adjusted(p,'p_unadjusted','p_holm')+adjusted(p,'sign_p','sign_p_holm')
    assert not d.true_risk_live_input.any() and not d.future_labels_for_decision.any()
    return dict(passed=True,raw_policy_rows=len(d),primary_comparisons=len(p),independent_statistic_checks=count,all_current_labels_charged=True,historical_cost_not_erased=True,no_live_truth_or_future_labels=True)
def device():
    h=ROOT/'v11/deviceguard';c=json.loads((h/'protocol.json').read_text())['v11'];d=pd.read_csv(h/'results/per_seed.csv');p=pd.read_csv(h/'results/primary_comparisons.csv');count=0
    close(d.total_actual_cost,d.upfront_total_cost+d.actual_deployment_cost+d.monitor_extra_query_cost+d.monitor_label_cost)
    close(d.price_component,d.price*d.total_actual_cost/d.decision_cases)
    close(d.total_objective_mse_plus_price,d.mse_mean+d.price_component)
    sub=d[(d.response_type==c['primary_response'])&(d.budget_per_case==c['primary_budget'])&(d.price==c['primary_price'])]
    mapping={'candidate_mean':'candidate_mean','reference_mean':'reference_mean','delta_mean':'difference','relative_percent':'relative','ci_low':'low','ci_high':'high','p_t':'p','p_sign':'sign','wins':'wins','losses':'losses','ties':'ties'}
    candidate=c['selected_candidate']
    mechanisms=[('conditional_fixed','paired_state_fixed'),('conditional_adaptive','conditional_fixed'),('conditional_adaptive_monitor','conditional_adaptive'),('conditional_adaptive_monitor_trigger','conditional_adaptive_monitor')]
    pairmap={a+'_vs_'+b:(a,b) for a,b in mechanisms}
    pairmap.update({candidate+'_vs_'+b:(candidate,b) for b in ['sensitivity_optional','audit_gate_mean']})
    for _,r in p.iterrows():
        g=sub if r.scope=='5conditions' else sub[sub.condition==r.scope]
        left,right=pairmap[r.comparison] if r.family!='noquery_control' else (candidate,'none')
        a=g[g.policy==left].groupby('seed').total_objective_mse_plus_price.mean();b=g[g.policy==right].groupby('seed').total_objective_mse_plus_price.mean()
        actual,x,y=stats(a,b);count+=check_row(r,actual,mapping)
    count+=adjusted(p,'p_t','p_holm')+adjusted(p,'p_sign','p_sign_holm')
    return dict(passed=True,raw_rows=len(d),primary_comparisons=len(p),independent_statistic_checks=count,all_audit_monitor_deployment_costs_reconcile=True,
       scope='all batch metadata predeclared known; new readings and labels still delayed; not strict chronological meter forecasting')
if __name__=='__main__':
    result={'physical':physical(),'signal':signal(),'deviceguard':device()}
    (ROOT/'v11/integration/other_projects_verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
