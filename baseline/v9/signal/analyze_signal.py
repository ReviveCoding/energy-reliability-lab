from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import numpy as np,pandas as pd
from scipy.stats import t as student_t,ttest_1samp,binomtest

def comparison(a,b,**meta):
    ids=a.index.intersection(b.index);x=a.loc[ids].to_numpy(float);y=b.loc[ids].to_numpy(float);d=x-y;n=len(d)
    sd=d.std(ddof=1) if n>1 else 0.;se=sd/np.sqrt(n);half=student_t.ppf(.975,n-1)*se if n>1 else 0.
    p=1. if n<2 else float(ttest_1samp(d,0).pvalue) if sd>1e-15 else 1. if abs(d.mean())<=1e-15 else 0.
    wins=int((d < -1e-12).sum());losses=int((d>1e-12).sum());ties=n-wins-losses
    sign=binomtest(wins,wins+losses,.5).pvalue if wins+losses else 1.
    return dict(**meta,n_pairs=n,inference_valid=n>1,candidate_mean=float(x.mean()),reference_mean=float(y.mean()),
        difference=float(d.mean()),relative_percent=float(100*d.mean()/y.mean()) if y.mean() else None,
        ci95_pointwise_low=float(d.mean()-half),ci95_pointwise_high=float(d.mean()+half),
        p_unadjusted=p,sign_p=float(sign),wins=wins,ties=ties,losses=losses)

def holm(p):
    p=np.asarray(p,float);order=np.argsort(p);out=np.empty(len(p));running=0.
    for j,k in enumerate(order):running=max(running,(len(p)-j)*p[k]);out[k]=min(1.,running)
    return out

def analyze(out):
    static=pd.read_csv(out/'static_rows.csv',keep_default_na=False)
    policy=pd.read_csv(out/'acquisition_rows.csv',keep_default_na=False)
    primary=[]
    z=static[(static.p0_mode=='known')&(static.operator=='strong_control')&(static.current_label_budget==512)&
        static.scenario.isin(['same_events_law_shift','partial_law_shift','combined_prior_law_shift'])]
    z=z.groupby(['seed','method']).expected_log_loss.mean().unstack()
    primary.append(comparison(z.independent_betting,z.split_eb,family='signal_primary_2',
        contrast='fixed512_strong_three_shift_macro',candidate='independent_betting',reference='split_eb',
        metric='expected_log_loss',unit='nats',practical_margin=.01))
    z=policy[(policy.p0_mode=='known')&(policy.operator=='strong_control')&(policy.cap==512)&(policy.label_delay==0)]
    z=z.groupby(['seed','method']).objective_label_price_0_1.mean().unstack()
    primary.append(comparison(z.stop_independent_betting,z.stop_split_eb,family='signal_primary_2',
        contrast='cap512_strong_all_five_macro',candidate='stop_independent_betting',reference='stop_split_eb',
        metric='objective_label_price_0_1',unit='nats_plus_normalized_label_cost',practical_margin=.01))
    p=pd.DataFrame(primary);p['p_holm']=holm(p.p_unadjusted);p['sign_p_holm']=holm(p.sign_p)
    p['practical_mean_improvement']=p.difference<=-p.practical_margin
    p.to_csv(out/'primary_comparisons.csv',index=False,float_format='%.17g')
    cell=[]
    for keys,g in static.groupby(['p0_mode','operator','scenario','current_label_budget']):
        wide=g.pivot(index='seed',columns='method',values='expected_log_loss')
        for a,b in [('independent_eb','split_eb'),('split_betting','split_eb'),('independent_betting','split_eb'),('independent_betting','independent_eb'),('independent_betting','split_betting')]:
            cell.append(comparison(wide[a],wide[b],**dict(zip(['p0_mode','operator','scenario','current_label_budget'],keys)),candidate=a,reference=b,exploratory=True))
    pd.DataFrame(cell).to_csv(out/'exploratory_static_comparisons.csv',index=False,float_format='%.17g')
    groups=['p0_mode','operator','scenario','current_label_budget','method']
    static.groupby(groups,dropna=False)[['expected_log_loss','current_label_requests','adopted','pool_best_risk','certified_best_risk','certificate_exclusion_gap','selection_gap','all_bounds_cover_truth']].mean().reset_index().to_csv(out/'static_summary.csv',index=False,float_format='%.17g')
    policy.groupby(['p0_mode','operator','scenario','cap','label_delay','method'],dropna=False)[['expected_log_loss','episode_average_log_loss','current_label_requests','paid_but_abstained_labels','adopted','deployment_time','objective_label_price_0_1']].mean().reset_index().to_csv(out/'acquisition_summary.csv',index=False,float_format='%.17g')
    return p.to_dict('records')
