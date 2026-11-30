"""Pre-specified paired seed contrasts and Holm family adjustments."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t as student_t,binomtest


def holm(pvalues):
    p=np.asarray(pvalues,float);order=np.argsort(p,kind='stable');out=np.zeros(len(p));running=0.
    for i,j in enumerate(order):running=max(running,min(1.,(len(p)-i)*p[j]));out[j]=running
    return out


def comparison(frame,filters,method,reference,metric,family,extra_reference=None):
    left=frame
    for key,value in filters.items():left=left[left[key]==value]
    right=left if extra_reference is None else frame
    if extra_reference is not None:
        for key,value in extra_reference.items():right=right[right[key]==value]
    a=left[left.method==method].set_index('seed')[metric];b=right[right.method==reference].set_index('seed')[metric]
    ids=a.index.intersection(b.index)
    if not len(ids):return None
    x=(a.loc[ids]-b.loc[ids]).to_numpy(float);n=len(x);mean=float(x.mean());sd=float(x.std(ddof=1)) if n>1 else 0.
    if n<2:p=1.;half=0.
    elif sd==0:p=1. if abs(mean)<1e-14 else 0.;half=0.
    else:
        se=sd/np.sqrt(n);p=float(2*student_t.sf(abs(mean/se),n-1));half=float(student_t.ppf(.975,n-1)*se)
    wins=int((x< -1e-12).sum());ties=int((abs(x)<=1e-12).sum());non_ties=n-ties
    sign_p=float(binomtest(wins,non_ties,.5).pvalue) if non_ties else 1.
    amean=float(a.loc[ids].mean());bmean=float(b.loc[ids].mean())
    practical=.005*bmean if family=='market_gamma' else .01
    return dict(family=family,condition=json.dumps(filters,sort_keys=True,separators=(',',':')),method=method,reference=reference,
        reference_condition=json.dumps(extra_reference or filters,sort_keys=True,separators=(',',':')),metric=metric,n_pairs=n,
        candidate_mean=amean,reference_mean=bmean,relative_change_percent=100*mean/bmean if bmean else None,
        difference=mean,descriptive_low=mean-half,descriptive_high=mean+half,p_unadjusted=p,
        exact_sign_p=sign_p,sign_non_ties=non_ties,wins=wins,ties=ties,
        practical_improvement_threshold=practical,practical_mean_improvement=bool(mean < -practical))


def analyze(directory):
    root=Path(directory);rows=[]
    if (root/'market_rows.csv').exists():
        frame=pd.read_csv(root/'market_rows.csv',keep_default_na=False)
        for ds,obj in [('synthetic','mse'),('uci_appliances','mse'),('uci_appliances','Wh_mae')]:
            f=dict(dataset=ds,objective=obj)
            for ref in ('ridge_base_pool','ridge'):
                rows.append(comparison(frame,f,'ridge_base_temporal_shrink',ref,'primary_loss','market_gamma'))
    if (root/'sentinel_rows.csv').exists():
        frame=pd.read_csv(root/'sentinel_rows.csv',keep_default_na=False)
        for n in (512,2048):
            for scenario in ('stable','prior_shift','same_events_law_shift','partial_law_shift','combined_prior_law_shift'):
                f=dict(operator='strong_control',law_samples_per_class=2048,event_observations=2048,current_label_budget=n,scenario=scenario)
                rows.append(comparison(frame,f,'sentinel_certified_erm8','sentinel_eb8','expected_log_loss','sentinel_selection'))
    if (root/'acquisition_rows.csv').exists():
        frame=pd.read_csv(root/'acquisition_rows.csv',keep_default_na=False)
        for scenario in ('stable','prior_shift','same_events_law_shift','partial_law_shift','combined_prior_law_shift'):
            f=dict(operator='strong_control',scenario=scenario)
            rows.append(comparison(frame,f,'stop_certified_erm8_cap512','no_query','objective_label_price_0_1','acquisition_cost'))
    rows=[r for r in rows if r is not None];df=pd.DataFrame(rows)
    if len(df):
        df['p_holm']=np.nan;df['exact_sign_p_holm']=np.nan
        for family,part in df.groupby('family'):
            df.loc[part.index,'p_holm']=holm(part.p_unadjusted)
            df.loc[part.index,'exact_sign_p_holm']=holm(part.exact_sign_p)
        df['adjusted_conclusion']=np.where(df.p_holm>=.05,'unresolved',np.where(df.difference<0,'improved','worsened'))
        df['sign_sensitivity_conclusion']=np.where(df.exact_sign_p_holm>=.05,'unresolved',np.where(df.wins>df.sign_non_ties/2,'improved','worsened'))
    df.to_csv(root/'primary_comparisons.csv',index=False,float_format='%.17g')
    return len(df)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--results',required=True);args=parser.parse_args();print(analyze(args.results))
