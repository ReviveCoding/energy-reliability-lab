from __future__ import annotations
import numpy as np,pandas as pd
from scipy.stats import t,binomtest


def paired(a,b,**labels):
    a=np.asarray(a,float);b=np.asarray(b,float);d=a-b;n=len(d)
    se=float(d.std(ddof=1)/np.sqrt(n)) if n>1 else np.nan
    half=float(t.ppf(.975,n-1)*se) if n>1 else np.nan
    p=float(2*t.sf(abs(d.mean())/se,n-1)) if se>0 else 1. if d.mean()==0 else 0.
    wins=int((d<-1e-12).sum());losses=int((d>1e-12).sum());ties=n-wins-losses
    sign=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.
    return dict(**labels,n_pairs=n,candidate_mean=float(a.mean()),reference_mean=float(b.mean()),difference=float(d.mean()),
        relative_percent=float(100*d.mean()/b.mean()) if b.mean() else np.nan,
        ci95_pointwise_low=float(d.mean()-half),ci95_pointwise_high=float(d.mean()+half),p_unadjusted=p,sign_p=sign,wins=wins,ties=ties,losses=losses)


CONTRASTS=[
 ('grid_se0_prior0','grid_se1_prior0','remove_se_no_prior'),
 ('grid_se0_prior1','grid_se1_prior1','remove_se_with_prior'),
 ('grid_se0_prior1','grid_se0_prior0','add_prior_no_se'),
 ('grid_se1_prior1','grid_se1_prior0','add_prior_with_se'),
 ('continuous_prior0','grid_se0_prior0','continuous_no_prior'),
 ('continuous_prior1','grid_se0_prior1','continuous_with_prior'),
 ('grid_se1_prior1','legacy_gate','candidate_vs_legacy'),
 ('grid_se1_prior1','ridge','candidate_vs_ridge'),
 ('continuous_prior1','legacy_gate','v8_temporal_vs_legacy'),
]


def summarize(out):
    frame=pd.read_csv(out/'rows.csv',keep_default_na=False)
    # The three city zones share weather and chronology. They are averaged
    # within each RNG seed rather than treated as three independent samples.
    macro=frame.groupby(['dataset','objective','seed','method'],sort=True).agg(
        primary_loss=('primary_loss','mean'),n_zones=('zone','nunique')).reset_index()
    macro.to_csv(out/'macro_per_seed.csv',index=False,float_format='%.17g')
    macro.groupby(['dataset','objective','method']).primary_loss.agg(['mean','std']).to_csv(out/'aggregate.csv',float_format='%.17g')
    frame.groupby(['dataset','zone','objective','method']).primary_loss.agg(['mean','std']).to_csv(out/'zone_aggregate.csv',float_format='%.17g')
    states=pd.read_csv(out/'state_rows.csv',keep_default_na=False)
    states.groupby(['dataset','zone','objective','method','state_name'])[['conditional_loss','total_loss_contribution','gamma','state_probability']].mean().to_csv(out/'state_aggregate.csv',float_format='%.17g')
    rows=[]
    for (dataset,objective),part in macro.groupby(['dataset','objective'],sort=True):
        for candidate,reference,contrast in CONTRASTS:
            a=part[part.method==candidate].sort_values('seed');b=part[part.method==reference].sort_values('seed')
            assert a.seed.tolist()==b.seed.tolist()
            family=''
            if objective=='native_mae' and dataset in ['uci_appliances','tetouan']:
                if contrast in [x[2] for x in CONTRASTS[:4]]:family='market_grid_factorial_8'
                if contrast in ['continuous_no_prior','continuous_with_prior']:family='market_continuous_4'
            rows.append(paired(a.primary_loss,b.primary_loss,dataset=dataset,objective=objective,metric='primary_loss',
                candidate=candidate,reference=reference,contrast=contrast,family=family,
                unit='Wh' if dataset=='uci_appliances' and objective=='native_mae' else 'source_power_units_unspecified' if objective=='native_mae' else 'standardized_squared'))
    for family in sorted({r['family'] for r in rows if r['family']}):
        group=[r for r in rows if r['family']==family]
        for source,dest in [('p_unadjusted','p_holm'),('sign_p','sign_p_holm')]:
            acc=0.
            for i,row in enumerate(sorted(group,key=lambda x:x[source])):
                acc=max(acc,min(1.,(len(group)-i)*row[source]));row[dest]=acc
    pd.DataFrame(rows).to_csv(out/'paired.csv',index=False,float_format='%.17g')
    pd.DataFrame([r for r in rows if r['family']]).to_csv(out/'primary_comparisons.csv',index=False,float_format='%.17g')
    factors=[]
    for vals,part in macro.groupby(['dataset','objective','seed'],sort=True):
        p=part.set_index('method').primary_loss
        a,b,c,d=[p[n] for n in ['grid_se0_prior0','grid_se1_prior0','grid_se0_prior1','grid_se1_prior1']]
        factors.append(dict(zip(['dataset','objective','seed'],vals))|dict(se_effect_without_prior=b-a,se_effect_with_prior=d-c,
            prior_effect_without_se=c-a,prior_effect_with_se=d-b,interaction=d-c-b+a))
    pd.DataFrame(factors).to_csv(out/'factorial_per_seed.csv',index=False,float_format='%.17g')
    assert sum(r['family']=='market_grid_factorial_8' for r in rows)==8
    assert sum(r['family']=='market_continuous_4' for r in rows)==4
    return macro,rows
