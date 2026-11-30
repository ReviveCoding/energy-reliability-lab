import numpy as np,pandas as pd
from scipy.stats import t,binomtest
def paired(a,b,**labels):
    a=np.asarray(a,float);b=np.asarray(b,float);d=a-b;n=len(d);se=float(d.std(ddof=1)/np.sqrt(n)) if n>1 else 0.
    half=float(t.ppf(.975,n-1)*se) if n>1 else 0.;p=float(2*t.sf(abs(d.mean())/se,n-1)) if se>0 else (1. if abs(d.mean())<1e-15 else 0.)
    wins=int((d<-1e-12).sum());losses=int((d>1e-12).sum());sign=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.
    return dict(**labels,n_pairs=n,candidate_mean=float(a.mean()),reference_mean=float(b.mean()),difference=float(d.mean()),relative_percent=float(100*d.mean()/b.mean()) if b.mean() else 0.,
        ci95_pointwise_low=float(d.mean()-half),ci95_pointwise_high=float(d.mean()+half),p_unadjusted=p,sign_p=sign,wins=wins,ties=n-wins-losses,losses=losses)
def holm(rows):
    for family in {r['family'] for r in rows if r['family']}:
        rr=[r for r in rows if r['family']==family]
        for src,dest in [('p_unadjusted','p_holm'),('sign_p','sign_p_holm')]:
            acc=0.
            for i,r in enumerate(sorted(rr,key=lambda x:x[src])):
                acc=max(acc,min(1.,(len(rr)-i)*r[src]));r[dest]=acc
CONTRASTS=[('gate_e1_mass','gate_e0_mass','eligibility_mass','market_factorial_4'),
 ('gate_e1_information','gate_e0_information','eligibility_information','market_factorial_4'),
 ('gate_e0_information','gate_e0_mass','normalization_e0','market_factorial_4'),
 ('gate_e1_information','gate_e1_mass','normalization_e1','market_factorial_4'),
 ('gate_e1_information','legacy_gate','candidate_vs_legacy','market_deployment_2'),
 ('gate_e1_information','gate_e0_mass','candidate_vs_old_prior','market_deployment_2'),
 ('gate_e1_information','ridge','candidate_vs_ridge','')]
def summarize(out):
    f=pd.read_csv(out/'rows.csv',keep_default_na=False)
    macro=f.groupby(['dataset','seed','method']).primary_loss.mean().reset_index()
    macro.to_csv(out/'macro_per_seed.csv',index=False,float_format='%.17g')
    macro.groupby(['dataset','method']).primary_loss.agg(['mean','std']).to_csv(out/'aggregate.csv',float_format='%.17g')
    f.groupby(['dataset','fold','zone','method']).primary_loss.agg(['mean','std']).to_csv(out/'slice_aggregate.csv',float_format='%.17g')
    s=pd.read_csv(out/'state_rows.csv');s.groupby(['dataset','fold','zone','method','state_name'])[['conditional_loss','state_probability','total_loss_contribution','gamma']].mean().to_csv(out/'state_aggregate.csv',float_format='%.17g')
    rows=[]
    for dataset,g in macro.groupby('dataset'):
        for ca,re,contrast,family in CONTRASTS:
            a=g[g.method.eq(ca)].sort_values('seed');b=g[g.method.eq(re)].sort_values('seed');assert a.seed.tolist()==b.seed.tolist()
            rows.append(paired(a.primary_loss,b.primary_loss,dataset=dataset,candidate=ca,reference=re,contrast=contrast,
                family=family if dataset=='household_external' else '',unit='kW' if dataset=='household_external' else 'source_power_units_unspecified'))
    holm(rows);pd.DataFrame(rows).to_csv(out/'paired.csv',index=False,float_format='%.17g')
    pd.DataFrame([r for r in rows if r['family']]).to_csv(out/'primary_comparisons.csv',index=False,float_format='%.17g')
    facts=[]
    for labels,g in macro.groupby(['dataset','seed']):
        v=g.set_index('method').primary_loss
        a,b,c,d=[v[n] for n in ['gate_e0_mass','gate_e0_information','gate_e1_mass','gate_e1_information']]
        facts.append(dict(dataset=labels[0],seed=labels[1],eligibility_mass=c-a,eligibility_information=d-b,normalization_e0=b-a,normalization_e1=d-c,interaction=d-c-b+a))
    pd.DataFrame(facts).to_csv(out/'factorial_per_seed.csv',index=False,float_format='%.17g')
    return rows
