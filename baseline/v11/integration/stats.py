"""Seed-paired inference; repeated conditions are averaged before this module."""
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp, binomtest

def contrast(a, b, candidate, reference, scope, family, family_size, fraction=.005):
    a,b=a.sort_index(),b.sort_index()
    if not a.index.equals(b.index): raise ValueError('unpaired seeds')
    x,y=a.to_numpy(float),b.to_numpy(float);d=x-y;n=len(d)
    sd=d.std(ddof=1);half=t.ppf(.975,n-1)*sd/np.sqrt(n)
    wins=int((d < -1e-12).sum());losses=int((d > 1e-12).sum())
    p=float(ttest_1samp(d,0).pvalue) if sd>1e-14 else (1. if abs(d.mean())<1e-12 else 0.)
    m=x-(1-fraction)*y
    mh=t.ppf(1-.05/(2*family_size),n-1)*m.std(ddof=1)/np.sqrt(n)
    return dict(scope=scope,family=family,candidate=candidate,reference=reference,n_pairs=n,
      candidate_mean=float(x.mean()),reference_mean=float(y.mean()),difference=float(d.mean()),
      relative_change_percent=float(100*d.mean()/y.mean()),ci95_low=float(d.mean()-half),ci95_high=float(d.mean()+half),
      p_t=p,p_sign=float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.,wins=wins,losses=losses,ties=n-wins-losses,
      practical_fraction=fraction,practical_contrast_mean=float(m.mean()),practical_simultaneous95_low=float(m.mean()-mh),
      practical_simultaneous95_high=float(m.mean()+mh),practical_confirmed=bool(m.mean()+mh<0))

def holm(rows):
    df=pd.DataFrame(rows)
    for col in ['p_t','p_sign']:
        df[col+'_holm']=np.nan
        for _,group in df.groupby('family'):
            ids=group.sort_values(col,kind='stable').index
            df.loc[ids,col+'_holm']=np.minimum(1,np.maximum.accumulate(df.loc[ids,col].to_numpy()*(len(ids)-np.arange(len(ids)))))
    return df
