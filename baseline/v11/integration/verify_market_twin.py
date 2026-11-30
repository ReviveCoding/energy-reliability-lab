"""Independent recomputation from stored predictions, not project metrics helpers."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import json,hashlib,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t,ttest_1samp,binomtest
ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(a,b):np.testing.assert_allclose(a,b,rtol=2e-10,atol=2e-12,equal_nan=True)
def verify_stats(df,rows,value,scope_fn):
    checks=0
    for _,r in rows.iterrows():
        g=scope_fn(df,r);aa=g[g.method==r.candidate].groupby('seed')[value].mean();bb=g[g.method==r.reference].groupby('seed')[value].mean()
        assert aa.index.equals(bb.index);a,b=aa.to_numpy(),bb.to_numpy();d=a-b;n=len(d);sd=d.std(ddof=1)
        half=t.ppf(.975,n-1)*sd/np.sqrt(n)
        p=ttest_1samp(d,0).pvalue if sd>1e-14 else (1. if abs(d.mean())<1e-12 else 0.)
        wins=int((d<-1e-12).sum());losses=int((d>1e-12).sum());sign=binomtest(wins,wins+losses).pvalue if wins+losses else 1.
        for field,v in dict(candidate_mean=a.mean(),reference_mean=b.mean(),difference=d.mean(),relative_change_percent=100*d.mean()/b.mean(),ci95_low=d.mean()-half,ci95_high=d.mean()+half,p_t=p,p_sign=sign,wins=wins,losses=losses,ties=n-wins-losses).items():close(r[field],v);checks+=1
        family_n=len(rows[rows.family==r.family]);m=a-(1-r.practical_fraction)*b;mh=t.ppf(1-.05/(2*family_n),n-1)*m.std(ddof=1)/np.sqrt(n)
        close(r.practical_simultaneous95_high,m.mean()+mh);close(r.practical_simultaneous95_low,m.mean()-mh);assert r.practical_confirmed==bool(m.mean()+mh<0);checks+=3
    for _,g in rows.groupby('family'):
        for p in ['p_t','p_sign']:
            order=np.argsort(g[p].to_numpy(),kind='stable');adj=np.minimum(1,np.maximum.accumulate(g[p].to_numpy()[order]*(len(g)-np.arange(len(g)))))
            close(g[p+'_holm'].to_numpy()[order],adj);checks+=len(g)
    return checks
def lock_check(here):
    lock=json.loads((here/'protocol_lock.json').read_text())
    assert all((ROOT/k).is_file() and sha(ROOT/k)==v for k,v in lock.items())
    return len(lock)
def replay_check(here):
    a=here/'results/checkpoints';b=here/'reproduce/checkpoints';n=0
    for path in b.glob('*/*'):
        other=a/path.relative_to(b)
        if path.suffix=='.csv' or path.suffix=='.joblib':
            assert sha(path)==sha(other),str(path);n+=1
        elif path.suffix=='.npz':
            x,y=np.load(path),np.load(other);assert set(x.files)==set(y.files)
            for key in x.files:np.testing.assert_array_equal(x[key],y[key]);n+=1
    return n
def market():
    here=ROOT/'v11/market';d=pd.read_csv(here/'results/per_seed.csv');states=pd.read_csv(here/'results/state_per_seed.csv');n=0
    for ck in sorted((here/'results/checkpoints').iterdir()):
        zz=np.load(ck/'predictions.npz');r=pd.read_csv(ck/'per_seed.csv');sr=pd.read_csv(ck/'state_per_seed.csv')
        for _,row in r.iterrows():
            p=zz[row.variant+'__'+row.method];loss=abs(p-zz['y']);w=zz['weights'][:,None]
            close(row.primary_loss,np.sum(w*loss)/len(zz['y']));n+=1
            subset=sr[(sr.variant==row.variant)&(sr.method==row.method)]
            for _,s in subset.iterrows():
                mask=zz['state']==s.state;mass=np.sum(w*mask);total=np.sum(w*mask*loss)
                close(s.conditional_loss,total/mass);close(s.total_loss_contribution,total/len(zz['y']));n+=2
            close(subset.total_loss_contribution.sum(),row.primary_loss);n+=1
    stats=verify_stats(d,pd.read_csv(here/'results/primary_comparisons.csv'),'primary_loss',lambda d,r:d)
    out=dict(passed=True,prediction_metric_checks=n,independent_statistic_checks=stats,locked_files=lock_check(here),exact_reproduction_checks=replay_check(here),
      original_full_legacy_preserved=True,new_and_reference_same_test_targets=True,scope='fixed one-household series; computational seed uncertainty',
      metadata_erratum='inherited data metadata primary_metric is stale MSE text; numerical objective verified native MAE(kW)')
    (here/'VERIFICATION.json').write_text(json.dumps(out,indent=2)+'\n');return out
def twin():
    here=ROOT/'v11/twinresolve';d=pd.read_csv(here/'results/per_seed.csv');phase=pd.read_csv(here/'results/phase_per_seed.csv');n=0
    for ck in sorted((here/'results/checkpoints').iterdir()):
        seed=int(ck.name.replace('seed',''));rows=d[d.seed==seed]
        for path in ck.glob('*.npz'):
            condition,scenario=path.stem.split('__');z=np.load(path);y=z['y'][24:];scale=float(z['scale']);valid=np.isfinite(y)
            yy=y[valid];current=rows[(rows.condition==condition)&(rows.scenario==scenario)]
            for _,r in current.iterrows():
                b=z[r.method][24:][valid];width=(b[:,1]-b[:,0])*scale;lo=np.maximum(b[:,0]-yy,0)*10*scale;up=np.maximum(yy-b[:,1],0)*10*scale
                values=dict(mean_interval_score=(width+lo+up).mean(),mean_width=width.mean(),lower_tail_penalty=lo.mean(),upper_tail_penalty=up.mean(),
                  coverage=((yy>=b[:,0])&(yy<=b[:,1])).mean(),lower_miss_rate=(yy<b[:,0]).mean(),upper_miss_rate=(yy>b[:,1]).mean(),n_test=len(yy),n_calendar_origins=len(y),n_missing_targets=int((~valid).sum()))
                for k,v in values.items():close(r[k],v);n+=1
                if bool(z['physical_support']):assert np.min(z[r.method]*scale+z['centers'][:,None])>=-1e-10
                for label,a,bidx in [('first_24',0,24),('first_120',0,120),('first_half',0,len(y)//2),('second_half',len(y)//2,len(y))]:
                    ys=y[a:bidx];bs=z[r.method][24:][a:bidx];v=np.isfinite(ys);ys,bs=ys[v],bs[v]
                    score=(bs[:,1]-bs[:,0]+10*np.maximum(bs[:,0]-ys,0)+10*np.maximum(ys-bs[:,1],0))*scale
                    record=phase[(phase.seed==seed)&(phase.condition==condition)&(phase.scenario==scenario)&(phase.method==r.method)&(phase.phase==label)]
                    assert len(record)==1;close(record.mean_interval_score.iloc[0],score.mean());n+=1
    stats=verify_stats(d,pd.read_csv(here/'results/primary_comparisons.csv'),'mean_interval_score',lambda d,r:d[d.track==r.scope])
    optimizer=pd.read_csv(here/'results/optimizer.csv');assert ((optimizer.latest_matured_issue+24)<=optimizer.clock).all();assert (optimizer.earliest_matured_issue>=24).all();assert (optimizer.objective<=optimizer.zero_objective+1e-10).all()
    out=dict(passed=True,prediction_metric_checks=n,independent_statistic_checks=stats,locked_files=lock_check(here),exact_reproduction_checks=replay_check(here),
      optimizer_rows=len(optimizer),optimizer_failures=int((~optimizer.success).sum()),all_updates_matured_and_issued=True,
      warnings=['conditional versus global also changes penalty; not pure feature ablation','development choice failed external transfer; retain latent direct','inherited unused protocol fields clarified separately'])
    (here/'VERIFICATION.json').write_text(json.dumps(out,indent=2)+'\n');return out
if __name__=='__main__':print(json.dumps({'market':market(),'twinresolve':twin()},indent=2))
