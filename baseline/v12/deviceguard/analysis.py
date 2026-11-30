from __future__ import annotations
import json,itertools,copy,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy import stats

KEYS=['seed','condition','response_type','budget_per_case','price','policy']
def read_csv(path,**kw):
    # Literal response "null" must not be interpreted as missing.
    return pd.read_csv(path,keep_default_na=False,na_values=[''],**kw)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n')
def holm(values):
    p=np.asarray(values,float);order=np.argsort(p);out=np.empty(len(p));last=0.
    for rank,i in enumerate(order):last=max(last,(len(p)-rank)*p[i]);out[i]=min(1.,last)
    return out
def paired(a,b,candidate,reference,metric,family,scope):
    a=np.asarray(a,float);b=np.asarray(b,float);d=a-b;n=len(d)
    se=d.std(ddof=1)/np.sqrt(n) if n>1 else np.nan
    p=(float(stats.ttest_1samp(d,0).pvalue) if se>1e-15 else (1. if np.max(np.abs(d))<1e-12 else 0.)) if n>1 else 1.
    width=float(stats.t.ppf(.975,n-1)*se) if n>1 else np.nan
    wins=int(np.sum(d<-1e-12));losses=int(np.sum(d>1e-12));ties=n-wins-losses
    sp=float(stats.binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.
    return dict(candidate=candidate,reference=reference,metric=metric,family=family,scope=scope,n_pairs=n,
        candidate_mean=float(a.mean()),reference_mean=float(b.mean()),diff=float(d.mean()),relative_percent=float(100*d.mean()/b.mean()),
        ci_low=float(d.mean()-width),ci_high=float(d.mean()+width),p_t=p,p_sign=sp,wins=wins,ties=ties,losses=losses)
def completeness(df,c,seeds,policies=None):
    policies=policies or c['v12']['policies']
    expected=set(itertools.product(seeds,c['v10']['scenarios'],c['study']['response_types'],
        c['study']['budget_units_per_case'],c['study']['prices_per_unit'],policies))
    actual=set(df[KEYS].itertuples(index=False,name=None))
    out=dict(expected=len(expected),actual=len(df),unique=len(actual),duplicate_rows=int(df.duplicated(KEYS).sum()),
        missing=len(expected-actual),unexpected=len(actual-expected),responses=sorted(df.response_type.unique().tolist()))
    out['passed']=len(df)==len(expected) and actual==expected
    return out
def aggregate(df):
    return df.groupby(KEYS[1:],dropna=False,as_index=False).agg(
        J=('total_objective_mse_plus_price','mean'),mse=('mse_mean','mean'),cost=('total_actual_cost','mean'),
        audit_cost=('upfront_total_cost','mean'),monitoring_query_cost=('monitor_extra_query_cost','mean'),
        monitoring_label_cost=('monitor_label_cost','mean'),deployment_cost=('actual_deployment_cost','mean'),
        purchases=('purchases','mean'),monitor_rows_used=('monitor_rows_used','mean'),launch=('deployment_launch_clock','mean'))
def primary_frame(df,c):
    a=c['v12'];return df[(df.response_type==a['primary_response'])&(df.budget_per_case==a['primary_budget'])&(df.price==a['primary_price'])]
def safety_gates(primary,candidate):
    tab=primary.groupby(['condition','policy']).total_objective_mse_plus_price.mean().unstack()
    stable={s:{r:float(100*(tab.loc[s,candidate]/tab.loc[s,r]-1)) for r in ('sensitivity_optional','audit_gate_mean')} for s in ('ar1','seasonal')}
    shift={s:float(100*(tab.loc[s,candidate]/tab.loc[s,'none']-1)) for s in ('regime_shift','post_sentinel_shift','after_current_audit_shift')}
    passed=max(v for r in stable.values() for v in r.values())<=1. and max(shift.values())<=.5
    return dict(stable_percent=stable,shift_percent_vs_none=shift,all_passed=bool(passed))
def summarize(out,c):
    out=Path(out);df=read_csv(out/'per_seed.csv');a=c['v12'];metric=a['primary_metric']
    expected_seeds=json.loads((out/'RUN_START.json').read_text())['seeds']
    grid=completeness(df,c,expected_seeds);assert grid['passed'],grid
    p=primary_frame(df,c);candidate=a['selected_candidate'] or 'anchor_monitor_horizon'
    macro=p.groupby(['seed','policy'],as_index=False)[metric].mean();macro.to_csv(out/'macro_per_seed.csv',index=False,float_format='%.17g')
    piv=macro.pivot(index='seed',columns='policy',values=metric);rows=[]
    for ref in ('sensitivity_optional','audit_gate_mean','conditional_adaptive_monitor'):
        rows.append(paired(piv[candidate],piv[ref],candidate,ref,metric,'deployment_macro','5conditions'))
    for condition,g in p.groupby('condition'):
        t=g.pivot(index='seed',columns='policy',values=metric)
        rows.append(paired(t[candidate],t['none'],candidate,'none',metric,'noquery_control',condition))
    for left,right in [('anchor_static','audit_gate_mean'),('anchor_monitor','anchor_static'),('anchor_monitor_horizon','anchor_monitor')]:
        rows.append(paired(piv[left],piv[right],left,right,metric,'mechanism_macro','5conditions'))
    result=pd.DataFrame(rows)
    for family,idx in result.groupby('family').groups.items():
        result.loc[idx,'p_holm']=holm(result.loc[idx,'p_t']);result.loc[idx,'p_sign_holm']=holm(result.loc[idx,'p_sign'])
    result.to_csv(out/'primary_comparisons.csv',index=False,float_format='%.17g')
    ag=aggregate(df);ag.to_csv(out/'aggregate.csv',index=False,float_format='%.17g')
    assert len(ag)==5*3*2*2*len(a['policies']) and set(ag.response_type)==set(c['study']['response_types'])
    gate=safety_gates(p,candidate)
    main=result[(result.family=='deployment_macro')&result.reference.isin(['sensitivity_optional','audit_gate_mean'])]
    promote=bool(gate['all_passed'] and (main.relative_percent<=-.5).all() and (main.p_holm<.05).all())
    summary=dict(candidate=candidate,promotion_pass=promote,retained_default=candidate if promote else 'audit_gate_mean',
        raw_rows=len(df),aggregate_cells=len(ag),grid=grid,seed_count=int(df.seed.nunique()),primary_comparisons=len(result),
        selected_macro_J=float(piv[candidate].mean()),v10_macro_J=float(piv.audit_gate_mean.mean()),
        v11_macro_J=float(piv.conditional_adaptive_monitor.mean()),sensitivity_macro_J=float(piv.sensitivity_optional.mean()),
        gates=gate,final_tuning=False,risk_certificate=False,full_dp=False,real_new_data=False)
    dump(out/'SUMMARY.json',summary);return summary

def gain_cv(rows,c):
    from methods import v11
    records=[]
    fixed=rows[(rows.audit_kind=='fixed')&(rows.price==-1.)]
    expected_keys=set(itertools.product(c['development_seeds'],c['v10']['scenarios'],c['study']['response_types']))
    actual_keys=set(fixed[['seed','condition','response_type']].itertuples(index=False,name=None))
    assert actual_keys==expected_keys
    expected_groups=len(expected_keys)
    assert (fixed.groupby(['seed','condition','response_type'],dropna=False).size()==c['v11']['fixed_audit_households']*8).all()
    for prior in ('zero','source_score'):
      for ridge in c['v11']['ridge_candidates']:
        cc=copy.deepcopy(c);cc['v11']['gain_prior']=prior;cc['v11']['selected_ridge']=ridge
        for keys,g in fixed.groupby(['seed','condition','response_type'],dropna=False):
          for fold in (0,1):
            tr=g[g.household_index%2!=fold].to_dict('records');va=g[g.household_index%2==fold].to_dict('records')
            assert set(r['household_id'] for r in tr).isdisjoint(r['household_id'] for r in va)
            model=v11.fit_gain(tr,cc);errors=[]
            for r in va:
                m=model[r['state']];z=(np.array([r[f'x{j}'] for j in range(6)])-m['mean'])/m['scale']
                pred=float(z@m['coef']+(r['base_score'] if m['source_score_prior'] else 0.))
                errors.append((r['fitted_actual_gain']-pred)**2)
            records.append(dict(prior=prior,ridge=ridge,seed=keys[0],condition=keys[1],response_type=keys[2],
                fold=fold,heldout_gain_mse=float(np.mean(errors)),heldout_households=len(set(r['household_id'] for r in va))))
    cv=pd.DataFrame(records);expected=expected_groups*2*3*2
    assert len(cv)==expected and not cv.duplicated(['prior','ridge','seed','condition','response_type','fold']).any()
    score=cv.groupby(['prior','ridge'],as_index=False).heldout_gain_mse.mean()
    score=score.sort_values(['heldout_gain_mse','ridge','prior'],ascending=[True,False,True])
    return cv,score
