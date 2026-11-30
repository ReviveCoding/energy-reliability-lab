from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from common import ROOT,check_lock


def verify(directory,reproduction=None):
    directory=Path(directory);hashes=check_lock();cfg=json.loads((ROOT/'config.json').read_text())
    checks={};frames={name:pd.read_csv(directory/(name+'_rows.csv'),keep_default_na=False) for name in ('market','offline','sentinel','acquisition')}
    expected={'market':1440,'offline':432,'sentinel':12000,'acquisition':2080}
    for name,frame in frames.items():
        checks[name+'_rows']=len(frame)==expected[name]
        checks[name+'_seeds']=sorted(frame.seed.unique().tolist())==sorted(cfg['seeds'])
    primary=pd.read_csv(directory/'primary_comparisons.csv',keep_default_na=False)
    counts=primary.groupby('family').size().to_dict()
    checks['primary_families']=counts=={'market_gamma':6,'sentinel_selection':10,'acquisition_cost':5}
    checks['sixteen_paired_units']=bool((primary.n_pairs==16).all())
    s=frames['sentinel'];key=['operator','scenario','seed','current_label_budget']
    old=s[s.method=='sentinel_eb8'].set_index(key);new=s[s.method=='sentinel_certified_erm8'].set_index(key)
    checks['same_certified_adoption']=old.adopted.equals(new.adopted)
    checks['same_current_cost']=old.current_labels_used.equals(new.current_labels_used)
    n0=s[(s.current_label_budget==0)&s.method.isin(['p0_only','current_marginal_fit','current_marginal_all'])]
    checks['n0_marginal_history_correct']=bool((n0.historical_labels_required==0).all())
    checks['supervised_zero_fallback_history']=bool((s[(s.current_label_budget==0)&s.method.isin(['supervised_all','supervised_fit'])].historical_labels_required==8192).all())
    checks['all_event_contracts']=bool((s.max_event_contract_error < 3e-12).all())
    checks['all_signal_trees_coherent']=bool((s.max_coherence_error < 3e-12).all())
    checks['no_truth_access']=bool((s.truth_for_decisions==False).all())
    checks['no_test_labels_for_decisions']=all(bool((frame.test_labels_for_decisions==0).all()) for name,frame in frames.items() if name!='offline')
    a=frames['acquisition'];ak=['operator','scenario','seed']
    for cap in cfg['sentinel']['policy_caps']:
        x=a[a.method==f'stop_eb8_cap{cap}'].set_index(ak);y=a[a.method==f'stop_certified_erm8_cap{cap}'].set_index(ak)
        checks[f'same_stopping_budget_{cap}']=x.current_label_requests.equals(y.current_label_requests)
    abstain=a[a.adopted.astype(str).str.lower()=='false']
    checks['abstention_cost_retained']=bool((abstain.paid_but_abstained_labels==abstain.current_label_requests).all())
    for price in (.01,.1,1.):
        col='objective_label_price_'+format(price,'g').replace('.','_')
        checks['correct_cost_'+str(price)]=bool(np.allclose(a[col],a.expected_log_loss+price*a.current_label_requests/1024,rtol=0,atol=5e-15))
    m=frames['market'];mk=['dataset','objective','seed'];base=m[m.method=='ridge_base_pool'].set_index(mk)
    for name in ('ridge_base_objective_erm','ridge_base_temporal_shrink'):
        x=m[m.method==name].set_index(mk)
        checks[name+'_same_direction']=base.candidate_name.equals(x.candidate_name)
        checks[name+'_no_additional_training']=bool((x.logical_continuation_updates==0).all() and (x.continuation_auxiliary_labels==0).all())
    d=pd.read_csv(directory/'market_diagnostics.csv')
    checks['oracle_decomposition']=bool((d.decomposition_error<1e-8).all() and (d.gate_gap > -1e-8).all())
    audit=pd.read_csv(directory/'sentinel_audit.csv');bk=key+['candidate']
    b0=audit[audit.method=='sentinel_eb8'].set_index(bk).sort_index();b1=audit[audit.method=='sentinel_certified_erm8'].set_index(bk).sort_index()
    checks['identical_candidate_bound_bank']=b0[['upper','empirical_difference','range']].equals(b1[['upper','empirical_difference','range']])
    for ix,row in new.iterrows():
        available=b1.xs(ix,level=key) if ix in b1.index.droplevel('candidate') else pd.DataFrame()
        eligible=available[available.upper < -cfg['sentinel']['minimum_gain']] if len(available) else pd.DataFrame()
        if len(eligible):
            want=eligible.reset_index().sort_values(['empirical_difference','candidate']).iloc[0]['candidate']
            if row.selected_candidate!=want:raise AssertionError('Selected non-ERM eligible candidate')
        elif row.selected_candidate!='baseline':raise AssertionError('Selected outside eligible set')
    checks['certified_set_minimizer']=True
    matched=[]
    if reproduction:
        reproduction=Path(reproduction)
        for path in sorted(directory.glob('*.csv')):
            target=reproduction/path.name
            if not target.exists() or path.read_bytes()!=target.read_bytes():raise AssertionError('Numerical reproduction mismatch: '+path.name)
            matched.append(path.name)
        checks['twenty_csv_reproduced']=len(matched)==20
    if not all(checks.values()):raise AssertionError({k:v for k,v in checks.items() if not v})
    return dict(status='passed',checks=checks,check_count=len(checks),locked_files=len(hashes),
        core_rows=expected,total_core_rows=sum(expected.values()),primary_comparisons=len(primary),
        primary_families=counts,reproduced_csvs=matched,
        empirical_candidate_bound_failures=int((audit.bound_covers_truth==False).sum()),
        adopted_certified_erm_harm_rows=int(((new.adopted.astype(str).str.lower()=='true')&(new.expected_difference>1e-10)).sum()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--reproduction');p.add_argument('--output')
    args=p.parse_args();report=verify(args.results,args.reproduction)
    if args.output:Path(args.output).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
