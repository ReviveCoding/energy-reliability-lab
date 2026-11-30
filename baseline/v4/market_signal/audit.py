from __future__ import annotations
import argparse,json
from pathlib import Path
from common import check_lock,digest
import numpy as np,pandas as pd

def audit(directory):
    directory=Path(directory);lock=check_lock();summary=json.loads((directory/'summary.json').read_text());seeds=summary['seeds'];n=len(seeds)
    expected={'market':27*n,'diagnostic':24*n,'offline':144*n,'online':42*n};frames={}
    for key in summary['projects']:
        frame=pd.read_csv(directory/f'{key}_rows.csv',keep_default_na=False,na_values=['']);frames[key]=frame
        if not summary['debug'] and summary['uci_status']=='reused exploratory':assert len(frame)==expected[key],(key,len(frame),expected[key])
        assert sorted(frame.seed.unique())==sorted(seeds)
        assert not any('runtime' in c or 'timestamp' in c for c in frame)
    results={'lock_files':len(lock),'row_counts':{k:len(v) for k,v in frames.items()}}
    if 'offline' in frames:
        f=frames['offline'];assert set(f.dgp)=={'independent','dependent','null'};assert f.historical_labels.nunique()==1
        assert f.max_coherence_error.max()<1e-8 and f.root_leaf_error.max()<1e-8
        ind=f[f.method=='independence'];assert ind.max_event_response_tv.max()<1e-12
        assert np.max(abs(ind.final_log_loss-ind.prior_log_loss))<1e-12
        for _,g in f[f.prior_mode=='common'].groupby(['dgp','seed']):assert g.prior_log_loss.max()-g.prior_log_loss.min()<1e-12
        results.update(offline_max_coherence=float(f.max_coherence_error.max()),independence_max_response=float(ind.max_event_response_tv.max()),null_rows=int((f.dgp=='null').sum()))
    if 'online' in frames:
        f=frames['online'];assert f.max_coherence_error.max()<1e-8;assert (f.issued_tree_mutations==0).all()
        a=f[f.method=='mature_only'].set_index(['scenario','seed']);b=f[f.method=='cohort_aligned'].set_index(['scenario','seed'])
        assert np.array_equal(a.post_log_loss.to_numpy(),b.post_log_loss.to_numpy())
        assert (f.event_receipts==2*f.target_receipts).all();assert f.max_prior_l1_update.max()<=.2+1e-10
        decisions=json.loads((directory/'online_decisions.json').read_text())['decisions'];assert all(x['identical_event_worlds_unmatured_tree_hashes_equal'] for x in decisions)
        results.update(online_max_coherence=float(f.max_coherence_error.max()),online_max_prior_l1=float(f.max_prior_l1_update.max()),counterfactual_pairs=len(decisions))
    if 'diagnostic' in frames:
        d=json.loads((directory/'diagnostic_decisions.json').read_text())['decisions']
        assert all(x['linear_feature_rank']==x['augmented_feature_rank'] for x in d)
        assert max(x['residual_skip_loss_error'] for x in d)<1e-12
        results['diagnostic_feature_space_equal']=True
    hashes=json.loads((directory/'result_sha256.json').read_text());assert all(digest(directory/name)==sha for name,sha in hashes.items())
    results['passed']=True;return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);args=p.parse_args();print(json.dumps(audit(args.directory),indent=2))
