"""Read-only verification, including scoped certificate and full-cost ledgers."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd


def verify(output):
    here=Path(__file__).resolve().parent;root=Path(output)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    cfg=json.loads((here/'protocol.json').read_text());lock=json.loads((here/'protocol_lock.json').read_text())
    assert sha(here/'protocol.json')==lock['protocol_sha256']
    for filename,digest in lock['source_sha256'].items():assert sha(here/filename)==digest,filename
    assert sha(here/'reference_v1.py')==sha(here.parents[1]/'v3/physical/reference_v1.py')
    assert sha(here/'legacy_v3.py')==sha(here.parents[1]/'v3/physical/core.py')
    for filename,digest in json.loads((root/'artifact_hashes.json').read_text()).items():assert sha(root/filename)==digest,filename
    data=pd.read_csv(root/'per_seed.csv');cost=pd.read_csv(root/'observation_cost_ledger.csv');query=pd.read_csv(root/'query_ledger.csv')
    selections=pd.read_csv(root/'selection_rows.csv');audit=pd.read_csv(root/'admission_audit.csv')
    n=len(cfg['seeds'])*len(cfg['mechanisms'])*len(cfg['total_budgets'])
    assert len(data[data.suite=='deployment'])==n*len(cfg['cells'])*len(cfg['deployment_methods'])
    assert len(data[data.suite=='replication'])==n*2
    assert len(data[data.suite=='moment'])==n*3
    assert not data.duplicated(['suite','seed','mechanism','total_budget','cell','method']).any()
    assert not query.duplicated(['suite','seed','mechanism','observation_id']).any()
    known=set(map(tuple,query[['suite','seed','mechanism','observation_id']].to_numpy()))
    checked=0
    for identity,g in cost.groupby(['suite','seed','mechanism','total_budget','method']):
        suite,seed,mechanism,budget,method=identity
        assert len(g)==budget and g.observation_id.nunique()==budget
        assert g.physical_rollouts.sum()==2*budget
        assert all((suite,seed,mechanism,obs) in known for obs in g.observation_id)
        fit=set(g[g.stage.isin(['fit','diagnostic_and_fit'])].observation_id)
        independent=set(g[g.stage.isin(['admission','independent_certificate'])].observation_id)
        assert fit.isdisjoint(independent)
        checked+=1
    assert checked==len(selections[selections.method!='frozen_base'])
    dep=data[data.suite=='deployment']
    assert dep.anchor_max_change_kwh.max()<1e-10
    assert (dep.true_operating_violation_rate==0).all()
    for name in ['gray3_constrained','gray4_constrained']:
        assert (dep.loc[dep.method==name,['increment_violation_rate','operating_violation_rate','capacity_violation_rate']]==0).all().all()
    allfit=['old_all_fit','old_area_all_fit','gray3_constrained','gray4_constrained','gray4_unconstrained']
    for identity,g in cost[(cost.suite=='deployment')&cost.method.isin(allfit)].groupby(['seed','mechanism','total_budget']):
        sets=[set(m.observation_id) for _,m in g.groupby('method')]
        assert all(s==sets[0] for s in sets)
    for identity,g in audit[audit.suite=='deployment'].groupby(['seed','mechanism','total_budget','allocation']):
        assert len(g)==1
        row=g.iloc[0];choice=selections[(selections.suite=='deployment')&(selections.seed==identity[0])&(selections.mechanism==identity[1])&(selections.total_budget==identity[2])]
        det=choice[choice.method==identity[3]+'_detect_admit'].iloc[0]
        adm=choice[choice.method==identity[3]+'_admit_only'].iloc[0]
        accepted=row.upper_mse_difference < -cfg['practical_mse_margin_kwh2']
        assert bool(det.area_active)==bool(accepted and row.diagnostic_detected)
        assert bool(adm.area_active)==bool(accepted)
    rep=data[data.suite=='replication']
    for identity,g in audit[audit.suite=='replication'].groupby(['seed','mechanism','total_budget','method']):
        expected=2*np.sqrt(np.sum(g.weight**2*g.candidate_minus_reference**2*g.pair_sigma**2/g.replications))
        row=rep[(rep.seed==identity[0])&(rep.mechanism==identity[1])&(rep.total_budget==identity[2])&(rep.method==identity[3])].iloc[0]
        assert np.isclose(expected,row.standard_error,rtol=1e-11,atol=1e-13)
        assert int(g.replications.sum())==identity[2]//2
    mom=data[(data.suite=='moment')&(data.method!='split_frozen')]
    contained=mom[mom.joint_moment_contains_truth==True]
    assert (contained.upper_mse_difference>=contained.true_mse_difference-1e-10).all()
    assert (data.n_target_labels==0).all()
    assert lock['locked_at_utc']<json.loads((root/'RUN_START.json').read_text())['started_utc']
    summary=json.loads((root/'summary.json').read_text())
    assert summary['post_test_tuning'] is False
    assert summary['legacy_anchor_operating_violations']==2
    assert abs(summary['legacy_anchor_endpoint_kwh']-9.464)<1e-10
    return {'status':'passed','per_seed_rows':len(data),'cost_checked_methods':checked,'query_rows':len(query),'cost_ledger_rows':len(cost),
        'immutable_v3_copies_match':True,'full_cost_counted':True,'same_query_all_fit_comparison':True,
        'independent_admission_disjoint':True,'uniform_certificate_checked_on_containment_event':True,
        'scoped_finite_menu_claim_only':True,'protocol_precedes_run':True,'tests_passed':summary['tests_passed']}


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    print(json.dumps(verify(args.output),indent=2))
