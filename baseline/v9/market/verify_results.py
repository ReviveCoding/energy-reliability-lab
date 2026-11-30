from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import ttest_rel,binomtest,t
from run import sources

HERE=Path(__file__).resolve().parent


def read(name):return pd.read_csv(HERE/'results'/name,keep_default_na=False)


def main():
    lock=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())
    assert sources()==lock['sha256'], 'Frozen source/data/protocol changed'
    a=HERE/'results';b=HERE/'reproduction'
    assert json.loads((a/'SUMMARY.json').read_text())['completed']
    assert json.loads((b/'SUMMARY.json').read_text())['completed']
    files=[p.name for p in sorted(a.glob('*.csv'))]
    assert files==[p.name for p in sorted(b.glob('*.csv'))]
    identical={n:(a/n).read_bytes()==(b/n).read_bytes() for n in files}
    assert all(identical.values())
    decisions_identical=(a/'decisions.json').read_bytes()==(b/'decisions.json').read_bytes()
    assert decisions_identical
    rows=read('rows.csv');macro=read('macro_per_seed.csv');states=read('state_rows.csv')
    costs=read('costs.csv');audits=read('audits.csv');gates=read('gate_rows.csv');diag=read('diagnostics.csv')
    protocol=json.loads((HERE/'protocol.json').read_text())
    assert sorted(rows.seed.unique())==protocol['final_seeds']
    assert len(rows)==1152 and len(macro)==640 and len(states)==3456
    keys=['dataset','zone','seed','objective','method']
    assert not rows.duplicated(keys).any()
    assert not states.duplicated(keys+['state']).any()
    assert (rows.test_labels_for_decisions==0).all()
    assert not rows.score_se_is_confidence_bound.any()
    assert set(rows[(rows.dataset=='tetouan')&(rows.objective=='native_mae')].native_unit)=={'source_power_units_unspecified'}
    assert set(rows[(rows.dataset=='uci_appliances')&(rows.objective=='native_mae')].native_unit)=={'Wh per next hour'}
    assert len(costs)==80 and (costs.warmup_updates==51200).all()
    assert (costs.candidate_count==7).all() and (costs.new_gate_additional_neural_updates==0).all()
    assert (costs.auxiliary_training_labels==0).all() and (costs.continuation_updates==0).all()
    assert not gates.effective_sample_size_claimed.any()
    for k in ['all_choices_before_test','predictions_immutable_after_oracle','fixed_direction','state_contributions_reconcile','horizon_purge_satisfied']:
        assert audits[k].all(), k
    assert len(audits)==144
    macro_expected=rows.groupby(['dataset','objective','seed','method'],sort=True).primary_loss.mean()
    macro_actual=macro.set_index(['dataset','objective','seed','method']).primary_loss.reindex(macro_expected.index)
    macro_error=float(np.max(np.abs(macro_actual-macro_expected)))
    assert macro_error<1e-9
    assert (macro[macro.dataset=='tetouan'].n_zones==3).all()
    assert (macro[macro.dataset!='tetouan'].n_zones==1).all()
    state_total=states.groupby(keys).total_loss_contribution.sum()
    overall=rows.set_index(keys).primary_loss.reindex(state_total.index)
    contribution_error=float(np.max(np.abs(state_total-overall)))
    assert contribution_error<1e-8
    probability_error=float(np.max(np.abs(states.groupby(keys).state_probability.sum()-1)))
    assert probability_error<1e-12
    product_error=float(np.max(np.abs(states.conditional_loss*states.state_probability-states.total_loss_contribution)))
    assert product_error<1e-8
    native=rows[rows.objective=='native_mae']
    indices=['dataset','zone','seed','objective']
    legacy=native[native.method=='legacy_gate'].set_index(indices).sort_index()
    grid=native[native.method=='grid_se1_prior0'].set_index(indices).sort_index()
    assert legacy.index.equals(grid.index)
    for column in ['primary_loss','gamma_fresh','gamma_delayed','gamma_unavailable','prediction_sha256']:
        assert (legacy[column]==grid[column]).all(), column
    assert (diag.selector_gap>=-1e-7).all() and (diag.gate_gap>=-1e-7).all()
    diagnostic=diag.merge(rows[keys+['primary_loss']],on=keys,validate='one_to_one')
    decomposition_error=float(np.max(np.abs(diagnostic.primary_loss-diagnostic.pool_oracle-diagnostic.selector_gap-diagnostic.gate_gap)))
    assert decomposition_error<1e-8
    decisions=json.loads((a/'decisions.json').read_text())
    assert len(decisions)==144
    for decision in decisions:
        assert decision['fixed_direction_across_gate_arms']
        if decision['dataset']=='tetouan':
            meta=decision['metadata']
            assert meta['measurement_rows']==52416 and meta['target_is_energy_Wh'] is False
            assert meta['split_sizes']=={'train':31300,'development':10478,'test':10479}
            assert meta['maximum_training_target_row']<meta['minimum_development_origin_row']
            assert meta['maximum_development_target_row']<meta['minimum_test_origin_row']
            assert meta['physical_units']=='source_power_units_unspecified'
    primary=read('primary_comparisons.csv')
    assert len(primary)==12 and (primary.n_pairs==16).all()
    assert primary.groupby('family').size().to_dict()=={'market_continuous_4':4,'market_grid_factorial_8':8}
    calculated=[]
    for _,r in primary.iterrows():
        subset=macro[(macro.dataset==r.dataset)&(macro.objective==r.objective)]
        ca=subset[subset.method==r.candidate].sort_values('seed').primary_loss.to_numpy(float)
        re=subset[subset.method==r.reference].sort_values('seed').primary_loss.to_numpy(float)
        d=ca-re
        if np.std(d,ddof=1)>0:pv=float(ttest_rel(ca,re).pvalue)
        else:pv=1. if d.mean()==0 else 0.
        w=int((d<-1e-12).sum());l=int((d>1e-12).sum())
        sv=float(binomtest(w,w+l,.5).pvalue) if w+l else 1.
        half=float(t.ppf(.975,15)*np.std(d,ddof=1)/4)
        assert w==r.wins and l==r.losses and len(d)-w-l==r.ties
        calculated.append(dict(dataset=r.dataset,contrast=r.contrast,family=r.family,difference=float(d.mean()),
            ci95_pointwise_low=float(d.mean()-half),ci95_pointwise_high=float(d.mean()+half),
            p_unadjusted=pv,sign_p=sv))
    for family in sorted({r['family'] for r in calculated}):
        group=[r for r in calculated if r['family']==family]
        for source,dest in [('p_unadjusted','p_holm'),('sign_p','sign_p_holm')]:
            raw=np.array([r[source] for r in group]);order=np.argsort(raw,kind='stable')
            adjusted=np.minimum(1.,np.maximum.accumulate(raw[order]*np.arange(len(raw),0,-1)))
            for ix,value in zip(order,adjusted):group[ix][dest]=float(value)
    calculated=pd.DataFrame(calculated).set_index(['dataset','contrast']).sort_index()
    reported=primary.set_index(['dataset','contrast']).sort_index()
    stat_errors={k:float(np.max(np.abs(calculated[k]-reported[k]))) for k in
        ['difference','ci95_pointwise_low','ci95_pointwise_high','p_unadjusted','sign_p','p_holm','sign_p_holm']}
    assert max(stat_errors.values())<1e-8
    testlog=(HERE/'TESTS_FINAL.log').read_text()
    assert 'Ran 8 tests' in testlog and '\nOK\n' in testlog
    report=dict(status='passed',csv_reproduction=identical,csv_reproduced=len(identical),
        decisions_json_byte_identical=decisions_identical,frozen_source_protocol_data_preserved=True,
        unique_core_rows=len(rows),macro_rows=len(macro),state_rows=len(states),fresh_seed_count=16,
        macro_zone_aggregation_verified=True,maximum_macro_error=macro_error,
        state_loss_reconciliation_error=contribution_error,state_probability_error=probability_error,
        state_product_error=product_error,native_legacy_gate_identity_cases=len(legacy),
        oracle_diagnostic_decomposition_error=decomposition_error,all_choices_before_test=True,
        external_units_verified=True,temporal_purge_contract_verified=True,
        primary_comparisons_recalculated=len(primary),maximum_statistical_errors=stat_errors,
        tests_passed=8,bank_fits=80,whole_parent_artifact_check_delegated_to_root=True)
    (HERE/'VERIFICATION.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
