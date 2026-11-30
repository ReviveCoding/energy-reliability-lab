"""Prespecified4bank replay plus independent checks of all final statistics."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,subprocess
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import ttest_rel,binomtest,t
from run import sha,sources
HERE=Path(__file__).resolve().parent
RAW=['rows','state_rows','gate_rows','gate_curve','diagnostics','costs']
def main():
    cfg=json.loads((HERE/'protocol.json').read_text());a=HERE/'results';b=HERE/'reproduction_subset'
    assert json.loads((a/'SUMMARY.json').read_text())['completed'];assert json.loads((b/'SUMMARY.json').read_text())['completed']
    locked=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())['sha256'];assert sources()==locked
    replay={}
    for fold in cfg['folds']:
        for seed in [cfg['final_seeds'][0],cfg['final_seeds'][-1]]:
            name=f'{fold["name"]}_zone0_seed{seed}';x=a/'checkpoints'/name;y=b/'checkpoints'/name
            checks={n:sha(x/(n+'.csv'))==sha(y/(n+'.csv')) for n in RAW};checks['decisions.json']=sha(x/'decisions.json')==sha(y/'decisions.json')
            assert all(checks.values());replay[name]=checks
    f=pd.read_csv(a/'rows.csv');assert len(f)==192 and not f.duplicated(['fold','seed','method']).any()
    assert f.test_labels_for_decisions.eq(0).all() and f.score_se_is_confidence_bound.eq(False).all()
    assert f.objective.eq('native_mae').all() and f.native_unit.eq('kW').all()
    g=pd.read_csv(a/'gate_rows.csv');e=g[g.eligibility_enforced & g.gamma.gt(0)]
    assert np.all(e.current_evidence_score < -1e-12)
    assert g.independent_ess_claimed.eq(False).all() and g.risk_certificate.eq(False).all()
    np.testing.assert_allclose(g.current_evidence_score,g.selected_raw_difference+1.28*g.selected_block_se,rtol=0,atol=1e-12)
    np.testing.assert_allclose(g.selected_score,g.current_evidence_score+g.selected_prior_penalty,rtol=0,atol=1e-12)
    assert np.all(g.weight_normalized_origin_count<=g.origin_support+1e-6)
    states=pd.read_csv(a/'state_rows.csv');summed=states.groupby(['fold','seed','method']).total_loss_contribution.sum()
    np.testing.assert_allclose(summed.sort_index(),f.set_index(['fold','seed','method']).primary_loss.sort_index(),rtol=0,atol=1e-10)
    for m in json.loads((a/'metadata.json').read_text()):
        assert m['maximum_training_target_row']<m['minimum_development_origin_row']
        assert m['maximum_development_target_row']<m['minimum_test_origin_row']
        assert m['physical_units']=='kW' and m['external_to_v1_v9']
    macro=f.groupby(['seed','method']).primary_loss.mean().unstack();p=pd.read_csv(a/'primary_comparisons.csv');assert len(p)==6
    stored_macro=pd.read_csv(a/'macro_per_seed.csv').pivot(index='seed',columns='method',values='primary_loss')
    np.testing.assert_allclose(stored_macro.loc[macro.index,macro.columns],macro,rtol=0,atol=1e-12)
    aggregate=pd.read_csv(a/'aggregate.csv').set_index('method')
    np.testing.assert_allclose(aggregate.loc[macro.columns,'mean'],macro.mean(),rtol=0,atol=1e-12)
    np.testing.assert_allclose(aggregate.loc[macro.columns,'std'],macro.std(),rtol=0,atol=1e-12)
    fold=f.groupby(['fold','method']).primary_loss.agg(['mean','std']).sort_index()
    saved_fold=pd.read_csv(a/'slice_aggregate.csv').set_index(['fold','method']).sort_index()
    np.testing.assert_allclose(saved_fold[['mean','std']],fold,rtol=0,atol=1e-12)
    fields=['conditional_loss','state_probability','total_loss_contribution','gamma']
    calc_state=states.groupby(['fold','method','state_name'])[fields].mean().sort_index()
    saved_state=pd.read_csv(a/'state_aggregate.csv').set_index(['fold','method','state_name']).sort_index()
    np.testing.assert_allclose(saved_state[fields],calc_state,rtol=0,atol=1e-12)
    facts=pd.read_csv(a/'factorial_per_seed.csv').set_index('seed')
    factcols={'eligibility_mass':macro.gate_e1_mass-macro.gate_e0_mass,
        'eligibility_information':macro.gate_e1_information-macro.gate_e0_information,
        'normalization_e0':macro.gate_e0_information-macro.gate_e0_mass,
        'normalization_e1':macro.gate_e1_information-macro.gate_e1_mass,
        'interaction':macro.gate_e1_information-macro.gate_e1_mass-macro.gate_e0_information+macro.gate_e0_mass}
    for name,values in factcols.items():np.testing.assert_allclose(facts.loc[values.index,name],values,rtol=0,atol=1e-12)
    calculated=[]
    for _,r in p.iterrows():
        d=macro[r.candidate].to_numpy()-macro[r.reference].to_numpy()
        prob=float(ttest_rel(macro[r.candidate],macro[r.reference]).pvalue) if np.std(d)>0 else (1. if np.mean(d)==0 else 0.)
        np.testing.assert_allclose(r.difference,np.mean(d),rtol=0,atol=1e-12)
        np.testing.assert_allclose(r.p_unadjusted,prob,rtol=1e-8,atol=1e-12)
        se=float(np.std(d,ddof=1)/np.sqrt(len(d)));half=float(t.ppf(.975,len(d)-1)*se)
        np.testing.assert_allclose([r.ci95_pointwise_low,r.ci95_pointwise_high],[d.mean()-half,d.mean()+half],rtol=0,atol=1e-12)
        np.testing.assert_allclose(r.relative_percent,100*d.mean()/macro[r.reference].mean(),rtol=0,atol=1e-10)
        wins=int((d<-1e-12).sum());losses=int((d>1e-12).sum());sign=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.
        np.testing.assert_allclose(r.sign_p,sign,rtol=0,atol=1e-12)
        calculated.append(dict(contrast=r.contrast,family=r.family,p=prob,sign=sign))
    for family in p.family.unique():
        group=[r for r in calculated if r['family']==family]
        for key,col in [('p','p_holm'),('sign','sign_p_holm')]:
            acc=0.
            for i,r in enumerate(sorted(group,key=lambda x:x[key])):
                acc=max(acc,min(1.,(len(group)-i)*r[key]));expected=p[p.contrast.eq(r['contrast'])].iloc[0][col]
                np.testing.assert_allclose(acc,expected,rtol=1e-8,atol=1e-12)
    tests=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(HERE),'-p','test_methods.py','-v'],capture_output=True,text=True)
    (HERE/'TESTS_FINAL.log').write_text(tests.stdout+tests.stderr);assert tests.returncode==0
    out=dict(completed=True,scientific_sources_unchanged=True,raw_final_rows=192,primary_comparisons_independently_recomputed=6,
        paired_t_sign_and_Holm_recomputed=True,seed_unit16_conditional_on_fixed_household=True,chronology_and_units_checked=True,
        pointwise_CI_and_relative_percent_recomputed=True,all_saved_aggregate_tables_recomputed=True,
        state_contributions_reconciled=True,eligibility_nonzero_rows=len(e),all_selected_nonzero_eligibility_pass=True,
        prespecified_reproduction_banks=4,full32bank_reproduction_executed=False,byte_reproduction=replay,unit_tests_passed=True)
    (HERE/'VERIFICATION.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
