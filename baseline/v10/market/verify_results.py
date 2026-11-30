import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,subprocess
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import ttest_rel
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=HERE/'results';b=HERE/'reproduction';checks={}
    names=sorted(p.name for p in a.glob('*.csv'));assert names==sorted(p.name for p in b.glob('*.csv'))
    checks['csv_byte_reproduction']={n:sha(a/n)==sha(b/n) for n in names};assert all(checks['csv_byte_reproduction'].values())
    assert sha(a/'decisions.json')==sha(b/'decisions.json')
    f=pd.read_csv(a/'rows.csv');assert len(f)==16*2*6
    assert not f.duplicated(['fold','seed','method']).any();assert f.test_labels_for_decisions.eq(0).all()
    g=pd.read_csv(a/'gate_rows.csv');eligible=g[g.eligibility_enforced & g.gamma.gt(0)]
    assert np.all(eligible.current_evidence_score < -1e-12)
    np.testing.assert_allclose(g.selected_score,g.current_evidence_score+g.selected_prior_penalty,rtol=0,atol=1e-10)
    s=pd.read_csv(a/'state_rows.csv');total=s.groupby(['fold','seed','method']).total_loss_contribution.sum()
    target=f.set_index(['fold','seed','method']).primary_loss
    np.testing.assert_allclose(total.sort_index(),target.sort_index(),rtol=0,atol=1e-10)
    for m in json.loads((a/'metadata.json').read_text()):
        assert m['maximum_training_target_row']<m['minimum_development_origin_row']
        assert m['maximum_development_target_row']<m['minimum_test_origin_row']
        assert m['physical_units']=='kW' and m['external_to_v1_v9']
    p=pd.read_csv(a/'primary_comparisons.csv');assert len(p)==6
    macro=f.groupby(['seed','method']).primary_loss.mean().unstack()
    for _,r in p.iterrows():
        x=macro[r.candidate].to_numpy();y=macro[r.reference].to_numpy()
        np.testing.assert_allclose(np.mean(x-y),r.difference,rtol=0,atol=1e-12)
        prob=ttest_rel(x,y).pvalue if np.std(x-y)>1e-15 else (1. if abs(np.mean(x-y))<1e-15 else 0.)
        np.testing.assert_allclose(prob,r.p_unadjusted,rtol=1e-8,atol=1e-12)
    tests=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(HERE),'-p','test_methods.py','-v'],capture_output=True,text=True)
    (HERE/'TESTS_FINAL.log').write_text(tests.stdout+tests.stderr);assert tests.returncode==0
    checks.update(rows=len(f),primary_recomputed=6,eligibility_nonzero_rows=len(eligible),eligibility_all_pass=True,state_contributions_reconciled=True,chronology_checked=True,units_checked=True,
        decision_bytes_reproduced=True,unit_tests_passed=True,source_hash_equal=json.loads((a/'RUN_START.json').read_text())['source_sha256']==json.loads((b/'RUN_START.json').read_text())['source_sha256'])
    assert checks['source_hash_equal'];(HERE/'VERIFICATION.json').write_text(json.dumps(checks,indent=2)+'\n');print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
