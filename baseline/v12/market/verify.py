"""Replay metrics, information identity, future-label poisoning and one-seed replay."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t,ttest_1samp,binomtest
import methods,run
HERE=Path(__file__).resolve().parent
def main():
    cfg=json.loads((HERE/'protocol.json').read_text());mc=cfg['market'];out=HERE/'results';checks={};maximum=0.
    assert run.hashes()==json.loads((HERE/'protocol_lock.json').read_text())
    for ck in sorted((out/'checkpoints').iterdir()):
        pack=np.load(ck/'predictions.npz');rows=pd.read_csv(ck/'per_seed.csv');states=pd.read_csv(ck/'state_per_seed.csv');meta=json.loads((ck/'metadata.json').read_text())['method']
        assert run.sha(ck/'models.joblib')==json.loads((ck/'model_lock.json').read_text())['model_sha256']
        a,b=meta['matched_information']['residual'],meta['matched_information']['direct']
        for k in ('feature_sha256','fit_index_sha256','sample_weight_sha256','rows','origins','features','parameters'):assert a[k]==b[k],k
        assert meta['raw_target_identity_verified'] and meta['test_labels_for_tuning']==0
        assert meta['expanded_fit_origin_range'][1]+5<meta['final_gate_origin_range'][0]
        assert meta['final_gate_origin_range'][1]+5<int(pack['origins'][0])
        for r in rows.to_dict('records'):
            loss=abs(pack[r['method']]-pack['y']);w=pack['weights'][:,None]
            value=float(np.sum(w*loss)/len(pack['y']));maximum=max(maximum,abs(value-r['primary_loss']))
            assert abs(value-r['primary_loss'])<1e-11
            sr=states[states.method==r['method']]
            assert abs(sr.total_loss_contribution.sum()-value)<1e-11
            for s in range(3):
                mask=pack['state']==s;cond=float(np.sum(w*mask*loss)/np.sum(w*mask));assert abs(cond-sr[sr.state==s].conditional_loss.iloc[0])<1e-11
    checks['all_checkpoints_metrics_model_locks_chronology_matched_information']=True
    seed=cfg['final_seeds'][0];fold=cfg['folds'][0]
    data=methods.v10.household_data(methods.ROOT/'v10/market/external_data/household_10min.csv',fold,mc)
    bank=methods.v9.fit_bank(data,mc,seed,cfg['offset'])
    original,*_=methods.study(data,mc,seed,cfg['offset'],bank)
    altered={**data,'native':data['native'].copy(),'Y':data['Y'].copy()}
    altered['native'][bank['test']]+=10000.;altered['Y'][bank['test']]+=777.
    changed,*_=methods.study(altered,mc,seed,cfg['offset'],bank)
    saved=np.load(out/'checkpoints'/f'{fold["name"]}_seed{seed}'/'predictions.npz')
    for name in original:
        np.testing.assert_array_equal(original[name],changed[name]);np.testing.assert_array_equal(original[name][:,bank['test']],saved[name])
    checks['first_bank_refit_and_future_test_label_poison_all10_forecasts_exact']=True
    for ck in (HERE/'reproduce/checkpoints').iterdir():
        old=np.load(out/'checkpoints'/ck.name/'predictions.npz');new=np.load(ck/'predictions.npz')
        assert old.files==new.files
        for name in old.files:np.testing.assert_array_equal(old[name],new[name])
        for fn in ('per_seed.csv','state_per_seed.csv','gates.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(ck/fn),pd.read_csv(out/'checkpoints'/ck.name/fn),check_exact=True)
    checks['first_seed_both_folds_reproduced']=True
    rows=pd.read_csv(out/'per_seed.csv');pivot=rows.groupby(['seed','method']).primary_loss.mean().unstack();primary=pd.read_csv(out/'primary_comparisons.csv');ps=[];sg=[]
    for r in primary.to_dict('records'):
        a=pivot[r['candidate']].to_numpy();b=pivot[r['reference']].to_numpy();d=a-b;n=len(d);assert n==16
        np.testing.assert_allclose([a.mean(),b.mean(),d.mean()],[r['candidate_mean'],r['reference_mean'],r['difference']],atol=1e-12)
        pt=float(ttest_1samp(d,0).pvalue) if d.std(ddof=1)>1e-14 else (1. if abs(d.mean())<1e-12 else 0.)
        wins=int((d < -1e-12).sum());losses=int((d>1e-12).sum());sp=float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.
        np.testing.assert_allclose([pt,sp],[r['p_t'],r['p_sign']],atol=1e-12)
        z=a-.995*b;upper=z.mean()+t.ppf(1-.05/(2*len(primary)),15)*z.std(ddof=1)/4
        np.testing.assert_allclose(upper,r['practical_simultaneous95_high'],atol=1e-12);ps.append(pt);sg.append(sp)
    for col,p in [('p_t_holm',ps),('p_sign_holm',sg)]:
        order=np.argsort(p);adj=np.empty(len(p));adj[order]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[order]*(len(p)-np.arange(len(p)))))
        np.testing.assert_allclose(adj,primary[col],atol=1e-12)
    checks['five_seed_paired_statistics_Holm_practical_bounds_independent']=True
    assert run.hashes()==json.loads((HERE/'protocol_lock.json').read_text());checks['locked_sources_preserved']=True
    result=dict(passed=True,checks=checks,max_metric_error=maximum,final_seeds=16,checkpoints=32,limitations=['reused one-household targets','no risk guarantee from block-SE gate','one-seed replay, not all seeds retrained'])
    (HERE/'VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
