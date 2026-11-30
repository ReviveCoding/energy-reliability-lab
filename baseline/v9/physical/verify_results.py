"""Independent result review; no runner statistical helper is imported."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import argparse,hashlib,json
import numpy as np,pandas as pd
from scipy.stats import ttest_1samp,binomtest,binom

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def review(results,reproduction):
    cfg=json.loads((HERE/'protocol.json').read_text())
    lock=json.loads((HERE/'protocol_lock.json').read_text())
    unchanged={rel:sha(HERE/rel)==h for rel,h in lock['files'].items()}
    assert all(unchanged.values()),unchanged
    hashes={p.name:sha(p) for p in results.glob('*.csv')}
    hashes['models.json']=sha(results/'models.json')
    reproduced={n:sha(reproduction/n)==h for n,h in hashes.items()}
    assert all(reproduced.values()),reproduced
    d=pd.read_csv(results/'per_seed.csv',keep_default_na=False)
    c=pd.read_csv(results/'certificate_per_seed.csv',keep_default_na=False)
    p=pd.read_csv(results/'primary_comparisons.csv',keep_default_na=False)
    macro=d.groupby(['seed','method']).response_mae_kwh.mean().unstack('method')
    tp=[];sp=[];errors=[]
    for row in p.to_dict('records'):
        diff=(macro[row['candidate']]-macro[row['reference']]).to_numpy()
        tt=float(ttest_1samp(diff,0).pvalue)
        wins=int((diff < -1e-12).sum());loss=int((diff > 1e-12).sum())
        sign=float(binomtest(wins,wins+loss).pvalue) if wins+loss else 1.
        errors.extend([abs(diff.mean()-row['mean_difference']),abs(tt-row['p_t']),abs(sign-row['p_sign'])])
        assert (wins,loss,len(diff)-wins-loss)==(row['wins'],row['losses'],row['ties'])
        tp.append(tt);sp.append(sign)
    for values,col in [(tp,'p_t_holm'),(sp,'p_sign_holm')]:
        order=np.argsort(values,kind='stable');z=np.zeros(len(order));previous=0
        for rank,index in enumerate(order):
            previous=max(previous,(len(order)-rank)*values[index]);z[index]=min(previous,1)
        errors.extend(abs(z-p[col].to_numpy()).tolist())
    assert max(errors)<1e-11,max(errors)
    numeric=c[c.quantile_simulations>0]
    tails=binom.sf(numeric.quantile_order_index.to_numpy()-1,numeric.quantile_simulations.to_numpy(),
                  1-numeric.alpha_statistical.to_numpy())
    assert np.all(tails<=numeric.alpha_numerical.to_numpy()+1e-15)
    assert np.all(c.alpha_statistical+c.alpha_numerical<=cfg['certificate_alpha']+1e-15)
    assert not (c.family_confidence_event_contains_truth & c.margin_failure_adoption).any()
    audit=pd.read_csv(results/'menu_audit.csv',keep_default_na=False)
    m=pd.read_csv(results/'finite_menu_per_seed.csv',keep_default_na=False)
    joined=c.merge(m,on=['seed','mechanism','cell','method'],suffixes=('_cert','_menu'),validate='one_to_one')
    assert np.max(abs(joined.deployed_menu_mse_kwh2-joined.menu_mse_kwh2))<1e-12
    counts=audit.groupby(['seed','mechanism','cell','method']).replications.sum()
    assert counts.eq(36).all()
    prov=pd.read_csv(results/'data_split_audit.csv',keep_default_na=False)
    for _,g in prov.groupby(['seed','mechanism','cell']):
        assert g.fit36_sha256.nunique()==1
    return {'locked_files_unchanged':unchanged,'byte_identical_outputs':reproduced,
        'byte_identical_count':len(reproduced),'primary_independently_recomputed':len(p),
        'maximum_statistical_discrepancy':max(errors),'numerical_tolerance_records_checked':len(numeric),
        'alpha_accounting':True,'shared_fit36_in_all_audit_arms':True,
        'audit_pairs_per_arm':36,'certificate_implication_checked':True,
        'independent_sample_unit':'16 RNG seeds; conditions and methods are dependent within seed',
        'row_counts':{'performance':len(d),'certificates':len(c),'audit_observation_means':len(audit)}}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--results',default='results');ap.add_argument('--reproduction',default='reproduction');args=ap.parse_args()
    result=review(HERE/args.results,HERE/args.reproduction)
    (HERE/(args.results+'_VERIFICATION.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
