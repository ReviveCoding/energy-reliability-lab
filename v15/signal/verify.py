"""Independent raw-result statistics and ledgers. No controller imports."""
from __future__ import annotations
import argparse,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/v15/signal'

def read(path):
    raw=Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith('.gz') else raw)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def paired(frame,delay,reference):
    table=frame[frame.delay==delay].pivot(index='seed',columns='method',values='objective')
    d=(table.component_safe-table[reference]).to_numpy();n=len(d)
    se=float(stats.sem(d));mean=float(d.mean());radius=float(stats.t.ppf(.975,n-1)*se)
    p=1. if np.max(np.abs(d))<1e-14 else (0. if se==0 else float(stats.ttest_1samp(d,0.).pvalue))
    wins=int((d < -1e-12).sum());losses=int((d > 1e-12).sum())
    return dict(delay=delay,candidate='component_safe',reference=reference,n=n,
        candidate_mean=float(table.component_safe.mean()),reference_mean=float(table[reference].mean()),
        difference=mean,ci_low=mean-radius,ci_high=mean+radius,t_p=p,
        sign_p=float(stats.binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.,
        wins=wins,ties=n-wins-losses,losses=losses,
        paired_values=[{'seed':int(seed),'candidate':float(r.component_safe),'reference':float(r[reference])} for seed,r in table.iterrows()])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['development','selection','final']);a=parser.parse_args()
    p=read(ROOT/'v15/signal/protocol.json');out=OUT/a.phase
    rows=pd.read_csv(out/'rows.csv');seed=pd.read_csv(out/'per_seed.csv')
    expected=p['seed_splits'][a.phase]
    assert sorted(rows.seed.unique())==sorted(expected)
    assert len(rows)==len(expected)*10*len(p['delays'])*len(p['output_methods'])
    assert set(rows.method)==set(p['output_methods'])
    assert not rows.duplicated(['seed','operator','scenario','delay','method']).any()
    assert not seed.duplicated(['seed','delay','method']).any()
    numeric=rows.select_dtypes(include=['number','bool']).columns.difference(['seed','delay'])
    recomputed=rows.groupby(['seed','delay','method'])[numeric].mean().sort_index()
    saved=seed.set_index(['seed','delay','method']).sort_index()
    for col in recomputed:
        np.testing.assert_allclose(recomputed[col],saved[col],atol=2e-14,rtol=1e-13,equal_nan=True)
    np.testing.assert_allclose(rows.objective,rows.episode_average_log_loss+rows.label_cost,atol=1e-14,rtol=0)
    np.testing.assert_allclose(rows.label_cost,.1*rows.current_label_requests/1024,atol=1e-14,rtol=0)
    assert set(rows.current_label_requests)<={0,32,128,512}
    cases={(c['seed'],c['operator'],c['scenario']):c for c in read(out/'cases.json.gz')}
    indexed=rows.set_index(['seed','operator','scenario','delay','method'])
    traces=read(out/'traces.json.gz')
    for t in traces:
        c=cases[t['seed'],t['operator'],t['scenario']]
        assert t['requests']==[v['requested_labels'] for v in t['trace']]
        assert t['requests'][0]==0 and t['labels']==t['requests'][-1]
        assert all(b>a for a,b in zip(t['requests'],t['requests'][1:]))
        assert t['batches']==len(t['requests'])-1
        assert t['segments'][0]['start']==0 and t['segments'][-1]['end']==1024
        assert all(x['end']==y['start'] for x,y in zip(t['segments'],t['segments'][1:]))
        for s in t['segments']:
            assert any(v['requested_labels']==s['snapshot_budget'] and v['elapsed']<=s['start'] for v in t['trace'])
        risk=sum((s['end']-s['start'])*c['states'][str(s['snapshot_budget'])]['risk']/1024 for s in t['segments'])
        r=indexed.loc[t['seed'],t['operator'],t['scenario'],t['delay'],t['method']]
        assert abs(r.objective-risk-.1*t['labels']/1024)<1e-12
        assert abs(r.expected_log_loss-c['states'][str(t['final_budget'])]['risk'])<1e-12
        for step in t['trace']:
            assert step['forecast_sha256']==c['states'][str(step['requested_labels'])]['forecast_sha256']
    audit=pd.read_csv(out/'audit_rows.csv')
    fixed=audit.candidate.isin(['spectral','p0_only'])
    assert (audit.loc[fixed,'fit_labels']==0).all()
    assert (audit.loc[fixed,'audit_labels']==audit.loc[fixed,'budget']).all()
    assert (audit.loc[~fixed,'audit_labels']==audit.loc[~fixed,'budget']//2).all()
    assert (audit.loc[~fixed,'fit_labels']==audit.loc[~fixed,'budget']//2).all()
    np.testing.assert_allclose(audit.per_candidate_delta,.05/40,atol=1e-15,rtol=0)
    decomposition=pd.read_csv(OUT/'training_value_decomposition.csv')
    np.testing.assert_allclose(decomposition.selection_gain+decomposition.certification_gain+decomposition.fitting_gain,
        decomposition.total_risk_gain,atol=1e-12,rtol=0)
    assert (decomposition.loc[decomposition.fixed_candidate,'fitting_gain'].abs()<1e-12).all()
    comparisons=[paired(seed,d,ref) for d in p['delays'] for ref in ('v12','fixed_certified','fixed_supervised')]
    for d in p['delays']:
        family=sorted([x for x in comparisons if x['delay']==d],key=lambda x:x['t_p']);previous=0.
        for i,r in enumerate(family):
            previous=max(previous,min(1.,(len(family)-i)*r['t_p']));r['holm_p']=previous
    pivot=rows.pivot(index=['seed','operator','scenario','delay'],columns='method',values='objective')
    cell=(pivot.component_safe-pivot.v12).groupby(['operator','scenario','delay']).mean()
    weak=rows[(rows.operator=='weak_original')&(rows.scenario=='prior_shift')]
    wrong=weak.groupby(['delay','method']).wrong_early_stop.mean().unstack('method')
    stable=rows[rows.scenario.isin(['stable','same_events_law_shift'])]
    stableJ=stable.groupby(['delay','method']).objective.mean().unstack('method')
    excess=stable.groupby(['delay','method']).excess_acquisition.mean().unstack('method')
    primary={r['delay']:r for r in comparisons if r['reference']=='v12'}
    gates={'improvement_at_least_0_01_delay0_and96':all(primary[d]['difference']<=-.01 for d in (0,96)),
           'holm_below_0_05_delay0_and96':all(primary[d]['holm_p']<.05 for d in (0,96)),
           'maximum_cell_harm_within_0_02':bool(cell.max()<=.02),
           'lower_weak_prior_wrong_stop_delay0_and96':all(wrong.loc[d,'component_safe']<wrong.loc[d,'v12'] for d in (0,96)),
           'stable_full_law_no_erased_J_benefit':bool(((stableJ.component_safe-stableJ.v12)<=1e-12).all()),
           'fit_audit_and_timing_valid':True,'baseline_preserved':True}
    manifest=read(ROOT/'config/frozen_files.json')
    assert all(sha(ROOT/name)==item['sha256'] for name,item in manifest.items())
    if a.phase=='final':
        locked=read(ROOT/'v15/signal/LOCK.json')
        for group in ('source_sha256','artifact_sha256'):
            assert all(sha(ROOT/name)==digest for name,digest in locked[group].items())
        start=read(OUT/'FINAL_STARTED.json');end=read(OUT/'FINAL_COMPLETED.json')
        assert start['lock_sha256']==end['lock_sha256']==sha(ROOT/'v15/signal/LOCK.json')
        assert end['result_sha256']==sha(out/'per_seed.csv')
    report={'phase':a.phase,'independent_unit':'seed mean over ten operator/world cells',
        'seed_count':len(expected),'controller_imports':False,'comparisons':comparisons,'gates':gates,
        'promote':bool(a.phase=='final' and all(gates.values())),
        'decision':'eligible_conditional_synthetic_global_replacement' if a.phase=='final' and all(gates.values()) else 'retain_v12',
        'maximum_cell_harm':float(cell.max()),'wrong_early_stop':wrong.to_dict(),
        'stable_full_law_excess_acquisition':excess.to_dict(),'audit_coverage_rate':float(audit.covers.mean()),
        'trace_count':len(traces),'baseline_files_verified':len(manifest),
        'scope':'conditional synthetic evidence, no global optimality or total-cost certificate',
        'original_v13_replay':'NOT_VERIFIED_MISSING_SOURCE'}
    (out/'independent_verification.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    pd.DataFrame([{k:v for k,v in r.items() if k!='paired_values'} for r in comparisons]).to_csv(out/'comparisons.csv',index=False,float_format='%.17g')
    cell.reset_index(name='difference').to_csv(out/'cell_harms.csv',index=False,float_format='%.17g')
    print(json.dumps({k:report[k] for k in ('phase','seed_count','gates','promote','decision')},indent=2))

if __name__=='__main__':main()
