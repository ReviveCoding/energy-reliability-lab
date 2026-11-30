"""Independent saved-output audit. Does not import experiment or baseline code."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
from scipy import stats
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
ART=ROOT/'artifacts/v14/market'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')


def holm(p):
    values=np.asarray(p,float);order=np.argsort(values,kind='stable');adjusted=np.empty(len(values))
    adjusted[order]=np.minimum(1.,np.maximum.accumulate(values[order]*(len(values)-np.arange(len(values)))))
    return adjusted


def contrast(candidate,reference):
    a=np.asarray(candidate,float);b=np.asarray(reference,float);d=a-b;n=len(d)
    if n<2 or not np.isfinite(d).all():raise ValueError('invalid paired sample')
    mean=float(d.mean());se=float(d.std(ddof=1)/np.sqrt(n));critical=float(stats.t.ppf(.975,n-1))
    p=1. if se==0. and mean==0. else (0. if se==0. else float(2*stats.t.sf(abs(mean/se),n-1)))
    wins=int((d<0).sum());losses=int((d>0).sum());ties=int((d==0).sum())
    sign=float(stats.binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.
    return dict(n=n,candidate_mean=float(a.mean()),reference_mean=float(b.mean()),mean_difference=mean,
                ci95_low=mean-critical*se,ci95_high=mean+critical*se,paired_t_p=p,
                exact_sign_p=sign,wins=wins,ties=ties,losses=losses,
                improvement_fraction=float(1-a.mean()/b.mean()))


def baseline_preserved():
    manifest=json.loads((ROOT/'config/frozen_files.json').read_text())
    failed=[name for name,meta in manifest.items() if sha(ROOT/name)!=meta['sha256']]
    if failed:raise AssertionError(f'immutable baseline mismatch: {failed}')
    return len(manifest)


def verify_case(case,phase,selected):
    ck=json.loads((case/'case_complete.json').read_text())
    for name,digest in ck['artifact_sha256'].items():
        if sha(case/name)!=digest:raise AssertionError(f'case file hash mismatch: {case}/{name}')
    rows=pd.read_csv(case/'per_seed.csv');state_rows=pd.read_csv(case/'state_per_seed.csv')
    z=np.load(case/'predictions.npz');target=z['target'];state=z['state'];w=z['weights'][:,None]
    if not (np.diff(z['origins'])>0).all():raise AssertionError('forecast timestamps were compressed or unordered')
    errors=[]
    for row in rows.itertuples():
        loss=np.abs(z[row.method]-target);calc=float((w*loss).sum()/len(target))
        if not np.isclose(calc,row.primary_loss,rtol=1e-12,atol=1e-12):raise AssertionError('saved MAE mismatch')
        for s in range(3):
            hit=state==s;mass=float((w*hit).sum());sub=state_rows[(state_rows.method==row.method)&(state_rows.state==s)]
            if len(sub)!=1 or not np.isclose(float((w*hit*loss).sum()/mass),sub.iloc[0].conditional_loss,rtol=1e-12,atol=1e-12):
                raise AssertionError('state MAE mismatch')
        errors.append(calc)
    if phase=='final' and not np.array_equal(z['selected_policy'],z[selected]):raise AssertionError('final candidate changed')
    timing=np.load(case/'maturity_events.npz');horizon=int(timing['horizon_steps']);events=0
    for name in timing.files:
        if name=='horizon_steps':continue
        e=timing[name]
        if len(e):
            if len(np.unique(e[:,0]))!=len(e) or not np.array_equal(e[:,2],e[:,1]+horizon) or not (e[:,2]<=e[:,3]).all():
                raise AssertionError('duplicate or premature target update')
            if not np.isin(e[:,1],z['origins']).all() or not np.isin(e[:,3],z['origins']).all():raise AssertionError('invented event clocks')
        events+=len(e)
    diag=json.loads((case/'diagnostics.json').read_text());info=diag['baseline_receipt']['model_parameters']
    last_gate_origin=diag['baseline_receipt']['metadata']['final_gate_origin_range'][1]
    if last_gate_origin+horizon>int(z['origins'][0]):raise AssertionError('unmatured gate target')
    for key in ('feature_sha256','fit_index_sha256','sample_weight_sha256','rows','origins','features','parameters'):
        if info['residual'][key]!=info['direct'][key]:raise AssertionError(f'matched HGB mismatch: {key}')
    params=info['residual']['parameters']
    if params['max_iter']!=64 or params['max_leaf_nodes']!=3:raise AssertionError('strong HGB budget changed')
    if info['residual']['features']!=(19 if phase=='final' else 18):raise AssertionError('feature budget changed')
    expected=diag['baseline_receipt']['inputs']
    if expected['baseline_manifest_sha256']!=sha(ROOT/'config/frozen_files.json'):raise AssertionError('baseline manifest changed')
    cache=ART/'baseline_cache'/case.name/'forecasts.npz'
    if sha(cache)!=diag['baseline_receipt']['forecasts_sha256']:raise AssertionError('upstream forecast cache changed')
    wf=pd.read_csv(case/'weights.csv');cols=[x for x in wf.columns if x.startswith('weight_')]
    if not np.allclose(wf[cols].sum(axis=1),1.,rtol=0.,atol=1e-12) or (wf.weight_legacy_full<.2-1e-14).any():
        raise AssertionError('convex baseline floor failed')
    if any(not m['origin_updates_unique'] or not m['update_maturity_passed'] or m['future_target_uses']!=0 for m in diag['methods']):
        raise AssertionError('timing diagnostic failed')
    timing=diag['baseline_receipt']['metadata']['new_model_timing']
    return dict(domain=ck['domain'],seed=ck['seed'],test_origins=len(target),verified_methods=len(rows),verified_update_events=events,
                hgb_features=info['residual']['features'],hgb_iterations=params['max_iter'],hgb_leaves=params['max_leaf_nodes'],
                baseline_fit_seconds=diag['baseline_receipt']['baseline_fit_seconds'],
                selected_candidate_seconds=next(m['candidate_seconds'] for m in diag['methods'] if m['variant']==selected),
                residual_hgb_fit_seconds=timing['residual_fit_seconds'],residual_hgb_all_rows_prediction_seconds=timing['residual_prediction_seconds'],
                direct_hgb_fit_seconds=timing['direct_fit_seconds'],direct_hgb_all_rows_prediction_seconds=timing['direct_prediction_seconds'])


def run(phase):
    out=ART/phase;proto=json.loads((HERE/'protocol.json').read_text())
    reg=json.loads((ROOT/'config/v14_seed_registry.json').read_text())['marketforge_qtr_energy']
    select_path=HERE/'selected_parameters.json' if phase=='final' else out/'selection.json'
    selection=json.loads(select_path.read_text());selected=selection['selected_candidate']
    d=pd.read_csv(out/'per_seed.csv');s=pd.read_csv(out/'state_per_seed.csv')
    if sorted(d.seed.unique().tolist())!=sorted(reg[phase]):raise AssertionError('registered seed set incomplete')
    expected_domains=proto['external']['sites_reserved'] if phase=='final' else [f'tetouan_zone{i}' for i in proto['development_domains']]
    if sorted(d.domain.unique())!=sorted(expected_domains):raise AssertionError('registered domain set incomplete')
    if d.duplicated(['seed','domain','method']).any():raise AssertionError('duplicate statistical rows')
    if set(d.groupby(['seed','domain']).size())!={15 if phase=='final' else 14}:raise AssertionError('comparator family incomplete')
    checks=[verify_case(p,phase,selected) for p in sorted(out.glob('*_seed*')) if p.is_dir()]
    if len(checks)!=len(reg[phase])*len(expected_domains):raise AssertionError('case count mismatch')
    pd.DataFrame(checks).to_csv(out/'integrity_cases.csv',index=False)
    timing_cols=[k for k in checks[0] if k.endswith('_seconds')]
    pd.DataFrame(checks)[['seed','domain']+timing_cols].to_csv(out/'runtime_comparisons.csv',index=False)
    means=d.groupby(['seed','method']).primary_loss.mean().unstack('method')
    candidate='selected_policy' if phase=='final' else selected
    records=[];paired=[];guards=[]
    for reference in ('v11_input','residual_endpoint'):
        r=contrast(means[candidate],means[reference]);r.update(candidate=candidate,reference=reference)
        records.append(r)
        for seed in means.index:
            paired.append(dict(seed=int(seed),candidate=candidate,reference=reference,candidate_loss=float(means.loc[seed,candidate]),
                               reference_loss=float(means.loc[seed,reference]),difference=float(means.loc[seed,candidate]-means.loc[seed,reference]),
                               domains_averaged=len(expected_domains)))
        for name,table,groups,value in [('domain',d,['domain'],'primary_loss'),('domain_state',s,['domain','state'],'conditional_loss')]:
            p=table.groupby(groups+['method'])[value].mean().unstack('method')
            for ix,row in p.iterrows():
                domain=ix if isinstance(ix,str) else ix[0];state=None if isinstance(ix,str) else int(ix[1])
                harm=float(row[candidate]/row[reference]-1.)
                guards.append(dict(scope=name,domain=domain,state=state,candidate=candidate,reference=reference,
                                   candidate_loss=float(row[candidate]),reference_loss=float(row[reference]),harm_fraction=harm,passes=bool(harm<=.01)))
    adjusted=holm([r['paired_t_p'] for r in records])
    for r,p in zip(records,adjusted):
        r['holm_p']=float(p);r['holm_pass']=bool(p<.05)
        r['practical_threshold_fraction']=.005 if r['reference']=='v11_input' else -.001
        r['practical_pass']=bool(r['improvement_fraction']>=r['practical_threshold_fraction'])
    pd.DataFrame(records).to_csv(out/'primary_comparisons.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'primary_paired_seed_rows.csv',index=False)
    pd.DataFrame(guards).to_csv(out/'domain_state_harm.csv',index=False)
    preserved=baseline_preserved()
    frozen=(phase=='final')
    if frozen:
        lock=json.loads((HERE/'pre_final_lock.json').read_text())
        if any(sha(ROOT/name)!=digest for name,digest in lock['source_hashes'].items()):raise AssertionError('final scientific source changed')
        if not (out/'completion.json').exists():raise AssertionError('final run not completed')
    gates=dict(practical_vs_v11=records[0]['practical_pass'],raw_residual_harm=records[1]['practical_pass'],
               both_primary_holm=bool(all(r['holm_pass'] for r in records)),
               domain_state_harm=bool(all(g['passes'] for g in guards)),matched_direct_hgb=True,maturity_checks=True,
               fresh_external_population=frozen,source_protocol_locked=frozen)
    decision='PROMOTE' if all(gates.values()) else ('KEEP v11_input' if frozen else 'DEVELOPMENT ONLY; final promotion NOT VERIFIED')
    result=dict(project='MarketForge-QTR-Energy',phase=phase,selected_candidate=selected,decision=decision,gates=gates,
                failed_gates=[k for k,v in gates.items() if not v],independent_units=len(reg[phase]),
                unit='paired computational seed conditional on the fixed domains',domain_count=len(expected_domains),
                independent_new_households=len(expected_domains) if frozen else 0,
                cross_project_household_dependence=frozen,immutable_files_verified=preserved,
                verified_case_count=len(checks),verified_update_events=sum(c['verified_update_events'] for c in checks),
                original_v13_replay='NOT VERIFIED: original source unavailable',
                primary=records,maximum_registered_harm_fraction=max(g['harm_fraction'] for g in guards))
    dump(out/'independent_verification.json',result)
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',required=True,choices=['development','selection','final']);run(parser.parse_args().phase)
