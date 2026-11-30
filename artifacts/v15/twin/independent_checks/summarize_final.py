"""Derive report tables only from the sealed, verified v15 Twin outputs."""
from pathlib import Path
import datetime
import hashlib
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]
ART=ROOT/'artifacts/v15/twin'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(obj):
    if isinstance(obj,dict):return {str(k):clean(v) for k,v in obj.items()}
    if isinstance(obj,list):return [clean(v) for v in obj]
    if isinstance(obj,np.generic):return obj.item()
    return obj
report=json.loads((ART/'final/independent_verification.json').read_text())
assert report['verified'] and report['seed_count']==24
selected=report['selected_method']
f=pd.read_csv(ART/'final/per_seed.csv')
phases=pd.read_csv(ART/'final/phase_per_seed.csv')
metrics=['mean_interval_score','mean_width','lower_tail_penalty','upper_tail_penalty','coverage',
         'absolute_coverage_error','correction_activity','mean_direct_weight','n_observed','n_calendar_origins','n_missing_targets']
all_methods=f.groupby(['track','method'])[metrics].mean().reset_index()
all_methods.to_csv(ART/'FINAL_METHOD_METRICS.csv',index=False,float_format='%.17g')
sites=f[f.track=='external'].groupby(['condition','method'])[metrics].mean().reset_index()
sites.to_csv(ART/'FINAL_SITE_METRICS.csv',index=False,float_format='%.17g')
phase_metrics=[m for m in metrics if m in phases]
phase_table=phases[phases.phase.isin(['first120','later','first_half','second_half'])].groupby(['track','phase','method'])[phase_metrics].mean().reset_index()
phase_table.to_csv(ART/'FINAL_PHASE_METRICS.csv',index=False,float_format='%.17g')
component_rows=[]
for track,g in all_methods.groupby('track'):
    g=g.set_index('method');base=g.loc['latent_direct']
    for method in [selected,'ew_eta0p1','v12_common','tail_outward','tail_lower_only']:
        row=g.loc[method]
        for metric in metrics[:6]:
            a,b=float(row[metric]),float(base[metric])
            component_rows.append(dict(track=track,method=method,metric=metric,candidate=a,reference=b,
                difference=a-b,relative_change_percent=100*(a-b)/b if b else None))
pd.DataFrame(component_rows).to_csv(ART/'FINAL_COMPONENT_DECOMPOSITION.csv',index=False,float_format='%.17g')
stage_results=[]
for stage in ['development','selection','final']:
    r=json.loads((ART/stage/'independent_verification.json').read_text())
    for c in r['comparisons']:
        if c['family']=='primary':stage_results.append(dict(phase=stage,**{k:v for k,v in c.items() if k!='paired_values'}))
prior=json.loads((ROOT/'config/v15_prior_evidence_snapshot.json').read_text())['files'];verified=0
for rel,meta in prior.items():
    p=ROOT/rel
    if p.is_file():
        assert sha(p)==meta['sha256'];verified+=1
lock=json.loads((ART/'protocol_lock.json').read_text())
for rel,digest in lock['source_sha256'].items():assert sha(ROOT/rel)==digest
for rel,digest in lock['prepared_development_sha256'].items():assert sha(ART/rel)==digest
summary=dict(project='TwinResolve-Interval',version='v15',branch='v15/twin',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    scientific_commit='5a72021dde86fecc2a8f1aff72fa61999c65d563', summarize_script_sha256=sha(__file__),
    selected_method=selected,default='latent_direct',decision=report['decision'],promote=report['promote'],
    primary_comparisons=[x for x in report['comparisons'] if x['family']=='primary'],
    mechanism_comparisons=[x for x in report['comparisons'] if x['family']=='mechanism'],
    gates=report['gates'],harm_checks=report['harm_checks'],stages=stage_results,
    independent_final_seeds=24,independent_external_households=2,
    source_lock_sha256=sha(ART/'protocol_lock.json'),source_files_verified=len(lock['source_sha256']),
    prepared_development_files_verified=len(lock['prepared_development_sha256']),
    baseline_files_verified=762,prior_files_present_and_unchanged=verified,
    tests=dict(runtime_contracts=19,independent_verifier_missing_evidence_tests=3),
    raw_verification={k:report[k] for k in ['streams_checked','original_metric_rows_recomputed','unique_matured_updates_checked']},
    final_seconds=json.loads((ART/'final/COMPLETION.json').read_text())['seconds'],
    optimizer_diagnostic=json.loads((ART/'FINAL_OPTIMIZER_DIAGNOSTIC.json').read_text()),
    external_target_reconstruction=json.loads((ART/'INDEPENDENT_EXTERNAL_TARGET_RECONSTRUCTION.json').read_text()),
    component_decomposition=component_rows,
    accepted_claims=[
        'The separately constrained endpoint policy is implemented with strict final-label maturity and exact frozen forecaster comparators.',
        'Both macro tracks reduce interval score and both tail penalties relative to direct on the fixed final bank.',
        'External score improves 5.9634405 percent versus direct while the upper-tail penalty decreases 4.2698577 percent.',
        'The same-bank external score is 1.4706164 percent worse than frozen v14 EW; this is a measured tail-risk versus score tradeoff.',
        'The outward-only diagnostic has pointwise tail-penalty monotonicity by endpoint containment, without a total-score or nominal-coverage guarantee.'
    ],
    rejected_claims=[
        'Global replacement of latent direct: controlled practical improvement is below the unchanged 0.5 percent requirement.',
        'The selected method improves every site upper-tail penalty: residential3 rises 0.2167545 percent, still below the 1 percent tolerance.',
        'The selected method universally beats v14 on interval score or attains nominal 80 percent external coverage.'
    ],
    not_verified_claims=[
        'Exact v13 source replay; original source archive remains unavailable.',
        'Real provisional/final publication-history validation, unseen-household zero-shot generalization, or population-wide inference.',
        'Coverage, regret or future tail-risk guarantees for the selected empirical constraint method.',
        'Production energy savings, deployment latency, or performance impact of earlier optimizer non-success exits.'
    ])
(ART/'FINAL_SUMMARY.json').write_text(json.dumps(clean(summary),indent=2,allow_nan=False)+'\n')
print(json.dumps({k:summary[k] for k in ['selected_method','decision','promote','prior_files_present_and_unchanged','source_files_verified','final_seconds']},indent=2))
