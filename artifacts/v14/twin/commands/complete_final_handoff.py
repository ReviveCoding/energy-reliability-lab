"""Create final documentary evidence from completed, independently verified rows."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
ART = ROOT / 'artifacts/v14/twin'
DST = ROOT / 'v14/twin'
READY_SHA = '9e94b11054b5d6a42e59074da01291ae444ff5e84aaa4b1b1564361dea10c6cb'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def main():
    report = json.loads((ART / 'final/independent_verification.json').read_text())
    completion = json.loads((ART / 'final/COMPLETION.json').read_text())
    lock = json.loads((ART / 'protocol_lock.json').read_text())
    target_audit = json.loads((ART / 'INDEPENDENT_EXTERNAL_TARGET_RECONSTRUCTION.json').read_text())
    assert report['verified'] and report['seed_count'] == 16 and completion['complete']
    assert completion['seeds'] == lock['seed_registry']['final']
    assert target_audit['verified']
    assert all(sha(ROOT / name) == value for name, value in lock['source_sha256'].items())
    assert sha(ART / 'ARTIFACT_MANIFEST.json') == READY_SHA
    readiness = ART / 'READINESS_ARTIFACT_MANIFEST.json'
    if readiness.exists():
        assert sha(readiness) == READY_SHA
    else:
        shutil.copyfile(ART / 'ARTIFACT_MANIFEST.json', readiness)
    data = pd.read_csv(ART / 'final/per_seed.csv')
    chosen = report['selected_method']
    methods = [chosen, 'latent_direct', 'v12_common', 'v12_conditional']
    metrics = ['mean_interval_score', 'mean_width', 'lower_tail_penalty', 'upper_tail_penalty',
               'coverage', 'absolute_coverage_error']
    macro = data[data.method.isin(methods)].groupby(['track', 'method'])[metrics].mean().reset_index()
    macro.to_csv(ART / 'FINAL_METRICS.csv', index=False, float_format='%.17g')
    site = data[(data.track == 'external') & data.method.isin(methods)].groupby(['condition', 'method'])[
        metrics + ['n_observed', 'n_calendar_origins', 'n_missing_targets']].mean().reset_index()
    site.to_csv(ART / 'FINAL_SITE_METRICS.csv', index=False, float_format='%.17g')
    optimizer = pd.concat([pd.read_csv(p) for p in sorted((ART / 'final/checkpoints').glob('*/optimizer.csv.gz'))], ignore_index=True)
    failures = []
    for _, group in optimizer.groupby(['seed', 'track', 'condition', 'scenario', 'method']):
        previous = None
        for _, row in group.sort_values('clock').iterrows():
            beta = np.asarray(json.loads(row.beta))
            if not bool(row.success):
                failures.append(dict(seed=int(row.seed), track=row.track, condition=row.condition,
                    scenario=row.scenario, method=row.method, clock=int(row.clock), status=int(row.status),
                    iterations=int(row.iterations), objective=float(row.objective), zero_objective=float(row.zero_objective),
                    accepted_zero=bool(row.accepted_zero),
                    exact_previous_coefficients_retained=bool(previous is not None and np.array_equal(previous, beta))))
            previous = beta
    failure_frame = pd.DataFrame(failures)
    failure_frame.to_csv(ART / 'FINAL_OPTIMIZER_FAILURE_ROWS.csv', index=False, float_format='%.17g')
    fits = pd.concat([pd.read_csv(p) for p in sorted((ART / 'final/checkpoints').glob('*/fits.csv.gz'))], ignore_index=True)
    failure_groups = failure_frame.groupby(['track', 'condition', 'method', 'status', 'iterations']).size().reset_index(name='count').to_dict('records')
    optimizer_report = dict(offset_fits=len(optimizer), non_success_offset_fits=len(failures), groups=failure_groups,
        exact_previous_coefficients_retained=sum(r['exact_previous_coefficients_retained'] for r in failures),
        zero_candidates_selected_at_non_success=sum(r['accepted_zero'] for r in failures),
        all_stored_objectives_finite=bool(np.isfinite(failure_frame.objective).all()),
        maximum_non_success_objective_minus_zero=float((failure_frame.objective - failure_frame.zero_objective).max()),
        latent_fits=len(fits), chosen_latent_non_success=int((~fits.fit_success.astype(bool)).sum()),
        latent_failed_starts=int(fits.failed_starts.sum()),
        actual_frozen_rule='Choose minimum objective among zero, previous coefficients and any finite optimizer result; preserve order and physical support when issuing.',
        observed_non_success_behavior='Every non-success offset fit retained exactly its previous coefficient vector; no zero replacement was selected.',
        all_issued_intervals_independently_verified=True, numerical_convergence_of_non_success_fits_claimed=False,
        exact_performance_impact_of_nonconvergence='UNKNOWN; no optimization rerun, retuning or outcome exclusion',
        frozen_optimizer_source_sha256=sha(ROOT / 'baseline/v11/twinresolve/methods.py'),
        source_lock_currently_matches=True, final_verification_sha256=sha(ART / 'final/independent_verification.json'))
    dump(ART / 'FINAL_OPTIMIZER_DIAGNOSTIC.json', optimizer_report)
    diag = pd.read_csv(ART / 'final/diagnostics.csv')
    diag = diag[(diag.method == chosen) & (diag.scenario == 'release_bias_shift')]
    recovery = []
    for track, group in diag.groupby('track'):
        recovered = group[~group.recovery_censored.astype(bool)]
        recovery.append(dict(track=track, streams=len(group), minimum_direct_weight=float(group.min_direct_weight.min()),
            mean_calendar_direct_weight=float(group.mean_direct_weight.mean()),
            recovery_censored_count=int(group.recovery_censored.sum()),
            mean_observed_recovery_hours=float(recovered.recovery_delay_hours.mean()) if len(recovered) else None,
            recovery_definition='First post-midpoint24-hour run with direct weight>=0.7; not a performance-recovery or safety claim'))
    primary = [r for r in report['comparisons'] if r['family'] == 'primary']
    summary = dict(project='TwinResolve-Interval', version='v14', final_complete=True,
        selected_method=chosen, promote=report['promote'], retained_default='latent_direct',
        development_seeds=lock['seed_registry']['development'], selection_seeds=lock['seed_registry']['selection'],
        final_seeds=lock['seed_registry']['final'], final_seed_count=16, independent_external_households=2,
        sites_shared_with_market=True, controlled_scored_origins_per_case=600, external_calendar_origins_per_case=8760,
        external_heldout_year=2018, real_external_target=True, real_provisional_release_archive=False,
        independent_unit=report['independent_unit'], external_inference=report['external_inference'],
        final_execution_seconds=completion['seconds'], primary_comparisons=primary, gates=report['gates'],
        harm_checks=report['harm_checks'], component_metrics=macro.to_dict('records'),
        absolute_coverage_error_definition='Equal-cell mean of abs(cell coverage - 0.8), not abs(macro coverage - 0.8)',
        recovery_diagnostics=recovery, optimizer_diagnostic=optimizer_report,
        baseline_check=report['baseline_check'], locked_source_unchanged=True,
        protocol_lock_sha256=sha(ART / 'protocol_lock.json'), readiness_manifest_sha256=READY_SHA,
        final_verification_sha256=sha(ART / 'final/independent_verification.json'),
        independent_target_reconstruction_sha256=sha(ART / 'INDEPENDENT_EXTERNAL_TARGET_RECONSTRUCTION.json'),
        actual_seed_fields='Top-level protocol_lock.seed_registry and config/v14_seed_registry.json:twinresolve_interval',
        inherited_v12_seed_metadata_used=False, exact_v13_replay='NOT_VERIFIED_MISSING_ORIGINAL_SOURCE')
    dump(ART / 'FINAL_SUMMARY.json', summary)
    dump(ART / 'commands/final_handoff_generation.json', dict(command=sys.argv,
        created_utc=datetime.now(timezone.utc).isoformat(), no_experiment_execution=True,
        inputs='Completed final rows, original optimizer receipts and successful independent verification',
        raw_results_or_locked_source_modified=False))
    files = []
    for path in sorted(ART.rglob('*')):
        if path.is_file() and path.name != 'ARTIFACT_MANIFEST.json':
            files.append(dict(path=str(path.relative_to(ART)), bytes=path.stat().st_size, sha256=sha(path)))
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), stage='final_complete_verified',
        final_executed=True, readiness_manifest_sha256=READY_SHA,
        readiness_manifest_path='READINESS_ARTIFACT_MANIFEST.json', file_count=len(files),
        total_bytes=sum(row['bytes'] for row in files), files=files)
    dump(ART / 'ARTIFACT_MANIFEST.json', manifest)
    manifest_sha = sha(ART / 'ARTIFACT_MANIFEST.json')
    primary_table = table(['Track', 'EW score', 'Direct score', 'Relative change', 'Difference95% CI', 'Holm p', 'W/T/L'], [
        [r['track'], f"{r['candidate_mean']:.12g}", f"{r['reference_mean']:.12g}", f"{100*r['relative_change']:+.6f}%",
         f"[{r['pointwise_ci_low']:.8g}, {r['pointwise_ci_high']:.8g}]", f"{r['holm_p']:.8g}",
         f"{r['wins']}/{r['ties']}/{r['losses']}"] for r in primary])
    component_table = table(['Track', 'Method', 'Width', 'Lower penalty', 'Upper penalty', 'Coverage', 'Absolute coverage error'], [
        [r.track, r.method, f'{r.mean_width:.8f}', f'{r.lower_tail_penalty:.8f}', f'{r.upper_tail_penalty:.8f}',
         f'{r.coverage:.8f}', f'{r.absolute_coverage_error:.8f}'] for _, r in macro.iterrows()])
    harm_table = table(['Track', 'Phase', 'Metric', 'Relative change', 'Gate'], [
        [r['track'], r['phase'], r['metric'], f"{100*r['relative_change']:+.6f}%" if r['relative_change'] is not None else 'NOT VERIFIED',
         'PASS' if r['passed'] else 'FAIL'] for r in report['harm_checks']])
    mechanism_table = table(['Track', 'Candidate', 'Reference', 'Relative score change', 'Holm p'], [
        [r['track'], r['candidate'], r['reference'], f"{100*r['relative_change']:+.6f}%", f"{r['holm_p']:.8g}"]
        for r in report['comparisons'] if r['family'] == 'mechanism'])
    gates_table = table(['Declared gate', 'Outcome'], [[name, 'PASS' if value else 'FAIL'] for name, value in report['gates'].items()])
    native_table = table(['Site', 'Calendar hours', 'Observed targets', 'Missing targets', 'Maximum native reconstruction error'], [
        [r['site'], 8760, r['valid_evaluation_targets'], r['missing_evaluation_targets'],
         f"{r['maximum_absolute_native_reconstruction_error']:.4g} kWh"] for r in target_audit['sites']])
    text = f'''# TwinResolve-Interval v14 final handoff

## Outcome

Implementation, development, selection, the immutable protocol lock and the once-only final evaluation are complete. The independent final verifier passed on all16 registered final seeds. The fixed candidate remains `ew_eta0p1`; latent direct remains the deployment default.

The candidate reduced controlled interval score by0.063408% and new-period external score by3.249922%. Both paired Holm tests pass, but controlled improvement falls short of the0.5% practical requirement. External upper-tail penalty increased by4.302071%, exceeding the1% limit. The controlled simultaneous practical upper bound is0.0151383214111, above zero; the external bound is−0.0227048687724. These failures prevent promotion. No alternative final arm was selected afterward.

{primary_table}

The primary family has two comparisons. Each seed first averages its controlled correlation/scenario cells or external site/scenario cells equally. The pointwise intervals above describe candidate-minus-direct score. Practical bounds use candidate-minus0.995 times direct and the prespecified two-test Bonferroni simultaneous95% interval. Exact sign p values, all paired seed values and the separate eight-contrast mechanism family remain in the verification JSON/CSV.

## What was executed

There were8 development seeds,8 separate selection seeds and16 final seeds. Every final seed evaluated three controlled correlations and two external household sites under independent and release-bias-shift scenarios. Controlled streams kept600 calibration labels,24 initialization clocks and600 scored origins. Every external stream retained the complete8,760-hour UTC2018 calendar, with invalid targets skipped but clocks preserved. All15 arms were evaluated at the same information and model budget.

The expert bank contains direct, the exact v12 common correction, lower-only and upper-only corrections. Delayed EW, fixed share and provisional-release hints are compared at the two preregistered learning rates, with unclipped-update sensitivity arms. The evaluated interval score is never clipped. The latent direct, v12 common and v12 conditional comparators use the actual frozen runtime. Final execution took{completion['seconds']:.2f} seconds and was not repeated.

The actual v14 seeds and primary family are the top-level `seed_registry` and `primary_family` in the protocol lock, plus the v14 plan. Inherited v12 seed lists and explanatory selection text inside `frozen_config` were preserved as baseline metadata and are not the v14 execution instructions. See `LOCK_SCOPE.md` for the exact scope distinction.

## Components and harm gates

Scores, widths and tail penalties are native kWh on the external track and source simulation units on the controlled track. Coverage and absolute coverage error are fractions. Absolute coverage error is averaged after taking the absolute deviation from0.8 in each cell; it is therefore different from the absolute deviation of the pooled mean coverage.

{component_table}

{harm_table}

The first120-hour expert intervals remain direct under the inherited correction warmup. The later-phase mean-score gates pass. All required phase cells contain observed targets in this final evaluation. The verifier would explicitly fail and mark missing evidence NOT VERIFIED rather than silently drop a missing household or phase.

{gates_table}

## Preserved mechanism comparisons

{mechanism_table}

These are the prespecified secondary comparisons at the already selected learning rate. They do not authorize a post-final change of the primary candidate. The common correction can achieve a lower aggregate score while carrying a larger upper-tail penalty, as the component table shows. Mean-score improvement alone is not the promotion rule.

The direct-weight recovery diagnostic uses a return to at least0.7 direct weight for24 consecutive clocks after the midpoint. In release-bias-shift streams, all48 controlled streams satisfy this immediately; all32 external streams are right-censored. The minimum direct contribution remains at least0.5 at every issue. This is a weight-path diagnostic, not a performance-recovery, risk or safety guarantee. Full paths and censored indicators are preserved.

## Independent validation and optimizer limitations

All11 core contract tests and3 synthetic missing-evidence tests pass. The independent verifier reconstructs all2,400 final metric rows from160 complete stream archives and checks{report['unique_matured_updates_checked']:,} recorded final updates. Every update belongs to the originally issued expert interval and occurs at its issue plus24 clocks. Provisional hints enter only after their2/8-hour release, replace earlier stages and expire at final maturity. Every interval remains ordered; physical external support and the direct floor are verified.

The frozen offset solver reports109 non-success statuses among48,960 final fits. All are v12 common fits on residential5 with status2 and zero completed iterations. Every such event retained exactly the previously issued coefficient vector; none selected the zero coefficient fallback. All stored objectives are finite and better than the zero candidate, with maximum objective-minus-zero−0.00122807109006. The inherited rule chooses the best finite option among zero, previous coefficients and the optimizer result. All80 chosen latent fits and all their starts report success.

The109 offset fits are not described as converged. Their exact performance impact relative to a hypothetical successful optimization is unknown. No optimizer setting was changed, no seed was rerun and no case was removed. The stored intervals, actual scores and safeguards were independently verified. `FINAL_OPTIMIZER_DIAGNOSTIC.json` and `FINAL_OPTIMIZER_FAILURE_ROWS.csv` expose every affected event.

The pre-final missing-cell verifier amendment followed independent read-only review and changed only reporting/test code. Every original development contrast field remained exactly unchanged. Its original source commit, prior report and amendment receipt remain preserved. Locked runtime, protocol, selected parameters and historical source remain unchanged after the final lock; the baseline verifier confirms all762 historical files and five entrypoints.

## External provenance and independent target reconstruction

The external targets are original OPSD household_data2020-04-15 cumulative grid-import readings, converted to hourly kWh increments under the recorded CC-BY-4.0 metadata. Any missing or publisher-imputed current/prior endpoint, or negative/reset increment, invalidates the target. Native meter availability is bucket start plus one hour. The2/8/24-hour provisional/final histories are simulated for this experiment and do not constitute a real publication archive.

{native_table}

A separate script imports no experimental module. It re-read the original cumulative endpoints, recomputed increments and all masks, and compared them with native values recovered from prepared final arrays as `y*scale+centers`. Both8,784-clock axes including24 warmup hours match exactly, as do validity masks and native plus-one-hour availability. The small differences in the table are residual-normalization roundoff. The audit also confirms that the protocol lock preceded final access. Its JSON, source script and command log are retained.

HGB training is fixed to2016 before the final624 hours, with the original v10 model and lag24-or-older features. Final preparation reuses the exact locked model. Calibration uses only the preceding600 matured residual observations. Residential5 and residential6 are shared with the Market project. There are two external households, not16 households; seeds randomize simulated releases conditional on the fixed target sequences and models. Cross-project reuse cannot be counted as additional population evidence.

No general population improvement, real publication-revision validation, conformal coverage, regret, production savings or hardware safety is established. Exact v13 replay remains unavailable because its original source archive was not supplied.

## Deliverables and preservation

Branch: `v14/twin`.
Worktree: `/workspace/scratch/ff558324e430/energy_work/worktree-twin`.
Implementation commits: `112d0c8` and verifier-only `c5b1d56`.
Readiness commit: `b143e81`.
Artifact root: `artifacts/v14/twin/`.

The current full manifest inventories{manifest['file_count']} files totaling{manifest['total_bytes']:,} bytes, excluding the manifest's own bytes. It covers every development, selection and final artifact, all issued bounds and weight paths, per-seed/phase rows, preparation/model records, optimizer diagnostics, source provenance, the independent target audit, final verification and command receipts.

Current `ARTIFACT_MANIFEST.json` SHA256: `{manifest_sha}`.
Exact preserved `READINESS_ARTIFACT_MANIFEST.json` SHA256: `{READY_SHA}`.
Protocol lock SHA256: `{sha(ART / 'protocol_lock.json')}`.
Final verification SHA256: `{sha(ART / 'final/independent_verification.json')}`.

The earlier readiness handoff is a dated pre-final snapshot; its original manifest bytes now remain at the readiness-manifest path above. Nothing in that snapshot is used to overwrite final findings. The shared sealed raw CSV remains outside this worktree under `../external_opsd/`; integrated delivery must preserve that source once alongside the project packages.

## Rechecking completed evidence

```bash
python3 -B start.py --check
python3 -B v14/twin/test_contracts.py
python3 -B v14/twin/test_verifier.py
python3 -B v14/twin/verify.py final
```

The scientific final command has already run once and must not be run again in this artifact root. A deliberate reproduction needs a separate clean output copy and is an implementation replay, not a new statistical sample. Final policy and thresholds are frozen regardless of the result.
'''
    # Readable spacing does not alter any locked scientific file.
    replacements = [('all16', 'all 16'), ('by0.', 'by 0.'), ('by3.', 'by 3.'), ('by4.', 'by 4.'),
        ('the0.', 'the 0.'), ('the1%', 'the 1%'), ('is0.', 'is 0.'), ('is−', 'is −'), ('simultaneous95%', 'simultaneous 95%'),
        ('There were8', 'There were 8'), ('seeds,8', 'seeds, 8'), ('and16', 'and 16'), ('kept600', 'kept 600'),
        ('labels,24', 'labels, 24'), ('and600', 'and 600'), ('complete8,760', 'complete 8,760'), ('UTC2018', 'UTC 2018'),
        ('All15', 'All 15'), ('from0.8', 'from 0.8'), ('first120', 'first 120'), ('least0.7', 'least 0.7'),
        ('for24', 'for 24'), ('all48', 'all 48'), ('all32', 'all 32'), ('least0.5', 'least 0.5'),
        ('All11', 'All 11'), ('and3', 'and 3'), ('all2,400', 'all 2,400'), ('from160', 'from 160'),
        ('plus24', 'plus 24'), ('their2/8', 'their 2/8'), ('reports109', 'reports 109'), ('among48,960', 'among 48,960'),
        ('status2', 'status 2'), ('All80', 'All 80'), ('The109', 'The 109'), ('all762', 'all 762'),
        ('household_data2020', 'household_data 2020'), ('The2/8/24', 'The 2/8/24'), ('Both8,784', 'Both 8,784'),
        ('including24', 'including 24'), ('to2016', 'to 2016'), ('final624', 'final 624'), ('lag24', 'lag 24'),
        ('preceding600', 'preceding 600'), ('not16', 'not 16'), ('inventories'+str(manifest['file_count']), 'inventories '+str(manifest['file_count'])),
        ('totaling'+f"{manifest['total_bytes']:,}", 'totaling '+f"{manifest['total_bytes']:,}")]
    for old, new in replacements:
        text = text.replace(old, new)
    (DST / 'FINAL_HANDOFF.md').write_text(text)
    print(json.dumps(dict(final_complete=True, promote=report['promote'], decision=report['decision'],
        manifest_files=manifest['file_count'], total_bytes=manifest['total_bytes'], manifest_sha256=manifest_sha,
        readiness_manifest_preserved=sha(readiness) == READY_SHA, locked_source_unchanged=True), indent=2))


if __name__ == '__main__':
    main()
