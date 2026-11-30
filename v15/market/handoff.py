"""Generate unlocked handoff documents and a complete artifact inventory."""
from __future__ import annotations
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import subprocess
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ART = ROOT/'artifacts/v15/market'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def make_handoff(phase):
    report = json.loads((ART/phase/'independent_verification.json').read_text())
    if not report['verification_passed']:
        raise RuntimeError('independent verification is incomplete')
    selected = json.loads((HERE/'selected_parameters.json').read_text())
    locked = json.loads((HERE/'pre_final_lock.json').read_text()) if (HERE/'pre_final_lock.json').exists() else None
    final = phase == 'final'
    tag = 'FINAL' if final else 'PRE_FINAL'
    summary = dict(project='MarketForge-QTR-Energy', version='v15', branch='v15/market',
        phase=phase, created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        report=report, selected_candidate=selected['selected_candidate'],
        selection_practical_eligible=selected['all_practical_development_gates_passed'],
        source_commit=locked['git_commit'] if locked else subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        pre_final_lock_sha256=sha(HERE/'pre_final_lock.json') if locked else None,
        final_run_completed=final, final_parameters_retuned=False,
        n_households=2, seed_count=report['conditional_seed_count'],
        estimand='equal-site mean native kWh next-hour MAE per computational seed',
        population_scope='residential3/4 past-fitted temporal holdout; same population as Twin',
        old_versions_changed=False,
        limitations=['two convenience households, not 24 independent households',
                    'development and selection share permitted2016H2 targets with disjoint seeds',
                    'counterfactual four-view availability experiment, not real provider outage history',
                    'matched HGB representation budget, not one-model total ensemble capacity',
                    'no new regret, coverage, risk certificate or operational savings claim',
                    'exact v13 replay remains NOT VERIFIED'])
    dump(ART/(tag+'_SUMMARY.json'), summary)
    d = pd.read_csv(ART/phase/'per_seed.csv')
    method_means = d[d.track == 'external'].groupby('method').primary_loss.mean()
    comparisons = pd.DataFrame(report['contrasts'])
    lines = [f'# MarketForge-QTR-Energy v15 {tag.lower()} handoff', '',
        f'Branch: v15/market. Scientific source commit: {summary["source_commit"]}.', '',
        f'Selected candidate: {selected["selected_candidate"]}.',
        f'Decision: {report["decision"]}. This is '+('the once-only final result.' if final else 'a pre-final selection diagnostic, not a final promotion claim.'), '',
        '## Scope and validity', '',
        f'{report["conditional_seed_count"]} computational seeds conditional on two fixed households. '
        'External loss is kWh per next-hour observed increment; four availability paths share each target. '
        'Residential3/4 are newly introduced populations with household-specific past fitting. '
        'Final2017H1 is a temporal holdout, not zero-shot household prediction. '
        'Market and Twin share the same households.', '',
        'Cumulative endpoints with publisher interpolation, missing values or resets are excluded. '
        'Original UTC clocks are retained. Only inputs are causally filled. '
        'Availability paths are imposed experiments; path-weighted feedback is a fixed four-view study.', '',
        'The direct/residual HGB comparison uses identical features, fit rows, weights, 3 leaves and64 iterations. '
        'The full expert system is not capacity-equivalent to one HGB. The frozen v14 selected method and all strong original comparators remain.', '',
        '## Primary paired comparisons', '',
        '| Reference | Candidate mean | Reference mean | Difference |95% CI | Holm p | W/T/L |',
        '|---|---:|---:|---:|---|---:|---|']
    for row in report['contrasts']:
        lines.append(f'| {row["reference"]} | {row["candidate_mean"]:.10f} | {row["reference_mean"]:.10f} | '
                     f'{row["mean_difference"]:.10f} | [{row["ci95_low"]:.10f}, {row["ci95_high"]:.10f}] | '
                     f'{row["holm_p"]:.8g} | {row["wins"]}/{row["ties"]}/{row["losses"]} |')
    lines += ['', '## Gates', ''] + [f'- {key}: {value}' for key, value in report['gates'].items()]
    lines += ['', '## All external method means', '', '| Method | Native MAE, kWh |', '|---|---:|']
    lines += [f'| {name} | {value:.10f} |' for name, value in method_means.items()]
    lines += ['', '## Evidence and commands', '',
        f'Phase evidence: artifacts/v15/market/{phase}/per_seed.csv, state_per_seed.csv, primary_comparisons.csv, '
        'paired_primary_rows.csv, harm_checks.csv, runtime_comparisons.csv and independent_verification.json. '
        'Each case retains forecasts, original targets/clocks, issued expert values/weights, maturity events, '
        'baseline capacity receipts and file hashes. ARTIFACT_MANIFEST.json covers every saved artifact and project source.', '',
        'Reproduce in a separate copy, preserving delivered artifacts:', '',
        '```text', 'python -B -m unittest discover -s v15/market -p "test_*.py" -v',
        'python -B v15/market/run.py --phase development',
        'python -B v15/market/run.py --phase selection',
        'python -B v15/market/verify.py --phase development',
        'python -B v15/market/verify.py --phase selection',
        'python -B v15/market/run.py --seal',
        'python -B v15/market/run.py --phase final --confirm-locked-final',
        'python -B v15/market/verify.py --phase final', '```', '',
        'Final execution requires root readiness review and creates an exclusive receipt. Completed final experiments cannot be rerun. '
        'The verifier reconstructs saved predictions and paired statistics independently of the experiment runtime but writes derived audit files.', '',
        '## Limitations', ''] + [f'- {item}.' for item in summary['limitations']]
    (ART/(tag+'_HANDOFF.md')).write_text('\n'.join(lines)+'\n')
    if final:
        claims = ['# MarketForge-QTR-Energy v15 final claims', '',
            '## Supported', '',
            '- Source, data, seed and dependency locks and independent saved-output verification passed.',
            '- Matched direct/residual HGB controls and frozen v14 selected comparator were retained.',
            f'- The registered decision is {report["decision"]}.', '', '## Rejected or not established', '']
        claims += [f'- Promotion gate {key} did not pass.' for key, value in report['gates'].items() if not value]
        claims += ['', '## NOT VERIFIED', '']+[f'- {item}.' for item in summary['limitations']]
        (ART/'CLAIMS_FINAL.md').write_text('\n'.join(claims)+'\n')
    paths = sorted(p for p in ART.rglob('*') if p.is_file() and p.name != 'ARTIFACT_MANIFEST.json')
    paths += sorted(p for p in HERE.iterdir() if p.is_file())
    paths += [ROOT/'plans/v15-market-time-aware-direct.md', ROOT/'config/v15_seed_registry.json',
              ROOT/'config/v15_external_contract.json', ROOT/'config/v15_external_eligibility.json',
              ROOT/'config/frozen_files.json', ROOT/'config/v15_prior_evidence_snapshot.json',
              ROOT/'baseline/v12/requirements_v12.txt']
    unique = sorted(set(paths))
    entries = [dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=sha(p),
                    role='raw_or_derived_evidence' if ART in p.parents else 'source_or_protocol') for p in unique]
    manifest = dict(project='MarketForge-QTR-Energy', version='v15', phase=phase,
                    source_commit=summary['source_commit'], environment=locked['environment'] if locked else None,
                    seed_scope=dict(development=12, selection=12, final=24, independent_households=2),
                    created_utc=summary['created_utc'], final_command='python -B v15/market/run.py --phase final --confirm-locked-final',
                    total_files=len(entries), total_bytes=sum(r['bytes'] for r in entries), files=entries)
    dump(ART/'ARTIFACT_MANIFEST.json', manifest)
    print(json.dumps(dict(handoff=str(ART/(tag+'_HANDOFF.md')), manifest_sha256=sha(ART/'ARTIFACT_MANIFEST.json'),
                         files=len(entries), total_bytes=manifest['total_bytes'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['selection', 'final'], required=True)
    make_handoff(parser.parse_args().phase)
