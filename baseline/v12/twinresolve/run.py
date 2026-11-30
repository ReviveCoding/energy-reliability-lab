import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from methods import ROOT, oldcore, olddata, future9, v4, compute_case, metrics
sys.path.insert(0, str(ROOT / 'v11/integration'))
from stats import contrast, holm

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scientific_hashes():
    paths = [HERE / f for f in ('methods.py', 'run.py', 'protocol.json')]
    paths += [ROOT / 'v11/twinresolve/methods.py', ROOT / 'v11/integration/stats.py']
    for directory in ('v10/twinresolve', 'v9/twinresolve', 'v8/twinresolve'):
        paths += sorted((ROOT / directory).glob('*.py'))
    for directory in ('v10/twinresolve/prepared_development', 'v10/twinresolve/prepared_final'):
        paths += sorted(p for p in (ROOT / directory).iterdir() if p.is_file())
    if (HERE / 'selected_parameters.json').exists():
        paths.append(HERE / 'selected_parameters.json')
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def cases(seed, cfg, development):
    for rho in cfg['rhos']:
        c = dict(cfg)
        c['controlled_test_n'] += cfg['warmup_origins']
        cal, y, _ = future9.controlled_data(seed, rho, c)
        yield dict(track='controlled', condition=f'rho_{rho:g}', cal=cal, y=y, scale=1., centers=None)
    key = 'prepared_development' if development else 'prepared_final'
    for case in olddata.load_tracks(ROOT / cfg[key]):
        case['track'] = 'development_external' if development else 'external'
        yield case


def worker(seed, development, out, cfg, selected):
    start = time.perf_counter()
    ck = out / 'checkpoints' / f'seed{seed}'
    ck.mkdir(parents=True, exist_ok=False)
    mults = cfg['development_gate_multipliers'] if development else [selected['common_gate_multiplier']]
    rows, phases, optim, fits, gates = [], [], [], [], []
    for did, case in enumerate(cases(seed, cfg, development)):
        cal, y, scale, centers = (case[k] for k in ('cal', 'y', 'scale', 'centers'))
        params = {}
        for name, fun in [('latent', lambda x: oldcore.fit_latent(x, cfg['latent_maxiter'])), ('ar1', oldcore.fit_ar1)]:
            params[name], fit = fun(cal)
            fits.append(dict(seed=seed, condition=case['condition'], role=name, **fit))
        for scenario in cfg['scenarios']:
            cr, releases = v4.make_releases(cal, y, seed + cfg['revision_rng_offset'] + did * 10000, cfg, 'independent')
            if scenario == 'release_bias_shift':
                releases[cfg['warmup_origins'] + (len(y) - cfg['warmup_origins']) // 2:] += cfg['release_bias']
            bounds, pred, diag, fitlogs, glogs, weights = compute_case(cal, y, scale, centers, releases, cr, cfg, mults, params)
            keys = dict(seed=seed, track=case['track'], condition=case['condition'], scenario=scenario)
            warm = cfg['warmup_origins']
            yy = y[warm:]
            cc = None if centers is None else centers[warm:]
            for method, q in bounds.items():
                q = q[warm:]
                w = weights.get(method, np.zeros(len(y)))[warm:]
                rows.append(keys | dict(method=method, active_fraction=float(np.mean(w > 0)), mean_strength=float(w.mean()),
                    **metrics(yy, q, cfg['alpha'], scale, cc)))
                windows = [(f'block_{lo}_{lo + 120}', lo, min(lo + 120, len(yy))) for lo in range(0, len(yy), 120)]
                windows += [('first_half', 0, len(yy) // 2), ('second_half', len(yy) // 2, len(yy))]
                for phase, lo, hi in windows:
                    phases.append(keys | dict(method=method, phase=phase,
                        **metrics(yy[lo:hi], q[lo:hi], cfg['alpha'], scale, None if cc is None else cc[lo:hi])))
            optim.extend(keys | row for row in diag)
            gates.extend(keys | row for row in glogs)
            fits.extend(dict(seed=seed, condition=case['condition'], role='historical_split', **row) for row in fitlogs)
            np.savez_compressed(ck / (case['condition'] + '__' + scenario + '.npz'),
                y=y, scale=np.asarray(scale), centers=np.zeros(len(y)) if centers is None else centers,
                physical_support=np.asarray(centers is not None), dist_latent=pred['latent'],
                **bounds, **{'weight_' + k: v for k, v in weights.items()})
    for fn, items in [('per_seed.csv', rows), ('phase_per_seed.csv', phases), ('optimizer.csv', optim),
                      ('distribution_fits.csv', fits), ('gate_decisions.csv', gates)]:
        pd.DataFrame(items).to_csv(ck / fn, index=False)
    result = dict(seed=seed, seconds=time.perf_counter() - start, metric_rows=len(rows),
                  optimizer_failures=sum(not row['success'] for row in optim), gate_decisions=len(gates))
    (ck / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def concat_results(out):
    for fn in ('per_seed.csv', 'phase_per_seed.csv', 'optimizer.csv', 'distribution_fits.csv', 'gate_decisions.csv'):
        pd.concat([pd.read_csv(p, keep_default_na=False) for p in sorted((out / 'checkpoints').glob('*/' + fn))],
                  ignore_index=True).to_csv(out / fn, index=False)


def choose(out, cfg):
    d = pd.read_csv(out / 'per_seed.csv')
    p = d.pivot(index=['seed', 'track', 'condition', 'scenario'], columns='method', values='mean_interval_score')
    phases = pd.read_csv(out / 'phase_per_seed.csv')
    phases = phases[phases.phase.str.startswith('block_')]
    e = phases.pivot(index=['seed', 'track', 'condition', 'scenario', 'phase'], columns='method', values='mean_interval_score')
    scores = []
    candidates = ['latent_direct'] + [m for m in p.columns if m.startswith('guard_')]
    for method in candidates:
        ratios = (p[method] / p.latent_direct).groupby('track').mean()
        blocks = (e[method] / e.latent_direct).groupby(['track', 'phase']).mean()
        scores.append(dict(method=method, objective=float(ratios.mean()), max_track_ratio=float(ratios.max()),
            max_phase_ratio=float(blocks.max()), eligible=bool(ratios.max() <= 1.0 + 1e-12 and blocks.max() <= 1.02)))
    global_candidates = [r for r in scores if r['method'].startswith('guard_global_') and r['eligible']]
    if global_candidates:
        chosen_global = min(global_candidates, key=lambda r: (r['objective'], r['method']))['method']
        c = float(chosen_global.split('_c')[-1].replace('p', '.'))
    else:
        c = 1.0
        chosen_global = 'guard_global_c1p0'
    chosen_cond = 'guard_conditional_c' + str(c).replace('.', 'p')
    eligible = [r for r in scores if r['method'] in ('latent_direct', chosen_global, chosen_cond) and r['eligible']]
    best = min(eligible, key=lambda r: (round(r['objective'], 14), 0 if r['method'] == 'latent_direct' else 1))['method']
    result = dict(selected_method=best, common_gate_multiplier=c, guard_global=chosen_global, guard_conditional=chosen_cond,
                  scores=scores, development_results_sha256=sha(out / 'per_seed.csv'), selection_rule=cfg['selection'])
    (HERE / 'selected_parameters.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def summarize_final(out, cfg, selected):
    d = pd.read_csv(out / 'per_seed.csv')
    mapping = {'selected': selected['selected_method'], 'guard_global': selected['guard_global'],
               'guard_conditional': selected['guard_conditional']}
    rows = []
    for track, g in d.groupby('track'):
        for lhs, rhs in cfg['primary_pairs']:
            a, b = mapping.get(lhs, lhs), mapping.get(rhs, rhs)
            aa = g[g.method == a].groupby('seed').mean_interval_score.mean()
            bb = g[g.method == b].groupby('seed').mean_interval_score.mean()
            row = contrast(aa, bb, a, b, track, 'TwinResolve-Interval:' + track + '_5', 5, cfg['practical_fraction'])
            row.update(project='TwinResolve-Interval', contrast_id=lhs + '_vs_' + rhs + '__' + track,
                       metric='native_interval_score', declared_candidate=lhs, declared_reference=rhs)
            rows.append(row)
    primary = holm(rows)
    primary.to_csv(out / 'primary_comparisons.csv', index=False)
    d.groupby(['track', 'condition', 'scenario', 'method']).mean(numeric_only=True).reset_index().to_csv(out / 'aggregate.csv', index=False)
    main = primary[(primary.declared_candidate == 'selected') & (primary.declared_reference == 'latent_direct')]
    decision = dict(selected=selected['selected_method'], promote_all_tracks=bool((main.practical_confirmed & (main.p_t_holm < .05)).all()),
                    retained_default='latent_direct', primary_rows=len(primary), n_final_seeds=d.seed.nunique(),
                    reused_fixed_household_targets=True, formal_guarantee=False, final_retuning=False, production_deployment=False)
    if decision['promote_all_tracks']:
        decision['retained_default'] = selected['selected_method']
    (out / 'decision.json').write_text(json.dumps(decision, indent=2) + '\n')
    return decision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['development', 'final', 'reproduce', 'lock'], required=True)
    ap.add_argument('--out')
    args = ap.parse_args()
    cfg = json.loads((HERE / 'protocol.json').read_text())
    if args.mode == 'lock':
        assert (HERE / 'selected_parameters.json').exists()
        (HERE / 'protocol_lock.json').write_text(json.dumps(scientific_hashes(), indent=2) + '\n')
        print('Scientific source, selected policy and prepared data locked.', flush=True)
        return
    dev = args.mode == 'development'
    selected = None if dev else json.loads((HERE / 'selected_parameters.json').read_text())
    if not dev:
        assert scientific_hashes() == json.loads((HERE / 'protocol_lock.json').read_text())
    out = Path(args.out) if args.out else HERE / ('results' if args.mode == 'final' else args.mode)
    out.mkdir(parents=True, exist_ok=False)
    initial_hashes = scientific_hashes()
    (out / 'execution_lock.json').write_text(json.dumps(initial_hashes, indent=2) + '\n')
    seeds = cfg['development_seeds'] if dev else cfg['final_seeds']
    if args.mode == 'reproduce':
        seeds = seeds[:1]
    progress = []
    for seed in seeds:
        progress.append(worker(seed, dev, out, cfg, selected))
        (out / 'PROGRESS.json').write_text(json.dumps(progress, indent=2) + '\n')
        print(json.dumps(progress[-1]), flush=True)
    assert initial_hashes == scientific_hashes()
    concat_results(out)
    if dev:
        print(json.dumps(choose(out, cfg)), flush=True)
    elif args.mode == 'final':
        print(json.dumps(summarize_final(out, cfg, selected)), flush=True)


if __name__ == '__main__':
    main()
