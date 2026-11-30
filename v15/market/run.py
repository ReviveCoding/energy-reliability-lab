"""Registered v15 phases and an exclusive, source-locked final execution."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
import numpy as np
import pandas as pd
from methods import ROOT, v12, v14, BASELINES, CANDIDATES, VARIANTS, delayed_time_hedge
from external_adapter import CONTRACT, data_for_site

HERE = Path(__file__).resolve().parent
ART = ROOT/'artifacts/v15/market'
REG = json.loads((ROOT/'config/v15_seed_registry.json').read_text())['marketforge_qtr_energy']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def sources():
    paths = list(HERE.glob('*.py')) + [HERE/'protocol.json', HERE/'README.md',
        ROOT/'plans/v15-market-time-aware-direct.md', ROOT/'config/frozen_files.json',
        ROOT/'config/v15_seed_registry.json', ROOT/'config/v15_external_contract.json',
        ROOT/'config/v15_external_eligibility.json', ROOT/'config/v15_prior_evidence_snapshot.json',
        ROOT/'v14/market/methods.py', ROOT/'v14/market/protocol.json', ROOT/'v14/market/selected_parameters.json',
        ROOT/'baseline/v12/requirements_v12.txt']
    if (HERE/'selected_parameters.json').exists():
        paths.append(HERE/'selected_parameters.json')
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}


def environment():
    return dict(python=platform.python_version(), platform=platform.platform(), threads=1,
                dependencies={p:importlib.metadata.version(p) for p in
                              ['numpy', 'scipy', 'pandas', 'scikit-learn', 'joblib', 'threadpoolctl']})


def baseline_cache(seed, domain, phase, external_source):
    external = str(domain).startswith('DE_KN_')
    zone = domain if external else int(str(domain).removeprefix('tetouan_zone'))
    cfg = json.loads((ROOT/'baseline/v12/market/protocol.json').read_text())
    mc = dict(cfg['market'])
    proto = json.loads((HERE/'protocol.json').read_text())
    source = external_source if external else ROOT/'baseline/v9/external_data/tetouan_power_consumption.csv'
    if external:
        mc.update(horizon_steps=1, outage_period_steps=48, outage_start=8, outage_end=24)
    cache = ART/'baseline_cache'/phase/f'{domain}_seed{seed}'
    cache.mkdir(parents=True, exist_ok=True)
    payload, receipt_path = cache/'forecasts.npz', cache/'receipt.json'
    expected = dict(seed=seed, domain=domain, phase=phase, source_data_sha256=sha(source),
                    baseline_manifest_sha256=sha(ROOT/'config/frozen_files.json'),
                    market_configuration=mc, upstream_offset=proto['upstream_offset'])
    if external:
        expected.update(adapter_sha256=sha(HERE/'external_adapter.py'),
                        external_contract_sha256=sha(ROOT/'config/v15_external_contract.json'))
    if payload.exists() and receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt['inputs'] != expected or receipt['forecasts_sha256'] != sha(payload):
            raise ValueError('baseline cache mismatch')
        return dict(np.load(payload, allow_pickle=False)), receipt
    start = time.perf_counter()
    if external:
        data = data_for_site(source, domain, mc, phase, allow_final=phase == 'final')
    else:
        data = v12.v9.tetouan_data(source, zone, mc)
    bank = v12.v9.fit_bank(data, mc, seed, proto['upstream_offset'])
    bank_seconds = time.perf_counter()-start
    preds, bank, y, state, meta, gates, models = v12.study(data, mc, seed, proto['upstream_offset'], bank)
    matched = meta['matched_information']
    for key in ('feature_sha256', 'fit_index_sha256', 'sample_weight_sha256', 'rows', 'origins', 'features', 'parameters'):
        if matched['residual'][key] != matched['direct'][key]:
            raise AssertionError('matched direct/residual budget failed: '+key)
    gate = v12.old.split_stage(data, bank, mc)['final_gate']
    take = np.concatenate([gate, bank['test']])
    ng = len(gate)
    saved = {key:preds[key][:, take] for key in BASELINES}
    saved.update(y=y[take], state=state[:, take], origins=data['origins'][take],
                 gate_index=np.arange(ng), test_index=np.arange(ng, len(take)),
                 horizon_steps=np.array(mc['horizon_steps']), step_hours=np.array(1. if external else 1./6.))
    np.savez_compressed(payload, **saved)
    receipt = dict(inputs=expected, forecasts_sha256=sha(payload),
                   baseline_fit_seconds=time.perf_counter()-start, upstream_bank_seconds=bank_seconds,
                   metadata=meta, data_metadata=data['metadata'], model_parameters=matched,
                   test_labels_for_training=0, original_target_units='kWh' if external else 'source_power_units_unspecified',
                   total_ensemble_capacity_equal_to_one_hgb=False)
    dump(receipt_path, receipt)
    return saved, receipt


def evaluate_case(seed, domain, phase, external_source):
    external = domain.startswith('DE_KN_')
    out = ART/phase/f'{domain}_seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    data, receipt = baseline_cache(seed, domain, phase, external_source)
    proto = json.loads((HERE/'protocol.json').read_text())
    wp = np.asarray(proto['path_probabilities'])[:, None]
    te, y, st = data['test_index'], data['y'], data['state']
    target = y[te]
    step_hours = float(data['step_hours'])
    predictions = {key:data[key][:, te] for key in BASELINES}
    diagnostics, weightlogs, events, traces = [], [], {}, {}
    start = time.perf_counter()
    old_variant = next(v for v in v14.VARIANTS if v['name'] == 'exponential_eta0.1')
    old_p, logs, old_events, old_diag = v14.delayed_hedge(
        data, y, st, data['origins'], te, data['gate_index'], wp[:, 0], int(data['horizon_steps']), old_variant)
    predictions['v14_selected'] = old_p
    diagnostics.append(dict(seed=seed, domain=domain, variant='v14_selected',
                            candidate_seconds=time.perf_counter()-start, **old_diag))
    weightlogs.extend(dict(variant='v14_selected', issue_hour=r['issue_origin']*step_hours, **r) for r in logs)
    events['v14_selected'] = old_events
    for variant in VARIANTS:
        start = time.perf_counter()
        p, logs, ev, diag, trace = delayed_time_hedge(
            data, y, st, data['origins'], te, data['gate_index'], wp[:, 0],
            int(data['horizon_steps']), step_hours, variant, anchor_floor=proto['anchor_floor'])
        name = variant['name']
        predictions[name] = p
        diagnostics.append(dict(seed=seed, domain=domain, variant=name,
                                candidate_seconds=time.perf_counter()-start, **diag))
        weightlogs.extend(dict(variant=name, **row) for row in logs)
        events[name] = ev
        for key, arr in trace.items():
            if key != 'maturity_events':
                traces[name+'__'+key] = arr
    if phase == 'final':
        selected = json.loads((HERE/'selected_parameters.json').read_text())['selected_candidate']
        predictions['selected_policy'] = predictions[selected]
    rows, states, phases, transitions = [], [], [], []
    hours = data['origins'][te]*step_hours
    relative_hours = hours-hours[0]
    for name, pred in predictions.items():
        loss = np.abs(pred-target)
        common = dict(seed=seed, domain=domain, track='external' if external else 'diagnostic', method=name)
        rows.append(dict(**common, primary_loss=float((wp*loss).sum()/len(te)), test_origins=len(te),
                         unit='kWh' if external else 'source_power_units_unspecified'))
        for state_id in range(3):
            mask = st[:, te] == state_id
            mass = float((wp*mask).sum())
            if mass <= 0:
                raise AssertionError('registered state has no observations')
            states.append(dict(**common, state=state_id, conditional_loss=float((wp*mask*loss).sum()/mass),
                               weighted_origin_mass=mass))
        for label, mask in [('first120_hours', relative_hours < 120.), ('later', relative_hours >= 120.),
                            ('first_half_clock', relative_hours < (relative_hours[-1]+step_hours)/2),
                            ('second_half_clock', relative_hours >= (relative_hours[-1]+step_hours)/2)]:
            phases.append(dict(**common, phase_window=label, observed_origins=int(mask.sum()),
                               primary_loss=float((wp*loss[:, mask]).sum()/mask.sum()) if mask.any() else None))
        ref_loss = np.abs(predictions['v11_input']-target)
        for path in range(4):
            switches = np.flatnonzero(np.r_[False, np.diff(st[path, te]) != 0])
            for pos in switches:
                stop = int(np.searchsorted(hours, hours[pos]+48.))
                delta = loss[path, pos:stop]-ref_loss[path, pos:stop]
                cumulative = np.cumsum(delta)/np.arange(1, len(delta)+1)
                hit = np.flatnonzero(cumulative <= 0.)
                transitions.append(dict(**common, path=path, issue_hour=float(hours[pos]),
                    from_state=int(st[path, te[pos-1]]), to_state=int(st[path, te[pos]]),
                    recovery_hours=float(hours[pos+hit[0]]-hours[pos]+step_hours) if len(hit) else None,
                    observed_origins=len(delta), post_transition_mean_difference=float(delta.mean())))
    for filename, records in [('per_seed.csv', rows), ('state_per_seed.csv', states),
                              ('phase_per_seed.csv', phases), ('weights.csv', weightlogs), ('transitions.csv', transitions)]:
        pd.DataFrame(records).to_csv(out/filename, index=False)
    np.savez_compressed(out/'predictions.npz', target=target, state=st[:, te], origins=data['origins'][te],
                        weights=wp[:, 0], step_hours=data['step_hours'], **predictions)
    np.savez_compressed(out/'issued_experts.npz', **traces)
    np.savez_compressed(out/'maturity_events.npz', horizon_steps=data['horizon_steps'],
                        step_hours=data['step_hours'], **events)
    dump(out/'diagnostics.json', dict(methods=diagnostics, baseline_receipt=receipt))
    artifacts = {p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'case_complete.json'}
    dump(out/'case_complete.json', dict(seed=seed, domain=domain, phase=phase, source_hashes=sources(), artifact_sha256=artifacts))
    return dict(seed=seed, domain=domain, phase=phase, baseline_seconds=receipt['baseline_fit_seconds'],
                aggregation_seconds=sum(r['candidate_seconds'] for r in diagnostics))


def collect(phase):
    out = ART/phase
    for name in ('per_seed.csv', 'state_per_seed.csv', 'phase_per_seed.csv', 'transitions.csv'):
        parts = sorted(out.glob('*_seed*/'+name))
        pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).to_csv(out/name, index=False)


def selection_summary(phase):
    out = ART/phase
    d, s = pd.read_csv(out/'per_seed.csv'), pd.read_csv(out/'state_per_seed.csv')
    p = d[d.track == 'external'].pivot(index=['seed', 'domain'], columns='method', values='primary_loss')
    q = s[s.track == 'external'].pivot(index=['seed', 'domain', 'state'], columns='method', values='conditional_loss')
    candidates = []
    for ix, variant in enumerate(CANDIDATES):
        name = variant['name']
        harms = []
        for ref in ('v11_input', 'residual_endpoint'):
            domains = p.groupby('domain').mean()
            cells = q.groupby(['domain', 'state']).mean()
            harms.extend((domains[name]/domains[ref]).tolist())
            harms.extend((cells[name]/cells[ref]).tolist())
        maximum = float(max(harms))
        candidates.append(dict(candidate=name, order=ix, guard_violation=max(0., maximum-1.01),
            mean_ratio=float((p[name]/p.v11_input).mean()), max_domain_state_ratio=maximum,
            mean_improvement_vs_v11=float(1-p[name].mean()/p.v11_input.mean()),
            raw_residual_harm=float(p[name].mean()/p.residual_endpoint.mean()-1),
            selectable=True))
    chosen = min(candidates, key=lambda r:(r['guard_violation'], r['mean_ratio'], r['order']))
    result = dict(phase=phase, seeds=sorted(d.seed.unique().tolist()), domain_count=len(CONTRACT['selected_sites']),
        selected_candidate=chosen['candidate'], candidates=candidates, candidate_set_locked_before_development=True,
        all_practical_development_gates_passed=bool(chosen['guard_violation'] == 0. and
            chosen['mean_improvement_vs_v11'] >= .005 and chosen['raw_residual_harm'] <= .001),
        selection_track='external', tetouan_used_for_selection=False,
        external_target_window='2016H2', final_targets_used_for_selection=False,
        independent_unit='computational seed conditional on two fixed households',
        per_seed_sha256=sha(out/'per_seed.csv'), state_per_seed_sha256=sha(out/'state_per_seed.csv'),
        source_hashes=sources())
    dump(out/'selection.json', result)
    if phase == 'selection':
        dump(HERE/'selected_parameters.json', result)
    print(json.dumps({k:v for k, v in result.items() if k != 'source_hashes'}), flush=True)


def seal(external_source):
    selected = HERE/'selected_parameters.json'
    if not selected.exists():
        raise RuntimeError('selection is incomplete')
    chosen = json.loads(selected.read_text())
    if chosen['seeds'] != sorted(REG['selection']):
        raise RuntimeError('not all registered selection seeds completed')
    for phase in ('development', 'selection'):
        audit = ART/phase/'independent_verification.json'
        if not audit.exists() or not json.loads(audit.read_text())['verification_passed']:
            raise RuntimeError('independent development/selection verification required')
    if sha(external_source) != CONTRACT['csv_sha256']:
        raise RuntimeError('external source changed')
    from verify import baseline_preserved
    preservation = baseline_preserved()
    payload = dict(locked_utc=now(), source_hashes=sources(), environment=environment(),
        selected_candidate=chosen['selected_candidate'], final_seeds=REG['final'],
        external=CONTRACT, selected_parameters_sha256=sha(selected), preserved=preservation,
        gate_status='ready_for_root_review; final values unscored',
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    with (HERE/'pre_final_lock.json').open('x') as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print(json.dumps(dict(lock_sha256=sha(HERE/'pre_final_lock.json'),
                         selected_candidate=payload['selected_candidate'], final_seeds=len(REG['final']))), flush=True)


def final_guard(args):
    if not args.confirm_locked_final:
        raise RuntimeError('final seeds are sealed pending root readiness review')
    lockpath = HERE/'pre_final_lock.json'
    if not lockpath.exists():
        raise RuntimeError('pre-final lock missing')
    locked = json.loads(lockpath.read_text())
    if locked['source_hashes'] != sources():
        raise RuntimeError('pre-final scientific source hash mismatch')
    env = environment()
    if locked['environment']['dependencies'] != env['dependencies'] or locked['environment']['python'] != env['python']:
        raise RuntimeError('dependency or Python version mismatch')
    if locked['final_seeds'] != REG['final']:
        raise RuntimeError('final seed mismatch')
    if sha(args.external_source) != CONTRACT['csv_sha256']:
        raise RuntimeError('external data digest mismatch')
    from verify import baseline_preserved
    baseline_preserved()
    out = ART/'final'
    out.mkdir(parents=True, exist_ok=True)
    if (out/'completion.json').exists():
        raise RuntimeError('registered final already complete; rerun refused')
    receipt = out/'final_run_started.json'
    if not args.resume:
        with receipt.open('x') as f:
            json.dump(dict(started_utc=now(), protocol_lock_sha256=sha(lockpath), single_registered_evaluation=True), f, indent=2)
    elif not receipt.exists() or json.loads(receipt.read_text())['protocol_lock_sha256'] != sha(lockpath):
        raise RuntimeError('cannot resume different or nonexistent final execution')
    return locked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['debug', 'development', 'selection', 'final'])
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--seal', action='store_true')
    parser.add_argument('--confirm-locked-final', action='store_true')
    parser.add_argument('--external-source', type=Path, default=ROOT.parent/'external_opsd/household_data_60min_singleindex.csv')
    args = parser.parse_args()
    if args.seal:
        seal(args.external_source)
        return
    if args.phase is None:
        parser.error('--phase or --seal required')
    if args.phase == 'final':
        final_guard(args)
        seeds, domains = REG['final'], CONTRACT['selected_sites']
    else:
        seeds = REG['debug'][:1] if args.phase == 'debug' else REG[args.phase]
        zones = [1] if args.phase == 'debug' else [1, 2, 3]
        domains = CONTRACT['selected_sites'] + [f'tetouan_zone{z}' for z in zones]
    from verify import baseline_preserved
    baseline_preserved()
    out = ART/args.phase
    out.mkdir(parents=True, exist_ok=True)
    lock = sources()
    execution = out/'execution_lock.json'
    if execution.exists():
        old = json.loads(execution.read_text())
        if old['source_hashes'] != lock:
            raise RuntimeError('phase source changed; preserve old phase in a separately named attempt before rerunning')
    else:
        dump(execution, dict(started_utc=now(), source_hashes=lock, environment=environment(), phase=args.phase,
                             seeds=seeds, domains=domains, command=sys.argv))
    for seed in seeds:
        for domain in domains:
            case = out/f'{domain}_seed{seed}'
            if args.resume and (case/'case_complete.json').exists():
                complete = json.loads((case/'case_complete.json').read_text())
                if complete['source_hashes'] != lock:
                    raise RuntimeError('completed case source mismatch')
                if any(sha(case/name) != digest for name, digest in complete['artifact_sha256'].items()):
                    raise RuntimeError('completed case artifact mismatch')
                continue
            if case.exists() and (case/'per_seed.csv').exists():
                raise FileExistsError('existing case cannot be overwritten: '+str(case))
            print(json.dumps(evaluate_case(seed, domain, args.phase, args.external_source)), flush=True)
    if sources() != lock:
        raise RuntimeError('scientific source changed during execution')
    collect(args.phase)
    dump(out/'completion.json', dict(completed_utc=now(), source_hashes=lock, seeds=seeds, domains=domains,
        cases=len(seeds)*len(domains), final_targets_used_for_selection=False,
        protocol_lock_sha256=sha(HERE/'pre_final_lock.json') if args.phase == 'final' else None))
    if args.phase in ('development', 'selection'):
        selection_summary(args.phase)


if __name__ == '__main__':
    main()
