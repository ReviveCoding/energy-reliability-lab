"""Targeted information-time and geometry checks, separate from performance."""
import json
from pathlib import Path
import numpy as np
from methods import gate_online, interval_scores, compute_case, future9, v4, v11

HERE = Path(__file__).resolve().parent


def run():
    cfg = json.loads((HERE / 'protocol.json').read_text())
    small = dict(cfg, release_lags=[1, 2, 4], warmup_origins=4, exclude_initial_scored=24,
                 calibration_minimum=8, gate_minimum=8, gate_windows=[8, 16], gate_block_size=4)
    n = 100
    base = np.tile([-2., 2.], (n, 1))
    candidate = np.tile([-1., 1.], (n, 1))
    y = np.zeros(n)
    support = np.full(n, -np.inf)
    a, w, logs = gate_online(base, candidate, y, support, small, .5)
    np.testing.assert_array_equal(a[:50], base[:50])
    np.testing.assert_array_equal(a[50:], candidate[50:])
    assert all(row['latest_matured_issue'] < 0 or row['latest_matured_issue'] + 4 <= row['clock'] for row in logs)
    cut = 70
    poisoned = y.copy()
    poisoned[cut - 4 + 1:] = 20
    b, _, _ = gate_online(base, candidate, poisoned, support, small, .5)
    np.testing.assert_array_equal(a[:cut + 1], b[:cut + 1])
    assert np.any(a[cut + 1:] != b[cut + 1:])
    future_candidate = candidate.copy()
    future_candidate[cut + 1:] += 10
    c, _, _ = gate_online(base, future_candidate, y, support, small, .5)
    np.testing.assert_array_equal(a[:cut + 1], c[:cut + 1])
    missing = y.copy()
    missing[39:55] = np.nan
    _, wm, _ = gate_online(base, candidate, missing, support, small, .5)
    assert np.flatnonzero(wm > 0)[0] == 66
    scaled, sw, _ = gate_online(base * 1000, candidate * 1000, y * 1000, support, small, .5)
    np.testing.assert_array_equal(w, sw)
    np.testing.assert_allclose(scaled, a * 1000)
    constrained_base = base + 2
    constrained_candidate = candidate + 2
    constrained, _, _ = gate_online(constrained_base, constrained_candidate, y + 2, np.zeros(n), small, .5)
    assert np.all(constrained >= 0) and np.all(constrained[:, 0] <= constrained[:, 1])
    assert np.all(interval_scores(np.zeros(10), np.tile([-1., 1.], (10, 1))) == 2)
    # Full inherited predictor plus new fit/gate path must not see future finals.
    probe = dict(cfg, controlled_calibration_n=180, controlled_test_n=320, latent_maxiter=120)
    cal, yy, _ = future9.controlled_data(cfg['debug_seed'], .8, probe)
    cr, releases = v4.make_releases(cal, yy, cfg['debug_seed'] + 19, probe, 'independent')
    first = compute_case(cal, yy, 1., None, releases, cr, probe, [.5])
    yy_poisoned = yy.copy()
    cut = 260
    yy_poisoned[cut - 24 + 1:] += 30
    second = compute_case(cal, yy_poisoned, 1., None, releases, cr, probe, [.5])
    for method in first[0]:
        np.testing.assert_array_equal(first[0][method][:cut + 1], second[0][method][:cut + 1])
    for kind in ('global', 'conditional'):
        np.testing.assert_array_equal(first[0]['settled_' + kind][:231], first[0]['latent_direct'][:231])
    for row in first[2]:
        if row['method'].startswith('settled_'):
            assert row['earliest_matured_issue'] >= 144
        assert row['latest_matured_issue'] + 24 <= row['clock']
    assert 'v11/twinresolve/methods.py' in v11.__file__
    result = dict(passed=True, tests=[
        'matured_gate_only', 'informative_gain_changes_actions', 'future_final_poison_invariance',
        'future_candidate_snapshot_invariance', 'missing_clock_preserved', 'native_unit_gate_invariance',
        'support_and_order', 'interval_score_identity', 'full_pipeline_future_final_poison',
        'settled_calibration_excludes_initial120', 'new_fit_maturity', 'read_only_v11_import'], n_checks=12)
    (HERE / 'CONTRACT_VERIFICATION.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    return result


if __name__ == '__main__':
    run()
