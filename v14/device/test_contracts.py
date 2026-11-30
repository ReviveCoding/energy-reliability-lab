from __future__ import annotations
import copy
import json
from pathlib import Path
import unittest
import numpy as np

from methods import ROOT, GainPosterior, monitor_value, mpv_policy, v12


def fixture():
    c = json.loads((ROOT/'baseline/v12/deviceguard/protocol.json').read_text())
    households, cases = 128, 24
    shape = (3, households, 1, cases)
    indices = np.indices(shape)
    state, case = indices[0].ravel(), indices[3].ravel()
    n = int(np.prod(shape))
    cutoff = case.astype(float)
    meta = dict(shape=shape, state=state, group=4*state+case//6,
                base_score=np.full((2, n), .5), age=np.full(n, 9.),
                channel_x=np.zeros((n, 6)), sensitivity=np.ones(n),
                query_gain=np.ones((2, n)), query_mean=np.zeros((2, n)),
                eligible=np.ones((2, n), bool), priority=np.arange(n))
    qd = dict(readings=[np.full(shape, .1), np.full(shape, .2)],
              cutoff=cutoff, target=cutoff+6,
              arrival=np.stack([cutoff+.25, cutoff+.75]), deadline=cutoff+1)
    target, base = np.full((households, 1, cases), .4), np.zeros(shape)
    rows = []
    for state_id in (1, 2):
        for household in range(8):
            for group in range(4*state_id, 4*state_id+4):
                row = dict(state=state_id, group=group, household_id=f'initial_{household}',
                           fitted_actual_gain=.1, base_score=.5)
                row.update({f'x{i}': value for i, value in enumerate([1., .5, 0., 0., 0., .5])})
                rows.append(row)
    return c, meta, qd, base, target, rows, dict(total_upfront_cost=192., deployment_launch_clock=1.), {1:(1., 0.), 2:(1., 0.)}


class ContractTests(unittest.TestCase):
    def test_unsupported_safe_exactly_matches_original(self):
        c, m, q, b, y, r, receipt, evidence = fixture()
        original = v12.anchored_monitor(m, q, b, y, r, receipt, evidence, c, .5, .02, True)
        result = mpv_policy(m, q, b, y, r, receipt, evidence, c, .5, .02,
                            min_rows=100000, min_households=100000)
        np.testing.assert_array_equal(original[0], result[0])
        for key, value in original[1].items():
            self.assertEqual(value, result[1][key], key)
        self.assertEqual(original[3], result[3])

    def test_future_payloads_do_not_change_earlier_choices(self):
        c, m, q, b, y, r, receipt, evidence = fixture()
        result = mpv_policy(m, q, b, y, r, receipt, evidence, c, .5, .02,
                            min_rows=4, min_households=2)
        changed_q, changed_y = copy.deepcopy(q), y.copy()
        changed_q['readings'][0][:,:,:,12:] += 1e5
        changed_y[:,:,12:] += 1e5
        changed = mpv_policy(m, changed_q, b, changed_y, r, receipt, evidence,
                             c, .5, .02, min_rows=4, min_households=2)
        np.testing.assert_array_equal(result[0][q['cutoff'] <= 20], changed[0][q['cutoff'] <= 20])

    def test_unpurchased_payloads_do_not_affect_policy(self):
        c, m, q, b, y, r, receipt, evidence = fixture()
        original = mpv_policy(m, q, b, y, r, receipt, evidence, c, .5, .02,
                              min_rows=4, min_households=2)
        requested = {row['position'] for row in original[2]}
        labels = {(row['household_index'], row['window'], row['case']) for row in original[2]}
        changed_q, changed_y = copy.deepcopy(q), y.copy()
        flat = changed_q['readings'][0].ravel()
        for pos in range(len(flat)):
            if pos not in requested:
                flat[pos] = np.nan
        changed_q['readings'][1][:] = np.nan
        for index in np.ndindex(changed_y.shape):
            if index not in labels:
                changed_y[index] = np.nan
        changed = mpv_policy(m, changed_q, b, changed_y, r, receipt, evidence,
                             c, .5, .02, min_rows=4, min_households=2)
        np.testing.assert_array_equal(original[0], changed[0])
        self.assertEqual(original[1], changed[1])
        self.assertEqual(original[3], changed[3])

    def test_strict_maturity_boundary(self):
        c, m, q, b, y, _, _, _ = fixture()
        monitor = v12.MaturedMonitor(m, q, b, y, c, 1.)
        position = int(np.flatnonzero((m['state'] == 1) & (q['cutoff'] == 0))[0])
        monitor.request([position], np.full(len(m['state']), -1), 1.)
        clock = monitor.pending[0]['label_arrival_clock']
        self.assertEqual(monitor.settle(clock), [])
        self.assertEqual(len(monitor.settle(clock+1.)), 1)

    def test_closed_anchor_never_reopens(self):
        c, m, q, b, y, r, receipt, _ = fixture()
        for variant in ('point', 'lower', 'safe', 'boundary_reimplementation'):
            result = mpv_policy(m, q, b, y, r, receipt, {1:(-1., 0.), 2:(-1., 0.)}, c, .5, .02, variant)
            self.assertTrue((result[0] == -1).all())
            self.assertEqual(result[1]['monitor_requested'], 0)

    def test_query_overlap_unique_labels_and_total_cap(self):
        c, m, q, b, y, r, receipt, evidence = fixture()
        result = mpv_policy(m, q, b, y, r, receipt, evidence, c, .5, .02)
        choices, metrics, rows = result[:3]
        labels = {(row['household_index'], row['window'], row['case']) for row in rows}
        self.assertEqual(metrics['monitor_label_cost'], 2.*len(labels))
        self.assertEqual(metrics['monitor_extra_query_cost'], sum(choices[row['position']] != 0 for row in rows))
        total = receipt['total_upfront_cost']+sum(choices == 0)+metrics['monitor_extra_query_cost']+metrics['monitor_label_cost']
        self.assertLessEqual(total, .5*len(choices))
        self.assertTrue(all(row['matures_before_last_eligible_decision'] for row in rows))
        self.assertEqual(metrics['monitor_pending'], 0)

    def test_value_decomposition_matches_normal_integral(self):
        result = monitor_value(.2, .16, .4, 4, .3, 100., .02)
        rng = np.random.default_rng(91001)
        sd = np.sqrt(.16**2/(.16+.4/4))
        future = rng.normal(.2, sd, 800000)
        estimated = 100.*np.maximum(future-.3, 0.).mean()
        self.assertAlmostEqual(result['gross_monitor_value'], estimated, delta=.04)
        self.assertAlmostEqual(result['gate_flip_probability']*result['conditional_future_gain'], result['gross_monitor_value'])
        self.assertAlmostEqual(result['monitor_cost'], .24)

    def test_posterior_only_changes_on_given_rows(self):
        c, m, q, b, y, rows, receipt, evidence = fixture()
        p = GainPosterior(rows, .01)
        before = p.state[1]['mean']
        p.advance(3.)
        self.assertEqual(before, p.state[1]['mean'])
        self.assertFalse(p.supported(1))
        p.update([dict(rows[0], fitted_actual_gain=-10.)])
        self.assertLess(p.state[1]['mean'], before)
        self.assertEqual(p.state[1]['mature_rows'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
