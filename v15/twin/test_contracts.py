"""Issued intervals, causal updates, fixed references, and native meter checks."""
import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from methods import (ROOT, v12, v4, frozen_experts, delayed_aggregate, native_metrics,
                     interval_score, tail_constrained, constrained_fraction, repair_crossing,
                     endpoint_penalty, TAIL_METHODS)
from external import meter_increment


def config():
    c = json.loads((ROOT / 'baseline/v12/twinresolve/protocol.json').read_text())
    return c | dict(direct_floor=.5, fixed_share=.01, update_clip=10.,
        tail_windows=[48, 144], tail_minimum=48, tail_refit_hours=24,
        tail_maximum_fraction=.5, tail_margin_fraction=.00125)


class TailContracts(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.rng = np.random.default_rng(29100240)
        self.y = self.rng.normal(size=360)
        self.base = np.tile([-1., 1.], (360, 1))
        self.proposal = self.base + self.rng.normal(size=(360, 2)) * .3
        self.proposal.sort(axis=1)

    def test_future_final_boundary(self):
        y = self.y.copy(); y[200:] += 1000.
        for kind in TAIL_METHODS:
            a = tail_constrained(self.base, self.proposal, self.y, self.cfg, kind)
            b = tail_constrained(self.base, self.proposal, y, self.cfg, kind)
            np.testing.assert_array_equal(a['bounds'][:224], b['bounds'][:224])
            np.testing.assert_array_equal(a['endpoint_fractions'][:224], b['endpoint_fractions'][:224])

    def test_original_issued_candidate_only(self):
        b = self.proposal.copy(); b[200:] += 100.
        a = tail_constrained(self.base, self.proposal, self.y, self.cfg, 'tail_separate')
        other = tail_constrained(self.base, b, self.y, self.cfg, 'tail_separate')
        np.testing.assert_array_equal(a['endpoint_fractions'][:224], other['endpoint_fractions'][:224])
        self.assertTrue(np.all(a['updates'][:, 0] == a['updates'][:, 1] + 24))

    def test_maturity_uniqueness_and_missing_clock(self):
        y = self.y.copy(); y[36] = np.nan
        out = tail_constrained(self.base, self.proposal, y, self.cfg, 'tail_outward')
        expected = np.flatnonzero(np.isfinite(y[24:-24])) + 24
        np.testing.assert_array_equal(out['updates'][:, 1], expected)
        np.testing.assert_array_equal(out['updates'][:, 0], expected + 24)
        self.assertEqual(len(np.unique(expected)), len(out['updates']))
        self.assertEqual(len(out['bounds']), len(y))
        self.assertTrue(np.all(out['latest_matured_issue'] <= np.arange(len(y)) - 24) or
                        np.all(out['latest_matured_issue'][24:] <= np.arange(24, len(y)) - 24))

    def test_independent_endpoint_acceptance(self):
        y = np.zeros(360); base = np.tile([1., 2.], (360, 1)); proposed = np.tile([-.1, 3.], (360, 1))
        out = tail_constrained(base, proposed, y, self.cfg, 'tail_separate')
        self.assertTrue(np.any(out['endpoint_fractions'][:, 0] > 0))
        self.assertTrue(np.all(out['endpoint_fractions'][:, 1] == 0))
        np.testing.assert_array_equal(out['bounds'][:144], base[:144])

    def test_outward_tail_monotonicity_for_arbitrary_outcomes(self):
        out = tail_constrained(self.base, self.proposal, self.y, self.cfg, 'tail_outward')
        # Also evaluate outcomes never supplied to the gate.
        future_outcomes = self.rng.normal(size=360) * 100
        self.assertTrue(np.all(out['bounds'][:, 0] <= self.base[:, 0]))
        self.assertTrue(np.all(out['bounds'][:, 1] >= self.base[:, 1]))
        for endpoint in range(2):
            self.assertTrue(np.all(endpoint_penalty(future_outcomes, out['bounds'][:, endpoint], endpoint)
                                   <= endpoint_penalty(future_outcomes, self.base[:, endpoint], endpoint)))

    def test_lower_only_upper_exact_and_direct_fallback(self):
        out = tail_constrained(self.base, self.proposal, self.y, self.cfg, 'tail_lower_only')
        np.testing.assert_array_equal(out['bounds'][:, 1], self.base[:, 1])
        for kind in TAIL_METHODS:
            out = tail_constrained(self.base, self.base, self.y, self.cfg, kind)
            np.testing.assert_array_equal(out['bounds'], self.base)
            self.assertFalse(np.any(out['endpoint_fractions']))

    def test_continuous_fraction_tail_feasibility(self):
        for endpoint in range(2):
            fraction, _ = constrained_fraction(self.base, self.proposal, self.y, list(range(144)), endpoint, self.cfg)
            self.assertGreaterEqual(fraction, 0.)
            self.assertLessEqual(fraction, .5)
            for window in (48, 144):
                ix = np.arange(144-window, 144)
                q = self.base[ix, endpoint] + fraction * (self.proposal[ix, endpoint]-self.base[ix, endpoint])
                self.assertLessEqual(endpoint_penalty(self.y[ix], q, endpoint).mean(),
                    endpoint_penalty(self.y[ix], self.base[ix, endpoint], endpoint).mean() + 1e-11)

    def test_crossing_repair_preserves_direct_path(self):
        base = np.array([0., 1.]); shift = np.array([2., -2.])
        q, factor = repair_crossing(base, shift)
        self.assertAlmostEqual(factor, .25)
        np.testing.assert_allclose(q, [.5, .5])
        self.assertTrue(np.all(q >= 0.))


class AggregationContracts(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.rng = np.random.default_rng(99203)
        n = 120
        self.y = self.rng.normal(size=n)
        center = self.rng.normal(size=(n, 4))
        self.bank = np.stack([center - .9, center + .9], axis=2)
        self.releases = self.y[:, None] + self.rng.normal(size=(n, 2)) * .3

    def run_agg(self, kind='optimistic', bank=None, y=None, releases=None, clipped=True):
        return delayed_aggregate(self.bank if bank is None else bank, self.y if y is None else y,
            self.releases if releases is None else releases, self.cfg, .1, kind, 1., clipped)

    def test_future_final_first_affected_clock(self):
        base = self.run_agg(); y = self.y.copy(); y[40:] += 300
        changed = self.run_agg(y=y)
        np.testing.assert_array_equal(base['bounds'][:64], changed['bounds'][:64])
        self.assertFalse(np.array_equal(base['bounds'][64:], changed['bounds'][64:]))

    def test_unreleased_provisional_first_affected_clock(self):
        base = self.run_agg(); r = self.releases.copy(); r[50:, 1] += 100
        changed = self.run_agg(releases=r)
        np.testing.assert_array_equal(base['bounds'][:58], changed['bounds'][:58])
        self.assertFalse(np.array_equal(base['bounds'][58:], changed['bounds'][58:]))

    def test_nonoptimistic_never_reads_provisionals(self):
        for kind in ('ew', 'fixed_share'):
            a = self.run_agg(kind)
            b = self.run_agg(kind, releases=self.releases + 1e8)
            np.testing.assert_array_equal(a['bounds'], b['bounds'])

    def test_updates_use_original_issued_intervals(self):
        a = self.run_agg('fixed_share')
        changed = self.bank.copy(); changed[60:] += 100
        b = self.run_agg('fixed_share', bank=changed)
        np.testing.assert_array_equal(a['persistent'][:84], b['persistent'][:84])
        self.assertFalse(np.array_equal(a['persistent'][84:], b['persistent'][84:]))
        self.assertTrue(np.all(a['updates'][:, 0] == a['updates'][:, 1] + 24))
        self.assertTrue(np.all(a['updates'][:, 2] == a['updates'][:, 0]))

    def test_hint_replacement_and_expiry(self):
        r = np.full_like(self.releases, np.nan); r[30] = [1., 2.]
        out = self.run_agg(releases=r)
        self.assertEqual(out['n_hints'][31], 0)
        self.assertEqual(out['n_hints'][32], 1)
        self.assertEqual(out['max_hint_stage'][32], 0)
        self.assertEqual(out['n_hints'][38], 1)
        self.assertEqual(out['max_hint_stage'][38], 1)
        self.assertEqual(out['n_hints'][54], 0)

    def test_missing_targets_preserve_time(self):
        y = self.y.copy(); y[36] = np.nan
        r = self.run_agg(y=y)
        self.assertFalse(np.any(r['updates'][:, 1] == 36))
        self.assertTrue(np.any(np.all(r['updates'] == [61, 37, 61], axis=1)))
        self.assertEqual(len(r['bounds']), len(y))

    def test_convex_support_floor_and_original_score(self):
        bank = np.maximum(self.bank, 0.)
        out = self.run_agg(bank=bank)
        self.assertTrue(np.all(out['weights'][:, 0] >= .5))
        np.testing.assert_allclose(out['weights'].sum(1), 1.)
        np.testing.assert_allclose(out['bounds'], np.einsum('nk,nke->ne', out['weights'], bank))
        self.assertTrue(np.all(out['bounds'] >= 0.))
        score = native_metrics(np.array([100.]), np.array([[0., 1.]]))
        self.assertGreater(score['mean_interval_score'], self.cfg['update_clip'])
        self.assertAlmostEqual(score['mean_interval_score'], score['mean_width'] + score['lower_tail_penalty'] + score['upper_tail_penalty'])

    def test_clipping_only_changes_update(self):
        a = self.run_agg('fixed_share', clipped=True)
        b = self.run_agg('fixed_share', clipped=False)
        np.testing.assert_array_equal(a['weights'][:48], b['weights'][:48])
        self.assertFalse(np.array_equal(a['weights'][48:], b['weights'][48:]))


class SourceContracts(unittest.TestCase):
    def test_meter_endpoint_mask(self):
        frame = pd.DataFrame({'x': [0., 1., 2., 3., 1., 2., np.nan, 4., 5.],
                              'interpolated': ['', '', 'X', '', '', '', '', '', '']})
        out = meter_increment(frame, 'x').to_numpy()
        np.testing.assert_array_equal(np.isfinite(out), [False, True, False, False, False, True, False, False, True])

    def test_predictor_lag_availability(self):
        a = pd.Series(np.arange(300, dtype=float), index=pd.date_range('2016-01-01', periods=300, freq='h', tz='UTC'))
        b = a.copy(); b.iloc[150:] += 1000
        x = v12.olddata.household_features(a); z = v12.olddata.household_features(b)
        np.testing.assert_array_equal(x[:174], z[:174])
        self.assertFalse(np.array_equal(x[174:], z[174:], equal_nan=True))

    def test_exact_frozen_references_and_source_poisoning(self):
        cfg = config(); c = dict(cfg, controlled_test_n=624)
        cal, y, _ = v12.future9.controlled_data(29100103, .8, c)
        cr, releases = v4.make_releases(cal, y, 38200103, cfg, 'independent')
        actual = frozen_experts(cal, y, 1., None, releases, cr, cfg)
        expected = v12.compute_case(cal, y, 1., None, releases, cr, cfg, [0.])[0]
        np.testing.assert_array_equal(actual['bounds']['latent_direct'], expected['latent_direct'])
        np.testing.assert_array_equal(actual['bounds']['v12_common'], expected['guard_global_c0p0'])
        np.testing.assert_array_equal(actual['bounds']['v12_conditional'], expected['guard_conditional_c0p0'])
        poisoned = y.copy(); poisoned[350:] += 100
        other = frozen_experts(cal, poisoned, 1., None, releases, cr, cfg)
        for key in actual['bounds']:
            np.testing.assert_array_equal(actual['bounds'][key][:374], other['bounds'][key][:374])
        changed_release = releases.copy(); changed_release[400:, 1] += 300
        other = frozen_experts(cal, y, 1., None, changed_release, cr, cfg)
        for key in actual['bounds']:
            np.testing.assert_array_equal(actual['bounds'][key][:408], other['bounds'][key][:408])


if __name__ == '__main__':
    unittest.main(verbosity=2)
