"""Changed timing, physical mass, missing-clock and fallback contracts."""
import unittest
import numpy as np
from methods import (VARIANTS, CANDIDATES, delayed_time_hedge, anchored_weights,
                     decay_loss, loss_interval_mass, zero_correction)


class TimeContracts(unittest.TestCase):
    def setUp(self):
        self.n = 150
        self.origins = np.arange(self.n, dtype=float)
        self.y = 2.+np.sin(self.origins/9.)
        self.state = np.tile(np.arange(self.n) % 3, (4, 1))
        self.pred = dict(legacy_full=np.full((4, self.n), 2.),
            v11_input=np.tile(2.+.3*np.sin(self.origins/12), (4, 1)),
            residual_endpoint=np.tile(2.+.6*np.sin(self.origins/10), (4, 1)),
            direct_endpoint=np.tile(2.+.7*np.sin(self.origins/9), (4, 1)))
        self.gate, self.test = np.arange(10, 34), np.arange(40, self.n)

    def run_variant(self, y=None, pred=None, variant=None, step_hours=1./6.):
        return delayed_time_hedge(self.pred if pred is None else pred, self.y if y is None else y,
            self.state, self.origins, self.test, self.gate, [.85, .05, .05, .05], 6, step_hours,
            CANDIDATES[1] if variant is None else variant)

    def test_future_target_cannot_change_pre_maturity_forecast(self):
        a = self.run_variant()[0]
        y = self.y.copy()
        y[78:] = 1e8
        b = self.run_variant(y=y)[0]
        np.testing.assert_array_equal(a[:, :44], b[:, :44])
        self.assertGreater(float(np.max(np.abs(a[:, 44:]-b[:, 44:]))), 0.)

    def test_future_forecasts_cannot_change_prefix(self):
        p = {k:v.copy() for k, v in self.pred.items()}
        for value in p.values():
            value[:, 100:] = 1e4
        np.testing.assert_array_equal(self.run_variant()[0][:, :60], self.run_variant(pred=p)[0][:, :60])

    def test_exact_physical_time_mass_under_resampling(self):
        for half_life in (24., 168.):
            initial = np.array([.1, .2, .3, .4, .5])
            loss = np.array([.5, .1, 1., .7, .3])
            hourly = decay_loss(initial, 1., half_life)+loss_interval_mass(1., half_life)*loss
            fine = initial.copy()
            for _ in range(6):
                fine = decay_loss(fine, 1./6., half_life)+loss_interval_mass(1./6., half_life)*loss
            np.testing.assert_allclose(hourly, fine, rtol=1e-14, atol=1e-14)

    def test_maturity_once_and_native_hour_accounting(self):
        _, _, ev, diag, _ = self.run_variant()
        self.assertEqual(len(ev), len(self.test)-6)
        self.assertEqual(len(set(ev[:, 0])), len(ev))
        np.testing.assert_allclose(ev[:, 2]-ev[:, 1], 1.)
        self.assertTrue((ev[:, 2] <= ev[:, 3]+1e-9).all())
        self.assertAlmostEqual(diag['observed_feedback_hours'], len(ev)/6.)
        self.assertAlmostEqual(ev[0, 3], 46./6.)

    def test_long_gap_expires_bias_and_does_not_manufacture_mass(self):
        self.origins[80:] += 1000.
        _, _, ev, diag, trace = self.run_variant(step_hours=1.)
        np.testing.assert_array_equal(trace['bias'][40], [0., 0., 0.])
        self.assertEqual(len(ev), len(self.test)-6)
        self.assertEqual(diag['observed_feedback_hours'], float(len(ev)))
        prior_weights = anchored_weights(np.zeros(5), CANDIDATES[1]['prior'])
        self.assertLess(np.max(abs(trace['weights'][0, 40]-prior_weights)), .03)

    def test_all_variants_anchor_convexity_and_finite_outputs(self):
        for variant in VARIANTS:
            result, _, _, diag, trace = self.run_variant(variant=variant)
            self.assertTrue(np.isfinite(result).all())
            self.assertTrue((result >= 0).all())
            self.assertGreaterEqual(diag['minimum_anchor_weight'], .2-1e-12)
            np.testing.assert_allclose(trace['weights'].sum(-1), 1., atol=1e-12)

    def test_inactive_direct_ablation_exact_zero_weight(self):
        result, _, _, _, trace = self.run_variant(variant=VARIANTS[-1])
        np.testing.assert_array_equal(trace['weights'][:, :, 3], 0.)
        p = {k:v.copy() for k, v in self.pred.items()}
        p['direct_endpoint'][1, 60] = np.nan
        changed, _, _, diag, _ = self.run_variant(pred=p, variant=VARIANTS[-1])
        np.testing.assert_array_equal(result, changed)
        self.assertEqual(diag['fallback_count'], 0)

    def test_invalid_active_expert_exact_legacy_fallback(self):
        p = {k:v.copy() for k, v in self.pred.items()}
        p['direct_endpoint'][1, 60] = np.nan
        result, _, _, diag, _ = self.run_variant(pred=p)
        self.assertEqual(result[1, 20], p['legacy_full'][1, 60])
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(diag['fallback_count'], 1)

    def test_zero_correction_is_raw_endpoint(self):
        raw = np.array([0., 1.5, 7.])
        np.testing.assert_array_equal(zero_correction(raw, np.zeros(3)), raw)

    def test_invalid_weight_state_exact_legacy(self):
        np.testing.assert_array_equal(anchored_weights([np.nan]*5, CANDIDATES[0]['prior']), [1., 0., 0., 0., 0.])

    def test_gate_must_be_matured(self):
        self.gate = np.arange(36, 40)
        with self.assertRaisesRegex(ValueError, 'gate target'):
            self.run_variant()

    def test_recent_age_bound_is_hours(self):
        _, _, _, diag, _ = self.run_variant(step_hours=1.)
        self.assertLess(diag['maximum_recent_age_hours'], 24.)


if __name__ == '__main__':
    unittest.main()
