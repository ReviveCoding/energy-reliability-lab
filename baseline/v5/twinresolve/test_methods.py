from __future__ import annotations
import copy
import json
from pathlib import Path
import unittest
import numpy as np
from scipy.integrate import quad
from scipy.special import softmax
from scipy.stats import norm
from methods import (IssuedMixture, SignedLedger, mixture_gradient, gradient_from_tails,
                     expected_mixture_gradient, run_stream, v4, v2)


class TestIssuedGradient(unittest.TestCase):
    def setUp(self):
        self.b = np.array([[-1., 1.], [-.3, 2.], [-2., 1.5]])
        self.w = np.array([.2, .3, .5])
        self.issue = IssuedMixture.freeze(0, self.b, self.w, .2)

    def test_mixture_score_differs_from_weighted_expert_score(self):
        b = np.array([[0., 1.], [3., 5.]])
        w = np.array([.75, .25])
        issue = IssuedMixture.freeze(0, b, w, .2)
        actual = v2.interval_score(2., issue.lower, issue.upper, .2)
        linear = w@v2.interval_score(2., b[:, 0], b[:, 1], .2)
        self.assertAlmostEqual(actual, 1.25)
        self.assertAlmostEqual(linear, 11.25)

    def test_tangent_finite_difference_three_regions(self):
        direction = np.array([.3, -.1, -.2])
        eps = 1e-6
        for y in [-4., .1, 4.]:
            g = mixture_gradient(self.issue, y)
            lo1, hi1 = (self.w+eps*direction)@self.b
            lo0, hi0 = (self.w-eps*direction)@self.b
            fd = (v2.interval_score(y, lo1, hi1, .2)-v2.interval_score(y, lo0, hi0, .2))/(2*eps)
            self.assertAlmostEqual(float(fd), float(g@direction), places=7)

    def test_subgradient_inequality_including_atoms_at_endpoints(self):
        rng = np.random.default_rng(901)
        for y in [self.issue.lower, self.issue.upper, -3., .2, 4.]:
            base = v2.interval_score(y, self.issue.lower, self.issue.upper, .2)
            g = mixture_gradient(self.issue, y)
            for _ in range(40):
                w = rng.dirichlet(np.ones(3))
                lo, hi = w@self.b
                self.assertGreaterEqual(float(v2.interval_score(y, lo, hi, .2)-base-g@(w-self.w)), -1e-10)

    def test_freeze_copies_and_rejects_mutation(self):
        self.w[:] = [1, 0, 0]
        self.b[:] = 123.
        self.assertAlmostEqual(self.issue.weights[0], .2)
        with self.assertRaises(ValueError):
            self.issue.experts[0, 0] = 999.
        with self.assertRaises(ValueError):
            self.issue.weights[0] = 1.

    def test_two_tail_expectation_by_integration(self):
        mean, sigma = .5, 1.2
        predicted, _ = expected_mixture_gradient(self.issue, mean, sigma)
        for k in range(3):
            integral = 0.
            for a, b in [(-12., self.issue.lower), (self.issue.lower, self.issue.upper), (self.issue.upper, 12.)]:
                integral += quad(lambda y: mixture_gradient(self.issue, y)[k]*norm.pdf(y, mean, sigma), a, b)[0]
            self.assertAlmostEqual(predicted[k], integral, places=8)

    def test_supported_tails_and_expected_gradient(self):
        issue = IssuedMixture.freeze(0, [[0., 1.], [0., 3.]], [.4, .6], .2)
        gradient, tails = expected_mixture_gradient(issue, -2., .7, 0.)
        self.assertEqual(tails[0], 0.)
        self.assertTrue(np.isfinite(gradient).all())
        self.assertLessEqual(tails.sum(), 1+1e-12)

    def test_common_translation_changes_only_irrelevant_gradient_component(self):
        shift, y = 7., -3.
        translated = IssuedMixture.freeze(0, self.issue.experts+shift, self.issue.weights, .2)
        delta = mixture_gradient(translated, y+shift)-mixture_gradient(self.issue, y)
        self.assertLess(np.ptp(delta), 1e-12)
        np.testing.assert_allclose(softmax(-mixture_gradient(translated, y+shift)),
                                   softmax(-mixture_gradient(self.issue, y)), atol=1e-14)

    def test_two_tail_invalid_input_rejected(self):
        for tails in [(-.1, .2), (.8, .3), (np.nan, .2)]:
            with self.assertRaises(ValueError):
                gradient_from_tails(self.issue, tails)

    def test_support_roundoff_does_not_change_issued_output(self):
        issue = IssuedMixture(0, np.array([[-1., 2.]]), np.array([1.]), .2,
                              float(np.nextafter(-1., -np.inf)), 2.)
        before = issue.lower
        _, tails = expected_mixture_gradient(issue, 0., 1., -1.)
        self.assertEqual(tails[0], 0.)
        self.assertEqual(issue.lower, before)
        bad = IssuedMixture(0, issue.experts, issue.weights, .2, -1.01, 2.)
        with self.assertRaises(ValueError):
            expected_mixture_gradient(bad, 0., 1., -1.)

    def test_signed_ledger_replacement_and_reordering(self):
        ledger = SignedLedger(3)
        ledger.issue(0)
        ledger.replace(0, (0, 'prior'), 1, [-2., 3., 1.])
        ledger.replace(0, (0, 'late'), 3, [5., -7., 4.])
        ledger.replace(0, (0, 'early'), 2, [8., 8., 8.])
        ledger.replace(0, (0, 'late'), 3, [5., -7., 4.])
        np.testing.assert_array_equal(ledger.total, [5., -7., 4.])
        ledger.replace(0, (0, 'final'), 4, [-9., 1., -2.])
        np.testing.assert_array_equal(ledger.total, [-9., 1., -2.])
        self.assertEqual(ledger.error(), 0.)
        with self.assertRaises(ValueError):
            ledger.replace(0, (0, 'final'), 4, [0., 0., 0.])

    def test_original_decision_required_when_weights_change(self):
        changed = IssuedMixture.freeze(0, self.issue.experts, [.9, .05, .05], .2)
        y = 1.25
        self.assertFalse(np.array_equal(mixture_gradient(self.issue, y), mixture_gradient(changed, y)))


class TestStreamContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads((Path(__file__).parent/'protocol.json').read_text())
        cls.cfg['mixture_etas'] = [1.0]
        rng = np.random.default_rng(501)
        cls.cal, cls.y = rng.normal(size=100), rng.normal(size=70)
        cls.cr, cls.r = v4.make_releases(cls.cal, cls.y, 500, cls.cfg, 'independent')

    def test_unmatured_target_cannot_change_live_outputs(self):
        a = run_stream(self.cal, self.cr, self.y, self.r, self.cfg)[-1]
        changed = self.y.copy()
        changed[30:] += 19.
        b = run_stream(self.cal, self.cr, changed, self.r, self.cfg)[-1]
        for name in a:
            np.testing.assert_array_equal(a[name][:54], b[name][:54])

    def test_unarrived_release_cannot_change_outputs(self):
        a = run_stream(self.cal, self.cr, self.y, self.r, self.cfg)[-1]
        changed = self.r.copy()
        changed[30:, 1] += 31.
        b = run_stream(self.cal, self.cr, self.y, changed, self.cfg)[-1]
        for name in a:
            np.testing.assert_array_equal(a[name][:38], b[name][:38])

    def test_shared_pool_matches_v4(self):
        cfg4 = copy.deepcopy(self.cfg)
        cfg4.update(mixture_eta=1.0, mixtures=['mix_uniform', 'mix_matured', 'mix_joint_support'],
                    calibration_bases=[], calibration_window=128, calibration_minimum=20)
        a = run_stream(self.cal, self.cr, self.y, self.r, self.cfg)[-1]
        b = v4.run_stream(self.cal, self.cr, self.y, self.r, cfg4)[-1]
        for name in self.cfg['experts']+['mix_uniform']:
            np.testing.assert_array_equal(a[name], b[name])
        np.testing.assert_allclose(a['score_matured_eta1p0'], b['mix_matured'], atol=1e-13, rtol=0.)
        np.testing.assert_allclose(a['score_joint_eta1p0'], b['mix_joint_support'], atol=1e-13, rtol=0.)

    def test_duplicate_release_no_extra_information(self):
        cr, r = v4.make_releases(self.cal, self.y, 502, self.cfg, 'duplicate')
        records = run_stream(self.cal, cr, self.y, r, self.cfg)
        for objective in ['score', 'gradient']:
            np.testing.assert_allclose(records[-1][objective+'_one_eta1p0'],
                                       records[-1][objective+'_joint_eta1p0'], atol=1e-11, rtol=0.)
        for row in records[0]:
            for key in ['ledger_error', 'drained_ledger_error', 'issued_interval_error', 'jensen_violation']:
                self.assertLess(row[key], 1e-9)


if __name__ == '__main__':
    unittest.main()
