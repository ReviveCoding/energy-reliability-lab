from pathlib import Path
import json
import unittest
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from methods import (LossLedger, Policy, gaussian_tail_probabilities,
                     expected_interval_score, run_stream, v2, original)

HERE = Path(__file__).resolve().parent


class Invariants(unittest.TestCase):
    def cfg(self):
        return json.loads((HERE/'protocol.json').read_text())

    def test_loss_replacement_duplicate_and_old_delivery(self):
        ledger = LossLedger(2)
        ledger.issue(0)
        ledger.replace(0, 'first', 1, [9, 3])
        ledger.replace(0, 'second', 2, [2, 5])
        ledger.replace(0, 'late_old', 1, [9, 3])
        ledger.replace(0, 'second', 2, [2, 5])
        np.testing.assert_allclose(ledger.total, [2, 5])
        ledger.replace(0, 'final', 3, [1, 8])
        np.testing.assert_allclose(ledger.total, [1, 8])
        self.assertEqual(ledger.error(), 0)
        with self.assertRaises(ValueError):
            ledger.replace(0, 'second', 2, [2, 6])

    def test_known_zero_at_issue_and_through_revisions(self):
        p = Policy('tail_known_support', np.linspace(-1, 1, 100), self.cfg())
        p.issue(0, 0.0)
        self.assertEqual(p.ledger.hints[0][0], 0)
        self.assertAlmostEqual(p.ledger.z[0], -0.1)
        p.early(0, 1, -10.0, 0.1)
        p.early(0, 2, -5.0, 1.0)
        self.assertEqual(p.ledger.hints[0][0], 0)
        p.final(0, 0.0)
        self.assertEqual(p.ledger.hints[0][0], 0)
        self.assertLess(p.ledger.accounting_error(), 1e-14)
        with self.assertRaises(ValueError):
            p.final(0, -1.0)

    def test_truncated_tail_probabilities(self):
        for mu, sigma, support in [(0.3, 0.8, 0), (-20, 1, 0), (0, 1, -50)]:
            lo, hi = support, support+0.8
            p = gaussian_tail_probabilities(mu, sigma, lo, hi, support)
            self.assertEqual(p[0], 0)
            self.assertTrue(np.isfinite(p).all())
            self.assertLessEqual(p.sum(), 1+1e-12)
        p = gaussian_tail_probabilities(0.3, 0.8, 0.2, 1.2, 0)
        denom = norm.sf((0-0.3)/0.8)
        expected = [(norm.cdf((0.2-0.3)/0.8)-norm.cdf((0-0.3)/0.8))/denom,
                    norm.sf((1.2-0.3)/0.8)/denom]
        np.testing.assert_allclose(p, expected, rtol=1e-13)

    def test_expected_score_matches_independent_quadrature(self):
        for support in [None, 0.0, 1.0]:
            mu, sigma, alpha = 0.3, 0.8, 0.2
            lo, hi = (0.2, 1.3) if support != 1 else (1.0, 1.3)
            denom = 1 if support is None else norm.sf((support-mu)/sigma)
            density = lambda x: norm.pdf((x-mu)/sigma)/sigma/denom
            a = -np.inf if support is None else support
            put = quad(lambda x: (lo-x)*density(x), a, lo, epsabs=1e-11)[0]
            call = quad(lambda x: (x-hi)*density(x), hi, np.inf, epsabs=1e-11)[0]
            numeric = hi-lo+2/alpha*(put+call)
            analytic = expected_interval_score(mu, sigma, lo, hi, alpha, support)
            self.assertAlmostEqual(float(analytic), numeric, places=9)
        value = expected_interval_score(-20, 1, 0, 1, 0.2, 0)
        self.assertTrue(np.isfinite(value))
        self.assertGreaterEqual(value, 1)

    def test_signed_support_ablations_identical(self):
        cfg = self.cfg()
        rng = np.random.default_rng(993)
        cal, y = rng.normal(size=140), rng.normal(size=80)
        cr = original.simulated_revisions(cal, rng, cfg)
        rev = original.simulated_revisions(y, rng, cfg)
        _, issued, _, _ = run_stream(cal, cr, y, rev, cfg, 'learned_risk', keep=True)
        def points(name):
            return np.array([[r['lower'], r['upper']] for r in issued if r['method'] == name])
        for name in ['tail_known_support', 'tail_truncated_support', 'tail_both_support']:
            np.testing.assert_array_equal(points(name), points('tail_replace_support'))

    def test_no_early_final_label_access(self):
        cfg = self.cfg()
        rng = np.random.default_rng(711)
        cal, y = rng.normal(size=100), rng.normal(size=90)
        cr = original.simulated_revisions(cal, rng, cfg)
        rev = original.simulated_revisions(y, rng, cfg)
        altered = y.copy()
        altered[30] = 100
        before = run_stream(cal, cr, y, rev, cfg, 'learned_risk', keep=True)[1:3]
        after = run_stream(cal, cr, altered, rev, cfg, 'learned_risk', keep=True)[1:3]
        # Release values held fixed. Outcome 30 becomes available at clock 54.
        for a, b in zip(before, after):
            cutoff = lambda r: r.get('issued_at', r.get('clock')) < 54
            self.assertEqual([r for r in a if cutoff(r)], [r for r in b if cutoff(r)])

    def test_convex_score_does_not_imply_coverage(self):
        y = np.array([0, 1, 2])
        probabilities = np.array([0.2, 0.6, 0.2])
        coverage = lambda lo, hi: float(probabilities @ ((y >= lo) & (y <= hi)))
        self.assertAlmostEqual(coverage(0, 1), 0.8)
        self.assertAlmostEqual(coverage(1, 2), 0.8)
        self.assertAlmostEqual(coverage(0.5, 1.5), 0.6)
        score = v2.interval_score(y, 0.5, 1.5, 0.2)
        average = (v2.interval_score(y, 0, 1, 0.2)+v2.interval_score(y, 1, 2, 0.2))/2
        self.assertTrue(np.all(score <= average+1e-12))

    def test_v2_baseline_equivalence(self):
        cfg = self.cfg()
        cfg.update(trust_window=800, trust_ridge=5.0, trust_history_fit_fraction=0.6)
        rng = np.random.default_rng(49)
        cal, y = rng.normal(size=130), rng.normal(size=90)
        cr = original.simulated_revisions(cal, rng, cfg)
        rev = original.simulated_revisions(y, rng, cfg)
        centers = np.ones(len(y))*2.5
        _, emitted, _, _ = run_stream(cal, cr, y, rev, cfg, 'learned_risk', centers=centers, keep=True)
        for name in ['fixed_support', 'shared_wait_support', 'shared_replace_support', 'tail_replace_support']:
            _, old, _ = v2.run_stream(cal, cr, y, rev, cfg, name, 'learned_risk', centers=centers, keep=True)
            new = [r for r in emitted if r['method'] == name]
            np.testing.assert_allclose([[r['lower'], r['upper']] for r in new],
                                       [[r['lower'], r['upper']] for r in old], rtol=0, atol=1e-14)


if __name__ == '__main__':
    unittest.main()
