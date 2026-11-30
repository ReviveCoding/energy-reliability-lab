import json
from pathlib import Path
import unittest
import numpy as np
from methods import (HintLedger, Issued, MaturedTrust, interval_score,
                     project_support, run_stream, tail_probability, original)


class TwinV2Tests(unittest.TestCase):
    def test_whole_hint_replacement_when_trust_changes(self):
        a = np.array([0.1, 0.1])
        ledger = HintLedger(a)
        item = Issued(1, 0, -1, 1)
        ledger.issue(item)
        p1, p2 = np.array([0.7, 0.2]), np.array([0.2, 0.1])
        h1, h2 = a + 0.9 * (p1 - a), a + 0.2 * (p2 - a)
        ledger.replace(1, "one", 1, h1)
        ledger.replace(1, "two", 2, h2)
        np.testing.assert_allclose(ledger.z, h2 - a, atol=1e-15)
        self.assertGreater(np.linalg.norm(0.2 * (p2 - p1) - (h2 - h1)), 0.1)
        ledger.replace(1, "final", 3, [0, 1])
        np.testing.assert_allclose(ledger.z, [-0.1, 0.9], atol=1e-15)
        self.assertEqual(ledger.issues[1], item)

    def test_duplicate_stale_conflict_and_mass(self):
        ledger = HintLedger([0.1, 0.1])
        ledger.issue(Issued(0, 0, -1, 1))
        ledger.replace(0, "final", 3, [1, 0])
        ledger.replace(0, "final", 3, [1, 0])
        ledger.replace(0, "old", 1, [0.2, 0.3])
        np.testing.assert_allclose(ledger.z, [0.9, -0.1])
        with self.assertRaises(ValueError):
            ledger.replace(0, "final", 3, [0, 1])
        for invalid in ([0.9, 0.9], [np.nan, 0], [-0.1, 0.2]):
            with self.assertRaises(ValueError):
                ledger.replace(0, "invalid", 4, invalid)

    def test_nonnegative_support_dominance(self):
        rng = np.random.default_rng(813)
        y = rng.exponential(2, 1000)
        endpoints = np.sort(rng.normal(size=(1000, 2)) * 5, axis=1)
        lo, hi = endpoints.T
        projected = np.array([project_support(a, b, 0) for a, b in endpoints])
        lp, up = projected.T
        self.assertTrue(np.all((y >= lp) & (y <= up) >= ((y >= lo) & (y <= hi))))
        self.assertTrue(np.all(interval_score(y, lp, up, 0.2) <=
                               interval_score(y, lo, hi, 0.2) + 1e-12))

    def test_maturity_guard_and_optimal_beta(self):
        trust = MaturedTrust(0.2, ridge=0)
        with self.assertRaises(ValueError):
            trust.append(1, [0.2, 0.3], [1, 0], matured_at=10, now=9)
        rng = np.random.default_rng(71)
        p = rng.dirichlet([1, 1, 4], 100)[:, :2]
        e = np.eye(3)[rng.integers(3, size=100)][:, :2]
        for pp, ee in zip(p, e):
            trust.append(1, pp, ee, 0, 0)
        beta = trust.beta(1)
        grid = np.linspace(0, 1, 10001)
        h = 0.1 + grid[:, None, None] * (p[None] - 0.1)
        h3 = np.concatenate([h, 1 - h.sum(axis=-1, keepdims=True)], axis=-1)
        e3 = np.concatenate([e, 1 - e.sum(axis=-1, keepdims=True)], axis=-1)
        loss = ((h3 - e3) ** 2).sum(axis=-1).mean(axis=-1)
        self.assertLessEqual(abs(beta - grid[np.argmin(loss)]), 0.0001)
        hint, _ = trust.hint(1, [0.8, 0.1])
        self.assertLessEqual(hint.sum(), 1)
        self.assertTrue(np.all(hint >= 0))

    def test_shared_raw_matches_original(self):
        cfg = json.loads((Path(__file__).parent / "protocol.json").read_text())
        old = {"alpha": cfg["alpha"], "eta_normalized_units": cfg["shared_eta"],
               "minimum_width": cfg["minimum_half_width"],
               "release_lags": cfg["release_lags"], "maturity_lag": 24,
               "risk_window": cfg["risk_window"], "risk_refit_period": cfg["risk_refit_period"]}
        rng = np.random.default_rng(73)
        cal, y = rng.normal(size=100), rng.normal(size=150)
        revcal = np.stack([cal + rng.normal(0, 0.7, 100), cal + rng.normal(0, 0.2, 100)], axis=1)
        rev = np.stack([y + rng.normal(0, 0.7, 150), y + rng.normal(0, 0.2, 150)], axis=1)
        for scenario in ("learned_risk", "biased_risk"):
            a, ia, _ = original.run_stream(cal, revcal, y, rev, old, scenario, "replacement", keep_ledger=True)
            b, ib, _ = run_stream(cal, revcal, y, rev, cfg, "shared_replace_raw", scenario, keep=True)
            for metric in ("coverage", "mean_width", "mean_interval_score"):
                self.assertAlmostEqual(a[metric], b[metric], places=12)
            np.testing.assert_allclose([[i["lower"], i["upper"]] for i in ia],
                                       [[i["lower"], i["upper"]] for i in ib], atol=1e-12)
            self.assertLess(b["finite_identity_error"], 1e-12)

    def test_future_labels_do_not_change_earlier_issuance(self):
        cfg = json.loads((Path(__file__).parent / "protocol.json").read_text())
        rng = np.random.default_rng(77)
        cal, y = rng.normal(size=100), rng.normal(size=100)
        cr = np.stack([cal, cal], axis=1)
        releases = np.stack([y + rng.normal(size=100), y], axis=1)
        _, before, _ = run_stream(cal, cr, y, releases, cfg, "tail_trust_support", "learned_risk", keep=True)
        changed = y.copy()
        changed[30:] += 100
        _, after, _ = run_stream(cal, cr, changed, releases, cfg, "tail_trust_support", "learned_risk", keep=True)
        # A changed outcome at issue 30 cannot act until its maturity at 54.
        self.assertEqual(before[:54], after[:54])

    def test_tail_probability_and_interval_score_gradient(self):
        rng = np.random.default_rng(4)
        cal = rng.normal(size=100)
        model = original.MaturedRiskModel(cal, np.stack([cal, cal], axis=1))
        for lo, hi in [(-1, 1), (0, 0), (-10, -9), (9, 10)]:
            p = tail_probability(model, 1, 0, lo, hi)
            self.assertLessEqual(p.sum(), 1 + 1e-14)
        alpha, eps = 0.2, 1e-6
        for y in (-3, 0, 3):
            base = interval_score(y, -1, 1, alpha)
            dl = (interval_score(y, -1-eps, 1, alpha)-base)/eps
            du = (interval_score(y, -1, 1+eps, alpha)-base)/eps
            self.assertAlmostEqual(dl, 1-2/alpha*(y < -1), places=7)
            self.assertAlmostEqual(du, 1-2/alpha*(y > 1), places=7)


if __name__ == "__main__":
    unittest.main()
