from __future__ import annotations
import json, unittest
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import softmax
from scipy.stats import norm, multivariate_normal
from reference import v6, v5, v4, tails, IssuedMixture
from local_loss import endpoint_matrix
from oracle import KnownLaw, controlled_track
from methods import run_stream


def config():
    cfg = json.loads((Path(__file__).parent/'protocol.json').read_text())
    return cfg | dict(tail_refit_period=32, tail_minimum=12, tail_maxiter=25)


class TestKnownLaw(unittest.TestCase):
    def test_gaussian_posterior_closed_form(self):
        law = KnownLaw((1.,), (0.,), (1.,), 'independent', 100)
        p, mu, var = law.posterior(0, 1, [.85])
        expected_var = 1/(1+1/.65**2)
        self.assertAlmostEqual(var[0], expected_var)
        self.assertAlmostEqual(mu[0], expected_var*.7/.65**2)
        np.testing.assert_allclose(p, [1.])

    def test_mixture_posterior_matches_numerical_integration(self):
        law = KnownLaw((.75, .25), (-.45, 1.35), (.45**2, .65**2), 'correlated', 100)
        r = np.array([.7, .3]); lo, hi = -.1, 1.1
        noise = np.array([[.65**2, .65*.45*.9], [.65*.45*.9, .45**2]])
        def density(y):
            prior = .75*norm.pdf(y, -.45, .45)+.25*norm.pdf(y, 1.35, .65)
            return prior*multivariate_normal.pdf(r, [y+.15, y+.03], noise)
        z = quad(density, -8, 8, epsabs=1e-12)[0]
        expected = [quad(density, -8, lo, epsabs=1e-12)[0]/z,
                    quad(density, hi, 8, epsabs=1e-12)[0]/z]
        np.testing.assert_allclose(law.tails(0, 2, r, lo, hi), expected, atol=1e-10)

    def test_duplicate_release_adds_no_information(self):
        law = KnownLaw((.75, .25), (-.45, 1.35), (.45**2, .65**2), 'duplicate', 100)
        np.testing.assert_array_equal(law.tails(0, 1, [.3], -1, 1), law.tails(0, 2, [.3, .3], -1, 1))

    def test_uninformative_and_no_release_recover_prior(self):
        law = KnownLaw((.75, .25), (-.45, 1.35), (.45**2, .65**2), 'uninformative', 100)
        np.testing.assert_array_equal(law.tails(0, 0, [], -1, 1), law.tails(0, 2, [-10, 20], -1, 1))

    def test_no_unarrived_release_argument(self):
        law = KnownLaw((1.,), (0.,), (1.,), 'independent', 100)
        with self.assertRaises(ValueError): law.tails(0, 1, [.2, .3], -1, 1)
        with self.assertRaises(ValueError): law.tails(0, 3, [.2, .3, .4], -1, 1)

    def test_known_bias_shift_is_subtracted(self):
        law = KnownLaw((1.,), (0.,), (1.,), 'release_bias_shift', 100)
        np.testing.assert_allclose(law.tails(40, 2, [.2, .4], -1, 1), law.tails(60, 2, [1., 1.2], -1, 1), atol=1e-14)


class TestEndpointMetric(unittest.TestCase):
    def setUp(self):
        self.issue = IssuedMixture.freeze(0, [[-1, 1], [-.2, 2], [-2, 1.5]], [.2, .3, .5], .2)

    def test_local_endpoint_derivative(self):
        issue = self.issue; s, rate = 2.3, .17
        e = np.array([.2, -.1]); eps = 1e-5
        j = (2/issue.alpha)*np.column_stack([issue.experts[:, 0], -issue.experts[:, 1]])
        def endpoint(t):
            w = softmax(np.log(issue.weights)-rate*t*(j@e)/s)
            return (w@issue.experts)/s
        derivative = (endpoint(eps)-endpoint(-eps))/(2*eps)
        self.assertAlmostEqual(float(e@endpoint_matrix(issue, s, rate)@e), float(np.mean(derivative**2)), places=12)

    def test_psd_and_translation_invariant(self):
        m = endpoint_matrix(self.issue, 2.3, .17)
        self.assertGreaterEqual(np.linalg.eigvalsh(m).min(), -1e-12)
        shifted = IssuedMixture.freeze(0, self.issue.experts+20, self.issue.weights, .2)
        np.testing.assert_allclose(m, endpoint_matrix(shifted, 2.3, .17), atol=1e-12)

    def test_identical_experts_or_zero_rate_zero_metric(self):
        issue = IssuedMixture.freeze(0, [[-1, 2]]*3, [.2, .3, .5], .2)
        np.testing.assert_allclose(endpoint_matrix(issue, 1., .2), 0., atol=1e-30)
        np.testing.assert_array_equal(endpoint_matrix(self.issue, 1., 0.), np.zeros((2, 2)))


class TestLiveStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = config(); rng = np.random.default_rng(411)
        cls.cal = rng.normal(size=100); cls.y = rng.normal(size=90)
        cls.cr, cls.rel = v4.make_releases(cls.cal, cls.y, 433, cls.cfg, 'independent')
        cls.law = KnownLaw((1.,), (0.,), (1.,), 'independent', len(cls.y))
        cls.result = run_stream(cls.cal, cls.cr, cls.y, cls.rel, cls.cfg, law=cls.law)

    def test_frozen_v6_arms_and_experts_identical(self):
        old = v6.run_stream(self.cal, self.cr, self.y, self.rel, self.cfg)[-1]
        mapping = {e: e for e in self.cfg['experts']}; mapping['mix_uniform'] = 'mix_uniform'
        for name in ['matured', 'gaussian', 'brier', 'geometry']:
            mapping['gradient_'+name] = 'gradient_'+name+'_eta1p0'
        for new, previous in mapping.items():
            np.testing.assert_allclose(self.result[-1][new], old[previous], rtol=0, atol=1e-13)

    def test_future_targets_cannot_change_live_decisions(self):
        y = self.y.copy(); y[35:] += 12
        changed = run_stream(self.cal, self.cr, y, self.rel, self.cfg, law=self.law)[-1]
        for name, a in self.result[-1].items():
            np.testing.assert_array_equal(a[:59], changed[name][:59])

    def test_unarrived_second_release_cannot_change_live_decisions(self):
        rel = self.rel.copy(); rel[35:, 1] += 12
        changed = run_stream(self.cal, self.cr, self.y, rel, self.cfg, law=self.law)[-1]
        for name, a in self.result[-1].items():
            np.testing.assert_array_equal(a[:43], changed[name][:43])

    def test_oracle_does_not_change_deployable_arms(self):
        no_oracle = run_stream(self.cal, self.cr, self.y, self.rel, self.cfg)[-1]
        for name, bounds in no_oracle.items():
            np.testing.assert_array_equal(bounds, self.result[-1][name])

    def test_direct_learners_same_matured_training_budget(self):
        rows = {r['method']: r for r in self.result[0]}
        for col in ['tail_fit_calls', 'tail_training_rows']:
            vals = [rows['gradient_'+kind][col] for kind in ['brier', 'geometry', 'endpoint']]
            self.assertEqual(len(set(vals)), 1); self.assertGreater(vals[0], 0)

    def test_ledger_and_issued_interval_integrity(self):
        for row in self.result[0]:
            for key in ['ledger_error', 'drained_ledger_error', 'policy_ledger_error', 'issued_interval_error', 'jensen_violation']:
                self.assertLess(row[key], 1e-8)

    def test_supported_outputs_remain_supported(self):
        rng = np.random.default_rng(51); cal = rng.gamma(2, .4, 100); y = rng.gamma(2, .4, 70)
        cr, rel = v4.make_releases(cal, y, 52, self.cfg, 'independent')
        out = run_stream(cal, cr, y, rel, self.cfg, centers=np.zeros(len(y)))
        for row in out[0]: self.assertEqual(row['support_violation_rate'], 0.)


if __name__ == '__main__':
    unittest.main()
