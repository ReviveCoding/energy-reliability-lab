"""Mechanism invariants, mathematical edge cases, and leakage boundaries."""
import unittest
import numpy as np
from deviceguard import (clip_households, private_step, poisson_gaussian_rdp, privacy_bound,
                         Households, sufficient_statistics, distortion, generate_households,
                         public_standardize)


class MechanismTests(unittest.TestCase):
    def test_whitened_sensitivity_and_identity(self):
        rng = np.random.default_rng(41)
        g = rng.normal(size=(40, 7)) * 4
        m = np.geomspace(.05, 4, 7)
        clipped, _ = clip_households(g, m, 1.3)
        self.assertLessEqual(np.max(np.linalg.norm(clipped / np.sqrt(m), axis=1)), 1.3 + 1e-12)
        standard = g * np.minimum(1, 1.3 / np.linalg.norm(g, axis=1))[:, None]
        np.testing.assert_allclose(clip_households(g, np.ones(7), 1.3)[0], standard)

    def test_no_clip_no_noise_recovers_gradient_step(self):
        rng = np.random.default_rng(12)
        g = rng.normal(size=(12, 5)) * .01
        w = rng.normal(size=5)
        actual, _ = private_step(w, g, np.geomspace(.1, 3, 5), np.zeros(5), 1, 0, .2, 16)
        np.testing.assert_allclose(actual, w - .2 * g.sum(axis=0) / 16)

    def test_empty_poisson_batch_still_adds_noise(self):
        w = np.zeros(2)
        got, scales = private_step(w, np.empty((0, 2)), np.array([1., 4.]), np.ones(2), 1, 2, .1, 4)
        np.testing.assert_allclose(got, [-.05, -.1])
        self.assertEqual(len(scales), 0)

    def test_rdp_edges_and_monotonicity(self):
        orders = np.arange(2, 30)
        np.testing.assert_array_equal(poisson_gaussian_rdp(0, 2, orders), np.zeros(len(orders)))
        np.testing.assert_allclose(poisson_gaussian_rdp(1, 2, orders), orders / 8)
        self.assertEqual(privacy_bound(0, 2, 20, 1e-6)["epsilon"], 0)
        self.assertTrue(np.all(poisson_gaussian_rdp(.1, 2, orders) >= poisson_gaussian_rdp(.05, 2, orders) - 1e-14))
        self.assertTrue(np.all(poisson_gaussian_rdp(.1, 2, orders) >= poisson_gaussian_rdp(.1, 3, orders) - 1e-14))
        self.assertGreater(privacy_bound(.1, 2, 40, 1e-6)["epsilon"], privacy_bound(.1, 2, 20, 1e-6)["epsilon"])

    def test_whole_household_average_is_window_duplication_invariant(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(3, 4, 2, 6, 5))
        y = rng.normal(size=(4, 2, 6))
        d = Households([str(x) for x in range(4)], x, y)
        duplicated = Households(d.ids, np.repeat(x, 3, axis=2), np.repeat(y, 3, axis=1))
        one = sufficient_statistics(d, np.array([.6, .2, .2]))
        many = sufficient_statistics(duplicated, np.array([.6, .2, .2]))
        for a, b in zip(one, many):
            np.testing.assert_allclose(a, b, atol=1e-14)

    def test_exact_output_distortion_against_monte_carlo(self):
        rng = np.random.default_rng(62)
        g = rng.normal(size=(1, 8, 4))
        a = rng.normal(size=(10, 4))
        h = (a.T @ a)[None, ...]
        m = np.array([.1, .4, 1., 2.])
        expected = distortion(m, g, h, .8, 2, .1, 8)["total"][0]
        clipped, _ = clip_households(g[0], m, .8)
        diff = -.1 * (clipped.sum(axis=0) - g[0].sum(axis=0)) / 8
        noise = -.1 * 2 * .8 / 8 * rng.normal(size=(60000, 4)) * np.sqrt(m)
        observed = np.mean(np.sum(((noise + diff) @ a.T) ** 2, axis=1))
        self.assertLess(abs(observed / expected - 1), .02)

    def test_noise_covariance(self):
        rng = np.random.default_rng(10)
        m = np.array([.1, .6, 2.0])
        samples = rng.normal(size=(100000, 3)) * np.sqrt(m)
        cov = np.cov(samples, rowvar=False)
        np.testing.assert_allclose(np.diag(cov), m, rtol=.02)
        self.assertLess(np.max(np.abs(cov - np.diag(np.diag(cov)))), .015)

    def test_public_transform_ignores_private_values(self):
        args = dict(n=8, windows=2, horizon=24, scenario="matched")
        public = generate_households(np.random.default_rng(1), prefix="P", private_population=False, **args)
        private = generate_households(np.random.default_rng(2), prefix="T", private_population=True, **args)
        self.assertFalse(set(public.ids) & set(private.ids))
        original_mean = public.x.reshape(-1, 10).mean(0)
        private.x *= 1e6
        stats = public_standardize(public, [public, private])
        np.testing.assert_allclose(stats["feature_mean"][1:], original_mean[1:])
        self.assertEqual(set(stats["fit_ids"]), set(public.ids))


if __name__ == "__main__":
    unittest.main()
