import unittest
import numpy as np
from run import TinySharedNetwork, kl_project, ReleaseLedger, select_arm, ARMS, synthetic_market, empirical_market


class MethodChecks(unittest.TestCase):
    def test_network_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(1)
        net = TinySharedNetwork(4, 3, 2)
        X, Y = rng.normal(size=(7, 4)), rng.normal(size=(7, 3))
        weights = np.array([1., .25, .25])
        _, grads = net.gradients(X, Y, weights)
        for field, position in [("W", (2, 1)), ("b", (2,)), ("V", (1, 2)), ("c", (0,))]:
            arr = getattr(net, field)
            original = arr[position]
            arr[position] = original + 1e-6
            plus, _ = net.gradients(X, Y, weights)
            arr[position] = original - 1e-6
            minus, _ = net.gradients(X, Y, weights)
            arr[position] = original
            self.assertAlmostEqual((plus - minus) / 2e-6, grads[field][position], places=7)

    def test_auxiliary_weight_is_equal(self):
        for name in ("A", "B", "AB"):
            self.assertEqual(ARMS[name][1:].sum(), 1.)

    def test_unsupported_horizon_is_rejected_before_data_use(self):
        with self.assertRaises(ValueError):
            synthetic_market(1, {"horizon_steps": 3})
        with self.assertRaises(ValueError):
            empirical_market("does_not_exist.csv", {"horizon_steps": 3})

    def test_projection_has_both_marginals(self):
        prior = np.array([.2, .3, .5])
        release = np.array([.1, .2, .3, .4])
        raw = np.array([[.7, .2, .1], [.1, .7, .2], [.1, .1, .8], [.3, .3, .4]])
        child, err, _ = kl_project(prior, release, raw)
        self.assertLess(err, 1e-10)
        np.testing.assert_allclose(child.sum(1), 1., atol=1e-9)
        np.testing.assert_allclose(release @ child, prior, atol=1e-10)

    def test_projection_identity_when_already_coherent(self):
        release = np.array([.4, .6])
        raw = np.array([[.1, .2, .7], [.6, .3, .1]])
        child, _, _ = kl_project(release @ raw, release, raw)
        np.testing.assert_allclose(child, raw, atol=1e-10)

    def test_projection_rejects_zero_support(self):
        with self.assertRaises(ValueError):
            kl_project([.5, .5], [.5, .5], [[1., 0.], [.2, .8]])

    def test_projection_rejects_invalid_solver_controls(self):
        for controls in ({"max_iterations": 0}, {"tolerance": 0.}, {"tolerance": float("nan")}):
            with self.assertRaises(ValueError):
                kl_project([.5, .5], [.5, .5], [[.7, .3], [.2, .8]], **controls)

    def test_repeated_projection_inherits_normalized_prior(self):
        rng = np.random.default_rng(12)
        prior = rng.dirichlet(np.ones(8))
        for stage in range(30):
            release = rng.dirichlet(np.ones(4))
            raw = rng.dirichlet(np.ones(8), size=4)
            child, error, _ = kl_project(prior, release, raw)
            self.assertLessEqual(error, 1e-11)
            prior = child[stage % 4]
            self.assertAlmostEqual(prior.sum(), 1., places=14)

    def test_duplicate_event_is_idempotent(self):
        ledger = ReleaseLedger([.4, .6], "target1", "v1")
        raw = np.array([[.7, .3], [.2, .8]])
        first = ledger.update("release1", 0, [.5, .5], raw, "target1", "v1")
        duplicate = ledger.update("release1", 0, [.2, .8], raw, "target1", "v1")
        np.testing.assert_array_equal(first, duplicate)
        second = ledger.update("release2", 1, [.5, .5], raw, "target1", "v1")
        self.assertFalse(np.array_equal(first, second))

    def test_conflicting_duplicate_and_invalid_category_rejected(self):
        ledger = ReleaseLedger([.4, .6], "target1", "v1")
        raw = np.array([[.7, .3], [.2, .8]])
        ledger.update("release1", 0, [.5, .5], raw, "target1", "v1", "digestA")
        for event, digest in [(1, "digestA"), (0, "digestB"), (3, "digestA")]:
            with self.assertRaises(ValueError):
                ledger.update("release1", event, [.5, .5], raw, "target1", "v1", digest)

    def test_target_version_changes_rejected(self):
        ledger = ReleaseLedger([.4, .6], "target1", "v1")
        with self.assertRaises(ValueError):
            ledger.update("release1", 0, [.5, .5], [[.7, .3], [.2, .8]], "target2", "v1")

    def test_guard_rejects_mean_improving_regression(self):
        cfg = {"path_probabilities": [.85, .05, .05, .05], "guard_block_size": 8,
               "guard_standard_error_multiplier": 1.28, "guard_relative_tolerance": .01}
        losses = {"none": np.ones((4, 64)), "A": np.tile([.8, 1.2, 1.2, 1.2], (64, 1)).T}
        self.assertEqual(select_arm(losses, cfg, False)[0], "A")
        self.assertEqual(select_arm(losses, cfg, True)[0], "none")


if __name__ == "__main__":
    unittest.main()
