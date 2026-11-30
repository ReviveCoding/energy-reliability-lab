"""Focused invariants for the representation and new public rollout selector."""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import copy
import json
import unittest
from pathlib import Path

import numpy as np

import reference_v1 as ref
import deviceguard_v2 as v2


class V2Tests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(Path(__file__).with_name("protocol.json").read_text())

    def data(self, seed=7, tag=1, n=12):
        return v2.make_data(seed, tag, n, f"test_{tag}", self.config)

    def test_interaction_preserves_data_and_separates_slopes(self):
        raw = self.data()
        shared = v2.represent(raw, "shared_slope")
        interacting = v2.represent(raw, "state_interaction")
        np.testing.assert_array_equal(interacting.x[..., :10], raw.x)
        np.testing.assert_array_equal(interacting.y, shared.y)
        self.assertEqual(interacting.ids, shared.ids)
        np.testing.assert_array_equal(interacting.x[..., 10], raw.x[..., 5] * raw.x[..., 6])
        np.testing.assert_array_equal(interacting.x[0, ..., 10], 0)
        np.testing.assert_array_equal(interacting.x[2, ..., 10], 0)
        w = np.zeros(11)
        w[5], w[10] = .8, -.45
        pred = np.einsum("shwtd,d->shwt", interacting.x, w)
        np.testing.assert_allclose(pred[0], .8 * raw.x[0, ..., 5])
        np.testing.assert_allclose(pred[1], .35 * raw.x[1, ..., 5])

    def test_vectorized_rollout_equals_reference_including_empty_batch(self):
        config = copy.deepcopy(self.config)
        config["private_mechanism"]["steps"] = 7
        data = v2.represent(self.data(n=9), "state_interaction")
        ref.public_standardize(data, [data])
        hh, b = ref.sufficient_statistics(data, np.array(config["train_state_weights"]))
        start = np.zeros(11)
        random = np.random.default_rng(45)
        masks = random.random((7, 9)) < .3
        masks[0] = False
        noise = random.normal(size=(7, 11))
        diagonals = np.exp(random.uniform(-1, 1, (3, 11)))
        ws, diagnostics = v2.train_many(hh, b, start, diagonals, masks, noise, config)
        for i, diagonal in enumerate(diagonals):
            expected, diagnostic = ref.train(hh, b, start, diagonal, masks, noise, config)
            np.testing.assert_allclose(ws[i], expected, rtol=1e-12, atol=1e-12)
            self.assertAlmostEqual(diagnostics["clipping_rate"][i], diagnostic["clipping_rate"])

    def test_quadratic_validation_equals_direct_mse(self):
        data = v2.represent(self.data(), "state_interaction")
        ref.public_standardize(data, [data])
        weights = np.random.default_rng(10).normal(size=(4, 11))
        risks = v2.state_mse(weights, v2.prediction_statistics(data))
        for i, w in enumerate(weights):
            expected = ref.evaluate(w, data)
            np.testing.assert_allclose(risks[i], [expected[f"mse_{s}"] for s in v2.STATES], rtol=1e-12)

    def test_candidate_families_have_equal_scale_budget_and_bounded_geometry(self):
        isotropic, diagonal, scales = v2.candidate_pools(11, 11, self.config)
        self.assertEqual(isotropic.shape, (65, 11))
        self.assertEqual(diagonal.shape, isotropic.shape)
        low, high = self.config["geometry"]["diagonal_eigenvalue_bounds"]
        self.assertGreaterEqual(diagonal.min(), low)
        self.assertLessEqual(diagonal.max(), high)
        np.testing.assert_allclose(np.exp(np.log(diagonal).mean(axis=1)), scales, rtol=1e-12)
        self.assertTrue(np.any(np.all(diagonal == 1, axis=1)))
        self.assertGreater(np.max(np.std(diagonal, axis=1)), 0)

    def test_same_gaussian_first_ten_coordinates_across_representations(self):
        a, b = v2.draws(11, 400, 256, 10, self.config)
        c, d = v2.draws(11, 400, 256, 11, self.config)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d[:, :10])

    def test_whole_household_aggregation_and_sensitivity_for_interaction(self):
        data = v2.represent(self.data(n=6), "state_interaction")
        weights = np.array(self.config["train_state_weights"])
        hh, b = ref.sufficient_statistics(data, weights)
        duplicated = ref.Households(data.ids, np.repeat(data.x, 2, axis=2), np.repeat(data.y, 2, axis=1))
        hd, bd = ref.sufficient_statistics(duplicated, weights)
        np.testing.assert_allclose(hh, hd, atol=1e-12)
        np.testing.assert_allclose(b, bd, atol=1e-12)
        diagonal = np.geomspace(.05, 4, 11)
        g = np.einsum("hij,j->hi", hh, np.ones(11)) - b
        clipped, _ = ref.clip_households(g, diagonal, 1)
        self.assertLessEqual(np.linalg.norm(clipped / np.sqrt(diagonal), axis=1).max(), 1 + 1e-12)
        adjacent_difference = clipped.sum(axis=0) - clipped[:-1].sum(axis=0)
        self.assertLessEqual(np.linalg.norm(adjacent_difference / np.sqrt(diagonal)), 1 + 1e-12)

    def test_public_selector_ignores_audit_and_private_data_by_construction(self):
        config = copy.deepcopy(self.config)
        config["private_mechanism"]["steps"] = 4
        config["rollout_selection"].update(steps=4, noise_replicates=1, candidates_per_family=5)
        config["geometry"].update(public_probe_batch_size=4, public_probe_episodes=3,
                                   random_candidates=3, coordinate_passes=1)
        datasets = [v2.represent(self.data(tag=i, n=8), "state_interaction") for i in (1, 2, 3)]
        ref.public_standardize(datasets[0], datasets)
        a, details, candidates, _, _ = v2.choose_public_geometries(17, *datasets, config)
        # Construct and corrupt unrelated private/audit records. They cannot be
        # passed to, or consumed by, the selector's API.
        unrelated = self.data(tag=88)
        unrelated.y[:] = 1e12
        unrelated.x[:] = -1e12
        b, _, _, _, _ = v2.choose_public_geometries(17, *datasets, config)
        self.assertEqual(v2.digest_geometry(a), v2.digest_geometry(b))
        for family in ("isotropic", "diagonal"):
            candidates_for_family = [r for r in candidates if r["family"] == family]
            picked = [r for r in candidates_for_family if r["selected"]]
            self.assertEqual(len(picked), 1)
            self.assertAlmostEqual(picked[0]["validation_worst_objective"],
                                   min(r["validation_worst_objective"] for r in candidates_for_family))
        self.assertTrue(details["geometry_selection_completed_before_private_generation"])

    def test_privacy_recipe_retains_original_budget(self):
        pc = self.config["private_mechanism"]
        bound = ref.privacy_bound(pc["poisson_probability"], pc["noise_multiplier"],
                                 pc["steps"], pc["delta"], pc["rdp_integer_orders"][1])
        self.assertAlmostEqual(bound["epsilon"], 5.22478195876979, places=11)
        self.assertEqual(bound["order"], 6)

    def test_public_reference_is_identical_across_representations(self):
        raw = [self.data(tag=i, n=9) for i in (1, 2, 3)]
        fitted = []
        for representation in self.config["representations"]:
            datasets = [v2.represent(data, representation) for data in raw]
            ref.public_standardize(datasets[0], datasets)
            fitted.append(v2.fit_public_statewise_reference(datasets))
        np.testing.assert_allclose(fitted[0], fitted[1], rtol=1e-12, atol=1e-12)

    def test_paired_summary_retains_control_metadata(self):
        from run import difference_record
        result = difference_record(np.array([1., -1., 1., -1.]), np.ones(4),
                                   candidate="rollout_diagonal", control="identity")
        self.assertEqual(result["control"], "identity")
        self.assertEqual(result["mean_difference"], 0)
        self.assertEqual(result["wins"], 2)
        self.assertLess(result["ci95_low"], 0)
        self.assertGreater(result["ci95_high"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
