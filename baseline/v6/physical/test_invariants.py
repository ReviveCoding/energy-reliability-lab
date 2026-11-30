"""Mathematical, observation-budget and immutable-contract checks for v6."""
import itertools
import json
from pathlib import Path
import unittest
import numpy as np
from scipy.stats import norm, chi2
import core
from core import v5, ref, legacy

CFG = json.loads((Path(__file__).resolve().parent/'protocol.json').read_text())


def make_moment(seed=41, one_sided=False):
    r = np.random.default_rng(seed)
    reference = r.normal(0, .1, 12)
    directions = r.normal(0, .2, (12, 2))
    method = 'direction1_one_sided_uniform' if one_sided else 'direction2_trace_grid'
    plan = core.make_plan(reference, directions, np.full(12, 1/12), .04, 36, method)
    means = reference + directions@np.array([.25, .4]) + r.normal(0, .01, 12)
    return plan, core.moments(plan, means, .04, .025, one_sided)


class Invariants(unittest.TestCase):
    def test_plan_is_copy_and_immutable(self):
        r = np.arange(12, dtype=float); d = np.column_stack((r, r+1)); w = np.full(12, 1/12)
        p = core.make_plan(r, d, w, .04, 24, 'direction1_one_sided_contrast')
        before = p.reference.copy(); r[:] = -100; d[:] = 0; w[:] = 0
        np.testing.assert_array_equal(p.reference, before)
        for a in (p.reference, p.directions, p.weights, p.counts):
            with self.assertRaises(ValueError): a.flat[0] = 123

    def test_all_prespecified_splits_are_feasible_and_exact_cost(self):
        for budget, fraction in itertools.product(CFG['total_budgets'], CFG['fit_fractions']):
            nf = int(budget*fraction); nc = budget-nf
            self.assertEqual(nf+nc, budget); self.assertGreaterEqual(nc, CFG['certificate_menu_size'])
            import run
            meta = run.metadata(1, 'test', 0., budget, fraction, 'test', nf, nt_cert=nc)
            rows = run.costs(meta)
            self.assertEqual(sum(x['stage_pairs'] for x in rows), budget)
            self.assertEqual(sum(x['stage_physical_rollouts'] for x in rows), 2*budget)
            with self.assertRaises(AssertionError): run.metadata(1, 'test', 0., budget, fraction, 'test', nf, nt_cert=nc+1)

    def test_scalar_integer_allocation_is_exact(self):
        w = np.array([.2, .3, .5]); d = np.array([.2, 1., 3.]); sigma = .04; total = 10
        actual = v5.allocate(w, d, sigma, total, 'contrast')
        a = w*w*d*d*sigma*sigma
        optimal = min(sum(a/np.array([i, j, total-i-j]))
                      for i in range(1, total-1) for j in range(1, total-i))
        self.assertAlmostEqual(float(sum(a/actual)), float(optimal), places=15)

    def test_one_sided_critical_is_smaller(self):
        p, one = make_moment(one_sided=True)
        two = core.moments(p, p.reference+np.linspace(0, .1, 12), .04, .025, False)
        self.assertAlmostEqual(one['critical'], norm.ppf(.975))
        self.assertAlmostEqual(two['critical'], np.sqrt(chi2.ppf(.975, 1)))
        self.assertLess(one['critical'], two['critical'])

    def test_one_sided_fixed_candidate_equals_original_scalar_bound(self):
        p, _ = make_moment(one_sided=True)
        means = p.reference + np.linspace(-.05, .08, 12)
        moment = core.moments(p, means, .04, .025, True)
        actual = core.bound(np.ones(1), moment)
        expected = v5.scalar_bound(p.reference+p.directions[:, 0], p.reference, means, p.counts, p.weights, .04, .025, 1e-5)
        for name in ('estimate', 'upper', 'standard_error', 'radius'):
            self.assertAlmostEqual(actual[name], expected[name], places=14)

    def test_rank1_analytic_minimizer_matches_dense_interval(self):
        for seed in range(8):
            _, moment = make_moment(seed, one_sided=True)
            lam = core.rank1_minimizer(moment)
            grid = np.linspace(0, 1, 10001)
            s, g, v = moment['second'][0, 0], moment['mean'][0], moment['covariance'][0, 0]
            values = grid**2*s-2*grid*g+2*moment['critical']*grid*np.sqrt(v)
            self.assertLessEqual(core.bound(lam, moment)['upper'], float(values.min())+1e-12)

    def test_positive_rank1_event_controls_every_selected_weight(self):
        p, moment = make_moment(one_sided=True)
        radius = moment['critical']*np.sqrt(moment['covariance'][0, 0])
        true_g = moment['mean']-radius*.99
        for lam in np.linspace(0, 1, 31):
            actual = float(lam**2*moment['second'][0, 0]-2*lam*true_g[0])
            self.assertLessEqual(actual, core.bound([lam], moment)['upper']+1e-14)

    def test_joint_ellipsoid_controls_entire_simplex(self):
        _, moment = make_moment()
        v = moment['covariance']; l = np.linalg.cholesky(v)
        for angle in np.linspace(0, 2*np.pi, 11):
            true_g = moment['mean'] - .999*moment['critical']*(l@np.array([np.cos(angle), np.sin(angle)]))
            for i in range(11):
                for j in range(11-i):
                    lam = np.array([i, j])/10
                    actual = lam@moment['second']@lam-2*lam@true_g
                    self.assertLessEqual(float(actual), core.bound(lam, moment)['upper']+1e-12)

    def test_dimension_is_not_reduced_for_nearly_collinear_directions(self):
        x = np.linspace(-.5, .5, 12); d = np.column_stack([x, x+1e-10*np.arange(12)**2])
        p = core.make_plan(np.zeros(12), d, np.full(12, 1/12), .04, 36, 'direction2_trace_grid')
        m = core.moments(p, x*.3, .04, .025)
        self.assertEqual(m['critical_df'], 2)
        self.assertAlmostEqual(m['critical'], np.sqrt(chi2.ppf(.975, 2)))

    def test_continuous_retains_grid_and_constraints(self):
        for seed in range(12):
            _, moment = make_moment(seed)
            x, stats = core.continuous_simplex(moment)
            self.assertGreaterEqual(x.min(), 0); self.assertLessEqual(x.sum(), 1+1e-12)
            self.assertLessEqual(stats['continuous_minus_grid_upper'], 1e-13)
            dense = core.simplex_grid(moment, 200)
            self.assertLessEqual(core.bound(x, moment)['upper'], core.bound(dense, moment)['upper']+1e-8)

    def test_continuous_has_correct_interior_analytic_solution_without_noise(self):
        moment = {'second': np.array([[2., .2], [.2, 1.]]), 'mean': np.array([.3, .2]),
                  'covariance': np.zeros((2, 2)), 'critical': 2.5, 'critical_df': 2}
        expected = np.linalg.solve(moment['second'], moment['mean'])
        actual, _ = core.continuous_simplex(moment)
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0)

    def test_convex_objective_jensen_inequality(self):
        _, moment = make_moment()
        a, b = np.array([.1, .7]), np.array([.6, .05])
        for q in np.linspace(0, 1, 11):
            self.assertLessEqual(core.bound(q*a+(1-q)*b, moment)['upper'],
                                 q*core.bound(a, moment)['upper']+(1-q)*core.bound(b, moment)['upper']+1e-13)

    def test_unknown_or_invalid_dimensions_are_rejected(self):
        p, moment = make_moment()
        with self.assertRaises(ValueError): core.moments(p, p.reference, .04, .025, True)
        with self.assertRaises(ValueError): core.rank1_minimizer(moment)
        with self.assertRaises(ValueError): core.moments(p, np.full(12, np.nan), .04, .025)

    def test_target_observations_can_reject_source_favorable_direction(self):
        p = core.make_plan(np.zeros(12), np.ones((12, 2)), np.full(12, 1/12), .04, 72, 'direction1_one_sided_contrast')
        source, _ = core.decide(p, np.full(12, .7), .04, .025, 1e-5)
        target, _ = core.decide(p, np.full(12, -.7), .04, .025, 1e-5)
        self.assertTrue(source['accepted']); self.assertFalse(target['accepted'])
        self.assertEqual(target['deployed_weights'][0], 0)
        # Functions receive observable means, never an oracle regime flag.

    def test_zero_direction_abstains(self):
        p = core.make_plan(np.zeros(12), np.zeros((12, 2)), np.full(12, 1/12), .04, 24, 'direction1_one_sided_uniform')
        outcome, _ = core.decide(p, np.ones(12), .04, .025, 1e-5)
        self.assertFalse(outcome['accepted']); self.assertEqual(outcome['upper'], 0.)

    def test_anchor_and_incremental_constraints_survive_mixing(self):
        generator = np.random.default_rng(777)
        bank = ref.make_bank(generator, 72); z = v5.response(bank)
        y = legacy.residual_response(bank, 3.)+generator.normal(0, .04, 72)
        models = [v5.fit_gray(z, y, .04, kind, CFG['gray_box'], True, 4., 4.) for kind in ('gray4', 'gray6_soc', 'gray7')]
        mixed = v5.mix_models(models[0], models[1:], [.3, .6], CFG['gray_box'])
        s, temp, u, _, ns = ref.anchor_system()
        self.assertLess(abs(v5.correction(mixed, s, temp, u, ns)).max(), 1e-12)
        test = ref.make_bank(generator, 128)
        for _, (target, degraded) in legacy.factorial_banks(test).items():
            stats = v5.evaluate(mixed, target, 3., degraded, ns)
            self.assertEqual(stats['increment_violation_rate'], 0.)
            self.assertEqual(stats['operating_violation_rate'], 0.)

    def test_direct_pair_noise_has_no_extra_sqrt_two(self):
        p = core.make_plan(np.zeros(12), np.ones((12, 2)), np.full(12, 1/12), .04, 48, 'direction1_one_sided_uniform')
        m = core.moments(p, np.ones(12), .04, .025, True)
        expected = .04**2/48
        self.assertAlmostEqual(m['covariance'][0, 0], expected, places=16)

    def test_risk_difference_algebra_matches_direct_squared_error(self):
        p, moment = make_moment()
        truth = np.linspace(-.2, .15, 12)
        g = p.directions.T@(p.weights*(truth-p.reference))
        for lam in ([0, 0], [.2, .3], [.8, .2]):
            lam = np.array(lam)
            predicted = p.reference+p.directions@lam
            direct = p.weights@((predicted-truth)**2-(p.reference-truth)**2)
            self.assertAlmostEqual(float(direct), float(lam@moment['second']@lam-2*lam@g), places=14)


if __name__ == '__main__': unittest.main(verbosity=2)
