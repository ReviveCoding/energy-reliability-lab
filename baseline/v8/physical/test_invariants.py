"""Proof-facing, data-access, cost and immutable-physics tests."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import sys
sys.dont_write_bytecode = True
import inspect
import json
from pathlib import Path
import unittest
import numpy as np
from scipy.stats import norm
import core
from core import ref, legacy, v5
import run

CFG = json.loads((Path(__file__).resolve().parent/'protocol.json').read_text())


def example(k=1):
    r = np.random.default_rng(715)
    reference = r.normal(0, .03, 12)
    directions = r.normal(0, .08, (12, k))
    plan = core.make_plan(reference, reference[:, None]+directions,
                          [f'candidate{j}' for j in range(k)], np.full(12, 1/12), .04, 36, .025)
    y = reference+directions[:, 0]*.7+r.normal(0, .005, 12)
    return plan, y


class Invariants(unittest.TestCase):
    def test_frozen_gray_representation_is_original_physics(self):
        frozen = core.frozen_physics(CFG['gray_box'])
        ns = ref.anchor_system()[-1]
        old = v5.Model('old', np.zeros(ns.shape[1]))
        bank = ref.make_bank(np.random.default_rng(109), 30)
        for b, _ in legacy.factorial_banks(bank).values():
            np.testing.assert_array_equal(v5.predict(frozen, b, ns), v5.predict(old, b, ns))
            for u in (b.u0, b.u1):
                np.testing.assert_array_equal(v5.correction(frozen, b.s0, b.temperature, u, ns),
                                              v5.correction(old, b.s0, b.temperature, u, ns))
        self.assertTrue(frozen.constrained)
        self.assertGreater(frozen.min_slack, 0)

    def test_rejection_restores_exact_frozen_coefficients(self):
        frozen = core.frozen_physics(CFG['gray_box'])
        candidate = v5.Model('gray7', np.array([.001, .0001, -.0002, .0001, 0., 0., 0.]), True, 0.)
        d = np.linspace(.01, .2, 12)
        plan = core.make_plan(np.zeros(12), d, ['fixed'], np.full(12, 1/12), .04, 36, .025)
        decision = core.decide(plan, np.zeros(12), .04, 1e-5)
        self.assertFalse(decision['accepted'])
        result = core.deploy(frozen, [candidate], decision, CFG['gray_box'])
        np.testing.assert_array_equal(result.coefficients, frozen.coefficients)

    def test_plan_arrays_are_frozen_copies(self):
        reference = np.arange(12, dtype=float)
        predictions = reference[:, None]+np.ones((12, 2))
        weights = np.full(12, 1/12)
        plan = core.make_plan(reference, predictions, ['a', 'b'], weights, .04, 36, .025)
        reference[:] = -3; predictions[:] = 9; weights[:] = 0
        np.testing.assert_array_equal(plan.reference, np.arange(12))
        for a in (plan.reference, plan.directions, plan.weights, plan.counts):
            with self.assertRaises(ValueError): a.flat[0] = 7

    def test_single_contrast_integer_allocation_is_variance_optimal(self):
        w = np.array([.2, .3, .5]); d = np.array([.1, .7, 2.]); budget = 10
        plan = core.make_plan(np.zeros(3), d, ['x'], w, .04, budget, .025)
        a = w*w*d*d*.04**2
        expected = min(sum(a/np.array([i, j, budget-i-j]))
                       for i in range(1, budget-1) for j in range(1, budget-i))
        self.assertAlmostEqual(float(sum(a/plan.counts)), float(expected), places=15)

    def test_single_candidate_is_v6_positive_rank1_formula(self):
        plan, y = example()
        out = core.decide(plan, y, .04, 1e-5)
        d, w = plan.directions[:, 0], plan.weights
        s = np.sum(w*d*d); g = np.sum(w*d*(y-plan.reference))
        var = np.sum(w*w*d*d*.04**2/plan.counts)
        expected = np.clip((g-norm.ppf(.975)*np.sqrt(var))/s, 0, 1)
        self.assertAlmostEqual(out['candidate_lambda'][0], expected, places=14)
        self.assertAlmostEqual(out['critical'], norm.ppf(.975), places=14)
        grid = np.linspace(0, 1, 10001)
        upper = s*grid**2-2*g*grid+2*norm.ppf(.975)*np.sqrt(var)*grid
        self.assertLessEqual(out['upper'][0], upper.min()+1e-12)

    def test_family_critical_and_one_shared_audit_budget(self):
        plan, y = example(4)
        result = core.decide(plan, y, .04, 1e-5)
        self.assertEqual(result['family_size'], 4)
        self.assertAlmostEqual(result['alpha_per_candidate'], .025/4)
        self.assertAlmostEqual(result['critical'], norm.ppf(1-.025/4))
        self.assertEqual(plan.counts.sum(), 36)
        self.assertEqual(plan.allocation, 'normalized_contrast_sum')

    def test_bonferroni_event_controls_every_segment_and_selected_weight(self):
        plan, y = example(4)
        out = core.decide(plan, y, .04, 1e-5)
        true_g = out['moment']-.999*out['critical']*np.sqrt(out['variance'])
        for j in range(4):
            for lam in np.r_[np.linspace(0, 1, 101), out['candidate_lambda'][j]]:
                truth = out['second'][j]*lam**2-2*true_g[j]*lam
                bound = out['second'][j]*lam**2-2*out['moment'][j]*lam+2*out['critical']*np.sqrt(out['variance'][j])*lam
                self.assertLessEqual(truth, bound+1e-14)
        self.assertEqual(out['selected_index'], int(np.argmin(out['upper'])))

    def test_zero_directions_reject_without_nan(self):
        plan = core.make_plan(np.zeros(12), np.zeros((12, 4)), list('abcd'), np.full(12, 1/12), .04, 36, .025)
        result = core.decide(plan, np.arange(12), .04, 1e-5)
        self.assertFalse(result['accepted'])
        np.testing.assert_array_equal(result['upper'], np.zeros(4))
        self.assertEqual(result['selected_index'], 0)

    def test_candidate_family_cannot_have_duplicate_names(self):
        with self.assertRaises(ValueError):
            core.make_plan(np.zeros(12), np.ones((12, 2)), ['x', 'x'], np.full(12, 1/12), .04, 36, .025)

    def test_planner_does_not_receive_audit_observations(self):
        names = set(inspect.signature(core.make_plan).parameters)
        self.assertEqual(names, {'reference', 'candidates', 'names', 'weights', 'sigma', 'observations', 'alpha',
                                'allocation', 'certificate_tests'})
        self.assertNotIn('means', names)
        self.assertNotIn('truth', names)

    def test_fit_api_has_no_mechanism_or_degradation_input(self):
        names = set(inspect.signature(core.fit_models).parameters)
        self.assertEqual(names, {'bank', 'outcomes', 'sigma', 'box', 'area_penalty', 'cd_penalty'})

    def test_independent_named_streams_and_shared_prefixes(self):
        a = run.rng(CFG, 9916103, 21).normal(size=72)
        prefix = run.rng(CFG, 9916103, 21).normal(size=36)
        b = run.rng(CFG, 9916103, 31).normal(size=72)
        c = run.rng(CFG, 9916103, 40).normal(size=72)
        np.testing.assert_array_equal(a[:36], prefix)
        self.assertFalse(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))
        self.assertNotEqual('target_fit:matched', 'target_audit:matched')

    def test_pooled_fit_contains_exact_source_and_target_observations(self):
        a = ref.make_bank(np.random.default_rng(20), 72)
        b = ref.make_bank(np.random.default_rng(21), 36)
        pooled = core.concatenate_banks(a, b)
        for field in ('s0', 'temperature', 'u0', 'u1'):
            np.testing.assert_array_equal(getattr(pooled, field)[:72], getattr(a, field))
            np.testing.assert_array_equal(getattr(pooled, field)[72:], getattr(b, field))

    def test_exact_full_and_lower_cost_controls(self):
        for source, target, audit, used, unused in [(72,72,0,144,0),(72,36,36,144,0),
                                                    (72,0,72,144,0),(0,72,0,72,72),
                                                    (0,36,36,72,72),(0,0,0,0,144)]:
            meta = run.metadata(CFG, 1, 'test', 'matched', 'test', source, target, audit)
            self.assertEqual(meta['n_observed_pairs'], used)
            self.assertEqual(meta['unused_pair_budget'], unused)
            self.assertEqual(sum(r['stage_pairs'] for r in run.cost_rows(meta)), used)
            self.assertEqual(meta['n_physical_rollouts'], 2*used)
        with self.assertRaises(AssertionError): run.metadata(CFG, 1, 'test', 'matched', 'test', 72, 72, 1)
        with self.assertRaises(AssertionError): run.metadata(CFG, 1, 'test', 'matched', 'test', 0, 73, 0)

    def test_temperature_support_mismatch_and_controls_preserved(self):
        bank = ref.make_bank(np.random.default_rng(23), 60)
        hot, _ = legacy.factorial_banks(bank)['temperature_only']
        self.assertLessEqual(bank.temperature.max(), 32)
        self.assertGreaterEqual(hot.temperature.min(), 33)
        self.assertLessEqual(hot.temperature.max(), 43)
        np.testing.assert_array_equal(bank.u0, hot.u0)
        np.testing.assert_array_equal(bank.u1, hot.u1)

    def test_fits_and_convex_frozen_mix_keep_constraints_and_anchors(self):
        bank = ref.make_bank(np.random.default_rng(24), 72)
        hot, degraded = legacy.factorial_banks(bank)['temperature_and_degradation']
        y = legacy.residual_response(hot, 3., degraded)+np.random.default_rng(25).normal(0, .04, 72)
        models = core.fit_models(hot, y, .04, CFG['gray_box'])
        ns = ref.anchor_system()[-1]
        frozen = core.frozen_physics(CFG['gray_box'])
        for model in models.values():
            for lam in (0., .3, 1.):
                mixed = v5.mix_models(frozen, [model], [lam], CFG['gray_box'])
                stats = v5.evaluate(mixed, hot, 3., True, ns)
                self.assertGreaterEqual(mixed.min_slack, -1e-8)
                self.assertLess(stats['anchor_max_change_kwh'], 1e-12)
                self.assertEqual(stats['increment_violation_rate'], 0.)
                self.assertEqual(stats['operating_violation_rate'], 0.)

    def test_audit_must_observe_every_menu_point(self):
        with self.assertRaises(ValueError):
            core.make_plan(np.zeros(12), np.ones(12), ['x'], np.full(12, 1/12), .04, 11, .025)

    def test_three_way_pair_budget_is_predeclared(self):
        self.assertEqual(CFG['source_prefix_pairs']+CFG['target_split_fit_pairs']+CFG['target_split_audit_pairs'], 144)
        self.assertEqual(CFG['target_split_fit_pairs']+CFG['target_split_audit_pairs'], 72)
        self.assertEqual(len(CFG['primary_contrasts']), 4)
        self.assertEqual(len(CFG['seeds']), 16)
        self.assertFalse(set(CFG['seeds']) & set(CFG['debug_seeds']))
        self.assertEqual(CFG['fit_audit_frontier'], [[36,36],[48,24],[60,12]])

    def test_uniform_frontier_has_exact_known_mean_variance(self):
        r = np.zeros(12); d = np.linspace(.01, .2, 12); w = np.full(12, 1/12)
        for fit, audit in CFG['fit_audit_frontier']:
            plan = core.make_plan(r, d, ['x'], w, .04, audit, .025, allocation='uniform')
            np.testing.assert_array_equal(plan.counts, np.full(12, audit//12))
            out = core.decide(plan, d, .04, 1e-5)
            expected = np.sum(w*w*d*d)*.04**2/(audit//12)
            self.assertAlmostEqual(out['variance'][0], expected, places=16)
            self.assertEqual(fit+audit, 72)

    def test_common_family_prefix_and_alpha4_decomposition(self):
        generator = np.random.default_rng(83715)
        r = np.zeros(12); p = generator.normal(0, .1, (12, 4)); w = np.full(12, 1/12)
        y = generator.normal(0, .1, 12)
        decisions = []
        for k in (1, 2, 4):
            plan = core.make_plan(r, p[:, :k], list('abcd')[:k], w, .04, 36, .025,
                                 allocation='uniform', certificate_tests=4)
            np.testing.assert_array_equal(plan.counts, np.full(12, 3))
            out = core.decide(plan, y, .04, 1e-5)
            self.assertEqual(out['certificate_tests'], 4)
            self.assertAlmostEqual(out['critical'], norm.ppf(1-.025/4))
            decisions.append(out)
        for out in decisions:
            self.assertAlmostEqual(out['candidate_lambda'][0], decisions[0]['candidate_lambda'][0])
            self.assertAlmostEqual(out['upper'][0], decisions[0]['upper'][0])

    def test_multiplicity_denominator_cannot_undercover_family(self):
        for bad in (1, 3, 4.5):
            with self.assertRaises(ValueError):
                core.make_plan(np.zeros(12), np.ones((12, 4)), list('abcd'), np.full(12, 1/12),
                               .04, 36, .025, allocation='uniform', certificate_tests=bad)

    def test_unused_source_is_charged_only_in_matched_diagnostic(self):
        paid = run.metadata(CFG, 1, 'test', 'matched', 'common_k1_uniform', 72, 36, 36)
        cheap = run.metadata(CFG, 1, 'test', 'matched', 'target36_audit36_uniform', 0, 36, 36)
        self.assertTrue(paid['diagnostic_unused_source'])
        self.assertTrue(paid['acquisition_matched_diagnostic'])
        self.assertEqual(paid['n_observed_pairs'], 144)
        self.assertFalse(cheap['diagnostic_unused_source'])
        self.assertEqual(cheap['n_observed_pairs'], 72)


if __name__ == '__main__': unittest.main(verbosity=2)
