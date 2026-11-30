"""Information, physical, cost and lock contracts; no final seeds are used."""
from __future__ import annotations
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import inspect
import json
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import tempfile
import numpy as np
from scipy.stats import t
import methods
import run


def main():
    cfg = run.config()
    core = methods.baseline
    checks = {}
    checks["seed_separation"] = run.seed_check(cfg)["passed"]
    for phase_seed in cfg["development_seeds"] + cfg["selection_seeds"]:
        for stream, count in ((10, 72), (20, 144), (30, 12), (39000, 1024), (40000, 1024)):
            phase_bank = core.ref.make_bank(run.rng(cfg, phase_seed, stream), count)
            for variant, _ in core.legacy.factorial_banks(phase_bank).values():
                core.v5.validate_box(variant, cfg["gray_box"])
                for controls in (variant.u0, variant.u1):
                    low, high = core.legacy.conservative_path_bounds(variant.s0, controls)
                    assert low.min() >= 1.-1e-9 and high.max() <= 9.+1e-9
    checks["all_development_selection_input_boxes_and_conservative_state_envelopes"] = True
    seed = cfg["contract_test_seed"]
    assert seed not in cfg["development_seeds"] + cfg["selection_seeds"] + cfg["final_seeds"] + [cfg["calibration_seed"]]
    bank = core.ref.make_bank(run.rng(cfg, seed, 20), 108)
    target = core.legacy.residual_response(bank, 1.) + run.rng(cfg, seed, 21).normal(0, .04, 108)
    fits = core.fit_models(bank, target, .04, cfg["gray_box"])
    frozen = core.frozen_physics(cfg["gray_box"])
    ns = core.ref.anchor_system()[-1]
    held = core.ref.make_bank(run.rng(cfg, seed, 40), 1024)
    a, lo, hi = core.v5.vertex_constraints(cfg["gray_box"])
    for w in np.linspace(0, 1, 11):
        model = methods.complexity_path(fits["gray4"], fits["gray7"], w, cfg["gray_box"])
        assert np.min(a @ model.coefficients - lo) >= -1e-8
        assert np.min(hi - a @ model.coefficients) >= -1e-8
        expected = (1-w) * core.v5.predict(fits["gray4"], held, ns) + w * core.v5.predict(fits["gray7"], held, ns)
        np.testing.assert_allclose(core.v5.predict(model, held, ns), expected, atol=1e-14)
        metrics = core.v5.evaluate(model, held, 1., False, ns)
        assert metrics["anchor_max_change_kwh"] == 0
        assert metrics["increment_violation_rate"] == 0
        fast = run.test_metrics(model, core.v5.response(held), core.legacy.residual_response(held, 1.), cfg["gray_box"])
        np.testing.assert_allclose([fast["response_mae_kwh"], fast["response_mse_kwh2"]],
                                   [metrics["response_mae_kwh"], metrics["response_mse_kwh2"]], atol=1e-12)
    checks["convex_path_preserves_all_affine_efficiency_vertices"] = True
    checks["all_anchors_exactly_zero"] = True
    checks["continuous_test_increment_constraints"] = True
    checks["response_metric_equivalent_to_frozen_evaluator"] = True
    assert methods.complexity_path(fits["gray4"], fits["gray7"], 1., cfg["gray_box"]) is fits["gray7"]
    checks["exact_gray7_endpoint_fallback"] = True
    menu = core.ref.make_bank(run.rng(cfg, seed, 30), 12)
    ref = core.v5.predict(frozen, menu, ns)
    preds = np.column_stack([core.v5.predict(fits[k], menu, ns) for k in ("gray4", "gray7", "gray4", "gray7")])
    for contract, method, total, nfit, df in (("iid", "joint_t", 36, 108, 24), ("corr", "block_t", 72, 72, 5)):
        old = core.make_plan(ref, preds, ["a", "b", "c", "d"], method,
                              run.rng(cfg, seed, 100), total=total, simulations=4096)
        plan = methods.singleton_path_plan(old, .3 * preds[:, 0] + .7 * preds[:, 1], "path")
        np.testing.assert_array_equal(old.counts, plan.counts)
        assert plan.df == df and plan.counts.sum() == total
        assert abs(plan.critical - t.ppf(.975, df)) < 1e-14
        observations = run.rng(cfg, seed, 300).normal(.03, .04, (12, 36))
        before = core.decide(plan, observations)
        changed = observations.copy()
        for i, count in enumerate(plan.counts):
            changed[i, count:] = np.nan
        after = core.decide(plan, changed)
        for key in ("moment", "standard_error", "upper", "candidate_lambda"):
            np.testing.assert_array_equal(before[key], after[key])
        assert core.cost(0, nfit, total)["n_observed_pairs"] == 144
        assert not plan.directions.flags.writeable and not plan.counts.flags.writeable
    checks["original_allocation_and_144_pair_costs"] = True
    checks["exact_singleton_t_critical_and_degrees_of_freedom"] = True
    checks["unpurchased_audit_poison_invariance"] = True
    checks["plan_arrays_are_immutable"] = True
    assert set(inspect.signature(methods.route).parameters) == {"registry", "contract", "features", "variant"}
    assert set(inspect.signature(methods.observed_features).parameters) == {"bank", "fitted_gray7"}
    assert set(inspect.signature(methods.singleton_path_plan).parameters) == {"original_plan", "path_predictions", "name"}
    checks["runtime_APIs_exclude_true_strata_noise_and_audit_responses"] = True
    toy_group = dict(feature_center=[0., 0., 0.], feature_scale=[1., 1., 1.],
                     feature_centroids=[[0., 0., 0.]], strata=["development_only"],
                     hierarchical_weights={"development_only": .4},
                     safe_weights={"development_only": 1.},
                     leave_one_seed_weight_ranges={"development_only": .5},
                     hard_choices={"development_only": 0},
                     stable_hard_choices={"development_only": 1})
    toy_registry = dict(settings={"support_radius": 3., "stability_range": .25, "minimum_development_seeds": 6},
                        development_seeds=cfg["development_seeds"], contracts={"iid": toy_group})
    ordinary = methods.route(toy_registry, "iid", np.zeros(3), "hierarchical")
    assert ordinary["weight"] == .4 and not ordinary["fallback"]
    unstable = methods.route(toy_registry, "iid", np.zeros(3), "safe")
    assert unstable["weight"] == 1. and unstable["fallback"] and unstable["choice"] == 1
    for feature in (np.array([10., 0., 0.]), np.array([np.nan, 0., 0.])):
        fallback = methods.route(toy_registry, "iid", feature, "safe")
        assert fallback["choice"] == 1 and fallback["fallback"]
    checks["observable_router_stability_support_and_invalid_input_fallback"] = True
    assert core.contract_valid("block_t", "gaussian_correlated")
    assert not core.contract_valid("joint_t", "gaussian_correlated")
    assert not core.contract_valid("block_t", "student_t4_stress")
    checks["noise_contract_scope"] = True
    with tempfile.TemporaryDirectory() as tmp:
        receipt = Path(tmp) / "receipt.json"
        run.write_json(receipt, {"attempt": 1}, exclusive=True)
        try:
            run.write_json(receipt, {"attempt": 2}, exclusive=True)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Duplicate final receipt was allowed")
    checks["exclusive_final_receipt_refuses_overwrite"] = True
    run.write_json(run.OUT / "tests.json", dict(passed=True, checks=checks, n_checks=len(checks),
                   contract_test_seed=seed, final_seeds_used=False, tested_at_utc=run.utc()))
    print(json.dumps(dict(passed=True, n_checks=len(checks), checks=checks)), flush=True)


if __name__ == "__main__":
    main()
