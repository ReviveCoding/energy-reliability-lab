"""PhysicalTwin-Audit v15 observable routing and locked single-pass evaluation."""
from __future__ import annotations

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import beta

import methods
core = methods.baseline
ROOT = methods.ROOT
HERE = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/v15/physical"
SUPPLEMENT_METHODS = {"v12_weighted", "target36_unchecked", "legacy_block3",
                      "target108_block3", "target72_block3"}
_LEGACY_REGISTRY = None


def legacy_registry():
    global _LEGACY_REGISTRY
    if _LEGACY_REGISTRY is None:
        _LEGACY_REGISTRY = json.loads((ROOT / "artifacts/v14/physical/selected_parameters.json").read_text())
    return _LEGACY_REGISTRY


def write_json(path, value, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as f:
        json.dump(methods.jsonable(value), f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def environment():
    return dict(python=platform.python_version(), packages={k: importlib.metadata.version(k)
                for k in ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "threadpoolctl")},
                threads={k: os.environ[k] for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                   "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")})


def config():
    return json.loads((HERE / "protocol.json").read_text())


def rng(cfg, seed, stream):
    return np.random.default_rng(np.random.SeedSequence([cfg["entropy"], seed, stream]))


def manifest(paths):
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths) if p.is_file()}


def preserved():
    paths = []
    for directory in ("baseline", "evidence", "v14", "artifacts/v14"):
        paths.extend((ROOT / directory).rglob("*"))
    paths.extend([ROOT / "config/frozen_files.json", ROOT / "config/v14_seed_registry.json"])
    return manifest(paths)


def seed_check(cfg):
    phases = {k: cfg[k + "_seeds"] for k in ("development", "selection", "final")}
    flat = sum(phases.values(), []) + cfg["debug_seeds"] + cfg["calibration_seeds"]
    if len(flat) != len(set(flat)):
        raise AssertionError("Phase seeds overlap")
    registry = json.loads((ROOT / "config/v15_seed_registry.json").read_text())["physicaltwin_audit"]
    for phase in phases:
        if phases[phase] != registry[phase]:
            raise AssertionError("Registered seeds changed")
    historical = set()
    def visit(value, key=""):
        if isinstance(value, dict):
            for k, v in value.items():
                visit(v, k)
        elif isinstance(value, list):
            for v in value:
                visit(v, key)
        elif isinstance(value, int) and "seed" in key.lower():
            historical.add(value)
    for p in (ROOT / "baseline").rglob("*.json"):
        try:
            visit(json.loads(p.read_text()))
        except (ValueError, UnicodeError):
            pass
    overlap = sorted(set(flat) & historical)
    if overlap:
        raise AssertionError("Historical seed overlap: " + str(overlap))
    return dict(passed=True, counts={k: len(v) for k, v in phases.items()},
                calibration_seed=cfg["calibration_seed"], historical_values_checked=len(historical))


def fit_seed(cfg, seed):
    sigma, box = cfg["nominal_sigma"], cfg["gray_box"]
    source = core.ref.make_bank(rng(cfg, seed, 10), 72)
    target = core.ref.make_bank(rng(cfg, seed, 20), 144)
    audit = core.ref.make_bank(rng(cfg, seed, 30), 12)
    banks, audit_banks = core.legacy.factorial_banks(target), core.legacy.factorial_banks(audit)
    core.v5.validate_box(source, box)
    for bank, _ in [*banks.values(), *audit_banks.values()]:
        core.v5.validate_box(bank, box)
    source_noise = rng(cfg, seed, 14).normal(0, sigma, 72)
    target_noise = rng(cfg, seed, 21).normal(0, sigma, 144)
    frozen = core.frozen_physics(box)
    ns = core.ref.anchor_system()[-1]
    records = []
    for mi, (mechanism, strength) in enumerate(cfg["mechanisms"].items()):
        source_y = core.legacy.residual_response(source, strength) + source_noise
        for ci, cell in enumerate(cfg["cells"]):
            bank, degraded = banks[cell]
            target_y = core.legacy.residual_response(bank, strength, degraded) + target_noise
            subsets = {n: core.legacy.subset(bank, np.arange(n)) for n in (36, 72, 108, 144)}
            fits = {n: core.fit_models(subsets[n], target_y[:n], sigma, box) for n in subsets}
            pooled = core.fit_models(core.concatenate_banks(source, subsets[36]),
                                     np.r_[source_y, target_y[:36]], sigma, box)
            records.append(dict(seed=seed, mechanism=mechanism, cell=cell, mi=mi, ci=ci,
                                bank=bank, source_y=source_y, target_y=target_y,
                                fits=fits, pooled=pooled, audit_bank=audit_banks[cell][0],
                                audit_degraded=audit_banks[cell][1], frozen=frozen, ns=ns))
    return records


def development_records(cfg, seed, fitted):
    validation = core.ref.make_bank(rng(cfg, seed, 39000), cfg["test_pairs"])
    validation_banks = core.legacy.factorial_banks(validation)
    for bank, _ in validation_banks.values():
        core.v5.validate_box(bank, cfg["gray_box"])
    records = []
    for r in fitted:
        bank, degraded = validation_banks[r["cell"]]
        response = core.legacy.residual_response(bank, cfg["mechanisms"][r["mechanism"]], degraded)
        for contract, n in (("iid", 108), ("corr", 72)):
            family, _ = core.candidate_family(r["fits"][n], r["fits"][36], "target" + str(n))
            predictions = [core.v5.predict(m, bank, r["ns"]) for m in family]
            records.append(dict(seed=seed, contract=contract, mechanism=r["mechanism"], cell=r["cell"],
                                gray4_prediction=predictions[0], gray7_prediction=predictions[1],
                                family_predictions=predictions, validation_response=response,
                                observed_features=methods.observed_features(r["bank"], r["fits"][n]["gray7"])))
    return records


def test_metrics(model, features, response, box):
    predicted = features @ model.coefficients
    error = predicted - response
    sa, ta, ua, _, ns = core.ref.anchor_system()
    anchors = core.v5.correction(model, sa, ta, ua, ns)
    a, low, high = core.v5.vertex_constraints(box)
    slack = float(np.minimum(a @ model.coefficients - low, high - a @ model.coefficients).min())
    return dict(response_mae_kwh=float(np.abs(error).mean()), response_mse_kwh2=float(np.mean(error ** 2)),
                anchor_max_change_kwh=float(np.abs(anchors).max()), constraint_min_slack=slack,
                constrained=bool(model.constrained))


def evaluate_seed(cfg, seed, registry, out, fitted=None, supplement_only=False):
    fitted = fit_seed(cfg, seed) if fitted is None else fitted
    plans, plan_records, models, routes, footprints, queries = [], [], [], [], [], []
    box, sigma = cfg["gray_box"], cfg["nominal_sigma"]
    for r in fitted:
        meta = {k: r[k] for k in ("seed", "mechanism", "cell")}
        reference = core.v5.predict(r["frozen"], r["audit_bank"], r["ns"])
        for contract, nfit, naudit, algorithm in (("iid", 108, 36, "joint_t"), ("corr", 72, 72, "block_t")):
            family, names = core.candidate_family(r["fits"][nfit], r["fits"][36], "target" + str(nfit))
            pred = np.column_stack([core.v5.predict(m, r["audit_bank"], r["ns"]) for m in family])
            original = core.make_plan(reference, pred, names, algorithm,
                                      rng(cfg, seed, 10000 + r["mi"] * 100 + r["ci"]),
                                      total=naudit, alpha=cfg["alpha"], simulations=cfg["quantile_simulations"],
                                      beta=cfg["numerical_alpha"], nominal_sigma=sigma)
            specifications = [("family_audit", family, original),
                              ("v12_gray7", [family[1]], core.focus_plan(original, "singleton")),
                              ("v12_weighted", family, core.focus_plan(original, "weighted"))]
            features = methods.observed_features(r["bank"], r["fits"][nfit]["gray7"])
            for variant in ("v14_cellwise_observed", "v14_stability", "v14_hierarchical", "v14_safe", *methods.VARIANTS,
                            *["path_w%03d" % round(w*100) for w in cfg["weights"]]):
                if variant.startswith("v14_"):
                    route = methods.legacy.route(legacy_registry(), contract, features, variant[4:])
                elif variant.startswith("path_w"):
                    w = int(variant[6:])/100
                    route = dict(weight=w, choice=1 if w == 1. else None, fallback=w == 1., reason="fixed_weight_diagnostic")
                else:
                    route = methods.route(registry["contracts"][contract][variant], features)
                if route["choice"] is not None:
                    model = family[route["choice"]]
                else:
                    model = methods.complexity_path(family[0], family[1], route["weight"], box)
                path_pred = core.v5.predict(model, r["audit_bank"], r["ns"])
                plan = methods.singleton_path_plan(original, path_pred, variant)
                specifications.append((variant, [model], plan))
                routes.append(meta | dict(contract=contract, method=variant,
                                         feature_json=json.dumps(features.tolist()),
                                         route_json=json.dumps(route), weight=route["weight"],
                                         chosen_family_index=route["choice"], fallback=route["fallback"]))
            for name, candidates, plan in specifications:
                md = meta | dict(contract=contract, method=name, certificate_algorithm=algorithm) | core.cost(0, nfit, naudit)
                model_hash = methods.digest([m.coefficients for m in candidates])
                ph = methods.digest(dict(reference=plan.reference, directions=plan.directions,
                                         counts=plan.counts, critical=plan.critical, models=model_hash))
                plan_records.append(md | dict(plan_sha256=ph, models_sha256=model_hash,
                                              counts_json=json.dumps(plan.counts.tolist()),
                                              critical=float(np.min(plan.critical)),
                                              critical_json=json.dumps(methods.jsonable(plan.critical)), df=plan.df,
                                              planned_before_audit=True, path_frozen_before_audit=True))
                models.append(md | dict(coefficients=[m.coefficients for m in candidates]))
                plans.append((md, r, candidates, plan, ph))
                for j in range(nfit):
                    footprints.append(md | dict(role="target_fit", point_index=j, replication=0))
                for j, count in enumerate(plan.counts):
                    for rep in range(int(count)):
                        footprints.append(md | dict(role="audit", point_index=j, replication=rep))
            # Strong unchecked controls use the same constrained learners.
            for n in (36, 72, 108, 144):
                md = meta | dict(contract=contract, method="target%d_unchecked" % n, certificate_algorithm="none") | core.cost(0, n, 0)
                plans.append((md, r, [r["fits"][n]["gray7"]], None, None))
                models.append(md | dict(coefficients=[r["fits"][n]["gray7"].coefficients]))
                footprints.extend(md | dict(role="target_fit", point_index=j, replication=0) for j in range(n))
            md = meta | dict(contract=contract, method="frozen_base", certificate_algorithm="none") | core.cost(0, 0, 0)
            plans.append((md, r, [r["frozen"]], None, None))
            models.append(md | dict(coefficients=[r["frozen"].coefficients]))
            if contract == "iid":
                legacy_family, legacy_names = core.candidate_family(r["pooled"], r["fits"][36], "pooled72_36")
                legacy_pred = np.column_stack([core.v5.predict(m, r["audit_bank"], r["ns"]) for m in legacy_family])
                legacy_plan = core.make_plan(reference, legacy_pred, legacy_names, "joint_t",
                                             rng(cfg, seed, 10000 + r["mi"] * 100 + r["ci"]), total=36,
                                             alpha=cfg["alpha"], simulations=cfg["quantile_simulations"],
                                             beta=cfg["numerical_alpha"], nominal_sigma=sigma)
                md = meta | dict(contract=contract, method="legacy_joint", certificate_algorithm="joint_t") | core.cost(72, 36, 36)
                ph = methods.digest(dict(reference=legacy_plan.reference, directions=legacy_plan.directions,
                                         counts=legacy_plan.counts, critical=legacy_plan.critical))
                plans.append((md, r, legacy_family, legacy_plan, ph))
                plan_records.append(md | dict(plan_sha256=ph, models_sha256=methods.digest([m.coefficients for m in legacy_family]),
                                              counts_json=json.dumps(legacy_plan.counts.tolist()), critical=float(legacy_plan.critical),
                                              df=legacy_plan.df, planned_before_audit=True, path_frozen_before_audit=True))
                models.append(md | dict(coefficients=[m.coefficients for m in legacy_family]))
                for role, n in (("source_fit", 72), ("target_fit", 36)):
                    footprints.extend(md | dict(role=role, point_index=j, replication=0) for j in range(n))
                for j, count in enumerate(legacy_plan.counts):
                    footprints.extend(md | dict(role="audit", point_index=j, replication=rep) for rep in range(int(count)))
            if contract == "corr":
                for name, nsource, ntarget, fit in (("legacy_block3", 72, 36, r["pooled"]),
                                                   ("target108_block3", 0, 108, r["fits"][108]),
                                                   ("target72_block3", 0, 72, r["fits"][72])):
                    controls, labels = core.candidate_family(fit, r["fits"][36], name)
                    prediction = np.column_stack([core.v5.predict(m, r["audit_bank"], r["ns"]) for m in controls])
                    control_plan = core.make_plan(reference, prediction, labels, "block_t",
                                      rng(cfg, seed, 10000 + r["mi"] * 100 + r["ci"]), total=36,
                                      alpha=cfg["alpha"], simulations=cfg["quantile_simulations"],
                                      beta=cfg["numerical_alpha"], nominal_sigma=sigma)
                    md = meta | dict(contract=contract, method=name, certificate_algorithm="block_t") | core.cost(nsource, ntarget, 36)
                    mh = methods.digest([m.coefficients for m in controls])
                    ph = methods.digest(dict(reference=control_plan.reference, directions=control_plan.directions,
                                             counts=control_plan.counts, critical=control_plan.critical, models=mh))
                    plans.append((md, r, controls, control_plan, ph))
                    plan_records.append(md | dict(plan_sha256=ph, models_sha256=mh,
                                                  counts_json=json.dumps(control_plan.counts.tolist()),
                                                  critical=float(control_plan.critical), df=control_plan.df,
                                                  planned_before_audit=True, path_frozen_before_audit=True))
                    models.append(md | dict(coefficients=[m.coefficients for m in controls]))
                    for role, number in (("source_fit", nsource), ("target_fit", ntarget)):
                        footprints.extend(md | dict(role=role, point_index=j, replication=0) for j in range(number))
                    for j, count in enumerate(control_plan.counts):
                        footprints.extend(md | dict(role="audit", point_index=j, replication=rep) for rep in range(int(count)))
        for role, values in (("source_fit", r["source_y"]), ("target_fit", r["target_y"])):
            queries.extend(meta | dict(noise_mode="shared_fit", role=role, point_index=j, replication=0,
                                       observed_response=float(y)) for j, y in enumerate(values))
    if supplement_only:
        plans = [x for x in plans if x[0]["method"] in SUPPLEMENT_METHODS]
        plan_records = [x for x in plan_records if x["method"] in SUPPLEMENT_METHODS]
        models = [x for x in models if x["method"] in SUPPLEMENT_METHODS]
        footprints = [x for x in footprints if x["method"] in SUPPLEMENT_METHODS]
        routes = []
    model_lock = out / "model_locks" / ("seed_%d.json" % seed)
    write_json(model_lock, dict(seed=seed, registry_sha256=methods.digest(registry), audit_observations_seen=False,
                               plans=plan_records, models=models), exclusive=True)
    before = sha(model_lock)
    decisions, certificates, bounds, audit_means = [], [], [], []
    for ni, noise_mode in enumerate(cfg["noise_modes"]):
        noise = core.gaussian_noise(rng(cfg, seed, 30000 + ni), noise_mode, 12, 36, sigma)
        for md, r, candidates, plan, ph in plans:
            meta = md | dict(noise_mode=noise_mode)
            if plan is None:
                decisions.append((meta, candidates[0]))
                continue
            truth = core.legacy.residual_response(r["audit_bank"], cfg["mechanisms"][r["mechanism"]], r["audit_degraded"])
            observations = truth[:, None] + noise
            decision = core.decide(plan, observations, cfg["practical_menu_margin"])
            model = core.deploy(r["frozen"], candidates, decision, box)
            decisions.append((meta, model))
            g = plan.directions.T @ (plan.weights * (truth - plan.reference))
            lam, selected = decision["deployed_lambda"], decision["selected_index"]
            deployed = plan.reference + lam * plan.directions[:, selected]
            base_mse = float(plan.weights @ (plan.reference - truth) ** 2)
            mse = float(plan.weights @ (deployed - truth) ** 2)
            certificates.append(meta | dict(plan_sha256=ph, accepted=decision["accepted"],
                                            deployed_lambda=lam, selected_index=int(selected), event_contains_truth=bool(np.all(decision["moment_lower"] <= g + 1e-12)),
                                            harmful_adoption=bool(decision["accepted"] and mse > base_mse + 1e-12),
                                            menu_reference_mse=base_mse, menu_deployed_mse=mse,
                                            assumptions_satisfied=core.contract_valid(plan.method, noise_mode),
                                            certificate_scope="conditional_fixed_menu_MSE", population_mae_certificate=False))
            for k, name in enumerate(plan.names):
                lk = decision["candidate_lambda"][k]
                delta = decision["second"][k] * lk ** 2 - 2 * g[k] * lk
                bounds.append(meta | dict(candidate=name, true_moment=g[k], moment=decision["moment"][k],
                                          standard_error=decision["standard_error"][k], lower=decision["moment_lower"][k],
                                          upper=decision["upper"][k], lambda_value=lk, true_menu_difference=delta,
                                          bound_covers=bool(decision["upper"][k] >= delta - 1e-12)))
            for j, count in enumerate(plan.counts):
                audit_means.append(meta | dict(point_index=j, replications=int(count),
                                               observed_mean=decision["observed_means"][j], reference=plan.reference[j],
                                               directions_json=json.dumps(plan.directions[j].tolist())))
        for r in fitted:
            truth = core.legacy.residual_response(r["audit_bank"], cfg["mechanisms"][r["mechanism"]], r["audit_degraded"])
            matching = [p.counts for md, rr, _, p, _ in plans if p is not None and rr is r]
            maxima = np.max(matching, axis=0)
            for j, count in enumerate(maxima):
                for rep in range(int(count)):
                    queries.append({k: r[k] for k in ("seed", "mechanism", "cell")} |
                                   dict(noise_mode=noise_mode, role="audit", point_index=j, replication=rep,
                                        observed_response=float(truth[j] + noise[j, rep])))
    if sha(model_lock) != before:
        raise AssertionError("The pre-audit model lock changed")
    # Evaluation responses are inaccessible until all deployment decisions exist.
    test = core.ref.make_bank(rng(cfg, seed, 40000), cfg["test_pairs"])
    test_banks = core.legacy.factorial_banks(test)
    for bank, _ in test_banks.values():
        core.v5.validate_box(bank, box)
    cache = {}
    for mechanism, strength in cfg["mechanisms"].items():
        for cell, (bank, degraded) in test_banks.items():
            cache[mechanism, cell] = (core.v5.response(bank), core.legacy.residual_response(bank, strength, degraded))
    arrays = {}
    for r in fitted:
        key = str(r["mi"]) + "_" + str(r["ci"])
        arrays[key + "_features"], arrays[key + "_response"] = cache[r["mechanism"], r["cell"]]
        arrays[key + "_menu_features"] = core.v5.response(r["audit_bank"])
        arrays[key + "_menu_truth"] = core.legacy.residual_response(r["audit_bank"], cfg["mechanisms"][r["mechanism"]], r["audit_degraded"])
        arrays[key + "_fit_mean_temperature"] = np.array(float(np.mean(r["bank"].temperature)))
    arrays["constraint_A"], arrays["constraint_low"], arrays["constraint_high"] = core.v5.vertex_constraints(box)
    eval_dir = out / "evaluation_arrays"
    eval_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(eval_dir / ("seed_%d.npz" % seed), **arrays)
    rows = []
    for md, model in decisions:
        features, response = cache[md["mechanism"], md["cell"]]
        rows.append(md | test_metrics(model, features, response, box) | dict(coefficients_json=json.dumps(model.coefficients.tolist())))
    return dict(per_seed=rows, certificates=certificates, candidate_bounds=bounds,
                audit_plans=plan_records, model_routes=routes, menu_audit=audit_means,
                policy_footprints=footprints, query_ledger=queries)


def save_tables(out, tables):
    for name, rows in tables.items():
        frame = pd.DataFrame(rows)
        if name in ("policy_footprints", "query_ledger"):
            frame.to_csv(out / (name + ".csv.gz"), index=False, compression=dict(method="gzip", mtime=0))
        else:
            frame.to_csv(out / (name + ".csv"), index=False)
    frame = pd.DataFrame(tables["per_seed"])
    frame.groupby(["seed", "contract", "noise_mode", "method"], as_index=False).mean(numeric_only=True).to_csv(out / "macro_per_seed.csv", index=False)


def execute(cfg, phase, seeds, registry, fitted_cache=None, supplement_only=False):
    out = OUT / phase
    if (out / "RUN.json").exists() or (out / "model_locks").exists():
        raise RuntimeError("Refusing to overwrite " + str(out))
    out.mkdir(parents=True, exist_ok=True)
    started, tables = time.monotonic(), {}
    for index, seed in enumerate(seeds):
        seed_tables = evaluate_seed(cfg, seed, registry, out,
                                    None if fitted_cache is None else fitted_cache[seed], supplement_only)
        for key, rows in seed_tables.items():
            tables.setdefault(key, []).extend(rows)
        print(json.dumps(dict(phase=phase, seed=seed, done=index + 1, total=len(seeds),
                              seconds=round(time.monotonic() - started, 2))), flush=True)
    save_tables(out, tables)
    write_json(out / "RUN.json", dict(completed_utc=utc(), phase=phase, seeds=seeds, runtime=environment(),
                                      seconds=time.monotonic() - started, registry_sha256=methods.digest(registry),
                                      diagnostic_baseline_supplement=supplement_only,
                                      additional_independent_seeds=0 if supplement_only else len(seeds),
                                      independent_unit="seed_after_internal_cell_average", source_scope="simulator",
                                      artifacts=manifest(out.rglob("*"))))
    return out


def teacher_records(cfg, seed, fitted, directory):
    """Independent offline audit draws label the actual post-audit path loss."""
    validation = core.ref.make_bank(rng(cfg, seed, 39000), cfg["test_pairs"])
    banks = core.legacy.factorial_banks(validation)
    rows, arrays = [], {}
    for r in fitted:
        bank, degraded = banks[r["cell"]]
        core.v5.validate_box(bank, cfg["gray_box"])
        truth = core.legacy.residual_response(bank, cfg["mechanisms"][r["mechanism"]], degraded)
        frozen = core.v5.predict(r["frozen"], bank, r["ns"])
        menu_reference = core.v5.predict(r["frozen"], r["audit_bank"], r["ns"])
        menu_truth = core.legacy.residual_response(r["audit_bank"], cfg["mechanisms"][r["mechanism"]], r["audit_degraded"])
        for contract, nfit, naudit, algorithm in (("iid", 108, 36, "joint_t"), ("corr", 72, 72, "block_t")):
            family, names = core.candidate_family(r["fits"][nfit], r["fits"][36], "teacher")
            menu_prediction = np.column_stack([core.v5.predict(m, r["audit_bank"], r["ns"]) for m in family])
            original = core.make_plan(menu_reference, menu_prediction, names, algorithm,
                rng(cfg, seed, 10000 + r["mi"]*100 + r["ci"]), total=naudit,
                alpha=cfg["alpha"], simulations=cfg["quantile_simulations"], beta=cfg["numerical_alpha"])
            gray4, gray7 = (core.v5.predict(family[k], bank, r["ns"]) for k in (0, 1))
            losses, strengths, direct_losses = [], [], []
            for weight in cfg["weights"]:
                prediction = (1-weight)*menu_prediction[:, 0] + weight*menu_prediction[:, 1]
                plan = methods.singleton_path_plan(original, prediction, "teacher_path")
                path = (1-weight)*gray4 + weight*gray7
                lam = []
                for mode in cfg["primary_contracts"][contract]:
                    ni = cfg["noise_modes"].index(mode)
                    for draw in range(cfg["teacher_audit_draws"]):
                        noise = core.gaussian_noise(rng(cfg, seed, cfg["teacher_audit_stream_base"]+100*ni+draw),
                                                    mode, 12, 36, cfg["nominal_sigma"])
                        decision = core.decide(plan, menu_truth[:, None]+noise, cfg["practical_menu_margin"])
                        lam.append(float(decision["deployed_lambda"]))
                lam = np.asarray(lam)
                deployed = frozen[None, :] + lam[:, None]*(path-frozen)[None, :]
                losses.append(float(np.abs(deployed-truth[None, :]).mean()))
                direct_losses.append(float(np.abs(path-truth).mean()))
                strengths.append(lam)
            key = "%d_%d_%s" % (r["mi"], r["ci"], contract)
            arrays.update({key+"_gray4":gray4, key+"_gray7":gray7, key+"_reference":frozen,
                           key+"_truth":truth, key+"_lambdas":np.asarray(strengths), key+"_losses":np.asarray(losses)})
            features = methods.observed_features(r["bank"], r["fits"][nfit]["gray7"])
            rows.append(dict(seed=seed, contract=contract, mechanism=r["mechanism"], cell=r["cell"],
                key=key, features_json=json.dumps(features.tolist()), losses_json=json.dumps(losses),
                direct_path_losses_json=json.dumps(direct_losses), teacher_draws=len(strengths[0]),
                validation_pairs=cfg["test_pairs"], metadata_excluded_from_learner=True))
    np.savez_compressed(directory / ("seed_%d.npz" % seed), **arrays)
    return rows


def source_paths():
    return sorted(list(HERE.glob("*.py")) + [HERE / "protocol.json", ROOT / "plans/v15-physical-observable-routing.md",
        ROOT / "plans/v15-integration.md", ROOT / "config/v15_seed_registry.json", ROOT / "config/frozen_files.json",
        ROOT / "docs/EXPERIMENT_CONTRACT.md", ROOT / "v14/physical/methods.py",
        ROOT / "artifacts/v14/physical/selected_parameters.json"])


def train(cfg):
    out = OUT / "training"
    if out.exists() or (OUT / "trained_registry.json").exists():
        raise RuntimeError("Refusing to replace development training")
    out.mkdir(parents=True)
    write_json(OUT / "prior_preservation_before.json", preserved(), exclusive=True)
    write_json(OUT / "seed_check.json", seed_check(cfg), exclusive=True)
    write_json(out / "RUN_START.json", dict(started_utc=utc(), seeds=cfg["development_seeds"],
        source_sha256=manifest(source_paths()), final_seeds_used=False), exclusive=True)
    records, cache = [], {}
    started = time.monotonic()
    for index, seed in enumerate(cfg["development_seeds"]):
        cache[seed] = fit_seed(cfg, seed)
        records.extend(teacher_records(cfg, seed, cache[seed], out))
        print(json.dumps(dict(phase="teacher", seed=seed, done=index+1, total=len(cfg["development_seeds"]),
                              seconds=round(time.monotonic()-started, 2))), flush=True)
    pd.DataFrame(records).to_csv(out / "teacher_losses.csv", index=False)
    features, losses, seeds = {}, {}, {}
    for contract in ("iid", "corr"):
        group = [r for r in records if r["contract"] == contract]
        features[contract] = [json.loads(r["features_json"]) for r in group]
        losses[contract] = [json.loads(r["losses_json"]) for r in group]
        seeds[contract] = [r["seed"] for r in group]
    registry = methods.fit_registry(features, losses, seeds, cfg["learner"])
    write_json(OUT / "trained_registry.json", registry, exclusive=True)
    write_json(out / "RUN.json", dict(completed_utc=utc(), seeds=cfg["development_seeds"],
        source_sha256=manifest(source_paths()), registry_sha256=methods.digest(registry),
        seconds=time.monotonic()-started, offline_validation_pairs=len(cfg["development_seeds"])*12*cfg["test_pairs"],
        shared_validation_between_contracts=True, noise_free_validation_truth=True,
        independent_teacher_audit_draws_per_primary_noise=cfg["teacher_audit_draws"],
        teacher_stream_base=cfg["teacher_audit_stream_base"], validation_stream=39000,
        deployment_measurement_pairs=144, final_seeds_used=False,
        artifacts=manifest(out.rglob("*"))), exclusive=True)
    smoke = execute(cfg, "smoke", cfg["debug_seeds"][:1], registry)
    check = pd.read_csv(smoke / "per_seed.csv")
    assert len(check) == 2640 and check.constrained.all() and check.constraint_min_slack.min() >= -1e-8
    assert check.anchor_max_change_kwh.max() == 0 and check.n_observed_pairs.max() == 144
    pivot = check.pivot(index=["seed","mechanism","cell","contract","noise_mode"], columns="method", values="response_mae_kwh")
    np.testing.assert_array_equal(pivot.path_w100, pivot.v12_gray7)
    write_json(smoke / "SMOKE_VERIFICATION.json", dict(passed=True,debug_seed=cfg["debug_seeds"][0],
        performance_rows=len(check),exact_gray7_endpoint=True,physical_constraints=True,final_seeds_used=False),exclusive=True)
    execute(cfg, "development", cfg["development_seeds"], registry, cache)


def select(cfg, registry):
    execute(cfg, "selection", cfg["selection_seeds"], registry)
    data = pd.read_csv(OUT / "selection/per_seed.csv")
    rows = []
    for variant in cfg["selectable_variants"]:
        changes = {}
        for contract, modes in cfg["primary_contracts"].items():
            pivot = data[(data.contract == contract) & data.noise_mode.isin(modes)].groupby(["seed", "method"]).response_mae_kwh.mean().unstack()
            changes[contract] = float(pivot[variant].mean()/pivot.v12_gray7.mean()-1)
        rows.append(dict(variant=variant, relative_changes=changes, worst_relative_change=max(changes.values())))
    chosen = min(rows, key=lambda r:(round(r["worst_relative_change"], 12), cfg["selectable_variants"].index(r["variant"])))
    write_json(OUT / "selected_parameters.json", dict(selected_variant=chosen["variant"], candidates=rows,
        selection_rule=cfg["selection_rule"], selection_seeds=cfg["selection_seeds"],
        trained_registry_sha256=sha(OUT / "trained_registry.json"), selection_results_sha256=sha(OUT / "selection/per_seed.csv"),
        trees_refitted_on_selection=False, final_results_seen=False, selected_utc=utc()), exclusive=True)
    print(json.dumps(dict(selected=chosen)), flush=True)


def calibrate(cfg, registry):
    out = OUT / "calibration"
    if out.exists():
        raise RuntimeError("Refusing to replace independent calibration")
    out.mkdir(parents=True)
    count = cfg["calibration_trials"]
    x = np.arange(12)
    reference = np.zeros(12)
    family = np.column_stack([.02+.004*x, .025+.003*x, .018+.006*np.sin(x/2), .04-.001*x])
    geometries = dict(beneficial=.055+.005*np.cos(x/3), near_zero=np.zeros(12), adversarial=-.002*(1+.2*np.cos(x/3)))
    plans = []
    for contract, total, algorithm in (("iid",36,"joint_t"),("corr",72,"block_t")):
        original = core.make_plan(reference, family, ["gray4","gray7","prefix4","prefix7"], algorithm,
            rng(cfg,cfg["calibration_seed"],100), total=total, alpha=cfg["alpha"],
            simulations=cfg["quantile_simulations"], beta=cfg["numerical_alpha"])
        plans.append((contract,"v12_gray7",1.,core.focus_plan(original,"singleton")))
        for weight in cfg["weights"]:
            plans.append((contract,"weight_%03d" % round(weight*100),weight,
                methods.singleton_path_plan(original,(1-weight)*family[:,0]+weight*family[:,1],"path")))
    write_json(out / "PLAN_LOCK.json",dict(created_utc=utc(),seed=cfg["calibration_seed"],trials=count,
        registry_sha256=methods.digest(registry),templates=[dict(contract=c,method=n,gray7_weight=w,
        directions=p.directions,counts=p.counts,df=p.df,critical=p.critical) for c,n,w,p in plans],
        geometries=geometries,scope="fixed independent geometric templates for every permitted weight"),exclusive=True)
    summaries, raw = [], {}
    for ni, mode in enumerate(cfg["noise_modes"]):
        generator = rng(cfg,cfg["calibration_seed"],1000+ni)
        repeats = max(int(p.counts.max()) for _,_,_,p in plans)
        noise = generator.normal(size=(count,12,repeats))
        scale = np.linspace(.5,1.5,12)
        if mode == "gaussian_nominal": noise *= cfg["nominal_sigma"]
        elif mode == "gaussian_scale150": noise *= 1.5*cfg["nominal_sigma"]
        elif mode == "gaussian_heteroscedastic": noise *= cfg["nominal_sigma"]*scale[None,:,None]
        elif mode == "gaussian_correlated":
            noise = cfg["nominal_sigma"]*scale[None,:,None]*(np.sqrt(.6)*generator.normal(size=(count,1,repeats))+np.sqrt(.4)*noise)
        else: noise = cfg["nominal_sigma"]*generator.standard_t(4,size=(count,12,repeats))/np.sqrt(2)
        for contract,name,weight,plan in plans:
            mask = np.arange(repeats)[None,:] < plan.counts[:,None]
            means = np.sum(noise*mask[None,:,:],axis=2)/plan.counts[None,:]
            ss = np.sum((noise-means[:,:,None])**2*mask[None,:,:],axis=(1,2))
            error = means @ (plan.weights[:,None]*plan.directions)
            if plan.method == "block_t":
                rep = np.einsum("nmr,mk->nrk",noise[:,:,:int(plan.counts[0])],plan.weights[:,None]*plan.directions)
                se = rep.std(axis=1,ddof=1)/np.sqrt(plan.counts[0])
            else: se = np.sqrt((ss/(plan.counts.sum()-12))[:,None]*np.diag(plan.covariance_unit)[None,:])
            failure = np.any(error>plan.critical*se+1e-12,axis=1)
            for geometry,truth in geometries.items():
                moment = plan.directions.T @ (plan.weights*truth)
                second = np.sum(plan.weights[:,None]*plan.directions**2,axis=0)
                lower = moment[None,:]+error-plan.critical*se
                lam = np.clip(lower/second[None,:],0,1)
                upper = second[None,:]*lam**2-2*lower*lam
                accepted = upper[:,0] < -cfg["practical_menu_margin"]
                strength = lam[:,0]*accepted
                delta = second[0]*strength**2-2*moment[0]*strength
                harmful = delta>1e-12
                nh,nf = int(harmful.sum()),int(failure.sum())
                key = "__".join([mode,contract,name,geometry])
                raw.update({key+"__harmful":harmful,key+"__event_failure":failure,key+"__delta":delta})
                summaries.append(dict(noise_mode=mode,contract=contract,method=name,geometry=geometry,gray7_weight=weight,
                    trials=count,harmful_adoptions=nh,harm_rate=nh/count,
                    harm_cp95_low=0. if nh==0 else float(beta.ppf(.025,nh,count-nh+1)),
                    harm_cp95_high=1. if nh==count else float(beta.ppf(.975,nh+1,count-nh)),
                    event_failures=nf,event_failure_rate=nf/count,accepted_rate=float(accepted.mean()),
                    mean_menu_mse_difference=float(delta.mean()),assumptions_satisfied=core.contract_valid(plan.method,mode)))
    pd.DataFrame(summaries).to_csv(out / "summary.csv",index=False)
    np.savez_compressed(out / "trials.npz",**raw)
    write_json(out / "RUN.json",dict(completed_utc=utc(),independent_trials_per_noise=count,
        geometries_share_noise=True,artifacts=manifest(out.rglob("*"))),exclusive=True)


def lock(cfg):
    required = ["trained_registry.json","selected_parameters.json","tests.json","training/RUN.json",
        "development/RUN.json","selection/RUN.json","calibration/RUN.json",
        "development/INDEPENDENT_VERIFICATION.json","selection/INDEPENDENT_VERIFICATION.json"]
    for name in required:
        if not (OUT/name).is_file(): raise RuntimeError("Missing readiness evidence: "+name)
    before = json.loads((OUT / "prior_preservation_before.json").read_text())
    if preserved() != before: raise AssertionError("Immutable prior-version bytes changed")
    for phase in ("development","selection"):
        verified = json.loads((OUT/phase/"INDEPENDENT_VERIFICATION.json").read_text())
        if not verified["passed"] or not verified["calibration"]["passed"]:
            raise RuntimeError("Mandatory readiness validity evidence failed: "+phase)
    write_json(OUT / "protocol_lock.json",dict(locked_utc=utc(),files=manifest(source_paths()),
        prefinal_artifacts=manifest(OUT.rglob("*")),runtime=environment(),seed_check=seed_check(cfg),
        selected_parameters=json.loads((OUT/"selected_parameters.json").read_text()),
        prior_sha256=methods.digest(before),primary_family="physical_v15_two_contracts",
        final_evaluation_authorized_by_user=True,operational_checkpoint="root_readiness_review",
        final_seeds_untouched=True),exclusive=True)


def validate_lock():
    saved = json.loads((OUT/"protocol_lock.json").read_text())
    for key in ("files","prefinal_artifacts"):
        for name,digest in saved[key].items():
            if sha(ROOT/name) != digest: raise AssertionError("Locked file changed: "+name)
    if methods.digest(preserved()) != saved["prior_sha256"]: raise AssertionError("Prior evidence changed")
    if environment() != saved["runtime"]: raise AssertionError("Dependency/thread lock changed")
    return saved


def start_final(cfg, review_approved):
    if not review_approved: raise RuntimeError("Final requires root readiness review acknowledgement")
    if (OUT/"final_run_started.json").exists() or (OUT/"final").exists():
        raise RuntimeError("Final was already started; repeating its seeds is forbidden")
    validate_lock()
    write_json(OUT/"final_run_started.json",dict(started_utc=utc(),protocol_lock_sha256=sha(OUT/"protocol_lock.json"),
        seeds=cfg["final_seeds"],command=sys.argv,final_evaluation_attempt=1),exclusive=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase",required=True,choices=["development","selection","calibration","lock","validate-lock","final"])
    parser.add_argument("--review-approved",action="store_true")
    args = parser.parse_args()
    cfg = config()
    if args.phase == "development": train(cfg); return
    if args.phase == "validate-lock": validate_lock(); print("Lock valid",flush=True); return
    registry = json.loads((OUT/"trained_registry.json").read_text())
    if args.phase == "selection": select(cfg,registry)
    elif args.phase == "calibration": calibrate(cfg,registry)
    elif args.phase == "lock": lock(cfg); print("Pre-final protocol locked",flush=True)
    else:
        start_final(cfg,args.review_approved)
        execute(cfg,"final",cfg["final_seeds"],registry)
        validate_lock()


if __name__ == "__main__": main()

