from __future__ import annotations
import itertools
import time
import numpy as np
from common import old, aggregates, paired


def availability_state(X):
    """Only current source validity and age indicators, never scenario labels."""
    X = np.asarray(X)
    return np.where(X[..., -2] < .5, 2, np.where(X[..., -1] > .5, 1, 0)).astype(int)


def correction(anchor, candidate, state, gammas):
    gammas = np.asarray(gammas, float)
    if gammas.shape != (3,) or np.any(gammas < 0) or np.any(gammas > 1):
        raise ValueError("three gamma values in [0,1] required")
    return anchor + gammas[state] * (candidate - anchor)


def empirical_guard(new_losses, old_losses, cfg):
    diffs = new_losses - old_losses
    upper = []
    for values in diffs:
        blocks = np.array([values[i:i + cfg["guard_block_size"]].mean()
                           for i in range(0, len(values), cfg["guard_block_size"])])
        se = blocks.std(ddof=1) / np.sqrt(len(blocks)) if len(blocks) > 1 else 0.
        upper.append(float(values.mean() + cfg["guard_standard_error_multiplier"] * se))
    tolerance = cfg["guard_relative_tolerance"] * old_losses.mean(1)
    return bool(np.all(np.asarray(upper) <= tolerance)), upper, tolerance.tolist()


def choose_gamma(anchor, candidate, state, y, cfg, by_state, guarded):
    weights = np.asarray(cfg["path_probabilities"])
    base_loss = (anchor - y) ** 2
    choices = list(itertools.product(cfg["gamma_grid"], repeat=3)) if by_state else [
        (g, g, g) for g in cfg["gamma_grid"]]
    best_gamma, best_risk = (0., 0., 0.), float(weights @ base_loss.mean(1))
    accepted = 0
    for gammas in choices:
        prediction = correction(anchor, candidate, state, gammas)
        loss = (prediction - y) ** 2
        ok, _, _ = empirical_guard(loss, base_loss, cfg)
        if guarded and not ok:
            continue
        accepted += 1
        risk = float(weights @ loss.mean(1))
        if risk < best_risk - 1e-14:
            best_gamma, best_risk = gammas, risk
    final = correction(anchor, candidate, state, best_gamma)
    ok, upper, tolerances = empirical_guard((final-y)**2, base_loss, cfg)
    return np.array(best_gamma), {"accepted_candidates": accepted, "total_candidates": len(choices),
        "calibration_risk": best_risk, "heuristic_guard_pass": ok,
        "heuristic_upper": upper, "heuristic_tolerances": tolerances}


def predict_all(net, data):
    return np.stack([net.predict(view)[:, 0] for view in data["X"]])


def fit_ridge(data, select, cfg):
    train = data["train"]
    design = np.concatenate([np.column_stack([data["X"][p, train], np.ones(len(train))]) * np.sqrt(w)
                             for p, w in enumerate(cfg["path_probabilities"])])
    target = np.concatenate([data["Y"][train, 0] * np.sqrt(w) for w in cfg["path_probabilities"]])
    gram, xy = design.T @ design, design.T @ target
    out = []
    for penalty in cfg["ridge_penalties"]:
        beta = np.linalg.solve(gram + penalty * np.eye(gram.shape[0]), xy)
        pred = np.stack([np.column_stack([x, np.ones(len(x))]) @ beta for x in data["X"]])
        loss = ((pred[:, select] - data["Y"][select, 0])**2).mean(1)
        out.append((float(np.asarray(cfg["path_probabilities"]) @ loss), penalty, pred))
    return min(out, key=lambda x: x[0])


def run_market(cfg, seeds, seed_offset, csv_path):
    rows, decisions, metadata = [], [], {}
    weights = np.asarray(cfg["path_probabilities"])
    real = old.empirical_market(csv_path, cfg) if csv_path else None
    for dataset in (["synthetic", "uci_appliances"] if real is not None else ["synthetic"]):
        for seed in seeds:
            started = time.perf_counter()
            data = old.synthetic_market(seed + seed_offset, cfg) if dataset == "synthetic" else real
            metadata[dataset] = dict(data["metadata"])
            metadata[dataset]["holdout_status"] = "new synthetic population" if dataset == "synthetic" else "previously examined UCI holdout reused; exploratory"
            dev = data["dev"]
            half = len(dev) // 2
            select, calibrate = dev[:half-5], dev[half:]
            assert data["origins"][select[-1]] + 5 < data["origins"][calibrate[0]]
            train = data["train"]
            net = old.TinySharedNetwork(data["X"].shape[2], cfg["hidden_units"], 120000 + seed)
            rng = np.random.default_rng(130000 + seed)
            checkpoints, curve = {}, []
            for step in range(1, max(cfg["warmup_checkpoints"]) + 1):
                ix = rng.choice(train, cfg["batch_size"], replace=True)
                path = rng.choice(4, len(ix), p=weights)
                net.step(data["X"][path, ix], data["Y"][ix], old.ARMS["none"],
                         cfg["learning_rate"], cfg["weight_decay"])
                if step in cfg["warmup_checkpoints"]:
                    pred = np.stack([net.predict(x[select])[:, 0] for x in data["X"]])
                    risk = float(weights @ ((pred - data["Y"][select, 0])**2).mean(1))
                    checkpoints[step] = net.copy()
                    curve.append({"updates": step, "selection_weighted_mse": risk})
            selected_steps = min(curve, key=lambda x: x["selection_weighted_mse"])["updates"]
            baseline_net = checkpoints[selected_steps]
            baseline_prediction = predict_all(baseline_net, data)
            fork = baseline_net.copy()
            H = np.column_stack([np.tanh(data["X"][0, train] @ fork.W + fork.b), np.ones(len(train))])
            beta = np.linalg.solve(H.T @ H + .1*np.eye(H.shape[1]), H.T @ data["Y"][train, 1:])
            fork.V[:, 1:], fork.c[1:] = beta[:-1], beta[-1]
            assert np.allclose(predict_all(fork, data), baseline_prediction, atol=1e-14, rtol=1e-14)
            candidates = {}
            for arm, w in old.ARMS.items():
                w = w.copy()
                w[1:] *= cfg["auxiliary_loss_weight"]
                model, _ = old.train_steps(fork.copy(), data, w, cfg, 140000+seed, cfg["candidate_steps"])
                candidates[arm] = predict_all(model, data)
            equal_model, _ = old.train_steps(fork.copy(), data, old.ARMS["none"], cfg, 140000+seed, 4*cfg["candidate_steps"])
            equal_prediction = predict_all(equal_model, data)
            ridge_risk, ridge_penalty, ridge = fit_ridge(data, select, cfg)
            base_risk = float(weights @ ((baseline_prediction[:, select]-data["Y"][select,0])**2).mean(1))
            anchor_name = "ridge" if ridge_risk < base_risk else "longer_forecast_only"
            anchor = ridge if anchor_name == "ridge" else baseline_prediction
            arm = min(("A", "B", "AB"), key=lambda a: weights @ ((candidates[a][:,select]-data["Y"][select,0])**2).mean(1))
            directions = {"aux": candidates[arm], "noaux": candidates["none"],
                          "ensemble": .5*(baseline_prediction+candidates["none"])}
            methods = {"anchor_selected": (anchor, {}),
                "longer_forecast_only": (baseline_prediction, {}),
                "forecast_only_K": (candidates["none"], {}),
                "forecast_only_4K": (equal_prediction, {}),
                "ridge": (ridge, {}),
                "aux_branch_unshrunk": (candidates[arm], {"auxiliary_arm":arm}),
                "noaux_equal_ensemble": (directions["ensemble"], {})}
            states = availability_state(data["X"])
            selections = {}
            for direction, prediction in directions.items():
                for by_state in (False, True):
                    for guarded in (False, True):
                        name = f"{direction}_{'state' if by_state else 'common'}_{'guard' if guarded else 'mean'}"
                        gamma, diagnostic = choose_gamma(anchor[:,calibrate], prediction[:,calibrate],
                            states[:,calibrate], data["Y"][calibrate,0], cfg, by_state, guarded)
                        corrected = correction(anchor, prediction, states, gamma)
                        info = {"gammas": gamma.tolist(), **diagnostic, "auxiliary_arm": arm if direction=="aux" else "none"}
                        methods[name] = (corrected, info)
                        selections[name] = info
            test = data["test"]
            anchor_path_risk = ((anchor[:,test]-data["Y"][test,0])**2).mean(1)
            for method, (prediction, info) in methods.items():
                risk = ((prediction[:,test]-data["Y"][test,0])**2).mean(1)
                is_correction = "_state_" in method or "_common_" in method
                gammas = info.get("gammas", [0.,0.,0.])
                activation = float(weights @ (np.asarray(gammas)[states[:,test]] > 0).mean(1)) if is_correction else 0.
                row = {"dataset": dataset, "seed": seed, "method": method, "anchor_model": anchor_name,
                    "selected_network_updates": selected_steps, "shared_checkpoint_search_updates": max(cfg["warmup_checkpoints"]),
                    "selected_checkpoint_at_budget_boundary": int(selected_steps == max(cfg["warmup_checkpoints"])),
                    "candidate_gradient_updates": 4*cfg["candidate_steps"] if method.startswith("aux_") or method=="forecast_only_4K" else cfg["candidate_steps"] if ("noaux" in method or "ensemble" in method or method=="forecast_only_K") else 0,
                    "gamma_fresh": gammas[0], "gamma_delayed": gammas[1], "gamma_unavailable": gammas[2],
                    "weighted_activation_rate": activation,
                    "weighted_mse": float(weights @ risk), "worst_path_mse":float(risk.max()),
                    "worst_relative_regression":float(np.max(risk/anchor_path_risk-1)),
                    "any_path_regression":int(np.any(risk>anchor_path_risk+1e-12)),
                    "any_path_regression_over_1pct":int(np.any(risk>1.01*anchor_path_risk+1e-12)),
                    "inference_models_upper_bound":3 if method.startswith("ensemble_") and anchor_name=="ridge" else 2 if is_correction or "ensemble" in method else 1}
                row.update({p+"_mse":float(v) for p,v in zip(old.PATHS,risk)})
                if data["native"] is not None:
                    native = np.maximum(0.,np.expm1(np.clip(prediction[:,test]*data["target_scale"][0]+data["target_mean"][0],0,20)))
                    row["weighted_mae_Wh"] = float(weights @ np.abs(native-data["native"][test]).mean(1))
                rows.append(row)
            decisions.append({"dataset":dataset,"seed":seed,"warmup_curve":curve,"selected_steps":selected_steps,
                "ridge_penalty":ridge_penalty,"anchor":anchor_name,"aux_arm":arm,"selections":selections,
                "development_selection_origins":len(select),"development_calibration_origins":len(calibrate),
                "runtime_seconds":time.perf_counter()-started})
            print(f"market v2 {dataset} seed={seed} anchor={anchor_name} warmup={selected_steps} complete",flush=True)
    metrics = ["weighted_mse","worst_path_mse","worst_relative_regression","any_path_regression",
               "any_path_regression_over_1pct","weighted_activation_rate","weighted_mae_Wh"]+[p+"_mse" for p in old.PATHS]
    return {"rows":rows,"aggregate":aggregates(rows,["dataset","method"],metrics),
        "paired":paired(rows,["dataset"],["anchor_selected","ridge","forecast_only_4K","aux_state_mean","noaux_state_guard","ensemble_state_guard"],metrics),
        "decisions":decisions,"metadata":metadata,
        "guard_status":"empirical heuristic only, not simultaneous or distribution-free protection",
        "compute_status":"shared checkpoint search, update counts only; mixtures can use two predictors and ridge-anchored ensemble corrections can use three"}
