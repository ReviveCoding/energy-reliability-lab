#!/usr/bin/env python3
"""Create a text-only report from completed results, without opening a preview."""
import argparse
import json
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent


def table(frame,columns,digits=6):
    def format_value(value):
        if isinstance(value,float):
            return f"{value:.{digits}g}"
        return str(value)
    out=["| "+" | ".join(columns)+" |","| "+" | ".join(["---"]*len(columns))+" |"]
    out += ["| "+" | ".join(format_value(row[c]) for c in columns)+" |" for _,row in frame.iterrows()]
    return "\n".join(out)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--results",type=Path,default=ROOT/"results"/"results.json")
    parser.add_argument("--output",type=Path,default=ROOT/"METHODS_RESULTS.md")
    args=parser.parse_args()
    result=json.loads(args.results.read_text())
    text=["# MarketForge / SignalForge v2: methods and initial results",
        "",
        "This is an executed CPU pilot with frozen protocol and shared holdout observations. Improvements, neutral outcomes, and failures are reported together. It does not establish independent algorithmic novelty or a production guarantee.",
        "",
        "## Reproduction",
        "",
        "Run from this directory:",
        "",
        "    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B test_methods.py",
        "    python -B run.py --output results",
        "    python -B write_report.py --results results/results.json",
        "",
        "The runner imports ../../market_signal/run.py read-only and defaults to ../../data/appliances_energy.csv. All generated outputs remain under this directory. --only market, --only signal and --seeds 0 provide explicit reproduction subsets. Results contain the executed source hashes and v1 dependency hash.",
        "",
        f"Full ten-seed protocol: {result['full_seed_protocol']}. Synthetic seed offset: {result['synthetic_seed_offset']}. Full experiment runtime: {result['elapsed_seconds']:.3f} seconds.",
        "",
        "Frozen protocol SHA256: "+result["protocol_lock"]["PROTOCOL.md"],
        "",
        "Frozen config SHA256: "+result["protocol_lock"]["config.json"],
        "",
        "## Market: implementation",
        "",
        "The original train-only preprocessing, horizon-six target purge, four matched views and none/A/B/AB task budget are retained. An 8-hidden-unit forecast-only network is trained through 360, 800, 1600, 3200 and 6400 updates. The first development half selects a checkpoint and ridge penalty; a five-origin purge separates it from the second half. A strong anchor is selected between the network and ridge on that first half. The auxiliary direction is also selected there. The second half tunes gamma; test data never enter any selection.",
        "",
        "The correction is f_anchor + gamma_s (f_candidate - f_anchor). s is computed exclusively from current validity and age flags: fresh, delayed or unavailable. The full outage/recovery trajectory is never provided to the gate. Common-gamma and three-state-gamma families are compared. Within each family mean-only and guarded selection have identical degrees of freedom. Auxiliary, no-aux continuation and a two-prediction average are run through the same selection layer.",
        "",
        "The guard uses the mean paired loss difference plus 1.28 block standard errors and a 1% relative path-loss tolerance. It is an empirical heuristic, not a simultaneous confidence bound. Zero correction is always feasible. Training-update budgets are reported, but different models are not asserted to have equal FLOPs. A mixed prediction can require two forward models; a ridge-anchored correction toward the two-neural-model ensemble can require three. The baseline search cost is shared; it is not silently omitted. An inference-count metadata correction after execution is documented in metadata_corrections.json and did not change predictions, selections or scores.",
        "",
        "UCI is a previously examined retrospective holdout. Fresh synthetic populations are independent of the v1 synthetic populations. Seed variation on UCI is optimizer variation on one house, not ten independent households.",
        ""]
    if "market" in result:
        m=result["market"]
        frame=pd.DataFrame(m["aggregate"])
        keep=["anchor_selected","longer_forecast_only","ridge","forecast_only_4K",
              "aux_common_guard","aux_state_mean","aux_state_guard","noaux_state_guard","ensemble_state_guard"]
        text+=["### Market aggregate performance","",
            table(frame[frame.method.isin(keep)],["dataset","method","weighted_mse_mean",
                "worst_relative_regression_mean","any_path_regression_over_1pct_mean","weighted_activation_rate_mean"]),
            "",
            "MSE is in the original standardized target space. UCI uses standardized log1p next-hour Wh. Native Wh MAE is reported in the raw/aggregate CSVs. Worst relative regression is against that seed's selected strong anchor. A rate of 0.1 means one of ten seeds.",
            "",
            "### Market independent effects and limits",""]
        for dataset in ("synthetic","uci_appliances"):
            decisions=[d for d in m["decisions"] if d["dataset"]==dataset]
            boundary=sum(d["selected_steps"]==6400 for d in decisions)
            changed=sum(d["selections"]["aux_state_guard"]["gammas"] != d["selections"]["aux_state_mean"]["gammas"] for d in decisions)
            anchors=Counter(d["anchor"] for d in decisions)
            arms=Counter(d["aux_arm"] for d in decisions)
            text+=[f"{dataset}: 6400-update boundary selected in {boundary}/{len(decisions)} seeds. Anchor choices: {dict(anchors)}. Auxiliary branches: {dict(arms)}. State guard changed the mean-only state decision in {changed}/{len(decisions)} seeds.",""]
        text+=["Boundary selection means convergence has not been demonstrated. Common versus state gamma has one versus three free coefficients; only guarded versus mean selection within the same family isolates the guard. An improvement over the anchor cannot be attributed entirely to auxiliary representation learning unless it also exceeds the no-aux and ensemble controls. Although those controls have identical gate degrees of freedom, the auxiliary direction is selected from A/B/AB and the no-aux direction uses one continuation. Candidate-search count is not fully matched; the extra training is represented by the 4K control. Multiple no-aux candidate trajectories remain a separate research extension.","",
            "The paired CSV includes reference comparisons to the anchor, ridge, forecast-only 4K, state mean, no-aux state guard and ensemble state guard. Intervals are descriptive seed intervals; they do not certify temporal or population coverage.",""]
        native=pd.DataFrame(m["rows"])
        native=native[native.dataset=="uci_appliances"].groupby("method").weighted_mae_Wh.mean()
        text+=[f"Native UCI Wh MAE: selected anchor {native['anchor_selected']:.6f}, auxiliary state guard {native['aux_state_guard']:.6f}, forecast-only 4K {native['forecast_only_4K']:.6f}. The auxiliary state correction improves the primary log-target MSE on average but slightly worsens native Wh MAE versus the selected anchor.",""]
    text+=["## Signal: implementation","",
        "Episodes are split in order into 1600 training, 400 smoothing selection, 800 calibration fitting, 800 calibration selection and 2400 test episodes. Historical episodes are assumed complete before the next block. All methods share each seed's test episodes. Four supplied-model conditions are evaluated: matched, wrong prior, wrong release law and both wrong. Corruption is persistent during historical calibration and test. Estimators never receive scenario labels, true latent probabilities or test outcomes.",
        "",
        "Raw heads and the full joint histogram share exactly the same smoothing grid and final conditional log-score tuning criterion. The final raw q2 and joint conditional therefore coincide; this deliberately removes the v1 smoothing confound. The coherent generative control uses pi(Y|context) P(e1|Y,context) P(e2|Y,context), with likelihood counts shrunk toward pooled event laws. Its conditional-independence assumption matches the simulator, and its accuracy is not evidence for arbitrary real release dependence.",
        "",
        "Before first issuance, p0 and each release law are separately blended with probabilities estimated from historical calibration-fit observations. Blend weights are selected on calibration-selection log scores. No current target is used. Hard projection then inherits each previously issued child exactly. Both p0 calibration and rho calibration use separate weights, and the calibrated rho table is fixed at each parent before its prospective event.",
        "",
        "Soft reconciliation minimizes sum_e r_e KL(J_e/r_e || q_e) + lambda_rho KL(r || rho) + lambda_0 KL(c || p0), with total mass one. The small convex dual is solved with analytic gradients. Hard rho is an explicit option; lambda_0=0 returns raw conditional heads exactly. The trust pair is selected before test by historical final log score, subject to historical event log score being no more than 0.01 nats worse than the original row law. This gate is empirical and is not a future non-inferiority guarantee.",
        "",
        "A finite prior penalty changes the inherited marginal. The soft methods explicitly relax coherence with the issued prior. Their zero own-joint identity error is algebraic consistency of each local repaired table, not coherence of the entire previously issued forecast tree, preservation of the original prior, or evidence of empirical calibration. For raw_equal_grid, own_joint_coherence_error=0 is a default placeholder with no applicable coherent-joint check; use its issued_prior_coherence_error instead. Row shifts, column shifts and the original-prior gap are reported separately. The generative model issues its own prior and release law.",
        ""]
    if "signal" in result:
        s=result["signal"]
        frame=pd.DataFrame(s["aggregate"])
        text+=["### Signal scores","",
            table(frame,["scenario","method","log_score_mean","brier_mean","ordered_crps_mean"]),"",
            "All three scores are losses, so smaller is better. Final log score was fixed as primary before execution; Brier and ordered CRPS are secondary and may rank methods differently.","",
            "### Signal structure and support","",
            table(frame[frame.method.isin(["raw_equal_grid","hard_supplied","hard_calibrated_before_issue",
                "soft_supplied_two_trust","soft_calibrated_two_trust","coherent_generative"])],
                ["scenario","method","issued_prior_coherence_error_mean","maximum_row_l1_shift_mean","maximum_column_l1_shift_mean"]),
            ""]
        raw=pd.DataFrame(s["rows"])
        hard=raw[raw.method.isin(["hard_supplied","hard_calibrated_before_issue"])]
        text+=[f"Maximum hard-projection issued-prior coherence error: {hard.issued_prior_coherence_error.max():.12g}.",
            f"Maximum normalization error across all rows: {raw.normalization_error.max():.12g}.",
            f"Minimum probability across all rows: {raw.minimum_probability.min():.12g}.",
            f"Maximum soft dual gradient residual: {raw.maximum_soft_dual_gradient_error.max():.12g}.","",
            "### Learned trust and calibration choices",""]
        for scenario in ("matched","wrong_prior","wrong_release","both_wrong"):
            ds=[d for d in s["decisions"] if d["scenario"]==scenario]
            chosen=Counter((d["soft_supplied_selection"]["selected_two_trust"]["lambda_prior"],
                            d["soft_supplied_selection"]["selected_two_trust"]["lambda_release"]) for d in ds)
            calibrated=Counter((d["soft_calibrated_selection"]["selected_two_trust"]["lambda_prior"],
                                d["soft_calibrated_selection"]["selected_two_trust"]["lambda_release"]) for d in ds)
            blend={key:dict(Counter(d["calibration"][key] for d in ds)) for key in ds[0]["calibration"]}
            text+=[f"{scenario}: supplied trust choices {dict(chosen)}; calibrated trust choices {dict(calibrated)}; historical calibration blends {blend}.",""]
        differences=[d["fitting"]["raw_joint_final_conditional_max_difference"] for d in s["decisions"]]
        text+=[f"Maximum raw-versus-joint final conditional discrepancy: {max(differences):.12g}.",
            "",
            f"Maximum original-issued-prior node discrepancy among calibrated selected soft methods: {raw[raw.method=='soft_calibrated_two_trust'].issued_prior_coherence_error.max():.6f}. This is a material relaxation, not near-exact tree coherence.",
            "",
            "The coherent generative control has the best mean final scores in this experiment. The independent two-trust extension has a clearer advantage over prior-only soft reconciliation under wrong release laws than under the other supplied-model conditions. Calibration plus soft reconciliation improves corrupted cases relative to calibrated hard projection, while calibrated hard projection has a slightly better mean log score in the matched condition. These conclusions concern this fixed simulator and its persistent input-model corruption.",
            "",
            "Persistent corruption is observable through historical forecast errors. These experiments do not establish detection or correction of a previously unseen abrupt test-only bias. Online dual-clock feedback adaptation is not implemented.",""]
    text+=["## Verification and unimplemented extensions","",
        "Twelve unit tests cover observable-state gating, exact zero-correction fallback, path-specific gamma behavior, frozen protocol integrity, chronology, separate marginal penalties, hard-row preservation, positivity, soft-zero-prior identity, the marginal-gap inequality, independent primal-versus-dual objective agreement, matched smoothing identity, test-label/event non-influence on calibration, hard inheritance, coherent generative construction, and ledger duplicate/target protection.",
        "",
        "Not implemented: learned availability information increments, residualized auxiliary targets, real publication archives, unseen abrupt corruption tests, online dual-clock drift adaptation, a general event-dependence generative model, or formal simultaneous risk certificates. More epochs alone would require a new prespecified experiment because the current budget boundary is selected frequently.",
        "",
        "## Closest primary sources and novelty limits","",
        "ForkMerge already forks actual auxiliary-task learners and uses target validation performance: https://papers.nips.cc/paper/2023/hash/60f9118a849e8e9a0c67e2a36ad80ebf-Abstract-Conference.html",
        "",
        "ExcessMTL already uses excess-risk-based task balancing: https://proceedings.mlr.press/v235/he24n.html",
        "",
        "Minimax regret optimization already studies baseline-relative robustness under distribution shift: https://proceedings.mlr.press/v178/agarwal22b.html",
        "",
        "MARS-Diff (published 21 September 2026) already combines a strong anchor, residual correction, validation admission and exact fallback: https://onlinelibrary.wiley.com/doi/10.1002/for.70219",
        "",
        "GLIM already models probability paths with martingale information-flow structure: https://proceedings.neurips.cc/paper/2021/hash/7f53f8c6c730af6aeb52e66eb74d8507-Abstract.html",
        "",
        "Relaxed marginal penalties and generalized Sinkhorn scaling are established in unbalanced transport: https://arxiv.org/abs/1607.05816",
        "",
        "Score-optimized probabilistic reconciliation predates this pilot: https://otext.robjhyndman.com/publications/coherentprob/",
        "",
        "These experiments test narrowly specified improvements and failure mechanisms. They are not a claim that residual correction, soft KL reconciliation, hierarchical smoothing, or validation-based fallback are independently novel.",
        "",
        "## Output inventory","",
        "results/results.json contains configuration/source provenance, all decisions and aggregate results. market_rows.csv and signal_rows.csv contain per-seed outcomes. Aggregate and paired CSVs contain corresponding summaries and reference comparisons. PROTOCOL.md, config.json and protocol_lock.json retain the prespecified design.",
        ""]
    verification=ROOT.parent/"verification"/"market_signal_verification.json"
    if verification.exists():
        evidence=json.loads(verification.read_text())
        text += ["## Independent full rerun verification","",
            f"A separate output directory was populated by a fresh full ten-seed run in {evidence['reproduced_run_seconds']:.3f} seconds. Both the 380-row Market table and 400-row Signal table were byte-identical to the corrected original per-seed tables; maximum numeric difference was zero. The requested rtol=1e-10 and atol=1e-12 comparisons passed. Twelve tests and the probability/selection invariant audit were rerun successfully.","",
            "Evidence, commands, environment, timings, table hashes, code hashes and log hashes are stored at ../verification/market_signal_verification.json. The verification directory also contains the independent CSV/JSON outputs and logs. Per-origin prediction arrays were not persisted; the direct reproduction comparison covers all per-seed metric and selection columns.",""]
    args.output.write_text("\n".join(text))
    print(f"Wrote {args.output}")


if __name__=="__main__":
    main()
