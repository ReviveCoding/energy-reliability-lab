"""Build the complete Korean report and a typed tidy metric table, without preview."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def md_table(frame, decimals=6):
    def cell(value):
        if pd.isna(value):
            return "해당 없음"
        if isinstance(value, (float, np.floating)):
            return f"{value:.3g}" if 0 < abs(value) < 1e-4 else f"{value:.{decimals}f}"
        return str(value).replace("|", "\\|")
    columns = list(frame.columns)
    return "\n".join(["| " + " | ".join(columns) + " |",
                       "| " + " | ".join("---" for _ in columns) + " |"] +
                      ["| " + " | ".join(cell(v) for v in row) + " |"
                       for row in frame.itertuples(index=False, name=None)])


def main():
    market = pd.read_csv(HERE / "market_signal/results/market_rows.csv")
    signal = pd.read_csv(HERE / "market_signal/results/signal_rows.csv")
    physical = pd.read_csv(HERE / "physical/results/per_seed.csv")
    twin = pd.read_csv(HERE / "twinresolve/results/per_seed.csv")
    device = pd.read_csv(HERE / "deviceguard/results/all_runs.csv")
    verification = json.loads((HERE / "VERIFICATION.json").read_text())
    if verification["status"] != "passed":
        raise RuntimeError("Integrated verification must pass before the report is built")
    refs = json.loads((HERE / "references.json").read_text())
    ref_map = {r["id"]: r for r in refs}
    counts = [len(x) for x in (market, signal, physical, twin, device)]
    if counts != [380, 400, 1600, 540, 352]:
        raise ValueError(f"Unexpected full-protocol result sizes: {counts}")

    mm = market.groupby(["dataset", "method"]).mean(numeric_only=True)
    market_rows = []
    for key, label in [("anchor_selected", "개발기간에서 선택한 강한 기준선"),
                       ("forecast_only_4K", "Forecast-only, 동일 추가 update 수"),
                       ("ridge", "Ridge"), ("aux_common_guard", "Aux, 공통 gamma + guard"),
                       ("aux_state_guard", "Aux, 관측상태 gamma + guard"),
                       ("noaux_state_guard", "No-aux, 관측상태 gamma + guard"),
                       ("ensemble_state_guard", "Ensemble, 관측상태 gamma + guard")]:
        market_rows.append({"방법": label, "합성 MSE": mm.loc[("synthetic", key), "weighted_mse"],
                            "UCI MSE": mm.loc[("uci_appliances", key), "weighted_mse"],
                            "UCI MAE, Wh": mm.loc[("uci_appliances", key), "weighted_mae_Wh"]})
    ss = signal.groupby(["scenario", "method"]).mean(numeric_only=True)
    signal_rows, coherence_rows = [], []
    for condition, label in [("matched", "Matched"), ("wrong_prior", "잘못된 prior"),
                              ("wrong_release", "잘못된 release law"), ("both_wrong", "둘 다 잘못됨")]:
        signal_rows.append({"조건": label,
            "Raw = joint": ss.loc[(condition,"raw_equal_grid"),"log_score"],
            "기존 hard": ss.loc[(condition,"hard_supplied"),"log_score"],
            "교정 후 hard": ss.loc[(condition,"hard_calibrated_before_issue"),"log_score"],
            "교정 후 soft": ss.loc[(condition,"soft_calibrated_two_trust"),"log_score"],
            "생성 기준선": ss.loc[(condition,"coherent_generative"),"log_score"]})
        coherence_rows.append({"조건": label,
            "교정 hard 최대 오차의 seed 평균": ss.loc[(condition,"hard_calibrated_before_issue"),"issued_prior_coherence_error"],
            "교정 soft 최대 오차의 seed 평균": ss.loc[(condition,"soft_calibrated_two_trust"),"issued_prior_coherence_error"],
            "Soft 행 주변분포 L1 변화": ss.loc[(condition,"soft_calibrated_two_trust"),"maximum_row_l1_shift"],
            "Soft 열 주변분포 L1 변화": ss.loc[(condition,"soft_calibrated_two_trust"),"maximum_column_l1_shift"]})
    pp = physical[physical.fit_budget.eq(16)].groupby(["cell", "method"]).mean(numeric_only=True)
    physical_rows = []
    for key, label, calibration in [("frozen_base", "Frozen", 0),
        ("original_editable", "기존 editable", 0),
        ("area_on_original_queries", "동일 질의 + area", 0),
        ("area_editable", "Area + editable 선택", 0),
        ("area_source_mse_guard", "Area + source 교정", 128),
        ("area_target_mse_guard", "Area + target 교정", 128),
        ("original_target_mse_guard", "기존 editable + target 교정", 128)]:
        physical_rows.append({"방법":label, "추가 교정 쌍":calibration,
            "Matched":pp.loc[("matched",key),"response_mae_kwh"],
            "온도만 변화":pp.loc[("temperature_only",key),"response_mae_kwh"],
            "열화만 변화":pp.loc[("degradation_only",key),"response_mae_kwh"],
            "온도와 열화":pp.loc[("temperature_and_degradation",key),"response_mae_kwh"]})
    tt = twin.groupby(["track", "scenario", "method"]).mean(numeric_only=True)
    twin_rows = []
    for track, prefix in [("synthetic_dynamics", "합성"), ("uci_energy_with_simulated_releases", "UCI")]:
        for scenario, label in [("learned_risk", "학습된 위험"), ("biased_risk", "지속 편향"),
                                 ("abrupt_biased_risk", "중간 편향 발생")]:
            twin_rows.append({"자료·조건": f"{prefix}, {label}",
                "Fixed + support":tt.loc[(track,scenario,"fixed_support"),"mean_interval_score"],
                "Shared + support":tt.loc[(track,scenario,"shared_replace_support"),"mean_interval_score"],
                "Two-tail full risk":tt.loc[(track,scenario,"tail_replace_support"),"mean_interval_score"],
                "Two-tail learned trust":tt.loc[(track,scenario,"tail_trust_support"),"mean_interval_score"]})
    dd = device.groupby(["scenario", "representation", "method"]).mean(numeric_only=True)
    device_rows=[]
    for scenario in ("matched","cohort_shift"):
        for representation, method in [("shared_slope","identity"), ("state_interaction","identity"),
                                        ("state_interaction","rollout_isotropic"),
                                        ("state_interaction","rollout_diagonal")]:
            row=dd.loc[(scenario,representation,method)]
            device_rows.append({"조건":scenario, "표현":representation, "방법":method,
                                "정상 MSE":row.mse_normal,"오래된 입력 MSE":row.mse_stale,
                                "결측 MSE":row.mse_missing,"평균 MSE":row.mse_mean,
                                "최악 상태 MSE":row.mse_worst})

    tidy=[]
    def add(frame, project, dataset_field=None, scenario_field=None, metrics=(), units=None):
        for row in frame.to_dict("records"):
            dataset=row.get(dataset_field,"synthetic") if dataset_field else "synthetic"
            scenario=row.get(scenario_field,"all_paths") if scenario_field else "all_paths"
            for metric in metrics:
                value=row.get(metric)
                if value is None or pd.isna(value):
                    continue
                unit=units(metric,dataset) if callable(units) else units.get(metric,"dimensionless")
                tidy.append({"project":project,"dataset":dataset,"scenario":scenario,
                    "method":row["method"],"seed":int(row["seed"]),
                    "fit_budget":row.get("fit_budget",""),
                    "representation":row.get("representation",""),
                    "metric":metric,"value":float(value),"unit":unit,"version":"2.0"})
    add(market,"MarketForge-QTR","dataset",metrics=["weighted_mse","worst_path_mse","normal_mse",
        "delayed_mse","missing_mse","outage_recovery_mse","weighted_mae_Wh",
        "worst_relative_regression","any_path_regression_over_1pct","weighted_activation_rate"],
        units=lambda m,d: "Wh" if m.endswith("Wh") else "standardized_target_squared" if m.endswith("mse") else "dimensionless")
    add(signal,"SignalForge-QX","dataset","scenario",metrics=["log_score","brier","ordered_crps",
        "stage1_log_score","prior_log_score","event_log_score","issued_prior_coherence_error",
        "normalization_error","minimum_probability","maximum_row_l1_shift","maximum_column_l1_shift",
        "maximum_soft_dual_gradient_error"],units=lambda m,d:"nats" if "log_score" in m else "ordered_bin_score" if m=="ordered_crps" else "dimensionless")
    add(physical,"Physical",scenario_field="cell",metrics=["response_mae_kwh","response_mse_kwh2",
        "trajectory_mae_kwh","anchor_max_change_kwh","raw_capacity_violation_rate",
        "raw_operating_violation_rate","increment_envelope_violation_rate","shrink_lambda"],
        units=lambda m,d:"kWh_squared" if m.endswith("kwh2") else "kWh" if m.endswith("kwh") else "dimensionless")
    add(twin,"TwinResolve","track","scenario",metrics=["coverage","lower_miss_rate","upper_miss_rate",
        "coverage_error_abs","mean_width","mean_interval_score","rolling_120_coverage_min",
        "rolling_120_coverage_max","support_violation_rate","finite_identity_error",
        "max_accounting_error","mean_beta_stage1","mean_beta_stage2"],
        units=lambda m,d: ("Wh" if d.startswith("uci") else "normalized_residual_units") if m in ("mean_width","mean_interval_score") else "dimensionless")
    add(device,"DeviceGuard",scenario_field="scenario",metrics=["mse_normal","mse_stale","mse_missing",
        "mse_mean","mse_worst","mse_weighted","household_p95_worst_mse","clipping_rate",
        "missing_population_component","excess_vs_public_mean","excess_vs_public_worst"],
        units=lambda m,d:"dimensionless" if m=="clipping_rate" else "standardized_target_squared")
    tidy_frame=pd.DataFrame(tidy)
    assert np.isfinite(tidy_frame.value.to_numpy()).all()
    assert not tidy_frame.duplicated(["project","dataset","scenario","method","seed","fit_budget","representation","metric"]).any()
    tidy_frame.to_csv(HERE / "experiment_results.csv",index=False)

    substitutions={
        "@@MARKET@@":md_table(pd.DataFrame(market_rows)),
        "@@SIGNAL@@":md_table(pd.DataFrame(signal_rows)),
        "@@COHERENCE@@":md_table(pd.DataFrame(coherence_rows)),
        "@@PHYSICAL@@":md_table(pd.DataFrame(physical_rows)),
        "@@TWIN@@":md_table(pd.DataFrame(twin_rows)),
        "@@DEVICE@@":md_table(pd.DataFrame(device_rows)),
        "@@ROW_COUNT@@":f"{sum(counts):,}","@@METRIC_COUNT@@":f"{len(tidy_frame):,}",
        "@@TEST_COUNT@@":str(verification["new_tests_passed"]),
        "@@SOURCE_COUNT@@":str(len(refs)),
        "@@REF_LIST@@":"\n".join(f"{i+1}. [{r['id']}: {r['title']}]({r['url']}). {r['authors']}, {r['venue']}, {r['year']}. {r['role']}." for i,r in enumerate(refs)),
    }
    text=(HERE / "report_template_ko.md").read_text()
    for key,value in substitutions.items():
        text=text.replace(key,value)
    for rid,ref in ref_map.items():
        text=text.replace(f"[[{rid}]]",f"[{rid}]({ref['url']})")
    assert not re.search(r"@@[A-Z_]+@@|\[\[R\d+\]\]",text)
    assert "—" not in text and "**" not in text
    (HERE / "REPORT_KO.md").write_text(text)
    metadata={"seed_method_condition_rows":sum(counts),"by_project":dict(zip(
        ["MarketForge-QTR","SignalForge-QX","Physical","TwinResolve","DeviceGuard"],counts)),
        "tidy_metric_rows":len(tidy_frame),"references":len(refs),
        "report_sha256":hashlib.sha256(text.encode()).hexdigest(),
        "metrics_sha256":hashlib.sha256((HERE / "experiment_results.csv").read_bytes()).hexdigest()}
    (HERE / "build_summary.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata,ensure_ascii=False))


if __name__=="__main__":
    main()
