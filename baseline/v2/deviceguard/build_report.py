"""Build a plain Markdown result note without preview or optional libraries."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def table(frame):
    def fmt(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.6f}"
        return str(value)
    header = "| " + " | ".join(frame.columns) + " |"
    separator = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = ["| " + " | ".join(fmt(x) for x in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, separator] + rows)


def main():
    a = pd.read_csv(RESULTS / "aggregate.csv")
    f = pd.read_csv(RESULTS / "all_runs.csv")
    g = pd.read_csv(RESULTS / "paired_geometry.csv")
    p = pd.read_csv(RESULTS / "paired_representation.csv")
    public = pd.read_csv(RESULTS / "public_audit.csv")
    manifest = json.loads((RESULTS / "manifest.json").read_text())
    check = json.loads((RESULTS / "verification.json").read_text())
    outcomes = a[a.method.isin(["identity", "rollout_isotropic", "rollout_diagonal"])][[
        "scenario", "representation", "method", "mse_normal_mean", "mse_stale_mean", "mse_missing_mean",
        "mse_mean_mean", "mse_worst_mean", "household_p95_worst_mse_mean"]]
    rep = p[(p.method == "identity") & p.metric.isin([
        "mse_stale", "mse_mean", "mse_worst", "household_p95_worst_mse"])][[
            "scenario", "metric", "mean_difference", "ci95_low", "ci95_high", "wins"]]
    geo = g[(g.control == "rollout_isotropic") & (g.metric == "mse_worst")][[
        "scenario", "representation", "mean_difference", "ci95_low", "ci95_high", "wins"]]
    slopes = a[a.method.isin(["identity", "nonprivate_sgd"])][[
        "scenario", "representation", "method", "weather_slope_normal_mean", "weather_slope_stale_mean"]]
    audit = public.groupby(["representation", "method"])[[
        "public_validation_worst_objective", "public_audit_worst_mse"]].mean().reset_index()
    audit = audit[audit.method.isin(["one_step_diagonal", "rollout_isotropic", "rollout_diagonal"])]
    diagnostic = a[(a.representation == "state_interaction") & (a.method == "rollout_diagonal")][[
        "scenario", "missing_population_component_mean", "mse_missing_mean",
        "missing_mse_minus_population_component_mean", "excess_vs_public_worst_mean"]]
    counts = f[f.representation == "state_interaction"][[
        "mse_normal", "mse_stale", "mse_missing"]].idxmax(axis=1).value_counts().to_dict()
    text = f"""# DeviceGuard v2: 방법과 초기 결과

## 결론

weather×stale 항을 하나 추가한 표현 수정은 오래된 weather 입력의 손실과 평균 예측 손실을 일관되게 줄였다. 같은 공개 탐색 예산에서 다단계 diagonal geometry가 isotropic geometry보다 최종 worst-state MSE를 낮춘다는 증거는 얻지 못했다. 표현의 효과를 DP 기하의 효과와 분리한 결과다.

이 결과는 관측 신뢰도가 다른 입력에 같은 weather 계수를 강제했던 구조적 병목을 지지한다. 실제 가구 성능, foundation model, 새로운 DP 기하의 우위 또는 배포 가능한 개인정보 보호를 입증한 결과는 아니다.

## 설계와 사전 고정

기존 10차원 shared_slope와 weather×stale를 추가한 11차원 state_interaction을 비교했다. 두 표현은 같은 가구, target, 공개 기반 표준화와 첫 10개 Gaussian noise 좌표를 공유한다. private loss의 상태 가중치 0.6/0.2/0.2는 유지했다.

공개 fit 128가구, rollout train 256가구, validation 128가구, audit 128가구를 분리했다. private train 256가구와 test 128가구도 모든 다른 집단과 분리했다. 공개 population은 기존 response coefficient 0.75를 유지하고, private는 0.85와 intercept 증가 0.2를 유지한다. 공개 자료를 private에 맞추기 위해 몰래 변환하지 않았다.

기존 전체 가구 집계, Poisson q=0.125, 고정 normalizer 32, sigma=2, C=1, 160 steps, learning rate=0.08과 accountant를 보존했다. reference_v1.py는 원본의 정확한 복사본이다. private aggregate로 state weights나 geometry를 적응하지 않는다.

공개 rollout은 실제 160단계 학습 후 disjoint validation의 worst-state MSE를 noise replicate 3개에 대해 평균한다. isotropic과 diagonal 후보군은 각각 65개 후보와 같은 scalar scale을 사용한다. diagonal은 determinant-one shape를 추가하며 두 후보군은 포함관계가 아니다. 독립 public audit는 새 가구와 새 noise replicate 3개를 사용한다. 모든 공개 선택 이후에만 private 데이터를 생성하고, geometry를 두 private 시나리오에서 고정해 재사용한다.

public-only, nonprivate SGD, nonprivate ridge, fixed small radius와 identity update를 공개 초기 모델 쪽으로 절반 축소하는 고정 control도 보존했다. 후자의 shrinkage는 기존 DP output의 고정 postprocessing이다.

프로토콜 SHA256: `{manifest['protocol_sha256']}`. v1 진단을 바탕으로 만든 후속 실험이며 새로운 RNG namespace를 사용했다. 같은 두 generator family이므로 완전히 새로운 현실 분포에 대한 확증은 아니다. test 후 primary나 선택 목적을 바꾸지 않았다. 완료 실행은 {manifest['runtime_seconds']:.2f}초, {manifest['n_evaluated_models']}개 모델 평가 행과 {manifest['n_household_result_rows']:,}개 가구별 결과 행을 남겼다. 독립 반복의 수는 seed 8개다.

## 실제 unseen-household 결과

MSE는 공개 fit의 target 표준편차로 정규화한 제곱 단위다. 표는 seed 평균이다. worst는 각 seed에서 state 평균의 max를 구한 뒤 평균하며, household p95는 각 가구의 worst-state 손실의 95분위수다.

{table(outcomes)}

### 표현의 기여

identity를 고정한 상태에서 state_interaction minus shared_slope의 paired 차이다. 음수가 개선이다.

{table(rep)}

matched의 primary worst 차이는 구간이 0을 포함하지만 stale 및 평균 손실은 모든 seed에서 개선됐다. cohort shift에서는 primary도 감소했다. 새로운 표현의 최악 상태 집계는 `{counts}`다. 결측 상태가 남은 primary 손실을 지배하므로 stale 개선의 크기를 worst 하나로만 평가하면 놓치는 부분이 있다.

원 단위의 weather 계수는 다음과 같다. 기존 표현은 normal과 stale가 같은 계수를 사용한다.

{table(slopes)}

알려진 생성식의 pointwise 최적 weather 계수는 matched에서 normal 0.823324, stale 0.350515이고 cohort shift에서는 normal 0.843801, stale 0.350515다. 이는 모집단 계산이며 유한 표본과 household-bias 추론을 포함한 실측 최적 계수는 아니다.

### geometry의 추가 기여

primary contrast인 rollout_diagonal minus rollout_isotropic의 worst-state 차이다.

{table(geo)}

네 조건 모두 구간이 0을 포함한다. 독립 public audit와 selection 결과도 구분했다.

{table(audit)}

새 표현에서 diagonal은 selection objective가 조금 낮지만 독립 public audit 평균은 조금 높다. 작은 selection 이득으로 anisotropy의 우위를 주장하지 않는다. 모든 control 결과는 aggregate.csv에 보존했다.

## 정보 손실과 reference regret

missing의 알려진 모집단 성분은 `(0.85² × weather_scale² + 0.2²) / public_target_sd²`다. 관측되지 않은 독립 weather와 출력 잡음의 성분이며 전체 Bayes risk나 유한 test 손실의 정확한 분해가 아니다. 뺀 값은 유한 표본에서 음수일 수도 있다.

{table(diagnostic)}

공개 reference는 공개 fit/train/validation으로 상태별로 따로 적합한 10-feature ridge 세 개이며 두 표현에서 같다. private test의 state loss minus reference loss와 그 state max를 보존했다. 이는 공개 기준 모델 대비 regret이며 Bayes excess risk가 아니다. private response와 public response가 달라 reference보다 좋아져 음수가 될 수 있다. 이 진단은 선택 기준이나 사후 primary로 사용하지 않았다.

## 검증과 수정 기록

10개 집중 검사가 통과했다. vectorized rollout과 원래 업데이트의 일치, 빈 Poisson batch, 가구 집계와 whitened sensitivity, 표현과 target 보존, 같은 후보 예산, public-only 선택, 공통 reference를 확인했다. 가구별 결과에서 주요 지표를 다시 계산한 최대 차이는 {check['household_metric_reconstruction_max_abs_error']:.3g}였다. 첫 seed {check['replayed_seed']}를 다시 실행한 최대 차이는 {check['replay_max_abs_error_after_csv_rounding']:.3g}이며 CSV 반올림 수준이다. split 분리, geometry 불변성, source/protocol hash와 원본 무변경을 확인했다.

첫 전체 계산은 집계 함수의 control 값 인자와 control 이름 metadata 충돌로 저장 직전에 중단됐다. 성능 표를 쓰거나 확인하기 전에 인자 이름만 수정하고 회귀 검사를 추가했다. protocol, 데이터, 방법과 선택 목적은 바꾸지 않았다. 실패 시작 manifest와 사유는 failed_run_serialization/에 보존했다.

구간은 seed 8개에 대한 paired t 구간이며 다중 비교 보정 없이 기술적으로 보고한다. 새로운 지역이나 실제 가구에 대한 coverage를 뜻하지 않는다. 모든 가구별 손실과 deterministic seed는 합성 실험용이다.

## 개인정보 보호와 선행연구 경계

single-run randomized recipe의 명목 epsilon은 {manifest['privacy_per_single_randomized_run']['epsilon']:.10f}, delta=1e-6이다. 비공개 난수를 사용하는 수학적 메커니즘의 예산이며 seed-revealing harness의 실제 보호 보장이 아니다. 공유 noise를 쓰는 여러 private 모델의 marginal epsilon을 단순 합산해 joint release를 정당화할 수 없다. 실제 release에는 독립 비공개 난수와 composition 또는 올바른 joint/conditional 분석이 필요하다.

AdaDPS는 비민감 side information을 이용한 private preconditioning을 다루고, GeoClip은 변환 기저의 clipping과 noise 및 이전 noisy gradient를 이용한 적응을 다룬다. DP bilevel optimization도 선행연구가 있다. 따라서 public geometry, anisotropic clipping 또는 bilevel 개념을 새 발명으로 제시하지 않는다.

이번 구현의 기여는 신뢰도를 구분하지 못한 표현 오류를 제거하고, 독립 공개 validation의 다단계 utility로 geometry를 선택하며, 그 추가 효과를 같은 예산의 scalar control과 분리해 검증한 재현 가능한 실험이다. 현재 증거는 표현 수정에 유리하고 diagonal geometry의 추가 우위는 확인하지 못했다.

확인한 1차자료:

1. Li et al., ICML 2022, Private Adaptive Optimization with Side information: https://proceedings.mlr.press/v162/li22x.html
2. Gilani et al., NeurIPS 2025, GeoClip: https://papers.nips.cc/paper_files/paper/2025/hash/093dd0011ada459922e38b86317aa8f3-Abstract-Conference.html
3. Lowy and Liu, NeurIPS 2025, Differentially Private Bilevel Optimization: https://proceedings.neurips.cc/paper_files/paper/2025/hash/275cabf15970186f9a4910702a77d357-Abstract-Conference.html
4. Mironov, Talwar and Zhang, 2019, Renyi Differential Privacy of the Sampled Gaussian Mechanism: https://arxiv.org/abs/1908.10530
5. Agarwal and Zhang, COLT 2022, Minimax Regret Optimization: https://proceedings.mlr.press/v178/agarwal22b.html

다음 확증은 새로운 reliability 계수와 missing mechanism, 공개/비공개 response shift를 미리 정하고 같은 표현의 scalar와 diagonal을 비교해야 한다. 현재 test에서 좋은 조건을 고른 뒤 확증처럼 제시하지 않는다.
"""
    (ROOT / "METHODS_RESULTS.md").write_text(text)
    print(f"Wrote METHODS_RESULTS.md ({len(text)} characters); no preview opened.")


if __name__ == "__main__":
    main()
