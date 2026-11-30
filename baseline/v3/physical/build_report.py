"""Build the Korean account from the immutable completed result tables."""
from pathlib import Path
import json
import pandas as pd

HERE=Path(__file__).resolve().parent


def table(frame, digits=6):
    lines=['| '+' | '.join(str(c) for c in frame.columns)+' |',
           '| '+' | '.join('---' for _ in frame.columns)+' |']
    for row in frame.itertuples(index=False,name=None):
        lines.append('| '+' | '.join(f'{x:.{digits}f}' if isinstance(x,float) else str(x) for x in row)+' |')
    return '\n'.join(lines)


def build():
    cfg=json.loads((HERE/'protocol.json').read_text())
    summary=json.loads((HERE/'results/summary.json').read_text())
    frame=pd.read_csv(HERE/'results/per_seed.csv')
    selections=pd.read_csv(HERE/'results/selection_rows.csv')
    witness=pd.read_csv(HERE/'results/witness_diagnostics.csv')
    admission=pd.read_csv(HERE/'results/admission_audit.csv')
    pairs=pd.read_csv(HERE/'results/paired.csv')
    primary=cfg['primary_budget']
    matched=frame[(frame.total_budget==primary)&(frame.cell=='matched')]
    methods=['frozen_base','old_split','always_area_split','detect_only_area','admit_only_area',
             'detect_admit_area','old_all_fit','area_all_fit','residual_shrink_all_fit','graybox_all_fit']
    main=matched.pivot_table(index='method',columns='mechanism',values='response_mae_kwh').loc[methods].reset_index()
    main=main[['method','no_order_effect','original_weak','strong_order']]
    weak=frame[(frame.total_budget==primary)&(frame.mechanism=='original_weak')].pivot_table(
        index='method',columns='cell',values='response_mae_kwh').loc[methods].reset_index()
    weak=weak[['method','matched','temperature_only','degradation_only','temperature_and_degradation']]
    diag=witness.groupby(['mechanism','total_budget']).agg(
        diagnostic_pairs=('n_diagnostic_pairs','first'),true_effect=('true_effect_kwh','first'),
        detected=('diagnostic_detected','sum'),analytic_power=('analytic_power','first')).reset_index()
    diag['detected']=diag.detected.map(lambda n:f'{n}/8')
    active=selections[selections.method.isin(['detect_only_area','admit_only_area','detect_admit_area'])].pivot_table(
        index=['mechanism','total_budget'],columns='method',values='area_active',aggfunc='sum').reset_index()
    contrasts=pairs[(pairs.total_budget==primary)&(pairs.cell=='matched')&(pairs.metric=='response_mae_kwh')&
        (((pairs.method=='detect_admit_area')&pairs.control.isin(['always_area_split','old_all_fit']))|
         ((pairs.method=='graybox_all_fit')&(pairs.control=='old_all_fit')))]
    contrasts=contrasts[['mechanism','method','control','mean_difference','t95_lower','t95_upper','wins','ties','losses']]
    budgetcurve=frame[(frame.cell=='matched')&frame.method.isin(['old_all_fit','area_all_fit','detect_admit_area','graybox_all_fit'])].pivot_table(
        index=['mechanism','method'],columns='total_budget',values='response_mae_kwh').reset_index()
    viol=frame.groupby('method')[['operating_violation_rate','capacity_violation_rate','increment_violation_rate']].max().loc[methods].reset_index()
    null=matched[matched.mechanism=='no_order_effect'].groupby('method').response_mae_kwh.mean()
    gray_gain=100*(1-null['graybox_all_fit']/null['old_all_fit'])
    b=admission.sort_values('upper_mse_difference').groupby(['seed','mechanism','total_budget']).first().reset_index()
    bottleneck=b.groupby(['mechanism','total_budget']).agg(best_upper_min=('upper_mse_difference','min'),
        best_upper_mean=('upper_mse_difference','mean'),mean_loss_difference=('mean_mse_difference','mean')).reset_index()
    shrink=(frame[frame.method=='residual_shrink_all_fit'].set_index(['seed','mechanism','total_budget','cell']).response_mae_kwh-
            frame[frame.method=='area_all_fit'].set_index(['seed','mechanism','total_budget','cell']).response_mae_kwh)
    text=f'''# Physical v3: 총 관측 비용을 맞춘 진단·최소 확장·독립 admission

## 완료 범위와 핵심 판단

새 seed 8개, 순서효과 강도 3개, 총예산 3개, deployment cell 4개, 방법 10개를 실행했다. 총 {len(frame):,}개 seed별 deployment 행이며, 서로 독립인 {len(frame):,}개 데이터셋이라는 뜻은 아니다. 실행 시간은 약 {summary['elapsed_seconds']:.2f}초이고 불변식 검증 {summary['tests_passed']}개를 통과했다.

이번 결과에서 중요한 점은 효과의 존재를 검출하는 단계와 새 표현의 예측 이득을 승인하는 단계가 실제로 분리됐다는 것이다. 주예산 144 pair에서 strong-order 진단은 8/8 seed에서 통과했지만 독립 admission은 모든 강도와 예산에서 한 번도 통과하지 않았다. Detect-admit 모델은 기존 split 모델로 남았고, 동일 총량을 전부 fitting한 대조군보다 좋아지지 않았다. 문턱을 낮춰 성공으로 바꾸지 않았다.

작은 gray-box는 순서효과가 없는 조건에서 old all-fit 대비 평균 MAE를 {gray_gain:.2f}% 줄였다. 약한 원래 메커니즘에서는 비슷했고, 강한 순서효과에서는 나빴다. 따라서 물리 표현의 적용 범위를 명확히 보여주는 대조군이지 보편적 대체 모델은 아니다.

## 사전 고정과 데이터 접근

프로토콜 SHA-256은 `{summary['protocol_sha256']}`이다. `protocol_lock.json`에 테스트와 main 실행 이전의 시각 및 구현 hash를 기록했다. Main 시작은 `{summary['started_utc']}`이다. 결과를 보고 protocol, penalty, margin 또는 query budget을 바꾼 일이 없다.

원래 source와 v1/v2 결과를 수정하지 않았다. `reference_v1.py`는 v2의 보관 원본과 SHA-256이 일치한다. 테스트에서 strength=1의 trajectory가 원래 simulator와 일치함을 확인했다.

| 항목 | 설정 |
|---|---|
| 새 seed | {', '.join(map(str,cfg['seeds']))} |
| Candidate / unlabeled design | 512 / 384 pair |
| Deployment test | cell별 512 pair |
| 총 관측 예산 | 48, 96, 144 pair |
| Split 배분 | diagnostic, 일반 fitting, admission 각각 B/3 |
| 관측 잡음 | pair 응답 차이 하나의 표준편차 0.04 kWh |
| 물리 rollout 비용 | pair당 2개 |
| Diagnostic | 알려진 pair sigma의 양측 정규 검정, alpha=0.025 |
| Admission | 3개 penalty 후보, family alpha=0.025, Bonferroni t 상한 |
| 실질적 MSE 개선 margin | {cfg['practical_mse_margin_kwh2']} kWh² |
| New-direction penalty | 1, 4, 16; 고정 기본값 4 |
| Target label | 모든 arm에서 0개 |

진단 관측은 new coefficient fitting에도 사용한다. 반면 admission 관측은 fitting에 절대 사용하지 않는다. Split control도 같은 관측을 받으며, `old_split`과 `always_area_split`은 admission을 학습이나 선택에 쓰지 않는다. 이로 인한 기회비용은 모든 label을 fitting에 쓰는 대조군으로 측정한다. 같은 총예산이라는 말은 fitting 표본 수까지 같다는 뜻이 아니다.

모든 진단·fitting·admission 자료는 열화 없는 source 온도 8~32도에서 얻었다. Diagnostic은 SOC 0.5, 20도에서 시행한다. Target는 같은 경로를 사용한 온도 33~43도 변화와 열화의 2×2 조합이다. Source admission으로 target 위험을 통제했다고 주장하지 않는다.

## 메커니즘을 분리한 검증

기존 efficiency 식을 SOC=0.5의 값과 SOC-dependent 편차로 나누고, 편차에 strength를 곱한 뒤 기존 효율 범위 [0.80,0.98]로 제한했다.

- `no_order_effect`, strength 0: 모든 SOC-dependent 항을 제거했다. Degraded cell도 SOC와 무관한 효율이 된다.
- `original_weak`, strength 1: 원래 v2 simulator와 같다.
- `strong_order`, strength 3: SOC-dependent 편차를 키웠다. Source와 target 모두 동일 strength를 적용한다.

학습 함수는 strength나 degradation flag를 입력받지 않는다. 이 값들은 synthetic teacher가 관측을 만들고 평가할 때만 사용한다. 동일 seed 내 강도, budget, factorial cell은 공통 경로와 잡음을 공유하므로 각각 독립 반복으로 세지 않는다.

## 구현한 알고리즘

### 1. 관측값을 읽지 않는 old-null 진단 질의

기존 constrained response feature가 0이고 새 area response는 0이 아닌 두 reversal 후보를 만들었다. 효율 범위 전체에서 운영 범위 [1,9] kWh를 지키는지 먼저 확인하고, area 대비의 제곱을 pair 잡음 분산과 물리 rollout 비용 2로 나눈 값을 최대화했다. 실제 teacher 효과를 보고 선택하지 않았다.

선택된 `safe_large_reversal`은 기존 공간이 구분하지 못하는 순서를 진단한다. Pair 응답에 sigma=0.04의 잡음을 직접 더하므로 sqrt(2)를 다시 곱하지 않는다. Diagnostic alpha=0.025는 각 사전 고정 budget의 단일 검정 기준이다. 여러 budget·메커니즘을 함께 보고 얻는 전체 family의 2.5% 보장은 아니다.

{table(diag)}

No-order에서는 8개 seed 모두 모든 budget에서 거절하지 않았다. 이는 소수의 반복 관측이며 실제 false-positive rate가 0임을 입증하지 않는다. 알려진 Gaussian noise와 exact old-null 가정 아래의 단일-look 검정 성질과 실험의 0/8 관측을 구분한다.

### 2. Residualization과 prior 변환

Unlabeled source bank의 old basis X와 새 area a에 대해 gamma=X의 의사역행렬 곱 a를 계산했다. 새 방향은 a-X gamma이다. 이 자체는 span이나 정보량을 늘리지 않는다.

새 좌표 theta_new와 raw 좌표는 theta_raw=theta_new-gamma b이다. 따라서 원래 ridge prior를 보존하려면 penalty를 ||theta_new-gamma b||²+b²로 변환해야 한다. 기본 penalty 1에서 raw-area ridge와 unseen inputs의 예측까지 동등함을 별도 불변식으로 검증했다.

Penalty 4 또는 16은 b의 prior를 명시적으로 바꾼 추가 후보다. `residual_shrink_all_fit`은 penalty 4를 고정했다. 이번 데이터에서는 penalty 1 대 4의 MAE 변화가 모든 조건을 통틀어 최대 {shrink.abs().max():.9g} kWh로 매우 작았다. 새로운 정보나 의미 있는 regularization 효과를 얻었다고 해석하지 않는다.

### 3. 독립 admission

Diagnostic과 일반 fit 자료로 old model 및 3개 area candidate를 학습했다. 별도 admission pair에서 candidate와 old model의 squared-loss 차이를 계산하고, 세 후보에 Bonferroni 보정한 one-sided t 상한이 -margin보다 작은 경우만 채택했다. 그중 상한이 가장 작은 후보를 선택한다.

Independent zero-mean noise에서는 paired squared-loss 차이의 기대값에 관측 잡음 제곱이 상쇄된다. 하지만 Student-t 상한은 근사이며, 분포 무관 MSE 보장이나 MAE 보장이 아니다. `detect_admit_area`는 diagnostic과 admission을 모두 요구하고, `admit_only_area`와 `detect_only_area`가 각 단계의 역할을 분리한다.

{table(active,0)}

표의 수치는 각 cell을 네 번 세지 않은 seed별 채택 횟수이며 분모는 8이다. Admission 후보 216개 중 69개는 noisy mean loss difference가 -margin보다 작았지만, 불확실성을 포함한 상한은 한 번도 기준을 통과하지 않았다. 최선 후보의 상한조차 모두 양수였다. 따라서 practical margin만 0으로 바꿔도 이 run의 admission은 통과하지 않는다. 이것은 사후 진단일 뿐 규칙을 실제로 바꾸지 않았다.

{table(bottleneck,9)}

### 4. Hard anchor를 보존하는 작은 gray-box

누적 charge C, discharge D, centered temperature tc를 이용해 correction을 b0 D + b1 C tc + b2 D tc로 제한했다. 원래 pure-charge anchor가 tc=0, D=0이므로 모든 prefix에서 correction=0이다.

예측 charge efficiency는 0.93+b1 tc이고 discharge inverse efficiency는 1/0.94-b0-b2 tc다. 8도와 43도에서 linear constraints를 적용하면 그 사이 온도 전체에서 efficiency가 [0.80,0.98]에 있다. Convex quadratic objective를 SLSQP로 풀고 feasibility를 별도 검증했다.

Teacher의 SOC 함수나 degradation sine/cosine를 estimator에 복사하지 않았다. 이 작은 모델은 SOC-dependent 순서효과를 표현하지 못하며, 강한 순서효과에서 불리할 수 있다.

## 주예산 144 pair 결과

아래는 paired terminal response MAE이며 단위는 kWh다. 값이 작을수록 좋다.

{table(main)}

Detect-admit는 모든 조건에서 old split과 동일한 모델이다. No-order에서 불필요한 확장을 막았지만, strong-order에서 필요성이 검출된 뒤에도 admission을 통과시키지 못했다. Source의 독립 approval에 더 많은 정보를 요구하는 설계가 현재 고정 예산에서 비용 대비 효과를 내지 못한 결과다.

`old_split`의 diagnostic 응답은 old basis가 0인 방향이므로 old 계수 추정에 실질적으로 도움이 되지 않는다. Admission도 fitting에서 제외돼, B=144에서 old fitting에 유용한 일반 질의는 48개다. All-fit는 144개를 사용한다. 이 비용 차이는 의도적으로 비교에 포함했다.

### 사전 지정 paired 비교

차이는 candidate minus control이며 음수가 개선이다. 구간은 seed 8개에 대한 서술적 paired t 95% 구간이다. 전체 표에 대한 multiplicity 보정 또는 일반화 보장이 아니다.

{table(contrasts)}

### 총예산에 따른 결과

{table(budgetcurve)}

## Source-only admission과 shift

원래 weak mechanism의 factorial 결과는 다음과 같다.

{table(weak)}

두 shift가 함께 있을 때 frozen baseline이 source에서 학습한 correction보다 좋은 현상이 남았다. Admission이 area 확장을 거절할 때 fallback은 이미 source에서 학습한 old model이며, correction을 전부 없앤 frozen baseline이 아니다. 따라서 area admission과 source correction의 OOD 위험 통제는 다른 문제다.

No-order의 gray-box 이득과 strong-order의 손해를 함께 보면, 모델을 복잡하게 만드는 것보다 실제 구분해야 하는 메커니즘과 관측 예산에 맞는 표현을 고르는 것이 중요하다. 이번 run은 그 선택 알고리즘이 완성됐음을 보여주지는 않는다.

## 물리 제약과 보호 계약

모든 generated test trajectory는 원래 safe control generator와 [0.80,0.98] 효율 범위에서 [1,9] kWh 안에 있다. Gray-box와 frozen baseline은 평가한 모든 test 조건에서 운영 범위·capacity·increment envelope 위반이 0이었다. 다른 raw correction은 clipping하지 않고 다음 최대 위반율을 그대로 보고한다.

{table(viol)}

최대 anchor 변화는 {summary['original_anchor_max_change_kwh']:.12g} kWh였다. 원래 0.8 kW anchor의 baseline endpoint 9.464 kWh와 36개 prefix 중 운영 상한 위반 2개는 보존했다. Anchor equality를 물리 안전성으로 바꾸어 설명하지 않는다. Gray-box의 효율 제약도 임의 입력이나 실제 시스템 전체의 인증이 아니라 명시된 가정과 생성기 아래의 성질이다.

## 구현·감사 결과

- 실행 전 고정 source 4개와 protocol hash가 일치했다.
- 신규 불변식 테스트 9개를 통과했다.
- 독립 audit에서 648개 비기준 method decision의 비용을 확인했다.
- Observation cost ledger 62,208행에서 method당 총 pair 수, rollout 2배, ID 중복 부재를 검증했다.
- Admission ID와 fitting ID가 분리돼 있다.
- Deployment test bank는 해당 seed의 모든 fit과 admission 결정 후 생성했다.
- 720개 unique model decision을 4개 cell에서 평가한 2,880행이다.
- Source/hash verification과 비교군을 유지했고 main 결과를 보고 변경한 parameter는 없다.

## 연구 기여와 아직 남은 문제

Signed area, experimental design, null-space 보존, calibration 검정 자체는 선행 아이디어다.[1][2][3] 2025 CMAME는 discrepancy와 sequential BED를 다루고, 2026 JCP AD-EKI는 저차원 물리 파라미터와 고차원 discrepancy 추론·설계를 분리한다.[4][5] 이번 구현의 더 좁은 기여 후보는 보호 계약과 총 관측 비용 아래에서 diagnostic evidence와 independent predictive admission을 결합하는 규칙이다. 현재 성능 우위는 입증되지 않았다.

다음 단계는 이번 test에 맞춰 문턱을 낮추는 일이 아니라, 새로운 개발 자료에서 admission loss의 분산과 소요 관측 비용을 먼저 설계하는 것이다. 고정 1/3 배분을 순차 allocation과 비교하고, area 채택이 불필요한 경우 남은 예산을 일반 fitting으로 돌리는 정책을 독립적으로 검증할 수 있다. Adaptive reuse를 도입하면 stopping과 selection에 맞는 새로운 검증이 필요하다.

Anchor confidence를 도입하는 별도 연구에서는 측정 anchor와 변경 불가능한 계약 anchor를 구분해야 한다. 이번 구현은 기존 hard anchor를 완화하지 않았다. Target label을 사용하는 gate 또는 refit도 이번 source-only 결과와 구분해 총비용을 맞춘 별도 실험으로 다뤄야 한다.

## 원안과 실제 판정

| 실행 전 가설 | 실제 판정 |
|---|---|
| 진단 후 최소 확장이 같은 예산에서 우세할 수 있다 | 진단은 강한 효과를 검출했지만 admission 0회로, 전량 fitting보다 불리했다 |
| Area의 표현 확장과 새 coefficient shrinkage를 분리할 수 있다 | Penalty 변환 동등성은 검증했다. 이번 penalty 4의 성능 효과는 미미했다 |
| 작은 물리 모델이 복잡한 correction의 강한 대조군이 된다 | No-order에서 명확히 유리, weak는 비슷, strong은 불리했다 |
| Source admission이 shift에서 보정 위험도 줄일 수 있다 | Area 채택을 막는 것만으로 기존 source correction의 OOD 실패를 해결하지 못했다 |
| 물리 경로 안전성과 보호 anchor equality를 분리할 수 있다 | Gray-box envelope와 test control 조건은 검증했고, 원래 anchor 예외는 유지했다 |

## 주요 근거

1. Yu, Bi, Tresp. Active Learning via Transductive Experimental Design, ICML 2006. [저자 원문](https://jinbo-bi.uconn.edu/wp-content/uploads/sites/2638/2018/12/experimentdesign_icml.pdf).
2. Chevyrev, Kormilitzin. A Primer on the Signature Method in Machine Learning. [원문](https://arxiv.org/abs/1603.03788).
3. Ibraheem et al. Early prediction of Lithium-ion cell degradation trajectories using signatures of voltage curves up to 4-minute sub-sampling rates, Applied Energy 2023. [논문](https://doi.org/10.1016/j.apenergy.2023.121974).
4. Yang, Chen, Wu. Active Learning of Model Discrepancy with Bayesian Experimental Design, CMAME 2025. [원문](https://arxiv.org/abs/2502.05372).
5. Yang, Dong, Wu. Bayesian Experimental Design for Model Discrepancy Calibration: An Auto-Differentiable Ensemble Kalman Inversion Approach, JCP 545, 2026, 114469. [원문](https://arxiv.org/abs/2504.20319).
6. Angelopoulos et al. Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control. [원문](https://arxiv.org/abs/2110.01052). 이번 t heuristic이 해당 논문의 정리를 만족한다고 주장하지 않는다.
'''
    assert '—' not in text and '**' not in text
    (HERE/'METHODS_RESULTS.md').write_text(text)
    return {'report_bytes':len(text.encode()),'per_seed_rows':len(frame),'admission_count':int(admission.accepted.sum()),
            'graybox_no_order_matched_improvement_pct':gray_gain}


if __name__=='__main__':print(json.dumps(build(),ensure_ascii=False,indent=2))
