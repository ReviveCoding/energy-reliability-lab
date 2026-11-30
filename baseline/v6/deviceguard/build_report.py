"""Deterministic descriptive tables from locked final CSVs; no model fitting."""
from pathlib import Path
import json
import pandas as pd

HERE=Path(__file__).resolve().parent


def read(name):return pd.read_csv(HERE/'results'/name,keep_default_na=False,na_values=['','nan'])


def table(frame):
    cols=list(frame.columns);out=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
    for row in frame.itertuples(index=False,name=None):
        vals=[]
        for v in row:
            if isinstance(v,float):vals.append('NA' if pd.isna(v) else f'{v:.6f}')
            else:vals.append(str(v))
        out.append('| '+' | '.join(vals)+' |')
    return '\n'.join(out)


def main():
    df=read('per_seed.csv');pairs=read('paired.csv');oracle=read('oracle_per_seed.csv');op=read('oracle_paired.csv')
    costs=read('cost_ledger.csv');audits=read('audits.csv')
    family=pairs[pairs.holm_family_member];significant=family[family.holm_p<=.05]
    rep=json.loads((HERE/'REPRODUCTION.json').read_text());lock=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())
    parts=[r'''# DeviceGuard v6 방법과 초기 실험 결과

작성일: 2026-11-24. 모든 데이터는 합성이다. v1–v5를 보존하고 새 8개 seed로 수행했다. 원시 CSV, 실행·의존 파일 해시, debug 및 별도 프로세스 재현이 함께 제공된다. 본문 수치는 results의 CSV에서 계산했다. `null`은 실제 실험 조건 이름이며 결측값이 아니다.

## 1. 주결론

작은 target sentinel을 실제로 구현했지만, 관측비와 target label 비용을 포함한 공통 총예산에서는 기존 sensitivity 정책을 대체할 근거를 얻지 못했다. 유용한 target 정보를 수집하는 것과 그 수집비를 회수하는 것은 별개의 문제였다. Matched AR1·seasonal에서는 더 단순한 sensitivity가 대부분 더 좋았고, 이미 가격 때문에 구매를 중단하는 regime-shift 조건에서는 sentinel 비용만 추가되었다.

Sentinel 이후 새 채널 변화가 발생하면 target LCB도 no-query보다 나빠졌다. Pointwise t lower bound는 같은 모집단의 표본 불확실성에 관한 휴리스틱이며 이후 분포 변화의 보장이 아니라는 한계가 실제 결과에 드러났다.

2×2 oracle은 기존 predictor와 실제 업데이트를 고정한 채 ranking 정보만 교체했다. Post-sentinel shift의 시간 반응 이질성에서 참 response·참 channel ranking을 함께 주어도 개선은 약 0.010%에 그쳤다. 별도 true-centered-innovation 진단에서는 약 11.525% 줄었다. 이 조건에서는 순위 점수의 정밀화보다 잘못된 관측 업데이트가 더 큰 병목이라는 근거다. 이 진단을 전역 최적 정책이나 성능 상한으로 부르지 않는다.

## 2. 유지한 기반과 실제 구현한 변경

Public preprocessing, household 단위 clipping, 공개 고정 정규화 분모, 기존 full-DP predictor, 관측 deadline, counterfactual state, fitted predictor의 정확한 weather derivative를 유지했다. Private alpha 선택은 이번 sensing 실험에 연결하지 않았다.

| 항목 | v6의 실제 구현 | 해석 범위 |
| --- | --- | --- |
| Oracle 2×2 | fitted/true response coefficient × fitted/true channel로 ranking proxy 교체 | 같은 predictor·baseline·fitted observation update·query bank·강제 비용 유지 |
| Signed oracle | true conditional innovation과 실제 signed loss-value 식 | 조건부 원인 진단, 배포 정책이나 전역 최적해 아님 |
| Randomized sentinel | 16/64 target 가구의 source×state×calendar 구간별 무작위 1개 case | 미래 test와 독립인 pilot을 먼저 완료 |
| Source sentinel 대조 | 같은 무작위 표본 수와 12개 그룹, public-source 가구 | Source/target 위치와 label 비용의 차이를 드러냄 |
| Target utility | 가구 단위 그룹 평균 및 pointwise t 하한 | 동시·유한표본·shift 무해성 보장 없음 |
| 예산 | 같은 deployment cap과 같은 총비용 cap을 각각 평가 | 후자는 sentinel query 및 label 비용부터 차감 |
| 귀무/실패 대조 | target weather-null, sentinel 이후 channel shift | 미래 변화를 미리 아는 condition label을 learner에 주지 않음 |

최종 seed는 10103, 10159, 10211, 10267, 10321, 10373, 10433, 10489이고 debug는 9910103이다. Main predictor는 시나리오·response·seed마다 같은 384 training households로 한 번 적합하여 모든 관측 정책이 공유한다. 예측기 학습에는 age 1/2/3, sentinel 및 test에는 age 6/9/12를 사용한다. Test는 128가구이며, 3개 counterfactual state ×128가구 ×4 windows ×24 cases로 36,864개의 의사결정 case가 있다.

| 시나리오 | Public source | Private fit | Target sentinel | Heldout test |
| --- | --- | --- | --- | --- |
| ar1 | AR1 | AR1 | AR1 | AR1 |
| seasonal | Seasonal | Seasonal | Seasonal | Seasonal |
| regime_shift | AR1 | AR2 | AR2 | AR2 |
| post_sentinel_shift | AR1 | AR1 | AR1 | AR2 |

Homogeneous, heterogeneous, null을 각각 평가했다. Heterogeneous는 모든 가구에 동일한 0.65 × sin(calendar) × weather 항을 넣은 시간 반응 이질성이다. 가구별 weather 계수를 새로 추출하지 않았다. Null은 private fit·target sentinel·test의 weather response를 정확히 0으로 만든 조건이고 public source는 기존 양의 response를 유지한다. 따라서 null은 source와 target의 response 차이를 포함하며, 결과 자체가 상수이거나 무잡음인 조건이 아니다.

## 3. Oracle 진단의 정확한 의미

실제 예측기의 weather 미분을 s, 참 표준화 response coefficient를 β, posterior variance reduction을 Δv라 하자. 네 ranking arm은 s² 또는 β²에 fitted 또는 true Δv를 곱한다. 이 네 arm 모두 같은 fitted predictor와 fitted update를 적용하고 정확히 같은 관측 비용을 쓴다. True β²를 넣는 것이 misspecified s의 실제 이득이라는 뜻은 아니다.

구매 전 예측 f와 구매 후 변화량 δ에 대해 다음 식은 pointwise로 정확하다.

\[
(Y-f)^2-(Y-f-\delta)^2=2(Y-f)\delta-\delta^2.
\]

관측 채널이 참이고, 새 관측의 conditional zero-mean innovation을 사용하며, true response가 선형 β이면 같은 predictor에 대한 기대 이득은 다음과 같다.

\[
G=(2s\beta-s^2)\Delta v.
\]

별도 `oracle_signed_true_innovation`은 이 식을 ranking 값으로 쓰고 실제로 true conditional innovation을 fitted baseline에 더한다. s가 β와 다르면 β²Δv와 다르다. 이 arm은 음의 값이면 구매하지 않으므로 다른 네 forced ranking arm과 지출액이 달라질 수 있다. 참 process와 β를 알고 있으며 배포 가능한 정책이 아니다. Baseline을 참 conditional mean으로 교체하지도 않으므로 모든 가능한 정책의 성능 상한도 아니다.

다음은 budget/case=.5에서 후보−fitted/fitted ranking의 paired MSE 차이다. CI는 기술적 비보정 95%이고 아래 oracle 비교는 Holm 주검정군에 포함하지 않는다.
''']
    take=op[(op.budget_per_case==.5)&op.contrast.isin([
      'rank_true_response_true_channel_minus_rank_fitted_response_fitted_channel',
      'oracle_signed_true_innovation_minus_rank_fitted_response_fitted_channel'])]
    parts.append(table(take[['condition','response_type','contrast','difference','ci95_low','ci95_high','percent_change','wins']]))
    parts.append(r'''

Matched seasonal·시간 이질성에서는 signed true-innovation arm이 오히려 약 0.135% 악화했고 비보정 CI도 0보다 컸다. 따라서 oracle이라는 이름 자체를 우위의 근거로 삼지 않는다. Post-sentinel-shift 시간 이질성의 큰 차이는 해당 조건의 업데이트 오류를 지목하는 진단이다. 다른 조건으로 자동 일반화하지 않는다.

## 4. Randomized target sentinel

Sentinel에서는 source 2개 ×state 3개 ×calendar quadrant 4개인 24개 층을 둔다. 각 가구·층에서 deadline을 만족하는 case를 값과 라벨을 보기 전에 균등하게 1개 뽑는다. 선택확률을 원장에 남긴다. Fast와 slow source의 관측 비용은 각각 1, 3이다. 한 outcome이 여러 source/state에서 재사용되면 target label 비용을 가구·window·case 단위로 한 번만 지불한다. 신규 target label은 사전 고정한 2 cost units이며 public-source labels는 주어진 자료로 보고 추가 비용 0이다. 이 단위는 실제 통화가 아니다.

각 source×state×calendar 층에서 가구별 구매 전후 제곱손실 차이를 평균한다. Mean 정책은 이 signed mean, LCB 정책은 가구 표준오차를 사용한 one-sided Student-t 95% 하한으로 ranking한다. 한 case에서 구매는 최대 한 source이고 net value가 양수일 때만 고른다. Benefit/cost ratio의 greedy이며 exact knapsack 최적해를 주장하지 않는다.

Uniform eligible case의 가구 평균을 사용하므로 관측된 유리한 label만 골라 학습하지 않는다. 그러나 이 12개 그룹 score가 최종 greedy 정책의 정확한 off-policy value라는 뜻은 아니다. 그룹 안의 age·calendar·eligibility 차이와 threshold selection을 모두 모델링하지 않는다. Doubly robust estimator나 importance-weighted policy-value certificate는 구현하지 않았다. Sentinel plan의 확률 원장은 후속 평가에 쓸 수 있는 기록이다.

순서상 public/target sentinel의 표본과 추정치를 먼저 고정하고 그 뒤 독립 heldout test를 생성한다. 실제 test outcome과 구매하지 않은 test reading은 score와 action 선택에 사용하지 않는다. 상대 시각 index가 cohort마다 다시 시작되므로 이것을 실제 연속 달력 위의 온라인 라벨 도착·sentinel scheduling 실험으로 해석하지 않는다. Pilot의 라벨이 모두 준비된 후 새 batch에 적용하는 실험이다.

## 5. 비용 회계

두 패널을 따로 둔다.

1. `deployment_cap`: 기존 비교와 같은 관측 cap을 쓰되 전체 목적에는 정책에 필요한 pilot 비용까지 더한다.
2. `total_cap`: 동일 cap에서 pilot 관측비와 label 비용부터 뺀다. 기본 sensitivity는 pilot이 필요 없으므로 cap 전체를 deployment에 쓸 수 있다.

전체 목적은 raw standardized MSE + price ×전체 실제 비용/36,864이다. Price는 0, .02, .1이고 cap/case는 .2, .5이다. 공통 predictor 학습·공개 historical channel 자료는 모든 arm에 주어지며 이 차등 회계에 추가 과금하지 않았다. 가구 모집비·인프라비 등 현실의 전체 사업비를 측정한 값은 아니다.

전체 public calibration을 사용하는 기존 signed/LCB는 약 92,000 units의 upfront가 필요하다. 총cap의 최대치 18,432를 초과하므로 total-cap 정책 목록에 포함하지 않았다. Deployment-cap 패널에는 유지하고 전체 비용을 명시한다. 이 비교군의 비용을 0으로 두거나 infeasible 실행을 no-query 성능으로 대신하지 않았다.

실제 pilot 비용의 조건·seed 평균과 범위는 다음과 같다.
''')
    ctable=costs.groupby(['sentinel_domain','sentinel_households'])[['query_cost','label_cost','unique_labels','total_upfront_cost','queries']].mean().reset_index()
    parts.append(table(ctable))
    parts.append(f"\n\nTarget 16가구의 총 pilot 비용 범위는 {costs[(costs.sentinel_domain=='target')&(costs.sentinel_households==16)].total_upfront_cost.min():.0f}–{costs[(costs.sentinel_domain=='target')&(costs.sentinel_households==16)].total_upfront_cost.max():.0f}, 64가구는 {costs[(costs.sentinel_domain=='target')&(costs.sentinel_households==64)].total_upfront_cost.min():.0f}–{costs[(costs.sentinel_domain=='target')&(costs.sentinel_households==64)].total_upfront_cost.max():.0f} units였다. 64가구 pilot은 .2 cap의 약 79%를 먼저 소비한다. 비용 상환을 위한 임의의 반복배치 수는 가정하지 않았다.\n")
    parts.append(r'''

## 6. 사전 정의한 주검정군

64 sentinel households, total-cap .5, price .02에서 12개 scenario×response 셀과 4개 대조, raw MSE와 전체 가격 목적 2개를 교차한 96개 test를 final seed 이전에 고정했다. 네 대조는 target mean−sensitivity, target LCB−sensitivity, target mean−source mean, target LCB−no-query이다.

각 차이에 paired 8-seed Student-t 95% CI를 구하고, 두 방향 p값 96개에 Holm familywise .05 보정을 적용했다. CI 자체는 동시 보정 구간이 아니다. Holm은 이 family 안의 다중 비교를 다룰 뿐 paired t 모형의 근사, 합성 DGP의 외적 타당성, 데이터 생성 가정까지 보장하지 않는다. 96개는 96개의 독립 실험이 아니며 정책·loss·조건이 공유하는 자료가 있다.
''')
    parts.append(f"\nHolm p≤.05는 96개 중 {len(significant)}개이고, candidate 차이가 음수인 이득 {sum(significant.difference<0)}개, 양수인 손해 {sum(significant.difference>0)}개였다. 특히 null에서의 손해 다수는 pilot 비용이라는 기계적 차이를 매우 정밀하게 검출한 것이므로 이를 별개의 새로운 발견 수로 세지 않는다.\n")
    parts.append('\n### 6.1 주검정군의 전체 목적\n\n')
    parts.append(table(family[family.metric=='total_objective_mse_plus_price'][['condition','response_type','contrast','candidate_mean','control_mean','difference','ci95_low','ci95_high','percent_change','wins','holm_p']]))
    parts.append(r'''

Matched AR1·seasonal에서는 target mean과 target LCB가 sensitivity보다 전체 목적에서 모두 나빴다. Target sentinel이 no-query보다는 유용한 조건도 있었지만 강한 기본 정책을 넘었다는 결론은 아니다. Regime shift에서는 .02의 가격에서 sensitivity가 이미 구매를 멈추고 no-query와 같아졌다. Target LCB도 구매하지 않았으나 pilot 비용은 회수되지 않았다.

Post-sentinel shift의 homogeneous에서는 target 정책이 잘못된 sensitivity보다 손해를 줄였지만 여전히 no-query보다 나빴다. Heterogeneous의 LCB 역시 no-query 대비 전체 목적이 7.052% 악화했다. 따라서 덜 나쁜 정책을 안전한 정책으로 해석하지 않는다.

### 6.2 시간 반응 이질성의 실제 비용·MSE

주검정군의 전체 비용을 분해한 값이다. 비용과 손실의 단위가 다르므로 숫자 자체를 직접 비교하지 않고 사전 price로 결합한다.
''')
    sub=df[(df.sentinel_households==64)&(df.budget_basis=='total_cap')&(df.budget_per_case==.5)&(df.price==.02)&(df.response_type=='heterogeneous')]
    parts.append(table(sub.groupby(['condition','policy'])[['mse_mean','actual_deployment_cost','upfront_total_cost','total_actual_cost','total_objective_mse_plus_price']].mean().reset_index()))
    parts.append(r'''

## 7. Null, 값싼 관측 및 작은 pilot의 탐색 결과

Price=.02의 null에서는 기본 sensitivity와 target sentinel 모두 deployment 구매를 하지 않아 raw MSE가 같았다. Target sentinel은 64가구의 pilot 비용 때문에 전체 목적이 약 .00317 높아졌다. 이는 모형이 관측하지 않아야 할 상황을 이미 구분한다면 추가 검증 비용이 정당화되지 않을 수 있음을 보여준다.

Price=0에서는 관측 비용이 목적에서 사라지지만 예산 cap은 남는다. Noise 때문에 일부 null sentinel 그룹이 양수로 추정되어 구매할 수 있었다. 아래는 4개 채널 시나리오를 합친 기술적 평균이며 독립 연구를 추가한 결과가 아니다.
''')
    null=df[(df.response_type=='null')&(df.price==0)&(df.budget_basis=='total_cap')&(df.budget_per_case==.5)]
    parts.append(table(null.groupby(['sentinel_households','policy'])[['purchases','mse_mean','total_actual_cost']].mean().reset_index()))
    parts.append(r'''

Regime shift, 64가구, price=0, total-cap .5에서는 target LCB가 sensitivity 대비 시간 이질성 MSE를 .001264 낮췄다. CI는 [−.002520, −.000007]이며 7/8 개선이었다. No-query 대비도 .000369 낮아 CI [−.000575, −.000162], 8/8 개선이었다. 이는 목표 분포의 작은 효용 정보가 도움을 줄 수 있는 탐색 증거이다. 주검정 가격 .02에서 비용까지 이겼다는 뜻이 아니고 이 가격별 결과는 별도 Holm 주검정에 포함하지 않았다.

16가구 pilot은 비용을 약 4분의 1로 낮췄지만 matched 조건에서 sensitivity를 이기지는 못했다. 아래는 같은 .5 total-cap 및 price .02의 계획된 탐색 비교이며 사후에 16가구를 새 기본값으로 선택하지 않았다.
''')
    small=pairs[(pairs.sentinel_households==16)&(pairs.budget_basis=='total_cap')&(pairs.budget_per_case==.5)&(pairs.price==.02)&(pairs.metric=='total_objective_mse_plus_price')&(pairs.contrast=='target_sentinel_signed_minus_sensitivity_optional')]
    parts.append(table(small[['condition','response_type','difference','ci95_low','ci95_high','percent_change','wins']]))
    parts.append(r'''

## 8. 통계·논리·privacy 범위

독립 통계 반복은 seed 8개이다. 동일 seed의 가격, budget, pilot 크기, 원장 query와 정책 행을 독립 표본 수로 세지 않는다. 16가구 pilot은 같은 64가구 cohort의 prefix를 사용하여 pilot-size 차이를 더 직접적으로 비교한다. 이는 두 크기의 결과가 독립이라는 뜻이 아니다.

가구 단위 utility t 하한은 각 그룹의 pointwise heuristic이고 Gaussian utility나 유한표본 정규성을 증명하지 않았다. 24개 그룹 전체, 적응적으로 선택된 query, 이후 shift에 대한 certificate로 확장하지 않는다. Cohort가 맞더라도 coarse metadata group 안에서 최종 선택 case의 구성이 달라지는 문제가 남는다.

Training mechanism의 명목 epsilon은 5.2247819588, delta 1e−6이다. 공개 fixed normalizer는 384×.125=48, clipping C=1, 160 steps, noise multiplier=2이다. 이는 학습 가구에 대한 하나의 randomized recipe 회계이다. Target sentinel의 라벨·추정치는 privacy noise 없이 사용한다. 따라서 sentinel 참여자를 포함하는 전체 pipeline을 household-DP라고 주장하지 않는다. 공개 seed와 raw synthetic diagnostics도 실제 protected release가 아니다.

관측 deadline은 모든 선택에서 지켰고, 총비용 cap은 실제 pilot 관측비·label 비용을 포함하여 검사했다. 다만 batch metadata와 public historical channel 자료가 주어진다는 합성 계약이다. 실제 weather sensor의 지연, sensor 재사용, 센서 가격, 다중 건물 외부 검증은 수행하지 않았다.

## 9. 선행연구와 기여 범위

| 1차 문헌 | 이미 알려진 내용 | v6와의 관계 |
| --- | --- | --- |
| [Valancius 외, ICML 2024](https://proceedings.mlr.press/v235/valancius24a.html) | 예측 효용과 비용을 함께 다루는 active feature acquisition 및 nongreedy oracle 방법 | 여기서는 제한된 두 source의 greedy와 paid pilot을 사용한다. ACO 구현·우위·최초 AFA 주장은 없다. |
| [Dudík 외, ICML 2011](https://arxiv.org/abs/1103.4601) | 부분 관측 정책 평가의 선택 편향과 doubly robust 접근 | 무작위 층내 sampling을 기록하지만 DR estimator를 구현하지 않았다. 최종 greedy 정책의 정확한 off-policy 평가라는 주장을 하지 않는다. |
| [Mironov·Talwar·Zhang, 2019](https://arxiv.org/abs/1908.10530) | Sampled Gaussian mechanism의 RDP 회계 | 기존 training mechanism 회계를 유지한다. 새로운 privacy 정리가 아니다. |
| [Koskela 외, ICML 2024](https://proceedings.mlr.press/v235/koskela24a.html) | Private selection의 privacy profile 개선 | 해당 method나 v5 alpha selector를 이번 acquisition pipeline에 연결하지 않았다. |

구현상 기여는 순위 점수의 정보와 실제 업데이트 오류를 분리한 oracle 진단, 작은 무작위 target pilot, source sentinel 대조, label 비용·공통 총예산·미래 shift 실패 대조를 하나의 재현 가능한 실험으로 구성한 것이다. 새로운 selection primitive나 무해성 정리, 외부 SOTA 우위는 입증하지 않았다.

## 10. 다음 단계의 우선순위

1. Post-sentinel shift의 큰 오류를 줄이려면 ranking만 바꾸기보다 관측 innovation의 conditional mean·gain·sign을 target에서 갱신하는 후보를 연구해야 한다. 이번 signed oracle은 그 가능성을 진단했지만 deployable updater를 구현하지는 않았다.
2. Sentinel은 무조건 실행하기보다 기대 정보가치가 비용을 넘는지 판단하는 상위 선택이 필요하다. 이를 test 결과로 사후 선택하지 말고 독립 pilot 예산 또는 별도 source validation으로 사전 고정해야 한다.
3. 값이 거의 없는 채널의 24개 층을 모두 수집하는 설계를 줄이거나, 특정 baseline policy의 실제 선택 영역을 대상으로 propensity를 관리하는 평가를 검토할 수 있다. 비용 절감과 선택 편향을 동시에 평가해야 한다.
4. Target LCB를 shift-safe certificate로 부르지 않는다. 온라인 target sensing·label delay·change detection을 추가한다면 검정력과 추가 query/label 비용을 다시 포함해야 한다.
5. Private alpha 통합은 이번 결과에서 바로 정당화되지 않는다. Capped risk의 두 모멘트 certificate 역시 capped loss가 이차식이 아니라는 문제와 새로운 sensitivity·confidence 증명부터 해결해야 한다.

## 11. 실행·재현 및 데이터 해석
''')
    parts.append(f"\n20개 invariant 검사를 통과했다. 최종 실행은 {rep['original_seconds']:.2f}초, 별도 프로세스 재현은 {rep['reproduction_seconds']:.2f}초였고 CSV {rep['csv_count']}개가 byte-identical이다. 실험·의존 소스 {len(lock['source_sha256'])}개와 protocol hash도 일치한다. Main {len(df):,}행, oracle {len(oracle):,}행이고 literal null main행은 {(df.response_type=='null').sum():,}개다. Same-seed 재현은 새로운 통계 표본이 아니다.\n")
    parts.append(r'''

검사에는 누설 차단, 무작위 plan의 outcome/readout 비의존성, 미구매 sentinel 값·미선택 라벨을 바꿔도 통계가 변하지 않는지, household label 중복 과금 방지, 총cap 차감, deadline, fitted derivative의 finite difference, full feature 재계산과 빠른 선형식의 일치, 정확한 signed-loss identity 및 conditional Gaussian Monte Carlo 검사가 포함된다.

첫 debug는 155.74초였고 optional greedy에서 확실히 탈락할 항목을 먼저 제외하는 exact 연산 최적화 후 23.84초였다. 두 debug의 CSV 11개가 전부 동일했다. 초기 코드·첫 debug·동등성 기록은 audit_archive에 보존했다. 이 변경은 final freeze 이전이며 final 결과에 따른 score·threshold·budget 조정이 아니다.

`sentinel_queries.csv`는 선택된 pilot case 원장이며 독립 실험행으로 합산하지 않는다. `aggregate.csv`, `paired.csv`와 oracle의 대응 파일은 원시 per-seed의 요약이라 원시 표본 수에 더하지 않는다. `null`을 pandas 기본 NA로 읽으면 실제 조건이 사라지므로 `keep_default_na=False, na_values=['','nan']` 또는 표준 csv reader로 읽는다. Undefined Holm p는 0으로 채우지 않는다.
''')
    (HERE/'METHODS_RESULTS.md').write_text('\n'.join(parts)+'\n')
    review=f'''# DeviceGuard v6 검토 기록

## 개발과 freeze

v1–v5는 읽기 전용 의존 파일로 사용했다. 새 protocol, source, tests와 결과는 v6/deviceguard 안에 있다. 8개 final seed를 보기 전에 4개 시나리오, 3개 response, 16/64 pilot, 비용·가격·budget·96개 Holm family를 정했다.

초기 19개 invariant 및 debug가 통과했다. Debug runtime의 낭비를 줄이려고 optional greedy의 비양수 net-value 항목만 미리 제외했다. Price·동률·잔여예산까지 v5 action과 같다는 회귀 검사를 추가하여 20개가 통과했다. 최적화 전후 CSV 11개는 모두 byte-identical이며 audit_archive/optional_filter_equivalence.json에 해시가 있다. 초기 source와 debug도 보존했다. 실패한 final 결과를 제거하거나 hyperparameter를 고친 작업은 없다.

Freeze UTC: {lock['locked_utc']}
Protocol SHA256: {lock['protocol_sha256']}
실험·의존 소스 수: {len(lock['source_sha256'])}

## 확인한 구현 경계

- Oracle 2×2는 fitted predictor와 실제 업데이트를 유지하고 score만 바꾼다.
- 별도 signed true-innovation oracle은 optional이며 전역 최적값이나 성능 상한이 아니다.
- Sentinel은 case values와 labels를 보기 전에 uniform eligible plan을 고정한다.
- Household×window×case로 label을 중복 제거한다. Public-source label 0, target label 2 units는 사전 정의된 비교 계약이다.
- Total-cap은 pilot query와 label 비용을 먼저 뺀다. 기본 sensitivity에는 그 overhead가 없다.
- Public full calibration 비용은 total-cap을 초과해 이 패널의 정책으로 실행하지 않는다. Deployment-cap에서는 비용을 포함하여 유지한다.
- Test는 pilot 통계 freeze 후 생성한다. Cohort 내부 시각은 상대 index이고 실제 streaming delay scheduling은 주장하지 않는다.
- Target sentinel privacy를 구현하지 않았다. Nominal DP는 고정된 training-household recipe만 해당한다.
- Literal null을 보존한다. Root 통합에도 이 조건을 결측값으로 바꾸지 않도록 알렸다.

## 검사 및 재현

python -m unittest -v test_methods: 20개 통과.
python run.py --output results: main {len(df):,}, oracle {len(oracle):,}, {rep['original_seconds']:.2f}초.
python run.py --output reproduction: {rep['reproduction_seconds']:.2f}초.
CSV {rep['csv_count']}개 byte-identical, protocol/source lock 일치.
Deadline 위반 0, 실제 총cap 위반 0, pilot infeasible 행 0.

정확한 실행 명령과 absolute output은 README 및 RUN_START.json, 본실험/재현 로그에 있다. 이 재현은 독립 새 표본이 아니다.

## 결과 해석 검토

주검정군 96개 중 Holm p≤.05는 {len(significant)}개, 이득 {sum(significant.difference<0)}개, 손해 {sum(significant.difference>0)}개였다. 중복되는 loss·정책 비교를 독립 발견으로 세지 않는다. Main conclusion은 paid target sentinel이 강한 sensitivity 기본정책을 일반적으로 이기지 못했다는 것이다.

Post-sentinel shift에서 LCB가 sensitivity보다 덜 나쁘더라도 no-query보다 나쁘면 안전한 정책으로 설명하지 않는다. True-innovation oracle은 matched seasonal에서 악화하기도 하므로 oracle 우위를 일반화하지 않는다.

원시 CSV의 조건과 값은 보고서 생성 후에도 바꾸지 않았다. 방법·결과·cost scope·privacy scope·primary sources는 METHODS_RESULTS.md와 references.json에 있다.
'''
    (HERE/'REVIEW_LOG.md').write_text(review)


if __name__=='__main__':main()
