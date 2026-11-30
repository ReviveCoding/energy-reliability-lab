"""Rebuild the v5 narrative and derived cost table without modifying experiments."""
from pathlib import Path
import json
import pandas as pd

HERE=Path(__file__).resolve().parents[1]
R=HERE/'results'


def md(df):
    cols=list(df.columns)
    out=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
    for row in df.itertuples(index=False,name=None):
        vals=[]
        for v in row:
            if isinstance(v,float):vals.append('NA' if pd.isna(v) else f'{v:.6f}')
            else:vals.append(str(v))
        out.append('| '+' | '.join(vals)+' |')
    return '\n'.join(out)


def main():
    df=pd.read_csv(R/'selection_per_seed.csv');ac=pd.read_csv(R/'acquisition_per_seed.csv')
    sp=pd.read_csv(R/'selection_paired.csv');ap=pd.read_csv(R/'acquisition_paired.csv')
    summary=json.loads((R/'summary.json').read_text());rep=json.loads((HERE/'REPRODUCTION.json').read_text())
    parts=[r'''# DeviceGuard v5 방법과 결과

작성 기준일: 2026-11-24. 데이터는 모두 합성이다. 결과는 사전 고정한 8개 seed의 초기 실험이며 실제 가구에서 측정한 성능이 아니다. 이 보고서의 수치는 results의 원시 CSV에서 계산했다.

## 1. 판단

관측 민감도를 실제 fitted predictor로 바꾼 개선은 이질적인 반응계수와 올바른 관측 채널이 함께 있는 조건에서 확인됐다. 같은 관측 비용에서 covariance variance-reduction 순위보다 오차를 줄였고, 동질적 반응계수에서는 확실한 이득이 없었다. 학습된 작은 민감도 차이를 무조건 유용한 정보로 취급하면 안 된다는 대조 결과도 확보했다.

독립 target 가구를 이용한 private exponential 선택은 response shift에서 공개 선택의 큰 실패를 줄였다. 그러나 같은 총 384가구를 모두 학습한 full 대조군보다 좋지는 않았다. 검증에 가구를 배정하는 기회비용과 선택 잡음이 남았다.

형식적으로 더 보수적인 Gaussian certificate는 64개 조건·가중치·seed 조합에서 한 번도 shrink를 승인하지 않았다. 표본 오차와 DP 잡음을 모두 포함했을 때 현재 128가구 검증 예산의 검정력이 부족하다는 결과다. 이를 성공적인 적응이나 실증적인 무해성 검증으로 포장하지 않는다.

관측하지 않는 선택을 실제 정책으로 넣어 가격이 높은 경우 지출을 멈출 수 있게 했다. 다만 source calibration으로 계산한 signed utility나 pointwise t 하한은 channel regime shift에서 구매를 잘못 승인했다. 옵션을 넣는 것만으로 분포 변화에 대한 안전성이 생기지는 않았다.

## 2. 무엇을 유지하고 무엇을 바꿨는가

기존 전체 가구 gradient clipping, public standardization, 동일 full-DP 출력의 shrink 경로, 공개 관측 공분산, 발행 시점과 관측 deadline을 유지했다. v1–v4 파일은 수정하지 않았다.

| 항목 | v5에서 실행한 변경 | 비교 또는 한계 |
| --- | --- | --- |
| shrink 선택 | 공개 선택, private exponential, Gaussian argmin, Gaussian certificate | 모두 같은 full_split 출력의 다섯 alpha 후보 |
| 총 가구 예산 | train 256 + validation 128 | full_total_384와 residual_total_384가 같은 384가구를 모두 학습 |
| 학습 state 가중치 | 기존 0.6/0.2/0.2와 1/3씩을 별도 비교 | 공개 시작 모델은 기존 가중치로 고정, primary test는 equal mean |
| 관측 점수 | 상수 beta 대신 fitted predictor의 정확한 미분 | homogeneous·heterogeneous DGP 모두 평가 |
| 관측량 | 지출 상한, 관측하지 않기, 가격 0/0.02/0.1/0.2 | 한 case에 한 source, ratio-greedy라 global optimum 보장 없음 |
| signed utility | 독립 public 가구의 실제 제곱오차 개선을 학습 | source에서 target으로의 transport 보장 없음 |

Seed는 6101, 6151, 6203, 6257, 6311, 6367, 6421, 6473이며 개발 seed 96101을 분리했다. 두 연구 모두 원자료·분할은 방법 간 공유하고, 별도 DP 학습은 독립 noise를 사용한다. 같은 seed의 price·state·method 행을 독립 반복으로 세지 않는다.

총 라벨 가구 수와 epsilon을 맞춘 비교가 곧 동일 계산량 비교는 아니다. 각 DP 학습은 q=0.125, 160 steps, sigma=2, C=1, learning rate=0.08이다. 기대 household-gradient 계산 수는 256가구 학습에서 5,120, 384가구 학습에서 7,680이다. selector에는 추가 validation 예측·위험 계산이 든다. full_split은 선택 자체의 효과, full_total은 검증 가구 보류의 기회비용을 확인한다.

학습 가구의 관측 age는 1/2/3, 검증과 test 가구의 age는 6/9/12이다. 따라서 full_total은 256개의 학습-age 가구와 128개의 operational-age 가구를 함께 학습한다. 단순히 같은 분포의 학습 표본 수만 늘린 비교는 아니다. Private validation과 test의 조건은 각 시나리오 안에서 같다. 이후에 분포가 다시 바뀌는 경우는 certificate의 범위 밖이다.

## 3. 단일 출력의 private shrink 선택

공개 시작점 theta0, 한 번의 full-DP 출력 thetaF, intercept/weather의 두 축 U를 사용한다.

\[
\theta_\alpha=\theta_0+UU^T(\theta_F-\theta_0)
+\alpha(I-UU^T)(\theta_F-\theta_0),\qquad
\alpha\in\{0,.25,.5,.75,1\}.
\]

alpha=0은 full 출력에서 complement를 제거한 결과다. 별도로 학습한 residual2와 같지 않다. 다섯 후보는 같은 DP 출력의 postprocessing이다.

검증 위험은 case별 squared error를 2에서 자른 뒤 가구 안에서 normal/stale/missing·window·case를 평균한다. 가구 손실은 [0,2], alpha와 full의 가구 손실 차이는 [−2,2]에 놓인다. 데이터는 합성 energy target을 public target scale로 표준화했으며 Wh가 아니다. 일반 MSE와 clipped MSE를 둘 다 저장한다.

### 3.1 Exponential 선택

공개 분모 n=128을 고정하고 bounded risk에 Gibbs 확률을 적용한다. 구현은 동일 분포의 Gumbel 선택을 사용한다. 가구 추가/삭제에 대한 개별 bounded risk의 민감도는 2/128이고, noise scale은 2 × sensitivity / epsilon이다. 이는 알려진 exponential mechanism을 적용한 강한 비교군이다. 새로운 private selection primitive로 주장하지 않는다. [Dwork와 Roth, 2014](https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf)의 exponential mechanism을 따른다.

### 3.2 Gaussian simultaneous certificate

alpha=1을 제외한 K=4개 후보의 bounded-risk contrast를 한 벡터로 release한다. 가구당 벡터의 l2 norm은 cap × sqrt(K) 이하이므로 고정 분모에서 민감도는 0.03125이다. 정해진 epsilon에 맞춘 sigma는 1.094408이고, 각 contrast에 더하는 Gaussian 표준편차는 0.034200이다. Gaussian RDP 회계와 합성 규칙은 [Mironov, 2017](https://arxiv.org/abs/1702.07476)을 사용한다.

검증 가구들이 독립이고 후보와 독립인 경우, deltaS=deltaN=0.025에 대해 다음 상한을 사용한다.

\[
U_\alpha=\widetilde\Delta_\alpha
+C\sqrt{\frac{2\log(K/\delta_S)}{n}}
+\Phi^{-1}(1-\delta_N/K)\,\sigma\frac{C\sqrt K}{n}.
\]

첫 반경은 가구 단위 bounded sampling error, 두 번째는 privacy noise의 one-sided tail이다. 네 후보에 대한 union bound로 한 recipe 안의 동시 실패 확률을 0.05 이하로 둔다. 가장 작은 U가 −0.001보다 작을 때만 shrink를 승인한다. 아니면 alpha=1로 돌아간다. Gaussian argmin 비교군은 같은 noisy vector에서 단순 최소값만 고른다.

이 bound는 raw MSE에 대한 상한이 아니다. 가구 내부 상관은 허용하지만 가구 간 독립성과 validation/target law 일치가 필요하다. 여러 seed, 여러 state-weight recipe를 모두 합친 95% 동시 보장으로 확장하지 않는다. Acquisition의 t lower bound와도 별개다.

### 3.3 Privacy와 가구 비용

학습의 명목 epsilon은 5.2247819588, delta는 1e−6이다. 공개 fixed normalizer는 split 학습 32, total 학습 48이며 실제 배열 크기로 다시 계산하지 않는다. Poisson sampled Gaussian 회계는 보존한 구현과 [Mironov·Talwar·Zhang, 2019](https://arxiv.org/abs/1908.10530)에 따른다.

독립적으로 사전 배정한 train 256가구와 validation 128가구를 쓰는 한 대안 pipeline에서는 두 privacy budget의 최대를 사용한다. Gaussian 선택은 같은 5.22478, exponential 선택은 순수 epsilon=5.22478을 validation에 쓴다. 여러 window를 나누어 같은 가구를 양쪽에 놓지 않는다.

두 state-weight의 명목 학습·private-selector arm을 모두 공개하는 보수적 합성 상한은 epsilon=28.6533192743이다. 이는 비공개 validation argmin, test oracle, raw household statistics를 공개해도 된다는 의미가 아니다. 본 파일들은 공개 seed와 합성 진단을 담은 연구 산출물이며 실제 protected release의 구현·보증을 제공하지 않는다.

## 4. Private selection 결과

다음은 aligned_equal 조건에서 8개 seed 평균 raw MSE이다. 다른 state-weight와 clipped MSE는 CSV에 모두 있다.
''']
    sub=df[df.state_weights=='aligned_equal']
    selected=['full_split_256','full_total_384','residual_total_384','public_selected','private_exponential','private_gaussian_argmin','private_gaussian_certified','validation_nonprivate']
    table=sub[sub.method.isin(selected)].pivot_table(index='condition',columns='method',values='mse_mean',aggfunc='mean').reindex(columns=selected).reset_index()
    parts.append(md(table))
    parts.append(r'''

핵심 paired 차이는 candidate−control이며 음수가 candidate 개선이다. CI는 seed를 단위로 한 기술적 Student-t 95% 구간이고 다중 비교 보장은 없다.
''')
    keep=['private_exponential_minus_public_selected','private_exponential_minus_full_total_384','private_exponential_minus_full_split_256']
    table=sp[(sp.state_weights=='aligned_equal')&sp.contrast.isin(keep)&(sp.metric=='mse_mean')][['condition','contrast','difference','ci95_low','ci95_high','wins']]
    parts.append(md(table))
    parts.append(r'''

Response shift에서 public selector는 8/8 alpha=0을 선택했고, private exponential은 alpha=.5 한 번, .75 다섯 번, 1 두 번을 골랐다. 평균 raw MSE는 0.529841에서 0.480191로 9.37% 줄었다. 그러나 full_total_384는 0.476426으로 더 좋았다. Private target 정보를 사용해 부적합한 public shrink를 완화했다는 판단은 가능하지만 full 학습을 이긴다고 말할 수 없다.

Seasonal에서 exponential은 full_split보다 0.3957% 좋았으나 full_total 대비 차이의 CI는 0을 포함했다. AR1과 regime shift에서는 full_total을 이겼다는 확실한 근거가 없었다. Gaussian argmin은 response shift에서 exponential보다 오차가 더 컸으며 이 차이의 CI는 0을 포함했다.

Certificate의 실제 반경은 sampling 0.563204, DP noise 0.085422였다. 관측된 개선 폭보다 훨씬 커서 64/64 alpha=1로 복귀했다. 이는 코드를 잘못 짜서 무조건 reject하도록 만든 것이 아니다. 별도 invariant test의 충분히 큰 bounded-risk 개선 예제에서는 승인했다. 이번 데이터·표본·privacy budget에서는 엄밀한 bound가 너무 넓은 것이다.

State-weight를 equal로 맞추면 목적의 해석은 명확해지지만 자동 성능 향상은 확인되지 않았다. full_split, full_total, private exponential의 네 조건 raw MSE paired CI는 모두 0을 포함했다. .6/.2/.2가 실제 배포 비중일 가능성을 배제하지 않고 기존 가중치를 보존했다.

## 5. 예측기 민감도와 관측하지 않는 정책

기존의 public beta 제곱은 모든 case에 같은 상수이므로 순위를 바꾸지 못한다. 현재 모델은 standardized feature를 사용하는 선형식이고, weather·weather×sin·weather×stale 항이 있어 정확한 민감도는 다음과 같다.

\[
s_i=\frac{w_5}{\mathrm{sd}_5}
+\frac{w_8\sin_i}{\mathrm{sd}_8}
+\frac{w_{10}\,1\{stale_i\}}{\mathrm{sd}_{10}}.
\]

각 source의 posterior weather variance reduction을 Delta v라고 할 때 s_i² Delta v를 사용한다. 이는 model-implied 예측 변화량에 기반한 proxy이며 실제 squared-loss 개선의 일반적 정리가 아니다. 예측 변화 delta에 대한 실제 개선은 2 E[(Y−f)delta]−E[delta²]이다. 채널이나 응답 관계가 틀리면 부호가 달라질 수 있다.

이 한계를 보기 위해 public calibration 가구에서 같은 fitted predictor의 구매 전후 실제 squared-loss 차이를 계산했다. state, stale age, calendar quadrant의 20개 metadata group별로 가구 평균을 만들고 source별 signed mean 및 pointwise Student-t 95% lower bound를 구했다. 그룹의 case 개수를 독립 표본 수로 쓰지 않는다. Calibration은 source public 분포에 있고 private target label을 보지 않는다.

Homogeneous DGP의 weather coefficient는 calendar에 따라 바뀌지 않는다. Heterogeneous DGP는 기존 데이터에 0.65 × sin × weather를 더해 민감도 차이를 명시적으로 만든다. 변수 이름만 달라진 사례가 아니라 알려진 원인 구조의 대조다. Public과 private의 기본 weather coefficient 차이 .75/.85는 유지한다.

두 source는 cutoff의 현재 날씨를 측정한다. target은 cutoff+6, deadline은 cutoff+1이다. Fast는 cost 1, noise sd .5, delay .25; slow는 cost 3, noise sd .15이며 절반의 remote case는 delay 2라 사용할 수 없다. 느린 source의 높은 정확도만 보고 deadline을 무시하지 않는다. 구매는 counterfactual case당 최대 한 번이다.

| 정책 | 점수 | 구매 규칙 |
| --- | --- | --- |
| none | 0 | 항상 0-query |
| variance_forced | 관측 채널의 Delta v | 같은 두 source에서 지출 cap을 모두 사용 |
| sensitivity_forced | s² Delta v | 같은 비용에서 순위 효과만 비교 |
| signed_forced | public signed gain | 음수 점수도 필요하면 cap까지 사용 |
| sensitivity_optional | s² Delta v | 점수−price×cost가 양수일 때만, cap 이하 |
| signed_optional | public signed gain | 같은 optional rule |
| lcb_optional | public pointwise t lower | 같은 optional rule; target certificate 아님 |
| placebo | sensitivity_forced의 선택 | 같은 비용이 들지만 새 정보를 주지 않음 |

## 6. Acquisition 결과

각 평가 배치에는 128가구 × 4 windows × 24 cases × 3 counterfactual states = 36,864 decision cases가 있다. budget .2는 7,372 cost units, .5는 18,432다. 세 state는 같은 underlying case의 대안 view이므로 36,864개의 독립 물리적 가구·사건이라고 해석하지 않는다.

다음은 같은 비용에서 sensitivity_forced−variance_forced의 결과다. Price는 forced 정책을 바꾸지 않으므로 price=0 행 한 벌만 사용했다.
''')
    table=ap[(ap.price==0)&(ap.contrast=='sensitivity_forced_minus_variance_forced')&(ap.metric=='mse_mean')][['condition','response_type','budget_per_case','difference','ci95_low','ci95_high','percent_change','wins']]
    parts.append(md(table))
    parts.append(r'''

Heterogeneous AR1·seasonal의 두 budget에서 모두 8/8 seed 개선을 확인했다. 특히 budget .2에서 AR1 3.68%, seasonal 8.47% 감소했다. 같은 family의 homogeneous 조건에서는 어느 budget에서도 차이의 CI가 0을 배제하지 못했다. 실제 반응 이질성이 있는지 확인해야 한다는 설계상의 구분이 결과에 나타났다.

Regime shift에서는 budget .5의 두 response type에서 sensitivity 순위가 variance 순위보다 나빴다. 순위가 model-aware여도 잘못된 관측 채널을 고치지는 않는다.

### 6.1 Optional 정책의 가격 반응

다음은 사전에 정한 price=.1, budget=.5의 예시다. 목표 값은 MSE + .1 × deployment cost / 36,864이고 공통 upfront calibration 비용은 제외한다. 모든 가격의 값은 원시 CSV에 있다.
''')
    table=ac[(ac.price==.1)&(ac.budget_per_case==.5)&ac.policy.isin(['none','sensitivity_forced','sensitivity_optional','signed_optional','lcb_optional'])].groupby(['condition','response_type','policy'])[['mse_mean','actual_cost','objective_mse_plus_price']].mean().reset_index()
    parts.append(md(table))
    parts.append(r'''

AR1 heterogeneous에서 sensitivity_optional은 평균 cost 9,091.375로 18,432 cap의 약 절반을 사용했다. MSE는 강제 구매보다 높지만 비용을 포함한 목적은 0.517444로 강제 구매 0.529830보다 낮다. 이는 가격에 따라 정확도와 비용을 교환한 결과다. Homogeneous AR1과 regime shift의 두 response type은 이 가격에서 구매를 멈추며 none과 정확히 같은 결과를 낸다.

LCB가 평균 기반 정책보다 항상 좋지는 않았다. AR1 heterogeneous의 price=.1에서 lcb_optional의 비용 포함 목적은 signed_optional보다 0.006874 높았고 CI는 [0.000360, 0.013387]이다. 불확실성을 반영한 구매 억제가 유효한 관측까지 줄일 수 있다.

### 6.2 Channel shift에서 남은 실패

Price=0, budget=.5에서 optional 정책의 no-query 대비 raw MSE 차이는 다음과 같다.
''')
    table=ap[(ap.condition=='regime_shift')&(ap.price==0)&(ap.budget_per_case==.5)&ap.contrast.isin(['sensitivity_optional_minus_none','signed_optional_minus_none','lcb_optional_minus_none'])&(ap.metric=='mse_mean')][['response_type','contrast','difference','ci95_low','ci95_high','wins']]
    parts.append(md(table))
    parts.append(r'''

Signed와 LCB는 두 response type에서 모두 8/8 악화했다. 이는 public-source calibration에서 positive로 추정한 관측 가치가 target channel shift에서는 잘못 전달될 수 있음을 보여준다. 0-query가 가능한 코드와 target law에서 구매할 필요가 없다는 사실을 아는 정책은 다르다. 다음 단계의 sentinel이나 현장 관측 검정은 아직 필요하며 이번 연구가 이미 해결했다고 쓰지 않는다.

### 6.3 Calibration 비용

Public calibration의 eligible source를 모두 수집하는 비용은 cohort당 91,554–92,769 units, 평균 92,157.4375이다. 이 연구에서는 모든 arm에 같은 사전 자료를 제공하여 정보 접근을 맞췄다. 그러나 none/variance/sensitivity는 운용 시 그 자료 없이 작동할 수 있다.

따라서 signed/LCB의 첫 배치 전체 비용에는 해당 upfront 비용을 추가해야 하고, 가격 .1에서는 평균 약 0.25가 목적 값에 추가된다. 관측 batch가 반복된다고 가정하여 임의로 amortize하지 않았다. analysis/first_batch_costs.csv는 정책에 필요한 calibration 비용을 추가한 별도 회계이며, 최종 결과를 본 뒤 새 정책을 선택하는 실험이 아니다. Calibration을 필요로 하는 정책의 총비용 우위는 현재 결과로 입증되지 않았다.

## 7. 선행연구와 주장 범위

| 선행연구 | 이미 알려진 내용 | 이 구현의 위치 |
| --- | --- | --- |
| [Kairouz 외, 2021](https://proceedings.mlr.press/v134/kairouz21a.html) | 공개 subspace 정보를 이용하는 private ERM과 조건부 utility 분석 | 기존 public geometry를 유지한다. 해당 AdaGrad 정리나 dimension-free rate를 재현하지 않는다. |
| [Koskela 외, 2024](https://proceedings.mlr.press/v235/koskela24a.html) | private selection의 privacy profile 회계 개선 | 본 실험은 exponential과 단순 Gaussian RDP 비교이며 논문의 개선된 accounting을 재현하지 않는다. |
| [Valancius 외, 2024](https://proceedings.mlr.press/v235/valancius24a.html) | 예측 효용과 비용을 함께 고려하는 active feature acquisition | ACO를 구현하거나 그 방법을 이겼다고 주장하지 않는다. 현재 정책은 제한된 선형 predictor와 두 weather source의 greedy pilot이다. |

새로운 기여 후보는 에너지 전달 경로에 맞춘 평가 목적, 가구 단위 privacy·검증 비용, 최종 예측기 민감도, 관측 시간과 비용을 한 실험에서 분리해 검증하는 구성이다. Private selection, sensitivity, optional sensing 자체의 최초 발명 주장은 하지 않는다. 논문 수준의 독창성과 외부 일반화는 아직 별도 검증이 필요하다.

## 8. 구현하지 않은 발전 방향과 다음 판단

1. 연속적인 두 모멘트 shrink 위험 곡선은 구현하지 않았다. 먼저 강한 finite-grid exponential 비교군과 strict certificate의 큰 검정력 차이를 확인했다. 후속 목적은 더 작은 유효 contrast 범위나 유효한 variance-adaptive concentration으로 필요한 validation n을 줄이는 것이다. 현재 결과에서 bound를 임의로 축소하지 않는다.
2. 곡률 기반 private expansion probe는 제외했다. 기존 noisy-gradient norm 문제를 해결한다고 주장하지 않는다.
3. Private target sentinel 측정과 channel/response shift 식별은 구현하지 않았다. Signed calibration 실패가 이를 요구하지만, 그 비용·추가 privacy·라벨 지연을 예산에 넣어 별도로 설계해야 한다.
4. Public source calibration을 대신할 작은 무작위 operational cohort, purchase-dependent selection bias correction, 독립 sensor 정보는 후속 후보이다. 관측된 target을 다시 validation과 test로 중복 사용해서 성능을 개선하지 않는다.
5. 실제 가구·센서 검증과 다른 장기 날씨 process는 아직 없다. 현재 결과는 선택한 synthetic mechanisms에 대한 검증 가능한 초기 증거다.

## 9. 검증과 재현
''')
    parts.append(f"\n14개 invariant 검사를 통과했다. 최종 실행은 {rep['original_timing']['total_seconds']:.2f}초, 별도 프로세스의 재실행은 {rep['reproduction_timing']['total_seconds']:.2f}초가 걸렸다. CSV 13개가 모두 byte-identical이고 source/protocol lock도 일치했다. 주 결과는 selection 640행, acquisition 3,072행이며 독립 seed 수는 8이다. 시간은 이 환경의 측정치이고 다른 환경의 속도를 보장하지 않는다.\n")
    parts.append(r'''

최초 코드의 실제 cohort 길이를 사용하던 분모를 공개 예정 가구 수로 고친 기록을 REVIEW_LOG.md와 audit_archive에 보존했다. 이 수정은 final seed를 보기 전에 이루어졌다. 같은 예정 n으로 실행한 debug 수치가 맞는 것과 인접 데이터 민감도가 맞는 것은 다른 검사다.

원시 파일의 빈 alpha는 shrink parameter가 없는 모델, 빈 epsilon은 nonprivate diagnostic 또는 그 mechanism을 사용하지 않음을 뜻한다. 0-query의 cost 0은 실제 선택 결과다. paired percentage가 NaN인 경우는 control cost가 0인 경우이며 0으로 대체하지 않는다.

추가 source/runtime/결측 설명은 result_inventory.json, 정밀한 수치는 원시 CSV, 재현 hash는 REPRODUCTION.json에 있다. 파일을 자동으로 열거나 preview하지 않는다.
''')
    report='\n'.join(parts)
    (HERE/'METHODS_RESULTS.md').write_text(report)
    derived=ac.copy()
    need=derived.policy.isin(['signed_forced','signed_optional','lcb_optional'])
    derived['policy_required_upfront_calibration_cost']=derived.calibration_query_cost.where(need,0)
    derived['first_batch_total_cost']=derived.actual_cost+derived.policy_required_upfront_calibration_cost
    derived['first_batch_objective_mse_plus_price']=derived.mse_mean+derived.price*derived.first_batch_total_cost/derived.decision_cases
    derived[['seed','condition','response_type','budget_per_case','price','policy','mse_mean','actual_cost','policy_required_upfront_calibration_cost','first_batch_total_cost','first_batch_objective_mse_plus_price']].to_csv(HERE/'analysis/first_batch_costs.csv',index=False,float_format='%.15g')


if __name__=='__main__':main()
