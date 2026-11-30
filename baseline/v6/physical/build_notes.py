"""Post-run report construction only; never changes an experimental result."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE/'results'
d = pd.read_csv(R/'per_seed.csv')
c = pd.read_csv(R/'certificate_per_seed.csv')
z = pd.read_csv(R/'target_menu_per_seed.csv')
q = pd.read_csv(R/'paired.csv')
s = json.loads((R/'summary.json').read_text())
repro = json.loads((HERE/'reproduction.json').read_text())


def table(frame, digits=6):
    def cell(value):
        if pd.isna(value): return '해당 없음'
        if isinstance(value, (float, np.floating)): return f'{value:.{digits}f}'
        return str(value)
    return '\n'.join(['| '+' | '.join(map(str, frame.columns))+' |',
                      '| '+' | '.join(['---']*len(frame.columns))+' |']+
                     ['| '+' | '.join(cell(x) for x in row)+' |' for row in frame.itertuples(index=False, name=None)])


def paired(a, b, mechanism='strong_order', suite='source_deployment', cell='matched', metric='response_mae_kwh', fraction=.5, budget=144):
    rows = q[(q.suite==suite)&(q.mechanism==mechanism)&(q.total_budget==budget)&(q.fit_fraction==fraction)&
             (q.cell==cell)&(q.candidate==a)&(q.reference==b)&(q.metric==metric)]
    if len(rows)!=1: raise ValueError((a,b,mechanism,suite,cell,metric,len(rows)))
    return rows.iloc[0]


adopt = c.groupby('method').agg(비교행=('accepted','size'),채택=('accepted','sum'),유해채택=('harmful_adoption','sum'),
                               마진실패채택=('margin_failure_adoption','sum'),선택상한포함=('upper_covers_selected_difference','sum'),
                               평균메뉴MSE=('deployed_mse_kwh2','mean')).reset_index().rename(columns={'method':'방법'})
harm = c[c.harmful_adoption][['mechanism','total_budget','fit_fraction','method','upper','true_candidate_difference_kwh2']].copy()
harm.columns=['메커니즘','예산','학습비율','방법','상한','참위험차이']
main = d[(d.suite=='source_deployment')&(d.total_budget==144)&(d.cell=='matched')&
         (((d.fit_fraction==.5)&d.method.isin(['split_gray4_reference','split_gray7_unchecked','direction1_two_sided_contrast','direction1_one_sided_contrast','direction2_trace_grid','direction2_trace_continuous']))|
          d.method.isin(['allfit_gray4','allfit_gray7','allfit_old_area']))]
main = main.groupby(['method','mechanism']).response_mae_kwh.mean().unstack().reset_index()
main = main.rename(columns={'method':'방법'})
split = d[(d.suite=='source_deployment')&(d.total_budget==144)&(d.cell=='matched')&
          d.method.isin(['direction1_one_sided_contrast','direction2_trace_continuous','split_gray4_reference'])]
split = split.groupby(['mechanism','fit_fraction','method']).response_mae_kwh.mean().unstack().reset_index()
split.columns=['메커니즘','학습비율','단측1방향contrast','연속2방향trace','분리학습gray4']
target_counts = z[z.certificate_environment!='none'].groupby(['certificate_environment','base_method']).agg(
    비교행=('accepted','size'),채택=('accepted','sum'),목표유해채택=('target_harmful_adoption','sum')).reset_index()
target_counts.columns=['검증관측위치','방법','비교행','채택','목표유해채택']
target_pairs = q[(q.suite=='target_deployment')&(q.candidate=='target_revalidated__direction1_one_sided_contrast')&
                (q.reference=='source_transferred__direction1_one_sided_contrast')&(q.metric=='response_mae_kwh')&(q.cell!='matched')].copy()
target_pairs = target_pairs[['mechanism','cell','candidate_mean','reference_mean','relative_change_percent','ci_low','ci_high','wins','losses','ties']]
target_pairs.columns=['메커니즘','목표조건','목표재검증MAE','원천이전MAE','변화율%','차이하한','차이상한','개선seed','악화seed','동률seed']
target_risk = q[(q.suite=='target_menu')&(q.candidate=='target_revalidated__direction1_one_sided_contrast')&
               (q.reference=='source_transferred__direction1_one_sided_contrast')&(q.cell!='matched')].copy()
target_risk = target_risk[['mechanism','cell','candidate_mean','reference_mean','relative_change_percent','ci_low','ci_high']]
target_risk.columns=['메커니즘','목표조건','목표재검증MSE','원천이전MSE','변화율%','차이하한','차이상한']
cross = paired('direction1_one_sided_contrast','allfit_gray4')
strong = paired('direction1_one_sided_contrast','allfit_gray7')
iso = paired('direction1_one_sided_contrast','direction1_two_sided_contrast')
opt = paired('direction2_trace_continuous','direction2_trace_grid')
optrows = c[c.method=='direction2_trace_continuous']
worst = d[(d.suite=='target_deployment')&(d.mechanism=='weak_order')&(d.cell=='temperature_and_degradation')]
wmeans = worst.groupby('method').response_mae_kwh.mean()

report = r'''# Physical v6: 단측 수리 검증, 관측 예산 분할과 목표 메뉴 재검증

## 1. 초기 결과와 판단

v5의 물리 특징과 효율 제약을 보존한 상태에서, 실제 선택에 필요한 단측 위험 상한과 관측 예산의 배분을 구체화했다. 양의 한 방향에 맞춘 검정은 같은 배분에서 대칭 검정보다 계산된 최소 상한이 나빠지지 않았고, 원천 메뉴의 채택 수를 늘렸다. 하지만 채택 증가가 가장 강한 전체 학습 모델보다 높은 예측 정확도를 의미하지는 않았다.

B144, 학습 비율 .5, strong_order의 단측 contrast MAE는 0.022329 kWh였다. 같은 총예산의 전체 학습 gray4 0.024079보다 7.27% 작았지만, 전체 학습 gray7 0.021228보다 5.19% 컸다. 양의 방향에 맞춘 상한의 논리적 개선과 예측 정확도에서의 전체 예산 우위는 구분해야 한다.

두 방향에서 연속 수치최적화는 모든 원천 비교에서 기존 격자의 계산된 상한 이하를 반환했다. 216개 중 52개에서는 10⁻¹² kWh²보다 크게 감소했지만 채택 수는 두 방법 모두 40회였고, MAE의 추가 이득은 작고 불명확했다.

목표 조건의 관측 72쌍으로 검증한 별도 실험에서는, 원천 관측으로 판정한 보정을 그대로 이전할 때보다 목표 열화 조건의 평균 오차가 줄었다. 목표 유한 메뉴에서는 152회 채택 중 유해 채택이 관찰되지 않았다. 원천 판정을 목표로 이전한 비교에서는 유해 채택이 9회 관찰됐다. 각 행은 동일 seed 내의 자료를 공유하므로 독립적인 152회 또는 9회 실험으로 세지 않는다.

원천 전체 실험에서는 1,944개 방법·예산·분할·메커니즘·seed 행 중 311회 채택했고, 유해 채택이 12회 나타났다. 이 12회는 모두 같은 seed 12211에 집중됐고 해당 confidence event가 실패했다. 이전 버전의 관찰된 유해 채택 0회를 보장으로 취급하지 않았으며, 이번 관측도 숨기거나 임계값을 다시 맞추지 않았다.

수치 출처는 results/per_seed.csv, certificate_per_seed.csv, target_menu_per_seed.csv 및 paired.csv다. 비교는 같은 v6 seed·입력·관측 잡음을 공유하는 팔끼리 이루어졌다. v5와는 새 seed를 사용했으므로 두 버전의 단순 평균 차이를 새 방법의 효과로 해석하지 않는다.

## 2. 보존한 부분과 구현한 변경

| 구분 | 내용 | 의미 |
| --- | --- | --- |
| 보존 | gray4, gray6_soc, gray7 특징과 학습 penalty | 이번 효과를 새 사전의 표현력 증가와 혼동하지 않음 |
| 보존 | 기존 finite anchor와 증분 효율 선형 제약 | 좋은 물리 계약과 회귀 비교군 유지 |
| 보존 | 같은 총예산 전체 학습 gray4, gray7, old_area, 동결 예측 | 검증 비용을 뺀 약한 기준만 이기는 오류 방지 |
| 신규 | rank1 단측/대칭 × uniform/contrast 2×2 비교 | 상한 임계값 효과와 관측 배분 효과 분리 |
| 신규 | 학습 비율 .25, .5, .75의 고정 격자 | 학습 관측과 독립 검증 관측의 기회비용 측정 |
| 신규 | 두 방향 격자와 연속 볼록 목적 수치최적화 | 같은 방향·관측에서 격자 해상도 손실 평가 |
| 신규 | source72+source검증72와 source72+target검증72 | 같은 총144쌍에서 목표 관측 가치 측정 |
| 보강 | 전체 방향 수를 confidence 자유도로 유지 | 작은 양의 고유값을 지워 상한을 좁히지 않음 |
| 보강 | 불변 관측 계획, 실제 관측 재구성, 단계별 비용 | 예산과 데이터 가용성 확인 |

이번에 구현하지 않은 것은 실제 배터리 실험, 미지 분산·상관 잡음용 구간, 최종 평가로 고른 분할의 재배포, 원천 검증을 목표 모집단 보장으로 이전하는 정리, 관측된 열화 이름을 입력으로 사용하는 oracle, anchor 완화, 새로운 물리 특징이다.

## 3. 고정 실험 설계와 통계 단위

최종 seed는 12103, 12159, 12211, 12267, 12321, 12373, 12433, 12489다. 개발 seed 9912103은 최종 통계에서 제외했다. 전체 응답 쌍 예산은 48, 96, 144이며, 각 예산의 학습 비율을 .25, .5, .75로 사전 고정했다. 가장 작은 검증 예산은 B48·학습.75의 12쌍이며 메뉴 12점에 최소 한 번씩 배정할 수 있다.

원천 입력은 초기 SOC .15~.85, 온도 8~32도, 보수적 경로 경계를 지키는 두 제어 경로다. 메커니즘은 no_order, weak_order, strong_order 세 가지이며 이전 teacher의 strength 0, 1, 3을 유지했다. 학습자는 이 이름이나 strength, 열화 flag를 입력으로 받지 않는다. 학습에는 초기 SOC, 온도, 제어, 관측된 응답만 쓴다.

응답 쌍 하나의 직접 관측 잡음 표준편차는 0.04 kWh로 알려져 있다고 가정한다. 이미 두 제어 응답의 차이에 대한 표준편차이므로 다시 √2를 곱하지 않는다. 각 쌍은 물리 경로 두 번의 실행에 해당하므로 실제 장부의 rollout 비용은 언제나 관측 쌍 수의 두 배다.

모든 방향과 반복 배분을 메뉴 결과를 보기 전에 고정한다. 메뉴는 학습 입력과 독립적인 12점이며 가중치는 1/12이다. 최종 배포 평가는 모든 모델 결정을 마친 뒤 생성한 독립적인 1,024쌍 입력 은행에서 수행한다. matched, 온도만 변화, 열화만 변화, 두 변화 결합을 같은 제어 경로로 평가한다.

단위는 seed 8개다. 같은 seed의 예산은 접두 관측을 공유하고, 분할·방법·메커니즘·셀은 입력과 잡음의 일부를 공유한다. 모든 paired t 구간은 미보정 기술적 95% 구간이다. 이 행들을 합쳐 독립 표본 수를 늘리거나, 가장 좋은 분할을 고른 뒤 같은 시험에 대한 확증 구간으로 해석하지 않는다. 정해 놓은 분할을 모두 보고하며 test 성능으로 운영 분할을 선택하지 않았다.

## 4. 양의 한 방향에 필요한 상한

### 4.1 위험 차이

검증과 독립적으로 학습한 기준 예측을 r, 수리 방향을 D라 한다. 메뉴의 참 응답 μ, 가중치 행렬 W에 대해 후보는 r+Dλ이고 λ≥0, Σλ≤1이다. 메뉴 제곱오차 차이는

\[
\Delta(\lambda)=\lambda^\top S\lambda-2\lambda^\top g,
\quad S=D^\top WD,\quad g=D^\top W(\mu-r).
\]

메뉴의 반복 관측 평균 ȳ로 ĝ=DᵀW(ȳ−r)를 계산한다. 고정한 반복 수 n_i와 알려진 독립 Gaussian 잡음 아래 공분산은

\[
V=D^\top\operatorname{diag}(w_i^2\sigma^2/n_i)D
\]

이다. 기준·후보의 선형 사전이 teacher를 정확히 표현한다는 가정은 필요하지 않다. 이 명제는 해당 유한 메뉴의 참 평균 μ에 관한 것이다.

### 4.2 rank1 단측 상한과 닫힌 해

양의 한 방향 λ∈[0,1]이면 필요한 사건은 ĝ−g≤z₀.₉₇₅√V다. 따라서 같은 사건 위에서 모든 허용 λ에 대해

\[
\Delta(\lambda)\le S\lambda^2-2\widehat g\lambda+
2z_{.975}\lambda\sqrt V=:U_+(\lambda).
\]

S>0일 때 최소화 해는

\[
\widehat\lambda=\operatorname{clip}\!\left(
\frac{\widehat g-z_{.975}\sqrt V}{S},0,1\right).
\]

U₊(λ̂)<−10⁻⁵ kWh²일 때만 그 보정을 채택하고, 그렇지 않으면 λ=0으로 돌아간다. 여기서 돌아가는 기준은 source 관측으로 학습한 gray4다. 원래의 동결 물리 모델로 돌아가는 것과는 다르다.

대칭 rank1 상한의 상수 √χ²₁,₀.₉₇₅=2.241403 대신 z₀.₉₇₅=1.959964를 사용한다. 동일한 고정 λ의 불확실성 반경은 12.56% 작아진다. 실제 선택 λ까지 달라지므로 결과표의 선택 반경이 모든 행에서 12.56% 작다는 뜻은 아니다. 두 방법은 같은 배분을 사용한 비교에서 최소화된 상한의 포함 관계와 기존 채택의 보존을 별도로 검사했다.

이것은 양의 방향에 필요한 기존 Gaussian 단측 검정을 정확하게 적용한 개선이다. 새로운 분포 자유 보장이나 일반적인 최초 정리로 주장하지 않는다.

### 4.3 두 방향 상한과 연속 최적화

두 방향은 gray6−gray4와 gray7−gray4다. 독립 학습에서 고정된 두 방향에 대해

\[
U(\lambda)=\lambda^\top S\lambda-2\lambda^\top\widehat g+
2\sqrt{\chi^2_{2,.975}\lambda^\top V\lambda}
\]

를 사용한다. 자유도는 사전 방향 수 2이며 작은 양의 고유값을 수치적으로 지워 줄이지 않는다. 진짜 rank가 더 작은 경우에도 이 선택은 보수적이다. optional confidence-event 진단은 수치적으로 특이하거나 매우 나쁜 조건수이면 결측으로 두며, 상한에 더 작은 자유도를 적용하지 않는다.

S와 V는 양의 준정부호다. 목적은 볼록 이차항과 norm의 합이고 허용 집합은 단체이므로 볼록 문제다. 기존 .05 간격의 231개 격자를 유지한 팔과, 해당 격자 해·영점·좌표 경계 해를 후보로 남기면서 SLSQP와 바깥 경계의 1차원 수치최적화를 수행한 팔을 비교했다. 연속 팔은 평가한 상한이 가장 작은 실행 가능한 해를 반환하므로 격자보다 계산된 상한이 나빠지지 않는다. 부동소수점에서 정확한 전역 최적값을 증명했다는 주장은 하지 않는다.

### 4.4 반복 배분과 비용

고정 scalar 대비의 분산은 4Σwᵢ²dᵢ²σ²/nᵢ다. 관측당 동일 비용이며 최소 한 번의 관측을 조건으로 할 때, 다음 관측의 감소량 wᵢ²dᵢ²σ²/[nᵢ(nᵢ+1)]이 큰 점에 배정한다. 이 고정 목적에 대해서는 정수 배분이 정확하다. 최소 반복 제약이 없는 연속 해는 nᵢ∝wᵢ|dᵢ|σ다.

두 방향 trace 배분은 각 방향을 메뉴의 가중 L2 크기로 정규화한 공분산 trace를 같은 방식으로 줄인다. 이는 최종 선택 λ의 위험을 직접 최소화한 공동 배분은 아니다. uniform/contrast와 uniform/trace 비교를 각각 보존해 배분 변경과 상한 변경을 혼동하지 않았다.

## 5. 원천 메뉴의 채택과 위험

각 방법의 216행은 8 seed×3 메커니즘×3 예산×3 분할이다. 아래 MSE는 사전 지정 조건의 산술 평균이며 단일 배포 모집단이나 독립적인 216회 검정의 추정치가 아니다.

__ADOPTIONS__

같은 uniform 배분에서 대칭 rank1의 34회가 단측 42회로 증가했다. contrast에서는 37회에서 39회로 증가했다. 기존 대칭 팔의 채택은 모든 행에서 단측 팔에 포함되었다. 이 포함 관계는 구현 검증이며, 추가 채택의 실제 효과 크기를 보장하지 않는다.

유해 채택은 모두 seed 12211에서 관찰되었다. 각 행의 confidence event가 실패했으며, 아래 참 위험 차이는 후보가 같은 메뉴의 학습 gray4 기준보다 나빠진 정도다. 모든 유해 채택을 그대로 보고한다.

__HARM__

단측 상한의 2.5%는 한 팔의 무조건적 실패 확률에 대한 명제다. 채택한 경우만 조건으로 잡은 유해 비율, 여러 방법·분할·예산을 모두 본 뒤 고른 정책의 familywise 오류, 1,944행을 합친 동시 안전성을 뜻하지 않는다. 같은 seed의 불리한 잡음이 여러 팔에 반복되므로 관찰된 12회를 독립 사건처럼 취급하지 않는다. 이번 작은 8-seed 실험으로 명목 coverage를 경험적으로 입증했다고도 주장하지 않는다.

## 6. 연속 입력의 예측 정확도와 전체 학습 대조군

다음은 B144, matched의 평균 응답 MAE이며 단위는 kWh다. 검증 방법과 split 대조군은 학습 .5, 전체 학습 방법은 144쌍 전부를 사용한다.

__MAIN__

strong_order에서 단측 contrast와 전체 학습 gray4의 차이는 __CROSS_DIFF__ kWh, paired 구간 [__CROSS_LO__, __CROSS_HI__], __CROSS_WIN__/8 개선이었다. 반면 전체 학습 gray7과의 차이는 +__STRONG_DIFF__ kWh, 구간 [__STRONG_LO__, __STRONG_HI__], __STRONG_LOSS__/8 악화였다. 따라서 좋은 기본 모델에 예산을 더 쓰는 선택을 유지해야 한다.

동일한 contrast 배분에서 단측과 대칭의 추가 MAE 차이는 __ISO_DIFF__ kWh, 구간 [__ISO_LO__, __ISO_HI__]다. 연속 2방향과 격자의 차이는 __OPT_DIFF__ kWh, 구간 [__OPT_LO__, __OPT_HI__]다. 두 작은 추가 이득 모두 0을 포함한다. 채택 수와 계산된 상한의 개선을 곧바로 확정적인 예측 성능 개선으로 확대하지 않는다.

no_order와 weak_order에서는 단순 gray4의 전체 학습이 강하다. B144·학습 .5의 단측 contrast는 전체 gray4보다 각각 32.37%, 11.37% 나빴다. 소량의 큰 사전을 검증으로 선택하는 절차가 불필요한 복잡성이나 학습 관측 손실을 자동으로 해결하지 않았다.

## 7. 학습·검증 분할의 기회비용

아래는 B144의 사전 고정한 세 분할 전체다. 시험 결과를 보고 하나를 골라 재배포하지 않았다.

__SPLIT__

강한 메커니즘에서 단측 contrast는 .5 분할의 평균이 좋았지만, no_order와 weak_order에서는 학습 관측을 늘린 .75 쪽의 평균이 좋았다. 이는 하나의 고정 최적 분할을 발견했다는 뜻이 아니다. 효과의 크기, 사전의 추정 오차, 검증의 정밀도가 함께 바뀐다는 초기 관찰이다. 새로운 자료 없이 이 표의 최솟값으로 정책을 고르면 검증과 선택을 다시 혼합하게 된다.

split gray4와 split gray7 대조군은 학습 관측만 쓴다. 예산의 나머지를 지출한 것으로 세지 않고 unused_pair_budget에 기록했다. 전체 학습 gray4/gray7/old_area와 검증 팔은 같은 총B쌍을 실제로 사용한다. frozen_base는 이번 수정 단계의 관측 비용 0이다.

## 8. 목표 관측을 사용한 별도 초기 실험

### 8.1 source 검증을 target 검증으로 대체

모든 팔의 상한 예산은 144쌍이다. 원천 판정 이전은 source fit72+source verify72, 목표 재검증은 source fit72+target verify72를 사용한다. 목표 검증은 원천 검증에 추가하는 72쌍이 아니다. 전체 학습 대조군은 source fit144다.

목표 메뉴는 원천 학습과 독립적인 12개 제어 쌍이다. 온도 변화에는 관측 가능한 온도만 바뀌고, 열화 변화에는 관측되는 응답 법칙이 바뀐다. 학습자에게 열화 flag나 메커니즘 이름을 넘기지 않는다. 원천 72개로 학습한 기준과 두 방향을 고정한 상태에서 목표 응답만으로 허용 혼합을 검정한다. 목표 라벨을 방향 학습에 재사용하지 않았다.

같은 메뉴의 matched source/target 설계와 관측 잡음을 같게 해 동일 조건에서 두 팔이 정확히 일치하는 것을 검사했다. 다른 셀도 비교 분산을 줄이기 위해 같은 seed의 제어와 잡음을 공유한다. 따라서 조건 사이의 결과는 독립적이지 않다.

### 8.2 목표 메뉴의 결과

__TARGET_COUNTS__

목표 관측을 사용한 288개 판정에서 152회 채택했고 해당 목표 메뉴에서 유해 채택은 0회였다. 원천 판정의 목표 이전은 288개 비교행에서 72회 채택이며, 목표 메뉴에서 유해한 경우가 9행 있었다. 이는 팔별 채택의 반복 집계이며 152개 또는 72개 독립 실험이 아니다.

단측 contrast의 메뉴 MSE 비교는 다음과 같다. 모든 비율은 사전 지정한 각 메커니즘·목표 셀 안에서 계산했다. 초기 표본의 차이 구간은 모두 0을 포함하므로 메뉴 평균의 감소를 확정적인 모집단 우위로 표현하지 않는다.

__TARGET_RISK__

목표의 유효 상한은 목표 메뉴의 관측으로 만든 상한이다. 원천 상한을 고온·열화로 옮겨 쓴 것이 아니다. CSV의 bound_applies_to_target_menu가 false인 원천 이전 행에 대해서는 상한의 명목 확률을 주장하지 않는다.

### 8.3 별도의 연속 입력 평가

동일한 단측 contrast 정책을 독립 연속 입력 은행에 적용한 MAE 비교다. 여기의 paired 구간은 seed에 대한 기술적 구간이며 앞 유한 메뉴 상한의 보장 범위를 확대한 것이 아니다.

__TARGET_PAIRS__

열화 또는 고온·열화 셀에서 평균 MAE 감소가 관찰됐다. 그러나 원래 동결 예측보다 좋아졌다는 뜻은 아니다. weak_order·고온·열화에서 목표 재검증 단측 contrast는 __TARGET_BAD__ kWh, 동결 예측은 __FROZEN_GOOD__ kWh였다. 원천 gray4와 gray7으로 구성한 좁은 방향 집합 안에서 더 나은 후보를 고르더라도, 그 집합 전체가 목표 조건에 맞지 않을 수 있다.

또한 현재 거절 시 기준은 원천에서 학습한 gray4다. 목표 조건에서 나쁜 gray4를 원래의 동결 모델까지 포함한 안전한 기준으로 바꾸는 일은 이번에 구현하지 않았다. 이 차이는 다음 설계에서 우선 확인할 사항이다.

## 9. 물리 제약과 anchor의 범위

v5의 일곱 gray 항과 affine 효율 경계, 초기 SOC .15~.85, 온도8~43도, 최대전력3kW, 누적 C,D≤18kWh 상자를 그대로 유지했다. 채택한 보정은 제약 모델의 볼록 혼합이므로 같은 선형 효율 제약과 anchor를 보존한다. 실제 전체 배포 결과의 최대 anchor 변화는 __ANCHOR__ kWh였고, constrained 모델의 예측 증분 및 운영 범위 위반은 0이었다.

이 수치는 예측 모델의 제약 검사다. teacher의 실제 운영 위반도 0이었지만, 이는 보수적 제어 생성과 효율 clip으로 구성한 합성 실험이다. 실물 배터리의 안전성을 인증한 것은 아니다. 기존 0.8kW anchor의 최종값9.464kWh는 운영 상한9kWh 밖이며, 보존해야 하는 옛 등식 계약이지 안전한 제어 사례가 아니다.

현재 사전은 s0=.5, T=20인 모든 순수 충전 경로에서 보정량이0이 된다. 따라서 유한한 anchor보다 넓은 경로 집합을 동결하는 표현 제한은 남아 있다. 이번에는 좋은 anchor 계약을 변경하거나 그 제한을 완화한 새 사전을 구현하지 않았다.

## 10. 선행연구 비교와 기여의 범위

| 관련 선행연구 | 공유되는 내용 | 이번 범위 |
| --- | --- | --- |
| Learn then Test | 선택과 위험 제어를 분리하고 다중 후보를 검정 | 고정 메뉴·알려진 Gaussian 대비를 직접 계산. 분포 자유 모집단 LTT와 동일하다고 주장하지 않음 |
| Adaptive Learn-then-Test, ICML2025 | e-process와 조기 종료를 통한 검증 비용 절감 | 이번에는 사전 고정한 한 번의 관측 후 판정. 순차 유효성은 없음 |
| High Probability Risk Control Under Covariate Shift, COPA2025 | 원천/목표 분포 차이를 고려한 risk control | 중요도 가중 source 상한 이전을 구현하지 않고 실제 목표 관측에 비용을 지불 |
| Signature method | 경로의 순서와 기하학을 담는 특징 | area 특징을 보존했으며 새 특징의 발명으로 주장하지 않음 |

Learn then Test: https://arxiv.org/abs/2110.01052

Adaptive Learn-then-Test: https://proceedings.mlr.press/v267/zecchin25a.html

High Probability Risk Control Under Covariate Shift: https://proceedings.mlr.press/v266/almeida25a.html

A Primer on the Signature Method in Machine Learning: https://arxiv.org/abs/1603.03788

원문 페이지를2026-11-24에 확인했다. 이 논문들의 전체 실험을 같은 데이터에서 재현해 성능을 겨룬 것은 아니다. 특히 현재 teacher의 열화는 응답 법칙을 바꾸므로 단순 covariate density shift와 구분해야 한다. 목표 라벨을 실제로 관측한 실험은 그 법칙 변화에도 해당 고정 메뉴의 직접 위험 대비를 계산할 수 있지만, 모집단·시간 경과·새 열화 상태까지 자동으로 보장하지 않는다.

기여는 기존 단측 Gaussian 도구, 작은 제약 보정 공간, 총관측 예산, 실제 목표 메뉴 관측을 하나의 검증 가능한 실험으로 연결한 데 있다. 개별 도구의 일반적인 최초성이나 모든 조건의 예측 우위는 아직 주장할 수 없다.

## 11. 재현과 검사

실험 코드·프로토콜·읽기 전용 의존 파일8개를 최종 실행 전에 hash로 잠갔다. 18개 검사는 단측 상한의 위험 차이 식, 한 방향 닫힌 해, 타원체의 동시 상한, 작은 고유값을 제거하지 않는 자유도, 격자를 보존하는 연속 최적화, 정확한 정수 배분, 관측 계획 불변성, 목표 응답에 따른 올바른 거절, anchor·효율 제약, 쌍 잡음의 단위와 비용을 확인했다.

개발 seed는 첫 실행에서18개 검사를 통과했다. 코드나 임계값을 최종 결과에 맞춰 바꾸지 않았다. 최종 실행 시간은 __TIME1__초, 별도 프로세스의 재실행은 __TIME2__초다. 두 실행에서 CSV9개가 byte 단위로 같았다. 같은 seed 재실행은 소프트웨어 재현성 검사이며 새로운 통계 표본은 아니다.

배포 결과는11,808행, 원천 메뉴 판정은1,944행, 목표 메뉴 결과는1,152행이다. 단계별 비용과 각 메뉴 평균을 실제 query 장부에서 재구성했고, 최대 평균 재구성 오차는5.55×10⁻¹⁷kWh였다. 모든 비교 팔의 총예산과 2배 rollout 비용을 확인했다. 전체 상한 최적화의 SLSQP는 원천432회, 목표 비교384회 모두 종료 성공을 보고했으며, 격자 해 보존 조건을 별도로 확인했다.

결측은 해당하지 않음을 뜻한다. baseline의 certificate 관련 칸, one-direction의 d_soc, 격자 팔의 연속 최적화 진단을0으로 채우지 않는다. 일반 deployed_mse_kwh2는 실제 검증 관측의 메뉴 위험이고 target_deployed_mse_kwh2는 목표 평가 메뉴 위험이므로 혼동하지 않는다.

| 파일 | 내용 |
| --- | --- |
| core.py | 불변 계획, 단측·대칭 상한, 격자 및 연속 수치최적화 |
| run.py | 고정 실험, 원천/목표 관측 분리, 비용 및 결과 재검산 |
| protocol.json, protocol_lock.json | 사전 설계와 소스·의존 코드 hash |
| test_invariants.py |18개 수학·물리·관측 검사 |
| results/per_seed.csv | 연속 입력 은행에서의 배포 결과 |
| results/certificate_per_seed.csv | 원천 유한 메뉴 상한과 채택 |
| results/target_menu_per_seed.csv | 실제 목표 재검증과 원천 이전 비교 |
| results/menu_audit.csv | 메뉴별 배정과 관측 평균 |
| results/query_ledger.csv | 소비한 관측을 복원하는 공유 관측 장부 |
| results/observation_costs.csv | 학습·source검증·target검증의 실제 사용 예산 |
| results/geometry_audit.csv | 두 방향 covariance와 보수적 자유도 |
| results/aggregate.csv, paired.csv | 기술적 요약과 같은 seed의 비교 |
| result_inventory.json | 행 식별자와 metric 단위, 원시·요약 분류 |
| reproduction.json | 별도 프로세스 재실행9개CSV hash 대조 |

## 12. 다음 결정

현재 단측 검정과 명시적 비용 장부는 유지할 가치가 있다. 작은 방향 수와 선형 효율 제약도 그대로 보존한다. 연속 최적화는 상한을 조금 줄였지만 이번 데이터에서 채택 수를 늘리지 못했으므로, 복잡도를 더 높이는 핵심 근거로 쓰지 않는다.

다음 실험의 중요한 질문은 목표 관측을 어디에 쓸 것인가다. 현재의 좁은 source 보정 방향을 검증하는 것, 목표 관측 일부로 새 방향을 학습하는 것, 원래의 동결 예측을 기준 후보에 포함하는 것을 같은 총비용에서 비교할 필요가 있다. 이때 같은 목표 라벨로 방향을 만들고 현재의 고정 방향 검정을 그대로 적용할 수는 없다. 학습·검증 분리 또는 더 넓은 동시 상한이 다시 필요하다.

또한 실제 관측 비용에는 초기SOC 복원, 온도 설정, 시간과 반복 열화가 들어갈 수 있다. 이번2B rollout 장부는 합성 관측 수를 정확히 센 것이며 이러한 실물 비용을 측정한 것은 아니다. 후속 연구의 성공 기준은 채택 횟수보다 동일 전체 예산에서 강한 기준법을 넘는 위험 감소, 실패 조건의 축소, 목표 관측 비용의 정당화가 되어야 한다.
'''

replace = {'ADOPTIONS': table(adopt), 'HARM': table(harm), 'MAIN': table(main), 'SPLIT': table(split),
           'TARGET_COUNTS': table(target_counts), 'TARGET_RISK': table(target_risk), 'TARGET_PAIRS': table(target_pairs),
           'CROSS_DIFF': f'{cross["mean"]:.6f}', 'CROSS_LO': f'{cross.ci_low:.6f}', 'CROSS_HI': f'{cross.ci_high:.6f}', 'CROSS_WIN': str(int(cross.wins)),
           'STRONG_DIFF': f'{strong["mean"]:.6f}', 'STRONG_LO': f'{strong.ci_low:.6f}', 'STRONG_HI': f'{strong.ci_high:.6f}', 'STRONG_LOSS': str(int(strong.losses)),
           'ISO_DIFF': f'{iso["mean"]:.6f}', 'ISO_LO': f'{iso.ci_low:.6f}', 'ISO_HI': f'{iso.ci_high:.6f}',
           'OPT_DIFF': f'{opt["mean"]:.6f}', 'OPT_LO': f'{opt.ci_low:.6f}', 'OPT_HI': f'{opt.ci_high:.6f}',
           'TARGET_BAD': f'{wmeans["target_revalidated__direction1_one_sided_contrast"]:.6f}',
           'FROZEN_GOOD': f'{wmeans["frozen_base"]:.6f}', 'ANCHOR': f'{d.anchor_max_change_kwh.max():.3g}',
           'TIME1': f'{repro["original_elapsed_seconds"]:.2f}', 'TIME2': f'{repro["reproduced_elapsed_seconds"]:.2f}'}
for key, value in replace.items(): report = report.replace('__'+key+'__', value)
if '__' in report: raise AssertionError('Unfilled report marker')
path = HERE/'METHODS_RESULTS.md'
if path.exists() and path.read_text()!=report:
    first = HERE/'METHODS_RESULTS.initial.md'
    if not first.exists(): first.write_text(path.read_text())
path.write_text(report)
print(json.dumps({'report_bytes': path.stat().st_size, 'source_certificate_rows': len(c),
                  'target_menu_rows': len(z), 'deployment_rows': len(d)}, indent=2))
