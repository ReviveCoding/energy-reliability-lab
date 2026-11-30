"""Build textual research notes from frozen CSVs, without opening a preview."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent


def table(frame, digits=6):
    def cell(x):
        if isinstance(x, (float, np.floating)):
            return 'NA' if np.isnan(x) else f'{x:.{digits}f}'
        return str(x).replace('|', '/')
    return '\n'.join(['| '+' | '.join(map(str, frame.columns))+' |',
                      '| '+' | '.join(['---']*len(frame.columns))+' |']+
                     ['| '+' | '.join(cell(x) for x in row)+' |' for row in frame.itertuples(index=False, name=None)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=HERE/'results')
    parser.add_argument('--report', type=Path, default=HERE/'METHODS_RESULTS.md')
    args = parser.parse_args()
    result = args.results.resolve()
    per = pd.read_csv(result/'per_seed.csv')
    pairs = pd.read_csv(result/'paired_comparisons.csv')
    summary = json.loads((result/'summary.json').read_text())
    effects = pd.read_csv(result/'objective_effects.csv')
    output_tables = {}
    for eta in [1.0, .25]:
        tag = str(eta).replace('.', 'p')
        methods = [f'{objective}_{feedback}_eta{tag}' for objective in ['score', 'gradient'] for feedback in ['matured', 'joint']]
        selected = per[per.method.isin(methods+['fixed_support', 'mix_uniform'])]
        wide = selected.groupby(['track', 'scenario', 'method']).mean(numeric_only=True)['mean_interval_score'].unstack('method').reset_index()
        pair = pairs[(pairs.candidate == f'gradient_joint_eta{tag}') & (pairs.control == f'score_joint_eta{tag}') & (pairs.metric == 'mean_interval_score')]
        wide = wide.merge(pair[['track', 'scenario', 'mean_difference', 't95_lower', 't95_upper', 'negative_differences']], on=['track', 'scenario'])
        output_tables[eta] = table(wide)
    interaction = []
    for (track, scenario), block in per.groupby(['track', 'scenario']):
        for eta in [1.0, .25]:
            tag = str(eta).replace('.', 'p')
            w = block.pivot(index='seed', columns='method', values='mean_interval_score')
            d = (w[f'gradient_joint_eta{tag}']-w[f'gradient_matured_eta{tag}'])-(w[f'score_joint_eta{tag}']-w[f'score_matured_eta{tag}'])
            half = t.ppf(.975, len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
            interaction.append(dict(track=track, scenario=scenario, eta=eta, mean_interaction=float(d.mean()),
                                    t95_lower=float(d.mean()-half), t95_upper=float(d.mean()+half), n=len(d)))
    inter = pd.DataFrame(interaction)
    inter.to_csv(result/'factorial_interaction.csv', index=False)
    independent = per[per.scenario == 'independent']
    secondary = independent[independent.method.isin(['fixed_support', 'mix_uniform', 'score_matured_eta1p0', 'score_joint_eta1p0',
                                                     'gradient_matured_eta1p0', 'gradient_prior_eta1p0', 'gradient_one_eta1p0', 'gradient_joint_eta1p0'])]
    secondary = secondary.groupby(['track', 'method'])[['mean_interval_score', 'coverage', 'mean_width', 'rolling_120_coverage_min']].mean().reset_index()
    act = effects[(effects.eta == 1.0) & (effects.feedback == 'joint')].groupby(['track', 'scenario'])[
        ['mean_weight_l1', 'lower_endpoint_mae', 'upper_endpoint_mae']].mean().reset_index()
    main_pair = pairs[(pairs.candidate == 'gradient_joint_eta1p0') & (pairs.control == 'score_joint_eta1p0') & (pairs.metric == 'mean_interval_score')]
    low = int((main_pair.t95_upper < 0).sum())
    high = int((main_pair.t95_lower > 0).sum())
    unresolved = len(main_pair)-low-high
    text = r'''# TwinResolve v5: 실제 발행 혼합 구간의 손실 학습

## 1. 실행 범위와 판정 기준

v5는 v4의 공통 전문가 여섯 개, Gaussian posterior, 도착 시각과 물리적 support를 보존한다. 바꾼 대상은 혼합기 학습 신호다. 기존에는 전문가 각각의 interval score를 선형 가중해 학습했지만, 실제 보고한 결과는 두 endpoint의 가중 평균이었다. 이번에는 실제 발행 혼합 구간의 convex loss를 가중치에 대해 미분한다.

주 비교는 objective와 feedback의 2×2 조합이다. objective는 expert score 또는 실제 혼합 gradient이고, feedback은 matured-only 또는 joint hints다. eta=1을 주 분석으로 정했고 eta=0.25는 사전 고정한 민감도 분석이다. 각 eta에서 prior-only와 latest-only도 남겨 정보의 효과를 분해했다. test 성능으로 eta, posterior 또는 방법을 선택하지 않았다.

여덟 개 새로운 seed를 썼다. Synthetic 트랙은 seed마다 target sequence와 release를 새로 생성한다. UCI는 같은 실측 target sequence를 쓰며 seed가 바꾸는 것은 합성 release의 난수다. UCI seed는 새로운 건물이나 새로운 실측 시기가 아니다. 기존 holdout은 이전 버전에서 이미 관찰했다. 본 결과는 탐색적 초기 실험이다.

## 2. 목적함수 불일치와 정확한 변경

전문가 endpoint를 벡터 L,U, 발행 가중치를 w, 오분류율을 α라고 하면 실제 구간은 l=wᵀL, u=wᵀU다. 보고한 구간의 손실은

\[
\ell(w;Y)=w^\top(U-L)+\frac{2}{\alpha}\{(w^\top L-Y)_+ +(Y-w^\top U)_+\}.
\]

이는 w에 대해 convex다. 실제 발행 w_i에서 한 subgradient는

\[
g_i=U_i-L_i+\frac{2}{\alpha}\{L_i1(Y_i<l_i)-U_i1(Y_i>u_i)\}.
\]

등호가 성립하는 경계에서는 hinge derivative를 0으로 고른다. 이 선택은 유효한 subgradient지만, kink에서 최적점의 정지 subgradient와 같다는 뜻은 아니다. 따라서 finite-step 진동 가능성과 수치 효과를 별개로 둔다.

논리적 반례로 α=0.2, Y=2, 두 전문가 [0,1]과 [3,5], w=(0.75,0.25)를 쓰면 실제 혼합 [0.75,2]의 score는 1.25이고 전문가 score의 가중합은 11.25다. 이 수치는 정의를 직접 계산한 예시이며 데이터 실험 결과가 아니다. convexity로 실제 혼합 score가 가중합 이하라는 사실만으로 두 최적화 문제가 같아지지는 않는다.

## 3. 두 tail만 예측하는 지연 gradient

관측 정보 F에서 qL=P(Y<l_i|F), qU=P(Y>u_i|F)라고 하면

\[
\widehat g_i(F)=U_i-L_i+\frac{2}{\alpha}(q_L L_i-q_U U_i).
\]

이는 발행 건마다 두 확률만 필요하다. qL,qU는 음수가 아니고 합은 1 이하이다. 원자 질량이 있는 진짜 분포에서는 F(l_i−)와 1−F(u_i)를 써야 한다. 이번 예측 posterior는 기존의 연속 Gaussian working model이므로 이 원자 질량을 별도로 학습하지 않는다. 최종 실제 gradient는 strict inequality로 계산한다.

학습기가 사용하는 weight update는 이전 시점까지 누적된 latest contribution T에 대해

\[
w_t=\operatorname{softmax}\left(-\eta_0 T_t /[s\sqrt{1+n_{matured}}]\right)
\]

이다. s는 calibration 데이터의 고정 interval score 평균이다. 공통 component를 빼는 것은 softmax를 바꾸지 않는 수치 안정화다. score와 gradient의 크기가 동일하다는 이론은 없으므로, 공통 s와 두 eta를 비교하는 것은 실험 통제다. 새로운 step-size 최적성 또는 regret bound를 주장하지 않는다.

## 4. 발행 동결과 교체 원장

발행마다 expert endpoints, weights, alpha, actual lower와 upper를 복사하고 읽기 전용으로 고정했다. stage 1은 발행 직후 prior, stage 2는 lag2 release, stage 3은 lag8 release, stage 4는 lag24 최종 Y다. lag24 전에는 live learner가 해당 Y를 읽지 않는다.

원장은 현재 contribution을 새 contribution으로 통째로 교체한다. 동일 event의 재전송은 변화가 없고, 내용이 다른 동일 event는 오류로 거절한다. 더 오래된 stage가 늦게 도착해도 최신 contribution을 덮어쓰지 않는다. gradient는 음수가 가능하므로 v3의 nonnegative loss ledger 대신 signed vector를 허용하는 별도 원장을 사용했다.

나중의 가중치로 옛 gradient를 다시 계산하지 않는다. 전체 발행 후 pending 항목을 실제 결과로 채워 원장 합이 각 발행 시점의 실제 gradient 합과 일치하는지도 검사한다. 이 계산은 사후 검증이며 live forecast를 변경하지 않는다.

물리적 support는 전문가 endpoint를 만드는 단계에서 이미 적용한다. 실제 mixture output에 추가 widening 또는 clipping을 하지 않는다. dot product의 반올림 오차로 공통 하한보다 수 ulp 낮게 계산되면 CDF 평가 인수만 명시한 tolerance 안에서 안정화한다. 실제 발행 값은 그대로 보존하고, tolerance를 넘는 위반은 거절한다.

## 5. 실험과 비용

세 트랙은 synthetic dynamics, synthetic nonnegative, UCI 한 가구의 다음 한 시간 Wh다. release 조건은 independent, correlated, duplicate, uninformative, release_bias_shift다. 각 트랙·조건의 여섯 전문가를 모든 혼합기가 공유한다. matured rows, posterior 창 800, 재적합 주기 24, release lag 2/8/24, alpha0.2도 같다.

16개의 혼합 arm과 uniform, 전문가 6개를 함께 평가했다. gradient arm은 추가 target이나 추가 계측을 사용하지 않는다. 각 mixture는 6차원 원장을 가지며, gradient hint의 계산은 두 tail probability에 대한 affine 계산이다. posterior 학습 비용은 공통으로 한 번 지불한다. 23개 결과를 평가한 비용과 그중 한 정책을 배포할 때의 비용을 구분해야 한다.

primary 값은 interval score다. coverage, width, 120-origin rolling coverage의 최솟값은 병렬 진단이다. score objective와 gradient objective의 hint MSE는 서로 다른 정답 벡터를 향하므로 직접 성능 순위를 매기지 않는다. 같은 objective의 prior/one/joint 정보 대조만 해석한다. hint 오차는 normalized residual objective vector의 제곱 단위이며 UCI에서도 Wh 제곱으로 환산한 값이 아니다. hint가 없는 matured-only 행의 hint MSE는 NA이며 0이 아니다.

## 6. 주 결과

다음 표의 mean_difference는 gradient_joint − score_joint다. 음수는 실제 혼합 gradient arm이 더 낮은 interval score라는 뜻이다. t95 구간은 같은 seed에서의 차이를 요약한 기술적 구간이며, 조건 간 다중 비교나 일반 배포의 보장은 아니다.

'''
    text += f'eta=1의 15개 트랙·조건 중 차이의 구간 전체가 0보다 작은 경우 {low}개, 큰 경우 {high}개, 0을 포함하는 경우 {unresolved}개였다. 동일 seed를 여러 조건에서 썼으므로 이를 독립 15회 또는 120회 실험으로 세지 않는다.\n\n'
    text += '개선된 6개 조건은 synthetic nonnegative의 다섯 release 조건과 synthetic dynamics의 uninformative 조건이다. UCI는 다섯 조건 모두 gradient_joint가 score_joint보다 나빴다. 나머지 네 조건의 차이 구간은 0을 포함한다. 목적함수의 정합성을 바로잡아도 유한 표본의 성능이 반드시 좋아지는 것은 아니다.\n\n'
    text += 'UCI independent에서 score_joint 1244.062423 Wh 대비 gradient_joint 1244.249262 Wh로 0.186839 Wh 악화했다. paired t95 구간은 [0.072920, 0.300757] Wh다. 고정 전문가 1236.348766 Wh 대비도 7.900496 Wh 나빠, 복잡한 혼합기를 기본값으로 승격할 근거가 없다. Synthetic nonnegative independent에서는 gradient_joint 3.394207이 score_joint 3.397032보다 낮지만 uniform 3.393541을 넘었다는 근거는 없다.\n\n'
    text += output_tables[1.0]
    text += '\n\n## 7. Step size 민감도\n\neta=0.25도 결과를 그대로 공개한다. 이 표에서 더 좋아 보이는 설정으로 주 분석을 바꾸지 않는다.\n\n'+output_tables[.25]
    text += '\n\n## 8. Coverage와 폭의 동시 확인\n\nindependent release 조건에서의 평균이다. nominal coverage는 0.8이다. 평균 coverage가 높다는 사실만으로 조건부 coverage 또는 시간 구간별 보장을 얻지 않는다.\n\n'+table(secondary)
    text += '\n\n## 9. 목적함수와 hint의 상호작용\n\n차이의 차이는 (gradient joint − gradient matured) − (score joint − score matured)다. 음수이면 objective를 바꾼 후 joint hint의 추가 이득이 더 컸다는 뜻이다. 이 역시 사후 기술적 요약이고 미래 성능을 인증하지 않는다.\n\n'+table(inter)
    text += '\n\n가중치 및 실제 endpoint 변화도 기록했다. endpoint 차이는 UCI에서 Wh, 나머지는 해당 synthetic 단위다.\n\n'+table(act)
    text += r'''

### 사후 기하 진단

발행된 모든 expert의 lower보다 Y가 작거나, 모든 upper보다 크거나, 모든 구간 안에 Y가 있으면 actual-mixture gradient와 expert score vector는 공통 scalar component만 다르다. Simplex에서는 그 공통 component가 weight update에 영향을 주지 않는다. 실제 차이는 expert들이 lower miss 또는 upper miss 여부에 동의하지 않는 부분에서 생긴다.

별도 analysis/objective_geometry_diagnostic.csv는 첫 seed 9103의 independent 조건만 사후 계산했다. Disagreement 영역은 synthetic dynamics 259/1600=16.1875%, nonnegative 208/1000=20.8%, UCI 81/980=8.2653%였다. 그 영역 밖에서 centered vector 차이는 최대 2.13e−14였다. 이 진단은 차이가 나타나는 구조를 확인하지만, 최종 관측 Y의 영역 빈도만으로 성능 차이의 인과적 원인을 설명하지 않는다. Expected hints는 최종 Y가 들어간 영역 외의 가능성도 적분한다. 첫 seed의 사후 진단을 여덟 seed의 새로운 검정으로 세지 않는다.
'''
    text += r'''

## 10. 선행연구와 기여 범위

[R1] AgACI는 endpoint의 pinball loss 및 gradient trick을 사용하는 online expert aggregation을 이미 제시한다. 따라서 interval aggregation에 gradient를 쓰는 원리 자체는 v5의 새로운 발명이 아니다. AgACI의 BOA와 개별 endpoint 가중치를 그대로 재현한 실험도 아니다. v5는 공통 simplex로 두 endpoint를 함께 혼합하고, 발행 시점의 결정에 대한 gradient를 지연·수정 관측으로 교체하는 구현을 시험한다.

[R2] Flaspohler 등은 지연된 gradient 합에 대한 optimistic hint와 지연 학습 이론을 제시한다. missing gradient의 합을 예측하는 원리도 이미 알려져 있다. v5의 contribution ledger는 이 관점과 정합적이지만, 본 코드가 그 논문의 DORM/DORM+/AdaHedgeD 전체 알고리즘과 가정을 충족하는지 증명하지 않았다.

[R3] online conformal optimization의 시간 평균 coverage와 조건부 quantile 가정 아래의 시점별 결과는 구분해야 한다. 이번 v5는 actual-mixture loss의 objective alignment를 분리하기 위해 outer calibration을 추가하지 않았다. 따라서 coverage theorem이 새로 생긴 것으로 해석하지 않는다.

실행으로 확인할 기여는 같은 전문가·같은 posterior·같은 데이터에서 objective alignment 자체가 어느 조건에 효과가 있는지를 분리하고, 발행 동결, signed replacement와 two-tail 표현을 함께 검증한 점이다. 이를 최초 알고리즘 또는 광범위한 통계적 보장으로 부르지 않는다.

## 11. 남겨 둔 작업

| 항목 | 상태와 이유 |
| --- | --- |
| 실제 혼합 gradient와 signed replacement | 구현, 실험, 검사 완료 |
| prior/one/joint 정보량 대조 | 같은 데이터와 posterior family로 실행 |
| 직접 two-tail 확률 학습 | 미실행. 이번에는 기존 posterior를 공유해 objective 효과를 분리 |
| gradient hull projection | 미실행. coherent posterior는 이미 feasible일 수 있어 개선을 가정하지 않음 |
| 양방향 또는 tail별 outer calibration | 미실행. 비선형 후처리의 gradient 계약을 별도 분석해야 함 |
| 새로운 delayed regret 및 coverage theorem | 미증명 |
| 외부 건물·실제 release archive | 미확보. 한 가구 holdout과 합성 release 한계를 유지 |

## 12. 검증 기록

'''
    text += f"최종 결과는 {summary['rows']:,} method-condition-seed 행이다. 단일 실행의 측정 시간은 {summary['elapsed_seconds']:.3f}초이며 다른 머신의 속도를 보장하지 않는다.\n\n"
    text += table(pd.DataFrame([dict(check=k, maximum=v) for k, v in summary['checks'].items()]), digits=12)
    text += r'''

검사는 gradient의 tangent finite difference, kink의 subgradient inequality, Gaussian 적분과 두-tail 식 일치, support 경계, 발행 copy/immutability, signed 원장의 멱등성, 미래 label 및 미도착 release에 대한 비의존성, v4와 동일한 전문가 pool 및 score baseline, duplicate release의 추가 정보 부재를 포함한다. 최초 reference-test 설정 누락과 support roundoff 오류는 final seed 실행 전 개발 단계에서 수정했고 원본을 보존했다.

별도 새 디렉터리 재실행의 CSV SHA-256 대조는 상위 verification/twinresolve_reproduction.json을 따른다. 재실행은 재현성을 검사하며 새로운 통계적 표본이 아니다. 원시 source, protocol과 execution lock, first-seed 발행·가중치·event trace를 함께 제공한다.

## 참고 문헌

R1. Zaffran et al. (2022), Adaptive Conformal Predictions for Time Series, ICML. [논문](https://proceedings.mlr.press/v162/zaffran22a.html). Gradient trick은 PDF의 Section 4와 Algorithm 1에서 직접 확인했다.

R2. Flaspohler et al. (2021), Online Learning with Optimism and Delay, ICML. [논문](https://proceedings.mlr.press/v139/flaspohler21a.html). ODFTRL과 missing subgradient hint는 Section 2, 3, 6에서 직접 확인했다.

R3. Areces et al. (2025), Online Conformal Prediction via Online Optimization, ICML. [논문](https://proceedings.mlr.press/v267/areces25a.html). 공식 abstract의 보장 범위를 확인했다.

R4. Candanedo (2017), Appliances Energy Prediction, UCI. [데이터 DOI](https://doi.org/10.24432/C5VC8G). 원본 attribution, CC BY 4.0, checksum과 가공 한계는 보존된 data/README.md 및 data/source_manifest.json을 따른다.
'''
    args.report.resolve().write_text(text)


if __name__ == '__main__':
    main()
