"""Write the Twin v6 analytical note from frozen result tables, without rendering."""
from pathlib import Path
import json, math
import pandas as pd

HERE=Path(__file__).resolve().parent

def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):return [clean(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x):return None
    return x

def table(frame):
    def val(x):
        if isinstance(x,float):return '' if not math.isfinite(x) else f'{x:.6f}'
        return str(x).replace('|','/')
    return '\n'.join(['| '+' | '.join(frame.columns)+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+['| '+' | '.join(val(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])

p=HERE/'results';q=pd.read_csv(p/'paired_comparisons.csv');r=pd.read_csv(p/'per_seed.csv');c=pd.read_csv(p/'common_reference_tail_diagnostics.csv')
sel=q[(q.metric=='mean_interval_score')&(q.eta==1)&(q.candidate=='gradient_geometry_eta1p0')&q.control.isin(['gradient_gaussian_eta1p0','gradient_brier_eta1p0','fixed_support','mix_uniform'])]
common=c[c.eta==1].groupby(['track','stage','calibrator'])[['common_tangent_mse','common_tail_mse']].mean().reset_index()
work=r[r.method.isin(['gradient_gaussian_eta1p0','gradient_brier_eta1p0','gradient_geometry_eta1p0'])].groupby(['track','method'])[['tail_fit_calls','tail_training_rows','tail_optimizer_iterations','tail_function_evaluations','final_labels_used']].mean().reset_index()
primary=q[q.primary_family]
findings={'primary_comparisons':len(primary),'holm_improved':int(((primary.p_holm_primary_30<.05)&(primary.mean_difference<0)).sum()),'holm_worse':int(((primary.p_holm_primary_30<.05)&(primary.mean_difference>0)).sum()),'holm_unresolved':int((primary.p_holm_primary_30>=.05).sum()),'gaussian_mean_worse_cells':int((primary[primary.control=='gradient_gaussian_eta1p0'].mean_difference>0).sum()),'per_condition_comparisons':sel.to_dict('records'),'common_reference_means_equal_weight_across_prespecified_scenarios':common.to_dict('records'),'work_means_equal_weight_across_prespecified_scenarios':work.to_dict('records')}
(HERE/'KEY_FINDINGS.json').write_text(json.dumps(clean(findings),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
summary=json.loads((p/'summary.json').read_text())
report=r'''# TwinResolve v6 방법론과 초기 실험

기준일: 2026-11-24. v5의 발행 구간, 전문가, posterior, 점수 정규화와 지연 원장은 그대로 두고, 아직 도착하지 않은 정답의 두 tail 확률을 직접 학습하는 방법만 추가했다. 목적함수에 맞는 hint 학습이 실제 interval score를 개선하는지 검증한 초기 실험이다.

## 1. 판단

Geometry 학습을 Gaussian 기준법의 대체 방법으로 채택할 근거를 얻지 못했다. 사전 주비교 30개를 Holm 보정한 결과 이득 2개, 손해 0개, 미확정 28개였다. 이득 2개는 모두 UCI에서 두-tail 제곱손실 학습보다 아주 조금 좋아진 경우다. Gaussian 대비 유의한 개선은 없고, 15개 조건 중 14개에서 평균 score가 조금 높았다. 미확정은 동등성 입증을 뜻하지 않는다.

UCI의 같은 발행 임계값을 놓고 보면 직접 학습한 tail의 gradient 오차는 줄었다. 그러나 그 결과가 발행 정책의 interval score 개선으로 이어지지 않았다. 현재 구현은 수학적으로 비교 가능한 ablation을 제공하지만 성능 기여는 확인하지 못한 상태다. 기존 Gaussian, fixed, uniform과 전문가를 유지한다.

## 2. 이번에 바꾼 것과 보존한 것

세 개의 상호 배타적 범주를 사용한다. lower는 y<L, middle은 L≤y≤U, upper는 y>U다. 기존 Gaussian posterior의 범주 확률을 기준으로 lower와 upper logit에 각각 선형 보정항을 더하고 middle 보정은 0으로 둔다. 총 7개 feature와 14개 계수를 사용하는 동일 모델을 두 손실로 학습한다.

Feature는 intercept, clipped lower z, clipped upper z, clipped log sigma, 지지집합 존재, lower가 지지집합 경계인지, sigma로 나눈 구간 폭이다. 알려진 비음수 지지집합의 불가능한 lower tail은 정확히 0으로 고정한다. 나머지 범주는 1e−9 floor를 거쳐 logit으로 변환한다. 세 확률의 합은 항상 1이고 두 tail 합은 1을 넘지 않는다.

Brier라는 코드 이름은 두 Bernoulli tail의 제곱손실 합을 가리킨다. middle까지 세 범주를 모두 합산한 multiclass Brier와는 다른 목적함수다. 두 tail이 세 범주 확률을 결정하므로 둘 다 정확할 때 일관된 세 범주 예측이 된다.

다음 항목은 v5와 같다.

- fixed_support, shared_wait_support, shared_replace_support, tail_replace_support, tail_both_support, tail_both_half_support의 여섯 전문가.
- lag2, lag8의 모의 release와 lag24의 최종 label.
- 기존 Gaussian posterior의 window800, refit24.
- calibration에서만 정한 score scale과 alpha0.2.
- 이미 발행한 구간을 고정하는 원장, release를 더해 중복 계산하지 않는 signed replacement.
- score learner, matured-only gradient, Gaussian gradient, fixed와 uniform 기준법.

직접 tail 학습은 별도의 source 사전학습을 받지 않는다. 현재 스트림에서 성숙한 label이 64개 이상일 때만 시작하며 window800, refit128, ridge.02, 최대40 iteration을 고정했다. eta1은 주비교, eta.25는 사전 민감도 분석이다. 최종 성능을 보고 eta를 선택하지 않았다.

## 3. Geometry 목적함수의 정확한 의미

Interval score를

Sα(L,U;y)=(U−L)+(2/α)(L−y)1{y<L}+(2/α)(y−U)1{y>U}

로 두고, 발행 당시 전문가 k의 양 끝점을 Lk, Uk라고 하자. 같은 발행 mixture의 tail label z=(1{y<L},1{y>U})에 대한 전문가 weight gradient는

gk(z)=(Uk−Lk)+(2/α)Lk zlower−(2/α)Uk zupper

다. J의 k행을 (2/α)(Lk,−Uk), P=I−11ᵀ/K, calibration score scale을 s라고 두면

M=JᵀPJ/(K s²)

이며 정확히

||P[g(q)−g(z)]||²/(K s²)=(q−z)ᵀM(q−z)

가 성립한다. 공통 상수 방향을 제외한 전문가 gradient 오차에 맞춰 두 tail 오차를 평가하는 것이다. 이 항등식은 유한차분 검사와 독립적인 행렬 계산으로 확인했다.

실제 학습은 수치 안정성을 위해 minibatch가 아닌 전체 현재 window에서 M의 평균 trace를 2로 정규화한 다음 .02의 identity 항을 섞는다. 즉 사용한 행렬은 .98×2M/mean(trace(M))+.02I다. 평균 trace가 1e−12 이하이면 I를 사용한다. 따라서 구현 전체를 원래 M과 정확히 같은 무정규화 목적함수라고 부르지 않는다. Ridge.02도 추가한다.

Softmax를 통과한 제곱손실은 계수에 대해 전역 볼록이라는 보장이 없다. L-BFGS-B의 유한한 해가 시작점보다 목적함수를 높이지 않았을 때만 받아들이며, 전역 최적해나 regret 정리를 주장하지 않는다. Gradient hint 정확도와 정책의 cumulative loss 사이에는 실제 weight 반응, 전문가 간 차이, 학습률, 시점별 오류 구조가 추가로 작용한다.

## 4. 정보 누수와 비교 조건

Brier와 geometry는 eta마다 같은 Gaussian-reference 발행 임계값, 당시 feature, 당시 M, 성숙 후 tail label을 공유한다. 손실 선택이 학습 자료 선택까지 바꾸는 혼란을 막기 위한 대조다. 각 후보 정책은 예측할 때 자기 발행 임계값에서 모델을 적용한다. 이 차이 때문에 common-reference 진단과 실제 정책 진단을 별도 CSV로 기록했다.

Label은 lag24가 지난 뒤에만 학습 bank에 들어간다. Feature와 M은 원래 hint 발행 시점에 복사해 두며, 나중에 y를 보고 다시 만들지 않는다. 아직 오지 않은 두 번째 release와 미래 y를 바꿨을 때 앞선 발행 결과가 바뀌지 않는 검사도 통과했다. 평가를 위해 마지막 pending target을 읽는 drain은 모든 발행이 끝난 뒤 이뤄지며 이후 예측을 만들지 않는다.

기준법과 직접 학습법이 보는 실제 target label 수는 같다. 직접 학습법은 추가 label을 구매하지 않지만 optimizer 연산을 추가로 사용한다. tail_training_rows는 반복 fit에서 처리한 row 사용량이지 새로운 독립 target 수가 아니다.

## 5. 데이터와 반복 단위

Fresh seed는 13103, 13159, 13211, 13267, 13321, 13373, 13433, 13489다. Debug9913103은 최종 분석에서 제외했다. Debug는 스트림160, tail refit32, minimum20의 별도 실행 조건이므로 최종 프로토콜과 동일한 full run으로 취급하지 않는다.

세 track은 합성 동역학1600 target, 합성 비음수1000 target, 기존 UCI household980 target이다. 각 track에 independent, correlated, duplicate, uninformative, release_bias_shift의 다섯 모의 release 조건을 적용했다. 17개 방법×15조건×8seed로 주 결과2040행을 만들었다.

UCI target은 이전 버전에서 사용한 같은 한 가구 holdout이다. 여덟 seed는 새로운 가구8채가 아니라 같은 target에 붙인 모의 release 난수 반복이다. 이 결과의 불확실성은 해당 고정 holdout과 구현에 조건부다. 실제 release vintage, 새로운 건물, 새로운 계절을 확보한 외부 검증은 수행하지 않았다. 데이터 출처는 [UCI Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)이다.

## 6. 사전 주비교 30개 전체

아래 후보는 모두 geometry eta1이다. 평균 차이는 후보−대조군이며 score는 낮을수록 좋다. t95는 조건별8seed paired-t 구간으로 보정되지 않은 기술적 구간이고, Holm p는 사전30개 주비교 안에서 보정했다. 두 표시는 서로 다른 판단을 제공한다. 서로 다른 데이터의 단위를 합산하지 않는다. 합성은 normalized energy, UCI는 Wh다.

'''
cols=['track','scenario','control','candidate_mean','control_mean','relative_change_percent','t95_lower','t95_upper','p_holm_primary_30']
report+=table(primary[cols])
report+=r'''

UCI independent에서 geometry는1242.159559Wh, Brier는1242.189892Wh다. 차이는−.030333Wh, 변화율−.002442%, Holm p=.010456이다. UCI uninformative의 Brier 대비 변화율은−.005321%, Holm p=.002390이다. 통계적으로 검출된 작은 차이이며 실제 운영에 의미 있는 개선이라고 단정하지 않는다.

Gaussian 대비 UCI independent 차이는+.002351Wh, t95[−.017825,.022528], Holm p=1이다. 같은 조건의 fixed_support는1236.348766Wh여서 geometry가+.469996% 나쁘다. 이 fixed 비교는 주30개 family 밖의 탐색적 대비이며, 정확한 unadjusted 구간과 다른 모든 baseline 비교는 paired_comparisons.csv에 있다.

합성 비음수 independent에서도 fixed보다 geometry의 score가 낮지만 uniform3.264314보다 geometry3.266253이 높다. 약한 기준법 하나에 대한 승리를 새 tail 학습의 효과로 바꾸어 해석하지 않는다.

## 7. Hint 오차와 실제 score가 다른 결과

아래는 eta1의 동일 Gaussian-reference 임계값에서 얻은 수치다. 고정된 다섯 scenario를 동일 가중으로 요약했으며 40개의 독립 seed로 합쳐 검정하지 않았다. Stage0은 최초 prior, stage1·2는 release가 각각 도착한 뒤다. common_tangent_mse는 정규화하고 평균을 제거한 gradient 제곱오차, common_tail_mse는 두 tail 제곱오차의 평균이다.

'''
report+=table(common)
report+=r'''

UCI stage2의 gradient 오차는 Gaussian.010907에서 geometry.008498로 감소했다. 같은 reference 결정에서 더 정확한 hint를 만들 수 있음을 보여 준다. 실제 policy score의 Gaussian 대비 이득은 확인되지 않았다. 이 두 결과를 함께 보존해야 추가 복잡도의 가치와 목적함수의 연결을 과장하지 않는다.

## 8. 실제 계산량

아래는 eta1, 다섯 scenario와8seed의 평균이다. Direct 모델의 data bank와 fit schedule은 같지만 실제 optimizer iteration 수는 다르다. 동일 iteration 상한이 동일 wall time을 뜻하지 않는다. 이 표를 실시간 latency 측정으로 해석하지 않는다.

'''
report+=table(work)
report+=f'''

전체 실행에서 tail fit은 {summary['tail_fit_calls']:,}회였고 모두 목적함수 비증가 조건을 만족해 채택됐다. 최대 iteration에 도달한 fit은 {summary['max_iteration_fits']}회다. 본실험 wall time은 {summary['elapsed_seconds']:.2f}초이며 여러 프로젝트가 병렬로 실행되는 공유 환경의 관측값이다. 방법별 전용 성능 benchmark가 아니다.

## 9. 구현 검증과 재현

15개 불변량 검사를 통과했다. Geometry 항등식, analytic gradient의 유한차분, 확률 정합성, 불가능한 lower tail0, 동일 전문가의 zero geometry, label maturity, frozen copy, 미래 정보 차단, v5 기준 출력 일치, signed ledger, Jensen, 지지집합을 포함한다. v5 기준법의 출력 일치는 별도 짧은 스트림에서1e−13 허용오차로 확인했다.

본실험의 최대 ledger 오차는 {summary['checks']['ledger_error']:.3g}, drain 후 {summary['checks']['drained_ledger_error']:.3g}, policy 원장 오차는 {summary['checks']['policy_ledger_error']:.3g}였다. 발행 구간 재구성 오차와 지지집합 위반은0이다. 이 검사는 구현 계약을 확인하며 statistical coverage 보장은 아니다.

별도 프로세스의 같은 seed 재현 결과는 REPRODUCTION.json에서 파일별 SHA256으로 확인한다. 재현 실행은 통계 표본 수를 늘리지 않는다. 프로토콜·실행 코드5파일과 의존6파일의 사전 해시는 protocol_lock.json에 있다.

## 10. 선행연구와 기여 범위

[Zaffran et al., Adaptive Conformal Predictions for Time Series, ICML2022](https://proceedings.mlr.press/v162/zaffran22a.html)은 ACI 기반 온라인 전문가 결합을 제안했다. 따라서 adaptive interval aggregation 자체를 새 기여라고 주장하지 않는다. 이번 실험은 이미 발행한 혼합 구간의 두 tail hint를 어떤 손실로 학습할지 비교한다.

[Flaspohler et al., Online Learning with Optimism and Delay, ICML2021](https://proceedings.mlr.press/v139/flaspohler21a.html)은 지연 피드백과 optimistic hint의 연결 및 regret 분석을 제공한다. 이 선행연구는 hint를 학습하는 동기이며, 그 정리가 본 실험의 softmax correction, 대체 원장, 학습률에 자동 적용된다는 근거는 아니다.

현재 검증된 차별점은 지지집합과 세 범주 확률 정합성을 유지하고, 동일한 원래 발행 결정에서 학습 data bank를 맞춘 뒤 전문가 gradient geometry에 맞는 두-tail 손실을 비교하는 재현 가능한 설계다. 별도 novelty 검토와 이론 결과 없이 최초 알고리즘이나 확정된 연구 기여라고 부르지 않는다.

## 11. 다음 실험의 판단 기준

현재 Gaussian과 strong fixed baseline을 보존한다. 더 복잡한 tail 모델을 바로 늘리기 전에 현재 자료에서 정책이 얻을 수 있는 이득을 분리해야 한다. 평가 전용의 true conditional tail을 같은 발행·원장에 공급하는 통제 실험, 전문가 다양성의 크기, common-bank와 own-policy 적용 사이 차이를 각각 조사하는 것이 후속 후보이다. 이 후보들은 이번에 실행한 결과가 아니다.

기존 UCI holdout을 다시 튜닝하는 대신 실제 release vintage와 새로운 가구를 확보해야 외부 타당성을 평가할 수 있다. 이번 단계에서는 geometry 학습을 성능 개선으로 승격하지 않고, 목적함수 정렬의 구현 및 부정 결과를 보존한다.
'''
(HERE/'METHODS_RESULTS.md').write_text(report)
print('Wrote Twin evidence note and numerical findings without rendering.')
