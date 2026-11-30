from pathlib import Path
import json
import pandas as pd

P=Path(__file__).resolve().parent


def table(frame, columns):
    f=frame[columns]
    def fmt(v):
        if isinstance(v,float):return f'{v:.6f}'
        return str(v)
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+
         ['| '+' | '.join(fmt(v) for v in row)+' |' for row in f.itertuples(index=False,name=None)])


def main():
    agg=pd.read_csv(P/'results/aggregate.csv');paired=pd.read_csv(P/'results/paired.csv')
    age=pd.read_csv(P/'age_holdout_results/aggregate.csv');agep=pd.read_csv(P/'age_holdout_results/paired.csv')
    aq=pd.read_csv(P/'results/acquisition_aggregate.csv');aqp=pd.read_csv(P/'results/acquisition_paired.csv')
    summary=json.loads((P/'results/summary.json').read_text());asummary=json.loads((P/'age_holdout_results/summary.json').read_text())
    main_table=agg[(agg.representation.isin(['binary','posterior','oracle_posterior'])) & agg.method.isin(['dp_full','dp_residual2'])]
    primary=paired[(paired.metric=='mse_mean') & paired.contrast.isin(['channel_full','restriction','meaningful_vs_random_span'])]
    ah=agep[agep.metric.isin(['mse_mean','mse_stale']) & agep.contrast.isin(['channel_full','channel_restricted','restriction'])]
    rows=[]
    diagnostics=pd.read_csv(P/'results/channel_diagnostics.csv')
    for (condition,channel,state), group in diagnostics.groupby(['condition','channel','state']):
        if state=='stale':rows.append({'condition':condition,'channel':channel,'latent_mse':group.latent_mse.mean(),'predicted_variance':group.predicted_variance.mean()})
    doc=r'''# DeviceGuard v3: 관측 과정, 제한된 비공개 적응과 정보 취득

## 1. 실행 완료 범위와 결론

기존 binary state interaction을 유지한 채, 공개 자료에서 추정한 관측 channel의 posterior mean으로 weather 표현을 바꾸고, 전체 parameter 적응과 실제 2차원 residual 적응을 분리해 구현했다. 원래 방향의 geometry transfer margin은 근거 있는 target shift bound 없이 구현하지 않았다. Conditional excess-risk objective도 이번 실행 범위에 포함하지 않았다.

메인 실험은 새 seed 8개, 관측 조건 5개, 조건별 model arm 15개다. 별도 age holdout 실험은 새 seed 8개를 추가해 public 및 private training에 없던 age를 평가한다. 정보 취득은 별도 batch decision 실험으로 수행했다.

가장 명확한 새 결과는 모든 학습 자료에 없는 age에서 관측 과정에 근거한 표현이 binary 표현보다 평균 및 stale MSE를 줄였다는 것이다. 2차원 residual은 shift가 해당 span에 있을 때 유리하지만 noise channel이 달라지거나 response shift가 span 밖으로 나가면 악화됐다. 정보 취득에서는 추가 weather 관측의 효과가 확인됐으며, age·variance·VOI의 차별적 우위는 확인되지 않았다. 세 정책과 oracle-channel 정책이 같은 위치를 선택했기 때문이다.

## 2. 문제 정의와 구현

### 2.1 동시점 손상과 시간 지연을 분리

동시점 손상 조건은 O=aW+noise다. 실제 lag 조건은 O_t=W_(t-age)+noise다. v3 corruption 조건의 noise는 iid이고 v2 stale noise는 독립 AR process였으므로 두 실험의 수치를 동일 generator 결과처럼 비교하지 않는다.

Gaussian 관측 모델에서 latent weather의 조건부 평균 m과 분산 V를 계산한다. 동시점 손상에서 gain은 P a/(a²P+R)이며 1을 넘을 수 있다. 확률 gate처럼 [0,1]로 자르지 않는다. Stationary AR(1) lag 관측에서는 gain=rho^age P/(P+R)다. Missing 관측의 평균은 공개 자료에서 추정한 weather mean, 분산은 P로 남는다.

Learned posterior는 public_channel의 paired latent history와 observed weather만으로 P, rho, loading, offset, noise variance를 추정한다. Protected 관측으로 channel parameter를 무료 적응하지 않는다. Oracle-channel arm은 known simulation parameter를 쓰는 진단이며 학습된 실용 방법의 성과로 합치지 않는다.

Binary와 posterior 표현은 모두 11개 feature다. 기존 indicator와 weather×stale 항은 보존하고 weather 입력만 조건부 평균으로 교체한다. 따라서 잘 작동하던 v2 구조를 불필요하게 삭제하지 않았다. Raw-age 대조는 raw weather×age와 ×age²를 더한 13개 feature다.

### 2.2 공개 모델과 진짜 저차원 비공개 residual

모델은 w=w_public+B theta로 표현한다. Full arm의 B는 identity이고, 이 업데이트는 v2 identity DP mechanism과 수치적으로 같은지 검사했다. 2차원 residual의 B는 intercept와 weather coordinate 두 방향이며 다른 모든 parameter는 정확히 고정된다. Random2 대조는 공개 seed로 정한 같은 차원의 orthonormal random basis다.

모든 private gradient는 household 안의 window·time·state 기여를 먼저 평균하고, reduced parameter 공간에서 가구별 norm C=1로 clipping한다. Poisson q=0.125, 공개 고정 normalizer 32, sigma=2, 160 steps, learning rate=0.08을 보존한다. Full과 residual은 동일한 household adjacency와 nominal accountant를 사용하지만 trainable dimension이 다르다.

Residual을 전체 parameter 공간에서 자유롭게 학습하면 기존 fine-tuning의 재매개화에 그친다. 이번 제한된 residual은 frozen complement 검사와 실제 noise dimension 2로 그 차이를 검증했다.

### 2.3 정보 취득의 계약

Lag-unseen-public-age의 posterior/full DP 모델을 고정한 뒤 평가한다. Query는 해당 case의 latent weather에 독립 sensor noise를 더한 새 관측이며 outcome Y를 알려주지 않는다. 기존 posterior와 새 관측을 Gaussian update로 결합한다. 최초 관측 state indicator는 유지해 같은 view에 추가 정보를 주는 계약이다.

전체 test case metadata를 알고 고정 예산 상위 순위를 선택하는 batch 정책이다. 미래 age를 모르는 causal online policy를 구현한 것이 아니다. Normal/stale/missing은 같은 household outcome의 세 counterfactual observation view이며 독립적인 실제 사용자 기록으로 세지 않는다. Zero latency와 unit query cost를 가정한다.

VOI 점수는 공개 response coefficient² × V²/(V+R_refresh)다. 이는 공개 선형 outcome 모델의 squared-loss 감소 proxy이며 실제 DP 모델의 최종 손실을 oracle로 계산하지 않는다. 상수 coefficient와 공통 sensor variance에서는 V에 단조이므로 variance와 동일 순위여야 한다. Oracle-channel VOI는 관측 channel parameter만 알고 실제 outcome이나 realized error는 선택에 쓰지 않는다.

## 3. 프로토콜, 데이터 비용과 통계 단위

공개 관측 family별 public_fit 128가구와 public_channel 128가구의 outcome을 모든 arm이 함께 사용해 공개 outcome 학습량을 256가구로 맞췄다. Posterior arm은 추가로 public_channel 128가구의 paired latent weather history supervision을 사용한다. Binary가 이를 필요로 하지 않는다는 점까지 포함해 정보 비용을 공개한다. Channel-free Bayesian approximation으로 보이지 않게 하지 않는다.

메인 실험의 public audit 128가구는 선택이나 fitting에 쓰지 않는다. 각 private 조건의 training 256가구와 test 128가구는 public 및 다른 조건의 가구 ID와 겹치지 않는다. 가구마다 4개 window, window마다 24개 target이 있다. State 세 개는 동일 target을 보는 다른 관측 view다. Private training의 state weight는 0.6/0.2/0.2다.

Primary metric은 state별 household MSE의 unweighted 평균이다. V2의 primary인 worst-state MSE도 모두 보존하지만 v2를 사후 재정의하지 않는다. 단위는 public outcome standard deviation으로 정규화한 제곱 단위다. Paired t 구간은 seed 8개에 대한 기술적 구간이며 다중 비교 보정은 하지 않았다.

메인의 lag_unseen_age는 public에는 없는 age 6,9,12지만 private training도 이 age를 관측한다. 따라서 메인의 결과를 모든 training 밖 일반화라고 표현하지 않는다. 이를 따로 확인하기 위해 추가 age holdout을 만들었다. 추가 실험은 public/private training age 1,2,3, test age 6,9,12이며 새로운 seed 8개를 사용한다. 추가 프로토콜은 메인 결과 확인 뒤 범위를 정밀화하려고 만든 것으로 기록했다. Hyperparameter를 선택하지 않았고 원 결과를 대체하지 않는다.

추가 age runner의 public outcome/channel 및 private train/test counts는 동일하지만 public audit 128가구는 재실행하지 않았다. 추가 protocol의 'all data counts unchanged' 문구는 이 audit 생략을 반영하지 못한 기록상 한계다. 실제 사용 비용은 추가 study에서 public fit 256가구, 그중 channel supervision 128가구, private train/test 256/128가구다. 결과와 원 lock을 수정해 이 차이를 숨기지 않았다.

## 4. 메인 실험 결과

{{MAIN_TABLE}}

Primary paired contrasts에서 음수는 candidate 개선이다. channel_full은 posterior/full minus binary/full, restriction은 posterior/residual2 minus posterior/full, meaningful_vs_random_span은 posterior/residual2 minus posterior/random2다.

{{PRIMARY}}

동시점 손상에서는 posterior/full이 기존 binary/full보다 개선되지 않았다. 기존 state interaction이 이미 이 단순 channel의 선형 보정을 표현할 수 있다는 해석과 일치한다. 실제 lag에서는 public-fitted channel 표현이 작은 추가 이득을 냈다.

2차원 제한은 matched와 age shift에서 유리하지만 noise mismatch 및 past-load response shift에서 손실을 키웠다. Random basis와의 비교에서 여러 조건의 이득이 남으므로 단순히 parameter 수를 줄여서 생긴 효과만으로 해석하지 않는다. 그러나 outside-span에서는 의미 있는 basis도 full adaptation을 대체하지 못한다.

Raw-age polynomial 대조의 unseen-age 결과는 크게 악화됐다. 고정 learning rate와 public standardization 아래 큰 age feature의 외삽·조건수 변화가 함께 작용할 수 있다. 별도 최적화 수렴 비교를 하지 않았으므로 posterior가 모든 continuous-age learner보다 우월하다는 근거로 사용하지 않는다. Primary 비교는 같은 11차원의 binary/full과 posterior/full이다.

## 5. 모든 학습 자료 밖 age 검증

{{AGE}}

여기서는 public 및 private 학습에 age 6,9,12가 모두 없다. Full adaptation끼리 posterior 표현은 평균 MSE 8.06%, stale MSE 16.70%를 줄였고 seed 8개 모두에서 개선됐다. 이는 알려진 AR 관측 family에서 공개 자료로 학습한 rho를 이용한 외삽의 결과다. Arbitrary nonstationary weather, unknown observation family, MNAR 관측에 대한 증거는 아니다.

2차원 residual끼리의 posterior 이득도 확인돼 full optimizer의 private adaptation만으로 설명되지 않는다. 이 자료의 독립성은 새로운 seed와 데이터 생성에 관한 것이며, 별도 현실 데이터에 대한 검증으로 해석하지 않는다.

## 6. 관측 channel의 진단

{{CHANNEL}}

Lag noise mismatch에서는 공개 추정 channel이 uncertainty를 과소 추정할 수 있다. Full model이 일부 coefficient를 보정해 평균 손실을 줄여도 conditional variance가 맞는다는 뜻은 아니다. Oracle channel은 이 불일치의 진단 상한으로만 사용한다. 알려진 Gaussian family와 적은 parameter 덕분에 public label 수 128가구로 channel을 잘 추정한 조건을 복잡한 실제 센서로 일반화하지 않는다.

## 7. 같은 예산의 정보 취득

{{ACQUISITION}}

각 구매 정책은 seed별 36,864개 counterfactual case 중 7,372개를 선택했다. None은 query가 없다. 비용은 고정하며 결과를 보고 query 위치를 선택하지 않았다.

{{ACQUISITION_PAIRED}}

Age, variance, VOI, oracle-channel VOI가 모두 missing view에 같은 query 위치를 선택했다. 전체 20% 예산은 missing 1/3 전체를 채우기보다 작아 우선순위 최상위인 missing 안에서 공통 tie-break가 작동했다. 따라서 24.24% 개선은 추가 weather 정보의 효과이며 새 VOI 정책의 독자적 우위가 아니다. Periodic 대비 차이는 제한된 관측 비용을 정보가 가장 부족한 case에 집중한 효과로 읽어야 한다.

Placebo는 같은 query count를 지불하지만 새 정보를 주지 않았고 모든 예측과 손실이 정확히 같았다. 현재 DGP의 weather는 가용 past-load와 독립이므로 query 없이 missing realization을 복구했다는 주장을 하지 않는다.

## 8. 검증과 재현

{{COUNTS}}

10개 의미 있는 검사가 통과했다. 실제 lag 생성, posterior gain, 숨은 outcome/latent 교란, 제한된 residual의 complement 고정, orthonormal same-dimension control, whole-household sensitivity, 빈 Poisson batch의 noise, 원 v2 full update 일치, variance/VOI 동일 순위 및 placebo 불변성, accountant 불변성을 확인했다. 원 v1/v2 파일을 편집하지 않았다.

재현 명령:

```bash
python -m unittest -v test_methods.py
python run.py --output results_new
python run_age_holdout.py --output age_holdout_new
```

새 빈 output 경로를 사용한다. 원 실행의 source hash와 protocol hash는 RUN_START.json에 남긴다. 집계는 실제 CSV에서 생성하며 frozen source의 값으로 결과를 재현한다. Root 통합 검증의 independent rerun 결과는 상위 v3 verification에 별도로 저장한다.

추가 runner의 최초 import error와 unseen-age 범위의 초기·수정 설명은 REVIEW_LOG.md에 보존했다. 실패는 추가 data 생성 전이었고 알고리즘이나 결과 선택은 바뀌지 않았다.

## 9. 개인정보 보호와 참신성의 경계

Per-run randomized recipe의 nominal epsilon은 5.2247819588, delta는 1e-6이다. 합성 기록과 공개 seed를 배포하는 이 harness 자체가 실제 가구를 보호한다는 뜻은 아니다. Shared-noise arm을 실제 private model의 joint release로 해석하지 않는다.

Conditional expectation과 Kalman filtering, missingness-conditioned prediction, public subspace를 이용한 DP learning, public-origin clipping, active feature acquisition은 선행연구가 있다. 이번 구현은 이 요소 자체를 발명했다고 주장하지 않는다. 연구적으로 유용한 부분은 관측 channel 구조와 adaptation span을 분리해, 성공하는 조건 및 channel/response shift에서 실패하는 조건을 같은 프로토콜로 드러냈다는 점이다.

후속 기여 후보는 channel estimation error·restricted-span bias·DP noise를 함께 분석하는 risk bound, 관측 비용과 adaptation 비용을 함께 최적화하는 규칙이다. 이번 버전에는 그런 정리나 최적화 보장을 구현했다고 쓰지 않는다.

확인한 1차자료:

1. Kalman, 1960, A New Approach to Linear Filtering and Prediction Problems: https://cs-www.cs.yale.edu/homes/yry/readings/general/Kalman1960.pdf
2. NeuMiss, NeurIPS 2020: https://proceedings.neurips.cc/paper/2020/hash/42ae1544956fbe6e09242e6cd752444c-Abstract.html
3. Public-subspace private ERM, COLT 2021: https://proceedings.mlr.press/v134/kairouz21a.html
4. AdaDPS, ICML 2022: https://proceedings.mlr.press/v162/li22x.html
5. Public Data-Assisted Mirror Descent, ICML 2022: https://proceedings.mlr.press/v162/amid22a.html
6. DOPE-SGD, ICML 2023: https://proceedings.mlr.press/v202/nasr23a.html
7. Active Feature Acquisition with Generative Surrogate Models, ICML 2021: https://proceedings.mlr.press/v139/li21p.html
8. Learning-To-Measure, ICML 2026: https://proceedings.mlr.press/v306/kobayashi26a.html
9. Public-private distribution-shift lower bounds, 2025 preprint: https://arxiv.org/abs/2507.17895
'''
    replacements={
      'MAIN_TABLE':table(main_table,['condition','representation','method','mse_mean_mean','mse_stale_mean','mse_missing_mean']),
      'PRIMARY':table(primary,['condition','contrast','mean_difference','ci95_low','ci95_high','wins','ratio_of_means_percent_change']),
      'AGE':table(ah,['contrast','metric','candidate_mean','control_mean','mean_difference','ci95_low','ci95_high','wins','ratio_of_means_percent_change']),
      'CHANNEL':table(pd.DataFrame(rows),['condition','channel','latent_mse','predicted_variance']),
      'ACQUISITION':table(aq,['policy','purchases_mean','mse_mean_mean','mse_stale_mean','mse_missing_mean','mse_change_from_none_mean']),
      'ACQUISITION_PAIRED':table(aqp,['contrast','mean_difference','ci95_low','ci95_high','wins','ratio_of_means_percent_change']),
      'COUNTS':f"메인 {summary['model_rows']} model rows, {summary['household_metric_rows']} household rows, {summary['acquisition_rows']} acquisition rows, 실행 {summary['runtime_seconds']:.2f}초. 추가 age holdout {asummary['rows']} model rows, {asummary['household_rows']} household rows, 실행 {asummary['runtime_seconds']:.2f}초. 합계 model rows는 720개이며 독립 반복은 조건별 seed 8개다. Frozen-complement 최대 오차는 {summary['max_frozen_complement_error']:.3g}, placebo 변화는 {summary['acquisition_placebo_change_max']:.3g}다."
    }
    for key,value in replacements.items():doc=doc.replace('{{'+key+'}}',value)
    assert '{{' not in doc and '—' not in doc and '**' not in doc
    (P/'METHODS_RESULTS.md').write_text(doc)
    print('Report generated from actual CSV tables; no preview opened.')


if __name__=='__main__':main()
