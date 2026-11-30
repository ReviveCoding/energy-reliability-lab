# MarketForge v11 구현 및 평가

## 판정

개발 단계에서 선택한 median3 잔차 보정과 입력별 혼합 후보는 동결된 기존 전체 gate 기준선 대비 MAE를 1.872879% 줄였다. 새 최종 계산 시드16개에서 모두 개선했으며, 사전 .5% 실용 향상과 fold/state 손해 제한을 통과했다. 해당 자료와 비용 조건 아래 연구 후보를 채택할 수 있다. 실제 서비스에 배포한 결과는 아니다.

개선의 근거는 기존 일곱 방향을 넘어서는 native-MAE 잔차 후보다. 입력별 라우터의 독립적인 추가 이득은 확인되지 않았다. 입력 라우터는 state 상수 혼합보다 평균 .015332% 나빴고 t 검정 Holm p=.164192였다. State 혼합도 global 상수보다 .001213% 나빴다. 최종 결과를 보고 더 좋아 보이는 global arm으로 선택을 바꾸지 않았다.

## 구현과 정보 순서

원래 51,200 neural update, hidden8, 네 checkpoint, ridge 네 penalty, 일곱 방향, selector와 전체 gate를 그대로 실행했다. `legacy_full`은 기존 v10 `legacy_gate`와 독립 재학습에서 정확히 일치했다. 원래 방법의 학습량이나 정보 접근을 약하게 줄여 만든 대조군이 아니다.

새 잔차의 기준은 별도의 `legacy_early`다. 이 기준선은 select 구간까지 fit한 뒤 동결한다. 그 다음의 원래 gate 구간을 45% 잔차 fit, 30% router fit, 25% 최종 축소 gate로 나눈다. 여섯 개10분 값이 겹치는 target horizon에 맞춰 경계마다5origin을 제거한다. 각 residual label은 그보다 먼저 완성된 모델의 예측에서 나온다. 같은 모델을 동결한 chronological holdout이며 매 구간 모델을 다시 맞추는 rolling-refit OOF라고 부르지 않는다.

원래 full legacy의 gate는 전체 구간을 사용하므로 early legacy와 같지 않다. 혼합계수0은 early legacy로 돌아간다. 이를 full legacy로 돌아가는 것이라고 잘못 표시하지 않았으며 둘 다 최종 대조군으로 유지했다.

잔차 target은 실제 전력 단위의 y−early prediction이다. Conditional median을 quantile .5의 작은 histogram gradient boosting으로 학습한다. 개발 후보는 leaf3/64회, leaf7/96회, leaf7/96회와 주간 lag의 세 가지였다. Tetouan 세 zone과 개발 시드2개에서 먼저 비교했고 leaf3/64회가 선택됐다. 주간 lag는 새로운 입력으로 구현해 개발 비교를 마쳤지만 최종 후보에는 들어가지 않았다.

Global, state, input 혼합은 같은 잔차 endpoint를 쓴다. Endpoint는 먼저0이상으로 투영하며 그 이후 convex mixture는 물리 하한을 지킨다. 입력 router는 depth1인 작은 가산 tree 모형이다. 각 행에서 최적 혼합비 r=clip((y−base)/delta,0,1)를 만들고 |delta|와 availability-path 확률을 곱한 가중 median 회귀를 fit한다. 혼합비가[0,1]에 있을 때 실제 MAE와 이 가중 절대손실은 혼합비와 무관한 상수만큼 다르며, 이 항등식을 수치적으로 검증했다. 마지막 gate는 독립 시간 구간에서0/.25/.5/.75/1중 축소율을 고른다. 1.28×block SE는 휴리스틱 점수이며 위험 인증으로 해석하지 않는다.

## 주요 결과

평균은 두 rolling fold를 먼저 시드 안에서 평균한 결과다. 아래 수치의 loss 단위는 다음 한 시간 평균 유효전력 kW의 MAE다.

| candidate | reference | candidate_mean | reference_mean | relative_change_percent | ci95_low | ci95_high | p_t_holm | wins | losses | practical_confirmed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| residual_input | legacy_full | 0.312708594 | 0.318677028 | -1.87287875 | -0.00658482622 | -0.00535204248 | 8.00048446e-12 | 16 | 0 | True |
| residual_input | legacy_early | 0.312708594 | 0.318132254 | -1.70484449 | -0.005987711 | -0.00485960939 | 8.00048446e-12 | 16 | 0 | True |
| residual_input | residual_state | 0.312708594 | 0.312660656 | 0.0153321819 | -2.19182294e-05 | 0.000117793631 | 0.16419168 | 3 | 13 | False |
| residual_state | residual_global | 0.312660656 | 0.312656864 | 0.00121290945 | 1.05404859e-06 | 6.53044072e-06 | 0.0197888515 | 1 | 12 | False |

| fold | method | primary_loss |
| --- | --- | --- |
| year2009 | legacy_early | 0.323665708 |
| year2009 | legacy_full | 0.323698991 |
| year2009 | residual_full | 0.318012897 |
| year2009 | residual_global | 0.318012897 |
| year2009 | residual_input | 0.31814256 |
| year2009 | residual_state | 0.318018548 |
| year2010 | legacy_early | 0.312598801 |
| year2010 | legacy_full | 0.313655065 |
| year2010 | residual_full | 0.306843863 |
| year2010 | residual_global | 0.307300831 |
| year2010 | residual_input | 0.307274628 |
| year2010 | residual_state | 0.307302764 |

최대 fold 상대 손해는 −1.715512%, 최대 fold-state 상대 손해는 −.749075%였다. 모두 이 실험에서 개선한 방향이지만 서로 다른 가구를 반복한 근거는 아니다. Fresh/delayed/unavailable 네 경로의 확률은 .85/.05/.05/.05로 공통이며, 같은 시점의 네 경로를 독립 관측으로 세지 않는다.

## 비용과 반복 단위

기존 neural bank의 학습량은 최종32개 seed/fold에서 각각51,200updates로 유지했다. 측정된 평균 bank 실행 시간은7.072초, 잔차·router·gate·예측을 포함한 추가 후보 계산 시간은5.037초였다. 이 값은 현재 CPU 실행의 소요 시간이며 새 후보가 계산비 없이 생긴 것이라고 주장하지 않는다. 별도 운영 추론 지연 SLA를 측정한 것은 아니다.

UCI의 한 가구2009/2010자료는 v10에서 이미 평가했다. 이 버전에서 새로 만든 것은 계산 시드이며 새로운 독립 가구나 미공개 target holdout이 아니다. 따라서 작은 p값은 고정된 series에 대한 학습 seed 변동 범위의 근거다. 시계열이나 모집단 전체에 대한 일반화 확률로 해석할 수 없다. 두 해를 독립 표본으로 늘려 n32로 계산하지 않았다.

개발 Tetouan의 일부 zone에서는 상대 손해가15.7%까지 있었다. 이 개발의 이질성도 보존했다. 최종 가구에서 좋아졌다는 이유로 개발 실패를 삭제하지 않았다.

## 검증과 문서 정정

원시 예측에서192개 최종 MAE와 상태별 기여를 다시 계산했고,4개 primary contrast의 평균·paired 통계·Holm·실용구간이 일치했다. 첫 최종 시드를 두 fold 모두 별도 프로세스로 재실행해 예측·모델·수치CSV가 일치했다. 독립 검토는 target/native/Y를 대폭 교란해도 최종 선택 예측이 바뀌지 않는지 확인했다. 시간 경계와 path 가중도 일치했다.

상속된 checkpoint의 data.primary_metric에 오래된 standardized_target_MSE 문자열이 남아 있다. 실제 실행은 native MAE이며 재계산으로 확인했다. 원본을 보존하고 `METADATA_ERRATA.json`에 최초 표기와 실제 계산을 함께 기록했다. 실험 소스·선택값·최종 수치를 사후 수정하지 않았다.

## 선행연구와 기여 범위

[Ni 등, AISTATS2024](https://proceedings.mlr.press/v238/ni24a.html)은 여러 선형 expert를 router가 혼합하는 접근을 제시했다. 따라서 입력별 혼합 자체를 새 발명으로 주장하지 않는다. 여기의 구현상 차이는 기존 strong legacy를 유지한 상태에서 실제 MAE에 맞춘 잔차 방향을 시간 순서에 맞게 학습하고, 같은 endpoint로 상수/state/input 혼합을 비교한 데 있다. 결과가 지지한 부분과 지지하지 않은 부분을 분리했다.

[scikit-learn 공식 문서](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)의 quantile histogram boosting을 사용했다. 실행 버전은1.8.0이다. 표준 학습기 자체의 참신성을 주장하지 않는다. 개발 선택의 과적합 문제는 [Cawley와 Talbot2010](https://www.jmlr.org/papers/v11/cawley10a.html)의 구분에 따라 개발/최종 분리와 실패 후보 보존으로 다뤘으며, 자료를 여러 버전에서 재사용한 한계까지 없어진 것은 아니다.

수치 근거: results/per_seed.csv, state_per_seed.csv, gates.csv, checkpoints의 predictions.npz와metadata.json, primary_comparisons.csv. 검증 근거: VERIFICATION.json, INDEPENDENT_REVIEW.json. 실행 방법: REPRODUCE.md.
