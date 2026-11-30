# MarketForge-QTR-Energy v12 결과

## 결론과 채택 판정

개발에서 선택한 정책은 recent_guard이며 최종 채택 판정은 False다. 최종 판정은 legacy_full과 frozen v11_input 양쪽에 대해0.5%실용 개선, Holm t<.05, 연도/상태 손해 기준을 모두 요구한다. 판정이 false이면 v11 기본값을 유지한다. 실제 운영 배포는 수행하지 않았다.

개발 실패도 그대로 남겼다. 선택 정책은 Tetouan 개발 전체 평균에서 legacy_full보다4.203586% 나빴고 최악 zone-state 평균은18.336307% 나빴다. guard는 세 사전 후보 중 가장 낮은 guard 위반과 평균 비율로 선택됐으며, 개발 자료에서 모든 지역에 안전하다는 근거는 없다. 이 개발 결과를 보고 새 후보나 학습 설정을 추가하지 않았다.

## 바꾼 부분

v11에서 효과가 확인된 작은 native-MAE 잔차 모델을 유지하고 입력 라우터를 제거했다. 기존 residual-fit 구간과 router-fit 구간을 합쳐 같은3-leaf/64-iteration HGB의 학습자료로 사용했다. upstream early predictor는 합쳐진 구간보다 앞에서 이미 동결돼 있다. 최종 gate 구간은 학습에 합치지 않고 독립적으로 남겼다.

새 endpoint, 마지막 gate 전체의 scalar shrink, 전체와 최근 절반의 손해를 함께 반영하는 recent_guard를 사전 등록했다. guard는 scale0/.25/.5/.75/1에 대해 paired MAE 차이와1.28×48-origin block SE를 계산하고 전체/최근 점수 중 더 나쁜 값을 최소화한다. scale0은 정확히 early legacy다. full legacy와 동일한 fallback이라고 주장하지 않는다. 이 gate는 경험적 선택 규칙이며 유한표본 위험 인증이 아니다.

## 같은 용량·정보의 직접 타깃 대조

새 residual HGB와 direct-target HGB는 같은19개 입력, 같은 시간행, 같은 availability 경로 가중치, 같은 random_state와 hyperparameter를 사용한다. 입력에는 원래 path별16개 feature와 early/ridge/direction의 세 값이 포함된다. residual은 y−early를, direct는 y를 학습한다. 두 모델 모두 early 값과 upstream 모델에 접근한다. residual target+early=y 항등식 및 feature/index/weight hash를 검증했다.

각 모델은 quantile=.5,3leaves,64iterations,learning_rate=.05,min_samples_leaf128,L2=1,max_bins127,early_stopping=false다. 실제 실행 시간은 별도로 기록했다. 같은 알고리즘 예산이 같은 wall time이나 같은 학습함수 집합을 뜻하지 않는다. 잔차 offset이 주는 표현상의 차이가 이 대조의 목적이다. 직접모형의 여러 용량·학습률을 최적화한 SOTA 비교는 아니다.

새 fit origin 수는 [13647, 13796], 기존 잔차 fit 수는 [8189, 8279]이다. 네 경로가 동일한 정답을 공유하므로 행이 네 배라는 이유로 독립표본 수를 늘리지 않는다. 원래51200-update bank와 full legacy, early legacy, v11 endpoint/input을 같은 새 seed에서 재구성해 함께 보존했다.

## 개발 선택

| strategy | mean_ratio | max_fold_ratio | max_fold_state_ratio | guard_violation |
| --- | --- | --- | --- | --- |
| endpoint | 1.0457654 | 1.1478384 | 1.1833631 | 0.16336307 |
| global | 1.0457654 | 1.1478384 | 1.1833631 | 0.16336307 |
| recent_guard | 1.0420359 | 1.1366499 | 1.1833631 | 0.16336307 |

| fold | selected_vs_full_percent |
| --- | --- |
| tetouan_zone1 | 13.664988 |
| tetouan_zone2 | 10.674777 |
| tetouan_zone3 | -11.729008 |

개발 seed는1230103+137i,i=0..3이며 세 Tetouan zone을 사용했다. 최종 seed는1240103+137i,i=0..15다. 개발 전에 protocol을 정했고, 개발 선택·과학 코드·통계 의존성 hash를 최종 전에 잠갔다. 최종 결과를 보고 더 좋아 보이는 secondary arm으로 바꾸지 않았다.

## 최종 사전 지정 비교

| candidate | reference | candidate_mean | reference_mean | relative_change_percent | ci95_low | ci95_high | p_t_holm | wins | losses | practical_confirmed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| selected_policy | legacy_full | 0.3126831 | 0.31890858 | -1.9521204 | -0.0069565757 | -0.0054943832 | 6.4075198e-11 | 16 | 0 | True |
| selected_policy | v11_input | 0.3126831 | 0.31357964 | -0.28590552 | -0.0014205341 | -0.00037254898 | 0.0047701879 | 13 | 3 | False |
| residual_endpoint | direct_endpoint | 0.31180049 | 0.31402963 | -0.7098505 | -0.0025196216 | -0.0019386602 | 2.2300513e-10 | 16 | 0 | True |
| residual_endpoint | v11_endpoint | 0.31180049 | 0.31323711 | -0.45863716 | -0.0016235749 | -0.0012496687 | 2.2300513e-10 | 16 | 0 | False |
| selected_policy | residual_endpoint | 0.3126831 | 0.31180049 | 0.28306836 | 0.00035167345 | 0.0014135436 | 0.0047701879 | 0 | 10 | False |

MAE 단위는kW이고 낮을수록 좋다. 각 seed 안에서 두 rolling fold를 먼저 동일 가중 평균하고 n16 paired t와 exact sign을 계산했다. 다섯 비교 안에서 t와 sign을 각각 Holm 보정했다. 표의 차이 CI는 pointwise95%이고, 실용 판정은 candidate−.995reference의 family-Bonferroni95%상한을 별도로 사용한다.

## 방법별 평균과 귀속

| method | MAE_kW |
| --- | --- |
| residual_endpoint | 0.31180049 |
| residual_global | 0.3118898 |
| selected_policy | 0.3126831 |
| residual_recent_guard | 0.3126831 |
| v11_endpoint | 0.31323711 |
| v11_input | 0.31357964 |
| direct_endpoint | 0.31402963 |
| direct_global | 0.31473969 |
| direct_matched_policy | 0.31487633 |
| direct_recent_guard | 0.31487633 |
| legacy_early | 0.31850436 |
| legacy_full | 0.31890858 |

| contrast | delta_kW | relative_change_percent |
| --- | --- | --- |
| v11 endpoint to expanded residual | -0.0014366218 | -0.45863716 |
| same-capacity direct to residual endpoint | -0.0022291409 | -0.7098505 |
| expanded endpoint to selected guard | 0.00088260853 | 0.28306836 |

expanded residual 대 v11 endpoint는 같은 작은 모델에서 학습기간 재배치의 효과를 본다. expanded residual 대 direct endpoint는 동일한 추가 용량과 데이터에서 잔차 표현을 비교한다. selected 대 expanded endpoint는 scalar guard의 추가 영향을 본다. 이 대조들을 합쳐 전체 패키지의 이득을 모두 라우터 또는 새 tree capacity의 효과로 부르는 해석을 피한다.

## 연도와 상태

| fold | legacy_full | v11_input | residual_endpoint | direct_endpoint | selected_policy |
| --- | --- | --- | --- | --- | --- |
| year2009 | 0.32377875 | 0.31870364 | 0.31680834 | 0.31885769 | 0.31680834 |
| year2010 | 0.3140384 | 0.30845564 | 0.30679264 | 0.30920157 | 0.30855786 |

| fold | state_name | legacy_full | v11_input | selected_policy | selected_vs_full_percent |
| --- | --- | --- | --- | --- | --- |
| year2009 | delayed | 0.3539434 | 0.34995866 | 0.34760408 | -1.7910567 |
| year2009 | fresh | 0.31979923 | 0.31444923 | 0.312523 | -2.2752473 |
| year2009 | unavailable | 0.35389251 | 0.35164261 | 0.35050176 | -0.95813165 |
| year2010 | delayed | 0.34099834 | 0.33558971 | 0.33547002 | -1.6212152 |
| year2010 | fresh | 0.31082699 | 0.30520116 | 0.30529677 | -1.7791969 |
| year2010 | unavailable | 0.33636054 | 0.33121769 | 0.33157379 | -1.4231033 |

최종 legacy_full 대비 최대 연도 평균 상대손해는 -1.74386015%, 최대 연도×상태 평균 상대손해는 -0.95975579%다. 이 값은 저장된 고정 시계열에서의 평균이며 새로운 가구의 손해 상한이 아니다.

## 계산비

| timing_item | mean | median | min | max |
| --- | --- | --- | --- | --- |
| bank_seconds | 9.4437091 | 8.8693989 | 6.4219694 | 22.810543 |
| frozen_v11_study_seconds | 6.4926947 | 6.1388936 | 4.3368496 | 13.46153 |
| residual_fit_seconds | 0.71586363 | 0.64254997 | 0.5157925 | 1.734094 |
| direct_fit_seconds | 0.74928489 | 0.70894578 | 0.52544561 | 1.5748124 |
| residual_prediction_seconds | 1.3453016 | 1.2755692 | 0.84787786 | 3.0359735 |
| direct_prediction_seconds | 1.3233733 | 1.2659344 | 0.86855918 | 2.5036536 |
| before_prediction_archive_seconds | 22.667013 | 21.313016 | 15.575575 | 48.625528 |
| checkpoint_wall_seconds | 23.382741 | 22.004916 | 16.237528 | 49.266991 |

bank 시간은 기존51200-update 학습을 포함한다. frozen_v11_study는 기존 후보 선택·full/early gate·v11 두 추가 모델·예측·진단을 포함한다. 새 residual/direct의 fit과 prediction 시간은 따로 기록한다. 전체 실험 시간에는 대조군 두 개를 모두 학습하는 비용과 기존 비교군 비용이 포함된다. 선택 정책을 배포할 때 새 HGB는 한 개64trees이며 v11의 별도 입력 라우터64trees가 필요 없다. 실제 단일 예측 지연시간 benchmark는 측정하지 않았다.

metadata의 total_seconds는 prediction NPZ를 저장하기 직전 측정값이다. 표에서는 before_prediction_archive_seconds로 정확한 측정지점을 표시했고, NPZ 저장까지 포함한 실제 checkpoint wall time은 PROGRESS.json에서 별도로 가져왔다. 공유 호스트 부하가 있으므로 이 시간으로 통제된 상대속도 향상을 주장하지 않는다.

## 자료·검증 범위

실제 최종 자료는 UCI235의 동일 가구2009/2010 전력 시계열이며 이전 v10/v11에서 이미 평가한 정답을 재사용했다. 새로운 계산 seed는 새로운 외부 가구가 아니다.2009년은 한 fold의 test이며 다음 fold의 development이므로 독립 가구 두 개로 세지 않는다. 현재 접근 가능한 로컬 자료에서 새 가구 archive를 찾지 못해 외부성의 한계를 그대로 명시했다.

검증 5개 통과.32 checkpoints의 예측에서 native MAE와 상태기여를 재계산했고 최대 차이는 5.55e-17다. 첫 seed 두 fold의 예측·gate·손실이 독립 재현과 정확히 일치했다. 첫 bank에서 future native/standardized test label을 크게 바꿔도 모든10개 원래 예측 배열이 불변이었다. 같은 정보 hash,5-origin purge, model/source lock, 다섯 통계와 Holm·실용상한도 확인했다.

## 원전과 원자료

- scikit-learn HistGradientBoostingRegressor의 quantile/pinball loss 및 tree budget 문서: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html
- NIST, Confidence Limits for the Mean: https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm

실험 근거는 results/per_seed.csv,state_per_seed.csv,gates.csv,primary_comparisons.csv 및32개 checkpoint의 predictions.npz,models.joblib,metadata.json,model_lock.json이다. 실제 사용 패키지 버전은 RUNTIME.json에 기록했다.
