# SignalForge-QX-Acquire v12 실험 보고서

## 1. 결론과 평가 범위

사전등록된 기본 교체 기준을 통과하지 못했다. 최종 결과를 보고 정책이나 벌점을 다시 바꾸지 않았다.

가장 분명한 성과는 delay96에서다. J는1.119985로 v11의1.130891보다0.010906 낮아 해당 사전등록 비교의 통계 및 평균 실용마진을 통과했다. frozen-v10보다도0.027420 낮았다. 반면 delay0에서는 v11 대비 평균 개선0.001175가 유의하지 않았고, 모든 강한 대조를 넘는 기본정책 교체는 성립하지 않았다.

delay96에서 fixed-certified 대비 개선0.008359와 fixed-supervised 대비 개선0.004663도 관측되었으나 두 비교 모두0.01 실용마진 미달이다. fixed-supervised 비교의 t Holm p는0.00752, sign Holm p는0.07681이며16seed 중12승4패였다. 평균 개선 근거와 일관된 seed별 우위를 구별해야 한다.

판정 대상은 cap512, delay0에서 새 정책과 frozen-v10, refit-v9, v11-combined, fixed-certified, fixed-supervised의 다섯 비교다. 비교마다 seed 단위 J가 통계적으로 감소하고 평균 감소량이 기존 절대 기준0.01 이상이어야 기본 교체를 허용했다. delay24와96은 각기 별도로 사전등록한 스트레스 검정군이며, 세 지연을 합친 하나의 다중검정 보장을 주장하지 않는다.

새 final16seed에서 관측160조건과 기존 인증을 실제 생성했다. 서로 다른 정책은 같은 생성 관측의 등록 prefix를 재사용하는 공통 경로 평가를 했다. 따라서 새 관측 생성과 정책 replay가 함께 들어간 실험이다. 외부 실제 자료나 실제 인력 라벨링 서비스 실험은 아니다. 각 seed 안의 두 operator와 다섯 scenario는 상관된 열 조건이므로 독립 표본수는160이 아닌16이다.

## 2. 무엇을 바꿨는가

v11은 다음 prefix의 위험 감소를 추정한 뒤 다시 선택했다. v12는 소수의 완결된 구매정책이 서비스 horizon 전체에서 내는 비용을 예측한다. n0에서 선택하는 경로는 기존 frozen-v10 조기서비스, 즉시종료, 단일128, 단일512, 32개 probe 후 제한된 후속선택의 다섯 가지다. probe 뒤에는 현재32개에서 종료하거나128/512로 한 번 이동하거나 frozen-v10의 원래 후속경로를 따른다.

정책별 실제 목적값은 다음과 같다.

J(pi) = sum_j[(segment_end_j - segment_start_j) R(snapshot_j)] / 1024 + 0.1 N(pi) / 1024.

학습 target은 이 전체 J에서 같은 시작 상태의 anchor 전체 J를 뺀 값이다. 두 번 요청하면 두 번의 실제 대기 구간을 모두 계산하고, 중간에 인증하지 못하거나 최종적으로 baseline에 머물러도 구매한 라벨은 전부 청구한다. 미래의 실제 위험은 오프라인 target과 사후 평가에만 들어가며 runtime 함수에는 관측 feature, 등록 prefix 공급자, 알려진 지연, 잠긴 모델만 전달한다.

값 회귀는 가중하지 않은 ridge50이다. 독립 calibration의 target-minus-prediction 평균을 더해 편향을 보정하고, 중심화 잔차 RMSE에 kappa를 곱한 패널티를 더한다. 보정된 비용 차이와 패널티의 합이0보다 작을 때만 anchor에서 벗어난다. 이 패널티는 경험적 예측오차를 반영하는 장치다. 확률적 비용 신뢰구간이나 성능 악화 방지 정리는 아니다.

기존의 유효한 변경인 조기서비스는 유지했다. 새 fitted forecast를 만들면 해당 paid prefix의 원래 인증을 새로 요구하고, 라벨을 기다리는 동안에는 이미 인증된 불변 snapshot을 서비스한다. 기존8후보와0/32/128/512/2048의 다섯 planned look에 대한 delta 배분0.05/40은 그대로다. 실제 구매 상한512에서는2048 look을 쓰지 않지만 유리하게 alpha를 재분배하지 않았다.

## 3. 학습과 선택의 분리

기존96seed의 saved forecast/certificate 경로를 명시적으로 재사용했다. 각 원본 파일 안에서 seed 순서의 짝수48개는 probe 이후 가치모델에, 홀수48개는 n0 전체정책 가치모델에 사용했다. 그러므로 외부 모델의 probe target을 만든 후속정책은 그 외부 target의 seed로 학습하지 않았다.

새32seed는 앞16개를 내부 잔차보정, 뒤16개를 외부 잔차보정에 사용했다. 이어 별도의 새16 selection seed로 delay별 kappa를0/0.1/0.25/0.5 중 선택했다. 정확한 동률에서는 큰 kappa를 택했다. 선택 평균 J가 조기서비스 anchor보다 낮지 않으면 anchor로 복귀하도록 사전등록했다. 별도의 새16 final seed는 코드와 모델, 선택 설정 hash를 잠근 뒤 생성했다.

| delay | kappa | enabled | selection_candidate_minus_anchor | final_candidate_minus_anchor |
| --- | --- | --- | --- | --- |
| 0 | 0 | True | -0.000407918 | -0.0036194 |
| 24 | 0 | True | -0.00298297 | -0.00534469 |
| 96 | 0.1 | True | -0.0182987 | -0.0233567 |

위 표의 selection과 final은 각각 다른16seed다. selection의 우위가 final로 옮겨갔는지를 직접 볼 수 있지만, 이 관찰로 다시 kappa를 고르지 않았다. 기존 baseline들은 동결된 controller다. 최종 runtime의 관측 및 역사 bank는 같지만 새32 calibration 노출은 v12의 추가 개발자료이므로 오프라인 개발 라벨 수까지 맞춘 비교는 아니다.

실행 provenance의 한 필드는 별도로 정정했다. 잠긴 TRAINING_PROVENANCE.json의 forecast_candidates_retrained:false는 표현이 너무 넓다. 후보 알고리즘과 hyperparameter는 그대로지만, 새 calibration32/selection16/final16seed에서는 각 prefix의 원래 even-label fitting과 odd-label audit를 실제로 다시 실행해 current-fitted 후보를 새로 추정했다. 재사용한 것은 기존96seed의 값 학습용 경로다. 원 잠금 파일은 보존하고 PROVENANCE_ERRATA.json에 실제 실행과 정정을 기록했다. 수치나 정책을 변경한 정정은 아니다.

## 4. 사전등록 최종 비교

| delay | reference | candidate_mean | reference_mean | difference | ci95_low | ci95_high | p_holm | wins | ties | losses | practical_mean_improvement | passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | frozen_v10 | 1.09081 | 1.09443 | -0.0036194 | -0.00860652 | 0.00136773 | 0.428171 | 11 | 2 | 3 | False | False |
| 0 | refit_v9 | 1.09081 | 1.09295 | -0.0021364 | -0.00592169 | 0.00164889 | 0.495258 | 11 | 0 | 5 | False | False |
| 0 | v11_combined | 1.09081 | 1.09198 | -0.0011745 | -0.0045035 | 0.00215449 | 0.495258 | 9 | 1 | 6 | False | False |
| 0 | fixed_certified | 1.09081 | 1.1029 | -0.0120906 | -0.0159533 | -0.00822788 | 3.7296e-05 | 15 | 0 | 1 | True | True |
| 0 | fixed_supervised | 1.09081 | 1.09882 | -0.00801201 | -0.0142286 | -0.00179543 | 0.0599002 | 12 | 0 | 4 | False | False |
| 24 | frozen_v10 | 1.10058 | 1.10758 | -0.00699894 | -0.013177 | -0.000820849 | 0.0597826 | 12 | 0 | 4 | False | False |
| 24 | refit_v9 | 1.10058 | 1.10684 | -0.00625828 | -0.00959334 | -0.00292321 | 0.00464024 | 15 | 0 | 1 | False | False |
| 24 | v11_combined | 1.10058 | 1.10171 | -0.00112558 | -0.00324203 | 0.000990865 | 0.274772 | 9 | 0 | 7 | False | False |
| 24 | fixed_certified | 1.10058 | 1.10926 | -0.00868207 | -0.010565 | -0.00679918 | 3.13684e-07 | 16 | 0 | 0 | False | False |
| 24 | fixed_supervised | 1.10058 | 1.10528 | -0.0046991 | -0.008545 | -0.000853197 | 0.0597826 | 12 | 0 | 4 | False | False |
| 96 | frozen_v10 | 1.11998 | 1.1474 | -0.0274198 | -0.0334332 | -0.0214064 | 2.90465e-07 | 16 | 0 | 0 | True | True |
| 96 | refit_v9 | 1.11998 | 1.14738 | -0.0273979 | -0.0340133 | -0.0207826 | 7.53157e-07 | 16 | 0 | 0 | True | True |
| 96 | v11_combined | 1.11998 | 1.13089 | -0.0109063 | -0.0145295 | -0.00728312 | 2.3226e-05 | 15 | 0 | 1 | True | True |
| 96 | fixed_certified | 1.11998 | 1.12834 | -0.00835938 | -0.00905132 | -0.00766743 | 3.94494e-13 | 16 | 0 | 0 | False | False |
| 96 | fixed_supervised | 1.11998 | 1.12465 | -0.00466318 | -0.00788332 | -0.00144304 | 0.00752007 | 12 | 0 | 4 | False | False |

차이는 v12-minus-reference이므로 음수가 유리하다. p_holm은 지연별 다섯 비교 안에서 보정한 양측 paired t 검정이다. exact sign 검정 결과도 primary_comparisons.csv에 보존했다. 표의95% 구간은 점별 평균차이 구간이며 다중검정 동시구간이 아니다. practical_mean_improvement는 평균차이가-0.01 이하인지를 나타낸다. 그 표시만으로 실제 모집단 향상이0.01 이상이라고95% 신뢰도로 입증한 것은 아니다.

## 5. 위험, 라벨비, 대기손실 분해

J = terminal risk + label cost + waiting loss로 분해했다. waiting loss는 episode-average risk에서 terminal risk를 뺀 값이다. 중간 snapshot이 최종 snapshot보다 실제 위험이 낮으면 음수가 가능하므로 항상 양수인 시스템 지연비라는 해석은 피해야 한다.

| delay | reference | J_difference | terminal_risk_difference | label_cost_difference | waiting_loss_difference | labels_difference | batches_difference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | frozen_v10 | -0.0036194 | -0.00301393 | -0.000605469 | 0 | -6.2 | -0.2 |
| 0 | early_anchor | -0.0036194 | -0.00301393 | -0.000605469 | 0 | -6.2 | -0.2 |
| 0 | refit_v9 | -0.0021364 | -0.000359054 | -0.00177734 | 0 | -18.2 | -0.18125 |
| 0 | v11_combined | -0.0011745 | 0.00620831 | -0.00738281 | 0 | -75.6 | 0.74375 |
| 0 | fixed_certified | -0.0120906 | 0.00726489 | -0.0193555 | 0 | -198.2 | 1.15 |
| 0 | fixed_supervised | -0.00801201 | 0.0113435 | -0.0193555 | 0 | -198.2 | 1.15 |
| 24 | frozen_v10 | -0.00699894 | -0.00730931 | 0.00431641 | -0.00400604 | 44.2 | -0.775 |
| 24 | early_anchor | -0.00534469 | -0.00730931 | 0.00431641 | -0.00235178 | 44.2 | -0.775 |
| 24 | refit_v9 | -0.00625828 | -0.00605922 | 0.00419922 | -0.00439827 | 43 | -0.71875 |
| 24 | v11_combined | -0.00112558 | 0.00190984 | -0.00369141 | 0.000655988 | -37.8 | 0.125 |
| 24 | fixed_certified | -0.00868207 | 0.00296642 | -0.0156641 | 0.00401557 | -160.4 | 0.5375 |
| 24 | fixed_supervised | -0.0046991 | 0.00704498 | -0.0156641 | 0.00391998 | -160.4 | 0.5375 |
| 96 | frozen_v10 | -0.0274198 | -0.0161375 | 0.0166016 | -0.0278839 | 170 | -1.19375 |
| 96 | early_anchor | -0.0233567 | -0.0161375 | 0.0166016 | -0.0238208 | 170 | -1.19375 |
| 96 | refit_v9 | -0.0273979 | -0.0152329 | 0.0162305 | -0.0283955 | 166.2 | -1.0875 |
| 96 | v11_combined | -0.0109063 | -0.00120045 | 0.00421875 | -0.0139246 | 43.2 | -0.45625 |
| 96 | fixed_certified | -0.00835937 | 0 | -0.00835938 | 0 | -85.6 | -0.01875 |
| 96 | fixed_supervised | -0.00466318 | 0.00407856 | -0.00835938 | -0.000382365 | -85.6 | -0.01875 |

새 방식이 개선한 부분은 terminal risk 자체인지, 적은 구매인지, 서비스 시작이 빨라진 효과인지 이 분해로 구별해야 한다. fixed512는 한 번의 응답으로 모든 라벨을 받으므로 지연이 커질수록 강한 대조가 된다. v12가 sequential anchor보다 낫더라도 단일배치 대조를 이겼다는 결론은 별도 비교가 통과해야 한다.

## 6. 실제 선택 경로와 약한 사전분포 문제

| label_delay | outer_plan | inner_plan | cases |
| --- | --- | --- | --- |
| 0 | anchor | none | 75 |
| 0 | jump128 | none | 5 |
| 0 | jump512 | none | 4 |
| 0 | probe32 | anchor | 42 |
| 0 | probe32 | jump128 | 3 |
| 0 | probe32 | jump512 | 3 |
| 0 | probe32 | stop | 15 |
| 0 | stop | none | 13 |
| 24 | anchor | none | 19 |
| 24 | jump128 | none | 5 |
| 24 | jump512 | none | 60 |
| 24 | probe32 | anchor | 38 |
| 24 | probe32 | jump128 | 3 |
| 24 | probe32 | jump512 | 7 |
| 24 | probe32 | stop | 15 |
| 24 | stop | none | 13 |
| 96 | anchor | none | 8 |
| 96 | jump128 | none | 8 |
| 96 | jump512 | none | 129 |
| 96 | probe32 | anchor | 2 |
| 96 | probe32 | stop | 2 |
| 96 | stop | none | 11 |

각 지연의 총 조건수는160이다. 다음 표는 delay0에서 v11 대비 열 조건의 변화를 보여준다.

| operator | scenario | delay | reference | J_difference | risk_difference | label_cost_difference | waiting_difference | labels_difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strong_control | combined_prior_law_shift | 0 | v11_combined | 0 | 0 | 0 | 0 | 0 |
| strong_control | partial_law_shift | 0 | v11_combined | -0.00104068 | 0.00364682 | -0.0046875 | 0 | -48 |
| strong_control | prior_shift | 0 | v11_combined | -0.0029176 | 0.00821521 | -0.0111328 | 0 | -114 |
| strong_control | same_events_law_shift | 0 | v11_combined | -0.00872055 | 0.00241227 | -0.0111328 | 0 | -114 |
| strong_control | stable | 0 | v11_combined | 0.000585938 | 0 | 0.000585937 | 0 | 6 |
| weak_original | combined_prior_law_shift | 0 | v11_combined | 0.012188 | 0.0151177 | -0.00292969 | 0 | -30 |
| weak_original | partial_law_shift | 0 | v11_combined | 0 | 0 | 0 | 0 | 0 |
| weak_original | prior_shift | 0 | v11_combined | 0.0165707 | 0.0277035 | -0.0111328 | 0 | -114 |
| weak_original | same_events_law_shift | 0 | v11_combined | -0.0161062 | 0.00498758 | -0.0210937 | 0 | -216 |
| weak_original | stable | 0 | v11_combined | -0.0123047 | 0 | -0.0123047 | 0 | -126 |

핵심 잔여 실패는 weak prior-shift다. delay0에서 v11의 평균488라벨을 v12가374개로 줄였으나 terminal risk가0.027703 악화되어 J도0.016571 나빠졌다. v12는16seed 중3개가32개에서 인증 없이 멈췄고, v11은 해당 조기종료가0개였다. 반대로 weak same-events-law-shift에서는216라벨을 줄여 J가0.016106 좋아졌으며 weak stable에서도126라벨을 줄여0.012305 좋아졌다. 전체 평균에서 과잉구매를 줄인 개선과 weak prior-shift의 과소구매 악화가 상쇄되는 구조다.

prior-shift와 same-events-law-shift는 n0의 관측이 같도록 구성한 조건이다. 독립 검토에서 모든 seed/operator/delay의 첫 선택이 같다는 점을 확인했다. 따라서 n0에서 숨은 scenario를 알아냈다는 주장은 할 수 없다. probe32가 선택되었을 때만 paid 라벨의 현재 audit/fit 통계로 이후 경로를 달리 정할 수 있다. weak-prior의 구매 증가 또는 early abandonment 감소는 해당 조건의 실제 J 및 risk와 함께 평가해야 한다.

## 7. 조기서비스와 지연 반영의 별도 대조

| delay | candidate | reference | difference | p_unadjusted | wins | ties | losses |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | early_anchor | frozen_v10 | 0 | 1 | 0 | 16 | 0 |
| 0 | v12 | early_anchor | -0.0036194 | 0.142724 | 11 | 2 | 3 |
| 0 | v12 | v12_no_early | 0 | 1 | 0 | 16 | 0 |
| 0 | v12 | v12_latency_blind | 0 | 1 | 0 | 16 | 0 |
| 0 | v12 | v12_guard0 | 0 | 1 | 0 | 16 | 0 |
| 0 | v12 | v12_no_probe | -0.00055947 | 0.199607 | 5 | 9 | 2 |
| 24 | early_anchor | frozen_v10 | -0.00165425 | 0.00126511 | 14 | 2 | 0 |
| 24 | v12 | early_anchor | -0.00534469 | 0.0814409 | 9 | 0 | 7 |
| 24 | v12 | v12_no_early | -0.000770863 | 0.00433311 | 9 | 7 | 0 |
| 24 | v12 | v12_latency_blind | -0.00282807 | 0.113401 | 8 | 3 | 5 |
| 24 | v12 | v12_guard0 | 0 | 1 | 0 | 16 | 0 |
| 24 | v12 | v12_no_probe | -0.000572139 | 0.0831899 | 8 | 6 | 2 |
| 96 | early_anchor | frozen_v10 | -0.00406305 | 0.00505606 | 13 | 3 | 0 |
| 96 | v12 | early_anchor | -0.0233567 | 1.92544e-06 | 16 | 0 | 0 |
| 96 | v12 | v12_no_early | 0 | 1 | 0 | 16 | 0 |
| 96 | v12 | v12_latency_blind | -0.0212151 | 1.42353e-06 | 15 | 0 | 1 |
| 96 | v12 | v12_guard0 | -1.95312e-05 | 0.872068 | 2 | 12 | 2 |
| 96 | v12 | v12_no_probe | 1.95313e-05 | 0.33317 | 0 | 15 | 1 |

early_anchor와 frozen_v10은 구매 prefix, 응답 횟수, 최종 forecast가 정확히 같은 대조다. v12와 v12_no_early도 동일한 구매 trace에서 기다리는 동안의 서비스 snapshot만 바꾼다. 이 두 비교가 조기서비스의 직접 효과다.

v12_latency_blind는 delay0에서 선택한 설정과 가치모델, anchor의 delay0 결정을 사용하면서 실제 서비스 계산에는 해당 지연을 청구한다. 따라서 서비스시간을 가치판단에 넣는 효과를 본다. v12_guard0은 사전학습된 kappa0 내부/외부 모델을 일관되게 쓰고, v12_no_probe는 동일한 외부 값 모델에서 probe 선택지만 제거한다. 이 ablation들은 사후 기본정책 교체에 쓰지 않았다. 위 검정은 탐색적이며 별도 다중검정 보정은 하지 않았다.

delay96에서는160조건 중129개가 직접512 배치를 선택했다. latency_blind 대비 J 차이-0.021215는 뚜렷했지만, 조기서비스 ablation은 정확히0이고 kappa0.1 대비 kappa0의 이득은 약0.000020, p=0.872에 그쳤다. 따라서 이번 큰 지연 성과의 주된 근거는 완결정책의 지연비용을 반영해 배치를 크게 만든 결정이다. 불확실성 패널티나 새로운 probe 판단이 주된 개선 원인이라고 주장할 수 없다.

## 8. 공통 상태의 예측오차

| delay | stage | prediction | n_rows | independent_seeds | MAE | RMSE | bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | inner | predicted_raw | 480 | 16 | 0.0629913 | 0.107726 | -0.00038223 |
| 0 | inner | predicted_calibrated | 480 | 16 | 0.0620165 | 0.108232 | -0.00705804 |
| 0 | outer | predicted_raw | 640 | 16 | 0.0748165 | 0.156854 | 0.000988444 |
| 0 | outer | predicted_calibrated | 640 | 16 | 0.0748577 | 0.156902 | 0.0016394 |
| 24 | inner | predicted_raw | 480 | 16 | 0.0592269 | 0.101292 | -0.00113182 |
| 24 | inner | predicted_calibrated | 480 | 16 | 0.0583833 | 0.10188 | -0.00815502 |
| 24 | outer | predicted_raw | 640 | 16 | 0.0717984 | 0.150843 | 0.00075274 |
| 24 | outer | predicted_calibrated | 640 | 16 | 0.0716995 | 0.150882 | 0.000680295 |
| 96 | inner | predicted_raw | 480 | 16 | 0.0499477 | 0.0837729 | -0.00251478 |
| 96 | inner | predicted_calibrated | 480 | 16 | 0.0493734 | 0.0842038 | -0.00626798 |
| 96 | outer | predicted_raw | 640 | 16 | 0.0665734 | 0.134052 | 0.000445389 |
| 96 | outer | predicted_calibrated | 640 | 16 | 0.0666541 | 0.134121 | -0.00203453 |

모든 case의 같은 n0 또는 n32 상태에서 완결정책 비용차이를 평가했다. 실제 방문한 상태만 비교하여 생길 선택 편향을 피한 진단이다. 각 행의 예측 개수는 독립 표본수가 아니며 독립 seed는16이다. raw와 calibrated는 같은 모델의 편향보정 전후다. v11의 one-step gain과 target 정의가 다르므로 이 표를 v11 gain 회귀보다 정확해졌다는 직접 증거로 사용하지 않는다. 불확실성 패널티가 실제 행동과 J에 도움이 되는지는 위 guard0 대조로 확인한다.

실제 final의 여섯 stage/delay 조합 모두에서 잔차 평균보정 후 RMSE는 조금 나빠졌다. 내부 n32의 MAE는 줄었지만 외부 n0의 MAE는 일관되게 좋아지지 않았다. 보정 기법의 보편적 정확도 개선은 확인되지 않았으며, 이 실패를 그대로 남겼다.

## 9. 검증과 재현

개발 전 사전검사 216개, 최종검사 81개를 통과했다. 실제 첫 final seed 1270103의 관측과 인증을 새로 생성하여 모든 수치, metadata, case, policy trace가 일치함을 확인했다. 저장된 학습/보정 경로에서 값 모델 전체를 다시 학습하여 잠긴 모델과 정확히 일치함을 확인했다.

별도 reviewer는 policy runtime 함수를 import하지 않고 모든 5280개 일반정책 trace와 480개 supervised row의 목적값을 다시 계산했다. 최대 절대 계산차이는 4.44e-16였다. 미래/미성숙 snapshot 서비스 위반은 0건이다.

최종 감사행 5120개 중 비어 있지 않은 bound는 3840개이며 관측된 bound 실패는 0건이었다. 인증정책의 관측된 최종 risk harm row는 0개, 서비스 harm segment는 0개였다. 실패0건은 모집단 실패확률0을 뜻하지 않는다.

실행 시간은 개발 182.42초, final 28.96초, 첫 seed 실제 재생성 2.13초다. CPU에서 BLAS/OpenMP thread1로 실행했다. v1-v11은 읽기 전용 의존성이고 소스/모델 hash를 확인했다.

## 10. 비용 계약과 해석 한계

J는 새 runtime 구매라벨만0.1/1024 단가로 청구한다. 역사 channel8192와 독립 p0 추정256, 합8448개는 별도 bank로 기록하며 J에 다시 청구하지 않았다. 오프라인 값 학습, calibration, selection의 개발자료도 J 밖이다. 모든 구매를 총계로 합친 cold-start 비용의 우월성을 뜻하지 않는다.

fixed_supervised의 역사라벨0 metadata는 terminal predictor fitting의 요구량이다. 지연 중에는 다른 방법과 동일한 역사 baseline을 서비스하는 조건을 물려받았다. 따라서 지연이 있는 실험 전체를 역사자료 없이 수행했다고 해석하면 안 된다. 이 warm-start 조건을 INDEPENDENT_REVIEW.json에도 명시했다.

방법론상 성과는 완결정책의 비용을 직접 학습하고 학습된 후속정책의 자기평가를 피하도록 seed 역할을 분리하며, 기존 인증계약을 유지한 채 anchor 이탈을 제한하는 구현이다. 이것만으로 새로운 인증 정리, 전역 최적 구매정책, 모든 지연이나 실제 배포분포에서의 우월성이 확보되는 것은 아니다. 최종 수치가 통과한 비교와 통과하지 못한 비교를 함께 보존했다.

## 11. 선행연구와 관계

Adachi et al. (AISTATS2024)은 batch 크기에 따른 비용과 속도의 동적 교환관계를 다룬다. v12는 그 문제의식을 유한 certificate prefix와 실제 서비스 horizon으로 구체화했으며 논문의 quadrature 알고리즘을 구현했다고 주장하지 않는다.

Laroche et al. (ICML2019)의 SPIBB는 불확실성이 큰 상태에서 baseline에 의존하는 정책개선과 별도의 이론적 보장을 제시한다. v12의 anchor 복귀는 개념적으로 관련되지만 ridge 잔차 패널티가 SPIBB의 보장 조건을 충족한다는 주장은 없다.

Cawley and Talbot (JMLR2010)은 유한 선택자료에서 모델선택 자체의 과적합을 다룬다. v12는 내부/외부 학습, 보정, 선택, final seed를 분리했지만16selection의 불확실성이 사라진 것은 아니다.

1. https://proceedings.mlr.press/v238/adachi24b.html
2. https://proceedings.mlr.press/v97/laroche19a.html
3. https://www.jmlr.org/papers/v11/cawley10a.html

## 12. 근거 파일

protocol.json, source_lock.json, policy_lock.json: 사전 계약과 잠금.

development/TRAINING_PROVENANCE.json, training_policy_targets.csv, calibration_residuals.csv, selection_rows.csv, selection.json: 자료 역할과 선택 근거.

results/evaluation_raw_observations.json.gz, evaluation_cases.json.gz, evaluation_audit_rows.csv, policy_traces.json.gz, policy_rows.csv, per_seed.csv, primary_comparisons.csv: 새 관측부터 최종 검정까지의 원자료.

results/cost_decomposition.csv, cell_cost_decomposition.csv, selected_plan_counts.csv, common_state_prediction_rows.csv, prediction_error_summary.csv: 구조적 결과 분석.

PRECHECK.json, VERIFICATION.json, INDEPENDENT_REVIEW.json, reproduction/: 유효성 검사와 첫 seed 실제 재생성.

PROVENANCE_ERRATA.json: 원 잠금 metadata를 보존한 후보 재추정 실행 사실의 명확화.
