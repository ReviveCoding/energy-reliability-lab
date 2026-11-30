# TwinResolve v10 방법과 결과

## 판정 범위

이 실험은 분포 모형의 간소화, 행동공간 확장, 지연된 꼬리 calibration을 분리해 비교한다. 기존 미래 조건화, signed interval score, 동일 expert bank는 유지했다. Gaussian direct quantile은 기존 v9의 강한 비교 방법이다. AR1 자체나 Kalman filtering, empirical quantile을 새 알고리즘이라고 주장하지 않는다.

실제 UCI235 한 가구 전력 정답에 가상 provisional release를 붙였다. 실제 provisional archive나 운영 검증은 없다. 두 시간블록은 동일 가구의 겨울과 여름이며, 16개 시드의 외부 불확실성은 이 고정 정답 경로에서 release 난수만 바뀌는 조건부 불확실성이다. 지역이나 가구 모집단으로 확장할 수 없다.

## 사전 고정한 설계

- 최종 시드는 45103+137i, i=0..15이다. 개발은 65103, 65240, 65377, 65514를 사용했다.
- Tetouan은 프로젝트의 앞선 Market 실험 노출을 고려해 전부 개발용이다.
- 외부 최종은 2009-02-15 및 2010-07-01 00:00부터 각각 연속 600시간 origin이다. 2009 블록의 base model은 2007년, 2010 블록은 2007–2008년 자료로만 fit했다.
- 정답은 해당 한 시간의 60개 완전한 분별 Global_active_power 평균(kW)이다. 불완전 시간은 결측으로 남기고 시간축을 압축하지 않는다. 예측 입력 전력은 origin t−24까지이며 다른 전기 센서나 기상은 사용하지 않는다.
- 명목 coverage .8, 실용 향상 .5%, track별 사전 primary 4개이다. 반복 조건을 시드 안에서 평균낸 후 n16으로 paired t/sign 검정을 하고 각각 Holm 보정했다. .5% 주장은 candidate−.995 reference의 Bonferroni 동시 95% 구간 상한으로 판단한다.

## 초기 정보와 지연 계약

평가 clock0에서 calibration은 origin−25까지 완전히 관측되어 있다. 이전 24개 gap origin을 내부 초기화 구간으로 처리해, clock0까지 이미 도착한 2/8시간 release를 필터와 공통 기준선에 반영한다. gap의 정답도 issue+24가 될 때만 들어간다. 초기화 중 계산한 interval은 당시 실제로 발행한 예측이라고 주장하지 않으며 평가하지 않는다. 각 평가시점에서 t−24보다 늦은 정답을 변경해도 이전 예측이 바뀌지 않는 불변식 테스트를 통과했다.

## 방법의 차이

1. latent: v9 Gaussian latent AR1+독립 outcome noise의 likelihood를 유지하고 두 deterministic initial starts, maxiter500으로 최적화를 안정화했다. 선택된 fit과 실패한 start를 모두 기록한다.
2. ar1: 중심화 OLS로 rho와 innovation variance를 fit하고 R=0으로 둔다. rho 범위는 공통으로 [0,.995]다. 동일한 2/8시간 noisy release 동화와 24시간 final update 및 matured release-bias adaptation을 그대로 사용한다. 이 비교는 분포 모형뿐 아니라 OLS 대 제한된 두-start likelihood 추정 규칙 차이도 포함하므로, R만 제거한 순수 인과효과라고 해석하지 않는다.
3. hull/direct: 두 모형 모두 공통 expert hull의 Gaussian expected interval score 최소화와 비제약 lower-truncated Gaussian quantile을 각각 낸다. hull 결과는 원래 Gaussian 기준점보다 plug-in expected score가 증가하지 않아야 한다. 실제 손실 감소 보장은 아니다.
4. empirical tail calibration: 과거600 중 앞300으로 fit하고 뒤300의 지연 예측에서 처음24개를 뺀 표준화오차를 초기 자료로 사용한다. rolling256 오차의 .1/.9 경험 분위수로 비대칭 endpoint를 만들고, 발행된 분포의 실제 오차는 정답이 24시간 뒤 성숙한 후에만 추가한다.
5. calibrated: Gaussian direct endpoint와 empirical endpoint를 개발에서 고른 strength로 섞는다. guarded는 이 calibrated endpoint와 기존 Gaussian 기준선의 고정 convex blend다. 이 empirical 절차에 exchangeability나 formal coverage 보장을 부여하지 않는다. 과거 calibration 오차를 만들 때의 모형은 300개로 fit하지만 실제 평가 모형은 600개로 fit하므로 추정 오차 분포가 정확히 같지도 않다. 이 차이와 시간 의존성 때문에 empirical calibration은 검증 대상이지 자동 보장이 아니다.

개발 선택값은 strength=0.5, step=1.0, 사전 feasibility 충족=True이다. 전체 개발 grid는 selected_parameters.json과 development/development_grid.csv에 보존했다. 선택 기준은 각 track coverage 오차가 AR1 direct보다 .005를 넘게 나빠지지 않고, 첫 절반 정규화 score가 AR1 direct보다 1%를 넘게 나빠지지 않는 후보 중 평균 정규화 score가 가장 작은 값이다. Final 결과를 본 뒤 값을 바꾸지 않았다.

## Primary 결과

| scope | candidate | reference | candidate_mean | reference_mean | relative_change_percent | p_t_holm | wins | losses | practical_simultaneous95_high | practical_confirmed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| controlled | ar1_direct | latent_direct | 3.193858344 | 3.086429726 | 3.480675956 | 1.781757262e-05 | 0 | 16 | 0.1677544943 | False |
| controlled | ar1_direct | ar1_hull | 3.193858344 | 3.325148728 | -3.948406378 | 1.068472964e-07 | 16 | 0 | -0.07930165589 | True |
| controlled | ar1_calibrated | ar1_direct | 3.192647098 | 3.193858344 | -0.03792421745 | 0.897001355 | 8 | 8 | 0.04084347543 | False |
| controlled | ar1_guarded | latent_direct | 3.192647098 | 3.086429726 | 3.44143172 | 1.992619546e-05 | 0 | 16 | 0.1681069626 | False |
| external | ar1_direct | latent_direct | 2.229169525 | 2.218638204 | 0.4746750422 | 2.698709922e-17 | 0 | 16 | 0.02228567427 | False |
| external | ar1_direct | ar1_hull | 2.229169525 | 2.355807147 | -5.375551298 | 1.314717762e-20 | 16 | 0 | -0.1104116637 | True |
| external | ar1_calibrated | ar1_direct | 2.286220708 | 2.229169525 | 2.559302086 | 4.952975803e-19 | 0 | 16 | 0.0708760896 | False |
| external | ar1_guarded | latent_direct | 2.286220708 | 2.218638204 | 3.046125497 | 3.667804707e-20 | 0 | 16 | 0.08126773473 | False |

## 모든 방법의 score, coverage, 폭

| track | method | mean_interval_score | coverage | coverage_error_abs | mean_width | lower_miss_rate | upper_miss_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| controlled | ar1_calibrated | 3.192647098 | 0.8014756944 | 0.01595486111 | 2.34289197 | 0.09649305556 | 0.10203125 |
| controlled | ar1_direct | 3.193858344 | 0.81375 | 0.02854166667 | 2.396948163 | 0.08798611111 | 0.09826388889 |
| controlled | ar1_empirical | 3.233874871 | 0.78390625 | 0.02039930556 | 2.288835777 | 0.1071875 | 0.10890625 |
| controlled | ar1_guarded | 3.192647098 | 0.8014756944 | 0.01595486111 | 2.34289197 | 0.09649305556 | 0.10203125 |
| controlled | ar1_hull | 3.325148728 | 0.8072395833 | 0.02157986111 | 2.47655318 | 0.09059027778 | 0.1021701389 |
| controlled | dormplus_none | 3.450446534 | 0.7957118056 | 0.01005208333 | 2.514135251 | 0.09734375 | 0.1069444444 |
| controlled | fixed_support | 3.524941889 | 0.7846875 | 0.03385416667 | 2.486461011 | 0.09673611111 | 0.1185763889 |
| controlled | gradient_gaussian | 3.420068501 | 0.8001215278 | 0.008559027778 | 2.526307151 | 0.0971875 | 0.1026909722 |
| controlled | latent_calibrated | 3.083604438 | 0.7920486111 | 0.01493055556 | 2.226433627 | 0.1064409722 | 0.1015104167 |
| controlled | latent_direct | 3.086429726 | 0.7925347222 | 0.02059027778 | 2.230302801 | 0.1080555556 | 0.09940972222 |
| controlled | latent_empirical | 3.102993287 | 0.7888194444 | 0.01600694444 | 2.222564453 | 0.10734375 | 0.1038368056 |
| controlled | latent_guarded | 3.083604438 | 0.7920486111 | 0.01493055556 | 2.226433627 | 0.1064409722 | 0.1015104167 |
| controlled | latent_hull | 3.285712829 | 0.8087152778 | 0.01777777778 | 2.457891518 | 0.09253472222 | 0.09875 |
| external | ar1_calibrated | 2.286220708 | 0.7901168545 | 0.01219950614 | 1.436056754 | 0.1100291351 | 0.09985401045 |
| external | ar1_direct | 2.229169525 | 0.7832406278 | 0.02353107499 | 1.428282517 | 0.1244827028 | 0.09227666931 |
| external | ar1_empirical | 2.373961554 | 0.7824405817 | 0.01813329141 | 1.443830991 | 0.1097089596 | 0.1078504587 |
| external | ar1_guarded | 2.286220708 | 0.7901168545 | 0.01219950614 | 1.436056754 | 0.1100291351 | 0.09985401045 |
| external | ar1_hull | 2.355807147 | 0.7906198877 | 0.009380112339 | 1.492464938 | 0.1103676313 | 0.09901248109 |
| external | dormplus_none | 2.398277763 | 0.7950916138 | 0.006883720638 | 1.505424824 | 0.0939355622 | 0.110972824 |
| external | fixed_support | 2.455385951 | 0.7644066756 | 0.03559332444 | 1.408054997 | 0.1169703128 | 0.1186230116 |
| external | gradient_gaussian | 2.404214722 | 0.7999186737 | 0.003571605547 | 1.527337319 | 0.09409447218 | 0.1059868541 |
| external | latent_calibrated | 2.274872716 | 0.789541411 | 0.01339055896 | 1.429030586 | 0.1113094445 | 0.09914914455 |
| external | latent_direct | 2.218638204 | 0.7831868436 | 0.02541081917 | 1.423108036 | 0.1254497288 | 0.09136342762 |
| external | latent_empirical | 2.361186753 | 0.7818660979 | 0.01865560494 | 1.434953136 | 0.1102574019 | 0.1078765002 |
| external | latent_guarded | 2.274872716 | 0.789541411 | 0.01339055896 | 1.429030586 | 0.1113094445 | 0.09914914455 |
| external | latent_hull | 2.35016008 | 0.7921338292 | 0.007866170834 | 1.492385342 | 0.1086705267 | 0.09919564415 |

## 외부 블록과 release 조건

| condition | scenario | method | mean_interval_score | coverage | coverage_error_abs | mean_width |
| --- | --- | --- | --- | --- | --- | --- |
| household_2009_winter | independent | ar1_calibrated | 2.764081608 | 0.7809364548 | 0.01906354515 | 1.661431464 |
| household_2009_winter | independent | ar1_direct | 2.710213909 | 0.7641095318 | 0.03589046823 | 1.6781214 |
| household_2009_winter | independent | ar1_guarded | 2.764081608 | 0.7809364548 | 0.01906354515 | 1.661431464 |
| household_2009_winter | independent | latent_direct | 2.68862506 | 0.762437291 | 0.03756270903 | 1.662707987 |
| household_2009_winter | independent | latent_hull | 2.854746921 | 0.7897157191 | 0.01028428094 | 1.766196002 |
| household_2009_winter | release_bias_shift | ar1_calibrated | 2.771848402 | 0.7765468227 | 0.02345317726 | 1.672251735 |
| household_2009_winter | release_bias_shift | ar1_direct | 2.722704387 | 0.7554347826 | 0.04456521739 | 1.688899894 |
| household_2009_winter | release_bias_shift | ar1_guarded | 2.771848402 | 0.7765468227 | 0.02345317726 | 1.672251735 |
| household_2009_winter | release_bias_shift | latent_direct | 2.705529802 | 0.7532399666 | 0.04676003344 | 1.675140354 |
| household_2009_winter | release_bias_shift | latent_hull | 2.872061407 | 0.7879389632 | 0.01206103679 | 1.790827043 |
| household_2010_summer | independent | ar1_calibrated | 1.803249489 | 0.8021702838 | 0.002838063439 | 1.203944058 |
| household_2010_summer | independent | ar1_direct | 1.741006024 | 0.8071786311 | 0.007178631052 | 1.171253652 |
| household_2010_summer | independent | ar1_guarded | 1.803249489 | 0.8021702838 | 0.002838063439 | 1.203944058 |
| household_2010_summer | independent | latent_direct | 1.739259874 | 0.8088480801 | 0.008848080134 | 1.175444276 |
| household_2010_summer | independent | latent_hull | 1.839207102 | 0.7944490818 | 0.005550918197 | 1.203739911 |
| household_2010_summer | release_bias_shift | ar1_calibrated | 1.805703331 | 0.8008138564 | 0.003443238731 | 1.206599759 |
| household_2010_summer | release_bias_shift | ar1_direct | 1.742753782 | 0.8062395659 | 0.006489983306 | 1.174855121 |
| household_2010_summer | release_bias_shift | ar1_guarded | 1.805703331 | 0.8008138564 | 0.003443238731 | 1.206599759 |
| household_2010_summer | release_bias_shift | latent_direct | 1.741138078 | 0.8082220367 | 0.00847245409 | 1.179139526 |
| household_2010_summer | release_bias_shift | latent_hull | 1.834624891 | 0.7964315526 | 0.003568447412 | 1.208778413 |

## 초기/후기 실패와 과도한 요약 방지

전체 phase 비교는 PHASE_COMPARISONS.csv에 보존했다. 아래는 guarded가 강한 latent direct 기준선보다 나빠진 평균 phase만 추린 사후 진단이다. 중복 first24/first120/firsthalf와 두 release 시나리오의 shift 이전 구간은 독립 반복이 아니다. 이 표로 gate를 다시 맞추지 않았다.

| track | condition | scenario | phase | candidate | reference | candidate_mean | reference_mean | relative_change_percent | n_seed_pairs | worse_seed_count | better_seed_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| controlled | rho_0 | independent | first_120 | ar1_guarded | latent_direct | 3.421489185 | 3.41146035 | 0.2939748446 | 16 | 11 | 5 |
| controlled | rho_0 | independent | first_half | ar1_guarded | latent_direct | 3.458237541 | 3.456129348 | 0.06099869337 | 16 | 11 | 5 |
| controlled | rho_0 | independent | second_half | ar1_guarded | latent_direct | 3.51756314 | 3.515850846 | 0.04870212445 | 16 | 10 | 6 |
| controlled | rho_0 | release_bias_shift | first_120 | ar1_guarded | latent_direct | 3.421489185 | 3.41146035 | 0.2939748446 | 16 | 11 | 5 |
| controlled | rho_0 | release_bias_shift | first_half | ar1_guarded | latent_direct | 3.458237541 | 3.456129348 | 0.06099869337 | 16 | 11 | 5 |
| controlled | rho_0 | release_bias_shift | second_half | ar1_guarded | latent_direct | 3.517599285 | 3.51666109 | 0.0266785821 | 16 | 9 | 7 |
| controlled | rho_0.8 | independent | first_120 | ar1_guarded | latent_direct | 3.18320231 | 3.099902436 | 2.687177292 | 16 | 14 | 2 |
| controlled | rho_0.8 | independent | first_24 | ar1_guarded | latent_direct | 2.8025726 | 2.797607252 | 0.1774855389 | 16 | 7 | 9 |
| controlled | rho_0.8 | independent | first_half | ar1_guarded | latent_direct | 3.197965724 | 3.112879719 | 2.733353437 | 16 | 16 | 0 |
| controlled | rho_0.8 | independent | second_half | ar1_guarded | latent_direct | 3.192694928 | 3.145954277 | 1.485738414 | 16 | 15 | 1 |
| controlled | rho_0.8 | release_bias_shift | first_120 | ar1_guarded | latent_direct | 3.18320231 | 3.099902436 | 2.687177292 | 16 | 14 | 2 |
| controlled | rho_0.8 | release_bias_shift | first_24 | ar1_guarded | latent_direct | 2.8025726 | 2.797607252 | 0.1774855389 | 16 | 7 | 9 |
| controlled | rho_0.8 | release_bias_shift | first_half | ar1_guarded | latent_direct | 3.197965724 | 3.112879719 | 2.733353437 | 16 | 16 | 0 |
| controlled | rho_0.95 | independent | first_120 | ar1_guarded | latent_direct | 2.838076232 | 2.501760256 | 13.44317366 | 16 | 16 | 0 |
| controlled | rho_0.95 | independent | first_24 | ar1_guarded | latent_direct | 2.551949783 | 2.280186819 | 11.91845167 | 16 | 14 | 2 |
| controlled | rho_0.95 | independent | first_half | ar1_guarded | latent_direct | 2.931355585 | 2.54569636 | 15.14945892 | 16 | 16 | 0 |
| controlled | rho_0.95 | independent | second_half | ar1_guarded | latent_direct | 2.840397999 | 2.5850619 | 9.877368818 | 16 | 16 | 0 |
| controlled | rho_0.95 | release_bias_shift | first_120 | ar1_guarded | latent_direct | 2.838076232 | 2.501760256 | 13.44317366 | 16 | 16 | 0 |
| controlled | rho_0.95 | release_bias_shift | first_24 | ar1_guarded | latent_direct | 2.551949783 | 2.280186819 | 11.91845167 | 16 | 14 | 2 |
| controlled | rho_0.95 | release_bias_shift | first_half | ar1_guarded | latent_direct | 2.931355585 | 2.54569636 | 15.14945892 | 16 | 16 | 0 |
| controlled | rho_0.95 | release_bias_shift | second_half | ar1_guarded | latent_direct | 2.854713185 | 2.824158008 | 1.081921661 | 16 | 8 | 8 |
| external | household_2009_winter | independent | first_120 | ar1_guarded | latent_direct | 2.837620743 | 2.745039318 | 3.372681212 | 16 | 16 | 0 |
| external | household_2009_winter | independent | first_24 | ar1_guarded | latent_direct | 5.104080035 | 4.565942694 | 11.78589782 | 16 | 16 | 0 |
| external | household_2009_winter | independent | first_half | ar1_guarded | latent_direct | 2.939990003 | 2.835135981 | 3.698377169 | 16 | 16 | 0 |
| external | household_2009_winter | independent | second_half | ar1_guarded | latent_direct | 2.588173214 | 2.54211414 | 1.811841306 | 16 | 16 | 0 |
| external | household_2009_winter | release_bias_shift | first_120 | ar1_guarded | latent_direct | 2.837620743 | 2.745039318 | 3.372681212 | 16 | 16 | 0 |
| external | household_2009_winter | release_bias_shift | first_24 | ar1_guarded | latent_direct | 5.104080035 | 4.565942694 | 11.78589782 | 16 | 16 | 0 |
| external | household_2009_winter | release_bias_shift | first_half | ar1_guarded | latent_direct | 2.939990003 | 2.835135981 | 3.698377169 | 16 | 16 | 0 |
| external | household_2009_winter | release_bias_shift | second_half | ar1_guarded | latent_direct | 2.603706801 | 2.575923623 | 1.078571517 | 16 | 16 | 0 |
| external | household_2010_summer | independent | first_120 | ar1_guarded | latent_direct | 2.258812204 | 2.177643046 | 3.727385849 | 16 | 16 | 0 |
| external | household_2010_summer | independent | first_24 | ar1_guarded | latent_direct | 2.726372891 | 2.616509806 | 4.198840922 | 16 | 16 | 0 |
| external | household_2010_summer | independent | first_half | ar1_guarded | latent_direct | 1.843017905 | 1.778698478 | 3.616095042 | 16 | 16 | 0 |
| external | household_2010_summer | independent | second_half | ar1_guarded | latent_direct | 1.763348068 | 1.699689368 | 3.745313747 | 16 | 16 | 0 |
| external | household_2010_summer | release_bias_shift | first_120 | ar1_guarded | latent_direct | 2.258812204 | 2.177643046 | 3.727385849 | 16 | 16 | 0 |
| external | household_2010_summer | release_bias_shift | first_24 | ar1_guarded | latent_direct | 2.726372891 | 2.616509806 | 4.198840922 | 16 | 16 | 0 |
| external | household_2010_summer | release_bias_shift | first_half | ar1_guarded | latent_direct | 1.843017905 | 1.778698478 | 3.616095042 | 16 | 16 | 0 |
| external | household_2010_summer | release_bias_shift | second_half | ar1_guarded | latent_direct | 1.768263959 | 1.703452058 | 3.804738745 | 16 | 16 | 0 |

## 검증과 실패 보존

{
  "status": "passed",
  "source_and_parameter_lock_matches": true,
  "independent_process_reproduction": {
    "per_seed.csv": true,
    "phase_per_seed.csv": true,
    "distribution_fits.csv": true,
    "diagnostics.csv": true,
    "development_grid.csv": true
  },
  "first_reproduced_seed": 45103,
  "n_methods": 13,
  "n_primary_performance_rows": 2080,
  "n_phase_rows": 8320,
  "tests_log_sha256": "966cf5d504502fcb4b5073f5f404669a2ac75ec8d860af4e2c1cbc0319c65447",
  "maximum_ledger_error": 4.234834705130197e-12,
  "maximum_policy_ledger_error": 4.618527782440651e-13,
  "maximum_kkt_violation": 1.953388192530184e-12,
  "maximum_expected_score_change": 1.3322676295501878e-15,
  "support_violation_rate": 0.0,
  "nonconverged_selected_fit_rows": 0,
  "fit_rows_with_any_failed_start": 0,
  "optimizer_failure_rows_preserved": true,
  "final_seed_count": 16,
  "external_unit": "one household and two fixed calendar blocks; release-seed uncertainty only",
  "actual_release_archive": false,
  "formal_coverage_guarantee": false,
  "runtime": {
    "python": "3.12.14",
    "numpy": "2.3.5",
    "pandas": "2.2.3",
    "scipy": "1.17.0",
    "sklearn": "1.8.0"
  }
}

초기 debug의 수치적 support 경계 오류는 audit_archive/pre_support_guard에 원소스와 로그를 보존했다. 혼합 endpoint가 공유 support보다 몇 ulp 아래로 내려가면 expected-score 함수가 거부하던 문제였다. 실제 발행 interval을 바꾸지 않고, 기대손실 평가 인수에만 기존 v5와 같은 64eps 허용범위 검사를 적용했다. material support 위반은 여전히 오류로 처리한다.

## 기록과 재현

protocol_lock.json은 자체 소스, v2–v9 동결 의존 코드, 원자료 SHA256, 선택 calibration 값, 전처리된 입력과 base model을 모두 고정한다. results/per_seed.csv가 모든 시드/조건/방법 원시 지표, phase_per_seed.csv가 기간별 지표다. 첫 최종 시드의 endpoint/분포 trace는 압축 CSV로 보존하고, 별도 프로세스에서 재실행한 numerical checkpoint 파일은 바이트 단위로 일치했다. 최종 소스는 수정하지 않았다.

## 선행 자료

- UCI235 공식 자료/단위/결측 설명: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption , DOI https://doi.org/10.24432/C58K54
- Flaspohler et al., Online Learning with Optimism and Delay, ICML2021: https://proceedings.mlr.press/v139/flaspohler21a.html
- Gneiting and Raftery, Strictly Proper Scoring Rules, Prediction, and Estimation, JASA2007: https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf

새 방법론의 검증 단위는 이 조합의 정보 계약과 원인 분리 및 실제 성능이다. 기존 개념의 새 이름이나 평균 우위만으로 일반 이론을 주장하지 않는다.
