# TwinResolve v10 최종 판단

## 유지할 변화와 채택하지 않을 후보

동일 정보에서 expert hull 제한을 풀어 direct quantile을 허용하는 방향은 두 track에서 성능이 좋아졌다. 반면 전체 분포 모형을 AR1으로 바꾸거나, 개발에서 고른 empirical calibration을 전역 기본값으로 적용하는 방향은 강한 기존 latent direct 기준선을 이기지 못했다. 해당 후보는 기본값으로 승격하지 않는다. 선택값과 실패 결과는 그대로 보존했다.

미래 조건화, signed expected interval score, 기존 latent 분포와 unrestricted quantile 비교군은 유지한다. 이번에 실제로 적용하고 확인한 개선에는 정확한 지연 정보 계약, 결측 시간축 보존, gap release 초기화, 과거 모형의 최적화 안정화, 강한 비교군과 원인 분리, 새 자료에서의 사전 고정 검증이 포함된다. 실패한 후보의 수치를 낮추기 위해 최종 자료로 재튜닝하지 않았다.

## Primary 수치

아래 변화율은 interval score 기준이다. 음수는 개선이고 양수는 악화다. 각 track의 네 사전 비교에서 Holm을 적용했으며, 시드 안에서 조건을 먼저 평균냈다. Controlled는 합성 표준단위, Household는 kW다.

| Track | 후보 대 비교군 | 평균 변화 | Holm p | 시드 방향 | .5% 실용 향상 확인 |
| --- | --- | --- | --- | --- | --- |
| Controlled | AR1 direct 대 latent direct | +3.480676% | 1.781757e−5 | 16/16 악화 | 아니오 |
| Controlled | AR1 direct 대 AR1 hull | −3.948406% | 1.068473e−7 | 16/16 개선 | 예 |
| Controlled | AR1 calibrated 대 AR1 direct | −0.037924% | .8970014 | 8 개선, 8 악화 | 아니오 |
| Controlled | 선택 후보 대 latent direct | +3.441432% | 1.992620e−5 | 16/16 악화 | 아니오 |
| Household | AR1 direct 대 latent direct | +0.474675% | 2.698710e−17 | 16/16 악화 | 아니오 |
| Household | AR1 direct 대 AR1 hull | −5.375551% | 1.314718e−20 | 16/16 개선 | 예 |
| Household | AR1 calibrated 대 AR1 direct | +2.559302% | 4.952976e−19 | 16/16 악화 | 아니오 |
| Household | 선택 후보 대 latent direct | +3.046125% | 3.667805e−20 | 16/16 악화 | 아니오 |

실용 기준은 각 시드의 candidate−.995 reference에 대한 네 비교 Bonferroni 동시95% 구간 상한이 0보다 작은지로 확인했다. 두 hull→direct 비교의 상한은 각각 −.079302, −.110412다. 정확한 값, pointwise CI, 별도 sign-test Holm은 results/primary_comparisons.csv에 있다.

외부 AR1 단독 악화 +.475%는 사전 실용 크기 .5%보다 작은 규모다. 그렇다고 이 결과를 사전 계획에 없던 비열등성 검증으로 바꾸어 해석하지 않는다. Controlled의 더 큰 손해와 겨울 모형의 양의 R을 함께 보면 전역 AR1 교체를 정당화할 수 없다.

개발에서 고른 strength는 .5, step은 1이다. 따라서 ar1_guarded와 ar1_calibrated는 수치 오차 범위에서 같은 결정이며, 추가 축소가 초기 위험을 막아 주었다고 주장하지 않는다.

## 강한 비교군을 넣었을 때 달라지는 판단

선택 후보는 외부 Gaussian mixture보다 score가 4.907799%, fixed보다 6.889558%, DORM+보다 4.672397% 낮다. 그러나 이미 구현되어 있던 latent direct보다 3.046125% 높다. 기존 기준선 세 개와의 우위만 제시하면 이번 변경을 잘못 승격하게 된다.

외부 전체13방법에서 가장 낮은 평균 score는 latent direct의 2.218638 kW다. Gaussian mixture는 2.404215, 선택 후보는 2.286221이다. Controlled에서는 latent calibrated 3.083604와 latent direct 3.086430이 가깝다. 그 작은 차이는 이번 primary에서 사전 지정한 실용적 우위의 근거가 아니다.

Latent 자체의 hull→direct 변화도 사후 기술 비교에서 Controlled −6.065141%, Household −5.596294%다. 이는 새 unrestricted 알고리즘의 발명 주장이 아니라 기존 강한 행동공간을 유지해야 한다는 근거다. 해당 값은 POSTHOC_CELL_COMPARISONS.csv와 원시 per_seed.csv에서 확인할 수 있다.

## Coverage와 score의 개선은 같지 않았다

| Household 지표 | AR1 direct | AR1 calibrated |
| --- | --- | --- |
| Interval score, kW | 2.229170 | 2.286221 |
| Coverage | .783241 | .790117 |
| 조건·시드별 absolute coverage error 평균 | .023531 | .012200 |
| 평균 width, kW | 1.428283 | 1.436057 |
| Tail penalty, kW | .800887 | .850164 |
| 구간 밖 확률 | .216759 | .209883 |
| 구간 밖일 때 평균 초과거리, kW | .369482 | .405065 |

명목80%에 가까워지고 miss 빈도는 감소했지만, 남은 miss의 평균 초과거리는 약9.6% 커졌다. Interval score는 width와 초과거리의 합으로 평가하므로 score가 나빠진다. 이 분해는 새 실험이 아니라 저장된 score, width, coverage의 사후 계산이다. 초과거리는 조건을 동일하게 가중한 혼합분포에서 계산했으며, 각 조건의 conditional mean을 단순 평균한 값이 아니다.

명목 coverage가 모든 방법에서 해결된 것도 아니다. 외부 latent direct는 평균 coverage .783187, 조건·시드별 절대오차 .025411이다. Gaussian mixture는 각각 .799919, .003572로 coverage는 더 가깝다. 정확한 nominal calibration과 interval score의 동시 개선은 아직 열린 문제다. POSTHOC_SCORE_DECOMPOSITION.csv가 계산 근거다.

## 초기 손해는 해결하지 못했다

외부 선택 후보 대 latent direct의 네 조건은 각각16개 시드 모두 악화했다. 초기와 후기의 일부 평균 변화는 다음과 같다.

| 고정 시간블록 | 첫24시간 | 첫절반 | 후기, independent | 후기, release shift |
| --- | --- | --- | --- | --- |
| 2009 겨울 | +11.785898% | +3.698377% | +1.811841% | +1.078572% |
| 2010 여름 | +4.198841% | +3.616095% | +3.745314% | +3.804739% |

각 표 셀에서도16/16이 악화했다. Shift 이전 두 시나리오의 초기 구간은 같은 경로이므로 독립 반복32개로 세지 않는다. 후기에도 손해가 남으므로 실패를 첫24시간의 초기화 문제만으로 설명할 수 없다. PHASE_COMPARISONS.csv와 results/phase_per_seed.csv에 모든 first24/first120/firsthalf/secondhalf 결과를 보존했다. Phase 진단은 사후 분석이며 최종 값을 다시 맞추는 데 쓰지 않았다.

## R floor의 일반화가 실패한 이유

| 최종 자료 | latent rho | Q | R | AR1 rho |
| --- | --- | --- | --- | --- |
| 2009 겨울 | .586965 | .588081 | .104545 | .526241 |
| 2010 여름 | .347020 | .880471 | .000100 | .343945 |

이 값은 표준화된 잔차 단위의 fitted working model이다. 겨울은 R이 하한이 아니며, 여름만 하한에 있다. 두 블록 모두 full calibration의600시간 중598개 관측을 사용했다. 이 표는 실제 물리적 latent 성분이 식별되었다는 증거가 아니다.

Controlled 생성법에서는 더 직접적으로 이유를 볼 수 있다. Y가 latent AR1과 독립 outcome noise의 합이면, k≥1에서

\[
\operatorname{Cov}(Y_t,Y_{t-k})=\sigma_z^2\rho^k,
\qquad
\operatorname{Var}(Y_t)=\sigma_z^2+\sigma_\epsilon^2.
\]

따라서 한 lag를 맞춘 단순 AR1의 모집단 계수는

\[
\rho_{AR1}=\frac{\sigma_z^2}{\sigma_z^2+\sigma_\epsilon^2}\rho.
\]

이번 생성법에서는 latent variance .75, outcome variance .25이므로 rho_AR1=.75rho다. 이 AR1을 여러 lag로 외삽하면 실제 공분산 감소율을 재현하지 못한다. 양의 rho에서는 예를 들어 lag2 공분산을 실제보다25% 작게 설명한다. 그래서 2/8시간 전 provisional 정보를 현재 상태로 전달하는 능력까지 바뀐다. 실제 rho=.95 조건의 AR1 direct 손해는 independent +12.910658%, release shift +7.887576%였다.

겨울의 fitted latent model이 암시하는 lag1 correlation은 .525707로 AR1 추정치 .526241과 가깝다. 이는 같은 현상과 부합하지만 fitted working model에서 나온 기술적 계산이며 실제 성분의 진실성을 증명하지 않는다. POSTHOC_PARAMETER_DIAGNOSTIC.csv에 계산을 보존했다.

R=0으로 바꾸어도 provisional 측정 잡음은 남으며, 동일한 delayed assimilation이 계속 작동한다. 이 비교가 바꾸는 것은 outcome 분포 모형과 추정 규칙이다. OLS 대 제한된 두-start likelihood 차이도 포함되어 있어 R 한 항만 제거한 순수 인과효과로 읽으면 안 된다.

## Calibration 가정과 외부 분모

Historical error를 만들 때는 과거600시간의 앞300시간으로 모형을 fit하고, 뒤300시간에서24시간 초기화를 제외한 오차를 이용했다. 실제 평가 모형은 과거600시간 전체로 fit한다. 겨울 prefix에는300개 관측, 여름 prefix에는299개 관측이 있다. 두 full fit은598개 관측이다. 학습량 차이와 시간 의존성 때문에 이 empirical 보정에 formal coverage 보장을 붙일 수 없다.

실제 평가시간은 겨울 2009-02-15부터2009-03-12 전까지600개 origin 중598개 정답, 여름 2010-07-01부터2010-07-26 전까지600개 origin 중599개 정답이다. 고유한 실제 정답은1197개다. 외부16시드는 이 한 가구의 고정된 두 경로에 가상 release 난수를 바꾸는 반복이다. 새로운 가구16개나 독립 지역16개가 아니다.

## 검증 완료와 다음 판단

핵심 불변식12개를 통과했고, source/parameter/input 잠금 일치와 첫 최종 시드45103의 별도 프로세스 재현을 확인했다. 다섯 numerical checkpoint CSV가 바이트 단위로 동일하다. 선택된 latent fit과 모든 optimizer start에서 비수렴은0이었다. 실패한 개발/실행/표 형식 오류의 소스와 로그는 audit_archive에 남겨 두었다.

독립 한 시드 재현의 최대 RSS는181,976 KiB, 약177.7 MiB였다. 이는 두-worker 전체 peak 측정이 아니다. RESOURCE_USAGE.json에 측정 범위를 명시했다.

이번 버전에서 다음과 같이 판단한다. 정보 계약·결측 처리·초기화·검증 체계는 유지하고, 강한 latent direct 비교군을 보존한다. 전역 AR1 대체와 전역 empirical calibration은 채택하지 않는다. 초기 손해 및 coverage와 tail severity의 동시 개선은 새 개발 자료와 새 잠금으로 다룰 후속 과제로 남긴다. 최종 자료에서 gate를 다시 고르거나 성공한 조건만 골라 기본값을 바꾸지 않았다.


# 상세 방법과 전체 결과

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
