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
