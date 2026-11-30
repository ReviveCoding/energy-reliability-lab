# 공통 근거, 평가 범위와 새로움의 경계

## 대상과 변경 원칙

이번 작업은 ENERGY 프로젝트의 DeviceGuard, MarketForge, SignalForge, PhysicalTwin, TwinResolve를 대상으로 한다. 이름이 비슷한 금융, ETF, ACN 제어 또는 다른 프로젝트의 결과를 섞지 않았다. v1–v9의 코드와 실험 결과는 보존하고 v10에 개선 구현과 검증 기록을 추가했다.

기존의 강한 대조군을 유지했다. 좋은 기존 결과를 약한 기준선으로 바꿔 개선을 크게 보이게 만들지 않았다. 새 방법의 성공 여부는 미리 정한 비교, 실용 기준, 시간 및 비용 계약으로 판정한다. 개발 중 바뀐 선택, 구현 오류, 실행 중단과 사후 해석의 정정은 원본과 함께 보존한다. 최종 성능을 본 뒤 threshold나 평가 구간을 바꿔 다시 선택하지 않는다.

## 데이터와 시간

MarketForge와 TwinResolve의 새 외부 평가에는 [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)을 사용한다. 프랑스 Sceaux의 한 가구에서 2006년 12월부터 2010년 11월까지 수집한 분별 자료이며, UCI는 2,075,259행과 약 1.25%의 결측을 설명한다. 목표 변수인 active power의 단위는 kW다. 이는 이 프로젝트에서 새로 사용한 역사 데이터이지, 이번 작업에서 현장 측정을 새로 수행한 자료가 아니다.

같은 원본 ZIP을 두 프로젝트가 공유한다. 원본 SHA-256은 다음과 같다.

```text
9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff
```

MarketForge는 10분 bin과 다음 한 시간의 평균 전력을 사용한다. 입력은 과거 전력, 달력 및 이전에 도착한 전기 센서 값이다. 해당 전기 센서를 날씨 정보라고 부르지 않는다. 2009년, 2010년의 두 chronological rolling fold를 미리 정했다. 2009년의 결과가 정해진 일정에 따라 2010년 개발 자료가 되는 구조는 허용하되 각 fold 안에서는 미래 target을 사용하지 않는다.

TwinResolve는 60분 전체가 관측된 시간별 target을 사용한다. 목표값이 불완전한 시간은 결측으로 남기며 시간축을 압축하지 않는다. 최종값은 origin+24에 도착하는 모의 계약을 사용하고 전력 기반 feature도 t−24 이하로 제한한다. 2009-02-15부터 600시간과 2010-07-01부터 600시간을 평가하며, 실제 점수 분모는 결측을 제외한 598시간과 599시간이다. 늦게 도착하는 provisional/final release는 실제 운영 기록이 아니라 동일 실제 target 위에 생성한 모의 경로다.

[UCI Tetouan 데이터](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city)는 세 배전 구역의 전력 소비와 날씨 관련 변수를 포함한다. 이전 프로젝트 단계에서 이미 사용했으므로 이번에는 개발 자료로만 취급한다. 그 안에서 구간을 바꾸는 것만으로 새 외부 holdout이라고 설명하지 않는다. UCI 변수 표에 전력의 단위가 명시되어 있지 않으므로 임의로 kWh라고 붙이지 않는다.

원본 데이터의 저자와 이용 조건은 다음과 같다. 가공은 시간 집계, 과거 feature 생성, 결측 표시이며 각 프로젝트의 전처리 코드에 남아 있다.

| 데이터 | 저자와 DOI | 원본의 이용 조건 |
|---|---|---|
| Individual Household Electric Power Consumption | Hebrail, G.와 Berard, A. (2006), [10.24432/C58K54](https://doi.org/10.24432/C58K54) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Power Consumption of Tetouan City | Salam, A.와 El Hibaoui, A. (2018), [10.24432/C5B034](https://doi.org/10.24432/C5B034) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

## 반복 단위와 통계적 해석

| 프로젝트 | 최종 시드 | 추론이 조건으로 하는 대상 |
|---|---|---|
| DeviceGuard | 41103+137i, i=0,…,15 | 지정한 모의 household, channel, response 법칙 |
| MarketForge | 42103+137i, i=0,…,15 | 한 가구의 고정 시계열과 두 rolling fold |
| SignalForge | 43103+137i, i=0,…,15 | 지정한 두 operator와 다섯 world, estimated prior와 delay |
| PhysicalTwin | 44103+137i, i=0,…,15 | 지정한 물리 residual simulator와 감사 잡음 조건 |
| TwinResolve | 45103+137i, i=0,…,15 | 통제 모의 법칙, 또는 한 가구의 고정 target과 모의 release |

각 시드 안의 반복 조건을 먼저 평균한 뒤 시드 16개를 paired 비교한다. 한 시드의 상태, 예측 시점 또는 후보를 각각 독립 표본으로 세지 않는다. MarketForge의 두 해는 독립 가구가 아니며, TwinResolve의 외부 16시드도 16개의 새 지역을 뜻하지 않는다. 두 프로젝트가 같은 가구를 사용하므로 외부 근거를 두 독립 모집단의 재현으로 합치지도 않는다.

Primary 검정군은 Device의 deployment10과 mechanism10, Market의 factorial4와 deployment2, Signal의4, Physical의3, Twin의 controlled4와 external4다. Device의 사전 승격용 네 조건 macro는 별도1개 비교다. 각 명시된 검정군 안에서 Holm 보정을 수행한다. 이들을 전부 합친 하나의 전체 프로젝트 familywise 보장으로 표현하지 않는다.

Pointwise 95% 구간과 Holm p값은 역할이 다르다. 보정 전 구간이 0을 제외한다고 보정 후 검정까지 자동으로 통과하는 것은 아니다. Twin의 0.5% 실용 차이는 별도 Bonferroni 동시 구간으로 확인한다. 다른 프로젝트의 명시된 평균 실용 기준을 이것과 같은 종류의 동시 하한이라고 부르지 않는다. Paired t와 sign 검정이 다른 결론을 주면 그 차이를 숨기지 않는다.

개발에서 모형을 선택한 뒤 같은 최종 자료에 반복해서 맞추면 평가 편향이 생길 수 있다. [Cawley와 Talbot, 2010](https://www.jmlr.org/papers/v11/cawley10a.html)은 유한한 선택 기준 자체의 과적합이 알고리즘 차이에 버금가는 영향을 줄 수 있음을 다룬다. 이번에는 개발 선택과 최종 평가를 구분하고 코드, 설정, 선택 모형, 필요한 입력의 해시를 잠갔다. 기계적 실행 오류의 복구는 기존 scientific 설정과 완료 checkpoint를 보존하는 방식으로 기록했다.

## 목적함수와 비용을 섞지 않는 방법

Device의 J는 예측 MSE에 감사와 deployment 요청 비용을 사례 수로 나누어 더한 값이다. 구매 후 모든 상태를 기각해도 감사비는 남는다. 감사 label을 기다린 뒤 새로운 배치를 시작하는 시간은 기록하지만 그 대기의 기회비용은 J에 넣지 않았다. 미룰 수 있는 배치라는 정보 계약이 필요하다. 새 감사 label까지 전체 과정이 DP라는 주장도 하지 않는다.

Signal의 J는 1,024 기간 동안의 평균 expected log loss에 현재 구매 label 비용을 더한다. 순차 요청이 끝날 때까지 baseline으로 서비스하는 대기 손실도 포함한다. 역사 channel label 8,192개와 prior 추정 label 256개는 별도 정보 자원으로 기록하며 현재 추가 구매 J에 다시 부과하지 않는다. 따라서 fixed supervised와의 비교를 역사 자료 획득까지 포함한 총비용 우월성이라고 해석하지 않는다.

Physical은 감사 쌍과 두 배의 물리 rollout 수를 기록한다. 인증 가능한 메뉴 MSE와 별도 연속영역 MAE는 서로 다른 평가량이다. Market의 전력 예측 손실과 Twin의 interval score도 단위와 의미가 다르다. 다섯 프로젝트의 상대 변화율을 한 숫자로 평균해 ‘전체 성능 향상률’을 만들지 않는다.

## 보장의 종류

| 구현 | 성립 범위 |
|---|---|
| Device의 source screen과 mean gate | 관측 가능한 정보로 계산한 구매 휴리스틱. net-cost 위험 보장이 아님 |
| Market의 eligibility와 SE 가산 | 현재 gate 자료에서의 선택 제한. 미래 손실의 finite-sample certificate가 아님 |
| Signal의 betting audit | 후보별 독립성과 명시한 bounded-loss 감사 계약의 위험 상계. 전체 J 우월성 보장과 구분 |
| Physical의 joint t | 고정 메뉴, 미지 공통 Gaussian 분산, 독립 감사 관측에서의 동시 모멘트 및 MSE 상계 |
| Physical의 block t | 독립 Gaussian 반복 벡터, 임의의 반복 내부 공분산에서의 고정 메뉴 상계 |
| Twin의 empirical calibration | 성숙한 과거 오차로 계산한 endpoint 보정. formal coverage나 새 regret 정리가 아님 |

관측 실패가 0이라는 실험 결과와 확률적 정리는 구분한다. 반대로 유효한 확률적 계약에서 일부 허용된 사건 실패가 관측되는 것은 소프트웨어 검증 실패와 같지 않다.

## 기존 연구와 새 구성

| 프로젝트 | 보존한 기존 요소 | 이번에 구체화한 구성과 검증 |
|---|---|---|
| DeviceGuard | fitted sensitivity update, no-query, source screening | 현재 모집단의 유료 감사, label 성숙 이후 배치 실행, state별 재허용, 감사비를 포함한 선택 비교 |
| MarketForge | 일곱 방향, 기존 selector와 gamma grid, 강한 legacy gate | current-evidence eligibility를 prior preference보다 먼저 적용, probability mass와 origin weight concentration의 2×2 비교 |
| SignalForge | 여덟 후보, betting, fitting/audit 독립성 | 후보 전환 가치와 같은 후보의 학습 가치를 다른 feature head로 예측, label 및 대기 비용을 분리한 continuation |
| PhysicalTwin | 물리 제약, 앵커, 고정 수정선분과 공동 감사 | 미지 분산의 t 공동 임계값, 독립 반복 contrast 경로, 수치 임계값 오류 예산과 독립 보정 |
| TwinResolve | release 교체 회계, Gaussian 조건부 추론, 기존 unrestricted 대조군 | 같은 정보의 AR1/latent 및 hull/direct 분리, 실제 발행 예측의 성숙 오차에 한정한 tail 보정 |

Studentization, multivariate t, Kalman 추론, AR1, quantile interval, Bonferroni 자체를 새 알고리즘으로 주장하지 않는다. 특히 Twin의 unrestricted action은 이전 단계의 강한 대조군이었다. Signal의 가치 분해 첫 항은 미래에 선택될 후보의 현재 버전으로 바꾸는 가치이지 순수한 인과적 ‘인증 효과’가 아니다. 새로운 구성의 역할은 실험으로 분리해서 평가하며, 문헌 검색만으로 최초성이나 논문 수준의 독창성이 증명됐다고 결론 내리지 않는다.

관련 원전은 다음과 같다. 이 연구들의 보장을 현재의 휴리스틱에 그대로 옮기지 않는다.

1. [Learn then Test](https://arxiv.org/abs/2110.01052)와 [Adaptive Learn-Then-Test](https://proceedings.mlr.press/v267/zecchin25a.html): 학습과 위험 검증 및 적응적 검정의 관련 근거. 현재 비용 목적함수의 보장과는 구분한다.
2. [Estimating Means of Bounded Random Variables by Betting](https://arxiv.org/abs/2010.09686): Signal에서 유지한 betting 기반 추론과 관련된다.
3. [Safe Policy Improvement with Baseline Bootstrapping](https://proceedings.mlr.press/v97/laroche19a.html): 강한 baseline을 유지하는 비교의 관련 연구. Device와 Market을 SPIBB 구현으로 부르지 않는다.
4. [Dunnett, 1955](https://doi.org/10.1080/01621459.1955.10501294), [Simultaneous Inference Using Multiple Marginal Models](https://onlinelibrary.wiley.com/doi/full/10.1002/pst.2428), [NIST의 평균 신뢰구간](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm): Physical의 기존 통계적 재료와 가정을 확인하는 근거다.
5. [Adaptive Conformal Predictions for Time Series](https://proceedings.mlr.press/v162/zaffran22a.html)와 [EnbPI](https://proceedings.mlr.press/v139/xu21h.html): 시간 의존성이 있는 예측구간의 관련 연구. 이번 empirical blend는 이 알고리즘들의 구현이나 보장을 주장하지 않는다.
6. [Online Learning with Optimism and Delay](https://proceedings.mlr.press/v139/flaspohler21a.html): Twin에서 유지한 DORM+ 대조군의 원전. 공식 저자 코드를 실행한 것으로 표시하지 않는다.

## 원본과 수정 기록

Device의 초기 H8/SE 및 H32 개발 후보, Twin의 support 경계 수치 오류 전 코드와 수정본, 최종 구간의 사전 변경 기록, 병렬 실행의 import 충돌과 중단 로그를 보존한다. 개발 선택의 실패, 최종 성능 기준 미달, 실행 환경 오류를 서로 다른 사유로 기록한다.

Device의 source screen은 후속 audit 정책보다 넓은 행동집합을 사용하는 낙관적 surrogate다. 시뮬레이터는 비교를 위해 공통 잠재 관측을 생성하지만 거절된 정책은 이를 구매하거나 이용한 것으로 계산하지 않는다. 별도 운영 순서 어댑터는 screen이 거절되면 유료 수집 callback을 호출하지 않는다. 이 어댑터의 검증은 실제 외부 서비스 배포를 뜻하지 않는다.

Market의 정규화 값은 state 안의 origin weight 전체를 같은 배율로 바꾸면 불변이다. origin 사이의 상대 가중치가 바뀌는 임의의 확률 변화에 모두 불변인 것은 아니며, 시계열의 독립 관측 수를 인증하는 ESS도 아니다.

각 프로젝트의 상세 보고서와 `REPRODUCE.md`에는 실제 실행한 재현 범위를 기록한다. 저장된 경로의 정책 재생, 일부 bank의 독립 재생, 관측 생성기부터 전체 재실행을 같은 수준의 검증이라고 묶지 않는다.
