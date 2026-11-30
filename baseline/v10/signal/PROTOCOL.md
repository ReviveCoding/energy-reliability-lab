# ENERGY SignalForge v10 사전 실험계획

## 변경 범위

v9의 8개 후보, independent betting 경계, 현재 라벨의 짝수 fitting과 홀수 audit 배분, 공통 홀수 empirical ranking을 그대로 불러온다. p0-only와 spectral은 현재 fitting 라벨을 쓰지 않으므로 전체 요청 prefix로 audit하는 기존 계약을 유지한다. 새로운 방법은 언제 다음 라벨 묶음을 살지 결정하는 continuation에만 적용한다.

현재 선택 위험을 R_n, 미래 중단 시 선택될 후보의 현재 버전 위험을 R_{k,n}, 그 미래 버전 위험을 R_{k,m}라고 하면, 미래 위험 개선은 다음 두 항의 합이다.

```text
R_n - R_{k,m} = (R_n - R_{k,n}) + (R_{k,n} - R_{k,m})
```

첫 항은 현재 선택을 다른 후보로 바꾸는 가치이며 인증 상태와 관련된다. 두 번째 항은 같은 후보가 추가 fitting으로 변하는 가치다. 첫 항이 순수한 인과적 인증 효과라는 주장은 하지 않는다. p0-only, spectral, baseline의 두 번째 항은 정확히 0이다. 현재 후보가 인증되었는지, empirical 순위와 경계의 차이, 후보가 고정되었는지, 이전 prefix 대비 fitted 후보 순위 변화 등 관측 가능한 feature만 사용한다.

두 항에는 서로 다른 feature 공간의 ridge 회귀를 사용한다. 같은 feature와 같은 penalty로 두 ridge를 학습하면 합이 하나의 ridge와 같아지는 중복 구성을 피한다. 미래 추가 라벨 수와 서비스 대기 동안의 손실은 별도 응답으로 학습한다. 이 분해는 학습용 회귀 구성이지 새로운 위험 인증 정리가 아니다.

## 정보와 비용

잠재적인 참 p0를 정책에 주지 않는다. 현재 episode 및 channel fitting 자료와 독립인 256개 역사 라벨로 p0를 추정한다. 정책 feature에 world 이름, operator 이름, true risk, future label은 들어가지 않는다. 시뮬레이터의 정확한 위험은 개발 회귀 응답과 최종 평가에만 쓰인다.

각 묶음 서비스 지연은 0, 24, 96 forecast period이다. 정책이 최종 중단할 때까지 baseline이 예측하며, 과거 예측을 새 후보로 교체하지 않는다. fixed 정책은 같은 수의 라벨을 한 묶음으로 받고, 순차 정책은 요청한 묶음마다 지연을 지불한다. 고정된 iid 현재 episode를 가정한 retrospective label service이며 실제 시간적으로 변하는 energy release process를 재현했다는 주장은 하지 않는다.

목적함수는 episode 평균 expected conditional log loss와 `0.1 × 요청 라벨 수 / 1024`의 합이다. 최종 baseline 복귀 사례도 모든 요청 라벨 비용을 낸다. 역사 channel 라벨 8192개와 p0 bank 256개는 따로 기록하고 매 정책이 새로 사는 current label 비용에 반복해서 넣지 않는다. fixed-supervised는 역사 bank를 필요로 하지 않는다.

## 개발과 최종 평가 분리

- 학습: 61003+13i, i=0,...,63. index modulo4로 stage마다 독립 16 seed를 사용한다.
- 개발 선택: 62003+17i, i=0,...,15. ridge penalty 10, 50, 200 중 하나만 선택한다. 선택 기준은 cap512에서 10개 operator/world 셀과 3개 지연을 동일 가중한 평균 목적함수다. 두 cap에 같은 선택을 적용한다.
- 최종 평가: 43103+137i, i=0,...,15.
- Debug: 99963003.

후기 stage를 먼저 학습한다. 현재 stage의 target을 만들 때 미래 stage 정책은 다른 seed block에서 이미 학습된 상태다. world와 delay별 행은 같은 seed 안에서 의존하므로 독립 표본으로 세지 않는다.

소스, protocol, frozen 의존성을 개발 전에 잠근다. Debug 및 검증 뒤 선택 모델을 다시 잠그고 최종 평가한다. 최종 결과를 보고 penalty, feature, stopping, primary contrast를 바꾸지 않는다.

## 비교군과 판정

Primary 조건은 estimated p0256, cap512, delay0, 가격0.1, horizon1024이다. 각 seed 안에서 두 operator와 다섯 world를 먼저 평균한다. v10 continuation을 다음 네 비교군과 비교하며 paired t와 exact sign에 각각 Holm4 보정을 적용한다.

1. 이전 v9에서 학습한 frozen policy. known p0와 delay0에서 학습되어 이번 조건으로 이전되는 transfer 비교군이다.
2. v9 feature와 ridge10 구조를 동일한 새 학습 자료와 delay-aware target으로 다시 학습한 비교군.
3. fixed-certified512.
4. fixed-supervised512.

평균 차이가 -0.01 이하일 때 사전 지정한 실용 개선 기준을 통과한다. 95% 구간과 보정 p값을 별도로 보고하며, 유의성이 실용 기준을 대신하지 않는다. first-certificate, no-query, 지연24/96, cap2048, 조건별 결과는 탐색적 비교다. 여러 가격은 선택과 구매를 고정한 재가격 산정이며 가격별 정책 재학습은 아니다.

## 검증과 해석 한계

후보별 audit 독립성, 현재 prefix만 읽는 요청 trace, fixed 후보 불변성, 위험 분해의 항등식, 서비스/라벨 비용, 동일 정보 제약, 무라벨 상태의 prior/full 구별 불가능성을 검증한다. 개발 사례를 저장해 모델 fitting을 재생하고 최종 평가 CSV를 별도 프로세스에서 재생한다. 관측된 bound 또는 risk 실패가 나오더라도 결과를 숨기거나 해당 seed로 재튜닝하지 않는다.

위험 인증은 후보 선택 위험이 baseline보다 낮다는 계약이다. 총비용, fixed-supervised 대비 우월성, 전역 optimal stopping, 실제 에너지 데이터에서의 일반화는 보장하지 않는다. 유한 36 outcome 합성 세계의 동등 가중 성능이며 실제 prevalence를 추정한 것이 아니다.

## 선행 방법론

- Waudby-Smith and Ramdas, Estimating means of bounded random variables by betting: https://arxiv.org/abs/2010.09686
- Zecchin, Park and Simeone, Adaptive Learn-then-Test, ICML 2025: https://proceedings.mlr.press/v267/zecchin25a.html
- Ernst, Geurts and Wehenkel, Tree-Based Batch Mode Reinforcement Learning, JMLR 2005: https://www.jmlr.org/papers/v6/ernst05a.html

Bounded-mean betting, e-process 기반 순차 중단, 회귀를 통한 후진 정책 학습은 기존 방법론이다. 여기서 평가하는 기여는 후보의 고정/학습 구조를 이용한 continuation 응답 분해와 그에 따른 라벨 구매 의사결정이다.
