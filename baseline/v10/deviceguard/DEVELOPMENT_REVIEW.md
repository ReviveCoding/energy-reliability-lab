# DeviceGuard v10 개발 선택 기록

최종 seed를 실행하기 전의 개발 기록이다. 개발 seed는40103,40240,40377,40514이며 최종41103+137i와 겹치지 않는다. 주개발 slice는 heterogeneous, budget0.5, price0.02이다.

## 초기 시도 보존

`development`는8가구의 가구별 gain/score ratio를 단순평균하고1.28SE를 빼서 양수인 상태만 허용한 초기 구현이다. 원설정은`development_initial_protocol.json`에 있다. 현재 코드의`audit_evidence`는`evidence_estimator`가 없으면 이 초기 추정기를 재현한다. `debug_99961001`과`debug_optimized_99961001`은 단위비용 fast 구매의 정확한 벡터화 전후 결과이며 동일 선택·손실을 확인한다.

8가구 SE gate는 AR1과 seasonal에서 충분히 유익한 구매를 자주 차단했다. 현재 감사 뒤에 바뀌는 조건은 감사 시점에 변화가 없으므로 실패했다. 초기 개발 결과는 삭제하거나 성공 결과로 대체하지 않았다.

## 한 번의 개발 확장

최대32가구,2상태,4calendar strata,fast 센서만 사용하여 최대비용768을 예약했다. 실제로 구매하는 서로 다른 label은 중복 청구하지 않는다. 이전32가구 pilot의 약2917비용보다 작다. gain 총합/score 총합의 pooled ratio와 가구 단위 영향함수 SE를 계산한다. 이는 경험적 작업모형이며 통계적 위험 인증이 아니다.

`development_h32`에서 같은 감사·비용으로 비교한 결과는 다음과 같다.

| 방법 | AR1의 sensitivity 대비 | Seasonal의 sensitivity 대비 | 감사 이전 shift에서 none 대비 |
|---|---:|---:|---:|
| H32 mean gate | 약+0.085% | 약+0.119% | +0.0661%, 전부 감사비용 |
| H32 SE gate | +1.2854% | +1.8777% | +0.0661%, 전부 감사비용 |

SE gate는 사전 안정 slice 최대1%손해 기준을 충족하지 못했다. 이에 최종 후보를 H32 pooled ratio의`audit_gate_mean`으로 고정한다. SE gate와 paid-no-gate는 같은 감사·예산에서 식별 대조로 남긴다. H8과 H32를 비교할 때 표본 수와 추정기가 함께 달라졌으므로 그 차이를 표본 수만의 효과라고 부르지 않는다.

H32 mean gate도 감사 뒤에 새 변화가 생기는 조건에서는 실패한다. 현재 모집단의 별도 감사 cohort를 관측하고 label이 성숙한 뒤 다음 batch를 시작할 수 있다는 계약에 한정한다. 기다리는 기회비용은 MSE+획득단가 목적값에 들어 있지 않으며, 실제 시간과 대기 간격을 별도 기록한다.

최종평가에서는 후보, 임계값, 표본 수를 바꾸지 않는다. 결과가 실패하면 기본 sensitivity/none 및 기존 source-screen을 유지한다.
