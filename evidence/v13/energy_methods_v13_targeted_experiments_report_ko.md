# 다섯 ENERGY 프로젝트 v13 표적 개선 실험 보고서

작성일: 2026-11-27, America/New_York.

## 1. 실행 범위와 최종 결론

v12에서 확인한 병목을 한 번에 하나씩 바꾸는 다섯 표적 실험을 구현하고, 개발 선택과 새 최종 seed 16개 평가를 완료했다. 기존 v12 원시 결과와 기준선은 읽기 전용으로 보존했다.

이번 다섯 후보 가운데 연구 기본값을 새로 교체할 만큼 실질적·통계적 근거를 확보한 후보는 없다. Market의 전체-window global guard는 v12 recent guard보다 좋아져 잔차 endpoint의 이득을 일부 회복했지만 raw residual endpoint보다 나빴고, v11 대비 0.5% 실용 기준의 동시 상한을 통과하지 못했다. Physical의 환경별 singleton은 IID에서 거의 1% 개선했으나 사전 1% 기준과 Holm 기준을 모두 통과하지 못했다. Device, Signal, Twin 후보는 각각 v12보다 악화, 무변화, 외부 악화로 판정됐다.

| 프로젝트 | 표적 변경 | 핵심 결과 | 판정 |
|---|---|---|---|
| DeviceGuard-Sense | 구매 경계 불확실성에만 감시를 집중 | v12 horizon 대비 macro J +0.130%, shift stress +0.574% | 기각 |
| MarketForge-QTR-Energy | recent worst-window guard를 whole-window global guard로 교체 | v12 recent guard 대비 MAE -0.286%; raw endpoint 대비 +0.043% | 부분 회복, 승격 보류 |
| SignalForge-QX-Acquire | n=32 조기종료 전 인증 reserve | 모든 delay에서 v12와 완전히 동일 | 무효, 기존 유지 |
| PhysicalTwin-Audit | mechanism×shift cell별 singleton 사전 선택 | IID -0.948%, correlated -0.167%; 실용/통계 기준 미달 | 기각, v12 유지 |
| TwinResolve-Interval | lower/upper 보정 강도 분리 | controlled -0.092%, external +0.120% | 기각, direct 유지 |

수치는 서로 다른 단위와 목적함수이므로 합산하지 않는다. 상세 통계는 `energy_methods_v13_experiment_comparisons.csv`에 있다.

## 2. 공통 실험 절차

1. v12의 강한 기준선과 정보 접근 계약을 고정했다.
2. 각 프로젝트에서 한 병목만 바꾸는 최소 후보를 구현했다.
3. 개발 자료가 필요한 Physical과 Twin은 개발 seed 4개에서 선택값을 고정했다. Signal은 v12 selection cases에서 reserve threshold를 고정했다. Market과 Device 후보는 사전 지정된 구조로 실행했다.
4. 프로젝트별 새 최종 seed 16개를 사용했다. 동일 seed 안의 조건·fold·scenario를 먼저 평균하고 seed를 독립 반복 단위로 삼았다.
5. 결과를 본 뒤 더 좋아 보이는 secondary arm으로 변경하지 않았다.
6. 비교 수치는 저장된 per-seed 원자료에서 독립 pandas/SciPy 코드로 다시 계산했다.

이 절차는 계산 재현성과 조건부 비교를 강화하지만 외부 모집단 일반화를 뜻하지 않는다. Market과 Twin은 기존 한 가구 target을 재사용했고, Device·Signal·Physical은 시뮬레이션 조건이다.

## 3. DeviceGuard-Sense

### 3.1 가설과 구현

v12 horizon monitor는 label이 유효 decision horizon 안에 성숙하지 못하는 query를 제거했다. v13은 여기서 더 나아가, 현재 conditional gain 추정의 1-SE 불확실성이 구매 임계값을 뒤집을 수 있는 사례만 monitor하고, 남은 decision impact의 근사치가 monitor 비용보다 클 때만 요청했다. 기존 v10 veto와 v12 horizon restriction은 유지했다.

### 3.2 결과

- heterogeneous 5조건 macro에서 v12 horizon보다 J가 0.1299% 높았다. 14/16 seed가 악화했다.
- after-current-audit shift에서는 v12보다 0.5742% 악화했고 16/16 seed가 나빴다. no-query보다도 12.16% 나빴다.
- 안정 AR1에서는 0.0462% 개선했으나 크기가 작았다. Seasonal의 0.0812% 개선은 불확정이었다.
- null response에서는 v12 및 no-query와 정확히 같았다.

감시 요청은 macro 평균 69.0개에서 13.1개로 줄었다. 그러나 deployment 구매는 8,503.8개에서 8,988.7개로 증가했고 MSE도 높아졌다. After-shift에서는 monitor 요청이 108.8개에서 19.5개로 줄었지만 deployment 구매가 11,897.8개에서 13,924.7개로 늘어 손실이 커졌다.

### 3.3 해석과 판정

경계 불확실성만 보는 monitor value는 실제 정책 전환의 순가치를 충분히 근사하지 못했다. Monitoring을 줄인 것이 더 나은 승인 정책으로 연결되지 않았고, label이 없는 동안 deployment 구매를 더 많이 허용했다. 후보는 기각하고 v12 anchor-monitor-horizon을 유지한다.

연속적인 위험 위반 감시는 관련 선행문제이지만, Timans et al.의 UAI 2025 방식은 별도의 위험·거짓경보 계약을 가진다. 이번 경험적 MSE/cost heuristic에 그 보장이 적용되지는 않는다: https://proceedings.mlr.press/v286/timans25a.html

## 4. MarketForge-QTR-Energy

### 4.1 가설과 구현

v12에서는 raw residual endpoint가 final recent guard보다 좋았다. v13은 residual HGB와 upstream prediction을 그대로 동결하고, 최근 절반과 전체 구간 중 나쁜 쪽을 최소화하는 recent guard 대신 전체 gate window의 MAE만 최소화하는 global scalar guard를 사용했다. 새 모델 용량은 추가하지 않았다.

### 4.2 결과

- Global guard는 v12 recent guard보다 0.2865% 낮은 MAE를 보였다.
- v11 input보다 0.5445% 낮았지만, 0.5% 실용 개선의 family-adjusted 동시 상한은 통과하지 못했다.
- Raw residual endpoint보다 0.0429% 나빴다. 11개 seed는 동률, 5개 seed는 악화했고 개선 seed는 없었다.
- Legacy full보다는 2.346% 개선했다.

즉 recent worst-window guard가 잔차 모델의 이득을 일부 지우고 있었던 가설은 지지됐다. 하지만 global guard 역시 raw residual endpoint의 이득을 완전히 보존하지 못했고, promotion gate는 false였다.

### 4.3 해석과 판정

전체 window만 사용하면 recent guard의 과도한 축소를 줄일 수 있지만, 현재 고정 가구에서는 추가 guard 자체가 residual endpoint보다 유리하지 않았다. v11 input을 연구 기본값으로 유지하고 global guard는 진단 후보로 보존한다. 다음 확증은 같은 가구의 guard 조정보다 새로운 가구·기간에서 endpoint 적용 여부를 검증해야 한다.

## 5. SignalForge-QX-Acquire

### 5.1 가설과 구현

weak prior-shift에서 v12가 n=32에서 미인증 종료한 사례를 줄이기 위해, stop 선택 시 가장 가까운 certificate upper가 threshold 안에 있으면 n=128로 이동하는 reserve rule을 추가했다. Threshold 후보 0, .02, .05, .1, .2를 개발 자료에서 delay별 선택했다.

### 5.2 결과

세 지연 0, 24, 96 모두 threshold 0이 선택됐다. Final에서 override가 한 번도 발생하지 않았고 v13 정책은 v12와 모든 seed에서 동일했다.

### 5.3 해석과 판정

현재 certificate upper 하나만으로는 조기 포기 사례와 불필요한 구매 사례를 구별하지 못했다. Positive threshold는 개발에서 평균 J를 악화했다. 이 후보는 기각한다. v12의 finite complete-plan 정책을 유지한다.

Adaptive batch size는 지연과 획득 비용을 함께 다루는 관련 연구주제지만, 이번 finite reserve rule은 Adachi et al.의 AISTATS 2024 알고리즘을 구현한 것이 아니다: https://proceedings.mlr.press/v238/adachi24b.html

## 6. PhysicalTwin-Audit

### 6.1 가설과 구현

v12는 개발에서 full-target gray7 하나를 선택해 singleton audit의 검정력을 높였다. v13은 mechanism×shift cell별로 singleton0–3 중 하나를 개발 seed에서 사전 선택했다. Audit 자료, t 계약, 총 144 pair 비용은 v12와 동일하게 유지했다.

### 6.2 결과

- IID에서는 v12 fixed singleton보다 MAE가 0.9476% 낮았다. Pointwise CI 상단은 거의 0이지만 Holm p는 0.050008이고 사전 실용 기준 1%를 통과하지 못했다.
- Correlated Gaussian에서는 0.1666% 개선에 그쳤고 7승 9패였다.
- IID 개선은 no-order/weak-order matched cell에 집중됐고 weak-order temperature-only에서는 악화했다.
- Correlated에서는 no-order matched/temperature-only가 좋아졌지만 strong-order temperature-only에서 큰 악화가 발생했다.

### 6.3 해석과 판정

Cellwise 선택은 일부 메커니즘에서 후보 부적합을 줄였지만, 개발 seed 4개에 대한 선택 분산과 cell 수 증가가 일반화 손실을 만들었다. IID 결과는 후속 연구 가치가 있는 near-miss지만 사전 기준을 통과하지 않았다. v12의 fixed gray7 singleton을 유지한다.

## 7. TwinResolve-Interval

### 7.1 가설과 구현

v12의 common strength를 lower/upper endpoint별 강도로 분리했다. 후보 pair는 (0,0), (.25,0), (0,.25), (.25,.25), (.5,0), (0,.5), (.5,.5), (1,0), (0,1), (1,1)이다. 같은 delayed histories, interval score, gate windows 및 direct fallback을 사용했다. 개발에서는 pair-conditional, c=0, margin=0이 선택됐다.

### 7.2 결과

- Controlled track에서 direct보다 0.0924% 낮은 score였으나 Holm p=0.0813, 실용 기준 0.5% 미달이었다.
- External household track에서는 direct보다 0.1196% 높았고 16/16 seed가 악화했다.
- External gate는 lower correction을 평균 0.198, upper correction을 0.029 사용했다. 즉 주로 lower endpoint만 움직였지만, direct를 이기지 못했다.
- 개발에서 선택되지 않은 c=.5 pair는 외부 평균에서 direct와 거의 같았으나, final 결과를 본 후 선택을 바꿀 근거로 사용하지 않았다.

### 7.3 해석과 판정

상·하단 자유도 추가가 기존 common-strength 병목을 해결하지 못했다. 오히려 개발에서 선택된 낮은 penalty가 외부에서 lower correction을 과도하게 적용했다. Latent direct를 기본값으로 유지한다.

온라인 conformal prediction은 coverage와 efficiency를 온라인 최적화로 다루지만, 이번 empirical delayed gate에 해당 이론이 자동 적용되지는 않는다: https://proceedings.mlr.press/v267/areces25a.html

## 8. 통합 통계와 채택 결정

| 프로젝트 | 주요 후보 대 기준 | 상대 변화 | 통계·실용 판정 | 최종 결정 |
|---|---|---:|---|---|
| Device | Boundary vs v12 horizon | +0.130% | 유의한 악화 | 기각 |
| Market | Global vs v12 recent guard | -0.286% | 통계적 개선, promotion 미달 | 진단 후보 |
| Signal | Reserve vs v12 | 0.000% | 정책 무변화 | 기각 |
| Physical IID | Cellwise vs fixed singleton | -0.948% | near-miss, 1% 미달 | 기각 |
| Physical Corr. | Cellwise vs fixed singleton | -0.167% | 미확정 | 기각 |
| Twin controlled | Pair vs direct | -0.092% | Holm·실용 기준 미달 | 기각 |
| Twin external | Pair vs direct | +0.120% | 유의한 악화 | 기각 |

이번 targeted v13에서 새 기본값은 없다. 이는 실험 실패가 무가치하다는 뜻이 아니다. Market에서는 recent guard의 정확도 비용을 분리했고, Physical에서는 cellwise selection이 IID에서 거의 1% 개선하는 동시에 correlated strong-order에서 불안정하다는 것을 확인했다. Device에서는 감시량 감소와 정책 개선이 다르다는 점을 확인했고, Signal에서는 certificate distance만으로 조기 포기 문제를 해결하지 못했다. Twin에서는 두 endpoint 자유도 증가가 외부 generalization을 개선하지 못했다.

## 9. 실행 오류와 검증

- Device와 Signal은 전체 시뮬레이션 후 보고용 dict 중복 key 오류가 발생했다. 원시 결과를 보존하고 summary 생성만 수정했다.
- Device의 ineligible sentinel에 대한 비유한 뺄셈 경고는 finite entry에서만 계산하도록 수정했다. 첫 seed 재실행은 기존 출력과 최대 1.42e-14 이내로 일치했다.
- Twin final은 asymmetric pair 변경 후 구 metadata key를 참조해 한 번 중단됐다. 정책·선택값은 바꾸지 않고 실행 경로만 수정했다.
- Twin inherited contract test도 common gate import를 pair gate로 갱신했으며, 원본 실패와 수정 전 소스를 보존했다. 12개 contract check가 통과했다.
- Device 10개 unittest와 전체 Python compile이 통과했다.
- Market/Twin 의사결정 JSON은 각각 v11 input과 latent direct 유지로 판정했다.

세부 내용은 `energy_methods_v13_experiment_verification.json`과 `energy_methods_v13_execution_notes.md`에 있다.

## 10. 후속 권고

1. Market은 guard를 더 튜닝하기보다 residual endpoint를 새 가구/기간에서 독립 검증한다.
2. Physical은 cellwise 선택을 확대하지 않고, v12 fixed singleton의 사전 후보 선택이 환경 변화에서 유지되는지 확인한다.
3. Signal은 certificate distance threshold보다 weak prior-shift와 stable/full-law를 구별할 수 있는 추가 observable을 찾는다.
4. Device는 monitor 수를 줄이는 것보다 monitor 결과가 deployment 구매를 실제로 바꾸는 순가치를 학습한다.
5. Twin은 lower/upper strength를 더 늘리지 않고 direct 대비 외부 score headroom이 충분한지 먼저 확인한다.

현재 근거로는 다섯 프로젝트 모두 기존 v12 기본값을 보존하는 것이 타당하다.

## 11. 참고 문헌

- Adachi et al., Adaptive Batch Sizes for Active Learning, AISTATS 2024: https://proceedings.mlr.press/v238/adachi24b.html
- Timans et al., On Continuous Monitoring of Risk Violations under Unknown Shift, UAI 2025: https://proceedings.mlr.press/v286/timans25a.html
- Areces et al., Online Conformal Prediction via Online Optimization, ICML 2025: https://proceedings.mlr.press/v267/areces25a.html
