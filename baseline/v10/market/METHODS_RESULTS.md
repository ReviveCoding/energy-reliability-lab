# ENERGY MarketForge v10: 구현, 외부 검증, 채택 판단

## 1. 결론

현재 증거에 따른 채택 적격성 판단과 과거 prior에 따른 강도 선택을 분리했고, 상태 빈도와 관측 origin의 가중 집중도를 분리하는 정규화를 구현했다. 사전에 고정한 후보는 `gate_e1_information`다. 새 UCI235 단일 가구의 2009년과 2010년 시간 블록에서 16개 seed, 32개 bank를 실제 CPU로 평가했다.

후보 평균 MAE는 0.318006003950 kW, 원래 강한 `legacy_gate`는 0.318024952660 kW다. 후보의 상대 변화는 -0.00595825%, deployment family Holm p=0.269786114다. 사전 최소 0.5% 개선과 유의성 기준을 모두 충족하지 못했다. fold 평균 1% 및 fold×state 평균 2% 손해 제한은 충족했지만 그것만으로 개선 성공이 되지는 않는다. 최종 판단은 기존 legacy 유지다. 최종 점수가 조금 더 좋은 다른 ablation으로 갈아타지 않는다.

2×2 실험에서 eligibility의 외부 결과 효과는 정확히 0이었다. 정보량 정규화는 mass 정규화보다 +0.00724183% 악화했다. factorial Holm p=0.001011872로 seed 변동에 대해 일관된 차이였으나 절대 차이는 0.000023028 kW에 불과하다. 통계적 일관성과 실질적 가치가 다름을 보여준다.

근거는 `results/rows.csv` 192행, `primary_comparisons.csv` 6행, `state_rows.csv` 576행이다. 아래 모든 primary 비교는 두 fold를 seed 안에서 동일 가중 평균한 16개 paired 값에 기초한다.

## 2. 무엇을 바꿨는가

기존 bank의 일곱 direction, direction selector, gamma 0부터 1까지 간격 0.05의 grid, 48-origin block, SE 계수 1.28, prior 강도 64를 보존했다. 새 신경망이나 새 direction을 추가하지 않았다. 하나의 bank와 선택 direction을 여섯 방법이 공유하므로 대조는 gate 변경에 집중된다. `gate_e0_mass`의 gamma는 각 bank에서 frozen v9 구현과 배열 완전 일치를 검사했다.

첫 변경은 적격성이다. 상태별 gamma=0을 항상 허용하고, gamma>0은 현재 gate 구간에서 계산한 `절대오차 차이 + 1.28 × block SE < -1e-12`일 때만 허용한다. 적격한 집합 안에서 기존 목적함수인 현재 증거 점수와 `alpha × (gamma-prior_gamma)^2`의 합을 최소화한다. prior_gamma는 더 이른 select 구간에서 추정한다. E0은 이 적격성 제약을 적용하지 않고, E1은 적용한다. gamma=0의 prior 상수를 모든 점수에서 빼기만 하면 argmin은 변하지 않는다. 실제 변경은 허용되는 gamma 집합을 바꾸는 것이다.

두 번째 변경은 prior 정규화다. 상태별 origin 가중치를 w_t라고 하면 기존 분모는 `sum(w_t)`, 새 분모는 `sum(w_t)^2 / sum(w_t^2)`다. alpha는 `64 × mean(abs(direction)) / 분모`다. 후자는 동일한 상태의 origin 가중치를 공통 양의 상수로 배율 변경했을 때 변하지 않는다. 모든 path probability의 임의 변경에 불변이라는 뜻은 아니다. 시간 상관을 제거한 독립 ESS도 아니다. 이름을 `weight_normalized_origin_count`로 기록했다.

이 설계는 regularization과 채택의 역할을 분리하는 공학적 개선이다. 선행연구 전체에 대한 최초성 주장은 하지 않는다. gate 라벨을 적격성 검사와 gamma 선택에 재사용하고 21개 후보를 비교한다. 현재 SE 점수를 확률적 위험 보증이나 유효한 confidence bound로 해석하지 않는다. 통계적으로 보정된 선택과 검정의 관계는 [Zecchin 등, Adaptive Learn-then-Test, ICML 2025](https://proceedings.mlr.press/v267/zecchin25a.html)를 참고했으나 그 논문의 절차나 보증을 구현한 것은 아니다.

## 3. 새 자료와 시간 계약

공식 출처는 [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption), DOI [10.24432/C58K54](https://doi.org/10.24432/C58K54), CC BY 4.0이다. 원본 ZIP은 `external_data/household_power_original.zip`, SHA256 `9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff`다. 원자료 2,075,259분을 좌측 폐구간의 10분 평균 207,527행으로 집계했다. 원자료 범위는 2006-12-16 17:24부터 2010-11-26 21:02까지다. 자세한 provenance는 `external_data/SOURCE.json`과 `prepare_data.py`에 있다.

타깃은 다음 여섯 10분 구간의 평균 active power를 평균한 다음 한 시간 평균 kW다. 에너지 Wh가 아니다. 다음 여섯 bin 모두 각 10개의 실제 관측을 가진 경우만 평가한다. 원자료 전체에서 불완전 타깃 bin은 2,663개다. 입력의 과거 결측만 forward fill하고 미래값 보간이나 backward fill은 하지 않는다. 타깃의 완전 관측 여부에 따른 complete-case 평가이므로, 타깃이 관측되지 않은 모든 운영 상황까지 검증한 것은 아니다.

입력은 과거 active power lag1/lag6/lag144와 과거 6/24-bin 평균, 시각·주말·이전 meter 결측 지표, 보조 전기 센서 다섯 개다. 보조 센서는 reactive power, voltage, sub-metering 1/2/3이다. fresh는 t-1, delayed는 t-7, unavailable은 훈련 평균으로 대체한다. active power meter의 과거값은 t-1에 이용 가능하다고 가정한다. 이는 보조 전기 센서의 가용성 실험이며 기상자료 검증이 아니다. 실제 배포시각이나 revision archive가 없는 자료이므로 운영 지연은 모델링한 가정이다. 원자료의 현지 시각을 그대로 사용하며 UTC/DST 변환을 주장하지 않는다.

| fold | 훈련 | 개발 | 최종 test | 훈련/개발/test origin 수 |
| --- | --- | --- | --- | --- |
| year2009 | 2007년 | 2008년 | 2009년 | 51,897 / 52,596 / 52,027 |
| year2010 | 2007~2008년 | 2009년 | 2010-01-01~2010-11-26 | 104,498 / 52,027 / 45,652 |

같은 정해진 chronology에서 2009년 결과가 다음 2010년 개발 구간에 들어가는 것은 사전 rolling 계약이다. 2009년 최종 성능을 보고 알고리즘을 고르거나 변경하지 않았다. 각 fold의 개발 구간은 base 30%, select 35%, gate 35%로 나누고 경계에서 예측 horizon에 맞춘 5-origin purge를 사용한다. 최대 훈련 타깃 시각은 개발 시작보다, 최대 개발 타깃 시각은 test 시작보다 엄격히 이르다. gate origin 수는 18,409/18,210, select origin 수는 18,404/18,204다.

v9에서 이미 사용한 Tetouan은 개발·회귀 확인용으로만 남겼다. debug seed 99961002는 축소 bank였고, 선택 가능한 최종 후보와 파라미터는 성능 기반 선택 없이 고정했다. 선택적 Tetouan 12-bank 개발 작업은 완료된 5-bank를 보존하고 중단했다. 새 UCI235 최종 source/data/protocol hash 고정 시각은 `PROTOCOL_LOCK.json`의 2026-11-26T16:57:41.731876+00:00이다. 최종 seed는 42103+137i, i=0,...,15이며 개발 seed와 겹치지 않는다.

## 4. 사전 대조 결과

| 방법 | 두 fold 평균 MAE, kW | legacy 대비 변화 | 해석 |
| --- | --- | --- | --- |
| ridge | 0.339056363 | +6.613132% | 선형 기준선 |
| legacy_gate | 0.318024953 | +0.000000% | 원래 강한 기준선 |
| gate_e0_mass | 0.317982976 | -0.013199% | v9 prior 동치 arm |
| gate_e1_mass | 0.317982976 | -0.013199% | current eligibility만 추가 |
| gate_e0_information | 0.318006004 | -0.005958% | 정규화만 변경 |
| gate_e1_information | 0.318006004 | -0.005958% | 사전 고정 후보 |

| 사전 대조 | 평균 차이, kW | 상대 변화 | 점별 95% CI, kW | Holm p | 승/무/패 |
| --- | --- | --- | --- | --- | --- |
| eligibility_mass | +0.000000000 | +0.000000% | [+0.000000000, +0.000000000] | 1 | 0/16/0 |
| eligibility_information | +0.000000000 | +0.000000% | [+0.000000000, +0.000000000] | 1 | 0/16/0 |
| normalization_e0 | +0.000023028 | +0.007242% | [+0.000012716, +0.000033339] | 0.0010118719 | 1/2/13 |
| normalization_e1 | +0.000023028 | +0.007242% | [+0.000012716, +0.000033339] | 0.0010118719 | 1/2/13 |
| candidate_vs_legacy | -0.000018949 | -0.005958% | [-0.000054194, +0.000016297] | 0.26978611 | 3/13/0 |
| candidate_vs_old_prior | +0.000023028 | +0.007242% | [+0.000012716, +0.000033339] | 0.00050593596 | 1/2/13 |

음수 차이가 개선이다. eligibility 두 대조와 정규화 두 대조는 factorial family 4개로 Holm 보정했다. 고정 후보의 legacy/v9-prior 대조 두 개는 별도 deployment family로 Holm 보정했다. CI는 점별 95% paired-t 구간이며 동시신뢰구간이 아니다. exact sign 검정과 보정값도 `primary_comparisons.csv`에 있다. 후보 대 legacy는 3승·13무·0패지만 non-tie가 3개뿐이므로 sign p=0.25다. 정규화 대조는 1승·2무·13패다.

후보가 ridge보다 6.208513% 낮은 MAE를 보인 비교는 탐색적 참고다. legacy가 이미 대부분의 ridge 대비 개선을 달성하므로 이를 새 eligibility/정규화의 성과로 계산해서는 안 된다. 기준선 선택을 바꾸지 않는다.

### 사전 손해 제한

| fold | 후보 MAE | legacy MAE | 전체 변화 | fresh 변화 | delayed 변화 | unavailable 변화 |
| --- | --- | --- | --- | --- | --- | --- |
| year2009 | 0.322566278 | 0.322566278 | +0.000000% | +0.000000% | +0.000000% | +0.000000% |
| year2010 | 0.313445730 | 0.313483627 | -0.012089% | -0.012119% | -0.010670% | -0.012803% |

최악 fold 평균 변화는 +0.000000%, 최악 fold×state 평균 변화도 +0.000000%다. 두 제한은 통과했지만 최소개선 및 통계적 근거 제한을 통과하지 못했으므로 전체 채택은 거절이다. 여기서 제한은 관측한 fold/state 평균에 대한 규칙이다. 개별 origin이나 개별 seed 손해의 확률적 보증이 아니다.

## 5. 원인 진단과 실제 남은 개선 폭

이 절은 사전 primary 대조 이후 계산한 탐색적 진단이다. 정책·threshold·seed·자료 선택에는 사용하지 않았다.

eligibility가 평균을 바꾸지 않은 이유는 선택점이 이미 조건을 만족했기 때문이다. `gate_rows.csv`에서 E1+information은 96개 bank×state 점 전부 gamma>0이며 현재 증거 점수 최댓값도 -0.005598522462로 음수다. E0의 선택점 역시 모두 음수다. E1 후보 grid의 양의 gamma 1,920개 중 5개만 부적격이었다. 모두 year2009 seed42925의 delayed 상태 gamma 0.80~1.00에 해당하며 원래 argmin이 아니었다. E1 두 arm 전체에서는 192개 선택점 모두 증거 조건을 만족했다. 이 자료에서 fallback 차이를 입증한 것은 아니다. 합성 단위 검사에서는 해로운 prior가 E0의 양의 gamma를 유도하는 반례를 만들고 E1이 0을 선택함을 확인했다.

정규화는 희귀 상태에서 prior를 크게 약화했다.

| gate fold/state | weighted mass | 정규화 origin 수 | 기존 prior / 새 prior |
| --- | --- | --- | --- |
| year2009/delayed | 920.45 | 18409.00 | 20.000 |
| year2009/fresh | 16259.95 | 18395.87 | 1.131 |
| year2009/unavailable | 1228.60 | 16363.57 | 13.319 |
| year2010/delayed | 910.50 | 18210.00 | 20.000 |
| year2010/fresh | 16087.35 | 18197.09 | 1.131 |
| year2010/unavailable | 1212.15 | 16186.70 | 13.354 |

delayed 상태의 기존 prior는 새 prior의 20배다. unavailable은 약 13.3배다. fresh는 약 1.13배로 차이가 작다. 실제 후보와 E1+mass의 gamma가 달라진 경우는 fresh 0/32, delayed 15/32, unavailable 11/32이다. 예측 hash가 달라진 bank는 18/32다. 전체 MAE에서 정보량 정규화가 나빠졌다는 결과는 빈도와 정보량의 분리가 모든 데이터에서 더 좋은 regularization을 만든다는 주장을 지지하지 않는다. 이 실험에서는 더 강했던 기존 prior가 작은 일반화 이득을 주었다.

후보와 legacy의 예측 hash가 다른 bank는 3/32뿐이다. 상태별 gamma 변경도 각각 fresh 1회, delayed 1회, unavailable 1회다. year2009는 모든 평균이 같고 미세한 차이는 year2010에만 있다. 구조적 변경의 크기와 최종 행동 변화의 크기를 구분해야 한다.

평가전용 test oracle은 개선 폭의 제한을 보여준다. `diagnostics.csv`, `method==legacy_gate` 32행에서 선택 direction에 대한 상태별 연속 gamma oracle 평균은 0.317159779056 kW, 일곱 direction 전체에서 test 정답으로 고른 oracle 평균은 0.316959016939 kW다. legacy 대비 각각 0.272046%, 0.335174% 여지다. selector가 최선 direction을 놓친 bank는 5/32이고 그 평균 gap은 0.000200762118 kW다. oracle은 frozen MAE 함수의 [0,1] 범위 연속 최적값이며 test 정답을 쓰므로 배포 가능한 방법이 아니다.

이 고정 bank와 bank별 단일 direction, 상태별 상수 gamma 클래스에서는 test 정답으로 방향과 gamma를 고르더라도 평균 개선 가능 폭이 사전 0.5% 기준보다 작았다. gamma gate만 바꾸며 같은 실험을 반복하는 우선순위는 낮다. 더 큰 개선을 목표로 한다면 새 정보나 더 좋은 direction을 추가한 뒤 새 시간·가구 검증을 별도로 설계해야 한다. 이번 결과로 기준을 낮추거나 후보 bank를 추가한 최종 재평가는 하지 않았다.

## 6. 통계적 해석의 범위

독립 반복 단위는 고정된 시계열에 대한 16개의 계산 seed다. 두 연도를 먼저 seed 내부에서 평균했다. 32 bank를 독립 표본 32개로 계산하지 않았으며, 수만 origin을 독립 반복으로 계산하지도 않았다. 단일 가구이므로 16가구나 서로 독립인 16개 환경의 근거가 아니다. 계절성과 meter 특성, 겹치는 훈련/개발 자료, 시간 상관은 남는다. paired-t CI와 p는 이 고정 데이터에서 seed에 따른 변동을 요약한다. 모집단 가구, 새 기관, 미래 변동에 대한 불확실성은 포함하지 않는다.

누출 검사는 선택에 test 타깃 0개 사용, test 타깃 교란 시 gamma 불변, 공통 bank/direction, 훈련·개발·test chronology, gamma=0 가능성, E1의 nonzero current evidence 조건을 확인했다. 이 검사는 보증 정리의 대체물이 아니다. 특히 gate 점수의 1.28 SE가 실제 선택 후 위험 한계를 제공한다고 주장하지 않는다.

## 7. 계산과 검증

최종 bank 32개는 총 1,638,400개의 warmup 신경망 update를 수행했고 bank당 일곱 direction과 네 ridge penalty를 사용했다. 여섯 gate arm은 bank를 공유하며 추가 gate용 신경망 update는 0이다. gate label 수와 연산량은 `results/costs.csv` 32행에 기록했다. 라벨 구매 비용이나 서비스 지연의 경제적 비용을 모델링한 실험은 아니다. 자원 경합과 중단이 있었으므로 elapsed time을 알고리즘 속도 우위로 사용하지 않는다.

사전 지정 year2009/year2010 각각 첫 seed42103과 마지막 seed44158, 총 4 bank를 독립 재실행했다. 각 bank의 여섯 원자료 CSV와 decisions JSON이 최종 checkpoint와 SHA256 바이트 일치했다. 32-bank 전부를 재학습한 것은 아니다. 전체 최종 192행과 6개 primary 대조는 별도로 다시 집계하여 paired-t, exact sign, Holm 보정을 검증했다. state contribution의 합이 전체 MAE와 일치함을 확인하고 8개 단위 검사를 통과했다. `VERIFICATION.json`, `TESTS_FINAL.log`, `verify_subset.py`가 증거다.

실행 실패와 과학적 미달은 별도로 보존했다. 선택적 개발 중단, 6-bank 완료 후 순차 실행의 의도적 중단, ProcessPool의 BrokenProcessPool, 독립 shard1의 exit137, 자원 안정화를 위한 shard2의 의도적 중단이 있었다. 강제 종료 원인은 확정하지 않았고 메모리 압박은 가능성으로만 기록했다. 이후 완료 checkpoint를 보존하고 독립 exec shard를 최대 2개로 재개했다. final source/protocol을 바꾸지 않고 처음 정한 fold/seed 순서로 CSV 본문을 바이트 병합했다. 실행 예외 기록은 `EXECUTION_FAILURES.json`, 각 output의 `FAILURE.json`, `SHARD_PLAN.json`, `SHARD_PROGRESS_*.json`에 있다. 누락된 32 bank는 없으며 원래 보존 6 bank의 hash를 병합 때 다시 검사했다.

메타데이터 표현 오류 한 건도 숨기지 않았다. frozen data constructor에서 상속된 `metadata.primary_metric=standardized_target_MSE` 문자열이 남아 있다. 실제 v10 평가는 `rows.csv`의 `objective=native_mae`, `native_unit=kW`와 source의 `abs(pred-y)` 계산을 따른다. `Wh_mae`도 물리 단위가 아닌 과거 내부 식별자다. `RESULTS_SCHEMA.json`에 수치와 잠긴 원본을 바꾸지 않는 해석 정정을 남겼다. MSE 결과를 MAE로 재명명하거나 변환한 것은 아니다.

## 8. 다음 판단

legacy를 유지한다. 새 eligibility는 해로운 prior가 현재 evidence를 압도하는 구조를 차단하는 구현상 방어장치로 남길 수 있지만, 이번 외부 데이터에서 추가 이득이나 확률적 안전성을 입증하지는 못했다. 정규화는 분리해야 하는 개념을 더 명확히 만들었지만 성능 개선 근거는 없다. 현재 bank의 작은 oracle 여지를 고려하면 다음 연구는 gate의 파라미터 반복 조정보다 새로운 예측 정보, direction 품질, 다른 가구·운영시점 검증에 초점을 두는 것이 타당하다. 모든 변경과 검증은 오프라인 연구 범위이며 실제 서비스 배포를 의미하지 않는다.

## 산출물과 정확한 재현 근거

기준 디렉터리는 `/workspace/scratch/175692e40ad2/work/energy_method_lab/v10/market`다. 코드와 protocol은 이 디렉터리에, frozen 의존 파일은 `DEPENDENCIES.json`에, 결과는 `results/`에, 실제 4-bank 재현은 `reproduction_subset/`에 있다. 주요 raw는 `rows.csv`, `state_rows.csv`, `gate_rows.csv`, `gate_curve.csv`, `diagnostics.csv`, `costs.csv`, `decisions.json`이다. primary 비교와 seed 단위 값은 `primary_comparisons.csv`, `macro_per_seed.csv`, `factorial_per_seed.csv`다. `KEY_FINDINGS.json`은 위 해석에 사용한 필터·분모·판단을 기계 판독 가능한 형태로 제공한다. 절차는 `REPRODUCE.md`에 있다.
