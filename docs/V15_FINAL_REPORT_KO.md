# v15 다섯 프로젝트 최종 구현·평가 통합 보고서

작성일: 2026-11-30

본문의 상대 증거 경로는 소스 ZIP의 `energy-v15/docs/`를 기준으로 한다. 단독 보고서와 함께 소스 및 필요한 raw ZIP을 받으면 같은 증거 경로를 복원할 수 있다.

## 1. 최종 결론과 판정의 의미

다섯 후속 알고리즘을 구현하고 새 개발 12 seed, 선택 12 seed, 최종 24 seed로 평가했다. 소스·설정 고정 후 최종은 프로젝트마다 한 번 실행했다. 모두 기존 기본값을 유지한다. 실행 실패가 아니라 원래 승격 조건을 전부 만족한 프로젝트가 없기 때문이다.

| 프로젝트 | v15에서 실제 구현한 변화 | 최종 선택 정책 | 기존 기본값 대비 핵심 결과 | 최종 판정 |
|---|---|---|---|---|
| Device | 최근에 성숙한 유료 증거로 추가 수집을 거부하는 가구 단위 판단 | `fresh_recent` | J 0.0835624% 개선, 0.5% 요구 미달. after-audit 조건에서 무수집 대비 J 11.1055% 악화 | v12 유지 |
| Market | 직접 예측 expert와 실제 경과시간을 반영한 지연 피드백 가중 | `time_direct_h168` | v11 대비 MAE 0.5705233% 개선. res3의 fresh 상태에서 raw residual 대비 1.8071941% 악화 | `v11_input` 유지 |
| Signal | 수집 가치의 인증·학습·대기·라벨비용 분해와 별도 이웃 추정 | `component_safe`, 모든 지연에서 고정 v14로 복귀 | v14와 정확히 동일. v12 대비 지연 0·96의 J 개선은 각각 0.0005078125, 0.0008333333 | v12 유지 |
| Physical | 학습용 연속 검증 손실을 목표로 하는 관측 가능 hard routing과 seed 안정성 검사 | `safe_depth1` | 두 계약 모두 Gray7과 정확히 동일. MAE 개선 0% | `v12_gray7` 유지 |
| Twin | 하단·상단 endpoint를 따로 조정하고 성숙한 과거 tail 손실로 제한 | `tail_separate` | controlled score 0.0713660%, external score 5.9634405% 개선. controlled 0.5% 요구 미달 | `latent_direct` 유지 |

유의성, 실용효과, 조건별 비악화, 정보·비용 계약은 각각의 요구다. Device·Twin은 실용효과, Market은 조건별 손해가 막혔다. Signal·Physical은 새 방법의 선택 근거가 부족해 각각 고정 v14·Gray7을 유지했다.

근거: [통합 독립 검증](../artifacts/v15/integration/INTEGRATED_VERIFICATION.json), [18개 주 비교 원표](../artifacts/v15/integration/primary_comparisons.csv), 각 프로젝트의 `artifacts/v15/{project}/final` 독립 검증 보고서.

## 2. 공통 설계와 변경하지 않은 승격 기준

### 2.1 새 seed와 최종 평가의 분리

`config/v15_seed_registry.json`에는 프로젝트마다 debug 4개, development 12개, selection 12개, final 24개, calibration 4개를 등록했다. 다섯 프로젝트 전체에서 280개 ID가 서로 다르고 v14 등록 ID와도 겹치지 않는다. 주 평가용 ID는 프로젝트당 48개, 전체 240개다. 나머지 40개는 debug·calibration 용도이며, 등록된 280개를 모두 주 실험에 실행했다는 뜻이 아니다.

개발은 학습·설계, 선택은 유한 후보 선택 또는 복귀에 사용했다. 정책·비교군·데이터·파라미터·통계 기준을 잠근 후 최종을 실행했고, 결과를 본 뒤 ablation으로 교체하지 않았다. 고정 v14도 같은 새 bank에서 평가했다. 과거 표와 새 표의 수치를 직접 비교한 것이 아니다.

근거: [v15 통합 계획](../plans/v15-integration.md), [seed registry](../config/v15_seed_registry.json), [공통 실험 계약](../docs/EXPERIMENT_CONTRACT.md).

### 2.2 고정된 기준

| 프로젝트 | 유지한 주요 승격 조건 | 이번 최종 결과에서 막힌 조건 |
|---|---|---|
| Device | v12 대비 J 0.5% 이상 개선, 주 비교 Holm, 안정 조건 손해 1% 이내, shift 조건 무수집 대비 손해 0.5% 이내, 비용·성숙시점 준수 | 실용효과, shift 손해 |
| Market | v11 대비 MAE 0.5% 이상 개선, raw 대비 허용 손해 0.1% 이내, 두 주 비교 Holm, 가구·가구상태별 손해 1% 이내, 정보·시점 계약 | 가구·상태별 손해 |
| Signal | 지연 0·96에서 v12 대비 J 절대 개선 0.01 이상 및 Holm, weak-prior wrong-stop의 엄격한 개선, 최대 cell 손해 0.02 이내, stable/full-law 이익 보존 | 절대 실용효과, wrong-stop 엄격 개선 |
| Physical | IID·correlated 계약별 Gray7 대비 MAE 1% 개선과 동시 실용효과 경계, Holm, 원래 144 pair 예산·물리제약·독립 audit·harm calibration | 개선량 0%, 실용효과와 Holm |
| Twin | controlled·external 두 track 모두 score 0.5% 개선 및 동시 실용효과 경계, Holm, 원래 tail·phase·시점 조건 | controlled 실용효과 및 두 track 동시 실용효과 조건 |

Signal의 0.01은 J 절대 차이다. Physical·Twin의 실용효과 상한은 차이의 일반 95% CI와 다르다. CI가 0 아래여도 요구 개선폭을 입증하지 못할 수 있다.

근거: 각 프로젝트의 [Device 계획](../plans/v15-device-stale-evidence.md), [Market 계획](../plans/v15-market-time-aware-direct.md), [Signal 계획](../plans/v15-signal-component-value.md), [Physical 계획](../plans/v15-physical-observable-routing.md), [Twin 계획](../plans/v15-twin-tail-constrained.md) 및 각 프로젝트의 프로토콜·선택·잠금 파일.

### 2.3 통계 단위와 해석

seed 내부 조건을 먼저 평균하고 24 seed의 후보−기준 차이를 짝지어 검정했다. 시간행·가구행·audit·trace는 별도 독립 표본이 아니다. 아래 Δ는 후보−기준으로 음수가 개선이며, 개선율은 기준 대비 감소 비율, W/T/L은 seed 평균의 승리/동률/패배다.

주 비교는 Device 3, Market 2, Signal 9, Physical 2, Twin 2로 18개다. Holm은 Signal의 지연별 3가족과 나머지 프로젝트 각 1가족, 총 7가족이다. 18개 전체의 단일 보정이나 프로젝트 간 결합 p값은 없다. 추가 harm·mechanism 가족과 기술 통계는 별도다.

t와 sign 검정도 다르다. Device의 v12 대비 Holm p 0.0057529와 sign p 0.1153183, Twin controlled의 0.0286710과 0.0639147을 함께 보존했다. 평균 차이의 유의성이 모든 seed의 일관된 우위를 뜻하지 않는다.

근거: [통합 주 비교 CSV](../artifacts/v15/integration/primary_comparisons.csv), [독립 검증 구현](../scripts/verify_v15_integrated.py).

## 3. Market·Twin 외부 평가의 모집단과 관측 범위

두 프로젝트는 OPSD household_data 2020-04-15 배포본의 같은 새 가구 res3·res4를 사용했다. 기존 res5·res6을 제외한 res1~res4에서 최소 유효 target, 최종 전후반 관측, Twin calibration 가용성만으로 선정했다. 예측오차·target 분포는 선정 기준이 아니다.

| 가구 | 2016 H1 유효 target | 2016 H2 유효 target | 2017 H1 최종 | 최종 전반 | 최종 후반 | 선택 |
|---|---:|---:|---:|---:|---:|---|
| res1 | 4,360 | 4,269 | 1,702 | 1,702 | 0 | 제외 |
| res2 | 3,212 | 4,371 | 759 | 759 | 0 | 제외 |
| res3 | 2,829 | 4,321 | 4,344 | 2,172 | 2,172 | 포함 |
| res4 | 3,519 | 2,673 | 4,288 | 2,116 | 2,172 | 포함 |

최종은 2017-01-01~2017-07-01 직전의 4,344시간, 중간은 2017-04-01 12:00 UTC다. res4의 유효하지 않은 target 56개도 시간축을 보존하고 채우지 않았다. 깨끗한 인접 누적계 차분으로 kWh target을 만들고 결측·보간·reset·음수 차분을 배제했다. native 가용시점은 UTC 시간 버킷의 시작 시각+1시간, 즉 버킷 종료 시각이다.

개발·선택은 같은 2016 H2에 다른 seed를 사용하고 최종은 2017 H1 시간 holdout이다. 각 가구의 과거를 적합했으므로 zero-shot이 아니다. n=24는 두 고정 가구에 조건부인 계산·release 반복이며 24가구가 아니다. Market·Twin을 합쳐 네 가구로 세지 않는다.

Market은 개발·선택에서 2016 Q1 upstream fit, Q2 endpoint/gate fit, H2 평가를 사용하고, 최종에서는 H1 upstream fit, H2 endpoint/gate fit, 2017 H1 평가를 사용한다. 원래 5 clock purge를 유지했다. Twin은 과거 적합과 calibration을 분리하고 최종에서 고정된 2016 모델 바이트를 재사용했다. release 지연·편향은 실험에서 주입한 것이며 실제 사업자의 과거 수정·장애 로그를 재현한 것은 아니다.

새 자료는 이전 후반 관측 공백을 해결하지만 다양한 가구·지역·설비로의 일반화 근거는 아니다.

근거: [외부 데이터 계약](../config/v15_external_contract.json), [성능 비사용 eligibility 결과](../config/v15_external_eligibility.json), [Market 최종 검증](../artifacts/v15/market/final/independent_verification.json), [Twin 외부 처리 소스](../v15/twin/external.py).

## 4. Device: 오래된 증거로 계속 구매하는 문제

### 4.1 구현과 정보 경계

v12의 monitor 일정·anchor·learner·reserve·가격을 유지하고 추가 수집 전 최근 유료 증거를 검사한다. 관측 가능한 상태 안에서 paired gain−가격을 가구별로 묶는다. `fresh_recent`는 도착 기준 최근 8 clock과 최소 4가구를 요구하며 평균+1.645 표준오차가 음수면 구매를 거부한다.

도착시각 < 결정시각을 엄격히 지키고 초기 audit를 제외한다. 지원 부족 시 정확히 v12, 새 자료 성숙 시 재판단하며 닫힌 anchor는 열지 않는다. 다른 후보 `fresh_cumulative`는 전체 성숙 자료와 최소 8가구를 사용한다. 개발 선택·selection 검증 후 window를 고정했다.

이 상한은 반복 관찰 전체의 순차적 안전 보증이 아니며 미래 shift 차단을 보장하지 않는다.

근거: [Device 구현](../v15/device/methods.py), [Device 인계 문서](../v15/device/HANDOFF.md), [최종 요약](../artifacts/v15/device/FINAL_SUMMARY.json).

### 4.2 최종 주 비교와 조건별 손해

주 결과는 heterogeneous response의 5개 조건 평균이며, budget 0.5, price 0.02다. 목적함수는 원래 정의인 `J = MSE + 0.02 × 실제 총비용 / decision cases`다. 아래 세 비교에서 후보 평균 J는 모두 0.540655358434다.

| 기준 | 기준 J | ΔJ | ΔJ의 95% CI | Holm p | W/T/L |
|---|---:|---:|---|---:|---|
| v12 horizon | 0.541107520998 | −0.000452162564 | [−0.000759378563, −0.000144946564] | 0.005752907 | 14/4/6 |
| sensitivity | 0.558457378653 | −0.017802020219 | [−0.018644739729, −0.016959300709] | 3.673021e−23 | 24/0/0 |
| none | 0.551024900227 | −0.010369541793 | [−0.011788611099, −0.008950472487] | 3.891638e−13 | 24/0/0 |

v12 대비 개선율은 개발 0.1089199%, 선택 0.1070647%, 최종 0.0835624%다. 방향은 유지되었지만 어느 단계에서도 원래 0.5%의 실용효과에 이르지 못했다.

| 조건 | v15 J | v12 J | none J | 최종 해석 |
|---|---:|---:|---:|---|
| AR1 | 0.481106768 | 0.480750691 | 0.521415932 | v12 대비 0.074067% 악화 |
| seasonal | 0.354457397 | 0.353538844 | 0.435349270 | v12 대비 0.259817% 악화 |
| regime | 0.561088067 | 0.561088067 | 0.561088067 | 동일 |
| post-sentinel | 0.616889266 | 0.616889266 | 0.616478341 | none 대비 0.066657% 악화 |
| after-audit | 0.689735295 | 0.693270736 | 0.620792891 | v12 대비 0.509966% 개선, none 대비 11.105540% 악화 |

사후 산술 분해상 macro 이익은 after-audit에서 생기고 안정 조건 손해가 일부 상쇄한다. 독립 인과 실험은 아니다. after-audit MSE 0.682620517 자체가 none 0.620792891보다 높고 가격항 0.007114778도 추가된다. 구매비용만의 문제가 아니며 24 seed 모두 none에 패배했다.

안정 조건 손해 한도는 통과했고, 가장 큰 sensitivity 대비 안정 조건 손해는 seasonal의 0.8022044%다. 그러나 shift 조건의 none 대비 0.5% 한도는 크게 넘었다. 평균 J의 유의성과 이 손해를 함께 보존해 `retain_v12`로 판정했다.

근거: [Device 주 비교](../artifacts/v15/device/final/comparisons.csv), [조건·방법별 평균](../artifacts/v15/device/final_method_condition_summary.csv), [독립 판정](../artifacts/v15/device/final/independent_verification.json).

### 4.3 비용과 기존 v14 비교

고정 v14 `mpv_safe` J는 0.541043028648이며 v15가 0.0716524% 좋다(mechanism Holm p=0.02917594). `fresh_cumulative` J는 0.540807874423이고 v15와의 Holm p=0.05937654다. 강한 비교군 전체에 대한 명확한 우위는 아니다.

주 분석 120개 seed-condition에서 monitor 요청 8,520건, distinct label 8,493개, pending 0개다. query 중복 7,397건, 추가 query cost 1,123, label cost 16,986이며 지원 판단은 910/2,190이다. action flip 26,867회는 결정 내부 횟수로 순비용 절감 건수가 아니다.

원래 deferrable batch J는 launch 기회비용을 제외하며 대기 clock을 별도 기록한다. 559.883초는 비교군·저장을 포함한 연구 실행시간이다. 결과 3,960행, receipt 89,560행, 계약 테스트 13개는 n=24와 다르다.

근거: [유료 관측 기록 요약](../artifacts/v15/device/final_paid_monitoring_summary.csv), [Device 최종 요약](../artifacts/v15/device/FINAL_SUMMARY.json), [보존 무결성 기록](../artifacts/v15/device/FINALIZATION_INTEGRITY.json).

## 5. Market: 직접 expert와 실제 시간 기준의 지연 학습

### 5.1 구현과 선택

expert는 `legacy_full`, `v11_input`, `residual_endpoint`, `direct_endpoint`, `residual_recent`이며 prior는 0.30/0.30/0.15/0.20/0.05, legacy floor는 0.20이다. direct·residual HGB의 feature·fit row·weight·최대 leaf 3·iteration 64를 맞췄다. ensemble 전체가 단일 HGB와 같은 용량은 아니다.

loss·기억의 나이는 실제 시간으로 계산한다. half-life 24/168시간, 학습률 0.1을 후보로 고정했다. 누적 loss를 시간에 따라 지수 감쇠하고 성숙 origin에 구간 적분 질량을 준다. Tetouan 10분과 OPSD 1시간을 구분하며 결측 시간에도 증거는 늙지만 feedback을 만들지 않는다.

발행 예측을 저장하고 target 성숙 시 한 번 갱신한다. 학습 loss만 0~10으로 자르고 최종은 native kWh MAE다. residual 보정은 성숙 후 24시간의 상태별 median error, 비어 있으면 0이다. gate는 scale·보정 warmup에만 쓰고 hedge weight를 미리 학습하지 않는다.

네 가용성 view는 같은 target의 반사실적 경로이며 0.85/0.05/0.05/0.05로 loss를 가중한다. 단일 live 경로 learner와 동일하지 않다. invalid expert는 full legacy로 복귀하고 출력은 비음수 convex 조합이다.

외부 두 가구의 12 selection seed에서 harm 우선 규칙으로 `time_direct_h168`을 골랐다. Tetouan 세 zone은 개발·선택 진단 전용이다. `origin_direct`, `time_residual_h168` ablation은 선택 후보가 아니었다.

근거: [Market 구현](../v15/market/methods.py), [Market 프로토콜](../v15/market/protocol.json), [Market 설명](../v15/market/README.md).

### 5.2 평균 개선과 가구별 실패

최종 후보 평균 MAE는 0.179718526995 kWh다. 24 seed마다 두 가구를 정해진 방식으로 평균한 주 비교는 다음과 같다.

| 기준 | 기준 MAE | 개선율 | ΔMAE와 95% CI | Holm p | W/T/L |
|---|---:|---:|---|---:|---|
| v11 input | 0.180749746488 | 0.5705233% | −0.001031219493, [−0.001334921092, −0.000727517893] | 3.705069e−7 | 21/0/3 |
| raw residual | 0.183924927422 | 2.2870203% | −0.004206400427, [−0.004975856807, −0.003436944047] | 1.430736e−10 | 24/0/0 |

| 가구 | v15 | v11 | raw residual | direct 단독 | 고정 v14 |
|---|---:|---:|---:|---:|---:|
| res3 | 0.176115703758 | 0.174689817544 | 0.173292125833 | 0.183892559400 | 0.175133740796 |
| res4 | 0.183321350233 | 0.186809675431 | 0.194557729011 | 0.255345136370 | 0.181780521272 |

res3에서는 v11 대비 0.8162389%, raw 대비 1.6293746% 악화했다. res4에서는 각각 1.8673151%, 5.7753443% 개선했다. 평균 개선을 두 가구 각각의 개선으로 읽으면 안 된다. 가장 큰 등록 harm은 res3 fresh 상태의 raw 대비 1.8071941%이고, res3 delayed 상태도 v11 대비 1.2321150% 악화했다. 두 값 모두 1% 한도를 넘는다. 나머지 mean·통계·matched fit·timing·새 모집단·lock 조건은 통과했지만 `KEEP v11_input`이 최종 판정이다.

개발에서 v11 대비 3.2275728%, 선택에서 2.4222728%였던 평균 개선은 최종에서 0.5705233%로 줄었다. 최대 harm도 개발 0.7850185%, 선택 0.6715953%에서 최종 1.8071941%로 커졌다. 시기 이동에서 선택 단계의 가구·상태 방어력이 유지되지 않은 결과다. 이것만으로 계절성, household drift, 직접 expert 중 어느 하나를 원인으로 확정할 수는 없다.

근거: [Market 최종 독립 검증](../artifacts/v15/market/final/independent_verification.json), [주 비교](../artifacts/v15/market/final/primary_comparisons.csv), [harm 원표](../artifacts/v15/market/final/harm_checks.csv), [per-seed 원표](../artifacts/v15/market/final/per_seed.csv).

### 5.3 v14·ablation·계산량

같은 새 최종 bank에서 고정 v14 MAE는 0.178457131034다. v15는 이보다 0.7068342% 나쁘며 두 가구 모두 v14보다 나쁘다. 개발·선택에서는 v14보다 각각 1.3807417%, 0.9187369% 좋았던 순서가 뒤집혔다. `origin_direct` 0.178353364259, `time_residual_h168` 0.179835743946, direct 단독 0.219618847885도 그대로 보존했다. 최종에서 기술적으로 더 좋은 ablation을 발견했다고 선택 정책을 바꾸지 않았다.

직접 expert나 시간 갱신의 보편적 이익은 확인되지 않았다. prior·expert·갱신이 함께 달라진 비교로 한 요소의 인과효과를 분리할 수 없다. matched fit도 ensemble 전체의 원인을 분리하지는 않는다.

최종은 48 case·14방법·성숙 update 1,035,600건이다. case 평균 시간은 v15 aggregation 0.915216초, 공유 baseline 7.310959초, residual/direct fit 0.079744/0.082878초, v14 aggregation 1.206830초다. 범위가 다른 시간을 운영 latency로 합치지 않는다. 28개 계약 테스트는 현장 비용 절감 측정이 아니다.

근거: [Market runtime 기록](../artifacts/v15/market/final/runtime_comparisons.csv), [Market 최종 요약](../artifacts/v15/market/FINAL_SUMMARY.json), [Market 최종 인계](../artifacts/v15/market/FINAL_HANDOFF.md).

## 6. Signal: 분해 모델 구현과 고정 v14로의 복귀

### 6.1 실제로 추가한 추정과 선택 규칙

paid prefix 0·32의 완성된 계획을 인증·선택, fitting, 대기, 라벨비용으로 분해했다. 합은 정확히 v12 continuation 대비 원래 J 차이다. 같은 candidate의 fitting 성분이 0이면 학습 이익으로 세지 않는다.

정보·학습·총가치 head마다 다른 관측 이웃 공간, 최근접 32 trajectory, 최소 8 seed를 쓴다. 거리 경계는 개발 95 percentile이다. query seed의 모든 내부 case를 제외한다. `split_mean`은 네 평균의 합, `split_guard`는 여기에 1.645×seed cluster 표준오차 합을 더한다. 후자는 인증된 경계가 아니다.

온라인에 latent risk·scenario·operator·seed·미래 prefix를 주지 않는다. fit/audit·인증기·budget 0/32/128/512·price 0.1·horizon 1,024·지연 0/24/96을 유지했다. 학습은 허용된 v10·v11과 새 개발 자료만 쓰며 v14 final을 제외한다.

지연별 선택은 v14보다 좋은 macro J, stable/full-law 비악화, v12 대비 cell 손해 ≤0.02를 모두 요구한다. 두 후보가 세 지연 모두 실패해 `component_safe`는 기존 `voi_safe`와 같다. 720개 case-delay 기록에서 parity를 확인했다.

예를 들어 지연 0 선택 단계에서 `split_mean`의 macro J 1.088262123647은 v14의 1.090690168736보다 낮았지만, stable/full-law J는 1.035159398764로 v14의 1.035051126966보다 높았다. 전체 평균 개선만으로 선택하지 않는 원래 규칙에 따라 탈락했다.

근거: [Signal 구현](../v15/signal/methods.py), [선택 기록](../artifacts/v15/signal/selection.json), [Signal 인계 문서](../v15/signal/HANDOFF.md).

### 6.2 최종 전 RNG 별칭 충돌 수정

상속 generator의 law·p0 seed는 `offset + seed + operator × 100000` 형태였다. 개발·선택 ID 간격 100000 때문에 서로 다른 operator의 파생 stream이 겹쳤다. 전체 case가 같지는 않아도 단계 독립성 계약에 맞지 않았다.

최종을 열기 전에 development 10¹², selection 2×10¹², final 3×10¹², debug 9×10¹²의 namespace를 추가했다. 등록 ID·과거 기준선은 유지했다. law·p0·current label·event stream의 단계 간 중복 검사를 추가하고 개발·선택을 다시 실행했다.

초기 결과는 `initial_arithmetic_rng_diagnostic`에 보존하고 학습·선택·추론에서 제외했다. 최종 전 수정이며 초기 실행을 추가 표본으로 합치지 않았다. source lock도 수정 이후다.

근거: [RNG 수정 기록](../v15/signal/GENERATOR_CORRECTION.md), [Signal 최종 검증](../artifacts/v15/signal/final/independent_verification.json). 초기 진단 `artifacts/v15/signal/initial_arithmetic_rng_diagnostic/`는 별도 원본 아카이브 `ENERGY_v15_Device_Signal_Physical_Raw.zip`에 보존되어 있으며 GitHub의 소스·요약 증거 배포본에는 포함되지 않는다. 전체 증거 복원 범위는 [재현 안내](REPRODUCIBILITY.md)를 따른다.

### 6.3 최종 9개 주 비교

| 지연 | 후보 J | 기준 | 기준 J | ΔJ | 95% CI | Holm p | W/T/L |
|---:|---:|---|---:|---:|---|---:|---|
| 0 | 1.089550688261 | v12 | 1.090058500761 | −0.000507812500 | [−0.000759427868, −0.000256197132] | 0.000364027 | 12/12/0 |
| 0 | 동일 | fixed certified | 1.101352754450 | −0.011802066189 | [−0.013890514056, −0.009713618322] | 1.115435e−10 | 23/0/1 |
| 0 | 동일 | fixed supervised | 1.098381550460 | −0.008830862199 | [−0.012791728876, −0.004869995521] | 0.000244771 | 21/0/3 |
| 24 | 1.098657279262 | v12 | 1.099694253573 | −0.001036974311 | [−0.002345797246, 0.000271848624] | 0.114824331 | 16/2/6 |
| 24 | 동일 | fixed certified | 1.107744252401 | −0.009086973139 | [−0.010370844418, −0.007803101860] | 1.138008e−12 | 24/0/0 |
| 24 | 동일 | fixed supervised | 1.104842686004 | −0.006185406742 | [−0.009296011032, −0.003074802452] | 0.000848468 | 21/0/3 |
| 96 | 1.118284882499 | v12 | 1.119118215833 | −0.000833333333 | [−0.001128825873, −0.000537840794] | 0.000012097 | 15/9/0 |
| 96 | 동일 | fixed certified | 1.126918746255 | −0.008633863755 | [−0.009473984050, −0.007793743460] | 3.816277e−16 | 24/0/0 |
| 96 | 동일 | fixed supervised | 1.124226092638 | −0.005941210139 | [−0.008636530641, −0.003245889637] | 0.000139416 | 21/0/3 |

지연 0·96에서 v12와의 차이는 유의하지만 요구한 절대 0.01보다 작다. 지연 24의 v12 대비 신뢰구간은 0을 포함한다. weak-prior wrong-stop은 후보/v12가 지연 0에서 0.2916667/0.2916667, 지연 24에서 0/0.0833333, 지연 96에서 0/0이다. 지연 0·96의 엄격 개선 요구는 통과하지 못했다. baseline의 값이 이미 0인 지연 96에서 엄격한 감소가 불가능하다고 해서 평가 후 기준을 완화하지 않았다.

최대 cell J 손해는 0.003697329333으로 허용 0.02 이내였고, stable/full-law 이익 보존 및 시점·fit/audit 계약도 통과했다. 이것은 원래 승격의 일부 조건만 통과한 것이다.

사후 분해상 지연 0의 label은 342→336.8, 지연 96은 429.733333→421.2다. 두 지연의 terminal expected log loss와 지연 96 waiting은 v12와 같으므로 J 차이는 label 비용 감소다. 새 fitting 이익은 아니다. 지연 24는 label·risk·waiting이 함께 변한다.

근거: [Signal 최종 per-seed 결과](../artifacts/v15/signal/final/per_seed.csv), [Signal 최종 검증](../artifacts/v15/signal/final/independent_verification.json), [Signal 최종 요약](../v15/signal/FINAL_SUMMARY.json), [통합 주 비교](../artifacts/v15/integration/primary_comparisons.csv).

## 7. Physical: soft 혼합 희석을 줄이는 실제 loss 기반 tree

### 7.1 구현된 경로와 안정성 조건

v14에서 특정 degradation 조건에 적합한 local weight가 soft routing으로 희석된다는 진단을 출발점으로, v15는 분류 label 대신 실제 경로 손실을 줄이는 hard tree를 만들었다. 온라인 feature는 측정 온도의 평균, Gray7 fit의 discharge 계수 θ0, order 계수 θ3다. 실제 latent mechanism이나 shift label을 runtime에 넘기지 않는다.

행동은 Gray4와 Gray7의 convex 경로에서 w=0, 0.25, 0.5, 0.75, 1의 다섯 계수다. teacher loss는 원래 독립 audit를 적용한 뒤의 연속 validation MAE이며, 고정 menu MSE만 최소화하지 않는다. 개발의 각 primary noise에 독립 audit draw 8개와 cell당 validation pair 1,024개를 사용했다. 이 오프라인 자료 147,456 pair는 배포의 144 pair 예산과 분리해 공개했다.

선택 가능한 후보는 깊이 1·2의 guarded tree다. split은 feature의 0.2/0.4/0.6/0.8 quantile에서 평가하고 자식마다 16 record 및 8 seed 이상을 요구한다. 축소 leaf는 8 seed 이상, seed 승률 2/3 이상, Gray7 대비 차이의 단측 90% t 상한이 음수여야 한다. 전체 tree 외에 개발 seed를 하나씩 뺀 12개 tree를 학습하고, shrink 투표 75% 이상 및 전체·fold weight 범위 0.25 이하를 요구한다. 지원 밖 거리, 부적합 입력은 Gray7로 복귀하고 동률도 Gray7을 우선한다.

최종 선택은 12개 selection seed에서 두 primary 계약의 최악 상대 MAE를 최소화하며 동률이면 깊이 1을 고른다. 두 guarded tree는 실제 학습 결과가 Gray7 root leaf였고 `safe_depth1`이 선택되었다. 별도 point tree는 비자명한 split을 만들었으므로 경로 알고리즘을 구현하지 않은 것은 아니다. 다만 이번 자료에서 안정성 조건을 통과한 축소의 증거를 얻지 못한 것이다.

근거: [Physical 방법](../v15/physical/methods.py), [학습 registry](../artifacts/v15/physical/trained_registry.json), [선택 파라미터](../artifacts/v15/physical/selected_parameters.json), [teacher loss](../artifacts/v15/physical/training/teacher_losses.csv).

### 7.2 원래 예산·물리제약·audit 의미

배포 예산은 원래대로 144 pair, 288 rollout이다. IID는 fit 108 pair와 audit 36 pair, correlated는 fit 72 pair와 audit 72 pair를 쓴다. 선택 weight와 model을 audit 전에 잠그고, 독립 audit는 최종 λ만 정한다. audit로 tree나 Gray4·Gray7 weight를 다시 선택하지 않는다. Gaussian IID와 correlated Gaussian의 원래 불확실성 계약 및 자유도 24·5를 유지했다.

물리제약은 coefficient polytope의 16개 affine vertex 검사와 convexity로 연속 영역을 다룬다. Gray4·Gray7 경로와 λ 혼합이 그 영역을 보존하고 anchor는 0을 유지한다. 21개 수치 path weight 검사도 추가했지만, 유한 grid 검사만으로 연속 물리제약을 증명했다고 하지 않는다. 18개 계약 테스트는 이 구조와 audit 분리·예산을 확인했다.

인증 대상은 고정 12점 menu에서 frozen physics 대비 MSE다. 주 평가 대상은 연속 테스트 영역의 MAE다. 고정 menu 인증, 연속 물리제약, 연속 테스트 예측오차는 서로 다른 주장이다. menu 인증이 전체 연속 영역의 MAE 비악화나 실제 장비 안전성을 자동으로 보장하지 않는다.

근거: [연속 물리제약 설명](../v15/physical/PHYSICAL_CONSTRAINTS.md), [Physical 프로토콜](../v15/physical/protocol.json), [최종 독립 검증](../artifacts/v15/physical/final/INDEPENDENT_VERIFICATION.json).

### 7.3 최종 null 결과와 강한 비교군

| 계약 | v15 MAE | Gray7 MAE | ΔMAE, 95% CI | Holm p | W/T/L | 실용효과 동시 상한 |
|---|---:|---:|---|---:|---|---:|
| IID | 0.027689035969 | 0.027689035969 | 0, [0, 0] | 1 | 0/24/0 | 0.000292136882 |
| correlated | 0.027364220610 | 0.027364220610 | 0, [0, 0] | 1 | 0/24/0 | 0.000290301809 |

선택 정책의 576개 route가 모두 `gray7_leaf`였고 지원 밖 복귀는 0회다. 따라서 “지원이 없어 아무 것도 평가하지 못했다”는 결과가 아니라, 학습한 지원 영역 안에서 Gray7 endpoint를 유지한 결과다. 개발·선택·최종 모두 Gray7과 같았고, 최종 MAE도 bit 단위로 일치한다. 차이의 0폭 구간은 독립적인 새 알고리즘의 정확한 효과 추정이 아니라 같은 출력을 비교한 결과다.

같은 최종 bank에서 Gray7 대비 기술적 MAE 변화는 다음과 같다. 양수는 악화다. 이 표는 사후 메커니즘 진단이며 승격 비교를 추가한 것이 아니다.

| 방법 | IID 변화 | correlated 변화 | 해석 |
|---|---:|---:|---|
| 고정 v14 safe | +2.140162% | +1.577906% | 이전 soft 혼합의 손해 재관찰 |
| 비선택 point depth2 | −0.337331% | −0.282248% | 작은 개선, 1% 미달 및 안정성 선택 미통과 |
| 고정 w=0.75 | +6.114003% | +5.912381% | 일괄 축소의 손해 |
| Gray4 endpoint | +39.248431% | +38.437511% | 저차 endpoint 단독의 한계 |
| target144 unchecked | −18.911567% | −17.949041% | 독립 audit 없이 측정을 fit에 사용한 강한 비교군 |
| frozen physics | +124.158403% | +126.819180% | target adaptation의 가치 |

unchecked가 좋은 오차를 보이는 것은 audit 보장과 예측오차 사이의 비용을 드러낸다. 측정 배분과 보장이 다른 방법이므로 이를 같은 안전 계약에서의 우승으로 취급하지 않는다. v15가 v14 손해를 제거한 것은 가치 있는 보존 결과지만 Gray7 자체를 개선한 결과는 아니다.

근거: [Physical 주 비교](../artifacts/v15/physical/final/primary_comparisons.csv), [사후 cell 분해](../artifacts/v15/physical/final_posthoc_cell_breakdown.csv), [최종 요약](../artifacts/v15/physical/FINAL_SUMMARY.json).

### 7.4 harm calibration과 관찰된 사건

독립 calibration은 noise당 20,000 draw로 수행했다. 실제 다섯 weight, 두 harm geometry, 유효한 세 contract/noise 조합의 30개 가족을 검사했다. 최대 동시 95% excess-harm 상한은 0.001915194801, 즉 0.1915195 percentage point로 원래 허용 0.005보다 작았다. 이는 미리 고정한 유한 geometry와 Gaussian 계약에 대한 calibration이며 모든 미래 분포의 위험 보증이 아니다.

최종 전체 비교군에서 menu harm 관련 기록은 두 건 남았다. 한 건은 correlated noise에 IID `legacy_joint`를 적용한 가정 불일치였고, 다른 한 건은 유효한 correlated 계약의 `path_w000`에서 confidence event가 truth를 포함하지 않은 경우다. 선택 정책의 harm 기록과 truth를 포함한 event에서의 harm은 모두 0건이었다. Student-t stress 결과는 Gaussian 인증 범위에 넣지 않았다.

선택 정책의 연속 MAE가 frozen physics보다 나쁜 관찰도 0건이지만, 이를 연속 MAE의 확률적 인증으로 바꾸어 표현하지 않는다. 최종 전체 63,360행, 새 방법 route 재구성 1,728개, 실행시간 128.433초는 검증 규모이며 독립 n은 여전히 계약별 24다.

근거: [독립 harm 비교](../artifacts/v15/physical/calibration/independent_harm_comparisons.csv), [최종 harm 기록](../artifacts/v15/physical/final_harm_records.csv), [Physical 최종 주장 범위](../v15/physical/CLAIMS_FINAL.md).

## 8. Twin: tail 제약과 interval score의 교환관계

### 8.1 별도 endpoint 조정

선택된 `tail_separate`는 direct interval에서 원래 `settled_global` interval로 가는 하단·상단 혼합비를 별도로 최적화한다. 각 비율의 최대값은 0.5로 direct를 최소 절반 유지한다. 매 24시간 다시 적합하고, 발행 후 최소 24시간이 지난 관측 target과 당시 발행한 endpoint만 사용한다. 현재 model로 과거 예측을 다시 만들어 유리한 loss를 계산하지 않는다.

최근 144개 유효 observed issue를 사용하며 최소 48개가 필요하다. 최근 48개와 144개 window 모두에서 해당 tail penalty가 direct보다 나쁘지 않고, endpoint의 분해 score 개선이 각 window의 direct 평균 interval score × 0.00125를 넘어야 움직인다. 조건을 통과하지 못한 endpoint의 혼합비는 0이다. 첫 120개 원래 calendar hour는 direct와 정확히 같고, interval이 교차하면 양쪽 이동을 direct 방향으로 함께 줄인다.

세 후보는 별도 조정, 바깥 방향만 조정, 하단만 조정이다. 바깥 방향 후보는 임의 target에 대해 tail penalty를 늘리지 않는 구조지만 폭 비용이 있다. 선택된 별도 조정은 과거 empirical window를 제한하는 것이므로 미래 모든 target의 tail 비악화 증명은 아니다. 기존 15개 v14 방법을 모두 남겨 총 18개 방법을 평가했다.

기존 provisional 2·8시간, final 24시간의 모의 release 구조를 유지하되 새 tail gate는 24시간 성숙 자료만 쓴다. 결측 target을 채우지 않고 달력 시각을 유지한다. res4에서는 첫 120시간의 실제 유효 target이 103개라는 점도 유지된다.

근거: [Twin 구현](../v15/twin/methods.py), [Twin 설명](../v15/twin/README.md), [Twin 최종 인계](../v15/twin/FINAL_HANDOFF.md).

### 8.2 주 결과와 gate

| track | direct score | v15 score | 개선율 | Δscore의 95% CI | Holm p | W/T/L |
|---|---:|---:|---:|---|---:|---|
| controlled | 3.099187788610 | 3.096976022691 | 0.0713660% | [−0.004171762617, −0.000251769220] | 0.028670970 | 17/0/7 |
| external | 1.502436703143 | 1.412839783951 | 5.9634405% | [−0.090019801791, −0.089174036593] | 2.607114e−46 | 24/0/0 |

controlled의 평균 차이는 −0.002211765919이고 external은 −0.089596919192다. 원래 0.5% 개선을 포함한 동시 실용효과 상한은 controlled에서 +0.015574198519로 실패하고, external에서 −0.081597217631로 통과했다. 두 track 모두 만족해야 하므로 `retain_latent_direct`다. controlled와 external의 절대 score를 합쳐 외부의 큰 개선으로 controlled 실패를 상쇄하지 않았다. external score는 native kWh endpoint와 target에서 계산하고, controlled는 자체 원래 scale이다.

개발·선택·최종의 controlled 개선은 각각 0.0662083%, 0.0517068%, 0.0713660%로 작다. external은 각각 5.8216419%, 5.8285724%, 5.9634405%로 방향과 크기가 유지되었다. 그럼에도 원래 조건은 두 track 동시 승격이다. 외부 조건만 통과한 정책을 전체 기본값으로 올리지 않았다.

근거: [Twin 주 비교](../artifacts/v15/twin/final/comparisons.csv), [최종 독립 검증](../artifacts/v15/twin/final/independent_verification.json), [Twin 최종 요약](../artifacts/v15/twin/FINAL_SUMMARY.json).

### 8.3 폭·tail·coverage 및 가구별 결과

Interval score는 폭과 하단·상단 tail penalty의 합이다. 최종 원래 score와 실제 coverage를 보고하며, 학습용 clipped loss로 평가를 대체하지 않았다.

| track | 폭 변화 | 하단 tail 변화 | 상단 tail 변화 | 해석 |
|---|---:|---:|---:|---|
| controlled | +0.2963378% | −1.5583625% | −0.4042412% | 작은 tail 감소를 위해 폭 증가 |
| external | +3.5099452% | −42.0327820% | −4.2698577% | 하단 penalty 감소가 주된 score 이익 |

| 가구 | direct score | v15 score | score 변화 | 상단 tail 변화 | direct coverage | v15 coverage |
|---|---:|---:|---:|---:|---:|---:|
| res3 | 1.420629539515 | 1.320184571649 | −7.0704547% | +0.2167545% | 62.1427064% | 66.3515769% |
| res4 | 1.584243866771 | 1.505494996252 | −4.9707543% | −5.8359696% | 61.9786808% | 64.4244597% |

res3의 상단 tail은 조금 나빠졌다. 따라서 모든 가구의 모든 tail이 개선되었다고 쓸 수 없다. 원래 등록한 전체 tail·phase 한도는 통과했지만, 두 가구 평균 coverage 65.3880183%는 명목 80%보다 낮다. interval score 개선이나 tail gate 통과가 80% coverage 달성을 의미하지 않는다.

외부 첫 120시간 score는 direct와 동일한 1.929422847524다. 이후에는 6.1677623%, 전반에는 2.493913%, 후반에는 10.436614% 개선했다. 전후반 모두 실제 관측이 있으며 가구별 유효 수는 res3 2,172/2,172, res4 2,116/2,172다. 후반 개선은 사후 phase 진단이고, 알고리즘을 선택하는 새 기준이나 현장 shift 인과효과로 사용하지 않았다.

같은 새 bank에서 고정 v14 EW η=0.1의 external score는 1.392363458371이다. v15의 1.412839783951은 1.4706164% 더 나쁘며 24 seed 모두 v14에 패배했다. 반면 v14의 상단 tail은 direct보다 2.5950024% 악화했고 v15는 4.2698577% 개선했다. v15는 기존 EW를 모든 지표에서 지배한 것이 아니라, 평균 score 일부를 양보하고 상단 tail 손해를 줄인 결과다.

근거: [가구별 지표](../artifacts/v15/twin/FINAL_SITE_METRICS.csv), [방법별 지표](../artifacts/v15/twin/FINAL_METHOD_METRICS.csv), [phase 지표](../artifacts/v15/twin/FINAL_PHASE_METRICS.csv), [score 성분 분해](../artifacts/v15/twin/FINAL_COMPONENT_DECOMPOSITION.csv).

### 8.4 optimizer 종료와 누락 증거 처리

개발에서 11건, 선택에서 8건의 offset optimizer unsuccessful exit가 있었다. 모두 res4의 common offset, status 2, iteration 0이었다. 당시 코드는 직전 beta를 유지했고 objective는 유한하며 zero baseline보다 좋았다. 실패한 행을 없애거나 재시도해 결과를 골라내지 않았다. 이 19건이 후보 선택과 성능에 얼마나 영향을 주었는지는 별도 사전 등록 연구 없이 식별되지 않으며, 전역 최적점에 도달했다고 주장하지 않는다.

최종에서는 offset fit 38,112건의 실패가 0건이고 latent fit 120건, start 240건도 모두 성공했다. controlled 6개와 external 4개의 seed별 stream으로 총 240 stream, 방법행 4,320개를 남겼다. maturity ledger의 5,444,736건은 방법별 이벤트 수이지 검정 n이 아니다. 실행시간 849.749초는 전체 연구 실행이다.

필수 phase·tail·primary cell이 비어 있으면 verifier가 null 지표와 NOT VERIFIED를 내도록 누락 검사를 유지했다. 이번 최종의 필수 cell은 관측되었고, 새 두 가구의 원래 target·quality mask·가용시각도 원 CSV에서 독립 재구성했다. 결과가 없는 cell을 조용히 떨어뜨려 평균과 Holm 가족을 줄이지 않았다.

근거: [optimizer 진단](../artifacts/v15/twin/FINAL_OPTIMIZER_DIAGNOSTIC.json), [실패 row 보존](../artifacts/v15/twin/FINAL_OPTIMIZER_FAILURE_ROWS.csv), [외부 재구성 코드](../artifacts/v15/twin/independent_checks/reconstruct_external.py), [Twin 독립 검증](../artifacts/v15/twin/final/independent_verification.json).

## 9. 프로젝트를 함께 읽을 때의 결론과 한계

### 9.1 무엇이 개선되었고 무엇이 입증되지 않았는가

Device는 최근 증거가 오래된 판단의 일부 손해를 줄일 수 있음을 보였지만, 큰 after-audit 손해를 해소하지 못했다. Market은 시간 단위와 directly predicted expert를 명시적으로 다뤘지만 최종 가구·상태 보호에 실패했다. Signal은 가치 성분을 실제로 분해하고 seed 단위의 정보 경계를 강화했지만, 그 추정기를 최종 정책으로 채택할 근거가 부족했다. Physical은 손실 목표의 route와 안정성 검사를 구현했고 불확실한 축소를 억제했지만 Gray7보다 좋은 정책을 확보하지 못했다. Twin은 endpoint별 조절로 외부 tail 문제를 줄였지만 controlled의 실용효과와 coverage 부족은 남았다.

이 다섯 결과는 “개선 아이디어가 모두 성공했다”와 다르다. 반대로 기본값을 유지했다는 이유만으로 구현과 검증이 없었던 것도 아니다. 소스·후보·실패한 gate·강한 비교군·선택 복귀가 모두 남아 있어 다음 가설의 출발점을 구체화했다.

### 9.2 같은 새 bank의 v14 비교

| 프로젝트 | 고정 v14와의 최종 관계 | 주장할 수 있는 범위 |
|---|---|---|
| Device | v14 `mpv_safe` 대비 J 0.0716524% 개선 | 작고 조건부인 추가 개선, 원래 승격 실패 |
| Market | v14 대비 MAE 0.7068342% 악화 | 새 조합의 일관된 우위 없음 |
| Signal | 선택 정책이 v14와 정확히 동일 | 새 component 추정의 최종 성능 이익 없음 |
| Physical | v14의 Gray7 대비 손해가 IID 2.140162%, corr 1.577906%; v15는 Gray7과 동일 | 기존 손해 방지, Gray7 초과 개선 없음 |
| Twin | v14 EW 대비 external score 1.4706164% 악화, 상단 tail은 개선 | score와 tail 간 교환관계 |

이 표의 비교는 주 승격 검정 18개를 대체하지 않는다. 일부는 별도 mechanism 가족, 일부는 기술 진단이다. 연구자가 결과를 본 뒤 유리한 기준선을 고르면 잘못된 결론이 되므로 원래 default 대비 gate를 최종 판단의 중심에 두었다.

### 9.3 인과성·위험·재현성의 경계

주입한 조건의 paired 비교는 고정된 실험 안에서 정책 차이를 식별하는 데 유용하다. 그러나 사후 cell·phase 분해나 expert weight는 그 효과의 원인을 분리한 무작위 개입이 아니다. “soft dilution이 원인이었다”, “직접 expert가 실패 원인이다”, “상단 제한이 실제 사고를 막는다”는 식의 확정적 인과 주장은 하지 않는다. 보고서의 사후 분해는 다음 실험을 설계하기 위한 진단이다.

외부 두 가구의 매우 작은 p값은 그 두 가구와 허용된 난수 변동에 조건부인 재현성을 뜻한다. 새로운 지역·설비·가구에 대한 불확실성을 포함하지 않는다. 같은 두 가구를 쓰는 Market과 Twin 결과는 독립적인 네 가구의 외부 재현으로 세지 않는다. synthetic Device·Signal·Physical의 계산 seed도 실제 현장 표본으로 바꾸어 해석하지 않는다.

또한 현재 결과에는 실제 하드웨어 안전성, 에너지 절감액, 개인정보 위험 감소, 실시간 운영 latency, 온라인 regret 보장에 대한 직접 측정이 없다. Physical의 Gaussian menu 인증과 Twin의 empirical tail 제한처럼 이미 구체적으로 정의한 범위를 넘어 보장을 확장하지 않는다.

정확한 v13 cellwise 구현은 제공된 기준선에서 찾을 수 없었다. 독립 재구성이나 boundary 진단을 정확한 v13 재현으로 표시하지 않았으며, 존재하는 v12·v14 소스와 고정 비교군을 중심으로 평가했다. 결측된 과거 구현의 결과를 추정해 표에 채우지 않았다.

근거: [프로젝트 계보](../docs/PROJECT_LINEAGE.md), [v15 통합 계획](../plans/v15-integration.md), 각 프로젝트 최종 인계·claims 문서 및 [통합 주 비교](../artifacts/v15/integration/primary_comparisons.csv).

## 10. 독립 검증, 보존, 실행 환경

통합 독립 검증은 저장된 raw per-seed 자료를 읽어 18개 주 비교의 seed 평균, n=24, 평균 차이, t 신뢰구간, t·sign p값, 7개 가족의 Holm 결과를 다시 계산했다. 프로젝트 runtime이나 프로젝트 verifier를 import하지 않았고 실험을 다시 실행하지 않았다. 소스·파라미터 lock, seed 분리, prior 파일, artifact manifest도 대조했다.

병합 저장소에서 최종 통합 검증은 PASS이며, 입력 경로 3,893개를 hash했다. 원래 분리 worktree들을 사용한 6,955개 경로 검증은 별도 `WORKTREE_INTEGRATED_VERIFICATION.json`으로 보존했다. 경로 수 차이는 검증에 읽은 파일의 배치와 중복 경로 범위가 달라진 것이며 독립 표본 수가 바뀐 것이 아니다. prior 2,857개 파일은 모두 존재하고 원래 hash와 같으며, 여기에는 원래 baseline 762개가 포함된다.

| 프로젝트 | 최종 artifact 파일 수, manifest 포함 | 총 bytes | Linux 계약 테스트 |
|---|---:|---:|---:|
| Device | 481 | 32,555,411 | 13 |
| Market | 2,122 | 2,010,783,639 | 28 |
| Signal | 68 | 30,887,833 | 13 |
| Physical | 210 | 427,252,569 | 18 |
| Twin | 952 | 843,877,929 | 22 |
| 합계 | 3,833 | 3,345,357,381 | 94 |

파일 수와 bytes는 다섯 `artifacts/v15/{project}` tree를 직접 합산한 값이다. 각 manifest는 자신을 제외하고 범위의 전체 파일을 포함하며, 소스·문서 항목도 별도 보존한다. 파일 수가 많다고 실험의 독립 표본 수가 증가하는 것은 아니다. 테스트 역시 성능 재평가가 아니라 계약·시점·복귀·보존 등 명시적 동작을 확인한다.

Windows 검증 상태:

최초 native Windows 실행에서는 94개 중 92개가 통과했고, 경로 표기 검사 1개가 실패하고 임시 NPZ 정리 검사 1개가 오류로 종료했다. Market의 검사는 Windows 역슬래시와 POSIX 슬래시를 직접 비교했고, Physical의 검사는 열린 NPZ 파일을 임시 디렉터리에서 삭제하려 했다. 두 원본 테스트와 과학 소스는 수정하지 않았다.

별도 `portability/v15/` 테스트 어댑터에서 해당 경로 표현만 정규화하고 NPZ 파일을 정리 전에 닫았다. 기존 assertion, 수치 계산, 허용 오차와 나머지 테스트는 유지했다. 수정한 검사 실행기로 94개 계약을 모두 다시 실행하여 94/94 통과했으며 skip은 없다. 두 실행 모두 다섯 프로젝트의 추적 파일 바이트, Git 상태와 기준선 762개가 실행 전후 동일하다. 기존 Windows v14 추적 파일 1,167개와 원래 브랜치 참조도 유지했다.

Windows 검증 환경은 Python 3.11.9, NumPy 2.2.6, SciPy 1.16.3, pandas 2.3.2, scikit-learn 1.9.1다. 최초 실패 기록은 [원본 Windows 검사](../artifacts/v15/integration/windows/portability/WINDOWS_PORTABILITY_VERIFICATION.json), 후속 통과는 [어댑터 적용 검사](../artifacts/v15/integration/windows/portability_v2/WINDOWS_PORTABILITY_VERIFICATION.json)에 보존했다. 두 변경의 의미와 원본 해시는 [호환성 수정 기록](../portability/v15/PORTABILITY_AMENDMENT.md)에 있다.

이 검사는 기존 Linux final lock을 native Windows에서 그대로 시작하거나 재개할 수 있다는 뜻이 아니다. Market의 source-key 직렬화는 운영체제별 경로 구분자가 다르고 환경 잠금도 다르므로 해당 재사용은 거부된다. 테스트 내부 어댑터는 운영 코드의 cross-OS lock 정책을 변경하지 않는다. 새 과학 재현은 별도 사본과 명시적인 환경·잠금 검토가 필요하다.

Windows 이식성 검증의 범위는 원래 저장된 최종 성능을 다시 생성하는 것이 아니라 격리된 프로젝트별 계약 테스트, dependency·Python 버전 기록, git·추적 source bytes의 실행 전후 보존, baseline hash 확인이다. native Windows에서 계약 테스트가 통과해도 Linux에서 실행한 전체 과학 실험의 runtime 또는 수치 결과를 Windows에서 재현했다는 뜻은 아니다. final을 재실행하지 않는 절차를 유지한다.

근거: [통합 최종 검증](../artifacts/v15/integration/INTEGRATED_VERIFICATION.json), [worktree 검증 보존본](../artifacts/v15/integration/WORKTREE_INTEGRATED_VERIFICATION.json), 각 프로젝트 `ARTIFACT_MANIFEST.json`, [Windows 계약 검사기](../scripts/verify_v15_windows.py).

보고서의 마지막 검토에서 수정한 초안 원문과 근거는 [보고서 수정 기록](V15_REPORT_CORRECTIONS.md)에 보존했다.

## 11. 증거 탐색과 전달물

| 확인할 질문 | 우선 읽을 증거 |
|---|---|
| 원래 요구와 허용된 변경은 무엇인가 | `plans/v15-integration.md`, 프로젝트별 계획 문서 |
| 선택 전에 무엇을 고정했는가 | 프로젝트별 계획과 프로토콜 또는 source·parameter lock, readiness 기록 |
| 최종 수치와 실패 gate가 일치하는가 | `artifacts/v15/{project}/final`의 independent verification 및 comparisons CSV |
| 개별 seed·가구·상태를 확인할 수 있는가 | 같은 final directory의 per-seed·state·phase·trace 자료 |
| 통합 보고서를 독립 확인할 수 있는가 | `artifacts/v15/integration/INTEGRATED_VERIFICATION.json`, `primary_comparisons.csv` |
| 과거 자료와 산출물 byte가 보존되었는가 | prior snapshot, 프로젝트별 `ARTIFACT_MANIFEST.json`, 통합 hash 검사 |

본 문서는 기존 결과를 분석한 보고서다. 새로운 후보 선택, 재학습, 최종 실행, verifier 출력 변경을 수행하지 않았다. 원래 산출물을 보존하기 위해 이후 재현 시에는 별도 복사본과 별도 출력 경로를 사용해야 한다. 완료된 final의 시작 receipt를 지우거나 기존 결과 위에 덮어써서 재실행하지 않는다.

브랜치·패키지·다운로드 대응표:

| 프로젝트 | 브랜치 | Linux 인계 커밋 | Windows 대응 커밋 |
|---|---|---|---|
| device | `v15/device` | `dbc56be99fb9` | `ccd7e712877f` |
| market | `v15/market` | `c3f98a013a27` | `b944f3104558` |
| signal | `v15/signal` | `cc50c3d316e5` | `9a212ab44a58` |
| physical | `v15/physical` | `61f15a6fa690` | `47061d1e5414` |
| twin | `v15/twin` | `8075de1d5466` | `6123e4f64d00` |

통합 브랜치는 `v15/integration`이다. Windows 통합 위치는 `E:\Project11\energy-v15`, 개별 작업트리는 `E:\Project11\energy-v15-worktrees\<project>`다. 기존 `E:\Project11\energy-v14`와 v14 브랜치는 보존했다. 두 환경의 Git 이력은 서로 다른 기존 이력에서 이어지므로 커밋 ID가 다르며, 대응 소스와 주요 증거의 바이트 해시로 동일성을 확인했다. 전체 커밋 ID와 잠금 SHA는 각 전달 영수증과 최종 manifest에 있다.

| 전달 파일 | 내용 |
|---|---|
| `ENERGY_v15_Final_Report_KO.md` | 이 통합 분석 보고서 |
| `ENERGY_v15_Source_Branches.zip` | 기준선·소스·계획·검증 기록·Git bundle·공식 외부 원자료·재현 안내 |
| `ENERGY_v15_Device_Signal_Physical_Raw.zip` | 세 프로젝트 전체 단계의 원시 결과 및 수정 전 Signal 진단 |
| `ENERGY_v15_Twin_Development_Selection_Context.zip` | Twin 개발·선택, 준비 데이터, 최종 요약과 관련 증거 |
| `ENERGY_v15_Twin_Final_Raw.zip` | Twin 최종 체크포인트와 원시 결과 |
| `ENERGY_v15_Market_Raw_01_of_05.zip`부터 `05_of_05.zip`까지 | Market 전체 원시 결과를 다섯 독립 ZIP으로 나눈 자료 |
| `ENERGY_v15_Delivery_Manifest.json` | 파일 크기·SHA256·브랜치 대응·검증 범위 |

원시 결과 ZIP 8개의 합집합은 다섯 프로젝트의 3,833개 파일, 3,345,357,381 bytes와 정확히 같다. 누락이나 ZIP 간 중복이 없고, 압축된 총 크기는 2,816,201,149 bytes다. 포장 단계에서는 모든 ZIP member를 다시 읽어 SHA를 비교했다. 별도 검토는 ZIP 전체 SHA, member 이름·길이, 내부 inventory와 실제 파일 tree의 SHA를 다시 대조해 같은 범위를 확인했다. 근거는 [원시 아카이브 완전성 검사](../artifacts/v15/integration/RAW_ARCHIVE_COVERAGE.json)다.

ZIP은 이어 붙이는 분할 바이너리가 아니다. 각 파일을 같은 상위 폴더에 풀면 `energy-v15/artifacts/v15/`가 완성된다. Windows 작업트리에는 코드와 핵심 증거를 두었고, 전체 대용량 raw는 위 전달 아카이브에 있다. [재현 안내](../v15/REPRODUCE.md)는 원본을 보존하는 감사용 사본과 새 전체 재현용 사본을 구분한다. 정확한 최종 통합 커밋은 소스 ZIP 내부 inventory와 전달 manifest를 기준으로 확인한다.

향후 과학적 작업은 이번 null·negative 결과를 유지한 상태에서 새 계획과 새 seed로 시작해야 한다. 현재 전달물의 완료 기준은 모든 새 알고리즘을 승격하는 것이 아니라, 구현부터 선택·고정·최종 평가·독립 검증까지 연결하고 원래 판단 기준에 따라 결과를 확정하는 것이다. 이번 확정 결과는 Device v12, Market v11 input, Signal v12, Physical Gray7, Twin latent direct의 기본값 유지다.
