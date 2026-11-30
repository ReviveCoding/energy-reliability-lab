# ENERGY 프로젝트 v10: 개선 구현, 새 실험과 검증 결과

작성일: 2026-11-26

## 1. 최종 판정

v9 분석에서 도출한 다섯 프로젝트의 변경을 모두 v10에 구현하고, 각각 새 최종 시드 16개로 평가했다. 기존 v1–v9의 파일 4,422개는 내용이 바뀌거나 누락된 것 없이 보존했다. 새로운 구현이 기존의 강한 기준선을 이기는지, 비용과 지연을 제대로 부담하는지, 통계적 주장에 필요한 가정이 성립하는지를 나누어 확인했다.

모든 새 후보가 기본값으로 교체될 근거를 얻은 것은 아니다. PhysicalTwin의 미지 공통 Gaussian 잡음 경로는 같은 계약의 Bonferroni 방식보다 개선됐고, DeviceGuard의 현재 감사는 오래된 감사 이후의 변화에서 큰 손해를 줄였다. 그러나 Device의 승격 guard는 근소하게 미달했고, Market와 Signal의 새 구성은 실용적 추가 이득이 부족했다. Twin의 AR1 단순화와 calibration 패키지는 강한 latent direct보다 나빴다. 미달한 후보를 기본값으로 승격하거나 결과를 본 뒤 기준을 완화하지 않았다.

| 프로젝트 | 실제 적용한 변경 | 최종 적용 판단 |
|---|---|---|
| DeviceGuard | 유료 현재 감사, 성숙 label 이후 배치 시작, 상태별 재허용, 수집 순서 어댑터 | 조건부 연구 후보로 보존. 기본값 전면 교체는 보류 |
| MarketForge | current-evidence eligibility와 temporal prior 선호의 분리, origin weight 정규화 | 구조적 분리 구현은 보존하되 새 gate 후보의 기본값 승격은 보류. Legacy 유지 |
| SignalForge | 후보 전환과 학습 가치의 분리, estimated prior, label·대기 비용을 반영한 continuation | 고정 구매 대비 일부 이득은 있지만 refit v9 대비 추가 가치와 실용 기준이 부족. 연구 후보로 보존 |
| PhysicalTwin | 미지 분산 joint t, 독립 Gaussian 반복 contrast 감사, 별도 보정 실험 | 해당 잡음 계약의 선택지로 추가. 정확도만의 전체 기본값을 바꾸지는 않음 |
| TwinResolve | 동일 정보의 AR1/latent와 hull/direct 비교, 성숙 오차 기반 tail 보정 | 기존 latent direct 유지. 전역 AR1 교체와 선택된 calibration 기본값은 기각 |

이 판정은 실패한 제안을 삭제하는 방식으로 얻지 않았다. 선택한 후보, 전체 비교군, 초기 구현, 개발 선택, 실행 오류와 수정 기록을 함께 남겼다. 실제 외부 서비스나 배터리 하드웨어에 배포한 결과는 아니다.

## 2. 가장 중요한 수치

아래 비교는 모두 후보−비교군이다. 손실이 작을수록 좋으므로 음수 변화가 개선이다. 프로젝트마다 목적함수와 단위가 달라 상대 변화율을 하나의 종합 향상률로 평균하지 않는다.

| 비교 | 후보 | 비교군 | 변화와 판단 |
|---|---:|---:|---|
| Device, 원래 네 조건 macro J: 현재 감사 대 sensitivity | 0.510270 | 0.528609 | −3.4693%, 16/16 개선 |
| Device, 감사 이전 변화 J: 현재 감사 대 no-query | 0.627148 | 0.623990 | +0.506046%, 허용 손해 0.5% 초과 |
| Market, 새 gate 대 legacy, MAE kW | 0.318006 | 0.318025 | −0.005958%, Holm p=0.269786, 실용 기준 미달 |
| Signal, 새 continuation 대 refit v9, J | 1.092117 | 1.093017 | 절대 −0.000900, Holm p=0.676546 |
| Physical, joint t 대 Bonferroni t, MAE kWh | 0.028228 | 0.029038 | −2.7909%, Holm p=1.28e−8, 1% 실용 기준 통과 |
| Twin, 선택 후보 대 latent direct, 외부 interval score kW | 2.286221 | 2.218638 | +3.0461%, 16/16 악화 |

자료: 각 프로젝트의 `results/primary_comparisons.csv`, Device의 `results/macro_comparison.csv`. 전체 41개 사전 주요 비교와 별도 승격 macro 1개는 `PRIMARY_COMPARISONS.csv`에 있다. 프로젝트의 원래 집계 함수를 사용하지 않는 통합 검증 코드로 원시 행에서 평균, paired 통계, 신뢰구간, Holm 값을 다시 계산해 모두 일치함을 확인했다.

## 3. DeviceGuard: 현재 감사는 효과가 있지만 잘못된 한 번의 허용과 비용이 남는다

기존 fitted sensitivity update와 no-query를 유지하고, 현재 모집단 32가구의 fast sensor 및 label을 실제 예산에 포함하는 재허용 절차를 구현했다. 감사 label은 target+2 이후에 도착하며 모든 label이 성숙한 다음 독립 배치를 시작한다. 배포 요청의 cutoff, 도착, deadline과 target 시각도 이 시작 시각에 맞춰 확인했다. 최대 감사 예약비는 768 단위다. 감사 후 deployment 구매가 0이어도 감사비를 돌려받은 것처럼 계산하지 않았다.

개발 자료에서는 초기 H8/SE 방식이 정상 상태의 유용한 구매까지 많이 차단했다. H32에서도 SE gate가 개발의 정상 조건 손해 기준을 넘었으므로, 개발에서만 mean gate를 선택하고 SE gate는 ablation으로 남겼다. 최종 결과를 본 뒤 두 gate 중 더 좋아 보이는 것을 다시 선택하지 않았다.

최종 원래 네 조건 macro는 sensitivity보다 3.4693% 개선됐다. 오래된 sentinel 이후 이미 변화가 생겨 현재 감사가 이를 관측할 수 있는 조건에서는 sensitivity 대비 J가 11.0820% 낮아졌다. 정상 AR1과 seasonal에서의 J 손해는 각각 0.9134%, 0.1011%로 평균 1% 한계 안에 있었다.

하지만 같은 변화 조건에서 no-query 대비 J는 0.506045797% 높았다. 사전 허용치 0.5%를 반올림으로 통과 처리하지 않았다. 16개 시드 중 15개는 구매를 중단해 MSE가 no-query와 정확히 같았다. 나머지 seed42199에서 missing 상태의 mean ratio 0.446142가 양수여서 8,704번 구매했다. 이 ratio의 cluster SE는 0.657708로 크며 1.28SE를 뺀 값은 −0.395724였다. Mean gate만 통과한 이 사례가 평균 손해를 키웠다.

No-query 대비 평균 ΔJ 0.003157677은 MSE 증가 0.002451636, deployment 구매비 0.000295139, 감사비 0.000410902로 분해된다. 해당 시드를 삭제하지 않았다. 후행 변화가 현재 감사까지 끝난 뒤 생기는 별도 stress에서는 no-query 대비 13.1645% 나빴다. 현재 고정 정책에 그러한 변화 이후를 보호하는 새 정보나 검정이 없다는 한계가 남는다.

운영 순서도 별도로 보완했다. 사전 screen이 거절하면 유료 수집 callback을 호출하지 않는 어댑터를 추가하고 네 기능 시험을 통과했다. 시뮬레이션에서는 비교용 잠재 자료를 먼저 생성하더라도 거절된 정책은 그것을 읽거나 구매한 것으로 계산하지 않는다. Screen은 후속 정책보다 넓은 행동집합을 보는 낙관적 surrogate이며, 양의 mean gate도 비용까지 포함한 순이득의 확률적 보장은 아니다. 대기 기회비용과 새 감사 label의 DP는 이번 J와 보장 범위에 포함하지 않았다.

근거: `deviceguard/results/per_seed.csv`, `audit_evidence.csv`, `receipts.csv`, `KEY_FINDINGS.json`, `INFORMATION_AND_SCREEN_LIMITS.md`.

## 4. MarketForge: 구조적 오류 가능성을 분리했지만 이번 후보군의 개선 여지는 작다

비영점 γ가 현재 gate 자료의 손실 차이와 1.28 block SE 조건을 먼저 통과하게 만들고, temporal prior는 통과한 γ 안에서만 강도를 고르도록 했다. γ=0은 항상 허용된다. 또한 prior 계수를 단순 weighted mass로 나누는 방식과 origin weight concentration으로 나누는 방식을 2×2로 비교했다. 기존 일곱 방향, selector, gamma grid와 강한 legacy gate는 그대로 유지했다.

새 UCI235 자료의 두 rolling fold와 시드 16개, 총 32개 bank에서 고정 후보의 MAE는 0.318006004 kW였다. Legacy 0.318024953 kW보다 0.005958% 낮지만 Holm p=0.269786이고, 사전 0.5% 실용 기준에도 크게 못 미친다. Eligibility의 유무는 두 정규화 모두 최종 선택과 손실을 바꾸지 않았다. 선택된 점들이 이미 current-evidence 조건을 통과하고 있었기 때문이다. 따라서 이번 데이터에서 보호장치의 일반적인 효과를 검증했다고 주장하지 않는다.

Information 정규화는 mass보다 0.007241834% 나빴다. 작은 차이가 반복적으로 나타나 factorial Holm p=0.00101187이지만, 그 크기를 큰 실무 효과로 해석하지 않는다. Ridge 대비 약 6.2%의 낮은 MAE는 대부분 legacy가 이미 달성한다. 이를 새 변경의 기여로 계산하지 않았다.

사후 평가 전용 oracle은 다음 단계의 한계를 더 분명하게 보여준다. 같은 일곱 방향과 상태별 상수 γ 클래스 안에서 test 정답을 이용한 oracle의 평균 MAE는 0.316959017 kW다. Legacy 대비 여지는 약 0.33517%로, 현재 실용 목표 0.5%보다 작다. 고정 선택 방향 안의 여지는 0.27205%, selector gap은 약 0.06313%다. 이 결과는 배포 가능한 알고리즘이 아니며 정답을 이용한 진단이다. 이 자료와 후보 클래스에서 γ gate만 계속 바꿔 얻을 이득이 제한적이라는 근거로 사용한다.

최종 판정은 legacy 유지다. 다음 연구는 같은 기준의 추가 threshold 탐색보다 후보 방향 또는 정보의 범위를 넓히는 쪽이 타당하다. 그 확장은 이번 최종 실험에서 완료한 것으로 표시하지 않는다.

결과 설명의 메타데이터도 검토했다. 이전 함수에서 상속된 `primary_metric` 문자열에는 standardized MSE가 남아 있었지만, 실제 잠긴 평가와 결과는 원단위 MAE kW다. 원본 메타데이터와 계산 소스는 보존하고 `RESULTS_SCHEMA.json`에서 의미를 정정했다. 이 정정은 수치나 선택을 바꾸지 않는다.

근거: `market/results/rows.csv`, `state_rows.csv`, `gate_rows.csv`, `diagnostics.csv`, `primary_comparisons.csv`, `RESULTS_SCHEMA.json`.

## 5. SignalForge: 가치 분해의 방향은 맞지만 강한 재학습 대조군 대비 이득이 작다

여덟 후보, betting과 후보별 fitting/audit 독립성은 유지했다. Continuation의 미래 위험 개선을 후보 전환 가치와 같은 후보가 추가 fitting으로 바뀌는 가치로 분해하고, 서로 다른 feature head로 예측했다. 추가 label 수와 서비스 대기 비용도 분리했다. 고정 후보의 학습 가치는 정확히 0이다. 실제 정책은 진짜 prior 대신 독립된 역사 label 256개로 추정한 prior를 사용한다.

Delay0, cap512의 사전 primary에서 새 정책의 J는 1.092117이다. Frozen v9는 1.098088, 같은 새 조건에서 refit한 v9는 1.093017, fixed-certified512는 1.101192, fixed-supervised512는 1.099628이었다. Fixed 두 방법과의 paired t Holm 비교에는 유의성이 있었지만 네 비교의 평균 절대 개선은 모두 사전 0.01에 못 미쳤다. Refit v9 대비 추가 차이는 −0.000900으로 작고 유의하지 않았다.

Strong/full에서는 refit의 296개보다 적은 158개를 구매해 과잉 구매를 줄였다. Weak/prior에서는 refit의 230개보다 많은 284개를 구매해 J를 약 0.009998 낮췄다. 그러나 weak/prior의 6/16 시드가 여전히 n32에서 baseline으로 종료하며, 이 조건의 first-certificate와 fixed-certified512보다 나빴다. 개선하고자 했던 두 현상을 일부 바꿨지만 핵심 실패를 해결한 것은 아니다.

지연이 커지면 순차 요청의 비용이 중요해진다. Delay24에서 새 정책 J 1.106045는 fixed-supervised512의 1.106083과 거의 같다. Delay96에서는 새 정책 1.146193이 fixed-certified512의 1.126864 및 fixed-supervised512의 1.125447보다 나빴다. Fixed 정책은 한 번에 label을 요청한다. 이번 결과는 label 절약만 최적화해서 큰 지연의 불리함을 해결할 수 없음을 보여준다.

이번 교체 후보는 기본값으로 승격하지 않는다. 후속 문제는 약한 prior의 조기 포기와, 중단 여부에 더해 다음 batch 크기를 선택하는 행동공간이다. 이 후속 알고리즘을 현재 구현이나 성공 결과로 제시하지 않는다.

근거: `signal/results/policy_rows.csv`, `primary_comparisons.csv`, `key_results.json`, `FAILURE_LOG.md`.

## 6. PhysicalTwin: 가정을 바로잡은 인증 경로와 정확도의 대가

같은 감사 36쌍에서 반복 잔차 분산을 추정하고, 자유도 24의 공통 분모 multivariate t로 공동 임계값을 계산했다. 같은 관측, 후보와 분산 추정을 사용하는 Bonferroni t보다 MAE가 2.7909% 낮아 사전 1% 기준을 통과했다. 별도의 block t 경로는 독립 Gaussian 반복 벡터 안의 상관과 이분산을 허용한다.

분산을 추정했다는 사실만으로 Gaussian 임계값을 그대로 써도 되는 것은 아니었다. 미리 고정한 기하의 독립 보정 20,000회에서 nominal 조건의 단순 plug-in Gaussian 사건 실패율은 2.940%였고, joint t는 2.215%였다. 실제 σ=0.06일 때 기존 σ=0.04 고정 방식은 10.705%, joint t는 2.500%였다. 상관 조건은 pooled joint t의 가정 밖이며 실패율이 22.350%였다. 해당 계약을 가진 block t는 0.900%였으나 훨씬 보수적이었다.

정확도의 대가도 보존했다. 두 등분산 조건의 joint t는 기존 고정 σ 방식보다 MAE가 5.0896% 높았다. 이 비교에는 최소 반복 수 1→2의 할당 차이도 포함된다. 감사 없는 target72의 MAE 0.024383은 family joint t의 0.028228보다 낮고 관측 수도 72쌍 대 144쌍으로 적었다. 따라서 새로운 조건부 감사 경로의 구현을 전체 정확도·비용 우월성으로 바꾸어 주장하지 않는다.

인증은 고정 메뉴 MSE에 한정된다. 연속영역 MAE나 실제 배터리 안전을 보장하지 않는다. 해당 Gaussian 계약에서 선택지로 사용할 수 있도록 추가하고, 알려진 σ 경로와 강한 target-only 대조군을 유지한다.

근거: `physical/results/primary_comparisons.csv`, `independent_calibration.csv`, `certificates.csv`, `CERTIFICATE_CONTRACT.md`, `DECISION.json`.

## 7. TwinResolve: 같은 정보의 단순화와 calibration을 분리하자 교체 근거가 사라졌다

Latent와 AR1이 같은 provisional/final release와 같은 성숙 bias history를 사용하게 했다. 같은 예측 분포에서 expert hull 안의 결정과 unrestricted direct quantile을 비교했다. Tail 보정에는 실제 발행한 예측의 오류가 최종 성숙한 이후에만 들어간다. 개발에서 선택한 empirical/Gaussian 혼합 강도는 0.5, 기준선으로의 step은 1.0이므로 선택 후보에는 추가 축소가 없다.

Hull→direct는 AR1 기준 controlled 3.9484%, 외부 5.3756%의 score 개선을 보였고 두 track 모두 0.5% 실용 차이의 동시 구간을 통과했다. 다만 direct action은 이전 단계에 이미 있던 강한 대조군이다.

모형의 AR1 교체는 controlled에서 latent direct보다 3.4807%, 외부에서 0.4747% 나빴다. 선택된 calibration 패키지는 외부 latent direct보다 3.0461% 나빴고 16/16 시드가 같은 방향이었다. 외부 AR1 단독의 0.475% 차이가 작은 편이라고 사후 비열등성 검증으로 바꾸지 않는다.

Coverage만 보면 결론이 달라질 수 있었다. 외부 AR1의 평균 절대 coverage 오차는 0.023531에서 calibration 후 0.012200으로 줄었지만, interval score는 2.5593% 나빠졌다. 구간 밖 확률은 0.216759→0.209883으로 줄어도, 구간 밖의 평균 초과거리는 0.369482→0.405065 kW로 커졌다. Width도 1.428283→1.436057 kW로 늘었다. 빈도만 개선하고 큰 miss의 손해를 키운 것이다.

초기 손해도 해결되지 않았다. 선택 후보는 latent direct 대비 겨울 첫24시간에서 11.7859%, 여름 첫24시간에서 4.1988% 나빴고 후기에도 손해가 남았다. 새 겨울 자료의 fitted latent R은 0.104545이며 하한에 붙지 않았고 여름만 0.0001이었다. 이전 자료에서 R이 하한이라는 관측을 모든 계절과 자료로 일반화할 수 없다. 이 fitted 값이 실제 물리 latent 분해의 식별을 증명하는 것도 아니다.

기존 latent direct를 유지한다. 전역 AR1 단순화와 이번 empirical calibration을 기본값으로 적용하지 않는다. 실제 provisional archive는 없으며, 외부 결과는 고정된 한 가구의 1,197개 실제 target과 모의 release 경로에 조건부인 결과다.

근거: `twinresolve/results/primary_comparisons.csv`, `PHASE_COMPARISONS.csv`, `POSTHOC_SCORE_DECOMPOSITION.csv`, `POSTHOC_PARAMETER_DIAGNOSTIC.csv`, `DECISION.json`.

## 8. 확인한 것과 재현 범위

| 프로젝트 | 구현·결과 확인 | 실제 독립 재현 범위 |
|---|---|---|
| Device | 핵심10개 및 운영 순서4개 시험, 예산·중복 label 비용·성숙 시각·deadline | 16시드 전체 관측과 정책을 재생성. 11개 CSV 바이트 동일 |
| Market | 핵심8개 시험, 192행·6 primary·eligibility·시간 순서·잠금 | 사전 지정 첫/마지막 시드와 두 fold의 4 bank. 전체32 bank 재생성으로 표현하지 않음 |
| Signal | 사전178개와 최종15개 검사, prefix2880개, bound5120개 | 저장된 경로에서 정책6720행 및 trace2880개 재생, 모델 refit 일치. 관측 생성기와 audit 전체는 재실행하지 않음 |
| Physical | 사전18개 계약 검사, 앵커·제약·예산·잡음 계약 | 16시드와 보정 실험 전체 재생성. 11개 결과 파일 바이트 동일 |
| Twin | 핵심12개, 같은 정보·성숙 시점·결측 시간축·SLSQP 및 batch Gaussian 대조 | 첫 시드45103을 별도 프로세스로 재생성. 5개 numerical checkpoint CSV 바이트 동일 |

통합 검증에서는 raw 행 25,312개를 근거로 42개 비교의 산술을 독립 재계산했다. 이는 25,312개의 독립 통계 표본이라는 뜻이 아니다. Device와 Signal의 목적함수 비용, Physical의 쌍/rollout 변환과 감사 잡음이 바뀌어도 유지되어야 하는 대조군도 다시 확인했다.

최종 보존 검사에서 이전 파일 4,422개의 SHA-256은 모두 같았고 누락은 없었다. 새 결과를 본 뒤 모형, threshold, 실용 기준을 다시 선택하지 않았다. 보고서의 숫자와 인증 범위는 분리된 검토 작업에서도 원시 파일과 대조했다. 이는 동일 작업 환경의 코드 검토이며 외부 기관의 인증을 뜻하지 않는다.

## 9. 정정과 실패를 보존한 방식

Device의 H8과 SE gate 개발 실패는 H32 mean 선택의 근거와 함께 남겼다. 최종 no-query guard 미달과 after-audit shift 손해는 그대로 남겼으며, 유리한 SE ablation으로 사후 교체하지 않았다.

Twin의 support 경계에서 발생한 부동소수점 문제는 허용된 수치 오차 범위 안에서 expected-score 계산 인수만 보호했다. 실제 발행 구간을 사후 성능에 맞춰 바꾸지 않았다. 디버깅에 사용한 원래 2009-01-15 구간은 최종 성능을 이용한 선택 없이 제외하고, 개발 선택 전에 2009-02-15 구간을 고정했다. 최초 코드, debug 자료, 변경 사유와 잠금 기록을 보존했다.

병렬 실행 중의 import 충돌, 작업자 급종료와 exit137은 실행 오류로 기록했다. 일부 종료의 원인을 메모리 문제로 확정하지 않았다. 완료 checkpoint를 해시로 보존하고 동일한 미완료 시드를 다시 실행했다. 잠긴 scientific 설정을 실행 편의 때문에 바꾸지 않았다. Market의 stale metric 메타데이터는 원본과 정정 schema를 같이 제공한다.

이 파일 뒤에는 공통 데이터·통계·문헌 근거와 다섯 프로젝트의 전체 상세 보고서를 수록한다. ZIP에는 코드, 설정, 원시 결과, 원본과 수정 기록, 개별 검증 및 재현 문서를 포함한다. 별도 검증 JSON에는 통합 산술과 보존 검사, 재현 범위, 완성된 ZIP의 member hash 및 CRC 확인 결과를 담는다.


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


## 부록 A. deviceguard 전체 방법과 결과


### DeviceGuard ENERGY v10 방법·결과·검증

#### 1. 결론

현재 모집단의 별도 유료 감사를 통해 기존 sensitivity 갱신을 허용하거나 중단하는 절차를 구현했다. 새 q 모형이나 복잡한 구매 ranking은 추가하지 않았다. 최종16개 fresh seed에서 기존4조건 평균 총목적값은 sensitivity 기준선보다-3.46934120% 낮았다. 하지만 기본 정책 승격 기준은 통과하지 못했다.

감사 전에 변화가 발생한 조건의 no-query 대비 잔여 손해가0.5060457970%로 사전 허용한0.5%를 근소하게 초과한다. 반올림하여 통과 처리하지 않는다. 감사 뒤에 다시 변화하는 조건에서는 no-query보다13.164516% 나쁘다. 현재 정보를 구매하는 효과는 확인했지만 모든 변화에 안전한 기본 정책을 완성한 결과는 아니다. sensitivity, none, 기존 source-screen 기준선을 보존한다.

#### 2. 구현과 정보 계약

최종 후보는`audit_gate_mean`이다. public source metadata로 선별한 뒤,32개 독립 current household에서 stale/missing 각각4개 calendar strata의 fast 측정치를 구매한다. 최대256개 query와256개 label, 최대768합성 비용단위이며 실제 label 중복은 한 번만 청구한다. 기존 pilot은32가구에서 여러 source/state를 fitting·audit에 나누어 약2915~2930단위를 지출한다.

최종 판정은 각 상태의 총 paired MSEgain/총기존score가 양수인지 확인한다. 분모가 양수인 경우 이는 관측 gain 총합의 부호와 같다. 허용된 상태에서도 원래 fitted sensitivity 갱신과 원래 score를 그대로 쓴다. source0만 구매하고 normal 상태는 갱신하지 않는다. 감사는 새로운 예측기 fitting에 사용하지 않는다.

source screen은 후속 정책보다 넓은 행동집합을 사용한다. fast source만 남기되 normal도 허용하므로 후속 정책의 정확한 net gain이 아니라 낙관적 source-model surrogate이다. mean gate는 score의 크기를 비용순이득에 맞춰 다시 보정하지 않는다. 가격은 선별값·기존 구매규칙·최종J에 반영되지만 screen 또는 positive-gain 판정 자체가 cost-net 개선을 보장하지 않는다.

원실험은 비교 정책의 counterfactual 결과를 만들기 위해 모든 감사 cohort를 생성한다. 미구매 분기는 그 관측을 사용하지 않고 비용0으로 계산한다. 따라서 실험 실행 자체에서 물리적 수집을 차단했다고 표현하지 않는다. 별도`operational_adapter.py`는 동일한 screen 통과 후에만 paid collection-and-settlement callback을 호출하도록 순서를 강제한다. callback0회·1회, 미성숙label거절, 잠긴 후보와 선택동일성의4개 기능시험을 통과했다. 실제 서비스에 연결하거나 배포한 것은 아니다.

Fast query는 cutoff+0.25에 도착하고 deadline은cutoff+1이다. target은cutoff+6, 새 audit label은target+2에 성숙한다. 모든 audit label의 성숙 이후 launch clock을 잡고, test batch의 cutoff·arrival·deadline·target에 이 offset을 더한다. 모든 선택 위치에서 audit label 성숙<선택cutoff<query arrival≤deadline<target을 검사했다. 대기 시각은 기록하지만 대기의 기회비용은J에 포함하지 않았다. 배치를 미룰 수 있는 업무 계약이다.

#### 3. 개발과 최종 분리

개발 seed40103,40240,40377,40514에서 초기H8 mean-of-ratios+SE gate는 안정 조건의 유익한 구매를 과도하게 차단했다. 이후 한 번의 H32 pooled-ratio 개발 비교에서 mean gate는 안정 slice 최대1%손해 기준 안에 있었고 SE gate는 초과했다. 이에 mean gate를 최종 후보로 고정했다. H8/H32에서는 표본 수와 추정기가 함께 달라졌으므로 그 차이를 표본 수 하나의 효과로 귀속하지 않는다.

최종 seed는41103+137i, i=0,…,15이며 개발과 겹치지 않는다. 최종 source/protocol hash를 먼저 고정했고, 각 seed의 모델·감사 evidence hash는 test cohort 생성 전에 고정했다. 최종 결과를 본 뒤 후보·가격·임계값·표본 수를 바꾸지 않았다. 초기 개발 결과와 변경 근거는`DEVELOPMENT_REVIEW.md`,두 development 디렉터리,`development_initial_protocol.json`에 보존했다.

#### 4. 주결과

주설정은 heterogeneous, budget0.5, price0.02이다. 각 값은16개 seed 평균이며 J는 공공자료 표준화 MSE+price×(실제감사비용+실제배포query비용)/36,864사례이다. 실제 금액이 아니다.

| 조건 | sensitivity J | 후보 J | sensitivity 대비 | none 대비 | Holm p: sensitivity |
| --- | --- | --- | --- | --- | --- |
| ar1 | 0.48675163 | 0.49119776 | +0.913430% | -7.337314% | 0.23469 |
| seasonal | 0.35567353 | 0.35603320 | +0.101124% | -18.964512% | 1.10596e-09 |
| regime_shift | 0.56669978 | 0.56669978 | +0.000000% | +0.000000% | 1 |
| post_sentinel_shift | 0.70531083 | 0.62714803 | -11.082036% | +0.506046% | 4.64773e-11 |
| after_current_audit_shift | 0.69990707 | 0.70018587 | +0.039833% | +13.164516% | 0.038884 |

기존4조건 macro는 후보0.5102696930, sensitivity0.5286089408, 차이-0.0183392478이다. 점별95%CI는[-0.0203474758,-0.0163310197], p=4.6735484e-12이며16/16seed에서 개선했다. 이 macro는 사전에 정한 기존4조건의 동일 가중 평균이고 추가 after-audit stress를 포함하지 않는다.

사전 최소실질개선0.5%와 macro 검정은 통과했다. 안정 조건 평균손해 최대값0.91342980%도1%한도 안에 있다. 그러나 AR1과 seasonal의 candidate-vs-sensitivity는 모두16/16seed에서 나쁘다. 한도 안에 든 점추정과 무해성 또는 동등성의 입증은 다르다. 특히 post-sentinel-shift의 none 대비0.5060457970%는0.5%한도를 넘으므로 최종 승격은 실패다.

#### 5. 경계 미달의 원인

Post-sentinel-shift에서15/16seed는 구매0으로 복귀하며 MSE가 none과 정확히 같다. 나머지는 seed[42199]이다. 이 seed는 missing 상태의 감사 gain ratio가약0.446142로 양수여서8,704개 fast query를 구매한다. 그 ratio의 clusterSE는약0.657708이고1.28SE를 뺀 값은약−0.395724이다. 최종 mean gate는 불확실성을 위험 인증으로 바꾸지 않으므로 이 부호 오류가 남았다.

16seed 평균 no-query 대비 잔여J는 다음처럼 분해된다.

| 성분 | 평균J 차이 |
| --- | --- |
| 예측MSE 증가 | 0.002451635855 |
| 잘못 허용한 배포query 비용 | 0.000295138889 |
| 유료감사 비용 | 0.000410902235 |
| 합계 | 0.003157676979 |

위 seed를 제거하거나 사후 threshold를 바꾸지 않는다. 더 강한 SE gate는 이 구매를 막았지만 같은 감사·비용에서 AR1 총목적값을 mean gate보다3.189937% 악화시켰고 Holm p=0.0022940866이다. 오류 하나를 막는 것과 좋은 구매를 유지하는 것 사이의 비용이 실제 ablation에 나타난다.

After-current-audit-shift에서는16/16seed가 두 상태의 갱신을 계속 허용한다. 이는 이 고정 정책이 감사 뒤의 새 라벨을 받아 변화를 재검출하지 않음을 보여준다. 모든 가능한 검출기가 그 변화를 정보론적으로 식별할 수 없다는 뜻은 아니다. 서로 다른 법칙의 모든 batch metadata 분포가 동일함을 증명하지 않았다.

가격0.02의 null-response candidate 행은160개이며 감사구매는0개, 배포구매 총합은0이다. 이 행수는 독립 표본 수가 아니라16seed×5조건×2예산의 점검 범위이다.

#### 6. Factorial 해석과 통계

같은 H32 감사·동일비용·동일 fitted updater 아래 paid-no-gate→mean-gate는 상태 적격성 효과, mean-gate→SE-gate는 SE penalty 효과를 분리한다. Test 결과는 선택 뒤의 평가에만 사용한다. 비용이 다른 기존 source-screen과의 차이는 전체 시스템 비교이며 감사 효과만의 순수 인과대조가 아니다.

전체원자료는5조건×3response×2예산×2가격×6정책×16seed=5,760행이다. 독립 반복단위는16개 RNG seed다. Deployment10개, mechanism10개 대조를 별도 Holm family로 처리하고 macro1개를 별도로 보고한다. 점별CI는 동시CI가 아니며 모든 탐색적 대조의 전역FWER를 주장하지 않는다. 가구·상태·정책 행을 독립 n으로 세지 않는다.

새 current-audit label에는 DP 기법을 적용하지 않았다. 기존 고정 training cohort의 nominal DP accounting과 전체 파이프라인의 보호 범위를 혼동하면 안 된다. 실제 운영 meter 자료로 end-to-end forecast가 검증된 결과도 아니다.

#### 7. 검증과 실행 예외

모든16seed를 별도 실행으로 재현했고11개 top-level CSV가 바이트 단위로 같았다.20개 primary 차이·paired t를 독립 재계산하고, 실제 query+중복제거label 비용,hard cap,절대시각·deadline,11개 원자료/집계CSV의 일관성을 확인했다. 핵심10개 불변식과 별도 운영순서4개 기능시험을 통과했다. 이 재실행은 새 통계 표본을 추가하지 않는다.

초기 final 프로세스가12seed 뒤exit137로 중단되었다. 정확한 원인은 확정하지 않았고 자원 압박 가능성을 기록했다. 완성 checkpoint를 보존하고 나머지4seed만 메모리 제한 실행으로 계산한 뒤 사전 seed 순서로 원본 CSV 바이트를 합쳤다. 초기 재개 helper의 legacy run 이름충돌은 명시경로 import로 해결했으며 과학적 모델·설정·통계 소스는 바뀌지 않았다. 완료 checkpoint는 각 member의 SHA256을 확인한 zip에 보존했다. 과학적 기준 미달과 실행 예외를 구별한다.

#### 8. 유지·중단 및 근거

H32 mean gate와 operational adapter는 재현 가능한 연구 옵션으로 남긴다. 현재 최종결과로 sensitivity/none 기본값을 대체하지 않는다. 추가임계값 탐색,더 큰 learner,후행shift에 대한 보장 주장은 중단한다. 다음 연구는 새 개발자료에서 감사 표본 효율,비용순이득 추정,감사 이후 지속 관측의 실제 비용을 다뤄야 한다.

핵심 근거는`results/per_seed.csv`, `primary_comparisons.csv`, `macro_comparison.csv`, `audit_evidence.csv`, `audit_queries.csv`, `receipts.csv`, `VERIFICATION.json`, `EXECUTION_FAILURES.json`이다. 재현 방법과 필수 frozen dependency는`REPRODUCE.md`, `DEPENDENCIES.json`에 있다.

선행연구의 순차 위험 모니터링과 검증 후 선택은 방법론 배경이다. 본 실험은 해당 논문의 e-process 또는 finite-sample risk-control 정리를 구현했다고 주장하지 않는다.

- Timans et al., On Continuous Monitoring of Risk Violations under Unknown Shift, UAI2025. https://proceedings.mlr.press/v286/timans25a.html
- Zecchin et al., Adaptive Learn-then-Test: Statistically Valid and Efficient Hyperparameter Selection, ICML2025. https://proceedings.mlr.press/v267/zecchin25a.html


## 부록 B. market 전체 방법과 결과


### ENERGY MarketForge v10: 구현, 외부 검증, 채택 판단

#### 1. 결론

현재 증거에 따른 채택 적격성 판단과 과거 prior에 따른 강도 선택을 분리했고, 상태 빈도와 관측 origin의 가중 집중도를 분리하는 정규화를 구현했다. 사전에 고정한 후보는 `gate_e1_information`다. 새 UCI235 단일 가구의 2009년과 2010년 시간 블록에서 16개 seed, 32개 bank를 실제 CPU로 평가했다.

후보 평균 MAE는 0.318006003950 kW, 원래 강한 `legacy_gate`는 0.318024952660 kW다. 후보의 상대 변화는 -0.00595825%, deployment family Holm p=0.269786114다. 사전 최소 0.5% 개선과 유의성 기준을 모두 충족하지 못했다. fold 평균 1% 및 fold×state 평균 2% 손해 제한은 충족했지만 그것만으로 개선 성공이 되지는 않는다. 최종 판단은 기존 legacy 유지다. 최종 점수가 조금 더 좋은 다른 ablation으로 갈아타지 않는다.

2×2 실험에서 eligibility의 외부 결과 효과는 정확히 0이었다. 정보량 정규화는 mass 정규화보다 +0.00724183% 악화했다. factorial Holm p=0.001011872로 seed 변동에 대해 일관된 차이였으나 절대 차이는 0.000023028 kW에 불과하다. 통계적 일관성과 실질적 가치가 다름을 보여준다.

근거는 `results/rows.csv` 192행, `primary_comparisons.csv` 6행, `state_rows.csv` 576행이다. 아래 모든 primary 비교는 두 fold를 seed 안에서 동일 가중 평균한 16개 paired 값에 기초한다.

#### 2. 무엇을 바꿨는가

기존 bank의 일곱 direction, direction selector, gamma 0부터 1까지 간격 0.05의 grid, 48-origin block, SE 계수 1.28, prior 강도 64를 보존했다. 새 신경망이나 새 direction을 추가하지 않았다. 하나의 bank와 선택 direction을 여섯 방법이 공유하므로 대조는 gate 변경에 집중된다. `gate_e0_mass`의 gamma는 각 bank에서 frozen v9 구현과 배열 완전 일치를 검사했다.

첫 변경은 적격성이다. 상태별 gamma=0을 항상 허용하고, gamma>0은 현재 gate 구간에서 계산한 `절대오차 차이 + 1.28 × block SE < -1e-12`일 때만 허용한다. 적격한 집합 안에서 기존 목적함수인 현재 증거 점수와 `alpha × (gamma-prior_gamma)^2`의 합을 최소화한다. prior_gamma는 더 이른 select 구간에서 추정한다. E0은 이 적격성 제약을 적용하지 않고, E1은 적용한다. gamma=0의 prior 상수를 모든 점수에서 빼기만 하면 argmin은 변하지 않는다. 실제 변경은 허용되는 gamma 집합을 바꾸는 것이다.

두 번째 변경은 prior 정규화다. 상태별 origin 가중치를 w_t라고 하면 기존 분모는 `sum(w_t)`, 새 분모는 `sum(w_t)^2 / sum(w_t^2)`다. alpha는 `64 × mean(abs(direction)) / 분모`다. 후자는 동일한 상태의 origin 가중치를 공통 양의 상수로 배율 변경했을 때 변하지 않는다. 모든 path probability의 임의 변경에 불변이라는 뜻은 아니다. 시간 상관을 제거한 독립 ESS도 아니다. 이름을 `weight_normalized_origin_count`로 기록했다.

이 설계는 regularization과 채택의 역할을 분리하는 공학적 개선이다. 선행연구 전체에 대한 최초성 주장은 하지 않는다. gate 라벨을 적격성 검사와 gamma 선택에 재사용하고 21개 후보를 비교한다. 현재 SE 점수를 확률적 위험 보증이나 유효한 confidence bound로 해석하지 않는다. 통계적으로 보정된 선택과 검정의 관계는 [Zecchin 등, Adaptive Learn-then-Test, ICML 2025](https://proceedings.mlr.press/v267/zecchin25a.html)를 참고했으나 그 논문의 절차나 보증을 구현한 것은 아니다.

#### 3. 새 자료와 시간 계약

공식 출처는 [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption), DOI [10.24432/C58K54](https://doi.org/10.24432/C58K54), CC BY 4.0이다. 원본 ZIP은 `external_data/household_power_original.zip`, SHA256 `9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff`다. 원자료 2,075,259분을 좌측 폐구간의 10분 평균 207,527행으로 집계했다. 원자료 범위는 2006-12-16 17:24부터 2010-11-26 21:02까지다. 자세한 provenance는 `external_data/SOURCE.json`과 `prepare_data.py`에 있다.

타깃은 다음 여섯 10분 구간의 평균 active power를 평균한 다음 한 시간 평균 kW다. 에너지 Wh가 아니다. 다음 여섯 bin 모두 각 10개의 실제 관측을 가진 경우만 평가한다. 원자료 전체에서 불완전 타깃 bin은 2,663개다. 입력의 과거 결측만 forward fill하고 미래값 보간이나 backward fill은 하지 않는다. 타깃의 완전 관측 여부에 따른 complete-case 평가이므로, 타깃이 관측되지 않은 모든 운영 상황까지 검증한 것은 아니다.

입력은 과거 active power lag1/lag6/lag144와 과거 6/24-bin 평균, 시각·주말·이전 meter 결측 지표, 보조 전기 센서 다섯 개다. 보조 센서는 reactive power, voltage, sub-metering 1/2/3이다. fresh는 t-1, delayed는 t-7, unavailable은 훈련 평균으로 대체한다. active power meter의 과거값은 t-1에 이용 가능하다고 가정한다. 이는 보조 전기 센서의 가용성 실험이며 기상자료 검증이 아니다. 실제 배포시각이나 revision archive가 없는 자료이므로 운영 지연은 모델링한 가정이다. 원자료의 현지 시각을 그대로 사용하며 UTC/DST 변환을 주장하지 않는다.

| fold | 훈련 | 개발 | 최종 test | 훈련/개발/test origin 수 |
| --- | --- | --- | --- | --- |
| year2009 | 2007년 | 2008년 | 2009년 | 51,897 / 52,596 / 52,027 |
| year2010 | 2007~2008년 | 2009년 | 2010-01-01~2010-11-26 | 104,498 / 52,027 / 45,652 |

같은 정해진 chronology에서 2009년 결과가 다음 2010년 개발 구간에 들어가는 것은 사전 rolling 계약이다. 2009년 최종 성능을 보고 알고리즘을 고르거나 변경하지 않았다. 각 fold의 개발 구간은 base 30%, select 35%, gate 35%로 나누고 경계에서 예측 horizon에 맞춘 5-origin purge를 사용한다. 최대 훈련 타깃 시각은 개발 시작보다, 최대 개발 타깃 시각은 test 시작보다 엄격히 이르다. gate origin 수는 18,409/18,210, select origin 수는 18,404/18,204다.

v9에서 이미 사용한 Tetouan은 개발·회귀 확인용으로만 남겼다. debug seed 99961002는 축소 bank였고, 선택 가능한 최종 후보와 파라미터는 성능 기반 선택 없이 고정했다. 선택적 Tetouan 12-bank 개발 작업은 완료된 5-bank를 보존하고 중단했다. 새 UCI235 최종 source/data/protocol hash 고정 시각은 `PROTOCOL_LOCK.json`의 2026-11-26T16:57:41.731876+00:00이다. 최종 seed는 42103+137i, i=0,...,15이며 개발 seed와 겹치지 않는다.

#### 4. 사전 대조 결과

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

##### 사전 손해 제한

| fold | 후보 MAE | legacy MAE | 전체 변화 | fresh 변화 | delayed 변화 | unavailable 변화 |
| --- | --- | --- | --- | --- | --- | --- |
| year2009 | 0.322566278 | 0.322566278 | +0.000000% | +0.000000% | +0.000000% | +0.000000% |
| year2010 | 0.313445730 | 0.313483627 | -0.012089% | -0.012119% | -0.010670% | -0.012803% |

최악 fold 평균 변화는 +0.000000%, 최악 fold×state 평균 변화도 +0.000000%다. 두 제한은 통과했지만 최소개선 및 통계적 근거 제한을 통과하지 못했으므로 전체 채택은 거절이다. 여기서 제한은 관측한 fold/state 평균에 대한 규칙이다. 개별 origin이나 개별 seed 손해의 확률적 보증이 아니다.

#### 5. 원인 진단과 실제 남은 개선 폭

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

#### 6. 통계적 해석의 범위

독립 반복 단위는 고정된 시계열에 대한 16개의 계산 seed다. 두 연도를 먼저 seed 내부에서 평균했다. 32 bank를 독립 표본 32개로 계산하지 않았으며, 수만 origin을 독립 반복으로 계산하지도 않았다. 단일 가구이므로 16가구나 서로 독립인 16개 환경의 근거가 아니다. 계절성과 meter 특성, 겹치는 훈련/개발 자료, 시간 상관은 남는다. paired-t CI와 p는 이 고정 데이터에서 seed에 따른 변동을 요약한다. 모집단 가구, 새 기관, 미래 변동에 대한 불확실성은 포함하지 않는다.

누출 검사는 선택에 test 타깃 0개 사용, test 타깃 교란 시 gamma 불변, 공통 bank/direction, 훈련·개발·test chronology, gamma=0 가능성, E1의 nonzero current evidence 조건을 확인했다. 이 검사는 보증 정리의 대체물이 아니다. 특히 gate 점수의 1.28 SE가 실제 선택 후 위험 한계를 제공한다고 주장하지 않는다.

#### 7. 계산과 검증

최종 bank 32개는 총 1,638,400개의 warmup 신경망 update를 수행했고 bank당 일곱 direction과 네 ridge penalty를 사용했다. 여섯 gate arm은 bank를 공유하며 추가 gate용 신경망 update는 0이다. gate label 수와 연산량은 `results/costs.csv` 32행에 기록했다. 라벨 구매 비용이나 서비스 지연의 경제적 비용을 모델링한 실험은 아니다. 자원 경합과 중단이 있었으므로 elapsed time을 알고리즘 속도 우위로 사용하지 않는다.

사전 지정 year2009/year2010 각각 첫 seed42103과 마지막 seed44158, 총 4 bank를 독립 재실행했다. 각 bank의 여섯 원자료 CSV와 decisions JSON이 최종 checkpoint와 SHA256 바이트 일치했다. 32-bank 전부를 재학습한 것은 아니다. 전체 최종 192행과 6개 primary 대조는 별도로 다시 집계하여 paired-t, exact sign, Holm 보정을 검증했다. state contribution의 합이 전체 MAE와 일치함을 확인하고 8개 단위 검사를 통과했다. `VERIFICATION.json`, `TESTS_FINAL.log`, `verify_subset.py`가 증거다.

실행 실패와 과학적 미달은 별도로 보존했다. 선택적 개발 중단, 6-bank 완료 후 순차 실행의 의도적 중단, ProcessPool의 BrokenProcessPool, 독립 shard1의 exit137, 자원 안정화를 위한 shard2의 의도적 중단이 있었다. 강제 종료 원인은 확정하지 않았고 메모리 압박은 가능성으로만 기록했다. 이후 완료 checkpoint를 보존하고 독립 exec shard를 최대 2개로 재개했다. final source/protocol을 바꾸지 않고 처음 정한 fold/seed 순서로 CSV 본문을 바이트 병합했다. 실행 예외 기록은 `EXECUTION_FAILURES.json`, 각 output의 `FAILURE.json`, `SHARD_PLAN.json`, `SHARD_PROGRESS_*.json`에 있다. 누락된 32 bank는 없으며 원래 보존 6 bank의 hash를 병합 때 다시 검사했다.

메타데이터 표현 오류 한 건도 숨기지 않았다. frozen data constructor에서 상속된 `metadata.primary_metric=standardized_target_MSE` 문자열이 남아 있다. 실제 v10 평가는 `rows.csv`의 `objective=native_mae`, `native_unit=kW`와 source의 `abs(pred-y)` 계산을 따른다. `Wh_mae`도 물리 단위가 아닌 과거 내부 식별자다. `RESULTS_SCHEMA.json`에 수치와 잠긴 원본을 바꾸지 않는 해석 정정을 남겼다. MSE 결과를 MAE로 재명명하거나 변환한 것은 아니다.

#### 8. 다음 판단

legacy를 유지한다. 새 eligibility는 해로운 prior가 현재 evidence를 압도하는 구조를 차단하는 구현상 방어장치로 남길 수 있지만, 이번 외부 데이터에서 추가 이득이나 확률적 안전성을 입증하지는 못했다. 정규화는 분리해야 하는 개념을 더 명확히 만들었지만 성능 개선 근거는 없다. 현재 bank의 작은 oracle 여지를 고려하면 다음 연구는 gate의 파라미터 반복 조정보다 새로운 예측 정보, direction 품질, 다른 가구·운영시점 검증에 초점을 두는 것이 타당하다. 모든 변경과 검증은 오프라인 연구 범위이며 실제 서비스 배포를 의미하지 않는다.

#### 산출물과 정확한 재현 근거

기준 디렉터리는 `/workspace/scratch/175692e40ad2/work/energy_method_lab/v10/market`다. 코드와 protocol은 이 디렉터리에, frozen 의존 파일은 `DEPENDENCIES.json`에, 결과는 `results/`에, 실제 4-bank 재현은 `reproduction_subset/`에 있다. 주요 raw는 `rows.csv`, `state_rows.csv`, `gate_rows.csv`, `gate_curve.csv`, `diagnostics.csv`, `costs.csv`, `decisions.json`이다. primary 비교와 seed 단위 값은 `primary_comparisons.csv`, `macro_per_seed.csv`, `factorial_per_seed.csv`다. `KEY_FINDINGS.json`은 위 해석에 사용한 필터·분모·판단을 기계 판독 가능한 형태로 제공한다. 절차는 `REPRODUCE.md`에 있다.


## 부록 C. signal 전체 방법과 결과


### ENERGY SignalForge v10 구현 및 확인 결과

#### 판정

구현과 검증은 완료했으나 두 강한 고정512 기준선에 대한 사전 실용·통계 기준을 모두 충족하지 못했다. 기존 방법의 전면 대체는 권하지 않는다.

이번 평가의 정책 입력은 독립 역사 bank 256개로 추정한 p0이며, 실제 잠재 p0를 제공하지 않았다. 최종16개 seed는 43103+137i이다. 선택된 설정은 separated_ridge_200.0이며 최종 결과를 보기 전에 잠갔다. 개발 선택과 최종 평가 결과는 분리했다.

#### 무엇을 개선했는가

v9에서 이미 작동한 independent betting과8개 후보를 유지했다. 개선은 continuation feature와 학습 응답에만 적용했다. 미래 위험 개선을 현재 선택을 미래 후보의 현재 버전으로 바꾸는 항과 그 후보가 이후 fitting으로 변하는 항으로 분해했다. 첫 항을 순수한 인과적 인증 효과라고 주장하지 않는다. 고정 p0-only/spectral/baseline은 두 번째 항이0이다. 두 ridge는 서로 다른 feature 집합을 사용하므로 동일 회귀를 두 번 적은 구성이 아니다.

후보별 upper와 empirical ranking 차이, fixed/fitted 상태, 이전 prefix 대비 fitted 후보 순위 변화가 feature에 추가됐다. 미래 라벨 수와 서비스 지연 비용도 따로 예측한다. 위험 인증 경계나 후보 fitting 자료를 바꾸지 않았고 current fitting 라벨을 임의로 audit에 재사용하지 않았다.

#### 개발과 독립성

64개 개발 seed를4개 stage의 독립16개 seed block으로 나누어 후진 학습했다. 별도16개 개발 선택 seed에서 penalty10/50/200 중 하나를 선택했다. 선택 기준은 cap512의10개 operator/world 셀과3개 지연 평균이었다. 선택 평균은 {'separated_ridge_10.0': 1.1168185925209173, 'separated_ridge_200.0': 1.1165578185038167, 'separated_ridge_50.0': 1.1167527467001965}이다. 이 숫자는 개발용이며 최종 성능 근거로 세지 않는다.

회귀 응답에는 합성 true risk를 사용했다. 배포 feature와 stopping API에는 world, operator명, true risk, 미래 라벨이 없다. 입력 p0는 현재 라벨과 독립인256개 라벨 bank에서 추정한다. 각 seed 아래 world, 지연, cap 행은 독립 표본이 아니다.

#### Primary 결과

필터는 `results/policy_rows.csv`, cap512, label_delay0, estimated_p0256이다. 가격0.1, horizon1024를 고정했다. 각 seed 안에서 두 operator와 다섯 world를 먼저 평균했다. 아래 차이는 v10에서 비교군을 뺀 값이며 음수가 좋다. paired t와 exact sign에 각각 Holm4를 적용했다. 구간은 pointwise95%이며 동시 구간이 아니다. 실용 기준은 평균차 -0.01 이하이다.

| reference | candidate_mean | reference_mean | difference | ci95_pointwise_low | ci95_pointwise_high | p_holm | sign_p_holm | wins | ties | losses | practical_mean_improvement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v9_frozen_transfer | 1.09212 | 1.09809 | -0.00597135 | -0.0116963 | -0.000246386 | 0.0839862 | 0.0638123 | 13 | 0 | 3 | False |
| refit_v9 | 1.09212 | 1.09302 | -0.000900181 | -0.00540992 | 0.00360956 | 0.676546 | 0.454498 | 10 | 0 | 6 | False |
| fixed_certified | 1.09212 | 1.10119 | -0.00907519 | -0.0142095 | -0.00394089 | 0.00745265 | 0.0167236 | 14 | 0 | 2 | False |
| fixed_supervised | 1.09212 | 1.09963 | -0.00751125 | -0.0126278 | -0.00239472 | 0.0206867 | 0.153625 | 12 | 0 | 4 | False |

frozen-v9는 기존 known-p0/zero-delay 학습 정책을 이번 조건으로 옮긴 transfer 비교다. refit-v9는 v9 feature와 ridge10을 동일한 새 개발 자료와 지연을 반영한 target으로 다시 학습했다. fixed-certified는 같은 위험 인증을 유지하고, fixed-supervised는 모든 요청 라벨을 fitting에 쓰되 baseline 대비 위험 인증을 제공하지 않는다. 후자의 강한 위험 성능을 숨기지 않았다.

#### 지연과 비용 조건

아래는 cap512에서10개 셀과16개 seed를 동일 가중한 목적함수다. 지연24/96은 탐색적 스트레스이며 별도의 primary 성공으로 세지 않는다.

| method | 0 | 24 | 96 |
| --- | --- | --- | --- |
| continuation_v10 | 1.09212 | 1.10605 | 1.14619 |
| first_certificate | 1.11615 | 1.12723 | 1.16047 |
| fixed_certified | 1.10119 | 1.10761 | 1.12686 |
| fixed_supervised | 1.09963 | 1.10608 | 1.12545 |
| no_query | 1.32502 | 1.32502 | 1.32502 |
| refit_v9 | 1.09302 | 1.10814 | 1.14754 |
| v9_frozen_transfer | 1.09809 | 1.1134 | 1.15932 |

현재 episode는 고정 iid이고, 한 묶음 응답을 받는 데0/24/96 forecast period가 걸린다. 순차 요청은 묶음마다 기다리며 최종 중단까지 baseline을 사용한다. fixed512는 한 묶음으로 요청한다. 지연에 따른 실제 에너지 release 과정을 재현한 실험은 아니다.

모든 요청 라벨을 지불한다. cap512 delay0의 v10에서160개 seed×조건 중 최종 baseline으로 돌아오면서 양의 라벨을 지불한 사례는 47개다. 평균 요청 수는 329.000000, 평균 paid-but-abstained 라벨은 41.200000다. 이런 지출이 사전적으로 전부 낭비였다고 단정하지 않는다.

가격 민감도 파일 `results/frozen_policy_repricing.csv`는 선택과 요청 라벨 수를 고정하고 가격만 바꾼 결과다. 가격별 재학습을 한 것이 아니다. 역사 channel 라벨8192개와 p0 bank256개는 별도 열로 기록했고, current-label 비용에 매번 새로 구입하는 비용으로 더하지 않았다.

#### 조건별 기전 진단

아래 cap512 delay0 셀별 차이는 탐색적이다. 각 셀의 분모는16개 seed다. full-law에서 이전의 exact p0-only와 달리 이번 p0-only는256개 bank로 추정되므로 처음부터 Bayes 최적이라는 설명을 사용하지 않는다.

| operator | scenario | delta_v9_frozen_transfer | wins_v9_frozen_transfer | losses_v9_frozen_transfer | delta_refit_v9 | wins_refit_v9 | losses_refit_v9 | delta_fixed_certified | wins_fixed_certified | losses_fixed_certified | delta_first_certificate | wins_first_certificate | losses_first_certificate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strong_control | combined_prior_law_shift | 0.00232218 | 0 | 2 | 0.000424029 | 1 | 2 | -0.00326159 | 1 | 0 | -0.0504219 | 9 | 3 |
| strong_control | partial_law_shift | 0.000269588 | 0 | 1 | 0.000269588 | 0 | 1 | 0 | 0 | 0 | -0.0390528 | 9 | 2 |
| strong_control | prior_shift | 0.000144247 | 3 | 2 | -0.00406691 | 2 | 2 | -0.000445247 | 4 | 2 | -0.000241628 | 3 | 2 |
| strong_control | same_events_law_shift | -0.00789306 | 5 | 3 | -0.00789306 | 5 | 3 | -0.0310792 | 13 | 1 | -0.0735872 | 5 | 2 |
| strong_control | stable | -0.0199219 | 10 | 0 | 0.00117188 | 2 | 6 | -0.0333984 | 13 | 0 | -0.0333984 | 13 | 0 |
| weak_original | combined_prior_law_shift | -0.0194545 | 4 | 2 | 0.0120677 | 0 | 2 | 0.0112062 | 0 | 1 | -0.0219602 | 7 | 2 |
| weak_original | partial_law_shift | -0.00142806 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000936322 | 0 | 1 |
| weak_original | prior_shift | -0.00564051 | 4 | 3 | -0.00999844 | 4 | 2 | 0.0277466 | 2 | 6 | 0.028802 | 3 | 7 |
| weak_original | same_events_law_shift | -0.00791619 | 1 | 0 | 0 | 0 | 0 | -0.0228483 | 11 | 1 | -0.0126864 | 2 | 0 |
| weak_original | stable | -0.000195312 | 1 | 5 | -0.000976563 | 3 | 7 | -0.0386719 | 15 | 0 | -0.0386719 | 15 | 0 |

세부 위험, 요청 수, 선택 후보와 predicted certificate/learning gain은 `mechanism_cells.csv`, `results/policy_rows.csv`, `results/policy_traces.json`에 남겼다. 평균 개선이 있을 때에도 일부 조건의 과소 구매와 과잉 구매를 별도로 확인해야 한다. 이번 비교는 feature 보강과 응답 분해를 함께 바꿨으므로 각 요소의 단독 인과적 기여를 식별하지는 않는다.

#### 검증

사전 불변식 178개와 최종 검증 15개를 통과했다. 확인 대상은 후보별 fitting/audit 독립성, 고정 후보 불변성, 분해 항등식, 서비스 비용 항등식, 현재 prefix만 읽는 요청 trace, 동일 정보 계약, 무라벨 prior/full 구별 불가능성이다.

최종 audit에서 비어 있지 않은 상계 5120개 중 관측된 실패는 0개다. 인증 정책의 기록된 risk harm 행은 0개다. 행들은 서로 의존하므로 이 숫자를 독립 calibration 시행 수로 바꾸지 않았다.

재생 검증: separate process; all6720 policy numeric rows and2880 traces reproduced from saved observable paths; generator and audit not rerun. 별도 프로세스에서 저장된 관측 feature 경로와 잠금 모델로6720개 정책 행의 stopping, 요청 수, 위험 및 비용 수치와2880개 정책 trace를 재구성했다. 모든 trace는 byte 단위로 일치했고 정책 수치 오차는1e-12 이내였다. 원시 CSV의 모든 metadata/forecast hash를 재생한 것은 아니며 fixed-supervised forecast hash 자체는 재구성하지 않았다. Audit와 관측치 생성기를 두 번 실행하지 않았다. 선택 모델과 refit 모델은 저장된 개발 사례로 fitting을 다시 수행해 일치를 확인했다.

#### 남은 한계와 보존 결정

위험 인증은 baseline 대비 위험만 제어한다. 총비용 개선, fixed-supervised 대비 우월성, 전역 optimal stopping은 보장하지 않는다. 조건별 실패를 숨기거나 최종16개 seed에 맞추어 재튜닝하지 않았다. 이번 결과가 미달한 primary 비교는 `FAILURE_LOG.md`에 명시했다. v1-v9 파일은 변경하지 않았다.

전체 데이터는36 outcome의 합성 세계다. 실제 에너지 데이터, 시간적으로 변하는 현재 분포, 외부 prevalence에서의 이득은 아직 검증하지 않았다. 위험 보장은 고정 episode iid와 외부 bank 독립성, 사전 지정8후보×5look 등의 기존 가정을 유지한다.

#### 선행연구와 새로움의 범위

- Waudby-Smith and Ramdas, bounded-mean betting: https://arxiv.org/abs/2010.09686
- Zecchin, Park and Simeone, Adaptive Learn-then-Test, ICML2025: https://proceedings.mlr.press/v267/zecchin25a.html
- Ernst, Geurts and Wehenkel, batch fitted value methods, JMLR2005: https://www.jmlr.org/papers/v6/ernst05a.html

Betting, e-process 순차 검사, 후진 회귀 정책 학습 자체는 기존 방법이다. 본 구현의 연구 대상은 고정 후보와 학습 후보의 차이를 활용한 continuation 응답 분해와 비용/서비스를 포함한 구매 결정이다. 새로운 통계 정리나 선행연구 최초성은 주장하지 않는다.

#### 재현

코드와 명령은 `REPRODUCE.md`, 기계 판독 계획은 `protocol.json`, 사전 hash는 `source_lock.json`, 학습 후 hash는 `policy_lock.json`에 있다. 원시 CSV, 학습 target, 모델과 실패 결과를 함께 보존한다. 큰 feature 사례 JSON은 gzip으로 압축할 수 있고 원래 hash와 압축 hash를 `artifact_compression.json`에 기록한다.


## 부록 D. physical 전체 방법과 결과


### PhysicalTwin v10: 감사 잡음의 미지 분산과 상관 구조를 분리한 개선

작성일: 2026-11-26. 수치의 원본은 이 디렉터리의 `results/`이며, 실제 실행한 시뮬레이션 결과다. 실제 배터리 실험 결과는 아니다.

#### 1. 판정

이번 변경은 기존 물리 모형, 앵커, 제약식, 네 후보의 구성과 144쌍 예산을 유지하면서 감사 단계의 잡음 크기를 알고 있다고 두던 가정을 완화한다. 미지의 공통 Gaussian 분산에서는 `joint_t`를 사용할 수 있도록 구현했다. 입력점 사이에 Gaussian 상관이 존재하는 경우에는 별도 `block_t` 경로를 구현했다. 잡음 종류를 시뮬레이터에서 알아내 자동으로 방법을 고르는 코드는 없다.

미지 공통 분산에서 `joint_t`의 평균 연속영역 MAE는 같은 분산 추정과 같은 관측을 사용하는 `bonferroni_t`보다 2.7909% 낮았다. 16개 독립 성능 시드 모두 개선됐고 Holm3 보정 paired t p는 1.28e-8이다. 이 비교는 사전에 정한 1% 실용 기준도 통과한다.

하지만 기존 고정 잡음 방식보다 모든 면에서 좋아졌다는 결과는 아니다. 두 등분산 조건을 합치면 MAE는 5.0896% 높다. 특히 실제 감사 표준편차가 0.06인데 기존 방식이 0.04로 계산하는 조건에서 기존 방식은 더 공격적인 수정을 허용한다. 그 조건에서 별도 독립 보정 실험의 모멘트 사건 실패율은 기존 방식 10.705%, `joint_t` 2.500%였다. 정확도와 확률적 인증의 가정 적합성을 구분해야 한다.

감사 없이 표적 72쌍을 학습한 강한 대조군도 유지했다. 이 방법의 MAE 0.024383은 `joint_t`의 0.028228보다 낮고, 관측 쌍도 72 대 144로 적다. 따라서 `joint_t`는 고정된 메뉴에서 기존 물리 기준에 대한 손실 상계를 요구하는 경우의 선택지다. 연속영역 MAE만 최소화하는 전체 기본값으로 승격하지 않는다.

#### 2. 유지한 부분과 바꾼 부분

| 요소 | v10 처리 |
|---|---|
| 물리 기준과 원래 앵커 | 그대로 유지 |
| Gray-box 제약과 배포 시 convex mixing | 그대로 유지 |
| 후보 | source72+target36의 gray4/gray7, target36의 gray4/gray7 유지 |
| 감사 메뉴 | 결과를 보기 전에 고정한 12개 입력점 유지 |
| family 예산 | source72+target36+audit36=144쌍 유지 |
| 분산 추정 | 12개 점마다 최소 2회 관측하여 같은 감사 36쌍에서 추정 |
| 임계값 | 미지 공통 분산에는 공통 chi-square 분모를 갖는 multivariate t |
| 상관 허용 경로 | 12개 점을 한 묶음으로 하는 독립 반복 3개의 contrast t 검정 |
| 검증 | 성능 16시드와 별도의 고정 기하 20,000회 보정 실험을 분리 |

감사 측정 잡음만 바꾸는 실험이다. 후보 fitting의 측정 잡음은 모든 조건에서 기존 표준편차 0.04로 유지했다. 전체 학습 파이프라인의 모든 잡음을 미지로 처리했다는 뜻은 아니다.

#### 3. 인증이 성립하는 이유와 범위

고정 메뉴에서 기준 예측을 r, 후보 k의 수정 방향을 d_k, 메뉴 가중치를 w라고 하자. 다음 두 값을 정의한다.

\[
B_k=\sum_i w_i d_{ik}^2,\qquad
g_k=\sum_i w_i d_{ik}(\mu_i-r_i).
\]

배포 가능한 예측은 r+λd_k, 0≤λ≤1이다. 기준 대비 메뉴 MSE 차이는 다음과 같다.

\[
\Delta_k(\lambda)=B_k\lambda^2-2g_k\lambda.
\]

모든 k에 대해 L_k≤g_k인 동시 사건이 있으면, B_kλ²−2L_kλ는 모든 후보와 모든 허용 λ에 대한 상계다. 따라서 이 상계로 후보와 λ를 고르는 데 추가적인 λ별 다중검정은 필요하지 않다. 실제 채택은 상계가 −0.00001 kWh²보다 작은 경우에만 허용한다.

공통 Gaussian 분산 σ²가 미지이고 측정이 독립이면, 점 내부의 반복 잔차로 계산한 S²는 점별 평균 전체와 독립이다. 전체 관측 N=36, 서로 다른 점 m=12이므로 자유도는 N−m=24다. 감사 평균 contrast들의 공분산에서 σ²를 제외한 기하 부분 C는 감사 전에 알려져 있다. 따라서 표준화한 contrast 벡터는 공통 chi-square 분모를 갖는 multivariate t 법칙을 따른다. 이 구조에 맞는 공동 임계값을 사용했다. Student t와 다중 비교 자체는 기존 통계 방법이며 새로운 정리를 주장하지 않는다. 관련 원전은 [Dunnett, 1955](https://doi.org/10.1080/01621459.1955.10501294), [Hothorn 등의 simultaneous inference](https://onlinelibrary.wiley.com/doi/full/10.1002/pst.2428), [NIST의 평균 신뢰구간 설명](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm)이다.

임계값의 수치 오차도 포함했다. 감사와 독립인 65,536개 Gaussian/chi-square 표본으로 최대 통계량을 만들고, 이항확률에 따른 보수적 순서통계량을 택했다. 총 오류 예산 0.025 중 0.0001은 수치 임계값 실패에 배정한다. 보장은 fitting, 메뉴와 할당을 조건으로 하되 감사 결과와 임계값 Monte Carlo 난수에 대해 평균한 진술이다. 관측된 S 또는 실현된 임계값을 고정한 조건부 보장으로 확대하지 않는다.

`block_t`는 다른 가정을 사용한다. 12개 입력점 전체의 관측 벡터가 독립적으로 3회 반복되고, 각 벡터는 임의의 공분산을 갖는 Gaussian이라고 둔다. 후보별로 각 반복의 가중 contrast 하나를 만들면 독립 Gaussian 스칼라 3개가 된다. 자유도 2의 단측 t 하한과 후보 4개에 대한 Bonferroni로 동시 사건을 만든다. 한 반복 안의 입력점 간 상관과 이분산은 허용하지만, 반복 벡터끼리의 독립성은 필요하다. 자유도 2로 인한 보수성이 크다.

두 경로 모두 고정 메뉴 MSE에 관한 진술이다. 연속 입력분포의 MAE, 실제 하드웨어 안전성, 비정규 잡음 또는 더 강한 학습 대조군에 대한 우월성을 인증하지 않는다.

#### 4. 고정된 실험 설계

최종 성능 시드는 44103+137i, i=0,…,15이다. no/weak/strong order 3개와 matched/temperature/degradation/both 4개를 교차한 12개 셀을 사용했다. 최종 테스트 입력은 각 셀에서 1,024쌍이며 모든 선택 이후 생성했다.

잡음 조건은 다음 5개다.

| 조건 | 감사 잡음 | joint t의 가정 | block t의 가정 |
|---|---|---|---|
| gaussian_nominal | 독립 Gaussian, σ=0.04 | 충족 | 충족 |
| gaussian_scale150 | 독립 Gaussian, σ=0.06 | 충족 | 충족 |
| gaussian_heteroscedastic | 점별 SD가 0.02부터 0.06 | 미충족 | 충족 |
| gaussian_correlated | 위 SD와 반복 내부 상관 0.6 | 미충족 | 충족 |
| student_t4_stress | 분산을 맞춘 독립 t4 | 미충족 | 미충족 |

미지 공통 분산의 성능 primary는 앞의 두 조건에서 12개 셀을 시드 안에서 먼저 평균한다. 3개 비교에 각각 paired t와 paired sign 검정을 실시하고 각 검정군 안에서 Holm3로 보정했다. 신뢰구간은 pointwise 95%이며 동시 신뢰구간이 아니다. 나머지 성능 분해는 탐색적이다.

별도 보정 실험은 결과를 보기 전에 고정한 12점, 4방향 기하에서 조건마다 독립 잡음을 20,000회 생성한다. 방법들은 같은 난수를 공유하므로 방법 간 결과는 짝지어진다. 이 20,000회를 성능 시드에 더하지 않는다. 각 실패율의 Clopper–Pearson 구간도 pointwise 95%다.

#### 5. 최종 primary 결과

차이는 후보−비교군이며 MAE는 작을수록 좋다. 원본: `results/primary_comparisons.csv`.

| 후보와 비교군 | 후보 MAE | 비교군 MAE | 상대 변화 | 차이의 95% 구간 | Holm t p | 승/패 |
|---|---:|---:|---:|---|---:|---:|
| joint t 대 Bonferroni t | 0.028228 | 0.029038 | −2.7909% | [−0.000954, −0.000667] | 1.28e-8 | 16/0 |
| joint t 대 기존 고정 σ | 0.028228 | 0.026861 | +5.0896% | [+0.000926, +0.001808] | 1.66e-5 | 1/15 |
| target-only t 대 family joint t | 0.029166 | 0.028228 | +3.3217% | [+0.000003, +0.001872] | 0.04934 | 5/11 |

마지막 비교의 paired sign p는 0.2101이다. 72쌍과 144쌍의 예산도 다르므로 후보 수의 순수 효과나 확고한 통계적 열세로만 해석하면 안 된다.

실제 σ=0.04인 nominal만 분리하면 joint t는 기존 방식보다 MAE가 0.2757% 높다. 실제 σ=0.06에서는 분산 불확실성을 반영하면서 더 보수적으로 수정한다. 기존 σ=0.04 고정 방식의 낮은 MAE만 보고 그 인증이 그대로 유효하다고 결론 내릴 수 없다.

기존 방식과의 primary에는 최소 반복 수가 1에서 2로 바뀐 할당 차이도 포함된다. 이를 순수한 임계값 변화의 효과로 해석하지 않는다. 같은 새 할당을 쓰는 `repeat_fixed_gaussian`과 진짜 σ를 받는 평가 전용 `oracle_repeat_gaussian`을 별도로 보존했다. 반면 joint t 대 Bonferroni t primary는 관측, 할당, 후보와 분산 추정이 같아 공동 임계값의 효과를 직접 비교한다.

#### 6. 독립 보정 결과

원본: `results/independent_calibration.csv`. 아래 수치는 후보와 λ 선택을 보호하는 동시 모멘트 사건의 실패율이다. 실제 해로운 채택의 빈도와 같지 않다.

| 감사 잡음 | 기존 고정 Gaussian | 단순 plug-in Gaussian | joint t | block t |
|---|---:|---:|---:|---:|
| σ=0.04 | 2.270% | 2.940% | 2.215% | 1.610% |
| σ=0.06 | 10.705% | 3.355% | 2.500% | 1.565% |
| Gaussian 이분산 | 3.795% | 4.005% | 3.170% | 1.625% |
| Gaussian 상관 | 22.950% | 23.510% | 22.350% | 0.900% |
| t4 stress | 2.615% | 2.875% | 2.080% | 1.505% |

Joint t의 유효한 두 조건에서 95% 구간은 각각 [2.0155%, 2.4285%], [2.2881%, 2.7259%]다. 두 번째 점추정은 목표 2.5%와 같으며 표본 오차를 고려해야 한다. 이 결과는 해당 기하에서 이론과 모순되는 패턴이 관측되지 않았다는 의미다. 모든 가능한 기하와 분포를 실험으로 증명한 것은 아니다.

공통 S만 대입한 Gaussian 임계값은 nominal부터 2.940%로 높았으며 구간 [2.7102%, 3.1836%]도 2.5%보다 높다. 분산을 추정하는 것과 분산 추정의 불확실성까지 반영하는 것은 다르다는 점을 보여준다.

상관 조건에서 joint t는 가정 밖이며 실패율이 22.350%까지 상승한다. 반면 block t는 이 조건에 맞는 계약을 갖지만, 보정 기하에서 채택률이 12.65%로 낮아진다. 연속영역 MAE도 0.040615로, 같은 조건의 joint t 0.026937보다 크다. 더 넓은 잡음 가정을 다루는 데 실제 성능 대가가 있다.

고정 보정 기하에서는 모든 방향이 유용한 수정 방향이어서 모든 방법의 해로운 채택은 0이었다. 따라서 이 0을 강한 harm 검정 결과로 강조하지 않는다. 주요 관측량은 동시 사건의 보정이다. 유효한 계약에서도 확률적 사건 실패는 가능하다.

성능 실험의 인증 행은 7,680개이며, 가정이 충족되는 2,688행에서 모멘트 사건 실패 61행, 해로운 채택 0행이 기록됐다. 이 행들은 후보와 셀 사이에 관측을 공유하므로 독립 Bernoulli 표본으로 간주해 별도 신뢰구간을 만들지 않았다. 가정 밖 상관 조건에서는 동일한 seed45747/no_order/temperature_and_degradation 감사 사례에서 plug-in Gaussian, Bonferroni t, joint t에 해로운 채택이 각각 기록됐다. 세 개의 독립 현실 사고가 아니다.

#### 7. 비용과 강한 대조군

| 방법 | 실제 관측 쌍 | 두 등분산 조건의 평균 MAE | 해석 |
|---|---:|---:|---|
| frozen base | 0 | 0.061360 | 고정 물리 기준 |
| target36 unchecked | 36 | 0.027148 | 추가 감사 없는 학습 |
| target72 unchecked | 72 | 0.024383 | 정확도가 가장 높은 강한 학습 대조군 |
| target-only joint t | 72 | 0.029166 | fit36+audit36 |
| family joint t | 144 | 0.028228 | source72+fit36+audit36 |
| family Bonferroni t | 144 | 0.029038 | 같은 자료와 분산 추정 |

한 쌍은 두 물리 rollout에 해당한다. 따라서 family 예산은 288 rollout이다. 분산 추정을 위한 별도 무료 pilot은 사용하지 않았다. 여러 대조군이 공통 난수를 사용하더라도 정책별 비용은 각 정책이 사용하는 관측 수로 계산했다.

Joint t의 정확도는 target72 unchecked보다 15.7674% 나쁘다. 인증이 필요한 목적과 정확도만 필요한 목적을 구분한 상태로 선택해야 한다. 이번 결과로 정확도와 비용까지 동시에 우월해졌다고 주장하지 않는다.

#### 8. 검증과 보존

`verify.py`의 18개 사전 계약 검사는 반복 수와 자유도, 미구매 관측의 비사용, oracle σ의 배포 경로 격리, 단일 후보 t 임계값, SciPy ttest에 의한 block 하한, 전체 λ에 대한 상계 대수, 가정별 계약 표시를 확인한다. 별도 검토자도 불균등 반복 수에서 pooled SSE와 평균의 독립성, 공통 분모 t 모의, block Bonferroni, 비음수 λ 확장을 검토했다.

최종 결과는 10,560행이며 앵커 변화의 최댓값은 정확히 0이다. 제약식 최소 slack은 −5.55e-17로 부동소수점 수준이다. 후보 fitting, 메뉴, 할당과 임계값을 감사 전에 잠그고, 실제 잡음 종류와 진짜 σ/공분산은 배포 결정 함수의 입력에 넣지 않았다. 진짜 σ를 받는 방법은 명시적인 평가 전용 oracle 대조군뿐이다.

별도 프로세스에서 16시드 전체와 조건별 20,000회 보정 실험을 다시 실행했다. 원시 성능, 감사 계획, 후보 상계, 인증, 독립 보정, 메뉴 관측, query ledger, 모형 계수와 집계까지 11개 결과 파일이 원래 실행과 바이트 단위로 일치했다. `VERIFICATION.json`에 각 SHA-256을 기록했다. `RUN.json`은 실행 시간과 완료 시각이 달라지므로 바이트 동일성 대상에서 제외했다. 잠긴 코드, 프로토콜, 의존 파일과 runtime도 일치했다. 최초 최종 실행은 약 459.7초, 전체 재현은 약 433.6초였다.

처음부터 작은 개발 시드 2개는 구현 검사용으로만 사용했다. 최종 성능으로 후보나 threshold를 다시 고르지 않았다. 기존 v1–v9 코드와 결과는 수정하지 않았다.

#### 9. 적용 결정과 남은 한계

미지 공통 Gaussian 감사 계약에는 joint t 경로를 채택 가능한 구현으로 둔다. 같은 계약의 Bonferroni t보다 정확도가 개선됐다는 근거가 있다. σ가 실제로 알려진 경우의 기존 경로는 유지한다. 임의의 반복 내부 Gaussian 공분산을 허용해야 하는 경우 block t를 별도 옵션으로 제공하되, 세 반복의 낮은 검정력을 명시한다.

전체 성능 기본값을 joint t로 바꾸지는 않는다. 강한 unchecked target72의 정확도와 비용 우위를 해결하지 못했고, 연속영역에서의 안전 보장을 새로 만든 것도 아니다. 실제 배터리 반복 측정, 반복 간 의존성, 비정규 잡음은 다음 검증 범위로 남는다. 이 항목들은 이번에 완료한 것으로 표시하지 않는다.


## 부록 E. twinresolve 전체 방법과 결과


### TwinResolve v10 최종 판단

#### 유지할 변화와 채택하지 않을 후보

동일 정보에서 expert hull 제한을 풀어 direct quantile을 허용하는 방향은 두 track에서 성능이 좋아졌다. 반면 전체 분포 모형을 AR1으로 바꾸거나, 개발에서 고른 empirical calibration을 전역 기본값으로 적용하는 방향은 강한 기존 latent direct 기준선을 이기지 못했다. 해당 후보는 기본값으로 승격하지 않는다. 선택값과 실패 결과는 그대로 보존했다.

미래 조건화, signed expected interval score, 기존 latent 분포와 unrestricted quantile 비교군은 유지한다. 이번에 실제로 적용하고 확인한 개선에는 정확한 지연 정보 계약, 결측 시간축 보존, gap release 초기화, 과거 모형의 최적화 안정화, 강한 비교군과 원인 분리, 새 자료에서의 사전 고정 검증이 포함된다. 실패한 후보의 수치를 낮추기 위해 최종 자료로 재튜닝하지 않았다.

#### Primary 수치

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

#### 강한 비교군을 넣었을 때 달라지는 판단

선택 후보는 외부 Gaussian mixture보다 score가 4.907799%, fixed보다 6.889558%, DORM+보다 4.672397% 낮다. 그러나 이미 구현되어 있던 latent direct보다 3.046125% 높다. 기존 기준선 세 개와의 우위만 제시하면 이번 변경을 잘못 승격하게 된다.

외부 전체13방법에서 가장 낮은 평균 score는 latent direct의 2.218638 kW다. Gaussian mixture는 2.404215, 선택 후보는 2.286221이다. Controlled에서는 latent calibrated 3.083604와 latent direct 3.086430이 가깝다. 그 작은 차이는 이번 primary에서 사전 지정한 실용적 우위의 근거가 아니다.

Latent 자체의 hull→direct 변화도 사후 기술 비교에서 Controlled −6.065141%, Household −5.596294%다. 이는 새 unrestricted 알고리즘의 발명 주장이 아니라 기존 강한 행동공간을 유지해야 한다는 근거다. 해당 값은 POSTHOC_CELL_COMPARISONS.csv와 원시 per_seed.csv에서 확인할 수 있다.

#### Coverage와 score의 개선은 같지 않았다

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

#### 초기 손해는 해결하지 못했다

외부 선택 후보 대 latent direct의 네 조건은 각각16개 시드 모두 악화했다. 초기와 후기의 일부 평균 변화는 다음과 같다.

| 고정 시간블록 | 첫24시간 | 첫절반 | 후기, independent | 후기, release shift |
| --- | --- | --- | --- | --- |
| 2009 겨울 | +11.785898% | +3.698377% | +1.811841% | +1.078572% |
| 2010 여름 | +4.198841% | +3.616095% | +3.745314% | +3.804739% |

각 표 셀에서도16/16이 악화했다. Shift 이전 두 시나리오의 초기 구간은 같은 경로이므로 독립 반복32개로 세지 않는다. 후기에도 손해가 남으므로 실패를 첫24시간의 초기화 문제만으로 설명할 수 없다. PHASE_COMPARISONS.csv와 results/phase_per_seed.csv에 모든 first24/first120/firsthalf/secondhalf 결과를 보존했다. Phase 진단은 사후 분석이며 최종 값을 다시 맞추는 데 쓰지 않았다.

#### R floor의 일반화가 실패한 이유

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

#### Calibration 가정과 외부 분모

Historical error를 만들 때는 과거600시간의 앞300시간으로 모형을 fit하고, 뒤300시간에서24시간 초기화를 제외한 오차를 이용했다. 실제 평가 모형은 과거600시간 전체로 fit한다. 겨울 prefix에는300개 관측, 여름 prefix에는299개 관측이 있다. 두 full fit은598개 관측이다. 학습량 차이와 시간 의존성 때문에 이 empirical 보정에 formal coverage 보장을 붙일 수 없다.

실제 평가시간은 겨울 2009-02-15부터2009-03-12 전까지600개 origin 중598개 정답, 여름 2010-07-01부터2010-07-26 전까지600개 origin 중599개 정답이다. 고유한 실제 정답은1197개다. 외부16시드는 이 한 가구의 고정된 두 경로에 가상 release 난수를 바꾸는 반복이다. 새로운 가구16개나 독립 지역16개가 아니다.

#### 검증 완료와 다음 판단

핵심 불변식12개를 통과했고, source/parameter/input 잠금 일치와 첫 최종 시드45103의 별도 프로세스 재현을 확인했다. 다섯 numerical checkpoint CSV가 바이트 단위로 동일하다. 선택된 latent fit과 모든 optimizer start에서 비수렴은0이었다. 실패한 개발/실행/표 형식 오류의 소스와 로그는 audit_archive에 남겨 두었다.

독립 한 시드 재현의 최대 RSS는181,976 KiB, 약177.7 MiB였다. 이는 두-worker 전체 peak 측정이 아니다. RESOURCE_USAGE.json에 측정 범위를 명시했다.

이번 버전에서 다음과 같이 판단한다. 정보 계약·결측 처리·초기화·검증 체계는 유지하고, 강한 latent direct 비교군을 보존한다. 전역 AR1 대체와 전역 empirical calibration은 채택하지 않는다. 초기 손해 및 coverage와 tail severity의 동시 개선은 새 개발 자료와 새 잠금으로 다룰 후속 과제로 남긴다. 최종 자료에서 gate를 다시 고르거나 성공한 조건만 골라 기본값을 바꾸지 않았다.


### 상세 방법과 전체 결과

### TwinResolve v10 방법과 결과

#### 판정 범위

이 실험은 분포 모형의 간소화, 행동공간 확장, 지연된 꼬리 calibration을 분리해 비교한다. 기존 미래 조건화, signed interval score, 동일 expert bank는 유지했다. Gaussian direct quantile은 기존 v9의 강한 비교 방법이다. AR1 자체나 Kalman filtering, empirical quantile을 새 알고리즘이라고 주장하지 않는다.

실제 UCI235 한 가구 전력 정답에 가상 provisional release를 붙였다. 실제 provisional archive나 운영 검증은 없다. 두 시간블록은 동일 가구의 겨울과 여름이며, 16개 시드의 외부 불확실성은 이 고정 정답 경로에서 release 난수만 바뀌는 조건부 불확실성이다. 지역이나 가구 모집단으로 확장할 수 없다.

#### 사전 고정한 설계

- 최종 시드는 45103+137i, i=0..15이다. 개발은 65103, 65240, 65377, 65514를 사용했다.
- Tetouan은 프로젝트의 앞선 Market 실험 노출을 고려해 전부 개발용이다.
- 외부 최종은 2009-02-15 및 2010-07-01 00:00부터 각각 연속 600시간 origin이다. 2009 블록의 base model은 2007년, 2010 블록은 2007–2008년 자료로만 fit했다.
- 정답은 해당 한 시간의 60개 완전한 분별 Global_active_power 평균(kW)이다. 불완전 시간은 결측으로 남기고 시간축을 압축하지 않는다. 예측 입력 전력은 origin t−24까지이며 다른 전기 센서나 기상은 사용하지 않는다.
- 명목 coverage .8, 실용 향상 .5%, track별 사전 primary 4개이다. 반복 조건을 시드 안에서 평균낸 후 n16으로 paired t/sign 검정을 하고 각각 Holm 보정했다. .5% 주장은 candidate−.995 reference의 Bonferroni 동시 95% 구간 상한으로 판단한다.

#### 초기 정보와 지연 계약

평가 clock0에서 calibration은 origin−25까지 완전히 관측되어 있다. 이전 24개 gap origin을 내부 초기화 구간으로 처리해, clock0까지 이미 도착한 2/8시간 release를 필터와 공통 기준선에 반영한다. gap의 정답도 issue+24가 될 때만 들어간다. 초기화 중 계산한 interval은 당시 실제로 발행한 예측이라고 주장하지 않으며 평가하지 않는다. 각 평가시점에서 t−24보다 늦은 정답을 변경해도 이전 예측이 바뀌지 않는 불변식 테스트를 통과했다.

#### 방법의 차이

1. latent: v9 Gaussian latent AR1+독립 outcome noise의 likelihood를 유지하고 두 deterministic initial starts, maxiter500으로 최적화를 안정화했다. 선택된 fit과 실패한 start를 모두 기록한다.
2. ar1: 중심화 OLS로 rho와 innovation variance를 fit하고 R=0으로 둔다. rho 범위는 공통으로 [0,.995]다. 동일한 2/8시간 noisy release 동화와 24시간 final update 및 matured release-bias adaptation을 그대로 사용한다. 이 비교는 분포 모형뿐 아니라 OLS 대 제한된 두-start likelihood 추정 규칙 차이도 포함하므로, R만 제거한 순수 인과효과라고 해석하지 않는다.
3. hull/direct: 두 모형 모두 공통 expert hull의 Gaussian expected interval score 최소화와 비제약 lower-truncated Gaussian quantile을 각각 낸다. hull 결과는 원래 Gaussian 기준점보다 plug-in expected score가 증가하지 않아야 한다. 실제 손실 감소 보장은 아니다.
4. empirical tail calibration: 과거600 중 앞300으로 fit하고 뒤300의 지연 예측에서 처음24개를 뺀 표준화오차를 초기 자료로 사용한다. rolling256 오차의 .1/.9 경험 분위수로 비대칭 endpoint를 만들고, 발행된 분포의 실제 오차는 정답이 24시간 뒤 성숙한 후에만 추가한다.
5. calibrated: Gaussian direct endpoint와 empirical endpoint를 개발에서 고른 strength로 섞는다. guarded는 이 calibrated endpoint와 기존 Gaussian 기준선의 고정 convex blend다. 이 empirical 절차에 exchangeability나 formal coverage 보장을 부여하지 않는다. 과거 calibration 오차를 만들 때의 모형은 300개로 fit하지만 실제 평가 모형은 600개로 fit하므로 추정 오차 분포가 정확히 같지도 않다. 이 차이와 시간 의존성 때문에 empirical calibration은 검증 대상이지 자동 보장이 아니다.

개발 선택값은 strength=0.5, step=1.0, 사전 feasibility 충족=True이다. 전체 개발 grid는 selected_parameters.json과 development/development_grid.csv에 보존했다. 선택 기준은 각 track coverage 오차가 AR1 direct보다 .005를 넘게 나빠지지 않고, 첫 절반 정규화 score가 AR1 direct보다 1%를 넘게 나빠지지 않는 후보 중 평균 정규화 score가 가장 작은 값이다. Final 결과를 본 뒤 값을 바꾸지 않았다.

#### Primary 결과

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

#### 모든 방법의 score, coverage, 폭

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

#### 외부 블록과 release 조건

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

#### 초기/후기 실패와 과도한 요약 방지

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

#### 검증과 실패 보존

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

#### 기록과 재현

protocol_lock.json은 자체 소스, v2–v9 동결 의존 코드, 원자료 SHA256, 선택 calibration 값, 전처리된 입력과 base model을 모두 고정한다. results/per_seed.csv가 모든 시드/조건/방법 원시 지표, phase_per_seed.csv가 기간별 지표다. 첫 최종 시드의 endpoint/분포 trace는 압축 CSV로 보존하고, 별도 프로세스에서 재실행한 numerical checkpoint 파일은 바이트 단위로 일치했다. 최종 소스는 수정하지 않았다.

#### 선행 자료

- UCI235 공식 자료/단위/결측 설명: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption , DOI https://doi.org/10.24432/C58K54
- Flaspohler et al., Online Learning with Optimism and Delay, ICML2021: https://proceedings.mlr.press/v139/flaspohler21a.html
- Gneiting and Raftery, Strictly Proper Scoring Rules, Prediction, and Estimation, JASA2007: https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf

새 방법론의 검증 단위는 이 조합의 정보 계약과 원인 분리 및 실제 성능이다. 기존 개념의 새 이름이나 평균 우위만으로 일반 이론을 주장하지 않는다.
