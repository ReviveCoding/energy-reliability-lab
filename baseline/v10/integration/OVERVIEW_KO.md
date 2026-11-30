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
