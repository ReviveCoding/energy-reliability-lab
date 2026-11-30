# DeviceGuard ENERGY v11: 비용 정렬, 적응 감사와 지연 감시의 실제 결과

정보 계약: 이 결과는 각 사례의 state, age, old reading과 fitted score를 포함한 전체 배치 metadata가 사전에 알려진 모의 배치를 대상으로 한다. 그 위에서 실제 구매한 query와 지연 성숙한 label로 허용 여부를 재평가한다. 미래 cutoff의 metadata도 아직 모르는 실제 streaming 환경을 검증한 결과가 아니다. 미래 실제 query reading과 target y는 이 선공개 범위에 포함하지 않는다. 이 가정은 v8부터 v10과 잠긴 v11 protocol의 study.counterfactual_scope에 명시돼 있다.

## 최종 판단

개발 4시드와 별도 선택 4시드 이후 conditional_adaptive_monitor를 최종 후보로 잠갔다. 새 최종 16시드에서 다섯 조건, 세 response, 두 예산과 두 가격, 여덟 정책을 실행해 7,680개 정책 행을 얻었다. 기존 v1–v10 원본은 수정하지 않았다.

기본값 승격 기준 통과 여부: False. 구현·실행 완료와 기본값 개선 성공은 구분한다. 기준 미달이면 sensitivity/no-query 및 기존 v10 gate를 유지한다.

Primary는 heterogeneous, budget=0.5, price=0.02이며, 다섯 조건을 시드 안에서 동일 가중 평균한 J다. 이전 v10의 네 조건 macro와 직접 같은 평균으로 비교하지 않는다. J는 표준화 MSE에 새 감사·deployment·감시 비용을 사례 수로 나누어 더한 값이며 실제 화폐가 아니다.

## 주결과

| 비교 | 후보 J | 기준 J | 상대 변화 | 점별 95% CI, J차이 | Holm p | 승/무/패 |
|---|---:|---:|---:|---|---:|---|
| conditional_adaptive_monitor_vs_sensitivity_optional | 0.552753496 | 0.567309425 | -2.565783% | [-0.017599925, -0.011511934] | 7.77428e-08 | 15/0/1 |
| conditional_adaptive_monitor_vs_audit_gate_mean | 0.552753496 | 0.550425012 | +0.423034% | [-0.001095826, +0.005752793] | 0.167822 | 10/0/6 |
| conditional_adaptive_monitor_vs_none_after_current_audit_shift | 0.703826842 | 0.625703243 | +12.485727% | [+0.073367369, +0.082879829] | 4.22775e-15 | 0/0/16 |
| conditional_adaptive_monitor_vs_none_ar1 | 0.495909510 | 0.534873051 | -7.284633% | [-0.042619936, -0.035307145] | 1.48728e-12 | 16/0/0 |
| conditional_adaptive_monitor_vs_none_post_sentinel_shift | 0.644046810 | 0.631847109 | +1.930800% | [+0.001042011, +0.023357391] | 0.0682934 | 0/0/16 |
| conditional_adaptive_monitor_vs_none_regime_shift | 0.563031383 | 0.563031383 | +0.000000% | [+0.000000000, +0.000000000] | 1 | 0/16/0 |
| conditional_adaptive_monitor_vs_none_seasonal | 0.356952934 | 0.436540522 | -18.231432% | [-0.086058180, -0.073116996] | 2.42421e-13 | 16/0/0 |
| conditional_fixed_vs_paired_state_fixed | 0.553169769 | 0.553656074 | -0.087835% | [-0.003173403, +0.002200792] | 1 | 10/0/6 |
| conditional_adaptive_vs_conditional_fixed | 0.553856725 | 0.553169769 | +0.124185% | [-0.002217517, +0.003591429] | 1 | 11/0/5 |
| conditional_adaptive_monitor_vs_conditional_adaptive | 0.552753496 | 0.553856725 | -0.199190% | [-0.001741910, -0.000464548] | 0.00888194 | 14/0/2 |
| conditional_adaptive_monitor_trigger_vs_conditional_adaptive_monitor | 0.552772039 | 0.552753496 | +0.003355% | [-0.000088506, +0.000125592] | 1 | 8/0/8 |

음수 변화가 개선이다. deployment macro 2개, no-query 조건 대조 5개, mechanism macro 4개를 서로 다른 Holm family로 처리한다. 점별 CI는 동시 CI가 아니다. exact sign 검정과 보정값도 primary CSV에 보존했다. 전역 11개 보장이나 모든 seed/가구의 무해성을 주장하지 않는다.
post_sentinel_shift의 후보 대 none은 16/16시드에서 J가 높지만 paired t의 Holm p=0.0682934로 0.05를 넘고, exact sign의 Holm p=0.000152588은 작다. 방향의 일관성과 평균차의 불확실성이 다른 결론을 주는 사례다. 해당 평균손해 1.93080%가 사전 0.5% 한도를 넘었다는 승격 실패 판정은 그대로 둔다.

## 조건별 결과

| 조건 | none | sensitivity | v10 mean gate | 고정 conditional | 적응 conditional | 적응+주기감시 | 적응+trigger감시 |
|---|---:|---:|---:|---:|---:|---:|---:|
| after_current_audit_shift | 0.625703243 | 0.713089812 | 0.710284389 | 0.709899883 | 0.708554854 | 0.703826842 | 0.704142182 |
| ar1 | 0.534873051 | 0.491773507 | 0.493234982 | 0.493943109 | 0.496394658 | 0.495909510 | 0.495808880 |
| post_sentinel_shift | 0.631847109 | 0.715734565 | 0.632257672 | 0.643791381 | 0.644444008 | 0.644046810 | 0.644058784 |
| regime_shift | 0.563031383 | 0.563031383 | 0.563031383 | 0.563031383 | 0.563031383 | 0.563031383 | 0.563031383 |
| seasonal | 0.436540522 | 0.352917860 | 0.353316635 | 0.355183088 | 0.356858721 | 0.356952934 | 0.356818967 |

선택 후보의 안정 조건 손해율: {'ar1': 0.8410383614571693, 'seasonal': 1.1433464342976318}
현재 감사 전·후 변화의 no-query 대비 손해율: {'post_sentinel_shift': 1.9307995507675813, 'after_current_audit_shift': 12.485727011777259}

## 결과의 원인 진단

최종 이후의 탐색적 분해이며 정책 선택이나 재조정에 쓰지 않았다. post_sentinel_shift에서 기존 v10 mean gate는 16시드 모두 deployment 구매를 멈추고 MSE가 none과 같았다. 남은 평균 J 차이는 감사비 0.000410563이었다. 새 conditional_fixed와 선택한 conditional_adaptive_monitor는 각각 8/16시드에서 양의 query를 허용했다. 선택 후보의 평균 MSE 초과는 0.010676535, 전체 비용 성분은 0.001523166, 합계 J 초과는 0.012199701이었다. 더 세밀한 조건부 점수가 기존 상태 gate의 유효했던 중단을 일부 해제한 문제가 남았다.
주기감시 대 adaptive 무감시의 다섯 조건 평균 J 차이는 −0.001103229이며, MSE 차이 −0.000675033와 비용 성분 차이 −0.000428196으로 분해된다. 실제 구매 정보와 비용을 반영한 부분 개선은 있었지만 강한 v10 gate를 넘어서는 전체 개선은 확인하지 못했다. 자세한 산술과 필터는 POSTHOC_DIAGNOSTICS.json에 보존한다.

## 구현한 변경

1. 실제 손실 이득 G=2(y−f0)Δ−Δ²를 타깃으로 삼았다. Δ는 기존 fitted sensitivity updater의 변화량이며 updater 자체는 바꾸지 않았다. 구매 전에 아는 state, age, 기존 score, old reading 요약, sensitivity의 6개 특징으로 상태별 작은 ridge를 적합한다. 구매시 query 가격을 빼고, source screen도 실제 fast/stale·missing 행동집합과 맞췄다.
2. 개발 household 교차검증에서 prior=source_score, ridge=10.0를 골랐다. source-score prior는 유용했던 기존 ranking을 기본값으로 두고 실제 G의 차이를 학습한다. 초기 zero-prior의 결과와 소스는 initial_zero_prior_source와 debug_initial/development에 보존했다.
3. 고정 감사는 32가구×2상태×4calendar strata다. 적응 감사는 8가구의 64query로 시작하며 새 독립 가구 8개씩, 최대 네 strata를 선택한다. 추가 표본의 모형 기반 결정가치에서 실제 query+label 비용을 빼서 배분하고 최대 256query를 유지한다. 다음 감사 batch는 이전 label이 모두 성숙한 뒤 시작한다.
4. deployment 감시는 매 cutoff에서 무작위 metadata priority로 stale/missing query를 선택한다. query가 deployment와 겹치면 센서 비용은 한 번만, 동일 target label도 한 번만 청구한다. target+2보다 늦은 다음 cutoff에서만 label을 learner에게 준다. 미성숙·미구매 label은 쓰지 않는다.
5. 주기감시는 tick당 8query, trigger감시는 최소 2query에 metadata 변화 또는 매 6tick의 추가 sampling을 결합한다. 최대 감시 예산은 같지만 실제 비용은 다르므로 총 J에 실제 지출을 포함한다. metadata trigger만으로 risk 악화를 인증하지 않는다.
6. 성숙한 감시 자료가 16행 이상일 때 gain model을 갱신한다. 초기 감사 weight는 exp(−mature_rows/64)로 낮추며 예측 updater는 그대로 둔다. 조건명·진짜 DGP는 생성기에만 쓰고 정책에는 전달하지 않는다.

## 비용과 대기

| 정책 | 초기 감사비 | deployment query비 | 감시 전용 query비 | 감시 label비 | launch clock | 사용한 감시 행 | 요청한 감시 query |
|---|---:|---:|---:|---:|---:|---:|---:|
| audit_gate_mean | 605.775 | 10088.350 | 0.000 | 0.000 | 35.200 | 0.000 | 0.000 |
| conditional_adaptive | 508.025 | 10442.225 | 0.000 | 0.000 | 215.213 | 0.000 | 0.000 |
| conditional_adaptive_monitor | 508.025 | 9265.625 | 80.850 | 306.500 | 215.213 | 96.000 | 153.600 |
| conditional_adaptive_monitor_trigger | 508.025 | 9250.750 | 56.962 | 233.900 | 215.213 | 78.300 | 117.225 |
| conditional_fixed | 605.775 | 9914.025 | 0.000 | 0.000 | 35.200 | 0.000 | 0.000 |
| none | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| paired_state_fixed | 605.775 | 10133.550 | 0.000 | 0.000 | 35.200 | 0.000 | 0.000 |
| sensitivity_optional | 0.000 | 13828.150 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

초기 감사비는 전체 J에 한 번 청구한다. 감사 후 deployment 선택에서 이미 지출한 감사비를 query별 손실에 다시 더하지 않는다. hard cap 계산에는 이미 지출한 금액을 차감한다. 선택할 때 남은 감시비의 최대값을 보수적으로 예약하므로 미사용 예산이 남을 수 있다.
적응 감사는 더 긴 launch 대기를 만들 수 있다. 현재 J는 그 대기의 기회비용을 포함하지 않는다. 따라서 audit label을 기다린 뒤 배치를 시작할 수 있는 계약에서만 이 목적함수를 그대로 해석할 수 있다. 감시의 label 지연 동안 기존 예측으로 발생한 손실은 실제 deployment MSE에 들어간다.
과거 public/DP fitting 자료의 전체 획득비는 기존 계약대로 제외되어 있다. 새 감사와 감시 target label은 DP 보호하지 않으며 전체 과정의 household-DP나 실제 배포를 주장하지 않는다.

## 개발·선택·최종 분리

개발 시드: [70103, 70240, 70377, 70514]. 초기 설정의 전체 실행 후, 이 개발 audit만으로 가구를 짝수/홀수로 나눈 2fold 교차검증에서 gain prediction MSE를 비교했다. 0.1/1/10 ridge와 zero/source_score prior의 여섯 조합만 비교했다. 최종 자료는 쓰지 않았다.
선택 시드: [75103, 75240, 75377, 75514]. 조건부 고정감사, 적응감사, 적응+주기감시, 적응+trigger감시 중 안정 조건 평균손해 1% 이내인 후보의 다섯 조건 J를 비교했다. 해당 후보가 없으면 최소 J를 택하되 기준 미달로 기록한다. 안정 기준 후보 존재: False.
최종 시드: [81103, 81240, 81377, 81514, 81651, 81788, 81925, 82062, 82199, 82336, 82473, 82610, 82747, 82884, 83021, 83158]. PROTOCOL_LOCK.json에 source/protocol hash를 고정한 뒤 실행했다. 시드별 초기 gain model과 audit allocation은 test cohort 생성 전에 고정했다. online model 변경은 잠긴 규칙에 따라 실제 구매·성숙한 monitor label만 사용한다. 최종 결과로 threshold, ridge, decay, 정책을 다시 바꾸지 않았다.
SE multiplier는 0으로 고정했다. ridge sandwich SE와 Gaussian EVSI는 모형 근사이며 위험 보장이 아니다. 선택적인 표본 배분·중단과 unbounded MSE에 고정 1.28SE 또는 bounded-risk monitoring 정리를 자동 적용하지 않았다.

## 검증과 한계

9개 계약 단위시험과 17개 최종 수치·장부·성숙·시간·통계 검사를 통과했다. 비용식과 J, hard cap, query deadline, 실제 G 항등식, 감사 batch의 순서, label maturity, 독립 반복 단위 및 primary 평균차·paired t를 확인했다.
첫 최종 seed를 관측 생성기부터 별도 재실행한 범위와 숫자 파일 일치 결과는 REPLAY_VERIFICATION.json에 기록했다. 이 재현은 통계 표본 수를 늘리지 않는다. 나머지 15개 seed를 별도 환경에서 독립 외부 검증한 결과는 아니다.
별도 검토자는 10개 추가 검사를 통과시켰다. 7,680행의 J·총비용·cap, 159,616개 감사 기록의 receipt·unique label·새 batch 성숙 순서와 primary 설정의 38,880개 감시 기록을 재계산했다. 9,216case 통제 실험에서 미구매 reading/y를 NaN으로 바꿔도 선택·model hash·비용이 같았고, 미래 private payload를 바꿔도 성숙 이전 선택이 같았다. 이 검토의 원본과 범위는 INDEPENDENT_REVIEW.md/.json에 있다. 비주요 예산·가격 설정은 개별 monitor 구매ID가 저장되지 않아 집계 장부 검증 범위로 제한한다.
이 실험은 synthetic household/channel의 counterfactual normal/stale/missing 상태다. 모든 batch metadata를 안다고 가정한다. policy는 실제 구매한 관측만 사용하지만 시뮬레이터는 정책간 공통 counterfactual 자료를 생성한다. 실제 외부 sensor callback 서비스에 연결한 것이 아니다.
고정감사 대 적응감사는 최대 query budget이 같지만 실제 가구 수, 실제 비용과 launch 지연이 달라진다. 이 대조는 전체 배분 시스템 비교이며 순수한 동일표본 재배열 효과가 아니다.
상태평균 대 조건부 모형 대조는 조건부 특징과 source-score prior가 함께 달라진다. 최종 대조만으로 두 요소 각각의 순수 기여를 분리하지 않는다. 감시 대조 역시 추가 정보, 비용과 남은 예산 예약이 함께 바뀌는 전체 정책 비교다.
trigger 감시가 어떤 tick에서 8개 대신 2개 query를 쓰면, 현재 구현은 절약한 query 수를 이후의 최대 감시 예약액에서 완전히 해제하지 않는다. 실제 청구와 cap은 맞지만 절감한 예산의 deployment 환원이 제한된다. 이는 trigger arm의 성능 한계이며 최종 선택된 periodic arm에는 해당하지 않는다. 잠긴 최종 규칙은 수정하지 않았다.
EVSI의 미래 적용 건수는 각 metadata stratum의 전체 eligible 건수 근사다. 실제 budget 경쟁으로 채택되는 건수까지 정확히 풀어 계산한 정책가치가 아니므로 정보가치를 과대평가할 수 있다. 실제 평가에서는 모든 지출과 미채택을 J에 반영한다.
source-score prior를 선택한 뒤 단위시험 fixture 한 곳에 base_score 필드가 빠진 오류를 확인했다. 실제 audit 자료에는 해당 필드가 있었으며 fixture만 수정했다. 원본 시험과 사유는 initial_zero_prior_source 및 EXECUTION_FAILURES.json에 보존했고 scientific 설정이나 선택 결과는 바꾸지 않았다.
## 문헌과 참신성 범위

- Kobayashi et al., Learning-To-Measure, ICML 2026: https://proceedings.mlr.press/v306/kobayashi26a.html
- Li and Oliva, Towards Cost Sensitive Decision Making, AISTATS 2025: https://proceedings.mlr.press/v258/li25h.html
- Timans et al., On Continuous Monitoring of Risk Violations under Unknown Shift, UAI 2025: https://proceedings.mlr.press/v286/timans25a.html
active acquisition, residual calibration, value of information, sequential monitoring 자체는 기존 아이디어다. 이번 연구는 실제 updater의 loss, 비용과 label maturity를 일치시키고 구성요소별 성능을 확인한 것이다. 위 논문의 전체 알고리즘이나 이론 보장을 구현했다고 주장하지 않는다.

## 자료

results/per_seed.csv, primary_comparisons.csv, aggregate.csv, audit_queries.csv, audit_allocations.csv, receipts.csv, monitor_queries.csv, monitor_updates.csv, stream_trace.csv, model_audits.csv와 검증 JSON을 포함한다. 각 seed의 checkpoint를 별도 보존한다. 초기 원본과 수정 근거를 삭제하지 않았다.
protocol.json의 study/v10 절은 기존 생성기·비교군을 위한 설정과 과거 설명을 포함한다. 새 정책·검정군·승격 기준은 v11 절이 우선하며, RESULTS_SCHEMA.json에 해석 범위를 명시했다. 잠긴 수치와 원본은 바꾸지 않았다.
