# DeviceGuard-Sense v12 결과

## 1. 판단과 범위

선택 후보는 anchor_monitor_horizon이다. 승격 기준을 통과하지 못했다. 기본 대조는 audit_gate_mean으로 유지한다. 최종 macro J는 0.5430176385, 강한 v10 gate는 0.5439416569, v11 선택 정책은 0.5441049494, sensitivity는 0.5593050660다. 아래 비교는 같은 새 합성 RNG seed를 짝지은 결과이며 새로운 실제 전력 자료가 아니다.

전체 batch의 metadata가 사전에 알려지고 배포 시작을 미룰 수 있는 기존 계약을 유지했다. 감시는 이 batch에서 구매한 label이 target+2 이후 성숙하면 이후 결정을 재평가하는 방식이다. 실제 strict-online meter 서비스, 임의 분포 이동 안전성, 전체 DP의 검증으로 해석하지 않는다.

## 2. v11 최초 기록과 null 정정

v11 최초 aggregate는320셀, 최초 gain CV는480행이었다. 문서의 CV 설명은3response를 모두 사용했다고 했지만 실제로는 homogeneous/heterogeneous만 있었다. pandas 기본 파싱이 문자열 null을 결측값으로 변환했고 groupby가 이를 제외했다.

정정 aggregate는480셀, 과거 개발 CV는720행이다. 누락된 null 집계160셀과 CV240행을 복원했다. 원시 최종7680행 중 null2560행은 원래 존재했다. 기존 CV480행은 같은 계산값으로 유지됐고 heterogeneous/.5/.02 primary640행도 바뀌지 않았다. 정정 과거 CV 최선은 source_score, ridge=10.0였다. 이를 이용해 v11을 소급 재선택하지 않았다.

| 항목 | 최초 문구 또는 산출물 | 교정 문구 또는 산출물 | 근거 |
| --- | --- | --- | --- |
| CV 범위 | 2fold household-heldout exact paired gain MSE across5conditions3responses; never final labels | 최초에는 실제2response, 교정 후3response | original_DEVELOPMENT_SELECTION.json, original_gain_cv.csv, corrected_gain_cv.csv |
| CV 셀 수 | 480행 | 720행, null240행 복원 | errata_v11/PROVENANCE.json |
| 최종 aggregate | 320셀 | 480셀, null160셀 복원 | original_aggregate.csv, corrected_aggregate.csv |
| primary | heterogeneous/.5/.02 640행 | 동일640행, 계산값 불변 | primary_unchanged 검증 |

ERRATA_KO.md, errata_v11/original_ 파일, corrected_ 파일 및 PROVENANCE.json이 최초 기록과 정정값을 함께 보존한다. pandas의 공식 IO 문서는 기본 NA 문자열에 null이 포함되며 keep_default_na=False와 na_values=['']로 빈 필드만 결측 처리하는 방법을 설명한다: https://pandas.pydata.org/docs/user_guide/io.html . 이번 수정은 이 명시적 파싱과 기대 Cartesian 조합 검증을 함께 사용했다.

## 3. 수정 범위와 기여 분리

기존 updater와 원래 sensitivity 기반 배포 구매 순위는 유지했다. v10 source screen, 고정32가구 audit, state별 pooled gain의 양수 gate를 먼저 적용한다. 배포 구매에서는 최초 gate가 거부한 state와 원래 base_score가 가격 이하인 case를 조건부 모형이 다시 허용할 수 없다. 조건부 gain 모형은 남은 배포 구매 후보를 추가로 거부할 수 있을 뿐이며, 통과한 case는 원래 순위로 구매한다. 이 불변식은 배포 구매의 범위다.

anchor_static은 이 조건부 거부만 적용한다. anchor_monitor는 승인 state당 cutoff마다 최대4개 query를 구매하고 성숙한 label로 같은 조건부 모형을 갱신한다. anchor_monitor_horizon은 그 label이 해당 state의 마지막 구매 가능 의사결정 전에 성숙하지 못하면 구매하지 않는다. 현재 이후 실제 계획된 감시 수를 예약하고, 배포와 공유하는 query 및 중복 target label은 한 번만 비용에 넣는다. 이 비용은 실제 통화가 아닌 시뮬레이터 단위다.

감시는 별도의 정보 구매다. 최초 gate가 거부한 state에서는 감시도 하지 않지만, 승인된 state 안에서는 현재 case의 base_score가 가격 이하라도 후속 배포 결정을 학습하기 위해 센서와 label을 구매할 수 있다. 독립 검토는 최종 전체 가격·예산 로그에서 이런 monitor 행5,258개를 확인했다. 따라서 모든 정보 구매가 v10의 배포 구매 집합에 포함된다고 설명하면 안 된다.

v11의 전체 대체 후보 conditional_adaptive_monitor는 ridge10/source_score 및 적응형 audit 원형을 그대로 대조로 실행했다. v12 개발 설정을 그 대조에 덮어쓰지 않았다. adaptive audit의 EVSI 근사, 지연 없는 초기 배포를 가정한 가치 과대평가 문제는 v11 대조의 한계이며 v12가 EVSI 최적성을 입증한 것이 아니다.

## 4. 개발·선택·최종의 분리

개발4seed에서5조건,3response,2prior,3ridge,2fold의720개 CV 셀을 전부 계산했다. 가구를 fold 사이에 분리했으며 선택한 설정은 prior=source_score, ridge=10.0다. 별도 선택4seed에서3후보를 비교했고, 조건별 손해 기준을 충족한 후보가 존재했는지는 False다. 최종16seed 이전에 소스·설정·선택을 PROTOCOL_LOCK.json으로 잠갔다.

| stage | n_seeds | candidate | J | percent_vs_v10 | percent_vs_v11 |
| --- | --- | --- | --- | --- | --- |
| development | 4 | anchor_monitor_horizon | 0.54786904 | -0.20819339 | -0.22823759 |
| selection | 4 | anchor_monitor_horizon | 0.55027792 | -0.2825177 | -0.072466154 |
| results | 16 | anchor_monitor_horizon | 0.54301764 | -0.16987455 | -0.19983478 |

development의 정책 실행은 사전 기본 prior/ridge로 수행한 초기 탐색 결과이며, 그 뒤 같은 단계의 audit 자료만으로 CV를 계산했다. selection은 선택된 learner와 다른 seed, results는 잠긴 후보와16개 최종 seed다. 세 단계의 수치 차이는 동일 표본에서 순차적으로 개선된 양으로 해석할 수 없다. 최종 결과를 보고 재튜닝하지 않았다.

## 5. 주요 짝지은 비교

J=MSE+price×(initial audit+deployment query+monitor extra query+monitor labels)/decision cases다. 단위는 공개 outcome 표준화 제곱 단위이며, 대기 기회비용은 포함하지 않는다. 음의 diff/relative_percent는 후보의 개선이다. 독립 단위는 seed이며5조건을 seed 안에서 먼저 평균했다. CI는 점별95% paired t 구간이고 Holm은 사전 지정3개 family 안에서 각각 적용했다.

| candidate | reference | scope | n_pairs | relative_percent | diff | ci_low | ci_high | p_holm | wins | ties | losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anchor_monitor_horizon | sensitivity_optional | 5conditions | 16 | -2.912083 | -0.016287428 | -0.017951876 | -0.014622979 | 5.148454e-12 | 16 | 0 | 0 |
| anchor_monitor_horizon | audit_gate_mean | 5conditions | 16 | -0.16987455 | -0.00092401845 | -0.0011644919 | -0.00068354498 | 1.2881339e-06 | 15 | 0 | 1 |
| anchor_monitor_horizon | conditional_adaptive_monitor | 5conditions | 16 | -0.19983478 | -0.0010873109 | -0.0022341796 | 5.9557704e-05 | 0.061529054 | 13 | 0 | 3 |
| anchor_monitor_horizon | none | after_current_audit_shift | 16 | 12.535654 | 0.078614361 | 0.071501522 | 0.0857272 | 1.1631362e-12 | 0 | 0 | 16 |
| anchor_monitor_horizon | none | ar1 | 16 | -7.4861514 | -0.039265446 | -0.044805691 | -0.0337252 | 3.5141884e-10 | 16 | 0 | 0 |
| anchor_monitor_horizon | none | post_sentinel_shift | 16 | 0.066623283 | 0.0004099528 | 0.00040866478 | 0.00041124082 | 2.2590469e-34 | 0 | 0 | 16 |
| anchor_monitor_horizon | none | regime_shift | 16 | 0 | 0 | 0 | 0 | 1 | 0 | 16 | 0 |
| anchor_monitor_horizon | none | seasonal | 16 | -17.790987 | -0.07596606 | -0.083513872 | -0.068418248 | 3.4199943e-12 | 16 | 0 | 0 |
| anchor_static | audit_gate_mean | 5conditions | 16 | 0.013594007 | 7.3943469e-05 | -0.00020483045 | 0.00035271739 | 0.58018968 | 5 | 0 | 11 |
| anchor_monitor | anchor_static | 5conditions | 16 | -0.17172321 | -0.00093420107 | -0.0012633996 | -0.00060500258 | 4.456827e-05 | 14 | 0 | 2 |
| anchor_monitor_horizon | anchor_monitor | 5conditions | 16 | -0.01174057 | -6.3760854e-05 | -6.7530374e-05 | -5.9991334e-05 | 1.6411333e-15 | 16 | 0 | 0 |

주요 해석은 구성요소별로 다르다. 조건부 거부만 추가한 anchor_static은 v10보다 macro J가0.013594% 높고 Holm p=0.58019로 개선을 확인하지 못했다. 여기에 주기 감시를 추가하면0.171723% 낮아졌고 Holm p=0.00004457, seed 방향은14승2패였다. horizon 필터는 주기 감시 대비0.011741%를 더 낮췄고16개 seed 모두 개선했지만 그 크기는 작다.

최종 후보는 v10 대비0.169875% 개선,95% CI의 절대 J차이[-0.00116449,-0.000683545], Holm p=0.000001288이며15승1패다. 통계적으로 관찰된 작은 개선과 사전 실용 기준0.5% 통과는 다른 판단이다. v11 선택 정책 대비 평균 개선0.199835%의 paired t Holm p는0.061529로 이 기준에서는 유의하지 않았다. sign 민감도는0.021271이므로 검정에 따른 결론 차이도 남는다. 안정 조건 두 곳과 after-current-audit shift의 손해 기준 실패까지 고려해 승격하지 않는다.

## 6. 조건별 성능과 비용·대기

| condition | candidate | v10 | v11 | none | percent_vs_v10 | percent_vs_none |
| --- | --- | --- | --- | --- | --- | --- |
| ar1 | 0.48524232 | 0.48467017 | 0.48615183 | 0.52450777 | 0.11805005 | -7.4861514 |
| seasonal | 0.35102576 | 0.34974639 | 0.34969566 | 0.42699182 | 0.36579899 | -17.790987 |
| regime_shift | 0.55734005 | 0.55734005 | 0.55734005 | 0.55734005 | 0 | 0 |
| post_sentinel_shift | 0.61573958 | 0.61573958 | 0.62054202 | 0.61532963 | 0 | 0.066623283 |
| after_current_audit_shift | 0.70574047 | 0.71221209 | 0.70679518 | 0.62712611 | -0.90866394 | 12.535654 |

| policy | mse_mean | price_component | upfront_total_cost | actual_deployment_cost | monitor_extra_query_cost | monitor_label_cost | monitor_pending | deployment_launch_clock |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anchor_monitor | 0.53808878 | 0.0049926215 | 605.525 | 8338.6 | 42.825 | 215.45 | 40.5 | 35.2 |
| anchor_monitor_horizon | 0.53808287 | 0.004934767 | 605.525 | 8349.175 | 6.4875 | 134.575 | 0 | 35.2 |
| anchor_static | 0.53889351 | 0.0051220907 | 605.525 | 8835.5125 | 0 | 0 | 0 | 35.2 |
| audit_gate_mean | 0.53833206 | 0.0056095988 | 605.525 | 9734.0875 | 0 | 0 | 0 | 35.2 |
| conditional_adaptive_monitor | 0.53876592 | 0.0053390299 | 487.85 | 8963.9375 | 83.0625 | 306.05 | 57.6 | 207.9125 |
| none | 0.55025908 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sensitivity_optional | 0.5518409 | 0.0074641656 | 0 | 13757.95 | 0 | 0 | 0 | 0 |

평균 개선은 seed마다 개선되었다는 뜻이 아니다. 위 primary 표의 wins/ties/losses는 macro 또는 지정 condition에서 짝지은 seed 방향이다. 안정 조건은 ar1/seasonal이며, regime_shift/post_sentinel_shift/after_current_audit_shift는 각각 따로 평가했다. 승격에는 sensitivity와 v10 gate 모두에 macro0.5% 이상 개선과 Holm p<.05, 안정 각 조건 양 기준 대비 손해1% 이하, 세 shift 각 조건 no-query 대비 손해0.5% 이하를 요구했다.

최종 gate 판정: {"stable_percent": {"ar1": {"sensitivity_optional": 1.0549634254105378, "audit_gate_mean": 0.11805004803755459}, "seasonal": {"sensitivity_optional": 1.234692721074837, "audit_gate_mean": 0.36579899054411946}}, "shift_percent_vs_none": {"regime_shift": 0.0, "post_sentinel_shift": 0.06662328291875408, "after_current_audit_shift": 12.535654303655885}, "all_passed": false}

horizon 필터는 감시 label이 해당 state의 마지막 잠재적 eligible 배포 결정 전에 성숙할 수 있는지를 검사한다. 이 시간 조건을 통과해도 조건부 거부, 남은 예산, 최소16개 성숙 행 조건 또는 잘못 추정된 gain 때문에 정보가 실제 채택이나 위험 감소로 이어진다고 보장할 수 없다. 절약된 예산은 추가 배포 구매를 가능하게 하므로 총 J의 비악화 정리도 아니다. 그 차이는 anchor_monitor_horizon 대 anchor_monitor의 사전 지정 비교로 판단한다. 이미 승인된 state의 잘못된 구매를 완벽히 막거나 감시 label 도착 이전의 손해를 회수하는 방법도 아니다.

## 7. 전체 response·가격·예산과 null

| response | budget | price | candidate | v10 | percent_vs_v10 |
| --- | --- | --- | --- | --- | --- |
| heterogeneous | 0.2 | 0 | 0.54039873 | 0.54012787 | 0.050147053 |
| heterogeneous | 0.2 | 0.02 | 0.54301292 | 0.5427507 | 0.048312988 |
| heterogeneous | 0.5 | 0 | 0.53766272 | 0.53816641 | -0.093594682 |
| heterogeneous | 0.5 | 0.02 | 0.54301764 | 0.54394166 | -0.16987455 |
| homogeneous | 0.2 | 0 | 0.49504769 | 0.4951702 | -0.024741251 |
| homogeneous | 0.2 | 0.02 | 0.49711714 | 0.49770348 | -0.11780924 |
| homogeneous | 0.5 | 0 | 0.48666342 | 0.48796668 | -0.26707928 |
| homogeneous | 0.5 | 0.02 | 0.49151061 | 0.49412617 | -0.52933059 |
| null | 0.2 | 0 | 0.072423335 | 0.072428069 | -0.0065353452 |
| null | 0.2 | 0.02 | 0.072357473 | 0.072357473 | 0 |
| null | 0.5 | 0 | 0.072430807 | 0.072440964 | -0.014021028 |
| null | 0.5 | 0.02 | 0.072357473 | 0.072357473 | 0 |

| policy | total_objective_mse_plus_price | mse_mean | total_actual_cost | purchases | monitor_requested |
| --- | --- | --- | --- | --- | --- |
| anchor_monitor | 0.072392027 | 0.072392027 | 2831.925 | 2371.875 | 33.6 |
| anchor_monitor_horizon | 0.072392272 | 0.072392272 | 2818.3938 | 2390.425 | 21 |
| anchor_static | 0.072393834 | 0.072393834 | 3050.95 | 2672.7625 | 0 |
| audit_gate_mean | 0.072395995 | 0.072395995 | 3306.1813 | 2927.9938 | 0 |
| conditional_adaptive_monitor | 0.072397248 | 0.072397248 | 3803.6875 | 3161.1281 | 96 |
| none | 0.072357473 | 0.072357473 | 0 | 0 | 0 |
| sensitivity_optional | 0.072470679 | 0.072470679 | 6451 | 6443.875 | 0 |

전체 grid는16×5×3×2×2×7=6720행이며 aggregate는420셀이다. null 응답도 포함했다. 위 null 표는 가격·예산·조건의 기술 평균으로, heterogeneous primary와 다른 estimand다. null의 예측 오차나 query 비용이0이어야 하는 것은 아니지만, target-weather 반응이 없어 불필요 구매 위험을 확인하는 대조다.

다음은 선택 후보 대 v10 gate의 가장 나쁜5개 집계 slice다. 사후 기술 진단이며 별도 확인 표본이나 추가 튜닝 근거로 쓰지 않았다.

| condition | response_type | budget_per_case | price | percent_vs_v10 |
| --- | --- | --- | --- | --- |
| seasonal | heterogeneous | 0.2 | 0 | 0.45886551 |
| seasonal | heterogeneous | 0.2 | 0.02 | 0.45463598 |
| seasonal | homogeneous | 0.2 | 0 | 0.42095103 |
| seasonal | homogeneous | 0.2 | 0.02 | 0.4163473 |
| seasonal | heterogeneous | 0.5 | 0.02 | 0.36579899 |

## 8. 검증과 남은 한계

전체 조합 완전성, 모든 response의 audit receipt, 모든 가격·예산의 monitor query 공유와 label 중복 비용, 총 cap, J, label 성숙, 실제 paired gain 항등식, anchor 거부 불변식, primary CI/Holm/seed 방향을 원시 결과에서 다시 계산했다. 첫 개발 seed를 수정하지 않은 v11 원래 생성기로 별도 실행해 네 대조 정책240행의14개 성능·비용 지표가 최대1e-12 미만의 오차로 일치함도 확인했다. 사용하지 않은 private query와 label을 NaN으로 바꿔도 결정·모형 hash·비용이 같았으며 미래 private 값 변경도 label 성숙 전 결정에 영향을 주지 않았다. 이 검사는 metadata 선공개 계약을 운영 스트리밍 계약으로 바꾸지 않는다.

첫 최종 seed 1220103의 전체 생성기를 재실행해8개 원시 CSV가 byte-identical함을 확인했다. 이는 새 독립 성능 표본이 아니다. 소스 lock도 유지됐다. 초기 개발 검증은 모든 계산 assertion과 VERIFICATION.json 저장을 통과한 뒤 terminal JSON 출력의 NumPy bool 직렬화에서 중단됐다. 최초 로그와 소스를 initial_failures에 보존하고 출력 변환만 고쳤다. EXECUTION_FAILURES.json에 경위를 기록했고 정책이나 수치를 수정하지 않았다.

독립 검토23개 항목도 통과했다. 전체 monitor282,024행과1,776개 정책 그룹에서 비용을 다시 세었고, 배포와 공유한 sensor query123,902건을 한 번만 청구했으며 중복 label 비용1,868단위를 회피한 기록을 확인했다. null monitor48,192행도 포함된다. label 성숙과 horizon 위반은0건이었다. 실제 허용 state1의 base_score0.01, 가격0.02, 조건부 gain100인100개 case에서도 배포 구매가 거부되는 비자명한 fixture를 별도로 통과했다. 근거는 review/INDEPENDENT_REVIEW.json이다.

최초 재현 검증 명령 python v12/deviceguard/verify_replay.py는 inherited run 모듈 충돌로 ImportError가 났다. 원래 코드와 traceback을 보존한 채 review/entrypoint.py에서 의도한 v12 run.py를 명시적으로 바인딩해 동일한 잠긴 검증 스크립트를 실행했다. 정확한 재현 명령은 REPRODUCE.md, 최초 문구와 교정은 ERRATA_KO.md, wrapper 출처는 REPORTING_ENTRYPOINT.json에 있다. 과학 소스와 원래 PROTOCOL_LOCK.json은 바뀌지 않았다.

조건부 gain 회귀와 state gate는 경험적 추정이다. squared loss는 unbounded이며 유한표본 위험 보장이나 simultaneous confidence certificate를 주장하지 않는다. audit 및 monitor target label은 별도 DP 메커니즘 없이 사용하므로 전체 파이프라인의 household DP도 주장하지 않는다. 공통 counterfactual audit bank는 시뮬레이터에서 사전 생성하며, source screen이 거부한 정책은 그 관측에 따른 구매 결정을 하거나 비용을 부담하지 않는다. 실제 서비스의 요청 callback과 관측 생성 비용을 측정한 구현은 아니다. launch clock은 기록하지만 기다리며 잃는 서비스 가치는 J에 없다. 고정된 실제 운영 비용이나 실제 센서 배치 효율을 검증한 결과가 아니다.

## 9. 증거 파일

protocol.json과 PREREGISTERED_PLAN.json: 사전 계획. DEVELOPMENT_SELECTION.json/CANDIDATE_SELECTION.json: 단계별 선택. PROTOCOL_LOCK.json: 최종 이전 잠금. results/per_seed.csv와 primary_comparisons.csv: 원시 결과와 확증 비교. results/audit_queries.csv/receipts.csv/monitor_queries.csv/monitor_updates.csv/stream_trace.csv: 모든 slice의 구매·성숙·비용 이력. VERIFICATION.json과 REPLAY_VERIFICATION.json: 검증. REPRODUCE.md: 실행 명령. 연구적 신규성이나 외부 일반화를 별도의 증거 없이 주장하지 않는다.
