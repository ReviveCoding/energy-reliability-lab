# TwinResolve-Interval v12 구현과 결과

## 1. 적용 판단

최종 기본값은 `latent_direct`다. 새 보정 제어기는 구현·독립 검증했지만, 사전에 정한 두 track 모두의 실용 개선 조건을 통과하지 못했다. 운영 배포는 하지 않았다.

개발에서 선택한 방식은 `guard_conditional_c0p0`, 공통 표준오차 벌점은 c=0다. 외부 interval score는 기존 v11 global 보정보다 약2.40% 낮아졌지만, latent-direct보다 약0.119% 높았다. Controlled에서는 direct보다 약0.406% 낮아졌지만 .5% 실용 개선의 동시 신뢰구간을 통과하지 못했다. 기본값을 바꿀 근거와 기존 실패를 줄인 근거를 구분한다.

이 최종 seed 집합에서 기존 v11 global 보정의 direct 대비 외부 손해는 2.577052%였다. 따라서 손해 규모는 줄었으나 보정이 필요하다는 주장까지 입증한 것은 아니다. 모든 비교는 동일한 새 seed·동일한 target의 paired 결과다.

## 2. 보존한 부품과 바꾼 원인

잠재 상태공간 모형, AR(1) 대조, 원래의 release 지연2/8/24, 실제 issue 시점의 분위수, 물리 하한과 endpoint 순서 투영을 보존했다. 기존 v11 global .02, global .1, conditional .1, v10 경험적 보정과 직접 예측을 모두 같은 실행에 남겼다.

기존 실패는 coverage 개선과 proper interval score 개선이 일치하지 않고, 보정이 시작된 뒤 지속되는 손해를 초기120구간 평균만으로 놓친다는 것이었다. 이번에는 세 변경을 분리했다. 첫째, 처음120개 scored issue의 transient를 보정 학습 이력에서 제외한다. 둘째, 보정의 실제 과거 성능을 두 길이의 이력으로 계속 평가해 강도를0/.25/.5/1 중에서 선택한다. 셋째, global과 conditional을 동일 penalty .1, 동일 history, 동일 gate 벌점에서 비교한다.

## 3. 지연을 지키는 제어 규칙

보정 후보를 qᶜ, 직접 예측을 q⁰라 하고 qᵃ=q⁰+a(qᶜ−q⁰)로 둔다. a는0/.25/.5/1이다. 시점 t에서는 issue i의 정답이 i+24에 성숙한 경우만 쓴다. 해당 issue 당시 저장된 q⁰와 qᶜ를 평가하며 현재 계수로 과거 예측을 다시 만들지 않는다.

평가 손실은 alpha=.2 interval score다. 폭에 하단·상단 miss distance 각각10배를 더한다. 각 후보의 이익은 IS(q⁰)−IS(qᵃ)이고, 최근48개 및144개의 유효한 성숙 issue를 각각24개씩 묶는다. 각 이력에서 평균 이익에서 c배의 block 평균 표준오차와 direct score의 .25%를 빼고, 두 이력 중 작은 값을 선택 점수로 쓴다. direct의 점수는0이며, 최대 점수 후보가 음수이면 direct를 유지한다.

여기서 개발 선택 c=0은 중요한 결과다. 최종 정책에서 표준오차 벌점은 실제로 꺼져 있다. 두 이력의 최소 평균 이익과 .25% margin만 남는다. 이를 통계적 신뢰 하한, 안전한 정책 개선 정리, time-uniform 위험 보장으로 부르지 않는다. c가 양수인 후보도 자기상관 아래 단순 block 표준오차를 사용하므로 그런 정리가 자동 성립하지 않는다.

새 보정은 clock231에 처음 학습 가능하고, gate는 clock302에 처음 활성화 가능하다. Controlled의 scored origin600개 중 처음278개, 약46.33%는 정확히 direct다. 결측 target이 있으면 더 늦어진다. 이는 평가기간 전체에서 보정이 작동했다고 해석할 수 없다는 뜻이며, 짧은 실험에서 큰 초기 대기 구간을 제거해 성능을 부풀리지 않았다.

## 4. 개발 선택과 고정

개발 seed는1300103+137i, i=0..3이고 최종 seed는1310103+137i, i=0..15다. Controlled3개 자기상관 조건과 development Tetouan3개 zone을 사용했다. 개발의 track별 mean ratio와 track×120구간 평균 손해를 검사하고, global gate에서 먼저 c를 선택한 다음 conditional에도 같은 c를 적용했다. 동일 점수에서는 direct를 선호하도록 사전에 정했다.

개발 손해 제한은 각 track과 phase에서 조건·시나리오를 평균한 값이다. 모든 개별 조건의 모든 phase에 대한 손해 제한이 아니다. 최종 외부 household의 겨울·여름 target은 이전 버전과 같은 자료이며 새로 감춘 가구 표본이 아니다.

| method | objective | max_track_ratio | max_phase_ratio | eligible |
| --- | --- | --- | --- | --- |
| latent_direct | 1 | 1 | 1 | True |
| guard_conditional_c0p0 | 0.993291125 | 0.998632157 | 1.00209773 | True |
| guard_conditional_c0p5 | 0.994359771 | 0.99847952 | 1.00101572 | True |
| guard_conditional_c1p0 | 0.995557199 | 0.998670542 | 1.00042103 | True |
| guard_global_c0p0 | 0.993391295 | 0.998674856 | 1.00197274 | True |
| guard_global_c0p5 | 0.994426207 | 0.998591278 | 1.00103403 | True |
| guard_global_c1p0 | 0.99563124 | 0.998844786 | 1.0005016 | True |

선택값과 소스·준비 데이터 hash를 최종 실행 전에 잠갔고 이후 재튜닝하지 않았다. 최종에서 global의 평균이 conditional보다 조금 좋다는 정보를 얻더라도 이번 선택을 갈아 끼우지 않는다.

## 5. 사전 지정 주요 비교

| scope | declared_candidate | declared_reference | candidate_mean | reference_mean | relative_change_percent | ci95_low | ci95_high | p_t_holm | wins | losses | practical_simultaneous95_high | practical_confirmed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| controlled | selected | latent_direct | 3.1305938 | 3.14334479 | -0.405650366 | -0.0210452988 | -0.00445668045 | 0.0254823978 | 14 | 2 | 0.0142803792 | False |
| controlled | selected | v11_global002 | 3.1305938 | 3.12885944 | 0.0554310504 | -0.00666117168 | 0.010129891 | 1 | 7 | 9 | 0.0289528799 | False |
| controlled | guard_global | settled_global | 3.13074035 | 3.12816679 | 0.0822703168 | -0.00282313011 | 0.00797023557 | 0.9766077 | 4 | 12 | 0.0256411337 | False |
| controlled | settled_global | global01 | 3.12816679 | 3.12766667 | 0.0159904329 | -0.00375282745 | 0.00475308233 | 1 | 7 | 9 | 0.0220609997 | False |
| controlled | guard_conditional | guard_global | 3.1305938 | 3.13074035 | -0.00468098994 | -0.000361146051 | 6.80467698e-05 | 0.664467826 | 12 | 4 | 0.015931623 | False |
| external | selected | latent_direct | 2.22187079 | 2.21923821 | 0.118625313 | 0.00156317762 | 0.00370197893 | 0.000295473565 | 2 | 14 | 0.0152164072 | False |
| external | selected | v11_global002 | 2.22187079 | 2.27642914 | -2.39666351 | -0.0573491644 | -0.0517675284 | 3.18326716e-16 | 16 | 0 | -0.0393371166 | True |
| external | guard_global | settled_global | 2.22177697 | 2.23429215 | -0.560140755 | -0.0141162655 | -0.0109140964 | 1.74812982e-10 | 16 | 0 | 0.000865891572 | False |
| external | settled_global | global01 | 2.23429215 | 2.23731851 | -0.13526735 | -0.00496382166 | -0.00108890124 | 0.00914964457 | 13 | 3 | 0.0108239756 | False |
| external | guard_conditional | guard_global | 2.22187079 | 2.22177697 | 0.00422278698 | -0.000142986819 | 0.000330628636 | 0.411679218 | 8 | 8 | 0.0115398404 | False |

음수 변화가 개선이다. CI는 차이의 pointwise95%구간이다. 실용 상한은 candidate−.995reference에 대한 family-Bonferroni 양측95%구간의 상단이며,0보다 작아야 .5% 개선을 확인한다. 각 track의5개 contrast에 Holm을 따로 적용했다. 두 track을 묶은 전역 검정, 새 가구 일반화 검정은 아니다. 각 seed 안에서 조건·시나리오를 먼저 평균했으며 관측 row를 독립 n으로 세지 않았다.

Controlled selected/direct의 통계적 감소는 있어도 실용 기준을 통과하지 못한다. 외부 selected/direct는 14/16 seed에서 더 나쁘다. 반면 selected/v11은 외부16/16 개선이다. 강한 direct를 대조군으로 남겼기 때문에 이런 차이를 구분할 수 있다.

## 6. score·coverage·활성도

| track | method | mean_interval_score | coverage | mean_width | lower_tail_penalty | upper_tail_penalty | active_fraction | mean_strength |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| controlled | conditional01 | 3.12759875 | 0.793715278 | 2.25043941 | 0.467280938 | 0.409878402 | 0 | 0 |
| controlled | global01 | 3.12766667 | 0.793697917 | 2.25050258 | 0.467346593 | 0.409817491 | 0 | 0 |
| controlled | guard_conditional_c0p0 | 3.1305938 | 0.793680556 | 2.24627709 | 0.470134593 | 0.414182118 | 0.199288194 | 0.189704861 |
| controlled | guard_global_c0p0 | 3.13074035 | 0.793680556 | 2.24623619 | 0.470262869 | 0.414241288 | 0.200104167 | 0.190525174 |
| controlled | latent_direct | 3.14334479 | 0.790972222 | 2.24434085 | 0.481807046 | 0.417196895 | 0 | 0 |
| controlled | settled_conditional | 3.12812147 | 0.794895833 | 2.25189251 | 0.464647766 | 0.4115812 | 0 | 0 |
| controlled | settled_global | 3.12816679 | 0.794791667 | 2.25190845 | 0.464765492 | 0.411492856 | 0 | 0 |
| controlled | v11_global002 | 3.12885944 | 0.793055556 | 2.2561088 | 0.462850235 | 0.409900407 | 0 | 0 |
| external | conditional01 | 2.23664209 | 0.796700256 | 1.45050478 | 0.273181022 | 0.512956289 | 0 | 0 |
| external | global01 | 2.23731851 | 0.796517529 | 1.45098566 | 0.272884061 | 0.513448793 | 0 | 0 |
| external | guard_conditional_c0p0 | 2.22187079 | 0.779771697 | 1.4199353 | 0.329436943 | 0.472498548 | 0.0636979167 | 0.051875 |
| external | guard_global_c0p0 | 2.22177697 | 0.779928251 | 1.41997697 | 0.32932967 | 0.472470334 | 0.0636197917 | 0.0514322917 |
| external | latent_direct | 2.21923821 | 0.783527826 | 1.42364169 | 0.323925732 | 0.471670794 | 0 | 0 |
| external | settled_conditional | 2.23428391 | 0.777177141 | 1.42307941 | 0.323989739 | 0.487214769 | 0 | 0 |
| external | settled_global | 2.23429215 | 0.777333739 | 1.42320792 | 0.323846717 | 0.487237509 | 0 | 0 |
| external | v11_global002 | 2.27642914 | 0.792419981 | 1.46036478 | 0.252664294 | 0.563400063 | 0 | 0 |

선택한 gate의 활성 비율은 전체 scored origin 기준으로 controlled 약19.93%, 외부 약6.37%다. 같은 penalty에서 conditional feature가 global gate를 안정적으로 이긴다는 증거는 없다. 외부에서 gate를 붙인 global은 settled-global보다 평균 .560% 개선했지만 .5% 실용 개선의 보정 신뢰상한은 통과하지 못했다. Transient 제외의 추가 효과도 작다. 새로 추가한 각각의 구성요소가 모두 효과적이라고 요약하지 않는다.

| track | reference | width_change | lower_penalty_change | upper_penalty_change | total_score_change |
| --- | --- | --- | --- | --- | --- |
| controlled | latent_direct | 0.00193624063 | -0.0116724525 | -0.00301477772 | -0.0127509896 |
| controlled | v11_global002 | -0.00983170933 | 0.0072843582 | 0.00428171078 | 0.00173435965 |
| external | latent_direct | -0.00370638655 | 0.00551121111 | 0.00082775372 | 0.00263257827 |
| external | v11_global002 | -0.0404294793 | 0.0767726484 | -0.0909015155 | -0.0545583464 |

외부 selected/direct에서는 폭 감소보다 양쪽 miss penalty 증가의 합이 더 크다. Coverage도 direct보다 낮다. 낮은 폭 자체가 개선을 뜻하지 않으며, 하단·상단 miss와 함께 평가한다. Gneiting와 Raftery의 proper score 논의는 이 평가 원칙의 근거이고, 표에 있는 수치는 모두 이번 실험 결과다.

## 7. 시간 구간 진단

| track | phase | candidate | direct | difference | relative_percent |
| --- | --- | --- | --- | --- | --- |
| controlled | block_0_120 | 3.04770724 | 3.04770724 | 0 | 0 |
| controlled | block_120_240 | 3.15647675 | 3.15647675 | 0 | 0 |
| controlled | block_240_360 | 3.16997394 | 3.18082674 | -0.0108528081 | -0.341194569 |
| controlled | block_360_480 | 3.13178893 | 3.15582671 | -0.0240377825 | -0.761695261 |
| controlled | block_480_600 | 3.14702214 | 3.17588649 | -0.0288643576 | -0.908859861 |
| external | block_0_120 | 2.45751399 | 2.45751399 | 4.4408921e-16 | 2.22044605e-14 |
| external | block_120_240 | 2.45357568 | 2.45357568 | 0 | 0 |
| external | block_240_360 | 2.33242931 | 2.33638305 | -0.0039537412 | -0.169224871 |
| external | block_360_480 | 1.65787644 | 1.64083058 | 0.0170458666 | 1.03885598 |
| external | block_480_600 | 2.20905288 | 2.20903763 | 1.52521157e-05 | 0.000690441642 |

위 표는 최종 탐색적 진단이다. 마지막 구간은 case별 길이에 따라120개보다 짧을 수 있다. 결과를 본 뒤 특정 구간을 평가에서 제외하거나 c를 바꾸지 않았다. 개발의 phase guard를 최종 구간마다 자동 유지되는 성능 보장으로 해석하지 않는다.

## 8. 검증과 실제 재현 범위

사전 계약 검사12개를 통과했다. 미래 최종 정답과 미래 candidate를 바꾸어도 현재 출력이 바뀌지 않는지, 결측 target이 clock을 압축하지 않는지, 단위 변환이 gate 선택을 바꾸지 않는지, 물리 하한과 순서를 확인했다. 전체 pipeline에서도 미래 target 교란 불변성을 검사했다.

최종 예측 원자료에서 1920개 metric row의 score·폭·양쪽 penalty·coverage·표본 수를 독립 재계산했다. Optimizer 16000행과 gate 11372행의 성숙 시점을 확인했다. 최종 optimizer 실패는 0개다. 수치적 최적화의 전역 최적성은 주장하지 않는다.

10개 primary contrast의 seed pairing, 평균, t·sign, Holm 및 실용 상한과 채택 판정을 별도 수식으로 다시 계산했다. 첫 최종 seed를 생성기·분포 적합부터 재실행했고 190개 저장 배열을 비교했다. 최대 절대 차이는 0다. 반복 실행을 새로운 통계 표본으로 더하지 않았다.

별도 검토자가 methods.py·run.py·protocol·검사기를 읽고 issue 시점과 native 변환, 개발 선택, phase 평균 범위를 확인했다. 검토 기록은 ../physical/CROSS_REVIEW_TWIN.json에 있다. 소스 hash는 protocol_lock.json, 전체 원자료는 results/checkpoints에 있다.

## 9. 연구 가치와 다음 확인 조건

이번 결과의 가치는 동일 penalty 비교로 feature 효과의 혼동을 줄이고, 과거에 발생한 보정 손해를 지연을 지킨 제어로 대부분 제거한 데 있다. 일반적인 새 보정 정리나 논문 최초성의 근거는 아니다. 다음 단계에서 우선 필요한 증거는 새로운 가구·기간과 더 긴 예측 구간에서 direct 대비 개선이 재현되는가다. 같은 최종 자료에 gate를 더 조정하는 것은 그 증거를 제공하지 못한다.

보정이 직접 예측보다 낫다는 실용 증거가 없는 상태에서 복잡한 conditional 보정을 기본값으로 늘리지 않는다. 현재 사용 가능한 기본값은 direct이며, 새 제어기와 실패 분석은 연구 후보로 보존한다.

## 10. 근거 문헌

- [Flaspohler 등, Online Learning with Optimism and Delay,2021](https://proceedings.mlr.press/v139/flaspohler21a.html): 지연된 손실의 온라인 학습 선행연구. 본 gate는 DORM/DORM+의 재현이 아니며 원 논문의 regret 보장을 갖지 않는다.
- [Areces 등, Online Conformal Prediction via Online Optimization,2025](https://proceedings.mlr.press/v267/areces25a.html): 온라인 quantile 보정 선행연구. 본 gate에 원 논문의 coverage 정리를 적용하지 않는다.
- [Gneiting와 Raftery, Strictly Proper Scoring Rules, Prediction, and Estimation,2007](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf): 예측 평가의 proper score 근거.
- [Cawley와 Talbot, On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation,2010](https://www.jmlr.org/papers/v11/cawley10a.html): 개발 선택과 성능 평가를 분리하는 근거.

자체 실험 수치의 직접 근거는 results/per_seed.csv, phase_per_seed.csv, primary_comparisons.csv, optimizer.csv, gate_decisions.csv, checkpoints의 예측 배열이다.
