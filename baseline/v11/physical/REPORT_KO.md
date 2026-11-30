# PhysicalTwin v11: 동일 예산의 학습·감사 재배분 결과

## 실행과 판정

새 최종 시드 16개에서 3개 order 강도와 4개 분포 변화를 교차하고 5개 감사 잡음 조건을 평가했다. 원시 성능은 13,440행이며, 통계 단위는 조건을 먼저 평균한 시드 16개다. 실제 배터리 실험은 아니며 기존 시뮬레이터를 사용했다. v1–v10 의존 소스는 수정하지 않았다.

최종 판정은 사전 지정한 비교별로 다음과 같다. 승격은 해당 비교와 감사 계약에 한정한다.

- target108+audit36 joint t 대 기존 family joint t: 1% 실용 향상 확인.
- source prior 양수 대 동일 정보·비용의 prior0: 1% 실용 향상 미확인. 이 대조군 승리만으로 가장 강한 target108 방식보다 낫다고 주장하지 않는다.
- 상관 조건 target72+audit72 block t: 두 동일 예산 대조군 모두에 1% 실용 향상 확인.

## 사전 지정한 주요 결과

차이는 후보−비교군이며 음수가 개선이다. CI는 pointwise 95%다. Holm은 iid 3개, correlated 2개 검정군마다 별도로 적용하며, 전체 프로젝트나 두 검정군 전체의 동시 보장을 주장하지 않는다. 1% 실용 향상은 candidate−0.99reference의 검정군 Bonferroni 단측 95% 상한이 0 미만이고 Holm t p가 .05 미만인 경우다. 부호검정도 별도 Holm으로 제시한다.

| id | candidate_mean | reference_mean | relative_change_percent | ci95_low | ci95_high | p_t_holm | p_sign_holm | wins | losses | practical_simultaneous95_high | practical_confirmed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| target108_joint_vs_legacy_joint | 0.027817267 | 0.0296059711 | -6.04170057 | -0.00280946619 | -0.000767942057 | 0.00398241688 | 0.00836181641 | 14 | 2 | -0.000378037524 | True |
| source_prior_selected_vs_zero | 0.0293299835 | 0.0295523343 | -0.752396795 | -0.000860350388 | 0.000415648756 | 0.469055299 | 0.803619385 | 9 | 7 | 0.000763287662 | False |
| target108_joint_vs_unchecked72 | 0.027817267 | 0.0239384321 | 16.2033791 | 0.00259819436 | 0.00515947544 | 3.24982568e-05 | 0.00155639648 | 1 | 15 | 0.00552729587 | False |
| target72_block6_vs_legacy_block3 | 0.0281587582 | 0.0414033183 | -31.989127 | -0.0180575145 | -0.00843160566 | 6.21163547e-05 | 6.10351562e-05 | 16 | 0 | -0.00807135009 | True |
| target72_block6_vs_target108_block3 | 0.0281587582 | 0.040641484 | -30.714247 | -0.017291535 | -0.00767391657 | 6.21163547e-05 | 6.10351562e-05 | 16 | 0 | -0.00732113977 | True |

## 구현한 변화와 비용

| 정책 | source fit | target fit | audit | 합계 쌍 | 독립 Gaussian 벡터 반복 |
|---|---:|---:|---:|---:|---:|
| legacy family joint/block3 | 72 | 36 | 36 | 144 | block은 3 |
| target108 joint/block3 | 0 | 108 | 36 | 144 | block은 3 |
| source prior0/selected joint | 72 | 36 | 36 | 144 | 해당 없음 |
| target72 block6 | 0 | 72 | 72 | 144 | 6 |

한 쌍은 물리 rollout 두 번이다. target108의 36쌍 prefix 후보는 이미 구입한 자료를 사용하며 추가 비용이 없다. source 후보를 target108 run에 무료로 추가하지 않는다. prior0은 동일 정보·비용의 원인 분리 대조군이므로 source72를 구입하고 무시한 비용도 계산한다. 실제 저비용 target-only와 같다고 부르지 않는다. 별도 unchecked36/72/108/144 대조군은 자기 관측 수를 모두 부담한다.

target108 family의 네 후보는 target108 gray4/gray7와 그 36쌍 prefix gray4/gray7다. target72 block6도 target72 두 후보와 36쌍 prefix 두 후보를 사용한다. 기존 물리 앵커, gray 제약, convex 배포, 12점 감사 메뉴와 v10 인증 코드를 유지했다. 새 joint-allocation 방법은 추가하지 않았다.

source prior는 target 제곱손실과 기존 ridge에 source 중심의 이차 벌점을 더한다. source geometry는 Xs.T Xs/ns이고 벌점 강도는 lambda*ntarget이다. lambda0은 기존 target fit 함수를 그대로 호출하여 수치적으로 동일하다. 양수 grid [0.05, 0.2, 0.5]에서 개발 시드 4개만 사용해 0.5를 고른 후 잠갔다. final 결과로 강도나 임계값을 바꾸지 않았다. 양수/0 family는 수정 방향과 감사 할당도 달라지므로 이 비교는 전체 정책 효과이며 순수 파라미터 벌점만의 인과효과가 아니다.

## 정확도와 인증의 비용을 분리한 비교

두 등분산 Gaussian 조건의 평균:

| method | response_mae_kwh | pairs |
| --- | --- | --- |
| frozen_base | 0.0620711214 | 0 |
| legacy_joint | 0.0296059711 | 144 |
| source_prior0_joint | 0.0295523343 | 144 |
| source_prior_selected_joint | 0.0293299835 | 144 |
| target108_bonf | 0.0286459571 | 144 |
| target108_joint | 0.027817267 | 144 |
| target108_unchecked | 0.0230450581 | 108 |
| target144_unchecked | 0.0223575702 | 144 |
| target72_unchecked | 0.0239384321 | 72 |

상관 Gaussian 조건의 평균:

| method | response_mae_kwh | pairs |
| --- | --- | --- |
| legacy_block3 | 0.0414033183 | 144 |
| target108_block3 | 0.040641484 | 144 |
| target108_unchecked | 0.0230450581 | 108 |
| target144_unchecked | 0.0223575702 | 144 |
| target72_block6 | 0.0281587582 | 144 |
| target72_unchecked | 0.0239384321 | 72 |

unchecked와 인증 정책은 같은 기능이 아니다. 다만 강한 unchecked 대조군의 정확도와 비용을 숨기면 인증 개선을 전체 성능 우위로 과장하게 된다. source/target/audit 예산을 함께 바꾸는 비교를 반복 수만의 순수 효과라고 해석하지 않는다.

## 감사 계약과 악성 방향 검증

joint t는 독립·공통 분산 Gaussian 측정에서만 유효하다. 36개 관측과 12점이므로 df24다. block t는 12차원 Gaussian 벡터끼리 독립이면 벡터 내부 상관·이분산을 허용한다. 세 반복 df2를 여섯 반복 df5와 비교했다. 관측 전에 계획을 정하므로 실제 잡음 종류를 보고 좋은 인증법을 골라 쓰는 oracle 정책이 아니다.

기존 beneficial 방향 외에 g=0인 near_zero와 모든 후보의 g<0인 adversarial 기하를 사전 지정했다. 뒤 두 기하에서는 잘못 채택한 양수 수정이 실제 메뉴 MSE를 악화시킬 수 있어 harm 검정이 실질적이다. 각 기하·잡음 조건은 독립 trial 20,000개를 사용하지만, 방법과 기하 간에는 같은 잡음을 공유한다. 이 반복을 성능 n16에 더하지 않는다. 아래 CP 구간은 개별 비율의 pointwise 95%다.

| noise_mode | method | geometry | failure_rate | cp95_low | cp95_high | harm_rate | harm_cp95_high | accepted_rate | assumptions_satisfied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gaussian_nominal | joint36 | beneficial | 0.02105 | 0.0191053804 | 0.0231355275 | 0 | 0.000184426964 | 1 | True |
| gaussian_nominal | joint36 | near_zero | 0.02105 | 0.0191053804 | 0.0231355275 | 0.00765 | 0.00895687776 | 0.00765 | True |
| gaussian_nominal | joint36 | adversarial | 0.02105 | 0.0191053804 | 0.0231355275 | 0.0033 | 0.00419652224 | 0.0033 | True |
| gaussian_nominal | block36 | beneficial | 0.0174 | 0.0156332575 | 0.0193089487 | 0 | 0.000184426964 | 0.6261 | True |
| gaussian_nominal | block36 | near_zero | 0.0174 | 0.0156332575 | 0.0193089487 | 0.0083 | 0.0096564923 | 0.0083 | True |
| gaussian_nominal | block36 | adversarial | 0.0174 | 0.0156332575 | 0.0193089487 | 0.00555 | 0.00667983955 | 0.00555 | True |
| gaussian_nominal | block72 | beneficial | 0.01035 | 0.00899390405 | 0.0118511226 | 0 | 0.000184426964 | 1 | True |
| gaussian_nominal | block72 | near_zero | 0.01035 | 0.00899390405 | 0.0118511226 | 0.0029 | 0.00374733056 | 0.0029 | True |
| gaussian_nominal | block72 | adversarial | 0.01035 | 0.00899390405 | 0.0118511226 | 0.00105 | 0.00160459108 | 0.00105 | True |
| gaussian_scale150 | joint36 | beneficial | 0.022 | 0.0200118264 | 0.0241287535 | 0 | 0.000184426964 | 0.9971 | True |
| gaussian_scale150 | joint36 | near_zero | 0.022 | 0.0200118264 | 0.0241287535 | 0.01075 | 0.012277568 | 0.01075 | True |
| gaussian_scale150 | joint36 | adversarial | 0.022 | 0.0200118264 | 0.0241287535 | 0.0066 | 0.00782195139 | 0.0066 | True |
| gaussian_scale150 | block36 | beneficial | 0.01575 | 0.0140701267 | 0.0175726923 | 0 | 0.000184426964 | 0.39565 | True |
| gaussian_scale150 | block36 | near_zero | 0.01575 | 0.0140701267 | 0.0175726923 | 0.0099 | 0.0113707342 | 0.0099 | True |
| gaussian_scale150 | block36 | adversarial | 0.01575 | 0.0140701267 | 0.0175726923 | 0.0067 | 0.00793032273 | 0.0067 | True |
| gaussian_scale150 | block72 | beneficial | 0.01205 | 0.0105841101 | 0.0136601761 | 0 | 0.000184426964 | 0.99225 | True |
| gaussian_scale150 | block72 | near_zero | 0.01205 | 0.0105841101 | 0.0136601761 | 0.0047 | 0.00574858308 | 0.0047 | True |
| gaussian_scale150 | block72 | adversarial | 0.01205 | 0.0105841101 | 0.0136601761 | 0.0023 | 0.00306669946 | 0.0023 | True |
| gaussian_heteroscedastic | joint36 | beneficial | 0.03065 | 0.0283045799 | 0.0331331301 | 0 | 0.000184426964 | 1 | False |
| gaussian_heteroscedastic | joint36 | near_zero | 0.03065 | 0.0283045799 | 0.0331331301 | 0.01225 | 0.0138724677 | 0.01225 | False |
| gaussian_heteroscedastic | joint36 | adversarial | 0.03065 | 0.0283045799 | 0.0331331301 | 0.0067 | 0.00793032273 | 0.0067 | False |
| gaussian_heteroscedastic | block36 | beneficial | 0.01515 | 0.0135028912 | 0.0169401559 | 0 | 0.000184426964 | 0.60715 | True |
| gaussian_heteroscedastic | block36 | near_zero | 0.01515 | 0.0135028912 | 0.0169401559 | 0.00795 | 0.00928003384 | 0.00795 | True |
| gaussian_heteroscedastic | block36 | adversarial | 0.01515 | 0.0135028912 | 0.0169401559 | 0.00495 | 0.00602320108 | 0.00495 | True |
| gaussian_heteroscedastic | block72 | beneficial | 0.0119 | 0.0104434616 | 0.0135008879 | 0 | 0.000184426964 | 1 | True |
| gaussian_heteroscedastic | block72 | near_zero | 0.0119 | 0.0104434616 | 0.0135008879 | 0.00325 | 0.00414054258 | 0.00325 | True |
| gaussian_heteroscedastic | block72 | adversarial | 0.0119 | 0.0104434616 | 0.0135008879 | 0.0013 | 0.00190422513 | 0.0013 | True |
| gaussian_correlated | joint36 | beneficial | 0.2248 | 0.21902986 | 0.230650242 | 0 | 0.000184426964 | 0.97695 | False |
| gaussian_correlated | joint36 | near_zero | 0.2248 | 0.21902986 | 0.230650242 | 0.1807 | 0.186103818 | 0.1807 | False |
| gaussian_correlated | joint36 | adversarial | 0.2248 | 0.21902986 | 0.230650242 | 0.1574 | 0.162521887 | 0.1574 | False |
| gaussian_correlated | block36 | beneficial | 0.01005 | 0.00871422241 | 0.0115309412 | 0 | 0.000184426964 | 0.12325 | True |
| gaussian_correlated | block36 | near_zero | 0.01005 | 0.00871422241 | 0.0115309412 | 0.00745 | 0.00874118211 | 0.00745 | True |
| gaussian_correlated | block36 | adversarial | 0.01005 | 0.00871422241 | 0.0115309412 | 0.0063 | 0.00749644337 | 0.0063 | True |
| gaussian_correlated | block72 | beneficial | 0.0078 | 0.00662776428 | 0.00911851261 | 0 | 0.000184426964 | 0.6619 | True |
| gaussian_correlated | block72 | near_zero | 0.0078 | 0.00662776428 | 0.00911851261 | 0.0049 | 0.00596832851 | 0.0049 | True |
| gaussian_correlated | block72 | adversarial | 0.0078 | 0.00662776428 | 0.00911851261 | 0.00365 | 0.00458717035 | 0.00365 | True |
| student_t4_stress | joint36 | beneficial | 0.0206 | 0.0186763762 | 0.0226646883 | 0 | 0.000184426964 | 0.9989 | False |
| student_t4_stress | joint36 | near_zero | 0.0206 | 0.0186763762 | 0.0226646883 | 0.005 | 0.00607804889 | 0.005 | False |
| student_t4_stress | joint36 | adversarial | 0.0206 | 0.0186763762 | 0.0226646883 | 0.00255 | 0.00335143284 | 0.00255 | False |
| student_t4_stress | block36 | beneficial | 0.0163 | 0.0145906618 | 0.0181519507 | 0 | 0.000184426964 | 0.64955 | False |
| student_t4_stress | block36 | near_zero | 0.0163 | 0.0145906618 | 0.0181519507 | 0.0071 | 0.0083631891 | 0.0071 | False |
| student_t4_stress | block36 | adversarial | 0.0163 | 0.0145906618 | 0.0181519507 | 0.0039 | 0.00486502075 | 0.0039 | False |
| student_t4_stress | block72 | beneficial | 0.0125 | 0.0110064119 | 0.0141376869 | 0 | 0.000184426964 | 0.9997 | False |
| student_t4_stress | block72 | near_zero | 0.0125 | 0.0110064119 | 0.0141376869 | 0.00205 | 0.00278003967 | 0.00205 | False |
| student_t4_stress | block72 | adversarial | 0.0125 | 0.0110064119 | 0.0141376869 | 0.00105 | 0.00160459108 | 0.00105 | False |

동시 모멘트 사건 실패와 해로운 채택은 다른 사건이다. 성능의 유효 계약 4,608행에서 모멘트 사건 실패 76행, 해로운 채택 0행이 관측됐다. 성능 행은 관측을 공유하므로 독립 Bernoulli 표본으로 신뢰구간을 만들지 않았다. 위험 상계의 범위는 고정 메뉴 MSE이며, 연속영역 MAE나 실제 배터리 안전성이 아니다. t4 결과는 가정 밖 stress 진단이다.

## 정보 순서, 검증, 재현

모든 후보 fit·메뉴·관측 배분·임계값을 만든 뒤 seed별 model_locks JSON을 먼저 저장하고 나서 감사 잡음을 생성했다. 독립 연속 test bank는 배포 결정 후 생성했다. 주어진 fitting 데이터 외에 실제 mechanism, test 정답, 감사 정답을 learner나 decide API에 넘기지 않는다. 표본 구매는 policy_footprints와 query_ledger로 확인했다.

사전 핵심 검사 10개와 최종 결과 검사가 통과했다. 앵커 변화 최댓값은 0.0, 제약 최소 slack은 -5.55111512e-17다. 최종 첫 시드와 모든 고정 기하 보정 실험을 별도 프로세스에서 재실행했다. 성능·감사 표 7개는 첫 시드에서 정확 일치하고 보정 CSV/압축 trial/계획 및 첫 model lock은 SHA256이 일치했다. 이어서 전체 16시드와 모든 보정 실험도 별도 프로세스에서 재실행했고, 시간 메타데이터 RUN.json을 제외한 30개 파일이 바이트 단위로 동일했다. FULL_REPLAY_VERIFICATION.json에 파일별 확인을 보존했다. 재현은 동일 환경에서의 코드·수치 확인이며 새로운 통계 표본이 아니다.

## 근거와 한계

기존 유효한 joint t/unknown-variance 계약은 v10/physical/core.py를 직접 참조했다. Source prior는 이번에 구현한 constrained target fit 설계이며, 새로운 일반 최적성 정리를 주장하지 않는다. Multifidelity의 비용 배분을 다룬 [Peherstorfer et al. 2016](https://dspace.mit.edu/entities/publication/f104683d-44c4-40ec-bd06-47502c5c0bfd)은 관련 선행연구지만 그 Monte Carlo 통계 추정의 보장을 이 학습기에 그대로 적용하지 않는다. [NIST의 t 신뢰구간 설명](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm)과 [Hothorn 등의 동시추론](https://onlinelibrary.wiley.com/doi/full/10.1002/pst.2428)은 기존 통계적 배경이다.

실제 배터리 반복 측정, 반복 간 의존성, 비정규 잡음의 유한표본 보장, 실사용 분포 MAE 인증은 완료되지 않았다. 과거 버전과의 개선율을 누적해서 더하지 않는다. 잠긴 최종 결과를 기준으로 실패한 후보도 그대로 보존한다.

## 첫 시드 재현의 집계 진단

첫 시드만 재현한 디렉터리의 primary_comparisons.csv는 n=1에서 분산을 추정할 수 없어 추론용 결과로 사용하지 않는다. 원시 첫 시드 결과의 일치 확인만을 위해 보존했다. 이 단일시드 요약에서 분산 경고와 비유효 p값 대체 경로가 확인되어, 전체16시드 독립 재실행으로 유효한 통계표까지 바이트 단위로 확인했다. 최종 results의 n16 통계와 잠긴 알고리즘은 변경하지 않았다.
