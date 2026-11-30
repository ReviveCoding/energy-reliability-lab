# ENERGY Reliability Lab v14 구현 및 최종 평가

작성일: 2026-11-30, 미국 동부 시간 기준.

## 1. 결론과 수행 범위

DeviceGuard-Sense, MarketForge-QTR-Energy, SignalForge-QX-Acquire, PhysicalTwin-Audit, TwinResolve-Interval의 v14 알고리즘을 동봉된 실제 v12 기준선 위에 구현했다. 프로젝트마다 별도의 브랜치와 작업 계획을 만들고, 개발 seed 8개와 선택 seed 8개를 분리했다. 코드, 후보군, 선택값, seed, 의존성, 모델·학습 명세와 필요한 사전 모델을 잠근 뒤 최종 seed 16개를 한 번씩 평가했다. Market의 seed별 모델은 고정된 명세에 따라 최종 실행 중 과거 train/validation 자료로 적합했다. 최종 결과를 본 뒤 알고리즘이나 승격 기준을 변경하지 않았다.

다섯 프로젝트 모두 구현과 독립 검증을 마쳤다. 어느 프로젝트도 사전에 정한 모든 승격 조건을 통과하지 못했으므로 기존 기본값을 유지한다. Device와 Signal은 일부 조건에서 비용 또는 J가 조금 줄었지만 필요한 실용적 개선과 harm 조건을 모두 만족하지 못했다. Market의 개발 domain 개선은 새 외부 가구에서 재현되지 않았다. Physical의 주 비교는 두 계약 모두 악화됐다. Twin은 외부 평균 score를 줄였지만 상단 꼬리 penalty가 허용치 이상 증가했다.

구현 완료, 정보 경계와 비용 검증 통과, 성능 승격은 서로 다른 판정이다. 미래 정보 차단이나 물리 제약 검사를 통과했더라도 사전 성능 기준을 충족하지 못하면 기존 기본값을 유지한다. 이 보고서의 근거는 각 프로젝트에 저장한 원시 결과, 실행 영수증, 독립 통계와 source lock이다. 정확한 근거 위치는 마지막 절에 정리했다.

## 2. 브랜치, 계획과 보존한 기준선

| 프로젝트 | 브랜치 | 작업 계획 | 기본 비교 기준선 |
|---|---|---|---|
| DeviceGuard-Sense | v14/device | plans/v14-device-mpv.md | v12 anchor-monitor-horizon |
| MarketForge-QTR-Energy | v14/market | plans/v14-market-residual-hedge.md | v11_input, raw residual endpoint |
| SignalForge-QX-Acquire | v14/signal | plans/v14-signal-voi.md | v12 complete-plan |
| PhysicalTwin-Audit | v14/physical | plans/v14-physical-hierarchical-path.md | v12 fixed Gray7 singleton |
| TwinResolve-Interval | v14/twin | plans/v14-twin-delayed-aggregation.md | latent_direct |

공통 보고와 검증은 `v14/integration`에 모았다. 사용자의 Windows 저장소는 `E:\Project11\energy-v14`이고 프로젝트 작업 트리는 `E:\Project11\energy-v14-worktrees\<project>`이다. 기존 main의 시작점은 `3bd8ca485292fda1daab077e08d27c211c8ae285`였다. 계산 환경의 별도 snapshot 시작점 `e30d52e`와 Windows의 기존 Git 이력은 구분해 기록한다. 두 환경의 commit 번호가 다르더라도 과학 코드와 잠금 파일의 SHA-256으로 같은 내용을 확인한다.

역사 소스와 증거 762개를 시작 시점, 프로젝트 검증과 통합 검증에서 다시 확인했다. `baseline/`과 `evidence/`의 파일을 수정하지 않았다. 실제 상속 구현은 v12 및 필요한 v11 이하의 코드다. 다른 금융, ETF, ACN, fraud 등의 이름이 비슷한 저장소를 기준선으로 대체하지 않았다. [C1, C2]

v13의 보고서, 비교표, 검증표와 배포 manifest는 있지만 원래 실행 소스와 원시 결과 ZIP은 확보되지 않았다. 해당 ZIP의 식별값은 크기 499,332,561 bytes, SHA-256 `cfede5d7be4969421df491898d5601574a3d47685592e0fea08c8bceb54654d2`이다. 정확한 v13 replay는 계속 NOT VERIFIED이다. 독립적으로 만든 경계 감시나 cellwise 진단군을 원본 v13으로 표기하지 않았다. 현재 v14은 실행 가능한 실제 v12 계보 위에서 각 프로젝트에 명시한 기존 endpoint와 비교했다. [C3]

## 3. 평가 설계와 판정 원칙

| 구분 | 프로젝트별 seed 수 | 용도 |
|---|---:|---|
| Development | 8 | 지정한 후보 설정의 학습과 개발 |
| Selection | 8 | 프로젝트 계획에 따른 선택 또는 고정 선택의 확인 |
| Final | 16 | 잠금 후 한 번 수행하는 최종 평가 |

전체 registry의 160개 seed는 프로젝트와 단계 사이에서 중복되지 않는다. 별도 calibration은 각 계획의 지정 seed를 사용했다. 계약 검사나 smoke에서 development seed를 재사용한 경우는 구현 검증으로만 기록하며 독립 표본 수를 늘리지 않는다. 기존 seed의 보완 대조군 실행도 새로운 독립 표본에 포함하지 않는다. [C4]

통계 단위는 먼저 내부 조건을 평균한 seed다. Device의 가구별 의사결정, Signal의 열 가지 operator/world 조합, Physical의 mechanism·shift·noise 조합, Market과 Twin의 시계열 origin을 독립 seed로 세지 않는다. 특히 외부 평가의 가구 수는 2이며 16개 seed가 16개 가구를 뜻하지 않는다.

각 주 비교에는 candidate와 reference의 seed별 값, 차이, pointwise 95% 신뢰구간, 양측 paired t 검정, 정확한 양측 sign 검정, 승·동률·패와 사전 family의 Holm 보정을 저장했다. 여러 프로젝트의 서로 다른 손실을 하나의 성능 점수로 합치지 않았다. Physical과 Twin은 지정된 실용적 개선 폭에 대한 family 보정 상한도 별도로 판정한다. 통계적으로 유의하다는 사실만으로 실용적 승격을 결정하지 않는다. [C5]

## 4. DeviceGuard-Sense

### 구현한 선택 규칙

감시 label이 이후 구매 결정을 바꿀 수 있는 가치를 계산하는 Bayesian Monitor-to-Policy Value를 추가했다. 상태별 acquisition gain과 source-model base score의 비율을 Gaussian posterior로 관리한다. 초기 posterior에는 구매한 audit의 가구별 집계값을 사용하고, 이후에는 실제 구매했고 현재 시각보다 먼저 성숙한 monitor label만 넣는다.

감시의 가치는 gate를 넘을 확률, gate를 넘었을 때 남은 의사결정에서 얻을 조건부 이익, 추가 query와 label 비용으로 나누어 저장한다. point, posterior lower-bound, v12 fallback을 포함한 safe 변형을 비교했다. Safe는 최소 16개 성숙 행과 서로 다른 가구 8곳의 지지가 있는 상태에서만 v12 구매 gate를 바꾼다. 원래 닫힌 audit state를 새 정책이 임의로 다시 열지 않는다.

개발 후보는 process variance rate 0과 0.01뿐이었다. 개발 결과에 따른 고정 선택은 0.01이며 선택·최종 결과로 변경하지 않았다. 원래의 36,864 deployment decision, budget 0.5, price 0.02, 32개 고정 audit 가구와 strict maturity 규칙을 유지했다. J는 원래 MSE와 실제 새 구매 비용의 결합이다. 원래 estimand에 없는 launch opportunity cost를 에너지 절감이나 추가 비용으로 새로 계산하지 않았다. [D1, D2]

### 최종 결과

| 항목 | 결과 |
|---|---:|
| MPV-safe J | 0.5457424728 |
| v12 J | 0.5458119595 |
| Candidate minus reference | -0.0000694867 |
| 상대 개선 | 0.0127309% |
| Pointwise 95% CI | [-0.0001557805, 0.0000168071] |
| 주 family Holm p | 0.1066777 |
| 승 / 동률 / 패 | 12 / 0 / 4 |

요구한 0.5% 개선과 Holm p < 0.05를 모두 충족하지 못했다. AR1과 seasonal의 1% harm 기준은 통과했지만, after-current-audit shift에서 no-query 대비 J 증가가 10.68284%로 0.5% 허용치를 넘었다. 감시가 안전하게 정보를 사용한다는 검사 결과가 감사 이후 분포 변화에 대한 성능 보호를 뜻하지 않는다는 점이 이 결과에서 드러난다. 기존 v12 horizon 정책을 유지한다. [D3]

계약 검사 8개와 원래 v12 runner와의 15개 조건 동등성 검사를 통과했다. 동등성 검사의 구매 결정 hash는 같고 숫자 차이의 최댓값은 약 1.11e-16이었다. 실제 비용은 upfront audit, deployment, 추가 monitor query, 중복을 제거한 monitor label로 대조했다. [D4]

## 5. MarketForge-QTR-Energy

### 구현한 선택 규칙

legacy, v11 input, raw residual endpoint, 짧은 최근 보정을 포함하는 작은 expert 집합을 만들었다. 각 forecast의 native MAE가 실제 도착한 뒤 exponential weighting 또는 fixed share로 weight를 갱신한다. 별도의 pooled 후보는 상태별 weight를 global weight에 partial pooling한다. 최종 선택된 exponential_eta0.1은 state pooling을 사용하지 않는다. 모든 해당 집계기는 legacy prior와 최소 legacy weight 0.2를 유지하며 최근 보정 역시 이미 성숙한 오차만 사용한다.

학습률 0.02와 0.1의 고정 후보를 비교했고 사전 harm-first 선택 규칙은 `exponential_eta0.1`을 선택했다. v11, legacy, raw residual, v12 guard와 동일 입력·행·sample weight·64 iterations·3 leaves의 direct HGB를 모두 보존했다. 단일 direct HGB와 residual HGB의 용량 일치는 전체 expert ensemble과 단일 모델의 배포 크기가 같다는 뜻은 아니다. 전체 upstream, 개별 HGB와 aggregation runtime을 따로 기록했다. [M1]

### 개발 성능과 새 가구 성능

기존 Tetouan 세 zone의 선택 단계에서 MAE는 v11 input보다 16.5684%, raw residual보다 16.8165% 낮았다. 이 값은 이미 노출된 개발 domain의 진단이다. 새로운 가구에서 그 개선이 유지되는지는 별도 최종 평가로 판정했다.

새 외부 가구 두 곳을 평균한 seed별 최종 결과는 다음과 같다. 단위는 다음 한 시간 grid-import 에너지의 kWh이다.

유효한 최종 관측은 residential5에서 2018-09-06 12:00 UTC까지, residential6에서 2018-04-08 22:00 UTC까지다. 2018 test라는 이름은 연도 구간을 뜻하며 두 가구 모두 1년 전체가 관측됐다는 뜻은 아니다. [M2]

| 비교 기준 | 후보 MAE | 기준 MAE | 상대 변화, 양수는 악화 | 차이 95% CI | Holm p | 승 / 동률 / 패 |
|---|---:|---:|---:|---|---:|---|
| v11_input | 0.1188826256 | 0.1187598988 | +0.103340% | [-0.0000429225, 0.0002883760] | 0.1351530 | 4 / 0 / 12 |
| Raw residual | 0.1188826256 | 0.1183609831 | +0.440722% | [0.0003402274, 0.0007030577] | 0.0000385989 | 1 / 0 / 15 |

v11 대비 0.5% 개선, raw residual 대비 0.1% 이하 harm, 두 주 비교의 Holm 기준, domain/state harm 기준을 통과하지 못했다. 최악의 사전 domain/state harm은 1.47914%로 1% 한도를 넘었다. Raw residual과의 유의한 차이는 후보에 불리한 방향이다. 개발의 큰 개선을 새 가구에 대한 성공으로 해석할 수 없으며 v11 input 기본값을 유지한다. 최종 결과를 보고 다른 후보로 바꾸지 않았다. [M2]

21개 계약 검사, 32개 최종 seed/site case, 797,856개 maturity-update 사건의 독립 대조를 통과했다. 원 CSV에서 직접 재계산한 2018 target은 저장된 target과 정확히 일치했다. 이 검사는 모델 성능 개선과 별개의 정보·단위·출처 검증이다. [M3]

## 6. SignalForge-QX-Acquire

### 구현한 계획기

원래 paid PrefixProvider 위에 후보별 정보 획득 가치를 계산하는 유한 계획기를 추가했다. 역사 development trajectory와 새 development seed로부터 경험적 world belief를 만들고, 현재 관측된 후보 rank, certificate upper, audit fraction, fitting dependence와 incumbent 상태로 32개의 가까운 trajectory를 찾는다. 서로 다른 학습 seed 8개와 개발 자료에서 정한 거리 지지가 필요하다. Scenario 이름, 현재의 latent true risk, 구매하지 않은 미래 prefix는 runtime 입력이 아니다.

원래 두 단계 complete-plan 구조에서 stop, direct 128, direct 512, 32개 probe 후의 continuation을 열거한다. 기대비용과 upper-tail CVaR 0.8을 비교하며, 예측 이익이나 지지가 없는 지점에서는 실제 v12 continuation으로 복귀한다. 모든 원래 후보와 certificate delta 배분을 유지했다. fixed 후보의 fitting gain은 0이며, 이미 인증된 후보 선택과 새 인증이 허용한 선택의 가치를 별도로 기록한다. 이 분해는 운영상 정의이며 유일한 인과적 분해를 증명한 것은 아니다.

대기 중에는 이미 인증된 immutable forecast를 서비스한다. Label 512개를 한 번에 주문한 경로에 fictitious 중간 batch나 중간 서비스를 추가하지 않는다. 선택 결과는 delay 0에서 CVaR, delay 24와 96에서 기대비용 방식이었고 모두 최종 전에 고정했다. [S1]

### 최종 결과와 실제 행동 변화

| Delay | Safe J | v12 J | 차이 | Pointwise 95% CI | Holm p | 승 / 동률 / 패 |
|---|---:|---:|---:|---|---:|---|
| 0 | 1.0909607092 | 1.0917224280 | -0.0007617188 | [-0.0014332384, -0.0000901991] | 0.0310999 | 9 / 7 / 0 |
| 24 | 1.0996591092 | 1.1012088736 | -0.0015497644 | [-0.0041101708, 0.0010106421] | 0.2165422 | 12 / 0 / 4 |
| 96 | 1.1188359625 | 1.1196367438 | -0.0008007813 | [-0.0012716468, -0.0003299157] | 0.0049903 | 9 / 7 / 0 |

Delay 0과 96의 차이는 지정 family에서 통계적으로 검출되지만, 둘 다 필요한 절대 J 개선 0.01에 미치지 못한다. Delay 0의 평균 label 요청은 313.2에서 305.4로, delay 96에서는 432.8에서 424.6으로 감소했고 두 delay의 평균 terminal risk는 기준선과 같았다. 이 두 조건의 이익은 주로 불필요한 label 비용 감소로 나타났다.

Delay 24에서는 label 요청이 351.0에서 380.6으로 늘었지만 평균 terminal risk와 waiting loss가 줄었다. 그러나 seed별 불확실성이 커 주 비교의 Holm 기준을 통과하지 못했다. 최대 operator/world 평균 J harm은 0.00730221로 0.02 한도 안이지만, weak prior shift의 wrong-early-stop 감소 기준과 stable/full-law J 보존 기준은 모두 충족하지 못했다. 전역 또는 조건부 승격을 선언하지 않고 v12를 유지한다. [S2]

9개 계약 검사를 통과했다. 최종에는 15개 방법을 모두 유지해 7,200개 metric row와 6,720개 acquisition/service trace를 저장했다. 고정 supervised arm에는 원래 risk certificate가 없으며, risk와 baseline risk의 차이를 별도로 해석해야 한다. [S3]

## 7. PhysicalTwin-Audit

### 구현한 사전 audit 경로

Gray4와 Gray7 사이의 convex complexity path를 만들고 development mechanism·shift 집단 사이에서 weight를 partial pooling했다. 실제 실행에서는 잠재 mechanism이나 shift 이름을 주지 않는다. 관측한 평균 온도와 이미 적합한 Gray7의 계수 두 개로 development registry에 대한 soft routing을 한다. Leave-one-development-seed weight가 불안정하거나 관측이 지지 범위를 벗어나면 정확한 Gray7로 복귀한다.

모든 후보, routing과 weight를 audit response보다 먼저 잠근다. Audit은 잠긴 singleton 경로의 배포 강도 lambda만 선택한다. IID는 fitting 108쌍과 audit 36쌍, correlated 계약은 fitting 72쌍과 audit 72쌍으로 둘 다 총 144쌍이다. Nominal alpha 0.025, 원래 자유도와 t critical, 물리 anchor와 efficiency 제약을 유지했다. 별도의 offline development supervision과 calibration을 이 144쌍의 온라인 예산에 숨기지 않았다. [P1]

### 최종 결과

| 계약 | Safe MAE, kWh | Gray7 MAE, kWh | 상대 변화, 양수는 악화 | 차이 95% CI, kWh | Holm p | 승 / 동률 / 패 |
|---|---:|---:|---:|---|---:|---|
| IID | 0.0283082232 | 0.0276753180 | +2.286894% | [0.0003992748, 0.0008665357] | 0.0000734245 | 0 / 0 / 16 |
| Correlated | 0.0269434719 | 0.0264666834 | +1.801466% | [0.0000798165, 0.0008737604] | 0.0217618 | 4 / 0 / 12 |

두 계약 모두 1% 개선 기준을 충족하지 못했고 평균적으로 더 나빴다. 통계적 유의성은 개선 방향이 아니라 악화 방향에서 관측됐다. v12 fixed Gray7 singleton을 유지한다. [P2]

Alpha 0.025의 audit certificate 대상은 고정된 12점 menu의 weighted MSE다. 위 표의 연속 test 분포 MAE는 별도 성능 지표이며 해당 certificate가 직접 보장하는 손실이 아니다. [P1]

15개 계약 검사가 통과했고 최종 26,880개 평가 행의 예산, 구매 중복, audit 사전 잠금과 물리 제약을 확인했다. 모든 실행 가능한 원래 v12 대조군과 unchecked 모델도 남겼다. 누락됐던 일부 개발 대조군을 기존 seed에서 보완한 실행은 독립 n을 늘리지 않는다.

별도 calibration은 noise mode당 독립 20,000회이며 near-zero/adversarial 조건의 필수 비교 60개를 검증했다. Family 보정 excess-harm 상한 최댓값 0.001366419는 사전 허용치 0.005 안이었다. 이 결과는 고정된 교정 도형에 대한 것이며 연속 공간 전체나 하드웨어 안전에 대한 증명이 아니다.

최종 harmful-adoption 기록은 7개였다. 하나의 공유 heteroscedastic 조건에서 여러 방법에 나타난 기록이며 safe와 v12가 모두 포함된다. 해당 7개에서 confidence event는 모두 실패했다. Covered-event harm 0을 모든 조건의 harmful-adoption 확률 0으로 바꾸어 말하지 않는다. [P3]

## 8. TwinResolve-Interval

### 구현과 정보 시점

Latent direct, v12 common correction, lower-only, upper-only의 고정 expert 네 개를 결합한다. 초기 prior는 [0.7, 0.1, 0.1, 0.1]이고 매 시점 최소 direct weight 0.5를 유지한다. 후보는 learning rate 0.03과 0.1에서의 exponential weighting, fixed share, provisional-release hint 방식이다. Unclipped update는 별도 진단군이다.

Persistent weight는 원래 issue한 interval의 최종 score가 issue+24에 성숙한 뒤에만 갱신한다. Hint 방식은 issue+2 또는 +8에 공개된 최신 provisional 관측만 사용하고, 다음 공개에 대체되거나 final maturity에 제거된다. Clipping은 weight-update loss에만 적용하고 평가에는 alpha 0.2의 원래 interval score, width, lower/upper penalty를 사용한다.

Controlled track은 원래 600 calibration, 24 warmup, 600 평가 origin을 유지한다. External track은 동일한 새 가구 두 곳의 전체 1년 8,760시간 clock을 유지한다. Missing target은 채우지 않고 score와 update에서 제외하며 시간축을 압축하지 않는다. Target-derived feature는 24시간 이상 지난 정보만 사용한다. 선택값은 EW eta 0.1이다. 개발 단계에서 모든 gate를 통과한 후보가 없었으므로 진단용 사전 선택으로 기록하고 direct 기본값을 유지한 채 최종 평가했다. [T1]

### 최종 결과

| Track | EW eta 0.1 score | Direct score | 상대 개선 | 차이 95% CI | Holm p | 승 / 동률 / 패 |
|---|---:|---:|---:|---|---:|---|
| Controlled | 3.1361607081 | 3.1381505472 | 0.063408% | [-0.0032601784, -0.0007194998] | 0.00448847 | 14 / 0 / 2 |
| External 2018 | 0.8067422792 | 0.8338414768 | 3.249922% | [-0.0272927918, -0.0269056035] | 2.02662e-29 | 16 / 0 / 0 |

두 track의 주 비교는 Holm 기준을 통과했다. 그러나 controlled 개선 폭은 필요한 0.5%에 미치지 못했고, 외부 upper-tail penalty는 0.1539927726에서 0.1606176507로 4.302071% 증가해 1% 한도를 넘었다. 외부 lower-tail penalty가 19.900494% 줄었다는 사실이 상단 꼬리 악화를 상쇄하는 승격 근거는 아니다. 두 track의 평균 interval score를 하나의 수치로 합치지 않았고 latent direct 기본값을 유지한다. [T2]

외부 값은 원 단위로 되돌린 한 시간 전력량 kWh의 interval score다. Controlled 값은 지정한 simulator의 단위이므로 두 track의 절대 크기를 직접 비교하지 않는다. 첫 120 origin의 후보와 direct score는 두 track 모두 같으며, 이후 구간의 평균 score harm 검사를 통과했다. 원래 점수 공식으로 집계 metric 2,400행과 160개 stream을 독립적으로 재계산했다. 집계기 변형 8개의 ledger에 기록된 성숙 update 총 2,570,496행은 시각과 방법별 issue 중복 여부를 검증했다. 이는 방법 사이의 동일 target을 모두 중복 제거한 고유 관측 수가 아니다. Runtime 계약 검사 11개와 필수 phase가 비어 있는 경우의 verifier 검사 3개도 통과했다. [T2]

최종 offset 적합 48,960건 중 109건은 optimizer non-success를 보고했다. 모두 residential5의 기존 v12 common 보정기에서 status 2와 iteration 0으로 기록됐으며, 109건 모두 직전 계수를 그대로 유지했다. 저장된 목적함수는 모두 유한했고 zero 후보보다 작았다. 고정된 원래 규칙은 zero, 직전 계수와 유한한 optimizer 결과 중 목적함수가 가장 작은 값을 사용한다. Latent 적합 80건과 그 모든 시작점은 success를 보고했다. 이 사실을 전체 적합의 수렴 보장으로 해석하지 않는다. 비수렴이 최종 성능에 미친 정확한 영향은 UNKNOWN으로 남겼고 해당 행을 제외하거나 재실행하지 않았다. [T3]

## 9. 새 외부자료의 단위와 모집단

자료는 Open Power System Data Household Data의 2020-04-15 배포본이며 CC-BY-4.0이다. 공식 metadata와 processing notebook을 확인했다. Hourly 열은 누적 kWh이므로 양 끝점이 유효한 경우에만 차분해 한 시간 사용량을 만든다. Publisher가 보간했다고 표시한 endpoint, 결측 endpoint와 음수 reset은 제외했다. 공식 resample-last 규칙에 따라 bucket start+1시간을 native availability로 기록한다. [E1, E2]

| 입력 | SHA-256 |
|---|---|
| household_data_60min_singleindex.csv | 15956440b27465686eae2abf5895cbc3dab80f934a891bcb2f4f944428e97d60 |
| datapackage.json | 93500241f4bb19f84f2668b100f53ec531e0c7dcbfa5d8759425c1375d588670 |

성능을 보기 전에 2016 train, 2017 validation, 2018 test와 split마다 유효 origin 1,000개 이상이라는 기준을 고정했다. 사전 순서로 검사한 residential1부터 6 중 residential5와 residential6만 통과했다. 2018의 유효 target은 각각 5,962개와 2,351개다. Twin의 전체 8,760시간에서는 각각 2,798개와 6,409개가 평가 불가능한 target이며 이를 실제 관측으로 대체하지 않는다. [E3]

Market과 Twin은 같은 두 가구를 사용한다. 따라서 두 프로젝트가 각각 가구 두 곳에서 평가됐다는 사실을 서로 독립적인 외부 모집단 네 곳의 증거로 합치지 않는다. Market의 seed는 고정된 가구에서 학습의 무작위성을, Twin의 seed는 고정된 가구·predictor에서 simulated release의 무작위성을 나타낸다.

Native meter availability와 실험의 availability/release 시나리오도 구분한다. 특히 Twin의 2/8/24시간 provisional/final 공개는 모의 계약이다. 실제 서비스의 공표·수정 이력을 검증한 것이 아니며 coverage, regret, 비용 절감 또는 운영 에너지 절감의 보증을 제공하지 않는다.

## 10. 실행 환경, 검증과 수정 기록

| 항목 | 최종 과학 계산 환경 |
|---|---|
| Python | 3.12.14 |
| NumPy | 2.3.5 |
| SciPy | 1.17.0 |
| pandas | 2.2.3 |
| scikit-learn | 1.8.0 |
| joblib | 1.5.3 |
| threadpoolctl | 3.6.0 |
| BLAS/OpenMP 설정 | 단일 thread |

Windows 기존 환경은 Python 3.11.9이며 여섯 과학 패키지 버전은 같다. Windows 검사나 새 경로에서의 통계 재계산은 이식성과 전달 검증이며, 별도의 최종 독립 표본이 아니다. 원래 최종 실행의 환경을 Windows에서 실행한 것처럼 바꾸어 기록하지 않았다.

최종 전에 발견해 고친 문제는 기록을 남겼다. Signal 검사 import가 역사 폴더의 동명 run.py를 읽던 문제는 명시적 module loader로 고쳤다. Physical의 원래 진단 비교군 일부는 별도의 개발·선택 보완 실행으로 복원했고 주 비교 값은 바뀌지 않았다. Twin verifier는 필수 phase에 관측이 없는 경우를 평균에서 누락하지 않고 NOT VERIFIED, null metric과 실패 gate로 처리하도록 보완했다. 이 수정은 사전 합성 검사로 검증했고 최종 결과를 보지 않고 적용했다.

Windows 전달 시 자동 LF→CRLF 변환이 과학 잠금의 해시를 깨뜨리는 문제도 발견했다. 기준선 파일을 바꾸지 않고 v14 소스·결과, 계획, config와 실험 계약의 바이트를 보존하는 Git attribute를 추가했다. 전달본은 과학 소스의 원래 Git blob과 SHA-256을 대조했다. 이 변경은 알고리즘, seed, 모델, threshold나 통계를 바꾸지 않는다.

프로젝트 runtime이나 verifier를 import하지 않는 별도 통합 검증기가 저장된 seed/cell 손실에서 주 비교 18개와 Holm family 7개를 재계산했다. 기준선 762개, 중복 없는 registry seed 160개, source/parameter lock, 최종 receipt, 전체 artifact manifest와 seed/site identity를 대조했다. 입력 파일 2,814개의 고유 hash를 확인했고 모든 주 비교의 n=16, 평균, 신뢰구간, t 검정, sign 검정과 Holm 값이 저장 결과와 일치했다. 검증 중 기존 입력은 바뀌지 않았고 과학 실험을 다시 실행하지 않았다. 판정은 PASS다. 이 검증기의 범위는 주 통계와 파일·표본 일치이며, 시각·비용·물리 제약과 세부 harm gate는 각 프로젝트의 독립 검증 결과가 근거다. [I1]

Windows에서도 Device 8개, Market 21개, Signal 9개, Physical 15개, Twin 14개로 총 67개 계약 검사를 통과했다. 각 작업 트리의 검사 전후 Git 상태와 모든 추적 파일 바이트가 같고, 기준선 762개 해시가 전후 모두 일치했다. Signal은 테스트 모듈을 import해 잠긴 TESTS.json을 덮어쓰지 않았고 Physical의 테스트 출력은 별도의 임시 폴더로 보냈다. 다섯 브랜치를 원래 저장소의 v14/integration에 합쳤으며 main은 원래 3bd8ca4 커밋에 보존했다. [I2, I3]

첫 Windows 검사 시도는 드라이브에 소유권 정보가 없어 Git discovery 단계에서 멈췄다. 해당 시도에서는 계약 검사나 파일 변경이 일어나지 않았다. 검사러너는 각 명령에 명시한 작업 폴더에만 Git trust를 적용하도록 보완했고 전역 Git 설정은 바꾸지 않았다. 이후 위 67개 검사를 실제 Windows에서 완료했다. 최종 문서 검토에서는 Market handoff의 “Read-only reconstruction”이라는 설명을 바로잡았다. 해당 verifier는 파생 audit 표를 쓰므로 별도 재현 복사본에서 실행하도록 명시했으며 수정 전후 문구도 보존했다. 과학 소스, 잠금 파일과 원시 결과는 이 문서 수정으로 바뀌지 않았다. [I4]

## 11. 전달물과 재현

브랜치별 소스, 계획, source/model/selection lock과 compact 최종 증거를 Windows 작업 트리에 전달했다. 전체 원시 예측, paid-query ledger, 모델, per-step trace와 seed checkpoint는 내려받을 수 있는 별도 결과 아카이브에 보존했다. 파일별 hash와 아카이브의 크기·SHA-256·정확한 commit 대응은 최종 delivery manifest에 있다. 작업 트리의 compact 증거와 전체 원시 아카이브를 혼동하지 않는다.

최종 실행 receipt는 재실행을 차단한다. 검증용 재계산은 원래 실험을 다시 수행하지 않고 저장한 seed별 결과를 읽는다. 전체 원시 아카이브를 함께 푼 별도 재현 폴더에서 다음을 사용할 수 있다.

```bash
python3 -B start.py --check
python3 -B scripts/verify_v14_integrated.py
```

프로젝트의 정확한 명령과 범위는 각 HANDOFF에 있다. 과학 재실행이 필요하면 기존 final receipt나 lock을 지우지 않고 별도의 명시적인 reproduction 복사본을 만든다. 동일 seed의 재실행을 새로운 n으로 추가하지 않는다. 특히 Signal의 직접 테스트 스크립트는 timestamp가 포함된 TESTS.json을 쓰므로 잠긴 전달물 위에서 그 파일을 덮어쓰지 않는다.

## 12. 근거 목록

아래 경로는 전달한 `energy-v14` 폴더를 기준으로 한다. 프로젝트별 JSON과 CSV에는 표의 반올림 전 값, seed별 쌍, 검정 결과와 실패 gate가 있다.

| ID | 근거 |
|---|---|
| C1 | plans/00_repository_audit.md |
| C2 | config/frozen_files.json, docs/PROJECT_LINEAGE.md |
| C3 | config/source_archives.json, evidence/v13/energy_methods_v13_delivery_manifest.json |
| C4 | config/v14_seed_registry.json |
| C5 | docs/EXPERIMENT_CONTRACT.md 및 각 프로젝트 사전 계획 |
| D1 | plans/v14-device-mpv.md, v14/device/methods.py |
| D2 | artifacts/v14/device/protocol_lock.json, artifacts/v14/device/selected_parameters.json |
| D3 | artifacts/v14/device/final/independent_verification.json, artifacts/v14/device/final/comparisons.csv, artifacts/v14/device/final/per_seed.csv |
| D4 | artifacts/v14/device/reference_equivalence.json, artifacts/v14/device/prelock_tests.txt |
| M1 | plans/v14-market-residual-hedge.md, v14/market/pre_final_lock.json |
| M2 | artifacts/v14/market/selection/independent_verification.json, artifacts/v14/market/final/independent_verification.json, v14/market/FINAL_SUMMARY.json |
| M3 | artifacts/v14/market/final/integrity_cases.csv 및 case별 diagnostics.json, predictions.npz |
| S1 | plans/v14-signal-voi.md, v14/signal/LOCK.json |
| S2 | artifacts/v14/signal/final/independent_verification.json, artifacts/v14/signal/final/per_seed.csv, artifacts/v14/signal/final/cell_harms.csv |
| S3 | artifacts/v14/signal/TESTS.json, artifacts/v14/signal/final/traces.json.gz, artifacts/v14/signal/final/audit_rows.csv |
| P1 | plans/v14-physical-hierarchical-path.md, v14/physical/PHYSICAL_CONSTRAINTS.md |
| P2 | artifacts/v14/physical/final/primary_comparisons.csv, artifacts/v14/physical/final/primary_per_seed.csv |
| P3 | artifacts/v14/physical/final/INDEPENDENT_VERIFICATION.json, artifacts/v14/physical/calibration/independent_harm_comparisons.csv |
| T1 | plans/v14-twin-delayed-aggregation.md, artifacts/v14/twin/protocol_lock.json |
| T2 | artifacts/v14/twin/final/independent_verification.json, artifacts/v14/twin/final/comparisons.csv, artifacts/v14/twin/final/harm_checks.csv |
| T3 | artifacts/v14/twin/FINAL_OPTIMIZER_DIAGNOSTIC.json, artifacts/v14/twin/FINAL_OPTIMIZER_FAILURE_ROWS.csv |
| E1 | [OPSD 공식 배포본](https://data.open-power-system-data.org/household_data/2020-04-15/) |
| E2 | [공식 metadata](https://data.open-power-system-data.org/household_data/2020-04-15/datapackage.json), [공식 처리 코드](https://github.com/isc-konstanz/household_data/blob/2020-04-15/processing.ipynb) |
| E3 | v14/market/external_eligibility.json, artifacts/v14/twin/INDEPENDENT_EXTERNAL_TARGET_RECONSTRUCTION.json |
| I1 | artifacts/v14/integration/INTEGRATED_VERIFICATION.json, artifacts/v14/integration/primary_comparisons.csv |
| I2 | artifacts/v14/integration/windows_portability/WINDOWS_PORTABILITY_VERIFICATION.json |
| I3 | artifacts/v14/integration/WINDOWS_BRANCH_INTEGRATION.json |
| I4 | artifacts/v14/integration/PORTABILITY_RUNNER_CORRECTION.json, v14/market/DOC_CORRECTION.md |
