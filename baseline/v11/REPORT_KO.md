# ENERGY 프로젝트 v11 개선 구현·실험·검증 보고서

작성일: 2026-11-27, America/New_York 기준.

## 1. 완료한 일과 채택 판단

DeviceGuard, MarketForge, SignalForge, PhysicalTwin, TwinResolve의 개선안을 모두 구현하고, 개발 선택과 최종 평가를 분리해 실행했다. 각 프로젝트에서 새 최종 시드16개를 사용했다. 기존 코드와 결과를 보존했고, 새로운 후보가 강한 기존 방법을 이기는지 다시 확인했다.

성능 개선을 확인해 조건부 채택할 수 있는 변경은 MarketForge의 native-MAE 잔차 후보와 PhysicalTwin의 두 감사 예산 배분이다. DeviceGuard·SignalForge·TwinResolve의 새 전체 패키지는 강한 기준선을 넘지 못했으므로 기본값을 바꾸지 않는다. 일부 구성요소의 작은 개선을 전체 패키지의 우월성으로 확대하지 않았다.

| 프로젝트·조건 | 이번 후보 | 같은 실행의 기준선 | 결과 | 판단 |
| --- | ---: | ---: | --- | --- |
| DeviceGuard 주 목적 J | .552753496 | v10 gate .550425012 | +.423034% | 기존 gate 유지 |
| MarketForge MAE, kW | .312708594 | 기존 full gate .318677028 | −1.872879% | 자료·비용 조건 내 연구 후보 채택 |
| SignalForge J, delay0 | 1.090195885 | frozen v10 1.088670388 | +.140125% | 전체 패키지 교체 보류 |
| PhysicalTwin iid 감사, MAE kWh | .027817267 | 기존 joint t .029605971 | −6.041701% | target108+audit36 채택 |
| PhysicalTwin 상관 감사, MAE kWh | .028158758 | 기존 block3 .041403318 | −31.989127% | target72+audit72, block6 채택 |
| TwinResolve 외부 interval score | 2.280582946 | latent-direct 2.222629115 | +2.607445% | latent-direct 유지 |

음수 변화가 개선이다. 서로 다른 단위와 다른 문제의 값을 합쳐 총 성능 개선율을 만들지 않는다. 모든 숫자는 이번 동일 조건 대조에서 나온 값이다. 이전 버전의 다른 시드·다른 조건 평균을 현재 값과 섞어 비교하지 않았다. 근거는 PRIMARY_COMPARISONS.csv와 각 프로젝트의 results/per_seed.csv다.

이 채택 판단은 연구 코드 안의 방법 선택이다. 외부 센서, 전력 시장, 운영 API 또는 실제 배터리 하드웨어에 배포한 결과는 아니다.

## 2. 무엇을 구현했고, 무엇이 실제로 기여했는가

### DeviceGuard

예측 updater는 유지한 채 실제 paired 손실 이득을 배우는 conditional gain, 유료 적응 감사, 성숙 label만 쓰는 주기·trigger 감시를 구현했다. 초기 정보 가치는 decision boundary 주변의 미래 적용 가치와 실제 query/label 비용을 함께 고려한다. 감시 query가 기존 deployment query와 겹치면 한 번만 청구한다.

주기 감시는 적응 감사만 쓰는 후보보다 J를 .199190% 줄였다. 하지만 전체 후보는 v10 gate를 이기지 못했다. 감사 전에 분포가 바뀐 조건에서 기존 gate가 멈추던 구매를 새 조건부 점수가8/16시드에서 다시 허용했고, no-query 대비 J가1.930800% 커졌다. 감사 뒤 변화에서는 no-query보다12.485727% 나빴다. 더 유연한 모델이 항상 개선은 아니며, 기존에 유용했던 중단을 되돌리는 실패가 실제로 나타났다.

가장 중요한 범위는 전체 batch metadata 선공개다. v8부터 이 가정이 명시돼 있었고 v11도 같은 조건을 사용했다. 독립 검토에서 미래 metadata 접근이 먼저 지적됐으나 이전 잠긴 규약을 직접 확인해 사후 계약 변경이 아님을 확인했다. 미래 센서 reading과 target은 선공개가 아니다. 그 값들을 교란했을 때 구매·갱신이 성숙 전 바뀌지 않는지도 별도로 확인했다. 실제 streaming meter 환경에 대한 성공이라고 해석하지 않는다.

### MarketForge

기존 neural bank와 전체 gate를 그대로 대조군으로 남겼다. 새 후보는 먼저 동결한 early legacy의 이후 잔차에 conditional median을 맞춘다. Residual fit, router fit, final shrinkage gate를 시간상 분리해 겹치는 여섯 단계 target을 purge했다. Native MAE에 맞춘 후보를 기존 일곱 방향 밖에 추가한 것이 이번의 주요 변경이다.

개발에서 주간 lag와 더 큰 잔차 모형도 구현·비교했으나 작은 leaf3 모형이 선택됐다. 최종 선택 후보는16/16시드에서 full legacy보다 좋았고 .5% 실용 기준, fold1%와 state2% 손해 제한을 통과했다.

입력별 router는 state 상수보다 조금 나빴다. Global 상수가 더 단순하면서 평균적으로 좋았다는 탐색적 정보는 기록했지만 최종 결과를 보고 후보를 갈아 끼우지 않았다. 따라서 이번 개선을 router의 참신성으로 설명하지 않는다. 기존 후보 클래스의 한계를 잔차 모델로 넓힌 부분이 결과와 일치한다.

### SignalForge

인증된 현재 모델을 먼저 서비스하고, 다음 라벨을 기다리면서 모델 버전을 유지하는 기능을 구현했다. 구매 경로와 최종모델을 동일하게 둔 early-only 대조를 만들어 서비스 시점의 효과를 분리했다. 동시에 기존 prefix32/128/512 안에서 batch를 선택하고, 정보가 주는 후보 선택 이득과 모델 재학습 이득을 구분해 예측했다. 비용이 큰 잘못된 행동에 더 큰 개발 회귀 가중을 줬다.

Early-only의 delay0 차이는 정확히0이었다. Delay24에서는 J가 .001427, delay96에서는 .003413 낮아졌다. 이는 원래 인증의 유효 사건과 같은 서비스 계약 안에서 해석할 부분 개선이다. Batch까지 바꾼 전체 v11은 delay0의 강한 frozen-v10을 이기지 못했다.

Fixed-certified512 대비에는 평균 J차이−.010602로 기존 .01 실용 기준을 통과했다. 그러나 fixed-supervised 대비 차이는−.008738로 실용 기준 미달이었다. Delay96에서도 v10보다 좋아졌지만 fixed 대조군보다 나빴다. Weak-prior의 n32 조기 포기 감소는 평균 구매368→488과 함께 발생했고, 여러 사례가 n32를 아예 건너뛰었다. 학습된 판단이 완전히 해결됐다고 결론내리지 않는다.

### PhysicalTwin

총144쌍의 관측 예산에서 기존 source72+target36+audit36을 target108+audit36으로 재배분했다. 후보 수4개와 고정 감사 메뉴 및 기존 joint t 계산을 유지했다. 이 조건에서 MAE가6.041701% 줄었다. Source prior λ=.5도 개발에서 선택해 λ0과 비교했지만 추가 개선은 유의하지 않아 채택하지 않는다.

상관된 Gaussian 감사에서는 target72+audit72를12점×6독립 replicate vector로 구성했다. 기존3replicate의 자유도2에서6replicate의 자유도5로 바뀌었고, 전체 예산144는 유지했다. 기존 block3 대비31.989127% 개선했고 target108+audit36 block3 대비도30.714247% 개선했다. 이 변화는 fit/audit 자원 배분과 replicate 수가 함께 바뀐 패키지 효과다.

모든 후보가 유리한 기하에서 harm0만 보이는 문제를 보완하기 위해 near-zero와 adversarial 기하도 추가했다. 상관 조건에서 iid pooled joint t의 동시 사건 실패율은22.48%, near-zero에서 해로운 채택률은18.07%였다. 유효한 block6은 같은 진단에서 사건 실패율.78%, near-zero 해로운 채택률.49%였다. 인증 위반 사건과 실제 해로운 채택을 같은 지표로 부르지 않았다.

감사 없는 target72는 .023938432로, 새 joint144의 .027817267보다 여전히 낮은 MAE였다. 따라서 새 방식이 모든 비용·정확도 측면에서 우월한 것은 아니다. 고정 메뉴 MSE에 대한 감사가 필요한 조건에서의 개선이다. 연속 영역 MAE나 하드웨어 안전 보장을 얻었다고 말하지 않는다.

### TwinResolve

기존 latent 상태공간 모델과 direct quantile은 보존했다. 보정 이력은 실제 issue 당시 endpoint·scale·feature로 바꾸고, 정답이24시간 뒤 성숙한 후에만 사용했다. Native-unit pinball 목적, 강한 shrinkage, 물리 하한과 endpoint 순서 투영을 구현했다. 예전 empirical 보정과 같은 issue 이력만 사용하는 matched baseline도 만들었다.

개발에서 선택한 global .02 보정은 외부에서2.607445% 악화했다. Coverage 오차는 줄었지만 폭과 상단 miss penalty가 늘어 전체 proper score가 나빠졌다. Conditional .1 패키지는 global .02보다 낫지만 여전히 latent-direct보다 나빴다. 이 비교는 feature와 penalty를 동시에 바꾸므로 conditional feature 단독 효과로 해석하지 않는다.

처음64개 성숙 label이 쌓일 때까지0offset이므로 scored origin의 처음87개는 기본 예측과 같다. First120 guard를 보정 직후120개의 안정성 검증으로 부풀리지 않았다. Selected/global alias도 독립 성과 두 개가 아니다. Optimizer 기록10,560행 중 고유 fit은7,040개다.

## 3. 연구적 새로움의 위치

이번 버전은 선행연구에 없는 일반 정리나 최초의 acquisition/router/calibration 알고리즘을 만들었다는 주장이 아니다. 기존 아이디어를 이 프로젝트의 목적함수·비용·도착 정보·검증 단위에 맞춰 구체화했고, 강한 대조군을 보존한 비교로 어느 부분이 작동하는지 확인했다.

| 관련 선행연구 | 이미 알려진 핵심 | 이번 구현과 해석 경계 |
| --- | --- | --- |
| [Li와 Oliva2025](https://proceedings.mlr.press/v258/li25h.html) | 정보 획득비와 결정 보상의 공동 고려 | Device는 실제 updater의 paired-MSE 이득과 유료 감시를 맞췄다. 해당 RL 전체나 이론을 구현했다는 주장은 없다 |
| [Kobayashi 등2026](https://proceedings.mlr.press/v306/kobayashi26a.html) | 조건부 정보량을 사용하는 active feature acquisition | 실제 MSE 개선과 정보량은 서로 다른 목적이다. 이름이나 최신성만으로 성능을 추정하지 않았다 |
| [Ni 등2024](https://proceedings.mlr.press/v238/ni24a.html) | 여러 expert의 입력별 혼합 | Market의 router 자체는 새 개념이 아니며 이번 결과는 주로 새 잔차 방향을 지지한다 |
| [Adachi 등2024](https://proceedings.mlr.press/v238/adachi24b.html) | 비용과 속도에 따른 적응 batch 크기 | Signal은 기존 유한 인증 prefix와 동결 모델 서비스 계약을 유지했다. 최적중단 정리는 없다 |
| [Zecchin 등2025](https://proceedings.mlr.press/v267/zecchin25a.html) | e-process 기반 적응 learn-then-test | 선택·중단과 통계 유효성을 구분했다. 기존 인증의 유효 조건을 넘어 확장하지 않았다 |
| [Peherstorfer 등2016](https://dspace.mit.edu/entities/publication/f104683d-44c4-40ec-bd06-47502c5c0bfd) | 다중 충실도 모델의 비용·정확도 배분 | Physical의 supervised fit/audit 자원 배분에 해당 Monte Carlo 최적성 정리를 그대로 붙이지 않는다 |
| [Gneiting와 Raftery2007](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf) | 확률·분위수·구간 예측의 proper score | Coverage만 개선되는 실패를 interval score의 폭·양쪽 miss로 분해했다 |
| [Areces 등2025](https://proceedings.mlr.press/v267/areces25a.html) | 과거 정보와 온라인 quantile 최적화 | Twin의24지연·projection·shrinkage에 원 논문의 coverage 정리가 자동 적용되지 않는다 |

문헌의 상세 출처는 각 프로젝트 부록과 SOURCES.json에 있다. 보고서에 제시한 자체 성능 숫자는 논문의 실험 숫자가 아니라 이번 코드의 결과다.

## 4. 통계와 데이터의 한계

모든 주요 비교는 사전에 정한 조건을 시드 안에서 먼저 평균하고 n16으로 paired 분석했다. Policy row수, grid cell수, source/target 쌍수, certification 반복수를 통계 표본 n으로 더하지 않았다. 32개의 사전 contrast가 있지만 이들이32개의 서로 독립된 성과를 의미하지 않는다.

Holm 보정은 각 프로젝트가 잠근 family 안에서 했다. 전체 프로젝트32개를 한 family로 합친 전역 주장을 하지 않는다. Market와Twin은 .5% practical contrast에 양측 family-Bonferroni95 구간을 사용했다. Physical은1% contrast의 단측 family-Bonferroni95 상한과 Holm t 기준을 사용했다. Device는 사전 평균 개선·손해 한도와 Holm 기준, Signal은 절대 J개선 .01과 별도 Holm 기준이다. 서로 다른 규칙을 같은 신뢰구간 보장처럼 취급하지 않는다.

Market와Twin의 외부 데이터는 [UCI 한 가구 전력 자료](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)이며 v10의 target을 재사용했다. Market의 반복은 학습 난수, Twin의 외부 반복은 모의 release 난수에 대한 것이다. 두 해나 두 계절을 서로 다른 가구로 세지 않는다. 신규 계산 seed가 신규 미공개 데이터와 같지는 않다.

Device·Signal·Physical의 controlled 결과는 시뮬레이터 가정에 조건부다. 실제 sensing archive, 시장 운영, 하드웨어 실험을 대신하지 않는다. 비용계수 역시 실험상 계수이며 실제 금액으로 해석하지 않는다. Device의 초기 감사 대기 기회비용과 기존 public/DP 자료 획득비, Signal의 역사8192개와p0용256개 label 비용은 이번 신규 라벨 J와 별도다. 이 제외 사항을 숨긴 end-to-end 비용 우월성을 주장하지 않는다.

개발 후보를 많이 비교할수록 선택 기준 자체를 과적합할 수 있다는 문제는 [Cawley와 Talbot2010](https://www.jmlr.org/papers/v11/cawley10a.html)의 구분과 관련된다. 소스·프로토콜·선택값을 최종 전에 잠그고 실패도 보존했지만, 누적 프로젝트에서 이미 본 외부 자료를 재사용한 한계는 남는다.

## 5. 검증 범위와 최초 기록

복원한 기존v1–v10 묶음의1,437개 파일을 전후 SHA256으로 확인했다. 내용 변경이나 누락은0개이며, v11밖에 새로 생긴 프로젝트 파일도0개다. 이전 전체 작업공간의4,422개를 모두 다시 복원했다고 주장하지 않는다. 현재 보존 범위는 실제 제공된 v10 묶음이다.

| 프로젝트 | 실제 재현 범위 | 독립 검증의 핵심 |
| --- | --- | --- |
| DeviceGuard | 첫 최종seed의 생성기부터 재실행,8개 원자료CSV 바이트 일치 | 7,680행 비용·J,159,616audit기록,38,880monitor기록,미구매/미성숙정보 교란 |
| MarketForge | 첫 최종seed의 두fold,예측·모델·수치CSV 일치 | 192개예측 MAE·상태기여,기존v10과full legacy 동일성,test-label교란 불변 |
| SignalForge | 첫 최종seed 관측·audit·정책 재생,선택모형 및refit-v9 재학습 | 사전181개와최종36개,early-only의구매경로동일성,미래truth입력0 |
| PhysicalTwin | 전체16seed와모든보정 실험 재실행,30개수치파일 바이트 일치 | 감사비용·제약·joint/block통계,near-zero/adversarial 기하 |
| TwinResolve | 첫 최종seed의분포·endpoint·수치CSV 일치 | 17,920개지표재계산,24지연,실제issue,coldstart,projection gradient |

통합 검증은 프로젝트의 집계 함수를 재사용하지 않고 원시 행과 예측에서 평균·paired t·sign·신뢰구간·Holm을 다시 계산했다. 모든32primary에 대해 확인했고 비용 합도 맞았다. 상세 검사 수와범위는 INTEGRATED_VERIFICATION.json에 있다. 성공한 재현 실행을 새로운 통계 표본으로 더하지 않았다.

처음 만든 구현과 정정도 보존했다. Device의zero-prior 초안과시험fixture 누락, Signal의보고서formatter 의존성 오류, Physical의n1 진단 집계, Market의상속된MSE 문자열, Twin의비활성v10 protocol 설명이 해당한다. 실제 성능 숫자를 바꾼 사후 보정은 없다. Metadata 정정은 최초 표기와 실제 실행을 같이 남겼다. 사용자에게 잘못된 초기 성공 결론을 대신 보여줄 필요가 없도록, 실패·정정의 근거를 아래 부록에 포함했다.

## 6. 적용 상태와 남은 개발 과제

이번 배치의 적용 상태는 다음과 같이 고정한다. Market은 사전에 선택한 residual-input 후보를 해당조건의 연구 후보로 유지한다. Physical은 iid joint-t 조건에서target108+audit36, 독립Gaussian replicate-vector 조건에서target72+audit72 block6을 채택한다. Device의강한v10 gate, Signal의기존강한정책, Twin의latent-direct는 유지한다. 신규모듈·비교군·실패원본은 삭제하지 않는다.

남은 과제는 이번 결과를 재튜닝하는 작업과 구분한다. Market은 새로운 가구/기간에서 작은global residual과input router를 같은 사전조건으로 비교할 근거가 필요하다. Device는 기존stop 보호와metadata가순차도착하는실제계약을 별도로 다뤄야한다. Signal은weak-prior에서거의512개를사게된비용구조를줄여야한다. Physical은Gaussian/독립replicate가정과실제장비의불일치,감사없는72대조의비용우위를검토해야한다. Twin은서로다른운영구간에대한transfer와동일penalty feature ablation이필요하다. 이항목들을이번에이미성공한것으로기록하지않는다.

## 7. 산출물과 재현

PRIMARY_COMPARISONS.csv는32개주요비교를공통열로묶되원래metric·family·실용기준과출처경로를보존한다. 각프로젝트의원본CSV는그대로별도보관한다. INTEGRATED_VERIFICATION.json은검사결과,초기자료보존,독립review,재현범위를담는다. 코드묶음에는동결된부모의존성·원자료·전처리·v11소스·선택모형·개발및최종결과·실패기록·재현명령을포함한다. 중복재현산출물의배포범위는PACKAGE_CONTENTS.json에명시한다.

실행환경은Python3.12.14,NumPy2.3.5,SciPy1.17.0,pandas2.2.3,scikit-learn1.8.0이다. CPU만사용했고각프로세스의BLAS/OMP/MKL/NUMEXPRthread는1이다. 실행은`python3 -B`로하며기존결과디렉터리를덮어쓰지않는다. 구체명령은각프로젝트의REPRODUCE.md에있다.

이후 부록에는 프로젝트별 구현, 전체 비교표, 비용·정보 계약, 실패 진단, 재현 및 문헌 근거를 원문으로 포함한다.


# 부록 1. DeviceGuard

## DeviceGuard ENERGY v11: 비용 정렬, 적응 감사와 지연 감시의 실제 결과

정보 계약: 이 결과는 각 사례의 state, age, old reading과 fitted score를 포함한 전체 배치 metadata가 사전에 알려진 모의 배치를 대상으로 한다. 그 위에서 실제 구매한 query와 지연 성숙한 label로 허용 여부를 재평가한다. 미래 cutoff의 metadata도 아직 모르는 실제 streaming 환경을 검증한 결과가 아니다. 미래 실제 query reading과 target y는 이 선공개 범위에 포함하지 않는다. 이 가정은 v8부터 v10과 잠긴 v11 protocol의 study.counterfactual_scope에 명시돼 있다.

### 최종 판단

개발 4시드와 별도 선택 4시드 이후 conditional_adaptive_monitor를 최종 후보로 잠갔다. 새 최종 16시드에서 다섯 조건, 세 response, 두 예산과 두 가격, 여덟 정책을 실행해 7,680개 정책 행을 얻었다. 기존 v1–v10 원본은 수정하지 않았다.

기본값 승격 기준 통과 여부: False. 구현·실행 완료와 기본값 개선 성공은 구분한다. 기준 미달이면 sensitivity/no-query 및 기존 v10 gate를 유지한다.

Primary는 heterogeneous, budget=0.5, price=0.02이며, 다섯 조건을 시드 안에서 동일 가중 평균한 J다. 이전 v10의 네 조건 macro와 직접 같은 평균으로 비교하지 않는다. J는 표준화 MSE에 새 감사·deployment·감시 비용을 사례 수로 나누어 더한 값이며 실제 화폐가 아니다.

### 주결과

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

### 조건별 결과

| 조건 | none | sensitivity | v10 mean gate | 고정 conditional | 적응 conditional | 적응+주기감시 | 적응+trigger감시 |
|---|---:|---:|---:|---:|---:|---:|---:|
| after_current_audit_shift | 0.625703243 | 0.713089812 | 0.710284389 | 0.709899883 | 0.708554854 | 0.703826842 | 0.704142182 |
| ar1 | 0.534873051 | 0.491773507 | 0.493234982 | 0.493943109 | 0.496394658 | 0.495909510 | 0.495808880 |
| post_sentinel_shift | 0.631847109 | 0.715734565 | 0.632257672 | 0.643791381 | 0.644444008 | 0.644046810 | 0.644058784 |
| regime_shift | 0.563031383 | 0.563031383 | 0.563031383 | 0.563031383 | 0.563031383 | 0.563031383 | 0.563031383 |
| seasonal | 0.436540522 | 0.352917860 | 0.353316635 | 0.355183088 | 0.356858721 | 0.356952934 | 0.356818967 |

선택 후보의 안정 조건 손해율: {'ar1': 0.8410383614571693, 'seasonal': 1.1433464342976318}
현재 감사 전·후 변화의 no-query 대비 손해율: {'post_sentinel_shift': 1.9307995507675813, 'after_current_audit_shift': 12.485727011777259}

### 결과의 원인 진단

최종 이후의 탐색적 분해이며 정책 선택이나 재조정에 쓰지 않았다. post_sentinel_shift에서 기존 v10 mean gate는 16시드 모두 deployment 구매를 멈추고 MSE가 none과 같았다. 남은 평균 J 차이는 감사비 0.000410563이었다. 새 conditional_fixed와 선택한 conditional_adaptive_monitor는 각각 8/16시드에서 양의 query를 허용했다. 선택 후보의 평균 MSE 초과는 0.010676535, 전체 비용 성분은 0.001523166, 합계 J 초과는 0.012199701이었다. 더 세밀한 조건부 점수가 기존 상태 gate의 유효했던 중단을 일부 해제한 문제가 남았다.
주기감시 대 adaptive 무감시의 다섯 조건 평균 J 차이는 −0.001103229이며, MSE 차이 −0.000675033와 비용 성분 차이 −0.000428196으로 분해된다. 실제 구매 정보와 비용을 반영한 부분 개선은 있었지만 강한 v10 gate를 넘어서는 전체 개선은 확인하지 못했다. 자세한 산술과 필터는 POSTHOC_DIAGNOSTICS.json에 보존한다.

### 구현한 변경

1. 실제 손실 이득 G=2(y−f0)Δ−Δ²를 타깃으로 삼았다. Δ는 기존 fitted sensitivity updater의 변화량이며 updater 자체는 바꾸지 않았다. 구매 전에 아는 state, age, 기존 score, old reading 요약, sensitivity의 6개 특징으로 상태별 작은 ridge를 적합한다. 구매시 query 가격을 빼고, source screen도 실제 fast/stale·missing 행동집합과 맞췄다.
2. 개발 household 교차검증에서 prior=source_score, ridge=10.0를 골랐다. source-score prior는 유용했던 기존 ranking을 기본값으로 두고 실제 G의 차이를 학습한다. 초기 zero-prior의 결과와 소스는 initial_zero_prior_source와 debug_initial/development에 보존했다.
3. 고정 감사는 32가구×2상태×4calendar strata다. 적응 감사는 8가구의 64query로 시작하며 새 독립 가구 8개씩, 최대 네 strata를 선택한다. 추가 표본의 모형 기반 결정가치에서 실제 query+label 비용을 빼서 배분하고 최대 256query를 유지한다. 다음 감사 batch는 이전 label이 모두 성숙한 뒤 시작한다.
4. deployment 감시는 매 cutoff에서 무작위 metadata priority로 stale/missing query를 선택한다. query가 deployment와 겹치면 센서 비용은 한 번만, 동일 target label도 한 번만 청구한다. target+2보다 늦은 다음 cutoff에서만 label을 learner에게 준다. 미성숙·미구매 label은 쓰지 않는다.
5. 주기감시는 tick당 8query, trigger감시는 최소 2query에 metadata 변화 또는 매 6tick의 추가 sampling을 결합한다. 최대 감시 예산은 같지만 실제 비용은 다르므로 총 J에 실제 지출을 포함한다. metadata trigger만으로 risk 악화를 인증하지 않는다.
6. 성숙한 감시 자료가 16행 이상일 때 gain model을 갱신한다. 초기 감사 weight는 exp(−mature_rows/64)로 낮추며 예측 updater는 그대로 둔다. 조건명·진짜 DGP는 생성기에만 쓰고 정책에는 전달하지 않는다.

### 비용과 대기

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

### 개발·선택·최종 분리

개발 시드: [70103, 70240, 70377, 70514]. 초기 설정의 전체 실행 후, 이 개발 audit만으로 가구를 짝수/홀수로 나눈 2fold 교차검증에서 gain prediction MSE를 비교했다. 0.1/1/10 ridge와 zero/source_score prior의 여섯 조합만 비교했다. 최종 자료는 쓰지 않았다.
선택 시드: [75103, 75240, 75377, 75514]. 조건부 고정감사, 적응감사, 적응+주기감시, 적응+trigger감시 중 안정 조건 평균손해 1% 이내인 후보의 다섯 조건 J를 비교했다. 해당 후보가 없으면 최소 J를 택하되 기준 미달로 기록한다. 안정 기준 후보 존재: False.
최종 시드: [81103, 81240, 81377, 81514, 81651, 81788, 81925, 82062, 82199, 82336, 82473, 82610, 82747, 82884, 83021, 83158]. PROTOCOL_LOCK.json에 source/protocol hash를 고정한 뒤 실행했다. 시드별 초기 gain model과 audit allocation은 test cohort 생성 전에 고정했다. online model 변경은 잠긴 규칙에 따라 실제 구매·성숙한 monitor label만 사용한다. 최종 결과로 threshold, ridge, decay, 정책을 다시 바꾸지 않았다.
SE multiplier는 0으로 고정했다. ridge sandwich SE와 Gaussian EVSI는 모형 근사이며 위험 보장이 아니다. 선택적인 표본 배분·중단과 unbounded MSE에 고정 1.28SE 또는 bounded-risk monitoring 정리를 자동 적용하지 않았다.

### 검증과 한계

9개 계약 단위시험과 17개 최종 수치·장부·성숙·시간·통계 검사를 통과했다. 비용식과 J, hard cap, query deadline, 실제 G 항등식, 감사 batch의 순서, label maturity, 독립 반복 단위 및 primary 평균차·paired t를 확인했다.
첫 최종 seed를 관측 생성기부터 별도 재실행한 범위와 숫자 파일 일치 결과는 REPLAY_VERIFICATION.json에 기록했다. 이 재현은 통계 표본 수를 늘리지 않는다. 나머지 15개 seed를 별도 환경에서 독립 외부 검증한 결과는 아니다.
별도 검토자는 10개 추가 검사를 통과시켰다. 7,680행의 J·총비용·cap, 159,616개 감사 기록의 receipt·unique label·새 batch 성숙 순서와 primary 설정의 38,880개 감시 기록을 재계산했다. 9,216case 통제 실험에서 미구매 reading/y를 NaN으로 바꿔도 선택·model hash·비용이 같았고, 미래 private payload를 바꿔도 성숙 이전 선택이 같았다. 이 검토의 원본과 범위는 INDEPENDENT_REVIEW.md/.json에 있다. 비주요 예산·가격 설정은 개별 monitor 구매ID가 저장되지 않아 집계 장부 검증 범위로 제한한다.
이 실험은 synthetic household/channel의 counterfactual normal/stale/missing 상태다. 모든 batch metadata를 안다고 가정한다. policy는 실제 구매한 관측만 사용하지만 시뮬레이터는 정책간 공통 counterfactual 자료를 생성한다. 실제 외부 sensor callback 서비스에 연결한 것이 아니다.
고정감사 대 적응감사는 최대 query budget이 같지만 실제 가구 수, 실제 비용과 launch 지연이 달라진다. 이 대조는 전체 배분 시스템 비교이며 순수한 동일표본 재배열 효과가 아니다.
상태평균 대 조건부 모형 대조는 조건부 특징과 source-score prior가 함께 달라진다. 최종 대조만으로 두 요소 각각의 순수 기여를 분리하지 않는다. 감시 대조 역시 추가 정보, 비용과 남은 예산 예약이 함께 바뀌는 전체 정책 비교다.
trigger 감시가 어떤 tick에서 8개 대신 2개 query를 쓰면, 현재 구현은 절약한 query 수를 이후의 최대 감시 예약액에서 완전히 해제하지 않는다. 실제 청구와 cap은 맞지만 절감한 예산의 deployment 환원이 제한된다. 이는 trigger arm의 성능 한계이며 최종 선택된 periodic arm에는 해당하지 않는다. 잠긴 최종 규칙은 수정하지 않았다.
EVSI의 미래 적용 건수는 각 metadata stratum의 전체 eligible 건수 근사다. 실제 budget 경쟁으로 채택되는 건수까지 정확히 풀어 계산한 정책가치가 아니므로 정보가치를 과대평가할 수 있다. 실제 평가에서는 모든 지출과 미채택을 J에 반영한다.
source-score prior를 선택한 뒤 단위시험 fixture 한 곳에 base_score 필드가 빠진 오류를 확인했다. 실제 audit 자료에는 해당 필드가 있었으며 fixture만 수정했다. 원본 시험과 사유는 initial_zero_prior_source 및 EXECUTION_FAILURES.json에 보존했고 scientific 설정이나 선택 결과는 바꾸지 않았다.

### 문헌과 참신성 범위

- Kobayashi et al., Learning-To-Measure, ICML 2026: [https://proceedings.mlr.press/v306/kobayashi26a.html](https://proceedings.mlr.press/v306/kobayashi26a.html)
- Li and Oliva, Towards Cost Sensitive Decision Making, AISTATS 2025: [https://proceedings.mlr.press/v258/li25h.html](https://proceedings.mlr.press/v258/li25h.html)
- Timans et al., On Continuous Monitoring of Risk Violations under Unknown Shift, UAI 2025: [https://proceedings.mlr.press/v286/timans25a.html](https://proceedings.mlr.press/v286/timans25a.html)
active acquisition, residual calibration, value of information, sequential monitoring 자체는 기존 아이디어다. 이번 연구는 실제 updater의 loss, 비용과 label maturity를 일치시키고 구성요소별 성능을 확인한 것이다. 위 논문의 전체 알고리즘이나 이론 보장을 구현했다고 주장하지 않는다.

### 자료

results/per_seed.csv, primary_comparisons.csv, aggregate.csv, audit_queries.csv, audit_allocations.csv, receipts.csv, monitor_queries.csv, monitor_updates.csv, stream_trace.csv, model_audits.csv와 검증 JSON을 포함한다. 각 seed의 checkpoint를 별도 보존한다. 초기 원본과 수정 근거를 삭제하지 않았다.
protocol.json의 study/v10 절은 기존 생성기·비교군을 위한 설정과 과거 설명을 포함한다. 새 정책·검정군·승격 기준은 v11 절이 우선하며, RESULTS_SCHEMA.json에 해석 범위를 명시했다. 잠긴 수치와 원본은 바꾸지 않았다.


# 부록 2. MarketForge

## MarketForge v11 구현 및 평가

### 판정

개발 단계에서 선택한 median3 잔차 보정과 입력별 혼합 후보는 동결된 기존 전체 gate 기준선 대비 MAE를 1.872879% 줄였다. 새 최종 계산 시드16개에서 모두 개선했으며, 사전 .5% 실용 향상과 fold/state 손해 제한을 통과했다. 해당 자료와 비용 조건 아래 연구 후보를 채택할 수 있다. 실제 서비스에 배포한 결과는 아니다.

개선의 근거는 기존 일곱 방향을 넘어서는 native-MAE 잔차 후보다. 입력별 라우터의 독립적인 추가 이득은 확인되지 않았다. 입력 라우터는 state 상수 혼합보다 평균 .015332% 나빴고 t 검정 Holm p=.164192였다. State 혼합도 global 상수보다 .001213% 나빴다. 최종 결과를 보고 더 좋아 보이는 global arm으로 선택을 바꾸지 않았다.

### 구현과 정보 순서

원래 51,200 neural update, hidden8, 네 checkpoint, ridge 네 penalty, 일곱 방향, selector와 전체 gate를 그대로 실행했다. `legacy_full`은 기존 v10 `legacy_gate`와 독립 재학습에서 정확히 일치했다. 원래 방법의 학습량이나 정보 접근을 약하게 줄여 만든 대조군이 아니다.

새 잔차의 기준은 별도의 `legacy_early`다. 이 기준선은 select 구간까지 fit한 뒤 동결한다. 그 다음의 원래 gate 구간을 45% 잔차 fit, 30% router fit, 25% 최종 축소 gate로 나눈다. 여섯 개10분 값이 겹치는 target horizon에 맞춰 경계마다5origin을 제거한다. 각 residual label은 그보다 먼저 완성된 모델의 예측에서 나온다. 같은 모델을 동결한 chronological holdout이며 매 구간 모델을 다시 맞추는 rolling-refit OOF라고 부르지 않는다.

원래 full legacy의 gate는 전체 구간을 사용하므로 early legacy와 같지 않다. 혼합계수0은 early legacy로 돌아간다. 이를 full legacy로 돌아가는 것이라고 잘못 표시하지 않았으며 둘 다 최종 대조군으로 유지했다.

잔차 target은 실제 전력 단위의 y−early prediction이다. Conditional median을 quantile .5의 작은 histogram gradient boosting으로 학습한다. 개발 후보는 leaf3/64회, leaf7/96회, leaf7/96회와 주간 lag의 세 가지였다. Tetouan 세 zone과 개발 시드2개에서 먼저 비교했고 leaf3/64회가 선택됐다. 주간 lag는 새로운 입력으로 구현해 개발 비교를 마쳤지만 최종 후보에는 들어가지 않았다.

Global, state, input 혼합은 같은 잔차 endpoint를 쓴다. Endpoint는 먼저0이상으로 투영하며 그 이후 convex mixture는 물리 하한을 지킨다. 입력 router는 depth1인 작은 가산 tree 모형이다. 각 행에서 최적 혼합비 r=clip((y−base)/delta,0,1)를 만들고 |delta|와 availability-path 확률을 곱한 가중 median 회귀를 fit한다. 혼합비가[0,1]에 있을 때 실제 MAE와 이 가중 절대손실은 혼합비와 무관한 상수만큼 다르며, 이 항등식을 수치적으로 검증했다. 마지막 gate는 독립 시간 구간에서0/.25/.5/.75/1중 축소율을 고른다. 1.28×block SE는 휴리스틱 점수이며 위험 인증으로 해석하지 않는다.

### 주요 결과

평균은 두 rolling fold를 먼저 시드 안에서 평균한 결과다. 아래 수치의 loss 단위는 다음 한 시간 평균 유효전력 kW의 MAE다.

| candidate | reference | candidate_mean | reference_mean | relative_change_percent | ci95_low | ci95_high | p_t_holm | wins | losses | practical_confirmed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| residual_input | legacy_full | 0.312708594 | 0.318677028 | -1.87287875 | -0.00658482622 | -0.00535204248 | 8.00048446e-12 | 16 | 0 | True |
| residual_input | legacy_early | 0.312708594 | 0.318132254 | -1.70484449 | -0.005987711 | -0.00485960939 | 8.00048446e-12 | 16 | 0 | True |
| residual_input | residual_state | 0.312708594 | 0.312660656 | 0.0153321819 | -2.19182294e-05 | 0.000117793631 | 0.16419168 | 3 | 13 | False |
| residual_state | residual_global | 0.312660656 | 0.312656864 | 0.00121290945 | 1.05404859e-06 | 6.53044072e-06 | 0.0197888515 | 1 | 12 | False |

| fold | method | primary_loss |
| --- | --- | --- |
| year2009 | legacy_early | 0.323665708 |
| year2009 | legacy_full | 0.323698991 |
| year2009 | residual_full | 0.318012897 |
| year2009 | residual_global | 0.318012897 |
| year2009 | residual_input | 0.31814256 |
| year2009 | residual_state | 0.318018548 |
| year2010 | legacy_early | 0.312598801 |
| year2010 | legacy_full | 0.313655065 |
| year2010 | residual_full | 0.306843863 |
| year2010 | residual_global | 0.307300831 |
| year2010 | residual_input | 0.307274628 |
| year2010 | residual_state | 0.307302764 |

최대 fold 상대 손해는 −1.715512%, 최대 fold-state 상대 손해는 −.749075%였다. 모두 이 실험에서 개선한 방향이지만 서로 다른 가구를 반복한 근거는 아니다. Fresh/delayed/unavailable 네 경로의 확률은 .85/.05/.05/.05로 공통이며, 같은 시점의 네 경로를 독립 관측으로 세지 않는다.

### 비용과 반복 단위

기존 neural bank의 학습량은 최종32개 seed/fold에서 각각51,200updates로 유지했다. 측정된 평균 bank 실행 시간은7.072초, 잔차·router·gate·예측을 포함한 추가 후보 계산 시간은5.037초였다. 이 값은 현재 CPU 실행의 소요 시간이며 새 후보가 계산비 없이 생긴 것이라고 주장하지 않는다. 별도 운영 추론 지연 SLA를 측정한 것은 아니다.

UCI의 한 가구2009/2010자료는 v10에서 이미 평가했다. 이 버전에서 새로 만든 것은 계산 시드이며 새로운 독립 가구나 미공개 target holdout이 아니다. 따라서 작은 p값은 고정된 series에 대한 학습 seed 변동 범위의 근거다. 시계열이나 모집단 전체에 대한 일반화 확률로 해석할 수 없다. 두 해를 독립 표본으로 늘려 n32로 계산하지 않았다.

개발 Tetouan의 일부 zone에서는 상대 손해가15.7%까지 있었다. 이 개발의 이질성도 보존했다. 최종 가구에서 좋아졌다는 이유로 개발 실패를 삭제하지 않았다.

### 검증과 문서 정정

원시 예측에서192개 최종 MAE와 상태별 기여를 다시 계산했고,4개 primary contrast의 평균·paired 통계·Holm·실용구간이 일치했다. 첫 최종 시드를 두 fold 모두 별도 프로세스로 재실행해 예측·모델·수치CSV가 일치했다. 독립 검토는 target/native/Y를 대폭 교란해도 최종 선택 예측이 바뀌지 않는지 확인했다. 시간 경계와 path 가중도 일치했다.

상속된 checkpoint의 data.primary_metric에 오래된 standardized_target_MSE 문자열이 남아 있다. 실제 실행은 native MAE이며 재계산으로 확인했다. 원본을 보존하고 `METADATA_ERRATA.json`에 최초 표기와 실제 계산을 함께 기록했다. 실험 소스·선택값·최종 수치를 사후 수정하지 않았다.

### 선행연구와 기여 범위

[Ni 등, AISTATS2024](https://proceedings.mlr.press/v238/ni24a.html)은 여러 선형 expert를 router가 혼합하는 접근을 제시했다. 따라서 입력별 혼합 자체를 새 발명으로 주장하지 않는다. 여기의 구현상 차이는 기존 strong legacy를 유지한 상태에서 실제 MAE에 맞춘 잔차 방향을 시간 순서에 맞게 학습하고, 같은 endpoint로 상수/state/input 혼합을 비교한 데 있다. 결과가 지지한 부분과 지지하지 않은 부분을 분리했다.

[scikit-learn 공식 문서](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)의 quantile histogram boosting을 사용했다. 실행 버전은1.8.0이다. 표준 학습기 자체의 참신성을 주장하지 않는다. 개발 선택의 과적합 문제는 [Cawley와 Talbot2010](https://www.jmlr.org/papers/v11/cawley10a.html)의 구분에 따라 개발/최종 분리와 실패 후보 보존으로 다뤘으며, 자료를 여러 버전에서 재사용한 한계까지 없어진 것은 아니다.

수치 근거: results/per_seed.csv, state_per_seed.csv, gates.csv, checkpoints의 predictions.npz와metadata.json, primary_comparisons.csv. 검증 근거: VERIFICATION.json, INDEPENDENT_REVIEW.json. 실행 방법: REPRODUCE.md.


# 부록 3. SignalForge

## ENERGY SignalForge v11: batch 구매와 인증 모델의 조기 서비스

작성: 2026-11-27T07:57:43.051892+00:00

### 1. 판정

요청한 세 변경을 구현하고 최종 신규16시드에서 실제 관측·audit를 생성하여 평가했다. 기존 v1–v10은 읽기 전용 의존성으로 유지했다. 선택모형은 rich_split_p10_w1, n32 probe margin은 0.0이다. 사전 실용 기준은 기존과 같이 평균 J 개선0.01이며 변경하지 않았다.

두 강한 fixed512 대조군에 대한 실용 기준 동시 충족은 False, paired t Holm 동시 통과는 True, sign Holm 동시 통과는 True이다. 보수적 기본값 교체 판정은 False다. 구현 완료와 성능 개선 입증을 구분한다. 판정은 합성 연구 조건에 한정되며 실제 서비스 배포나 현실 에너지 효과를 뜻하지 않는다.

### 2. 무엇을 유지하고 바꿨는가

여덟 후보, 후보 생성법, independent betting, fixed/fitted 후보별 audit 독립성, baseline 대비 위험 기준은 유지했다. 현재 후보는 even fitting, odd audit를 사용하고, fitting에 현재 라벨을 쓰지 않는 고정 후보만 원래 정의대로 전체 prefix를 audit한다. 현재 라벨을 추가로 audit와 fitting에 중복 재사용하지 않는다.

첫 변경은 frozen v10의 구매경로를 그대로 고정한 채 이미 인증된 동결 예측기를 다음 batch가 도착할 때까지 서비스하는 early_only다. 두 번째는 다음 prefix를32,128,512 중 선택하는 batch 행동공간이다. 세 번째는 미래 선택 후보의 현재 버전으로 바꾸는 정보·선택 가치와 같은 후보의 fitting 변화를 분해하고, 실제 행동 부호를 잘못 고르면 손해가 큰 학습 사례에 더 높은 가중치를 부여하는 회귀다. 첫 분해 항을 순수 인과적 인증 가치로 부르지 않는다.

최종 primary는 cap512이며 active prefix는0,32,128,512다. 인증 오류 예산은 원래8후보×5look에 계속 나눈다. 사용하지 않은2048 look의 예산을 회수하여 인증을 느슨하게 하지 않았다. 새 임의 look나 후보를 추가하지 않았다.

### 3. 새 구매 정책과 한계

현재 prefix n에서 허용된 모든 m>n에 대해, 추가 자료 후 선택된 후보와 현재 선택 사이의 위험 차이를 예측한다. 그 후보의 현재 버전과 미래 버전 사이를 이용해 정확히 두 항으로 분해한 개발 target을 사용했다. 고정 후보의 fitting target은0이다. 라벨비는0.1×(m−n)/1024이고, 남은 horizon과 알려진 batch delay를 반영한다. Batch-only는 기다리는 동안 baseline을 사용하므로 현재 인증 후보 대비 포기한 서비스 이득을 비용에 추가한다. Combined는 현재 인증된 버전을 바로 서비스한다.

각 action은 다음 도착 prefix까지를 보는 one-step lookahead이며 도착 후 다시 계획한다. 미래 여러 행동을 정확히 적분한 Bellman 최적해는 아니다. Regret 가중은 비용을 고려한 squared-loss surrogate이며 전역 action regret 최소화 보장이 아니다. 미래 위험을 예측하는 회귀의 불확실성에 새 확률적 보장을 붙이지 않았다.

Weak/prior의 조기 포기 대응은 현재 empirical risk가 좋아 보이지만 아직 인증되지 않은 고정 후보가 있고, 가장 좋은 예측 순이득이 개발에서 정한 작은 음수 범위 안에 있는 n32에서만 다음 허용 prefix까지 한 번 탐색하는 규칙이다. 무조건128까지 구매하지 않는다. 선택 margin이0이면 probe는 개발 단계에서 채택되지 않은 것이다. Probe는 구매 판단만 바꾸며 인증되지 않은 후보를 배포하지 않는다.

### 4. 조기 서비스의 인증 계약

서비스에 사용하는 예측기는 해당 prefix에서 인증된 파라미터를 동결한다. 다음 prefix에서 같은 이름의 후보를 다시 fitting해도 이전 인증을 상속하지 않는다. 해당 버전은 원래의 새 prefix audit를 통과해야 한다. 인증된 모델 사이의 batch 경계 전역 선택이며 입력별 임의 gating을 하지 않는다. 새 prefix에서 후보가 채택되지 않으면 원래 selector대로 baseline을 사용한다. 이전 incumbent보다 단조 개선한다는 보장은 없다.

사전에 정한 모든 후보·look의 동시 사건과 고정 iid episode 계약 아래에서 서비스에 사용하는 각 인증 버전의 기대 위험은 baseline 이하이다. 이를 매 실현 경로의 누적 손실 우월성, 총비용 우월성, 비정상 스트림 보장으로 확대하지 않는다. 현재 예측보다 좋은 모든 후보를 찾는 최적성 보장도 없다.

### 5. 개발과 최종 분리

v10의64개 학습시드 경로를 재사용했고 새32개 학습시드의 관측·audit를 생성했다. 별도의 새16개 선택시드로 rich/split 모형의 penalty10/100, regret-weight0/1, probe-margin0/.002를 선택했다. 선택 기준은 cap512에서10개 셀×3개 delay의 동일 가중 평균J다. 동일한96개 학습시드로 refit-v9를 다시 학습했다. 기존 frozen v10도 강한 대조군으로 남겼다.

Base/rich feature와 total/split 응답의2×2 모형은 모두 구현했다. Factorial 대조는 선택된 penalty와 가중치를 공통으로 사용한다. 따라서 같은 hyperparameter에서 feature·분해를 비교하는 결과이며, 각 factor를 따로 최적으로 튜닝했다는 뜻은 아니다.

최종시드는83103+137i, i=0,…,15이며 개발·선택과 구분한다. 과거 protocol/config의 seed 필드와 충돌이 없는지 확인했다. Protocol/source는 개발 전에, 모형과 선택결과는 최종 관측 생성 전에 hash로 잠갔다. 최종 결과에 맞춘 재튜닝은 하지 않았다. 합성 true risk는 개발 target과 사후 평가에만 사용한다. Runtime API는 관측된 현재 prefix의 feature, 인증 선택, forecast hash만 받는다.

### 6. 사전 primary

각 seed 안의 두 operator×다섯 world를 평균하여16개 paired 비교를 만들었다. 표의 차이는 v11_combined에서 대조군을 뺀 값으로 음수가 좋다. Pointwise95% 구간은 동시 구간이 아니다. Paired t와 exact sign에 각각 Holm4를 적용한다. 실용 기준은 기존0.01이며 다른 조건의 개선으로 이 기준을 대체하지 않는다.

| reference | candidate_mean | reference_mean | difference | relative_percent | ci95_pointwise_low | ci95_pointwise_high | p_holm | sign_p_holm | wins | ties | losses | practical_mean_improvement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen_v10 | 1.0901959 | 1.0886704 | 0.0015254969 | 0.14012478 | -0.0005574155 | 0.0036084094 | 0.27872015 | 0.90899658 | 6 | 0 | 10 | False |
| refit_v9 | 1.0901959 | 1.089001 | 0.0011948573 | 0.10972049 | -0.00089152124 | 0.0032812359 | 0.27872015 | 0.90899658 | 7 | 0 | 9 | False |
| fixed_certified | 1.0901959 | 1.1007981 | -0.010602242 | -0.96314132 | -0.01243728 | -0.008767203 | 1.2127326e-08 | 0.00012207031 | 16 | 0 | 0 | True |
| fixed_supervised | 1.0901959 | 1.0989341 | -0.0087382476 | -0.79515663 | -0.012492497 | -0.0049839983 | 0.00051237063 | 0.012542725 | 14 | 0 | 2 | False |

### 7. 비용과 지연

| label_delay | method | objective | expected_log_loss | episode_average_log_loss | current_label_requests | response_batches |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | batch_only | 1.0901959 | 1.052442 | 1.052442 | 386.6 | 1.50625 |
| 0 | early_only | 1.0886704 | 1.0566001 | 1.0566001 | 328.4 | 2.38125 |
| 0 | fixed_certified | 1.1007981 | 1.0507981 | 1.0507981 | 512 | 1 |
| 0 | fixed_supervised | 1.0989341 | 1.0489341 | 1.0489341 | 512 | 1 |
| 0 | frozen_v10 | 1.0886704 | 1.0566001 | 1.0566001 | 328.4 | 2.38125 |
| 0 | information_only | 1.0944031 | 1.0670984 | 1.0670984 | 279.6 | 2.04375 |
| 0 | no_query | 1.3260074 | 1.3260074 | 1.3260074 | 0 | 0 |
| 0 | refit_v9 | 1.089001 | 1.0575752 | 1.0575752 | 321.8 | 2.30625 |
| 0 | v11_combined | 1.0901959 | 1.052442 | 1.052442 | 386.6 | 1.50625 |
| 24 | batch_only | 1.1010614 | 1.0530705 | 1.0638348 | 381.2 | 1.4875 |
| 24 | early_only | 1.1007502 | 1.0574709 | 1.0704377 | 310.4 | 2.325 |
| 24 | fixed_certified | 1.1072483 | 1.0507981 | 1.0572483 | 512 | 1 |
| 24 | fixed_supervised | 1.105428 | 1.0489341 | 1.055428 | 512 | 1 |
| 24 | frozen_v10 | 1.1021775 | 1.0574709 | 1.071865 | 310.4 | 2.325 |
| 24 | information_only | 1.1080969 | 1.06844 | 1.082257 | 264.6 | 2 |
| 24 | no_query | 1.3260074 | 1.3260074 | 1.3260074 | 0 | 0 |
| 24 | refit_v9 | 1.1034094 | 1.0594511 | 1.0742102 | 299 | 2.2375 |
| 24 | v11_combined | 1.1004635 | 1.0530065 | 1.0630025 | 383.6 | 1.49375 |
| 96 | batch_only | 1.1317297 | 1.055177 | 1.0967883 | 357.8 | 1.45625 |
| 96 | early_only | 1.1393489 | 1.0634947 | 1.1137239 | 262.4 | 2.18125 |
| 96 | fixed_certified | 1.126599 | 1.0507981 | 1.076599 | 512 | 1 |
| 96 | fixed_supervised | 1.1249098 | 1.0489341 | 1.0749098 | 512 | 1 |
| 96 | frozen_v10 | 1.1427624 | 1.0634947 | 1.1171374 | 262.4 | 2.18125 |
| 96 | information_only | 1.147075 | 1.0732156 | 1.1246336 | 229.8 | 1.9 |
| 96 | no_query | 1.3260074 | 1.3260074 | 1.3260074 | 0 | 0 |
| 96 | refit_v9 | 1.1451524 | 1.0682264 | 1.1202696 | 254.8 | 2.06875 |
| 96 | v11_combined | 1.1297201 | 1.0533141 | 1.0933725 | 372.2 | 1.49375 |

Delay24/96은 탐색적 스트레스다. 실제 에너지 관측의 release 과정을 재현한 것이 아니라 고정 iid episode의 retrospective batch-label service다. 모든 요청 라벨을 지불하고, 중간 서비스의 각 동결 버전과 기간을 합산한다. 역사 channel8192개와 prior256개는 별도 정보 자원이며 현재 episode에서 새로 구입하는 비용으로 J에 더하지 않았다. Fixed-supervised는 그 역사 정보가 필요하지 않으므로 전체 역사 구축비까지 포함한 총비용 우월성은 주장하지 않는다.

### 8. 효과를 분리한 비교

Early-only 대 frozen-v10은 같은 구매경로와 같은 최종 모델의 서비스 시점 효과다. Batch-only 대 information-only는 같은 가치모형에서 sequential prefix만 허용하는지 jump를 허용하는지의 차이다. Combined 대 batch-only는 서비스 방식이 action 선택에도 영향을 주므로 구매경로까지 같은 순수 서비스 효과로 해석하지 않는다.

| candidate | reference | delay | difference | relative_percent | p_unadjusted | sign_p | wins | ties | losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v11_combined | frozen_v10 | 0 | 0.0015254969 | 0.14012478 | 0.13936007 | 0.45449829 | 6 | 0 | 10 |
| v11_combined | refit_v9 | 0 | 0.0011948573 | 0.10972049 | 0.24105333 | 0.80361938 | 7 | 0 | 9 |
| v11_combined | fixed_certified | 0 | -0.010602242 | -0.96314132 | 3.0318316e-09 | 3.0517578e-05 | 16 | 0 | 0 |
| v11_combined | fixed_supervised | 0 | -0.0087382476 | -0.79515663 | 0.00017079021 | 0.0041809082 | 14 | 0 | 2 |
| early_only | frozen_v10 | 0 | 0 | 0 | 1 | 1 | 0 | 16 | 0 |
| batch_only | information_only | 0 | -0.0042072395 | -0.38443233 | 0.46594725 | 0.076812744 | 4 | 0 | 12 |
| v11_combined | batch_only | 0 | 0 | 0 | 1 | 1 | 0 | 16 | 0 |
| v11_combined | early_only | 0 | 0.0015254969 | 0.14012478 | 0.13936007 | 0.45449829 | 6 | 0 | 10 |
| information_only | frozen_v10 | 0 | 0.0057327364 | 0.52658146 | 0.31560994 | 0.80361938 | 9 | 0 | 7 |
| no_regret | v11_combined | 0 | 0.0062272416 | 0.57120392 | 1.7543116e-06 | 0.00051879883 | 1 | 0 | 15 |
| no_probe | v11_combined | 0 | 0 | 0 | 1 | 1 | 0 | 16 | 0 |
| v11_combined | frozen_v10 | 24 | -0.001714018 | -0.15551197 | 0.17929761 | 0.45449829 | 10 | 0 | 6 |
| v11_combined | refit_v9 | 24 | -0.0029459752 | -0.2669884 | 0.01037533 | 0.076812744 | 12 | 0 | 4 |
| v11_combined | fixed_certified | 24 | -0.0067848869 | -0.61277011 | 1.0246251e-05 | 0.00051879883 | 15 | 0 | 1 |
| v11_combined | fixed_supervised | 24 | -0.0049645803 | -0.44910931 | 0.013766796 | 0.21011353 | 11 | 0 | 5 |
| early_only | frozen_v10 | 24 | -0.0014272489 | -0.12949356 | 2.4309228e-05 | 6.1035156e-05 | 15 | 1 | 0 |
| batch_only | information_only | 24 | -0.0070355131 | -0.63491859 | 0.20352638 | 0.45449829 | 10 | 0 | 6 |
| v11_combined | batch_only | 24 | -0.00059790959 | -0.054303022 | 0.043336897 | 0.0390625 | 8 | 7 | 1 |
| v11_combined | early_only | 24 | -0.00028676908 | -0.026052148 | 0.823893 | 0.45449829 | 6 | 0 | 10 |
| information_only | frozen_v10 | 24 | 0.0059194048 | 0.53706457 | 0.27164782 | 0.21011353 | 11 | 0 | 5 |
| no_regret | v11_combined | 24 | 0.0021755119 | 0.19769052 | 0.073214183 | 0.076812744 | 4 | 0 | 12 |
| no_probe | v11_combined | 24 | 0 | 0 | 1 | 1 | 0 | 16 | 0 |
| v11_combined | frozen_v10 | 96 | -0.013042267 | -1.141293 | 2.2182578e-07 | 0.00051879883 | 15 | 0 | 1 |
| v11_combined | refit_v9 | 96 | -0.015432283 | -1.3476183 | 3.4229287e-08 | 3.0517578e-05 | 16 | 0 | 0 |
| v11_combined | fixed_certified | 96 | 0.0031211298 | 0.27703999 | 0.082277317 | 0.45449829 | 6 | 0 | 10 |
| v11_combined | fixed_supervised | 96 | 0.0048103743 | 0.42762313 | 0.041220055 | 0.21011353 | 5 | 0 | 11 |
| early_only | frozen_v10 | 96 | -0.003413457 | -0.29870225 | 0.00072351821 | 0.00048828125 | 12 | 4 | 0 |
| batch_only | information_only | 96 | -0.015345237 | -1.3377711 | 0.0020799193 | 0.00051879883 | 15 | 0 | 1 |
| v11_combined | batch_only | 96 | -0.0020095932 | -0.1775683 | 0.028068806 | 0.109375 | 8 | 6 | 2 |
| v11_combined | early_only | 96 | -0.0096288097 | -0.84511508 | 9.8669728e-06 | 0.00051879883 | 15 | 0 | 1 |
| information_only | frozen_v10 | 96 | 0.0043125637 | 0.37738061 | 0.31047445 | 0.45449829 | 10 | 0 | 6 |
| no_regret | v11_combined | 96 | -0.0079648798 | -0.70503123 | 0.00022901004 | 0.021270752 | 13 | 0 | 3 |
| no_probe | v11_combined | 96 | 0 | 0 | 1 | 1 | 0 | 16 | 0 |

#### Feature와 응답 분해의2×2

| candidate | reference | delay | difference | relative_percent | p_unadjusted | sign_p | wins | ties | losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| factor_rich_split | factor_rich_total | 0 | -0.00055954683 | -0.051299018 | 0.39533872 | 1 | 5 | 5 | 6 |
| factor_base_split | factor_base_total | 0 | 0 | 0 | 1 | 1 | 0 | 16 | 0 |
| factor_rich_split | factor_base_split | 0 | -0.0014918674 | -0.13665697 | 0.050497677 | 0.11846924 | 11 | 1 | 4 |
| factor_rich_total | factor_base_total | 0 | -0.00093232052 | -0.085401757 | 0.26241849 | 0.45449829 | 10 | 0 | 6 |
| factor_rich_split | factor_rich_total | 24 | 0.00010781372 | 0.0097980792 | 0.83583394 | 0.34375 | 3 | 6 | 7 |
| factor_base_split | factor_base_total | 24 | 0 | 0 | 1 | 1 | 0 | 16 | 0 |
| factor_rich_split | factor_base_split | 24 | -0.0013759983 | -0.12488192 | 0.069114414 | 0.30175781 | 10 | 1 | 5 |
| factor_rich_total | factor_base_total | 24 | -0.001483812 | -0.1346668 | 0.037395457 | 0.45449829 | 10 | 0 | 6 |
| factor_rich_split | factor_rich_total | 96 | 4.9160948e-05 | 0.0043517935 | 0.91040209 | 1 | 6 | 5 | 5 |
| factor_base_split | factor_base_total | 96 | 0 | 0 | 1 | 1 | 0 | 16 | 0 |
| factor_rich_split | factor_base_split | 96 | -0.0019140738 | -0.16914245 | 0.04117465 | 0.0073852539 | 13 | 1 | 2 |
| factor_rich_total | factor_base_total | 96 | -0.0019632348 | -0.17348669 | 0.024529129 | 0.076812744 | 12 | 0 | 4 |

위 비교는 탐색적이다. 여러 대조 중 유리한 것만 골라 primary 성공으로 세지 않는다.

### 9. 약한 prior와 조기 종료

| method | objective | labels | final_baseline_at32 | n32_false_abandonments | denominator_seeds |
| --- | --- | --- | --- | --- | --- |
| batch_only | 1.1760124 | 488 | 0 |  | 16 |
| early_only | 1.1932207 | 368 | 4 |  | 16 |
| fixed_certified | 1.1758308 | 512 | 0 |  | 16 |
| fixed_supervised | 1.176816 | 512 | 0 |  | 16 |
| frozen_v10 | 1.1932207 | 368 | 4 | 4 | 16 |
| information_only | 1.1902496 | 324 | 2 | 2 | 16 |
| no_query | 1.2556139 | 0 | 0 |  | 16 |
| refit_v9 | 1.1846349 | 332 | 2 |  | 16 |
| v11_combined | 1.1760124 | 488 | 0 |  | 16 |

False-abandonment는 현재 행동을 모두 결정한 뒤 합성 true risk로 계산한 진단이다. 허용된 더 큰 prefix에 직접 도착해 종료했을 때 양의 순이득이 있었는데 중단한 경우다. 이 hindsight 값을 정책 입력에 전달하지 않았다. 이는 단일 다음 action에 대한 oracle이며 모든 미래 정책의 전역 최적성과는 다르다. 셀당 분모는16시드이고, trace 행을 추가 독립 표본으로 세지 않는다.

### 10. 검증과 재현

사전 검사181개와 최종 검사36개를 통과했다. 최종 정책 행은7200개, audit 행은5120개다. 비어 있지 않은 상계3840개 중 관측된 실패는0개다. 인증 정책의 최종 위험 harm 행은0개이고 서비스 harm segment는0개다. 이 반복 행들이 독립 calibration 시행이라는 뜻은 아니다.

새 최종16시드 모두 관측과 audit를 실제 생성했다. 별도 프로세스로 첫 시드83103의 관측·audit를 다시 생성하고 모든 정책 수치, 사례, trace가 일치함을 확인했다.16시드 전체를 두 번 새로 생성한 검증은 아니다. 선택모형과 refit-v9는 저장된 개발 사례로 다시 fitting하여 모형 전체의 일치를 확인했다. 실제 데이터나 제3자의 독립 검증은 아직 없다.

### 11. 선행연구와 새로움

Adaptive batch size 자체는 Adachi 등의 AISTATS2024 연구가 다룬다. 비용·사용기간에 따른 stopping 비교는 Pullar-Strecker 등의 연구가 다룬다. Time-uniform confidence sequence는 Howard 등의 기존 연구이며 모델을 audit 자료로 재학습하는 편향을 자동 해결하지 않는다. 여기서 구현한 연구 후보는 기존 유한 인증 메뉴를 유지하면서 동결 모델 서비스, batch jump, 후보의 고정/학습 구분과 비용 가중 action 판단을 결합한 것이다. 새로운 통계 정리나 선행연구 최초성을 주장하지 않는다.

- [https://proceedings.mlr.press/v238/adachi24b.html](https://proceedings.mlr.press/v238/adachi24b.html)
- [https://link.springer.com/article/10.1007/s10994-022-06253-1](https://link.springer.com/article/10.1007/s10994-022-06253-1)
- [https://arxiv.org/abs/1810.08240](https://arxiv.org/abs/1810.08240)

수치 근거는 results/policy_rows.csv, per_seed.csv, primary_comparisons.csv, exploratory_comparisons.csv, action_regret_diagnostics.csv다. 개발 선택과 raw data, 모델, source hash, verification을 함께 보존했다. REPRODUCE.md에 절차가 있다.


# 부록 4. PhysicalTwin

## PhysicalTwin v11: 동일 예산의 학습·감사 재배분 결과

### 실행과 판정

새 최종 시드 16개에서 3개 order 강도와 4개 분포 변화를 교차하고 5개 감사 잡음 조건을 평가했다. 원시 성능은 13,440행이며, 통계 단위는 조건을 먼저 평균한 시드 16개다. 실제 배터리 실험은 아니며 기존 시뮬레이터를 사용했다. v1–v10 의존 소스는 수정하지 않았다.

최종 판정은 사전 지정한 비교별로 다음과 같다. 승격은 해당 비교와 감사 계약에 한정한다.

- target108+audit36 joint t 대 기존 family joint t: 1% 실용 향상 확인.
- source prior 양수 대 동일 정보·비용의 prior0: 1% 실용 향상 미확인. 이 대조군 승리만으로 가장 강한 target108 방식보다 낫다고 주장하지 않는다.
- 상관 조건 target72+audit72 block t: 두 동일 예산 대조군 모두에 1% 실용 향상 확인.

### 사전 지정한 주요 결과

차이는 후보−비교군이며 음수가 개선이다. CI는 pointwise 95%다. Holm은 iid 3개, correlated 2개 검정군마다 별도로 적용하며, 전체 프로젝트나 두 검정군 전체의 동시 보장을 주장하지 않는다. 1% 실용 향상은 candidate−0.99reference의 검정군 Bonferroni 단측 95% 상한이 0 미만이고 Holm t p가 .05 미만인 경우다. 부호검정도 별도 Holm으로 제시한다.

| id | candidate_mean | reference_mean | relative_change_percent | ci95_low | ci95_high | p_t_holm | p_sign_holm | wins | losses | practical_simultaneous95_high | practical_confirmed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| target108_joint_vs_legacy_joint | 0.027817267 | 0.0296059711 | -6.04170057 | -0.00280946619 | -0.000767942057 | 0.00398241688 | 0.00836181641 | 14 | 2 | -0.000378037524 | True |
| source_prior_selected_vs_zero | 0.0293299835 | 0.0295523343 | -0.752396795 | -0.000860350388 | 0.000415648756 | 0.469055299 | 0.803619385 | 9 | 7 | 0.000763287662 | False |
| target108_joint_vs_unchecked72 | 0.027817267 | 0.0239384321 | 16.2033791 | 0.00259819436 | 0.00515947544 | 3.24982568e-05 | 0.00155639648 | 1 | 15 | 0.00552729587 | False |
| target72_block6_vs_legacy_block3 | 0.0281587582 | 0.0414033183 | -31.989127 | -0.0180575145 | -0.00843160566 | 6.21163547e-05 | 6.10351562e-05 | 16 | 0 | -0.00807135009 | True |
| target72_block6_vs_target108_block3 | 0.0281587582 | 0.040641484 | -30.714247 | -0.017291535 | -0.00767391657 | 6.21163547e-05 | 6.10351562e-05 | 16 | 0 | -0.00732113977 | True |

### 구현한 변화와 비용

| 정책 | source fit | target fit | audit | 합계 쌍 | 독립 Gaussian 벡터 반복 |
|---|---:|---:|---:|---:|---:|
| legacy family joint/block3 | 72 | 36 | 36 | 144 | block은 3 |
| target108 joint/block3 | 0 | 108 | 36 | 144 | block은 3 |
| source prior0/selected joint | 72 | 36 | 36 | 144 | 해당 없음 |
| target72 block6 | 0 | 72 | 72 | 144 | 6 |

한 쌍은 물리 rollout 두 번이다. target108의 36쌍 prefix 후보는 이미 구입한 자료를 사용하며 추가 비용이 없다. source 후보를 target108 run에 무료로 추가하지 않는다. prior0은 동일 정보·비용의 원인 분리 대조군이므로 source72를 구입하고 무시한 비용도 계산한다. 실제 저비용 target-only와 같다고 부르지 않는다. 별도 unchecked36/72/108/144 대조군은 자기 관측 수를 모두 부담한다.

target108 family의 네 후보는 target108 gray4/gray7와 그 36쌍 prefix gray4/gray7다. target72 block6도 target72 두 후보와 36쌍 prefix 두 후보를 사용한다. 기존 물리 앵커, gray 제약, convex 배포, 12점 감사 메뉴와 v10 인증 코드를 유지했다. 새 joint-allocation 방법은 추가하지 않았다.

source prior는 target 제곱손실과 기존 ridge에 source 중심의 이차 벌점을 더한다. source geometry는 Xs.T Xs/ns이고 벌점 강도는 lambda*ntarget이다. lambda0은 기존 target fit 함수를 그대로 호출하여 수치적으로 동일하다. 양수 grid [0.05, 0.2, 0.5]에서 개발 시드 4개만 사용해 0.5를 고른 후 잠갔다. final 결과로 강도나 임계값을 바꾸지 않았다. 양수/0 family는 수정 방향과 감사 할당도 달라지므로 이 비교는 전체 정책 효과이며 순수 파라미터 벌점만의 인과효과가 아니다.

### 정확도와 인증의 비용을 분리한 비교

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

### 감사 계약과 악성 방향 검증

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

### 정보 순서, 검증, 재현

모든 후보 fit·메뉴·관측 배분·임계값을 만든 뒤 seed별 model_locks JSON을 먼저 저장하고 나서 감사 잡음을 생성했다. 독립 연속 test bank는 배포 결정 후 생성했다. 주어진 fitting 데이터 외에 실제 mechanism, test 정답, 감사 정답을 learner나 decide API에 넘기지 않는다. 표본 구매는 policy_footprints와 query_ledger로 확인했다.

사전 핵심 검사 10개와 최종 결과 검사가 통과했다. 앵커 변화 최댓값은 0.0, 제약 최소 slack은 -5.55111512e-17다. 최종 첫 시드와 모든 고정 기하 보정 실험을 별도 프로세스에서 재실행했다. 성능·감사 표 7개는 첫 시드에서 정확 일치하고 보정 CSV/압축 trial/계획 및 첫 model lock은 SHA256이 일치했다. 이어서 전체 16시드와 모든 보정 실험도 별도 프로세스에서 재실행했고, 시간 메타데이터 RUN.json을 제외한 30개 파일이 바이트 단위로 동일했다. FULL_REPLAY_VERIFICATION.json에 파일별 확인을 보존했다. 재현은 동일 환경에서의 코드·수치 확인이며 새로운 통계 표본이 아니다.

### 근거와 한계

기존 유효한 joint t/unknown-variance 계약은 v10/physical/core.py를 직접 참조했다. Source prior는 이번에 구현한 constrained target fit 설계이며, 새로운 일반 최적성 정리를 주장하지 않는다. Multifidelity의 비용 배분을 다룬 [Peherstorfer et al. 2016](https://dspace.mit.edu/entities/publication/f104683d-44c4-40ec-bd06-47502c5c0bfd)은 관련 선행연구지만 그 Monte Carlo 통계 추정의 보장을 이 학습기에 그대로 적용하지 않는다. [NIST의 t 신뢰구간 설명](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm)과 [Hothorn 등의 동시추론](https://onlinelibrary.wiley.com/doi/full/10.1002/pst.2428)은 기존 통계적 배경이다.

실제 배터리 반복 측정, 반복 간 의존성, 비정규 잡음의 유한표본 보장, 실사용 분포 MAE 인증은 완료되지 않았다. 과거 버전과의 개선율을 누적해서 더하지 않는다. 잠긴 최종 결과를 기준으로 실패한 후보도 그대로 보존한다.

### 첫 시드 재현의 집계 진단

첫 시드만 재현한 디렉터리의 primary_comparisons.csv는 n=1에서 분산을 추정할 수 없어 추론용 결과로 사용하지 않는다. 원시 첫 시드 결과의 일치 확인만을 위해 보존했다. 이 단일시드 요약에서 분산 경고와 비유효 p값 대체 경로가 확인되어, 전체16시드 독립 재실행으로 유효한 통계표까지 바이트 단위로 확인했다. 최종 results의 n16 통계와 잠긴 알고리즘은 변경하지 않았다.


# 부록 5. TwinResolve

## TwinResolve v11 구현 및 평가

### 판정

실제 발행한 예측을 보존하고 정답이24시간 뒤 도착한 후에만 보정하는 새 구현을 완료했다. 그러나 개발에서 선택한 global 보정은 최종 외부 구간에서 latent-direct보다 interval score가2.607445% 나빴으며16개 release seed 모두 악화했다. 기준선은 latent-direct로 유지한다. 조건부·강한 축소 패키지도 평균2.241007로 latent-direct2.222629보다 나쁘다. 개발 선택을 최종 결과로 뒤집거나 보정계수를 다시 맞추지 않았다.

### 유지한 부분과 바꾼 부분

기존 latent Gaussian 상태공간 likelihood와 관측잡음R, provisional release2/8시간 동화, final24시간 도착 및 mature bias adaptation을 유지했다. Direct lower-truncated Gaussian quantile도 원래대로다. 개선 후보는 그 이후의 두 endpoint만 작게 보정한다.

각 실제 issue에서 base q.1/q.9, predictive scale, 그 시점에 알려진 feature를 보관한다. 과거 label은 issue24 이상이고 issue+24≤현재시각일 때만 사용한다. 처음24개 gap 예측은 내부 초기화일 뿐 실제발행이 아니므로 보정 이력에 넣지 않는다. 사용 가능한 정답64개가 쌓이기 전에는 offset0으로 기존 예측을 그대로 쓴다. 이후 최근256개에서24clock마다 다시 fit한다.

목적은 실제 전력단위의 두 pinball loss 평균에 offset ridge penalty를 더한 것이다. Penalty는 역사 calibration의 native 표준편차에 개발 선택율을 곱한다. Global은 endpoint별 절편만, conditional은 절편과 두 feature를 쓴다. Feature는 과거 scale에 대한 현재 predictive scale의 로그비, 현재 도착해 있는 lag2 release innovation이다. Slope penalty는 절편의10배이고 offset은±.6predictive-sd 안으로 제한한다.

각 history row에서 원단위 endpoint를 먼저 만들고, 물리 하한0 및 endpoint 순서 투영을 수행한 뒤 pinball을 계산한다. 현재 예측에도 같은 투영을 쓴다. L-BFGS-B의 조각별 analytic gradient를 사용하며 매 fit에서 exactzero와 직전 계수도 비교한다. 선택된 과거 penalized objective는 zero보다 커지지 않는다. 이것은 미래 손실이나 전역 최적성의 보장이 아니다.

α=.2 interval score는 두 pinball loss 합의10배다. 이 항등식과 native 단위를1000배 바꿀 때 손실·penalty·gradient가 함께1000배 바뀌는 성질을 검증했다. 현재 방식은 단순 표준화오차 분위수의 이름만 바꾼 구현이 아니다. 각 issue의 scale이 loss에 들어가고, shrinkage와 feature 및 실제 projection이 최적화 안에 있다. 기존 empirical calibration과 같은 issue 이력만 쓰는 empirical 대조군도 별도로 유지했다.

### 개발 선택과 최종 설계

새 개발 seed4개에서 controlled rho0/.8/.95와 Tetouan3zone, 두 release 시나리오를 평가했다. Global penalty율 .02/.1/.5, conditional .1/.5, exactzero를 비교했다. Track별 동일 가중의 direct 대비 score 비와 first120 guard로 global.02를 선택했다. Global.02의 개발 objective는 .976142였고 conditional.1은 .982219였다.

조건부 모델과 global 모델을 최종 비교할 때는 penalty도 .1 대 .02로 다르다. 따라서 조건부 모델이 global보다 나은 결과를 feature 자체의 효과라고 분리해 말할 수 없다. 같은 penalty의 비교는 개발 자료 안에만 있다.

완전 관측 자료에서 처음 fit하는 clock은111이다. 첫 scored origin24부터87개는 설계상 보정0이다. First120 guard에는 그87개가 들어가므로 보정을 켠 직후의 성능만120개 관측한 것으로 해석하지 않는다.

### 주요 비교

| scope | candidate | reference | candidate_mean | reference_mean | relative_change_percent | p_t_holm | wins | losses | practical_confirmed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| controlled | latent_selected | latent_direct | 3.126948 | 3.1207617 | 0.198230441 | 0.764703299 | 6 | 10 | False |
| controlled | latent_pinball_global | latent_direct | 3.126948 | 3.1207617 | 0.198230441 | 0.764703299 | 6 | 10 | False |
| controlled | latent_pinball_conditional | latent_pinball_global | 3.11703022 | 3.126948 | -0.317171371 | 0.00694858916 | 13 | 3 | False |
| controlled | latent_selected | latent_empirical_issued | 3.126948 | 3.13427291 | -0.233703607 | 0.00357863044 | 13 | 3 | False |
| external | latent_selected | latent_direct | 2.28058295 | 2.22262912 | 2.60744496 | 8.90962102e-18 | 0 | 16 | False |
| external | latent_pinball_global | latent_direct | 2.28058295 | 2.22262912 | 2.60744496 | 8.90962102e-18 | 0 | 16 | False |
| external | latent_pinball_conditional | latent_pinball_global | 2.24100666 | 2.28058295 | -1.7353584 | 7.62892204e-17 | 16 | 0 | True |
| external | latent_selected | latent_empirical_issued | 2.28058295 | 2.35933944 | -3.33807395 | 1.68987985e-20 | 16 | 0 | True |

`latent_selected`와 `latent_pinball_global`은 선택된 같은 fit의 alias다. 중복 성공이나 독립 실험 두 개로 세지 않는다. Controlled에서는 선택 보정이+.198230%였고 통계적 이득이 없었다. External에서는+2.607445%로 악화했다. Matched-issued empirical2.359339보다 새 보정2.280583이 좋아진 사실은 강한 direct2.222629를 이겼다는 뜻이 아니다.

### 왜 coverage가 좋아져도 최종 score는 나빠졌는가

| track | method | mean_interval_score | coverage | coverage_error_abs | mean_width | lower_tail_penalty | upper_tail_penalty |
| --- | --- | --- | --- | --- | --- | --- | --- |
| controlled | ar1_calibrated_v10 | 3.21035097 | 0.808680556 | 0.0192013889 | 2.36832752 | 0.439190265 | 0.402833188 |
| controlled | ar1_direct | 3.21826908 | 0.823472222 | 0.0309375 | 2.45016061 | 0.409920456 | 0.358188014 |
| controlled | latent_calibrated_v10 | 3.11545708 | 0.796788194 | 0.0138020833 | 2.24171858 | 0.459958234 | 0.413780266 |
| controlled | latent_direct | 3.1207617 | 0.798559028 | 0.0186631944 | 2.26040196 | 0.474219098 | 0.386140647 |
| controlled | latent_empirical_issued | 3.13427291 | 0.788732639 | 0.0136979167 | 2.21260994 | 0.469592871 | 0.452070101 |
| controlled | latent_pinball_conditional | 3.11703022 | 0.796145833 | 0.0127083333 | 2.24458195 | 0.464314776 | 0.40813349 |
| controlled | latent_pinball_global | 3.126948 | 0.793836806 | 0.0111284722 | 2.23060958 | 0.463768761 | 0.43256966 |
| controlled | latent_selected | 3.126948 | 0.793836806 | 0.0111284722 | 2.23060958 | 0.463768761 | 0.43256966 |
| external | ar1_calibrated_v10 | 2.29069504 | 0.790795941 | 0.0117291012 | 1.43871179 | 0.329500965 | 0.522482286 |
| external | ar1_direct | 2.23273901 | 0.782431509 | 0.0232550523 | 1.42864876 | 0.32729591 | 0.476794343 |
| external | latent_calibrated_v10 | 2.27966084 | 0.789985774 | 0.0126540419 | 1.43181984 | 0.32734743 | 0.520493573 |
| external | latent_direct | 2.22262912 | 0.782090177 | 0.0255579865 | 1.4235572 | 0.324688078 | 0.47438384 |
| external | latent_empirical_issued | 2.35933944 | 0.788340797 | 0.0136312402 | 1.47130998 | 0.289711491 | 0.598317965 |
| external | latent_pinball_conditional | 2.24100666 | 0.794064435 | 0.00680169639 | 1.45320553 | 0.272951828 | 0.514849305 |
| external | latent_pinball_global | 2.28058295 | 0.791899586 | 0.00818388612 | 1.46529627 | 0.252360759 | 0.562925919 |
| external | latent_selected | 2.28058295 | 0.791899586 | 0.00818388612 | 1.46529627 | 0.252360759 | 0.562925919 |

외부 구간의 평균 절대 coverage 오차는 direct .025558에서 selected .008184로 작아졌다. 그러나 width가1.423557에서1.465296으로 증가했다. 하단 miss penalty는.324688에서.252361로 줄었지만 상단 miss penalty는.474384에서.562926으로 커졌다. 폭 증가 .041739와 상단 penalty 증가 .088542가 하단 penalty 감소 .072328을 넘어서 total score가 .057954 커졌다. 수치는 각 조건을동일 가중으로 평균한 분해이며 실제 원시 예측에서 합을 다시 확인했다.

| phase | method | mean_interval_score |
| --- | --- | --- |
| first_120 | latent_direct | 2.46440307 |
| first_120 | latent_pinball_conditional | 2.41475702 |
| first_120 | latent_selected | 2.39528973 |
| first_24 | latent_direct | 3.5748213 |
| first_24 | latent_pinball_conditional | 3.5748213 |
| first_24 | latent_selected | 3.5748213 |
| first_half | latent_direct | 2.31096096 |
| first_half | latent_pinball_conditional | 2.3334438 |
| first_half | latent_selected | 2.39860822 |
| second_half | latent_direct | 2.13423305 |
| second_half | latent_pinball_conditional | 2.14848391 |
| second_half | latent_selected | 2.1624458 |

First24는 모든 새 후보가 direct와 같다. First120 평균에서는 선택 후보가 좋아졌지만 firsthalf와 secondhalf에서는 악화했다. 실패가 오직 첫 냉시작 몇 개에서만 생겼다는 설명은 맞지 않는다. 과거 window의 empirical objective 개선과 이후의 proper score 개선 사이에 여전히 전이 문제가 남아 있다. 현재 결과만으로 한 원인을 인과적으로 확정하지 않는다.

### 데이터와 통계 범위

최종 controlled는 새16개 시드다. 외부는 v10의 한 가구 winter/summer 두 구간, 관측 가능한1197개 target과 동일 base model을 다시 사용하고 release noise16개를 새로 생성했다. Two seasons를 독립 가구처럼 세지 않았고 조건과 시나리오는 seed 안에서 먼저 평균했다. 외부 p값과구간은 이 고정 target/base model에 조건부다. 새 운영 전력 release archive를 검증한 것이 아니다.

각 track에서 사전4contrast에 Holm을 적용했다. .5% practical contrast의 동시95% 구간도 따로 계산했다. Selected/global의 중복은 사전 family 안에남겨 보수적으로 계산했으며 좋은 결과만고르기위해사후제거하지않았다. 새 절차에formal coverage, exchangeability, delayed regret 정리를 붙이지 않는다.

### 검증과 초기 표기 보존

사전10검사, 원시 예측 지표17,920건과 독립 통계128항목 재계산을 통과했다. 첫 최종seed의 원자료·endpoint·CSV를 별도 프로세스로 생성해 정확히 일치했다. 독립 검토는 support 투영·endpoint crossing·clipping 활성영역에서 analytic gradient 최대절대오차5.21e−10을 확인했다. 미도착 release 교란과 미성숙 final target 교란도 과거 예측을 바꾸지 않았다.

Optimizer CSV는10,560행이지만 selected/global alias 중복을 제외하면 실제 고유 fit은7,040개다. 실패 상태는0이며 모든 row에서 실제 issue24이상, label maturity, zero objective 비교를 확인했다. 기록 행을 독립 fit수로부풀리지않는다.

잠긴 protocol에 v10의 과거 seeds와 write scope등 비활성 설명필드가 상속돼 있다. 실제 run.py는 final_seeds85103+137i와v11경로를 사용했다. 최초파일은보존하고 `PROTOCOL_ERRATA.json`에 실제필드와효력이없는상속필드를 명시했다. 소스·선택모형·최종수치 변경은 없다.

### 선행연구와 이번 기여

[Gneiting와 Raftery2007](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf)은 확률·분위수·구간 예측의 proper scoring rule을 다룬다. Interval score 자체를 새 지표로 주장하지 않는다. [Areces 등, ICML2025](https://proceedings.mlr.press/v267/areces25a.html)은 과거 정보를 쓰는 온라인 분위수 최적화와 조건별 coverage 결과를 제시한다. 우리 지연24, 모의 release, shrinkage, projection을 포함한 방법에 그 정리가 자동 적용되는 것은 아니다.

이번 구현의 검증 가능한 기여는 실제 issue와 calibration history의 일치를강제하고, proper loss와단위·정보 도착·물리 하한을 같은 실행에맞추며, 강한대조군을남긴 것이다. 이것이 외부성능 향상으로 이어지지 않았다는 점도 결과의일부다.

근거 파일: results/per_seed.csv, phase_per_seed.csv, optimizer.csv, primary_comparisons.csv와seed별npz. 검증: VERIFICATION.json, INDEPENDENT_REVIEW.json. 실행 방법: REPRODUCE.md.

