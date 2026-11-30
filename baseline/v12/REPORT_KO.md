# 다섯 ENERGY 프로젝트 v12 개선 구현·실험·검증 보고서

작성일: 2026-11-27, America/New_York 기준.

## 1. 완료한 범위와 결론

DeviceGuard-Sense, MarketForge-QTR-Energy, SignalForge-QX-Acquire, PhysicalTwin-Audit, TwinResolve-Interval의 개선안을 구현하고 개발 선택, 새 seed 최종 실험, 비용·정보 시점 검사와 독립 재현을 완료했다. v1–v11의 기존 파일2625개는 보존했다. 원자료 누락과 설명 오류는 원본을 고치지 않고 v12의 정정본과 최초 기록을 함께 남겼다.

사전 기준에 따라 연구 기본값을 바꿀 수 있는 것은 PhysicalTwin-Audit의 두 Gaussian 감사 조건이다. 다른 네 프로젝트는 새 부품과 개선된 진단을 보존하되 기존 기본값을 유지한다. 이는 네 프로젝트에 아무 성과가 없다는 뜻이 아니다. Market에서는 잔차 표현의 효과를 같은 입력·추가모형 예산에서 분리했고, Signal에서는 큰 지연에서 구매 낭비를 줄였다. Device는 누락된 null 조건과 기존 거절을 뒤집는 실패를 바로잡았고, Twin은 보정으로 생기던 외부 손해를 크게 줄였다. 전체 교체를 위한 기준까지 통과했는가는 별도의 판단이다.

| 프로젝트 | 평가범위 | 후보평균 | 기준평균 | 변화% | Holm p | 개선seed |
| --- | --- | --- | --- | --- | --- | --- |
| DeviceGuard-Sense | heterogeneous/.5/.02의 J | 0.543017638 | 0.543941657 | -0.169874552 | 1.28813387e-06 | 15/16 |
| MarketForge-QTR-Energy | 재사용 household MAE,kW | 0.312683099 | 0.313579641 | -0.285905524 | 0.0047701879 | 13/16 |
| SignalForge-QX-Acquire | 지연0의 J | 1.09081026 | 1.09442965 | -0.330710649 | 0.428171246 | 11/16 |
| SignalForge-QX-Acquire | 지연96의 J | 1.11998461 | 1.14740439 | -2.38972218 | 2.90465468e-07 | 16/16 |
| PhysicalTwin-Audit | IID,동일144pair MAE,kWh | 0.0260914783 | 0.0266817951 | -2.21243298 | 0.000913268581 | 15/16 |
| PhysicalTwin-Audit | 상관Gaussian,동일144pair MAE,kWh | 0.0261918867 | 0.0275699433 | -4.99840178 | 0.000349058502 | 15/16 |
| TwinResolve-Interval | controlled interval score | 3.1305938 | 3.14334479 | -0.405650366 | 0.0254823978 | 14/16 |
| TwinResolve-Interval | 재사용 household interval score | 2.22187079 | 2.21923821 | 0.118625313 | 0.000295473565 | 2/16 |

음수 변화가 개선이다. 표의 p는 각 사전 family 내부의 paired t Holm 보정이며, 개선 seed는 엄격히 음수인 seed 차이의 개수다. 표본은 조건·시나리오를 먼저 평균한16개 seed다. 서로 다른 단위와 문제의 변화율을 합쳐 총 성능 개선율을 만들지 않는다. 표와 판정의 직접 근거는 PRIMARY_COMPARISONS.csv, RESEARCH_DEFAULTS.json 및 프로젝트별 results다.

본 작업은 독립 ENERGY 연구 코드의 확장이다. 기존 금융·ETF·ACN 원 저장소를 직접 수정했다는 계보 주장은 하지 않는다. 새 이름은 이전에 합의한 이름을 유지했다. 실제 센서·시장 운영 API·배터리 장비에 배포하거나 외부 메시지를 전송하지 않았다.

## 2. DeviceGuard-Sense: 거절 보존과 쓸 수 있는 감시 시점

기존의 sensitivity ranking과 예측 updater, 유료 audit와 강한 v10 gate를 유지했다. 새 조건부 이득은 기존 deployment 승인을 더 좁힐 수 있게 만들었으며, 기존 state 거절 또는 base score≤price인 deployment 행동을 되살리지 못한다. anchor_static, anchor_monitor, anchor_monitor_horizon 세 후보만 개발·선택 단계에서 비교했고 최종16seed를 본 뒤 후보를 추가하지 않았다.

여기서 monitor는 별도의 정보 구매다. 승인된 state의 case 중에는 deployment 가격 기준을 넘지 못하더라도 monitor로 살 수 있는 것이 있다. 모든 monitor 구매까지 기존 deployment 가격 거부에 막힌다는 설명은 정확하지 않다. horizon 필터도 마지막 잠재 eligible 결정 전에 label이 성숙할 수 있는지를 보장할 뿐, 그 label이 실제로 성능을 높이거나 업데이트를 바꾼다는 보장은 아니다. 이 표현의 최초 문구와 정정은 통합 ERRATA에 보존했다.

최종 후보는 anchor_monitor_horizon다. 주요 J는 0.543017638, v10 gate는 0.543941657, v11은 0.544104949다. v11 대비 변화는 -0.199835%다. 새 후보의 기본값 승격은 False이며, 기존 audit_gate_mean를 유지한다. 상세한 안정 조건·shift별 손해와 비용 분해는 부록에서 확인한다. 강한 v10 대비 .5% 평균 개선과 Holm, 안정 조건1% 손해 제한, 세 shift에서 no-query 대비 .5% 손해 제한을 함께 요구했기 때문에 약한 대조 하나의 유의성으로 승격하지 않았다.

별도의 데이터 정정도 완료했다. pandas 기본 parsing이 문자 null을 결측값으로 처리해 과거 groupby와 CV에서 빠졌던 문제다. v11 원자료7680행 중 null2560행은 원래 존재했다. 정정 aggregate는320→480셀, 과거 CV는480→720행이다. 공통 CV480행과 heterogeneous primary640행은 유지된다. 과거의 최선 설정도 바뀌지 않았으나, 이 사후 정정으로 v11 선택을 소급 교체하지 않았다. v12의 설정은 새 개발·선택 seed로 결정했다. pandas의 결측값 처리 옵션은 [공식 문서](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.read_csv.html)와 대조했다.

이번 전체 grid는16×5조건×3response×2예산×2가격×7정책=6720행, 집계420셀이다. 모든 가격·예산에서 monitor 원시 구매를 기록했다. 총비용은 upfront audit, deployment, 추가 monitor query, monitor label을 합치며 중복 query는 한 번만 청구한다. 전체 batch metadata 선공개, synthetic feature 계약, 초기 대기 기회비용과 과거 자료 획득비가 J 밖이라는 한계는 그대로다. 운영 전력계의 완전한 streaming 예측이나 end-to-end DP를 입증한 결과는 아니다.

## 3. MarketForge-QTR-Energy: 잔차 표현과 데이터 배치의 효과 분리

기존 neural bank와 full gate를 유지하고, v11에서 효과가 작았던 입력별 router를 새 후보에서 제거했다. 확보된 router-fit 구간을 잔차 fit에 합치되 최종 shrinkage gate 구간은 별도로 남겼다. 과거의 early legacy 예측기는 동결한다. 원래 full legacy의51200 neural update도 줄이지 않았다.

공정한 대조를 위해 원 target을 직접 학습하는 HGB를 추가했다. 잔차 HGB와 같은 입력 feature19개, 같은 upstream 정보, 같은 fit 행, 같은 가중치와 추가 HGB64회·leaf3 예산을 받는다. 의도한 차이는 target의 offset 표현이다. 추가 모형을 하나의 좁은 계산 예산에서 비교한 것이며, 모든 튜닝된 direct 모형보다 우월하다는 주장은 아니다.

이 matched 비교에서 residual endpoint가 direct endpoint보다 0.709851% 낮은 MAE를 보였고16/16seed가 개선됐다. .5% 실용 상한과 Holm 기준도 통과했다. 따라서 이전의 ‘router가 좋아서 개선됐다’는 설명보다 잔차 표현이 제한된 추가모형 예산에 잘 맞는다는 설명을 더 구체적으로 지지한다.

확장한 raw residual endpoint는 v11 endpoint보다 .458637% 좋아졌지만, 개발에서 선택한 recent guard는 그 endpoint보다 .283068% 나빴다. 최종 selected 전체 후보의 v11_input 대비 개선은 .285906%로 통계적 차이는 있어도 .5% 실용 기준을 넘지 못했다. 최종 결과를 보고 raw endpoint로 사후 교체하지 않았다. 연구 기본값은 v11_input이다.

개발의 Tetouan3zone에서는 선택 후보 평균이 full legacy보다4.203586% 나빴고 최악 zone-state 손해도18.336307%였다. 이를 최종 household의 개선으로 지우지 않는다. 데이터 배치와 gate가 특정 자료에 얼마나 의존하는지 보여주는 실패다. HouseHold2009/2010은 같은 한 가구의 재사용 target이므로 새16학습 seed가16개 가구의 검증이 되지 않는다. 자체 원자료와 [HGB 공식 문서](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html), [MoLE 원 논문](https://proceedings.mlr.press/v238/ni24a.html)을 구분해 해석했다.

## 4. SignalForge-QX-Acquire: 완결된 구매 정책의 가치를 학습

인증된 현재 모델을 먼저 서비스하는 기능과 기존8후보×5prefix의 인증 할당은 보존했다. 새 제어기는 한 번의 구매 이익 대신 horizon 전체의 서비스 손실과 모든 label 비용을 target으로 삼는다. n0에서 기존 anchor, 중단, 바로128, 바로512,32개 관측 후 제한된 후속 선택을 비교한다. n32 이후의 작은 정책 집합도 별도로 학습한다.

재사용96개 학습 seed를 내부 후속가치48개와 외부 정책가치48개로 나누고, 새 calibration32개도16개씩 나눴다. 후속 정책을 학습한 자료에서 그 정책의 외부 성능까지 자기평가하는 편향을 줄이는 구조다. 별도 selection16개에서 delay별 κ를0/0/.1로 선택했고 final16개는 건드리지 않았다. Runtime에는 시나리오 명칭·잠재 true risk·미래 label을 입력하지 않는다.

지연0에서는 frozen-v10 대비 J 감소 .003619가 유의하지 않아 기본 교체에 실패했다. 지연96에서는 v11 대비 J가 -0.010906312 낮고, frozen-v10 대비 .027420 낮아졌다. Fixed-certified와는 terminal risk와 기다림 손실이 같은데 평균 label 요청을512→426.4로 줄였다. 이때 J 차이는 -0.008359375다. Fixed-certified 및 fixed-supervised에 대한 .01 실용 평균 기준은 넘지 못하므로 모든 지연·대조에 대한 전체 우월성으로 확대하지 않는다.

세부 실패도 보존한다. 지연0 weak-prior에서는 v11보다 J가 약.016571 나빠졌고, 구매 label이488→374로 줄면서 n32에서 미인증 종료한 경우가0→3/16으로 늘었다. 큰 지연의 성과는129/160 case에서 direct512를 고르는 완결정책 선택과 낭비 구매 제거로 설명된다. κ 보수성의 추가 이익은 약.000020으로 유의하지 않았고, 공통 상태에서 잔차 평균 보정 후 RMSE는6개 stage×delay 조합 모두 조금 악화했다. 불확실성 보정과 예측 정확도가 전반적으로 개선됐다고 쓰지 않는다.

J는 평균 서비스 log loss와 신규 label의 .1×개수/1024 비용이다. 역사8192개 channel label,256개 p0 bank와 offline 개발 비용은 별도이며, 새 가치모델의 추가 학습 예산을 기존 대조군과 맞춘 end-to-end 비용 비교도 아니다. Fixed-supervised의 역사 label0 표기는 terminal fit 요구량이고 지연 중 공통 baseline 서비스는 같은 역사 bank를 사용한다. Full cold-start 비용 우월성은 미평가다. [Adachi 등2024](https://proceedings.mlr.press/v238/adachi24b.html)의 batch 비용·속도 문제, [SPIBB](https://proceedings.mlr.press/v97/laroche19a.html)의 baseline 복귀 아이디어와 관련되지만 이 코드에 원 논문의 안전한 개선 정리를 적용하지 않는다.

## 5. PhysicalTwin-Audit: 선택권을 줄여 감사 검정력 확보

기존에 효과가 확인된 target-only fit 예산과12점 감사 menu를 유지했다. 신규 singleton은 full-target gray7을 audit 전에 지정해 네 후보 사이의 사후 선택권을 포기한다. 다른 후보는 오류 예산 .1/.7/.1/.1을 미리 배정하는 가중 Bonferroni다. 개발4seed에서는 IID와 상관 조건 모두 singleton이 선택됐다.

동일144pair에서 IID의 MAE는 .026681795→.026091478, 상관 조건은 .027569943→.026191887로 감소했다. 각각2.212433%,4.998402%이며15/16seed에서 개선했다. 두 경우 모두1% 실용 상한과 Holm 기준을 통과했으므로 해당 감사 가정 아래의 연구 기본값으로 채택한다.

후보가 완전히 같은 target72를 고정한 block3/6 대조도 추가했다. MAE가 .039506340→.027569943로30.213876% 낮아졌지만, 총비용은108→144pair다. 이 비교는 추가36audit pair가 주는 반복 측정 효과이며 동일비용 개선이 아니다. 같은144pair의 singleton 개선과 구별한다.

성능 개선에 대가가 없지는 않다. 새20000회 보정 실험에서 상관 block72 네 후보의 유리한 기하 채택률65.645%는 singleton에서80.745%로 늘었지만, near-zero 기하의 해로운 채택률은 .395%→1.380%, adversarial은 .285%→1.095%로 늘었다. Event failure도 .675%→2.310%다. 동일한 nominal2.5% 가정 아래 보수성을 줄인 것이며 희귀 손해 확률 자체를 더 작게 만든 개선은 아니다. 불확실한 t·family 계약과 보수성 tradeoff를 감추지 않는다.

감사 없는 unchecked72보다 새 IID/상관 후보는 여전히8.772916%/9.191509% 나쁜 MAE이고 관측 비용도 더 많다. 인증이 필요한 조건에서의 비교다. 인증 대상은 고정12점 uniform menu MSE이며 IID 독립 등분산 Gaussian 또는 독립12차원 Gaussian 반복 vector 가정이 필요하다. 연속 영역 MAE나 하드웨어 안전 보장은 아니다. [NIST t구간](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm)과 [Wasserman·Roeder 가중 검정](https://www.stat.cmu.edu/tr/tr830/tr830.pdf)은 기존 이론이며, 이 적용 자체를 새 통계 정리로 주장하지 않는다.

## 6. TwinResolve-Interval: 보정 손해를 줄였으나 direct는 유지

원래 latent 예측기를 유지하고, 첫120개 scored issue의 transient를 보정 학습에서 제외했다. 실제 issue 때의 예측을 저장한 뒤24지연으로 정답이 성숙하면 direct 대비 interval score 이익을 계산한다.48/144개 두 이력에서 이익이 확인될 때만 보정 강도를0/.25/.5/1로 선택한다. Global과 conditional은 같은 penalty .1과 같은 gate c로 비교해 과거의 feature·penalty 혼동을 없앴다.

개발에서 c=0이 선택됐으므로 최종에서 표준오차 벌점은 실제로 꺼져 있다. 두 이력의 최소 평균 이익과 direct score .25% margin이 적용된다. 첫 gate는 clock302부터 가능하며 controlled600 scored origin 중 첫278개,46.33%는 direct 그대로다. 초기 대기 구간을 빼고 개선을 계산하지 않았다.

외부에서는 이전 v11 보정 대비2.396664% 개선했지만 강한 direct보다 .118625% 나빴다. Controlled의 direct 대비 .405650% 감소는 유의해도 .5% 실용 기준을 통과하지 못했다. 같은 penalty에서 conditional이 global을 이긴다는 안정적 근거도 없었다. 따라서 기본값은 latent_direct다. [지연 온라인 학습](https://proceedings.mlr.press/v139/flaspohler21a.html)이나 [온라인 conformal 최적화](https://proceedings.mlr.press/v267/areces25a.html)의 이론을 이 gate가 자동으로 갖는 것은 아니다.

폭과 coverage만 보고 성공이라고 판단하지 않았다. 외부 selected/direct에서는 폭 감소보다 양쪽 miss penalty 증가가 커서 총 score가 나빠졌다. [Gneiting와 Raftery2007](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf)의 평가 원칙에 맞춰 폭·하단·상단 penalty를 별도로 남겼다. 외부 target은 같은 한 가구의 겨울·여름이며 새 release 난수에 대한 조건부 증거다.

## 7. 실험과 통계에서 바뀐 품질

각 프로젝트는 새 최종 seed16개를 사용했다. 개발·선택과 final은 분리하고, 과학 소스·정책 선택 규칙·설정과 개발에서 선택한 값을 final 전에 잠갔다. 이 잠금은 모든 모델 가중치를 final 전에 학습했다는 뜻이 아니다. Market·Physical의 seed별 모형은 해당 final 실행 중 평가 또는 audit 전에 학습·고정한다. Device·Twin은 규약대로 성숙한 label로 온라인 갱신하고, Signal의 current-fitted 후보는 새 prefix의 even-label fitting과 odd-label audit를 다시 실행한다. 주요 신규 seed 식별자148개가 상호 중복하지 않고 과거에 명시된 정수 seed와 겹치지 않는지도 확인했다. 별도 calibration·debug 난수까지 모두148개라는 뜻은 아니다. 선택과정 전체를 최종 자료로 반복 조정하지 않았다.

사전 지정 비교는 총46개다. Device11,Market5,Signal15,Physical5,Twin10이며, Signal은 지연0의 주분석5개와 지연24/96의 사전등록 stress10개를 구별한다. 각 지연은5개 contrast의 별도 family다. 통합표의 analysis_role 열에도 이 구분을 보존했다. Holm 보정은 각 사전 family 내부에서 시행했다. 전체46개를 한 family로 보정한 전역 성공 주장은 하지 않는다. Seed 내부의 여러 condition·mechanism·noise·fold·operator를 독립 표본으로 더하지 않았다. 재현 실행과 calibration 반복도 final n에 더하지 않는다.

실용 기준은 프로젝트마다 다르다. Device는 .5% 평균 개선과 별도의 손해 제한, Signal은 .01 J 평균 개선이다. 이 둘은 개선 크기의 신뢰구간 보장이 아니다. Market와Twin은 .5% 상대 개선의 양측 family-Bonferroni95구간, Physical은1% 상대 개선의 단측 family-Bonferroni95상한을 사용한다. 통계적 유의성과 충분한 실용 크기를 따로 기록했다.

외부 자료는 [UCI 한 가구 전력](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)과 개발용 [Tetouan3network](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city)다. 누적 버전에서 이미 본 target을 재사용하는 한계가 있으므로 새로운 외부 일반화 증거라고 부르지 않는다. [Cawley와 Talbot2010](https://www.jmlr.org/papers/v11/cawley10a.html)의 선택 기준 과적합 문제는 새 seed만 추가한다고 완전히 사라지지 않는다.

## 8. 실제로 확인한 사항

프로젝트별 계약 검사 외에 통합 검증기는 원래 분석 runtime을 import하지 않고 저장 원시 행에서46개 사전 지정 비교의 paired 평균,95%구간,t·sign,Holm,해당 실용 상한을 다시 계산했다. 각 프로젝트의 검증과 통합 검증은 모두 통과했다. 기존2625개 파일959993980byte의 SHA256과 크기도 모두 유지됐다.

| 프로젝트 | 재현·검증 범위 |
| --- | --- |
| DeviceGuard-Sense | 전체6720성능행·420집계셀, 모든 가격·예산의 구매·label 회계, anchor와 성숙시점, 첫 final seed의8개CSV 바이트 일치, 독립 승인state 가격거부 시험 |
| MarketForge-QTR-Energy |32개 최종checkpoint의 예측 MAE·state 기여, 동일fit행·입력·추가HGB용량, 보존 legacy, 첫seed 두fold 재학습과 미래label 교란 |
| SignalForge-QX-Acquire | 사전216·최종81검사,5760policy행,5280trace와480supervised행 독립 계산, 첫seed 실제관측 재생성, 가치모형 전체 재학습 |
| PhysicalTwin-Audit |12480성능행·7680certificate행, 같은후보block3/6, 고정menu 사건과 비용, 첫seed 및 새20000회 calibration 재현 |
| TwinResolve-Interval |1920metric행·16000optimizer행·11372gate로그,10primary 재계산, 첫seed190배열 재현 최대차이0 |

이는 실제 장비 실험이나 전 기간의 무한 스트리밍 보장이 아니다. Runtime은 공유 CPU 환경에서 얻었고, 각 프로세스 thread1을 사용했다. 새 구조의 실행시간이 기존보다 몇 배 빨라졌다는 공정한 end-to-end benchmark를 별도로 했다고 주장하지 않는다.

## 9. 최초 기록과 정정본

Device의 null 누락 원본과 정정본을 모두 보존했다. 개발 검증 출력의 NumPy bool 직렬화 오류는 출력 변환만 바로잡았고, 재현검사의 run module 이름 충돌은 잠긴 과학 코드를 수정하지 않고 명시적 wrapper로 해결했다. 최초 로그와 새 재현 명령은 해당 ERRATA·REPRODUCE에 있다.

Signal의 잠긴 provenance에 있던 forecast_candidates_retrained:false는 범위가 넓은 표현이었다. 후보 알고리즘과 설정은 유지했지만 새 calibration·selection·final seed에서는 기존 even-label fitting과 odd-label audit를 실제 다시 실행했다. 원 잠금 파일은 보존하고 PROVENANCE_ERRATA.json과 보고서에 최초 값과 정확한 실행을 나란히 남겼다.

Physical 보고서 생성기의 선택 의존성 tabulate 누락은 자체 Markdown formatter로 해결했다. 원 계산과 결과는 그대로다. Physical primary 원본의 project 태그는 inherited PhysicalTwin으로 남기고 통합표에서 합의명 PhysicalTwin-Audit로 매핑했다. 원 태그도 별도 열로 보존했다.

통합 seed 탐지기는 최초에 SHA256 문자열의 앞7자리를 seed1221473으로 잘못 탐지했다. 실제 row의 seed는41103이었다. 숫자·영문자·밑줄·소수점의 부분문자열을 제외하도록 검색 경계를 바로잡았다. 기존 파일 보존 검사는 최초부터 통과했고 과학적 계산은 바뀌지 않았다. 초기 코드·실패JSON과 정밀한 설명을 integration/initial 및 ERRATA.md에 함께 남겼다.

## 10. 적용 상태와 남은 확인 조건

Physical의 singleton 집중 검정은 해당 Gaussian 감사 계약과 기존144pair 예산 안에서 적용한다. 다른 네 프로젝트는 연구 기본값을 유지한다. 새 후보·대조·실패 결과를 버리지 않았으며 RESEARCH_DEFAULTS.json에 조건별 판단과 근거 경로를 고정했다.

다음 확인의 우선순위도 이번 증거에서 나온다. Device는 after-audit shift에서 변화 탐지의 시간차와 no-query 손해를 줄여야 한다. Market은 새로운 가구·기간에서 residual 표현과 guard 필요성을 재검증해야 한다. Signal은 weak-prior의 이른 종료와 offline 학습 예산까지 포함한 비용 비교가 남는다. Physical은 늘어난 희귀 harm과 실제 장비의 noise 가정 사이의 차이를 확인해야 한다. Twin은 더 긴 구간과 새 가구에서 direct보다 보정이 필요한 조건을 입증해야 한다. 이것들은 이번에 이미 완료했다고 기록한 성과가 아니다.

보고서의 모든 성능 수치는 이번 코드 산출물이며 선행 논문의 실험 숫자를 옮긴 것이 아니다. PRIMARY_COMPARISONS.csv에 지표·family·대조·실용기준과 source_file을 남겼다. INTEGRATED_VERIFICATION.json은 독립 계산·보존·재현 범위를 담고, 전체 코드 묶음에는 동결된 부모 의존성, 개발·최종 원자료, 선택모형, 최초 오류와 정정, 실행 명령이 들어 있다. 중복 재현 파일의 배포 생략 범위는 PACKAGE_CONTENTS.json에 명시한다.

이후 부록은 각 프로젝트의 자세한 구현, 전체 비교, 비용·정보 계약, 실패 분해와 원전이다.


# 부록 1. DeviceGuard-Sense

## DeviceGuard-Sense v12 결과

### 1. 판단과 범위

선택 후보는 anchor_monitor_horizon이다. 승격 기준을 통과하지 못했다. 기본 대조는 audit_gate_mean으로 유지한다. 최종 macro J는 0.5430176385, 강한 v10 gate는 0.5439416569, v11 선택 정책은 0.5441049494, sensitivity는 0.5593050660다. 아래 비교는 같은 새 합성 RNG seed를 짝지은 결과이며 새로운 실제 전력 자료가 아니다.

전체 batch의 metadata가 사전에 알려지고 배포 시작을 미룰 수 있는 기존 계약을 유지했다. 감시는 이 batch에서 구매한 label이 target+2 이후 성숙하면 이후 결정을 재평가하는 방식이다. 실제 strict-online meter 서비스, 임의 분포 이동 안전성, 전체 DP의 검증으로 해석하지 않는다.

### 2. v11 최초 기록과 null 정정

v11 최초 aggregate는320셀, 최초 gain CV는480행이었다. 문서의 CV 설명은3response를 모두 사용했다고 했지만 실제로는 homogeneous/heterogeneous만 있었다. pandas 기본 파싱이 문자열 null을 결측값으로 변환했고 groupby가 이를 제외했다.

정정 aggregate는480셀, 과거 개발 CV는720행이다. 누락된 null 집계160셀과 CV240행을 복원했다. 원시 최종7680행 중 null2560행은 원래 존재했다. 기존 CV480행은 같은 계산값으로 유지됐고 heterogeneous/.5/.02 primary640행도 바뀌지 않았다. 정정 과거 CV 최선은 source_score, ridge=10.0였다. 이를 이용해 v11을 소급 재선택하지 않았다.

| 항목 | 최초 문구 또는 산출물 | 교정 문구 또는 산출물 | 근거 |
| --- | --- | --- | --- |
| CV 범위 | 2fold household-heldout exact paired gain MSE across5conditions3responses; never final labels | 최초에는 실제2response, 교정 후3response | original_DEVELOPMENT_SELECTION.json, original_gain_cv.csv, corrected_gain_cv.csv |
| CV 셀 수 | 480행 | 720행, null240행 복원 | errata_v11/PROVENANCE.json |
| 최종 aggregate | 320셀 | 480셀, null160셀 복원 | original_aggregate.csv, corrected_aggregate.csv |
| primary | heterogeneous/.5/.02 640행 | 동일640행, 계산값 불변 | primary_unchanged 검증 |

ERRATA_KO.md, errata_v11/original_ 파일, corrected_ 파일 및 PROVENANCE.json이 최초 기록과 정정값을 함께 보존한다. pandas의 공식 IO 문서는 기본 NA 문자열에 null이 포함되며 keep_default_na=False와 na_values=['']로 빈 필드만 결측 처리하는 방법을 설명한다: [https://pandas.pydata.org/docs/user_guide/io.html](https://pandas.pydata.org/docs/user_guide/io.html) . 이번 수정은 이 명시적 파싱과 기대 Cartesian 조합 검증을 함께 사용했다.

### 3. 수정 범위와 기여 분리

기존 updater와 원래 sensitivity 기반 배포 구매 순위는 유지했다. v10 source screen, 고정32가구 audit, state별 pooled gain의 양수 gate를 먼저 적용한다. 배포 구매에서는 최초 gate가 거부한 state와 원래 base_score가 가격 이하인 case를 조건부 모형이 다시 허용할 수 없다. 조건부 gain 모형은 남은 배포 구매 후보를 추가로 거부할 수 있을 뿐이며, 통과한 case는 원래 순위로 구매한다. 이 불변식은 배포 구매의 범위다.

anchor_static은 이 조건부 거부만 적용한다. anchor_monitor는 승인 state당 cutoff마다 최대4개 query를 구매하고 성숙한 label로 같은 조건부 모형을 갱신한다. anchor_monitor_horizon은 그 label이 해당 state의 마지막 구매 가능 의사결정 전에 성숙하지 못하면 구매하지 않는다. 현재 이후 실제 계획된 감시 수를 예약하고, 배포와 공유하는 query 및 중복 target label은 한 번만 비용에 넣는다. 이 비용은 실제 통화가 아닌 시뮬레이터 단위다.

감시는 별도의 정보 구매다. 최초 gate가 거부한 state에서는 감시도 하지 않지만, 승인된 state 안에서는 현재 case의 base_score가 가격 이하라도 후속 배포 결정을 학습하기 위해 센서와 label을 구매할 수 있다. 독립 검토는 최종 전체 가격·예산 로그에서 이런 monitor 행5,258개를 확인했다. 따라서 모든 정보 구매가 v10의 배포 구매 집합에 포함된다고 설명하면 안 된다.

v11의 전체 대체 후보 conditional_adaptive_monitor는 ridge10/source_score 및 적응형 audit 원형을 그대로 대조로 실행했다. v12 개발 설정을 그 대조에 덮어쓰지 않았다. adaptive audit의 EVSI 근사, 지연 없는 초기 배포를 가정한 가치 과대평가 문제는 v11 대조의 한계이며 v12가 EVSI 최적성을 입증한 것이 아니다.

### 4. 개발·선택·최종의 분리

개발4seed에서5조건,3response,2prior,3ridge,2fold의720개 CV 셀을 전부 계산했다. 가구를 fold 사이에 분리했으며 선택한 설정은 prior=source_score, ridge=10.0다. 별도 선택4seed에서3후보를 비교했고, 조건별 손해 기준을 충족한 후보가 존재했는지는 False다. 최종16seed 이전에 소스·설정·선택을 PROTOCOL_LOCK.json으로 잠갔다.

| stage | n_seeds | candidate | J | percent_vs_v10 | percent_vs_v11 |
| --- | --- | --- | --- | --- | --- |
| development | 4 | anchor_monitor_horizon | 0.54786904 | -0.20819339 | -0.22823759 |
| selection | 4 | anchor_monitor_horizon | 0.55027792 | -0.2825177 | -0.072466154 |
| results | 16 | anchor_monitor_horizon | 0.54301764 | -0.16987455 | -0.19983478 |

development의 정책 실행은 사전 기본 prior/ridge로 수행한 초기 탐색 결과이며, 그 뒤 같은 단계의 audit 자료만으로 CV를 계산했다. selection은 선택된 learner와 다른 seed, results는 잠긴 후보와16개 최종 seed다. 세 단계의 수치 차이는 동일 표본에서 순차적으로 개선된 양으로 해석할 수 없다. 최종 결과를 보고 재튜닝하지 않았다.

### 5. 주요 짝지은 비교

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

### 6. 조건별 성능과 비용·대기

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

### 7. 전체 response·가격·예산과 null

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

### 8. 검증과 남은 한계

전체 조합 완전성, 모든 response의 audit receipt, 모든 가격·예산의 monitor query 공유와 label 중복 비용, 총 cap, J, label 성숙, 실제 paired gain 항등식, anchor 거부 불변식, primary CI/Holm/seed 방향을 원시 결과에서 다시 계산했다. 첫 개발 seed를 수정하지 않은 v11 원래 생성기로 별도 실행해 네 대조 정책240행의14개 성능·비용 지표가 최대1e-12 미만의 오차로 일치함도 확인했다. 사용하지 않은 private query와 label을 NaN으로 바꿔도 결정·모형 hash·비용이 같았으며 미래 private 값 변경도 label 성숙 전 결정에 영향을 주지 않았다. 이 검사는 metadata 선공개 계약을 운영 스트리밍 계약으로 바꾸지 않는다.

첫 최종 seed 1220103의 전체 생성기를 재실행해8개 원시 CSV가 byte-identical함을 확인했다. 이는 새 독립 성능 표본이 아니다. 소스 lock도 유지됐다. 초기 개발 검증은 모든 계산 assertion과 VERIFICATION.json 저장을 통과한 뒤 terminal JSON 출력의 NumPy bool 직렬화에서 중단됐다. 최초 로그와 소스를 initial_failures에 보존하고 출력 변환만 고쳤다. EXECUTION_FAILURES.json에 경위를 기록했고 정책이나 수치를 수정하지 않았다.

독립 검토23개 항목도 통과했다. 전체 monitor282,024행과1,776개 정책 그룹에서 비용을 다시 세었고, 배포와 공유한 sensor query123,902건을 한 번만 청구했으며 중복 label 비용1,868단위를 회피한 기록을 확인했다. null monitor48,192행도 포함된다. label 성숙과 horizon 위반은0건이었다. 실제 허용 state1의 base_score0.01, 가격0.02, 조건부 gain100인100개 case에서도 배포 구매가 거부되는 비자명한 fixture를 별도로 통과했다. 근거는 review/INDEPENDENT_REVIEW.json이다.

최초 재현 검증 명령 python v12/deviceguard/verify_replay.py는 inherited run 모듈 충돌로 ImportError가 났다. 원래 코드와 traceback을 보존한 채 review/entrypoint.py에서 의도한 v12 run.py를 명시적으로 바인딩해 동일한 잠긴 검증 스크립트를 실행했다. 정확한 재현 명령은 REPRODUCE.md, 최초 문구와 교정은 ERRATA_KO.md, wrapper 출처는 REPORTING_ENTRYPOINT.json에 있다. 과학 소스와 원래 PROTOCOL_LOCK.json은 바뀌지 않았다.

조건부 gain 회귀와 state gate는 경험적 추정이다. squared loss는 unbounded이며 유한표본 위험 보장이나 simultaneous confidence certificate를 주장하지 않는다. audit 및 monitor target label은 별도 DP 메커니즘 없이 사용하므로 전체 파이프라인의 household DP도 주장하지 않는다. 공통 counterfactual audit bank는 시뮬레이터에서 사전 생성하며, source screen이 거부한 정책은 그 관측에 따른 구매 결정을 하거나 비용을 부담하지 않는다. 실제 서비스의 요청 callback과 관측 생성 비용을 측정한 구현은 아니다. launch clock은 기록하지만 기다리며 잃는 서비스 가치는 J에 없다. 고정된 실제 운영 비용이나 실제 센서 배치 효율을 검증한 결과가 아니다.

### 9. 증거 파일

protocol.json과 PREREGISTERED_PLAN.json: 사전 계획. DEVELOPMENT_SELECTION.json/CANDIDATE_SELECTION.json: 단계별 선택. PROTOCOL_LOCK.json: 최종 이전 잠금. results/per_seed.csv와 primary_comparisons.csv: 원시 결과와 확증 비교. results/audit_queries.csv/receipts.csv/monitor_queries.csv/monitor_updates.csv/stream_trace.csv: 모든 slice의 구매·성숙·비용 이력. VERIFICATION.json과 REPLAY_VERIFICATION.json: 검증. REPRODUCE.md: 실행 명령. 연구적 신규성이나 외부 일반화를 별도의 증거 없이 주장하지 않는다.


# 부록 2. MarketForge-QTR-Energy

## MarketForge-QTR-Energy v12 결과

### 결론과 채택 판정

개발에서 선택한 정책은 recent_guard이며 최종 채택 판정은 False다. 최종 판정은 legacy_full과 frozen v11_input 양쪽에 대해0.5%실용 개선, Holm t<.05, 연도/상태 손해 기준을 모두 요구한다. 판정이 false이면 v11 기본값을 유지한다. 실제 운영 배포는 수행하지 않았다.

개발 실패도 그대로 남겼다. 선택 정책은 Tetouan 개발 전체 평균에서 legacy_full보다4.203586% 나빴고 최악 zone-state 평균은18.336307% 나빴다. guard는 세 사전 후보 중 가장 낮은 guard 위반과 평균 비율로 선택됐으며, 개발 자료에서 모든 지역에 안전하다는 근거는 없다. 이 개발 결과를 보고 새 후보나 학습 설정을 추가하지 않았다.

### 바꾼 부분

v11에서 효과가 확인된 작은 native-MAE 잔차 모델을 유지하고 입력 라우터를 제거했다. 기존 residual-fit 구간과 router-fit 구간을 합쳐 같은3-leaf/64-iteration HGB의 학습자료로 사용했다. upstream early predictor는 합쳐진 구간보다 앞에서 이미 동결돼 있다. 최종 gate 구간은 학습에 합치지 않고 독립적으로 남겼다.

새 endpoint, 마지막 gate 전체의 scalar shrink, 전체와 최근 절반의 손해를 함께 반영하는 recent_guard를 사전 등록했다. guard는 scale0/.25/.5/.75/1에 대해 paired MAE 차이와1.28×48-origin block SE를 계산하고 전체/최근 점수 중 더 나쁜 값을 최소화한다. scale0은 정확히 early legacy다. full legacy와 동일한 fallback이라고 주장하지 않는다. 이 gate는 경험적 선택 규칙이며 유한표본 위험 인증이 아니다.

### 같은 용량·정보의 직접 타깃 대조

새 residual HGB와 direct-target HGB는 같은19개 입력, 같은 시간행, 같은 availability 경로 가중치, 같은 random_state와 hyperparameter를 사용한다. 입력에는 원래 path별16개 feature와 early/ridge/direction의 세 값이 포함된다. residual은 y−early를, direct는 y를 학습한다. 두 모델 모두 early 값과 upstream 모델에 접근한다. residual target+early=y 항등식 및 feature/index/weight hash를 검증했다.

각 모델은 quantile=.5,3leaves,64iterations,learning_rate=.05,min_samples_leaf128,L2=1,max_bins127,early_stopping=false다. 실제 실행 시간은 별도로 기록했다. 같은 알고리즘 예산이 같은 wall time이나 같은 학습함수 집합을 뜻하지 않는다. 잔차 offset이 주는 표현상의 차이가 이 대조의 목적이다. 직접모형의 여러 용량·학습률을 최적화한 SOTA 비교는 아니다.

새 fit origin 수는 [13647, 13796], 기존 잔차 fit 수는 [8189, 8279]이다. 네 경로가 동일한 정답을 공유하므로 행이 네 배라는 이유로 독립표본 수를 늘리지 않는다. 원래51200-update bank와 full legacy, early legacy, v11 endpoint/input을 같은 새 seed에서 재구성해 함께 보존했다.

### 개발 선택

| strategy | mean_ratio | max_fold_ratio | max_fold_state_ratio | guard_violation |
| --- | --- | --- | --- | --- |
| endpoint | 1.0457654 | 1.1478384 | 1.1833631 | 0.16336307 |
| global | 1.0457654 | 1.1478384 | 1.1833631 | 0.16336307 |
| recent_guard | 1.0420359 | 1.1366499 | 1.1833631 | 0.16336307 |

| fold | selected_vs_full_percent |
| --- | --- |
| tetouan_zone1 | 13.664988 |
| tetouan_zone2 | 10.674777 |
| tetouan_zone3 | -11.729008 |

개발 seed는1230103+137i,i=0..3이며 세 Tetouan zone을 사용했다. 최종 seed는1240103+137i,i=0..15다. 개발 전에 protocol을 정했고, 개발 선택·과학 코드·통계 의존성 hash를 최종 전에 잠갔다. 최종 결과를 보고 더 좋아 보이는 secondary arm으로 바꾸지 않았다.

### 최종 사전 지정 비교

| candidate | reference | candidate_mean | reference_mean | relative_change_percent | ci95_low | ci95_high | p_t_holm | wins | losses | practical_confirmed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| selected_policy | legacy_full | 0.3126831 | 0.31890858 | -1.9521204 | -0.0069565757 | -0.0054943832 | 6.4075198e-11 | 16 | 0 | True |
| selected_policy | v11_input | 0.3126831 | 0.31357964 | -0.28590552 | -0.0014205341 | -0.00037254898 | 0.0047701879 | 13 | 3 | False |
| residual_endpoint | direct_endpoint | 0.31180049 | 0.31402963 | -0.7098505 | -0.0025196216 | -0.0019386602 | 2.2300513e-10 | 16 | 0 | True |
| residual_endpoint | v11_endpoint | 0.31180049 | 0.31323711 | -0.45863716 | -0.0016235749 | -0.0012496687 | 2.2300513e-10 | 16 | 0 | False |
| selected_policy | residual_endpoint | 0.3126831 | 0.31180049 | 0.28306836 | 0.00035167345 | 0.0014135436 | 0.0047701879 | 0 | 10 | False |

MAE 단위는kW이고 낮을수록 좋다. 각 seed 안에서 두 rolling fold를 먼저 동일 가중 평균하고 n16 paired t와 exact sign을 계산했다. 다섯 비교 안에서 t와 sign을 각각 Holm 보정했다. 표의 차이 CI는 pointwise95%이고, 실용 판정은 candidate−.995reference의 family-Bonferroni95%상한을 별도로 사용한다.

### 방법별 평균과 귀속

| method | MAE_kW |
| --- | --- |
| residual_endpoint | 0.31180049 |
| residual_global | 0.3118898 |
| selected_policy | 0.3126831 |
| residual_recent_guard | 0.3126831 |
| v11_endpoint | 0.31323711 |
| v11_input | 0.31357964 |
| direct_endpoint | 0.31402963 |
| direct_global | 0.31473969 |
| direct_matched_policy | 0.31487633 |
| direct_recent_guard | 0.31487633 |
| legacy_early | 0.31850436 |
| legacy_full | 0.31890858 |

| contrast | delta_kW | relative_change_percent |
| --- | --- | --- |
| v11 endpoint to expanded residual | -0.0014366218 | -0.45863716 |
| same-capacity direct to residual endpoint | -0.0022291409 | -0.7098505 |
| expanded endpoint to selected guard | 0.00088260853 | 0.28306836 |

expanded residual 대 v11 endpoint는 같은 작은 모델에서 학습기간 재배치의 효과를 본다. expanded residual 대 direct endpoint는 동일한 추가 용량과 데이터에서 잔차 표현을 비교한다. selected 대 expanded endpoint는 scalar guard의 추가 영향을 본다. 이 대조들을 합쳐 전체 패키지의 이득을 모두 라우터 또는 새 tree capacity의 효과로 부르는 해석을 피한다.

### 연도와 상태

| fold | legacy_full | v11_input | residual_endpoint | direct_endpoint | selected_policy |
| --- | --- | --- | --- | --- | --- |
| year2009 | 0.32377875 | 0.31870364 | 0.31680834 | 0.31885769 | 0.31680834 |
| year2010 | 0.3140384 | 0.30845564 | 0.30679264 | 0.30920157 | 0.30855786 |

| fold | state_name | legacy_full | v11_input | selected_policy | selected_vs_full_percent |
| --- | --- | --- | --- | --- | --- |
| year2009 | delayed | 0.3539434 | 0.34995866 | 0.34760408 | -1.7910567 |
| year2009 | fresh | 0.31979923 | 0.31444923 | 0.312523 | -2.2752473 |
| year2009 | unavailable | 0.35389251 | 0.35164261 | 0.35050176 | -0.95813165 |
| year2010 | delayed | 0.34099834 | 0.33558971 | 0.33547002 | -1.6212152 |
| year2010 | fresh | 0.31082699 | 0.30520116 | 0.30529677 | -1.7791969 |
| year2010 | unavailable | 0.33636054 | 0.33121769 | 0.33157379 | -1.4231033 |

최종 legacy_full 대비 최대 연도 평균 상대손해는 -1.74386015%, 최대 연도×상태 평균 상대손해는 -0.95975579%다. 이 값은 저장된 고정 시계열에서의 평균이며 새로운 가구의 손해 상한이 아니다.

### 계산비

| timing_item | mean | median | min | max |
| --- | --- | --- | --- | --- |
| bank_seconds | 9.4437091 | 8.8693989 | 6.4219694 | 22.810543 |
| frozen_v11_study_seconds | 6.4926947 | 6.1388936 | 4.3368496 | 13.46153 |
| residual_fit_seconds | 0.71586363 | 0.64254997 | 0.5157925 | 1.734094 |
| direct_fit_seconds | 0.74928489 | 0.70894578 | 0.52544561 | 1.5748124 |
| residual_prediction_seconds | 1.3453016 | 1.2755692 | 0.84787786 | 3.0359735 |
| direct_prediction_seconds | 1.3233733 | 1.2659344 | 0.86855918 | 2.5036536 |
| before_prediction_archive_seconds | 22.667013 | 21.313016 | 15.575575 | 48.625528 |
| checkpoint_wall_seconds | 23.382741 | 22.004916 | 16.237528 | 49.266991 |

bank 시간은 기존51200-update 학습을 포함한다. frozen_v11_study는 기존 후보 선택·full/early gate·v11 두 추가 모델·예측·진단을 포함한다. 새 residual/direct의 fit과 prediction 시간은 따로 기록한다. 전체 실험 시간에는 대조군 두 개를 모두 학습하는 비용과 기존 비교군 비용이 포함된다. 선택 정책을 배포할 때 새 HGB는 한 개64trees이며 v11의 별도 입력 라우터64trees가 필요 없다. 실제 단일 예측 지연시간 benchmark는 측정하지 않았다.

metadata의 total_seconds는 prediction NPZ를 저장하기 직전 측정값이다. 표에서는 before_prediction_archive_seconds로 정확한 측정지점을 표시했고, NPZ 저장까지 포함한 실제 checkpoint wall time은 PROGRESS.json에서 별도로 가져왔다. 공유 호스트 부하가 있으므로 이 시간으로 통제된 상대속도 향상을 주장하지 않는다.

### 자료·검증 범위

실제 최종 자료는 UCI235의 동일 가구2009/2010 전력 시계열이며 이전 v10/v11에서 이미 평가한 정답을 재사용했다. 새로운 계산 seed는 새로운 외부 가구가 아니다.2009년은 한 fold의 test이며 다음 fold의 development이므로 독립 가구 두 개로 세지 않는다. 현재 접근 가능한 로컬 자료에서 새 가구 archive를 찾지 못해 외부성의 한계를 그대로 명시했다.

검증 5개 통과.32 checkpoints의 예측에서 native MAE와 상태기여를 재계산했고 최대 차이는 5.55e-17다. 첫 seed 두 fold의 예측·gate·손실이 독립 재현과 정확히 일치했다. 첫 bank에서 future native/standardized test label을 크게 바꿔도 모든10개 원래 예측 배열이 불변이었다. 같은 정보 hash,5-origin purge, model/source lock, 다섯 통계와 Holm·실용상한도 확인했다.

### 원전과 원자료

- scikit-learn HistGradientBoostingRegressor의 quantile/pinball loss 및 tree budget 문서: [https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)
- NIST, Confidence Limits for the Mean: [https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm)

실험 근거는 results/per_seed.csv,state_per_seed.csv,gates.csv,primary_comparisons.csv 및32개 checkpoint의 predictions.npz,models.joblib,metadata.json,model_lock.json이다. 실제 사용 패키지 버전은 RUNTIME.json에 기록했다.


# 부록 3. SignalForge-QX-Acquire

## SignalForge-QX-Acquire v12 실험 보고서

### 1. 결론과 평가 범위

사전등록된 기본 교체 기준을 통과하지 못했다. 최종 결과를 보고 정책이나 벌점을 다시 바꾸지 않았다.

가장 분명한 성과는 delay96에서다. J는1.119985로 v11의1.130891보다0.010906 낮아 해당 사전등록 비교의 통계 및 평균 실용마진을 통과했다. frozen-v10보다도0.027420 낮았다. 반면 delay0에서는 v11 대비 평균 개선0.001175가 유의하지 않았고, 모든 강한 대조를 넘는 기본정책 교체는 성립하지 않았다.

delay96에서 fixed-certified 대비 개선0.008359와 fixed-supervised 대비 개선0.004663도 관측되었으나 두 비교 모두0.01 실용마진 미달이다. fixed-supervised 비교의 t Holm p는0.00752, sign Holm p는0.07681이며16seed 중12승4패였다. 평균 개선 근거와 일관된 seed별 우위를 구별해야 한다.

판정 대상은 cap512, delay0에서 새 정책과 frozen-v10, refit-v9, v11-combined, fixed-certified, fixed-supervised의 다섯 비교다. 비교마다 seed 단위 J가 통계적으로 감소하고 평균 감소량이 기존 절대 기준0.01 이상이어야 기본 교체를 허용했다. delay24와96은 각기 별도로 사전등록한 스트레스 검정군이며, 세 지연을 합친 하나의 다중검정 보장을 주장하지 않는다.

새 final16seed에서 관측160조건과 기존 인증을 실제 생성했다. 서로 다른 정책은 같은 생성 관측의 등록 prefix를 재사용하는 공통 경로 평가를 했다. 따라서 새 관측 생성과 정책 replay가 함께 들어간 실험이다. 외부 실제 자료나 실제 인력 라벨링 서비스 실험은 아니다. 각 seed 안의 두 operator와 다섯 scenario는 상관된 열 조건이므로 독립 표본수는160이 아닌16이다.

### 2. 무엇을 바꿨는가

v11은 다음 prefix의 위험 감소를 추정한 뒤 다시 선택했다. v12는 소수의 완결된 구매정책이 서비스 horizon 전체에서 내는 비용을 예측한다. n0에서 선택하는 경로는 기존 frozen-v10 조기서비스, 즉시종료, 단일128, 단일512, 32개 probe 후 제한된 후속선택의 다섯 가지다. probe 뒤에는 현재32개에서 종료하거나128/512로 한 번 이동하거나 frozen-v10의 원래 후속경로를 따른다.

정책별 실제 목적값은 다음과 같다.

J(pi) = sum_j[(segment_end_j - segment_start_j) R(snapshot_j)] / 1024 + 0.1 N(pi) / 1024.

학습 target은 이 전체 J에서 같은 시작 상태의 anchor 전체 J를 뺀 값이다. 두 번 요청하면 두 번의 실제 대기 구간을 모두 계산하고, 중간에 인증하지 못하거나 최종적으로 baseline에 머물러도 구매한 라벨은 전부 청구한다. 미래의 실제 위험은 오프라인 target과 사후 평가에만 들어가며 runtime 함수에는 관측 feature, 등록 prefix 공급자, 알려진 지연, 잠긴 모델만 전달한다.

값 회귀는 가중하지 않은 ridge50이다. 독립 calibration의 target-minus-prediction 평균을 더해 편향을 보정하고, 중심화 잔차 RMSE에 kappa를 곱한 패널티를 더한다. 보정된 비용 차이와 패널티의 합이0보다 작을 때만 anchor에서 벗어난다. 이 패널티는 경험적 예측오차를 반영하는 장치다. 확률적 비용 신뢰구간이나 성능 악화 방지 정리는 아니다.

기존의 유효한 변경인 조기서비스는 유지했다. 새 fitted forecast를 만들면 해당 paid prefix의 원래 인증을 새로 요구하고, 라벨을 기다리는 동안에는 이미 인증된 불변 snapshot을 서비스한다. 기존8후보와0/32/128/512/2048의 다섯 planned look에 대한 delta 배분0.05/40은 그대로다. 실제 구매 상한512에서는2048 look을 쓰지 않지만 유리하게 alpha를 재분배하지 않았다.

### 3. 학습과 선택의 분리

기존96seed의 saved forecast/certificate 경로를 명시적으로 재사용했다. 각 원본 파일 안에서 seed 순서의 짝수48개는 probe 이후 가치모델에, 홀수48개는 n0 전체정책 가치모델에 사용했다. 그러므로 외부 모델의 probe target을 만든 후속정책은 그 외부 target의 seed로 학습하지 않았다.

새32seed는 앞16개를 내부 잔차보정, 뒤16개를 외부 잔차보정에 사용했다. 이어 별도의 새16 selection seed로 delay별 kappa를0/0.1/0.25/0.5 중 선택했다. 정확한 동률에서는 큰 kappa를 택했다. 선택 평균 J가 조기서비스 anchor보다 낮지 않으면 anchor로 복귀하도록 사전등록했다. 별도의 새16 final seed는 코드와 모델, 선택 설정 hash를 잠근 뒤 생성했다.

| delay | kappa | enabled | selection_candidate_minus_anchor | final_candidate_minus_anchor |
| --- | --- | --- | --- | --- |
| 0 | 0 | True | -0.000407918 | -0.0036194 |
| 24 | 0 | True | -0.00298297 | -0.00534469 |
| 96 | 0.1 | True | -0.0182987 | -0.0233567 |

위 표의 selection과 final은 각각 다른16seed다. selection의 우위가 final로 옮겨갔는지를 직접 볼 수 있지만, 이 관찰로 다시 kappa를 고르지 않았다. 기존 baseline들은 동결된 controller다. 최종 runtime의 관측 및 역사 bank는 같지만 새32 calibration 노출은 v12의 추가 개발자료이므로 오프라인 개발 라벨 수까지 맞춘 비교는 아니다.

실행 provenance의 한 필드는 별도로 정정했다. 잠긴 TRAINING_PROVENANCE.json의 forecast_candidates_retrained:false는 표현이 너무 넓다. 후보 알고리즘과 hyperparameter는 그대로지만, 새 calibration32/selection16/final16seed에서는 각 prefix의 원래 even-label fitting과 odd-label audit를 실제로 다시 실행해 current-fitted 후보를 새로 추정했다. 재사용한 것은 기존96seed의 값 학습용 경로다. 원 잠금 파일은 보존하고 PROVENANCE_ERRATA.json에 실제 실행과 정정을 기록했다. 수치나 정책을 변경한 정정은 아니다.

### 4. 사전등록 최종 비교

| delay | reference | candidate_mean | reference_mean | difference | ci95_low | ci95_high | p_holm | wins | ties | losses | practical_mean_improvement | passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | frozen_v10 | 1.09081 | 1.09443 | -0.0036194 | -0.00860652 | 0.00136773 | 0.428171 | 11 | 2 | 3 | False | False |
| 0 | refit_v9 | 1.09081 | 1.09295 | -0.0021364 | -0.00592169 | 0.00164889 | 0.495258 | 11 | 0 | 5 | False | False |
| 0 | v11_combined | 1.09081 | 1.09198 | -0.0011745 | -0.0045035 | 0.00215449 | 0.495258 | 9 | 1 | 6 | False | False |
| 0 | fixed_certified | 1.09081 | 1.1029 | -0.0120906 | -0.0159533 | -0.00822788 | 3.7296e-05 | 15 | 0 | 1 | True | True |
| 0 | fixed_supervised | 1.09081 | 1.09882 | -0.00801201 | -0.0142286 | -0.00179543 | 0.0599002 | 12 | 0 | 4 | False | False |
| 24 | frozen_v10 | 1.10058 | 1.10758 | -0.00699894 | -0.013177 | -0.000820849 | 0.0597826 | 12 | 0 | 4 | False | False |
| 24 | refit_v9 | 1.10058 | 1.10684 | -0.00625828 | -0.00959334 | -0.00292321 | 0.00464024 | 15 | 0 | 1 | False | False |
| 24 | v11_combined | 1.10058 | 1.10171 | -0.00112558 | -0.00324203 | 0.000990865 | 0.274772 | 9 | 0 | 7 | False | False |
| 24 | fixed_certified | 1.10058 | 1.10926 | -0.00868207 | -0.010565 | -0.00679918 | 3.13684e-07 | 16 | 0 | 0 | False | False |
| 24 | fixed_supervised | 1.10058 | 1.10528 | -0.0046991 | -0.008545 | -0.000853197 | 0.0597826 | 12 | 0 | 4 | False | False |
| 96 | frozen_v10 | 1.11998 | 1.1474 | -0.0274198 | -0.0334332 | -0.0214064 | 2.90465e-07 | 16 | 0 | 0 | True | True |
| 96 | refit_v9 | 1.11998 | 1.14738 | -0.0273979 | -0.0340133 | -0.0207826 | 7.53157e-07 | 16 | 0 | 0 | True | True |
| 96 | v11_combined | 1.11998 | 1.13089 | -0.0109063 | -0.0145295 | -0.00728312 | 2.3226e-05 | 15 | 0 | 1 | True | True |
| 96 | fixed_certified | 1.11998 | 1.12834 | -0.00835938 | -0.00905132 | -0.00766743 | 3.94494e-13 | 16 | 0 | 0 | False | False |
| 96 | fixed_supervised | 1.11998 | 1.12465 | -0.00466318 | -0.00788332 | -0.00144304 | 0.00752007 | 12 | 0 | 4 | False | False |

차이는 v12-minus-reference이므로 음수가 유리하다. p_holm은 지연별 다섯 비교 안에서 보정한 양측 paired t 검정이다. exact sign 검정 결과도 primary_comparisons.csv에 보존했다. 표의95% 구간은 점별 평균차이 구간이며 다중검정 동시구간이 아니다. practical_mean_improvement는 평균차이가-0.01 이하인지를 나타낸다. 그 표시만으로 실제 모집단 향상이0.01 이상이라고95% 신뢰도로 입증한 것은 아니다.

### 5. 위험, 라벨비, 대기손실 분해

J = terminal risk + label cost + waiting loss로 분해했다. waiting loss는 episode-average risk에서 terminal risk를 뺀 값이다. 중간 snapshot이 최종 snapshot보다 실제 위험이 낮으면 음수가 가능하므로 항상 양수인 시스템 지연비라는 해석은 피해야 한다.

| delay | reference | J_difference | terminal_risk_difference | label_cost_difference | waiting_loss_difference | labels_difference | batches_difference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | frozen_v10 | -0.0036194 | -0.00301393 | -0.000605469 | 0 | -6.2 | -0.2 |
| 0 | early_anchor | -0.0036194 | -0.00301393 | -0.000605469 | 0 | -6.2 | -0.2 |
| 0 | refit_v9 | -0.0021364 | -0.000359054 | -0.00177734 | 0 | -18.2 | -0.18125 |
| 0 | v11_combined | -0.0011745 | 0.00620831 | -0.00738281 | 0 | -75.6 | 0.74375 |
| 0 | fixed_certified | -0.0120906 | 0.00726489 | -0.0193555 | 0 | -198.2 | 1.15 |
| 0 | fixed_supervised | -0.00801201 | 0.0113435 | -0.0193555 | 0 | -198.2 | 1.15 |
| 24 | frozen_v10 | -0.00699894 | -0.00730931 | 0.00431641 | -0.00400604 | 44.2 | -0.775 |
| 24 | early_anchor | -0.00534469 | -0.00730931 | 0.00431641 | -0.00235178 | 44.2 | -0.775 |
| 24 | refit_v9 | -0.00625828 | -0.00605922 | 0.00419922 | -0.00439827 | 43 | -0.71875 |
| 24 | v11_combined | -0.00112558 | 0.00190984 | -0.00369141 | 0.000655988 | -37.8 | 0.125 |
| 24 | fixed_certified | -0.00868207 | 0.00296642 | -0.0156641 | 0.00401557 | -160.4 | 0.5375 |
| 24 | fixed_supervised | -0.0046991 | 0.00704498 | -0.0156641 | 0.00391998 | -160.4 | 0.5375 |
| 96 | frozen_v10 | -0.0274198 | -0.0161375 | 0.0166016 | -0.0278839 | 170 | -1.19375 |
| 96 | early_anchor | -0.0233567 | -0.0161375 | 0.0166016 | -0.0238208 | 170 | -1.19375 |
| 96 | refit_v9 | -0.0273979 | -0.0152329 | 0.0162305 | -0.0283955 | 166.2 | -1.0875 |
| 96 | v11_combined | -0.0109063 | -0.00120045 | 0.00421875 | -0.0139246 | 43.2 | -0.45625 |
| 96 | fixed_certified | -0.00835937 | 0 | -0.00835938 | 0 | -85.6 | -0.01875 |
| 96 | fixed_supervised | -0.00466318 | 0.00407856 | -0.00835938 | -0.000382365 | -85.6 | -0.01875 |

새 방식이 개선한 부분은 terminal risk 자체인지, 적은 구매인지, 서비스 시작이 빨라진 효과인지 이 분해로 구별해야 한다. fixed512는 한 번의 응답으로 모든 라벨을 받으므로 지연이 커질수록 강한 대조가 된다. v12가 sequential anchor보다 낫더라도 단일배치 대조를 이겼다는 결론은 별도 비교가 통과해야 한다.

### 6. 실제 선택 경로와 약한 사전분포 문제

| label_delay | outer_plan | inner_plan | cases |
| --- | --- | --- | --- |
| 0 | anchor | none | 75 |
| 0 | jump128 | none | 5 |
| 0 | jump512 | none | 4 |
| 0 | probe32 | anchor | 42 |
| 0 | probe32 | jump128 | 3 |
| 0 | probe32 | jump512 | 3 |
| 0 | probe32 | stop | 15 |
| 0 | stop | none | 13 |
| 24 | anchor | none | 19 |
| 24 | jump128 | none | 5 |
| 24 | jump512 | none | 60 |
| 24 | probe32 | anchor | 38 |
| 24 | probe32 | jump128 | 3 |
| 24 | probe32 | jump512 | 7 |
| 24 | probe32 | stop | 15 |
| 24 | stop | none | 13 |
| 96 | anchor | none | 8 |
| 96 | jump128 | none | 8 |
| 96 | jump512 | none | 129 |
| 96 | probe32 | anchor | 2 |
| 96 | probe32 | stop | 2 |
| 96 | stop | none | 11 |

각 지연의 총 조건수는160이다. 다음 표는 delay0에서 v11 대비 열 조건의 변화를 보여준다.

| operator | scenario | delay | reference | J_difference | risk_difference | label_cost_difference | waiting_difference | labels_difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strong_control | combined_prior_law_shift | 0 | v11_combined | 0 | 0 | 0 | 0 | 0 |
| strong_control | partial_law_shift | 0 | v11_combined | -0.00104068 | 0.00364682 | -0.0046875 | 0 | -48 |
| strong_control | prior_shift | 0 | v11_combined | -0.0029176 | 0.00821521 | -0.0111328 | 0 | -114 |
| strong_control | same_events_law_shift | 0 | v11_combined | -0.00872055 | 0.00241227 | -0.0111328 | 0 | -114 |
| strong_control | stable | 0 | v11_combined | 0.000585938 | 0 | 0.000585937 | 0 | 6 |
| weak_original | combined_prior_law_shift | 0 | v11_combined | 0.012188 | 0.0151177 | -0.00292969 | 0 | -30 |
| weak_original | partial_law_shift | 0 | v11_combined | 0 | 0 | 0 | 0 | 0 |
| weak_original | prior_shift | 0 | v11_combined | 0.0165707 | 0.0277035 | -0.0111328 | 0 | -114 |
| weak_original | same_events_law_shift | 0 | v11_combined | -0.0161062 | 0.00498758 | -0.0210937 | 0 | -216 |
| weak_original | stable | 0 | v11_combined | -0.0123047 | 0 | -0.0123047 | 0 | -126 |

핵심 잔여 실패는 weak prior-shift다. delay0에서 v11의 평균488라벨을 v12가374개로 줄였으나 terminal risk가0.027703 악화되어 J도0.016571 나빠졌다. v12는16seed 중3개가32개에서 인증 없이 멈췄고, v11은 해당 조기종료가0개였다. 반대로 weak same-events-law-shift에서는216라벨을 줄여 J가0.016106 좋아졌으며 weak stable에서도126라벨을 줄여0.012305 좋아졌다. 전체 평균에서 과잉구매를 줄인 개선과 weak prior-shift의 과소구매 악화가 상쇄되는 구조다.

prior-shift와 same-events-law-shift는 n0의 관측이 같도록 구성한 조건이다. 독립 검토에서 모든 seed/operator/delay의 첫 선택이 같다는 점을 확인했다. 따라서 n0에서 숨은 scenario를 알아냈다는 주장은 할 수 없다. probe32가 선택되었을 때만 paid 라벨의 현재 audit/fit 통계로 이후 경로를 달리 정할 수 있다. weak-prior의 구매 증가 또는 early abandonment 감소는 해당 조건의 실제 J 및 risk와 함께 평가해야 한다.

### 7. 조기서비스와 지연 반영의 별도 대조

| delay | candidate | reference | difference | p_unadjusted | wins | ties | losses |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | early_anchor | frozen_v10 | 0 | 1 | 0 | 16 | 0 |
| 0 | v12 | early_anchor | -0.0036194 | 0.142724 | 11 | 2 | 3 |
| 0 | v12 | v12_no_early | 0 | 1 | 0 | 16 | 0 |
| 0 | v12 | v12_latency_blind | 0 | 1 | 0 | 16 | 0 |
| 0 | v12 | v12_guard0 | 0 | 1 | 0 | 16 | 0 |
| 0 | v12 | v12_no_probe | -0.00055947 | 0.199607 | 5 | 9 | 2 |
| 24 | early_anchor | frozen_v10 | -0.00165425 | 0.00126511 | 14 | 2 | 0 |
| 24 | v12 | early_anchor | -0.00534469 | 0.0814409 | 9 | 0 | 7 |
| 24 | v12 | v12_no_early | -0.000770863 | 0.00433311 | 9 | 7 | 0 |
| 24 | v12 | v12_latency_blind | -0.00282807 | 0.113401 | 8 | 3 | 5 |
| 24 | v12 | v12_guard0 | 0 | 1 | 0 | 16 | 0 |
| 24 | v12 | v12_no_probe | -0.000572139 | 0.0831899 | 8 | 6 | 2 |
| 96 | early_anchor | frozen_v10 | -0.00406305 | 0.00505606 | 13 | 3 | 0 |
| 96 | v12 | early_anchor | -0.0233567 | 1.92544e-06 | 16 | 0 | 0 |
| 96 | v12 | v12_no_early | 0 | 1 | 0 | 16 | 0 |
| 96 | v12 | v12_latency_blind | -0.0212151 | 1.42353e-06 | 15 | 0 | 1 |
| 96 | v12 | v12_guard0 | -1.95312e-05 | 0.872068 | 2 | 12 | 2 |
| 96 | v12 | v12_no_probe | 1.95313e-05 | 0.33317 | 0 | 15 | 1 |

early_anchor와 frozen_v10은 구매 prefix, 응답 횟수, 최종 forecast가 정확히 같은 대조다. v12와 v12_no_early도 동일한 구매 trace에서 기다리는 동안의 서비스 snapshot만 바꾼다. 이 두 비교가 조기서비스의 직접 효과다.

v12_latency_blind는 delay0에서 선택한 설정과 가치모델, anchor의 delay0 결정을 사용하면서 실제 서비스 계산에는 해당 지연을 청구한다. 따라서 서비스시간을 가치판단에 넣는 효과를 본다. v12_guard0은 사전학습된 kappa0 내부/외부 모델을 일관되게 쓰고, v12_no_probe는 동일한 외부 값 모델에서 probe 선택지만 제거한다. 이 ablation들은 사후 기본정책 교체에 쓰지 않았다. 위 검정은 탐색적이며 별도 다중검정 보정은 하지 않았다.

delay96에서는160조건 중129개가 직접512 배치를 선택했다. latency_blind 대비 J 차이-0.021215는 뚜렷했지만, 조기서비스 ablation은 정확히0이고 kappa0.1 대비 kappa0의 이득은 약0.000020, p=0.872에 그쳤다. 따라서 이번 큰 지연 성과의 주된 근거는 완결정책의 지연비용을 반영해 배치를 크게 만든 결정이다. 불확실성 패널티나 새로운 probe 판단이 주된 개선 원인이라고 주장할 수 없다.

### 8. 공통 상태의 예측오차

| delay | stage | prediction | n_rows | independent_seeds | MAE | RMSE | bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | inner | predicted_raw | 480 | 16 | 0.0629913 | 0.107726 | -0.00038223 |
| 0 | inner | predicted_calibrated | 480 | 16 | 0.0620165 | 0.108232 | -0.00705804 |
| 0 | outer | predicted_raw | 640 | 16 | 0.0748165 | 0.156854 | 0.000988444 |
| 0 | outer | predicted_calibrated | 640 | 16 | 0.0748577 | 0.156902 | 0.0016394 |
| 24 | inner | predicted_raw | 480 | 16 | 0.0592269 | 0.101292 | -0.00113182 |
| 24 | inner | predicted_calibrated | 480 | 16 | 0.0583833 | 0.10188 | -0.00815502 |
| 24 | outer | predicted_raw | 640 | 16 | 0.0717984 | 0.150843 | 0.00075274 |
| 24 | outer | predicted_calibrated | 640 | 16 | 0.0716995 | 0.150882 | 0.000680295 |
| 96 | inner | predicted_raw | 480 | 16 | 0.0499477 | 0.0837729 | -0.00251478 |
| 96 | inner | predicted_calibrated | 480 | 16 | 0.0493734 | 0.0842038 | -0.00626798 |
| 96 | outer | predicted_raw | 640 | 16 | 0.0665734 | 0.134052 | 0.000445389 |
| 96 | outer | predicted_calibrated | 640 | 16 | 0.0666541 | 0.134121 | -0.00203453 |

모든 case의 같은 n0 또는 n32 상태에서 완결정책 비용차이를 평가했다. 실제 방문한 상태만 비교하여 생길 선택 편향을 피한 진단이다. 각 행의 예측 개수는 독립 표본수가 아니며 독립 seed는16이다. raw와 calibrated는 같은 모델의 편향보정 전후다. v11의 one-step gain과 target 정의가 다르므로 이 표를 v11 gain 회귀보다 정확해졌다는 직접 증거로 사용하지 않는다. 불확실성 패널티가 실제 행동과 J에 도움이 되는지는 위 guard0 대조로 확인한다.

실제 final의 여섯 stage/delay 조합 모두에서 잔차 평균보정 후 RMSE는 조금 나빠졌다. 내부 n32의 MAE는 줄었지만 외부 n0의 MAE는 일관되게 좋아지지 않았다. 보정 기법의 보편적 정확도 개선은 확인되지 않았으며, 이 실패를 그대로 남겼다.

### 9. 검증과 재현

개발 전 사전검사 216개, 최종검사 81개를 통과했다. 실제 첫 final seed 1270103의 관측과 인증을 새로 생성하여 모든 수치, metadata, case, policy trace가 일치함을 확인했다. 저장된 학습/보정 경로에서 값 모델 전체를 다시 학습하여 잠긴 모델과 정확히 일치함을 확인했다.

별도 reviewer는 policy runtime 함수를 import하지 않고 모든 5280개 일반정책 trace와 480개 supervised row의 목적값을 다시 계산했다. 최대 절대 계산차이는 4.44e-16였다. 미래/미성숙 snapshot 서비스 위반은 0건이다.

최종 감사행 5120개 중 비어 있지 않은 bound는 3840개이며 관측된 bound 실패는 0건이었다. 인증정책의 관측된 최종 risk harm row는 0개, 서비스 harm segment는 0개였다. 실패0건은 모집단 실패확률0을 뜻하지 않는다.

실행 시간은 개발 182.42초, final 28.96초, 첫 seed 실제 재생성 2.13초다. CPU에서 BLAS/OpenMP thread1로 실행했다. v1-v11은 읽기 전용 의존성이고 소스/모델 hash를 확인했다.

### 10. 비용 계약과 해석 한계

J는 새 runtime 구매라벨만0.1/1024 단가로 청구한다. 역사 channel8192와 독립 p0 추정256, 합8448개는 별도 bank로 기록하며 J에 다시 청구하지 않았다. 오프라인 값 학습, calibration, selection의 개발자료도 J 밖이다. 모든 구매를 총계로 합친 cold-start 비용의 우월성을 뜻하지 않는다.

fixed_supervised의 역사라벨0 metadata는 terminal predictor fitting의 요구량이다. 지연 중에는 다른 방법과 동일한 역사 baseline을 서비스하는 조건을 물려받았다. 따라서 지연이 있는 실험 전체를 역사자료 없이 수행했다고 해석하면 안 된다. 이 warm-start 조건을 INDEPENDENT_REVIEW.json에도 명시했다.

방법론상 성과는 완결정책의 비용을 직접 학습하고 학습된 후속정책의 자기평가를 피하도록 seed 역할을 분리하며, 기존 인증계약을 유지한 채 anchor 이탈을 제한하는 구현이다. 이것만으로 새로운 인증 정리, 전역 최적 구매정책, 모든 지연이나 실제 배포분포에서의 우월성이 확보되는 것은 아니다. 최종 수치가 통과한 비교와 통과하지 못한 비교를 함께 보존했다.

### 11. 선행연구와 관계

Adachi et al. (AISTATS2024)은 batch 크기에 따른 비용과 속도의 동적 교환관계를 다룬다. v12는 그 문제의식을 유한 certificate prefix와 실제 서비스 horizon으로 구체화했으며 논문의 quadrature 알고리즘을 구현했다고 주장하지 않는다.

Laroche et al. (ICML2019)의 SPIBB는 불확실성이 큰 상태에서 baseline에 의존하는 정책개선과 별도의 이론적 보장을 제시한다. v12의 anchor 복귀는 개념적으로 관련되지만 ridge 잔차 패널티가 SPIBB의 보장 조건을 충족한다는 주장은 없다.

Cawley and Talbot (JMLR2010)은 유한 선택자료에서 모델선택 자체의 과적합을 다룬다. v12는 내부/외부 학습, 보정, 선택, final seed를 분리했지만16selection의 불확실성이 사라진 것은 아니다.

1. [https://proceedings.mlr.press/v238/adachi24b.html](https://proceedings.mlr.press/v238/adachi24b.html)
2. [https://proceedings.mlr.press/v97/laroche19a.html](https://proceedings.mlr.press/v97/laroche19a.html)
3. [https://www.jmlr.org/papers/v11/cawley10a.html](https://www.jmlr.org/papers/v11/cawley10a.html)

### 12. 근거 파일

protocol.json, source_lock.json, policy_lock.json: 사전 계약과 잠금.

development/TRAINING_PROVENANCE.json, training_policy_targets.csv, calibration_residuals.csv, selection_rows.csv, selection.json: 자료 역할과 선택 근거.

results/evaluation_raw_observations.json.gz, evaluation_cases.json.gz, evaluation_audit_rows.csv, policy_traces.json.gz, policy_rows.csv, per_seed.csv, primary_comparisons.csv: 새 관측부터 최종 검정까지의 원자료.

results/cost_decomposition.csv, cell_cost_decomposition.csv, selected_plan_counts.csv, common_state_prediction_rows.csv, prediction_error_summary.csv: 구조적 결과 분석.

PRECHECK.json, VERIFICATION.json, INDEPENDENT_REVIEW.json, reproduction/: 유효성 검사와 첫 seed 실제 재생성.

PROVENANCE_ERRATA.json: 원 잠금 metadata를 보존한 후보 재추정 실행 사실의 명확화.


# 부록 4. PhysicalTwin-Audit

## PhysicalTwin-Audit v12 결과

### 결론

IID 신규 집중 인증 채택 판정은 True, 상관 Gaussian 판정은 True다. 이는 실험상 정책 채택 판정이며 실제 장비 배포가 아니다. 각각 v11의 같은 총144 pair 정책을 기준으로1%실용 개선과 사전 Holm 기준을 확인했다.

source prior를 더 복잡하게 만들지 않았다. target-only 예산의 장점을 유지하고, 감사 전에 full-target gray7 하나를 지정하거나 네 후보의 오류 예산을 .1/.7/.1/.1로 나누어 검정력을 집중하는 방법을 비교했다. 개발에서 IID와 상관 조건 모두 singleton이 선택됐다. 새 최종16개 seed에서 이 선택을 바꾸지 않았다.

### 사전 설계와 공정한 비교

모든 menu는 기존12점이며 가중치는 균일하다. 새 정책은 기존 네 후보로 계산한 측정 allocation을 그대로 사용한다. 따라서 계측 도메인이나 측정 비용을 몰래 바꾸지 않는다. singleton은 audit 전에 full-target gray7을 한 개 지정하고 나머지 세 후보의 audit 선택권을 포기한다. 선택권 감소와 더 작은 임계값의 tradeoff가 새 비교의 대상이다.

IID는 target108+audit36=144 pair를 유지한다. 상관 조건은 target72+audit72=144 pair다. 같은 target72/target36 후보 및 같은 menu의 block3와 block6도 추가했다. 두 정책의 후보 예측 hash는 전부 동일하다. block3는72+36=108 pair, block6는72+72=144 pair여서 이 대조는 추가36 audit pair의 효과이며 비용 일치 실험은 아니다. 기존 legacy144와 target108+audit36도 보존했다.

한 pair는 두 physical rollout이다. source72가 필요한 legacy는 실제 정책 비용에 source72를 포함한다. unchecked72/108/144는 gray7 제약모형을 그대로 사용하며 별도 audit만 생략한 강한 정확도 대조다.

| 같은 총예산 비교 | 후보 | 기준 | 총 pair |
|---|---|---|---:|
| IID 집중 검정 | target108 singleton+audit36 | target108 네 후보 joint+audit36 | 양쪽144 |
| 상관 집중 검정 | target72 singleton+audit72 | target72 네 후보 block6+audit72 | 양쪽144 |

| 반복 수 분리 비교 | fit 후보 | audit | 총 pair |
|---|---|---:|---:|
| block3 | 동일 target72와 target36의 gray4/7 |12점×3=36 |108 |
| block6 | 동일 target72와 target36의 gray4/7 |12점×6=72 |144 |

### 인증 수식과 범위

고정된 correction d와 menu 가중치 w에 대해 B=Σwᵢdᵢ², g=Σwᵢdᵢ(μᵢ−rᵢ)로 두면 실제 menu MSE 차이는 Bλ²−2gλ이다. 독립 감사에서 g의 하한 L을 만들고 λ=clip(L/B,0,1)를 선택한다. Bλ²−2Lλ<−10⁻⁵인 경우만 반영한다. L≤g인 사건에서 모든 선택 λ의 고정 menu 상대 MSE 보증이 성립한다.

IID는 독립·등분산 Gaussian 감사의 미지 공통분산을 pooled 추정하고 df24를 쓴다. block은 서로 독립인12차원 Gaussian 반복 vector를 가정하며 vector 내부 상관은 임의여도 된다.3회/6회 vector는 df2/5다. singleton은 t(1−.025,df), 가중 네 후보는 t(1−.025wₖ,df)를 사용하며 오류 예산 합은 .025다. 이 t·Bonferroni 원리는 기존 방법론이다. 연속 도메인 MAE, 임의 꼬리분포, 장비 안전의 보증으로 확대하지 않는다.

### 개발 선택

| contract | strategy | method | mean_response_mae_kwh |
| --- | --- | --- | --- |
| iid | singleton | iid_singleton | 0.027661783 |
| iid | weighted | iid_weighted | 0.028159415 |
| corr | singleton | corr_singleton | 0.026984249 |
| corr | weighted | corr_weighted | 0.027338144 |

개발 seed는1280103+137i, i=0..3이다. 개발 기준은 지정 noise scope와12셀에서의 연속 response MAE 평균이다. 최종 seed는1290103+137i, i=0..15이며 source·protocol·선택값·precheck와 의존성 hash를 최종 전에 고정했다.

### 사전 지정 최종 비교

| id | candidate_mean | reference_mean | relative_change_percent | ci95_low | ci95_high | p_t_holm | wins | losses | practical_confirmed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| iid_focused_vs_family | 0.026091478 | 0.026681795 | -2.212433 | -0.00089463396 | -0.00028599971 | 0.00091326858 | 15 | 1 | True |
| iid_focused_vs_unchecked72 | 0.026091478 | 0.023987109 | 8.7729156 | 0.0010991344 | 0.0031096033 | 0.00091326858 | 2 | 14 | False |
| corr_focused_vs_family | 0.026191887 | 0.027569943 | -4.9984018 | -0.0019714498 | -0.00078466329 | 0.0003490585 | 15 | 1 | True |
| same_candidates_block6_vs_block3 | 0.027569943 | 0.03950634 | -30.213876 | -0.015894261 | -0.0079785317 | 3.4103111e-05 | 16 | 0 | True |
| corr_focused_vs_unchecked72 | 0.026191887 | 0.023987109 | 9.1915089 | 0.001233649 | 0.0031759056 | 0.0003490585 | 0 | 16 | False |

낮은 MAE가 좋다. 모든 CI는 차이의 pointwise95%구간이다. 실용 판정에는 candidate−.99reference의 family-Bonferroni 단측95%상한과 Holm t<.05를 함께 썼다. IID2개와 correlated3개 family 내부를 따로 보정했고 두 family 전체의 공동FWER를 주장하지 않는다. t/sign 검정의 표본단위는 셀을 먼저 평균한16개 seed다.

### 조건별 성능과 연속 도메인 손해

| contract | cell | candidate_MAE | reference_MAE | relative_change_percent |
| --- | --- | --- | --- | --- |
| iid | degradation_only | 0.049732769 | 0.050052345 | -0.63848433 |
| iid | matched | 0.017008711 | 0.017546769 | -3.0664188 |
| iid | temperature_and_degradation | 0.020235166 | 0.020785426 | -2.6473381 |
| iid | temperature_only | 0.017389268 | 0.018342641 | -5.1975778 |
| correlated | degradation_only | 0.049764862 | 0.050690958 | -1.8269451 |
| correlated | matched | 0.017083604 | 0.018406365 | -7.1864283 |
| correlated | temperature_and_degradation | 0.020686743 | 0.021464953 | -3.6254893 |
| correlated | temperature_only | 0.017232338 | 0.019717498 | -12.603832 |

| contract | cases | continuous_MAE_harm_cases | maximum_MAE_harm |
| --- | --- | --- | --- |
| iid | 384 | 0 | 0 |
| correlated | 192 | 0 | 0 |

위 연속 MAE 손해 건수는 frozen physics 대비 평가다. 인증의 harmful_adoption은 고정 menu MSE 기준이므로 두 수치가 달라도 모순이 아니다. 실제 결과에서 손해가0인 구간도 모든 새 도메인에서 무손해임을 뜻하지 않는다. unchecked 대조와의 성능·측정비 차이는 primary 및 per_seed 원자료에 보존했다.

### 상관 조건 채택률

| method | n | accepted | lambda_mean | harm | contract_valid |
| --- | --- | --- | --- | --- | --- |
| legacy_block3 | 192 | 131 | 0.44171087 | 0 | True |
| legacy_joint | 192 | 179 | 0.7144326 | 0 | False |
| selected_corr | 192 | 185 | 0.75177935 | 0 | True |
| selected_iid | 192 | 183 | 0.75428778 | 0 | False |
| target108_block3 | 192 | 131 | 0.41510796 | 0 | True |
| target108_joint | 192 | 183 | 0.74604886 | 0 | False |
| target72_block3 | 192 | 132 | 0.40429872 | 0 | True |
| target72_block6 | 192 | 183 | 0.71112469 | 0 | True |

### 새 calibration

| noise_mode | method | geometry | independent_trials | failure_rate | accepted_rate | harm_rate | harm_cp95_high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gaussian_nominal | joint36 | beneficial | 20000 | 0.0244 | 1 | 0 | 0.00018442696 |
| gaussian_nominal | joint36 | near_zero | 20000 | 0.0244 | 0.0077 | 0.0077 | 0.0090107689 |
| gaussian_nominal | joint36 | adversarial | 20000 | 0.0244 | 0.00315 | 0.00315 | 0.0040284438 |
| gaussian_nominal | selected_iid36 | beneficial | 20000 | 0.02455 | 1 | 0 | 0.00018442696 |
| gaussian_nominal | selected_iid36 | near_zero | 20000 | 0.02455 | 0.00775 | 0.00775 | 0.0090646471 |
| gaussian_nominal | selected_iid36 | adversarial | 20000 | 0.02455 | 0.0037 | 0.0037 | 0.0046428151 |
| gaussian_correlated | block36 | beneficial | 20000 | 0.00955 | 0.12315 | 0 | 0.00018442696 |
| gaussian_correlated | block36 | near_zero | 20000 | 0.00955 | 0.00735 | 0.00735 | 0.0086332537 |
| gaussian_correlated | block36 | adversarial | 20000 | 0.00955 | 0.0065 | 0.0065 | 0.0077135154 |
| gaussian_correlated | block72 | beneficial | 20000 | 0.00675 | 0.65645 | 0 | 0.00018442696 |
| gaussian_correlated | block72 | near_zero | 20000 | 0.00675 | 0.00395 | 0.00395 | 0.0049204824 |
| gaussian_correlated | block72 | adversarial | 20000 | 0.00675 | 0.00285 | 0.00285 | 0.0036909495 |
| gaussian_correlated | selected_corr72 | beneficial | 20000 | 0.0231 | 0.80745 | 0 | 0.00018442696 |
| gaussian_correlated | selected_corr72 | near_zero | 20000 | 0.0231 | 0.0138 | 0.0138 | 0.015514391 |
| gaussian_correlated | selected_corr72 | adversarial | 20000 | 0.0231 | 0.01095 | 0.01095 | 0.0124906 |

고정 기하에 새 seed1297401을 사용해 noise별20000회 실행했다. beneficial,near_zero,adversarial을 모두 확인한다. 세 truth geometry는 같은 noise와 event를 공유하므로 독립 event 시행 수를 세 배로 세지 않는다. 명목 .025는 확률 상한이며 유효 계약에서도 드문 실제 harm이 가능하다. correlated에서 pooled IID 방법의 결과는 가정 위반 대조이며 유효한 인증으로 보고하지 않는다. t4는 모든 Gaussian 계약 밖의 stress 결과다.

상관 조건에서 block72 네 후보의 event failure .675%가 singleton의2.310%로 증가했다. beneficial 채택은65.645%에서80.745%로 증가했지만, near_zero harm도 .395%에서1.380%, adversarial harm도 .285%에서1.095%로 증가했다. 둘 다 같은 명목2.5%계약을 만족하는 설계지만, 보수성을 줄인 성능 향상을 실제 희귀 손해 확률까지 감소한 것으로 해석하면 안 된다.

### 검증과 재현

검증 8개 통과. 원시 성능 12480행, certificate 7680행이다. 같은후보 block3/6, 정책별 구매수, 제약·anchor, 감사 전 계획·모형 lock, 미구매 감사값 poison 불변성과 truth/test 제외 API, seed 단위 통계와 Holm, 첫 최종 seed와 새 calibration의 독립 과정 재현을 확인했다. 최종 결과를 보고 parameter를 바꾸지 않았다.

### 근거 문헌

- NIST, Confidence Limits for the Mean: [https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm)
- Wasserman and Roeder, Weighted Hypothesis Testing,2006: [https://www.stat.cmu.edu/tr/tr830/tr830.pdf](https://www.stat.cmu.edu/tr/tr830/tr830.pdf)

본 실험의 수치 근거는 results/per_seed.csv, primary_comparisons.csv, certificates.csv, candidate_bounds.csv, audit_plans.csv, query_ledger.csv.gz, policy_footprints.csv.gz와 independent_calibration.csv다.


# 부록 5. TwinResolve-Interval

## TwinResolve-Interval v12 구현과 결과

### 1. 적용 판단

최종 기본값은 `latent_direct`다. 새 보정 제어기는 구현·독립 검증했지만, 사전에 정한 두 track 모두의 실용 개선 조건을 통과하지 못했다. 운영 배포는 하지 않았다.

개발에서 선택한 방식은 `guard_conditional_c0p0`, 공통 표준오차 벌점은 c=0다. 외부 interval score는 기존 v11 global 보정보다 약2.40% 낮아졌지만, latent-direct보다 약0.119% 높았다. Controlled에서는 direct보다 약0.406% 낮아졌지만 .5% 실용 개선의 동시 신뢰구간을 통과하지 못했다. 기본값을 바꿀 근거와 기존 실패를 줄인 근거를 구분한다.

이 최종 seed 집합에서 기존 v11 global 보정의 direct 대비 외부 손해는 2.577052%였다. 따라서 손해 규모는 줄었으나 보정이 필요하다는 주장까지 입증한 것은 아니다. 모든 비교는 동일한 새 seed·동일한 target의 paired 결과다.

### 2. 보존한 부품과 바꾼 원인

잠재 상태공간 모형, AR(1) 대조, 원래의 release 지연2/8/24, 실제 issue 시점의 분위수, 물리 하한과 endpoint 순서 투영을 보존했다. 기존 v11 global .02, global .1, conditional .1, v10 경험적 보정과 직접 예측을 모두 같은 실행에 남겼다.

기존 실패는 coverage 개선과 proper interval score 개선이 일치하지 않고, 보정이 시작된 뒤 지속되는 손해를 초기120구간 평균만으로 놓친다는 것이었다. 이번에는 세 변경을 분리했다. 첫째, 처음120개 scored issue의 transient를 보정 학습 이력에서 제외한다. 둘째, 보정의 실제 과거 성능을 두 길이의 이력으로 계속 평가해 강도를0/.25/.5/1 중에서 선택한다. 셋째, global과 conditional을 동일 penalty .1, 동일 history, 동일 gate 벌점에서 비교한다.

### 3. 지연을 지키는 제어 규칙

보정 후보를 qᶜ, 직접 예측을 q⁰라 하고 qᵃ=q⁰+a(qᶜ−q⁰)로 둔다. a는0/.25/.5/1이다. 시점 t에서는 issue i의 정답이 i+24에 성숙한 경우만 쓴다. 해당 issue 당시 저장된 q⁰와 qᶜ를 평가하며 현재 계수로 과거 예측을 다시 만들지 않는다.

평가 손실은 alpha=.2 interval score다. 폭에 하단·상단 miss distance 각각10배를 더한다. 각 후보의 이익은 IS(q⁰)−IS(qᵃ)이고, 최근48개 및144개의 유효한 성숙 issue를 각각24개씩 묶는다. 각 이력에서 평균 이익에서 c배의 block 평균 표준오차와 direct score의 .25%를 빼고, 두 이력 중 작은 값을 선택 점수로 쓴다. direct의 점수는0이며, 최대 점수 후보가 음수이면 direct를 유지한다.

여기서 개발 선택 c=0은 중요한 결과다. 최종 정책에서 표준오차 벌점은 실제로 꺼져 있다. 두 이력의 최소 평균 이익과 .25% margin만 남는다. 이를 통계적 신뢰 하한, 안전한 정책 개선 정리, time-uniform 위험 보장으로 부르지 않는다. c가 양수인 후보도 자기상관 아래 단순 block 표준오차를 사용하므로 그런 정리가 자동 성립하지 않는다.

새 보정은 clock231에 처음 학습 가능하고, gate는 clock302에 처음 활성화 가능하다. Controlled의 scored origin600개 중 처음278개, 약46.33%는 정확히 direct다. 결측 target이 있으면 더 늦어진다. 이는 평가기간 전체에서 보정이 작동했다고 해석할 수 없다는 뜻이며, 짧은 실험에서 큰 초기 대기 구간을 제거해 성능을 부풀리지 않았다.

### 4. 개발 선택과 고정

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

### 5. 사전 지정 주요 비교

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

### 6. score·coverage·활성도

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

### 7. 시간 구간 진단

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

### 8. 검증과 실제 재현 범위

사전 계약 검사12개를 통과했다. 미래 최종 정답과 미래 candidate를 바꾸어도 현재 출력이 바뀌지 않는지, 결측 target이 clock을 압축하지 않는지, 단위 변환이 gate 선택을 바꾸지 않는지, 물리 하한과 순서를 확인했다. 전체 pipeline에서도 미래 target 교란 불변성을 검사했다.

최종 예측 원자료에서 1920개 metric row의 score·폭·양쪽 penalty·coverage·표본 수를 독립 재계산했다. Optimizer 16000행과 gate 11372행의 성숙 시점을 확인했다. 최종 optimizer 실패는 0개다. 수치적 최적화의 전역 최적성은 주장하지 않는다.

10개 primary contrast의 seed pairing, 평균, t·sign, Holm 및 실용 상한과 채택 판정을 별도 수식으로 다시 계산했다. 첫 최종 seed를 생성기·분포 적합부터 재실행했고 190개 저장 배열을 비교했다. 최대 절대 차이는 0다. 반복 실행을 새로운 통계 표본으로 더하지 않았다.

별도 검토자가 methods.py·run.py·protocol·검사기를 읽고 issue 시점과 native 변환, 개발 선택, phase 평균 범위를 확인했다. 검토 기록은 ../physical/CROSS_REVIEW_TWIN.json에 있다. 소스 hash는 protocol_lock.json, 전체 원자료는 results/checkpoints에 있다.

### 9. 연구 가치와 다음 확인 조건

이번 결과의 가치는 동일 penalty 비교로 feature 효과의 혼동을 줄이고, 과거에 발생한 보정 손해를 지연을 지킨 제어로 대부분 제거한 데 있다. 일반적인 새 보정 정리나 논문 최초성의 근거는 아니다. 다음 단계에서 우선 필요한 증거는 새로운 가구·기간과 더 긴 예측 구간에서 direct 대비 개선이 재현되는가다. 같은 최종 자료에 gate를 더 조정하는 것은 그 증거를 제공하지 못한다.

보정이 직접 예측보다 낫다는 실용 증거가 없는 상태에서 복잡한 conditional 보정을 기본값으로 늘리지 않는다. 현재 사용 가능한 기본값은 direct이며, 새 제어기와 실패 분석은 연구 후보로 보존한다.

### 10. 근거 문헌

- [Flaspohler 등, Online Learning with Optimism and Delay,2021](https://proceedings.mlr.press/v139/flaspohler21a.html): 지연된 손실의 온라인 학습 선행연구. 본 gate는 DORM/DORM+의 재현이 아니며 원 논문의 regret 보장을 갖지 않는다.
- [Areces 등, Online Conformal Prediction via Online Optimization,2025](https://proceedings.mlr.press/v267/areces25a.html): 온라인 quantile 보정 선행연구. 본 gate에 원 논문의 coverage 정리를 적용하지 않는다.
- [Gneiting와 Raftery, Strictly Proper Scoring Rules, Prediction, and Estimation,2007](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf): 예측 평가의 proper score 근거.
- [Cawley와 Talbot, On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation,2010](https://www.jmlr.org/papers/v11/cawley10a.html): 개발 선택과 성능 평가를 분리하는 근거.

자체 실험 수치의 직접 근거는 results/per_seed.csv, phase_per_seed.csv, primary_comparisons.csv, optimizer.csv, gate_decisions.csv, checkpoints의 예측 배열이다.


# 부록 6. 통합 최초 기록과 정정

# 통합 검증 도구의 초기 기록과 정정

## 1. 과거 seed 충돌 탐지기의 문자열 경계

| 구분 | 기록 |
| --- | --- |
| 최초 검사 | 숫자 앞뒤에 다른 숫자가 없으면 신규 seed의 과거 출현으로 처리했다. v10 DeviceGuard CSV 3개에서 1221473이 탐지되어 검사가 실패했다. |
| 실제 원문 | current_evidence_digest 값 1221473e068336279133df27f11ecf8674caa286f673808ff2095092dd6e3dcd의 앞 7자리였으며, 해당 행의 seed는 41103이었다. |
| 수정 | 숫자뿐 아니라 영문자·밑줄·소수점에 붙은 부분 문자열도 제외하여 독립된 정수 token만 검색한다. |
| 영향 | 과거 파일의 SHA256 검증은 최초부터 모두 통과했다. 실험 seed, 과학적 소스, 모델 선택, 결과값을 바꾸지 않았다. 충돌 검사의 오탐만 바로잡았다. |
| 최초 파일 | initial/check_provenance_initial.py, initial/PROVENANCE_VERIFICATION_INITIAL.json |

최종 검사는 수정된 검사기로 다시 수행한다. 문자열 검색은 저장된 과거 코드·설정·결과에 명시된 seed 출현을 확인하는 검사이며, 모든 가능한 난수 스트림의 수학적 독립성을 증명하지 않는다.

## 2. DeviceGuard-Sense 진행 설명의 범위

| 구분 | 문구와 의미 |
| --- | --- |
| 초기 진행 설명 | 기존 gate가 거절한 구매를 새 모델이 되살리지 못하도록 한다. |
| 정확한 설명 | 기존 state 승인과 base score>price 조건을 deployment 구매에서 유지한다. Monitor는 승인된 state에서 별도의 정보 확보용 구매를 할 수 있다. 모든 monitor 구매까지 기존 deployment 가격 거부로 금지한다는 뜻은 아니다. |
| horizon 설명 | Label이 마지막 잠재적 eligible deployment 결정 전에 성숙할 수 있는지 검사한다. 실제로 그 label이 성능을 높이거나 모델 변경에 사용된다는 보장은 아니다. |
| 영향 | 구현 변경이 아닌 표현 범위의 정정이다. 별도 비용, label 성숙, 중복 구매와 전체 cap은 원시 로그에서 검증한다. |

초기 진행 설명과 정밀한 최종 설명을 함께 보존했다.

## 3. 통합 보고서 검증 schema 매핑

| 구분 | 기록 |
| --- | --- |
| 최초 실행 | build_delivery.py가 모든 검증 JSON의 최상위 상태명을 passed로 가정해 KeyError: 'passed'로 중단됐다. |
| 원인 | DeviceGuard는 all_passed를 사용하고 나머지 네 프로젝트는 passed를 사용한다. Device의 실제 상태는 all_passed=true였다. |
| 첫 수정 | 두 명시적인 상태명을 매핑하고 모두 boolean true인지 확인했지만, Signal의 passed는 boolean이 아니라 완료된 검사 수81이므로 AssertionError로 중단됐다. |
| 최종 수정 | Device의 all_passed, Market·Physical·Twin의 passed boolean, Signal의 passed 정수와 checks 목록 길이 일치를 각각 확인한다. 성공값을 임의로 바꾸지 않고 원본 형식을 명시적으로 연결했다. |
| 영향 | 통합 보고서를 쓰기 전에 중단된 형식 연결 오류다. 모델·선택·실험·통계·승격 판단은 바뀌지 않았다. |
| 최초 파일 | initial/build_delivery_initial.py, initial/BUILD_DELIVERY_FAILURE.json |

두 번째 실행의 검증은 `passed=81`, `len(checks)=81`인 Signal을 bool true와 동일한 형식으로 가정해 실패했다. 해당 중간 소스는 initial/build_delivery_status_mapping_first_fix.py에 보존했다. 수정은 보고서 연결부에만 적용했다.

## 4. 출처 목록의 Markdown 경계

최초 SOURCES.json 추출은 URL을 label로 쓰는 Markdown 링크의 닫는 대괄호와 여는 소괄호를 URL 일부로 읽어21개 문자열을 만들었다. 보고서의 링크 자체는 정상이며, 목록 추출기만 Markdown 괄호에서 중단하도록 고쳤다. 올바른 고유 원전 URL은14개다. 최초 목록은 initial/SOURCES_INITIAL.json에 보존했다. 성능 결과와 보고서의 인용 내용은 바뀌지 않았다.

## 5. 통합 보고서 독립 검토에서 고친 두 범위

| 항목 | 최초 통합보고서 | 정정본 |
| --- | --- | --- |
| final 이전 잠금 | 소스·모델·선택값을 final 전에 잠갔다. | 과학 소스·정책 선택 규칙·설정과 개발 선택값을 잠갔다. Seed별 모델은 final 실행 중 평가/audit 전에 학습·고정할 수 있고, Device·Twin의 성숙 label 온라인 갱신과 Signal prefix fitting/audit는 허용된 절차대로 진행한다. |
| 비교의 역할 | 확증 비교는 총46개다. | 사전 지정 비교46개다. Signal은 지연0 주분석5개와 지연24/96 사전등록 stress10개를 구별한다. 통합표의 analysis_role에도 보존했다. |

원래 성능값·p·CI·실용 판정과 기본값은 바뀌지 않았다. 최초 보고서는 initial/REPORT_KO_before_scope_review.md, 해당 생성기와 검증 JSON은 같은 initial 폴더에 보존했다. 사용자에게 최초 보고서와 최종 정정본을 별도 파일로 함께 제공한다.


