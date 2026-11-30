# TwinResolve v11 독립 코드 검토

검토자는 SignalForge 구현 담당이며 TwinResolve의 최종 소스와 선택모형을 수정하지 않았다. 이 검토는 같은 작업공간의 별도 검토이고 외부기관 검증이 아니다. 전체 raw 통계 재집계와 첫 seed 재현은 통합 담당의 별도 검증 범위다.

## 결론

검토한 native-unit 목적함수, 지연 성숙 처리, 발행 당시 feature 보존, 물리 support·endpoint 순서 제약에서 실행을 무효화할 코드 오류를 발견하지 못했다. 실제 성능은 강한 latent_direct 대조군을 이기지 못했으며 기존 기본값 유지가 타당하다. 아래의 귀속·증거 단위 한계는 보고서에 남겨야 한다.

## 1. 목적함수와 단위

methods.py의40–53행은 native 단위 두 pinball loss의 합에 ridge를 더한다. alpha=.2로 고정된 현재 실험에서 interval score는 두 pinball 합의10배다. 이 배율은 최적화의 미정규화 부분에 상수이지만 regularization과의 상대 크기를 정하는 데 중요하며, 여기서는 penalty_rate를 개발에서 선택한 목적함수 정의를 그대로 사용했다.

109–118행은 standardized residual과 quantile을 각각 y×scale+center, q×scale+center로 바꾸고, offset은 native predictive sd를 곱한다. lambda_native=penalty_rate×std(cal)×scale이므로 단위를1000배 바꾸면 loss와 penalty가 함께1000배가 된다. Conditional slope는 intercept보다10배 더 강하게 수축한다.

Pinball의 quantile0.1/0.9는 코드에 고정되어 있고 현재 alpha=.2와 일치한다. 이 코드를 다른 alpha의 일반 목적함수라고 부르면 안 된다.

## 2. Analytic gradient의 별도 확인

기존10개 계약검사는 읽어서 확인했다. 추가로 독립 seed1872026, 표본47개의 fixture 두 개에서 finite difference와 analytic gradient를 대조했다. 하나는 support가 없는 경우, 다른 하나는 native support0, endpoint crossing, offset clipping이 활성화된 경우다. 최대절대오차는 각각2.0746e-10과5.2105e-10이었다. 임의연속 fixture의 kink 밖에서의 점검이며 모든 비미분점의 전역 수렴 증명은 아니다.

Projection은 먼저 support로 자른 뒤 두 endpoint를 정렬한다. Gradient는 정렬된 endpoint의 미분을 원래 좌표로 되돌린 뒤 support와 clipping의 활성 mask를 적용하므로 위 조각별 검사와 일치했다. L-BFGS-B를 사용하지만 정렬·clipping으로 인해 전역 convex 최적성까지 주장하지 않으며 실제 로그에도 그런 주장이 없다.

## 3. 성숙·발행·cold start

online_offsets는 clock t에서 i=t−24만 성숙 후보로 추가하고, i≥warmup24인 실제 scored forecast만 calibration history에 넣는다. 미래 target은 fit에 들어가지 않는다. Base endpoints, predictive scale, conditional feature는 원래 issue index로 저장되어 이후 현재 모형으로 다시 계산하지 않는다. 결측 target은 history에 추가되지 않으며 시간축을 압축하지 않는다.

완전 관측에서 첫 fit은 clock111이다. Issue24부터87까지64개 target이 성숙했을 때이며, scored origin으로는87번째 시점이다. 따라서 처음87개의 scored forecast는 설계상 보정0이다. First120 guard는 그중 대부분을 무보정 구간으로 포함하므로, 보정이 활성화된 직후120개 시점의 안정성 검증과 동일하지 않다. 결측이 있으면 시작은 더 늦어질 수 있다.

## 4. Conditional feature의 가용성

Feature는 intercept, 현재 predictive sd 대비 역사 std의 로그비, lag2 release의 innovation이다. t에서 읽는 release index는 t−2이고 비교 대상 mean/sd는 그 index의 발행 당시 값이다. 독립 fixture에서 release index79 이후를 크게 교란해도 clock80까지 feature가 정확히 같음을 추가로 확인했다. Index79의 release는 clock81에 처음 사용될 수 있다.

상속 oldcore.distributions도 각 release를 원래 lag2/8에, 최종 target을 lag24에만 필터에 넣는다. Historical calibration은 scored block 전에 이미 성숙한 부분이고24-origin gap의 retrospective 예측은 새 calibration history에 포함하지 않는다.

## 5. Zero fallback의 의미

각 rolling fit은 exactzero, 이전 계수, 유한한 optimizer 결과 중 현재 window의 penalized 목적함수가 가장 낮은 것을 선택한다. 최종 optimizer 기록의 목적값은 모두 해당 window의 zero 목적값 이하였고, 수렴 실패 표시는0개였다.

이는 과거 window에서의 최적화 방어장치다. 다음 시점의 interval score가 latent_direct 이하라는 안전 보장이나 coverage 보장이 아니다. 외부 결과가 악화된 사실과 모순되지 않는다.

## 6. 효과 귀속과 중복 기록

개발에서 global penalty는0.02, conditional penalty는0.1로 각각 선택됐다. 따라서 최종 conditional 대 global 개선에는 feature와 수축 강도의 변화가 함께 들어간다. Conditional feature 자체의 단독 효과로 해석할 수 없다. 같은0.1에서의 global/conditional 개발 차이는 매우 작았으나, 이를 새 최종 성능 근거로 바꾸어서도 안 된다.

최종 selected_primary는global002이며 latent_selected와 latent_pinball_global은 같은 fit 캐시를 재사용한다. Optimizer CSV는10560행이지만 method 이름을 제외한 고유 기록은7040행이다. Conditional3520개와 global3520개에 selected alias3520개가 더해진 것이다. Primary의 selected 대 direct와 global 대 direct도 같은 수치이므로 독립 성공 두 개로 세면 안 된다.

## 7. 통계·외부 근거

지정 조건을 seed 안에서 평균한 뒤16개 paired 값을 비교한다. Holm은 controlled4와 external4에서 따로 적용된다. Practical0.5%는 candidate−0.995×reference의 Bonferroni 동시95% 상한으로 확인한다. 외부16개 seed는 동일 가구1197개 target과 동일한 base model에 대한 새 모의 release 경로다. 새16가구나 새로운 외부 target series의 재현이 아니다.

최종 선택은 개발4seed에서 이루어졌고 final에서는 바뀌지 않았다. Selected global은 외부 latent_direct 대비 interval score가2.6074% 높아16/16시드에서 악화했다. Conditional은 selected global보다 좋아도 별도 강한 latent_direct보다 여전히 높은 평균 score다. 보정 목적함수를 proper score와 맞췄다는 사실만으로 예측 성능 개선을 얻었다고 말하면 안 된다.

## 8. 상속 metadata와 무수정 상태

Frozen protocol에는 과거 seeds와 'Only v10/twinresolve may be written' 문구 등 상속 필드가 남아 있다. 실제 run.py는 final_seeds85103+137i와v11/twinresolve 경로를 사용한다. minimum_half_width 같은 상속 설정도 새 direct quantile offset의 추가 최소폭 보장으로 사용하지 않는다. 이 내용은 원본 protocol을 바꾸지 않고 별도 errata에서 설명하는 것이 맞다.

검토 시 protocol_lock에 포함된6개 파일 hash가 모두 일치했다. 새로 추가한 것은 이 Markdown과 INDEPENDENT_REVIEW.json뿐이며 methods.py, run.py, test_contracts.py, protocol.json, selected_parameters.json과 final CSV는 수정하지 않았다.

주요 검토 근거: methods.py21–125행, run.py18–100행, test_contracts.py7–35행, selected_parameters.json, protocol_lock.json, results/optimizer.csv, results/primary_comparisons.csv, 상속 v10/twinresolve/core.py83–129행 및 prepared_final metadata.
