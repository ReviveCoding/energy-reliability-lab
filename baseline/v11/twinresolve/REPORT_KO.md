# TwinResolve v11 구현 및 평가

## 판정

실제 발행한 예측을 보존하고 정답이24시간 뒤 도착한 후에만 보정하는 새 구현을 완료했다. 그러나 개발에서 선택한 global 보정은 최종 외부 구간에서 latent-direct보다 interval score가2.607445% 나빴으며16개 release seed 모두 악화했다. 기준선은 latent-direct로 유지한다. 조건부·강한 축소 패키지도 평균2.241007로 latent-direct2.222629보다 나쁘다. 개발 선택을 최종 결과로 뒤집거나 보정계수를 다시 맞추지 않았다.

## 유지한 부분과 바꾼 부분

기존 latent Gaussian 상태공간 likelihood와 관측잡음R, provisional release2/8시간 동화, final24시간 도착 및 mature bias adaptation을 유지했다. Direct lower-truncated Gaussian quantile도 원래대로다. 개선 후보는 그 이후의 두 endpoint만 작게 보정한다.

각 실제 issue에서 base q.1/q.9, predictive scale, 그 시점에 알려진 feature를 보관한다. 과거 label은 issue24 이상이고 issue+24≤현재시각일 때만 사용한다. 처음24개 gap 예측은 내부 초기화일 뿐 실제발행이 아니므로 보정 이력에 넣지 않는다. 사용 가능한 정답64개가 쌓이기 전에는 offset0으로 기존 예측을 그대로 쓴다. 이후 최근256개에서24clock마다 다시 fit한다.

목적은 실제 전력단위의 두 pinball loss 평균에 offset ridge penalty를 더한 것이다. Penalty는 역사 calibration의 native 표준편차에 개발 선택율을 곱한다. Global은 endpoint별 절편만, conditional은 절편과 두 feature를 쓴다. Feature는 과거 scale에 대한 현재 predictive scale의 로그비, 현재 도착해 있는 lag2 release innovation이다. Slope penalty는 절편의10배이고 offset은±.6predictive-sd 안으로 제한한다.

각 history row에서 원단위 endpoint를 먼저 만들고, 물리 하한0 및 endpoint 순서 투영을 수행한 뒤 pinball을 계산한다. 현재 예측에도 같은 투영을 쓴다. L-BFGS-B의 조각별 analytic gradient를 사용하며 매 fit에서 exactzero와 직전 계수도 비교한다. 선택된 과거 penalized objective는 zero보다 커지지 않는다. 이것은 미래 손실이나 전역 최적성의 보장이 아니다.

α=.2 interval score는 두 pinball loss 합의10배다. 이 항등식과 native 단위를1000배 바꿀 때 손실·penalty·gradient가 함께1000배 바뀌는 성질을 검증했다. 현재 방식은 단순 표준화오차 분위수의 이름만 바꾼 구현이 아니다. 각 issue의 scale이 loss에 들어가고, shrinkage와 feature 및 실제 projection이 최적화 안에 있다. 기존 empirical calibration과 같은 issue 이력만 쓰는 empirical 대조군도 별도로 유지했다.

## 개발 선택과 최종 설계

새 개발 seed4개에서 controlled rho0/.8/.95와 Tetouan3zone, 두 release 시나리오를 평가했다. Global penalty율 .02/.1/.5, conditional .1/.5, exactzero를 비교했다. Track별 동일 가중의 direct 대비 score 비와 first120 guard로 global.02를 선택했다. Global.02의 개발 objective는 .976142였고 conditional.1은 .982219였다.

조건부 모델과 global 모델을 최종 비교할 때는 penalty도 .1 대 .02로 다르다. 따라서 조건부 모델이 global보다 나은 결과를 feature 자체의 효과라고 분리해 말할 수 없다. 같은 penalty의 비교는 개발 자료 안에만 있다.

완전 관측 자료에서 처음 fit하는 clock은111이다. 첫 scored origin24부터87개는 설계상 보정0이다. First120 guard에는 그87개가 들어가므로 보정을 켠 직후의 성능만120개 관측한 것으로 해석하지 않는다.

## 주요 비교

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

## 왜 coverage가 좋아져도 최종 score는 나빠졌는가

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

## 데이터와 통계 범위

최종 controlled는 새16개 시드다. 외부는 v10의 한 가구 winter/summer 두 구간, 관측 가능한1197개 target과 동일 base model을 다시 사용하고 release noise16개를 새로 생성했다. Two seasons를 독립 가구처럼 세지 않았고 조건과 시나리오는 seed 안에서 먼저 평균했다. 외부 p값과구간은 이 고정 target/base model에 조건부다. 새 운영 전력 release archive를 검증한 것이 아니다.

각 track에서 사전4contrast에 Holm을 적용했다. .5% practical contrast의 동시95% 구간도 따로 계산했다. Selected/global의 중복은 사전 family 안에남겨 보수적으로 계산했으며 좋은 결과만고르기위해사후제거하지않았다. 새 절차에formal coverage, exchangeability, delayed regret 정리를 붙이지 않는다.

## 검증과 초기 표기 보존

사전10검사, 원시 예측 지표17,920건과 독립 통계128항목 재계산을 통과했다. 첫 최종seed의 원자료·endpoint·CSV를 별도 프로세스로 생성해 정확히 일치했다. 독립 검토는 support 투영·endpoint crossing·clipping 활성영역에서 analytic gradient 최대절대오차5.21e−10을 확인했다. 미도착 release 교란과 미성숙 final target 교란도 과거 예측을 바꾸지 않았다.

Optimizer CSV는10,560행이지만 selected/global alias 중복을 제외하면 실제 고유 fit은7,040개다. 실패 상태는0이며 모든 row에서 실제 issue24이상, label maturity, zero objective 비교를 확인했다. 기록 행을 독립 fit수로부풀리지않는다.

잠긴 protocol에 v10의 과거 seeds와 write scope등 비활성 설명필드가 상속돼 있다. 실제 run.py는 final_seeds85103+137i와v11경로를 사용했다. 최초파일은보존하고 `PROTOCOL_ERRATA.json`에 실제필드와효력이없는상속필드를 명시했다. 소스·선택모형·최종수치 변경은 없다.

## 선행연구와 이번 기여

[Gneiting와 Raftery2007](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf)은 확률·분위수·구간 예측의 proper scoring rule을 다룬다. Interval score 자체를 새 지표로 주장하지 않는다. [Areces 등, ICML2025](https://proceedings.mlr.press/v267/areces25a.html)은 과거 정보를 쓰는 온라인 분위수 최적화와 조건별 coverage 결과를 제시한다. 우리 지연24, 모의 release, shrinkage, projection을 포함한 방법에 그 정리가 자동 적용되는 것은 아니다.

이번 구현의 검증 가능한 기여는 실제 issue와 calibration history의 일치를강제하고, proper loss와단위·정보 도착·물리 하한을 같은 실행에맞추며, 강한대조군을남긴 것이다. 이것이 외부성능 향상으로 이어지지 않았다는 점도 결과의일부다.

근거 파일: results/per_seed.csv, phase_per_seed.csv, optimizer.csv, primary_comparisons.csv와seed별npz. 검증: VERIFICATION.json, INDEPENDENT_REVIEW.json. 실행 방법: REPRODUCE.md.
