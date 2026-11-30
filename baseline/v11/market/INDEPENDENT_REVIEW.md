# MarketForge v11 독립 검토

최종 소스·선택값·실험 결과를 수정하지 않고 검토했다. 재계산과 정보 순서에서 결과를 무효화하는 문제는 발견하지 않았고, 상속된 지표 메타데이터의 정정 설명이 필요하다.

## 확인한 근거

32개 checkpoint의 192개 저장 예측에서 native MAE와 상태별 기여를 재계산했다. 최대 MAE 차이는 3.89e-15, 상태별 차이는 5.55e-17다. 네 availability 경로는 .85/.05/.05/.05로 가중되며 같은 정답을 공유한다.

첫 최종 시드·첫 fold에서 upstream bank를 독립적으로 다시 학습하고, 여섯 최종 예측 배열이 저장값과 정확히 일치함을 확인했다. 같은 bank에서 원본 v10 legacy_gate 호출과 v11 legacy_full도 정확히 같다. test native 라벨과 standardized 라벨만 크게 바꾸고 관측 가능한 입력은 고정했을 때 여섯 예측이 모두 불변이었다.

학습·개발·test target 경계와 residual/router/final gate 간 5-origin purge를 확인했다. early legacy는 residual target 이전 select 구간에서 고정하며, 나중에 전체 gate로 다시 맞춘 full legacy를 잔차 기준으로 소급 사용하지 않는다. 이는 시간 순서 holdout이고 rolling-refit OOF는 아니다.

n16으로 두 fold를 먼저 평균한 네 primary 비교, t/sign p, Holm 보정, .5% 실용 동시구간 상한을 독립 계산했다. 모두 저장값과 일치했다. signed/zero direction을 포함한 router의 |delta|-가중 median MAE 항등식도 확인했다.

## 지표 메타데이터 정정

Checkpoint data.primary_metric retains inherited standardized_target_MSE; actual saved/computed metric is next-hour mean-power native MAE in kW. Original metadata preserved.

## 해석상 경계

전체 residual_input 대 보존된 full legacy는 MAE 약1.8729% 개선됐다. 그러나 input router는 state router보다 평균0.01533% 나빴고 t Holm p=.1642였다. state는 global보다0.001213% 나빴다. 따라서 이득을 입력별 router의 독립 기여로 제시하면 안 된다. 사전 선택된 input 결과를 보존하며 final을 본 뒤 global로 교체하지 않는다.

선택된 median3는 Tetouan 개발 평균비율 기준으로 고른 것이며, 가장 나쁜 개발 zone의 평균비율1.1572를 숨기면 안 된다. 모든 도메인에서 개선된다는 결론은 지원하지 않는다. 외부 정답은 v10에서 이미 사용한 동일 가구2009/2010이며, 새 시드는 새로운 외부 가구가 아니다.

zero gate는 early legacy로 돌아간다. full legacy와 완전히 같은 fallback이 아니다. block-SE gate는 경험적 정규화이며 미래 손해를 막는 유한표본 보장은 아니다. 가중 상태별 guardrail은 저장된 test에서 확인한 조건평균이며 개인 시드나 새 가구에 대한 보장은 아니다.

## 검토 범위

전체32 checkpoint 손실과 기록된 시간 경계를 확인했으나 독립 재학습은 첫 bank 하나다. 상위 루트의 복원 baseline hash 검사는 동결 의존 소스와 원자료 보존을 별도로 확인해야 한다. 본 검토는 실험 코드와 결과를 바꾸지 않았고, 새 최종 후보나 임계값을 선택하지 않았다.
