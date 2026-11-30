# TwinResolve v10 실행 전 검토와 정정

1. v9의 좋은 구조를 유지했다. 미래 상태 조건화, 2/8/24 지연, 동일 expert bank, signed expected interval-score 최적화, 미성숙 정답 차단을 바꾸지 않는다.
2. 기존 unrestricted Gaussian quantile을 강한 실용 비교군으로 승격하고, R=0 AR1과 latent 모형을 같은 정보 계약에서 비교한다. R=0은 provisional release 관측 잡음이 0이라는 뜻이 아니다.
3. 전기간 Tetouan이 프로젝트의 다른 실험에서 노출되었으므로 신규 holdout이라고 하지 않는다. Tetouan은 개발 전용이며 UCI235 Household로 이동했다.
4. 최초 debug에서 혼합 interval의 몇 ulp support undershoot가 expected-score 평가의 strict 비교를 통과하지 못했다. 실제 발행 endpoint를 변경하지 않고, CDF/기대값 계산 인수만 기존 v5 규칙과 같은 64eps 이내에서 경계로 붙였다. 더 큰 위반은 오류다. 원소스와 실패 로그를 보존했다. support-aware hull을 독립 SLSQP와 비교하는 테스트도 추가했다.
5. debug 경로가 최초 2009-01-15 블록의 앞80개 origin을 사용한 사실을 발견했다. 관련 성능 표나 trace를 열거나 선택에 사용하지 않았다. 엄격한 최종 분리를 위해 그 블록을 버리고 2009-02-15 시작 600시간 블록으로 개발 선택 이전에 다시 고정했다. 원래 분할과 base model을 보존했고 debug 경로를 Tetouan으로 제한했다. 2010-07-01은 유지했다.
6. 24시간 초기화 구간의 내부 예측은 실제 발행한 과거 예측이 아니다. final filter 동화에는 도착한 gap 관측을 쓸 수 있지만, 온라인 empirical calibration에는 gap의 내부 예측 오차를 추가하지 않는다. 실제 평가 예측이 24시간 뒤 성숙했을 때부터 오차를 추가한다.
7. latent likelihood는 두 deterministic start와 maxiter500을 사용한다. 최적화 성공 여부, 각 start의 status/iteration/objective를 모두 보존한다. 유한 목적값만으로 완전 수렴을 주장하지 않는다.
8. 최종 결과가 나온 후 strength, step, 원자료 블록, primary 비교를 바꾸지 않는다. source/protocol/선택값/준비 입력 모델 해시를 최종 평가 이전에 고정한다.
9. 추가한 DORM+ 배열 완전 일치 테스트에서 산술 결합 순서로 인한 최대 6.66e−16 차이가 발견되었다. gradient 차이를 먼저 계산한 뒤 state에 더하도록 기존 v9와 정확히 같은 순서로 바꾸었다. 테스트 실패 로그와 원소스를 보존했다. 이 변화는 개발 선택에 전혀 쓰지 않는 DORM+ 보조 비교군만 해당하며, primary 후보·선택 기준·선택에 쓰인 Gaussian/fixed/AR1 배열은 변하지 않는다.
10. 첫 최종 실행은 어떤 조건도 평가하기 전에 multiprocessing import 오류로 중단되었다. 동결 과거 모듈의 sys.path 변경이 spawn으로 전달되어 다른 run.py를 찾았기 때문이다. v10 진입점 경로만 명시하고, 두 worker의 import probe를 통과한 뒤 실행 잠금을 새로 만들었다. 알고리즘, 시드, 데이터, parameter, primary 비교는 바꾸지 않았다. 최초 잠금·실패 로그·진입점 소스는 audit_archive/spawn_import에 보존했다.
11. 최종 수치 검증과 독립 재현은 통과했다. 이후 Markdown 표 출력만 선택 패키지 tabulate가 없어 실패했다. 계산·검증 Python 소스와 결과를 바꾸지 않고 render_report.sh의 표 형식 함수로 보고서를 생성했다. 실패 로그는 audit_archive/report_formatter에 보존했다. 이 도구는 결과 표시용이며 최종 실험의 일부가 아니다.
