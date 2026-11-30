# Signal v10 실패 및 미달 기록

실행 오류와 연구 성능 미달을 구분한다. 최종 결과를 본 뒤 재튜닝하지 않았다.

## Primary 판정 미달

| reference | difference | p_holm | practical_mean_improvement |
| --- | --- | --- | --- |
| v9_frozen_transfer | -0.00597135 | 0.0839862 | False |
| refit_v9 | -0.000900181 | 0.676546 | False |
| fixed_certified | -0.00907519 | 0.00745265 | False |
| fixed_supervised | -0.00751125 | 0.0206867 | False |

## 실행 상태

개발, debug, 평가, 독립 평가 재생 및 모델 재생의 상태는 각 RUN_START/runtime와 VERIFICATION에 기록했다. 예외가 발생하면 해당 출력 디렉터리의 failure.json을 보존하도록 실행기를 작성했다.
