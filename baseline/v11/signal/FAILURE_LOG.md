# v11 SignalForge 실패와 수정 기록

## 보고서 생성의 선택 의존성 누락

최종 평가와36개 검증은 완료했으나 첫 보고서 생성에서 pandas.to_markdown이 요구하는 선택 의존성 tabulate가 없어 ImportError가 발생했다. 외부 패키지를 설치하거나 정책·평가 소스를 바꾸지 않고 보고서 전용 table formatter를 Python 문자열 조립으로 교체했다.

초기 report_v11.py, 실패 log, 먼저 저장된 KEY_FINDINGS 초기본은 audit_archive에 보존했다. Scientific source_lock에 포함된 정책, 실행기, 검증기, protocol과 최종 선택모형은 바꾸지 않았다. 기존 최종 관측, audit, 결과 CSV와 primary 대조도 다시 계산하거나 변경하지 않았다.

## 과학적 미달

새 정책은 delay0에서 fixed-certified512 대비 사전0.01 실용 기준을 통과했지만 fixed-supervised512 대비에는 미달했다. Frozen-v10과 같은 조건 refit-v9보다 평균 J가 소폭 높았다. Delay96 손해는 줄였으나 강한 fixed512 대조군보다 여전히 높았다. 이 결과에 맞춰 최종 정책, probe, penalty, seed, 성공 기준을 조정하지 않았다.

n32 probe margin0/.002는 모든 개발 선택 대조에서 동일한 결과여서0으로 선택됐다. 이번 실험에서 probe의 추가 효용을 확인하지 못한 것으로 기록한다.
