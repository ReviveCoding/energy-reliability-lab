# v15 보고서 최종 검토에서 수정한 초안 표현

아래 표는 전달 전 검토에서 바로잡은 초안의 원문 발췌와 최종 표현이다. 과학 코드, 선택 설정, 잠금, 원시 결과와 성능 판정은 변경하지 않았다. 전체 초기 보고서를 별도 과학 결과로 취급하지 않는다.

| 항목 | 초기 초안 표현 | 최종 표현 및 근거 |
|---|---|---|
| 외부 target의 native 가용시각 | “해당 시간의 종료 후 1시간” | 시간 버킷 시작+1시간, 즉 종료시각이다. 종료 후 다시 한 시간을 더하지 않는다. `config/v15_external_contract.json`, `v15/twin/external.py`, `v15/market/external_adapter.py`의 계약을 따른다. |
| Twin endpoint 이동의 개선 여유 | “고정 여유 0.00125” | 각 window의 direct 평균 score에 0.00125를 곱한 상대 여유다. 절대 score 차이 0.00125가 아니다. `v15/twin/methods.py`의 실제 조건을 따른다. |
| Physical의 학습 목표 | “연속 테스트 손실을 목표로” | 학습용 연속 검증 손실을 목표로 한다. 고정된 최종 테스트 결과로 tree를 학습한 것이 아니다. `v15/physical/run.py`의 teacher 생성과 개발 seed를 따른다. |
| Windows 검사기 링크 | `scripts/verify_v15_windows_portability.py` | 실제 파일은 `scripts/verify_v15_windows.py`다. |
| Market 최종 인계 링크 | `v15/market/FINAL_HANDOFF.md` | 실제 파일은 `artifacts/v15/market/FINAL_HANDOFF.md`다. |
| Twin 외부 재구성 코드 링크 | `v15/twin/independent_checks/reconstruct_external.py` | 실제 파일은 `artifacts/v15/twin/independent_checks/reconstruct_external.py`다. |

수정된 통합 보고서의 모든 상대 증거 링크가 전달 소스 및 raw 자료 안에서 존재함을 확인했다. 보고서의 숫자는 원시 행과 독립 검증 결과를 기준으로 대조했다.

실험 및 실행 과정의 원래 기록도 별도로 보존한다. Signal의 초기 RNG 충돌 진단은 `artifacts/v15/signal/initial_arithmetic_rng_diagnostic/`, 첫 Windows 실행의 92/94 결과는 `artifacts/v15/integration/windows/portability/`, 두 테스트 어댑터 적용 후 94/94 결과는 `artifacts/v15/integration/windows/portability_v2/`에 있다. Physical의 최종 전 보고 코드 수정 원본과 Twin의 문서 수정 원문도 각 프로젝트의 수정 기록에 남아 있다.
