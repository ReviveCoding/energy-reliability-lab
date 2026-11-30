# v11 최초 기록과 정정

v11 원본은 수정하지 않았다. 이 폴더의 original_ 파일은 당시 산출물의 사본이다.

## 최초 기록

개발 선택 설명은 5조건과 3response 전부를 사용했다고 적었으나, 실제 gain_cv.csv는 480행이고 homogeneous/heterogeneous 두 response만 포함했다. 최종 aggregate.csv도 320셀만 포함했다.

| 항목 | 최초 문구 또는 산출물 | 정정 문구 또는 산출물 | 직접 증거 |
| --- | --- | --- | --- |
| 개발 CV 범위 | 2fold household-heldout exact paired gain MSE across5conditions3responses; never final labels | 실제 최초 CV는 homogeneous/heterogeneous만, 정정 후 null 포함3response | original_DEVELOPMENT_SELECTION.json, original_gain_cv.csv, corrected_gain_cv.csv |
| 개발 CV 셀 수 | 480행 | 720행, null240행 복원 | PROVENANCE.json의 original_cv_rows/corrected_cv_rows |
| 최종 집계 | 320셀 | 480셀, null160셀 복원 | original_aggregate.csv, corrected_aggregate.csv |
| primary 영향 | heterogeneous/.5/.02 640행 | 동일640행, 수치 변경 없음 | PROVENANCE.json의 primary_unchanged |

## 원인과 정정

pandas의 기본 결측값 파싱이 문자 null을 결측값으로 바꿨고, groupby가 그 그룹을 제외했다. v12는 keep_default_na=False, na_values=['']로 빈 필드만 결측 처리한다. 수정된 집계는 480셀, 수정된 과거 개발 CV는 720행이다. 누락분은 null 집계160셀과 CV240행이다. v11 원시 결과7680행 중 null2560행은 원래 존재했다.

기존 CV480행의 계산값은 정정 CV의 동일 셀과 수치적으로 일치한다. heterogeneous/.5/.02 primary640행도 동일하다. 따라서 기존 primary 결과가 바뀌는 정정은 아니다. null 응답까지 검증했다는 과거 CV 설명과 전체 집계의 완전성을 바로잡는 정정이다.

정정 CV의 최선 설정은 과거 자료의 사후 재계산이며 v11 선택을 소급 교체하지 않는다. v12 설정은 지정된 새 개발 seed만으로 고른다. 정확한 숫자와 입력 해시는 PROVENANCE.json에 있다.

## v12 실행 진입점의 초기 오류와 교정

첫 개발 검증은 모든 계산 assertion 및 VERIFICATION.json 저장 이후 NumPy bool의 terminal JSON 출력에서 중단됐다. 최초 소스와 traceback을 initial_failures/verify_results_before_json_scalar_fix.py 및 development_verification_first.log에 보존했다. NumPy scalar를 Python scalar로 변환하는 출력 수정은 최종 잠금 이전에 적용됐으며 계산이나 선택 규칙은 바뀌지 않았다.

첫 최종 seed의 재현 검증 원래 명령은 `python v12/deviceguard/verify_replay.py`였다. 상속 코드가 먼저 로드한 v2/deviceguard/run.py로 `from run import sources`가 연결돼 ImportError가 발생했다. 최초 traceback은 initial_failures/replay_verification_import_failure.log에, 원래 소스 사본은 initial_failures/verify_replay_before_import_binding.py에 있다. 실제8개 재현 CSV는 오류 전부터 byte-identical이었다.

잠긴 원본을 바꾸는 대신 `python v12/deviceguard/review/entrypoint.py verify_replay.py`를 사용한다. 보고서 명령은 `python v12/deviceguard/review/entrypoint.py build_report.py`다. wrapper는 의도한 v12 run.py를 명시적으로 바인딩하고 원래 스크립트를 그대로 실행한다. 과학 소스·정책·seed·최종 결과·PROTOCOL_LOCK.json을 바꾸지 않았다.

## 최종 보고서 표현의 범위 교정

생성 직후 보고서 초안은 initial_reporting/REPORT_GENERATED_BEFORE_SCOPE_CLARIFICATION.md에 보존했다. 최종 REPORT_KO.md는 독립 검토에 따라 표현만 다음과 같이 좁혔다. 과학 코드, raw CSV, 선택, 검정 및 잠금은 바꾸지 않았다.

| 초안 문구 | 최종 교정 | 근거 |
| --- | --- | --- |
| 원래 base_score가 가격 이하인 case도 제외한다 | 배포 구매의 거부 기준이다. 승인 state의 monitor에는 별도 정보 구매가 가능하다 | 독립 검토의 low-price-score monitor5,258행 |
| 그 정보가 배포 의사결정을 바꿀 가능성이 없는 비용을 줄인다 | 마지막 잠재 eligible 결정 전 성숙만 검사한다. 실제 사용·채택·gain 보장은 아니다 | horizon 시간 조건 및 최소16행/조건부 거부/예산 조건 |
| all5conditions3responses | 원본 selection_criterion의 정확한 문구를 그대로 인용한다 | original_DEVELOPMENT_SELECTION.json |

원문과 교정, 보존 경로 및 최종 보고서 hash는 REPORT_CLARIFICATIONS.json에 있다.
