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

