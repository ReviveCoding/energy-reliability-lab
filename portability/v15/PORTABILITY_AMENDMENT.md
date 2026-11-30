# v15 Windows 계약 테스트 호환성 수정 기록

## 목적과 수정 범위

첫 native Windows 실행에서 94개 계약 테스트가 모두 실행되었고 92개가 통과했다. Device 13개, Signal 13개, Twin 22개는 통과했다. Market 28개 중 경로 표기 검사 하나가 실패했고, Physical 18개 중 NPZ 파일 정리에서 오류 하나가 발생했다. 원본 과학 소스, 테스트, 잠금, raw 증거와 manifest의 바이트 및 작업트리 Git 상태는 이 실행에서 유지되었다. 이 상태는 통합 실행 담당자가 전달한 최초 실행 결과이며, 원본 실행 로그는 아래 경로에 수집하여 보존한다.

이 수정은 `portability/v15/` 아래의 새 테스트 어댑터 두 개에만 적용한다. 원래 테스트 파일이나 과학 러너를 수정하지 않는다. 알고리즘, seed, 수치 연산, assertion, 허용 오차, 과학 실험의 잠금 및 final 결과를 변경하지 않는다. 이 문서와 어댑터 작성 과정에서는 테스트나 과학 실험을 재실행하지 않았다. 어댑터 적용 후 94개 전체의 검증은 이 수정 기록 작성 시점에 대기 중이며, 통과 여부는 별도의 실제 실행 결과로 판정해야 한다.

## 최초 실행과 증거 보존

| 원래 테스트 | 최초 Windows 결과 | 원인 |
|---|---|---|
| `v15/market/test_lock_statistics.py`, `LockAndStatistics.test_lock_scope_includes_plan_and_data_contract` | failure 1개 | `runner.sources()`는 Windows 경로의 역슬래시를 키로 반환하지만 테스트의 네 기대값은 슬래시 표기 |
| `v15/physical/tests.py`, `Contracts.test_teacher_saved_postaudit_loss_and_distinct_streams` | cleanup error 1개, `WinError 32` | `np.load()`가 반환한 NPZ 핸들이 열린 상태에서 `TemporaryDirectory`가 파일 삭제를 시도 |

최초 실패 실행의 수집 경로는 `artifacts/v15/integration/windows/portability/`다. 이 문서 작성 시점에는 해당 로컬 수집 폴더가 아직 생성되지 않았다. 원격 원본을 이 경로에 수집하고 보존하며, 수정 후 재검증 증거는 별도 출력 폴더에 저장한다. 최초 실패를 성공 기록으로 덮어쓰지 않는다. 통합 담당자가 최종 보고서에 최초 실행과 후속 실행의 위치, 환경, 원본 테스트 SHA 및 어댑터 SHA를 함께 기록한다.

검토한 원본 파일의 SHA256은 다음과 같다.

| 파일 | SHA256 |
|---|---|
| `v15/market/test_lock_statistics.py` | `73c7bd5344cd14cf0f0c311ef17151fccb32299dcf780cc785b3095905664894` |
| `v15/physical/tests.py` | `eb1d2de9977b6d36849638e82af7fdb8cba38980d525a4d7f4f5b16cad9d57b0` |

## Market 어댑터의 전후 관계

원래 테스트는 `runner.sources()`를 한 번 호출한 뒤 네 경로가 키에 있는지 검사한다. 어댑터는 동일한 함수의 실제 키에서 역슬래시 문자만 슬래시로 바꾼 tuple을 만들고, 원래의 네 `assertIn`을 그대로 수행한다. 대소문자, 상대 경로 구성, 파일명과 기대 목록을 변경하지 않는다. 경로를 생략하거나 모의 `sources()`를 넣지 않는다. source hash 값과 실제 파일, 직렬화된 원본 lock을 변경하지 않는다.

과학 러너 `run.sources()`는 Windows에서 계속 역슬래시 키를 반환한다. 원래 Linux lock의 키와 native Windows의 키는 정확한 딕셔너리 비교에서 다르며, Python 및 의존성의 환경 guard도 그대로 적용된다. 따라서 이 어댑터로 원래 Linux final lock을 Windows에서 직접 시작하거나 resume할 수 있게 된 것이 아니다. 운영체제 사이의 과학 lock 재생을 고치거나 검증한 것으로 해석하지 않는다.

기존 필수 경로 네 개는 다음과 같다.

1. `plans/v15-market-time-aware-direct.md`
2. `config/v15_external_contract.json`
3. `config/v15_external_eligibility.json`
4. `v14/market/methods.py`

`market_test_adapter.adapt(original_module)`은 전달받은 원본 `LockAndStatistics`의 subclass를 반환한다. 위 메서드 하나만 override하며 나머지 7개 메서드와 fixture는 원본으로부터 상속한다. 전체 Market 계약 수는 다른 원본 테스트 파일 20개와 이 클래스 8개를 합한 28개다. 통합 runner는 기존 LockAndStatistics suite를 이 subclass suite로 대체해야 하며, 양쪽을 함께 추가하지 않는다.

## Physical 어댑터의 전후 관계

원래의 `data = np.load(path)`를 `with np.load(path) as data:`로 감싼다. 기존 reconstruction 반복문을 그 context 안에서 수행하고, NPZ context가 끝난 뒤에 임시 디렉터리가 정리되도록 한다. 수치 assertion이 실패해도 context가 파일을 닫은 뒤 그 실패가 그대로 전달된다. 오류를 무시하거나 assertion을 건너뛰는 처리와 재시도는 없다.

기존 teacher 생성 함수, debug seed, `self.fits[:1]`, weight 순서, 저장된 lambda, gray4·gray7·reference·truth 배열 및 계산식을 그대로 사용한다. 재구성 손실의 `np.testing.assert_allclose(..., atol=1e-14)`도 같다. 별도 `rtol`을 추가하거나 허용 오차를 바꾸지 않는다. 다음 세 RNG 검사는 원래 위치와 조건을 유지한다.

1. stream `39000`이 관측되어야 한다.
2. `35000 <= stream < 36000`인 stream이 존재해야 한다.
3. `30000 <= stream < 31000` 또는 stream `40000`은 관측되지 않아야 한다.

`physical_test_adapter.adapt(original_module)`은 원본 `Contracts`의 subclass를 반환한다. 파일 핸들 수명과 관련된 메서드 하나만 override하며, 나머지 17개 테스트 및 `setUpClass`는 원본을 그대로 상속한다. 전체 Physical 테스트 수는 18개다.

## import 격리와 테스트 식별

통합 runner는 각 프로젝트의 정확한 원본 경로에서 로드한 테스트 모듈을 `adapt(original_module)`에 전달한다. 어댑터는 자체 경로로 과학 저장소 ROOT를 계산하거나 이름이 같은 다른 `run` 모듈을 import하지 않는다. Market은 원본 모듈의 `runner`를 사용하고, Physical은 원본의 `run`, `np`, `Path`, `tempfile`, `patch`, `json` 바인딩을 사용한다.

새 subclass의 이름, module 및 qualname 메타데이터는 원본 클래스와 일치시킨다. 따라서 원래 unittest ID가 유지되며, 원본 클래스 객체나 모듈의 속성은 바꾸지 않는다. 이 메타데이터 설정이 어댑터 사용 사실을 대체하지 않도록 통합 runner는 적용한 두 메서드와 어댑터 파일 SHA를 명시적으로 기록한다.

호출 형태는 두 프로젝트 모두 같다.

```python
adapted_case = adapter.adapt(original_module)
suite = unittest.defaultTestLoader.loadTestsFromTestCase(adapted_case)
```

전체 suite는 Device 13개, Market 28개, Signal 13개, Physical 18개, Twin 22개로 계속 94개여야 한다. skip이나 예상 실패 표식을 추가하지 않는다. 이 수정은 Windows의 파일 경로 표기와 리소스 정리 호환성을 다루며, 전체 Windows 과학 실험의 수치 동등성이나 final 재현을 주장하지 않는다.

## 완료된 후속 실행

문서 작성 이후 원격 증거를 `artifacts/v15/integration/windows/`로 수집하고 모든 전송 파일의 SHA256을 검증했다. `portability/`의 최초 94개 중 92개 통과 기록을 보존했으며, `portability_v2/`에서는 두 어댑터를 적용한 계약 94개가 모두 통과했다. 다섯 원본 프로젝트의 추적 파일과 Git 상태는 두 실행 모두 변경되지 않았다. 원래 과학 final을 재실행하지 않았다. 최신 상세 환경, 어댑터 SHA 및 원본 테스트 SHA는 `portability_v2/WINDOWS_PORTABILITY_VERIFICATION.json`을 기준으로 한다.
