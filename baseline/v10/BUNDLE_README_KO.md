# ENERGY v10 재현 묶음

## 내용

`REPORT_KO.md`는 다섯 프로젝트의 통합 해석과 전체 상세 보고서다. `PRIMARY_COMPARISONS.csv`는 41개 사전 주요 비교와 별도의 Device 승격용 macro 비교 1개를 공통 열로 정리한다. 프로젝트별 원래 표와 raw 결과도 각각의 `results/`에 있다. 단위가 다른 프로젝트의 개선율을 평균하지 않는다.

각 프로젝트 디렉터리에는 잠긴 코드, protocol, 선택값, 결과, 검증 기록, 초기 구현 또는 실행 오류의 원본 기록과 `REPRODUCE.md`가 있다. v1–v9 전체 raw 결과를 다시 포함하지는 않는다. v10 실행과 source hash 검사에 필요한 이전 Python 코드, 작은 설정 파일, frozen Signal 정책과 Tetouan 입력은 원래 상대경로로 포함한다.

Market과 Twin에서 사용하는 UCI235 원본 ZIP과 전처리 입력은 `market/external_data/`에 있다. Twin의 prepared 입력과 base model도 포함한다. 데이터 출처와 CC BY 4.0 저자 표기는 `integration/SOURCES_AND_SCOPE_KO.md`에 있다.

## 가장 먼저 확인할 명령

압축을 풀어 생긴 `energy_method_lab` 디렉터리에서 실행한다.

```bash
python3 v10/integration/verify_bundle.py
```

이 명령은 파일을 변경하지 않고 묶음의 각 member SHA-256을 검사한다. 원래 파일을 재생성하면 실행 시각 등 일부 기록이 달라질 수 있으므로 최초 상태에서 먼저 확인한다. 외부에 별도로 제공한 `energy_methods_v10_verification.json`에는 ZIP 자체의 SHA-256과 CRC 검증도 있다.

## 통계 표 독립 재계산

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B v10/integration/audit_results.py
```

프로젝트의 집계 함수를 import하지 않고 raw 행에서 시드별 평균, paired 통계, pointwise 신뢰구간, Holm 값과 비용을 다시 계산한다. 이 명령은 `integration/`의 재계산 결과를 새로 기록한다. `--parents` 옵션은 이전 전체 4,422개 파일이 존재하는 원래 작업공간 전용이다. 일부 이전 의존성만 포함한 이번 묶음에서는 사용하지 않는다.

## 모형과 관측 생성 재현

각 프로젝트의 `REPRODUCE.md`에 있는 명령을 사용한다. 전부 CPU로 실행했고 프로세스당 BLAS/OpenMP/MKL 스레드를 1로 제한했다. 원래 runtime의 Python과 패키지 버전은 `ENVIRONMENT.json`과 `requirements-reproduction.txt`에 있다. 일부 source lock은 runtime 버전도 확인한다.

Device와 Physical은 16시드 전체를 독립적으로 재생성했다. Signal은 저장된 관측 경로에서 전체 정책과 모델 fitting을 재생했으며 관측 생성기와 audit 전체를 두 번 생성하지는 않았다. Twin은 미리 정한 첫 시드를 독립 프로세스에서 재생성했다. Market의 지정 bank 재현 범위는 해당 `VERIFICATION.json`과 상세 보고서에 기록한다.

Physical 전체 재현의 중복 복사본은 용량을 줄이기 위해 제외했고, 바이트 동일한 11개 파일의 hash를 검증 기록에 남겼다. Device의 최초 checkpoint들은 검증된 내부 ZIP과 member hash로 보존했다. 처음 실행했던 코드와 오류 기록을 완성된 최종 결과와 혼동하지 않도록 `audit_archive`, `debug`, `development`, `reproduction`의 역할을 구분한다.

## 적용 판정

새 후보가 모든 기준을 통과했다고 가정하지 않는다. 구현과 검증을 완료한 결과 중에는 기존 강한 기준선을 유지해야 하는 경우가 있다. 정확한 판정은 통합 보고서의 첫 부분과 프로젝트별 결과에 명시한다. 실제 외부 서비스나 하드웨어에 배포한 산출물이 아니다.
