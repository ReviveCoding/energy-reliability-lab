# ENERGY v15 재현 및 증거 감사 안내

이 문서는 전달된 v15 결과를 보존하면서 저장된 증거를 감사하는 방법과, 별도 사본에서 같은 등록 실험을 처음부터 재현하는 방법을 설명한다. 아래 명령은 다섯 프로젝트의 실제 진입점과 잠금 조건에 맞춘 것이다. 이 문서 작성 과정에서는 실험이나 테스트를 다시 실행하지 않았다.

현재 Git 배포본의 무결성 검사와 제한된 CI는 `docs/REPRODUCIBILITY.md`를 따른다. 아래 전체 증거 감사 및 과학 실험 재현 절차는 원래의 인증된 연구 아카이브를 별도 사본에 복원하는 경우에 해당한다. 현재 배포 manifest를 과거 실험의 source lock으로 대신 사용하지 않는다.

## 1. 세 가지 작업의 범위

| 작업 | 입력 | 새로 만드는 내용 | 해석 |
|---|---|---|---|
| 전달 증거 감사 | 전달된 소스, 잠금, 전체 raw 결과, 이전 버전 전체 스냅숏 | 별도 감사 사본의 통합 검증 보고서 | 저장된 결과의 완전성, 수치 및 판정 일치 확인 |
| 전체 과학 실험 재현 | 전달된 소스와 기준선, 원자료, 등록 seed | 새 development, selection, calibration, lock, final 및 검증 결과 | 기존 실험의 구현 재현이며 새로운 독립 표본이 아님 |
| Windows 계약 테스트 | 다섯 v15 브랜치의 소스와 기준선 | 작업트리 밖의 테스트 증거 | 총 94개 계약 테스트의 Windows 실행 확인 |

원래 전달본의 final, 선택 결과, 잠금 파일과 manifest는 보존한다. 감사 도구도 출력 파일을 만들므로 별도 감사 사본에서 실행한다. 전체 재현은 기존 출력이 없는 또 다른 사본에서 수행한다. Windows 계약 테스트 통과는 Linux에서 수행한 전체 과학 실험과 수치가 같다는 증명이 아니다.

근거: `scripts/verify_v15_artifacts.py`, `scripts/verify_v15_integrated.py`, `scripts/verify_v15_windows.py`, 각 프로젝트의 `run.py` 및 `verify.py`.

## 2. 아카이브와 압축 해제 구조

최종 파일명, 파트 목록, 크기와 SHA256은 `ENERGY_v15_Delivery_Manifest.json`을 기준으로 확인한다. 소스 아카이브의 파일명은 `ENERGY_v15_Source_Branches.zip`이며, raw 파트의 정확한 이름은 전달 manifest의 항목을 따른다.

| 아카이브 역할 | 압축 해제 후 상대 경로 | 내용 |
|---|---|---|
| 소스 및 브랜치 | `energy-v15/` | 기준선, v14 및 v15 소스, 설정, 계획, 검증 도구, 압축된 핵심 증거 |
| 외부 원자료 | `external_opsd/` | OPSD CSV, `datapackage.json`, 출처 및 처리 기록 |
| Git 이력 | `history/ENERGY_v15_all_branches.bundle` | 전달 시점의 브랜치와 커밋 이력 |
| Device, Signal, Physical raw 파트 | `energy-v15/artifacts/v15/device/`, `signal/`, `physical/` | 전체 단계별 원시 증거와 파생 결과 |
| Twin raw 파트 2개 | `energy-v15/artifacts/v15/twin/` | 단계별 체크포인트, 준비된 데이터, 모델, 진단 및 보고서 |
| Market raw 파트들 | `energy-v15/artifacts/v15/market/` | 각 단계의 예측 캐시, 사례별 결과, 원시 증거 및 보고서 |
| 최종 설명 | `ENERGY_v15_Final_Report_KO.md` | 분석과 판정의 한국어 보고서 |

각 ZIP은 독립적으로 열리는 아카이브다. 분할 바이너리처럼 이어 붙이지 않는다. 모든 raw ZIP을 같은 상위 폴더에 풀면 `energy-v15/artifacts/v15/` 아래에 합쳐진다. 소스와 raw에 중복된 압축 증거 파일은 바이트가 같아야 한다. 중복 파일의 크기나 SHA가 다르면 압축 해제를 중단하고 전달 manifest와 파일을 대조한다.

소스 ZIP 또는 Git bundle만으로는 모든 raw 증거가 복원되지 않는다. `per_seed.csv`와 요약 보고서만 있는 상태도 전체 원시 증거 감사에 충분하지 않다. 프로젝트별 `ARTIFACT_MANIFEST.json`이 선언한 모든 파일과 raw ZIP의 모든 파트가 필요하다.

## 3. 기준선, 브랜치 및 이전 버전 보존

현재 Git 배포본의 파일 검사는 저장소 루트에서 다음과 같이 수행한다.

```bash
python -B scripts/verify_release.py
```

이 검사는 `manifests/release_files.json`에 기록한 현재 배포 파일을 확인한다. 과거 실험의 기준선 762개 파일은 별도의 `config/frozen_files.json`에 기록되어 있으며, 원래 연구 아카이브 복원 시 그 원래 SHA와 대조해야 한다. 두 검사의 범위와 manifest는 다르다. Git 커밋은 전달 manifest와 bundle의 브랜치 머리 정보를 대조한다. 브랜치는 `v15/integration`, `v15/device`, `v15/market`, `v15/signal`, `v15/physical`, `v15/twin`으로 분리되어 있다. 새 재현용 브랜치는 독립 clone에서 만든다. 기존 v14 저장소나 브랜치를 재현용 작업 디렉터리로 사용하지 않는다.

통합 감사의 이전 버전 검사에는 `config/v15_prior_evidence_snapshot.json`이 기록한 2,857개 파일 전체가 필요하다. 이 목록은 `baseline/`, `evidence/`, `v14/`, `artifacts/v14/`의 원래 증거를 포함한다. Git에 추적된 소스와 핵심 요약만 있는 checkout은 전체 스냅숏이 아니다.

원래 완전한 v14 결과를 별도 `energy-v14-reference/`에 복원하거나, 이미 보존된 완전한 v14 저장소를 읽기 전용 참조로 지정한다. 통합 감사의 `--prior-root`는 해당 루트에 연결한다. 이전 버전 파일이 빠진 상태에서 실행한 `--allow-incomplete` 결과는 `INCOMPLETE`이며 완전한 검증 통과로 해석할 수 없다.

Git의 추적 파일 및 브랜치 참조 보존 검사와 전체 raw 파일의 SHA 검사는 범위가 다르다. Git 상태가 깨끗하다는 사실만으로 추적되지 않은 raw 결과의 보존을 입증하지 않는다. 전체 이전 증거는 위 스냅숏으로, 전체 v15 증거는 프로젝트 manifest로 확인한다. 파일 복사 및 압축 해제 시 줄바꿈이나 인코딩을 변환하지 않는다.

### 정확한 v13 재현의 미확인 범위

v13 보고서는 제공되지만 다음 원본 소스 및 결과 아카이브는 확보되지 않았다.

| 항목 | 등록값 |
|---|---|
| 파일명 | `energy_methods_v13_targeted_experiments_code_results.zip` |
| 크기 | 499,332,561 bytes |
| SHA256 | `cfede5d7be4969421df491898d5601574a3d47685592e0fea08c8bceb54654d2` |

따라서 정확한 v13 알고리즘 재실행은 `NOT VERIFIED`다. 현재 제공되는 v12, v14 비교기나 새 진단을 v13 원본의 정확한 재현으로 표시하지 않는다. 근거는 `config/source_archives.json`과 `evidence/v13/REPRODUCE_v13.md`다.

## 4. 외부 원자료 위치와 데이터 계약

Market과 Twin의 기본 경로는 저장소의 형제 디렉터리다. 예를 들어 저장소가 `reproduction/energy-v15/`이면 CSV는 `reproduction/external_opsd/household_data_60min_singleindex.csv`에 둔다.

| 파일 | SHA256 |
|---|---|
| `external_opsd/household_data_60min_singleindex.csv` | `15956440b27465686eae2abf5895cbc3dab80f934a891bcb2f4f944428e97d60` |
| `external_opsd/datapackage.json` | `93500241f4bb19f84f2668b100f53ec531e0c7dcbfa5d8759425c1375d588670` |

원자료 출처는 [OPSD household_data 2020-04-15](https://data.open-power-system-data.org/household_data/2020-04-15/)이며 라이선스는 CC-BY-4.0이다. `DOWNLOAD_MANIFEST.json`과 제공된 publisher 처리 노트북도 출처 기록으로 함께 보존한다. 러너는 원본 CSV 전체의 SHA를 확인하므로 재저장하거나 필요한 연도만 잘라 만든 CSV로 대체하지 않는다.

기본 위치를 바꿀 경우 Market은 `--external-source /절대경로/household_data_60min_singleindex.csv`, Twin은 `--csv /절대경로/household_data_60min_singleindex.csv`를 지원한다. Market의 `--seal`에도 같은 원자료 경로를 전달한다.

`config/v15_external_contract.json` 및 `config/v15_external_eligibility.json`은 residential3과 residential4를 고정한다. 학습은 2016년 과거 자료, development와 selection은 2016년 하반기, final은 2017년 상반기다. 가구별 과거 자료로 적합한 뒤의 시간상 holdout이며, 학습 이력이 없는 가구에 대한 평가가 아니다. Market과 Twin의 두 가구는 공유되므로 둘을 합쳐 네 가구라고 세지 않는다.

시간축, 유효 target 마스크, 보간 표식과 누적 계량값 양 끝점을 유지한다. target 보간이나 누락 시간 압축을 수행하지 않는다. native availability는 시간 bucket 이후 1시간이며, 실험의 추가 release는 모의 과정이다. 세부 학습 구간과 calibration은 각 adapter가 공통 계약 안에서 정한다. Twin은 2016-06-05 이전에 적합한 모델을 final에도 재사용하며, 600시간 calibration과 24시간 warmup을 적용한다. Market의 upstream 및 endpoint 적합 구간은 `v15/market/external_adapter.py`를 따른다. 수작업으로 두 프로젝트의 구간을 하나로 바꾸지 않는다.

## 5. 필요한 과학 실행 환경

등록된 전체 과학 실험 환경은 Linux, Python 3.12.14, CPU 및 수치 라이브러리 단일 스레드다.

| 의존성 | 고정 버전 |
|---|---|
| NumPy | 2.3.5 |
| SciPy | 1.17.0 |
| pandas | 2.2.3 |
| scikit-learn | 1.8.0 |
| joblib | 1.5.3 |
| threadpoolctl | 3.6.0 |

설치 목록은 `baseline/v12/requirements_v12.txt`다. Git도 필요하다. 특히 Market의 seal은 `git rev-parse HEAD`를 기록하므로 단순 파일 폴더만으로는 충분하지 않다. GPU나 PyTorch를 이 다섯 러너의 필수 의존성으로 추가하지 않는다.

새 재현 사본에서 Python 3.12.14 인터프리터를 선택한 뒤 다음 환경을 유지한다.

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONOPTIMIZE=0
export PYTHONDONTWRITEBYTECODE=1
```

격리 환경에 필요한 패키지를 설치할 때 사용하는 의존성 명령은 다음과 같다. 전달된 기존 실행 환경이나 원본 저장소를 변경하지 않는 별도 환경에서 수행한다.

```bash
python -m pip install -r baseline/v12/requirements_v12.txt
```

`python`이 실제로 Python 3.12.14를 가리켜야 한다. `-O` 또는 `-OO`로 실행하지 않는다. 코드의 assertion과 잠금 검사가 활성화되어 있어야 한다. 잠금 이후 Python, 의존성, 스레드 설정을 바꾸지 않는다. 시간 기록, 실행 경로, 압축 컨테이너 등은 새 실행에서 달라질 수 있으므로 모든 출력 파일의 바이트 동일성을 약속하지 않는다. 과학 수치와 계약 충족 여부는 저장된 행 및 독립 검증으로 확인한다.

## 6. 전달된 증거를 보존하는 감사 절차

먼저 원래 전달본을 그대로 보존한다. 전달 상위 폴더에서 새 `audit/` 폴더를 만들고, Git 이력을 가진 감사용 사본을 다음과 같이 만들 수 있다.

```bash
git -c core.autocrlf=false clone --branch v15/integration history/ENERGY_v15_all_branches.bundle audit/energy-v15
```

전체 raw ZIP을 `audit/`에 압축 해제하여 `audit/energy-v15/artifacts/v15/`를 완성한다. `external_opsd/`는 `audit/external_opsd/`에 복사한다. 완전한 v14 참조가 `audit/energy-v14-reference/`에 있다고 가정하면, `audit/energy-v15/`에서 다음 명령을 실행한다.

```bash
python -B scripts/verify_v15_artifacts.py
python -B scripts/verify_v15_integrated.py --prior-root ../energy-v14-reference
```

첫 번째 통합 도구는 각 프로젝트 manifest의 파일, 크기, SHA 및 raw 폴더의 누락·추가 파일을 확인한다. 두 번째 통합 도구는 저장된 seed별 행으로 18개 주 비교와 7개 사전 지정 Holm family, 프로젝트별 gate, seed 등록 및 이전 증거 보존을 검사한다. 두 도구는 실험을 실행하거나 프로젝트 러너를 import하지 않는다. 프로젝트 증거는 읽기 전용 입력이다.

위 도구가 새로 쓰는 파일은 감사 사본의 다음 경로다.

| 도구 | 출력 |
|---|---|
| `verify_v15_artifacts.py` | `artifacts/v15/integration/ARTIFACT_VERIFICATION.json` |
| `verify_v15_integrated.py` | `artifacts/v15/integration/INTEGRATED_VERIFICATION.json`, `primary_comparisons.csv` |

프로젝트가 별도 작업트리에 있을 때 통합 통계 감사는 `--worktree-parent /상위경로`도 지원한다. 그 경우 하위 폴더명은 `worktree-v15-device`, `worktree-v15-market`, `worktree-v15-signal`, `worktree-v15-physical`, `worktree-v15-twin`이어야 한다. `verify_v15_artifacts.py`는 현재 통합 저장소에 모인 증거를 검사하며 이 옵션을 제공하지 않는다.

프로젝트별 `verify.py final`은 저장된 원시 증거로 더 세부적인 계산을 재구성하지만 비교표, JSON 및 일부 테스트 기록을 쓴다. 이 명령들도 원본 전달본에서는 실행하지 않는다. 필요한 경우 별도 감사 사본에서 먼저 manifest 감사를 완료한 뒤 실행하고, 그 이후 생긴 파생 출력은 원래 전달 manifest와 분리해서 보관한다. 해당 명령은 다음 절의 각 프로젝트 마지막 줄과 같다. 기존 사본의 development 또는 selection 검증 기록을 다시 쓰면 pre-final 잠금에 포함된 SHA가 바뀔 수 있다.

## 7. 전체 재현을 위한 새 사본 만들기

전체 재현은 `audit/`와 다른 새 `reproduction/` 상위 폴더를 사용한다. 자동으로 복사 항목을 고르는 전용 helper는 제공되지 않는다. 아래는 독립 Git 이력과 명시적 파일 제외 목록을 사용하는 복사 절차이며, 이 전달에서 새 전체 재현을 실행했다는 뜻은 아니다.

1. 전달 manifest와 원본 파일의 SHA를 먼저 확인한다.
2. 비어 있는 새 `reproduction/` 상위 폴더를 만든다.
3. 아래처럼 checkout 없이 bundle을 clone하고 이 독립 clone의 브랜치 이름을 바꾼다.
4. 전달본 `energy-v15/`에서 새 `reproduction/energy-v15/`로 파일을 복사할 때 다음 표의 제외 경로를 처음부터 건너뛴다. 원본 Git 작업트리 포인터나 저장소 메타데이터는 복사하지 않고, 새 clone의 독립 메타데이터를 유지한다.
5. `external_opsd/`를 새 저장소의 형제 폴더에 복사한다. 기존 가상환경과 Python 캐시는 복사하지 않는다.
6. 아래 프로젝트 순서대로 새 결과를 만든다. 원래 전달된 결과나 잠금 파일을 새 실행 도중 다시 덮어 넣지 않는다.

```bash
git -c core.autocrlf=false clone --no-checkout --branch v15/integration history/ENERGY_v15_all_branches.bundle reproduction/energy-v15
git -C reproduction/energy-v15 branch -m v15/reproduction
```

`--no-checkout`은 clone 시점부터 과거 생성 결과가 작업 디렉터리에 생기지 않게 한다. 이후 파일 복사는 아래 필터를 지켜 수행한다. 원본이나 이미 완성된 감사 사본에서 lock 또는 final을 삭제하는 절차는 사용하지 않는다.

### 새 복사본에서 처음부터 생략할 경로

| 경로 | 이유 |
|---|---|
| `artifacts/v15/` 전체 | 기존 단계 결과, 캐시, 학습 모델, 선택 결과, 테스트 기록, protocol lock, final 시작·완료 receipt 및 manifest를 재사용하지 않음 |
| `v15/market/selected_parameters.json` | 새 selection이 생성해야 하는 선택 결과 |
| `v15/market/pre_final_lock.json` | 새 `--seal`이 생성해야 하는 잠금 |
| `v15/signal/LOCK.json` | 새 `run.py lock`이 생성해야 하는 잠금 |

위 네 항목은 실행 상태를 초기화하기 위한 필수 제외 목록이다. `v15/signal/FINAL_SUMMARY.json`도 새 복사본에서는 생략하여 이전 결과 요약과 새 실행 결과를 혼동하지 않도록 한다. 복사된 handoff 및 보고서 문서는 전달본의 기록이며, 새 실행 판정은 새 `artifacts/v15/`의 결과로 확인한다.

이 제외 목록으로 Device와 Twin의 `protocol_lock.json` 및 `selected_parameters.json`, Physical의 학습 registry와 선택·calibration·잠금 결과, Signal의 학습 모델·selection·단계 receipt, Market의 baseline cache와 final receipt가 함께 빠진다. 각 러너의 한 번만 실행하는 조건은 새 사본 안에서 다시 적용된다. Git 이력에 과거 결과가 남아 있는 것은 정상이나, 새 실행용 작업 디렉터리에는 이 결과와 잠금이 없어야 한다.

### 반드시 복사하고 유지할 경로

| 경로 | 필요한 이유 |
|---|---|
| `baseline/` 전체 및 `evidence/` | 고정 알고리즘, 원래 학습 fixture, 데이터 및 출처 증거 |
| `v14/` 전체 | 동결된 v14 비교 알고리즘과 선택 설정 |
| `artifacts/v14/`의 제공된 자료 | 기존 비교기 자산. 특히 `artifacts/v14/physical/selected_parameters.json`은 Physical 러너의 입력 |
| `v15/signal/frozen_v14/` 전체 | 정확한 v14 모델 및 selection fixture. 새 v15 생성 결과가 아님 |
| `v15/`의 나머지 소스·protocol·README | 새 알고리즘 및 잠금 대상 소스 |
| `config/`, `plans/`, `docs/`, `scripts/` 및 원래 연구 아카이브의 나머지 제공 파일 | seed, 데이터 계약, 원래 gate, 보존 manifest 및 검증 도구 |

`artifacts/` 전체를 생략하면 필요한 v14 비교기 자산까지 빠진다. 제외 범위는 `artifacts/v15/`다. 또한 Signal의 `protocol.json`에 고정된 phase RNG offset과 역사적 학습 입력 목록을 유지한다. 초기 산술 RNG 충돌 진단은 전달본에 보존된 과거 진단이며, 새 재현에서는 수정된 최종 소스로 실행한다.

복사 후 유지한 과학 소스, protocol, 계획, 공통 config 및 고정 모델의 SHA를 전달본의 소스 목록과 대조한다. 원래 잠금은 이 대조를 위한 읽기 전용 참조로 보존하고 새 작업 디렉터리에 넣지 않는다. 위에서 명시적으로 생략한 생성 결과는 비교 대상에서 구분한다. 현재 Git 배포본의 `python -B scripts/verify_release.py`는 배포 파일 검증이다. 원래 연구 아카이브의 기준선 및 과학 lock 대조를 대신하지 않는다.

원래 연구 아카이브의 기준선과 과학 소스 SHA 대조가 끝난 뒤 아래 단계를 진행한다. 새 실험을 등록하려는 경우에는 별도 계획, seed, 잠금 및 결과 영역이 필요하다. 여기의 같은 seed 재현 결과를 기존 final의 추가 표본으로 합치지 않는다.

## 8. 다섯 프로젝트의 정확한 실행 순서

모든 명령은 새 재현 사본의 저장소 루트에서 수행한다. 공통 seed 등록은 `config/v15_seed_registry.json`이며 프로젝트마다 development 12개, selection 12개, final 24개다. debug와 calibration용 seed는 별도 등록이다. 최종 target은 개발 및 선택에 사용하지 않는다.

각 코드 블록의 잠금 명령까지 끝난 뒤 소스, 선택 결과, 환경, 데이터 SHA와 독립 검증을 검토한다. final 명령의 승인 플래그는 이 점검을 완료했다는 실행상 확인이다. 재현 시에도 잠금 이후 알고리즘, threshold, 후보 집합, seed, 비교 family와 이전 결과를 변경하지 않는다. 잠금이 테스트 기록이나 pre-final 결과의 SHA까지 포함하는 프로젝트에서는 이후 같은 테스트·단계·검증을 다시 실행하여 그 파일을 쓰지 않는다.

### DeviceGuard-Sense

```bash
python -B v15/device/test_contracts.py
python -B v15/device/run.py smoke
python -B v15/device/run.py development
python -B v15/device/verify.py development
python -B v15/device/run.py selection
python -B v15/device/verify.py selection
python -B v15/device/run.py lock
python -B v15/device/run.py final --confirm-locked-final
python -B v15/device/verify.py final
```

잠금 위치는 `artifacts/v15/device/protocol_lock.json`이다. 완료된 단계는 덮어쓸 수 없다. `--resume`은 동일 source, 환경 및 seed 아래에서 완료 체크포인트의 SHA를 검증하여 중단된 단계만 이어가는 옵션이다. 미완료 체크포인트는 실패 증거를 보존하고 검토해야 한다.

### MarketForge-QTR-Energy

```bash
python -B -m unittest discover -s v15/market -p "test_*.py" -v
python -B v15/market/run.py --phase debug
python -B v15/market/run.py --phase development
python -B v15/market/run.py --phase selection
python -B v15/market/verify.py --phase development
python -B v15/market/verify.py --phase selection
python -B v15/market/run.py --seal
python -B v15/market/run.py --phase final --confirm-locked-final
python -B v15/market/verify.py --phase final
```

잠금 위치는 `v15/market/pre_final_lock.json`이다. `--seal`은 `v15/market/selected_parameters.json`, 모든 등록 selection seed, development·selection의 독립 검증, 원자료 SHA와 Git HEAD를 확인한다. final 중단 후의 `--resume`은 같은 잠금과 사례별 SHA가 유지되는 경우에만 사용한다. 완료된 final을 다시 실행하는 옵션이 아니다. Tetouan 개발 진단용 원자료는 `baseline/v9/external_data/tetouan_power_consumption.csv`에 포함되어 있어야 한다.

### SignalForge-QX-Acquire

```bash
python -B v15/signal/test_contracts.py
python -B v15/signal/run.py development
python -B v15/signal/verify.py development
python -B v15/signal/run.py selection
python -B v15/signal/verify.py selection
python -B v15/signal/test_contracts.py
python -B v15/signal/run.py lock
python -B v15/signal/run.py final
python -B v15/signal/verify.py final
```

잠금 위치는 `v15/signal/LOCK.json`이다. 테스트 진입점이 `artifacts/v15/signal/TESTS.json`을 생성하므로 마지막 테스트를 잠금 전에 수행한다. lock은 모든 현재 pre-final artifact의 SHA와 환경을 기록한다. final은 이 잠금을 검증하고 배타적인 `FINAL_STARTED.json`을 쓴다. 이 러너에는 final 승인 옵션이나 resume 옵션이 없다. 운영상 잠금 검토는 final 명령 전에 수행한다.

### PhysicalTwin-Audit

```bash
python -B v15/physical/tests.py
python -B v15/physical/run.py --phase development
python -B v15/physical/run.py --phase selection
python -B v15/physical/run.py --phase calibration
python -B v15/physical/verify.py --phase development
python -B v15/physical/verify.py --phase selection
python -B v15/physical/run.py --phase lock
python -B v15/physical/run.py --phase validate-lock
python -B v15/physical/run.py --phase final --review-approved
python -B v15/physical/verify.py --phase final
```

잠금 위치는 `artifacts/v15/physical/protocol_lock.json`이다. development 명령이 teacher 자료 생성, registry 학습과 development 평가를 포함한다. calibration은 독립 단계이며 잠금 전 검증의 필수 입력이다. `validate-lock`은 읽기 전용이다. final은 시작 receipt나 final 폴더가 이미 있으면 거부하며 resume 옵션을 제공하지 않는다.

### TwinResolve-Interval

```bash
python -B v15/twin/test_contracts.py
python -B v15/twin/test_verifier.py
python -B v15/twin/run.py smoke
python -B v15/twin/run.py development
python -B v15/twin/verify.py development
python -B v15/twin/run.py selection
python -B v15/twin/verify.py selection
python -B v15/twin/run.py lock
python -B v15/twin/run.py final --confirm-locked-final
python -B v15/twin/verify.py final
```

잠금 위치는 `artifacts/v15/twin/protocol_lock.json`이다. `prepared_development/`의 모델과 자료는 새 development 과정에서 만들고 잠근다. `prepared_final/`은 잠금이 확인된 final에서 생성한다. `--resume`은 중단된 단계의 완료된 seed 체크포인트만 SHA 검증 후 이어가며, 완료된 단계나 검토되지 않은 미완료 체크포인트를 재실행하지 않는다.

### 새 재현 결과의 해석

다섯 final과 각 독립 검증이 끝난 새 사본에서는 `scripts/verify_v15_integrated.py --prior-root /완전한/v14/참조경로`로 새 통합 통계를 검사할 수 있다. 전달용 `ARTIFACT_MANIFEST.json`은 원래 전달 증거의 목록이다. 새 실행의 타임스탬프나 새 잠금을 원래 manifest에 맞추기 위해 수정하지 않는다. 위 단계 명령은 과학 결과와 독립 검증을 생성하며, 원래 패키징 시 사용한 모든 부가 보고서 및 아카이브의 바이트 동일 재생성을 보장하지 않는다.

성능 gate가 실패하면 이전 default를 유지한다. 구현 및 파일 검증 통과와 성능 승격은 별개의 판정이다. final 결과를 본 뒤 후보나 gate를 바꾸어 같은 등록 실험으로 다시 실행하지 않는다. 실패, 비수렴, fallback 및 중단 기록도 해당 새 실행의 증거로 보존한다.

## 9. Windows 검증의 범위와 명령

Windows 검증은 전체 과학 실험 재현과 별도다. 기준 계약 테스트 수는 다음과 같다.

| 프로젝트 | 계약 테스트 수 |
|---|---:|
| Device | 13 |
| Market | 28 |
| Signal | 13 |
| Physical | 18 |
| Twin | 22 |
| 합계 | 94 |

`scripts/verify_v15_windows.py`는 프로젝트마다 별도 Python 프로세스를 사용한다. native `select`와 해당 프로젝트 모듈을 분리하여 과거 소스의 경로 변경이 다른 테스트를 가리지 않게 한다. Signal과 Physical의 테스트는 증거를 쓰는 직접 실행 블록 대신 unittest로 호출한다. 실행 전후 추적 파일, Git 상태 및 762개 고정 기준선을 검사하며, Python 수준 쓰기와 임시 결과는 지정한 외부 출력 폴더에 제한한다.

다섯 별도 작업트리의 현재 브랜치가 각각 `v15/device`, `v15/market`, `v15/signal`, `v15/physical`, `v15/twin`인 환경에서 다음 명령을 사용한다. 출력은 모든 저장소 밖의 새 폴더여야 한다.

```powershell
python -B scripts/verify_v15_windows.py --worktree-parent E:\Project11\energy-v15-worktrees --output E:\Project11\energy-v15-delivery\20261130\portability
```

이미 `WINDOWS_PORTABILITY_VERIFICATION.json`이 있는 출력 폴더는 재사용하지 않는다. 새 확인이 필요하면 다른 출력 폴더를 지정한다. `--allow-non-windows`는 비Windows 환경에서 harness를 진단하는 옵션이며 Windows 검증으로 해석하지 않는다.

실제 테스트의 통과 여부, Python 버전과 패키지는 전달된 `WINDOWS_PORTABILITY_VERIFICATION.json` 및 프로젝트별 기록을 기준으로 확인한다. Windows의 Python 3.11.9 계약 테스트 환경을 Linux Python 3.12.14의 잠긴 final 환경으로 대체하여 동일한 과학 실험으로 표시하지 않는다. 이 94개 검사는 Windows에서 final seed 전체, 원자료 재적합, 전체 성능 통계 또는 배포 환경을 재검증했다는 주장을 포함하지 않는다.

최초 native Windows 실행은 원래 테스트 94개 중 92개가 통과했으며, Market의 경로 표기 비교 1개가 실패하고 Physical의 열린 NPZ 파일 정리 1개에서 오류가 발생했다. 원본 실패 증거는 보존한다. `portability/v15/`의 두 테스트 어댑터는 동일 assertion을 유지하면서 이 표기와 파일 핸들 수명만 보정한다. 이 수정 기록 시점에는 어댑터 적용 후 94개 전체 검증이 대기 중이며, 이후 결과는 별도 검증 보고서로 확인한다. 세부 전후 관계는 `portability/v15/PORTABILITY_AMENDMENT.md`에 기록되어 있다.

Market의 실제 `run.sources()`와 과학 lock은 변경하지 않았다. 원래 Linux lock의 슬래시 키와 Windows 런타임의 역슬래시 키는 여전히 정확한 딕셔너리 비교에서 다르며 환경 guard도 유지된다. 따라서 원래 Linux final lock을 native Windows에서 그대로 시작하거나 resume하는 방식은 지원된 것으로 볼 수 없다. 테스트 어댑터는 운영체제 사이의 과학 lock 재생을 고치거나 검증하지 않는다.

## 전달 시점의 Windows 결과

원래 검사 실행은 92/94 통과였고, 명시한 두 테스트 어댑터를 적용한 후속 실행은 94/94 통과했다. 최초 실패와 후속 성공 모두 `artifacts/v15/integration/windows/` 아래에 보존했다. 이는 고정 과학 소스의 계약 확인이며 기존 Linux lock의 native Windows 재실행 지원을 의미하지 않는다. 후속 실행의 Python 3.11.9와 패키지 버전은 해당 검사 JSON에 기록되어 있고, 본문의 Linux 과학 실행 환경과 구분한다.
