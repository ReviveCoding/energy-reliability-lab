# MarketForge v10 재현

## 완료한 범위

새 UCI235 자료, 2개 고정 시간 fold, 16개 최종 seed의 32-bank 본실험을 완료했다. 실제 독립 재현은 사전 지정 4-bank이며, 전체 결과 집계와 6개 primary 대조 통계도 검증했다. 32-bank 전체 두 번째 학습은 실행하지 않았다. 고정 소스를 고치지 않고 실행 helper만 분리했다.

Python 환경은 NumPy, pandas, SciPy를 사용한다. 각 프로세스는 OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, NUMEXPR_NUM_THREADS=1이다. GPU/remote/browser 학습을 사용하지 않았다. Python/패키지 버전은 `ENVIRONMENT.json`에 있다.

## 결과를 다시 확인

프로젝트의 `v10/market` 디렉터리에서 실행한다. 아래 명령은 저장된 원자료와 이미 재실행한 4-bank checkpoint를 확인하며 모델을 새로 학습하지 않는다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B verify_subset.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B build_report.py
```

`verify_subset.py`는 28개 bank별 원자료/의사결정 파일의 바이트 일치, 전 192행 완전성, 선택의 chronology, kW 단위, state 기여 합, E1의 nonzero 적격성, 6개 대조의 paired-t/exact-sign/Holm 계산, 8개 invariant 검사를 수행한다. 잠긴 `verify_results.py`는 전체 재현용 초안이며 이번 실제 검증 범위는 `verify_subset.py`와 `VERIFICATION.json`을 따른다.

## 독립 4-bank 재학습

제공된 폴더 구조 전체를 새 작업 사본에 복사한다. 원본은 보존한다. 새 사본에서 기존 `reproduction_subset`을 `reproduction_subset_delivered`라는 이름으로 이동하여 결과를 보존한 뒤 다음 순서로 실행한다. 이미 존재하는 결과에 덮어쓰는 것과 독립 재학습을 혼동하지 않는다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B shard_run.py --replay --prepare
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B shard_run.py --replay --shard 0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B shard_run.py --replay --shard 1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B shard_run.py --replay --shard 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B shard_run.py --replay --merge
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B verify_subset.py
```

별도 exec에서 독립 shard를 실행할 수 있으나 메모리 여유를 먼저 확인하고 최대 2개 프로세스를 권장한다. 완료된 bank는 그대로 건너뛰므로 중단 재개는 동일 명령으로 가능하다. helper는 과학적 함수, 설정, 소스 hash를 변경하지 않는다.

## 전체 32-bank 선택적 재현

기존 결과를 보존하면서 새로운 출력 디렉터리를 지정할 수 있다. 실제 제공된 검증은 위의 4-bank 범위다. 이 명령은 시간이 더 필요한 선택적 전체 재학습이다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B run.py --mode final --output "$PWD/full_reproduction_new"
```

새 `full_reproduction_new`는 미존재 디렉터리여야 한다. 새 lock을 만들지 않는다. 환경이나 직렬화 구현이 달라질 때 바이트 일치 여부와 수치 일치 여부를 구분한다. 원래 검증 환경의 4-bank 비교는 바이트 일치였다.

## 의존 자료와 해시

`DEPENDENCIES.json`에 실제 runtime Python import와 잠금 검사용 전체 경로가 분리되어 있다. runtime은 frozen v1/v2/v3/v4/v5/v8/v9의 market 관련 코드와 신규 v10 코드다. 현재 `sources()`는 lab의 모든 pre-v10 `.py`도 해시 확인하므로, runtime에 직접 import되지 않는 frozen 파일도 원래 상대 경로로 보존해야 잠금 검사가 통과한다. 이 파일들을 제거하거나 새 내용으로 대체하면 재현 계약을 만족하지 않는다.

필수 입력은 `external_data/SOURCE.json`, 원본 UCI235 ZIP, 10분 집계 CSV, `protocol.json`, frozen `v9/external_data/tetouan_power_consumption.csv`다. UCI235 ZIP과 CSV는 이 디렉터리에 한 벌만 있고, 다른 프로젝트에서는 공유 경로를 읽는다. 대형 원본 추출 text를 별도 복제하지 않았다. 훈련된 모델 파일은 필요 없으며 bank는 잠긴 seed와 데이터에서 다시 만든다.

ZIP SHA256: `9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff`.

10분 CSV SHA256: `eebcbd155678da8d5e34c72526a40cb1862718dcf571301a36a973394864f1dd`.

원자료 공식 다운로드: https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip . 원자료 집계는 `prepare_data.py`의 스트리밍 파싱과 규칙을 따른다. 이미 제공된 hashed 파일을 재생성할 때는 별도 사본에서 확인한다.

## 실패와 메타데이터 정정

`EXECUTION_FAILURES.json`은 개발 중단, ProcessPool 오류, 강제 종료, 실행 병렬도 조정을 보존한다. 강제 종료의 정확한 원인은 미확정이다. 과학적 결론은 최소개선·유의성 미달이며 실행 예외와 구분한다. checkpoint를 보존하고 나머지 bank를 완료했으며 final policy를 바꾸지 않았다.

`RESULTS_SCHEMA.json`은 inherited metadata의 primary_metric 문자열을 해명한다. 실제 primary_loss는 native kW MAE다. 원래 metadata, 잠긴 소스, 수치 결과는 보존했다.
