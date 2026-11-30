# TwinResolve v10 재현

## 실행 위치와 환경

작업 위치는 energy_method_lab/v10/twinresolve이다. Python, NumPy, pandas, SciPy, scikit-learn, joblib, tabulate가 필요하다. 실제 검증 환경의 버전은 VERIFICATION.json에 기록한다.

tabulate는 보고서 표 형식만을 위한 선택 의존성이다. 현재 실행 환경에는 없어, 동결된 계산·검증 소스를 바꾸지 않는 report-only formatter를 제공한다. 결과와 reproduction이 모두 존재할 때 다음 명령으로 수치 검증과 Markdown 보고서를 생성한다.

```bash
bash render_report.sh
```

모든 실행은 CPU만 사용하며 BLAS, OpenMP, MKL, NUMEXPR의 thread 수는 1로 고정한다. run.py와 verify_report.py도 이를 설정한다. 동결된 과거 모듈에 pycache가 생성되지 않도록 -B와 PYTHONDONTWRITEBYTECODE=1을 함께 사용한다.

```bash
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
python3 -B test_core.py
python3 -B run.py reproduce --output reproduction_new
```

reproduction_new는 아직 존재하지 않는 디렉터리여야 한다. 이 명령은 사전에 지정한 첫 최종 시드 45103에 대해 controlled 3개 rho, Household 두 블록, 두 release 시나리오를 별도 프로세스로 다시 실행한다. results/checkpoints/45103 아래의 per_seed.csv, phase_per_seed.csv, distribution_fits.csv, diagnostics.csv, development_grid.csv와 바이트 단위로 비교한다. 빈 development_grid.csv도 체크포인트 계약에 포함한다.

전체16시드를 재현하려면 별도 디렉터리로 실행한다.

```bash
python3 -B run.py final --output results_reproduction_all
```

공식 최종 실행은 같은 run.run을 두 개의 CPU 작업에 각각 8개 시드씩 배정한 parallel_final.py를 사용한다. 각 작업의 thread 수는 1이며, 방법이나 시드 내 계산 순서는 동일하다. 출력은 원래 프로토콜의 시드 순서로 합친다.

```bash
python3 -B parallel_final.py --output results_parallel_new --workers-output workers_parallel_new
```

## 잠금과 원자료

protocol_lock.json은 자체 Python 소스, protocol.json, selected_parameters.json, 필요한 v2–v9 TwinResolve 코드와 physical_twin/twin.py, 전처리 입력, base model, 두 원자료 파일의 SHA256을 포함한다. final/reproduce는 일치 여부를 먼저 검사하며 덮어쓰지 않는다. 출력 디렉터리가 이미 있으면 실패한다.

- Tetouan 원자료: energy_method_lab/v9/external_data/tetouan_power_consumption.csv. 개발용으로만 쓴다.
- Household 원본 ZIP: energy_method_lab/v10/market/external_data/household_power_original.zip. 공유된 읽기 전용 입력이며 복사본을 만들지 않았다.
- Household 공식 다운로드: https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip
- ZIP SHA256: 9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff

prepared_development와 prepared_final에는 정답/기본예측 잔차 배열과 학습된 HistGradientBoosting 모델이 들어 있다. clock0의 과거 정보 계약, 결측 처리, 외부 시간블록은 protocol.json과 각 prepared JSON에 명시했다. 재현에는 이 잠긴 입력을 사용한다. prepare/develop/lock 명령은 신규 실험을 구축할 때만 사용하며, 완료된 최종 패키지의 원래 잠금을 덮어쓰는 용도가 아니다.

## 처음부터 개발 흐름을 재구성할 때

격리된 새 복사본에서 기존 results/development/lock 파일의 원본을 보존하고 새로운 경로를 사용한다. prepare는 base model을 과거 자료로 fit하고 입력을 만들며 아직 최종 성능을 계산하지 않는다. develop은 Tetouan과 65000대 시드만 사용하고, 사전에 적은 규칙대로 strength와 step을 고른다. 그 후 lock, final 순서다. 공식 결과를 보고 선택 규칙이나 값을 바꾸면 다른 사후 실험으로 기록해야 한다.

```bash
python3 -B run.py prepare
python3 -B run.py develop --output development_fresh
python3 -B run.py lock
python3 -B run.py final --output results_fresh
```

## 실패와 한계

audit_archive에는 debug support 경계 오류, 최초 코드, 최초 분할이 보존되어 있다. 처음 지정한 2009-01-15의 앞80개 origin이 debug에 잘못 포함되었으므로, 성능값을 검토하거나 parameter 선택에 쓰기 전에 최종 겨울 구간을 2009-02-15부터로 새로 고정했다. 2010-07-01 구간은 바꾸지 않았다. 이후 debug는 Tetouan에만 한정했다. 첫 최종 구간과 겹치지 않는 새 시간블록을 평가하며 이 정정은 protocol_amendments에 기록한다.

NONCONVERGED_FITS.csv와 FAILED_OPTIMIZER_STARTS.csv는 빈 파일 여부까지 보존한다. 비수렴 결과나 실패한 비교 방법을 삭제하지 않는다. 실제 전력 정답을 사용하지만 provisional release는 전부 가상이며, formal coverage 또는 운영 검증을 주장하지 않는다.
