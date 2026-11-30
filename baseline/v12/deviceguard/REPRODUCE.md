# DeviceGuard-Sense v12 실행 및 재현

모든 명령의 작업 디렉터리는 energy_method_lab이다. v1부터 v11까지의 상대 경로를 유지한다. Python, NumPy, pandas, SciPy 버전은 ENVIRONMENT.json에 기록된다. CPU만 사용하며 각 프로세스의 BLAS/OpenMP thread는1이다. 결과 폴더가 이미 존재하면 실행기가 덮어쓰지 않고 중단한다.

```bash
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
python -m unittest discover -s v12/deviceguard -p test_methods.py -v
```

최종 결과의 재현은 잠긴 현재 protocol과 source를 사용한다. 다음 명령은 지정한 첫 최종 seed 전체를 생성하며, 기존 results를 수정하지 않는다. 동일한 seed는 새 통계 표본으로 세지 않는다.

```bash
python v12/deviceguard/run.py --mode replay --seed 1220103 --output v12/deviceguard/replay_first
python v12/deviceguard/review/entrypoint.py verify_replay.py
```

배포 패키지에는 replay_first가 이미 있으므로 추가 재현에서는 새 폴더 이름을 사용한다. 검증하려는 새 폴더의 checkpoints/1220103에 있는8개 CSV를 results/checkpoints/1220103과 SHA256으로 비교한다.

```bash
python v12/deviceguard/run.py --mode replay --seed 1220103 --output v12/deviceguard/reproduction_first
python v12/deviceguard/run.py --mode final --output v12/deviceguard/reproduction_all
python v12/deviceguard/verify_results.py v12/deviceguard/reproduction_all
```

실제 개발 실행 순서는 다음과 같다. 사전 계획, 개발 선택, 후보 선택, 최종 잠금을 생략하지 않았다. 기존 결과가 있는 배포 폴더에서 이 순서를 덮어써서 재실행하지 않는다. 개발 전 protocol 전체는 PREREGISTERED_PLAN.json의 protocol에 보존돼 있다. 초기 development 정책 실행은 사전 기본 ridge10/source_score, 이후 selection/final은 새 개발 CV로 고른 설정을 사용한다.

```bash
python v12/deviceguard/errata.py
python v12/deviceguard/run.py --mode development --output v12/deviceguard/development
python v12/deviceguard/select.py learner
python v12/deviceguard/verify_results.py v12/deviceguard/development
python v12/deviceguard/run.py --mode selection --output v12/deviceguard/selection
python v12/deviceguard/select.py candidate
python v12/deviceguard/verify_results.py v12/deviceguard/selection
python v12/deviceguard/run.py --lock
python v12/deviceguard/run.py --mode final --output v12/deviceguard/results
python v12/deviceguard/verify_results.py v12/deviceguard/results
python v12/deviceguard/run.py --mode replay --seed 1220103 --output v12/deviceguard/replay_first
python v12/deviceguard/review/entrypoint.py verify_replay.py
python v12/deviceguard/review/entrypoint.py build_report.py
```

CSV는 문자 null을 결측으로 읽지 않는다. 분석 시 analysis.read_csv를 사용하거나 `pd.read_csv(path, keep_default_na=False, na_values=[''])`를 사용한다. 완전한 최종 per_seed grid는6720행, aggregate는420셀, 개발 gain CV는720행이다. 과거 v11 정정 aggregate480셀과 CV720행은 errata_v11에 별도로 있으며, v11 원본을 소급 수정하지 않았다.

## 최초 검증 명령과 실행 진입점 교정

최초 명령 `python v12/deviceguard/verify_replay.py`는 상속 모듈이 먼저 불러온 v2/deviceguard/run.py 때문에 `from run import sources`에서 ImportError가 났다. 최초 traceback은 initial_failures/replay_verification_import_failure.log, 당시 원본 소스 사본은 initial_failures/verify_replay_before_import_binding.py에 있다. 잠긴 원본 소스는 현재도 그대로다.

위의 정확한 새 명령 `python v12/deviceguard/review/entrypoint.py verify_replay.py`는 의도한 v12 run.py를 명시적으로 바인딩한 뒤 동일한 잠긴 검증 스크립트를 실행한다. 보고서 초안도 `python v12/deviceguard/review/entrypoint.py build_report.py`로 실행한다. 이 변경은 namespace 충돌 해결이며 정책·seed·계산 결과·선택 규칙·원래 PROTOCOL_LOCK.json을 수정하지 않는다. 초기 NumPy bool terminal 출력 오류의 원본과 수정 경위도 EXECUTION_FAILURES.json에 남아 있다.

잠긴 build_report.py는 자동 생성 초안이다. 전달하는 REPORT_KO.md는 그 뒤 독립 검토에 따라 deployment/monitor 범위, horizon 해석, 정확한 원문 인용과 검토 결과를 문서상 명확히 했다. 수치와 과학 소스는 동일하다. 보고서 생성기를 다시 실행하면 이 후속 문서 교정이 덮어써질 수 있으므로 REPORT_CLARIFICATIONS.json 및 ERRATA_KO.md의 교정을 함께 유지한다. 자동 생성 원문은 initial_reporting/REPORT_GENERATED_BEFORE_SCOPE_CLARIFICATION.md에 보존했다.

정책 가격은 시뮬레이터 비용 단위이다. 모든 batch metadata는 선공개이며 label만 성숙 지연을 따른다. waiting opportunity cost, 실제 운영 성능, 전체 DP 또는 unbounded MSE의 안전성 보장은 재현 범위에 포함되지 않는다.
